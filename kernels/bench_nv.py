"""Hybrid attention on NVIDIA's QSA kernels (hybrid_attn/nv_qsa.py): accuracy and speed on a B200, whole sequence
(every one of the T positions is a query, as in training).  Not part of the kernel loop.

  python bench_nv.py [--T 8192] [--k-raw 64] [--grad] [--json out.json]

forward error  : against fp64 `gathered_attention` on the last 2048 and the first 2048 queries (same metric and
                 gate as bench.py);
--grad         : dq, dk, dv, dkc, dvc, dbias against torch.autograd of the fp64 reference, loss = sum(out * G).
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn import nv_qsa  # noqa: E402
from hybrid_attn.sparse import build_indices, gathered_attention  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=8192)
ap.add_argument("--k-raw", type=int, default=64)
ap.add_argument("--grad", action="store_true")
ap.add_argument("--json", default="")
args = ap.parse_args()

H, Hkv, D = 24, 2, 256
cfg = HybridConfig(top_blocks=512, k_raw=args.k_raw, window=128, sink=4)
dev = torch.device("cuda")
g = torch.Generator(device="cpu").manual_seed(0)
T, NB = args.T, args.T // cfg.block
rnd = lambda *sh: torch.randn(*sh, generator=g).to(dev, torch.bfloat16)  # noqa: E731
q, k, v, kc, vc = rnd(T, H, D) * 4, rnd(T, Hkv, D), rnd(T, Hkv, D), rnd(NB, Hkv, D), rnd(NB, Hkv, D)
bias = (torch.rand(H, generator=g) + 1).to(dev)
G = rnd(T, H, D) * 0.125
scale = D ** -0.5
gs = torch.Generator(device=dev).manual_seed(1)
ri, ci, sr, sc = [], [], [], []
for a in range(0, T, 256):
    t = torch.arange(a, min(a + 256, T), device=dev)
    r_, c_ = build_indices(torch.rand(1, len(t), NB, generator=gs, device=dev), t, cfg)
    s_r, s_c = nv_qsa.bitmaps(r_[0], c_[0], t, NB)
    ri.append(r_[0]), ci.append(c_[0]), sr.append(s_r), sc.append(s_c)
ri, ci, sr, sc = torch.cat(ri), torch.cat(ci), torch.cat(sr), torch.cat(sc)
N = ri.shape[-1] + ci.shape[-1]
pairs = int((ri >= 0).sum() + (ci >= 0).sum())
meta = nv_qsa.Meta(T, dev)


def ref(dtype, sl, qq=None, kk=None, vv=None, kcc=None, vcc=None, bb=None):
    """gathered_attention on the queries `sl` -> [len, H, D]."""
    c = lambda x, d: (d if d is not None else x.to(dtype))  # noqa: E731
    out = []
    for a in range(sl.start, sl.stop, 64):
        s = slice(a, min(a + 64, sl.stop))
        o = gathered_attention(c(q, qq)[s].transpose(0, 1)[None], c(k, kk).transpose(0, 1)[None],
                               c(v, vv).transpose(0, 1)[None], c(kc, kcc).transpose(0, 1)[None],
                               c(vc, vcc).transpose(0, 1)[None], ri[None, s], ci[None, s],
                               bb if bb is not None else bias.to(dtype), scale)
        out.append(o[0].transpose(0, 1))
    return torch.cat(out)


def err(o, r):
    d = o.double() - r
    rms = r.square().mean().sqrt()
    return {"finite": bool(torch.isfinite(o).all()), "rel_max": (d.abs().max() / r.abs().max()).item(),
            "rel_rms": (d.square().mean().sqrt() / rms).item(), "mean_dev": (d.mean() / rms).item()}


def timeit(fn, n=15, warm=3):
    ts = []
    for i in range(n + warm):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        if i >= warm:
            ts.append(e0.elapsed_time(e1))
    return sorted(ts)[len(ts) // 2]


res = {"gpu": torch.cuda.get_device_name(0), "T": T, "k_raw": cfg.k_raw, "Nr": ri.shape[-1], "Nc": ci.shape[-1],
       "pairs": pairs, "mean_slots": pairs / T}
with torch.no_grad():
    out, st = nv_qsa.forward(q, k, v, kc, vc, sr, sc, bias, scale, meta)
    for name, sl in (("last", slice(T - 2048, T)), ("first", slice(0, 2048))):
        r64 = ref(torch.float64, sl)
        e, eb = err(out[sl], r64), err(ref(torch.bfloat16, sl), r64)
        e["gate"] = bool(e["finite"] and e["rel_rms"] <= 2 * eb["rel_rms"] + 1e-3 and abs(e["mean_dev"]) <= 1e-3)
        res[f"fwd_{name}"] = e
        res[f"ref_bf16_{name}"] = eb
    from cudnn.ops import qsa_forward, qsa_backward
    kc4, vc4 = st["kc4"], st["vc4"]
    res["ms_fwd"] = timeit(lambda: nv_qsa.forward(q, k, v, kc, vc, sr, sc, bias, scale, meta))
    res["ms_fwd_raw_call"] = timeit(lambda: qsa_forward(q, k, v, *meta.args(sr), scale))
    res["ms_fwd_cmp_call"] = timeit(lambda: qsa_forward(q, kc4, vc4, *meta.args(sc), scale))
    res["ms_fwd_per_2048q"] = res["ms_fwd"] * 2048 / T
    res["tflops_fwd"] = 4 * H * D * pairs / (res["ms_fwd"] * 1e-3) / 1e12
    res["ms_bwd"] = timeit(lambda: nv_qsa.backward(G, q, k, v, sr, sc, scale, st), n=7, warm=2)
    res["ms_bwd_raw_call"] = timeit(lambda: qsa_backward(G, q, k, v, st["out32"], st["lse"], *meta.args(sr), scale), n=7, warm=2)
    grads = nv_qsa.backward(G, q, k, v, sr, sc, scale, st)
if args.grad:
    leaf = [x.double().requires_grad_(True) for x in (q, k, v, kc, vc, bias)]
    acc = [torch.zeros_like(x) for x in leaf]
    for a in range(0, T, 512):
        sl = slice(a, min(a + 512, T))
        loss = (ref(torch.float64, sl, *leaf) * G[sl].double()).sum()
        for a_, g_ in zip(acc, torch.autograd.grad(loss, leaf)):
            a_ += g_
    res["grad"] = {n: err(x, r) for n, x, r in zip(("dq", "dk", "dv", "dkc", "dvc", "dbias"), grads, acc)}
print(json.dumps(res, indent=1))
if args.json:
    json.dump(res, open(args.json, "w"), indent=1)
