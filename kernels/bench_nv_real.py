"""Fixed measurement of the hybrid layer built on the forked NVIDIA QSA kernels (kernels/nv/hybrid.py + hqsa/).
Whole sequence: every one of the T positions is a query, as in training.  Do not edit in the loop.

  python bench.py [--impl DIR] [--T 8192] [--k-raw 64] [--grad] [--json out.json]

Contract of DIR/hybrid.py (index lists of `sparse.build_indices`, int32, -1 = empty slot):
  prepare(raw_idx [T,Nr], cmp_idx [T,Nc], T, NB)                          -> sel     (anything; timed as ms_prep)
  forward(q, k, v, kc, vc, sel, bias, scale)                              -> out [T,H,256] bf16, state
  backward(grad_out, q, k, v, kc, vc, sel, bias, scale, state)            -> dq, dk, dv, dkc, dvc (bf16), dbias (fp32)
q, out [T,H,256]; k, v [T,Hkv,256]; kc, vc [NB,Hkv,256], NB = T/4; bias [H] fp32.

speed          : ms_prep, ms_fwd, ms_bwd (median), ms_step = their sum  -- the cost of the layer in one training step;
accuracy       : forward against fp64 `gathered_attention` on the first and the last 2048 queries (rel_rms, rel_max);
mean deviation : mean_dev, signed, in units of the reference rms;
--grad         : the six gradients against torch.autograd of the fp64 reference, loss = sum(out * G);
gate           : forward finite, rel_rms <= 2 * ref_bf16_rel_rms + 1e-3, |mean_dev| <= 1e-3; with --grad every gradient
                 finite, rel_rms <= 5e-3, |mean_dev| <= 1e-3.
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--impl", default=os.path.join(HERE, "nv"))
ap.add_argument("--T", type=int, default=8192)
ap.add_argument("--k-raw", type=int, default=64)
ap.add_argument("--grad", action="store_true")
ap.add_argument("--json", default="")
ap.add_argument("--lists", default="")
args = ap.parse_args()
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.abspath(args.impl))
import hybrid  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.sparse import build_indices, gathered_attention  # noqa: E402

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
ri, ci = [], []
for a in range(0, T, 256):
    t = torch.arange(a, min(a + 256, T), device=dev)
    r_, c_ = build_indices(torch.rand(1, len(t), NB, generator=gs, device=dev), t, cfg)
    ri.append(r_[0]), ci.append(c_[0])
ri, ci = torch.cat(ri), torch.cat(ci)
if args.lists:
    L_ = torch.load(args.lists)
    ri, ci = L_["ri"].to(dev).int(), L_["ci"].to(dev).int()
    assert ri.shape[0] == T
ri32, ci32 = ri.to(torch.int32).contiguous(), ci.to(torch.int32).contiguous()
pairs = int((ri >= 0).sum() + (ci >= 0).sum())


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
    if rms == 0:  # no such slots (e.g. no compressed entries at k_raw = K_B): the result must be exactly zero
        z = d.abs().max().item()
        return {"finite": bool(torch.isfinite(o).all()), "rel_max": z, "rel_rms": z, "mean_dev": z}
    return {"finite": bool(torch.isfinite(o).all()), "rel_max": (d.abs().max() / r.abs().max()).item(),
            "rel_rms": (d.square().mean().sqrt() / rms).item(), "mean_dev": (d.mean() / rms).item()}


def timeit(fn, n=11, warm=3):
    ts = []
    for i in range(n + warm):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        if i >= warm:
            ts.append(e0.elapsed_time(e1))
    return sorted(ts)[len(ts) // 2]


res = {"gpu": torch.cuda.get_device_name(0), "T": T, "k_raw": cfg.k_raw, "Nr": ri.shape[-1], "Nc": ci.shape[-1],
       "pairs": pairs, "mean_slots": pairs / T}
ok = True
with torch.no_grad():
    sel = hybrid.prepare(ri32, ci32, T, NB)
    out, st = hybrid.forward(q, k, v, kc, vc, sel, bias, scale)
    for name, sl in (("last", slice(T - 2048, T)), ("first", slice(0, 2048))):
        r64 = ref(torch.float64, sl)
        e, eb = err(out[sl], r64), err(ref(torch.bfloat16, sl), r64)
        e["gate"] = bool(e["finite"] and e["rel_rms"] <= 2 * eb["rel_rms"] + 1e-3 and abs(e["mean_dev"]) <= 1e-3)
        ok &= e["gate"] and bool(torch.isfinite(out).all())
        res[f"fwd_{name}"], res[f"ref_bf16_{name}"] = e, eb
    grads = hybrid.backward(G, q, k, v, kc, vc, sel, bias, scale, st)
    del sel, st, out
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    res["ms_prep"] = timeit(lambda: hybrid.prepare(ri32, ci32, T, NB), n=5, warm=2)
    sel = hybrid.prepare(ri32, ci32, T, NB)
    res["ms_fwd"] = timeit(lambda: hybrid.forward(q, k, v, kc, vc, sel, bias, scale))
    out, st = hybrid.forward(q, k, v, kc, vc, sel, bias, scale)
    res["ms_bwd"] = timeit(lambda: hybrid.backward(G, q, k, v, kc, vc, sel, bias, scale, st), n=7, warm=2)
    res["ms_step"] = res["ms_prep"] + res["ms_fwd"] + res["ms_bwd"]
    res["peak_extra_gb"] = (torch.cuda.max_memory_allocated() - base) / 2 ** 30
if args.grad:
    leaf = [x.double().requires_grad_(True) for x in (q, k, v, kc, vc, bias)]
    acc = [torch.zeros_like(x) for x in leaf]
    for a in range(0, T, 512):
        sl = slice(a, min(a + 512, T))
        loss = (ref(torch.float64, sl, *leaf) * G[sl].double()).sum()
        for a_, g_ in zip(acc, torch.autograd.grad(loss, leaf)):
            a_ += g_
    res["grad"] = {n: err(x, r) for n, x, r in zip(("dq", "dk", "dv", "dkc", "dvc", "dbias"), grads, acc)}
    res["grad_gate"] = all(e["finite"] and e["rel_rms"] <= 5e-3 and abs(e["mean_dev"]) <= 1e-3
                           for e in res["grad"].values())
    ok &= res["grad_gate"]
res["gate"] = bool(ok)
print(json.dumps(res, indent=1))
if args.json:
    json.dump(res, open(args.json, "w"), indent=1)
sys.exit(0 if ok else 1)
