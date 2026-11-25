"""The --grad check of nv/bench.py for lengths where its fp64 reference runs out of memory (T = 131072 on 180 GB):
same inputs, same error measures and limits, but the reference gradient is accumulated over 256 queries at a time, dq
only through the slice of q that the chunk reads, and the reference gathers rows by indexing (see `gathered`).   python grad_long.py --impl DIR --T 131072 [--k-raw 64]"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--impl", default=HERE)
ap.add_argument("--T", type=int, default=131072)
ap.add_argument("--k-raw", type=int, default=64)
ap.add_argument("--chunk", type=int, default=256)
ap.add_argument("--tag", default="")
args = ap.parse_args()
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.abspath(args.impl))
import hybrid  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.sparse import build_indices  # noqa: E402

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


def err(o, r):
    d = o.double() - r
    rms = r.square().mean().sqrt()
    return {"finite": bool(torch.isfinite(o).all()), "rel_rms": (d.square().mean().sqrt() / rms).item(), "mean_dev": (d.mean() / rms).item()}


with torch.no_grad():
    sel = hybrid.prepare(ri.to(torch.int32).contiguous(), ci.to(torch.int32).contiguous(), T, NB)
    out, st = hybrid.forward(q, k, v, kc, vc, sel, bias, scale)
    grads = hybrid.backward(G, q, k, v, kc, vc, sel, bias, scale, st)
    torch.cuda.synchronize()
del sel, st, out
leaf = [x.double().requires_grad_(True) for x in (k, v, kc, vc, bias)]
acc = [torch.zeros_like(x) for x in leaf]
dq_ref = torch.empty(T, H, D, dtype=torch.float64, device=dev)


def gathered(qs, k_, v_, kc_, vc_, ri_, ci_, bias_):
    """hybrid_attn.sparse.gathered_attention for q [n, H, D], k / v [T, Hkv, D] with the rows taken by indexing
    (its torch.gather on an expanded view has a [T, Nr, Hkv, D] gradient: 195 GiB at T = 131072)."""
    n, rep = qs.shape[0], H // Hkv
    take = lambda x, idx: x[idx.clamp(min=0).long()].transpose(1, 2)  # noqa: E731  [n, Hkv, m, D]
    ks = torch.cat([take(k_, ri_), take(kc_, ci_)], 2)
    vs = torch.cat([take(v_, ri_), take(vc_, ci_)], 2)
    nr = ri_.shape[-1]
    lg = torch.matmul(qs.reshape(n, Hkv, rep, D), ks.transpose(-1, -2)) * scale
    lg = torch.cat([lg[..., :nr], lg[..., nr:] + bias_.view(1, Hkv, rep, 1)], -1)
    empty = torch.cat([ri_, ci_], -1) < 0
    p = torch.softmax(lg.masked_fill(empty[:, None, None, :], torch.finfo(lg.dtype).min), -1)
    return torch.matmul(p, vs).reshape(n, H, D)


for a in range(0, T, args.chunk):
    s = slice(a, min(a + args.chunk, T))
    ql = q[s].double().requires_grad_(True)
    o = gathered(ql, leaf[0], leaf[1], leaf[2], leaf[3], ri[s], ci[s], leaf[4])
    loss = (o * G[s].double()).sum()
    gq, *rest = torch.autograd.grad(loss, [ql] + leaf)
    dq_ref[s] = gq
    for a_, g_ in zip(acc, rest):
        a_ += g_
    del o, loss, gq, rest
ref = [dq_ref] + acc
res = {n: err(x, r) for n, x, r in zip(("dq", "dk", "dv", "dkc", "dvc", "dbias"), grads, ref)}
ok = all(e["finite"] and e["rel_rms"] <= 5e-3 and abs(e["mean_dev"]) <= 1e-3 for e in res.values())
print(args.tag, f"T={T} k_raw={args.k_raw} grad_gate={ok}", " ".join(f"{n}:{e['rel_rms']:.2e}/{e['mean_dev']:+.1e}" for n, e in res.items()), flush=True)
