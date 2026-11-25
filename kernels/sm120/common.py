"""Shared by test_sm120.py / bench_sm120.py: data, realistic index lists, the torch reference paths."""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from hybrid_attn.core import HybridConfig  # noqa: E402
from hybrid_attn.sparse import build_indices, gathered_attention  # noqa: E402

D = 256


def pick_device():
    """Device 1 when torch sees two GPUs (device 0 may be in use by someone else)."""
    return torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")


def tables(T, H, Hkv, dev, seed=0, qscale=4.0, nq=None, block=4):
    """q [nq, H, D], k, v [T, Hkv, D], kc, vc [T // block, Hkv, D] bf16 (the layout of kernels/nv/hybrid.py), bias [H]."""
    g = torch.Generator(device=dev).manual_seed(seed)
    rnd = lambda *sh: torch.randn(*sh, generator=g, device=dev, dtype=torch.float32).to(torch.bfloat16)  # noqa: E731
    nb = max(T // block, 1)
    q = rnd(T if nq is None else nq, H, D) * qscale
    k, v, kc, vc = rnd(T, Hkv, D), rnd(T, Hkv, D), rnd(nb, Hkv, D), rnd(nb, Hkv, D)
    bias = torch.rand(H, generator=g, device=dev) + 1
    return q, k, v, kc, vc, bias


def scores_local(t, nb, dev, seed=1, d=16, hot=0.02, a=0.9, w=0.002, noise=0.15):
    """Synthetic indexer scores (len(t), nb) = relu(query direction . block key), with the two kinds of locality
    real lists have and uniform-random scores lack (random lists overstate the cache misses of the gathers):
      * across queries: the query direction is a smooth function of the position (slow sinusoids, ~ w rad / token)
        plus a little per-query noise, so neighbouring queries select mostly the same blocks;
      * across blocks: the block keys are an AR(1) walk over the block index (coefficient a: runs of neighbouring
        blocks are selected together), and a fixed `hot` fraction of the blocks has a 2.5 x larger key.
    Deterministic in (seed, positions): the same position gets the same list in any call."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(nb, d, generator=g, dtype=torch.float64) * math.sqrt(1 - a * a)
    prev = torch.randn(d, generator=g, dtype=torch.float64)
    pw = a ** torch.arange(1, 1025, dtype=torch.float64)[:, None]
    y = torch.empty(nb, d, dtype=torch.float64)
    for s in range(0, nb, 1024):                         # y_i = a y_(i-1) + z_i, 1024 blocks at a time
        n_ = min(1024, nb - s)
        y[s:s + n_] = ((z[s:s + n_] / pw[:n_]).cumsum(0) + prev) * pw[:n_]
        prev = y[s + n_ - 1]
    boost = 1 + 1.5 * (torch.rand(nb, generator=g) < hot).double()
    kb = (y * boost[:, None]).float().to(dev)
    freq = torch.rand(d, 4, generator=g, dtype=torch.float64) * 10 * w
    ph = torch.rand(d, 4, generator=g, dtype=torch.float64) * 6.283
    tc = t.to("cpu")
    qd = torch.sin(tc.double()[:, None, None] * freq + ph).sum(-1)
    # per-position noise from a hash of the position (so that lists do not depend on the chunking)
    h = (tc[:, None] * 2654435761 + torch.arange(d)[None] * 40503 + seed * 97) % 1000003
    qd = qd + noise * (torch.sin(h.double() * 12.9898) * 43758.5453).frac()
    return torch.relu(qd.float().to(dev) @ kb.T)


def list_stats(ri, ci, block=4, near=135):
    """Locality of lists (n, .) of consecutive queries: the mean fraction of a query's selected blocks (raw and
    compressed) that the previous query selected too, and the fraction whose right neighbour block is selected."""
    blk = torch.cat([ri[:, near::block].div(block, rounding_mode="floor").masked_fill(ri[:, near::block] < 0, -1), ci], 1).long()
    n = blk.shape[0]
    nb = int(blk.max()) + 3
    m = torch.zeros(n, nb, dtype=torch.bool, device=blk.device)
    m.scatter_(1, blk.clamp(min=0), blk >= 0)
    cnt = m.sum(1).clamp(min=1).float()
    same = ((m[1:] & m[:-1]).sum(1) / cnt[1:]).mean().item() if n > 1 else float("nan")
    adj = ((m[:, 1:] & m[:, :-1]).sum(1) / cnt).mean().item()
    return same, adj


def make_lists(pos, nb, cfg, dev, kind="local", seed=1, chunk=256):
    """Lists of the queries at positions `pos` (1-D long tensor) over `nb` complete blocks -> raw_idx, cmp_idx int32."""
    ri, ci = [], []
    gs = torch.Generator(device=dev).manual_seed(seed)
    for a in range(0, len(pos), chunk):
        t = pos[a:a + chunk]
        if kind == "uniform":
            sc = torch.rand(len(t), nb, generator=gs, device=dev)
        else:
            sc = scores_local(t, nb, dev, seed)
        r_, c_ = build_indices(sc[None], t, cfg)
        ri.append(r_[0]), ci.append(c_[0])
    return torch.cat(ri).contiguous(), torch.cat(ci).contiguous()


def torch_ref(q, k, v, kc, vc, ri, ci, bias, scale, dtype=torch.float32, chunk=1024):
    """sparse.gathered_attention on the kernel's layout ([n, H, D] / [T, Hkv, D]); inputs converted to `dtype`."""
    f = lambda x: x.transpose(0, 1)[None].to(dtype)  # noqa: E731
    kk, vv, kkc, vvc = f(k), f(v), f(kc), f(vc)
    out = []
    for a in range(0, q.shape[0], chunk):
        out.append(gathered_attention(f(q[a:a + chunk]), kk, vv, kkc, vvc, ri[None, a:a + chunk], ci[None, a:a + chunk],
                                      bias, scale))
    return torch.cat(out, 2)[0].transpose(0, 1)                                    # [n, H, D]


def torch_step(q, k, v, kc, vc, ri, ci, bias, scale):
    """The attention part of hybrid_attn/decode.py:_step for the given queries: gather the listed rows (bf16),
    widen to fp32, gathered_attention on the gathered tables.  k, v, kc, vc in the decoder layout [1, Hkv, T, D]."""
    B, hkv = 1, k.shape[1]
    out = []
    for i in range(q.shape[0]):
        r, c = ri[i][None].long(), ci[i][None].long()

        def rows(x, idx):
            ii = idx.clamp(min=0)[:, None, :, None].expand(B, hkv, idx.shape[-1], D)
            return x.gather(2, ii).float()

        def local(idx):
            return torch.where(idx >= 0, torch.arange(idx.shape[-1], device=idx.device), -1)[:, None]

        if c.shape[-1]:
            kcs, vcs = rows(kc, c), rows(vc, c)
        else:
            kcs = vcs = torch.zeros(B, hkv, 1, D, device=q.device)
        att = gathered_attention(q[i].float()[None, :, None], rows(k, r), rows(v, r), kcs, vcs, local(r), local(c), bias, scale)
        out.append(att[0, :, 0].to(torch.bfloat16))
    return torch.stack(out)
