"""Device check of the two-stage block selection (cache._select_two_stage), no model, about a minute on a B200:

  * lists of the kernel path (fused.hfa_topk + fused.hfa_group_scores) against the torch path and against the
    research implementation (tests/two_stage_ref.py: the functions of experiments/hybrid_eval.py) on the same
    block keys, index queries and coarse heads;
  * device time of the selection of one prefill chunk, exact (the torch path of cache._attend_multi and the
    row-wise kernel path `_select_multi_coop`) against two-stage, per budget.

    python tests/gpu_two_stage.py [--coarse runs/coarse/c2_524k/ckpt.pt] [--blocks 32768,131072]

Random keys and queries (rounded to bf16 as the cache holds them); the coarse heads of layer --layer of the
checkpoint, or random ones.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import hfa_native  # noqa: E402,F401
from hybrid_attn.core import HybridConfig  # noqa: E402
from hybrid_attn.sparse import build_indices  # noqa: E402
from two_stage_ref import compare, reference_functions  # noqa: E402

from hfa_native import cache as C  # noqa: E402
from hfa_native.fused import Fused  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--coarse", default="")
ap.add_argument("--variant", default="16x1")
ap.add_argument("--layer", type=int, default=3)
ap.add_argument("--blocks", default="32768,131072")
ap.add_argument("--budgets", default="16384,8192,4096")
ap.add_argument("--rows", type=int, default=1024, help="queries compared with the reference")
ap.add_argument("--chunk", type=int, default=16384, help="queries of the timed selection")
args = ap.parse_args()

dev = torch.device("cuda:0")
H, HKV, D, HI, DI = 24, 2, 256, 4, 128
G, NK = (int(x) for x in args.variant.split("x"))
cfg = HybridConfig(top_blocks=512, k_raw=64, window=128, sink=4)
FU = Fused(dev)
g = torch.Generator(device=dev).manual_seed(0)
rn = lambda *s: torch.randn(*s, generator=g, device=dev)  # noqa: E731
bfr = lambda x: x.to(torch.bfloat16).float()  # noqa: E731
if args.coarse:
    hd = torch.load(args.coarse, map_location=dev)["heads"][args.layer]
    u, A = hd[args.variant + ".u"].float().contiguous(), hd[args.variant + ".A"].float().contiguous()
else:
    u, A = rn(NK, DI) * 0.3, (torch.eye(DI, device=dev).repeat(NK, 1, 1) + rn(NK, DI, DI) * 0.05).contiguous()
ns = reference_functions(dev)
print("device", torch.cuda.get_device_name(0), "heads", args.coarse or "random", flush=True)


def params(budget, fused):
    f = torch.arange(1, 33, device=dev)[None] * torch.arange(8, device=dev)[:, None] * 1e-4
    return C.LayerParams(cfg=cfg, n_heads=H, n_kv=HKV, head_dim=D, scaling=D ** -0.5,
                         k_ln_weight=torch.zeros(DI, device=dev), k_ln_eps=1e-6, cos_sin_cache=torch.cat([f.cos(), f.sin()], -1),
                         backend=None, fused=fused, topk="radix",
                         coarse=None if budget is None else {"G": G, "u": u, "A": A, "budget": budget})


def timed(fn, reps=3):
    fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return round(best * 1e3, 2)


def exact_torch(P, st, qi, n0):
    """The exact selection of cache._attend_multi (default path), without the launch."""
    nb, tq = st.nb, qi.shape[0]
    kb = st.KB[:nb]
    per_query = max(1, nb) * (qi.shape[1] + 3) * 4
    step = max(16, min(C.SEL_CHUNK, P.select_bytes // per_query))
    out = []
    for a in range(0, tq, step):
        b = min(a + step, tq)
        r_, c_ = build_indices(C._scores(qi[a:b], kb), torch.arange(n0 + a, n0 + b, device=dev), cfg)
        out.append((r_[0], c_[0]))
    return out


res = {}
for nb in (int(x) for x in args.blocks.split(",")):
    st = C.LayerCache()
    st.KB, st.nb, st.n = bfr(rn(nb, DI)), nb, nb * cfg.block
    q_cmp = bfr(rn(args.rows, HI, DI))
    q_chunk = bfr(rn(args.chunk, HI, DI))
    n0c, n0t = st.n - args.rows, st.n - args.chunk
    r = res[nb] = {}
    P0 = params(None, FU)
    r["exact_torch_ms"] = timed(lambda: exact_torch(P0, st, q_chunk, n0t))
    r["exact_rowwise_kernel_ms"] = timed(lambda: C._select_multi_coop(P0, st, q_chunk, n0t))
    for budget in (int(x) for x in args.budgets.split(",")):
        if nb // G <= budget // G:
            continue
        Pk, Pt = params(budget, FU), params(budget, None)
        st.GK, st.ng = None, 0
        rk, ck = C._select_two_stage(Pk, st, q_cmp, n0c)
        rt, ct = C._select_two_stage(Pt, st, q_cmp, n0c)
        t = torch.arange(n0c, st.n, device=dev)
        e = {"kernel_vs_reference": compare(Pk, st, q_cmp, t, rk, ck, ns, args.variant),
             "torch_vs_reference": compare(Pt, st, q_cmp, t, rt, ct, ns, args.variant),
             "kernel_vs_torch_rows_same_lists": int(((rk == rt).all(1) & (ck == ct).all(1)).sum())}
        for kn in ("groups", "rows"):                  # the two kernels of the second-stage scores
            C.TS_KERNEL = kn
            r2, c2_ = C._select_two_stage(Pk, st, q_cmp, n0c)
            e[kn + "_kernel_rows_same_lists_as_default"] = int(((rk == r2).all(1) & (ck == c2_).all(1)).sum())
            e[f"two_stage_{kn}_kernel_ms"] = timed(lambda: C._select_two_stage(Pk, st, q_chunk, n0t))
            C.PROF, C.PROF_SYNC = {}, True
            C._T[0] = time.perf_counter()
            C._select_two_stage(Pk, st, q_chunk, n0t)
            C._tick("lists")
            e[f"two_stage_{kn}_parts_ms"] = {k: round(v * 1e3, 2) for k, v in C.PROF.items()}
            C.PROF, C.PROF_SYNC = None, False
        C.TS_KERNEL = "groups"
        r[budget] = e
        print(nb, budget, json.dumps(e), flush=True)
    print(nb, json.dumps({k: v for k, v in r.items() if isinstance(k, str)}), flush=True)
    del st, q_cmp, q_chunk
    torch.cuda.empty_cache()
print(json.dumps(res, indent=1))
