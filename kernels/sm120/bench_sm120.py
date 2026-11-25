"""hybrid_sm120 against the torch path on the same GPU, same data, same lists.

  third_party/nvvenv/bin/python kernels/sm120/bench_sm120.py [--regime decode|prefill|all] [--lists local,uniform]
        [--warps 0] [--so build/<variant>_sm_120.so] [--no-torch] [--T ...] [--nq ...]

decode   nq = 1 / 4 / 16 queries at the END of a context of T = 131072 ... 1048576 tokens.  Tables are stored as the
         decoder keeps them ([Hkv, T, 256], hybrid_attn/decode.py); the kernel reads them through transposed views.
           kernel  hybrid_sm120.forward (lists already prepared: prepare() is timed separately, column `prep`)
           torch   the attention part of decode.py:_step: gather the listed rows, widen to fp32,
                   sparse.gathered_attention on the gathered tables (one query at a time, as _step does)
         `cold`: 256 MB of unrelated memory is rewritten before every timed call (L2 = 96 MB), which is what a call
         sees in a real decode step (the other layers ran in between); `warm`: the same call repeated;
         `queued`: 50 calls issued back to back, one synchronize at the end, per call -- the cost of the call inside
         a busy stream of kernels (no idle-GPU launch latency, no wake-up of the waiting host thread).
prefill  nq = 1024 ... 32768 queries; `whole`: queries 0..nq-1 of a sequence of T = nq tokens, `tail`: the last nq
         positions of a context of T = 262144.  Tables [T, Hkv, 256] (kernels/nv/hybrid.py layout).
           torch   sparse.gathered_attention on the bf16 tensors in chunks of 1024 queries (decode.py:_whole with
                   kernel=False)
Lists: build_indices on synthetic scores; `local` = common.scores_local (neighbouring queries share ~92 % of their
blocks), `uniform` = torch.rand scores (no locality: the worst case for the gathers).  ms = median wall time of a
call including torch.cuda.synchronize; tok/s = nq / that.
"""
import argparse
import os
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--regime", default="all")
ap.add_argument("--lists", default="local,uniform")
ap.add_argument("--warps", type=int, default=0, help="0 = the module's default (8 while n * Hkv <= 600, else 1)")
ap.add_argument("--so", default="")
ap.add_argument("--no-torch", action="store_true")
ap.add_argument("--T", default="131072,262144,524288,1048576")
ap.add_argument("--nq", default="1,4,16")
ap.add_argument("--pq", default="1024,4096,16384,32768")
ap.add_argument("--reps", type=int, default=30)
ap.add_argument("--thd", action="store_true", help="decode: store the tables [T, Hkv, 256] instead")
args = ap.parse_args()
if args.so:
    os.environ["HFA120_SO"] = os.path.abspath(args.so)

from common import HybridConfig, list_stats, make_lists, pick_device, tables, torch_ref, torch_step  # noqa: E402
import hybrid_sm120 as hy  # noqa: E402

dev = pick_device()
H, Hkv = hy.HEADS
CFG = HybridConfig(top_blocks=512, k_raw=64, window=128, sink=4)
SCALE = 256 ** -0.5
W = args.warps or None
flush = torch.zeros(256 << 20, dtype=torch.uint8, device=dev)
sync = lambda: torch.cuda.synchronize(dev)  # noqa: E731


def timeit(fn, reps, cold=False):
    ts = []
    for _ in range(reps):
        if cold:
            flush.add_(1)
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2] * 1e3


def queued(fn, n=50, reps=9):
    ts = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        sync()
        ts.append((time.perf_counter() - t0) / n)
    ts.sort()
    return ts[len(ts) // 2] * 1e3


def relerr(a, b):
    return ((a.float() - b.float()).abs().mean() / b.float().abs().mean()).item()


print(f"device {dev} {torch.cuda.get_device_name(dev)}; torch {torch.__version__}; so {args.so or 'default'}; warps {args.warps or 'auto'}")
if args.regime in ("decode", "all"):
    print("\n== decode: nq queries at the end of T tokens; ms per call")
    print(f"{'T':>8s} {'lists':>7s} {'nq':>3s} | {'kernel cold':>11s} {'warm':>7s} {'queued':>7s} {'tok/s cold':>10s} | {'torch cold':>10s} {'warm':>7s} {'tok/s cold':>10s} | {'speedup':>7s} {'prep ms':>7s} {'mean err':>8s}")
    for T in [int(x) for x in args.T.split(",")]:
        q, k, v, kc, vc, bias = tables(T, H, Hkv, dev, nq=16)
        if not args.thd:   # decoder storage [1, Hkv, T, D]; the kernel gets views of it
            k, v, kc, vc = (x.transpose(0, 1).contiguous() for x in (k, v, kc, vc))
            kv, vv, kcv, vcv = (x.transpose(0, 1) for x in (k, v, kc, vc))
            kt, vt, kct, vct = (x[None] for x in (k, v, kc, vc))
        else:
            kv, vv, kcv, vcv = k, v, kc, vc
            kt, vt, kct, vct = (x.transpose(0, 1)[None] for x in (k, v, kc, vc))
        for kind in args.lists.split(","):
            for nq in [int(x) for x in args.nq.split(",")]:
                pos = torch.arange(T - nq, T, device=dev)
                ri, ci = make_lists(pos, T // CFG.block, CFG, dev, kind)
                qq = q[:nq].contiguous()
                tp = timeit(lambda: hy.prepare(ri, ci, T, T // CFG.block), 10)
                sel = hy.prepare(ri, ci, T, T // CFG.block)
                f = lambda: hy.forward(qq, kv, vv, kcv, vcv, sel, bias, SCALE, warps=W)  # noqa: E731
                f()
                kc_, kw_, kq_ = timeit(f, args.reps, True), timeit(f, args.reps), queued(f)
                line = f"{T:8d} {kind:>7s} {nq:3d} | {kc_:11.4f} {kw_:7.4f} {kq_:7.4f} {nq / kc_ * 1e3:10.0f} | "
                if not args.no_torch:
                    g = lambda: torch_step(qq, kt, vt, kct, vct, ri, ci, bias, SCALE)  # noqa: E731
                    e = relerr(f()[0], g())
                    tc_, tw_ = timeit(g, max(args.reps // 3, 3), True), timeit(g, max(args.reps // 3, 3))
                    line += f"{tc_:10.3f} {tw_:7.3f} {nq / tc_ * 1e3:10.0f} | {tc_ / kc_:7.1f} {tp:7.3f} {e:8.1e}"
                print(line, flush=True)
        del q, k, v, kc, vc, kv, vv, kcv, vcv, kt, vt, kct, vct
        torch.cuda.empty_cache()

if args.regime in ("prefill", "all"):
    print("\n== prefill: nq queries per call; ms per call")
    print(f"{'case':>6s} {'T':>7s} {'lists':>7s} {'nq':>6s} {'same':>5s} | {'kernel ms':>9s} {'tok/s':>9s} {'GB/s':>6s} | {'torch ms':>9s} {'tok/s':>9s} | {'speedup':>7s} {'mean err':>8s}")
    for case in ("whole", "tail"):
        for nq in [int(x) for x in args.pq.split(",")]:
            T = nq if case == "whole" else 262144
            q, k, v, kc, vc, bias = tables(T, H, Hkv, dev, nq=nq)
            pos = torch.arange(T - nq, T, device=dev)
            for kind in args.lists.split(","):
                ri, ci = make_lists(pos, T // CFG.block, CFG, dev, kind)
                same = list_stats(ri[-512:], ci[-512:])[0]
                sel = hy.prepare(ri, ci, T, T // CFG.block)
                f = lambda: hy.forward(q, k, v, kc, vc, sel, bias, SCALE, warps=W)  # noqa: E731
                f()
                tk = timeit(f, 7, True)
                gb = (sel[1][0] >= 0).sum().item() * Hkv * 1024 / 1e9      # bytes of K + V rows the lists name
                line = f"{case:>6s} {T:7d} {kind:>7s} {nq:6d} {same:5.2f} | {tk:9.3f} {nq / tk * 1e3:9.0f} {gb / tk * 1e3:6.0f} | "
                if not args.no_torch:
                    g = lambda: torch_ref(q, k, v, kc, vc, ri, ci, bias, SCALE, torch.bfloat16)  # noqa: E731
                    o = f()[0]
                    e = relerr(o, torch_ref(q[:1024], k, v, kc, vc, ri[:1024], ci[:1024], bias, SCALE, torch.float32)) if nq <= 1024 else \
                        relerr(o[:1024], torch_ref(q[:1024], k, v, kc, vc, ri[:1024], ci[:1024], bias, SCALE, torch.float32))
                    del o
                    tt = timeit(g, 3, True)
                    line += f"{tt:9.2f} {nq / tt * 1e3:9.0f} | {tt / tk:7.1f} {e:8.1e}"
                print(line, flush=True)
                del ri, ci, sel
            del q, k, v, kc, vc
            torch.cuda.empty_cache()
