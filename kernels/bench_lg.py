"""Same-process, same-data comparison of the CuTe forward (nv/hybrid.py or a copy) and built .so kernels.

  python bench_sc.py [--impl nv] [--T 32768] [--k-raw 64] [--no-nv] build/a_sm_100a.so build/b_sm_100a.so:thd ...

Data and index lists: exactly those of nv/bench.py (same seeds).  `:thd` = the .so was built with LAYOUT_THD
(tensors [T, heads, D], as the CuTe kernel); otherwise the tensors are permuted once to [1, heads, T, D].
Timings (ms), median over interleaved rounds:
  single   one call between two CUDA events, synchronize after each (as bench.py / nv/bench.py)
  batch    REPS calls queued back to back between two events / REPS: the host overhead of a call is hidden behind
           the previous kernel, so this is the kernel alone
CuTe rows: `nv` = lists as prepare() gives them (counts = end of the last live entry),
           `nv_full` = the same lists with counts = the full list length (the tile count our kernel_c2 runs).
"""
import argparse
import ctypes
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("so", nargs="*")
ap.add_argument("--impl", default=os.path.join(HERE, "nv"))
ap.add_argument("--T", type=int, default=32768)
ap.add_argument("--k-raw", type=int, default=64)
ap.add_argument("--no-nv", action="store_true")
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--trunc", default="", help="comma list of tile counts K: the lists cut to 128*K entries (0 = whole)")
ap.add_argument("--kvmod", default="", help="comma list of M: extra timing pass with all row ids taken modulo M (K/V stay hot)")
ap.add_argument("--bw", action="store_true", help="memcpy bandwidth probe")
args = ap.parse_args()
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.abspath(args.impl))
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
scale = D ** -0.5
gs = torch.Generator(device=dev).manual_seed(1)
ri, ci = [], []
for a in range(0, T, 256):
    t = torch.arange(a, min(a + 256, T), device=dev)
    r_, c_ = build_indices(torch.rand(1, len(t), NB, generator=gs, device=dev), t, cfg)
    ri.append(r_[0]), ci.append(c_[0])
ri32, ci32 = torch.cat(ri).to(torch.int32).contiguous(), torch.cat(ci).to(torch.int32).contiguous()
Nr, Nc = ri32.shape[1], ci32.shape[1]
biasf = bias.float().contiguous()
print(f"T {T} k_raw {cfg.k_raw} Nr {Nr} Nc {Nc} empty_raw {(ri32 < 0).float().mean().item():.4f} "
      f"empty_cmp {(ci32 < 0).float().mean().item() if Nc else 0:.4f}")


class So:
    def __init__(self, spec):
        path, _, mode = spec.partition(":")
        self.name = os.path.basename(path).replace("_sm_100a.so", "") + (":thd" if mode == "thd" else "")
        self.thd = mode == "thd"
        self.lib = ctypes.CDLL(os.path.abspath(path))
        self.lib.hfa_fwd.restype = ctypes.c_int
        self.lib.hfa_fwd.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_float] + [ctypes.c_int] * 9
        self.prof = hasattr(self.lib, "hfa_prof")
        self.profn = 24 if "kernel_sf" in path or "kernel_sg" in path or "kernel_sh" in path else 16
        if self.prof:
            self.lib.hfa_prof.restype = None
            self.lib.hfa_prof.argtypes = [ctypes.c_void_p]
        if self.thd:
            self.ten = [q, k, v, kc, vc]
        else:
            self.ten = [x.transpose(0, 1)[None].contiguous() for x in (q, k, v, kc, vc)]

    def __call__(self, r=None, c=None):
        r, c = (ri32, ci32) if r is None else (r, c)
        out = torch.empty((T, H, D) if self.thd else (1, H, T, D), dtype=torch.bfloat16, device=dev)
        rc = self.lib.hfa_fwd(*[x.data_ptr() for x in self.ten], r.data_ptr(), c.data_ptr(), biasf.data_ptr(),
                              out.data_ptr(), float(scale), 1, H, Hkv, T, T, NB, D, r.shape[1], c.shape[1])
        if rc:
            raise RuntimeError(f"hfa_fwd rc={rc}")
        return out if self.thd else out[0].transpose(0, 1)


def single(fn, n=15, warm=3):
    ts = []
    for i in range(n + warm):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        if i >= warm:
            ts.append(e0.elapsed_time(e1))
    return sorted(ts)[len(ts) // 2]


def batch(fn, reps, n=5):
    ts = []
    for i in range(n + 1):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(reps):
            fn()
        e1.record(); torch.cuda.synchronize()
        if i >= 1:
            ts.append(e0.elapsed_time(e1) / reps)
    return sorted(ts)[len(ts) // 2]


impls = {}
with torch.no_grad():
    ref = None
    if not args.no_nv:
        import hybrid  # noqa: E402
        sel = hybrid.prepare(ri32, ci32, T, NB)
        if sel[1] is not None:
            both, end, split = sel[1]
            full = torch.full_like(end, both.shape[1])
            sel_full = (None, (both, full, split), None)
            tiles = ((end + 127) // 128).clamp(min=1).float().mean().item()
            print(f"nv lists: len {both.shape[1]} split {split} mean_count {end.float().mean().item():.1f} "
                  f"mean_tiles {tiles:.4f} full_tiles {(both.shape[1] + 127) // 128} "
                  f"queries_short {(end < both.shape[1]).float().mean().item():.4f}")
            impls["nv"] = lambda: hybrid.forward(q, k, v, kc, vc, sel, bias, scale)[0]
            impls["nv_full"] = lambda: hybrid.forward(q, k, v, kc, vc, sel_full, bias, scale)[0]
        else:
            impls["nv"] = lambda: hybrid.forward(q, k, v, kc, vc, sel, bias, scale)[0]
        ref = impls["nv"]().float()
        torch.cuda.synchronize()
    for spec in args.so:
        s = So(spec)
        impls[s.name] = s
    for name, fn in impls.items():
        o = fn().float()
        torch.cuda.synchronize()
        if ref is None:
            ref = o
        d = o - ref
        print(f"check {name}: finite {bool(torch.isfinite(o).all())} rel_rms_vs_first "
              f"{(d.square().mean().sqrt() / ref.square().mean().sqrt()).item():.3e}")
        del o, d
    res = {n: ([], []) for n in impls}
    for r in range(args.rounds):
        for name, fn in impls.items():
            res[name][0].append(single(fn))
            res[name][1].append(batch(fn, args.reps))
    med = lambda x: sorted(x)[len(x) // 2]  # noqa: E731
    for name in impls:
        s_, b_ = res[name]
        print(f"time {name:28s} single {med(s_):.4f}  batch {med(b_):.4f}   (single rounds {' '.join(f'{x:.3f}' for x in s_)}"
              f" | batch rounds {' '.join(f'{x:.3f}' for x in b_)})")

    for M in [int(x) for x in args.kvmod.split(",") if x]:
        rm = torch.where(ri32 >= 0, ri32 % M, ri32).contiguous()
        cm = torch.where(ci32 >= 0, ci32 % M, ci32).contiguous()
        fns = {}
        if not args.no_nv:
            selm = hybrid.prepare(rm, cm, T, NB)
            fns["nv"] = lambda: hybrid.forward(q, k, v, kc, vc, selm, bias, scale)[0]
        for name, f in impls.items():
            if isinstance(f, So):
                fns[name] = (lambda f=f: f(rm, cm))
        line = f"kvmod M={M} |"
        for name, fn in fns.items():
            fn(); torch.cuda.synchronize()
            line += f" {name} {med([batch(fn, args.reps) for _ in range(3)]):.4f} |"
        print(line)
        del rm, cm
    if args.bw:
        x = torch.empty(4 << 30, dtype=torch.uint8, device=dev).fill_(1)
        y = torch.empty_like(x)
        tb = med([batch(lambda: y.copy_(x), 3) for _ in range(3)])
        print(f"bw memcpy 4 GiB: {tb:.3f} ms -> read+write {2 * 4.294967296 / tb:.2f} TB/s")
        del x, y

    # ---- identical lists in both kernels, cut to K tiles: entry j of the CuTe list == entry j of ours
    if args.trunc and not args.no_nv and sel[1] is not None:
        sos = [f for f in impls.values() if isinstance(f, So)]
        for K in [int(x) for x in args.trunc.split(",")]:
            cut = both.clone()
            if K:
                cut[:, 128 * K:] = -1
            endk = ((cut >= 0) * torch.arange(1, cut.shape[1] + 1, dtype=torch.int32, device=dev)).amax(1).to(torch.int32).contiguous()
            selk = (None, (cut, endk, split), None)
            rk, ck = cut[:, :split].contiguous(), cut[:, split:].contiguous()
            fns = {"nv": lambda: hybrid.forward(q, k, v, kc, vc, selk, bias, scale)[0]}
            for f in sos:
                fns[f.name] = (lambda f=f: f(rk, ck))
            refk = fns["nv"]().float()
            line = f"trunc K={K} mean_tiles {((endk + 127) // 128).clamp(min=1).float().mean().item():.3f} |"
            for name, fn in fns.items():
                o = fn().float(); torch.cuda.synchronize()
                dd = ((o - refk).square().mean().sqrt() / refk.square().mean().sqrt()).item()
                tb = med([batch(fn, args.reps) for _ in range(2)])
                line += f" {name} {tb:.4f} (d {dd:.1e}) |"
                del o
            print(line)
            for f in sos:
                if not f.prof:
                    continue
                wall = med([batch(lambda: f(rk, ck), args.reps) for _ in range(2)])
                P = torch.zeros(T * Hkv, f.profn, dtype=torch.int64, device=dev)
                for _ in range(3):
                    f.lib.hfa_prof(P.data_ptr()); f(rk, ck); torch.cuda.synchronize(); f.lib.hfa_prof(None)
                Pd = P.double()
                life_c, life_ns = Pd[:, 13] - Pd[:, 0], Pd[:, 14] - Pd[:, 1]
                nspc = (life_ns.sum() / life_c.sum()).item()
                names = ["entry", "gt", "sync", "K0issued", "alloc", "q_full", "QK0issued", "s_full0", "p_full0", "s_fullL",
                         "vdoneL", "stored", "release", "dealloc", "gt", "gath_end", "sm_scan", "sm_bar1", "mma_bar1", "Qissued",
                         "ga_bar1", "", "", ""]
                order = [2, 16, 17, 3, 20, 4, 18, 19, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15] if f.profn == 24 else [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15]
                d = {i: ((Pd[:, i] - Pd[:, 0]).mean().item() * nspc, (Pd[:, i] - Pd[:, 0]).median().item() * nspc) for i in order}
                sms = torch.cuda.get_device_properties(0).multi_processor_count
                span = (P[:, 14].max() - P[:, 1].min()).item() * 1e-6
                print(f"prof {f.name} K={K}: ns/cycle {nspc:.4f} wall {wall:.4f} ms, span {span:.4f} ms, CTA life mean {life_ns.mean().item():.0f} ns "
                      f"(median {life_ns.median().item():.0f}), sum(life)/SMs {life_ns.sum().item() / sms * 1e-6:.4f} ms on {sms} SMs")
                print("prof   mean ns since entry: " + "  ".join(f"{names[i]} {d[i][0]:.0f}" for i in order))
                print("prof median ns since entry: " + "  ".join(f"{names[i]} {d[i][1]:.0f}" for i in order))
