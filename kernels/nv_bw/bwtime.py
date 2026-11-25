"""Timing-only split of the HYBRID backward (prep / main / finish launches), same inputs as nv/bench.py.
  python bwtime.py --impl DIR --T 32768,131072 --k-raw 0,64 [--local N]
--local N: every list id is taken mod N (all gathers / scatters inside N rows): memory-locality ablation, wrong maths.
One line per (T, k_raw):  T k_raw slots chunks  ms_prep ms_main ms_finish ms_total  (medians of 7)."""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--impl", default=HERE)
ap.add_argument("--T", default="32768")
ap.add_argument("--k-raw", default="64")
ap.add_argument("--local", type=int, default=0)
ap.add_argument("--tag", default="")
ap.add_argument("--sms", type=int, default=0)
args = ap.parse_args()
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.abspath(args.impl))
import cutlass  # noqa: E402
import hybrid  # noqa: E402
from cuda.bindings import driver as cuda  # noqa: E402
from hqsa.kernels import bprop_sm100_base as B  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.sparse import build_indices  # noqa: E402

H, Hkv, D = 24, 2, 256
dev = torch.device("cuda")
scale = D ** -0.5
compiled = B.compile_hyb_kernel(cutlass.BFloat16, H, Hkv, 100)
sms = torch.cuda.get_device_properties(dev).multi_processor_count
nct = args.sms or sms
med = lambda x: sorted(x)[len(x) // 2]  # noqa: E731
OFFS = (lambda e: ()) if os.path.samefile(args.impl, os.path.join(HERE, "..", "nv")) else (lambda e: (torch.zeros_like(e),))

for T in [int(x) for x in args.T.split(",")]:
    for kr in [int(x) for x in args.k_raw.split(",")]:
        cfg = HybridConfig(top_blocks=512, k_raw=kr, window=128, sink=4)
        g = torch.Generator(device="cpu").manual_seed(0)
        NB = T // cfg.block
        rnd = lambda *sh: torch.randn(*sh, generator=g).to(dev, torch.bfloat16)  # noqa: E731
        q, k, v, kc, vc = rnd(T, H, D) * 4, rnd(T, Hkv, D), rnd(T, Hkv, D), rnd(NB, Hkv, D), rnd(NB, Hkv, D)
        bias = (torch.rand(H, generator=g) + 1).to(dev)
        G = rnd(T, H, D) * 0.125
        gs = torch.Generator(device=dev).manual_seed(1)
        ri, ci = [], []
        for a in range(0, T, 256):
            t = torch.arange(a, min(a + 256, T), device=dev)
            r_, c_ = build_indices(torch.rand(1, len(t), NB, generator=gs, device=dev), t, cfg)
            ri.append(r_[0]), ci.append(c_[0])
        ri, ci = torch.cat(ri).to(torch.int32).contiguous(), torch.cat(ci).to(torch.int32).contiguous()
        if args.local:
            ri = torch.where(ri >= 0, ri % args.local, ri)
            ci = torch.where(ci >= 0, ci % args.local, ci)
        with torch.no_grad():
            sel = hybrid.prepare(ri, ci, T, NB)
            if sel[1] is None:
                print(f"{args.tag} T={T} k_raw={kr}: no compressed slots, skipped")
                continue
            both, end, split = sel[1][:3]
            npass = 1 + (len(sel[1][3][3]) if len(sel[1]) > 3 and sel[1][3] is not None else 0)
            out, st = hybrid.forward(q, k, v, kc, vc, sel, bias, scale)
            out32, lse, bf = st["out32"], st["lse"], bias.float().contiguous()
            rows, crows = k.shape[0], kc.shape[0]
            stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
            dq = torch.empty_like(q)
            dk_all = torch.empty((rows + crows, Hkv, 256), dtype=q.dtype, device=dev)
            dv_all = torch.empty_like(dk_all)
            delta = torch.empty((T, H), dtype=torch.float32, device=dev)
            dq_acc = torch.empty_like(q, dtype=torch.float32)
            dk_acc, dv_acc = torch.empty_like(dk_all, dtype=torch.float32), torch.empty_like(dk_all, dtype=torch.float32)
            dsum = torch.zeros(H, dtype=torch.float32, device=dev)
            blocks = max(1, min(sms * 8, (q.numel() // 8 + 255) // 256))
            ts = [[], [], []]
            for i in range(9):
                e = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                e[0].record()
                compiled["prep"](out32, G, delta, dq_acc, dk_acc, dv_acc, blocks, stream)
                e[1].record()
                compiled["main"](q, k, v, kc, vc, G, lse, delta, dq_acc, dk_acc, dv_acc, both, end, *OFFS(end), dsum, bf, int(split),
                                 float(scale), min(T, nct), stream)
                e[2].record()
                compiled["finish"](dq_acc, dk_acc, dv_acc, dq, dk_all, dv_all, blocks, stream)
                e[3].record()
                torch.cuda.synchronize()
                if i >= 2:
                    for j in range(3):
                        ts[j].append(e[j].elapsed_time(e[j + 1]))
            tb = []
            for i in range(9):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); hybrid.backward(G, q, k, v, kc, vc, sel, bias, scale, st); e1.record(); torch.cuda.synchronize()
                if i >= 2:
                    tb.append(e0.elapsed_time(e1))
            slots = ((end.float() + 3) // 4)
            chunks = ((slots + B.CHB - 1) // B.CHB).mean().item()
            p, m, f = med(ts[0]), med(ts[1]), med(ts[2])
            print(f"{args.tag} T={T} k_raw={kr} local={args.local} slots={slots.mean().item():.1f} chunks={chunks:.2f} "
                  f"prep={p:.3f} main={m:.3f} finish={f:.3f} total={p + m + f:.3f} sms={nct} | hybrid.backward: passes={npass} bwd={med(tb):.3f} finite={bool(torch.isfinite(dq).all())}",
                  flush=True)
        del q, k, v, kc, vc, G, out, st, out32, lse, dq, dk_all, dv_all, dq_acc, dk_acc, dv_acc, sel, both
        torch.cuda.empty_cache()
