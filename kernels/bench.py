"""Speed, accuracy and mean deviation of a built kernel against the torch reference.  Fixed harness: the
optimisation loop edits kernel.cu only.

  python bench.py build/kernel_sm_100a.so [--shape qwen|small] [--T 8192] [--k-raw 64] [--json out.json]

Prints (and writes) for the shape:
  ms_p50 / ms_p99        kernel wall time, CUDA events, 30 timed runs after 5 warm-up
  tflops                 2 * 2 * B*H*Tq*N*D / time   (score GEMM + PV GEMM over the gathered slots)
  ref_ms_p50, speedup    torch bf16 gathered_attention on the same GPU
  rel_max                max |O - ref| / max |ref|          ref = fp64 gathered_attention of the same bf16 inputs
  rel_rms                rms(O - ref) / rms(ref)
  mean_dev               mean(O - ref) / rms(ref)           signed: a systematic bias of the kernel
  ref_bf16_*             the same three numbers for the torch bf16 reference: the precision already accepted
GATE (pass): finite, rel_rms <= 2 * ref_bf16_rel_rms + 1e-3, |mean_dev| <= 1e-3.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hfa import Kernel  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.sparse import build_indices, gathered_attention  # noqa: E402

SHAPES = {  # H, Hkv, D, K_B, window, sink
    "qwen": dict(H=24, Hkv=2, D=256, top_blocks=512, window=128, sink=4),   # Qwen3.8-Flash-Next QSA layer
    "small": dict(H=6, Hkv=1, D=128, top_blocks=64, window=32, sink=4),     # kd_autoresearch student
}
ap = argparse.ArgumentParser()
ap.add_argument("so")
ap.add_argument("--shape", default="qwen", choices=SHAPES)
ap.add_argument("--B", type=int, default=1)
ap.add_argument("--T", type=int, default=8192, help="context length; queries are the last --Tq positions")
ap.add_argument("--Tq", type=int, default=2048)
ap.add_argument("--k-raw", type=int, default=64)
ap.add_argument("--json", default="")
ap.add_argument("--no-ref-timing", action="store_true")
args = ap.parse_args()

s = SHAPES[args.shape]
H, Hkv, D = s["H"], s["Hkv"], s["D"]
cfg = HybridConfig(top_blocks=s["top_blocks"], k_raw=min(args.k_raw, s["top_blocks"]), window=s["window"], sink=s["sink"])
dev = torch.device("cuda")
g = torch.Generator(device="cpu").manual_seed(0)
B, T, Tq = args.B, args.T, min(args.Tq, args.T)
NB = T // cfg.block
rnd = lambda *sh: torch.randn(*sh, generator=g).to(dev, torch.bfloat16)  # noqa: E731
q, k, v, kc, vc = rnd(B, H, Tq, D), rnd(B, Hkv, T, D), rnd(B, Hkv, T, D), rnd(B, Hkv, NB, D), rnd(B, Hkv, NB, D)
q = q * 4  # peaked attention, as with trained q/k norm gains (flat softmax would hide score errors)
bias = (torch.rand(H, generator=g) + 1).to(dev)
scale = D ** -0.5
t = torch.arange(T - Tq, T, device=dev)
ri, ci = [], []
for a in range(0, Tq, 256):
    r_, c_ = build_indices(torch.rand(B, len(t[a:a + 256]), NB, generator=g).to(dev), t[a:a + 256], cfg)
    ri.append(r_), ci.append(c_)
ri, ci = torch.cat(ri, 1), torch.cat(ci, 1)
N = ri.shape[-1] + ci.shape[-1]


def ref_chunked(dtype):
    out = []
    for a in range(0, Tq, 128):
        sl = slice(a, a + 128)
        out.append(gathered_attention(q[:, :, sl].to(dtype), k.to(dtype), v.to(dtype), kc.to(dtype), vc.to(dtype),
                                      ri[:, sl], ci[:, sl], bias.to(dtype), scale))
    return torch.cat(out, 2)


def errors(o, ref):
    o, d = o.double(), o.double() - ref
    rms = ref.square().mean().sqrt()
    return {"finite": bool(torch.isfinite(o).all()), "rel_max": (d.abs().max() / ref.abs().max()).item(),
            "rel_rms": (d.square().mean().sqrt() / rms).item(), "mean_dev": (d.mean() / rms).item()}


def timeit(fn, n=30, warm=5):
    ts = []
    for i in range(n + warm):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        if i >= warm:
            ts.append(e0.elapsed_time(e1))
    ts.sort()
    return ts[len(ts) // 2], ts[min(len(ts) - 1, int(len(ts) * 0.99))]


with torch.no_grad():
    ref = ref_chunked(torch.float64)
    ref_bf = ref_chunked(torch.bfloat16)
    kern = Kernel(os.path.abspath(args.so))
    out = kern.fwd(q, k, v, kc, vc, ri, ci, bias, scale)
    torch.cuda.synchronize()
    res = {"so": args.so, "gpu": torch.cuda.get_device_name(0), "shape": args.shape, "B": B, "T": T, "Tq": Tq,
           "k_raw": cfg.k_raw, "Nr": ri.shape[-1], "Nc": ci.shape[-1], **errors(out, ref)}
    res.update({f"ref_bf16_{k_}": v_ for k_, v_ in errors(ref_bf, ref).items() if k_ != "finite"})
    res["ms_p50"], res["ms_p99"] = timeit(lambda: kern.fwd(q, k, v, kc, vc, ri, ci, bias, scale))
    res["tflops"] = 4 * B * H * Tq * N * D / (res["ms_p50"] * 1e-3) / 1e12
    if not args.no_ref_timing:
        res["ref_ms_p50"], _ = timeit(lambda: ref_chunked(torch.bfloat16), n=5, warm=1)
        res["speedup_vs_torch"] = res["ref_ms_p50"] / res["ms_p50"]
res["gate"] = bool(res["finite"] and res["rel_rms"] <= 2 * res["ref_bf16_rel_rms"] + 1e-3 and abs(res["mean_dev"]) <= 1e-3)
for k_, v_ in res.items():
    print(f"{k_}: {v_:.6g}" if isinstance(v_, float) else f"{k_}: {v_}")
if args.json:
    json.dump(res, open(args.json, "w"), indent=1)
sys.exit(0 if res["gate"] else 1)
