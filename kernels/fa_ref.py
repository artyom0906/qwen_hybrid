"""One-off B200 reference for the hybrid kernel (not part of the loop): what dense attention costs on the same card.

  1. dense SDPA, 2048 queries x 24 heads against T keys (T = 839 = the hybrid slot count, then the real contexts);
  2. the hybrid shape with the gather taken out: per query 12 heads x 839 pre-gathered keys (batched GEMM, cuBLAS);
  3. the gather alone (index_select of the same rows of K and V).
"""
import json
import sys

import torch
import torch.nn.functional as F

dev = torch.device("cuda")
H, Hkv, D, Tq, N = 24, 2, 256, 2048, 839
out = {"gpu": torch.cuda.get_device_name(0), "rows": []}


def timeit(fn, n=20, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return sorted(ts)[len(ts) // 2]


def row(name, ms, flop, **kw):
    r = dict(name=name, ms=ms, tflops=flop / ms / 1e9, **kw)
    out["rows"].append(r)
    print(json.dumps(r), flush=True)


q = torch.randn(1, H, Tq, D, device=dev, dtype=torch.bfloat16)
for T in (839, 2048, 8192, 32768, 131072):
    k = torch.randn(1, Hkv, T, D, device=dev, dtype=torch.bfloat16).repeat_interleave(H // Hkv, 1)
    v = torch.randn(1, Hkv, T, D, device=dev, dtype=torch.bfloat16).repeat_interleave(H // Hkv, 1)
    with torch.no_grad():
        ms = timeit(lambda: F.scaled_dot_product_attention(q, k, v))
        row(f"dense sdpa T={T}", ms, 4 * H * Tq * T * D, T=T)
        ms = timeit(lambda: torch.softmax(q @ k.transpose(-1, -2), -1) @ v)
        row(f"dense matmul+softmax T={T}", ms, 4 * H * Tq * T * D, T=T)
        ms = timeit(lambda: (q @ k.transpose(-1, -2)) )
        row(f"dense QK^T only T={T}", ms, 2 * H * Tq * T * D, T=T)
    del k, v

# hybrid shape, gather removed: [Tq, Hkv] batches of (12 heads x D) against (N keys x D)
T = 8192
K = torch.randn(Hkv, T, D, device=dev, dtype=torch.bfloat16)
V = torch.randn(Hkv, T, D, device=dev, dtype=torch.bfloat16)
idx = torch.randint(0, T, (Tq, N), device=dev)
qg = torch.randn(Tq, Hkv, H // Hkv, D, device=dev, dtype=torch.bfloat16)
with torch.no_grad():
    kg = K[:, idx].transpose(0, 1).contiguous()   # [Tq, Hkv, N, D]
    vg = V[:, idx].transpose(0, 1).contiguous()
    flop = 4 * H * Tq * N * D
    row("pre-gathered batched (12 x 839 per query), compute only", timeit(
        lambda: torch.softmax(qg @ kg.transpose(-1, -2), -1) @ vg), flop)
    row("pre-gathered QK^T only", timeit(lambda: qg @ kg.transpose(-1, -2)), flop / 2)
    row("gather K and V only (index, 3.5 GB moved)", timeit(lambda: (K[:, idx], V[:, idx])), flop,
        gbytes=2 * Hkv * Tq * N * D * 2 / 1e9)
    row("gather + compute (torch)", timeit(
        lambda: torch.softmax(qg @ K[:, idx].transpose(0, 1).transpose(-1, -2), -1) @ V[:, idx].transpose(0, 1)), flop)
json.dump(out, open(sys.argv[1], "w"), indent=1)
