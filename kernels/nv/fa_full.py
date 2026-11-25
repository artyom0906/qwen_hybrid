"""Dense causal attention (torch SDPA, bf16) on the whole sequence, same shapes as bench.py: reference for the hybrid."""
import json, sys, torch, torch.nn.functional as F
H, Hkv, D = 24, 2, 256
res = {}
def timeit(fn, n=5, warm=2):
    ts = []
    for i in range(n + warm):
        torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        if i >= warm: ts.append(e0.elapsed_time(e1))
    return sorted(ts)[len(ts) // 2]
for T in (8192, 32768, 131072):
    g = torch.Generator().manual_seed(0)
    q = (torch.randn(1, H, T, D, generator=g) * 4).to("cuda", torch.bfloat16).requires_grad_(True)
    k = torch.randn(1, Hkv, T, D, generator=g).to("cuda", torch.bfloat16).requires_grad_(True)
    v = torch.randn(1, Hkv, T, D, generator=g).to("cuda", torch.bfloat16).requires_grad_(True)
    G = torch.randn(1, H, T, D, generator=g).to("cuda", torch.bfloat16)
    f = lambda: F.scaled_dot_product_attention(q, k.repeat_interleave(H // Hkv, 1), v.repeat_interleave(H // Hkv, 1), is_causal=True)
    with torch.no_grad():
        fwd = timeit(f)
    def step():
        o = f(); torch.autograd.grad(o, (q, k, v), G)
    tot = timeit(step, n=3, warm=1)
    fl = 4 * H * D * T * (T + 1) / 2
    res[T] = {"ms_fwd": fwd, "ms_fwd_bwd": tot, "ms_bwd": tot - fwd, "tflops_fwd": fl / fwd / 1e9}
    print(T, res[T], flush=True)
    del q, k, v, G
json.dump(res, open(sys.argv[1], "w"), indent=1)
