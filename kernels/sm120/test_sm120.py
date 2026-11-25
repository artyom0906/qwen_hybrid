"""Correctness of hybrid_sm120 against sparse.gathered_attention in fp32 (inputs: the same bf16 values, widened).

  third_party/nvvenv/bin/python kernels/sm120/test_sm120.py

Columns: max = max over elements of |out - ref| / rms(ref of the same query and head), mean = mean |out - ref| /
mean |ref|.  Two yardsticks, same two numbers: `round(ref)` = the fp32 reference merely rounded to bf16 (the floor
for any bf16 output), `torch bf16` = gathered_attention run on the bf16 tensors.
"""
import sys

import torch

from common import HybridConfig, make_lists, pick_device, tables, torch_ref
import hybrid_sm120 as hy

dev = pick_device()
CFG = HybridConfig(top_blocks=512, k_raw=64, window=128, sink=4)
QSA = HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0)
rows, fails = [], 0


def err(out, ref):
    d = (out.float() - ref.float()).abs()
    rms = ref.float().pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-30)
    return (d / rms).max().item(), (d.mean() / ref.float().abs().mean()).item()


def case(name, q, k, v, kc, vc, ri, ci, bias, scale, warps=(1, 2, 4, 8), sel=None, tol=0.05, views=None):
    global fails
    ref = torch_ref(q, k, v, kc, vc, ri, ci, bias, scale, torch.float32)
    tb = err(torch_ref(q, k, v, kc, vc, ri, ci, bias, scale, torch.bfloat16), ref) + err(ref.to(torch.bfloat16), ref)
    sel = sel or hy.prepare(ri, ci, k.shape[0], kc.shape[0])
    kk, vv, kkc, vvc = views or (k, v, kc, vc)
    for w in warps:
        out, _ = hy.forward(q, kk, vv, kkc, vvc, sel, bias, scale, warps=w)
        torch.cuda.synchronize(dev)
        e = err(out, ref)
        bad = not torch.isfinite(out.float()).all().item() or e[0] > tol
        fails += bad
        rows.append((name, q.shape[0], sel[1][0].shape[1], w, e[0], e[1], tb[2], tb[3], tb[0], tb[1], "FAIL" if bad else "ok"))


def setup(T, H=24, Hkv=2, cfg=CFG, pos=None, kind="local", seed=0, qscale=4.0):
    pos = torch.arange(T, device=dev) if pos is None else pos
    q, k, v, kc, vc, bias = tables(T, H, Hkv, dev, seed=seed, qscale=qscale, nq=len(pos))
    nb = T // cfg.block
    ri, ci = make_lists(pos, nb, cfg, dev, kind=kind, seed=seed + 1)
    return q, k, v, kc, vc, ri, ci, bias, 256 ** -0.5


# 1. the whole sequence, locality lists and uniform-random lists
case("T=4096 all queries, local lists", *setup(4096))
case("T=4096 all queries, uniform lists", *setup(4096, kind="uniform"))
# 2. the start of a sequence: fewer than 512 candidates, most slots empty; query 0 has one live entry
case("T=1024, queries 0..599 (few candidates)", *setup(1024, pos=torch.arange(600, device=dev)))
case("T=64 (shorter than the window)", *setup(64))
# 3. T and n not multiples of anything
a = setup(1003 // 4 * 4 + 4, pos=torch.arange(1003, device=dev)[::27])
case("T=1004, 38 scattered queries", *a)
case("1 query at the end of T=8192", *setup(8192, pos=torch.tensor([8191], device=dev)))
case("5 queries, T=8192", *setup(8192, pos=torch.tensor([8187, 8188, 8189, 8190, 8191], device=dev)))
# 4. plain QSA: no compressed slots (8 empty ones in the list), kc / vc are 1-row dummies
q, k, v, kc, vc, ri, ci, bias, sc = setup(4096, cfg=QSA, pos=torch.arange(0, 4096, 7, device=dev))
assert ci.shape[1] == 0
z = torch.zeros(1, 2, 256, dtype=torch.bfloat16, device=dev)
case("plain QSA (nc=0, 8 empty cmp slots)", q, k, v, z, z, ri, ci, bias, sc)
# 5. random holes (whole 16-entry groups too), and a split that is no multiple of 8 (list built by hand)
q, k, v, kc, vc, ri, ci, bias, sc = setup(4096, pos=torch.arange(1000, 4096, 5, device=dev))
g = torch.Generator(device=dev).manual_seed(5)
ri2, ci2 = ri.clone(), ci.clone()
ri2[torch.rand(ri.shape, generator=g, device=dev) < 0.3] = -1
ci2[torch.rand(ci.shape, generator=g, device=dev) < 0.3] = -1
ri2[:, 160:260] = -1
ci2[:, 100:300] = -1
case("30 % random holes + empty groups", q, k, v, kc, vc, ri2, ci2, bias, sc)
both = torch.cat([ri2[:, :389], ci2], 1).contiguous()                              # split = 389, L = 837
end = ((both >= 0) * torch.arange(1, both.shape[1] + 1, device=dev, dtype=torch.int32)).amax(1).int().contiguous()
case("split=389, L=837 (hand-made list)", q, k, v, kc, vc, ri2[:, :389].contiguous(), ci2, bias, sc, sel=(None, (both, end, 389), None))
# 6. tables stored [Hkv, T, 256] (the decoder state), passed as transposed views; capacity larger than T
q, k, v, kc, vc, ri, ci, bias, sc = setup(2048, pos=torch.arange(1500, 2048, 3, device=dev))
store = [torch.cat([x.transpose(0, 1), torch.full_like(x.transpose(0, 1), float("nan"))], 1).contiguous() for x in (k, v, kc, vc)]
views = [s[:, :x.shape[0]].transpose(0, 1) for s, x in zip(store, (k, v, kc, vc))]
case("strided views of [Hkv, T, 256] storage", q, k, v, kc, vc, ri, ci, bias, sc, views=views)
# 7. other head counts; sharp and flat softmax; a large bias
case("H=16, Hkv=1 (rep 16)", *setup(2048, H=16, Hkv=1, pos=torch.arange(0, 2048, 5, device=dev)))
case("H=8, Hkv=4 (rep 2)", *setup(2048, H=8, Hkv=4, pos=torch.arange(0, 2048, 5, device=dev)))
case("H=3, Hkv=3 (rep 1)", *setup(2048, H=3, Hkv=3, pos=torch.arange(0, 2048, 5, device=dev)))
case("sharp softmax (q x 32)", *setup(2048, qscale=32.0, pos=torch.arange(0, 2048, 5, device=dev)))
case("flat softmax (q x 0.01)", *setup(2048, qscale=0.01, pos=torch.arange(0, 2048, 5, device=dev)))
a = list(setup(2048, pos=torch.arange(0, 2048, 5, device=dev)))
a[7] = a[7] * 20 - 30
case("bias in [-10, 10]", *a)
# 8. a long context (decode shape)
case("T=262144, 16 last queries", *setup(262144, pos=torch.arange(262144 - 16, 262144, device=dev)))

print(f"device {dev} ({torch.cuda.get_device_name(dev)})")
print(f"{'case':42s} {'n':>5s} {'L':>4s} {'W':>2s} {'max':>9s} {'mean':>9s} | round(ref) {'max':>8s} {'mean':>8s} | torch bf16 {'max':>8s} {'mean':>8s}")
last = None
for r in rows:
    print(f"{r[0] if r[0] != last else '':42s} {r[1]:5d} {r[2]:4d} {r[3]:2d} {r[4]:9.2e} {r[5]:9.2e} |            {r[6]:8.1e} {r[7]:8.1e} |            {r[8]:8.1e} {r[9]:8.1e}  {r[10]}")
    last = r[0]
print("FAILED" if fails else "all ok")
sys.exit(1 if fails else 0)
