"""GPU check of hfa_native.expert_cache without the model (one card, ~4 GiB of pinned host memory).

    python tests/expert_cache_gpu.py [experts, default 512]

  book    the xc_book kernel against RefLRU on drifting id streams (slot ids, counters), 10 and 40 ids per call
  copy    after every call the pool rows of the returned slots equal the host rows of the routed experts (bytes),
          sources are UVA views of pinned host memory, shaped like one layer of Qwen3.8-Flash-Next
  graph   the same inside a captured CUDA graph (ids rewritten between replays)
  moe     vLLM's CUTLASS NVFP4 MoE on all experts with the routed ids vs on the pool with the slot ids: bitwise
  time    microseconds per call with 0 / 1 / 10 experts to load, against reading 10 experts through the view
"""
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import vllm.platforms as platforms  # noqa: E402

if not platforms.current_platform.device_type:      # host with broken NVML
    from vllm.platforms.cuda import CudaPlatform

    platforms._current_platform = CudaPlatform()
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor  # noqa: E402

from hfa_native import expert_cache as X  # noqa: E402

E = int(sys.argv[1]) if len(sys.argv) > 1 else 512
dev = torch.device("cuda:0")
g = torch.Generator().manual_seed(0)
SHAPES = [((1280, 1280), torch.uint8), ((2560, 320), torch.uint8), ((1280, 160), torch.uint8),
          ((2560, 40), torch.uint8), ((), torch.float32), ((), torch.float32), ((3,), torch.uint8)]
host, views = [], []
for shp, dt in SHAPES:
    h = torch.empty((E, *shp), dtype=dt, pin_memory=True)
    if dt == torch.uint8:
        h.random_(0, 256, generator=g)
    else:
        h.copy_(torch.rand(h.shape, generator=g) + 0.5)
    host.append(h)
    views.append(get_accelerator_view_from_cpu_tensor(h))
print("sources", [tuple(v.shape) for v in views], "bytes per expert", sum(v[0].numel() * v.element_size() for v in views),
      flush=True)
ok = True


def stream(rng, n, steps, hot=40, p_hot=0.8, drift=0.02):
    pop = rng.sample(range(E), hot)
    for _ in range(steps):
        if rng.random() < drift:
            pop[rng.randrange(hot)] = rng.randrange(E)
        ids = []
        for _tok in range(n // 10):
            tok = set()
            while len(tok) < 10:
                tok.add(rng.choice(pop) if rng.random() < p_hot else rng.randrange(E))
            ids += sorted(tok, key=lambda _: rng.random())
        yield ids


def rows_equal(pool, slots, ids):
    for s, p in zip(pool.sources, pool.pools):
        a, b = p[slots.long()].reshape(len(ids), -1), s[ids.long()].reshape(len(ids), -1)
        if a.dtype.is_floating_point:
            a, b = a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        if not bool((a == b).all()):
            return False
    return True


for C, n, steps in ((20, 10, 400), (64, 10, 600), (128, 10, 600), (128, 40, 300), (256, 10, 300), (500, 40, 100)):
    if C >= E:
        continue
    pool, ref, rng = X.ExpertPool(views, C), X.RefLRU(E, C), random.Random(C + n)
    bad_ids = bad_rows = 0
    for i, ids in enumerate(stream(rng, n, steps)):
        if i == 5:
            ids = ids[:3] + [-1] + ids[4:]                                 # an id the kernel must pass through
        t = torch.tensor(ids, device=dev).view(n // 10, 10)
        out = pool.remap(t)
        want, _ = ref.step(ids)
        bad_ids += out.flatten().tolist() != want
        keep = t.flatten() >= 0
        bad_rows += not rows_equal(pool, out.flatten()[keep], t.flatten()[keep])
    cnt, v = pool.counters(), pool.verify()
    good = (bad_ids == 0 and bad_rows == 0 and v["maps_ok"] and v["mismatching_slot_tensors"] == 0
            and (cnt["hits"], cnt["misses"], cnt["loads"]) == (ref.hits, ref.misses, ref.loads))
    ok &= good
    print(f"book/copy C={C} n={n} steps={steps}: {'OK' if good else 'FAIL'} bad_ids={bad_ids} bad_rows={bad_rows} "
          f"hit_rate={cnt['hits'] / (cnt['hits'] + cnt['misses']):.3f} loads={cnt['loads']} verify={v}", flush=True)
    del pool

# ---- inside a captured graph
pool, ref, rng = X.ExpertPool(views, 64), X.RefLRU(E, 64), random.Random(7)
ids_in = torch.zeros(1, 10, dtype=torch.int64, device=dev)
out_keep = torch.zeros(1, 10, dtype=torch.int32, device=dev)
first = list(range(10))
ids_in.copy_(torch.tensor(first, device=dev).view(1, 10))
out_keep.copy_(pool.remap(ids_in))                # warm-up outside the graph, like vLLM's eager runs
ref.step(first)
torch.cuda.synchronize()
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    out_keep.copy_(pool.remap(ids_in))
ref.step(first)                                   # the capture ran the kernels once
bad = 0
for ids in stream(rng, 10, 400):
    ids_in.copy_(torch.tensor(ids, device=dev).view(1, 10))
    graph.replay()
    want, _ = ref.step(ids)
    bad += out_keep.flatten().tolist() != want or not rows_equal(pool, out_keep.flatten(), ids_in.flatten())
v = pool.verify()
good = bad == 0 and v["maps_ok"] and v["mismatching_slot_tensors"] == 0
ok &= good
print(f"graph C=64: {'OK' if good else 'FAIL'} bad={bad} verify={v} counters={pool.counters()}", flush=True)
del pool, graph

# ---- vLLM's CUTLASS NVFP4 MoE: all experts + routed ids vs pool + slot ids
try:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import run_cutlass_moe_fp4

    K_, N_, TOP = 2560, 640, 10
    f8 = torch.float8_e4m3fn
    gw = torch.Generator().manual_seed(1)
    hw1 = torch.randint(0, 256, (E, 2 * N_, K_ // 2), dtype=torch.uint8, generator=gw).pin_memory()
    hw2 = torch.randint(0, 256, (E, K_, N_ // 2), dtype=torch.uint8, generator=gw).pin_memory()
    hs1 = (torch.rand(E, 2 * N_, K_ // 16, generator=gw) * 0.5 + 0.25).to(f8).pin_memory()
    hs2 = (torch.rand(E, K_, N_ // 16, generator=gw) * 0.5 + 0.25).to(f8).pin_memory()
    ha1 = (torch.rand(E, generator=gw) * 1e-3 + 1e-3).pin_memory()
    ha2 = (torch.rand(E, generator=gw) * 1e-3 + 1e-3).pin_memory()
    hg1 = (torch.rand(E, generator=gw) * 50 + 50).pin_memory()
    hg2 = (torch.rand(E, generator=gw) * 50 + 50).pin_memory()
    full = [get_accelerator_view_from_cpu_tensor(x) for x in (hw1, hw2, hs1, hs2, ha1, ha2, hg1, hg2)]
    pool = X.ExpertPool(full, 64)

    def moe(ts, ids, a, w, e):
        m = a.shape[0]
        out = torch.empty(m, K_, dtype=a.dtype, device=dev)
        ws13 = torch.empty(m * TOP, max(2 * N_, K_), dtype=a.dtype, device=dev)
        ws2 = torch.empty(m * TOP, N_, dtype=a.dtype, device=dev)
        run_cutlass_moe_fp4(output=out, a=a.clone(), a1_gscale=ts[6], w1_fp4=ts[0], w1_blockscale=ts[2], w1_alphas=ts[4],
                            a2_gscale=ts[7], w2_fp4=ts[1], w2_blockscale=ts[3], w2_alphas=ts[5], topk_weights=w,
                            topk_ids=ids, activation=MoEActivation.SILU, workspace13=ws13, workspace2=ws2, m=m, n=N_,
                            k=K_, e=e, device=dev)
        return out

    rng, diff, finite, nz = random.Random(3), 0, True, 0
    for m in (1, 1, 1, 2, 4, 1, 1, 1):
        for ids in stream(rng, 10 * m, 12):
            t = torch.tensor(ids, device=dev, dtype=torch.int32).view(m, 10)
            a = torch.randn(m, K_, generator=g).to(dev, torch.bfloat16)
            w = torch.softmax(torch.randn(m, TOP, generator=g), -1).to(dev)
            ref_out = moe(full, t, a, w, E)
            got = moe(pool.pools, pool.remap(t), a, w, pool.C)
            diff += int((ref_out.view(torch.int16) != got.view(torch.int16)).sum())
            finite &= bool(torch.isfinite(ref_out.float()).all())
            nz += int((ref_out != 0).sum())
    good = diff == 0 and nz > 0
    ok &= good
    print(f"moe (vLLM CUTLASS NVFP4, 96 calls of 1-4 tokens): {'OK' if good else 'FAIL'} differing_values={diff} "
          f"finite={finite} nonzero={nz} hit_rate={pool.counters()}", flush=True)
    del pool, full
except Exception as exc:  # noqa: BLE001
    import traceback

    ok = False
    print("moe: NOT RUN", repr(exc), flush=True)
    traceback.print_exc()

# ---- time
for C in (64, 128, 256):
    if C >= E:
        continue
    pool = X.ExpertPool(views, C)
    base = torch.arange(10, device=dev).view(1, 10)
    pool.remap(base)
    res = {}
    for loads in (0, 1, 10):
        seqs = [torch.cat([base.flatten()[loads:],                 # `loads` experts that are not resident, every call
                           (torch.arange(loads, device=dev) + i * loads) % (E - 10) + 10]).view(1, 10) for i in range(200)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(200):
            pool.remap(seqs[i])
        torch.cuda.synchronize()
        res[f"{loads}_loads_us"] = round((time.perf_counter() - t0) / 200 * 1e6, 1)
    print(f"time C={C}: {res}", flush=True)
    del pool
big = views[0]
ts = []
for rep in range(40):
    idx = torch.randperm(E, generator=g)[:10].to(dev)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    acc = sum(v[idx].to(torch.int32).sum() for v in views[:4])
    torch.cuda.synchronize()
    ts.append(time.perf_counter() - t0)
print(f"time: gather + sum of 10 experts through the host view: {sorted(ts)[len(ts) // 4] * 1e6:.0f} us", flush=True)
print("ALL OK" if ok else "SOME FAILED", flush=True)
