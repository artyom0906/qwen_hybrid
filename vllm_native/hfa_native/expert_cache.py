"""On-GPU cache of routed MoE experts whose weights vLLM keeps in host memory (`--cpu-offload-gb N
--cpu-offload-params experts`, model_executor/offloader/uva.py: the kernels get CUDA views of pinned host memory and
every decode step reads its routed experts over PCIe).

Per offloaded MoE layer: a pool of C expert slots on the card for every tensor the MoE kernel indexes by expert id
(packed weights w13 / w2, their block scales, the per-expert alphas and activation scales), and two small kernels
(NVRTC through cuda.core, like fused.py) in front of the stock MoE kernel:

  xc_book   one block.  Takes the routed ids of the call, marks the resident ones as used, gives every missing
            expert the least recently used slot (ranked on the card, no host round trip), writes the remapped ids
            and the list of (expert, slot) copies
  xc_copy   fixed grid.  Copies the listed experts from the host view into their slots; blocks without a job return

The stock kernel then runs on the pool with the remapped ids (same code, same weights, `num_experts` = C).  Nothing
is read back, so the whole thing is captured into vLLM's FULL decode graph like any other kernel.  Calls with more
than HFA_EXPERT_CACHE_MAXTOK tokens (prefill chunks touch nearly all experts) keep using the host views, untouched.

    HFA_EXPERT_CACHE=<slots per layer>   0 / unset: off (nothing is patched)
    HFA_EXPERT_CACHE_MAXTOK=<n>          calls of up to n tokens go through the cache (default 4)
    HFA_EXPERT_CACHE_ALL=1               also layers whose experts are on the card (tests: no benefit there)

`install()` patches `RoutedExperts.forward_modular` once per process; a layer gets its pool on its first forward
(after vLLM has loaded and packed the weights; that first forward is vLLM's profile run, so the pools are part of
the memory vLLM measures).  It is independent of the attention of this project and works with the stock model classes.

Supported experts classes: vLLM's CUTLASS NVFP4 (`CutlassExpertsFp4`, what the B200 runs select with offloading)
and FlashInfer CUTLASS (`FlashInferExperts`, what sm_120 selects).  Others are left alone with a warning.
"""
from __future__ import annotations

import copy
import dataclasses
import logging
import os

log = logging.getLogger("hfa_native.expert_cache")

MAX_IDS = 64          # routed ids of one cached call (tokens * top_k)
MAX_SLOTS = 1024      # one thread of xc_book per slot
MAX_REGIONS = 16
CHUNK = 32768         # bytes one block of xc_copy moves
COPY_THREADS = 256
SUPPORTED = ("CutlassExpertsFp4", "FlashInferExperts")

SRC = r"""
struct alignas(16) xc_w16 { unsigned long long a, b; };

// ctr: [0] tick  [1] routed ids found resident  [2] routed ids not resident  [3] experts loaded
// jobs: [0] number of copies of this call, then (expert, slot) pairs
extern "C" __global__ void xc_book(
    const int* ids, int* out, int n, int E, int C,
    int* e2s, int* s2e, long long* stamp, long long* ctr, int* jobs)
{
    __shared__ long long st[1024];
    __shared__ int miss[64];
    __shared__ int m_sh;
    __shared__ long long tick_sh;
    const int t = threadIdx.x;
    if (t < C) st[t] = stamp[t];
    __syncthreads();
    if (t == 0) {
        const long long tick = ctr[0] + 1;
        int m = 0, hit = 0, mis = 0;
        for (int i = 0; i < n; i++) {
            const int e = ids[i];
            if (e < 0 || e >= E) continue;
            const int s = e2s[e];
            if (s >= 0) { st[s] = tick; stamp[s] = tick; hit++; }
            else {
                mis++;
                bool dup = false;
                for (int j = 0; j < m; j++) dup = dup || (miss[j] == e);
                if (!dup) miss[m++] = e;
            }
        }
        ctr[0] = tick; ctr[1] += hit; ctr[2] += mis; ctr[3] += m;
        jobs[0] = m;
        m_sh = m; tick_sh = tick;
    }
    __syncthreads();
    const int m = m_sh;
    if (m > 0 && t < C) {
        const long long my = st[t];
        if (my < tick_sh) {                       // slots used by this call are never evicted
            int rank = 0;
            for (int u = 0; u < C; u++) { const long long o = st[u]; rank += (o < my || (o == my && u < t)) ? 1 : 0; }
            if (rank < m) {
                const int e = miss[rank];
                const int old = s2e[t];
                if (old >= 0) e2s[old] = -1;
                s2e[t] = e; e2s[e] = t; stamp[t] = tick_sh;
                jobs[1 + 2 * rank] = e; jobs[2 + 2 * rank] = t;
            }
        }
    }
    __syncthreads();
    if (t < n) {
        const int e = ids[t];
        out[t] = (e < 0 || e >= E) ? e : ((volatile int*)e2s)[e];
    }
}

// tab: per region 5 values: source base, pool base, bytes per expert, first chunk of the region, copy unit (16/4/1)
// grid = maxjobs * T blocks, T = chunks of one expert over all regions
extern "C" __global__ void xc_copy(const int* jobs, const long long* tab, int T, int R, int CH)
{
    const int job = blockIdx.x / T;
    if (job >= jobs[0]) return;
    const int c = blockIdx.x % T;
    const long long e = jobs[1 + 2 * job], s = jobs[2 + 2 * job];
    int r = 0;
    while (r + 1 < R && c >= tab[5 * (r + 1) + 3]) r++;
    const long long stride = tab[5 * r + 2];
    const long long off = (long long)(c - tab[5 * r + 3]) * CH;
    long long len = stride - off;
    if (len > CH) len = CH;
    const char* src = (const char*)tab[5 * r + 0] + e * stride + off;
    char* dst = (char*)tab[5 * r + 1] + s * stride + off;
    const int unit = (int)tab[5 * r + 4];
    if (unit == 16) {
        const xc_w16* a = (const xc_w16*)src; xc_w16* b = (xc_w16*)dst;
        const int k = (int)(len >> 4);
        for (int i = threadIdx.x; i < k; i += blockDim.x) b[i] = a[i];
    } else if (unit == 4) {
        const unsigned* a = (const unsigned*)src; unsigned* b = (unsigned*)dst;
        const int k = (int)(len >> 2);
        for (int i = threadIdx.x; i < k; i += blockDim.x) b[i] = a[i];
    } else {
        for (int i = threadIdx.x; i < (int)len; i += blockDim.x) dst[i] = src[i];
    }
}
"""


class RefLRU:
    """The bookkeeping of xc_book in Python (tests; no torch needed)."""

    def __init__(self, num_experts: int, slots: int):
        self.E, self.C = num_experts, slots
        self.e2s = [-1] * num_experts
        self.s2e = [-1] * slots
        self.stamp = [0] * slots
        self.tick = self.hits = self.misses = self.loads = 0

    def step(self, ids):
        self.tick += 1
        st = list(self.stamp)
        miss = []
        for e in ids:
            if e < 0 or e >= self.E:
                continue
            s = self.e2s[e]
            if s >= 0:
                st[s] = self.stamp[s] = self.tick
                self.hits += 1
            else:
                self.misses += 1
                if e not in miss:
                    miss.append(e)
        self.loads += len(miss)
        jobs = []
        order = sorted((t for t in range(self.C) if st[t] < self.tick), key=lambda t: (st[t], t))
        # rank among ALL slots == position in `order`: the slots used by this call hold the largest stamp
        for rank, e in enumerate(miss):
            t = order[rank]
            old = self.s2e[t]
            if old >= 0:
                self.e2s[old] = -1
            self.s2e[t], self.e2s[e], self.stamp[t] = e, t, self.tick
            jobs.append((e, t))
        return [e if (e < 0 or e >= self.E) else self.e2s[e] for e in ids], jobs


class Kernels:
    """The two compiled kernels of one device."""

    _by_dev: dict = {}

    @classmethod
    def get(cls, device):
        k = cls._by_dev.get(device.index or 0)
        if k is None:
            k = cls._by_dev[device.index or 0] = cls(device)
        return k

    def __init__(self, device):
        import numpy as np
        from cuda.core import Device, LaunchConfig, Program, ProgramOptions, launch

        self.device = device
        self._dev = Device(device.index or 0)
        self._dev.set_current()
        mod = Program(SRC, code_type="c++", options=ProgramOptions(std="c++17")).compile("cubin")
        self.k_book, self.k_copy = mod.get_kernel("xc_book"), mod.get_kernel("xc_copy")
        self.launch, self._Cfg, self.i32 = launch, LaunchConfig, np.int32
        self._streams: dict = {}
        self._cfgs: dict = {}

    def stream(self):
        import torch

        ts = torch.cuda.current_stream(self.device)
        s = self._streams.get(ts.cuda_stream)
        if s is None:
            s = self._streams[ts.cuda_stream] = self._dev.create_stream(ts)
        return s

    def cfg(self, grid: int, block: int):
        c = self._cfgs.get((grid, block))
        if c is None:
            c = self._cfgs[(grid, block)] = self._Cfg(grid=grid, block=block)
        return c


class ExpertPool:
    """Slots, bookkeeping state and the pooled twins of a set of per-expert tensors (first dimension = expert)."""

    def __init__(self, sources: list, slots: int, name: str = ""):
        import torch

        src0 = sources[0]
        self.E, self.C, self.name = int(src0.shape[0]), int(slots), name
        self.device = dev = src0.device
        if not 0 < self.C <= MAX_SLOTS:
            raise ValueError(f"expert cache: slots must be in 1..{MAX_SLOTS}")
        if len(sources) > MAX_REGIONS:
            raise ValueError(f"expert cache: {len(sources)} per-expert tensors, at most {MAX_REGIONS}")
        self.K = Kernels.get(dev)
        self.sources = sources
        self.pools = []
        tab, chunk0 = [], 0
        for s in sources:
            assert s.is_contiguous() and int(s.shape[0]) == self.E
            p = torch.zeros((self.C, *s.shape[1:]), dtype=s.dtype, device=dev)
            stride = s[0].numel() * s.element_size()
            unit = 16 if stride % 16 == 0 else 4 if stride % 4 == 0 else 1
            while unit > 1 and (s.data_ptr() % unit or p.data_ptr() % unit):
                unit = 4 if unit == 16 else 1
            tab += [s.data_ptr(), p.data_ptr(), stride, chunk0, unit]
            chunk0 += -(-stride // CHUNK)
            self.pools.append(p)
        self.T, self.R = chunk0, len(sources)
        self.tab = torch.tensor(tab, dtype=torch.int64, device=dev)
        self.e2s = torch.full((self.E,), -1, dtype=torch.int32, device=dev)
        self.s2e = torch.full((self.C,), -1, dtype=torch.int32, device=dev)
        self.stamp = torch.zeros(self.C, dtype=torch.int64, device=dev)
        self.ctr = torch.zeros(4, dtype=torch.int64, device=dev)
        self.jobs = torch.zeros(1 + 2 * MAX_IDS, dtype=torch.int32, device=dev)
        self.block = min(MAX_SLOTS, max(64, -(-self.C // 32) * 32))
        self.bytes_per_expert = sum(s[0].numel() * s.element_size() for s in sources)
        self.pool_bytes = self.bytes_per_expert * self.C

    def pool_of(self, src):
        for s, p in zip(self.sources, self.pools):
            if s is src or (s.data_ptr() == src.data_ptr() and s.shape == src.shape):
                return p
        return None

    def remap(self, ids):
        """ids: integer tensor of routed expert ids (any shape, at most MAX_IDS and at most C values).  Returns
        int32 slot ids of the same shape; when this returns, the copies are enqueued on the current stream."""
        import torch

        K = self.K
        i32 = ids.to(torch.int32).contiguous()
        n = i32.numel()
        assert n <= MAX_IDS and n <= self.C
        out = torch.empty_like(i32)
        s = K.stream()
        K.launch(s, K.cfg(1, self.block), K.k_book, i32.data_ptr(), out.data_ptr(), K.i32(n), K.i32(self.E),
                 K.i32(self.C), self.e2s.data_ptr(), self.s2e.data_ptr(), self.stamp.data_ptr(), self.ctr.data_ptr(),
                 self.jobs.data_ptr())
        K.launch(s, K.cfg(n * self.T, COPY_THREADS), K.k_copy, self.jobs.data_ptr(), self.tab.data_ptr(),
                 K.i32(self.T), K.i32(self.R), K.i32(CHUNK))
        return out

    def counters(self) -> dict:
        t, h, m, ld = (int(x) for x in self.ctr.tolist())
        return {"calls": t, "hits": h, "misses": m, "loads": ld}

    def reset_counters(self) -> None:
        import torch

        with torch.inference_mode():       # the state is created inside vLLM's forward: inference tensors
            self.ctr[1:].zero_()

    def verify(self) -> dict:
        """Every occupied slot holds exactly the bytes of its expert, and the two maps agree (synchronises)."""
        import torch

        s2e = self.s2e.tolist()
        e2s = self.e2s.tolist()
        used = [(t, e) for t, e in enumerate(s2e) if e >= 0]
        maps_ok = all(e2s[e] == t for t, e in used) and sum(1 for x in e2s if x >= 0) == len(used)
        bad = 0
        if used:
            ts = torch.tensor([t for t, _ in used], device=self.device)
            es = torch.tensor([e for _, e in used], device=self.device)
            for s, p in zip(self.sources, self.pools):
                a, b = p[ts].reshape(len(used), -1), s[es].reshape(len(used), -1)
                if a.dtype.is_floating_point:      # compare bytes, not values
                    a, b = a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
                bad += int((a != b).any(dim=1).sum())
        return {"occupied": len(used), "maps_ok": maps_ok, "mismatching_slot_tensors": bad}


class LayerCache:
    """The cache of one MoE layer: pool + the twin of the layer's experts object that reads the pool."""

    def __init__(self, layer, experts, slots: int, max_tokens: int):
        import torch

        w1, w2 = layer.w13_weight, layer.w2_weight
        E = int(w1.shape[0])
        self.layer_name = getattr(layer, "layer_name", "?")
        self.top_k = int(getattr(layer, "top_k", 0) or 0)

        def per_expert(x) -> bool:
            return isinstance(x, torch.Tensor) and x.dim() >= 1 and int(x.shape[0]) == E and x.is_cuda

        sources: list = []

        def add(x):
            if not any(s is x for s in sources):
                sources.append(x.data if isinstance(x, torch.nn.Parameter) else x)
                keys.append(x)
            return x

        keys: list = []
        add(w1), add(w2)
        qc = experts.quant_config
        descs = {}
        for f in ("_a1", "_a2", "_w1", "_w2"):
            d = getattr(qc, f)
            for g in ("scale", "alpha_or_gscale", "zp", "bias"):
                if per_expert(getattr(d, g)):
                    add(getattr(d, g))
            descs[f] = d
        attrs = [k for k, v in vars(experts).items() if per_expert(v)]
        for k in attrs:
            add(getattr(experts, k))
        self.pool = ExpertPool(sources, slots, self.layer_name)

        def pooled(x):
            for k, p in zip(keys, self.pool.pools):
                if k is x:
                    return p
            return x

        twin = copy.copy(experts)
        twin.__dict__.pop("apply", None)
        twin.quant_config = dataclasses.replace(qc, **{
            f: dataclasses.replace(d, **{g: pooled(getattr(d, g)) for g in ("scale", "alpha_or_gscale", "zp", "bias")})
            for f, d in descs.items()})
        for k in attrs:
            setattr(twin, k, pooled(getattr(experts, k)))
        self.twin, self.experts = twin, experts
        self.pool_w1, self.pool_w2 = pooled(w1), pooled(w2)
        self.max_tokens = max_tokens
        self.calls = {"cached": 0, "bypass": 0}      # Python calls: eager runs and graph captures, not replays
        self.tensors = [f"{tuple(s.shape)} {str(s.dtype).replace('torch.', '')}" for s in sources]
        cls_apply, orig_apply, pool, calls = type(experts).apply, experts.apply, self.pool, self.calls

        def apply(*args, **kw):
            ids = kw.get("topk_ids")
            if (args or ids is None or kw.get("expert_map") is not None or ids.shape[0] > max_tokens
                    or ids.numel() > min(MAX_IDS, pool.C)):
                calls["bypass"] += 1
                return orig_apply(*args, **kw)
            calls["cached"] += 1
            kw["topk_ids"] = pool.remap(ids)
            kw["w1"], kw["w2"] = self.pool_w1, self.pool_w2
            return cls_apply(twin, **kw)

        self._orig_apply = orig_apply
        experts.apply = apply

    def remove(self) -> None:
        self.experts.__dict__.pop("apply", None)

    def describe(self) -> dict:
        return {"layer": self.layer_name, "slots": self.pool.C, "experts": self.pool.E,
                "pool_bytes": self.pool.pool_bytes, "tensors": self.tensors, **self.pool.counters(), **self.calls}


CACHES: list[LayerCache] = []
INFO: dict = {"installed": False, "slots": 0, "max_tokens": 0, "skipped": {}}
_seen: set = set()


def _attach(layer) -> None:
    import torch

    _seen.add(id(layer))
    name = getattr(layer, "layer_name", "?")

    def skip(why):
        INFO["skipped"][why] = INFO["skipped"].get(why, 0) + 1
        if INFO["skipped"][why] == 1:
            log.warning("expert cache: layer %s left alone: %s", name, why)

    slots = INFO["slots"]
    w1 = getattr(layer, "w13_weight", None)
    offloaded = getattr(w1, "_vllm_is_uva_offloaded", False)
    if not (offloaded or INFO["all"]):
        return skip("experts are on the card")
    kernel = getattr(layer.quant_method, "moe_kernel", None)
    experts = getattr(getattr(kernel, "impl", None), "fused_experts", None)
    if experts is None or type(experts).__name__ not in SUPPORTED:
        return skip(f"unsupported experts class {type(experts).__name__}")
    if getattr(experts, "_lora_context", None) is not None:
        return skip("LoRA")
    if slots >= int(w1.shape[0]):
        return skip("as many slots as experts")
    if torch.cuda.is_current_stream_capturing():
        return skip("first forward of the layer is inside a CUDA graph capture")
    top_k = int(getattr(layer, "top_k", 0) or 0) or 1
    if slots < 2 * top_k:
        return skip(f"fewer than {2 * top_k} slots")
    c = LayerCache(layer, experts, slots, INFO["max_tokens"])
    CACHES.append(c)
    if len(CACHES) == 1:
        log.info("expert cache: %d slots per layer, %.1f MiB per layer, tensors %s, experts class %s",
                 slots, c.pool.pool_bytes / 2 ** 20, c.tensors, type(experts).__name__)


def install(slots: int | None = None, max_tokens: int | None = None, all_layers: bool | None = None) -> bool:
    """Switch the cache on for every MoE layer this process builds (idempotent).  Arguments default to the
    HFA_EXPERT_CACHE* environment; with 0 slots nothing is patched and False is returned."""
    slots = int(os.environ.get("HFA_EXPERT_CACHE", "0") or 0) if slots is None else int(slots)
    if slots <= 0:
        return False
    INFO["slots"] = min(slots, MAX_SLOTS)
    INFO["max_tokens"] = int(os.environ.get("HFA_EXPERT_CACHE_MAXTOK", "4")) if max_tokens is None else int(max_tokens)
    INFO["all"] = (os.environ.get("HFA_EXPERT_CACHE_ALL", "0") == "1") if all_layers is None else bool(all_layers)
    if INFO["installed"]:
        return True
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    orig = RoutedExperts.forward_modular

    def forward_modular(self, *args, **kw):
        if id(self) not in _seen:
            _attach(self)
        return orig(self, *args, **kw)

    RoutedExperts.forward_modular = forward_modular
    INFO["installed"] = True
    log.info("expert cache: on, %d slots per layer, calls of up to %d tokens", INFO["slots"], INFO["max_tokens"])
    return True


def maybe_install() -> bool:
    """The hook for a model class: on only when HFA_EXPERT_CACHE is set to a positive number."""
    return install()


def describe(per_layer: bool = True) -> dict:
    """Counters of all layers (reads them back: synchronises; not for use inside a step)."""
    rows = [c.describe() for c in CACHES]
    h, m = sum(r["hits"] for r in rows), sum(r["misses"] for r in rows)
    out = {"installed": INFO["installed"], "slots": INFO["slots"], "max_tokens": INFO["max_tokens"],
           "layers": len(rows), "pool_bytes": sum(r["pool_bytes"] for r in rows), "hits": h, "misses": m,
           "loads": sum(r["loads"] for r in rows), "hit_rate": h / (h + m) if h + m else None,
           "skipped": dict(INFO["skipped"])}
    if per_layer:
        out["per_layer"] = rows
    return out


def reset_counters() -> None:
    for c in CACHES:
        c.pool.reset_counters()


def verify() -> dict:
    rows = [c.pool.verify() for c in CACHES]
    return {"layers": len(rows), "occupied": sum(r["occupied"] for r in rows),
            "maps_ok": all(r["maps_ok"] for r in rows),
            "mismatching_slot_tensors": sum(r["mismatching_slot_tensors"] for r in rows)}
