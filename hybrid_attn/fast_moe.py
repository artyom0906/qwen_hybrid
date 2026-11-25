"""Fast MoE expert step for token-by-token decoding of Qwen3.8-Flash-Next loaded by flashnext.loader.

    from hybrid_attn import fast_moe
    fast_moe.install(model)            # every layer.mlp.experts (QuantExperts) -> FastExperts wrapping it
    ...
    fast_moe.uninstall(model)          # back to the stock modules

The stock `QuantExperts.forward` unpacks the K = 10 routed experts of a layer (49 M weights) into fp32 through lookup
tables, casts them to bf16 and runs two batched matmuls: ~14 torch kernels and ~1 GB of memory traffic for one
matrix-vector product per expert.  `FastExperts` does the same arithmetic in two launches of a fused CUDA kernel
(kernels/moe/moe_fp4.cu) that multiplies straight from the packed 4-bit codes (25 MB read, nothing materialised).
The kernel rounds to bf16 wherever the stock path does (weights, gate/up outputs, activation, expert outputs, the
weighted sum), so the two differ only by the fp32 summation order inside the dot products.

Calls with more than `max_tokens` tokens (prefill) go to the stock module: it unpacks every used expert once and
runs dense GEMMs, which wins when tokens * K exceeds a few hundred pairs.

Layers whose packed experts sit in host RAM (one / two 32 GB cards): the routed experts have to be on the GPU, so
the expert ids are read back (one synchronisation per layer, as in the stock path) and the missing experts are
copied into a pool of packed experts on the GPU.  With `cache_gb == 0` the pool only holds what one call needs
(same PCIe traffic as stock: 27.6 MB per layer per token); with `cache_gb > 0` it is an LRU cache over all RAM layers
of that device and only the misses are copied.  `stats(model)` returns hits / misses.

The .so (sm_100 + sm_120 in one file) is built by kernels/moe/build.sh on first use; FAST_MOE_SO=<path> overrides.
"""
from __future__ import annotations

import collections
import ctypes
import os
import subprocess

import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(HERE, "..", "kernels", "moe")
RP1 = int(os.environ.get("FAST_MOE_RP1", 16))   # (gate, up) row pairs per CTA of stage 1
RP2 = int(os.environ.get("FAST_MOE_RP2", 32))   # down rows per CTA of stage 2
_BF16, _F32, _I64, _I32, _U8 = torch.bfloat16, torch.float32, torch.int64, torch.int32, torch.uint8


class _Layer(ctypes.Structure):
    _fields_ = [("blob", ctypes.c_void_p), ("stride", ctypes.c_int64), ("off", ctypes.c_int64 * 4),
                ("gu_s2", ctypes.c_void_p), ("dn_s2", ctypes.c_void_p), ("fp8", ctypes.c_void_p),
                ("H", ctypes.c_int), ("I", ctypes.c_int), ("K", ctypes.c_int), ("pad", ctypes.c_int)]


class _Call(ctypes.Structure):
    _fields_ = [("idx", ctypes.c_void_p), ("slot", ctypes.c_void_p), ("x", ctypes.c_void_p), ("wt", ctypes.c_void_p),
                ("act", ctypes.c_void_p), ("out", ctypes.c_void_p),
                ("T", ctypes.c_int), ("mode", ctypes.c_int), ("rp1", ctypes.c_int), ("rp2", ctypes.c_int)]


_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    so = os.environ.get("FAST_MOE_SO")
    if not so:
        src, so = os.path.join(KDIR, "moe_fp4.cu"), os.path.join(KDIR, "build", "moe_fp4.so")
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            r = subprocess.run([os.path.join(KDIR, "build.sh")], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError("building kernels/moe/moe_fp4.cu failed:\n" + r.stdout + r.stderr)
    lib = ctypes.CDLL(so)
    lib.moe_fp4_fwd.restype = ctypes.c_int
    lib.moe_fp4_fwd.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.moe_fp4_set_threads.argtypes = [ctypes.c_int, ctypes.c_int]
    _lib = lib
    return lib


class _Pool:
    """Packed experts of the RAM layers of one device, on that device: (slots, stride) bytes + an LRU map."""

    def __init__(self, device, stride: int, slots: int):
        self.buf = torch.empty(slots, stride, dtype=_U8, device=device)
        self.map = collections.OrderedDict()        # (module id, expert) -> slot, least recently used first
        self.free = list(range(slots - 1, -1, -1))
        self.hits = self.misses = 0

    def slots_for(self, key, blob, ids):
        m, out, miss = self.map, [0] * len(ids), []
        for j, e in enumerate(ids):
            s = m.get((key, e))
            if s is None:
                miss.append(j)
            else:
                m.move_to_end((key, e))
                out[j] = s
        self.hits += len(ids) - len(miss)
        for j in miss:
            e = ids[j]
            s = m.get((key, e))                     # the same expert twice in one call (several tokens)
            if s is None:
                self.misses += 1
                s = self.free.pop() if self.free else m.popitem(last=False)[1]
                self.buf[s].copy_(blob[e], non_blocking=True)
                m[(key, e)] = s
            out[j] = s
        return out


_pools: dict = {}      # device -> _Pool
_scratch: dict = {}    # (device, floats) -> act buffer


class FastExperts(nn.Module):
    """Drop-in for flashnext.loader.QuantExperts (kept as `.stock`); see the module docstring."""

    def __init__(self, stock, max_tokens: int = 16, pool: _Pool | None = None):
        super().__init__()
        self.stock = stock
        self.max_tokens = max_tokens
        self.num_experts, self.hidden_dim, self.intermediate_dim = stock.num_experts, stock.hidden_dim, stock.intermediate_dim
        self.device = stock.gu_s2.device
        self.on_gpu = stock.blob.device == self.device
        self.pool = pool
        self.enabled = True
        self.calls = self.fallbacks = 0
        H, I, c = self.hidden_dim, self.intermediate_dim, stock._cuts
        self._fp8 = stock._lut(self.device)[1].contiguous()
        self._dn_s2 = stock.dn_s2.reshape(-1).contiguous()
        src = stock.blob if self.on_gpu else pool.buf
        L = _Layer()
        L.blob, L.stride = src.data_ptr(), src.stride(0)
        L.off[:] = c[:4]
        L.gu_s2, L.dn_s2, L.fp8 = stock.gu_s2.data_ptr(), self._dn_s2.data_ptr(), self._fp8.data_ptr()
        L.H, L.I, L.K = H, I, 0
        self._L, self._C = L, _Call()
        self._C.rp1, self._C.rp2 = RP1, RP2
        self._pL, self._pC = ctypes.addressof(L), ctypes.addressof(self._C)
        self._lib = _load()
        ok = stock.gu_s2.dtype == _F32 and stock.gu_s2.is_contiguous() and src.is_contiguous() and src.dtype == _U8
        if not ok or (L.blob | L.stride | c[0] | c[2]) & 7 or H % 16 or I % 16:
            self.enabled = False

    def __getattr__(self, name):                    # blob, nbytes, weights, ... of the stock module
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("stock"), name)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        T, K = top_k_index.shape
        dev = hidden_states.device
        if (not self.enabled or T > self.max_tokens or K > 16 or dev != self.device or hidden_states.dtype != _BF16
                or top_k_index.dtype != _I64 or (not self.on_gpu and T * K > self.pool.buf.shape[0])):
            self.fallbacks += 1
            return self.stock(hidden_states, top_k_index, top_k_weights)
        self.calls += 1
        L, C = self._L, self._C
        x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        idx = top_k_index if top_k_index.is_contiguous() else top_k_index.contiguous()
        wt = top_k_weights
        if wt.dtype != _BF16 or not wt.is_contiguous():
            wt = wt.to(_BF16).contiguous()
        n = T * K * self.intermediate_dim
        act = _scratch.get((dev, n))
        if act is None:
            act = _scratch[(dev, n)] = torch.empty(n, dtype=_F32, device=dev)
        out = torch.empty_like(x)
        slot = None
        if self.on_gpu:
            C.slot = None
        else:
            ids = idx.reshape(-1).tolist()
            slot = torch.tensor(self.pool.slots_for(id(self), self.stock.blob, ids), dtype=_I32, device=dev)
            C.slot = slot.data_ptr()
        L.K = K
        C.idx, C.x, C.wt, C.act, C.out = idx.data_ptr(), x.data_ptr(), wt.data_ptr(), act.data_ptr(), out.data_ptr()
        C.T, C.mode = T, int(T > 1)
        rc = self._lib.moe_fp4_fwd(dev.index or 0, self._pL, self._pC)
        if rc:
            raise RuntimeError(f"moe_fp4_fwd failed: {rc}")
        return out


def _moe_blocks(model):
    for name, m in model.named_modules():
        ex = getattr(m, "experts", None)
        if ex is not None and hasattr(m, "gate") and hasattr(m, "shared_expert"):
            yield name, m


def install(model, max_tokens: int = 16, cache_gb: float = 0.0, ram_tokens: int = 2, verbose: bool = False):
    """Wrap every QuantExperts of `model` in a FastExperts.  Returns the list of wrappers.

    max_tokens   calls with more tokens use the stock path
    cache_gb     per device: size of the GPU cache of packed experts for the layers stored in host RAM (0: only the
                 experts of the current call are staged, `ram_tokens` tokens per call at most on such layers)
    """
    _load()
    made = []
    for name, blk in _moe_blocks(model):
        ex = blk.experts
        if isinstance(ex, FastExperts):
            made.append(ex)
            continue
        if not (hasattr(ex, "blob") and hasattr(ex, "_cuts") and hasattr(ex, "gu_s2")):
            continue                                # not a flashnext QuantExperts
        dev = ex.gu_s2.device
        if dev.type != "cuda":
            continue
        pool = None
        if ex.blob.device != dev:
            pool = _pools.get(dev)
            if pool is None:
                stride = ex.blob.shape[1]
                k = getattr(blk.gate, "top_k", 10)
                slots = max(int(cache_gb * 2 ** 30 // stride), k * ram_tokens)
                pool = _pools[dev] = _Pool(dev, stride, slots)
        blk.experts = FastExperts(ex, max_tokens, pool)
        made.append(blk.experts)
    if verbose:
        ram = sum(not m.on_gpu for m in made)
        print(f"[fast_moe] {len(made)} expert modules wrapped ({ram} fed from RAM), "
              f"{sum(m.enabled for m in made)} enabled; pools: "
              + ", ".join(f"{d}: {p.buf.shape[0]} slots {p.buf.numel() / 2 ** 30:.2f} GiB" for d, p in _pools.items()),
              flush=True)
    return made


def uninstall(model):
    for _, blk in _moe_blocks(model):
        if isinstance(blk.experts, FastExperts):
            blk.experts = blk.experts.stock
    _pools.clear()
    _scratch.clear()


def set_enabled(model, on: bool):
    """Switch every installed wrapper between the kernel (True) and the stock path (False) without re-installing."""
    for _, blk in _moe_blocks(model):
        if isinstance(blk.experts, FastExperts):
            blk.experts.enabled = on


def stats(model=None):
    r = {"pools": {str(d): {"slots": p.buf.shape[0], "gib": p.buf.numel() / 2 ** 30, "held": len(p.map),
                            "hits": p.hits, "misses": p.misses} for d, p in _pools.items()}}
    if model is not None:
        ms = [b.experts for _, b in _moe_blocks(model) if isinstance(b.experts, FastExperts)]
        r["calls"], r["fallbacks"] = sum(m.calls for m in ms), sum(m.fallbacks for m in ms)
    return r
