"""The CUDA + inline-PTX hybrid forward kernel (kernels/kernel_v2.cu, entry `hfa_fwd`, sm_100a) for the serving path.

HFA_KERNEL=ptx: every attention launch of cache._launch_tables (prefill chunks, batched rows, the one-query decode
step, the host-tier tables) goes to this kernel instead of the CuTe DSL kernel of kernels/nv.  Everything around
the launch (cache, selection, lists, tier, the NVRTC kernels of fused.py) is the nv path, unchanged.

The shared object is built by ptx/build.sh with LAYOUT_THD, which is the cache's own layout, so no tensor is
permuted or copied:  q / out [T, H, D] bf16, K / V [rows, Hkv, D] bf16, kc / vc [blocks, Hkv, D] bf16.

Differences from the nv kernel's contract, and what is done about them here:
  lists     nv: one [T, L] list (raw ids up to `split`, then compressed ids) + a count per query.
            ptx: two row-major lists raw [T, Nr], cmp [T, Nc], -1 = empty, no counts: every query runs
            ceil((Nr + Nc) / 128) tiles.  The library is built from a copy of the kernel with a row stride for
            the lists (ptx/make_stride_copy.py), so both parts are read in place (list, list + split, stride L).
            A library without `hfa_list_stride` (the unchanged kernel) gets copies of the two column ranges for
            multi-query launches (measured: that copy costs more than the kernel saves).  The lists are cut to the
            last live entry (host-known for one query; for several the full width once the context is long enough
            to fill it, else one `end.max()` read) so a short context does not pay for empty tiles.
  output    bf16 only (the nv kernel also gives fp32).  With HFA_OUT_FP32=1 the gate therefore gets a value that
            was rounded to bf16 once: outputs are close to the nv path, not bit-equal.
  stream    the kernel is launched on the default stream (kernel_v2.cu: `<<<>>>`), which is the stream the engine
            and our host break run on; another current stream is refused.
  decode    HFA_PTX_DECODE=0 (default): one-query launches stay on the nv kernel; 1: this kernel for them too.
  state     tensor maps are cached in statics of the library: one device, one thread per process.
"""
from __future__ import annotations

import ctypes
import os

import torch


def default_path() -> str:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.environ.get("HFA_PTX_SO", os.path.join(here, "build", "hfa_ptx_thd_sm_100a.so"))


class PtxLauncher:
    def __init__(self, n_heads: int, n_kv: int, head_dim: int, device, path: str | None = None):
        if head_dim != 256 or n_heads % n_kv or n_heads // n_kv > 16:
            raise NotImplementedError("kernel_v2: head dim 256, at most 16 heads per kv head")
        if torch.cuda.get_device_capability(device) != (10, 0):
            raise RuntimeError("HFA_KERNEL=ptx: kernel_v2 is an sm_100a kernel (tcgen05)")
        self.path = path or default_path()
        self.lib = ctypes.CDLL(self.path)
        self.fn = self.lib.hfa_fwd
        self.fn.restype = ctypes.c_int
        self.fn.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_float] + [ctypes.c_int] * 9
        self.device = device
        self.stride, self.stride_now = getattr(self.lib, "hfa_list_stride", None), 0
        if self.stride is not None:
            self.stride.restype, self.stride.argtypes = None, [ctypes.c_int, ctypes.c_int]
        self.H, self.Hkv, self.D = n_heads, n_kv, head_dim
        self.out16 = torch.empty(1, n_heads, head_dim, dtype=torch.bfloat16, device=device)
        self.default_stream = torch.cuda.default_stream(device).cuda_stream
        self.stats = {"launch": 0, "tiles": 0, "queries": 0}
        # one-query launches (decode steps): 0 (default) = the nv kernel through nv_launch when it is there
        # (measured 3-5 us less per launch, and its fp32 output goes to the gate unrounded); 1 = this kernel
        self.decode = os.environ.get("HFA_PTX_DECODE", "0") == "1"
        import atexit
        import sys

        print(f"hfa_native ptx kernel loaded: {self.path} (one-query launches: {'ptx' if self.decode else 'nv'})",
              file=sys.stderr, flush=True)
        atexit.register(lambda: print(f"hfa_native ptx kernel stats: {self.stats}", file=sys.stderr, flush=True))

    def forward(self, q, k, v, kc, vc, both, end, split: int, bias, scale: float, out, end_host=None,
                may_be_short: bool = True, cmp: bool = True) -> None:
        """out [T, H, D] bf16 or fp32.  end_host: the last live list entry + 1 when the host knows it (one query)."""
        T, L = q.shape[0], both.shape[1] if cmp else split      # no compressed part: its 8 filler columns are -1
        if torch.cuda.current_stream(self.device).cuda_stream != self.default_stream:
            raise RuntimeError("HFA_KERNEL=ptx launches on the default stream only")
        if end_host is None:
            end_host = int(end.max().item()) if may_be_short else L
        e = max(1, min(int(end_host), L))
        if e <= split:
            nr, nc = min(split, (e + 3) & ~3), 0
        else:
            nr, nc = split, e - split
        if T == 1 or self.stride is not None:        # the lists are read in place
            if not both.is_contiguous():
                both = both.contiguous()
            rp = both.data_ptr()
            cp = rp + 4 * split
            keep = both
            w = both.shape[1]
            if T > 1 and w != self.stride_now:       # (one row: any stride will do)
                self.stride(w, w)
                self.stride_now = w
        else:
            r = both[:, :nr].contiguous()
            c = both[:, split:split + nc].contiguous() if nc else r
            rp, cp, keep = r.data_ptr(), c.data_ptr(), (r, c)
        if not q.is_contiguous():
            q = q.contiguous()
        direct = out.dtype == torch.bfloat16 and out.is_contiguous()
        o = out if direct else (self.out16 if T == 1 else torch.empty(T, self.H, self.D, dtype=torch.bfloat16,
                                                                      device=q.device))
        rc = self.fn(q.data_ptr(), k.data_ptr(), v.data_ptr(), kc.data_ptr(), vc.data_ptr(), rp, cp, bias.data_ptr(),
                     o.data_ptr(), float(scale), 1, self.H, self.Hkv, k.shape[0], T, kc.shape[0], self.D, nr, nc)
        if rc:
            raise RuntimeError(f"hfa_fwd rc={rc} (T {T} rows {k.shape[0]} blocks {kc.shape[0]} Nr {nr} Nc {nc})")
        if not direct:
            out.copy_(o)
        s = self.stats
        s["launch"] += 1
        s["queries"] += T
        s["tiles"] += T * ((nr + nc + 127) // 128)
        del keep
