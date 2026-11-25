"""Direct launch of the hybrid forward kernel of kernels/nv (CuTe DSL, sm_100a) for the serving path.

kernels/nv/hybrid.py `forward` -> hqsa.api.qsa_hyb_forward re-derives the compile key on every call (symbolic
shapes, a dozen fake tensors, a cache lookup), checks every tensor, allocates three outputs and returns the bf16
one, which the caller then copies: measured 128 us of host time per launch in the decode step (12 launches per
token).  The compiled object is the same for every call of this model (24 / 2 heads, bf16, sm_100), so here it is
fetched once and called with the caller's buffers:

    out32   the fp32 output goes straight into the caller's tensor (the gate is applied to it in the graph)
    out16, lse   outputs nobody reads on this path: one-query scratch is kept, larger ones are allocated per call

Same kernel, same arguments as hqsa.api.qsa_hyb_forward (kernels/nv/hqsa/api.py:183-206); only the Python around
the launch differs.  Contract of the tensors (not re-checked here, the callers in cache.py build them that way):
q [T, 24, 256] bf16, k / v [n, 2, 256] bf16, kc / vc [nb, 2, 256] bf16, all contiguous and 16-byte aligned;
ids [T, L] int32, counts [T] int32, bias [24] fp32, split a multiple of 8.
"""
from __future__ import annotations

import torch


class NvLauncher:
    def __init__(self, n_heads: int, n_kv: int, head_dim: int, device):
        import cutlass
        from cuda.bindings import driver as cuda

        from hqsa import api
        from hqsa.kernels import fprop_sm100

        if (n_heads, n_kv, head_dim) != (24, 2, 256):
            raise NotImplementedError("the nv hybrid kernel is built for 24 / 2 heads of 256")
        probe = torch.empty(1, n_heads, head_dim, dtype=torch.bfloat16, device=device)
        _, arch = api._implementation(probe, "fprop")
        self.compiled = fprop_sm100.compile_hyb_kernel(cutlass.BFloat16, n_heads, n_kv, arch)
        self.I32, self.F32, self.cuda = cutlass.Int32, cutlass.Float32, cuda
        self.device = device
        self.out16 = torch.empty(1, n_heads, head_dim, dtype=torch.bfloat16, device=device)
        self.lse = torch.empty(n_heads, 1, dtype=torch.float32, device=device)
        self._streams: dict = {}
        self._consts: dict = {}

    def forward(self, q, k, v, kc, vc, both, end, split: int, bias, scale: float, out32) -> None:
        """out32 [T, 24, 256] fp32, contiguous: written by the kernel."""
        T = q.shape[0]
        if T == 1:
            out16, lse = self.out16, self.lse
        else:
            out16 = torch.empty_like(q)
            lse = torch.empty((q.shape[1], T), dtype=torch.float32, device=q.device)
        h = torch.cuda.current_stream(self.device).cuda_stream
        stream = self._streams.get(h)
        if stream is None:
            stream = self._streams[h] = self.cuda.CUstream(h)
        c = self._consts.get((split, scale))
        if c is None:
            c = self._consts[(split, scale)] = (self.I32(int(split)), self.F32(float(scale)))
        self.compiled(q, k, v, kc, vc, out16, out32, lse, both, end, bias, c[0], c[1], stream)
