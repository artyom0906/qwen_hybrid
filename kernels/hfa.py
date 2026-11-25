"""ctypes binding of a built kernel (.so from build.sh): `Kernel(path).fwd(...)`, same arguments as
hybrid_attn.sparse.gathered_attention.  No torch extension, so one .so works with any torch of the same CUDA major."""
import ctypes

import torch


class Kernel:
    def __init__(self, path: str):
        self.lib = ctypes.CDLL(path)
        self.lib.hfa_fwd.restype = ctypes.c_int
        self.lib.hfa_fwd.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_float] + [ctypes.c_int] * 9

    def fwd(self, q, k, v, kc, vc, raw_idx, cmp_idx, cmp_bias, scaling):
        B, H, tq, D = q.shape
        ten = [x.to(torch.bfloat16).contiguous() for x in (q, k, v, kc, vc)]
        ri, ci = raw_idx.int().contiguous(), cmp_idx.int().contiguous()
        bias = cmp_bias.float().contiguous()
        out = torch.empty(B, H, tq, D, dtype=torch.bfloat16, device=q.device)
        rc = self.lib.hfa_fwd(*[x.data_ptr() for x in ten], ri.data_ptr(), ci.data_ptr(), bias.data_ptr(),
                              out.data_ptr(), float(scaling), B, H, k.shape[1], k.shape[2], tq, kc.shape[2], D,
                              ri.shape[-1], ci.shape[-1])
        if rc:
            raise RuntimeError(f"hfa_fwd rc={rc}")
        return out
