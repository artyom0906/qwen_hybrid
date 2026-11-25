"""Host cost of one decode step of hfa_native.cache.attend on CPU tensors (the kernel is a stub): an estimate of
the Python + dispatch overhead per QSA layer, and where it goes.   python tests/profile_step_cpu.py [hybrid|plain]"""
import cProfile
import os
import pstats
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from hybrid_attn.core import HybridConfig  # noqa: E402

from hfa_native import cache as C  # noqa: E402

H, HKV, D, HI, DI = 24, 2, 256, 4, 128
kind = sys.argv[1] if len(sys.argv) > 1 else "hybrid"
cfg = HybridConfig(top_blocks=512, k_raw=64, window=128, sink=4) if kind == "hybrid" else \
    HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0)


class Stub:
    ARCH = 100
    o = torch.zeros(1, H, D, dtype=torch.bfloat16)
    x = {"out32": torch.zeros(1, H, D)}

    @classmethod
    def forward(cls, *a, **k):
        return cls.o, cls.x


torch.set_num_threads(1)
N0 = 6000
cs = torch.randn(1 << 14, 64)
P = C.LayerParams(cfg=cfg, n_heads=H, n_kv=HKV, head_dim=D, scaling=D ** -0.5, k_ln_weight=torch.zeros(DI),
                  k_ln_eps=1e-6, cos_sin_cache=cs, cmp_bias=torch.zeros(H), overlap_bias=torch.zeros(2, HKV),
                  backend=Stub, store_dtype=torch.bfloat16)
st = C.LayerCache()
bf = torch.bfloat16
mk = lambda T: (torch.randn(T, H, D, dtype=bf), torch.randn(T, HKV, D, dtype=bf), torch.randn(T, HKV, D, dtype=bf),  # noqa: E731
                torch.randn(T, HI, DI), torch.randn(T, DI, dtype=bf), torch.randn(T, 4 * HKV))
out = torch.empty(N0, H, D)
C.attend(P, st, *mk(N0), out)
steps = [mk(1) for _ in range(400)]
o1 = torch.empty(1, H, D)
for x in steps[:40]:
    C.attend(P, st, *x, o1)
t = time.perf_counter()
for x in steps[40:]:
    C.attend(P, st, *x, o1)
dt = (time.perf_counter() - t) / 360
print(f"{kind}: {dt * 1e6:.0f} us per attend (CPU tensors, kernel stubbed), stats {P.stats}")
C.PROF = {}
for x in steps[40:]:
    C.attend(P, st, *x, o1)
print({k: round(v / 360 * 1e6) for k, v in C.PROF.items()})
C.PROF = None
pr = cProfile.Profile()
pr.enable()
for x in steps[40:]:
    C.attend(P, st, *x, o1)
pr.disable()
pstats.Stats(pr).sort_stats("tottime").print_stats(14)
