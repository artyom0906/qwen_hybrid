"""How fast a GPU reads weights that stay in page-locked host memory (what vLLM's `--cpu-offload-gb` does with
expert weights: model_executor/offloader/uva.py), per card.   python tests/uva_probe.py [GiB of host memory]

One decoded token of Qwen3.8-Flash-Next touches 10 experts of 2.57 MiB in every layer.  The probe reads groups of
10 random 2.57 MiB slices of a pinned host buffer (a) through a UVA view from a GPU kernel (zero copy, the read
itself crosses PCIe) and (b) with an explicit pinned host -> device copy, and reports MiB/s and ms per "layer".
"""
import sys
import time

import torch

import vllm.platforms as platforms

if not platforms.current_platform.device_type:      # host with broken NVML
    from vllm.platforms.cuda import CudaPlatform

    platforms._current_platform = CudaPlatform()
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor  # noqa: E402

gib = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
EXPERT = int(2.57 * 2 ** 20)
n_exp = int(gib * 2 ** 30) // EXPERT
host = torch.empty(n_exp, EXPERT, dtype=torch.uint8, pin_memory=True)
host.random_(0, 255)
g = torch.Generator().manual_seed(0)
for d in range(torch.cuda.device_count()):
    dev = torch.device(f"cuda:{d}")
    with torch.cuda.device(dev):
        view = get_accelerator_view_from_cpu_tensor(host)
        res = {}
        for name in ("uva_read", "pinned_copy"):
            ts = []
            for rep in range(12):
                idx = torch.randperm(n_exp, generator=g)[:10]
                torch.cuda.synchronize(dev)
                t = time.perf_counter()
                if name == "uva_read":
                    acc = view[idx.to(dev)].to(torch.int32).sum()      # the kernel reads 25.7 MiB of host memory
                else:
                    acc = host[idx].to(dev, non_blocking=True).to(torch.int32).sum()
                torch.cuda.synchronize(dev)
                ts.append(time.perf_counter() - t)
            best = sorted(ts)[len(ts) // 4]
            res[name] = {"ms_per_10_experts": round(best * 1e3, 2), "MiB_per_s": round(10 * 2.57 / best)}
        print(torch.cuda.get_device_name(d), d, res, flush=True)
        del view
