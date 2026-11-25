"""vLLM platform plugin (entry point group `vllm.platform_plugins`) for hosts whose NVML is broken while CUDA
itself works (e.g. a driver / library version mismatch until the next reboot: `nvidia-smi` fails, torch runs).

vLLM detects its platform through NVML; when that fails it runs as "UnspecifiedPlatform" and cannot start, in the
API server as well as in the engine process.  With

    HYBRID_FA_FORCE_CUDA_PLATFORM=1

this plugin selects vLLM's own CUDA platform class (on such a host `vllm.platforms.cuda.CudaPlatform` is the
non-NVML variant vLLM uses on Jetson).  Without the variable it does nothing and the normal detection applies.
"""
from __future__ import annotations

import os


def cuda_without_nvml() -> str | None:
    if os.environ.get("HYBRID_FA_FORCE_CUDA_PLATFORM", "0") != "1":
        return None
    return "vllm.platforms.cuda.CudaPlatform"
