import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def _cuda_platform_without_nvml():
    """Workstation workaround, platform detection only: where NVML is broken (driver / library mismatch) vLLM
    finds no platform although CUDA works.  vLLM modules bind `current_platform` when imported, so its own
    non-NVML CUDA platform has to be installed before any of them is."""
    try:
        import torch
        import vllm.platforms as platforms
    except ImportError:
        return
    if torch.cuda.is_available() and not platforms.current_platform.device_type:
        from vllm.platforms.cuda import CudaPlatform

        platforms._current_platform = CudaPlatform()


_cuda_platform_without_nvml()


def tiny_runtime(tmp=None, **over):
    """A Runtime on the tiny random Qwen4Exp text model (CPU): GDN + QSA/indexer + MoE + PLE/n-gram layers."""
    from hybrid_fa_vllm.config import PluginConfig
    from hybrid_fa_vllm.session import Runtime

    kw = dict(backend="tiny", top_blocks=8, k_raw=2, window=8, sink=4, prefill_chunk=32, max_sessions=2,
              cache_dir=None if tmp is None else str(tmp), kernel="torch")
    kw.update(over)
    return Runtime.from_config(PluginConfig(**kw))


@pytest.fixture(scope="module")
def rt():
    return tiny_runtime()
