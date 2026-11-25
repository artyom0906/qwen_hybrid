"""Attention kernels: `kernel = torch | nv | sm120` (`load_backend`), and for the B200 kernels (kernels/nv: CuTe
DSL, sm_100a) import, compile on first use and the compiled-object cache.

The kernels are JIT-compiled by the CuTe DSL when first launched; hqsa (the fork of cudnn-frontend's QSA) keeps
the compiled objects in the directory named by CUDNN_FRONTEND_COMPILED_CACHE.  `ensure_kernels`

  * points that variable at cfg.kernel_cache_dir (default ~/.cache/hybrid_fa_vllm/kernels) unless it is already
    set -- it must be set before `hybrid` / `hqsa` are imported;
  * imports kernels/nv/hybrid.py (through hybrid_attn.kernel_layer, which also honours HFA_KERNEL_DIR);
  * with cfg.kernel_warmup, runs `hybrid.compile_all()` (about 5 s for the forward and backward kernels; it builds
    for sm_100a without a B200 present, so it doubles as a pre-flight check on a workstation):

        python -m hybrid_fa_vllm.kernels

Without warmup the first prefill / first decode step pays the compile time instead.  Whether a later process
finds the objects on disk is up to cudnn.frost.compiled_cache (it keys them by environment and device).

kernels/kernel_v2.cu (CUDA + PTX forward) is not used: it has no Python binding to the model path yet.
"""
from __future__ import annotations

import logging
import os
import time

from .config import PluginConfig, load_config
from .paths import add_project_to_path, kernel_dir

log = logging.getLogger("hybrid_fa_vllm")
_done: dict = {}


def cache_dir(cfg: PluginConfig) -> str:
    d = os.environ.get("CUDNN_FRONTEND_COMPILED_CACHE")
    if not d:
        d = os.path.expanduser(cfg.kernel_cache_dir or "~/.cache/hybrid_fa_vllm/kernels")
        os.environ["CUDNN_FRONTEND_COMPILED_CACHE"] = d
    os.makedirs(d, exist_ok=True)
    return d


def ensure_kernels(cfg: PluginConfig, warmup: bool | None = None) -> dict:
    """Import the kernel module and, if asked, compile everything.  Returns what was done."""
    if _done:
        return _done
    d = cache_dir(cfg)
    add_project_to_path()
    t0 = time.time()
    from hybrid_attn.kernel_layer import hybrid      # imports kernels/nv/hybrid.py (needs nvidia-cutlass-dsl)

    info = {"cache_dir": d, "kernel_dir": kernel_dir(), "import_s": round(time.time() - t0, 2), "compiled": "lazy"}
    if cfg.kernel_warmup if warmup is None else warmup:
        t0 = time.time()
        hybrid.compile_all()
        info["compiled"], info["compile_s"] = "warmup", round(time.time() - t0, 1)
    log.info("kernels: %s", info)
    _done.update(info)
    return _done


def load_sm120():
    """kernels/sm120/hybrid_sm120.py: the fused CUDA / PTX forward for the RTX 5090 (sm_120), same `forward`
    contract as the list path of kernels/nv/hybrid.py.  Imported only when asked for."""
    import importlib
    import sys

    d = os.environ.get("HFA_SM120_DIR") or os.path.join(add_project_to_path(), "kernels", "sm120")
    if not os.path.isfile(os.path.join(d, "hybrid_sm120.py")):
        raise RuntimeError(
            f"kernel 'sm120' requested but {os.path.join(d, 'hybrid_sm120.py')} does not exist (the RTX 5090 kernel "
            "is not in this tree yet; set HFA_SM120_DIR to its directory, or use kernel=torch)")
    if d not in sys.path:
        sys.path.insert(0, d)
    mod = importlib.import_module("hybrid_sm120")
    if not callable(getattr(mod, "forward", None)):
        raise RuntimeError(f"{mod.__file__}: no forward(q, k, v, kc, vc, sel, bias, scale)")
    return mod


def load_backend(name: str, cfg: PluginConfig):
    """'torch' -> None, 'nv' / 'sm120' -> the kernel module (see attention.AppendAttention._attend)."""
    if name == "torch":
        return None
    if name == "nv":
        ensure_kernels(cfg)
        from hybrid_attn.kernel_layer import hybrid

        return hybrid
    if name == "sm120":
        return load_sm120()
    raise ValueError(f"kernel: {name!r}")


def resolve(cfg: PluginConfig, device) -> str:
    """cfg.kernel with "auto" resolved for the device: nv on sm_100 (B200), sm120 on sm_120 if that kernel is in
    the tree, torch otherwise."""
    if cfg.kernel != "auto":
        return cfg.kernel
    import torch

    cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else None
    if cap == (10, 0):
        return "nv"
    if cap == (12, 0):
        d = os.environ.get("HFA_SM120_DIR") or os.path.join(add_project_to_path(), "kernels", "sm120")
        if os.path.isfile(os.path.join(d, "hybrid_sm120.py")):
            return "sm120"
    return "torch"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(ensure_kernels(load_config(), warmup=True))
