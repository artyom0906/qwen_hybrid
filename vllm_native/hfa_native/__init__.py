"""hfa_native: vLLM 0.34.0's native Qwen4Exp (Qwen3.8-Flash-Next) with the QSA attention and its cache replaced by
the hybrid sparse attention of this project.  Everything else stays vLLM's: MoE in W4A4, GDN decode kernel, fused
hyper-connections, low-latency GEMMs, CUDA graphs, scheduler, sampler.

  model.py      the model classes (registered under the stock architecture names), the model state that maps
                engine batches to our per-request caches, fine-tuned / student weights into vLLM's packed layers,
                removal of the QSA layers' paged caches from vLLM's KV-cache spec
  attention.py  the QSA layer: captured part (projections, index queries, MLA latent, gate) and the host-side
                break that runs our attention on our cache
  seggraph.py   host-side breaks inside vLLM's FULL (decode) CUDA graphs
  cache.py      our cache and the attention step on it in torch ops (any number of tokens; CPU-testable)
                (with HFA_TWO_STAGE=1: two-stage block selection of the prefill calls, `_select_two_stage`)
  fused.py      the same decode step and the small captured pieces as CUDA kernels compiled with NVRTC
  tier.py       host tier of the raw K / V (HFA_RAW_TIER=host): all rows in host memory, a window on the device,
                a gathered table per launch; bit-identical outputs
  nv_launch.py  direct launch of the B200 attention kernel (kernels/nv)
  hub.py        configuration (HFA_* environment), per-request state, kernels
  sched.py      HFA_REUSE=1 (context reuse between requests): the scheduler that keeps vLLM's prefix-cache hits
                inside the one context whose caches we keep

Entry points: `register()` in a process that then builds vLLM's engine (bench/run_engine.py, serve.py)."""
from __future__ import annotations

ARCHS = {"Qwen4ExpForConditionalGeneration": "hfa_native.model:HfaQwen4ExpForConditionalGeneration",
         "Qwen4ExpForCausalLM": "hfa_native.model:HfaQwen4ExpForCausalLM"}


def register() -> None:
    """Take over the stock architecture names in vLLM's model registry (this process only).  Idempotent."""
    from vllm import ModelRegistry

    for arch, cls in ARCHS.items():
        ModelRegistry.register_model(arch, cls)


def _project_on_path() -> None:
    """hybrid_attn/ and kernels/ are imported from the project tree (HFA_ROOT, default: the parent of vllm_native)."""
    import os
    import sys

    root = os.environ.get("HFA_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    if os.path.isdir(os.path.join(root, "hybrid_attn")) and root not in sys.path:
        sys.path.insert(0, root)


_project_on_path()
