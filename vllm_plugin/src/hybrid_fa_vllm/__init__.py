"""vLLM plugin for the hybrid sparse-attention inference path of the hybrid_fa project.

Entry point (group `vllm.general_plugins`, see pyproject.toml): `register`.  vLLM calls it in every process
(API server, engine core, workers), possibly more than once, so it only registers names and imports nothing heavy.

  hybrid_fa_vllm.config       PluginConfig (top_blocks, k_raw, window, sink, budget, cache settings)
  hybrid_fa_vllm.attention    AppendAttention: DecodeAttention + a multi-token path on an existing layer state
  hybrid_fa_vllm.state        snapshot / restore of the per-sequence state (QSA layer state, GDN, conv, n-gram)
  hybrid_fa_vllm.store        snapshots on disk (safetensors, written and read in pieces)
  hybrid_fa_vllm.session      Runtime (model + config), Session (one sequence), SessionPool (context cache)
  hybrid_fa_vllm.vllm_model   the vLLM model class, its ModelState and weight loader
  hybrid_fa_vllm.server       standalone OpenAI-compatible server on the same SessionPool (no vLLM needed)
"""
from __future__ import annotations

import os

__version__ = "0.1.0"

ARCH = "HybridFlashNextForCausalLM"
MODEL_CLS = "hybrid_fa_vllm.vllm_model:HybridFlashNextForCausalLM"
LOAD_FORMAT = "hybrid_fa"
# architectures of the stock checkpoint; taken over only when HYBRID_FA_OVERRIDE_NATIVE=1
NATIVE_ARCHS = ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM")


def register() -> None:
    """Register the model class (lazily, by name) and the weight loader with vLLM.  Idempotent."""
    from vllm import ModelRegistry

    archs = [ARCH]
    if os.environ.get("HYBRID_FA_OVERRIDE_NATIVE", "0") == "1":
        archs += NATIVE_ARCHS
    for arch in archs:
        ModelRegistry.register_model(arch, MODEL_CLS)

    from vllm.model_executor import model_loader

    if LOAD_FORMAT not in model_loader._LOAD_FORMAT_TO_MODEL_LOADER:
        from .vllm_loader import HybridLoader

        model_loader.register_model_loader(LOAD_FORMAT)(HybridLoader)
