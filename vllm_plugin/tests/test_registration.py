"""Import / registration: entry point, lazy model registration, loader, config, and what vLLM derives from the
model class (no model is built here)."""
import json
from importlib.metadata import entry_points

import pytest

import conftest  # noqa: F401
import hybrid_fa_vllm
from hybrid_fa_vllm.config import PluginConfig, load_config


def test_config_sources(tmp_path):
    c = PluginConfig()
    assert (c.top_blocks, c.k_raw, c.window, c.sink, c.block, c.budget) == (512, 64, 128, 4, 4, 2048)
    assert PluginConfig(budget=1024).top_blocks == 256
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"k_raw": 32, "cache_dir": "/x", "gpus": [0, 1]}))
    c = load_config({"HYBRID_FA_CONFIG": str(f), "HYBRID_FA_K_RAW": "16", "HYBRID_FA_KERNEL_WARMUP": "0",
                     "HYBRID_FA_CACHE_DIR": "none"})
    assert (c.k_raw, c.cache_dir, c.gpus, c.kernel_warmup) == (16, None, (0, 1), False)
    h = c.hybrid()
    assert (h.top_blocks, h.k_raw, h.window, h.sink) == (512, 16, 128, 4)
    with pytest.raises(ValueError):
        PluginConfig(k_raw=600)
    with pytest.raises(ValueError):
        load_config({}, top_blocks=512, budget=1024)
    f.write_text('{"nope": 1}')
    with pytest.raises(ValueError):
        load_config({"HYBRID_FA_CONFIG": str(f)})


def test_entry_point_declared():
    eps = {e.name: e.value for e in entry_points(group="vllm.general_plugins")}
    if "hybrid_fa" not in eps:
        pytest.skip("package not installed (pip install -e .)")
    assert eps["hybrid_fa"] == "hybrid_fa_vllm:register"


def test_vllm_registration(monkeypatch):
    pytest.importorskip("vllm")
    from vllm import ModelRegistry
    from vllm.model_executor import model_loader
    from vllm.plugins import load_general_plugins

    load_general_plugins()                       # what every vLLM process does at start
    hybrid_fa_vllm.register()                    # and it may run more than once
    assert hybrid_fa_vllm.ARCH in ModelRegistry.get_supported_archs()
    assert hybrid_fa_vllm.LOAD_FORMAT in model_loader._LOAD_FORMAT_TO_MODEL_LOADER
    native = {a: ModelRegistry.models[a] for a in hybrid_fa_vllm.NATIVE_ARCHS}
    assert "hybrid_fa_vllm" not in repr(native)   # the stock architectures are not taken over by default
    monkeypatch.setenv("HYBRID_FA_OVERRIDE_NATIVE", "1")
    try:
        hybrid_fa_vllm.register()
        assert "hybrid_fa_vllm" in repr(ModelRegistry.models["Qwen4ExpForConditionalGeneration"])
    finally:
        ModelRegistry.models.update(native)


def test_model_class_as_vllm_sees_it():
    pytest.importorskip("vllm")
    from vllm.model_executor.models.interfaces import has_inner_state, is_attention_free, is_hybrid
    from vllm.model_executor.models.interfaces_base import is_text_generation_model, is_vllm_model
    from vllm.v1.worker.gpu.model_states.interface import ModelState

    from hybrid_fa_vllm.vllm_model import HybridFlashNextForCausalLM as M

    assert is_vllm_model(M) and is_text_generation_model(M)
    assert is_attention_free(M) and has_inner_state(M) and not is_hybrid(M)
    state = M.get_model_state_cls()
    assert issubclass(state, ModelState) and not getattr(state, "__abstractmethods__", None)


def test_kernel_selector(monkeypatch, tmp_path):
    import torch

    from hybrid_fa_vllm import kernels

    cpu = torch.device("cpu")
    assert kernels.resolve(PluginConfig(kernel="auto"), cpu) == "torch"
    assert kernels.resolve(PluginConfig(kernel="sm120"), cpu) == "sm120"
    assert kernels.load_backend("torch", PluginConfig()) is None
    with pytest.raises(ValueError):
        PluginConfig(kernel="sm90")
    # sm120: a clear error until kernels/sm120/hybrid_sm120.py exists, then that module (imported lazily)
    monkeypatch.setenv("HFA_SM120_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="hybrid_sm120.py does not exist"):
        kernels.load_backend("sm120", PluginConfig())
    (tmp_path / "hybrid_sm120.py").write_text("def forward(q, k, v, kc, vc, sel, bias, scale):\n    return q, None\n")
    mod = kernels.load_backend("sm120", PluginConfig())
    assert mod.__name__ == "hybrid_sm120" and callable(mod.forward)
