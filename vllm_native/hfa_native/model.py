"""vLLM model classes: the native Qwen4Exp implementation with our attention in the QSA layers.

  HfaQwen4ExpForConditionalGeneration / HfaQwen4ExpForCausalLM
      subclasses of vllm/models/qwen4_exp/nvidia/model.py.  Everything is built by the parent; while the parent
      builds its layers the name `Qwen4ExpQSAAttention` in that module points at `HfaQSAAttention`
      (model.py:254 looks the name up at call time), so the 12 QSA layers are ours and the GDN layers, MoE,
      hyper-connections, PLE, low-latency GEMMs stay vLLM's.  They are registered under the STOCK architecture
      names (`register()`), because vLLM keys defaults on the architecture name (model_executor/models/config.py
      :1607, config/vllm.py:128 breakable CUDA graphs).
  HfaModelState
      Qwen4ExpModelState + the request lifecycle of our caches and the request layout of every forward.
  weights
      HFA_FT_CKPT ({"params": {name: tensor}}) and the projections of HFA_STUDENT_CKPT replace the checkpoint
      tensors of the same names inside `load_weights`, before vLLM's loaders pack them (fused QKV + indexer GEMM,
      GDN in_proj_qkvz / in_proj_ba, hyper-connection stacks), so merged layouts are handled by vLLM itself.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Iterable

import torch

from vllm.models.qwen4_exp.nvidia import model as native
from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState

from . import seggraph
from .attention import HfaQSAAttention
from .hub import Hub

log = logging.getLogger("hfa_native")

STUDENT_KEYS = {"orig.q_proj.weight": "q_proj.weight", "orig.k_proj.weight": "k_proj.weight",
                "orig.v_proj.weight": "v_proj.weight", "orig.o_proj.weight": "o_proj.weight",
                "orig.q_norm.weight": "q_norm.weight", "orig.k_norm.weight": "k_norm.weight"}


class _SwapQSA:
    """While the parent builds its layers: `Qwen4ExpQSAAttention` of the native module is ours."""

    def __enter__(self):
        self.saved = native.Qwen4ExpQSAAttention
        native.Qwen4ExpQSAAttention = HfaQSAAttention

    def __exit__(self, *exc):
        native.Qwen4ExpQSAAttention = self.saved


def _drop_native_kv(hub: Hub, lm, vllm_config) -> None:
    """No paged KV cache for the QSA layers: the main K/V cache of every QSA layer and the two caches of its
    indexer leave `static_forward_context`, the registry vLLM builds the KV-cache spec, the cache groups and the
    attention metadata from (v1/worker/gpu/attn_utils.py:140 get_kv_cache_spec).  What remains are the Mamba
    specs (GDN states, PLE conv state): one page per request.  vLLM's QSA kernel warm-up addresses those caches
    through the runner's block tables (model_executor/warmup/qwen4_exp_qsa_warmup.py:36), so it is switched off."""
    if hub.native_body:
        raise ValueError("HFA_NO_KV=1 and HFA_NATIVE_BODY=1 exclude each other: the native body needs its caches")
    ctx = vllm_config.compilation_config.static_forward_context
    dropped = []
    for i in hub.layer_ids:
        attn = lm.layers[i].self_attn
        for name in (attn.layer_name, attn.indexer.raw_key_cache.prefix, attn.indexer.compressed_key_cache.prefix):
            if ctx.pop(name, None) is not None:
                dropped.append(name)
    import vllm.model_executor.warmup.kernel_warmup as kw

    kw.qwen4_exp_qsa_triton_warmup = lambda worker: None
    hub.info["no_kv"] = {"dropped": len(dropped), "example": dropped[:3]}
    log.info("hfa_native: %d native cache layers removed from the KV-cache spec", len(dropped))


def _check(vllm_config) -> None:
    """What the per-request caches do not cover; refused at start instead of failing inside a step."""
    if getattr(vllm_config, "num_speculative_tokens", 0):
        raise NotImplementedError("hfa_native: speculative decoding (our caches cannot roll tokens back)")
    if vllm_config.lora_config is not None:
        raise NotImplementedError("hfa_native: LoRA")
    pc = vllm_config.parallel_config
    if pc.tensor_parallel_size != 1:
        raise NotImplementedError("hfa_native: no tensor parallelism (the kernel takes all 24 / 2 heads of a layer)")
    if pc.pipeline_parallel_size != 1 and os.environ.get("HFA_ALLOW_PP", "0") != "1":
        # Layers split over several cards (the way the model could be spread over two 32 GB cards): every rank
        # would hold the caches of its own QSA layers, see _attach.  Written, never run: opt in with HFA_ALLOW_PP=1.
        raise NotImplementedError("hfa_native: pipeline parallelism is untested (HFA_ALLOW_PP=1 to try)")
    if vllm_config.cache_config.enable_prefix_caching:
        raise ValueError("hfa_native: run with --no-enable-prefix-caching (vLLM would skip prompt tokens whose "
                         "rows our per-request caches never received)")


def _attach(model, text_config, lm, vllm_config=None) -> Hub:
    if vllm_config is not None:
        _check(vllm_config)
    hub = Hub(text_config)
    n = 0
    for i, layer in enumerate(lm.layers):
        attn = getattr(layer, "self_attn", None)
        if isinstance(attn, HfaQSAAttention):
            attn.hfa_setup(hub, i)
            n += 1
    if vllm_config is not None and vllm_config.parallel_config.pipeline_parallel_size != 1:
        hub.layer_ids = [i for i, layer in enumerate(lm.layers)                     # the layers of this rank
                         if isinstance(getattr(layer, "self_attn", None), HfaQSAAttention)]
    elif n != len(hub.layer_ids):
        raise RuntimeError(f"hfa_native: {n} QSA layers replaced, config names {hub.layer_ids}")
    object.__setattr__(model, "hfa_hub", hub)
    if os.environ.get("HFA_NO_KV", "0" if hub.native_body or hub.mode == "off" else "1") == "1":
        _drop_native_kv(hub, lm, vllm_config)
    max_pos = int(os.environ.get("HFA_MAX_POS", "0") or 0)
    if max_pos:
        # the RoPE table of the checkpoint ends at max_position_embeddings (262144); longer contexts index past it
        seen = set()
        for i in hub.layer_ids:
            rot = lm.layers[i].self_attn.rotary_emb
            if id(rot) in seen or rot.cos_sin_cache.shape[0] >= max_pos:
                continue
            seen.add(id(rot))
            old = rot.cos_sin_cache
            rot.max_position_embeddings = max_pos
            new = rot._compute_cos_sin_cache().to(old.device, old.dtype)
            assert torch.allclose(new[:old.shape[0]].float(), old.float(), atol=1e-5), "recomputed RoPE table differs from the model's"
            rot.register_buffer("cos_sin_cache", new, persistent=False)
        hub.info["max_pos"] = max_pos
    return hub


def _tail(name: str) -> str | None:
    """`layers.N.<rest>` of a parameter name of the text model, whatever precedes it."""
    i = name.find("layers.")
    return name[i:] if i >= 0 else None


def _substitute(hub: Hub, weights: Iterable[tuple[str, torch.Tensor]], prefix: str):
    """Checkpoint tensors replaced by the fine-tuned / student ones.  `prefix`: what precedes `layers.N...` in
    the checkpoint names of the text model (the MTP module has `layers.` names of its own and is left alone);
    the replacement is matched on the `layers.N.<rest>` tail, so a wrapper prefix in the fine-tune names does
    not matter."""
    sub: dict[str, torch.Tensor] = {}
    rep = {"ft": 0, "student": 0, "ft_names": 0}
    odd = []
    if hub.ft_path:
        ft = torch.load(os.path.expanduser(hub.ft_path), map_location="cpu")
        for n, v in ft["params"].items():
            t = _tail(n)
            if t is None or t in sub:
                odd.append(n)
            else:
                sub[t] = v
        rep["ft_names"] = len(ft["params"])
        rep["ft_step"] = ft.get("step")
        rep["ft_example_names"] = list(ft["params"])[:3]
        del ft
    stu: set[str] = set()
    if hub.student is not None:
        for i in hub.layer_ids:
            for k, name in STUDENT_KEYS.items():
                if k in hub.student[i]:
                    t = f"layers.{i}.self_attn.{name}"
                    sub[t] = hub.student[i][k]
                    stu.add(t)
    total = len(sub)
    bad = []
    for name, w in weights:
        if sub and name.startswith(prefix + "layers."):
            t = name[len(prefix):]
            new = sub.pop(t, None)
            if new is not None:
                if tuple(new.shape) != tuple(w.shape):
                    bad.append((name, tuple(new.shape), tuple(w.shape)))
                else:
                    rep["student" if t in stu else "ft"] += 1
                    w = new.to(w.dtype)
        yield name, w
    rep["unmatched"] = sorted(sub)[:40]
    rep["n_unmatched"] = len(sub)
    rep["odd_names"] = odd[:20]
    rep["shape_mismatch"] = bad[:20]
    rep["substituted"] = total - len(sub) - len(bad)
    hub.info["weights"] = rep
    log.info("hfa_native weight substitution: %s", rep)
    if bad:
        raise RuntimeError(f"hfa_native: checkpoint tensors of another shape: {bad[:5]}")


class HfaModelState(Qwen4ExpModelState):
    def _hub(self) -> Hub:
        return self.model.hfa_hub

    def add_request(self, req_index, new_req_data) -> None:
        super().add_request(req_index, new_req_data)
        if new_req_data.num_computed_tokens:
            raise RuntimeError(f"hfa_native: request {new_req_data.req_id} starts at token "
                               f"{new_req_data.num_computed_tokens}: run with --no-enable-prefix-caching")
        self._hub().open(new_req_data.req_id, len(new_req_data.prefill_token_ids))

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self._hub().close(req_id)

    def prepare_inputs(self, input_batch, req_states):
        out = super().prepare_inputs(input_batch, req_states)
        hub = self._hub()
        n = input_batch.num_reqs
        loc = input_batch.query_start_loc_np[:n + 1].tolist()
        pos = input_batch.num_computed_tokens_np[:n].tolist()
        ids = input_batch.req_ids
        # dummy runs through the execute path carry made-up request ids: they get no batch (zeros)
        batch = [(ids[j], loc[j], loc[j + 1], pos[j]) for j in range(n) if loc[j + 1] > loc[j] and ids[j] in hub.reqs]
        hub.stats["unknown_rows"] = hub.stats.get("unknown_rows", 0) + sum(
            1 for j in range(n) if loc[j + 1] > loc[j] and ids[j] not in hub.reqs)
        hub.set_batch(batch or None)
        return out

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int):
        self._hub().set_batch(None)
        return super().prepare_dummy_inputs(num_reqs, num_tokens)


def _rank_offload() -> None:
    """HFA_OFFLOAD_GB_BY_RANK="29,0": the expert offload budget (GiB) of every pipeline-parallel rank, instead of
    --cpu-offload-gb for all of them.  A card on a slow link can only hold weights that stay resident (0)."""
    spec = os.environ.get("HFA_OFFLOAD_GB_BY_RANK")
    if not spec:
        return
    from vllm.distributed import get_pp_group
    from vllm.model_executor.offloader.base import get_offloader

    off, rank = get_offloader(), get_pp_group().rank_in_group
    gb = float(spec.split(",")[rank])
    if hasattr(off, "cpu_offload_max_bytes"):
        off.cpu_offload_max_bytes = int(gb * 2 ** 30)
        log.info("hfa_native: pp rank %d offloads up to %.1f GiB", rank, gb)


class HfaQwen4ExpForCausalLM(native.Qwen4ExpForCausalLM):
    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        _rank_offload()
        if os.environ.get("HFA_SEG", "1") == "1":
            seggraph.install()
        with _SwapQSA():
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        _attach(self, vllm_config.model_config.hf_text_config, self.model, vllm_config)

    @staticmethod
    def get_model_state_cls():
        return HfaModelState

    def load_weights(self, weights):
        return super().load_weights(_substitute(self.hfa_hub, weights, "model."))


class HfaQwen4ExpForConditionalGeneration(native.Qwen4ExpForConditionalGeneration):
    def __init__(self, *, vllm_config, prefix: str = "model") -> None:
        _rank_offload()
        if os.environ.get("HFA_SEG", "1") == "1":
            seggraph.install()
        with _SwapQSA():
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        _attach(self, vllm_config.model_config.hf_text_config, self.language_model.model, vllm_config)

    @staticmethod
    def get_model_state_cls():
        return HfaModelState

    def load_weights(self, weights):
        return super().load_weights(_substitute(self.hfa_hub, weights, "model.language_model."))
