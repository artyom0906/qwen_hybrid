"""The vLLM model class: Qwen3.8-Flash-Next with the hybrid layers, serving from its own per-request state.

Seam (vLLM 0.34.0; paths relative to site-packages/vllm):

  * model_executor/models/interfaces.py `IsAttentionFree`: a model with `is_attention_free = True` and no
    AttentionLayerBase modules has an empty KV-cache spec; v1/core/kv_cache_planning.py returns no cache groups
    for it ("to allow for the KVCacheManager to handle attention free models") and v1/engine/core.py then turns
    chunked prefill off.  So the engine allocates no paged KV cache, never prefix-caches or preempts for blocks,
    and hands every prompt to the model in one forward.
  * v1/worker/gpu/model_states/__init__.py `resolve_model_state_cls`: a model may bring its own `ModelState`
    (`get_model_state_cls`).  The runner tells it when a request gets a slot (`add_request`, with the request id
    and all token ids to prefill) and when the request ends or is preempted (`remove_request`), and merges what
    `prepare_inputs` returns into the keyword arguments of `forward`.  That is how the flat token batch of one
    engine step is mapped back to sequences here (`hybrid_batch`).

Per request the model holds one `Session` from the `SessionPool` (session.py).  `forward` feeds each request's
scheduled tokens to its session, one sequence at a time (batch size 1 per sequence; several requests in one step
run one after another).  A request whose prompt starts with a context the pool still holds only pays for the rest.

Limits, enforced at start where vLLM would otherwise fail later:
  --max-num-seqs must not exceed PluginConfig.max_sessions; no speculative decoding; no LoRA; text only;
  CUDA graphs / torch.compile do not apply (run with --enforce-eager); the CPU model runner refuses models with
  their own ModelState (v1/worker/cpu/model_states/__init__.py), so this class runs on the GPU runner only.
  A request that asks for prompt logprobs needs the hidden state of every prompt token, so it gets an empty
  session and pays for its whole prompt (no context reuse for that request).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np
import torch
from torch import nn

from .backend import TINY
from .config import load_config
from .session import Runtime, Session

log = logging.getLogger("hybrid_fa_vllm")
INSTANCES: list = []        # the model objects of this process (vLLM freezes the gc heap, so they are listed here)


@dataclass
class HybridBatch:
    """Which sequences the flat token batch of one engine step belongs to."""
    req_ids: list[str]
    query_start_loc: list[int]          # len(req_ids) + 1 offsets into the flat batch


@dataclass
class _Slot:
    req_id: str
    session: Session
    prefill_len: int
    reused: int
    fed: int = 0
    prompt_done: bool = False
    want_all: bool = False       # the caller reads the hidden state of every prompt token (prompt logprobs)


class HybridFlashNextForCausalLM(nn.Module):
    is_attention_free: ClassVar[Literal[True]] = True
    has_inner_state: ClassVar[Literal[True]] = True

    def __init__(self, *, vllm_config, prefix: str = ""):
        super().__init__()
        mc, sched = vllm_config.model_config, vllm_config.scheduler_config
        cfg = load_config()
        if sched.max_num_seqs > cfg.max_sessions:
            raise ValueError(
                f"--max-num-seqs={sched.max_num_seqs} exceeds HYBRID_FA_MAX_SESSIONS={cfg.max_sessions}: every "
                "running sequence holds its own state on the device; set them consistently")
        if getattr(vllm_config, "num_speculative_tokens", 0):
            raise NotImplementedError("speculative decoding: the per-sequence state cannot be rolled back")
        if vllm_config.lora_config is not None:
            raise NotImplementedError("LoRA")
        if cfg.backend == "tiny":       # the test model follows the config.json of the served directory
            hf = mc.hf_text_config.to_dict()
            tiny = {k: hf[k] for k in TINY if k in hf}
            tiny.update(device=str(vllm_config.device_config.device), dtype=str(mc.dtype).replace("torch.", ""))
            cfg.tiny = {**tiny, **cfg.tiny}
        rt = Runtime.from_config(cfg)
        # not a submodule: vLLM must not move, compile, quantise or weight-track the wrapped model
        object.__setattr__(self, "runtime", rt)
        object.__setattr__(self, "slots", {})
        self.stats = {"steps": 0, "tokens_fed": 0, "tokens_skipped": 0, "unmapped_batches": 0, "last_only_batches": 0}
        INSTANCES.append(self)
        log.info("hybrid_fa runtime: %s", rt.describe())

    # ---- vLLM model interface ----
    @classmethod
    def get_model_state_cls(cls):
        from .vllm_state import HybridModelState

        return HybridModelState

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        rt: Runtime = self.runtime
        return rt.lm.embed_tokens(input_ids.to(rt.device).long())

    def load_weights(self, weights) -> None:
        """The weights come with the runtime (see vllm_loader.py); returning None switches weight tracking off."""
        return None

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # the head may sit on another card than the one vLLM samples on (two-GPU placement of the loader)
        return self.runtime.logits(hidden_states).to(hidden_states.device)

    # ---- request lifecycle (called by HybridModelState) ----
    def open_request(self, req_id: str, prefill_token_ids, reuse_context: bool = True) -> None:
        rt: Runtime = self.runtime
        self.close_request(req_id)
        ids = np.asarray(prefill_token_ids, dtype=np.int32)
        session, reused = rt.pool.acquire(req_id, ids, reuse_context)
        self.slots[req_id] = _Slot(req_id, session, int(ids.size), reused, want_all=not reuse_context)
        log.info("request %s: %d prompt tokens, %d reused (%s), session %d", req_id, ids.size, reused,
                 session.source, session.id)

    def close_request(self, req_id: str) -> None:
        if self.slots.pop(req_id, None) is not None:
            self.runtime.pool.release(req_id)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, intermediate_tensors=None,
                inputs_embeds=None, hybrid_batch: HybridBatch | None = None, **kwargs) -> torch.Tensor:
        """Final hidden states [tokens, hidden] of the flat batch.  vLLM reads the rows of the tokens it samples
        from (the last one of each sequence), all rows only for prompt logprobs.  A batch longer than
        cfg.hidden_keep_max without such a request is therefore answered with a view that repeats each sequence's
        last hidden state (no tokens x hidden buffer: 5 GB at 1M tokens); batches without requests (vLLM's
        memory profiling run) with a view of zeros."""
        rt: Runtime = self.runtime
        n = input_ids.shape[0]
        self.stats["steps"] += 1
        loc = hybrid_batch.query_start_loc if hybrid_batch is not None else [0, n]
        jobs = []
        for j, req_id in enumerate(hybrid_batch.req_ids if hybrid_batch is not None else ()):
            slot = self.slots.get(req_id)
            if slot is not None and loc[j + 1] > loc[j]:
                jobs.append((slot, int(loc[j]), int(loc[j + 1])))
        if not jobs:                        # warm-up / profiling batches carry no requests
            self.stats["unmapped_batches"] += 1
            return torch.zeros(1, rt.hidden_size, device=input_ids.device, dtype=rt.dtype).expand(n, -1)
        ids = input_ids.detach().cpu().numpy().astype(np.int32)
        pos = positions.detach().reshape(-1, n)[0].cpu().numpy() if positions.dim() > 1 else positions.cpu().numpy()
        if n <= rt.cfg.hidden_keep_max or any(slot.want_all for slot, _, _ in jobs):
            out = torch.zeros(n, rt.hidden_size, device=input_ids.device, dtype=rt.dtype)
            for slot, a, b in jobs:
                self._advance(slot, ids[a:b], int(pos[a]), out[a:b])
            return out
        self.stats["last_only_batches"] += 1
        parts, at = [], 0
        zero = torch.zeros(1, rt.hidden_size, device=input_ids.device, dtype=rt.dtype)
        for slot, a, b in jobs:
            if a > at:
                parts.append(zero.expand(a - at, -1))
            self._advance(slot, ids[a:b], int(pos[a]), None)
            parts.append(slot.session.last_h.to(input_ids.device, rt.dtype)[None].expand(b - a, -1))
            at = b
        if n > at:
            parts.append(zero.expand(n - at, -1))
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def _advance(self, slot: _Slot, ids: np.ndarray, p: int, out: torch.Tensor | None) -> None:
        """Tokens `ids` of one sequence at positions [p, p + len): feed what the session does not hold yet.
        out: their hidden states go there; None: only the session's `last_h` is kept."""
        s = slot.session
        if p > s.n:
            raise RuntimeError(f"request {slot.req_id}: engine is at position {p}, the session holds {s.n} tokens")
        have = min(s.n - p, ids.size)       # leading tokens whose state is already there (reused context)
        if have and not np.array_equal(s.tokens[p:p + have], ids[:have]):
            raise RuntimeError(f"request {slot.req_id}: reused context differs from the tokens at position {p}")
        if have < ids.size:
            if out is None:
                s.feed(ids[have:], keep=False)
            else:
                s.feed(ids[have:], out=out[have:])
            slot.fed += ids.size - have
            self.stats["tokens_fed"] += ids.size - have
        elif s.n == p + ids.size and out is not None:   # everything reused: the state is at the last of these tokens
            out[-1] = s.last_h.to(out.device, out.dtype)
        elif s.n != p + ids.size:
            raise RuntimeError(f"request {slot.req_id}: tokens end at {p + ids.size}, the session is at {s.n}")
        self.stats["tokens_skipped"] += have
        if not slot.prompt_done and p + ids.size >= slot.prefill_len:
            slot.prompt_done = True
            self.runtime.pool.prompt_done(s, slot.fed)
