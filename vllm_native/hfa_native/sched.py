"""Scheduler side of the context reuse (HFA_REUSE=1, hub.py).

vLLM's prefix cache is a pool of hash-addressed blocks; for this model (QSA caches dropped, HFA_NO_KV) the blocks
are the states of the GDN / PLE layers at block boundaries ("Mamba align" checkpoints,
v1/core/single_type_kv_cache_manager.py MambaManager).  A new request whose prompt begins with the tokens of
*any* checkpoint still in the pool is started there (`num_computed_tokens` of its NewRequestData).  Our caches
exist for one context only, the last request the model state closed, so a hit is usable only inside the prefix the
new prompt shares with that context.  `HfaScheduler` keeps the token ids of that context (the scheduler frees a
request before the worker closes it, in the same order) and passes the length of the shared prefix as the upper
bound of the prefix-cache lookup (`KVCacheManager.get_computed_blocks(request, max_cache_hit_length)`); vLLM then
returns the deepest checkpoint below it, or none.

Needs --max-num-seqs 1 (model._check): then "the last request freed here" and "the last request closed by the
model state" are the same request.  The scheduler and the model live in one process (no tensor / pipeline
parallelism), model._attach installs the class through `scheduler_config.scheduler_cls`.
"""
from __future__ import annotations

import logging

import numpy as np

from vllm.v1.core.sched.scheduler import Scheduler

log = logging.getLogger("hfa_native")
INSTANCES: list = []


def shared_prefix(a: np.ndarray, b: np.ndarray) -> int:
    n = min(len(a), len(b))
    diff = np.flatnonzero(a[:n] != b[:n])
    return int(diff[0]) if diff.size else n


class HfaScheduler(Scheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._hfa_kept: np.ndarray | None = None       # token ids of the computed tokens of the last freed request
        self._hfa_started: set[str] = set()            # requests the worker has been given
        self.hfa_stats = {"lookups": 0, "limited_to_0": 0, "hits": 0, "hit_tokens": 0}
        INSTANCES.append(self)
        log.info("hfa_native: HfaScheduler (prefix-cache hits limited to the kept context)")

    # ---- which context the worker keeps ----
    def _hfa_note(self, request) -> None:
        if request.request_id in self._hfa_started:
            self._hfa_started.discard(request.request_id)
            n = int(request.num_computed_tokens)
            self._hfa_kept = np.asarray(request.all_token_ids[:n], dtype=np.int32) if n > 0 else None

    def _free_request(self, request, *args, **kwargs):
        self._hfa_note(request)
        return super()._free_request(request, *args, **kwargs)

    def _preempt_request(self, request, *args, **kwargs):
        self._hfa_note(request)                        # the worker closes a preempted request too
        return super()._preempt_request(request, *args, **kwargs)

    def schedule(self, *args, **kwargs):
        out = super().schedule(*args, **kwargs)
        for r in out.scheduled_new_reqs:
            self._hfa_started.add(r.req_id)
            if r.num_computed_tokens:
                self.hfa_stats["hits"] += 1
                self.hfa_stats["hit_tokens"] += int(r.num_computed_tokens)
        return out

    # ---- the lookup ----
    def _get_local_prefix_cache_hit(self, request, max_cache_hit_length=None):
        kept = self._hfa_kept
        limit = 0
        if kept is not None and request.prompt_token_ids is not None:
            limit = shared_prefix(kept, np.asarray(request.all_token_ids[:len(kept)], dtype=np.int32))
        self.hfa_stats["lookups"] += 1
        self.hfa_stats["limited_to_0"] += limit == 0
        if max_cache_hit_length is not None:
            limit = min(limit, max_cache_hit_length)
        return super()._get_local_prefix_cache_hit(request, limit)
