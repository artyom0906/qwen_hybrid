"""ModelState of the GPU model runner for HybridFlashNextForCausalLM (interface:
vllm/v1/worker/gpu/model_states/interface.py).  It owns no tensors: it forwards the request lifecycle to the model
and labels every forward with the requests of the batch."""
from __future__ import annotations

from typing import Any

from vllm.v1.worker.gpu.model_states.interface import ModelState

from .vllm_model import HybridBatch


class HybridModelState(ModelState):
    supports_prompt_embeds = False

    def add_request(self, req_index: int, new_req_data) -> None:
        sp = new_req_data.sampling_params
        # prompt logprobs are read from the hidden states of all prompt tokens: no reused context for those
        want_all = sp is not None and getattr(sp, "prompt_logprobs", None) is not None
        self.model.open_request(new_req_data.req_id, new_req_data.prefill_token_ids, reuse_context=not want_all)

    def remove_request(self, req_id: str) -> None:      # finished, aborted or preempted
        self.model.close_request(req_id)

    def prepare_inputs_embeds(self, scheduled_encoder_inputs, input_batch, req_states):
        return None

    def prepare_inputs(self, input_batch, req_states) -> dict[str, Any]:
        n = input_batch.num_reqs
        return {"hybrid_batch": HybridBatch(list(input_batch.req_ids[:n]),
                                            input_batch.query_start_loc_np[:n + 1].tolist())}

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        return {}

    def prepare_attn(self, input_batch, cudagraph_mode, block_tables, slot_mappings, attn_groups, kv_cache_config,
                     for_capture: bool = False, ubatch_idx: int = 0) -> dict[str, Any]:
        return {}
