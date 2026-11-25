"""End to end through the vLLM engine (in process: scheduler, GPU model runner, sampler) with the tiny model.

Needs a CUDA device: vLLM's CPU runner refuses models that bring their own ModelState.

    CUDA_VISIBLE_DEVICES=0 pytest tests/test_vllm_engine.py -s

(Platform detection on a host with broken NVML: see conftest.py.)
"""
import os

import numpy as np
import pytest
import torch

pytest.importorskip("vllm")
if not torch.cuda.is_available():
    pytest.skip("no CUDA device", allow_module_level=True)

ENV = dict(HYBRID_FA_BACKEND="tiny", HYBRID_FA_TOP_BLOCKS="8", HYBRID_FA_K_RAW="2", HYBRID_FA_WINDOW="8",
           HYBRID_FA_SINK="4", HYBRID_FA_MAX_SESSIONS="2", HYBRID_FA_PREFILL_CHUNK="64", HYBRID_FA_KERNEL="torch", HYBRID_FA_HIDDEN_KEEP_MAX="128",
           VLLM_ENABLE_V1_MULTIPROCESSING="0")
RNG = np.random.default_rng(1)
A = RNG.integers(3, 259, size=181).tolist()
B = RNG.integers(3, 259, size=97).tolist()
MORE = RNG.integers(3, 259, size=50).tolist()


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    os.environ.update(ENV)
    import tiny_model_dir
    from vllm import LLM

    from hybrid_fa_vllm import vllm_model

    d = tiny_model_dir.make(str(tmp_path_factory.mktemp("tiny")))
    llm = LLM(model=d, enforce_eager=True, max_num_seqs=2, max_model_len=2048, seed=0)
    assert len(vllm_model.INSTANCES) == 1
    return llm, vllm_model.INSTANCES[0]


def greedy(llm, prompts, n):
    from vllm import SamplingParams

    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], SamplingParams(max_tokens=n, temperature=0.0),
                        use_tqdm=False)
    return [list(o.outputs[0].token_ids) for o in outs]


def reference(rt, prompt, n):
    """The same sequence on a fresh session of the same runtime, outside vLLM."""
    from hybrid_fa_vllm.session import Session

    s = Session(rt, -1)
    s.feed(prompt)
    out = []
    for i in range(n):
        out.append(int(rt.logits(s.last_h[None]).argmax(-1)))
        if i + 1 < n:
            s.feed([out[-1]])
    return out


def test_engine_generates_and_reuses_context(engine):
    llm, model = engine
    rt, pool = model.runtime, model.runtime.pool
    assert str(rt.device).startswith("cuda") and pool.cfg.backend == "tiny"

    (out1,) = greedy(llm, [A], 8)
    assert out1 == reference(rt, A, 8)
    # vLLM reports a finished request to the runner with the NEXT step, so its session is still held here
    assert len(model.slots) == 1 and len(pool.busy) == 1
    assert model.stats["tokens_fed"] == len(A) + 7 and pool.stats["reused_live"] == 0

    # next turn of the same conversation: the engine schedules the whole prompt, the model feeds only the new part
    turn2 = A + out1 + MORE
    fed0 = model.stats["tokens_fed"]
    (out2,) = greedy(llm, [turn2], 6)
    assert pool.stats["reused_live"] == len(A) + 7
    assert model.stats["tokens_fed"] - fed0 == (1 + len(MORE)) + 5
    assert out2 == reference(rt, turn2, 6)

    # two sequences in one engine batch, one of them known
    fed0, reused0 = model.stats["tokens_fed"], pool.stats["reused_live"]
    o_b, o_t = greedy(llm, [B, turn2], 5)
    assert o_b == reference(rt, B, 5) and o_t == out2[:5]
    assert pool.stats["reused_live"] - reused0 == len(turn2)      # rewind to the mark at the prompt end
    assert model.stats["tokens_fed"] - fed0 == len(B) + 4 + 4
    assert len(pool.sessions) == 2 and len(model.slots) == 2      # the two requests of the last step
    # prompts above hidden_keep_max (128 here) were answered with last-token views, the short ones with full rows
    assert model.stats["last_only_batches"] >= 3


def test_prompt_logprobs_do_not_reuse_context(engine):
    """Prompt logprobs need every prompt position: such a request gets an empty session, so asking twice gives the
    same numbers although the context is cached by then."""
    from vllm import SamplingParams

    llm, model = engine
    pool = model.runtime.pool
    sp = SamplingParams(max_tokens=2, temperature=0.0, prompt_logprobs=1)
    greedy(llm, [B], 2)                                           # B is in the cache now
    reused0 = pool.stats["reused_live"]
    runs = [llm.generate([{"prompt_token_ids": B}], sp, use_tqdm=False)[0] for _ in range(2)]
    assert pool.stats["reused_live"] == reused0

    def flat(o):
        return [(t, round(lp.logprob, 3)) for d in o.prompt_logprobs[1:] for t, lp in sorted(d.items())]

    assert len(runs[0].prompt_logprobs) == len(B) and flat(runs[0]) == flat(runs[1])
    assert any(lp < -0.01 for _, lp in flat(runs[0]))
