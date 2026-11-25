"""A small random UNQUANTISED Qwen4Exp text model (bf16; same layer kinds and the attention / indexer dimensions of
Qwen3.8-Flash-Next: 24 / 2 heads of 256, 4 index heads of 128, blocks of 4) through three implementations:

  hf      transformers' Qwen4ExpForCausalLM, teacher-forced (the reference of the layer's arithmetic)
  stock   vLLM 0.34.0's native model
  hfa     vLLM with hfa_native (plain QSA: k_raw = top_blocks, window = sink = 0)

    python tests/tiny_engine.py make DIR            write the model directory
    python tests/tiny_engine.py run DIR stock|hfa OUT.json
    python tests/tiny_engine.py hf DIR OUT.json
    python tests/tiny_engine.py cmp A.json B.json

Without the NVFP4 experts there is no W4A4 amplification of rounding differences, so the three must agree closely:
this isolates the attention path (selection, cache, kernel, weight packing, RoPE) from the quantised MoE.
The indexer budget is the checkpoint's 2048 tokens (vLLM's top-k op takes k = 512 / 1024 / 2048 only), so the
3200-token prompt is inside the selecting regime from token 2052 on.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

TINY = dict(vocab_size=300, hidden_size=128, num_hidden_layers=8, num_attention_heads=24, num_key_value_heads=2,
            head_dim=256, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=4,
            linear_num_value_heads=8, moe_intermediate_size=64, shared_expert_intermediate_size=64, num_experts=8,
            num_experts_per_tok=2, hc_count=2, hc_lowrank=14, ple_layer_ids=[2], ngram_vocab_size_base=500,
            make_ngram_vocab_size_divisible_by=8, split_ngram_parts=2, heads_per_ngram=2, indexer_n_heads=4,
            indexer_kv_heads=1, indexer_head_dim=128, indexer_budget=2048, indexer_compress_ratio=4,
            max_position_embeddings=1 << 16, eos_token_id=1, bos_token_id=0, pad_token_id=2,
            output_gate_type="sigmoid", partial_rotary_factor=0.25, rope_parameters={"partial_rotary_factor": 0.25, "rope_theta": 10000000,
                                                         "rope_type": "default"})
# hc_lowrank + hc_count is a multiple of 16: vLLM pads the merged hyper-connection GEMM to 16 rows and its strict
# weight check (unquantised checkpoints only) then misses the padding shard (nvidia/hyperconnection.py:101)
# ple_layer_ids = [2] as in the checkpoint: the PLE prefetch of a layer starts before the layer in front of it runs
# (nvidia/model.py:584), so a PLE layer right behind a QSA layer would straddle the host-side break
N_PROMPT, N_NEW = 3200, 48


def prompt():
    import numpy as np

    return np.random.default_rng(5).integers(3, 259, size=N_PROMPT).tolist()


def make(path):
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen4ExpTextConfig
    import transformers.models.qwen4_exp.modeling_qwen4_exp as M

    os.makedirs(path, exist_ok=True)
    torch.manual_seed(0)
    cfg = Qwen4ExpTextConfig(**TINY)
    model = M.Qwen4ExpForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in model.named_parameters():        # away from the near-zero default init: every path matters
            if p.dim() >= 2:
                p.normal_(0, 0.5 / (p.shape[-1] ** 0.5))
            elif "norm" in n or "bias" in n:
                p.normal_(0, 0.05)
    model.to(torch.bfloat16).save_pretrained(path)
    c = json.load(open(os.path.join(path, "config.json")))
    c.update(architectures=["Qwen4ExpForCausalLM"], dtype="bfloat16")
    json.dump(c, open(os.path.join(path, "config.json"), "w"), indent=1)
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {"<bos>": 0, "<eos>": 1, "<pad>": 2, **{ch: i + 3 for i, ch in enumerate(alphabet)}}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>")
    fast.save_pretrained(path)
    print("wrote", path, "layer types", cfg.layer_types)


def rows(lps, ids):
    out = []
    for d, t in zip(lps, ids):
        if d is None:
            out.append(None)
            continue
        top = max(d.items(), key=lambda kv: kv[1].logprob)
        out.append((round(d[t].logprob, 5) if t in d else None, int(top[0]), round(top[1].logprob, 5)))
    return out


def run(path, impl, out):
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import vllm.platforms as platforms

    if not platforms.current_platform.device_type:
        from vllm.platforms.cuda import CudaPlatform

        platforms._current_platform = CudaPlatform()
    from vllm import LLM, SamplingParams

    if impl == "hfa":
        import hfa_native

        hfa_native.register()
    llm = LLM(model=path, max_num_seqs=2, max_model_len=8192, seed=0, enable_prefix_caching=False,
              kv_cache_memory_bytes=1 << 30)
    ids = prompt()
    res = {"impl": impl}
    o = llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1),
                     use_tqdm=False)[0]
    res["plp"] = rows(o.prompt_logprobs, ids)
    g = llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=N_NEW, temperature=0.0, logprobs=1,
                                                                ignore_eos=True), use_tqdm=False)[0].outputs[0]
    res["gen_ids"] = list(g.token_ids)
    res["gen"] = rows(g.logprobs, list(g.token_ids))
    two = llm.generate([{"prompt_token_ids": ids}, {"prompt_token_ids": ids[:2700]}],
                       SamplingParams(max_tokens=24, temperature=0.0, ignore_eos=True), use_tqdm=False)
    res["batch2_first_equals_single"] = list(two[0].outputs[0].token_ids) == res["gen_ids"][:24]
    if impl == "hfa":
        from hfa_native.hub import HUBS

        res["hub"] = HUBS[0].describe()
    json.dump(res, open(out, "w"), default=str)
    print(impl, "gen", res["gen_ids"][:16], "batch2 ok", res["batch2_first_equals_single"], flush=True)


def hf(path, out):
    import torch
    import transformers.models.qwen4_exp.modeling_qwen4_exp as M

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = M.Qwen4ExpForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(dev).eval()
    ids = prompt()
    res = {"impl": "hf"}
    with torch.no_grad():
        x = torch.tensor([ids], device=dev)
        lp = torch.log_softmax(model(input_ids=x, use_cache=False).logits[0].float(), -1)
        r = [None]
        for i in range(1, len(ids)):
            top = int(lp[i - 1].argmax())
            r.append((round(float(lp[i - 1, ids[i]]), 5), top, round(float(lp[i - 1, top]), 5)))
        res["plp"] = r
        cur, gen, g = list(ids), [], []
        for _ in range(N_NEW):                       # greedy, whole sequence every step (no cache: the reference)
            l = torch.log_softmax(model(input_ids=torch.tensor([cur], device=dev), use_cache=False).logits[0, -1].float(), -1)
            t = int(l.argmax())
            gen.append(t)
            g.append((round(float(l[t]), 5), t, round(float(l[t]), 5)))
            cur.append(t)
        res["gen_ids"], res["gen"] = gen, g
    json.dump(res, open(out, "w"))
    print("hf gen", gen[:16], flush=True)


def cmp(a, b):
    import numpy as np

    A, B = json.load(open(a)), json.load(open(b))

    def stat(ra, rb, lo=0):
        d, agree, n = [], 0, 0
        for i, (x, y) in enumerate(zip(ra, rb)):
            if i < lo or x is None or y is None:
                continue
            n += 1
            agree += x[1] == y[1]
            if x[0] is not None and y[0] is not None:
                d.append(abs(x[0] - y[0]))
        d = np.array(d) if d else np.zeros(1)
        return {"n": n, "top1_agree": round(agree / max(n, 1), 4), "mean": round(float(d.mean()), 5),
                "p99": round(float(np.quantile(d, 0.99)), 4), "max": round(float(d.max()), 4)}

    pre = 0
    for x, y in zip(A["gen_ids"], B["gen_ids"]):
        if x != y:
            break
        pre += 1
    print(json.dumps({"pair": [A["impl"], B["impl"]], "plp_first_2000": stat(A["plp"][:2000], B["plp"][:2000]),
                      "plp_from_2200": stat(A["plp"], B["plp"], 2200), "gen_common_prefix": f"{pre}/{len(A['gen_ids'])}",
                      "gen": stat(A["gen"][:pre], B["gen"][:pre])}))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"make": lambda: make(sys.argv[2]), "run": lambda: run(sys.argv[2], sys.argv[3], sys.argv[4]),
     "hf": lambda: hf(sys.argv[2], sys.argv[3]), "cmp": lambda: cmp(sys.argv[2], sys.argv[3])}[cmd]()
