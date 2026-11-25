"""vLLM engine (in process) on the real Qwen3.8-Flash-Next checkpoint through this plugin.  Manual script.

  FLASHNEXT_DIR=... HYBRID_FA_GPUS=0 [HYBRID_FA_STUDENT_CKPT=...] python tests/smoke_vllm_real.py [--plain]

--plain serves plain QSA (k_raw = top_blocks, window = sink = 0: no student needed).  The equivalent server:

  VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 vllm serve <snapshot dir> --hf-overrides '{"architectures": ["HybridFlashNextForCausalLM"]}' \
      --load-format hybrid_fa --enforce-eager --max-num-seqs 2 --max-model-len 1048576 --max-num-batched-tokens 1048576
"""
import argparse
import glob
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--plain", action="store_true")
ap.add_argument("--model", default=None)
ap.add_argument("--max-model-len", type=int, default=8192)
ap.add_argument("--new", type=int, default=32)
ap.add_argument("--long", type=int, default=0, help="also: a prompt of this many book tokens, then the next turn")
ap.add_argument("--book", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs", "long", "book.txt"))
ap.add_argument("--out", default=None)
args = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("HYBRID_FA_MAX_SESSIONS", "2")
if args.plain:
    os.environ.update(HYBRID_FA_K_RAW="512", HYBRID_FA_WINDOW="0", HYBRID_FA_SINK="0")

import vllm.platforms as platforms  # noqa: E402

if not platforms.current_platform.device_type:      # NVML broken on this host; CUDA itself works
    from vllm.platforms.cuda import CudaPlatform

    platforms._current_platform = CudaPlatform()
from vllm import LLM, SamplingParams  # noqa: E402

import hybrid_fa_vllm  # noqa: E402
from hybrid_fa_vllm import vllm_model  # noqa: E402

snap = args.model or sorted(glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/*")))[-1]
t0 = time.time()
llm = LLM(model=snap, hf_overrides={"architectures": [hybrid_fa_vllm.ARCH]}, load_format=hybrid_fa_vllm.LOAD_FORMAT,
          enforce_eager=True, max_num_seqs=2, max_model_len=max(args.max_model_len, args.long + 8192),
          max_num_batched_tokens=max(args.max_model_len, args.long + 8192), seed=0)
model = vllm_model.INSTANCES[0]
res = {"engine_start_s": time.time() - t0, "runtime": model.runtime.describe()}
sp = SamplingParams(max_tokens=args.new, temperature=0.0)
msgs = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
kw = dict(chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
t = time.time()
o1 = llm.chat(msgs, sp, **kw)[0]
res["turn1"] = {"text": o1.outputs[0].text, "prompt_tokens": len(o1.prompt_token_ids), "s": time.time() - t,
                "finish": o1.outputs[0].finish_reason}
msgs += [{"role": "assistant", "content": o1.outputs[0].text}, {"role": "user", "content": "And why are sunsets red?"}]
t = time.time()
o2 = llm.chat(msgs, sp, **kw)[0]
res["turn2"] = {"text": o2.outputs[0].text, "prompt_tokens": len(o2.prompt_token_ids), "s": time.time() - t}
if args.long:
    tok = model.runtime.tokenizer
    with open(args.book, encoding="utf-8-sig") as fh:
        book = tok(fh.read(), add_special_tokens=False).input_ids
    while len(book) < args.long + 4000:
        book = book + book
    p1 = book[1000:1000 + args.long]
    fed0 = model.stats["tokens_fed"]
    t = time.time()
    l1 = llm.generate([{"prompt_token_ids": p1}], sp, use_tqdm=False)[0]
    out1 = list(l1.outputs[0].token_ids)
    res["long1"] = {"prompt_tokens": len(p1), "s": time.time() - t, "fed": model.stats["tokens_fed"] - fed0,
                    "text": l1.outputs[0].text[:120]}
    p2 = p1 + out1 + book[1000 + args.long:1000 + args.long + 2000]
    fed0, reused0 = model.stats["tokens_fed"], model.runtime.pool.stats["reused_live"]
    t = time.time()
    l2 = llm.generate([{"prompt_token_ids": p2}], sp, use_tqdm=False)[0]
    res["long2"] = {"prompt_tokens": len(p2), "s": time.time() - t, "fed": model.stats["tokens_fed"] - fed0,
                    "reused": model.runtime.pool.stats["reused_live"] - reused0, "text": l2.outputs[0].text[:120]}
res["model_stats"], res["pool"] = model.stats, model.runtime.pool.describe()
if args.out:
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
print("done")
