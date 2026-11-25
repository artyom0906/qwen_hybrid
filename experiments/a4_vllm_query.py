"""Ask a running native vLLM server (stock Qwen3.8-Flash-Next-NVFP4) for per-token log-probabilities of fixed prompts.

  python experiments/a4_vllm_query.py --snap <snapshot dir> --port 8012 --out runs/long/a4_vllm.json

Prompts are sent as token ids (/v1/completions), greedy, with prompt_logprobs (teacher-forced distribution at every
prompt position) and logprobs of the generated tokens.  The file is the input of experiments/a4_validate.py.
"""
import argparse
import json
import os
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--snap", required=True)
ap.add_argument("--port", type=int, default=8012)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="stock")
ap.add_argument("--max-tokens", type=int, default=48)
ap.add_argument("--top", type=int, default=5)
args = ap.parse_args()
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(args.snap)


def ids(s, n=None):
    x = tok(s, add_special_tokens=False).input_ids
    return x if n is None else x[:n]


with open(os.path.join(ROOT, "runs/long/book.txt"), encoding="utf-8-sig") as fh:
    book = fh.read()
with open(os.path.join(ROOT, "runs/speed/text.bin"), "rb") as fh:
    filler = fh.read(400_000).decode("utf-8", errors="ignore")
code = open(os.path.join(ROOT, "hybrid_attn/core.py")).read()
chat = tok.apply_chat_template(
    [{"role": "user", "content": "Explain how a hash map works and give a short C implementation of insert and lookup."}],
    tokenize=False, add_generation_prompt=True)
PROMPTS = {"book_a": ids(book[5000:20000], 1536), "book_b": ids(book[900000:910000], 768), "code": ids(code, 1280),
           "filler": ids(filler[100000:120000], 1024), "chat": ids(chat), "short": ids("The capital of France is")}
res = {"snap": args.snap, "prompts": {}}
for name, p in PROMPTS.items():
    body = {"model": args.model, "prompt": p, "max_tokens": args.max_tokens, "temperature": 0, "logprobs": args.top,
            "prompt_logprobs": args.top, "return_tokens_as_token_ids": True, "seed": 0}
    req = urllib.request.Request(f"http://localhost:{args.port}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=900).read())
    ch = r["choices"][0]
    lp = ch["logprobs"]
    gen = [int(t.split(":")[1]) for t in lp["tokens"]]
    res["prompts"][name] = {"prompt_ids": p, "gen_ids": gen, "gen_logprobs": lp["token_logprobs"],
                            "gen_top": [{k.split(":")[1]: v for k, v in d.items()} for d in lp["top_logprobs"]],
                            "prompt_logprobs": ch.get("prompt_logprobs") or r.get("prompt_logprobs")}
    pl = res["prompts"][name]["prompt_logprobs"]
    print(name, len(p), "prompt tokens,", len(gen), "generated; prompt_logprobs:", None if pl is None else len(pl), flush=True)
    json.dump(res, open(args.out, "w"))
print("done")
