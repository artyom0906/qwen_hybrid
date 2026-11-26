"""Decode speed with expert weights in host memory, with and without the on-GPU expert cache
(hfa_native/expert_cache.py).  One engine per process; run it once per configuration and compare the outputs:

    python bench/expert_cache_bench.py --slots 0   --out runs/xc_off.json
    python bench/expert_cache_bench.py --slots 128 --out runs/xc_128.json --ref runs/xc_off.json

  chat     short chat prompt: decode tok/s from the 16- and 512-token requests (as run_engine.py), 129 tokens with
           logprobs for the comparison
  long     --long tokens of the book as context: time of a 1-token request (prefill), decode tok/s over 128 tokens,
           greedy tokens + logprobs; every request twice (the repeat also shows what the engine itself reproduces)
  code     the same on source code (the files of this project), a different set of popular experts
  prefill  1-token request on --prefill tokens of context (the cache is bypassed there: must not change)

--impl stock (default) uses vLLM's own model classes; --impl hfa registers the hybrid-attention classes first (their
HFA_* environment is the caller's business).  The cache is applied by this script, not by the model class.
"""
import argparse
import glob
import json
import os
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--slots", type=int, default=0, help="expert slots per layer, 0: cache off")
ap.add_argument("--impl", default="stock", choices=["stock", "hfa"])
ap.add_argument("--out", default=None)
ap.add_argument("--ref", default=None, help="result of the run without the cache: outputs are compared with it")
ap.add_argument("--model", default=None)
ap.add_argument("--long", type=int, default=4096)
ap.add_argument("--prefill", type=int, default=32768)
ap.add_argument("--phases", default="chat,long,code,prefill")
ap.add_argument("--offload-gb", type=float, default=54)
ap.add_argument("--kv-gb", type=float, default=2.0)
ap.add_argument("--batched-tokens", type=int, default=8192)
ap.add_argument("--book", default=None)
ap.add_argument("--engine-kwargs", default="", help="JSON of extra vllm.LLM arguments")
args = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import vllm.platforms as platforms  # noqa: E402

if not platforms.current_platform.device_type:      # host with broken NVML
    from vllm.platforms.cuda import CudaPlatform

    platforms._current_platform = CudaPlatform()
import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

from hfa_native import expert_cache  # noqa: E402

if args.impl == "hfa":
    import hfa_native

    hfa_native.register()
expert_cache.install(slots=args.slots)

res: dict = {"impl": args.impl, "args": vars(args),
             "env": {k: v for k, v in os.environ.items() if k.startswith("HFA_EXPERT_CACHE")}}


def save():
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1, default=str)


snap = args.model or sorted(glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/*")))[-1]
need_len = max(args.long, args.prefill) + 1024
kw = dict(model=snap, max_num_seqs=1, max_model_len=need_len, seed=0, enable_prefix_caching=False,
          disable_log_stats=False, kv_cache_memory_bytes=int(args.kv_gb * 2 ** 30), max_num_batched_tokens=args.batched_tokens)
if args.offload_gb > 0:
    kw.update(cpu_offload_gb=args.offload_gb, cpu_offload_params={"experts"}, engram_config={"disk_offload": True})
if args.engine_kwargs:
    kw.update(json.loads(args.engine_kwargs))
t0 = time.time()
llm = LLM(**kw)
res["engine_start_s"] = time.time() - t0
res["gpu_gb_after_start"] = torch.cuda.memory_allocated() / 2 ** 30
res["cache_after_start"] = expert_cache.describe(per_layer=False)
if expert_cache.CACHES:
    res["cache_layer0"] = expert_cache.CACHES[0].describe()
print("engine up in %.0fs, GPU %.2f GiB, cache %s" % (res["engine_start_s"], res["gpu_gb_after_start"],
                                                      json.dumps(res["cache_after_start"])), flush=True)
save()
tok = llm.get_tokenizer()


def sp(n, **k):
    return SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True, **k)


def timed(prompt_ids, params):
    torch.cuda.synchronize()
    t = time.time()
    out = llm.generate([{"prompt_token_ids": prompt_ids}], params, use_tqdm=False)
    dt = time.time() - t
    o, m = out[0].outputs[0], getattr(out[0], "metrics", None)
    # decode speed from the engine's own token timestamps: free of the prefill time, which varies by seconds
    # from request to request when the experts are read from host memory
    o.dec_tok_s = None
    if m is not None and m.first_token_ts and m.last_token_ts > m.first_token_ts and len(o.token_ids) > 1:
        o.dec_tok_s = (len(o.token_ids) - 1) / (m.last_token_ts - m.first_token_ts)
        o.ttft = m.first_token_ts - (m.scheduled_ts or m.queued_ts)
    return o, dt


def lp_rows(lps, ids):
    rows = []
    for d, t in zip(lps, ids):
        top = max(d.items(), key=lambda kv: kv[1].logprob)
        rows.append((d[t].logprob if t in d else None, int(top[0]), top[1].logprob))
    return rows


def cache_delta(fn):
    """Run fn; the cache counters of exactly that run (reads them back before and after)."""
    if not expert_cache.CACHES:
        return fn(), None
    expert_cache.reset_counters()
    r = fn()
    d = expert_cache.describe()
    rows = d.pop("per_layer")
    rates = [x["hits"] / max(x["hits"] + x["misses"], 1) for x in rows]
    d["layer_hit_rate_min"], d["layer_hit_rate_max"] = min(rates), max(rates)
    d["layer_hit_rates"] = [round(x, 4) for x in rates]
    return r, d


def same(a, b):
    """Two runs of one request: equal greedy tokens, largest difference of the logprobs."""
    n = next((i for i, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y), min(len(a["ids"]), len(b["ids"])))
    d = [abs(x[0] - y[0]) for x, y in zip(a["rows"][:n], b["rows"][:n]) if x[0] is not None and y[0] is not None]
    return {"tokens_equal": a["ids"] == b["ids"], "first_diff": None if a["ids"] == b["ids"] else n,
            "tokens": len(a["ids"]), "max_abs_dlogprob": max(d) if d else None,
            "logprobs_identical": a["ids"] == b["ids"] and all(tuple(x) == tuple(y) for x, y in zip(a["rows"], b["rows"]))}


def decode_run(ids, new=129):
    """1-token request, `new`-token request with logprobs twice, 1-token request again."""
    r = {"prompt_tokens": len(ids)}
    _, r["t1"] = timed(ids, sp(1))
    runs = []
    for _ in range(2):
        (o, t), cd = cache_delta(lambda: timed(ids, sp(new, logprobs=1)))
        runs.append({"t": t, "dec": o.dec_tok_s, "ttft": getattr(o, "ttft", None), "ids": list(o.token_ids), "rows": lp_rows(o.logprobs, list(o.token_ids)), "cache": cd})
    _, r["t1b"] = timed(ids, sp(1))
    r["t_new"] = [x["t"] for x in runs]
    r["decode_tok_s"] = (new - 1) / max(min(r["t_new"]) - min(r["t1"], r["t1b"]), 1e-9)
    r["decode_tok_s_first"] = (new - 1) / max(r["t_new"][0] - min(r["t1"], r["t1b"]), 1e-9)
    r["decode_tok_s_by_difference"], r["engine_decode_tok_s"] = r["decode_tok_s"], [x["dec"] for x in runs]
    r["ttft"] = [x["ttft"] for x in runs]
    if all(x["dec"] for x in runs):
        r["decode_tok_s"], r["decode_tok_s_first"] = max(x["dec"] for x in runs), runs[0]["dec"]
    r["ids"], r["rows"], r["text"] = runs[0]["ids"], runs[0]["rows"], o.text[:160]
    r["repeat"] = same(runs[0], runs[1])
    r["cache_first"], r["cache_repeat"] = runs[0]["cache"], runs[1]["cache"]
    r["gpu_gb_peak"] = torch.cuda.max_memory_allocated() / 2 ** 30
    return r


def show(name, r):
    c = r.get("cache_first") or {}
    print(f"{name}: prompt {r['prompt_tokens']} decode {r['decode_tok_s']:.1f} tok/s (first run "
          f"{r['decode_tok_s_first']:.1f}; by difference {r['decode_tok_s_by_difference']:.1f}; ttft {r['ttft']}), t1 {r['t1']:.3f}/{r['t1b']:.3f}s, hit rate {c.get('hit_rate')} "
          f"(layers {c.get('layer_hit_rate_min')}..{c.get('layer_hit_rate_max')}), repeat {r['repeat']} "
          f":: {r['text'][:60]!r}", flush=True)


def phase(name):
    def deco(fn):
        if name not in args.phases.split(","):
            return fn
        t = time.time()
        try:
            fn()
        except Exception:  # noqa: BLE001
            res[name + "_error"] = traceback.format_exc()
            print(f"PHASE {name} FAILED\n{res[name + '_error']}", flush=True)
        res[name + "_phase_s"] = time.time() - t
        save()
        return fn
    return deco


def book_tokens(n):
    path = args.book or os.path.join(ROOT, "runs", "long", "book.txt")
    if os.path.isfile(path):
        with open(path, encoding="utf-8-sig") as fh:
            ids = tok(fh.read(), add_special_tokens=False).input_ids
        res["book"] = "runs/long/book.txt" if not args.book else "given"
    else:
        text = " ".join(f"Item {i} of the list has the value {i * 7919 % 10007}." for i in range(20000))
        ids = tok(text, add_special_tokens=False).input_ids
        res["book"] = "synthetic"
    while len(ids) < n + 4000:
        ids = ids + ids
    return ids[1000:1000 + n]


def code_tokens(n):
    """Source code of this project; the tokens of the reference run when there is one (the files may change)."""
    if args.ref and os.path.isfile(args.ref):
        with open(args.ref) as fh:
            ids = json.load(fh).get("code", {}).get("prompt_ids")
        if ids and len(ids) == n:
            return ids
    text = ""
    for p in sorted(glob.glob(os.path.join(ROOT, "hybrid_attn", "*.py")) + glob.glob(os.path.join(ROOT, "kernels", "*", "*.py"))):
        with open(p, encoding="utf-8") as fh:
            text += fh.read() + "\n"
    ids = tok(text, add_special_tokens=False).input_ids
    if len(ids) < n + 200:
        raise RuntimeError(f"only {len(ids)} tokens of source code")
    return ids[100:100 + n]


MSG = [{"role": "user", "content": "Write a detailed explanation of how a hash map works, with a C implementation."}]
chat_ids = tok.apply_chat_template(MSG, tokenize=True, add_generation_prompt=True, enable_thinking=False)
if isinstance(chat_ids, dict) or hasattr(chat_ids, "input_ids"):
    chat_ids = chat_ids["input_ids"]
chat_ids = list(chat_ids)


@phase("chat")
def _chat():
    timed(chat_ids, sp(16))                                         # warm-up
    r = {"t16": [], "t512": []}
    for n in (16, 512, 16, 512):
        (o, t), cd = cache_delta(lambda: timed(chat_ids, sp(n)))
        r[f"t{n}"].append(t)
        if n == 512:
            r.setdefault("engine_decode_tok_s_512", []).append(o.dec_tok_s)
            r.setdefault("cache_512", []).append(cd)
            r.setdefault("ids_512", []).append(list(o.token_ids))
    r["decode_tok_s_512"] = 496 / (min(r["t512"]) - min(r["t16"]))
    r["decode_tok_s_512_first"] = 496 / (r["t512"][0] - min(r["t16"]))
    r["repeat_512_tokens_equal"] = r["ids_512"][0] == r["ids_512"][1]
    r.update(decode_run(chat_ids))
    res["chat"] = r
    c = (r["cache_512"][-1] or {})
    print(f"chat512: engine timestamps {r['engine_decode_tok_s_512']} tok/s; by difference {r['decode_tok_s_512']:.1f} tok/s (first run {r['decode_tok_s_512_first']:.1f}), "
          f"hit rate first/second run {(r['cache_512'][0] or {}).get('hit_rate')}/{c.get('hit_rate')}", flush=True)
    show("chat129", r)


@phase("long")
def _long():
    res["long"] = decode_run(book_tokens(args.long))
    show("long", res["long"])


@phase("code")
def _code():
    ids = code_tokens(args.long)
    res["code"] = decode_run(ids)
    res["code"]["prompt_ids"] = ids
    show("code", res["code"])


@phase("prefill")
def _prefill():
    ids = book_tokens(args.prefill)
    r = {"prompt_tokens": len(ids), "t1": []}
    for _ in range(2):
        (o, t), cd = cache_delta(lambda: timed(ids, sp(1, logprobs=1)))
        r["t1"].append(t)
        r["cache"] = cd and {k: cd[k] for k in ("hits", "misses", "loads")}
    r["ids"], r["rows"] = list(o.token_ids), lp_rows(o.logprobs, list(o.token_ids))
    res["prefill"] = r
    print(f"prefill: {len(ids)} tokens, 1-token request {r['t1']} s, cache activity {r['cache']}", flush=True)


res["gpu_gb_end"] = torch.cuda.memory_allocated() / 2 ** 30
res["gpu_gb_peak"] = torch.cuda.max_memory_allocated() / 2 ** 30
if expert_cache.CACHES:
    res["verify"] = expert_cache.verify()
    res["cache_calls"] = {k: sum(c.calls[k] for c in expert_cache.CACHES) for k in ("cached", "bypass")}
    res["pool_gib"] = sum(c.pool.pool_bytes for c in expert_cache.CACHES) / 2 ** 30
    print("verify", res["verify"], "python-side calls", res["cache_calls"], "pools %.2f GiB in %d layers"
          % (res["pool_gib"], len(expert_cache.CACHES)), flush=True)
if args.ref and os.path.isfile(args.ref):
    with open(args.ref) as fh:
        ref = json.load(fh)
    res["vs_ref"] = {}
    for name in ("chat", "long", "code", "prefill"):
        if name in res and name in ref:
            res["vs_ref"][name] = same(ref[name], res[name])
            res["vs_ref"][name]["ref_repeat"] = ref[name].get("repeat")
    if "ids_512" in res.get("chat", {}) and "ids_512" in ref.get("chat", {}):
        res["vs_ref"]["chat512_tokens_equal"] = [a == ref["chat"]["ids_512"][0] for a in res["chat"]["ids_512"]]
    print("vs_ref", json.dumps(res["vs_ref"]), flush=True)
print("gpu GiB end %.2f peak %.2f" % (res["gpu_gb_end"], res["gpu_gb_peak"]), flush=True)
save()
print("done", flush=True)
