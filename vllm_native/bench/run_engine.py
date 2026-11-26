"""vLLM engine in process on the real Qwen3.8-Flash-Next checkpoint: stock native model or hfa_native.

    python bench/run_engine.py --impl stock|hfa --out runs/NAME.json [--long 4096,131072] [--modes native,shadow,ours]

Phases (each is wrapped: a failure is recorded and the next phase runs):
  chat      the chat prompt of vllm_plugin/job_native.sh, greedy, 16 and 512 new tokens (ignore_eos): decode tok/s =
            496 / (t512 - t16), and 512 / t512 as job_native.sh reports it.  With --modes (hfa, HFA_NATIVE_BODY=1)
            once per mode of the break.
  plp       teacher-forced: prompt logprobs of a --plp-tokens book prompt (the logprob of every actual next
            token and the top-1 token), written to the output for bench/compare.py
  gen       greedy continuation of that prompt, --gen-new tokens with logprobs
  long      per length in --long: time of a 1-token request (prefill + 1 step), of a 129-token request, decode
            tok/s from the difference
  reuse     (--prefix-caching, --max-num-seqs 1; hfa: HFA_REUSE=1) per length in --long: a follow-up request (the
            prompt + its greedy continuation + a new turn) continued from the previous request's context against
            the same request run cold: time of a 1-token request, greedy tokens and logprobs
  ts        (HFA_TWO_STAGE=1) per length in --long: the native two-stage lists of the last prefill chunk against
            the research implementation on the same inputs
"""
import os as _os
if _os.environ.get("HFA_PIN_ARENA") == "1":          # pinned arenas for vLLM's expert offload (pin_arena.py)
    import importlib.util as _ilu
    _sp = _ilu.spec_from_file_location("hfa_pin_arena", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../hfa_native/pin_arena.py"))
    _pa = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_pa); _pa.install()
import argparse
import glob
import json
import os
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--impl", default="hfa", choices=["stock", "hfa", "plugin"],
                help="stock: vLLM's native model; hfa: this package; plugin: the eager vllm_plugin (HYBRID_FA_* env)")
ap.add_argument("--model", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--max-model-len", type=int, default=32768)
ap.add_argument("--max-num-seqs", type=int, default=4)
ap.add_argument("--long", default="")
ap.add_argument("--modes", default="")
ap.add_argument("--plp-tokens", type=int, default=5000)
ap.add_argument("--gen-new", type=int, default=64)
ap.add_argument("--phases", default="chat,plp,gen,long")
ap.add_argument("--cudagraph-mode", default=None, help="e.g. PIECEWISE, NONE (default: vLLM's)")
ap.add_argument("--kv-gb", type=float, default=None, help="--kv-cache-memory-bytes in GiB")
ap.add_argument("--batched-tokens", type=int, default=None)
ap.add_argument("--phase-modes", default="", help="hfa: mode of the break per phase, e.g. plp=shadow:ours,gen=ours")
ap.add_argument("--variants", default="", help="hfa, long phase: extra decode runs, e.g. sort=0,topk=coop,sort=0+topk=coop")
ap.add_argument("--timing", action="store_true", help="hfa: time the breaks of one extra chat run (synchronises)")
ap.add_argument("--book", default=None)
ap.add_argument("--prefix-caching", action="store_true", help="vLLM's prefix caching on (hfa: with HFA_REUSE=1)")
ap.add_argument("--engine-kwargs", default="", help='JSON of extra vllm.LLM arguments, e.g. {"cpu_offload_gb": 50, '
                '"cpu_offload_params": ["experts"], "engram_config": {"disk_offload": true}}')
args = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (os.path.abspath(os.path.join(HERE, "..")),
                                                       os.environ.get("PYTHONPATH")) if p)
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
long_lens = [int(x) for x in args.long.split(",") if x]
need_len = max([args.max_model_len, args.plp_tokens + 1024] + [n + 1024 for n in long_lens])
if need_len > 262144:
    os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")

import vllm.platforms as platforms  # noqa: E402

if not platforms.current_platform.device_type:      # host with broken NVML
    from vllm.platforms.cuda import CudaPlatform

    platforms._current_platform = CudaPlatform()
import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

if args.impl == "hfa":
    import hfa_native

    hfa_native.register()

res: dict = {"impl": args.impl, "args": vars(args),
             "env": {k: v for k, v in os.environ.items() if k.startswith(("HFA_", "HYBRID_FA_"))}}


def save():
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1, default=str)


snap = args.model or sorted(glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/*")))[-1]
kw = dict(model=snap, max_num_seqs=args.max_num_seqs, max_model_len=need_len, seed=0, enable_prefix_caching=args.prefix_caching)
if args.impl == "plugin":                       # as vllm_plugin/tests/smoke_vllm_real.py
    import hybrid_fa_vllm

    hybrid_fa_vllm.register()
    kw = dict(model=snap, hf_overrides={"architectures": [hybrid_fa_vllm.ARCH]}, load_format=hybrid_fa_vllm.LOAD_FORMAT,
              enforce_eager=True, max_num_seqs=2, max_model_len=need_len, max_num_batched_tokens=need_len, seed=0)
if args.cudagraph_mode:
    kw["compilation_config"] = {"cudagraph_mode": args.cudagraph_mode}
if args.kv_gb:
    kw["kv_cache_memory_bytes"] = int(args.kv_gb * 2 ** 30)
if args.batched_tokens:
    kw["max_num_batched_tokens"] = args.batched_tokens
if args.engine_kwargs:
    extra = json.loads(args.engine_kwargs)
    if "cpu_offload_params" in extra:
        extra["cpu_offload_params"] = set(extra["cpu_offload_params"])
    kw.update(extra)
t0 = time.time()
llm = LLM(**kw)
res["engine_start_s"] = time.time() - t0
hub = None
if args.impl == "hfa":
    from hfa_native import seggraph
    from hfa_native.hub import HUBS

    if HUBS:
        hub = HUBS[0]
        res["seggraph"] = dict(seggraph.STATS)
        res["hub0"] = hub.describe()
    else:                                    # the model lives in worker processes (pipeline parallelism): no hub
        res["hub0"] = "in worker processes"  # here, the phases measure it like the stock model
        args.impl = "stock"
save()
tok = llm.get_tokenizer()


def sp(n, **k):
    return SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True, **k)


def timed(prompts, params):
    torch.cuda.synchronize()
    t = time.time()
    out = llm.generate(prompts, params, use_tqdm=False)
    return out, time.time() - t


def set_mode(spec):
    parts = spec.split(":")
    hub.mode, hub.use = parts[0], (parts[1] if len(parts) > 1 else "ours")
    hub.shadow_acc.clear()


VARIANTS = [v for v in args.variants.split(",") if v]


def apply_variant(var):
    """Another builder of the decode step: sort=0|1, topk=torch|coop, fused=0|1, joined by '+'."""
    saved = [(p.sort_lists, p.topk, p.fused) for p in hub.params.values()]
    for p in hub.params.values():
        for kv in var.split("+"):
            key, val = kv.split("=")
            if key == "sort":
                p.sort_lists = val == "1"
            elif key == "topk":
                p.topk = val
            elif key == "fused":
                p.fused = hub.fused if val == "1" else None
    return saved


def restore_variant(saved):
    for p, (a_, b_, c_) in zip(hub.params.values(), saved):
        p.sort_lists, p.topk, p.fused = a_, b_, c_


PHASE_MODES = dict(x.split("=") for x in args.phase_modes.split(",") if x)


def phase(name):
    def deco(fn):
        if name not in args.phases.split(","):
            return fn
        t = time.time()
        if hub is not None and name in PHASE_MODES:
            set_mode(PHASE_MODES[name])
        try:
            fn()
        except Exception:  # noqa: BLE001
            res[name + "_error"] = traceback.format_exc()
            print(f"PHASE {name} FAILED\n{res[name + '_error']}", flush=True)
        res[name + "_phase_s"] = time.time() - t
        if hub is not None:
            res["hub_after_" + name] = hub.describe()
        save()
        print(f"phase {name} done in {time.time() - t:.1f}s", flush=True)
        return fn
    return deco


MSG = [{"role": "user", "content": "Write a detailed explanation of how a hash map works, with a C implementation."}]
chat_ids = tok.apply_chat_template(MSG, tokenize=True, add_generation_prompt=True, enable_thinking=False)
if isinstance(chat_ids, dict) or hasattr(chat_ids, "input_ids"):
    chat_ids = chat_ids["input_ids"]
chat_ids = list(chat_ids)
res["chat_prompt_tokens"] = len(chat_ids)


def book_tokens(n):
    path = args.book or os.path.join(ROOT, "runs", "long", "book.txt")
    if os.path.isfile(path):
        with open(path, encoding="utf-8-sig") as fh:
            ids = tok(fh.read(), add_special_tokens=False).input_ids
        res["book"] = path
    else:
        text = " ".join(f"Item {i} of the list has the value {i * 7919 % 10007}." for i in range(20000))
        ids = tok(text, add_special_tokens=False).input_ids
        res["book"] = "synthetic"
    while len(ids) < n + 4000:
        ids = ids + ids
    return ids[1000:1000 + n]


def chat_speed(tag):
    r = {}
    for n in (16, 512, 16, 512):
        out, t = timed([{"prompt_token_ids": chat_ids}], sp(n))
        r.setdefault(f"t{n}", []).append(t)
        r["text"] = out[0].outputs[0].text[:200]
        r["ids"] = list(out[0].outputs[0].token_ids)[:64]
    t16, t512 = min(r["t16"]), min(r["t512"])
    r["decode_tok_s"] = 496 / (t512 - t16)
    r["total_tok_s_512"] = 512 / t512
    res.setdefault("chat", {})[tag] = r
    print(f"chat[{tag}] decode {r['decode_tok_s']:.1f} tok/s, 512/t512 {r['total_tok_s_512']:.1f}, t16 {t16:.3f}s "
          f"t512 {t512:.3f}s :: {r['text'][:80]!r}", flush=True)


def break_profile(prompts, n):
    """Host seconds in the breaks (no synchronisation), then device + host seconds per part (synchronised)."""
    from hfa_native import cache as C

    r = {}
    for sync in (False, True):
        hub.host_time, C.PROF, C.PROF_SYNC = [0.0, 0], {}, sync
        s0 = dict(hub.stats)
        try:
            _, t = timed(prompts, sp(n))
        finally:
            ht, prof = hub.host_time, C.PROF
            hub.host_time, C.PROF, C.PROF_SYNC = None, None, False
        steps = hub.stats["steps"] - s0["steps"]
        calls = max(ht[1], 1)
        r["sync" if sync else "host"] = {
            "total_s": t, "steps": steps, "break_ms_per_step": 1e3 * ht[0] / steps, "break_us_per_call": 1e6 * ht[0] / calls,
            "parts_us_per_call": {k: round(1e6 * v / calls, 1) for k, v in prof.items()}}
    print("break profile", json.dumps(r), flush=True)
    return r


@phase("chat")
def _chat():
    timed([{"prompt_token_ids": chat_ids}], sp(16))            # warm-up
    modes = [m for m in args.modes.split(",") if m]
    if hub is None or not modes:
        chat_speed(hub.mode if hub is not None else "stock")
    else:
        for m in modes:
            set_mode(m)
            chat_speed(m)
            res["chat"][m]["hub"] = hub.describe()
    for var in VARIANTS if hub is not None else []:
        saved = apply_variant(var)
        try:
            chat_speed(hub.mode + "|" + var)
        finally:
            restore_variant(saved)
    if hub is not None and args.timing:
        res["host_timing"] = break_profile([{"prompt_token_ids": chat_ids}], 256)


def lp_rows(lps, ids):
    """Per position: (logprob of the actual token, top-1 token, top-1 logprob)."""
    rows = []
    for d, t in zip(lps, ids):
        if d is None:
            rows.append(None)
            continue
        top = max(d.items(), key=lambda kv: kv[1].logprob)
        rows.append((round(d[t].logprob, 5) if t in d else None, int(top[0]), round(top[1].logprob, 5)))
    return rows


@phase("plp")
def _plp():
    ids = book_tokens(args.plp_tokens)
    out, t = timed([{"prompt_token_ids": ids}], sp(1, prompt_logprobs=1))
    res["plp"] = {"tokens": len(ids), "s": t, "rows": lp_rows(out[0].prompt_logprobs, ids)}
    print(f"plp {len(ids)} tokens {t:.2f}s", flush=True)


@phase("self")
def _self():
    """Noise floor inside one engine: (a) the same teacher-forced prompt twice; (b) the tokens of a greedy
    continuation scored on the decode path (their logprobs when generated) and on the prefill path (prompt
    logprobs of prompt + continuation)."""
    ids = book_tokens(args.plp_tokens)
    a, _ = timed([{"prompt_token_ids": ids}], sp(1, prompt_logprobs=1))
    b, _ = timed([{"prompt_token_ids": ids}], sp(1, prompt_logprobs=1))
    ra, rb = lp_rows(a[0].prompt_logprobs, ids), lp_rows(b[0].prompt_logprobs, ids)
    d = [abs(x[0] - y[0]) for x, y in zip(ra, rb) if x and y and x[0] is not None and y[0] is not None]
    r = {"repeat_max": max(d), "repeat_mean": sum(d) / len(d), "repeat_top1_agree": sum(
        x[1] == y[1] for x, y in zip(ra, rb) if x and y) / max(1, sum(1 for x, y in zip(ra, rb) if x and y))}
    g, _ = timed([{"prompt_token_ids": ids}], sp(256, logprobs=1))
    o = g[0].outputs[0]
    gen = list(o.token_ids)
    dec = lp_rows(o.logprobs, gen)
    full, _ = timed([{"prompt_token_ids": ids + gen}], sp(1, prompt_logprobs=1))
    pre = lp_rows(full[0].prompt_logprobs, ids + gen)[len(ids):]
    d = sorted(abs(x[0] - y[0]) for x, y in zip(dec, pre) if x and y and x[0] is not None and y[0] is not None)
    r.update(decode_vs_prefill={"n": len(d), "mean": sum(d) / len(d), "median": d[len(d) // 2],
                                "p99": d[int(len(d) * 0.99)], "max": d[-1],
                                "top1_agree": sum(x[1] == y[1] for x, y in zip(dec, pre) if x and y) / len(dec)})
    res["self"] = r
    print("self", json.dumps(r), flush=True)


@phase("gen")
def _gen():
    ids = book_tokens(args.plp_tokens)
    out, t = timed([{"prompt_token_ids": ids}], sp(args.gen_new, logprobs=5))
    o = out[0].outputs[0]
    res["gen"] = {"s": t, "ids": list(o.token_ids), "text": o.text[:300],
                  "rows": lp_rows(o.logprobs, list(o.token_ids)),
                  "top": [{int(k): round(v.logprob, 5) for k, v in d.items()} for d in o.logprobs]}
    print(f"gen {t:.2f}s {o.text[:100]!r}", flush=True)


@phase("long")
def _long():
    res["long"] = {}
    for n in long_lens:
        ids = book_tokens(n)
        r = {}
        try:
            _, r["t1"] = timed([{"prompt_token_ids": ids}], sp(1))
            out, r["t129"] = timed([{"prompt_token_ids": ids}], sp(129, logprobs=1))
            # the first 129-token request at a new context width pays one-off allocations in its first decode
            # step (25-200 ms measured at 524288, see runs/ptx_debug_notes.md): keep the faster of two
            if n <= int(os.environ.get("BENCH_LONG_REPEAT_MAX", "1000000")):
                r["t129_first"] = r["t129"]
                r["t129"] = min(r["t129"], timed([{"prompt_token_ids": ids}], sp(129, logprobs=1))[1])
            _, r["t1b"] = timed([{"prompt_token_ids": ids}], sp(1))
            o = out[0].outputs[0]
            r["decode_tok_s"] = 128 / max(r["t129"] - min(r["t1"], r["t1b"]), 1e-9)
            r["ids"], r["text"] = list(o.token_ids), o.text[:200]
            r["rows"] = lp_rows(o.logprobs, list(o.token_ids))
            r["gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        except Exception:  # noqa: BLE001
            r["error"] = traceback.format_exc()
            print(r["error"], flush=True)
        if hub is not None:
            r["hub"] = hub.describe()
            for var in VARIANTS if "error" not in r and n <= 200000 else []:
                saved = apply_variant(var)
                try:
                    _, ta = timed([{"prompt_token_ids": ids}], sp(1))
                    o2, tb = timed([{"prompt_token_ids": ids}], sp(129, logprobs=1))
                    r.setdefault("variants", {})[var] = {
                        "decode_tok_s": 128 / max(tb - ta, 1e-9), "ids": list(o2[0].outputs[0].token_ids),
                        "rows": lp_rows(o2[0].outputs[0].logprobs, list(o2[0].outputs[0].token_ids))}
                    print(f"long {n} variant {var}: decode {128 / max(tb - ta, 1e-9):.1f} tok/s", flush=True)
                except Exception:  # noqa: BLE001
                    r.setdefault("variants", {})[var] = {"error": traceback.format_exc()}
                    print(traceback.format_exc(), flush=True)
                finally:
                    restore_variant(saved)
            if args.timing and "error" not in r and n <= 200000:
                try:
                    r["profile"] = break_profile([{"prompt_token_ids": ids}], 65)
                except Exception:  # noqa: BLE001
                    r["profile_error"] = traceback.format_exc()
        res["long"][n] = r
        save()
        print(f"long {n}: " + json.dumps({k: v for k, v in r.items() if k in ('t1', 't129', 't1b', 'decode_tok_s', 'text')},
                                         ensure_ascii=False)[:400], flush=True)


# ---- PTX debug phases (hfa, HFA_KERNEL=ptx or nv): kernels are switched inside one engine process -------------
STEPS: list = []            # (time, tokens per request of the step) of every engine step while recording


def _record(on):
    if on:
        orig = type(hub).set_batch

        def rec(batch, _o=orig):
            if batch is not None:
                STEPS.append((time.time(), tuple(b - a for _, a, b, _ in batch),
                              hub.host_time[0] if hub.host_time else 0.0, dict(_C.PROF) if _C.PROF is not None else {}))
            _o(hub, batch)
        hub.set_batch = rec
    else:
        hub.__dict__.pop("set_batch", None)


def set_kernels(pre, dec):
    """pre / dec in nv | ptx: kernel of the multi-query launches / of the one-query launches (ptx decode needs
    ptx prefill).  Only with HFA_KERNEL=ptx (the library is loaded either way)."""
    if hub.ptx is None:
        assert pre == dec == "nv"
        return
    for P in hub.params.values():
        P.ptx = hub.ptx if pre == "ptx" else None
    hub.ptx.decode = dec == "ptx"


def gen_steps(prompts, n, **k):
    """generate + (prefill seconds up to the first all-decode step, decode tok/s of one request from step
    timestamps, the first batch compositions)."""
    del STEPS[:]
    _record(True)
    if STEP_PROF:
        hub.host_time, _C.PROF, _C.PROF_SYNC = [0.0, 0], {}, STEP_PROF == "sync"
    try:
        torch.cuda.synchronize()
        t0 = time.time()
        out = llm.generate(prompts, sp(n, **k), use_tqdm=False)
        torch.cuda.synchronize()
        t1 = time.time()
    finally:
        _record(False)
        if STEP_PROF:
            hub.host_time, _C.PROF, _C.PROF_SYNC = None, None, False
    dec = [i for i, x in enumerate(STEPS) if all(y == 1 for y in x[1])]
    r = {"total_s": t1 - t0, "steps": len(STEPS), "first_batches": [x[1] for x in STEPS[:6]]}
    if STEPS:
        r["tail_s"] = t1 - STEPS[-1][0]             # the last step + finishing the request
    if len(dec) > 8:
        a, z = dec[0], dec[-1]
        r["prefill_s"] = STEPS[a][0] - t0
        r["decode_steps"] = z - a
        r["decode_tok_s"] = (z - a) / (STEPS[z][0] - STEPS[a][0])
        if STEP_PROF:                                # host ms inside our breaks / per part, per step (no sync)
            lo = max(a - 2, 0)
            r["step_detail"] = [{
                "tokens": STEPS[i][1], "ms": round(1e3 * (STEPS[i + 1][0] - STEPS[i][0]), 2),
                "break_host_ms": round(1e3 * (STEPS[i + 1][2] - STEPS[i][2]), 2),
                "parts_ms": {k: round(1e3 * (v - STEPS[i][3].get(k, 0.0)), 2) for k, v in STEPS[i + 1][3].items()
                             if v - STEPS[i][3].get(k, 0.0) > 5e-5}} for i in range(lo, min(a + 6, z))]
        r["first_decode_intervals_ms"] = [round(1e3 * (STEPS[i + 1][0] - STEPS[i][0]), 2) for i in range(a, min(a + 12, z))]
        if z - a >= 128:
            r["decode_tok_s_first128"] = 128 / (STEPS[a + 128][0] - STEPS[a][0])
        m = a + (z - a) // 2
        r["decode_tok_s_halves"] = [(m - a) / (STEPS[m][0] - STEPS[a][0]), (z - m) / (STEPS[z][0] - STEPS[m][0])]
    return out, r


STEP_PROF = os.environ.get("BENCH_STEP_PROF", "")      # "host" | "sync": per-step break profile in gen_steps
if hub is not None:
    from hfa_native import cache as _C
DEC_N = int(os.environ.get("BENCH_DEC_N", "1025"))
DEC_T1 = os.environ.get("BENCH_DEC_T1", "0") == "1"
DEC_REPS = int(os.environ.get("BENCH_DEC_REPS", "3"))
DEC_MODES = [tuple(m.split("/")) for m in os.environ.get("BENCH_DEC_MODES", "nv/nv,ptx/nv").split(",")]


@phase("dec")
def _dec():
    """Decode speed after an nv or a ptx prefill, same process, alternating order, from step timestamps."""
    llm.generate([{"prompt_token_ids": book_tokens(3000)}], sp(4), use_tqdm=False)       # layers / launchers exist
    res["dec"] = {}
    for n in long_lens:
        ids = book_tokens(n)
        rows = res["dec"][n] = []
        for rep in range(DEC_REPS):
            order = DEC_MODES if rep % 2 == 0 else DEC_MODES[::-1]
            for pre, dec in order:
                if hub.ptx is None and (pre, dec) != ("nv", "nv"):
                    continue
                set_kernels(pre, dec)
                torch.cuda.reset_peak_memory_stats()
                old = {}
                if DEC_T1:                               # the estimator of the `long` phase, on the same requests
                    _, old["t1"] = timed([{"prompt_token_ids": ids}], sp(1))
                    _, old["t129"] = timed([{"prompt_token_ids": ids}], sp(129, logprobs=1))
                out, r = gen_steps([{"prompt_token_ids": ids}], DEC_N)
                if DEC_T1:
                    _, old["t1b"] = timed([{"prompt_token_ids": ids}], sp(1))
                    old["decode_tok_s_long_phase_formula"] = 128 / (old["t129"] - min(old["t1"], old["t1b"]))
                    r["old"] = old
                    print("   long-phase formula:", json.dumps(old), flush=True)
                r.update(pre=pre, dec=dec, rep=rep, ids_head=list(out[0].outputs[0].token_ids)[:24],
                         gpu_alloc_gb=torch.cuda.memory_allocated() / 2 ** 30,
                         gpu_reserved_gb=torch.cuda.memory_reserved() / 2 ** 30,
                         gpu_peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
                rows.append(r)
                save()
                print(f"dec {n} rep {rep} prefill={pre} decode={dec}: prefill {r.get('prefill_s', 0):.3f}s decode "
                      f"{r.get('decode_tok_s', 0):.2f} tok/s halves {[round(x, 2) for x in r.get('decode_tok_s_halves', [])]}"
                      f" reserved {r['gpu_reserved_gb']:.1f} GiB first128 {r.get('decode_tok_s_first128', 0):.2f} tail "
                      f"{r.get('tail_s', 0):.3f}s first intervals ms {r.get('first_decode_intervals_ms')}", flush=True)
                if "step_detail" in r:
                    print("   step detail: " + json.dumps(r["step_detail"]), flush=True)


@phase("ts")
def _ts():
    """Two-stage selection on real activations (HFA_TWO_STAGE=1), per length in --long: the native lists of the
    last BENCH_TS_ROWS queries of the last prefill chunk of every QSA layer against the research implementation
    (tests/two_stage_ref.py: the functions of experiments/hybrid_eval.py on the same block keys, index queries
    and coarse heads), and how much of the exact selection the two-stage selection keeps."""
    sys.path.insert(0, os.path.join(HERE, "..", "tests"))
    from two_stage_ref import compare, reference_functions

    rows_n = int(os.environ.get("BENCH_TS_ROWS", "512"))
    variant = os.environ.get("HFA_COARSE_VARIANT", "16x1")
    orig = _C._select_two_stage
    res["ts"] = {}
    for n in long_lens:
        ids = book_tokens(n)
        got: dict = {}

        def wrapped(P, st, qi, n0, _n=n, _got=got):
            ri, ci = orig(P, st, qi, n0)
            if n0 + qi.shape[0] == _n:                 # the last prefill chunk of the request
                li = next(i for i, p in hub.params.items() if p is P)
                a = qi.shape[0] - min(rows_n, qi.shape[0])
                try:
                    t = torch.arange(n0 + a, _n, device=qi.device)
                    _got[li] = compare(P, st, qi[a:].float(), t, ri[a:], ci[a:], reference_functions(qi.device, ROOT), variant)
                except Exception:  # noqa: BLE001
                    _got[li] = {"error": traceback.format_exc()[-800:]}
            return ri, ci

        _C._select_two_stage = wrapped
        try:
            timed([{"prompt_token_ids": ids}], sp(1))
        finally:
            _C._select_two_stage = orig
        res["ts"][n] = got
        save()
        for li, v in sorted(got.items()):
            print(f"ts {n} layer {li}: " + json.dumps(v), flush=True)


def _cmp_rows(a, b):
    n = prefix(a["ids"], b["ids"])
    d = [abs(x[0] - y[0]) for x, y in zip(a["rows"][:n], b["rows"][:n]) if x and y and x[0] is not None and y[0] is not None]
    return {"common_prefix": n, "of": len(a["ids"]), "max_dlp_on_prefix": max(d) if d else None,
            "mean_dlp_on_prefix": sum(d) / len(d) if d else None}


def prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


@phase("pair")
def _pair():
    """Same prompt twice in one batch vs alone: greedy tokens + logprobs (decode path) and teacher-forced prompt
    logprobs (prefill path), per kernel assignment."""
    n0 = int(os.environ.get("BENCH_PAIR_TOKENS", "6000"))
    ng = int(os.environ.get("BENCH_PAIR_NEW", "200"))
    ids, ids_b = book_tokens(n0), book_tokens(n0 + 700)[700:]
    llm.generate([{"prompt_token_ids": ids[:3000]}], sp(4), use_tqdm=False)
    res["pair"] = {}
    modes = [("nv", "nv")] + ([("ptx", "nv"), ("ptx", "ptx")] if hub.ptx is not None else [])

    def one(o):
        o = o.outputs[0]
        return {"ids": list(o.token_ids), "rows": lp_rows(o.logprobs, list(o.token_ids))}

    for pre, dec in modes:
        set_kernels(pre, dec)
        P = {"prompt_token_ids": ids}
        r = {}
        o, s1 = gen_steps([P], ng, logprobs=1)
        single = one(o[0])
        o, _ = gen_steps([P], ng, logprobs=1)
        single2 = one(o[0])
        o, sp_ = gen_steps([P, P], ng, logprobs=1)
        pa, pb = one(o[0]), one(o[1])
        o, sm = gen_steps([P, {"prompt_token_ids": ids_b}], ng, logprobs=1)
        mixed_a = one(o[0])
        o, sm2 = gen_steps([{"prompt_token_ids": ids_b}, P], ng, logprobs=1)
        mixed_a2 = one(o[1])
        r["batches"] = {"single": s1["first_batches"], "pair": sp_["first_batches"], "mixed": sm["first_batches"]}
        r["single_vs_single_again"] = _cmp_rows(single, single2)
        r["pair_a_vs_pair_b"] = _cmp_rows(pa, pb)
        r["pair_a_vs_single"] = _cmp_rows(pa, single)
        r["pair_b_vs_single"] = _cmp_rows(pb, single)
        r["mixed_a_row0_vs_single"] = _cmp_rows(mixed_a, single)
        r["mixed_a_row1_vs_single"] = _cmp_rows(mixed_a2, single)
        # teacher-forced on prompt + the single run's continuation: prefill path, alone and twice in one batch
        full = {"prompt_token_ids": ids + single["ids"]}
        t1 = llm.generate([full], sp(1, prompt_logprobs=1), use_tqdm=False)
        t2 = llm.generate([full, full], sp(1, prompt_logprobs=1), use_tqdm=False)
        fi = ids + single["ids"]
        ra, rb, rc = (lp_rows(x.prompt_logprobs, fi) for x in (t1[0], t2[0], t2[1]))

        def tf(x, y):
            d = [abs(u[0] - v[0]) for u, v in zip(x, y) if u and v and u[0] is not None and v[0] is not None]
            return {"n": len(d), "max": max(d), "mean": sum(d) / len(d), "top1_agree": sum(u[1] == v[1] for u, v in zip(x, y) if u and v) / len(d)}
        r["tf_pair_a_vs_pair_b"] = tf(rb, rc)
        r["tf_pair_a_vs_single"] = tf(rb, ra)
        r["_single"], r["_pair_a"], r["_pair_b"], r["_tf_single"] = single, pa, pb, ra
        r["_mixed_a"], r["_mixed_a2"] = mixed_a, mixed_a2
        res["pair"][f"{pre}/{dec}"] = r
        save()
        print(f"pair prefill={pre} decode={dec}: " + json.dumps({k: v for k, v in r.items() if not k.startswith("_")})[:1500],
              flush=True)
    ks = list(res["pair"])
    for k in ks[1:]:                                   # across kernels, single requests
        A, B = res["pair"][k], res["pair"][ks[0]]
        c = {x: _cmp_rows(A["_" + x], B["_" + x]) for x in ("single", "pair_a", "pair_b", "mixed_a", "mixed_a2")}
        d = [abs(u[0] - v[0]) for u, v in zip(A["_tf_single"], B["_tf_single"]) if u and v and u[0] is not None and v[0] is not None]
        c["tf_single"] = {"n": len(d), "max": max(d), "mean": sum(d) / len(d)}
        res["pair"][f"{k}_vs_{ks[0]}"] = c
        print(f"pair {k} vs {ks[0]}: {json.dumps(c)}", flush=True)
    set_kernels("ptx" if hub.ptx is not None else "nv", "nv")


@phase("reuse")
def _reuse():
    """Context reuse between requests.  Per length n in --long, P = n book tokens:
         a        P, 64 new tokens                          cold (the first request of this context)
         b        P + continuation of a + a new turn        continues from the context of a
         a again  P, 1 token                                the kept context of b rewound to the end of P
         b, 1 token                                         time to the first token, reused
         b, 1 token, skip_reading_prefix_cache              time to the first token, cold
         b cold, 129 tokens (twice up to 200000 tokens)     the reference outputs, and cold against cold
         b, 1 token                                         the same prompt again
    `start`: the token the request started at (hfa: Hub.stats["last_start"])."""
    import resource

    new, turn_n = int(os.environ.get("BENCH_REUSE_NEW", "64")), int(os.environ.get("BENCH_REUSE_TURN", "256"))
    res["reuse"] = {}

    def cold(k, **kw_):
        return SamplingParams(max_tokens=k, temperature=0.0, ignore_eos=True, skip_reading_prefix_cache=True, **kw_)

    def run(r, tag, prompt, params):
        out, t = timed([{"prompt_token_ids": prompt}], params)
        e = r[tag] = {"s": t, "prompt_tokens": len(prompt)}
        if hub is not None:
            e["start"] = hub.stats.get("last_start")
            d = hub.describe()
            e["kept"] = d.get("reuse")
            e["live_requests"] = d["live_requests"]
        e["gpu_alloc_gb"] = torch.cuda.memory_allocated() / 2 ** 30
        e["host_rss_peak_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        o = out[0].outputs[0]
        if o.logprobs:
            e["ids"], e["rows"] = list(o.token_ids), lp_rows(o.logprobs, list(o.token_ids))
        print(f"reuse {len(prompt)} {tag}: {t:.3f}s start {e.get('start')}", flush=True)
        return list(o.token_ids)

    for n in long_lens:
        r = res["reuse"][n] = {}
        try:
            P = book_tokens(n)
            turn = (chat_ids + book_tokens(turn_n + 4000)[-turn_n:])[:turn_n]
            out_a = run(r, "a_cold", P, sp(new, logprobs=1))
            B = P + out_a + turn
            run(r, "b_reuse", B, sp(129, logprobs=1))
            run(r, "a_again_t1", P, sp(1))
            run(r, "b_reuse_t1", B, sp(1))
            run(r, "b_cold_t1", B, cold(1))
            run(r, "b_cold", B, cold(129, logprobs=1))
            if n <= 200000:
                run(r, "b_cold2", B, cold(129, logprobs=1))
            run(r, "b_repeat_t1", B, sp(1))
            r["reuse_vs_cold"] = _cmp_rows(r["b_reuse"], r["b_cold"])
            if "b_cold2" in r:
                r["cold_vs_cold"] = _cmp_rows(r["b_cold2"], r["b_cold"])
            r["summary"] = {"ttft_cold_s": r["b_cold_t1"]["s"], "ttft_reuse_s": r["b_reuse_t1"]["s"],
                            "ttft_repeat_s": r["b_repeat_t1"]["s"], "start_reuse": r["b_reuse_t1"].get("start"),
                            "prompt_tokens": len(B), "reuse_vs_cold": r["reuse_vs_cold"], "cold_vs_cold": r.get("cold_vs_cold")}
        except Exception:  # noqa: BLE001
            r["error"] = traceback.format_exc()
            print(r["error"], flush=True)
        try:
            core = llm.llm_engine.engine_core.engine_core
            r["sched"] = dict(getattr(core.scheduler, "hfa_stats", {}))
            cc = core.vllm_config.cache_config
            r["vllm_cache"] = {"block_size": cc.block_size, "mamba_block_size": cc.mamba_block_size,
                               "mamba_cache_mode": cc.mamba_cache_mode, "num_gpu_blocks": cc.num_gpu_blocks,
                               "retention": cc.prefix_cache_retention_interval}
        except Exception as e:  # noqa: BLE001
            r["sched"] = repr(e)
        save()
        print(f"reuse {n}: " + json.dumps({k: v for k, v in r.items() if k in ("summary", "sched", "vllm_cache")}), flush=True)


save()
print("done", flush=True)
