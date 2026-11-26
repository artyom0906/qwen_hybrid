"""General short-context benchmarks for one weight set (stock or tail_ft.py checkpoint), stock forward, one B200.

  mc     MMLU (fixed 2000-question subset), ARC-Challenge test, HellaSwag (fixed 1000 subset): chat template,
         thinking off, the answer is the argmax of the next-token logits over the option letters
  gsm8k  greedy generation, chat template, last number after "Final answer:"
  heval  HumanEval: greedy generation of the full function, tests run in a subprocess (compute node only)
  ppl    wikitext-2 raw test, plain text, non-overlapping 2048-token windows
  rep    the first MMLU questions once more in the same process: run-to-run noise of the forward

Items come from runs/bench/data/items.json (bench_prep.py), identical for every weight set.

  python experiments/bench_eval.py --name stock --out runs/bench/stock.json
  python experiments/bench_eval.py --name ft64 --ft runs/ft/run0/ckpt_a.pt --out runs/bench/ft64.json
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ft", default="", help="ckpt of tail_ft.py: fine-tuned dense weights, loaded into the model first")
ap.add_argument("--a4", action="store_true", help="W4A4: emulate vLLM's 4-bit expert activations (hybrid_attn/a4.py)")
ap.add_argument("--tasks", default="mmlu,arc,hellaswag,rep,ppl,humaneval,gsm8k")
ap.add_argument("--limit", type=int, default=0, help="smoke: first N items of every task")
ap.add_argument("--gsm-n", type=int, default=300)
ap.add_argument("--heval-n", type=int, default=164)
ap.add_argument("--ppl-windows", type=int, default=0, help="0 = all")
ap.add_argument("--gen-max", type=int, default=512)
ap.add_argument("--rep-n", type=int, default=300)
args = ap.parse_args()

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from hybrid_attn.ckpt import load as load_ckpt  # noqa: E402
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
from flashnext.loader import NGramTable, load  # noqa: E402

model, tok, info = load(gpus=(0,))
dev = model.get_input_embeddings().weight.device
for m in model.modules():
    if isinstance(m, NGramTable):
        a, b = int(m.offsets.min()), int(m.offsets.max()) + m.rows_per_shard * m.dim
        m.mm, m.offsets = np.array(m.mm[a:b]), m.offsets - a
ft_step = None
if args.ft:
    _ft = load_ckpt(args.ft, map_location="cpu")
    _named = dict(model.named_parameters())
    _moved = 0.0
    with torch.no_grad():
        for n_, v_ in _ft["params"].items():
            new = v_.to(_named[n_])
            _moved = max(_moved, float((new.float() - _named[n_].float()).abs().max()))
            _named[n_].copy_(new)
    ft_step = int(_ft["step"])
    print("ft", args.ft, "step", _ft["step"], "tensors", len(_ft["params"]), "max |dw|", _moved, flush=True)
    del _ft, _named

if args.a4:
    sys.path.insert(0, ROOT)
    from hybrid_attn import a4 as _a4
    _a4.install(model)
ITEMS = json.load(open(os.path.join(ROOT, "runs/bench/data/items.json")))
RES = {"name": args.name, "ft": args.ft, "ft_step": ft_step, "args": vars(args), "tasks": {}}
LETTERS = "ABCDEFGH"
LET_IDS = []
for c in LETTERS:
    e = tok.encode(c, add_special_tokens=False)
    assert len(e) == 1, (c, e)
    LET_IDS.append(e[0])
EOT = tok.convert_tokens_to_ids("<|endoftext|>")


def save():
    tmp = args.out + ".tmp"
    json.dump(RES, open(tmp, "w"))
    os.replace(tmp, args.out)


def chat(user):
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def lim(xs, n=0):
    n = min(n or len(xs), args.limit or len(xs))
    return xs[:n]


def mc_prompt(task, it):
    opts = "\n".join(f"{LETTERS[j]}. {c}" for j, c in enumerate(it["choices"]))
    if task == "mmlu":
        head = f"The following is a multiple choice question about {it['subject'].replace('_', ' ')}.\n\n{it['question'].strip()}"
    elif task == "hellaswag":
        head = f"Choose the most plausible continuation of the text.\n\n{it['question']}"
    else:
        head = it["question"].strip()
    return chat(f"{head}\n\n{opts}\n\nAnswer with the letter of the correct option only.")


@torch.inference_mode()
def next_logits(text):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    return model(input_ids=ids, use_cache=False).logits[0, -1].float()


def run_mc(task, items, key=None):
    key = key or task
    t0, rows = time.time(), []
    for k, it in enumerate(items):
        text = mc_prompt(task, it)
        if k == 0:
            print(f"--- {key} prompt 0 ---\n{text}<<<", flush=True)
        lg = next_logits(text)
        lp = torch.log_softmax(lg, -1)
        sub = lp[LET_IDS[:len(it["choices"])]]
        pred = int(sub.argmax())
        top = int(lg.argmax())
        rows.append({"id": it["id"], "pred": pred, "gold": it["answer"], "ok": int(pred == it["answer"]),
                     "top_is_letter": int(top in LET_IDS[:len(it["choices"])]), "lp": [round(float(x), 4) for x in sub]})
        if k == 0:
            print(f"{key} item0 top token {tok.decode([top])!r} letter logprobs {rows[0]['lp']} gold {it['answer']}", flush=True)
        if (k + 1) % 200 == 0 or k + 1 == len(items):
            acc = np.mean([r["ok"] for r in rows])
            print(f"{key} {k + 1}/{len(items)} acc {acc:.4f} top_is_letter {np.mean([r['top_is_letter'] for r in rows]):.3f} "
                  f"{(time.time() - t0) / (k + 1):.3f}s/item", flush=True)
    RES["tasks"][key] = {"n": len(rows), "acc": float(np.mean([r["ok"] for r in rows])), "items": rows,
                         "seconds": time.time() - t0}
    save()


@torch.inference_mode()
def generate(text, max_new):
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(dev)
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
    return enc.input_ids, out[0, enc.input_ids.shape[1]:]


@torch.inference_mode()
def cache_check(prompt_ids, new):
    """Greedy tokens from generate (KV cache) against the argmax of one full forward without cache."""
    full = torch.cat([prompt_ids[0], new])[None]
    am = model(input_ids=full, use_cache=False).logits[0, prompt_ids.shape[1] - 1:-1].argmax(-1)
    return float((am == new).float().mean()), int(new.numel())


NUM = re.compile(r"-?\$?\d[\d,]*\.?\d*")


def parse_num(s):
    m = re.findall(r"[Ff]inal [Aa]nswer\s*:?\s*\**\s*([^\n]*)", s)
    cand = NUM.findall(m[-1]) if m else []
    how = "final"
    if not cand:
        cand, how = NUM.findall(s), "last"
    if not cand:
        return None, "none"
    x = cand[0 if how == "final" else -1].replace(",", "").replace("$", "").rstrip(".")
    try:
        return float(x), how
    except ValueError:
        return None, "none"


def run_gsm(items):
    t0, rows, ntok = time.time(), [], 0
    for k, it in enumerate(items):
        text = chat(f"{it['question'].strip()}\n\nSolve the problem. Keep the reasoning brief: a few short plain-text lines of "
                    f"arithmetic, then end your response with a line of the form \"Final answer: <number>\".")
        pid, new = generate(text, args.gen_max)
        ntok += int(new.numel())
        s = tok.decode(new, skip_special_tokens=True)
        val, how = parse_num(s)
        ok = int(val is not None and abs(val - float(it["answer"])) < 1e-4)
        rows.append({"id": it["id"], "ok": ok, "pred": val, "gold": it["answer"], "how": how, "n_new": int(new.numel()),
                     "truncated": int(new.numel() >= args.gen_max), "text": s})
        if k == 0:
            agree, n = cache_check(pid, new)
            RES["gen_cache_check"] = {"agree": agree, "n": n}
            print(f"--- gsm8k prompt 0 ---\n{text}<<<\n--- reply ---\n{s}\n--- parsed {val} ({how}) gold {it['answer']}\n"
                  f"cache check: generate vs no-cache argmax agree {agree:.4f} over {n} tokens", flush=True)
        if (k + 1) % 20 == 0 or k + 1 == len(items):
            dt = time.time() - t0
            print(f"gsm8k {k + 1}/{len(items)} acc {np.mean([r['ok'] for r in rows]):.4f} {ntok / dt:.1f} tok/s "
                  f"{dt / (k + 1):.1f}s/item trunc {sum(r['truncated'] for r in rows)}", flush=True)
            RES["tasks"]["gsm8k"] = {"n": len(rows), "acc": float(np.mean([r["ok"] for r in rows])), "items": rows,
                                     "seconds": dt, "tok_per_s": ntok / dt}
            save()


def extract_code(s):
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", s, re.S)
    return m.group(1) if m else s


def run_test(prog):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        open(p, "w").write(prog)
        try:
            r = subprocess.run([sys.executable, "-I", p], cwd=d, capture_output=True, timeout=30,
                               env={"PATH": "/usr/bin:/bin", "HOME": d, "OMP_NUM_THREADS": "1"})
            return int(r.returncode == 0), r.stderr.decode(errors="replace")[-300:]
        except subprocess.TimeoutExpired:
            return 0, "timeout"


def run_heval(items):
    t0, rows, ntok = time.time(), [], 0
    for k, it in enumerate(items):
        text = chat("Complete the following Python function. Reply with the complete function (including the signature "
                    f"and any imports it needs) in a single ```python code block and nothing else.\n\n```python\n{it['prompt']}```")
        _, new = generate(text, args.gen_max)
        ntok += int(new.numel())
        s = tok.decode(new, skip_special_tokens=True)
        code = extract_code(s)
        if re.search(rf"def\s+{re.escape(it['entry_point'])}\s*\(", code):
            prog = it["prompt"] + "\n\n" + code   # the prompt first: its imports and helper functions stay defined
        else:
            prog = it["prompt"] + code
        prog += "\n\n" + it["test"] + f"\n\ncheck({it['entry_point']})\n"
        rows.append({"id": it["id"], "n_new": int(new.numel()), "truncated": int(new.numel() >= args.gen_max),
                     "text": s, "prog": prog})
        if k == 0:
            print(f"--- humaneval prompt 0 ---\n{text}<<<\n--- reply ---\n{s}", flush=True)
        if (k + 1) % 20 == 0 or k + 1 == len(items):
            print(f"humaneval gen {k + 1}/{len(items)} {ntok / (time.time() - t0):.1f} tok/s", flush=True)
    with cf.ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(run_test, [r.pop("prog") for r in rows]))
    for r, (ok, err) in zip(rows, outs):
        r["ok"], r["err"] = ok, err
    acc = float(np.mean([r["ok"] for r in rows]))
    print(f"humaneval {len(rows)} pass@1 {acc:.4f} trunc {sum(r['truncated'] for r in rows)}", flush=True)
    RES["tasks"]["humaneval"] = {"n": len(rows), "acc": acc, "items": rows, "seconds": time.time() - t0}
    save()


@torch.inference_mode()
def run_ppl(text, W=2048):
    t0 = time.time()
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    nw = ids.numel() // W
    nw = min(nw, args.ppl_windows or nw, (args.limit and 4) or nw)
    rows = []
    for w in range(nw):
        x = ids[w * W:(w + 1) * W][None].to(dev)
        lp = torch.log_softmax(model(input_ids=x, use_cache=False).logits[0].float(), -1)
        nll = -lp[:-1].gather(1, x[0, 1:, None])[:, 0]
        rows.append({"id": w, "nll": float(nll.mean()), "nll_2nd_half": float(nll[W // 2:].mean()),
                     "top1": float((lp[:-1].argmax(-1) == x[0, 1:]).float().mean()),
                     "p_eot": float(lp[:, EOT].exp().mean()), "logp_eot": float(lp[:, EOT].mean())})
        if (w + 1) % 20 == 0 or w + 1 == nw:
            print(f"ppl {w + 1}/{nw} nll {np.mean([r['nll'] for r in rows]):.4f} p_eot {np.mean([r['p_eot'] for r in rows]):.2e} "
                  f"{(time.time() - t0) / (w + 1):.2f}s/window", flush=True)
    RES["tasks"]["ppl"] = {"n": nw, "window": W, "tokens_total": int(ids.numel()), "nll": float(np.mean([r["nll"] for r in rows])),
                           "items": rows, "seconds": time.time() - t0}
    save()


TASKS = args.tasks.split(",")
for t in TASKS:
    print(f"=== {t} ({args.name}) ===", flush=True)
    if t in ("mmlu", "arc", "hellaswag"):
        run_mc(t, lim(ITEMS[t]))
    elif t == "rep":
        run_mc("mmlu", lim(ITEMS["mmlu"], args.rep_n), key="rep")
        if "mmlu" in RES["tasks"]:
            a, b = RES["tasks"]["mmlu"]["items"], RES["tasks"]["rep"]["items"]
            flips = sum(x["pred"] != y["pred"] for x, y in zip(a, b))
            dmax = max(abs(u - v) for x, y in zip(a, b) for u, v in zip(x["lp"], y["lp"]))
            RES["tasks"]["rep"].update(flips_vs_first_pass=flips, max_abs_logprob_diff=dmax)
            print(f"rep: {flips}/{len(b)} predictions differ from the first pass, max |d logprob| {dmax:.4f}", flush=True)
            save()
    elif t == "ppl":
        run_ppl(ITEMS["wikitext2"])
    elif t == "gsm8k":
        run_gsm(lim(ITEMS["gsm8k"], args.gsm_n))
    elif t == "humaneval":
        run_heval(lim(ITEMS["humaneval"], args.heval_n))
RES["done"] = True
save()
print("done", args.out, flush=True)
