"""Download the benchmark files (anonymous) and freeze the item subsets used by bench_eval.py for every weight set.

  HF_HUB_OFFLINE= python experiments/bench_prep.py        (login node: downloads + small pandas work only)

Writes runs/bench/data/raw/<name>.parquet and runs/bench/data/items.json.
"""
import json
import os
import random
import shutil

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "runs/bench/data")
RAW = os.path.join(DATA, "raw")
os.makedirs(RAW, exist_ok=True)
SEED = 20261123

FILES = {
    "mmlu": ("cais/mmlu", "all/test-00000-of-00001.parquet"),
    "arc": ("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet"),
    "hellaswag": ("Rowan/hellaswag", "data/validation-00000-of-00001.parquet"),
    "gsm8k": ("openai/gsm8k", "main/test-00000-of-00001.parquet"),
    "humaneval": ("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"),
    "wikitext2": ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet"),
}


def fetch():
    from huggingface_hub import hf_hub_download
    for name, (repo, fn) in FILES.items():
        dst = os.path.join(RAW, name + ".parquet")
        if os.path.exists(dst):
            continue
        p = hf_hub_download(repo, fn, repo_type="dataset", token=False, cache_dir=os.path.join(DATA, "hf_cache"))
        shutil.copy(p, dst)
        print("fetched", name, os.path.getsize(dst), flush=True)


def main():
    fetch()
    out = {}
    L = "ABCDEFGH"

    d = pd.read_parquet(os.path.join(RAW, "mmlu.parquet"))
    idx = sorted(random.Random(SEED).sample(range(len(d)), 2000))
    out["mmlu"] = [{"id": f"mmlu{i}", "subject": d.subject[i], "question": d.question[i],
                    "choices": [str(c) for c in d.choices[i]], "answer": int(d.answer[i])} for i in idx]
    print("mmlu", len(d), "->", len(idx), "subjects", len({x["subject"] for x in out["mmlu"]}))

    d = pd.read_parquet(os.path.join(RAW, "arc.parquet"))
    arc = []
    for i in range(len(d)):
        ch = d.choices[i]
        labels = [str(x) for x in ch["label"]]
        arc.append({"id": d.id[i], "question": d.question[i], "choices": [str(x) for x in ch["text"]],
                    "answer": labels.index(str(d.answerKey[i]))})
    out["arc"] = arc
    print("arc", len(arc), "n choices", sorted({len(x["choices"]) for x in arc}))

    d = pd.read_parquet(os.path.join(RAW, "hellaswag.parquet"))
    idx = sorted(random.Random(SEED + 1).sample(range(len(d)), 1000))
    hs = []
    for i in idx:
        ctx = d.ctx[i].strip()
        hs.append({"id": f"hs{d.ind[i]}", "question": ctx, "activity": d.activity_label[i],
                   "choices": [str(e).strip() for e in d.endings[i]], "answer": int(d.label[i])})
    out["hellaswag"] = hs
    print("hellaswag", len(d), "->", len(hs))

    d = pd.read_parquet(os.path.join(RAW, "gsm8k.parquet"))
    idx = sorted(random.Random(SEED + 2).sample(range(len(d)), 500))  # bench_eval takes a prefix of a fixed shuffle
    random.Random(SEED + 3).shuffle(idx)
    out["gsm8k"] = [{"id": f"gsm{i}", "question": d.question[i],
                     "answer": d.answer[i].split("####")[-1].strip().replace(",", "")} for i in idx]
    print("gsm8k", len(d), "->", len(idx))

    d = pd.read_parquet(os.path.join(RAW, "humaneval.parquet"))
    out["humaneval"] = [{"id": d.task_id[i], "prompt": d.prompt[i], "test": d.test[i], "entry_point": d.entry_point[i]}
                        for i in range(len(d))]
    print("humaneval", len(d))

    d = pd.read_parquet(os.path.join(RAW, "wikitext2.parquet"))
    out["wikitext2"] = "".join(d.text.tolist())
    print("wikitext2 chars", len(out["wikitext2"]))

    json.dump(out, open(os.path.join(DATA, "items.json"), "w"))
    assert all(0 <= x["answer"] < len(x["choices"]) for k in ("mmlu", "arc", "hellaswag") for x in out[k])
    print("wrote", os.path.join(DATA, "items.json"))


if __name__ == "__main__":
    main()
