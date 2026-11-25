"""Table from the bench_eval.py results: python experiments/bench_report.py [dir=runs/bench] [names=stock,ft64,ft384]

Accuracy with the binomial standard error, and for each pair of weight sets the paired comparison on the common
items: items whose answer differs, items only the first / only the second got right, exact McNemar p.
Perplexity: mean NLL over windows, SE over windows, paired difference per window.
"""
import json
import math
import os
import sys

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "../runs/bench")
NAMES = (sys.argv[2] if len(sys.argv) > 2 else "stock,ft64,ft384").split(",")
R = {n: json.load(open(os.path.join(D, n + ".json"))) for n in NAMES if os.path.exists(os.path.join(D, n + ".json"))}
NAMES = [n for n in NAMES if n in R]
TASKS = ["mmlu", "arc", "hellaswag", "gsm8k", "humaneval"]


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def ms(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, (math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n) if n > 1 else float("nan"))


out = {"names": NAMES, "acc": {}, "paired": {}, "ppl": {}, "misc": {}}
print("done flags:", {n: R[n].get("done", False) for n in NAMES}, " ft steps:", {n: R[n]["ft_step"] for n in NAMES})
print(f"\n{'task':10s}" + "".join(f"{n:>26s}" for n in NAMES))
for t in TASKS:
    row = f"{t:10s}"
    for n in NAMES:
        x = R[n]["tasks"].get(t)
        if not x:
            row += f"{'-':>26s}"
            continue
        ok = [i["ok"] for i in x["items"]]
        p = sum(ok) / len(ok)
        se = math.sqrt(p * (1 - p) / len(ok))
        out["acc"].setdefault(t, {})[n] = {"acc": p, "se": se, "n": len(ok), "correct": sum(ok)}
        row += f"{100 * p:10.2f} +-{100 * se:5.2f} (n={len(ok):4d})"
    print(row)

print("\npaired (common items): differ = answers differ; a_only / b_only = only that one correct")
for i in range(len(NAMES)):
    for j in range(i + 1, len(NAMES)):
        a, b = NAMES[i], NAMES[j]
        for t in TASKS:
            xa, xb = R[a]["tasks"].get(t), R[b]["tasks"].get(t)
            if not xa or not xb:
                continue
            ia, ib = {x["id"]: x for x in xa["items"]}, {x["id"]: x for x in xb["items"]}
            ids = [k for k in ia if k in ib]
            key = "pred" if t in ("mmlu", "arc", "hellaswag", "gsm8k") else "text"
            differ = sum(ia[k][key] != ib[k][key] for k in ids)
            ao = sum(ia[k]["ok"] > ib[k]["ok"] for k in ids)
            bo = sum(ia[k]["ok"] < ib[k]["ok"] for k in ids)
            d = [ib[k]["ok"] - ia[k]["ok"] for k in ids]
            m, se = ms(d)
            rec = {"n": len(ids), "differ": differ, "a_only": ao, "b_only": bo, "acc_diff_b_minus_a": m, "se_paired": se,
                   "mcnemar_p": mcnemar(ao, bo)}
            if t in ("gsm8k", "humaneval"):
                rec["text_differ"] = sum(ia[k]["text"] != ib[k]["text"] for k in ids)
            out["paired"].setdefault(f"{a}|{b}", {})[t] = rec
            extra = f" text_differ {rec['text_differ']}" if "text_differ" in rec else ""
            print(f"{a:6s} vs {b:6s} {t:10s} n {len(ids):4d} differ {differ:4d} {a}_only {ao:3d} {b}_only {bo:3d} "
                  f"d_acc {100 * m:+6.2f} +-{100 * se:5.2f} pt  McNemar p {rec['mcnemar_p']:.3f}{extra}")

print("\nwikitext-2 test, 2048-token windows (plain text, no chat template)")
for n in NAMES:
    x = R[n]["tasks"].get("ppl")
    if not x:
        continue
    m, se = ms([i["nll"] for i in x["items"]])
    pe, pes = ms([i["p_eot"] for i in x["items"]])
    t1, t1s = ms([i["top1"] for i in x["items"]])
    out["ppl"][n] = {"n_windows": len(x["items"]), "nll": m, "se": se, "ppl": math.exp(m), "p_eot": pe, "p_eot_se": pes,
                     "top1": t1, "top1_se": t1s}
    print(f"{n:6s} windows {len(x['items']):4d} nll {m:.4f} +-{se:.4f} ppl {math.exp(m):.3f} top1 {t1:.4f} +-{t1s:.4f} "
          f"mean p(<|endoftext|>) {pe:.3e} +-{pes:.1e}")
for i in range(len(NAMES)):
    for j in range(i + 1, len(NAMES)):
        a, b = NAMES[i], NAMES[j]
        xa, xb = R[a]["tasks"].get("ppl"), R[b]["tasks"].get("ppl")
        if xa and xb:
            k = min(len(xa["items"]), len(xb["items"]))
            m, se = ms([xb["items"][w]["nll"] - xa["items"][w]["nll"] for w in range(k)])
            out["ppl"][f"{a}|{b}"] = {"n": k, "nll_diff_b_minus_a": m, "se": se}
            print(f"{b} - {a}: d nll {m:+.4f} +-{se:.4f} (paired over {k} windows)")

print("\nmisc")
for n in NAMES:
    T = R[n]["tasks"]
    rec = {"gen_cache_check": R[n].get("gen_cache_check")}
    if "rep" in T:
        rec["rep"] = {k: T["rep"].get(k) for k in ("n", "flips_vs_first_pass", "max_abs_logprob_diff")}
    for t in ("mmlu", "arc", "hellaswag"):
        if t in T:
            rec[f"{t}_top_is_letter"] = sum(i["top_is_letter"] for i in T[t]["items"]) / len(T[t]["items"])
    if "gsm8k" in T:
        it = T["gsm8k"]["items"]
        rec["gsm8k"] = {"truncated": sum(i["truncated"] for i in it), "parse_final": sum(i["how"] == "final" for i in it),
                        "parse_last": sum(i["how"] == "last" for i in it), "mean_new_tokens": sum(i["n_new"] for i in it) / len(it),
                        "tok_per_s": T["gsm8k"].get("tok_per_s")}
    if "humaneval" in T:
        it = T["humaneval"]["items"]
        rec["humaneval"] = {"truncated": sum(i["truncated"] for i in it), "timeouts": sum(i["err"] == "timeout" for i in it)}
    out["misc"][n] = rec
    print(n, json.dumps(rec))
json.dump(out, open(os.path.join(D, "summary.json"), "w"), indent=1)
