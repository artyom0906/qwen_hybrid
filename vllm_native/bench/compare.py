"""Compare two outputs of bench/run_engine.py:  python bench/compare.py A.json B.json

  plp    teacher-forced on the same prompt: |logprob_A - logprob_B| of the actual next token per position (mean,
         median, p99, max), top-1 agreement; also for the positions past --from (where a 512-block budget selects)
  gen    greedy continuation: common prefix of the token ids, |delta logprob| of the sampled token on it
  long   per prompt length: common prefix of the 33 generated tokens, |delta logprob| on it, timings side by side
  chat   decode tok/s side by side
"""
import json
import sys

import numpy as np


def rows_cmp(ra, rb, lo=0):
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
            "median": round(float(np.median(d)), 5), "p99": round(float(np.quantile(d, 0.99)), 4),
            "max": round(float(d.max()), 4)}


def prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
    lo = int(sys.argv[3]) if len(sys.argv) > 3 else 2200
    out = {}
    if "plp" in a and "plp" in b:
        out["plp_all"] = rows_cmp(a["plp"]["rows"], b["plp"]["rows"])
        out[f"plp_from_{lo}"] = rows_cmp(a["plp"]["rows"], b["plp"]["rows"], lo)
        out["plp_s"] = (round(a["plp"]["s"], 2), round(b["plp"]["s"], 2))
    if "gen" in a and "gen" in b:
        n = prefix(a["gen"]["ids"], b["gen"]["ids"])
        out["gen"] = {"common_prefix": n, "of": len(a["gen"]["ids"]),
                      **rows_cmp(a["gen"]["rows"][:n], b["gen"]["rows"][:n])}
    for k in sorted(set(a.get("long", {})) & set(b.get("long", {})), key=int):
        x, y = a["long"][k], b["long"][k]
        if "ids" not in x or "ids" not in y:
            out[f"long_{k}"] = {"error": [("error" in x), ("error" in y)]}
            continue
        n = prefix(x["ids"], y["ids"])
        out[f"long_{k}"] = {"common_prefix": n, "of": len(x["ids"]), **rows_cmp(x["rows"][:n], y["rows"][:n]),
                            "t1": (round(min(x["t1"], x["t1b"]), 2), round(min(y["t1"], y["t1b"]), 2)),
                            "decode_tok_s": (round(x["decode_tok_s"], 1), round(y["decode_tok_s"], 1))}
    out["chat"] = {"A": {k: round(v["decode_tok_s"], 1) for k, v in a.get("chat", {}).items()},
                   "B": {k: round(v["decode_tok_s"], 1) for k, v in b.get("chat", {}).items()}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
