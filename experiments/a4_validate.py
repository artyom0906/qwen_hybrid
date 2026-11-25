"""Is hybrid_attn.a4 what vLLM computes?  Per-token log-probabilities of our PyTorch path (stock HF forward of the
flashnext-loaded model) against a native vLLM run (experiments/a4_vllm_query.py), teacher-forced on the same ids.

  python experiments/a4_validate.py --ref runs/long/a4_vllm.json --out runs/long/a4_validate.json

Variants: w4a16 (flashnext as is), a4 (default: exact, fp32 accumulation), a4x (bf16 GEMMs), each with the GDN recurrence in bf16 (HF
default, what bench_eval.py runs) and in fp32 (what hybrid_eval.py runs).  Per variant, over all positions where vLLM
reported the log-probability of the actual next token: |dlogprob| of that token, top-1 agreement with vLLM's rank-1
token, |dlogprob| over vLLM's top-k tokens, NLL.  The a4 path must be clearly closer to vLLM than w4a16.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
import transformers.models.qwen4_exp.modeling_qwen4_exp as M  # noqa: E402
from flashnext.loader import NGramTable, load  # noqa: E402
from hybrid_attn import a4  # noqa: E402

ref = json.load(open(args.ref))
model, tok, info = load(gpus=(0,))
dev = model.get_input_embeddings().weight.device
for m in model.modules():
    if isinstance(m, NGramTable):
        a, b = int(m.offsets.min()), int(m.offsets.max()) + m.rows_per_shard * m.dim
        m.mm, m.offsets = np.array(m.mm[a:b]), m.offsets - a
FLA = M.torch_chunk_gated_delta_rule


def fp32_delta(q, k, v, g, beta, **kw):
    o, st = FLA(q.float(), k.float(), v.float(), g=g.float(), beta=beta.float(), **kw)
    return o.to(q.dtype), st


# reference rows: (prompt, position p of the predicted token, token id, vLLM logprob, vLLM rank-1 id, {id: logprob})
ROWS = {}
for name, r in ref["prompts"].items():
    ids = r["prompt_ids"] + r["gen_ids"]
    rows = []
    pl = r["prompt_logprobs"] or []
    for p, d in enumerate(pl):
        if not d:
            continue
        top = {int(k): v["logprob"] for k, v in d.items()}
        r1 = [int(k) for k, v in d.items() if v.get("rank") == 1]
        if ids[p] in top:
            rows.append((p, ids[p], top[ids[p]], r1[0] if r1 else -1, top, "prompt"))
    n = len(r["prompt_ids"])
    for j, (t, lp, d) in enumerate(zip(r["gen_ids"], r["gen_logprobs"], r["gen_top"])):
        top = {int(k): v for k, v in d.items()}
        rows.append((n + j, t, lp, max(top, key=top.get) if top else t, top, "gen"))
    ROWS[name] = (ids, rows)
    print(name, len(ids), "tokens,", len(rows), "reference positions", flush=True)


@torch.inference_mode()
def logp(ids):
    x = torch.tensor(ids, device=dev)[None]
    return torch.log_softmax(model(input_ids=x, use_cache=False).logits[0].float(), -1)


VAR = {}
info_a4 = None
for gdn in ("bf16", "fp32"):
    M.torch_chunk_gated_delta_rule = fp32_delta if gdn == "fp32" else FLA
    for v in ("w4a16", "a4", "a4x"):
        if v == "w4a16":
            a4.uninstall(model)
        else:
            i_ = a4.install(model, exact=v == "a4", verbose=info_a4 is None)
            info_a4 = info_a4 or i_
        VAR[f"{v}/gdn_{gdn}"] = {name: logp(ids).cpu() for name, (ids, _) in ROWS.items()}
        print("ran", v, gdn, flush=True)
a4.uninstall(model)
M.torch_chunk_gated_delta_rule = FLA


def summarise(lps, kinds=("prompt", "gen")):
    d, agree, dtop, nll_v, nll_o, per = [], [], [], [], [], {}
    for name, (ids, rows) in ROWS.items():
        lp = lps[name]
        dd = []
        for p, t, lv, r1, top, kind in rows:
            if kind not in kinds or p == 0:
                continue
            o = lp[p - 1]
            dd.append(float(o[t]) - lv)
            agree.append(int(int(o.argmax()) == r1))
            dtop += [abs(float(o[k]) - v) for k, v in top.items()]
            nll_v.append(-lv); nll_o.append(-float(o[t]))
        d += dd
        per[name] = {"n": len(dd), "mean_abs": float(np.mean(np.abs(dd))) if dd else None}
    a = np.abs(d)
    return {"n": len(d), "mean_abs_dlogprob": float(a.mean()), "median_abs": float(np.median(a)), "p95_abs": float(np.quantile(a, 0.95)),
            "max_abs": float(a.max()), "mean_signed": float(np.mean(d)), "top1_agree": float(np.mean(agree)),
            "mean_abs_dlogprob_top5": float(np.mean(dtop)), "nll_vllm": float(np.mean(nll_v)), "nll_ours": float(np.mean(nll_o)),
            "per_prompt": per}


res = {"a4_info": {k: v for k, v in (info_a4 or {}).items() if k not in ("a13", "a2")}, "vs_vllm": {}, "vs_vllm_prompt_only": {},
       "vs_vllm_gen_only": {}, "between": {}}
for k, lps in VAR.items():
    res["vs_vllm"][k] = summarise(lps)
    res["vs_vllm_prompt_only"][k] = summarise(lps, ("prompt",))
    res["vs_vllm_gen_only"][k] = summarise(lps, ("gen",))
    s = res["vs_vllm"][k]
    print(f"{k:16s} n {s['n']} mean|dlp| {s['mean_abs_dlogprob']:.4f} median {s['median_abs']:.4f} p95 {s['p95_abs']:.4f} max {s['max_abs']:.3f} "
          f"top1 {s['top1_agree']:.4f} top5|dlp| {s['mean_abs_dlogprob_top5']:.4f} nll vllm {s['nll_vllm']:.4f} ours {s['nll_ours']:.4f}", flush=True)


def between(a, b):
    d, ag = [], []
    for name, (ids, rows) in ROWS.items():
        for p, t, *_ in rows:
            if p == 0:
                continue
            d.append(abs(float(VAR[a][name][p - 1][t]) - float(VAR[b][name][p - 1][t])))
            ag.append(int(int(VAR[a][name][p - 1].argmax()) == int(VAR[b][name][p - 1].argmax())))
    return {"mean_abs_dlogprob": float(np.mean(d)), "top1_agree": float(np.mean(ag))}


for a_, b_ in (("w4a16/gdn_bf16", "a4/gdn_bf16"), ("a4/gdn_bf16", "a4x/gdn_bf16"), ("a4/gdn_bf16", "a4/gdn_fp32"),
               ("w4a16/gdn_bf16", "w4a16/gdn_fp32")):
    res["between"][f"{a_} vs {b_}"] = between(a_, b_)
    print(a_, "vs", b_, res["between"][f"{a_} vs {b_}"], flush=True)
json.dump(res, open(args.out, "w"), indent=1)
print("done", flush=True)
