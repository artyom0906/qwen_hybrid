"""A heavy long-context code task for the distilled hybrid layer: writing the B200 attention kernels of this very
project (CuTe DSL, written after the model was trained) with the rest of the repository as context.

Per target file: context = every other source file of kernels/nv + hybrid_attn (the target last, the context cut at
the front or padded with unrelated text to exactly T tokens).  Three variants of the 12 QSA layers: teacher (plain
QSA), student_init (hybrid, untrained), student (hybrid, distilled).

  completion   teacher-forced on the whole target file: NLL and top-1 accuracy against the real code, KL / top-1
               agreement with the teacher; and the teacher with unrelated text in place of the repository
  generation   greedy continuation of the second half of a target (no KV cache: one full forward per token),
               compared token by token with the real code and with the teacher's continuation

  python experiments/code_eval.py --ckpt runs/distill/d0p1B/ckpt.pt --out runs/long/code.json --T 32768 131072
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--filler", default="runs/speed/text.bin")
ap.add_argument("--T", type=int, nargs="+", default=[32768])
ap.add_argument("--gen-tokens", type=int, default=96)
ap.add_argument("--gen-T", type=int, default=32768)
args = ap.parse_args()

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
from flashnext.loader import NGramTable, load  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.kernel_layer import KernelAttention  # noqa: E402

model, tok, info = load(gpus=(0,))
dev = model.get_input_embeddings().weight.device
for m in model.modules():
    if isinstance(m, NGramTable):
        a, b = int(m.offsets.min()), int(m.offsets.max()) + m.rows_per_shard * m.dim
        m.mm, m.offsets = np.array(m.mm[a:b]), m.offsets - a
layers = model.model.language_model.layers
qsa = [i for i, l in enumerate(layers) if hasattr(l, "self_attn")]
stock = {i: layers[i].self_attn for i in qsa}
ck = torch.load(args.ckpt, map_location=dev)
hyb = HybridConfig(top_blocks=512, k_raw=ck["args"]["k_raw"], window=128, sink=4)
mods = {"teacher": {i: KernelAttention(stock[i], HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0)) for i in qsa},
        "student_init": {i: KernelAttention(stock[i], hyb) for i in qsa}, "student": {}}
for i in qsa:
    ix = stock[i].indexer
    del stock[i].indexer
    own = copy.deepcopy(stock[i]).float()
    stock[i].indexer = ix
    own.indexer = ix
    s = KernelAttention(own, hyb)
    s.compressor.float()
    s.cmp_bias.data = s.cmp_bias.data.float()
    missing, unexpected = s.load_state_dict(ck["student"][i], strict=False)
    assert not unexpected and all(k.startswith("orig.indexer.") for k in missing), (missing, unexpected)
    mods["student"][i] = s
del ck
W = model.lm_head.weight
VARIANTS = ("teacher", "student_init", "student")


def enc(s):
    return tok(s, add_special_tokens=False).input_ids


with open(args.filler, "rb") as fh:
    filler = enc(fh.read().decode("utf-8", errors="ignore"))


@torch.no_grad()
def hidden(name, ids):
    for i in qsa:
        layers[i].self_attn = mods[name][i]
    x = torch.tensor(ids, device=dev)[None]
    return model.model(input_ids=x, use_cache=False).last_hidden_state[0]


@torch.no_grad()
def logp(h, pos):
    """log-probabilities of the token after each position in `pos` -> (len, V) float32, in chunks."""
    return torch.cat([(h[pos[a:a + 2048]] @ W.T).float().log_softmax(-1) for a in range(0, len(pos), 2048)])



FILES = ["kernels/nv/program.md", "kernels/nv/progress.md", "hybrid_attn/core.py", "hybrid_attn/sparse.py",
         "hybrid_attn/qwen.py", "hybrid_attn/nv_qsa.py", "kernels/nv/bench.py", "kernels/nv/hqsa/_contract.py",
         "kernels/nv/hqsa/_metadata.py", "kernels/nv/hqsa/_forward.py", "kernels/nv/hqsa/kernels/bprop_helpers.py",
         "kernels/nv/hqsa/kernels/bprop_dispatch.py", "kernels/nv/hqsa/kernels/fprop_prepare.py",
         "kernels/nv/hqsa/kernels/fprop_dense.py", "kernels/nv/hqsa/kernels/bprop_sm107.py",
         "kernels/nv/hqsa/kernels/bprop_sm100_base.py", "kernels/nv/hqsa/kernels/bprop_sm100.py",
         "kernels/nv/hqsa/kernels/fprop_sm100.py", "kernels/nv/hqsa/api.py", "kernels/nv/hybrid.py"]
TARGETS = ["kernels/nv/hybrid.py", "kernels/nv/hqsa/api.py", "kernels/nv/hqsa/kernels/fprop_sm100.py",
           "kernels/nv/hqsa/kernels/bprop_sm100.py"]
GEN = ["kernels/nv/hqsa/kernels/fprop_sm100.py", "kernels/nv/hybrid.py"]
src = {f: enc(f"\n\n# ===== file: {f} =====\n" + open(os.path.join(ROOT, f)).read()) for f in FILES}
print({f: len(v) for f, v in src.items()}, "total", sum(len(v) for v in src.values()), flush=True)


def build(target, T, repo=True, upto=None):
    """-> ids (T tokens), index of the first target token.  `upto`: keep only that many target tokens."""
    tgt = src[target][:upto] if upto else src[target]
    ctx = [t for f in FILES if f != target for t in src[f]] if repo else []
    ctx = (filler[: max(0, T - len(tgt) - len(ctx))] + ctx)[-(T - len(tgt)):]
    ids = ctx + tgt
    assert len(ids) == T
    return ids, len(ctx)


res = {"args": vars(args), "tokens": {f: len(v) for f, v in src.items()}, "completion": {}, "generation": {}}


def dump():
    json.dump(res, open(args.out, "w"), indent=1)


for T in args.T:
    for target in TARGETS:
        key = f"{T}:{target}"
        r = res["completion"][key] = {}
        try:
            n = len(src[target]) // 4 * 4
            if n + 1024 > T:
                continue
            ids, s0 = build(target, T, upto=n)
            t = torch.tensor(ids, device=dev)
            pos = torch.arange(s0 + 16, T, device=dev)
            ref = None
            runs = [(v, ids) for v in VARIANTS] + [("teacher_no_repo", build(target, T, repo=False, upto=n)[0])]
            for v, x in runs:
                lp = logp(hidden(v, x), pos - 1)
                if v == "teacher":
                    ref = lp
                r[v] = {"nll": F.nll_loss(lp, t[pos]).item(), "top1": (lp.argmax(-1) == t[pos]).float().mean().item(),
                        "kl_to_teacher": (ref.exp() * (ref - lp)).sum(-1).mean().item(),
                        "top1_agree_teacher": (ref.argmax(-1) == lp.argmax(-1)).float().mean().item(), "n": len(pos)}
                del lp
            del ref
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            r["error"] = repr(e)[:300]
        torch.cuda.empty_cache()
        print(key, json.dumps(r), flush=True)
        dump()

T = args.gen_T
for target in GEN:
    r = res["generation"][target] = {}
    try:
        half = len(src[target]) // 2
        ids0, s0 = build(target, T, upto=half)
        truth = src[target][half: half + args.gen_tokens]
        outs = {}
        for v in VARIANTS:
            ids, gen = list(ids0), []
            for _ in range(args.gen_tokens):
                h = hidden(v, ids)
                nxt = int((h[-1] @ W.T).float().argmax())
                gen.append(nxt)
                ids = ids[1:] + [nxt]            # fixed window of T tokens
            outs[v] = gen
            same = [a == b for a, b in zip(gen, truth)]
            r[v] = {"match_truth": sum(same) / len(same), "prefix_truth": (same + [False]).index(False),
                    "text": tok.decode(gen)}
            if v != "teacher":
                st = [a == b for a, b in zip(gen, outs["teacher"])]
                r[v]["match_teacher"] = sum(st) / len(st)
                r[v]["prefix_teacher"] = (st + [False]).index(False)
            print(target, v, json.dumps(r[v]), flush=True)
            dump()
        r["truth_text"] = tok.decode(truth)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        r["error"] = repr(e)[:300]
    dump()
