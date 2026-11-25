"""Third pass (sweep of the unrelated prefix, selection bans, failure samples).  Why the code task of code_eval.py is erratic at 131072 tokens: diagnostics on one B200.

  kernel_check  both kernels (plain QSA bitmap path, hybrid path) against the torch reference `gathered_attention`
                on the real layer inputs of the 131072-token code context, sampled target queries
  runs          teacher-forced NLL of the target file for a matrix of layer variants x contexts x lengths
                (per-token NLL kept in <out>.pt)
  sel           what the teacher's indexer selects for queries inside the target: is the query's own block / the
                last 8 / 32 blocks among the top 512, how many selected blocks fall into which file

  python experiments/code_diag.py --ckpt runs/distill/d0p1B/ckpt.pt --out runs/long/diag.json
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
args = ap.parse_args()

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
from flashnext.loader import NGramTable, load  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.core import select_blocks  # noqa: E402
from hybrid_attn.kernel_layer import SEL_CHUNK, KernelAttention, hybrid  # noqa: E402
from hybrid_attn.qwen import _rope  # noqa: E402
from hybrid_attn.sparse import build_indices, gathered_attention  # noqa: E402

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
KR = ck["args"]["k_raw"]


def cfg(k_raw, window, sink):
    return HybridConfig(top_blocks=512, k_raw=k_raw, window=window, sink=sink)


TCFG, HYB = cfg(512, 0, 0), cfg(KR, 128, 4)
CONFIGS = {"teacher": TCFG, "student_init": HYB}
mods = {n: {i: KernelAttention(stock[i], c) for i in qsa} for n, c in CONFIGS.items()}
for n in ("student",):
    mods[n] = {}
for i in qsa:
    ix = stock[i].indexer
    del stock[i].indexer
    own = copy.deepcopy(stock[i]).float()
    stock[i].indexer = ix
    own.indexer = ix
    s = KernelAttention(own, HYB)
    s.compressor.float()
    s.cmp_bias.data = s.cmp_bias.data.float()
    sd = ck["student"][i]
    missing, unexpected = s.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("orig.indexer.") for k in missing), (missing, unexpected)
    mods["student"][i] = s
del ck
W = model.lm_head.weight
ALL = list(mods)
CORE = ["teacher", "t_win", "student_init", "student"]


def enc(s):
    return tok(s, add_special_tokens=False).input_ids


with open(args.filler, "rb") as fh:
    filler = enc(fh.read().decode("utf-8", errors="ignore"))

FILES = ["kernels/nv/program.md", "kernels/nv/progress.md", "hybrid_attn/core.py", "hybrid_attn/sparse.py",
         "hybrid_attn/qwen.py", "hybrid_attn/nv_qsa.py", "kernels/nv/bench.py", "kernels/nv/hqsa/_contract.py",
         "kernels/nv/hqsa/_metadata.py", "kernels/nv/hqsa/_forward.py", "kernels/nv/hqsa/kernels/bprop_helpers.py",
         "kernels/nv/hqsa/kernels/bprop_dispatch.py", "kernels/nv/hqsa/kernels/fprop_prepare.py",
         "kernels/nv/hqsa/kernels/fprop_dense.py", "kernels/nv/hqsa/kernels/bprop_sm107.py",
         "kernels/nv/hqsa/kernels/bprop_sm100_base.py", "kernels/nv/hqsa/kernels/bprop_sm100.py",
         "kernels/nv/hqsa/kernels/fprop_sm100.py", "kernels/nv/hqsa/api.py", "kernels/nv/hybrid.py"]
BP, FP = "kernels/nv/hqsa/kernels/bprop_sm100.py", "kernels/nv/hqsa/kernels/fprop_sm100.py"
src = {f: enc(f"\n\n# ===== file: {f} =====\n" + open(os.path.join(ROOT, f)).read()) for f in FILES}
REG = ["filler"] + FILES                                # region ids of the selection statistics


def grams(x, n=12):
    return {tuple(x[i:i + n]) for i in range(len(x) - n + 1)}


overlap = {}
for t_ in (BP, FP, "kernels/nv/hqsa/api.py", "kernels/nv/hybrid.py"):
    g = grams(src[t_])
    overlap[t_] = {f: len(g & grams(src[f])) / len(g) for f in FILES if f != t_}
    print("12-gram overlap", t_, {f.split("/")[-1]: round(v, 3) for f, v in overlap[t_].items() if v > 0.02}, flush=True)


def build(target, T, off=0):
    """filler[off:] | every other file | target -> ids (T), first target token, filler length."""
    tgt = src[target][: len(src[target]) // 4 * 4]
    room = T - len(tgt)
    ctx = [t for f in FILES if f != target for t in src[f]]
    pad = room - len(ctx)
    assert pad > 0
    ids = filler[off: off + pad] + ctx + tgt
    assert len(ids) == T
    return ids, room, pad


@torch.no_grad()
def hidden(name, ids, pre=None):
    for i in qsa:
        layers[i].self_attn = mods[name][i]
    hs = [mods[name][i].register_forward_pre_hook(lambda m, a, kw, i=i: pre(i, m, a, kw), with_kwargs=True)
          for i in (qsa if pre else [])]
    try:
        x = torch.tensor(ids, device=dev)[None]
        return model.model(input_ids=x, use_cache=False).last_hidden_state[0]
    finally:
        for h in hs:
            h.remove()


@torch.no_grad()
def logp(h, pos):
    return torch.cat([(h[pos[a:a + 2048]] @ W.T).float().log_softmax(-1) for a in range(0, len(pos), 2048)])


def io(a, kw):
    hs = a[0] if a else kw["hidden_states"]
    pe = a[1] if len(a) > 1 else kw["position_embeddings"]
    return hs, pe


res = {"runs": {}}
tokens = {}


def dump():
    json.dump(res, open(args.out, "w"), indent=1)
    torch.save(tokens, os.path.splitext(args.out)[0] + ".pt")



import math  # noqa: E402

# Fourth pass: how much of the 131072 failure is probability mass on end-of-turn tokens.
T = 131072
END = [tok.convert_tokens_to_ids(x) for x in ("<|im_end|>", "<|endoftext|>")]
print("end ids", END, flush=True)
PLAN = [(t_, o) for t_ in (BP, FP, "kernels/nv/hybrid.py", "kernels/nv/hqsa/api.py") for o in (0, 300000)]
for target, off in PLAN:
    key = f"{target.split('/')[-1]}:off{off}"
    r = res["runs"][key] = {}
    try:
        ids, s0, pad = build(target, T, off)
        t = torch.tensor(ids, device=dev)
        pos = torch.arange(s0 + 16, T, device=dev)
        ref = ref2 = None
        for v in ["teacher", "teacher_again", "student_init", "student"]:
            lp = logp(hidden(v.replace("_again", ""), ids), pos - 1)
            pe = lp[:, END].exp().sum(-1)
            lp2 = lp.clone()
            lp2[:, END] = -math.inf
            lp2 = lp2.log_softmax(-1)                       # the same distribution without the end-of-turn tokens
            if ref is None:
                ref, ref2 = lp, lp2
            nll, nll2 = F.nll_loss(lp, t[pos], reduction="none"), F.nll_loss(lp2, t[pos], reduction="none")
            kl2 = (ref2.exp() * (ref2 - lp2).nan_to_num(0.0, 0.0, 0.0)).sum(-1)
            r[v] = {"nll": nll.mean().item(), "nll_no_end": nll2.mean().item(),
                    "top1_no_end": (lp2.argmax(-1) == t[pos]).float().mean().item(),
                    "p_end_mean": pe.mean().item(), "p_end_gt_half": (pe > 0.5).float().mean().item(),
                    "nll_gt5": (nll > 5).float().mean().item(),
                    "gt5_that_are_end": ((nll > 5) & (pe > 0.5)).float().sum().item() / max(1, int((nll > 5).sum())),
                    "kl_to_first": (ref.exp() * (ref - lp)).sum(-1).mean().item(), "kl_no_end_to_first": kl2.mean().item()}
            print(key, v, json.dumps(r[v]), flush=True)
            del lp, lp2
        del ref, ref2
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        r["error"] = repr(e)[:300]
    torch.cuda.empty_cache()
    json.dump(res, open(args.out, "w"), indent=1)
print("done", flush=True)
