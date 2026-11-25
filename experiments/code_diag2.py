"""Second pass (repeats, context dissection, copy analysis).  Why the code task of code_eval.py is erratic at 131072 tokens: diagnostics on one B200.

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


DOCS = FILES[:2]


def build(target, T, mode="orig"):
    """-> ids (T), index of the first target token.
    orig          filler | every other file | target (cut at the front to T)
    tail64k       filler | what a 65536-token context holds | target
    nodocs        orig without program.md / progress.md
    docs_tail64k  filler | the two .md | what a 65536-token context holds | target
    filler2       orig with another stretch of the filler text"""
    tgt = src[target][: len(src[target]) // 4 * 4]
    room = T - len(tgt)
    names = [f for f in FILES if f != target and not (mode == "nodocs" and f in DOCS)]
    ctx = [t for f in names for t in src[f]]
    if mode in ("tail64k", "docs_tail64k"):
        ctx = ctx[-(65536 - len(tgt)):]
    if mode == "docs_tail64k":
        ctx = [t for f in DOCS for t in src[f]] + ctx
    off = 300000 if mode == "filler2" else 0
    ctx = (filler[off: off + max(0, room - len(ctx))] + ctx)[-room:]
    ids = ctx + tgt
    assert len(ids) == T
    return ids, room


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




def copy_classes(ids, s0, pos, nll, top1, n=8):
    """Positions of the target by what the context offers after the same n preceding tokens."""
    nxt = {}
    for i in range(n, s0):
        nxt.setdefault(tuple(ids[i - n:i]), set()).add(ids[i])
    cls = []
    for p in pos.tolist():
        c = nxt.get(tuple(ids[p - n:p]))
        cls.append(0 if not c else 1 if c == {ids[p]} else 2 if ids[p] in c else 3)
    cls = torch.tensor(cls, device=nll.device)
    truth = torch.tensor(ids, device=nll.device)[pos]
    out = {}
    for j, name in enumerate(("no_match", "copy_unique", "copy_ambiguous", "match_but_differs")):
        mk = cls == j
        if mk.any():
            out[name] = {"share": mk.float().mean().item(), "nll": nll[mk].mean().item(),
                         "top1": (top1[mk] == truth[mk]).float().mean().item()}
    return out


PLAN = [(131072, BP, "orig", True), (65536, BP, "orig", True), (131072, BP, "tail64k", True), (102400, BP, "orig", True),
        (131072, BP, "filler2", False), (131072, BP, "nodocs", False), (131072, BP, "docs_tail64k", False),
        (32768, BP, "orig", False), (98304, BP, "orig", False), (81920, BP, "orig", False),
        (131072, FP, "orig", False), (65536, FP, "orig", False), (131072, "kernels/nv/hybrid.py", "orig", False),
        (65536, "kernels/nv/hybrid.py", "orig", False)]
for T, target, mode, students in PLAN:
    key = f"{T}:{target.split('/')[-1]}:{mode}"
    r = res["runs"][key] = {}
    tokens[key] = {}
    try:
        ids, s0 = build(target, T, mode)
        t = torch.tensor(ids, device=dev)
        pos = torch.arange(s0 + 16, T, device=dev)
        keep, div = {}, {}

        def pre(i, m, a, kw):
            h = io(a, kw)[0][0]
            if i in keep:                       # second run of the teacher: how far its layer inputs have moved
                d = (h.float() - keep[i].float())
                div[i] = {"all": (d.square().sum() / keep[i].float().square().sum()).sqrt().item(),
                          "target": (d[s0:].square().sum() / keep[i][s0:].float().square().sum()).sqrt().item(),
                          "max_tok": (d.square().sum(-1) / keep[i].float().square().sum(-1)).sqrt().max().item()}
                del keep[i]
            else:
                keep[i] = h.clone()

        ref = None
        for v in ["teacher", "teacher_again"] + (["student_init", "student"] if students else []):
            lp = logp(hidden(v.replace("_again", ""), ids, pre if v.startswith("teacher") else None), pos - 1)
            if v == "teacher":
                ref = lp
            nll = F.nll_loss(lp, t[pos], reduction="none")
            top1 = lp.argmax(-1)
            n = len(pos) // 8
            r[v] = {"nll": nll.mean().item(), "top1": (top1 == t[pos]).float().mean().item(),
                    "kl_to_teacher": (ref.exp() * (ref - lp)).sum(-1).mean().item(),
                    "top1_agree_teacher": (ref.argmax(-1) == top1).float().mean().item(),
                    "nll_gt5": (nll > 5).float().mean().item(),
                    "nll_octiles": [nll[j * n:(j + 1) * n].mean().item() for j in range(8)],
                    "copy": copy_classes(ids, s0, pos, nll, top1), "n": len(pos)}
            tokens[key][v] = nll.half().cpu()
            del lp
            print(key, v, json.dumps(r[v]), flush=True)
        r["layer_input_divergence"] = div
        print(key, "div", json.dumps(div), flush=True)
        del ref, keep
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        r["error"] = repr(e)[:300]
    torch.cuda.empty_cache()
    dump()
print("done", flush=True)
