"""Index in memory, payload in tiers: the distilled hybrid layer when the raw K/V of a selected block may be cold.

The indexer keys of every block and the compressed entries (Kc/Vc) are always there; the raw K/V of a block are
hot only if the block was among the top-P blocks of some query between t - A and t - D (D = fetch latency in tokens,
A = how long a fetched block is kept), the local window is always hot.  A block of the top 64 whose raw K/V are
cold takes part by its compressed entry instead ("demote"); "fill": the 64 raw slots go to the best hot blocks.

T = 131072, book (last 16384 tokens) and code (bprop_sm100.py after the repository): share of the top-64 blocks
that were cold, hot blocks per layer, NLL, KL to the student with everything hot.

  python experiments/tier_eval.py --ckpt runs/distill/d0p1B/ckpt.pt --out runs/long/tier.json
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
import time  # noqa: E402

import transformers.models.qwen4_exp.modeling_qwen4_exp as M  # noqa: E402

import hybrid_attn.kernel_layer as KLm  # noqa: E402
from hybrid_attn.core import candidates  # noqa: E402

FLA = M.torch_chunk_gated_delta_rule


def fp32_delta(q, k, v, g, beta, **kw):   # the bf16 FLA kernel is not deterministic
    o, st = FLA(q.float(), k.float(), v.float(), g=g.float(), beta=beta.float(), **kw)
    return o.to(q.dtype), st


M.torch_chunk_gated_delta_rule = fp32_delta
ORIG = KLm.build_indices
TIER = [None]
ST = {}
INF = float("inf")


def tier_indices(scores, t, cfg):
    mode = TIER[0]
    if mode is None or cfg.k_raw >= cfg.top_blocks:
        return ORIG(scores, t, cfg)
    P, D, A, fill = mode
    m, kr = cfg.block, cfg.k_raw
    B, tq, nb = scores.shape
    assert B == 1 and tq == 1024 and 0 <= D <= A <= 1024
    cand, ws = candidates(t, nb, cfg)
    s = scores[0].float().masked_fill(~cand, -INF)
    top = s.topk(cfg.top_blocks, dim=-1)
    valid = top.values > -INF
    cur = torch.zeros(tq, nb, dtype=torch.bool, device=dev)
    if P:
        cur.scatter_(1, top.indices[:, :P], valid[:, :P])
    if int(t[0]) == 0:
        ST["prev"] = torch.zeros_like(cur)
    cs = torch.cat([ST["prev"], cur]).int().cumsum(0, dtype=torch.int32)
    cs = torch.cat([torch.zeros_like(cs[:1]), cs])
    j = torch.arange(tq, device=dev) + tq
    hot = (cs[j - D + 1] - cs[j - A]) > 0                        # in the top P of a query in [t - A, t - D]
    ST["prev"] = cur
    del cs
    is_hot = hot.gather(1, top.indices) & valid
    if fill:
        raw = is_hot & (is_hot.int().cumsum(1) <= kr)
    else:
        raw = is_hot.clone()
        raw[:, kr:] = False
    cmp = valid & ~raw
    need = valid[:, :kr]
    ST["cold"] += (need & ~is_hot[:, :kr]).sum().item()
    ST["need"] += need.sum().item()
    ST["raw"] += raw.sum().item()
    ST["hot"] += hot.sum().item()
    ST["q"] += tq

    def ids(sel, n):                                             # ascending block ids, -1 padded
        x = torch.where(sel, top.indices, nb).sort(dim=1).values[:, :n]
        return torch.where(x < nb, x, -1)

    sink = torch.arange(cfg.sink, device=dev)[None].expand(tq, -1)
    sink = torch.where((sink <= t[:, None]) & (sink < ws[:, None]), sink, -1)
    win = ws[:, None] + torch.arange(cfg.window + m - 1, device=dev)[None]
    win = torch.where(win <= t[:, None], win, -1)
    blk = ids(raw, kr)
    far = torch.where(blk[..., None] >= 0, blk[..., None] * m + torch.arange(m, device=dev), -1).flatten(-2)
    return torch.cat([sink, win, far], -1)[None].int(), ids(cmp, cfg.top_blocks)[None].int()


KLm.build_indices = tier_indices
T = 131072
with open("runs/long/book.txt", encoding="utf-8-sig") as fh:
    book = enc(fh.read())
ids_c, s0, _ = build(BP, T, 300000)
CTX = {"book": (book[1000:1000 + T], T - 4096), "code": (ids_c, s0 + 16)}
if os.environ.get("ONLY"):
    CTX = {os.environ["ONLY"]: CTX[os.environ["ONLY"]]}
END = [tok.convert_tokens_to_ids(x) for x in ("<|im_end|>", "<|endoftext|>")]
MODES = [("teacher", None), ("student", None), ("student", "wide"), ("student", (0, 1, 1, False))]
MODES += [("student", (P, D, A, False)) for P in (64, 512) for D in (1, 16, 64) for A in sorted({D, 1024})]
MODES += [("student", (512, D, 1024, True)) for D in (1, 16, 64)]
res = {}
for name, (ids, p0) in CTX.items():
    assert len(ids) == T
    x = torch.tensor(ids, device=dev)
    pos = torch.arange(p0, T, device=dev)
    ref, r = None, {}
    res[name] = r
    for v, mode in MODES:
        # "wide": the unchanged selection through tier_indices (every block hot) - must equal the stock path
        TIER[0] = (512, 0, 1, False) if mode == "wide" else mode
        key = v + ("" if mode is None else " " + (mode if mode == "wide" else "P%d D%d A%d%s" % (*mode[:3], " fill" if mode[3] else "")))
        ST.update(cold=0, need=0, raw=0, hot=0, q=0)
        try:
            t0 = time.perf_counter()
            lp = logp(hidden(v, ids), pos - 1)
            if v == "student" and mode is None:
                ref = lp
            r[key] = {"nll": F.nll_loss(lp, x[pos]).item(), "p_end": lp[:, END].exp().sum(-1).mean().item(),
                      "s": time.perf_counter() - t0}
            if ref is not None:
                kl = (ref.exp() * (ref - lp)).sum(-1)
                r[key].update(kl=kl.mean().item(), kl_p99=kl.quantile(0.99).item(),
                              top1_agree=(ref.argmax(-1) == lp.argmax(-1)).float().mean().item())
            if ST["q"]:
                r[key].update(cold_share=ST["cold"] / max(ST["need"], 1), raw_blocks=ST["raw"] / ST["q"],
                              hot_blocks=ST["hot"] / ST["q"])
            if v == "teacher":
                tref = lp
            elif mode is None:
                kl = (tref.exp() * (tref - lp)).sum(-1)
                r[key]["kl_teacher_to_student"] = kl.mean().item()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            r[key] = {"error": repr(e)[:300]}
        print(name, key, json.dumps(r[key]), flush=True)
        torch.cuda.empty_cache()
        json.dump(res, open(args.out, "w"), indent=1)
print("done", flush=True)
