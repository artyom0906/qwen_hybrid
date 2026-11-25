"""Why the code task of code_eval.py is erratic at 131072 tokens: diagnostics on one B200.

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
CONFIGS = {"teacher": TCFG, "t511": cfg(511, 0, 0), "t_win": cfg(511, 128, 0), "t_win_sink": cfg(511, 128, 4),
           "c64_nowin": cfg(KR, 0, 0), "student_init": HYB}
mods = {n: {i: KernelAttention(stock[i], c) for i in qsa} for n, c in CONFIGS.items()}
for n in ("student", "student_projonly", "student_cmponly"):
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
    p = KernelAttention(own, HYB)                     # trained projections, untrained compressor / bias
    p.compressor.float()
    p.cmp_bias.data = p.cmp_bias.data.float()
    mods["student_projonly"][i] = p
    c = KernelAttention(stock[i], HYB)                # stock projections, trained compressor / bias
    c.compressor.load_state_dict({k[len("compressor."):]: v for k, v in sd.items() if k.startswith("compressor.")})
    c.cmp_bias.data.copy_(sd["cmp_bias"])
    mods["student_cmponly"][i] = c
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


def build(target, T, mode="orig"):
    """-> ids (T), index of the first target token, region id per token.
    orig     filler | every other file | target          (cut at the front to T)
    tail32k  filler | what a 32768-token context holds | target   (the same T: only the length differs)
    nodup    as orig, without the files that share > 15 % of the target's 12-grams
    norepo   filler | target"""
    tgt = src[target][: len(src[target]) // 4 * 4]
    room = T - len(tgt)
    names = [f for f in FILES if f != target]
    if mode == "nodup":
        names = [f for f in names if overlap[target][f] <= 0.15]
    if mode == "norepo":
        names = []
    ctx = [t for f in names for t in src[f]]
    lab = [REG.index(f) for f in names for _ in src[f]]
    if mode == "tail32k":
        keep = 32768 - len(tgt)
        ctx, lab = ctx[-keep:], lab[-keep:]
    pad = max(0, room - len(ctx))
    ctx, lab = (filler[:pad] + ctx)[-room:], ([0] * pad + lab)[-room:]
    ids = ctx + tgt
    assert len(ids) == T
    return ids, room, torch.tensor(lab + [REG.index(target)] * len(tgt), device=dev)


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


res = {"overlap": overlap, "kernel_check": {}, "runs": {}, "sel": {}}
tokens = {}


def dump():
    json.dump(res, open(args.out, "w"), indent=1)
    torch.save(tokens, os.path.splitext(args.out)[0] + ".pt")


# --- 1. the kernels against the torch reference at 131072 -----------------------------------------------------------
@torch.no_grad()
def kcheck(m, hs, pe, tq):
    """Mirror of KernelAttention.forward up to the kernel; relative error of the kernel on the queries tq."""
    o, c = m.orig, m.cfg
    B, T, _ = hs.shape
    cos, sin = (x[:, -T:, :] for x in pe)
    hd, bf = o.head_dim, torch.bfloat16
    q, _ = torch.chunk(o.q_proj(hs).view(B, T, -1, hd * 2), 2, dim=-1)
    q = _rope(o.q_norm(q).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
    k = _rope(o.k_norm(o.k_proj(hs).view(B, T, -1, hd)).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
    v = o.v_proj(hs).view(B, T, -1, hd).transpose(1, 2)
    if c.k_raw < c.top_blocks:
        wk, wv = m.compressor.weights(hs)
        kc, vc = m.compressor.compress(k, wk), m.compressor.compress(v, wv)
    else:
        kc = vc = k.new_zeros(B, k.shape[1], 1, hd)
    with torch.autocast("cuda", enabled=False):
        scores = m.block_scores(hs, cos, sin)
        ri, ci = [], []
        for a in range(0, T, SEL_CHUNK):
            b = min(a + SEL_CHUNK, T)
            r_, c_ = build_indices(scores(a, b), torch.arange(a, b, device=q.device), c)
            ri.append(r_), ci.append(c_)
        ri, ci = torch.cat(ri, 1), torch.cat(ci, 1)
        sel = hybrid.prepare(ri[0].contiguous(), ci[0].contiguous(), T, T // c.block)
    f = lambda x: x[0].transpose(0, 1).to(bf).contiguous()  # noqa: E731
    out, _ = hybrid.forward(f(q), f(k), f(v), f(kc), f(vc), sel, m.cmp_bias, o.scaling)
    errs = []
    for a in range(0, len(tq), 32):
        t = tq[a:a + 32]
        ref = gathered_attention(q[:, :, t].float(), k.float(), v.float(), kc.float(), vc.float(), ri[:, t], ci[:, t],
                                 m.cmp_bias.float(), o.scaling)[0].transpose(0, 1)
        got = out[t].float()
        errs.append(((got - ref).square().sum().item(), ref.square().sum().item()))
    return (sum(e[0] for e in errs) / sum(e[1] for e in errs)) ** 0.5


try:
    T = 131072
    ids, s0, lab = build(BP, T)
    tq = torch.randperm(T - s0, generator=torch.Generator().manual_seed(0))[:128].sort().values.to(dev) + s0
    chk = [qsa[0], qsa[len(qsa) // 2], qsa[-1]]

    def pre_check(i, m, a, kw):
        if i in chk:
            hs, pe = io(a, kw)
            res["kernel_check"][i] = {n: kcheck(mods[n][i], hs, pe, tq) for n in ("teacher", "t511", "t_win", "student_init")}
            print("kernel check layer", i, res["kernel_check"][i], flush=True)
            torch.cuda.empty_cache()

    hidden("teacher", ids, pre_check)
except Exception as e:  # noqa: BLE001
    import traceback
    traceback.print_exc()
    res["kernel_check"]["error"] = repr(e)[:300]
torch.cuda.empty_cache()
dump()


# --- 2. selection statistics of the teacher -------------------------------------------------------------------------
def sel_hook(store, s0, T, lab):
    blab = F.one_hot(lab[::4], len(REG)).float()                       # (NB, R)
    starts = torch.linspace(s0 + 64, T - 65, 8).long().tolist()

    def pre(i, m, a, kw):
        hs, pe = io(a, kw)
        cos, sin = (x[:, -T:, :] for x in pe)
        with torch.autocast("cuda", enabled=False):
            scores = m.block_scores(hs, cos, sin)
            acc = {"own": [], "last8": [], "last32": [], "rank_last": [], "regions": []}
            for st in starts:
                t = torch.arange(st, st + 64, device=dev)
                sc = scores(st, st + 64)
                sel, _, ws = select_blocks(sc, t, TCFG)
                sel, sc = sel[0], sc[0]
                nbc = ws // 4                                           # candidate blocks of every query
                last = nbc[:, None] - 1 - torch.arange(32, device=dev)[None]
                g = sel.gather(1, last).float()
                acc["last8"].append(g[:, :8].mean().item())
                acc["last32"].append(g.mean().item())
                full = t % 4 == 3                                       # the query's own block is complete
                acc["own"].append(g[full, 0].mean().item())
                cand = torch.arange(sc.shape[1], device=dev)[None] < nbc[:, None]
                top = sc.gather(1, last[:, :1])
                acc["rank_last"].append(((sc > top) & cand).sum(1).float().median().item())
                acc["regions"].append((sel.float() @ blab).mean(0))
        r = torch.stack(acc.pop("regions")).mean(0).tolist()
        store[i] = {k: sum(v) / len(v) for k, v in acc.items()}
        store[i]["blocks_by_region"] = {REG[j].split("/")[-1]: round(x, 1) for j, x in enumerate(r) if x >= 0.5}
    return pre


# --- 3. the matrix --------------------------------------------------------------------------------------------------
PLAN = [(131072, BP, "orig", ALL), (32768, BP, "orig", ALL), (131072, BP, "tail32k", CORE), (131072, BP, "nodup", CORE),
        (131072, BP, "norepo", CORE), (65536, BP, "orig", CORE),
        (131072, FP, "orig", ALL), (32768, FP, "orig", ALL), (131072, FP, "tail32k", CORE), (131072, FP, "nodup", CORE),
        (131072, FP, "norepo", CORE), (65536, FP, "orig", CORE),
        (131072, "kernels/nv/hybrid.py", "orig", ALL), (131072, "kernels/nv/hybrid.py", "tail32k", CORE),
        (131072, "kernels/nv/hybrid.py", "norepo", CORE), (32768, "kernels/nv/hybrid.py", "norepo", CORE),
        (32768, BP, "norepo", CORE), (32768, FP, "norepo", CORE)]
for T, target, mode, variants in PLAN:
    key = f"{T}:{target.split('/')[-1]}:{mode}"
    r = res["runs"][key] = {}
    tokens[key] = {}
    try:
        ids, s0, lab = build(target, T, mode)
        t = torch.tensor(ids, device=dev)
        pos = torch.arange(s0 + 16, T, device=dev)
        ref = None
        for v in variants:
            pre = None
            if v == "teacher":
                res["sel"][key] = {}
                pre = sel_hook(res["sel"][key], s0, T, lab)
            lp = logp(hidden(v, ids, pre), pos - 1)
            if v == "teacher":
                ref = lp
            nll = F.nll_loss(lp, t[pos], reduction="none")
            kl = (ref.exp() * (ref - lp)).sum(-1)
            n = len(pos) // 8
            r[v] = {"nll": nll.mean().item(), "top1": (lp.argmax(-1) == t[pos]).float().mean().item(),
                    "kl_to_teacher": kl.mean().item(),
                    "top1_agree_teacher": (ref.argmax(-1) == lp.argmax(-1)).float().mean().item(),
                    "nll_median": nll.median().item(), "nll_gt5": (nll > 5).float().mean().item(),
                    "nll_octiles": [nll[j * n:(j + 1) * n].mean().item() for j in range(8)], "n": len(pos)}
            tokens[key][v] = nll.half().cpu()
            del lp
            print(key, v, json.dumps(r[v]), flush=True)
        if key in res["sel"]:
            print(key, "sel", json.dumps(res["sel"][key]), flush=True)
        del ref
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        r["error"] = repr(e)[:300]
    torch.cuda.empty_cache()
    dump()
print("done", flush=True)
