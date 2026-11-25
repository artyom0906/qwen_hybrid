"""Retrieval over half a million tokens: teacher / distilled hybrid layer / hybrid layer with a hot tier (the
forward in pieces of scale_eval.py, one B200).

  kv     64 lines "The access code for <made-up name> is <6 digits>." scattered over unrelated text, the same lines
         again in random order at the very end: exact match and NLL of the digits by the distance to the needle
  copy   a 2048-token book passage 1024 tokens after the start, unrelated text, the passage again at the end:
         NLL / top-1 on the second occurrence

With the hot tier the needle's raw K/V are cold when it is asked for (they arrive 16-32 tokens later, after the
answer): the answer has to come out of the compressed entries.

  python experiments/needle_eval.py --ckpt runs/distill/d0p1B/ckpt.pt --out runs/long/needle.json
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
ap.add_argument("--T", type=int, nargs="+", default=[131072, 524288])
ap.add_argument("--cap", type=int, nargs="+", default=[16384, 4096])
ap.add_argument("--pairs", type=int, default=64)
ap.add_argument("--episodes", type=int, default=2)
ap.add_argument("--coarse", default="", help="ckpt of train_coarse.py")
ap.add_argument("--coarse-variants", default="16x1")
ap.add_argument("--budget", type=int, nargs="+", default=[4096])
ap.add_argument("--no-mean", action="store_true")
ap.add_argument("--run", type=int, nargs="+", default=None, help="indices of the variants to run")
ap.add_argument("--only-learned", action="store_true", help="extra budgets: no oracle, retrieval for the learned modes only")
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
CONV = M.causal_conv1d_fn
INF = float("inf")
res = {"params_gb": {}, "check": {}, "runs": {}}

# --- what the weights are made of ------------------------------------------------------------------------------
acc = {}
for n_, p in list(model.named_parameters()) + list(model.named_buffers()):
    g = ("experts" if ".experts." in n_ else "moe_other" if ".mlp." in n_ else "gdn" if ".linear_attn." in n_ else
         "qsa" if ".self_attn." in n_ else "ple" if ".ple." in n_ else "hyper" if "hyper_connection" in n_ else
         "vision" if "visual" in n_ or "vision" in n_ else "embed/head" if "embed" in n_ or "lm_head" in n_ else "other")
    a = acc.setdefault(g, [0, 0, set()])
    a[0] += p.numel() * p.element_size()
    a[1] += p.numel()
    a[2].add(str(p.dtype))
res["params_gb"] = {g: {"gb": a[0] / 2 ** 30, "elements_b": a[1] / 1e9, "dtypes": sorted(a[2])} for g, a in acc.items()}
res["params_gb"]["ngram_table_ram"] = {"gb": sum(m.mm.nbytes for m in model.modules() if isinstance(m, NGramTable)) / 2 ** 30}
res["config"] = {k: v for k, v in model.config.text_config.to_dict().items()
                 if isinstance(v, (int, float, str)) and not k.startswith("_")}
print("params", json.dumps(res["params_gb"]), flush=True)
print("config", json.dumps(res["config"]), flush=True)

# --- the forward in pieces --------------------------------------------------------------------------------------
STOCK = {}
CH = 16384


def pieces(f, x):
    return [f(x[:, a:a + CH]) for a in range(0, x.shape[1], CH)]


def gdn_forward(m):
    def fwd(hidden_states, cache_params=None, attention_mask=None, **kw):
        assert cache_params is None
        B, T_, _ = hidden_states.shape
        ks, w = m.conv_kernel_size, m.conv1d.weight.squeeze(1)
        r = m.num_v_heads // m.num_k_heads
        tail, state, outs = None, None, []
        for a in range(0, T_, 65536):
            h = hidden_states[:, a:a + 65536]
            n = h.shape[1]
            mixed = m.in_proj_qkv(h).transpose(1, 2)
            z = m.in_proj_z(h).reshape(B, n, -1, m.head_v_dim)
            b_, a_ = m.in_proj_b(h), m.in_proj_a(h)
            full = mixed if tail is None else torch.cat([tail, mixed], -1)
            tail = full[:, :, -(ks - 1):].clone()
            conv = CONV(full, w, m.conv1d.bias, activation=m.activation)[:, :, -n:].transpose(1, 2)
            del full, mixed
            q, k, v = torch.split(conv, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
            q, k = q.reshape(B, n, -1, m.head_k_dim), k.reshape(B, n, -1, m.head_k_dim)
            v = v.reshape(B, n, -1, m.head_v_dim)
            g = -m.A_log.float().exp() * F.softplus(a_.float() + m.dt_bias)
            if r > 1:
                q, k = q.repeat_interleave(r, dim=2), k.repeat_interleave(r, dim=2)
            core, state = FLA(q.float(), k.float(), v.float(), g=g.float(), beta=b_.sigmoid().float(),
                              initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
            core = m.norm(core.to(h.dtype).reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim))
            outs.append(m.out_proj(core.reshape(B, n, -1)))
            del q, k, v, g, core, conv, z
        return torch.cat(outs, 1)
    return fwd


def ple_forward(m, stock, over=2048):
    def fwd(hidden_states, input_ids, past_key_values, conv_mask=None):
        assert past_key_values is None
        outs = []
        for a in range(0, hidden_states.shape[1], CH):
            lo = max(0, a - over)
            cm = None if conv_mask is None else conv_mask[:, lo:a + CH]
            outs.append(stock(hidden_states[:, lo:a + CH], input_ids[:, lo:a + CH], None, conv_mask=cm)[:, a - lo:])
        return torch.cat(outs, 1)
    return fwd


def hyper_forward(stock):
    def fwd(x):
        o = pieces(stock, x)
        return torch.cat([p[0] for p in o], 1), x, torch.cat([p[2] for p in o], 1)
    return fwd


def chunked(on):
    for i, l in enumerate(layers):
        if i not in STOCK:
            STOCK[i] = {"mlp": l.mlp.forward, "ah": l.attn_hyper_connection.forward, "mh": l.mlp_hyper_connection.forward,
                        "ple": l.ple.forward if l.ple is not None else None,
                        "gdn": l.linear_attn.forward if hasattr(l, "linear_attn") else None}
        s = STOCK[i]
        l.mlp.forward = (lambda x, f=s["mlp"]: torch.cat(pieces(f, x), 1)) if on else s["mlp"]
        l.attn_hyper_connection.forward = hyper_forward(s["ah"]) if on else s["ah"]
        l.mlp_hyper_connection.forward = hyper_forward(s["mh"]) if on else s["mh"]
        if l.ple is not None:
            l.ple.forward = ple_forward(l.ple, s["ple"]) if on else s["ple"]
        if s["gdn"] is not None:
            l.linear_attn.forward = gdn_forward(l.linear_attn) if on else s["gdn"]


def fp32_delta(q, k, v, g, beta, **kw):
    o, st = FLA(q.float(), k.float(), v.float(), g=g.float(), beta=beta.float(), **kw)
    return o.to(q.dtype), st


M.torch_chunk_gated_delta_rule = fp32_delta

# --- hot tier of fixed capacity ---------------------------------------------------------------------------------
ORIG = KLm.build_indices
TIER = [None]
ST = {}
SUB = 16


def tier_indices(scores, t, cfg):
    cap = TIER[0]
    if cap is None or cfg.k_raw >= cfg.top_blocks:
        return ORIG(scores, t, cfg)
    m, kr = cfg.block, cfg.k_raw
    B, tq, nb = scores.shape
    assert B == 1 and tq % SUB == 0
    cand, ws = candidates(t, nb, cfg)
    s = scores[0].float().masked_fill(~cand, -INF)
    top = s.topk(cfg.top_blocks, dim=-1)
    del s
    valid = top.values > -INF
    if int(t[0]) == 0:
        ST["last"], ST["pend"], ST["k"] = torch.full((nb,), -1, dtype=torch.int32, device=dev), [], 0
    last = ST["last"]
    is_hot = torch.zeros_like(valid)
    for a in range(0, tq, SUB):
        if len(ST["pend"]) == 2:                                  # wants of the sub-chunk before the previous one
            k0, idx0 = ST["pend"].pop(0)
            last[idx0] = k0
        if cap == 0:
            hot = last >= 0
        else:
            hot = torch.zeros(nb, dtype=torch.bool, device=dev)
            hot[last.topk(min(cap, nb)).indices] = True
            hot &= last >= 0
        rows = slice(a, a + SUB)
        is_hot[rows] = hot[top.indices[rows]] & valid[rows]
        ST["pend"].append((ST["k"], top.indices[rows][valid[rows]]))
        ST["k"] += 1
        ST["hot"] += hot.sum().item() * SUB
    raw = is_hot.clone()
    raw[:, kr:] = False
    cmp = valid & ~raw
    need = valid[:, :kr]
    ST["cold"] += (need & ~is_hot[:, :kr]).sum().item()
    ST["need"] += need.sum().item()
    ST["q"] += tq

    def ids(sel, n):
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
TMAX, NS = max(args.T), 4096
with open("runs/long/book.txt", encoding="utf-8-sig") as fh:
    book = enc(fh.read())
print("book tokens", len(book), "filler tokens", len(filler), flush=True)
tgt = src[BP][: len(src[BP]) // 4 * 4]
repo = [t for f in FILES if f != BP for t in src[f]]
pad = TMAX - len(tgt) - len(repo)
off = 100000 if 100000 + pad <= len(filler) else len(filler) - pad
FULL = {"code": filler[off: off + pad] + repo + tgt}
if len(book) >= TMAX + 1000:
    FULL["book"] = book[1000:1000 + TMAX]
else:
    print("book too short for", TMAX, flush=True)
END = [tok.convert_tokens_to_ids(x) for x in ("<|im_end|>", "<|endoftext|>")]


def run(v, ids, cap=None):
    """-> log-probabilities of the last NS tokens, stats."""
    TIER[0] = cap
    ST.update(cold=0, need=0, hot=0, q=0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    h = hidden(v, ids)[-NS - 1:-1].clone()
    lp = logp(h, torch.arange(NS, device=dev))
    torch.cuda.synchronize()
    st = {"s": time.perf_counter() - t0, "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
    if ST["q"]:
        st.update(cold_share=ST["cold"] / max(ST["need"], 1), hot_blocks=ST["hot"] / ST["q"])
    return lp, st


def stats(lp, x, ref=None):
    r = {"nll": F.nll_loss(lp, x).item(), "p_end": lp[:, END].exp().sum(-1).mean().item(),
         "top1": (lp.argmax(-1) == x).float().mean().item()}
    if ref is not None:
        kl = (ref.exp() * (ref - lp)).sum(-1)
        r.update(kl=kl.mean().item(), top1_agree=(ref.argmax(-1) == lp.argmax(-1)).float().mean().item())
    return r



import random  # noqa: E402

chunked(True)
# no T x T masks (the kernel layers ignore them, the sequences have no padding), and the teacher on the list path
# of the hybrid kernel with every slot raw: the block bitmap of the unmodified QSA kernel is T x T/4 bytes
M.create_causal_mask = lambda **kw: None
M.create_recurrent_attention_mask = lambda **kw: None
_prep = KLm.hybrid.prepare


def prepare(raw_idx, cmp_idx, T_, NB_, block=4):
    if cmp_idx.shape[1] == 0:
        cmp_idx = torch.full((T_, 8), -1, dtype=cmp_idx.dtype, device=cmp_idx.device)
    return _prep(raw_idx, cmp_idx, T_, NB_, block)


KLm.hybrid.prepare = prepare

with open("runs/long/book.txt", encoding="utf-8-sig") as fh:
    book = enc(fh.read())
SYL = ["zor", "vek", "pal", "mun", "tri", "sho", "kad", "len", "bru", "ost", "yim", "far", "dul", "nev", "gat", "hol",
       "wex", "ril", "cam", "pod", "ser", "tov", "jun", "bak", "lod", "fen", "mir", "sut", "vag", "nol", "kip", "des"]


def make_kv(T, rng):
    names = set()
    while len(names) < args.pairs:
        names.add(" ".join("".join(rng.sample(SYL, 2)).capitalize() for _ in range(2)))
    recs = [(n, "%06d" % rng.randrange(10 ** 6)) for n in sorted(names)]
    pre = {n: enc(f"\nThe access code for {n} is") for n, _ in recs}
    ans = {n: enc(f" {c}") for n, c in recs}
    end = enc(".\n")
    head_ = enc("\n\nList of the access codes given above:\n")
    order = recs[:]
    rng.shuffle(order)
    need_len = sum(len(pre[n]) + len(ans[n]) + len(end) for n, _ in recs)
    nf = T - len(head_) - 2 * need_len
    f0 = rng.randrange(0, len(filler) - nf)
    fill = filler[f0:f0 + nf]
    cuts = sorted(rng.sample(range(64, nf - 64), args.pairs))
    ids, where, last = [], {}, 0
    for (n, c), cut in zip(recs, cuts):
        ids += fill[last:cut]
        where[n] = len(ids)
        ids += pre[n] + ans[n] + end
        last = cut
    ids += fill[last:] + head_
    q = []
    for n, c in order:
        ids += pre[n]
        q.append({"start": len(ids), "len": len(ans[n]), "needle": where[n]})
        ids += ans[n] + end
    assert len(ids) == T, (len(ids), T)
    return ids, q


def fwd(v, ids, cap):
    TIER[0] = cap
    ST.update(cold=0, need=0, hot=0, q=0)
    torch.cuda.empty_cache()
    t0 = time.perf_counter()
    h = hidden(v, ids)
    return h, time.perf_counter() - t0


# ===== quality of the student with a two-stage block selection (groups of G blocks scored by a coarse key, exact
# scores only inside the best C / G groups) against the exact selection: loss on a book and on code, retrieval =====
# With a ckpt of distill_latent.py the student's K and V go through its learned latent (always on); with --coarse the
# groups are scored by the learned keys of train_coarse.py.
MODE = [None]                       # None = exact; (kind, G, C): kind "mean" / "oracle" / a learned variant "16x1"
_ck = torch.load(args.ckpt, map_location=dev)
LAT = _ck.get("latent")
del _ck
if LAT is not None:
    PROJ, LCUR = {}, {}
    for i in qsa:
        E, Dm, sc = LAT[i]["E"].float(), LAT[i]["D"].float(), LAT[i]["sc"].float()
        PROJ[i] = (E @ Dm) / sc[:, :, None] * sc[:, None, :]          # row-vector map per KV head: z -> z P

    def _pre(i):
        def hook(mod, a, kw):
            LCUR[i] = {"h": a[0] if a else kw["hidden_states"]}
        return hook

    def _k(i):
        def hook(mod, a, out):
            o = mods["student"][i].orig
            v = o.v_proj(LCUR[i]["h"]).view(*out.shape)
            k2 = torch.empty_like(out)
            for a_ in range(0, out.shape[1], 32768):               # in pieces: the float32 pair is 4 KB per token
                sl = slice(a_, a_ + 32768)
                z = torch.einsum("bthd,hde->bthe", torch.cat([out[:, sl], v[:, sl]], -1).float(), PROJ[i])
                k2[:, sl], v[:, sl] = z[..., :256].to(out.dtype), z[..., 256:].to(v.dtype)
                del z
            LCUR[i]["v"] = v.reshape(v.shape[0], v.shape[1], -1)
            return k2
        return hook

    def _v(i):
        def hook(mod, a, out):
            v = LCUR[i].pop("v", None)
            return None if v is None else v
        return hook

    for i in qsa:
        mods["student"][i].register_forward_pre_hook(_pre(i), with_kwargs=True)
        mods["student"][i].orig.k_norm.register_forward_hook(_k(i))
        mods["student"][i].orig.v_proj.register_forward_hook(_v(i))
    print("latent rank", LAT[qsa[0]]["E"].shape[-1], flush=True)
HEADS = {}
if args.coarse:
    cc = torch.load(args.coarse, map_location=dev)
    for i in qsa:
        for name in args.coarse_variants.split(","):
            pre_ = name + "."
            HEADS[(i, name)] = {k[len(pre_):]: v.float() for k, v in cc["heads"][i].items() if k.startswith(pre_)}
    del cc


def learned_scores(i, name, q, kb):
    G, C = (int(x) for x in name.split("x"))
    hd = HEADS[(i, name)]
    x = kb.view(-1, G, kb.shape[-1])
    w = torch.einsum("ngd,cd->ncg", x, hd["u"]).softmax(-1)
    gk = torch.einsum("ncd,cde->nce", torch.einsum("ncg,ngd->ncd", w, x), hd["A"])
    return torch.relu(torch.einsum("thd,ncd->tnch", q, gk)).sum(-1).amax(-1) / math.sqrt(kb.shape[-1])


ST2 = {}
_bs = KernelAttention.block_scores
_next = KLm.build_indices


def bs(self, hidden_states, cos, sin):
    sc = _bs(self, hidden_states, cos, sin)
    if MODE[0] is None or self.cfg.k_raw >= self.cfg.top_blocks:
        return sc
    ix = self._ix
    B, T_, _ = hidden_states.shape
    m, d = ix.compress_ratio, ix.index_head_dim
    nb = T_ // m
    q, key = torch.split(ix.index_qk_proj(hidden_states), [ix.index_n_heads * d, d], dim=-1)
    q = _rope(ix.q_layernorm(q.reshape(B, T_, ix.index_n_heads, d)), cos.unsqueeze(2), sin.unsqueeze(2))
    pooled = key[:, : nb * m].reshape(B, nb, m, d).float().mean(dim=2).to(key.dtype)
    kb = _rope(ix.k_layernorm(pooled), cos[:, : nb * m: m], sin[:, : nb * m: m]).float()
    G = MODE[0][1]
    ST2.update(q=q[0].float(), gk=kb[0].view(nb // G, G, d).mean(1), d=d, kb=kb[0], li=qsa[[id(mods["student"][j]) for j in qsa].index(id(self))])
    return sc


def two_stage(scores, t, cfg):
    if MODE[0] is None or cfg.k_raw >= cfg.top_blocks:
        return _next(scores, t, cfg)
    kind, G, C = MODE[0]
    _, tq, nb = scores.shape
    ng = nb // G
    cand, _ = candidates(t, nb, cfg)
    if kind == "oracle":
        gs = scores[0].float().masked_fill(~cand, -INF).view(tq, ng, G).amax(-1)
    elif kind not in ("mean",):
        gs = learned_scores(ST2["li"], kind, ST2["q"][t], ST2["kb"]).masked_fill(~cand.view(tq, ng, G).any(-1), -INF)
    else:
        gs = torch.relu(torch.einsum("thd,nd->tnh", ST2["q"][t], ST2["gk"])).sum(-1) / math.sqrt(ST2["d"])
        gs = gs.masked_fill(~cand.view(tq, ng, G).any(-1), -INF)
    keep = torch.zeros(tq, ng, dtype=torch.bool, device=dev).scatter_(1, gs.topk(min(C // G, ng), dim=-1).indices, True)
    keep = keep.repeat_interleave(G, dim=1)
    ST2["kept"] = ST2.get("kept", 0) + (keep & cand).sum().item()
    ST2["cand"] = ST2.get("cand", 0) + cand.sum().item()
    return _next(scores.float().masked_fill(~keep[None], -INF), t, cfg)


KernelAttention.block_scores = bs
KLm.build_indices = two_stage
T = args.T[0]
MODES = [("exact", None)]
for name in (args.coarse_variants.split(",") if args.coarse else []):
    for C_ in args.budget:
        MODES.append((f"learned {name} C{C_}", (name, int(name.split("x")[0]), C_)))
if not args.only_learned:
    MODES += ([] if args.no_mean else [("mean G16 C4096", ("mean", 16, 4096))]) + [("oracle G16 C4096", ("oracle", 16, 4096))]
res = {"T": T, "nll": {}, "kv": {}, "kv2": {}, "copy": {}}
rng = random.Random(1000 + T)
eps = [make_kv(T, rng) for _ in range(args.episodes)]


def make_kv2(T, rng):
    """A second retrieval format, in neither the training tasks nor `kv`: flight -> gate."""
    recs = {}
    while len(recs) < args.pairs:
        k = "%s%s %d" % (rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ"), rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ"), rng.randrange(1000, 9999))
        recs[k] = "%s%d" % (rng.choice("ABCDEFGH"), rng.randrange(10, 99))
    recs = sorted(recs.items())
    pre = {n: enc(f"\nFlight {n} departs from gate") for n, _ in recs}
    ans = {n: enc(f" {c}") for n, c in recs}
    end = enc(".\n")
    head_ = enc("\n\nDeparture board:\n")
    order = recs[:]
    rng.shuffle(order)
    need_len = sum(len(pre[n]) + len(ans[n]) + len(end) for n, _ in recs)
    nf = T - len(head_) - 2 * need_len
    f0 = rng.randrange(0, len(filler) - nf)
    fill = filler[f0:f0 + nf]
    cuts = sorted(rng.sample(range(64, nf - 64), args.pairs))
    ids, last = [], 0
    for (n, c), cut in zip(recs, cuts):
        ids += fill[last:cut] + pre[n] + ans[n] + end
        last = cut
    ids += fill[last:] + head_
    q = []
    for n, c in order:
        ids += pre[n]
        q.append({"start": len(ids), "len": len(ans[n])})
        ids += ans[n] + end
    assert len(ids) == T, (len(ids), T)
    return ids, q


eps2 = [make_kv2(T, rng) for _ in range(args.episodes)]
Lc = 2048
s0_ = rng.randrange(0, len(book) - Lc)
f0_ = rng.randrange(0, len(filler) - T)
fill_ = filler[f0_:f0_ + T - 2 * Lc]
copy_ids = fill_[:1024] + book[s0_:s0_ + Lc] + fill_[1024:] + book[s0_:s0_ + Lc]
assert len(copy_ids) == T
# ===== a training-free limit on the history of the GDN layers: two recurrent states per layer, each reset every 2W
# tokens, half a period apart; every token is read from the state whose history is between W and 2W tokens
# (tokens before 2W: the full history).  The damage of contexts beyond the trained length came from the state of
# the GDN layers 0..15 (gdn_diag.py); with W = 131072 no state is older than the trained 262144 tokens.
WIN = {"w": 0, "layers": set()}
gdn_ids = [i for i, l in enumerate(layers) if hasattr(l, "linear_attn")]
for i in gdn_ids:
    layers[i].linear_attn._gi = i


def gdn_forward2(m):
    def fwd(hidden_states, cache_params=None, attention_mask=None, **kw):
        assert cache_params is None
        B, T_, _ = hidden_states.shape
        ks, w = m.conv_kernel_size, m.conv1d.weight.squeeze(1)
        r = m.num_v_heads // m.num_k_heads
        W_ = WIN["w"] if m._gi in WIN["layers"] else 0

        def run(start, keep):
            tail, state, outs = None, None, {}
            for a in range(start, T_, 65536):
                if W_ and a > start and (a - start) % (2 * W_) == 0:
                    tail, state = None, None
                h = hidden_states[:, a:a + 65536]
                n = h.shape[1]
                mixed = m.in_proj_qkv(h).transpose(1, 2)
                z = m.in_proj_z(h).reshape(B, n, -1, m.head_v_dim)
                b_, a_ = m.in_proj_b(h), m.in_proj_a(h)
                full = mixed if tail is None else torch.cat([tail, mixed], -1)
                tail = full[:, :, -(ks - 1):].clone()
                conv = CONV(full, w, m.conv1d.bias, activation=m.activation)[:, :, -n:].transpose(1, 2)
                del full, mixed
                q, k, v = torch.split(conv, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
                q, k = q.reshape(B, n, -1, m.head_k_dim), k.reshape(B, n, -1, m.head_k_dim)
                v = v.reshape(B, n, -1, m.head_v_dim)
                g = -m.A_log.float().exp() * F.softplus(a_.float() + m.dt_bias)
                if r > 1:
                    q, k = q.repeat_interleave(r, dim=2), k.repeat_interleave(r, dim=2)
                core, state = FLA(q.float(), k.float(), v.float(), g=g.float(), beta=b_.sigmoid().float(),
                                  initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
                core = m.norm(core.to(h.dtype).reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim))
                o = m.out_proj(core.reshape(B, n, -1))
                if keep(a):
                    outs[a] = o
                del q, k, v, g, core, conv, z, o
            return outs

        if not W_ or T_ <= 2 * W_:
            outs = run(0, lambda a: True)
        else:
            outs = run(0, lambda a: a // W_ < 2 or (a // W_) % 2 == 1)
            outs.update(run(W_, lambda a: a // W_ >= 2 and (a // W_) % 2 == 0))
        return torch.cat([outs[a] for a in sorted(outs)], 1)
    return fwd


for i in gdn_ids:
    layers[i].linear_attn.forward = gdn_forward2(layers[i].linear_attn)
G0 = {i for i in gdn_ids if i < 16}
for k_ in (1024, 2048):                                  # the teacher with a wider selection (all blocks raw)
    mods[f"teacher{k_}"] = {i: KernelAttention(stock[i], HybridConfig(top_blocks=k_, k_raw=k_, window=0, sink=0)) for i in qsa}
VARIANTS = [("teacher", "teacher", set(), 0), ("teacher, g0 W131072", "teacher", G0, 131072),
            ("student, g0 W131072", "student", G0, 131072), ("teacher, all GDN W131072", "teacher", set(gdn_ids), 131072),
            ("teacher, g0 W65536", "teacher", G0, 65536), ("student", "student", set(), 0),
            ("teacher top2048, g0 W131072", "teacher2048", G0, 131072), ("teacher top1024, g0 W131072", "teacher1024", G0, 131072),
            ("teacher top2048", "teacher2048", set(), 0)]
if args.run is not None:
    VARIANTS = [VARIANTS[j] for j in args.run]
MODE[0] = None
res = {"T": T, "runs": {}}
for lab, v, lay, W_ in VARIANTS:
    WIN.update(w=W_, layers=lay)
    r = res["runs"][lab] = {}
    for name, full in FULL.items():
        ids = full[-T:]
        x = torch.tensor(ids[-NS:], device=dev)
        lp, st = run(v, ids)
        r["nll_" + name] = F.nll_loss(lp, x).item()
        r["s"] = st["s"]
        del lp
    for task, ep_ in (("kv", eps), ("kv2", eps2)):
        ok, n = 0, 0
        for ids, q in ep_:
            t = torch.tensor(ids, device=dev)
            h, _ = fwd(v, ids, None)
            for qq in q:
                pos = torch.arange(qq["start"], qq["start"] + qq["len"], device=dev)
                ok += int(bool((logp(h, pos - 1).argmax(-1) == t[pos]).all()))
                n += 1
            del h
        r[task], r[task + "_n"] = ok, n
    t = torch.tensor(copy_ids, device=dev)
    p2 = torch.arange(T - Lc + 64, T, device=dev)
    h, _ = fwd(v, copy_ids, None)
    r["copy_top1"] = (logp(h, p2 - 1).argmax(-1) == t[p2]).float().mean().item()
    del h
    print("win", lab, json.dumps(r), flush=True)
    json.dump(res, open(args.out, "w"), indent=1)
print("done", flush=True)
