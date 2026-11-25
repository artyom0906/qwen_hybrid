"""Long-context checks of the distilled hybrid layer on Qwen3.8-Flash-Next (one B200, teacher-forced, one forward
per sequence).  Three variants of the 12 QSA layers: teacher (plain QSA on the NVIDIA kernel), student_init (hybrid
layer, untrained), student (hybrid layer, weights of distill_local.py).

  kv     64 lines "The access code for <made-up name> is <6 digits>." scattered over a filler text, then the same 64
         lines again in random order at the end: NLL and exact match of the digits, by the distance to the needle
  copy   a 2048-token passage, filler, the same passage again: NLL on the second occurrence (and on the first)
  doc    a continuous book: NLL of the next token by position in the context, KL to the teacher

  python experiments/long_eval.py --ckpt runs/distill/d0p1B/ckpt.pt --out runs/long/eval.json --T 32768 65536
"""
import argparse
import copy
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--book", default="runs/long/book.txt")
ap.add_argument("--filler", default="runs/speed/text.bin")
ap.add_argument("--T", type=int, nargs="+", default=[32768])
ap.add_argument("--episodes", type=int, default=4)
ap.add_argument("--pairs", type=int, default=64)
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
with open(args.book, encoding="utf-8-sig") as fh:
    book = enc(fh.read())
print("filler tokens", len(filler), "book tokens", len(book), flush=True)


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
    head = enc("\n\nList of the access codes given above:\n")
    order = recs[:]
    rng.shuffle(order)
    tail_len = len(head) + sum(len(pre[n]) + len(ans[n]) + len(end) for n, _ in recs)
    need_len = sum(len(pre[n]) + len(ans[n]) + len(end) for n, _ in recs)
    nf = T - tail_len - need_len
    f0 = rng.randrange(0, len(filler) - nf)
    fill = filler[f0:f0 + nf]
    cuts = sorted(rng.sample(range(64, nf - 64), args.pairs))
    ids, where, last = [], {}, 0
    for (n, c), cut in zip(recs, cuts):
        ids += fill[last:cut]
        where[n] = len(ids)
        ids += pre[n] + ans[n] + end
        last = cut
    ids += fill[last:] + head
    q = []
    for n, c in order:
        ids += pre[n]
        q.append({"start": len(ids), "len": len(ans[n]), "needle": where[n]})
        ids += ans[n] + end
    assert len(ids) == T, (len(ids), T)
    return ids, q


def run_kv(T, rng):
    out = {v: [] for v in VARIANTS}
    for e in range(args.episodes):
        ids, q = make_kv(T, rng)
        t = torch.tensor(ids, device=dev)
        for v in VARIANTS:
            h = hidden(v, ids)
            for r in q:
                pos = torch.arange(r["start"], r["start"] + r["len"], device=dev)
                lp = logp(h, pos - 1)
                tgt = t[pos]
                out[v].append({"dist": r["start"] - r["needle"], "nll": F.nll_loss(lp, tgt).item(),
                               "exact": bool((lp.argmax(-1) == tgt).all())})
            del h
    res = {}
    for v in VARIANTS:
        rs = sorted(out[v], key=lambda r: r["dist"])
        n = len(rs)
        res[v] = {"n": n, "exact": sum(r["exact"] for r in rs) / n, "nll": sum(r["nll"] for r in rs) / n,
                  "by_distance": [{"dist_max": c[-1]["dist"], "exact": sum(r["exact"] for r in c) / len(c),
                                   "nll": sum(r["nll"] for r in c) / len(c)}
                                  for c in (rs[i * n // 4:(i + 1) * n // 4] for i in range(4))]}
    return res


def run_copy(T, rng, L=2048):
    acc = {v: {"first": 0.0, "second": 0.0, "top1_second": 0.0} for v in VARIANTS}
    for e in range(args.episodes):
        s0 = rng.randrange(0, len(book) - L)
        seg = book[s0:s0 + L]
        f0 = rng.randrange(0, len(filler) - T)
        fill = filler[f0:f0 + T - 2 * L]
        ids = fill[:1024] + seg + fill[1024:] + seg
        assert len(ids) == T
        t = torch.tensor(ids, device=dev)
        p1, p2 = torch.arange(1024 + 64, 1024 + L, device=dev), torch.arange(T - L + 64, T, device=dev)
        for v in VARIANTS:
            h = hidden(v, ids)
            l1, l2 = logp(h, p1 - 1), logp(h, p2 - 1)
            acc[v]["first"] += F.nll_loss(l1, t[p1]).item() / args.episodes
            acc[v]["second"] += F.nll_loss(l2, t[p2]).item() / args.episodes
            acc[v]["top1_second"] += (l2.argmax(-1) == t[p2]).float().mean().item() / args.episodes
            del h
    return acc


def run_doc(T, rng, per=4096):
    nb = 4
    acc = {v: {"nll": [0.0] * nb, "kl_to_teacher": [0.0] * nb, "top1_agree": [0.0] * nb} for v in VARIANTS}
    for e in range(args.episodes):
        s0 = rng.randrange(0, len(book) - T)
        ids = book[s0:s0 + T]
        t = torch.tensor(ids, device=dev)
        g = torch.Generator().manual_seed(e)
        pos = [(torch.randperm(T // nb - 1, generator=g)[:per].sort().values + b * (T // nb)).to(dev) for b in range(nb)]
        ref = None
        for v in VARIANTS:
            h = hidden(v, ids)
            lps = [logp(h, p) for p in pos]
            del h
            if v == "teacher":
                ref = lps
            for b in range(nb):
                acc[v]["nll"][b] += F.nll_loss(lps[b], t[pos[b] + 1]).item() / args.episodes
                acc[v]["kl_to_teacher"][b] += (ref[b].exp() * (ref[b] - lps[b])).sum(-1).mean().item() / args.episodes
                acc[v]["top1_agree"][b] += (ref[b].argmax(-1) == lps[b].argmax(-1)).float().mean().item() / args.episodes
        del ref, lps
    return acc


res = {"args": vars(args), "runs": {}}
for T in args.T:
    r = res["runs"][T] = {}
    for name, fn in (("kv", run_kv), ("copy", run_copy), ("doc", run_doc)):
        try:
            r[name] = fn(T, random.Random(1000 + T))
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            r[name] = {"error": repr(e)[:300]}
        torch.cuda.empty_cache()
        print(T, name, json.dumps(r[name]), flush=True)
        json.dump(res, open(args.out, "w"), indent=1)
