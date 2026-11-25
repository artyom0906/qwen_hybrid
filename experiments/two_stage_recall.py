"""How much of the exact block selection a two-stage (coarse groups -> exact inside the best groups) selection keeps.

Teacher forward on real text at T tokens; in every QSA layer, for a sample of query positions in the second half of
the context: exact indexer scores of all candidate blocks, exact top-512 / top-64; then for groups of G consecutive
blocks and a budget of C candidate blocks (C / G groups):
  mean      group key = mean of the member block keys, scored like a block           (the cheap, realisable variant)
  mean+rec  the same, the most recent 2048 blocks always candidates (inside the budget)
  oracle    group score = max exact score of its members                             (upper bound of any group scoring)
recall512 / recall64 = share of the exact top-512 / top-64 blocks found; mass = sum of the scores of the two-stage
top-512 over the exact one; cost = (NB / G + C) / NB scored keys relative to the exact selection.

  python experiments/two_stage_recall.py --out runs/long/two_stage.json --T 131072
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--data", default=os.path.expanduser("~/kd/data/tokens"))
ap.add_argument("--book", default="runs/long/book.txt")
ap.add_argument("--T", type=int, default=131072)
ap.add_argument("--queries", type=int, default=1024)
args = ap.parse_args()

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
import transformers.models.qwen4_exp.modeling_qwen4_exp as M  # noqa: E402
from flashnext.loader import NGramTable, load  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.core import candidates  # noqa: E402
from hybrid_attn.kernel_layer import KernelAttention  # noqa: E402
from hybrid_attn.qwen import _rope  # noqa: E402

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


M.torch_chunk_gated_delta_rule = fp32_delta
M.create_causal_mask = lambda **kw: None
M.create_recurrent_attention_mask = lambda **kw: None
layers = model.model.language_model.layers
qsa = [i for i, l in enumerate(layers) if hasattr(l, "self_attn")]
for i in qsa:
    layers[i].self_attn = KernelAttention(layers[i].self_attn, HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0))
    layers[i].self_attn._li = i
HYB = HybridConfig(top_blocks=512, k_raw=64, window=128, sink=4)      # candidates as the student sees them
GS, CS, REC = (8, 16, 32, 64), (2048, 4096, 8192, 16384), 2048
OUT = {}
_bs = KernelAttention.block_scores


def score(q, kb, d):
    return torch.relu(torch.einsum("thd,nd->tnh", q, kb)).sum(-1) / math.sqrt(d)


@torch.no_grad()
def analyse(self, hidden_states, cos, sin):
    ix = self._ix
    B, T, _ = hidden_states.shape
    m, d = ix.compress_ratio, ix.index_head_dim
    nb = T // m
    g = torch.Generator(device="cpu").manual_seed(self._li)
    t = (torch.randperm(T // 2, generator=g)[: args.queries].sort().values + T // 2).to(dev)
    q, key = torch.split(ix.index_qk_proj(hidden_states), [ix.index_n_heads * d, d], dim=-1)
    qs = _rope(ix.q_layernorm(q[:, t].reshape(B, len(t), ix.index_n_heads, d)), cos[:, t].unsqueeze(2), sin[:, t].unsqueeze(2))[0].float()
    pooled = key[:, : nb * m].reshape(B, nb, m, d).float().mean(dim=2).to(key.dtype)
    kb = _rope(ix.k_layernorm(pooled), cos[:, : nb * m: m], sin[:, : nb * m: m])[0].float()
    del q, key, pooled
    cand, ws = candidates(t, nb, HYB)
    s = score(qs, kb, d).masked_fill(~cand, -math.inf)
    top = s.topk(512, dim=-1)
    ex512 = torch.zeros_like(cand).scatter_(1, top.indices, True)
    ex64 = torch.zeros_like(cand).scatter_(1, top.indices[:, :64], True)
    mass0 = top.values.sum(-1)
    last = (ws // m)[:, None]                                            # first non-candidate block
    blk = torch.arange(nb, device=dev)[None]
    recent = cand & (blk >= last - REC)
    res = {}
    for G in GS:
        ng = nb // G
        gc = cand.view(len(t), ng, G).any(-1)
        variants = {"mean": score(qs, kb.view(ng, G, d).mean(1), d).masked_fill(~gc, -math.inf),
                    "oracle": s.view(len(t), ng, G).amax(-1)}
        variants["mean+rec"] = variants["mean"]
        for C in CS:
            for name, gs in variants.items():
                n_g = C // G
                keep = cand.clone()
                if name == "mean+rec":
                    n_g = max((C - REC) // G, 0)
                if n_g:
                    gsel = torch.zeros_like(gc).scatter_(1, gs.topk(min(n_g, ng), dim=-1).indices, True)
                    keep &= gsel.repeat_interleave(G, dim=1)
                else:
                    keep &= False
                if name == "mean+rec":
                    keep |= recent
                t2 = s.masked_fill(~keep, -math.inf).topk(512, dim=-1)
                ok = t2.values > -math.inf
                got512 = torch.zeros_like(cand).scatter_(1, t2.indices, ok)
                got64 = torch.zeros_like(cand).scatter_(1, t2.indices[:, :64], ok[:, :64])
                res[f"{name}:G{G}:C{C}"] = {
                    "recall512": ((got512 & ex512).sum(-1) / ex512.sum(-1)).mean().item(),
                    "recall64": ((got64 & ex64).sum(-1) / ex64.sum(-1)).mean().item(),
                    "raw_in_512": ((got512 & ex64).sum(-1) / ex64.sum(-1)).mean().item(),
                    "mass": (torch.where(ok, t2.values, 0).sum(-1) / mass0).mean().item(),
                    "cost": (ng + C) / nb}
    OUT[self._li] = res


def bs(self, hidden_states, cos, sin):
    if hasattr(self, "_li"):
        analyse(self, hidden_states, cos, sin)
        torch.cuda.empty_cache()
    return _bs(self, hidden_states, cos, sin)


KernelAttention.block_scores = bs
T = args.T
texts = {}
files = sorted(glob.glob(os.path.join(args.data, "shard_*.npy")))
shard = np.load(files[-1], mmap_mode="r")
texts["web"] = torch.from_numpy(np.asarray(shard[: T // shard.shape[1]]).reshape(-1).astype(np.int64))
with open(args.book, encoding="utf-8-sig") as fh:
    book = tok(fh.read(), add_special_tokens=False).input_ids
if len(book) >= T + 1000:
    texts["book"] = torch.tensor(book[1000:1000 + T])
res = {"T": T, "REC": REC, "runs": {}}
for name, ids in texts.items():
    OUT.clear()
    with torch.no_grad():
        model.model(input_ids=ids[None].to(dev), use_cache=False)
    keys = list(next(iter(OUT.values())))
    avg = {k: {f: sum(OUT[i][k][f] for i in OUT) / len(OUT) for f in OUT[qsa[0]][k]} for k in keys}
    worst = {k: {f: min(OUT[i][k][f] for i in OUT) for f in ("recall512", "recall64", "raw_in_512")} for k in keys}
    res["runs"][name] = {"avg": avg, "worst_layer": worst, "layers": {i: OUT[i] for i in OUT}}
    for k in keys:
        a, w = avg[k], worst[k]
        print(f"{name} {k:22s} cost {a['cost']:.3f} recall512 {a['recall512']:.3f} (min {w['recall512']:.3f}) "
              f"recall64 {a['recall64']:.3f} (min {w['recall64']:.3f}) raw_in_512 {a['raw_in_512']:.3f} mass {a['mass']:.3f}", flush=True)
    json.dump(res, open(args.out, "w"), indent=1)
print("done", flush=True)
