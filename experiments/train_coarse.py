"""Learned coarse keys for a two-stage block selection (groups of G consecutive blocks).

Per QSA layer and per variant (G, C): C keys per group, each an attention-pooled combination of the member block
keys followed by a linear map,  w_cj = softmax_j(kb_j . u_c),  gk_c = (sum_j w_cj kb_j) A_c   (u = 0, A = I gives the
mean key);  group score for a query = max_c sum_h relu(q_h . gk_c) / sqrt(d), the block score's own form.
Target = the exact indexer: g*(t, group) = max exact score of the group's candidate blocks.
Loss = weighted squared error to g* (groups holding a top-512 block x8, a top-64 block x32) + listwise cross-entropy
of the groups holding top-512 blocks.  The model is only run forward (teacher, plain QSA); one process per GPU.

Eval (rank 0, held-out sequence): recall of the exact top-512 / top-64 blocks inside the best M groups, M = 256 and
128 groups' worth of candidates, for the learned keys, the mean key (init) and the oracle.

  torchrun --nproc_per_node 4 experiments/train_coarse.py --out runs/coarse/c0 --steps 200
"""
import argparse
import glob
import json
import math
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--data", default=os.path.expanduser("~/kd/data/tokens"))
ap.add_argument("--T", type=int, default=131072)
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--queries", type=int, default=1024)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--eval-every", type=int, default=20)
ap.add_argument("--variants", default="16x1,16x2,16x4,32x4")
ap.add_argument("--retrieval", type=float, default=0.0, help="share of training sequences with synthetic retrieval tasks")
ap.add_argument("--init", default="", help="ckpt of a previous run to continue from")
ap.add_argument("--ft", default="", help="ckpt of tail_ft.py: fine-tuned dense weights, loaded into the model first")
ap.add_argument("--w8", type=float, default=0.0, help="extra weight of the groups holding a top-8 block (and a CE term on them)")
args = ap.parse_args()

rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if world > 1 and "," in vis:
    os.environ["CUDA_VISIBLE_DEVICES"] = vis.split(",")[int(os.environ.get("LOCAL_RANK", rank))]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from hybrid_attn.ckpt import load as load_ckpt  # noqa: E402
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
import transformers.models.qwen4_exp.modeling_qwen4_exp as M  # noqa: E402
from flashnext.loader import NGramTable, load  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.core import candidates  # noqa: E402
from hybrid_attn.kernel_layer import KernelAttention  # noqa: E402
from hybrid_attn.qwen import _rope  # noqa: E402

if world > 1:
    dist.init_process_group("nccl", device_id=torch.device("cuda:0"))
os.makedirs(args.out, exist_ok=True)


def say(*a):
    if rank == 0:
        print(*a, flush=True)


model, tok, info = load(gpus=(0,), verbose=rank == 0)
dev = model.get_input_embeddings().weight.device
if args.ft:
    _ft = load_ckpt(args.ft, map_location="cpu")
    _named = dict(model.named_parameters())
    with torch.no_grad():
        for n_, v_ in _ft["params"].items():
            _named[n_].copy_(v_.to(_named[n_]))
    if rank == 0:
        print("ft", args.ft, "step", _ft["step"], "tensors", len(_ft["params"]), flush=True)
    del _ft, _named
for m in model.modules():
    if isinstance(m, NGramTable):
        a, b = int(m.offsets.min()), int(m.offsets.max()) + m.rows_per_shard * m.dim
        m.mm, m.offsets = np.array(m.mm[a:b]), m.offsets - a
M.create_causal_mask = lambda **kw: None
M.create_recurrent_attention_mask = lambda **kw: None
for p in model.parameters():
    p.requires_grad_(False)
layers = model.model.language_model.layers
qsa = [i for i, l in enumerate(layers) if hasattr(l, "self_attn")]
for i in qsa:
    layers[i].self_attn = KernelAttention(layers[i].self_attn, HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0))
    layers[i].self_attn._li = i
HYB = HybridConfig(top_blocks=512, k_raw=64, window=128, sink=4)
VARS = [tuple(int(x) for x in v.split("x")) for v in args.variants.split(",")]
D = 128
INF = float("inf")


class Coarse(torch.nn.Module):
    def __init__(self, G, C):
        super().__init__()
        self.G, self.C = G, C
        g = torch.Generator().manual_seed(1000 * G + C)
        self.u = torch.nn.Parameter(torch.randn(C, D, generator=g) * (0.05 if C > 1 else 0.0))
        self.A = torch.nn.Parameter(torch.eye(D).repeat(C, 1, 1))

    def keys(self, kb):                                   # kb (NB, d) -> (NB / G, C, d)
        x = kb.view(-1, self.G, D)
        w = torch.einsum("ngd,cd->ncg", x, self.u).softmax(-1)
        return torch.einsum("ncd,cde->nce", torch.einsum("ncg,ngd->ncd", w, x), self.A)

    def score(self, q, gk):                               # q (t, H, d), gk (ng, C, d) -> (t, ng)
        return torch.relu(torch.einsum("thd,ncd->tnch", q, gk)).sum(-1).amax(-1) / math.sqrt(D)


torch.manual_seed(0)
heads = {i: torch.nn.ModuleDict({f"{G}x{C}": Coarse(G, C) for G, C in VARS}).to(dev) for i in qsa}
params = [p for i in qsa for p in heads[i].parameters()]
opt = torch.optim.Adam(params, lr=args.lr)
files = sorted(glob.glob(os.path.join(args.data, "shard_*.npy")))
shards = [np.load(f, mmap_mode="r") for f in files]
per = args.T // shards[0].shape[1]
n_seq = shards[0].shape[0] // per


def seq(g, lst):
    x = np.asarray(lst[g // n_seq % len(lst)][(g % n_seq) * per: (g % n_seq + 1) * per]).reshape(-1)
    return torch.from_numpy(x.astype(np.int64))[None].to(dev)


STATE = {"train": True, "g": None, "loss": {}, "eval": {}, "extra": None}
import random  # noqa: E402
import string  # noqa: E402

CONS, VOW = "bcdfghjklmnprstvwz", "aeiou"


def _word(rng, n):
    return "".join(rng.choice(CONS) + rng.choice(VOW) for _ in range(n))


def make_retrieval(base, rng):
    """base: list of T web tokens -> (ids of the same length, positions whose next token has to be retrieved).
    Synthetic tasks, deliberately unlike the evaluation's (no "access code", no decimal codes, no capitalised
    names, other filler text):  `cfg_<letters> = 0x<8 hex>`  and  `[<8 hex>] -> <word> <word>`  lines scattered over
    the text and repeated in random order at the end, plus up to two passages of the text itself repeated."""
    T = len(base)
    recs = []
    for _ in range(rng.randint(16, 96)):
        if rng.random() < 0.5:
            key, val = "\ncfg_" + "".join(rng.choice(string.ascii_lowercase) for _ in range(6)) + " =", " 0x%08x" % rng.getrandbits(32)
        else:
            key, val = "\n[%08x] ->" % rng.getrandbits(32), " " + _word(rng, rng.randint(2, 4)) + " " + _word(rng, rng.randint(2, 4))
        recs.append((key, val))
    enc = tok([k for k, _ in recs] + [v for _, v in recs], add_special_tokens=False).input_ids
    kt, vt = enc[: len(recs)], enc[len(recs):]
    passages = []
    for _ in range(rng.randint(0, 2)):
        L = rng.randint(128, 1024)
        a = rng.randrange(T // 8, T // 2)
        passages.append((a, L))
    order = list(range(len(recs)))
    rng.shuffle(order)
    tail = []
    extra = []
    for j in order:
        tail += kt[j]
        extra += [len(tail) - 1 + x for x in range(len(vt[j]))]            # position before each value token
        tail += vt[j]
    for a, L in passages:
        st = len(tail)
        tail += base[a: a + L]
        extra += rng.sample(range(st + 16, st + L - 1), min(128, L - 17))
    body_len = T - len(tail) - sum(len(kt[j]) + len(vt[j]) for j in range(len(recs)))
    body = base[:body_len]
    cuts = sorted(rng.sample(range(T // 16, body_len - 64), len(recs)))
    ids, last = [], 0
    for j, c in enumerate(cuts):
        ids += body[last:c] + kt[j] + vt[j]
        last = c
    ids += body[last:]
    off = len(ids)
    ids += tail
    assert len(ids) == T, (len(ids), T)
    return ids, [off + x for x in extra]


_bs = KernelAttention.block_scores


def exact_and_groups(self, hidden_states, cos, sin):
    ix = self._ix
    B, T, _ = hidden_states.shape
    m = ix.compress_ratio
    nb = T // m
    t = torch.randperm(T - T // 8, generator=STATE["g"])[: args.queries] + T // 8
    if STATE["extra"] is not None and STATE["train"]:        # the retrieval positions, at most half of the queries
        ex = STATE["extra"]
        ex = ex[torch.randperm(len(ex), generator=STATE["g"])[: args.queries // 2]]
        t = torch.cat([t[: args.queries - len(ex)], ex]).unique()
    t = t.sort().values.to(dev)
    q, key = torch.split(ix.index_qk_proj(hidden_states), [ix.index_n_heads * D, D], dim=-1)
    qs = _rope(ix.q_layernorm(q[:, t].reshape(B, len(t), ix.index_n_heads, D)), cos[:, t].unsqueeze(2), sin[:, t].unsqueeze(2))[0].float()
    pooled = key[:, : nb * m].reshape(B, nb, m, D).float().mean(dim=2).to(key.dtype)
    kb = _rope(ix.k_layernorm(pooled), cos[:, : nb * m: m], sin[:, : nb * m: m])[0].float()
    cand, _ = candidates(t, nb, HYB)
    s = (torch.relu(torch.einsum("thd,nd->tnh", qs, kb)).sum(-1) / math.sqrt(D)).masked_fill(~cand, -INF)
    top = s.topk(512, dim=-1)
    ex512 = torch.zeros_like(cand).scatter_(1, top.indices, top.values > -INF)
    ex64 = torch.zeros_like(cand).scatter_(1, top.indices[:, :64], top.values[:, :64] > -INF)
    ex8 = torch.zeros_like(cand).scatter_(1, top.indices[:, :8], top.values[:, :8] > -INF)
    return qs, kb, cand, s, ex512, ex64, ex8


def hook(self, hidden_states, cos, sin):
    if hasattr(self, "_li"):
        i = self._li
        with torch.no_grad():
            qs, kb, cand, s, ex512, ex64, ex8 = exact_and_groups(self, hidden_states, cos, sin)
        tq, nb = s.shape
        for name, hd in heads[i].items():
            G = hd.G
            ng = nb // G
            gc = cand.view(tq, ng, G).any(-1)
            gstar = s.view(tq, ng, G).amax(-1)
            p512, p64, p8 = ex512.view(tq, ng, G).any(-1), ex64.view(tq, ng, G).any(-1), ex8.view(tq, ng, G).any(-1)
            if STATE["train"]:
                with torch.enable_grad():
                    g_hat = hd.score(qs, hd.keys(kb))
                    w = (1.0 + 7.0 * p512 + 24.0 * p64 + args.w8 * p8) * gc
                    mse = (w * (g_hat - gstar.masked_fill(~gc, 0.0)).square()).sum() / w.sum()
                    logp = g_hat.masked_fill(~gc, -INF).log_softmax(-1)
                    ce = -(logp.masked_fill(~p512, 0.0)).sum() / p512.sum().clamp(min=1)
                    if args.w8 > 0:
                        ce = ce - (logp.masked_fill(~p8, 0.0)).sum() / p8.sum().clamp(min=1)
                    loss = mse + ce
                    loss.backward()
                STATE["loss"][f"{i}:{name}"] = (mse.item(), ce.item())
            else:
                with torch.no_grad():
                    cands = {"learned": hd.score(qs, hd.keys(kb)).masked_fill(~gc, -INF), "oracle": gstar,
                             "mean": (torch.relu(torch.einsum("thd,nd->tnh", qs, kb.view(ng, G, D).mean(1))).sum(-1)
                                      / math.sqrt(D)).masked_fill(~gc, -INF)}
                    r = {}
                    for kind, gs in cands.items():
                        for C_ in (8192, 4096, 2048):
                            keep = torch.zeros_like(gc).scatter_(1, gs.topk(C_ // G, dim=-1).indices, True)
                            keep = keep.repeat_interleave(G, dim=1) & cand
                            r[f"{kind}:r512@{C_}"] = ((keep & ex512).sum(-1) / ex512.sum(-1)).mean().item()
                            r[f"{kind}:r64@{C_}"] = ((keep & ex64).sum(-1) / ex64.sum(-1)).mean().item()
                    STATE["eval"][f"{i}:{name}"] = r
        del qs, kb, cand, s, ex512, ex64, ex8
    return _bs(self, hidden_states, cos, sin)


KernelAttention.block_scores = hook
# long sequences: the plain-QSA bitmap path of the kernel is O(T * NB) memory -> the list path with every slot raw
# (as hybrid_attn/tail.py), and the per-token modules in pieces
import hybrid_attn.kernel_layer as _KL  # noqa: E402
from hybrid_attn.chunk import chunked  # noqa: E402
from hybrid_attn.tail import prepare as _list_prepare  # noqa: E402

_prep = _KL.hybrid.prepare
_KL.hybrid.prepare = lambda r, c, T, NB, block=4: (_list_prepare(r, HYB.sink + HYB.window + block - 1) if c.shape[1] == 0
                                                   else _prep(r, c, T, NB, block))
if args.T > 131072:
    chunked(layers, True)
train_shards, eval_shards = shards[:-1], shards[-1:]
log = open(os.path.join(args.out, "log.jsonl"), "a") if rank == 0 else None


def emit(d):
    if rank == 0:
        log.write(json.dumps(d) + "\n")
        log.flush()
        print(json.dumps(d)[:1500], flush=True)


def evaluate(step):
    STATE.update(train=False, g=torch.Generator().manual_seed(12345))
    STATE["eval"].clear()
    with torch.no_grad():
        model.model(input_ids=seq(0, eval_shards), use_cache=False)
    STATE["train"] = True
    out = {}
    for name in [f"{G}x{C}" for G, C in VARS]:
        ks = STATE["eval"][f"{qsa[0]}:{name}"].keys()
        out[name] = {k: round(sum(STATE["eval"][f"{i}:{name}"][k] for i in qsa) / len(qsa), 4) for k in ks}
        out[name]["min_learned_r512@4096"] = round(min(STATE["eval"][f"{i}:{name}"]["learned:r512@4096"] for i in qsa), 4)
        out[name]["min_learned_r64@4096"] = round(min(STATE["eval"][f"{i}:{name}"]["learned:r64@4096"] for i in qsa), 4)
    emit({"step": step, "eval": out})


def save():
    torch.save({"args": vars(args), "qsa": qsa, "heads": {i: heads[i].state_dict() for i in qsa}}, os.path.join(args.out, "ckpt.pt"))


if args.init:
    sd = load_ckpt(args.init, map_location=dev)["heads"]
    for i in qsa:
        keep = {k: v for k, v in sd[i].items() if k.split(".")[0] in heads[i]}       # variants of this run only
        missing, unexpected = heads[i].load_state_dict(keep, strict=False)
        assert not unexpected and not missing, (missing, unexpected)
    del sd
    say("continued from", args.init)
if rank == 0:
    evaluate(0)
t0 = time.perf_counter()
for step in range(args.steps):
    f = min(1.0, (step + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
    for gr in opt.param_groups:
        gr["lr"] = args.lr * f
    STATE["g"] = torch.Generator().manual_seed(step * world + rank + 1)
    STATE["loss"].clear()
    ids = seq(step * world + rank + (10000 if args.init else 0), train_shards)
    STATE["extra"] = None
    rng = random.Random(777 + step * world + rank)
    if rng.random() < args.retrieval:
        new, extra = make_retrieval(ids[0].tolist(), rng)
        ids = torch.tensor(new, device=dev)[None]
        STATE["extra"] = torch.tensor(extra)
    with torch.no_grad():
        model.model(input_ids=ids, use_cache=False)
    STATE["extra"] = None
    if world > 1:
        flat = torch.cat([p.grad.reshape(-1) for p in params])
        dist.all_reduce(flat)
        flat /= world
        o = 0
        for p in params:
            p.grad.copy_(flat[o:o + p.numel()].view_as(p))
            o += p.numel()
        del flat
    torch.nn.utils.clip_grad_norm_(params, 10.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    names = [f"{G}x{C}" for G, C in VARS]
    emit({"step": step + 1, "s": time.perf_counter() - t0,
          "loss": {n: [round(sum(STATE["loss"][f"{i}:{n}"][j] for i in qsa) / len(qsa), 4) for j in (0, 1)] for n in names}})
    if rank == 0 and ((step + 1) % args.eval_every == 0 or step + 1 == args.steps):
        evaluate(step + 1)
        save()
say("done")
