"""End-to-end fine-tuning of Qwen3.8-Flash-Next (plain QSA on the B200 kernels) on the last L tokens of a long
context: the prefix of P tokens is computed once without gradient (hybrid_attn/tail.py), then N different tails are
run on it with a backward through all 48 layers of the tail computation.  One process per GPU, gradients averaged.

Trainable: GDN layers, the QSA q/k/v/o projections and their norms (+ hyper-connections with --train-hyper).  The
model keeps its bf16 weights on the GPU; the float32 master copies and the Adam moments live in host memory
(~2.5e9 elements: 40 GB on the GPU would not fit next to the tail's graph), the bf16 weights are re-rounded from the
masters after every step.  Checkpoint = the masters by parameter name.

Data: web tokens (shard_*.npy, rows of 2048) with several hundred synthetic records in the prefix, formats of
train_coarse.make_retrieval only (`cfg_<letters> = 0x<8 hex>`, `[<8 hex>] -> <word> <word>`, repeated passages);
tails: (a) the continuation of the prefix text, (b) unrelated web text, (c) unrelated web text with a few records
of its own and queries about records of the prefix and its own, and repeated passages of the prefix.

  python -m torch.distributed.run --nproc_per_node 4 experiments/tail_ft.py --out runs/ft/run0 --steps 512
"""
import argparse
import glob
import json
import math
import os
import random
import string
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--data", default=os.path.expanduser("~/kd/data/tokens"))
ap.add_argument("--P", type=int, default=491520)
ap.add_argument("--L", type=int, default=32768)
ap.add_argument("--tails", type=int, default=16, help="tails per prefix")
ap.add_argument("--steps", type=int, default=256, help="optimiser steps (per rank: steps * accum tails)")
ap.add_argument("--accum", type=int, default=1, help="tails per optimiser step")
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--clip", type=float, default=1.0)
ap.add_argument("--answer-weight", type=float, default=8.0)
ap.add_argument("--records", type=int, default=384, help="records in the prefix")
ap.add_argument("--mix", type=float, nargs=3, default=[0.15, 0.15, 0.7], help="probabilities of the tail kinds a b c")
ap.add_argument("--train-hyper", action="store_true")
ap.add_argument("--no-ckpt-layers", action="store_true", help="no gradient checkpointing per decoder layer")
ap.add_argument("--eval-every", type=int, default=64)
ap.add_argument("--eval-tails", type=int, default=4)
ap.add_argument("--save-every", type=int, default=64)
ap.add_argument("--resume", default="")
ap.add_argument("--start-step", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if world > 1 and "," in vis:
    os.environ["CUDA_VISIBLE_DEVICES"] = vis.split(",")[int(os.environ.get("LOCAL_RANK", rank))]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
from flashnext.loader import NGramTable, load  # noqa: E402
from hybrid_attn.tail import TailModel, trainable_groups  # noqa: E402

if world > 1:
    dist.init_process_group("nccl", device_id=torch.device("cuda:0"))
os.makedirs(args.out, exist_ok=True)


def say(*a):
    if rank == 0:
        print(*a, flush=True)


model, tok, info = load(gpus=(0,), verbose=rank == 0)
dev = model.get_input_embeddings().weight.device
for m in model.modules():
    if isinstance(m, NGramTable):
        a, b = int(m.offsets.min()), int(m.offsets.max()) + m.rows_per_shard * m.dim
        m.mm, m.offsets = np.array(m.mm[a:b]), m.offsets - a
for p in model.parameters():
    p.requires_grad_(False)
tm = TailModel(model)
groups = trainable_groups(model, hyper=args.train_hyper)
named = {n: p for g in groups.values() for n, p in g.items()}
names = sorted(named)
params = [named[n] for n in names]
for p in params:
    p.requires_grad_(True)
masters = [torch.nn.Parameter(p.detach().float().cpu()) for p in params]
opt = torch.optim.AdamW(masters, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
say("trainable", {k: sum(p.numel() for p in g.values()) for k, g in groups.items()}, "tensors", len(params), "world", world)
P, L, V = args.P, args.L, model.lm_head.weight.shape[0]
CKPT = not args.no_ckpt_layers


def write_back():
    for p, mp in zip(params, masters):
        p.data.copy_(mp.data)


if args.resume:
    sd = torch.load(args.resume, map_location="cpu")["params"]
    assert set(sd) == set(names), "checkpoint and trainable set differ"
    for n, mp in zip(names, masters):
        mp.data.copy_(sd[n])
    del sd
    write_back()
    say("resumed from", args.resume, "at step", args.start_step)

# ---- data ----
files = sorted(glob.glob(os.path.join(args.data, "shard_*.npy")))
shards = [np.load(f, mmap_mode="r") for f in files]
ROWS, RW = shards[0].shape
train_shards, eval_shards = shards[:-1], shards[-1:]
CONS, VOW = "bcdfghjklmnprstvwz", "aeiou"


def web(sh, rng, n):
    """n consecutive web tokens from a random place of the shard list."""
    nr = (n + RW - 1) // RW
    s, r0 = rng.randrange(len(sh)), rng.randrange(0, ROWS - nr)
    x = np.asarray(sh[s][r0: r0 + nr]).reshape(-1)[:n]
    assert int(x.max()) < V
    return x.astype(np.int64).tolist()


def _word(rng, n):
    return "".join(rng.choice(CONS) + rng.choice(VOW) for _ in range(n))


def records(rng, n):
    """n records of the two training formats -> list of (key tokens, value tokens)."""
    recs = []
    for _ in range(n):
        if rng.random() < 0.5:
            key, val = "\ncfg_" + "".join(rng.choice(string.ascii_lowercase) for _ in range(6)) + " =", " 0x%08x" % rng.getrandbits(32)
        else:
            key, val = "\n[%08x] ->" % rng.getrandbits(32), " " + _word(rng, rng.randint(2, 4)) + " " + _word(rng, rng.randint(2, 4))
        recs.append((key, val))
    enc = tok([k for k, _ in recs] + [v for _, v in recs], add_special_tokens=False).input_ids
    return list(zip(enc[:n], enc[n:]))


def splice(body, inserts):
    """inserts: (cut position in body, tokens, offsets of the answer positions inside tokens, tag) -> ids and the
    answer groups [(tag, [absolute positions whose NEXT token is the answer])]."""
    ids, last, ans = [], 0, []
    for cut, toks, offs, tag in sorted(inserts, key=lambda z: z[0]):
        ids += body[last:cut]
        if offs:
            ans.append((tag, [len(ids) + o for o in offs]))
        ids += toks
        last = cut
    return ids + body[last:], ans


def make_prefix(sh, rng):
    """-> prefix ids (P), its records, the web tokens that follow the prefix text (L)."""
    recs = records(rng, args.records)
    body_len = P - sum(len(k) + len(v) for k, v in recs)
    stream = web(sh, rng, body_len + L)
    cuts = sorted(rng.sample(range(64, body_len - 64), len(recs)))
    ids, _ = splice(stream[:body_len], [(c, k + v, [], "") for c, (k, v) in zip(cuts, recs)])
    assert len(ids) == P
    return ids, recs, stream[body_len:]


def query(rec):
    k, v = rec
    return k + v, [len(k) - 1 + x for x in range(len(v))]      # the position before each value token


def make_tail(sh, rng, kind, prefix, recs, cont):
    """-> tail ids (L), answer groups."""
    if kind == "a":
        return cont, []
    if kind == "b":
        return web(sh, rng, L), []
    own = records(rng, rng.randint(4, 16))
    asked = rng.sample(recs, rng.randint(16, min(96, len(recs))))
    qs = [("prefix", r) for r in asked] + [("own", r) for r in own]
    rng.shuffle(qs)
    passages = []
    for _ in range(rng.randint(0, 2)):
        n = rng.randint(128, 1024)
        a = rng.randrange(0, P - n)
        passages.append((prefix[a: a + n], sorted(rng.sample(range(16, n - 1), min(128, n - 17)))))
    fixed = sum(len(k) + len(v) for k, v in own) + sum(len(r[0]) + len(r[1]) for _, r in qs) + sum(len(p) for p, _ in passages)
    body_len = L - fixed
    body = web(sh, rng, body_len)
    ins = [(c, k + v, [], "") for c, (k, v) in zip(rng.sample(range(16, body_len // 4), len(own)), own)]
    block = rng.random() < 0.5                                   # the queries as one list at the end, or scattered
    for j, (tag, r) in enumerate(qs):
        toks, offs = query(r)
        ins.append((body_len if block else rng.randrange(body_len // 4, body_len), toks, offs, tag))
    for p, offs in passages:
        ins.append((body_len, p, offs, "passage"))
    ids, ans = splice(body, ins)
    assert len(ids) == L, (len(ids), L)
    return ids, ans


def tensors(ids, ans):
    x = torch.tensor(ids, device=dev)[None]
    t = torch.cat([x[0, 1:], x[0, :1]])
    w = torch.ones(L, device=dev)
    for _, pos in ans:
        w[pos] = args.answer_weight
    w[-1] = 0
    return x, t, w


def pick_kind(rng, first):
    k = rng.choices("abc", weights=args.mix)[0]
    return "b" if k == "a" and not first else k


@torch.no_grad()
def evaluate():
    """Held-out prefix (the last shard) with training-format records: mean tail loss and exact match."""
    rng = random.Random(10 ** 9 + args.seed)
    prefix, recs, cont = make_prefix(eval_shards, rng)
    pre = tm.prefill(torch.tensor(prefix, device=dev)[None])
    acc = {"prefix": [0, 0], "own": [0, 0], "passage": [0, 0]}
    loss, plain = 0.0, 0.0
    for _ in range(args.eval_tails):
        ids, ans = make_tail(eval_shards, rng, "c", prefix, recs, cont)
        x, t, w = tensors(ids, ans)
        h = tm.forward(x, pre)
        l, pred = tm.ce(h, t, w, backward=False)
        loss += l / args.eval_tails
        w1 = (w > 0).float()
        plain += tm.ce(h, t, w1, backward=False)[0] / args.eval_tails
        ok = pred == t
        for tag, pos in ans:
            if tag == "passage":
                acc[tag][0] += int(ok[pos].sum())
                acc[tag][1] += len(pos)
            else:
                acc[tag][0] += int(ok[pos].all())
                acc[tag][1] += 1
        del h
    del pre
    torch.cuda.empty_cache()
    return {"loss_weighted": loss, "loss": plain, **{"exact_" + k: v[0] / max(v[1], 1) for k, v in acc.items()},
            "n_prefix_queries": acc["prefix"][1]}


def save(name, step):
    path = os.path.join(args.out, name)
    torch.save({"args": vars(args), "step": step, "params": {n: mp.data for n, mp in zip(names, masters)}}, path + ".tmp")
    os.replace(path + ".tmp", path)


log = open(os.path.join(args.out, "log.jsonl"), "a") if rank == 0 else None


def emit(d):
    if rank == 0:
        log.write(json.dumps(d) + "\n")
        log.flush()
        print(json.dumps(d), flush=True)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


if rank == 0:
    emit({"step": args.start_step, "eval": evaluate()})
probe = {n: named[n].detach().clone() for n in names[:: max(1, len(names) // 6)]}
step, pi, t_start = args.start_step, 0, time.perf_counter()
while step < args.steps:
    rng = random.Random((args.seed * 1000003 + rank) * 1000003 + args.start_step * 7919 + pi)
    prefix, recs, cont = make_prefix(train_shards, rng)
    t0 = sync()
    pre = tm.prefill(torch.tensor(prefix, device=dev)[None])
    t_pre = sync() - t0
    pi += 1
    for ti in range(args.tails):
        if step >= args.steps:
            break
        kind = pick_kind(rng, ti == 0)
        ids, ans = make_tail(train_shards, rng, kind, prefix, recs, cont)
        x, t, w = tensors(ids, ans)
        t0 = sync()
        h = tm.forward(x, pre, ckpt=CKPT)
        loss, pred = tm.ce(h, t, w)
        del h
        t_tail = sync() - t0
        stat = torch.tensor([loss, float(kind == "c"), sum(int((pred == t)[pos].all()) for tag, pos in ans if tag == "prefix"),
                             sum(1 for tag, _ in ans if tag == "prefix")], device=dev, dtype=torch.float64)
        if (ti + 1) % args.accum and ti + 1 < args.tails:
            continue
        # ---- optimiser step: average over tails and ranks, clip, Adam on the masters, re-round the bf16 weights
        t0 = sync()
        n_acc = (ti % args.accum) + 1
        sq = torch.zeros((), device=dev, dtype=torch.float64)
        for p in params:
            g = p.grad.float() / n_acc
            if world > 1:
                dist.all_reduce(g)
                g /= world
            sq += g.double().pow(2).sum()
            p.grad.copy_(g)
        if world > 1:
            dist.all_reduce(stat)
        gn = float(sq.sqrt())
        if not math.isfinite(gn) or not math.isfinite(float(stat[0])):
            raise SystemExit(f"non-finite loss or gradient at step {step + 1}")
        coef = min(1.0, args.clip / (gn + 1e-12))
        f = min(1.0, (step - args.start_step + 1) / args.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for gr in opt.param_groups:
            gr["lr"] = args.lr * f
        for p, mp in zip(params, masters):
            mp.grad = (p.grad.float() * coef).cpu()
            p.grad = None
        opt.step()
        opt.zero_grad(set_to_none=True)
        write_back()
        t_opt = sync() - t0
        step += 1
        emit({"step": step, "loss": float(stat[0]) / world, "kind_c": float(stat[1]) / world,
              "exact_prefix": float(stat[2]) / max(float(stat[3]), 1.0), "grad_norm": gn, "lr_f": f,
              "prefill_s": t_pre, "tail_s": t_tail, "opt_s": t_opt, "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
              "elapsed_s": time.perf_counter() - t_start})
        if rank == 0 and (step % args.save_every == 0 or step == args.steps):
            save("ckpt.pt", step)
        if step % args.eval_every == 0 or step == args.steps:
            if rank == 0:
                del pre                                          # the eval prefix needs the room
                torch.cuda.empty_cache()
                emit({"step": step, "eval": evaluate(),
                      "weights_moved": {n.split("layers.")[1]: float((named[n].float() - probe[n].float()).abs().max()) for n in probe}})
            if world > 1:
                dist.barrier()
            break                                                # every rank starts a new prefix after an eval
    pre = None
    torch.cuda.empty_cache()
if rank == 0:   # the checkpoint can be read back and holds what is in memory
    sd = torch.load(os.path.join(args.out, "ckpt.pt"), map_location="cpu")
    same = all(bool((sd["params"][n] == mp.data).all()) for n, mp in zip(names, masters))
    emit({"checkpoint_reload_equal": same, "step": sd["step"], "tensors": len(sd["params"]),
          "gb": sum(v.numel() * 4 for v in sd["params"].values()) / 2 ** 30})
say("done")
