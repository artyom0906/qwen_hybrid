"""Stage 4, layer-local self-distillation of the hybrid layer into Qwen3.8-Flash-Next on B200s.

Teacher = the model with its 12 QSA layers as plain QSA on the NVIDIA kernel (matches the stock layer to ~1e-3).
One teacher forward per sequence records the input and the output of every QSA attention module; the student layer
(hybrid kernel; its own float32 copies of the Q/K/V/O projections + compressor + compressed-entry bias) is trained
to reproduce the teacher's output on the teacher's input, loss = mean((s - y)^2) / mean(y^2) per layer.  Nothing
else of the model is touched or back-propagated through.  One process per GPU (torchrun), gradients averaged.

Eval (rank 0, held-out sequences): per-layer relative error, and the whole model with all 12 layers swapped: NLL of
the next token for teacher / student and KL(teacher || student).

  torchrun --nproc_per_node 4 experiments/distill_local.py --out runs/distill_0p1B --tokens 1e8
"""
import argparse
import copy
import glob
import json
import math
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--data", default=os.path.expanduser("~/kd/data/tokens"))
ap.add_argument("--tokens", type=float, default=1e8)
ap.add_argument("--T", type=int, default=32768)
ap.add_argument("--k-raw", type=int, default=64)
ap.add_argument("--lr-proj", type=float, default=1e-5)
ap.add_argument("--lr-hybrid", type=float, default=1e-3)
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--eval-every", type=int, default=100)
ap.add_argument("--eval-seqs", type=int, default=2)
ap.add_argument("--resume", default="", help="checkpoint of student weights (the optimiser state starts anew)")
ap.add_argument("--start-step", type=int, default=0)
ap.add_argument("--train", default="all", choices=["all", "hybrid"])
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
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
from flashnext.loader import NGramTable, load  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.kernel_layer import KernelAttention  # noqa: E402

if world > 1:
    dist.init_process_group("nccl", device_id=torch.device("cuda:0"))
os.makedirs(args.out, exist_ok=True)


def say(*a):
    if rank == 0:
        print(*a, flush=True)


model, tok, info = load(gpus=(0,), verbose=rank == 0)
dev = model.get_input_embeddings().weight.device
for m in model.modules():   # the n-gram table is a memmap on the network disk: random reads stall, keep it in RAM
    if isinstance(m, NGramTable):
        a, b = int(m.offsets.min()), int(m.offsets.max()) + m.rows_per_shard * m.dim
        m.mm, m.offsets = np.array(m.mm[a:b]), m.offsets - a
        say("n-gram table in RAM, GB", (b - a) / 2 ** 30)
layers = model.model.language_model.layers
qsa = [i for i, l in enumerate(layers) if hasattr(l, "self_attn")]
stock = {i: layers[i].self_attn for i in qsa}
teacher = {i: KernelAttention(stock[i], HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0)) for i in qsa}
student = {}
for i in qsa:
    ix = stock[i].indexer
    del stock[i].indexer                       # the indexer is shared (frozen, bf16), not copied
    own = copy.deepcopy(stock[i]).float() if args.train == "all" else stock[i]
    stock[i].indexer = ix
    own.indexer = ix
    student[i] = KernelAttention(own, HybridConfig(top_blocks=512, k_raw=args.k_raw, window=128, sink=4))
    student[i].compressor.float()
    student[i].cmp_bias.data = student[i].cmp_bias.data.float()
for p in model.parameters():
    p.requires_grad_(False)
groups = {"hybrid": [p for i in qsa for p in student[i].hybrid_parameters()], "proj": []}
if args.train == "all":
    groups["proj"] = [p for i in qsa for n in ("q_proj", "k_proj", "v_proj", "o_proj")
                      for p in getattr(student[i].orig, n).parameters()]
params = groups["hybrid"] + groups["proj"]
for p in params:
    p.requires_grad_(True)
opt = torch.optim.AdamW([{"params": groups["hybrid"], "lr": args.lr_hybrid, "base": args.lr_hybrid},
                         {"params": groups["proj"], "lr": args.lr_proj, "base": args.lr_proj}],
                        betas=(0.9, 0.99), weight_decay=0.0)
say("trainable", {k: sum(p.numel() for p in v) for k, v in groups.items()}, "world", world)
W = model.lm_head.weight
T = args.T
steps = max(1, round(args.tokens / (T * world)))

# --- data: shards [n, 2048] int32 of one token stream ---------------------------------------------------------------
files = sorted(glob.glob(os.path.join(args.data, "shard_*.npy")))
shards = [np.load(f, mmap_mode="r") for f in files]
rows, per = shards[0].shape[0], T // shards[0].shape[1]


def seq(g, shard_list):
    """g-th sequence of T tokens of the stream made of `shard_list`."""
    n = rows // per                                   # whole sequences per shard (the last rows are dropped)
    r0 = (g % n) * per
    x = np.asarray(shard_list[g // n][r0: r0 + per]).reshape(-1)
    assert x.shape[0] == T and int(x.max()) < W.shape[0]
    return torch.from_numpy(x.astype(np.int64))[None].to(dev)


train_shards, eval_shards = shards[:-1], shards[-1:]
if rank == 0:   # the shards were tokenised for another checkpoint of the family: the vocabulary must be the same
    x = seq(0, train_shards)[0, :2048].cpu()
    y = tok(tok.decode(x), return_tensors="pt").input_ids[0]
    say("tokeniser round trip equal:", bool(y.shape == x.shape and (y == x).all()), "eos", tok.eos_token_id,
        model.config.text_config.eos_token_id)


def use(mods):
    for i in qsa:
        layers[i].self_attn = mods[i]


def backbone(ids):
    return model.model(input_ids=ids, use_cache=False).last_hidden_state


def teacher_pass(ids):
    """-> last hidden state, {layer: (args, kwargs, output)} of the attention modules."""
    use(teacher)
    io, hs = {}, []
    for i in qsa:
        hs.append(teacher[i].register_forward_hook(
            lambda m, a, kw, out, i=i: io.__setitem__(i, (a, kw, out[0])), with_kwargs=True))
    with torch.no_grad():
        h = backbone(ids)
    for x in hs:
        x.remove()
    return h, io


def rel_loss(s, y):
    y = y.float()
    return (s.float() - y).square().mean() / y.square().mean()


@torch.no_grad()
def evaluate():
    g = torch.Generator(device="cpu").manual_seed(0)
    out = {"layer_rel_mse": [0.0] * len(qsa), "nll_teacher": 0.0, "nll_student": 0.0, "kl": 0.0, "top1_agree": 0.0}
    n = args.eval_seqs
    for e in range(n):
        ids = seq(e, eval_shards)
        ht, io = teacher_pass(ids)
        for j, i in enumerate(qsa):
            a, kw, y = io[i]
            out["layer_rel_mse"][j] += rel_loss(student[i](*a, **kw)[0], y).item() / n
        del io
        use(student)
        hs_ = backbone(ids)
        pos = torch.randperm(T - 1, generator=g)[:2048].to(dev)
        lt, ls = (ht[0, pos] @ W.T).float().log_softmax(-1), (hs_[0, pos] @ W.T).float().log_softmax(-1)
        tgt = ids[0, pos + 1]
        out["nll_teacher"] += F.nll_loss(lt, tgt).item() / n
        out["nll_student"] += F.nll_loss(ls, tgt).item() / n
        out["kl"] += (lt.exp() * (lt - ls)).sum(-1).mean().item() / n
        out["top1_agree"] += (lt.argmax(-1) == ls.argmax(-1)).float().mean().item() / n
    return out


def save(name):
    torch.save({"args": vars(args), "qsa": qsa,
                "student": {i: {k: v for k, v in student[i].state_dict().items() if not k.startswith("orig.indexer.")}
                            for i in qsa}}, os.path.join(args.out, name))


log = open(os.path.join(args.out, "log.jsonl"), "a") if rank == 0 else None


def emit(d):
    if rank == 0:
        log.write(json.dumps(d) + "\n")
        log.flush()
        print(json.dumps(d), flush=True)


if args.resume:
    sd = torch.load(args.resume, map_location=dev)["student"]
    for i in qsa:
        missing, unexpected = student[i].load_state_dict(sd[i], strict=False)
        assert not unexpected and all(k.startswith("orig.indexer.") for k in missing), (missing, unexpected)
    del sd
    say("resumed from", args.resume, "at step", args.start_step)
if rank == 0:
    emit({"step": args.start_step, "eval": evaluate(), "resumed": bool(args.resume)})
t_start = time.perf_counter()
for step in range(args.start_step, steps):
    f = min(1.0, (step - args.start_step + 1) / args.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
    for gr in opt.param_groups:
        gr["lr"] = gr["base"] * f
    ids = seq(step * world + rank, train_shards)
    _, io = teacher_pass(ids)
    losses = []
    for i in qsa:
        a, kw, y = io.pop(i)
        loss = rel_loss(student[i](*a, **kw)[0], y)
        loss.backward()
        losses.append(loss.detach())
    losses = torch.stack(losses)
    if world > 1:
        flat = torch.cat([p.grad.reshape(-1) for p in params])
        dist.all_reduce(flat)
        flat /= world
        o = 0
        for p in params:
            p.grad.copy_(flat[o:o + p.numel()].view_as(p))
            o += p.numel()
        del flat
        dist.all_reduce(losses)
        losses /= world
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0 * len(qsa) ** 0.5)
    opt.step()
    opt.zero_grad(set_to_none=True)
    done = step + 1
    if not torch.isfinite(losses).all():
        raise SystemExit(f"non-finite loss at step {done}")
    el = time.perf_counter() - t_start
    emit({"step": done, "tokens": done * T * world, "loss": losses.mean().item(),
          "layer_loss": [round(x, 5) for x in losses.tolist()], "grad_norm": float(gn), "lr_f": f,
          "tok_s": (done - args.start_step) * T * world / el, "elapsed_s": el})
    if rank == 0 and (done % args.eval_every == 0 or done == steps):
        emit({"step": done, "eval": evaluate()})
        save("ckpt.pt")
say("done")
