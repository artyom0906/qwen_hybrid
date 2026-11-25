"""Layer-local distillation with a shared K/V latent ("Olat" / MLA style): per QSA layer and KV head the pair
[K before RoPE / rms, V / rms] (512 dims) goes through a bottleneck of --rank dims, latent = z E, z' = latent D;
E, D start as the leading principal directions of the pair on real text and are trained, with everything
distill_local.py trains, to reproduce the teacher layer's output.  The layer itself (compressor, selection, kernel)
sees the reconstructed K and V.  Below: the docstring of distill_local.py, whose loop this file keeps.

Stage 4, layer-local self-distillation of the hybrid layer into Qwen3.8-Flash-Next on B200s.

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
ap.add_argument("--rank", type=int, default=384)
ap.add_argument("--lr-latent", type=float, default=3e-4)
ap.add_argument("--retrieval", type=float, default=0.0, help="share of training sequences with synthetic retrieval tasks")
ap.add_argument("--wq", type=float, default=32.0, help="extra loss weight of the retrieval positions in those sequences")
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
import random  # noqa: E402
import string  # noqa: E402
import transformers.models.qwen4_exp.modeling_qwen4_exp as M  # noqa: E402

M.create_causal_mask = lambda **kw: None                 # no T x T masks: the kernel layers and an unpadded GDN ignore them
M.create_recurrent_attention_mask = lambda **kw: None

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
HD = 256


class Latent(torch.nn.Module):
    """z = [k, v] / sc (B, T, Hkv, 512) -> z E D * sc, per KV head."""

    def __init__(self, hkv, r):
        super().__init__()
        self.E = torch.nn.Parameter(torch.zeros(hkv, 2 * HD, r))
        self.D = torch.nn.Parameter(torch.zeros(hkv, r, 2 * HD))
        self.register_buffer("sc", torch.ones(hkv, 2 * HD))

    def forward(self, k, v):
        z = torch.cat([k, v], -1).float() / self.sc
        z = torch.einsum("bthr,hrd->bthd", torch.einsum("bthd,hdr->bthr", z, self.E), self.D) * self.sc
        return z[..., :HD].to(k.dtype), z[..., HD:].to(v.dtype)


latent = {i: Latent(2, args.rank).to(dev) for i in qsa}
FIT, CUR, MOM = [False], {i: {} for i in qsa}, {}


def k_hook(i):
    def hook(mod, a, out):                     # out = k_norm(k_proj(h)) (B, T, Hkv, hd), before the rotation
        o = student[i].orig
        v = o.v_proj(CUR[i]["h"]).view(*out.shape)
        if FIT[0]:
            for g_ in range(out.shape[2]):
                z = torch.cat([out[0, :, g_], v[0, :, g_]], -1).double()
                MOM[(i, g_)] = MOM.get((i, g_), 0) + z.T @ z
            return None
        k2, v2 = latent[i](out, v)
        CUR[i]["v"] = v2.reshape(v2.shape[0], v2.shape[1], -1)
        return k2
    return hook


def v_hook(i):
    def hook(mod, a, out):
        v = CUR[i].pop("v", None)
        return None if v is None else v.to(out.dtype)
    return hook


def pre_hook(i):
    def hook(mod, a, kw):
        CUR[i]["h"] = a[0] if a else kw["hidden_states"]
        CUR[i].pop("v", None)
    return hook


for i in qsa:
    student[i].register_forward_pre_hook(pre_hook(i), with_kwargs=True)
    student[i].orig.k_norm.register_forward_hook(k_hook(i))
    student[i].orig.v_proj.register_forward_hook(v_hook(i))
for p in model.parameters():
    p.requires_grad_(False)
groups = {"hybrid": [p for i in qsa for p in student[i].hybrid_parameters()], "proj": [],
          "latent": [p for i in qsa for p in latent[i].parameters()]}
if args.train == "all":
    groups["proj"] = [p for i in qsa for n in ("q_proj", "k_proj", "v_proj", "o_proj")
                      for p in getattr(student[i].orig, n).parameters()]
params = groups["hybrid"] + groups["proj"] + groups["latent"]
for p in params:
    p.requires_grad_(True)
opt = torch.optim.AdamW([{"params": groups["hybrid"], "lr": args.lr_hybrid, "base": args.lr_hybrid},
                         {"params": groups["proj"], "lr": args.lr_proj, "base": args.lr_proj},
                         {"params": groups["latent"], "lr": args.lr_latent, "base": args.lr_latent}],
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


def rel_loss(s, y, w=None):
    y = y.float()
    if w is None:
        return (s.float() - y).square().mean() / y.square().mean()
    return ((s.float() - y).square().mean(-1) * w).sum() / w.sum() / y.square().mean()


def hooked_pass(ids, train, w=None):
    """One teacher forward; every student layer is run on the teacher layer's input inside its forward hook
    (nothing is stored between layers: at 131072 tokens the recorded inputs would not fit).
    -> teacher's last hidden state, per-layer losses."""
    use(teacher)
    losses = {}

    def mk(i):
        def hook(m, a, kw, out):
            with torch.set_grad_enabled(train):
                loss = rel_loss(student[i](*a, **kw)[0], out[0], w)
                if train:
                    loss.backward()
            losses[i] = loss.detach()
        return hook

    hs = [teacher[i].register_forward_hook(mk(i), with_kwargs=True) for i in qsa]
    try:
        with torch.no_grad():
            h = backbone(ids)
    finally:
        for x in hs:
            x.remove()
    return h, torch.stack([losses[i] for i in qsa])


@torch.no_grad()
def evaluate():
    g = torch.Generator(device="cpu").manual_seed(0)
    out = {"layer_rel_mse": [0.0] * len(qsa), "nll_teacher": 0.0, "nll_student": 0.0, "kl": 0.0, "top1_agree": 0.0}
    n = args.eval_seqs
    for e in range(n):
        ids = seq(e, eval_shards)
        ht, ll = hooked_pass(ids, False)
        for j in range(len(qsa)):
            out["layer_rel_mse"][j] += ll[j].item() / n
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
    torch.save({"args": vars(args), "qsa": qsa, "latent": {i: latent[i].state_dict() for i in qsa},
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
# ---- the latent starts as the leading principal directions of [K / rms, V / rms] on one training sequence
# (rank 0 computes them with the student as resumed, the other ranks load the same file)
init_path = os.path.join(args.out, "latent_init.pt")
_lat = torch.load(args.resume, map_location=dev).get("latent") if args.resume else None
if _lat is not None:
    for i in qsa:
        latent[i].load_state_dict(_lat[i])
    say("latent continued from", args.resume)
del _lat
HAVE = latent[qsa[0]].E.abs().sum().item() > 0
if rank == 0 and not HAVE:
    FIT[0] = True
    use(student)
    with torch.no_grad():
        backbone(seq(0, train_shards))
    FIT[0] = False
    resid = []
    for (i, g_), m in MOM.items():
        d_ = m.diagonal()
        sc = torch.cat([d_[:HD].mean().sqrt().expand(HD), d_[HD:].mean().sqrt().expand(HD)])
        w, u = torch.linalg.eigh(m / sc[:, None] / sc[None, :])
        w, u = w.flip(0).clamp(min=0), u.flip(1)
        resid.append((w[args.rank:].sum() / w.sum()).item())
        latent[i].E.data[g_] = u[:, :args.rank].float()
        latent[i].D.data[g_] = u[:, :args.rank].T.float()
        latent[i].sc[g_] = sc.float()
    MOM.clear()
    torch.save({i: latent[i].state_dict() for i in qsa}, init_path)
    say("latent init: rank", args.rank, "residual energy mean %.4f max %.4f" % (sum(resid) / len(resid), max(resid)))
if world > 1:
    dist.barrier()
if rank != 0 and not HAVE:
    sd = torch.load(init_path, map_location=dev)
    for i in qsa:
        latent[i].load_state_dict(sd[i])
    del sd
torch.cuda.empty_cache()
if rank == 0:
    emit({"step": args.start_step, "eval": evaluate(), "resumed": bool(args.resume)})
t_start = time.perf_counter()
for step in range(args.start_step, steps):
    f = min(1.0, (step - args.start_step + 1) / args.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
    for gr in opt.param_groups:
        gr["lr"] = gr["base"] * f
    ids = seq(step * world + rank, train_shards)
    w = None
    rng = random.Random(4242 + step * world + rank)
    if rng.random() < args.retrieval:
        new, extra = make_retrieval(ids[0].tolist(), rng)
        ids = torch.tensor(new, device=dev)[None]
        w = torch.ones(1, T, device=dev)
        w[0, torch.tensor(extra, device=dev)] += args.wq
    _, losses = hooked_pass(ids, True, w)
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
