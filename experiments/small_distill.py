"""Small-model check: self-distil the hybrid layer into the trained GQA student of qfa/kd_autoresearch.

Teacher = the GQA checkpoint as is.  Student = the same weights with the 4 full-attention layers swapped for the
hybrid layer (new: compressor, compressed-entry bias and -- the small model has no QSA -- a block indexer).
Loss = KL(teacher || student) on the next-token distribution at `--kl-pos` random positions per sequence, plus the
indexer KL to the dense attention mass.  The verdict is `val_kd` of kd_autoresearch (KD loss against the 35B
teacher on the fixed val slice): the hybrid student should not be worse than the GQA model it came from.

Contexts are 2048 tokens here, so the budget is scaled down: K_B = 64 blocks, window 32, sink 4 by default
(at most 36 + 4*k_raw raw tokens and 64 - k_raw compressed entries per query).

  PY=~/src/qfa/QuatNetworks/.venv/bin/python
  CUDA_VISIBLE_DEVICES=1 flock /tmp/qfa_gpu1.lock $PY experiments/small_distill.py --k-raw 8 --steps 1500 \
      --out runs/small_k8
"""
import argparse
import glob
import json
import math
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--kd-dir", default=os.path.expanduser("~/src/qfa/kd_autoresearch"))
ap.add_argument("--ckpt", default="runs/ckpt_gqa_x2_kd5p2B.pt", help="relative to --kd-dir or absolute")
ap.add_argument("--recur", default="1:2x2:1")
ap.add_argument("--top-blocks", type=int, default=64)
ap.add_argument("--k-raw", type=int, default=8)
ap.add_argument("--window", type=int, default=32)
ap.add_argument("--sink", type=int, default=4)
ap.add_argument("--no-overlap", action="store_true")
ap.add_argument("--overlap-init", type=float, default=-4.0)
ap.add_argument("--train", default="hybrid", choices=["hybrid", "attn", "all"],
                help="hybrid: new parameters only; attn: + the Q/K/V/O of the swapped layers; all: whole model")
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--warm-indexer", type=int, default=300, help="first steps train the indexer alone (QSA-style)")
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--kl-pos", type=int, default=512)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--lr-base", type=float, default=2e-5, help="for the pre-trained weights (--train attn|all)")
ap.add_argument("--aux-weight", type=float, default=1.0)
ap.add_argument("--eval-batch", type=int, default=8)
ap.add_argument("--eval-only", action="store_true", help="evaluate teacher and the untrained hybrid, no training")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="")
args = ap.parse_args()

os.environ.update(ATTN="gqa", RECUR=args.recur, COMPILE="0", QFA_QUIET="1")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, args.kd_dir)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import prepare  # noqa: E402
import train as kd  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.qwen import install  # noqa: E402

torch.manual_seed(args.seed)
torch.set_float32_matmul_precision("high")
dev = torch.device("cuda")
autocast = torch.autocast("cuda", dtype=torch.bfloat16)
ckpt_path = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(args.kd_dir, args.ckpt)
state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
print(f"[ckpt] {ckpt_path}\n[ckpt] {state['cfg']}", flush=True)
# the checkpoint fixes the trimmed vocabulary (cluster runs on 105 shards use another map than the local 20-shard one)
V = state["state_dict"]["model.lm_head.weight"].shape[0]
vdirs = [d for d in sorted(glob.glob(os.path.join(prepare.KD_ROOT, "vocab_trim*")))
         if len(np.load(os.path.join(d, "inv.npy"), mmap_mode="r")) == V]
assert vdirs, f"no vocab_trim cache under {prepare.KD_ROOT} with V'={V}"
_vm = (np.load(os.path.join(vdirs[0], "vmap.npy")), np.load(os.path.join(vdirs[0], "inv.npy")))
prepare.build_vocab_map = lambda *a, **k: _vm
print(f"[vocab] {vdirs[0]}: V'={V}", flush=True)
loader = prepare.KDLoader("train", args.batch, dev, seed=args.seed)
assert loader.vocab_size == V


def build():
    m = kd.build_student(V, dev)[0]
    m.load_state_dict(state["state_dict"])
    return m


teacher = build().eval().requires_grad_(False)
student = build()
W = teacher.model.lm_head.weight
cfg = HybridConfig(top_blocks=args.top_blocks, k_raw=args.k_raw, window=args.window, sink=args.sink,
                   overlap=not args.no_overlap, overlap_init=args.overlap_init, q_chunk=2048)
mods = install(student.model, cfg, indexer_aux=True)
new_params = [p for m in mods for p in m.hybrid_parameters()]
ix_params = [p for m in mods for p in m.indexer.parameters()]
print(f"[hybrid] {len(mods)} layers, {sum(p.numel() for p in new_params) / 1e6:.2f}M new parameters; {cfg}", flush=True)

log = {"args": vars(args), "evals": []}


def evaluate(name, model):
    model.eval()
    r = prepare.evaluate(lambda tok: model(tok)[0], W, args.eval_batch)
    r["name"] = name
    if model is student:
        for m in mods:
            m.stats = {}
        with torch.no_grad(), autocast:
            student(next(iter(prepare.KDLoader("val", 2, dev)))["tokens"])
        r["mass"] = {k: sum(m.stats[k] for m in mods) / len(mods) for k in mods[0].stats}
        for m in mods:
            m.stats = None
    log["evals"].append(r)
    print(f"[eval] {name}: val_kd {r['val_kd']:.4f} val_ce {r['val_ce']:.4f} (teacher_H {r['teacher_H']:.4f})"
          + (f" mass {r['mass']}" if "mass" in r else ""), flush=True)
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        json.dump(log, open(os.path.join(args.out, "log.json"), "w"), indent=1)
    return r


evaluate("gqa_teacher", teacher)
evaluate("hybrid_init", student)   # random indexer: selection is arbitrary, this is the floor to climb from
if args.eval_only:
    sys.exit(0)

student.requires_grad_(False)
for p in new_params:
    p.requires_grad_(True)
groups = [{"params": new_params, "lr": args.lr}]
if args.train != "hybrid":
    base = [p for m in mods for p in m.orig.parameters()] if args.train == "attn" else \
        [p for p in student.parameters() if not any(p is q for q in new_params)]
    for p in base:
        p.requires_grad_(True)
    groups.append({"params": base, "lr": args.lr_base})
opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
peak = [g["lr"] for g in groups]


def kl_loss(h_s, h_t):
    """KL(teacher || student) at kl_pos random positions per sequence, full vocabulary."""
    B, T, _ = h_s.shape
    pos = torch.stack([torch.randperm(T, device=dev)[: args.kl_pos] for _ in range(B)])
    bi = torch.arange(B, device=dev)[:, None]
    ls = F.log_softmax((h_s[bi, pos].to(torch.bfloat16) @ W.to(torch.bfloat16).T).float(), -1)
    lt = F.log_softmax((h_t[bi, pos].to(torch.bfloat16) @ W.to(torch.bfloat16).T).float(), -1)
    return (lt.exp() * (lt - ls)).sum(-1).mean()


student.train()
it = iter(loader)
t0 = time.time()
for step in range(1, args.steps + 1):
    warm = step <= args.warm_indexer
    frac = step / args.steps
    for g, lr in zip(opt.param_groups, peak):
        g["lr"] = lr * min(1.0, step / 50) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.9 + 0.1)
    tok = next(it)["tokens"]
    with torch.no_grad(), autocast:
        h_t = teacher(tok)[0]
    with autocast:
        h_s = student(tok)[0]
        aux = sum(m.aux_loss for m in mods) / len(mods)
        kl = kl_loss(h_s, h_t)
        loss = args.aux_weight * aux + (0.0 if warm else 1.0) * kl
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
    opt.step()
    if step % 25 == 0 or step == 1:
        print(f"step {step:5d} kl {kl.item():.4f} indexer_kl {aux.item():.4f} "
              f"{'[indexer warm-up] ' if warm else ''}{(time.time() - t0) / step:.2f}s/step "
              f"vram {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
    if step % 500 == 0 and step < args.steps:
        evaluate(f"hybrid_step{step}", student)
        student.train()
loader.close()
evaluate("hybrid_final", student)
if args.out:
    torch.save({"hybrid": {f"{i}.{k}": v for i, m in enumerate(mods) for k, v in m.state_dict().items()
                           if not k.startswith("orig.")}, "args": vars(args)}, os.path.join(args.out, "hybrid.pt"))
