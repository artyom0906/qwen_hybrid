"""Small model, the schedule Qwen was trained with: full attention first, then the custom layer.

Runs qfa/kd_autoresearch/train.py unchanged (same data, KD objective against the 35B teacher, optimiser, LR
schedule, evals) with the hybrid wrapper around the 4 full-attention layers:

  tokens <  --fa-tokens : the wrapper calls the original GQA attention (full attention); the block indexer is
                          already trained on the side (KL to the dense attention mass, detached input), so that
                          the selection is meaningful at the switch;
  tokens >= --fa-tokens : hybrid attention, the whole model keeps training on the same objective.

The reference is the plain GQA run of the same seed and token budget (kd_autoresearch `gqa_rec_300M_floor`:
val_kd 2.3809 seed 0, 2.3734 seed 1, with the 25M-token eval trajectory in its run.log).

  PY=~/src/qfa/QuatNetworks/.venv/bin/python
  CUDA_VISIBLE_DEVICES=0 flock /tmp/qfa_gpu0.lock $PY experiments/fa_then_hybrid.py --seed 0 --out runs/fa50_k8_s0
"""
import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--kd-dir", default=os.path.expanduser("~/src/qfa/kd_autoresearch"))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--total-tokens", type=float, default=300e6)
ap.add_argument("--fa-tokens", type=float, default=50e6)
ap.add_argument("--recur", default="1:2x2:1")
ap.add_argument("--top-blocks", type=int, default=64)
ap.add_argument("--k-raw", type=int, default=8)
ap.add_argument("--window", type=int, default=32)
ap.add_argument("--sink", type=int, default=4)
ap.add_argument("--lr-new", type=float, default=2e-3, help="AdamW lr of compressor / bias / indexer")
ap.add_argument("--eval-every", type=float, default=25e6)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--grad-accum", type=int, default=4)
ap.add_argument("--out", required=True)
args = ap.parse_args()

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
out = os.path.abspath(args.out)
os.makedirs(out, exist_ok=True)
TOK_STEP = args.batch * args.grad_accum * 2048
MAX_STEPS = round(args.total_tokens / TOK_STEP)
SWAP_STEP = round(args.fa_tokens / TOK_STEP)
os.environ.update(ATTN="gqa", RECUR=args.recur, COMPILE="1", QFA_QUIET="1", SEED=str(args.seed),
                  BATCH=str(args.batch), GRAD_ACCUM=str(args.grad_accum), TIME_BUDGET="1000000",
                  MAX_STEPS=str(MAX_STEPS), EVAL_EVERY_TOKENS=str(int(args.eval_every)),
                  SAVE_PATH=os.path.join(out, "ckpt.pt"))
sys.path.insert(0, ROOT)
sys.path.insert(0, args.kd_dir)

import torch  # noqa: E402

import train as kd  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.qwen import install  # noqa: E402

cfg = HybridConfig(top_blocks=args.top_blocks, k_raw=args.k_raw, window=args.window, sink=args.sink, q_chunk=2048)
S = {"mods": [], "new": [], "calls": 0}

_build_student = kd.build_student


def build_student(V, device):
    r = _build_student(V, device)
    S["mods"] = install(r[0].model, cfg, indexer_aux="self")
    for m in S["mods"]:
        m.hybrid_on.fill_(SWAP_STEP <= 0)
    S["new"] = [p for m in S["mods"] for p in m.hybrid_parameters()]
    print(f"[hybrid] {len(S['mods'])} layers wrapped, {sum(p.numel() for p in S['new']) / 1e6:.2f}M new parameters; "
          f"{cfg}; full attention for {SWAP_STEP} of {MAX_STEPS} steps ({SWAP_STEP * TOK_STEP / 1e6:.1f}M of "
          f"{MAX_STEPS * TOK_STEP / 1e6:.1f}M tokens)", flush=True)
    return r


_build_optimizer = kd.build_optimizer


def build_optimizer(student):
    """The stock grouping, with the new parameters moved to one AdamW group (as in small_distill.py)."""
    opt = _build_optimizer(student)
    ids = {id(p) for p in S["new"]}
    for g in opt.param_groups:
        g["params"] = [p for p in g["params"] if id(p) not in ids]
    opt.param_groups[:] = [g for g in opt.param_groups if g["params"]]
    opt.add_param_group(dict(kind="adamw", name="hybrid", params=S["new"], lr=args.lr_new, betas=(0.9, 0.95),
                             eps=1e-10, weight_decay=0.0, initial_lr=args.lr_new))
    return opt


def lr_multiplier(progress):
    """Called once per optimiser step, before opt.step(): the place to flip the layer and to log."""
    step = round(progress * MAX_STEPS)
    S["calls"] += 1
    on = step + 1 >= SWAP_STEP
    for m in S["mods"]:
        if bool(m.hybrid_on) != on:
            m.hybrid_on.fill_(on)
            if m is S["mods"][0]:
                print(f"[hybrid] step {step}: attention -> {'HYBRID' if on else 'full'}", flush=True)
    if S["calls"] % 200 == 1:
        aux = [float(m.aux_value) for m in S["mods"] if m.aux_value is not None]
        bias = [round(float(m.cmp_bias.mean()), 3) for m in S["mods"]]
        print(f"[hybrid] step {step} mode {'hybrid' if on else 'full'} indexer_kl "
              f"{sum(aux) / max(1, len(aux)):.4f} cmp_bias {bias}", flush=True)
    return _lr_multiplier(progress)


_lr_multiplier = kd.lr_multiplier
_clip = torch.nn.utils.clip_grad_norm_


def clip_grad_norm_(params, max_norm, *a, **k):
    """The indexer / compressor gradients are clipped on their own, so the side loss never rescales the model's."""
    ids = {id(p) for p in S["new"]}
    params = list(params)
    if S["new"]:
        _clip(S["new"], max_norm, *a, **k)
    return _clip([p for p in params if id(p) not in ids], max_norm, *a, **k)


kd.build_student, kd.build_optimizer, kd.lr_multiplier = build_student, build_optimizer, lr_multiplier
torch.nn.utils.clip_grad_norm_ = clip_grad_norm_
kd.main()
