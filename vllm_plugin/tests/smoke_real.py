"""Smoke test on the real Qwen3.8-Flash-Next weights (not collected by pytest; needs the checkpoint and GPUs).

  FLASHNEXT_DIR=... python tests/smoke_real.py --gpus 0 [--kernel nv|torch|auto] [--student-ckpt CKPT] [--T 4096]

What it checks, with the plugin's Runtime / Session (the objects the vLLM model class and the standalone server use):
  1. plain QSA (k_raw = top_blocks, window = sink = 0), short chat prompt: greedy tokens of the session path against
     the stock transformers `generate` on the same weights
  2. the configured hybrid attention on --T tokens of a book: one-piece prefill against prefill in pieces
     (whole + appends) and against prefill + single steps; decode speed
  3. snapshot to disk, load into a fresh session, same greedy continuation; cache reuse through the pool

On a B200 with --kernel nv (or auto) the attention runs on kernels/nv; anywhere else in torch.
"""
import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

ap = argparse.ArgumentParser()
ap.add_argument("--gpus", type=int, nargs="+", default=[0])
ap.add_argument("--kernel", default="auto")
ap.add_argument("--student-ckpt", default=None)
ap.add_argument("--k-raw", type=int, default=64)
ap.add_argument("--T", type=int, default=4096)
ap.add_argument("--chunk", type=int, default=1024)
ap.add_argument("--new", type=int, default=24)
ap.add_argument("--book", default=os.path.join(HERE, "..", "..", "runs", "long", "book.txt"))
ap.add_argument("--out", default=None)
args = ap.parse_args()

from hybrid_fa_vllm.attention import AppendAttention  # noqa: E402
from hybrid_fa_vllm.config import PluginConfig  # noqa: E402
from hybrid_fa_vllm.session import Runtime, Session  # noqa: E402

res = {"args": vars(args)}


def sync():
    for g in args.gpus:
        torch.cuda.synchronize(g)
    return time.time()


def greedy(rt, s, n):
    out = []
    for i in range(n):
        out.append(int(rt.logits(s.last_h[None]).argmax(-1)))
        if i + 1 < n:
            s.feed([out[-1]])
    return out


def cmp(h, h_ref):
    """As experiments/decode_check.py: relative difference of the final hidden states, KL and top-1 agreement of
    the next-token distributions (the head in chunks of positions: the 5090 is nearly full)."""
    r = ((h.float() - h_ref.float()).norm(dim=-1) / h_ref.float().norm(dim=-1))
    kl, same = [], []
    for i in range(0, h.shape[0], 128):
        lp, lq = rt.logits(h_ref[i:i + 128]).log_softmax(-1), rt.logits(h[i:i + 128]).log_softmax(-1)
        kl.append((lp.exp() * (lp - lq)).sum(-1))
        same.append(lp.argmax(-1) == lq.argmax(-1))
    kl, same = torch.cat(kl), torch.cat(same)
    return {"n": len(r), "rel_mean": r.mean().item(), "rel_max": r.max().item(), "kl_mean": kl.mean().item(),
            "top1_agree": same.float().mean().item()}


t0 = time.time()
cfg = PluginConfig(backend="flashnext", gpus=tuple(args.gpus), kernel=args.kernel, student_ckpt=args.student_ckpt,
                   k_raw=args.k_raw, prefill_chunk=1 << 20, max_sessions=3)
rt = Runtime.from_config(cfg)
res["load_s"] = time.time() - t0
res["runtime"] = rt.describe()
print(json.dumps(res["runtime"], default=str)[:600], flush=True)
tok, lm = rt.tokenizer, rt.lm
qsa = [i for i, l in enumerate(lm.layers) if hasattr(l, "self_attn")]
hyb_mods = {i: lm.layers[i].self_attn for i in qsa}

# ---- 1. plain QSA against the stock model ----
# (skipped with a student checkpoint: its projections are not the stock model's)
text = tok.apply_chat_template([{"role": "user", "content": "Explain in two sentences why the sky is blue."}],
                               tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(text, add_special_tokens=False).input_ids
if args.student_ckpt is None:
    plain = PluginConfig(top_blocks=cfg.top_blocks, k_raw=cfg.top_blocks, window=0, sink=0).hybrid()
    for i in qsa:
        lm.layers[i].self_attn = AppendAttention(hyb_mods[i].orig, plain, backend=hyb_mods[i].backend)
    s = Session(rt, -1)
    t = sync()
    s.feed(ids)
    ours = greedy(rt, s, args.new)
    dt = sync() - t
    s.reset()
    for i in qsa:
        lm.layers[i].self_attn = hyb_mods[i].orig
    x = torch.tensor(ids, device=rt.device)[None]
    with torch.inference_mode():
        stock = rt.model.generate(input_ids=x, max_new_tokens=args.new, do_sample=False)[0, len(ids):].tolist()
    n_same = next((i for i, (a, b) in enumerate(zip(ours, stock)) if a != b), min(len(ours), len(stock)))
    res["plain_qsa_vs_stock"] = {"prompt_tokens": len(ids), "new": args.new, "equal_prefix": n_same, "seconds": dt,
                                 "ours": tok.decode(ours), "stock": tok.decode(stock)}
    print(json.dumps(res["plain_qsa_vs_stock"], ensure_ascii=False), flush=True)
for i in qsa:
    lm.layers[i].self_attn = hyb_mods[i]

# ---- 2. hybrid attention on a long prompt: pieces against one piece against steps ----
with open(args.book, encoding="utf-8-sig") as fh:
    book = tok(fh.read(400000), add_special_tokens=False).input_ids
T, N = args.T, args.new
ctx = np.asarray(book[1000:1000 + T + 64], dtype=np.int32)
a = Session(rt, -1)
torch.cuda.reset_peak_memory_stats()
t = sync()
h_one = a.feed(ctx[:T])
res["prefill_one_piece_s"] = sync() - t
res["prefill_peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
h_again = Session(rt, -1).feed(ctx[:T])
res["one_piece_twice"] = cmp(h_again[-256:], h_one[-256:])
# the floor of "equal" for this model: the same whole-sequence path at another length
h_short = Session(rt, -1).feed(ctx[:T - 64])
res["one_piece_other_length"] = cmp(h_short[-256:], h_one[T - 64 - 256:T - 64])
del h_again, h_short
from hybrid_fa_vllm import state as S  # noqa: E402
res["mark_bytes"] = S.nbytes(S.capture(a.dec.cache, bulk=False))
g_one = greedy(rt, a, N)
t = sync()
for j in range(16):
    a.feed([int(ctx[T + j])])
res["decode_tok_s"] = 16 / (sync() - t)
res["state_bytes_per_token"] = a.nbytes() / a.n
a.reset()

rt.cfg.prefill_chunk = args.chunk
b = Session(rt, -1)
before = {i: dict(hyb_mods[i].calls) for i in qsa}
t = sync()
h_pieces = b.feed(ctx[:T - 37])                       # ends off a block boundary ...
h_pieces = torch.cat([h_pieces, b.feed(ctx[T - 37:T])])   # ... the rest: steps to the boundary, append, steps
res["prefill_pieces_s"] = sync() - t
res["paths_tokens"] = {k: hyb_mods[qsa[0]].calls[k] - before[qsa[0]][k] for k in ("whole", "append", "step")}
res["pieces_vs_one_piece"] = cmp(h_pieces[-256:], h_one[-256:])
res["pieces_vs_one_piece_all"] = cmp(h_pieces, h_one)
g_pieces = greedy(rt, b, N)
res["greedy_equal_pieces_vs_one"] = sum(x == y for x, y in zip(g_pieces, g_one))

c = Session(rt, -1)
for m in hyb_mods.values():
    m.append_min_blocks = 1 << 30
c.feed(ctx[:T - 64])
h_steps = torch.cat([c.feed([int(x)]) for x in ctx[T - 64:T]])
for m in hyb_mods.values():
    m.append_min_blocks = cfg.append_min_blocks
res["steps_vs_one_piece"] = cmp(h_steps, h_one[-64:])
c.reset()

# ---- 3. disk snapshot + pool ----
with tempfile.TemporaryDirectory() as d:
    b2 = Session(rt, -1)
    b2.feed(ctx[:T - 37])
    b2.feed(ctx[T - 37:T])
    t = time.time()
    meta = b2.save(os.path.join(d, "snap"))
    res["snapshot"] = {"bytes": meta["bytes"], "write_s": time.time() - t, "bytes_per_token": meta["bytes"] / T}
    g_live = greedy(rt, b2, N)
    b2.reset()
    e = Session(rt, -1)
    t = time.time()
    e.load(os.path.join(d, "snap"))
    res["snapshot"]["read_s"] = time.time() - t
    res["snapshot"]["greedy_equal_after_load"] = sum(x == y for x, y in zip(greedy(rt, e, N), g_live))
    e.reset()
b.reset()
pool = rt.pool
s1, r1 = pool.acquire("a", ctx[:T])
s1.feed(ctx[r1:T])
pool.prompt_done(s1, T - r1)
o1 = greedy(rt, s1, 8)
pool.release("a")
turn2 = np.concatenate([ctx[:T], o1, ctx[T:T + 40]]).astype(np.int32)
s2, r2 = pool.acquire("b", turn2)
t = sync()
s2.feed(turn2[r2:])
res["pool"] = {"first_reused": r1, "second_reused": r2, "second_prompt": int(turn2.size), "second_fed_s": sync() - t}
pool.release("b")
res["total_s"] = time.time() - t0
print(json.dumps({k: v for k, v in res.items() if k not in ("runtime", "args")}, ensure_ascii=False, indent=1), flush=True)
if args.out:
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
print("done")
