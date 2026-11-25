"""The plugin's session path on the attention kernels (B200: kernels/nv; 5090: kernels/sm120) against the torch path,
real weights.  Manual script / cluster job (job_b200.sh), no vLLM needed.

  FLASHNEXT_DIR=... python tests/b200_check.py --kernel nv --student-ckpt runs/distill/lat384_131k/ckpt.pt \
      --ft-ckpt runs/ft/run0/ckpt.pt --T 4096 131072 524288 --out runs/long/plugin_b200.json

Per context length T (tokens of a book, prefill in pieces of --chunk = whole-sequence launch + appends):
  kernel   prefill time and peak memory, greedy continuation, decode tok/s
  shadow   (T <= --shadow-max) the same prefill with every kernel launch repeated in torch on the same Q / K / V /
           lists: relative difference of the attention outputs per path (whole, append), over all QSA layers
  torch    (T <= --torch-max) the same prefill with the torch attention: final hidden states (last 256 positions:
           rel. difference, KL, top-1 agreement), greedy tokens
  one      (T <= --one-max) one whole-sequence kernel launch over all T tokens: time, against the pieces
At --disk-T: snapshot to disk, load into a fresh session, greedy continuation; second turn through the pool.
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
ap.add_argument("--ft-ckpt", default=None)
ap.add_argument("--latent", default="auto")
ap.add_argument("--k-raw", type=int, default=None)
ap.add_argument("--T", type=int, nargs="+", default=[4096, 131072])
ap.add_argument("--chunk", type=int, default=32768)
ap.add_argument("--torch-max", type=int, default=131072)
ap.add_argument("--shadow-max", type=int, default=131072)
ap.add_argument("--one-max", type=int, default=131072)
ap.add_argument("--disk-T", type=int, default=131072)
ap.add_argument("--disk-dir", default=None)
ap.add_argument("--new", type=int, default=32)
ap.add_argument("--speed-steps", type=int, default=32)
ap.add_argument("--book", default=os.path.join(HERE, "..", "..", "runs", "long", "book.txt"))
ap.add_argument("--out", default=None)
args = ap.parse_args()

from hybrid_fa_vllm import kernels  # noqa: E402
from hybrid_fa_vllm.config import PluginConfig  # noqa: E402
from hybrid_fa_vllm.session import Runtime, Session  # noqa: E402

res = {"args": vars(args), "runs": []}


def dump():
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1, default=str)


def sync():
    torch.cuda.synchronize()
    return time.time()


t0 = time.time()
cfg = PluginConfig(backend="flashnext", gpus=tuple(args.gpus), kernel=args.kernel, student_ckpt=args.student_ckpt,
                   ft_ckpt=args.ft_ckpt, latent=args.latent, k_raw=args.k_raw, prefill_chunk=args.chunk, max_sessions=2)
rt = Runtime.from_config(cfg)
res["load_s"] = time.time() - t0
res["runtime"] = rt.describe()
res["kernels"] = dict(kernels._done)
print("runtime", json.dumps(res["runtime"], default=str), flush=True)
tok, lm = rt.tokenizer, rt.lm
mods = [l.self_attn for l in lm.layers if hasattr(l, "self_attn")]
KERNEL = mods[0].backend
print("gdn:", __import__("transformers.models.qwen4_exp.modeling_qwen4_exp", fromlist=["x"]).torch_recurrent_gated_delta_rule.__module__,
      "| latent", mods[0].latent is not None, "| hybrid", mods[0].hybrid, "| k_raw", cfg.k_raw, flush=True)


def use(backend, shadow=False):
    for m in mods:
        m.backend, m.shadow, m.shadow_stats = backend, shadow, {}


def greedy(s, n):
    out = []
    for i in range(n):
        out.append(int(rt.logits(s.last_h[None]).argmax(-1)))
        if i + 1 < n:
            s.feed([out[-1]])
    return out


def cmp(h, h_ref):
    """As experiments/decode_check.py: rel. difference of the final hidden states, KL and top-1 agreement of the
    next-token distributions."""
    r = ((h.float() - h_ref.float()).norm(dim=-1) / h_ref.float().norm(dim=-1))
    lp, lq = rt.logits(h_ref).log_softmax(-1), rt.logits(h).log_softmax(-1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    return {"n": len(r), "rel_mean": r.mean().item(), "rel_max": r.max().item(), "kl_mean": kl.mean().item(),
            "top1_agree": (lp.argmax(-1) == lq.argmax(-1)).float().mean().item()}


def prefill(ids, chunk):
    """-> session, last 256 hidden states, seconds, peak GiB, tokens per path of the first QSA layer."""
    rt.cfg.prefill_chunk = chunk
    before = dict(mods[0].calls)
    s = Session(rt, -1)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = sync()
    tail = None
    for a in range(0, len(ids), chunk):              # pieces fed by hand: only the last hidden states are kept
        tail = s.feed(ids[a:a + chunk])[-256:].clone()
    dt = sync() - t
    paths = {k: mods[0].calls[k] - before[k] for k in before}
    return s, tail, dt, torch.cuda.max_memory_allocated() / 2 ** 30, paths


def shadow_summary():
    out = {}
    for path in ("whole", "append"):
        ss = [m.shadow_stats[path] for m in mods if path in m.shadow_stats]
        if ss:
            out[path] = {"launches": sum(x["launches"] for x in ss), "queries": sum(x["queries"] for x in ss),
                         "rel_mean": sum(x["rel_sum"] for x in ss) / sum(x["queries"] for x in ss),
                         "rel_max": max(x["rel_max"] for x in ss),
                         "rel_max_per_layer": [round(m.shadow_stats[path]["rel_max"], 5) for m in mods if path in m.shadow_stats]}
    return out


with open(args.book, encoding="utf-8-sig") as fh:
    book = tok(fh.read(), add_special_tokens=False).input_ids
need = max(args.T) + 4096
res["book_tokens"] = len(book)
while len(book) < need:                              # a short book is repeated (a repeat only makes selection easier)
    book = book + book
book = np.asarray(book, dtype=np.int32)
print("book tokens", res["book_tokens"], flush=True)
N = args.new

for T in args.T:
    ctx = book[1000:1000 + T]
    row = {"T": T, "chunk": args.chunk}
    try:
        # ---- kernel (or whatever cfg.kernel resolved to) ----
        use(KERNEL)
        s, h_k, row["prefill_s"], row["prefill_peak_gb"], row["paths_tokens"] = prefill(ctx, args.chunk)
        row["state_gb"] = s.nbytes() / 2 ** 30
        g_k = greedy(s, N)
        t = sync()
        for j in range(args.speed_steps):
            s.feed([int(book[1000 + T + j])])
        row["decode_tok_s"] = args.speed_steps / (sync() - t)
        row["text"] = tok.decode(g_k)[:160]
        print(json.dumps(row, ensure_ascii=False), flush=True)

        # ---- disk round trip + second turn (uses the session above before it is dropped) ----
        if T == args.disk_T:
            d = args.disk_dir or tempfile.mkdtemp(prefix="hfa_ctx_")
            s2, _, _, _, _ = prefill(ctx, args.chunk)
            t = time.time()
            meta = s2.save(os.path.join(d, "snap"))
            disk = {"dir": d, "bytes": meta["bytes"], "write_s": time.time() - t}
            disk["write_gb_s"] = meta["bytes"] / 2 ** 30 / disk["write_s"]
            g_live = greedy(s2, N)
            s2.reset()
            del s2
            torch.cuda.empty_cache()
            e = Session(rt, -1)
            t = time.time()
            e.load(os.path.join(d, "snap"))
            torch.cuda.synchronize()
            disk["read_s"] = time.time() - t
            disk["read_gb_s"] = meta["bytes"] / 2 ** 30 / disk["read_s"]
            g_disk = greedy(e, N)
            disk["greedy_equal_after_load"] = sum(x == y for x, y in zip(g_disk, g_live))
            disk["greedy_equal_first_run"] = sum(x == y for x, y in zip(g_live, g_k))
            e.reset()
            del e
            import shutil

            shutil.rmtree(os.path.join(d, "snap"), ignore_errors=True)
            row["disk"] = disk
            print("disk", json.dumps(disk), flush=True)
        s.reset()
        del s
        torch.cuda.empty_cache()

        if T == args.disk_T:                          # the next turn of a conversation through the pool
            pool = rt.pool
            p1, r1 = pool.acquire("a", ctx)
            for a in range(0, T, args.chunk):
                p1.feed(ctx[a:a + args.chunk])
            pool.prompt_done(p1, T)
            o1 = greedy(p1, 8)
            pool.release("a")
            turn2 = np.concatenate([ctx, o1, book[1000 + T:1000 + T + 2000]]).astype(np.int32)
            before = dict(mods[0].calls)
            p2, r2 = pool.acquire("b", turn2)
            t = sync()
            p2.feed(turn2[r2:])
            row["second_turn"] = {"prompt": int(turn2.size), "reused": r2, "fed": int(turn2.size) - r2,
                                  "seconds": sync() - t,
                                  "paths_tokens": {k: mods[0].calls[k] - before[k] for k in before}}
            pool.release("b")
            p2.reset()
            print("second_turn", json.dumps(row["second_turn"]), flush=True)
            torch.cuda.empty_cache()

        # ---- every kernel launch against torch on the same inputs ----
        if KERNEL is not None and T <= args.shadow_max:
            use(KERNEL, shadow=True)
            s, h_s, row["shadow_prefill_s"], _, _ = prefill(ctx, args.chunk)
            row["shadow"] = shadow_summary()
            row["kernel_twice"] = cmp(h_s, h_k)
            s.reset()
            del s
            print("shadow", json.dumps(row["shadow"]), "| kernel twice", json.dumps(row["kernel_twice"]), flush=True)

        # ---- the torch path end to end ----
        if KERNEL is not None and T <= args.torch_max:
            use(None)
            s, h_t, row["torch_prefill_s"], row["torch_prefill_peak_gb"], _ = prefill(ctx, args.chunk)
            g_t = greedy(s, N)
            s.reset()
            del s
            row["kernel_vs_torch"] = cmp(h_k, h_t)
            row["greedy_equal_kernel_vs_torch"] = sum(x == y for x, y in zip(g_k, g_t))
            row["greedy_equal_prefix"] = next((i for i, (x, y) in enumerate(zip(g_k, g_t)) if x != y), N)
            print("torch", json.dumps({k: row[k] for k in ("torch_prefill_s", "kernel_vs_torch",
                                                           "greedy_equal_kernel_vs_torch", "greedy_equal_prefix")}), flush=True)
            use(None)
            s, h_t2, _, _, _ = prefill(ctx, args.chunk)
            row["torch_twice"] = cmp(h_t2, h_t)       # the noise floor of this comparison
            s.reset()
            del s, h_t2

        # ---- one whole-sequence kernel launch over all T tokens ----
        if T <= args.one_max and T > args.chunk:
            use(KERNEL)
            s, h_o, row["one_piece_prefill_s"], row["one_piece_peak_gb"], _ = prefill(ctx, T)
            row["pieces_vs_one_piece"] = cmp(h_k, h_o)
            row["greedy_equal_pieces_vs_one"] = sum(x == y for x, y in zip(greedy(s, N), g_k))
            s.reset()
            del s
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        row["error"] = repr(e)[:400]
    use(KERNEL)
    torch.cuda.empty_cache()
    res["runs"].append(row)
    print("ROW", json.dumps(row, ensure_ascii=False), flush=True)
    dump()
res["total_s"] = time.time() - t0
dump()
print("done", round(res["total_s"]), "s")
