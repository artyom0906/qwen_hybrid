"""The host tier on the real model (workstation: two RTX 5090 + host RAM).  Manual script.

  FLASHNEXT_DIR=... python tests/tier_check.py --gpus 0 1 --reserve 9 9 --student-ckpt ... --ft-ckpt ... \
      --T 131072 262144 524288 1048576 --compare-T 32768 --out runs/tier_5090.json

One session is filled stage by stage (the prefill time of a length is the sum of its stages: the pieces are the
same as in a prefill from zero).  At every length: prefill seconds, device memory per card (allocated now / peak),
host memory (raw K / V held by the tier, RSS and pinned memory of the process, MemAvailable), size of the temporary
tables (union of rows per launch), then a mark, greedy decode (tok/s) and a rewind to the mark.
--compare-T: the same context once with all state on the device and once in the host tier: hidden states and
greedy tokens.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

ap = argparse.ArgumentParser()
ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
ap.add_argument("--reserve", type=float, nargs="+", default=None)
ap.add_argument("--kernel", default="auto")
ap.add_argument("--student-ckpt", default=None)
ap.add_argument("--ft-ckpt", default=None)
ap.add_argument("--T", type=int, nargs="+", default=[131072, 262144, 524288])
ap.add_argument("--compare-T", type=int, default=32768)
ap.add_argument("--chunk", type=int, default=16384)
ap.add_argument("--window", type=int, default=4096)
ap.add_argument("--query-chunk", type=int, default=4096)
ap.add_argument("--select-gb", type=float, default=2.0)
ap.add_argument("--new", type=int, default=32)
ap.add_argument("--book", default=os.path.join(HERE, "..", "..", "runs", "long", "book.txt"))
ap.add_argument("--out", default=None)
args = ap.parse_args()

from hybrid_fa_vllm.config import PluginConfig  # noqa: E402
from hybrid_fa_vllm.session import Runtime, Session  # noqa: E402

res = {"args": vars(args), "stages": []}
NG = torch.cuda.device_count()


def dump():
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1, default=str)


def sync():
    for g in range(NG):
        torch.cuda.synchronize(g)
    return time.time()


def meminfo():
    out = {}
    with open("/proc/meminfo") as fh:
        for line in fh:
            k, v = line.split(":")
            if k in ("MemAvailable", "Unevictable", "Mlocked", "Shmem"):
                out[k + "_gb"] = round(int(v.split()[0]) / 2 ** 20, 2)
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(("VmRSS", "VmLck", "VmPin")):
                k, v = line.split(":")
                out[k + "_gb"] = round(int(v.split()[0]) / 2 ** 20, 2)
    return out


def gpu(reset=False):
    out = []
    for g in range(NG):
        free, tot = torch.cuda.mem_get_info(g)
        out.append({"alloc_gb": round(torch.cuda.memory_allocated(g) / 2 ** 30, 2),
                    "peak_gb": round(torch.cuda.max_memory_allocated(g) / 2 ** 30, 2),
                    "free_gb": round(free / 2 ** 30, 2)})
        if reset:
            torch.cuda.reset_peak_memory_stats(g)
    return out


t0 = time.time()
res["mem_before"] = meminfo()
cfg = PluginConfig(backend="flashnext", gpus=tuple(args.gpus), kernel=args.kernel, student_ckpt=args.student_ckpt,
                   ft_ckpt=args.ft_ckpt, prefill_chunk=args.chunk, max_sessions=2, raw_tier="host",
                   raw_window=args.window, query_chunk=args.query_chunk,
                   select_gb=args.select_gb, reserve_gb=None if args.reserve is None else tuple(args.reserve))
rt = Runtime.from_config(cfg)
res["load_s"] = time.time() - t0
res["runtime"] = rt.describe()
res["after_load"] = {"gpu": gpu(reset=True), "mem": meminfo()}
print("runtime", json.dumps(res["runtime"], default=str)[:900], flush=True)
print("after load", json.dumps(res["after_load"]), flush=True)
tok, lm = rt.tokenizer, rt.lm
mods = [l.self_attn for l in lm.layers if hasattr(l, "self_attn")]
res["qsa_devices"] = [str(next(l.parameters()).device) for l in lm.layers if hasattr(l, "self_attn")]
print("qsa layer devices", res["qsa_devices"], flush=True)

with open(args.book, encoding="utf-8-sig") as fh:
    book = tok(fh.read(), add_special_tokens=False).input_ids
res["book_tokens"] = len(book)
while len(book) < max(args.T + [args.compare_T]) + 4096:
    book = book + book
book = np.asarray(book, dtype=np.int32)[1000:]
N = args.new


def greedy(s, n):
    out = []
    t = sync()
    for i in range(n):
        out.append(int(rt.logits(s.last_h[None]).argmax(-1)))
        s.feed([out[-1]])
    return out, n / (sync() - t)


def tier(name):
    for m in mods:
        m.raw_tier = name
    rt.cfg.raw_tier = name


# ---- the two tiers on the same context ----
if args.compare_T:
    T = args.compare_T
    row = {"T": T}
    try:
        outs = {}
        for name in ("device", "host"):
            tier(name)
            s = Session(rt, -1)
            gpu(reset=True)
            t = sync()
            h = torch.cat([s.feed(book[a:a + args.chunk])[-256:] for a in range(0, T, args.chunk)][-1:])
            row[name] = {"prefill_s": sync() - t, "gpu": gpu(), "state_dev_gb": s.nbytes() / 2 ** 30,
                         "state_host_gb": s.host_bytes() / 2 ** 30}
            g, row[name]["decode_tok_s"] = greedy(s, N)
            outs[name] = (h.float().cpu(), g)
            s.reset()
            del s
            torch.cuda.empty_cache()
        hd, hh = outs["device"][0], outs["host"][0]
        rel = (hh - hd).norm(dim=-1) / hd.norm(dim=-1)
        row["hidden_rel_mean"], row["hidden_rel_max"] = rel.mean().item(), rel.max().item()
        row["hidden_bitwise_equal"] = bool(torch.equal(hd, hh))
        row["greedy_equal"] = sum(x == y for x, y in zip(outs["device"][1], outs["host"][1]))
        row["greedy_n"] = N
        row["text"] = tok.decode(outs["host"][1])[:120]
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        row["error"] = repr(e)[:300]
    res["compare"] = row
    print("COMPARE", json.dumps(row, ensure_ascii=False), flush=True)
    dump()

# ---- one session, filled stage by stage ----
tier("host")
for m in mods:
    m.union_stats = {"launches": 0, "queries": 0, "rows": 0, "max_rows": 0}
s = Session(rt, -1)
total = 0.0
for T in sorted(args.T):
    row = {"T": T}
    try:
        gpu(reset=True)
        t = sync()
        last_piece = 0.0
        for a in range(s.n, T, args.chunk):
            tp = time.time()
            s.feed(book[a:min(a + args.chunk, T)], keep=False)
            last_piece = time.time() - tp
        dt = sync() - t
        total += dt
        us = [m.union_stats for m in mods]
        hs = [l.hybrid_state.host for l in s.dec.cache.layers if hasattr(l, "hybrid_state")]
        row.update(stage_s=dt, prefill_s=total, last_piece_s=last_piece, gpu=gpu(reset=True), mem=meminfo(),
                   state_dev_gb=s.nbytes() / 2 ** 30, state_host_gb=s.host_bytes() / 2 ** 30,
                   union={"launches": sum(u["launches"] for u in us),
                          "mean_rows": sum(u["rows"] for u in us) / max(1, sum(u["launches"] for u in us)),
                          "max_rows": max(u["max_rows"] for u in us),
                          "queries_per_launch": sum(u["queries"] for u in us) / max(1, sum(u["launches"] for u in us))},
                   host_rows_share=sum(h.stats["host_rows"] for h in hs) / max(1, sum(h.stats["host_rows"] + h.stats["dev_rows"] for h in hs)))
        print("STAGE", json.dumps(row), flush=True)
        s.mark()
        g, row["decode_tok_s"] = greedy(s, N)
        row["decode_gpu"] = gpu(reset=True)
        row["text"] = tok.decode(g)[:120]
        s.rewind(T)
        g2, _ = greedy(s, 8)
        row["greedy_equal_after_rewind"] = sum(x == y for x, y in zip(g2, g[:8]))
        s.rewind(T)
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        row["error"] = repr(e)[:600]
        row["gpu_at_error"], row["mem_at_error"] = gpu(), meminfo()
        res["stages"].append(row)
        print("ROW", json.dumps(row, ensure_ascii=False), flush=True)
        break
    res["stages"].append(row)
    print("ROW", json.dumps(row, ensure_ascii=False), flush=True)
    dump()
res["total_s"] = time.time() - t0
dump()
print("done", round(res["total_s"]), "s")
