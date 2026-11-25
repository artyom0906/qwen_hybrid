"""Qwen3.8-Flash-Next, no training: how far is the freshly initialised hybrid layer from the stock model?

  1. QSA limit (k_raw = K_B, no window, no sink) must reproduce the stock model -- checks the wrapper and the
     vectorised indexer against transformers' own QSA.
  2. k_raw sweep at fixed K_B = 512: KL(stock || hybrid) of the next-token distribution, top-1 agreement, CE.
  3. The same k_raw with the remaining blocks dropped instead of compressed (QSA with a smaller budget): what the
     compressed entries buy.

Positions before `--skip` are left out of the metrics: up to 2048 visible tokens QSA attends to everything.

  ~/src/neuaral-research/.venv/bin/python experiments/init_sweep.py --tokens 6144 --out runs/init_sweep.json
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.expanduser("~/src/neuaral-research"))

from hybrid_attn import HybridConfig, hbm_bytes  # noqa: E402
from hybrid_attn.qwen import install, uninstall  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--text", default=os.path.expanduser("~/src/qfa/qfa_model/data/enwik9"))
ap.add_argument("--offset", type=int, default=400_000_000, help="byte offset into --text")
ap.add_argument("--tokens", type=int, default=6144)
ap.add_argument("--docs", type=int, default=1, help="number of consecutive windows of --tokens")
ap.add_argument("--skip", type=int, default=2560)
ap.add_argument("--k-raw", type=int, nargs="+", default=[512, 256, 128, 64, 32, 16, 8, 0])
ap.add_argument("--window", type=int, default=128)
ap.add_argument("--sink", type=int, default=4)
ap.add_argument("--q-chunk", type=int, default=256)
ap.add_argument("--out", default=os.path.join(ROOT, "runs", "init_sweep.json"))
args = ap.parse_args()

from flashnext.loader import load  # noqa: E402

model, tok, info = load()
dev = model.get_input_embeddings().weight.device
with open(args.text, "rb") as f:
    f.seek(args.offset)
    raw = f.read(args.tokens * args.docs * 8).decode("utf-8", errors="ignore")
ids_all = tok(raw, return_tensors="pt").input_ids[0]
assert ids_all.numel() >= args.tokens * args.docs, ids_all.numel()
docs = [ids_all[i * args.tokens:(i + 1) * args.tokens][None].to(dev) for i in range(args.docs)]


@torch.inference_mode()
def logp(ids):
    out = model(input_ids=ids, use_cache=False)
    return F.log_softmax(out.logits[0, args.skip:].cpu().float(), -1)


def compare(ref, lp, ids):
    tgt = ids[0, args.skip + 1:].cpu()
    kl = (ref.exp() * (ref - lp)).sum(-1)
    return {"kl": kl.mean().item(), "kl_p99": kl.quantile(0.99).item(), "kl_max": kl.max().item(),
            "top1_agree": (ref.argmax(-1) == lp.argmax(-1)).float().mean().item(),
            "ce": F.nll_loss(lp[:-1], tgt).item(), "max_abs_dlogp_top1": (ref.max(-1).values - lp.gather(
                -1, ref.argmax(-1, keepdim=True))[:, 0]).abs().max().item()}


def mean_rows(rows):
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}


t0 = time.time()
refs = [logp(d) for d in docs]
tgt_ce = mean_rows([{"ce": F.nll_loss(r[:-1], d[0, args.skip + 1:].cpu()).item()} for r, d in zip(refs, docs)])
print(f"[stock] {args.docs} x {args.tokens} tokens in {time.time() - t0:.0f}s  ce={tgt_ce['ce']:.4f}", flush=True)
results = {"args": vars(args), "stock_ce": tgt_ce["ce"], "rows": []}


def run(name, cfg):
    mods = install(model, cfg)
    for m in mods:
        m.stats = {}
    t = time.time()
    rows = [compare(r, logp(d), d) for r, d in zip(refs, docs)]
    row = mean_rows(rows)
    st = [m.stats for m in mods]
    row.update(name=name, k_raw=cfg.k_raw, top_blocks=cfg.top_blocks, window=cfg.window, sink=cfg.sink,
               mass={k: sum(s[k] for s in st) / len(st) for k in st[0]},
               hbm_ratio_128k=hbm_bytes(131072, cfg, 2, 256)["ratio"], seconds=time.time() - t)
    uninstall(model)
    results["rows"].append(row)
    print(f"[{name:>22}] kl={row['kl']:.5f} p99={row['kl_p99']:.4f} top1={row['top1_agree']:.4f} ce={row['ce']:.4f} "
          f"cmp_mass={row['mass']['mass_compressed']:.4f} raw_mass={row['mass']['mass_raw_blocks']:.4f} "
          f"({row['seconds']:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)


run("qsa_limit", HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0, q_chunk=args.q_chunk))
for kr in args.k_raw:
    run(f"hybrid k_raw={kr}", HybridConfig(top_blocks=512, k_raw=kr, window=args.window, sink=args.sink,
                                           q_chunk=args.q_chunk))
for kr in args.k_raw:
    if 0 < kr < 512:
        run(f"drop   k_raw={kr}", HybridConfig(top_blocks=kr, k_raw=kr, window=args.window, sink=args.sink,
                                               q_chunk=args.q_chunk))
