"""Where the time of one decode step goes (hybrid_attn/decode.py Decoder, batch 1).

  1. plain speed: tokens / s of `steps` single-token feeds after a prefill of P tokens (no instrumentation)
  2. per module: every child of every layer (and the children of the MoE and GDN modules) timed with a
     torch.cuda.synchronize() before and after -> seconds per token by module kind, summed over the layers
  3. host side: cProfile of the same steps without synchronisation -> the Python functions with the largest own time

  python experiments/decode_profile.py --out runs/long/decode_profile.json --P 4096 131072
"""
import argparse
import collections
import cProfile
import io
import json
import os
import pstats
import sys
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--book", default="runs/long/book.txt")
ap.add_argument("--P", type=int, nargs="+", default=[4096])
ap.add_argument("--steps", type=int, default=48)
ap.add_argument("--k-raw", type=int, default=64)
ap.add_argument("--gpus", type=int, nargs="+", default=[0])
ap.add_argument("--no-kernel", action="store_true")
args = ap.parse_args()

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
from flashnext.loader import NGramTable, load  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.decode import DecodeAttention, Decoder  # noqa: E402

model, tok, info = load(gpus=tuple(args.gpus))
dev = model.get_input_embeddings().weight.device
for m in model.modules():
    if isinstance(m, NGramTable):
        a, b = int(m.offsets.min()), int(m.offsets.max()) + m.rows_per_shard * m.dim
        m.mm, m.offsets = np.array(m.mm[a:b]), m.offsets - a
lm = model.model.language_model
layers = lm.layers
qsa = [i for i, l in enumerate(layers) if hasattr(l, "self_attn")]
cfg = HybridConfig(top_blocks=512, k_raw=args.k_raw, window=128, sink=4)
for i in qsa:
    layers[i].self_attn = DecodeAttention(layers[i].self_attn, cfg, kernel=not args.no_kernel)
with open(args.book, encoding="utf-8-sig") as fh:
    book = tok(fh.read()[:8_000_000], add_special_tokens=False).input_ids
D = Decoder(model)
res = {"args": vars(args), "devices": sorted({str(p.device) for p in model.parameters()}), "runs": []}
print("devices", res["devices"], flush=True)


def sync():
    for g in range(torch.cuda.device_count()):
        torch.cuda.synchronize(g)


def steps(x, P, n):
    for t in range(P, P + n):
        h = D.feed(x[:, t:t + 1])
        D.logits(h[:, -1]).argmax(-1)


ACC = collections.defaultdict(float)
HOOKS = []


def instrument():
    def add(mod, name):
        st = []

        def pre(m, a, k=None):
            sync()
            st.append(time.perf_counter())

        def post(m, a, o, k=None):
            sync()
            ACC[name] += time.perf_counter() - st.pop()
        HOOKS.append(mod.register_forward_pre_hook(pre))
        HOOKS.append(mod.register_forward_hook(post))
    for n_, c in lm.named_children():
        if c is not layers:
            add(c, "model." + n_)
    for i, l in enumerate(layers):
        kind = "qsa" if i in qsa else "gdn"
        add(l, "layer")
        for n_, c in l.named_children():
            add(c, f"{kind}_layer.{n_}")
            if n_ in ("mlp", "linear_attn", "ple"):
                for n2, c2 in c.named_children():
                    add(c2, f"{kind}_layer.{n_}.{n2}")


for P in args.P:
    x = torch.tensor(book[1000:1000 + P + 4 * args.steps + 32], device=dev)[None]
    r = {"P": P}
    sync(); t0 = time.perf_counter()
    D.prefill(x[:, :P])
    sync(); r["prefill_s"] = time.perf_counter() - t0
    steps(x, P, 4)                                                   # warm-up
    sync(); t0 = time.perf_counter()
    steps(x, P + 4, args.steps)
    sync(); r["step_ms"] = (time.perf_counter() - t0) / args.steps * 1e3
    r["tok_s"] = 1e3 / r["step_ms"]
    base = P + 4 + args.steps
    pr = cProfile.Profile()
    pr.enable()
    steps(x, base, args.steps)
    sync()
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(28)
    r["cprofile_tottime"] = [ln[:200] for ln in s.getvalue().splitlines() if ln.strip()][:40]
    base += args.steps
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        steps(x, base, 8)
        sync()
    ev = prof.key_averages()
    cuda_ms = sum(getattr(e, "self_device_time_total", 0) for e in ev) / 8 / 1e3
    r["gpu_busy_ms_per_step"] = cuda_ms
    r["gpu_kernels_per_step"] = sum(e.count for e in ev if getattr(e, "self_device_time_total", 0) > 0 and e.key.find("cuda") < 0) / 8
    top = sorted(ev, key=lambda e: -getattr(e, "self_device_time_total", 0))[:14]
    r["gpu_top"] = [(e.key[:60], e.count / 8, getattr(e, "self_device_time_total", 0) / 8 / 1e3) for e in top]
    print(f"P {P} GPU busy {cuda_ms:.2f} ms / step", flush=True)
    for k, c, t in r["gpu_top"]:
        print(f"   gpu {k:60s} {c:7.1f} calls {t:7.3f} ms", flush=True)
    base += 8
    instrument()
    ACC.clear()
    sync(); t0 = time.perf_counter()
    steps(x, base, args.steps)
    sync(); tot = (time.perf_counter() - t0) / args.steps * 1e3
    for h in HOOKS:
        h.remove()
    HOOKS.clear()
    r["instrumented_step_ms"] = tot
    r["module_ms"] = {k: v / args.steps * 1e3 for k, v in sorted(ACC.items(), key=lambda kv: -kv[1])}
    r["cache_gb"] = D.cache_bytes() / 2 ** 30
    res["runs"].append(r)
    print(f"P {P} prefill {r['prefill_s']:.1f}s step {r['step_ms']:.1f} ms ({r['tok_s']:.1f} tok/s) instrumented {tot:.1f} ms", flush=True)
    for k, v in r["module_ms"].items():
        if v >= 0.05:
            print(f"   {k:55s} {v:8.2f} ms", flush=True)
    json.dump(res, open(args.out, "w"), indent=1)
    D.reset()
    torch.cuda.empty_cache()
print("done", flush=True)
