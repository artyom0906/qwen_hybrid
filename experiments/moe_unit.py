"""fast_moe kernel against flashnext.loader.QuantExperts on a synthetic layer (random codes / scales, no model load).

  ~/src/neuaral-research/.venv/bin/python experiments/moe_unit.py [--gpu 0] [--experts 512] [--bench]

Checks T = 1 (decode step) and T = 2..16 (short calls), GPU-resident and RAM-resident blobs (with and without the
LRU pool), then times stock vs kernel per call (synchronised and in an unsynchronised chain of 48 calls).
"""
import argparse
import os
import sys
import time

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
from flashnext.loader import QuantExperts  # noqa: E402
from hybrid_attn import fast_moe  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--experts", type=int, default=512)
ap.add_argument("--bench", action="store_true")
ap.add_argument("--sweep", action="store_true")
args = ap.parse_args()
dev = torch.device(f"cuda:{args.gpu}")
H, I, E, K = 2560, 640, args.experts, 10
g = torch.Generator().manual_seed(0)


def make(on_gpu):
    ex = QuantExperts(E, H, I, torch.nn.SiLU())
    c = ex._cuts
    blob = torch.randint(0, 256, (E, c[4]), dtype=torch.uint8, generator=g)
    blob[:, c[1]:c[2]] = torch.randint(0x18, 0x40, (E, c[2] - c[1]), dtype=torch.uint8, generator=g)   # 2^-4 .. 2^0
    blob[:, c[3]:c[4]] = torch.randint(0x18, 0x40, (E, c[4] - c[3]), dtype=torch.uint8, generator=g)
    ex.blob = blob
    ex.gu_s2 = (torch.rand(E, 1, generator=g) * 0.02 + 0.01).expand(E, 2 * I).contiguous()
    ex.dn_s2 = torch.rand(E, 1, generator=g) * 0.04 + 0.02
    return ex.place(dev, on_gpu)


def inputs(T, seed):
    gg = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=gg).to(dev, torch.bfloat16)
    logits = torch.randn(T, E, generator=gg).to(dev)
    v, idx = torch.topk(torch.softmax(logits, -1), K, dim=-1)
    return x, idx, (v / v.sum(-1, keepdim=True)).to(torch.bfloat16)


def sync():
    torch.cuda.synchronize(dev)


def compare(ex, fx, tag, Ts=(1, 1, 1, 2, 3, 7, 16)):
    worst = 0.0
    for s, T in enumerate(Ts):
        x, idx, w = inputs(T, 100 + s)
        with torch.no_grad():
            a, b = ex(x, idx, w), fx(x, idx, w)
        af, bf = a.float(), b.float()
        rel = ((af - bf).norm() / af.norm()).item()
        neq = (a.view(torch.int16) != b.view(torch.int16)).float().mean().item()
        worst = max(worst, rel)
        print(f"  {tag} T={T:2d} rel err {rel:.2e}  elements not bit-equal {neq:.4f}  |out| {af.norm().item():.3g}"
              f"  finite {bool(torch.isfinite(bf).all())}", flush=True)
    return worst


ex = make(True)
fx = fast_moe.FastExperts(ex)
assert fx.enabled
w1 = compare(ex, fx, "gpu ")
if args.sweep:
    x, idx, w = inputs(1, 7)
    for nt1, nt2 in ((256, 128), (256, 256), (128, 128), (256, 64), (512, 128)):
        fx._lib.moe_fp4_set_threads(nt1, nt2)
        for rp1 in (4, 8, 16, 32, 64):
            for rp2 in (8, 16, 32, 64):
                if rp1 < nt1 // 32 or rp2 < nt2 // 8:
                    continue
                fx._C.rp1, fx._C.rp2 = rp1, rp2
                for _ in range(20):
                    fx(x, idx, w)
                sync(); t0 = time.perf_counter()
                for _ in range(200):
                    fx(x, idx, w)
                sync()
                print(f"  nt {nt1} {nt2} rp1 {rp1:3d} rp2 {rp2:3d}: {(time.perf_counter() - t0) / 200 * 1e6:7.1f} us / call", flush=True)
    sys.exit()
if args.bench:
    for T in (1, 2, 4, 8, 16, 32, 64):
        x, idx, w = inputs(T, 7)
        fx.max_tokens = 64
        for name, f in (("stock", ex), ("fast", fx)):
            with torch.no_grad():
                for _ in range(5):
                    f(x, idx, w)
                sync(); t0 = time.perf_counter()
                n = 100 if name == "fast" else 20
                for _ in range(n):
                    f(x, idx, w)
                    sync()
                ts = (time.perf_counter() - t0) / n
                sync(); t0 = time.perf_counter()
                for _ in range(n):
                    f(x, idx, w)
                sync()
                tu = (time.perf_counter() - t0) / n
            print(f"  T={T:2d} {name:5s} synced {ts * 1e6:8.1f} us  chained {tu * 1e6:8.1f} us", flush=True)
del fx, ex
torch.cuda.empty_cache()
exr = make(False)
for cache_gb in (0.0, 0.5):
    fast_moe._pools.clear()
    pool = fast_moe._Pool(dev, exr.blob.shape[1], max(int(cache_gb * 2 ** 30 // exr.blob.shape[1]), 160))
    fxr = fast_moe.FastExperts(exr, pool=pool)
    w2 = compare(exr, fxr, f"ram cache {cache_gb}")
    w2 = max(w2, compare(exr, fxr, f"ram again {cache_gb}"))
    print("  pool", pool.hits, "hits", pool.misses, "misses")
    if args.bench:
        x, idx, w = inputs(1, 7)
        for name, f in (("stock", exr), ("fast", fxr)):
            with torch.no_grad():
                for _ in range(5):
                    f(x, idx, w)
                sync(); t0 = time.perf_counter()
                for _ in range(30):
                    f(x, idx, w)
                sync()
            print(f"  ram T=1 {name:5s} cache {cache_gb} chained {(time.perf_counter() - t0) / 30 * 1e6:8.1f} us", flush=True)
print("worst rel err", max(w1, w2))
print("OK" if max(w1, w2) < 1e-2 else "FAIL")
