"""Two measurements on the routed experts of Qwen3.8-Flash-Next (flashnext loader, one B200), both about getting
the experts out of host RAM on small cards.

  routing   which experts the router picks, per layer, on book text and on source code: how concentrated the use
            is (share of routed slots covered by the most used n experts), how much of it a per-layer LRU cache of
            C experts would serve, and how much the popular sets of the two kinds of text overlap
  spectrum  singular values of the dequantised expert matrices (gate, up 640 x 2560; down 2560 x 640): the rank an
            expert needs by itself for a given share of its energy, and the share a basis shared by all 512 experts
            of a layer captures (W_e ~ C_e B with B (r, 2560) shared), against r / 2560 for unrelated matrices

  python experiments/expert_stats.py --out runs/long/expert_stats.json
"""
import argparse
import collections
import glob
import json
import math
import os
import sys

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--chunk", type=int, default=8192)
ap.add_argument("--chunks", type=int, default=8, help="chunks of each kind of text")
ap.add_argument("--svd-layers", type=int, nargs="+", default=[0, 5, 12, 24, 36, 47])
ap.add_argument("--lru-layers", type=int, nargs="+", default=[0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 47])
ap.add_argument("--caps", type=int, nargs="+", default=[32, 64, 128, 256])
args = ap.parse_args()
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
from flashnext.loader import NGramTable, load  # noqa: E402

model, tok, info = load(gpus=(0,))
dev = model.get_input_embeddings().weight.device
for m in model.modules():
    if isinstance(m, NGramTable):
        a, b = int(m.offsets.min()), int(m.offsets.max()) + m.rows_per_shard * m.dim
        m.mm, m.offsets = np.array(m.mm[a:b]), m.offsets - a
layers = model.model.language_model.layers
L = len(layers)
E = layers[0].mlp.experts.num_experts
res = {"args": vars(args), "layers": L, "experts": E}


def save():
    with open(args.out, "w") as fh:
        json.dump(res, fh)


# ---------------------------------------------------------------- routing
with open(os.path.join(ROOT, "runs/long/book.txt"), encoding="utf-8-sig") as fh:
    book = fh.read()
code = "\n\n".join(open(p, encoding="utf-8").read() for p in sorted(
    glob.glob(os.path.join(ROOT, "experiments", "*.py")) + glob.glob(os.path.join(ROOT, "hybrid_attn", "*.py"))
    + glob.glob(os.path.join(ROOT, "vllm_native", "hfa_native", "*.py")) + glob.glob(os.path.join(ROOT, "kernels", "*.cu"))))
texts = {"book": tok(book[5000:5000 + 6 * args.chunk * args.chunks], add_special_tokens=False).input_ids,
         "code": tok(code, add_special_tokens=False).input_ids}
cur = {}
hooks = [layers[li].mlp.gate.register_forward_hook(lambda m, a, o, li=li: cur.__setitem__(li, o[2].detach().to(torch.int16).cpu()))
         for li in range(L)]
routes = {}
for name, ids in texts.items():
    n = min(args.chunks, len(ids) // args.chunk)
    per = [[] for _ in range(L)]
    for c in range(n):
        with torch.inference_mode():
            model(input_ids=torch.tensor(ids[c * args.chunk:(c + 1) * args.chunk], device=dev)[None], use_cache=False)
        for li in range(L):
            per[li].append(cur[li].reshape(-1, cur[li].shape[-1]))
        print(f"routing {name} chunk {c + 1}/{n}", flush=True)
    routes[name] = torch.stack([torch.cat(p) for p in per]).numpy().astype(np.int64)       # (L, T, K)
    print(name, routes[name].shape, flush=True)
for h in hooks:
    h.remove()

TOPN = [8, 26, 51, 102, 256]                                    # 1.5 %, 5 %, 10 %, 20 %, 50 % of 512


def lru_hits(seq, cap):
    """seq (T, K) expert ids of one layer -> share of routed slots found in an LRU cache of `cap` experts."""
    od, hit = collections.OrderedDict(), 0
    for row in seq.tolist():
        for e in row:
            if e in od:
                hit += 1
                od.move_to_end(e)
            else:
                od[e] = True
                if len(od) > cap:
                    od.popitem(last=False)
    return hit / seq.size


rt = res["routing"] = {}
counts = {}
for name, r in routes.items():
    T, K = r.shape[1], r.shape[2]
    cnt = np.stack([np.bincount(r[li].reshape(-1), minlength=E) for li in range(L)])            # (L, E)
    counts[name] = cnt
    p = cnt / cnt.sum(1, keepdims=True)
    srt = np.sort(p, 1)[:, ::-1]
    ent = -(np.where(p > 0, p * np.log(np.maximum(p, 1e-30)), 0)).sum(1)
    same = np.array([float(np.mean((r[li, 1:, :, None] == r[li, :-1, None, :]).any(-1))) for li in range(L)])
    rt[name] = {
        "tokens": int(T), "k": int(K),
        "cover_topn_per_layer": {str(n): [float(x) for x in srt[:, :n].sum(1)] for n in TOPN},
        "cover_topn_mean": {str(n): float(srt[:, :n].sum(1).mean()) for n in TOPN},
        "effective_experts_per_layer": [float(math.exp(x)) for x in ent],
        "effective_experts_mean": float(np.exp(ent).mean()),
        "never_used_per_layer": [int((cnt[li] == 0).sum()) for li in range(L)],
        "same_as_previous_token_mean": float(same.mean()),
        "same_as_previous_token_per_layer": [float(x) for x in same],
        "lru_hit_rate": {str(c): {str(li): lru_hits(r[li], c) for li in args.lru_layers} for c in args.caps},
    }
    rt[name]["lru_hit_rate_mean"] = {c: float(np.mean(list(v.values()))) for c, v in rt[name]["lru_hit_rate"].items()}
    print(name, "cover", rt[name]["cover_topn_mean"], "eff", rt[name]["effective_experts_mean"], "prev-token",
          rt[name]["same_as_previous_token_mean"], "lru", rt[name]["lru_hit_rate_mean"], flush=True)
    save()
if len(counts) == 2:
    a, b = counts["book"], counts["code"]
    ov = {}
    for n in (51, 102, 256):
        ta, tb = np.argsort(-a, 1)[:, :n], np.argsort(-b, 1)[:, :n]
        ov[str(n)] = float(np.mean([len(set(ta[li]) & set(tb[li])) / n for li in range(L)]))
    # how much of the code routing the experts popular on the book cover
    cross = {str(n): float(np.mean([b[li][np.argsort(-a[li])[:n]].sum() / b[li].sum() for li in range(L)])) for n in TOPN}
    rt["book_vs_code"] = {"top_set_overlap": ov, "code_slots_covered_by_book_topn": cross}
    print("book vs code", rt["book_vs_code"], flush=True)
save()

# ---------------------------------------------------------------- spectrum
RANKS = [16, 32, 64, 128, 256, 320, 480]
SH = [64, 128, 256, 512, 640, 1280]
sp = res["spectrum"] = {}


def energy_rank(s2, share):
    """s2 (n, r) squared singular values, descending -> mean number of them needed for `share` of the energy."""
    c = torch.cumsum(s2, 1) / s2.sum(1, keepdim=True)
    return float(((c < share).sum(1) + 1).float().mean())


with torch.inference_mode():
    for li in args.svd_layers:
        ex = layers[li].mlp.experts
        I, H = ex.intermediate_dim, ex.hidden_dim
        out = {}
        s2 = {"gate": [], "up": [], "down": []}
        gram = {"gate": torch.zeros(H, H, dtype=torch.float64, device=dev), "up": torch.zeros(H, H, dtype=torch.float64, device=dev),
                "down": torch.zeros(H, H, dtype=torch.float64, device=dev)}
        mean = {k: 0 for k in s2}
        tot = {k: 0.0 for k in s2}
        for a in range(0, E, 32):
            idx = torch.arange(a, min(a + 32, E), device=dev)
            gu, dn = ex.weights(idx, dev, torch.float32)                  # (n, 2I, H), (n, H, I)
            mats = {"gate": gu[:, :I], "up": gu[:, I:], "down": dn}
            for k, w in mats.items():
                s2[k].append(torch.linalg.svdvals(w).double() ** 2)
                w64 = w.double()
                # gate / up: shared input basis (rows live in R^H); down: shared output basis (columns live in R^H)
                gram[k] += torch.einsum("nih,nig->hg", w64, w64) if k != "down" else torch.einsum("nhi,ngi->hg", w64, w64)
                mean[k] = mean[k] + w64.sum(0)
                tot[k] += float((w64 ** 2).sum())
        for k in s2:
            v = torch.cat(s2[k])                                          # (E, 640)
            ev = torch.linalg.eigvalsh(gram[k]).flip(0).clamp_min(0)      # shared spectrum, descending
            c_own = torch.cumsum(v, 1) / v.sum(1, keepdim=True)
            out[k] = {
                "rank_for_energy": {str(s): energy_rank(v, s) for s in (0.5, 0.9, 0.99)},
                "own_energy_at_rank": {str(r): float(c_own[:, r - 1].mean()) for r in RANKS},
                "stable_rank": float((v.sum(1) / v[:, 0]).mean()),
                "shared_energy_at_rank": {str(r): float(ev[:r].sum() / ev.sum()) for r in SH},
                "unrelated_baseline": {str(r): r / H for r in SH},
                "mean_expert_energy_share": float((mean[k] / E).pow(2).sum() * E / tot[k]),
                "sigma_max_over_min": float((v[:, 0] / v[:, -1].clamp_min(1e-30)).sqrt().mean()),
            }
        sp[str(li)] = out
        print("spectrum layer", li, json.dumps({k: {"rank": o["rank_for_energy"], "own@64/128/320": [round(o["own_energy_at_rank"][r], 3)
              for r in ("64", "128", "320")], "shared@256/640/1280": [round(o["shared_energy_at_rank"][r], 3) for r in ("256", "640", "1280")],
              "mean": round(o["mean_expert_energy_share"], 4)} for k, o in out.items()}), flush=True)
        save()
print("done", flush=True)
