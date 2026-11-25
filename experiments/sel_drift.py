"""How fast the block selection of plain QSA drifts from one query to the next (teacher, one B200, T = 131072).

Per QSA layer, on two runs of 8192 consecutive queries (middle and end of the context), exact indexer scores:
  overlap   |top512(t) & top512(t+d)| / 512, and the share of top64(t+d) inside top512(t), d = 1 .. 4096
  age       share of the selected blocks by distance to the query
  refresh   pool = top-M of a full scoring every R tokens + every block created since: recall of the exact
            top-512 / top-64 (cost O(T^2 / R + T M) instead of O(T^2))
  incr      pool_t = top-M of (pool_{t-1} + the new block) under query t, never a full rescoring:
            recall of the exact top-512 / top-64 by the number of steps since the exact start

  python experiments/sel_drift.py runs/long/drift.json
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
import transformers.models.qwen4_exp.modeling_qwen4_exp as M  # noqa: E402
from flashnext.loader import NGramTable, load  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.kernel_layer import KernelAttention  # noqa: E402

FLA = M.torch_chunk_gated_delta_rule


def fp32_delta(q, k, v, g, beta, **kw):   # the bf16 FLA kernel is not deterministic
    o, st = FLA(q.float(), k.float(), v.float(), g=g.float(), beta=beta.float(), **kw)
    return o.to(q.dtype), st


M.torch_chunk_gated_delta_rule = fp32_delta
out_path = sys.argv[1]
model, tok, info = load(gpus=(0,))
dev = model.get_input_embeddings().weight.device
for m in model.modules():
    if isinstance(m, NGramTable):
        a, b = int(m.offsets.min()), int(m.offsets.max()) + m.rows_per_shard * m.dim
        m.mm, m.offsets = np.array(m.mm[a:b]), m.offsets - a
layers = model.model.language_model.layers
qsa = [i for i, l in enumerate(layers) if hasattr(l, "self_attn")]
for i in qsa:
    layers[i].self_attn = KernelAttention(layers[i].self_attn, HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0))


def enc(s):
    return tok(s, add_special_tokens=False).input_ids


with open("runs/speed/text.bin", "rb") as fh:
    filler = enc(fh.read().decode("utf-8", errors="ignore"))
with open("runs/long/book.txt", encoding="utf-8-sig") as fh:
    book = enc(fh.read())
FILES = ["kernels/nv/program.md", "kernels/nv/progress.md", "hybrid_attn/core.py", "hybrid_attn/sparse.py",
         "hybrid_attn/qwen.py", "hybrid_attn/nv_qsa.py", "kernels/nv/bench.py", "kernels/nv/hqsa/_contract.py",
         "kernels/nv/hqsa/_metadata.py", "kernels/nv/hqsa/_forward.py", "kernels/nv/hqsa/kernels/bprop_helpers.py",
         "kernels/nv/hqsa/kernels/bprop_dispatch.py", "kernels/nv/hqsa/kernels/fprop_prepare.py",
         "kernels/nv/hqsa/kernels/fprop_dense.py", "kernels/nv/hqsa/kernels/bprop_sm107.py",
         "kernels/nv/hqsa/kernels/bprop_sm100_base.py", "kernels/nv/hqsa/kernels/fprop_sm100.py",
         "kernels/nv/hqsa/api.py", "kernels/nv/hybrid.py", "kernels/nv/hqsa/kernels/bprop_sm100.py"]
T, L, K = 131072, 8192, 512
code = [t for f in FILES for t in enc(f"\n\n# ===== file: {f} =====\n" + open(os.path.join(ROOT, f)).read())]
CTX = {"wiki": filler[:T], "book": book[1000:1000 + T], "code": (filler[300000:300000 + T] + code)[-T:]}
LAGS = [1, 4, 16, 64, 256, 1024, 4096]
RS, MS = [64, 256, 1024, 4096], [512, 1024, 2048, 4096, 8192]
IM = [1024, 2048, 4096]
BINS = [(0, 256), (256, 1024), (1024, 4096), (4096, 8192)]
AGES = [256, 1024, 4096, 16384, 65536, 1 << 30]
NB = T // 4
INF = float("inf")


def analyse(scores, t0):
    """exact scores of the queries [t0, t0 + L) -> dict of the statistics."""
    t = torch.arange(t0, t0 + L, device=dev)
    nbc = (t + 1) // 4                                                    # candidate blocks of every query
    blk = torch.arange(NB, device=dev)
    S = torch.cat([scores(a, min(a + 1024, t0 + L))[0].float() for a in range(t0, t0 + L, 1024)])
    S.masked_fill_(blk[None] >= nbc[:, None], -INF)
    idx = torch.cat([S[a:a + 1024].topk(K, dim=-1).indices for a in range(0, L, 1024)])      # (L, K), by score
    Bm = torch.zeros(L, NB, dtype=torch.bool, device=dev).scatter_(1, idx, True)
    r = {"overlap512": {}, "top64_in_512": {}}
    for d in LAGS:
        r["overlap512"][d] = (Bm[:-d] & Bm[d:]).sum(1).float().mean().item() / K
        r["top64_in_512"][d] = Bm[:-d].gather(1, idx[d:, :64]).float().mean().item()
    age = (nbc[:, None] - idx) * 4
    r["age_share"] = {a: (age <= a).float().mean().item() for a in AGES}
    r["refresh"] = {}
    for R in RS:
        acc = torch.zeros(2, len(MS), device=dev)
        for s in range(0, L, R):
            rank = torch.empty(NB, dtype=torch.long, device=dev)
            rank[S[s].argsort(descending=True)] = blk
            ii = idx[s:s + R]
            rk, new = rank[ii], ii >= nbc[s]
            for j, m_ in enumerate(MS):
                hit = (rk < m_) | new
                acc[0, j] += hit.float().mean() * R / L
                acc[1, j] += hit[:, :64].float().mean() * R / L
        r["refresh"][R] = {"top512": dict(zip(MS, acc[0].tolist())), "top64": dict(zip(MS, acc[1].tolist()))}
    # incremental pool: one row per pool size
    top0 = S[0].topk(max(IM)).indices
    pool = torch.zeros(len(IM), NB, dtype=torch.bool, device=dev)
    for j, m_ in enumerate(IM):
        pool[j, top0[:m_]] = True
    rec = torch.zeros(L, len(IM), 2, device=dev)
    for s in range(L):
        if nbc[s] > 0:
            pool[:, nbc[s] - 1] = True
        top = S[s][None].expand(len(IM), -1).masked_fill(~pool, -INF).topk(max(IM), dim=-1)
        pool.zero_()
        for j, m_ in enumerate(IM):
            pool[j, top.indices[j, :m_][top.values[j, :m_] > -INF]] = True
        hit = pool[:, idx[s]]                                             # (len(IM), K)
        rec[s, :, 0], rec[s, :, 1] = hit.float().mean(1), hit[:, :64].float().mean(1)
    r["incr"] = {m_: {f"{a}-{b}": {"top512": rec[a:b, j, 0].mean().item(), "top64": rec[a:b, j, 1].mean().item()}
                      for a, b in BINS} for j, m_ in enumerate(IM)}
    return r


res = {}
for name, ids in CTX.items():
    assert len(ids) == T
    res[name] = {}

    def pre(m, a, kw, i=None):
        hs = a[0] if a else kw["hidden_states"]
        pe = a[1] if len(a) > 1 else kw["position_embeddings"]
        cos, sin = (x[:, -T:, :] for x in pe)
        with torch.autocast("cuda", enabled=False):
            sc = m.block_scores(hs, cos, sin)
            for lab, t0 in (("mid", T // 2), ("end", T - L)):
                res[name][f"{i}:{lab}"] = analyse(sc, t0)
                print(name, i, lab, json.dumps(res[name][f"{i}:{lab}"]), flush=True)
        torch.cuda.empty_cache()

    hs_ = [layers[i].self_attn.register_forward_pre_hook(lambda m, a, kw, i=i: pre(m, a, kw, i), with_kwargs=True)
           for i in qsa]
    with torch.no_grad():
        model.model(input_ids=torch.tensor(ids, device=dev)[None], use_cache=False)
    for h in hs_:
        h.remove()
    json.dump(res, open(out_path, "w"), indent=1)
print("done", flush=True)
