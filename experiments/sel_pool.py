"""Plain QSA with the block selection restricted to a slowly changing pool: what it costs the model (one B200,
T = 131072, teacher layers, fp32 delta rule so that the runs are comparable bit for bit).

  exact          the stock selection (top 512 of all the blocks)
  refresh R M    every R tokens the M best blocks of a full scoring are kept; until the next refresh a query picks
                 its top 512 among them and the blocks created since
  incr M         a pool of M blocks; a new block evicts the pool's worst block under the current query (or is
                 dropped itself); a block that left the pool never comes back

  book: NLL of the last 16384 tokens;  code: NLL of bprop_sm100.py after the repository;  KL to `exact`.

  python experiments/sel_pool.py runs/long/pool.json
"""
import json
import os
import sys
import time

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

import math  # noqa: E402

import torch.nn.functional as F  # noqa: E402

T = 131072
NB = T // 4
code = [t for f in FILES for t in enc(f"\n\n# ===== file: {f} =====\n" + open(os.path.join(ROOT, f)).read())]
ntgt = len(enc("\n\n# ===== file: x =====\n" + open(os.path.join(ROOT, FILES[-1])).read())) - 8
CTX = {"book": (book[1000:1000 + T], 16384), "code": ((filler[300000:300000 + T] + code)[-T:], ntgt)}
END = [tok.convert_tokens_to_ids(x) for x in ("<|im_end|>", "<|endoftext|>")]
W = model.lm_head.weight
MODE = ["exact"]
INF = float("inf")
blk = torch.arange(NB, device=dev)


def wrap(orig):
    def block_scores(hs, cos, sin):
        sc = orig(hs, cos, sin)
        mode = MODE[0]
        if mode[0] == "exact":
            return sc
        if mode[0] == "refresh":
            _, R, Mp = mode

            def scores(a, b):
                s = sc(a, b)
                for r in sorted({(t // R) * R for t in range(a, b, min(R, 1024))}):
                    n = (r + 1) // 4                                   # candidate blocks of the refresh query
                    if n <= Mp:
                        continue
                    row = sc(r, r + 1)[0, 0, :n]
                    drop = torch.ones(NB, dtype=torch.bool, device=dev)
                    drop[row.topk(Mp).indices] = False
                    drop[n:] = False
                    lo, hi = max(r, a) - a, min(r + R, b) - a
                    s[:, lo:hi].masked_fill_(drop, -INF)
                return s
            return scores
        _, Mp = mode
        pool = torch.full((Mp,), -1, dtype=torch.long, device=dev)
        st = {"n": 0, "mask": torch.zeros(NB, dtype=torch.bool, device=dev)}

        def scores(a, b):                                             # called for a = 0, 1024, ... in order
            s = sc(a, b)
            S = s[0]
            keep = torch.empty(b - a, NB, dtype=torch.bool, device=dev)
            mask = st["mask"]
            for t in range(a, b):
                if t % 4 == 3:
                    j = t // 4
                    if st["n"] < Mp:
                        pool[st["n"]] = j
                        st["n"] += 1
                        mask[j] = True
                    else:
                        v, i = S[t - a, pool].min(0)
                        if v < S[t - a, j]:
                            mask[pool[i]] = False
                            pool[i] = j
                            mask[j] = True
                keep[t - a] = mask
            s.masked_fill_(~keep, -INF)
            return s
        return scores
    return block_scores


for i in qsa:
    layers[i].self_attn.block_scores = wrap(layers[i].self_attn.block_scores)
MODES = [("exact",), ("exact",)] + [("refresh", R, Mp) for R, Mp in ((64, 2048), (256, 2048), (256, 4096), (1024, 4096),
                                                                  (1024, 8192), (4096, 8192))]
MODES += [("incr", 2048), ("incr", 4096), ("incr", 8192)]
res = {}
for name, (ids, n) in CTX.items():
    assert len(ids) == T
    x = torch.tensor(ids, device=dev)
    pos = torch.arange(T - n, T, device=dev)
    ref, r = None, {}
    res[name] = r
    for j, mode in enumerate(MODES):
        MODE[0] = mode
        key = " ".join(map(str, mode)) + ("_again" if j == 1 else "")
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                h = model.model(input_ids=x[None], use_cache=False).last_hidden_state[0][pos - 1]
                lp = torch.cat([(h[a:a + 2048] @ W.T).float().log_softmax(-1) for a in range(0, n, 2048)])
            if ref is None:
                ref = lp
            kl = (ref.exp() * (ref - lp)).sum(-1)
            r[key] = {"nll": F.nll_loss(lp, x[pos]).item(), "kl": kl.mean().item(), "kl_p99": kl.quantile(0.99).item(),
                      "top1_agree": (ref.argmax(-1) == lp.argmax(-1)).float().mean().item(),
                      "p_end": lp[:, END].exp().sum(-1).mean().item(), "s": time.perf_counter() - t0}
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            r[key] = {"error": repr(e)[:300]}
        print(name, key, json.dumps(r[key]), flush=True)
        torch.cuda.empty_cache()
        json.dump(res, open(out_path, "w"), indent=1)
print("done", flush=True)
