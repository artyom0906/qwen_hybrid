"""Which MoE experts the model actually uses (teacher, stock forward, 131072 tokens of wiki / book / code): how
many of the 48 x 512 experts could live outside the GPU.

  static   experts ranked by how often they were picked on two of the texts, kept on the GPU for a budget of
           10 .. 90 % of all experts; on the third text: share of the expert calls that miss, misses per token
           (out of 480 calls), tokens without a miss.  "oracle": ranked on the text itself.
  dynamic  an expert stays on the GPU for W tokens after its last use: mean number of experts held, share of the
           calls that miss

  python experiments/expert_usage.py runs/long/experts.json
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
from flashnext.loader import NGramTable, QuantExperts, load  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.kernel_layer import KernelAttention  # noqa: E402

FLA = M.torch_chunk_gated_delta_rule


def fp32_delta(q, k, v, g, beta, **kw):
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
for l in layers:
    if hasattr(l, "self_attn"):
        l.self_attn = KernelAttention(l.self_attn, HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0))
NL, NE, T = len(layers), layers[0].mlp.gate.num_experts, 131072
res = {"expert_gb_per_layer": [m.nbytes() / 2 ** 30 for m in model.modules() if isinstance(m, QuantExperts)]}
res["experts_gb"] = sum(res["expert_gb_per_layer"])
print("experts GB", res["experts_gb"], "layers", len(res["expert_gb_per_layer"]), flush=True)


def enc(s):
    return tok(s, add_special_tokens=False).input_ids


with open("runs/speed/text.bin", "rb") as fh:
    filler = enc(fh.read().decode("utf-8", errors="ignore"))
with open("runs/long/book.txt", encoding="utf-8-sig") as fh:
    book = enc(fh.read())
code = []
for d, _, fs in sorted(os.walk(ROOT)):
    if any(x in d for x in ("third_party", "runs", "build", "__pycache__", ".git")):
        continue
    for f in sorted(fs):
        if f.endswith((".py", ".md")):
            code += enc(f"\n\n# ===== file: {os.path.relpath(os.path.join(d, f), ROOT)} =====\n" + open(os.path.join(d, f)).read())
print("code tokens", len(code), flush=True)
code = (code * (T // max(len(code), 1) + 1))[:T] if len(code) < T else code[:T]
CTX = {"wiki": filler[:T], "book": book[1000:1000 + T], "code": code}
PICK = {}
for name, ids in CTX.items():
    got = {}
    hs = [l.mlp.gate.register_forward_hook(lambda m, a, o, i=i: got.__setitem__(i, o[2].to(torch.int16).cpu()))
          for i, l in enumerate(layers)]
    with torch.no_grad():
        model.model(input_ids=torch.tensor(ids, device=dev)[None], use_cache=False)
    for h in hs:
        h.remove()
    PICK[name] = torch.stack([got[i] for i in range(NL)]).long()            # (NL, T, k)
    print(name, tuple(PICK[name].shape), flush=True)
    torch.cuda.empty_cache()
K = PICK["wiki"].shape[-1]
freq = {n: torch.stack([torch.bincount(p[i].flatten(), minlength=NE) for i in range(NL)]).float() for n, p in PICK.items()}
BUD = [0.1, 0.25, 0.4, 0.5, 0.6, 0.68, 0.8, 0.9]


def static(rank_freq, p):
    out = {}
    order = rank_freq.flatten().argsort(descending=True)
    for b in BUD:
        on = torch.zeros(NL * NE, dtype=torch.bool)
        on[order[: int(b * NL * NE)]] = True
        on = on.view(NL, NE)
        miss = ~torch.stack([on[i][p[i]] for i in range(NL)])               # (NL, T, k)
        per_tok = miss.sum((0, 2)).float()
        out[b] = {"miss_share": miss.float().mean().item(), "miss_per_token": per_tok.mean().item(),
                  "tokens_without_miss": (per_tok == 0).float().mean().item(),
                  "layers_min_max_on": [int(on.sum(1).min()), int(on.sum(1).max())]}
    return out


res["static"], res["dynamic"], res["concentration"] = {}, {}, {}
torch.save({n: p_.to(torch.int16) for n, p_ in PICK.items()}, os.path.splitext(out_path)[0] + ".pt")
names = list(PICK)
res["freq_corr"] = {f"{x}-{y}": torch.stack([torch.corrcoef(torch.stack([freq[x][i], freq[y][i]]))[0, 1] for i in range(NL)]).mean().item()
                    for j, x in enumerate(names) for y in names[j + 1:]}
res["half_split"] = {}
for n_, p_ in PICK.items():
    f1 = torch.stack([torch.bincount(p_[i, :T // 2].flatten(), minlength=NE) for i in range(NL)]).float()
    f2 = torch.stack([torch.bincount(p_[i, T // 2:].flatten(), minlength=NE) for i in range(NL)]).float()
    res["half_split"][n_] = {"corr": torch.stack([torch.corrcoef(torch.stack([f1[i], f2[i]]))[0, 1] for i in range(NL)]).mean().item(),
                             "static": {b_: x["miss_share"] for b_, x in static(f1, p_[:, T // 2:]).items()}}
print("corr", json.dumps(res["freq_corr"]), "half", json.dumps(res["half_split"]), flush=True)
for name, p in PICK.items():
    others = sum(freq[n] for n in PICK if n != name)
    res["static"][name] = {"held_out": static(others, p), "oracle": static(freq[name], p)}
    f = freq[name].sort(dim=1, descending=True).values
    cum = f.cumsum(1) / f.sum(1, keepdim=True)
    res["concentration"][name] = {"never_used": (freq[name] == 0).float().mean().item(),
                                  "calls_in_top": {q: cum[:, int(q * NE) - 1].mean().item() for q in (0.1, 0.25, 0.5)}}
    dyn = {}
    for W in (64, 256, 1024, 4096, 16384, 65536):
        held, miss = 0.0, 0
        for i in range(NL):
            e = p[i].flatten()
            t = torch.arange(T).repeat_interleave(K)
            o = (e * T + t).argsort()
            e, t = e[o], t[o]
            same = e[1:] == e[:-1]
            gap = (t[1:] - t[:-1])[same]
            miss += int((gap > W).sum()) + int((~same).sum()) + 1            # first use of an expert is a miss
            live = torch.full((len(e),), 0, dtype=torch.long)
            nxt = torch.where(same, t[1:] - t[:-1], T - t[:-1])
            live[:-1] = nxt.clamp(max=W)
            live[-1] = min(W, T - int(t[-1]))
            held += live.sum().item() / T
        dyn[W] = {"experts_held": held, "held_share": held / (NL * NE), "miss_share": miss / (NL * T * K),
                  "miss_per_token": miss / T}
    res["dynamic"][name] = dyn
    print(name, json.dumps({"conc": res["concentration"][name], "static": res["static"][name], "dynamic": dyn}), flush=True)
    json.dump(res, open(out_path, "w"), indent=1)
print("done", flush=True)
