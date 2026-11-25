"""Incremental decoding (hybrid_attn/decode.py) on Qwen3.8-Flash-Next against the whole-sequence path, teacher-forced
on a book, and its speed.

Per (variant, P): ONE whole-sequence forward over P + N tokens with kernel_layer.KernelAttention (the reference);
then, with DecodeAttention + the stock cache, prefill P' tokens and feed the next tokens one by one, for P' = P and
P' = P - 3 (prefill length not a multiple of the block).  Reported: relative difference of the final hidden states per
step, KL(reference || step) and top-1 agreement of the next-token distributions; the same numbers for the last 256
prefill positions (whole-sequence path at another length: the floor of what "equal" means here); per QSA layer the
relative difference of the layer outputs; tokens/s and the breakdown of a step.

  python experiments/decode_check.py --ckpt runs/distill/d0p1B/ckpt.pt --out runs/long/decode.json --P 4096 32768
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--book", default="runs/long/book.txt")
ap.add_argument("--P", type=int, nargs="+", default=[4096, 32768, 131072])
ap.add_argument("--N", type=int, default=128)
ap.add_argument("--speed-steps", type=int, default=64)
ap.add_argument("--variants", nargs="+", default=["teacher", "student"])
ap.add_argument("--odd-max", type=int, default=1 << 30, help="largest P for which P - 3 is tested too")
args = ap.parse_args()

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
import transformers.models.qwen4_exp.modeling_qwen4_exp as M  # noqa: E402
from flashnext.loader import NGramTable, load  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.decode import PARTS, DecodeAttention, Decoder  # noqa: E402
from hybrid_attn.kernel_layer import KernelAttention  # noqa: E402

model, tok, info = load(gpus=(0,))
dev = model.get_input_embeddings().weight.device
for m in model.modules():
    if isinstance(m, NGramTable):
        a, b = int(m.offsets.min()), int(m.offsets.max()) + m.rows_per_shard * m.dim
        m.mm, m.offsets = np.array(m.mm[a:b]), m.offsets - a
FLA = M.torch_chunk_gated_delta_rule


def fp32_delta(q, k, v, g, beta, **kw):
    o, st = FLA(q.float(), k.float(), v.float(), g=g.float(), beta=beta.float(), **kw)
    return o.to(q.dtype), st


M.torch_chunk_gated_delta_rule = fp32_delta
print("gdn chunk:", FLA.__module__, FLA.__qualname__, "| recurrent:", M.torch_recurrent_gated_delta_rule.__module__,
      M.torch_recurrent_gated_delta_rule.__qualname__, "| conv step:", M.causal_conv1d_update.__module__, flush=True)
lm = model.model.language_model
layers = lm.layers
qsa = [i for i, l in enumerate(layers) if hasattr(l, "self_attn")]
stock = {i: layers[i].self_attn for i in qsa}
ck = torch.load(args.ckpt, map_location=dev)
tcfg = HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0)
hyb = HybridConfig(top_blocks=512, k_raw=ck["args"]["k_raw"], window=128, sink=4)
ref = {"teacher": {i: KernelAttention(stock[i], tcfg) for i in qsa}, "student": {}}
dec = {"teacher": {i: DecodeAttention(stock[i], tcfg) for i in qsa}, "student": {}}
for i in qsa:
    ix = stock[i].indexer
    del stock[i].indexer
    own = copy.deepcopy(stock[i]).float()
    stock[i].indexer = ix
    own.indexer = ix
    s = KernelAttention(own, hyb)
    s.compressor.float()
    s.cmp_bias.data = s.cmp_bias.data.float()
    missing, unexpected = s.load_state_dict(ck["student"][i], strict=False)
    assert not unexpected and all(k.startswith("orig.indexer.") for k in missing), (missing, unexpected)
    d = DecodeAttention(own, hyb)
    d.compressor, d.cmp_bias = s.compressor, s.cmp_bias      # the same parameters, not copies
    ref["student"][i], dec["student"][i] = s, d
del ck
o0 = stock[qsa[0]]
print("qsa layers", qsa, "heads", o0.o_proj.in_features // o0.head_dim, "kv heads", o0.k_proj.out_features // o0.head_dim,
      "head_dim", o0.head_dim, "index dim", o0.indexer.index_head_dim, "k_raw", hyb.k_raw, flush=True)
W = model.lm_head.weight
MASKS = {"indexed_attention": None, "linear_attention": None}
with open(args.book, encoding="utf-8-sig") as fh:
    book = tok(fh.read(), add_special_tokens=False).input_ids
print("book tokens", len(book), flush=True)
cap = {}          # layer -> output of the attention module (reference: last positions; steps: one per call)


def hook(i, keep):
    def f(mod, inp, out):
        y = out[0]
        if keep or y.shape[1] == 1:
            cap.setdefault(i, []).append(y[0, -keep:].float() if keep else y[0].float())
    return f


def use(mods, keep=0):
    hs = []
    for i in qsa:
        layers[i].self_attn = mods[i]
        hs.append(mods[i].register_forward_hook(hook(i, keep)))
    cap.clear()
    return hs


def rel(a, b):
    return ((a.float() - b.float()).norm(dim=-1) / b.float().norm(dim=-1))


def compare(h, h_ref):
    r = rel(h, h_ref)
    lp, lq = (h_ref @ W.T).float().log_softmax(-1), (h @ W.T).float().log_softmax(-1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    return {"n": len(r), "rel_mean": r.mean().item(), "rel_max": r.max().item(), "kl_mean": kl.mean().item(),
            "kl_max": kl.max().item(), "top1_agree": (lp.argmax(-1) == lq.argmax(-1)).float().mean().item()}


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def whole(name, ids, keep):
    hs = use(ref[name], keep)
    x = torch.tensor(ids, device=dev)[None]
    t0 = sync()
    h = lm(input_ids=x, attention_mask=dict(MASKS), use_cache=False).last_hidden_state[0, -keep:].clone()
    dt = sync() - t0
    for hk in hs:
        hk.remove()
    lay = {i: cap[i][0] for i in qsa}
    cap.clear()
    return h, lay, dt


@torch.no_grad()
def incremental(name, ids, P, L, h_ref, lay_ref, keep, speed):
    """h_ref / lay_ref: the last `keep` positions of the whole-sequence forward over ids[:L]."""
    hs = use(dec[name])
    D = Decoder(model)
    x = torch.tensor(ids, device=dev)[None]
    r = {"P": P, "steps": L - P}
    torch.cuda.reset_peak_memory_stats()
    t0 = sync()
    hp = D.prefill(x[:, :P])[0]
    r["prefill_s"] = sync() - t0
    r["prefill_peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    off = L - keep                                    # absolute position of h_ref[0]
    npre = min(256, P - off)
    r["prefill_vs_whole"] = compare(hp[P - npre:], h_ref[P - npre - off:P - off])
    del hp
    for i in qsa:
        dec[name][i].ties = 0
    cap.clear()
    t0 = sync()
    out = [D.feed(x[:, t:t + 1])[0, 0] for t in range(P, L)]
    r["verify_tok_s"] = (L - P) / (sync() - t0)
    r["step_vs_whole"] = compare(torch.stack(out), h_ref[P - off:])
    r["ambiguous_topk_steps_per_layer"] = [dec[name][i].ties for i in qsa]
    r["layer_out_rel_mean"] = [round(rel(torch.cat(cap[i]), lay_ref[i][P - off:]).mean().item(), 5) for i in qsa]
    r["cache_bytes_per_token_per_layer"] = D.cache_bytes() / D.n / len(qsa)
    for i in qsa:
        dec[name][i].ties = None
    if speed:
        t0 = sync()
        for t in range(L, L + speed):
            D.feed(x[:, t:t + 1])
        r["tok_s"] = speed / (sync() - t0)
        tm = {i: {} for i in qsa}
        for i in qsa:
            dec[name][i].timing = tm[i]
        nt = speed // 2
        t0 = sync()
        for t in range(L + speed, L + speed + nt):
            D.feed(x[:, t:t + 1])
        tot = (sync() - t0) / nt * 1e3
        for i in qsa:
            dec[name][i].timing = None
        parts = {p: sum(tm[i].get(p, 0.0) for i in qsa) / nt * 1e3 for p in PARTS}
        r["ms_per_step"] = {"total": tot, **parts, "rest_of_model": tot - sum(parts.values())}
    for hk in hs:
        hk.remove()
    cap.clear()
    return r, D


res = {"args": vars(args), "runs": []}
N, S = args.N, args.speed_steps
extra = S + S // 2
for P in args.P:
    L = P + N
    ids = book[1000:1000 + L + extra]
    assert len(ids) == L + extra and L % 4 == 0
    keep = N + 264
    for name in args.variants:
        try:
            torch.cuda.reset_peak_memory_stats()
            h_ref, lay_ref, dt = whole(name, ids[:L], keep)
            row = {"variant": name, "P": P, "N": N, "whole_s": dt, "whole_peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
            if P == args.P[0]:
                h2, _, _ = whole(name, ids[:L], keep)
                row["whole_twice_rel_max"] = rel(h2, h_ref).max().item()
                for i in qsa:
                    layers[i].self_attn = ref[name][i]
                try:   # the call of long_eval.py (stock masks and positions) against the direct text-model call
                    h3 = model.model(input_ids=torch.tensor(ids[:L], device=dev)[None], use_cache=False).last_hidden_state[0, -keep:]
                    row["model_call_vs_lm_call_rel_max"] = rel(h3, h_ref).max().item()
                    del h3
                except Exception as e:  # noqa: BLE001
                    row["model_call_error"] = repr(e)[:200]
                del h2
            print(json.dumps(row), flush=True)
            res["runs"].append(row)
            for Pp in [P] + ([P - 3] if P <= args.odd_max else []):
                torch.cuda.empty_cache()
                r, D = incremental(name, ids, Pp, L, h_ref, lay_ref, keep, S)
                if P == args.P[0] and Pp == P:      # closed loop: greedy decode, then one whole-sequence forward
                    G = 32
                    for i in qsa:
                        layers[i].self_attn = dec[name][i]
                    x = torch.tensor(ids[:P], device=dev)[None]
                    t0 = sync()
                    gen = D.generate(x, G)
                    r["generate_s"] = sync() - t0
                    hg, _, _ = whole(name, ids[:P] + gen[0].tolist(), G + 4)
                    want = (hg[3:3 + G] @ W.T).float().argmax(-1)      # positions P-1 .. P+G-2
                    r["generate_matches_whole_argmax"] = int((want == gen[0]).sum())
                    r["generate_text"] = tok.decode(gen[0].tolist())[:120]
                    del hg
                del D
                row = {"variant": name, **r}
                print(json.dumps(row), flush=True)
                res["runs"].append(row)
            del h_ref, lay_ref
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            res["runs"].append({"variant": name, "P": P, "error": repr(e)[:300]})
        cap.clear()
        torch.cuda.empty_cache()
        json.dump(res, open(args.out, "w"), indent=1)
print("done")
