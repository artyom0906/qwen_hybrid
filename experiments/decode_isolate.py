"""Where the difference between token-by-token decoding and the whole-sequence forward comes from
(experiments/decode_check.py measures ~10 % in the final hidden states): each side on its own.

  (a) layer   inside ONE whole-sequence forward (KernelAttention), every QSA layer's real input is also run through
              DecodeAttention on its own -- prefill P' tokens, then one token at a time -- and its outputs are
              compared with the outputs of the kernel layer at the same positions.  Same inputs on both sides, so
              this is the error of the incremental layer alone.
  (b) replay  the QSA layers are replaced by a module that returns the recorded whole-sequence outputs, the rest of
              the model runs with the stock cache (prefill P, then single steps): the difference to the
              whole-sequence hidden states is then the stock cache path alone (GDN recurrent step against the
              chunked rule, conv / n-gram / PLE states).  Per GDN layer the relative difference of its output.
  (c) length  two whole-sequence forwards (no cache at all) over T - 132 and T tokens, common positions compared.
  (d) time    seconds per sub-module of the decoder layers during single steps.

  python experiments/decode_isolate.py --ckpt runs/distill/d0p1B/ckpt.pt --out runs/long/decode_iso.json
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
ap.add_argument("--variants", nargs="+", default=["teacher", "student"])
ap.add_argument("--replay-max", type=int, default=32768, help="largest P for the replay test (b)")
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
from types import SimpleNamespace  # noqa: E402


def rel(a, b):
    return ((a.float() - b.float()).norm(dim=-1) / b.float().norm(dim=-1))


def stat(r):
    return {"mean": r.mean().item(), "max": r.max().item()}


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def logits_cmp(h, h_ref):
    lp, lq = (h_ref @ W.T).float().log_softmax(-1), (h @ W.T).float().log_softmax(-1)
    return {"rel": stat(rel(h, h_ref)), "kl_mean": (lp.exp() * (lp - lq)).sum(-1).mean().item(),
            "top1_agree": (lp.argmax(-1) == lq.argmax(-1)).float().mean().item()}


class Replay(torch.nn.Module):
    def __init__(self, out):
        super().__init__()
        self.out, self.n = out, 0

    def forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kw):
        T = hidden_states.shape[1]
        y = self.out[:, self.n:self.n + T]
        self.n += T
        return y, None


def gdn_of(i):
    return layers[i].linear_attn


gdn = [i for i in range(len(layers)) if hasattr(layers[i], "linear_attn")]
res = {"args": vars(args), "runs": []}
N = args.N
for P in args.P:
    L = P + N
    ids = book[1000:1000 + L + 64]
    x = torch.tensor(ids, device=dev)[None]
    for name in args.variants:
        row = {"variant": name, "P": P, "layer": {}}
        full = P <= args.replay_max and name == args.variants[-1]
        qout, gout, hooks = {}, {}, []

        def layer_hook(i):
            def f(mod, a, kw, out):
                hs, (cos, sin) = a[0], a[1]
                cos, sin = cos[:, -hs.shape[1]:], sin[:, -hs.shape[1]:]
                y_ref = out[0]
                r = {}
                for Pp in (P, P - 3):
                    cache = SimpleNamespace(layers={mod.orig.layer_idx: SimpleNamespace()})
                    d = dec[name][i]
                    y0 = d(hs[:, :Pp], (cos[:, :Pp], sin[:, :Pp]), past_key_values=cache)[0]
                    ys = torch.cat([d(hs[:, t:t + 1], (cos[:, t:t + 1], sin[:, t:t + 1]), past_key_values=cache)[0]
                                    for t in range(Pp, L)], 1)
                    r[Pp] = {"prefill_last256": stat(rel(y0[0, -256:], y_ref[0, Pp - 256:Pp])),
                             "steps": stat(rel(ys[0], y_ref[0, Pp:]))}
                    del y0, ys, cache
                row["layer"][i] = r
                if full:
                    qout[i] = y_ref.clone()
            return f

        def gdn_hook(i, store, only_steps):
            def f(mod, a, out):
                if not only_steps:
                    store[i] = out[0, -N:].float()
                elif out.shape[1] == 1:
                    store.setdefault(i, []).append(out[0].float())
            return f

        try:
            for i in qsa:
                layers[i].self_attn = ref[name][i]
                hooks.append(ref[name][i].register_forward_hook(layer_hook(i), with_kwargs=True))
            if full:
                hooks += [gdn_of(i).register_forward_hook(gdn_hook(i, gout, False)) for i in gdn]
            with torch.no_grad():
                h_ref = lm(input_ids=x[:, :L], attention_mask=dict(MASKS), use_cache=False).last_hidden_state[0].clone()
            for hk in hooks:
                hk.remove()
            a_ = [row["layer"][i][P]["steps"]["mean"] for i in qsa]
            b_ = [row["layer"][i][P - 3]["steps"]["mean"] for i in qsa]
            row["layer_steps_rel_mean_by_layer"] = [round(v, 5) for v in a_]
            row["layer_steps_rel_max"] = max(row["layer"][i][Pp]["steps"]["max"] for i in qsa for Pp in (P, P - 3))
            row["layer_steps_rel_mean_P-3_by_layer"] = [round(v, 5) for v in b_]
            row["layer_prefill_rel_max"] = {Pp: max(row["layer"][i][Pp]["prefill_last256"]["max"] for i in qsa) for Pp in (P, P - 3)}
            del row["layer"]
            if full:
                # (b) replay
                for i in qsa:
                    layers[i].self_attn = Replay(qout[i])
                gs = {}
                hooks = [gdn_of(i).register_forward_hook(gdn_hook(i, gs, True)) for i in gdn]
                D = Decoder(model)
                hp = D.prefill(x[:, :P])[0]
                row["replay_prefill_last256"] = logits_cmp(hp[-256:], h_ref[P - 256:P])
                out = torch.stack([D.feed(x[:, t:t + 1])[0, 0] for t in range(P, L)])
                row["replay_steps"] = logits_cmp(out, h_ref[P:L])
                row["replay_first_step_rel"] = rel(out[:1], h_ref[P:P + 1]).item()
                row["replay_gdn_out_rel_mean_by_layer"] = [round(rel(torch.cat(gs[i]), gout[i]).mean().item(), 5) for i in gdn]
                for hk in hooks:
                    hk.remove()
                del D, hp, out, gs
                # the same with the whole-sequence path used for all of it (no cache): must be exactly 0
                for i in qsa:
                    layers[i].self_attn = Replay(qout[i])
                with torch.no_grad():
                    h2 = lm(input_ids=x[:, :L], attention_mask=dict(MASKS), use_cache=False).last_hidden_state[0]
                row["replay_whole_rel_max"] = rel(h2, h_ref).max().item()
                del h2
                # (c) another length, no cache, the real layers
                for i in qsa:
                    layers[i].self_attn = ref[name][i]
                T2 = L - 132
                with torch.no_grad():
                    h2 = lm(input_ids=x[:, :T2], attention_mask=dict(MASKS), use_cache=False).last_hidden_state[0]
                r = rel(h2, h_ref[:T2])
                row["length_T-132_vs_T"] = {"first_differing_pos": int((r > 0).nonzero()[0]) if bool((r > 0).any()) else -1,
                                            "T2": T2, "rel_last60": stat(r[-60:]), "rel_before": stat(r[-316:-60]),
                                            "logits_last256": logits_cmp(h2[-256:], h_ref[T2 - 256:T2])}
                del h2
                # (d) time per sub-module during steps (student decode layers)
                tm, t0 = {}, {}
                hooks = []
                for i in qsa:
                    layers[i].self_attn = dec[name][i]
                for li, layer in enumerate(layers):
                    for cn, child in layer.named_children():
                        key = cn

                        def pre(mod, a, key=key, li=li):
                            t0[(li, key)] = sync()

                        def post(mod, a, out, key=key, li=li):
                            tm[key] = tm.get(key, 0.0) + sync() - t0[(li, key)]
                        hooks += [child.register_forward_pre_hook(pre), child.register_forward_hook(post)]
                D = Decoder(model)
                D.prefill(x[:, :P])
                for t in range(P, P + 8):
                    D.feed(x[:, t:t + 1])
                tm.clear()
                ta = sync()
                for t in range(P + 8, P + 40):
                    D.feed(x[:, t:t + 1])
                tot = (sync() - ta) / 32 * 1e3
                for hk in hooks:
                    hk.remove()
                row["ms_per_step_by_module"] = {"total": tot, **{k: round(v / 32 * 1e3, 2) for k, v in tm.items()},
                                                "outside_layer_children": round(tot - sum(tm.values()) / 32 * 1e3, 2)}
                del D
            del h_ref
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            row["error"] = repr(e)[:300]
            for hk in hooks:
                hk.remove()
        qout.clear(), gout.clear()
        torch.cuda.empty_cache()
        print(json.dumps(row), flush=True)
        res["runs"].append(row)
        json.dump(res, open(args.out, "w"), indent=1)
print("done")
