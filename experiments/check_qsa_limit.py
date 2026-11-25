"""Layer-level check on the real model: the hybrid layer in the QSA limit against the stock QSA layer on the very
same inputs (captured with hooks), for every QSA layer; also the selection masks and a stock-vs-stock noise floor."""
import os
import sys

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.expanduser("~/src/neuaral-research"))
from flashnext.loader import load  # noqa: E402
from hybrid_attn import HybridConfig, select_blocks  # noqa: E402
from hybrid_attn.qwen import HybridQwenAttention  # noqa: E402

T = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
model, tok, _ = load()
dev = model.get_input_embeddings().weight.device
with open(os.path.expanduser("~/src/qfa/qfa_model/data/enwik9"), "rb") as f:
    f.seek(400_000_000)
    ids = tok(f.read(T * 8).decode("utf-8", errors="ignore"), return_tensors="pt").input_ids[:, :T].to(dev)
print("attn impl:", model.config.text_config._attn_implementation, flush=True)
cap = {}


def pre(i):
    def hook(mod, a, kw):
        cap[i] = (a, kw)
    return hook


def post(i):
    def hook(mod, a, kw, out):
        a, kw = cap[i]
        cap[i] = (a[0].cpu(), {**kw, 'position_embeddings': kw.get('position_embeddings', a[1] if len(a) > 1 else None)}, out[0].float().cpu())
    return hook


layers = model.model.language_model.layers
hs = []
for i, l in enumerate(layers):
    if hasattr(l, "self_attn"):
        hs += [l.self_attn.register_forward_pre_hook(pre(i), with_kwargs=True),
               l.self_attn.register_forward_hook(post(i), with_kwargs=True)]
with torch.inference_mode():
    lg1 = model(input_ids=ids, use_cache=False).logits[0].cpu().float()
    cap = dict(cap)
    for h_ in hs:
        h_.remove()
    lg2 = model(input_ids=ids, use_cache=False).logits[0].cpu().float()
    print(f"stock vs stock: max|dlogit| {(lg1 - lg2).abs().max():.4g}  top1 agree "
          f"{(lg1.argmax(-1) == lg2.argmax(-1)).float().mean():.4f}", flush=True)
    cfg = HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0, q_chunk=256)
    for i, (h, kw, out) in cap.items():
        torch.cuda.empty_cache()
        mod = layers[i].self_attn
        hyb = HybridQwenAttention(mod, cfg)
        d = mod.k_proj.weight.device
        h, ref = h.to(d), out.to(d)
        pe, am = tuple(x.to(d) for x in kw["position_embeddings"]), kw["attention_mask"].to(d)
        mine = hyb(h, pe, am)[0].float()
        rel = lambda x, y: ((x - y).norm() / y.norm()).item()  # noqa: E731
        # selection masks
        stock_mask = mod.indexer(h, pe, am, None)
        stock_sel = (stock_mask == 0) if stock_mask.is_floating_point() else stock_mask
        stock_sel = stock_sel[0, 0] & torch.ones(T, T, dtype=torch.bool, device=h.device).tril()
        cos, sin = pe
        sc = hyb.block_scores(h, cos[:, -T:], sin[:, -T:])
        diff = 0
        for s in range(0, T, 256):
            t = torch.arange(s, min(s + 256, T), device=h.device)
            raw, _, ws = select_blocks(sc(s, s + len(t)), t, cfg)
            m = raw[0].repeat_interleave(4, -1)
            m = torch.nn.functional.pad(m, (0, T - m.shape[-1]))
            pos = torch.arange(T, device=h.device)
            m |= (pos[None] >= ws[:, None]) & (pos[None] <= t[:, None])
            diff += (m != stock_sel[s:s + len(t)]).sum().item()
        print(f"layer {i:2d}: hybrid-vs-stock rel {rel(mine, ref):.4g} | "
              f"mask mismatches {diff} of {stock_sel.sum().item()} selected", flush=True)
