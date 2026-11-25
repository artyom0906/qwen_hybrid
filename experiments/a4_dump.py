"""Real inputs of the routed experts for experiments/a4_kernel_check.py: mlp input, routing of a few layers on one
prompt (stock W4A16 forward of the flashnext model), plus the stock (W4A16) expert output.

  python experiments/a4_dump.py --out runs/long/a4_dump.pt [--layers 0 5 11 23 35 47] [--tokens 192]
"""
import argparse
import os
import sys

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--layers", type=int, nargs="+", default=[0, 5, 11, 23, 35, 47])
ap.add_argument("--tokens", type=int, default=192)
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
with open(os.path.join(ROOT, "runs/long/book.txt"), encoding="utf-8-sig") as fh:
    ids = tok(fh.read()[5000:20000], add_special_tokens=False).input_ids[:args.tokens]
cap = {li: {} for li in args.layers}
hooks = []
for li in args.layers:
    hooks.append(layers[li].mlp.gate.register_forward_hook(
        lambda m, a, o, li=li: cap[li].update(idx=o[2].detach().cpu(), w=o[1].detach().cpu())))
    hooks.append(layers[li].mlp.experts.register_forward_hook(
        lambda m, a, o, li=li: cap[li].update(x=a[0].detach().cpu(), w4a16=o.detach().cpu())))
with torch.inference_mode():
    model(input_ids=torch.tensor(ids, device=dev)[None], use_cache=False)
for h in hooks:
    h.remove()
for li, c in cap.items():
    print(li, {k: (tuple(v.shape), str(v.dtype)) for k, v in c.items()}, "x rms", float(c["x"].float().pow(2).mean().sqrt()),
          "max", float(c["x"].float().abs().max()), flush=True)
torch.save(cap, args.out)
print("done", flush=True)
