"""The layer-local training step of distill_local.py on the real model with a given kernel directory
(HFA_KERNEL_DIR, default kernels/nv): per QSA layer the loss, the time of the student's forward + backward, and
fingerprints of every gradient (norm and a projection on a fixed random vector) to compare two kernel builds.

The student layer runs inside the teacher's forward hook (nothing is stored between layers), the GDN in fp32
(deterministic), no T x T masks.

  HFA_KERNEL_DIR=kernels/nv_bw python experiments/bw_model_check.py --ckpt runs/distill/d0p1B/ckpt.pt --out x.json --T 32768 131072
"""
import argparse
import copy
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--data", default=os.path.expanduser("~/kd/data/tokens"))
ap.add_argument("--T", type=int, nargs="+", default=[32768, 131072])
args = ap.parse_args()

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
import transformers.models.qwen4_exp.modeling_qwen4_exp as M  # noqa: E402
from flashnext.loader import NGramTable, load  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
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
M.create_causal_mask = lambda **kw: None
M.create_recurrent_attention_mask = lambda **kw: None
layers = model.model.language_model.layers
qsa = [i for i, l in enumerate(layers) if hasattr(l, "self_attn")]
stock = {i: layers[i].self_attn for i in qsa}
ck = torch.load(args.ckpt, map_location=dev)
teacher = {i: KernelAttention(stock[i], HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0)) for i in qsa}
student = {}
for i in qsa:
    ix = stock[i].indexer
    del stock[i].indexer
    own = copy.deepcopy(stock[i]).float()
    stock[i].indexer = ix
    own.indexer = ix
    s = KernelAttention(own, HybridConfig(top_blocks=512, k_raw=ck["args"]["k_raw"], window=128, sink=4))
    s.compressor.float()
    s.cmp_bias.data = s.cmp_bias.data.float()
    missing, unexpected = s.load_state_dict(ck["student"][i], strict=False)
    assert not unexpected and all(k.startswith("orig.indexer.") for k in missing)
    student[i] = s
del ck
for p in model.parameters():
    p.requires_grad_(False)
params = {}
for i in qsa:
    ps = {f"hyb{j}": p for j, p in enumerate(student[i].hybrid_parameters())}
    for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
        for j, p in enumerate(getattr(student[i].orig, n).parameters()):
            ps[f"{n}{j}"] = p
    for p in ps.values():
        p.requires_grad_(True)
    params[i] = ps
for i in qsa:
    layers[i].self_attn = teacher[i]

files = sorted(glob.glob(os.path.join(args.data, "shard_*.npy")))
shard = np.load(files[-1], mmap_mode="r")
res = {"impl": os.environ.get("HFA_KERNEL_DIR", "kernels/nv"), "runs": {}}
REC = {}


def step(i, a, kw, y):
    out = {}
    for rep in range(2):                                   # the second repetition is the timed one
        for p in params[i].values():
            p.grad = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.enable_grad():
            s = student[i](*a, **kw)[0]
            yy = y.float()
            loss = (s.float() - yy).square().mean() / yy.square().mean()
            loss.backward()
        torch.cuda.synchronize()
        out["s"] = time.perf_counter() - t0
        out["loss"] = loss.item()
        del s, loss
    g = torch.Generator(device=dev).manual_seed(4321)
    out["grad"] = {}
    for n, p in params[i].items():
        r = torch.randn(p.numel(), generator=g, device=dev, dtype=torch.float32)
        gr = p.grad.reshape(-1).float()
        out["grad"][n] = {"norm": gr.norm().item(), "proj": (gr * r).sum().item(), "finite": bool(torch.isfinite(gr).all())}
        p.grad = None
        del r, gr
    return out


hooks = [teacher[i].register_forward_hook(lambda m, a, kw, o, i=i: REC.__setitem__(i, step(i, a, kw, o[0])), with_kwargs=True)
         for i in qsa]
for T in args.T:
    r = res["runs"][T] = {}
    try:
        ids = torch.from_numpy(np.asarray(shard[: T // shard.shape[1]]).reshape(-1).astype(np.int64))[None].to(dev)
        assert ids.shape[1] == T
        REC.clear()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            model.model(input_ids=ids, use_cache=False)
        r["layers"] = {i: REC[i] for i in qsa}
        r["step_s"] = sum(REC[i]["s"] for i in qsa)
        r["loss_mean"] = sum(REC[i]["loss"] for i in qsa) / len(qsa)
        r["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        r["error"] = repr(e)[:300]
    print(T, {k: v for k, v in r.items() if k != "layers"}, flush=True)
    json.dump(res, open(args.out, "w"), indent=1)
print("done", flush=True)
