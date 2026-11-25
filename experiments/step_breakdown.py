"""The layer-local training step of distill_local.py on the real model with a given kernel directory
(HFA_KERNEL_DIR, default kernels/nv), split into parts (indexer scores, top-k and list building, prepare, kernel
forward, kernel backward, the rest), and the student's real index lists of a few layers saved for the kernel
benches (runs/long/lists/T<T>_L<layer>.pt).  Per QSA layer the loss, the time of the student's forward + backward, and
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
import hybrid_attn.kernel_layer as KLm  # noqa: E402
from hybrid_attn.kernel_layer import KernelAttention  # noqa: E402

TIM, CAP = {}, {}


def timed(name, fn):
    def w(*a, **k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = fn(*a, **k)
        torch.cuda.synchronize()
        TIM[name] = TIM.get(name, 0.0) + time.perf_counter() - t
        return r
    return w


_prep, _bs = KLm.hybrid.prepare, KernelAttention.block_scores


def prep(ri, ci, *a, **k):
    CAP["ri"], CAP["ci"] = ri, ci
    return timed("prepare", _prep)(ri, ci, *a, **k)


def bs(self, h, cos, sin):
    return timed("scores", timed("scores_setup", _bs)(self, h, cos, sin))


KLm.build_indices = timed("topk_lists", KLm.build_indices)
KLm.hybrid.prepare = prep
KLm.hybrid.forward = timed("kernel_fwd", KLm.hybrid.forward)
KLm.hybrid.backward = timed("kernel_bwd", KLm.hybrid.backward)
KernelAttention.block_scores = bs
SAVE = {3, 23, 47}
os.makedirs("runs/long/lists", exist_ok=True)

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
    out = {"teacher_parts": dict(TIM)}                     # the teacher layer's own forward, since the last reset
    for rep in range(2):                                   # the second repetition is the timed one
        TIM.clear()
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
        out["parts"] = dict(TIM)
        del s, loss
    if i in SAVE:
        T_ = CAP["ri"].shape[0]
        torch.save({"ri": CAP["ri"].int().cpu(), "ci": CAP["ci"].int().cpu()}, f"runs/long/lists/T{T_}_L{i}.pt")
    TIM.clear()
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
        keys = sorted({k for i in qsa for k in REC[i]["parts"]})
        r["parts_s"] = {k: sum(REC[i]["parts"].get(k, 0.0) for i in qsa) for k in keys}
        r["parts_s"]["rest"] = r["step_s"] - sum(r["parts_s"].values())
        r["teacher_parts_s"] = {k: sum(REC[i]["teacher_parts"].get(k, 0.0) for i in qsa) for k in keys}
        r["loss_mean"] = sum(REC[i]["loss"] for i in qsa) / len(qsa)
        r["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        r["error"] = repr(e)[:300]
    print(T, {k: v for k, v in r.items() if k != "layers"}, flush=True)
    json.dump(res, open(args.out, "w"), indent=1)
print("done", flush=True)
