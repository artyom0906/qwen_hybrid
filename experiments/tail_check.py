"""Checks of hybrid_attn/tail.py before any training (one B200):

  k  the kernel with fewer queries than key rows, forward and backward, against sparse.gathered_attention (fp32)
  a  prefill(P) + tail forward(L) against ONE stock whole-sequence forward over P + L (KernelAttention teacher,
     fp32 GDN): KL / top-1 of the next-token distributions on the tail; also the forward of tail.py without a prefix
  b  the prefix is not modified: tail A, tail B, tail A again (each with backward) -> the same loss and gradient
  c  gradients finite and non-zero per group; loss change under a perturbation of one tensor against grad . d
  d  cost at --big-p / --L: prefill time, tail forward + backward time, peak memory, with and without checkpointing

  python experiments/tail_check.py --out runs/ft/check.json
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--data", default=os.path.expanduser("~/kd/data/tokens"))
ap.add_argument("--P", type=int, default=98304)
ap.add_argument("--L", type=int, default=32768)
ap.add_argument("--big-p", type=int, default=491520)
ap.add_argument("--skip", default="", help="letters of the checks to skip")
args = ap.parse_args()

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.sparse import build_indices, gathered_attention  # noqa: E402
from hybrid_attn.tail import TailModel, _TailKernel, prepare, trainable_groups  # noqa: E402

res = {"args": vars(args)}
dev = torch.device("cuda:0")
TCFG = HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0)


def emit(key, val):
    res[key] = val
    print(key, json.dumps(val), flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def relerr(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


# ---- k: kernel, n queries over R > n rows ----
if "k" not in args.skip:
    torch.manual_seed(0)
    n, Pk, H, HKV, D = 512, 8192, 24, 2, 256
    bf = torch.bfloat16
    q = torch.randn(n, H, D, device=dev).to(bf).requires_grad_()
    kt, vt = (torch.randn(n, HKV, D, device=dev).to(bf).requires_grad_() for _ in range(2))
    kp, vp = (torch.randn(Pk, HKV, D, device=dev).to(bf) for _ in range(2))
    sc = torch.rand(1, n, (Pk + n) // 4, device=dev)
    ri = build_indices(sc, torch.arange(Pk, Pk + n, device=dev), TCFG)[0]
    G = torch.randn(n, H, D, device=dev)
    out = _TailKernel.apply(q, kt, vt, kp, vp, prepare(ri[0], 3), D ** -0.5)
    (out.float() * G).sum().backward()
    q2, kt2, vt2 = (x.detach().float().requires_grad_() for x in (q, kt, vt))
    k2, v2 = torch.cat([kp.float(), kt2]), torch.cat([vp.float(), vt2])
    f = lambda x: x.transpose(0, 1)[None]  # noqa: E731
    ref = gathered_attention(f(q2), f(k2), f(v2), k2.new_zeros(1, HKV, 1, D), k2.new_zeros(1, HKV, 1, D), ri,
                             ri.new_zeros(1, n, 0), torch.zeros(H, device=dev), D ** -0.5)[0].transpose(0, 1)
    (ref * G).sum().backward()
    emit("kernel_n_lt_R", {"queries": n, "rows": Pk + n, "live_slots_mean": (ri >= 0).sum(-1).float().mean().item(),
                           "out_rel": relerr(out, ref), "dq_rel": relerr(q.grad, q2.grad),
                           "dk_tail_rel": relerr(kt.grad, kt2.grad), "dv_tail_rel": relerr(vt.grad, vt2.grad)})
    del q, kt, vt, kp, vp, sc, ri, G, out, ref, q2, kt2, vt2, k2, v2
    torch.cuda.empty_cache()

import transformers.models.qwen4_exp.modeling_qwen4_exp as M  # noqa: E402
from flashnext.loader import NGramTable, load  # noqa: E402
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
for p in model.parameters():
    p.requires_grad_(False)
lm = model.model.language_model
layers = lm.layers
W = model.lm_head.weight
shards = [np.load(f, mmap_mode="r") for f in sorted(glob.glob(os.path.join(args.data, "shard_*.npy")))]


def web(shard, row, n):
    x = np.asarray(shards[shard][row: row + (n + 2047) // 2048]).reshape(-1)[:n]
    return torch.from_numpy(x.astype(np.int64))[None].to(dev)


def dist_cmp(h, h_ref):
    kl, top, rel, n = 0.0, 0.0, 0.0, h.shape[0]
    for a in range(0, n, 2048):
        lp, lq = (h_ref[a:a + 2048] @ W.T).float().log_softmax(-1), (h[a:a + 2048] @ W.T).float().log_softmax(-1)
        kl += (lp.exp() * (lp - lq)).sum(-1).sum().item()
        top += (lp.argmax(-1) == lq.argmax(-1)).float().sum().item()
        rel += ((h[a:a + 2048].float() - h_ref[a:a + 2048].float()).norm(dim=-1) / h_ref[a:a + 2048].float().norm(dim=-1)).sum().item()
    return {"kl_mean": kl / n, "top1_agree": top / n, "hidden_rel_mean": rel / n}


P, L = args.P, args.L
ids = web(0, 0, P + L)
idsB = web(1, 512, L)
h_ref = None
if "a" not in args.skip:
    stock = {i: l.self_attn for i, l in enumerate(layers) if hasattr(l, "self_attn")}
    for i, s in stock.items():
        layers[i].self_attn = KernelAttention(s, TCFG)
    torch.cuda.reset_peak_memory_stats()
    t0 = sync()
    with torch.no_grad():
        h_ref = lm(input_ids=ids, attention_mask={"indexed_attention": None, "linear_attention": None},
                   use_cache=False).last_hidden_state[0, P:].clone()
    emit("stock_whole", {"T": P + L, "s": sync() - t0, "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30})
    for i, s in stock.items():
        layers[i].self_attn = s
    torch.cuda.empty_cache()

tm = TailModel(model)
groups = trainable_groups(model, hyper=True)
params = [p for g in groups.values() for p in g.values()]
emit("trainable_elements", {k: sum(p.numel() for p in g.values()) for k, g in groups.items()})


def targets(x):
    t = torch.cat([x[0, 1:], x[0, :1]])
    w = torch.ones(x.shape[1], device=dev)
    w[-1] = 0
    return t, w


def step(pre, x, ckpt, grad=True):
    """forward (+ backward) of one tail -> loss, seconds, peak GB"""
    for p in params:
        p.grad = None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = sync()
    with torch.set_grad_enabled(grad):
        h = tm.forward(x, pre, ckpt=ckpt)
        t1 = sync()
        loss, _ = tm.ce(h, *targets(x), backward=grad)
    del h
    return loss, {"fwd_s": t1 - t0, "total_s": sync() - t0, "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30}


def safe_step(pre, x, ckpt):
    """step, or (None, {"oom": ...}) with the memory released (the retry must not run inside the except block:
    the exception keeps the frames, and with them the graph, alive)."""
    import gc
    msg = None
    try:
        return step(pre, x, ckpt)
    except torch.OutOfMemoryError as e:
        msg = str(e)[:160]
    for p in params:
        p.grad = None
    gc.collect()
    torch.cuda.empty_cache()
    return None, {"oom": msg}


def try_step(pre, x):
    out = {}
    for ckpt in (False, True):
        loss, st = safe_step(pre, x, ckpt)
        out["ckpt" if ckpt else "plain"] = {"loss": loss, **st}
    return out


if "a" not in args.skip:
    torch.cuda.reset_peak_memory_stats()
    t0 = sync()
    pre = tm.prefill(ids[:, :P])
    r = {"P": P, "L": L, "prefill_s": sync() - t0, "prefill_peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
         "prefix_cache_gb": pre.nbytes() / 2 ** 30}
    with torch.no_grad():
        t0 = sync()
        h = tm.forward(ids[:, P:], pre)[0]
        r["tail_fwd_s"] = sync() - t0
        r["tail_vs_stock_whole"] = dist_cmp(h, h_ref)
        hw = tm.forward(ids, None)[0, P:]
        r["own_whole_vs_stock_whole"] = dist_cmp(hw, h_ref)
        r["tail_vs_own_whole"] = dist_cmp(h, hw)
        del h, hw
    emit("a_equivalence", r)
    del h_ref
else:
    pre = tm.prefill(ids[:, :P])

for p in params:
    p.requires_grad_(True)
if "b" not in args.skip:
    r = {}
    ck = False
    lossA, st = safe_step(pre, ids[:, P:], ck)
    if lossA is None:
        r["plain_backward"] = st
        ck = True
        lossA, st = step(pre, ids[:, P:], ck)
    gA = {n: p.grad.clone() for g in groups.values() for n, p in g.items()}
    r["ckpt"], r["A"], r["cost_A"] = ck, lossA, st
    r["grad_norm_by_group"] = {k: torch.stack([p.grad.float().norm() for p in g.values()]).norm().item() for k, g in groups.items()}
    r["grad_finite"] = all(bool(torch.isfinite(p.grad).all()) for p in params)
    r["tensors_with_zero_grad"] = [n for g in groups.values() for n, p in g.items() if float(p.grad.float().abs().max()) == 0][:20]
    r["B"], _ = step(pre, idsB, ck)
    r["A_again"], _ = step(pre, ids[:, P:], ck)
    r["A_identical"] = r["A"] == r["A_again"]
    r["grad_A_max_abs_diff"] = max(float((p.grad.float() - gA[n].float()).abs().max()) for g in groups.values() for n, p in g.items())
    den = sum(float(gA[n].float().pow(2).sum()) for n in gA)
    r["grad_A_rel_l2_diff"] = (sum(float((p.grad.float() - gA[n].float()).pow(2).sum()) for g in groups.values() for n, p in g.items()) / den) ** 0.5
    g1 = {n: p.grad.clone() for g in groups.values() for n, p in g.items()}
    step(pre, idsB, ck)
    step(pre, ids[:, P:], ck)
    r["grad_A_third_vs_second_rel_l2"] = (sum(float((p.grad.float() - g1[n].float()).pow(2).sum()) for g in groups.values() for n, p in g.items()) / den) ** 0.5
    del g1
    if not ck:   # the checkpointed backward gives the same gradient?
        _, st2 = step(pre, ids[:, P:], True)
        num = sum(float((p.grad.float() - gA[n].float()).pow(2).sum()) for g in groups.values() for n, p in g.items())
        den = sum(float(gA[n].float().pow(2).sum()) for n in gA)
        r["ckpt_grad_rel_diff"], r["cost_A_ckpt"] = (num / den) ** 0.5, st2
    emit("b_cache_untouched_c_grads", r)
    del gA
del pre
for p in params:
    p.grad = None
torch.cuda.empty_cache()

if "c" not in args.skip:   # finite differences at a small size
    Ps, Ls = 8192, 2048
    pre = tm.prefill(ids[:, :Ps])
    xs = ids[:, Ps:Ps + Ls]
    loss0, _ = step(pre, xs, True)   # plain backward does not fit at any length (see the report)
    r = {"P": Ps, "L": Ls, "loss": loss0, "tests": []}
    names = [n for n in groups["gdn"] if ".layers.20." in n and "out_proj" in n] + \
            [n for n in groups["qsa_proj"] if ".layers.7." in n and ("k_proj" in n or "q_proj" in n)] + \
            [n for n in groups["gdn"] if ".layers.2." in n and "in_proj_qkv" in n]
    allp = {n: p for g in groups.values() for n, p in g.items()}
    grads = {n: allp[n].grad.float().clone() for n in names}
    gen = torch.Generator(device=dev).manual_seed(1)
    for n in names:
        p = allp[n]
        w0 = p.data.clone()
        sgn = torch.randint(0, 2, w0.shape, generator=gen, device=dev).to(w0.dtype) * 2 - 1
        # a direction along the gradient sign has a predictable first-order effect; a random one mostly cancels
        for kind, dirn in (("grad_sign", torch.sign(grads[n]).to(w0.dtype)), ("random_sign", sgn)):
            for rel in (0.01, 0.03):
                d = dirn * w0.abs() * rel
                vals = []
                for s in (1, -1):
                    p.data.copy_(w0 + s * d)
                    eff = (p.data.float() - w0.float())            # what bf16 really moved
                    vals.append((step(pre, xs, False, grad=False)[0], (grads[n] * eff).sum().item()))
                p.data.copy_(w0)
                r["tests"].append({"tensor": n.split("layers.")[1], "dir": kind, "rel": rel,
                                   "measured": (vals[0][0] - vals[1][0]) / 2, "predicted": (vals[0][1] - vals[1][1]) / 2})
    emit("c_finite_difference", r)
    del pre, grads
    torch.cuda.empty_cache()

if "d" not in args.skip:
    Pb = args.big_p
    big = web(2, 0, Pb + L)
    torch.cuda.reset_peak_memory_stats()
    t0 = sync()
    pre = tm.prefill(big[:, :Pb])
    r = {"P": Pb, "L": L, "prefill_s": sync() - t0, "prefill_peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
         "prefix_cache_gb": pre.nbytes() / 2 ** 30, "allocated_after_prefill_gb": torch.cuda.memory_allocated() / 2 ** 30}
    emit("d_cost_prefill", r)
    r = try_step(pre, big[:, Pb:])
    r["no_grad_fwd"] = step(pre, big[:, Pb:], False, grad=False)[1]
    emit("d_cost_tail", r)
print("done")
