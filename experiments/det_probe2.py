"""Second pass: which step inside the GDN layer.  Where the run-to-run non-determinism of the forward pass comes from (one B200, teacher = plain QSA on the kernel).

  A  two identical forwards: relative difference of the output of every decoder layer (rms and per-token median)
  B  every module of the model is re-run twice on the very input it has just received (inside its forward hook):
     the modules whose output is not bit-identical, innermost ones only, grouped by class
  C  A again under torch.use_deterministic_algorithms / cudnn.deterministic (warnings name the offending ops)

  python experiments/det_probe.py runs/long/det.json [T ...]
"""
import json
import os
import sys
import warnings

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
from flashnext.loader import NGramTable, load  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.kernel_layer import KernelAttention  # noqa: E402

out_path = sys.argv[1]
Ts = [int(x) for x in sys.argv[2:]] or [32768]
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
with open("runs/speed/text.bin", "rb") as fh:
    all_ids = tok(fh.read().decode("utf-8", errors="ignore"), add_special_tokens=False).input_ids
names = {m: n for n, m in model.named_modules()}
res = {}


def tensors(o):
    if torch.is_tensor(o):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from tensors(v)
    elif isinstance(o, (tuple, list)):
        for v in o:
            yield from tensors(v)


def diff(a, b):
    """-> bit-identical, relative rms difference (over all tensors of the two outputs)."""
    eq, num, den = True, 0.0, 0.0
    for x, y in zip(tensors(a), tensors(b)):
        if x.shape != y.shape:
            return False, float("inf")
        if not torch.equal(x, y):
            eq = False
            xf, yf = x.float().nan_to_num(0, 0, 0), y.float().nan_to_num(0, 0, 0)
            num += (xf - yf).square().sum().item()
            den += xf.square().sum().item()
    return eq, (num / den) ** 0.5 if den else 0.0


@torch.no_grad()
def run(ids, hook_layers=None):
    hs = []
    if hook_layers is not None:
        for i, l in enumerate(layers):
            hs.append(l.register_forward_hook(lambda m, a, o, i=i: hook_layers(i, next(tensors(o))[0])))
    try:
        return model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    finally:
        for h in hs:
            h.remove()


def stage_a(ids):
    keep, div = {}, {}

    def first(i, h):
        keep[i] = h.clone()

    def second(i, h):
        d = (h.float() - keep[i].float()).square().sum(-1).sqrt() / keep[i].float().square().sum(-1).sqrt()
        div[i] = {"rms": ((h.float() - keep[i].float()).square().sum() / keep[i].float().square().sum()).sqrt().item(),
                  "median_tok": d.median().item(), "equal": bool(torch.equal(h, keep.pop(i)))}

    h1 = run(ids, first)
    h2 = run(ids, second)
    eq, rel = diff(h1, h2)
    return {"final_equal": eq, "final_rel": rel, "layers": div}


import inspect  # noqa: E402
import time  # noqa: E402

import torch.nn.functional as F  # noqa: E402
import transformers.models.qwen4_exp.modeling_qwen4_exp as M  # noqa: E402

GDN = M.Qwen4ExpTextGatedDeltaNet


def impl(f):
    try:
        i = inspect.getclosurevars(f).nonlocals.get("implementation")
        return f"{i.__module__}.{i.__name__}" if i is not None else "?"
    except Exception as e:  # noqa: BLE001
        return repr(e)[:100]


FN = {"conv": M.causal_conv1d_fn, "delta": M.torch_chunk_gated_delta_rule}
TORCH = {k: inspect.unwrap(f) for k, f in FN.items()}
res["implementation"] = {k: impl(f) for k, f in FN.items()}
res["torch_fallback"] = {k: f"{f.__module__}.{f.__name__}" for k, f in TORCH.items()}
res["gdn_class_attrs"] = [k for k in vars(GDN) if "conv" in k or "delta" in k or "kernel" in k]
print(json.dumps({k: res[k] for k in ("implementation", "torch_fallback", "gdn_class_attrs")}), flush=True)


def rep(f, n=3):
    """n calls of f() -> all bit-identical, the largest relative difference to the first, seconds per call."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = [f() for _ in range(n)]
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n
    d = [diff(outs[0], o) for o in outs[1:]]
    return {"identical": all(e for e, _ in d), "rel": max(r for _, r in d), "s": dt}, outs[0]


@torch.no_grad()
def steps(m, hidden_states):
    """The forward of the GDN layer (no cache, no padding), every step repeated on the same input."""
    out = {}
    B, T, _ = hidden_states.shape
    out["in_proj_qkv"], mixed = rep(lambda: m.in_proj_qkv(hidden_states).transpose(1, 2))
    z = m.in_proj_z(hidden_states).reshape(B, T, -1, m.head_v_dim)
    b, a = m.in_proj_b(hidden_states), m.in_proj_a(hidden_states)
    w = m.conv1d.weight.squeeze(1)
    out["conv"], conv = rep(lambda: FN["conv"](mixed, w, m.conv1d.bias, activation=m.activation))
    out["conv_torch"], conv_t = rep(lambda: TORCH["conv"](mixed, w, m.conv1d.bias, activation=m.activation))
    out["conv_vs_torch_rel"] = diff(conv_t, conv)[1]
    q, k, v = torch.split(conv.transpose(1, 2), [m.key_dim, m.key_dim, m.value_dim], dim=-1)
    q, k = q.reshape(B, T, -1, m.head_k_dim), k.reshape(B, T, -1, m.head_k_dim)
    v = v.reshape(B, T, -1, m.head_v_dim)
    beta = b.sigmoid()
    g = -m.A_log.float().exp() * F.softplus(a.float() + m.dt_bias)
    r = m.num_v_heads // m.num_k_heads
    if r > 1:
        q, k = q.repeat_interleave(r, dim=2), k.repeat_interleave(r, dim=2)
    kw = dict(g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True)
    out["delta"], core = rep(lambda: FN["delta"](q, k, v, **kw)[0])
    try:
        out["delta_torch"], core_t = rep(lambda: TORCH["delta"](q, k, v, **kw)[0])
        out["delta_vs_torch_rel"] = diff(core_t, core)[1]
        out["delta_torch_fp32"], core_f = rep(lambda: TORCH["delta"](q.float(), k.float(), v.float(), g=g.float(),
                                                                    beta=beta.float(), initial_state=None,
                                                                    output_final_state=False,
                                                                    use_qk_l2norm_in_kernel=True)[0], n=2)
        out["delta_vs_torch_fp32_rel"] = diff(core_f, core.float())[1]
    except Exception as e:  # noqa: BLE001
        out["delta_torch_error"] = repr(e)[:300]
    out["norm"], y = rep(lambda: m.norm(core.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)))
    out["out_proj"], y = rep(lambda: m.out_proj(y.reshape(B, T, -1)))
    out["dtypes"] = {"hidden": str(hidden_states.dtype), "q": str(q.dtype), "g": str(g.dtype), "beta": str(beta.dtype),
                     "core": str(core.dtype)}
    return out


def timed_a(ids):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = stage_a(ids)
    torch.cuda.synchronize()
    lay = r.pop("layers")
    r.update(s_per_forward=(time.perf_counter() - t0) / 2, layers_identical=sum(v["equal"] for v in lay.values()),
             first_layer_differing=next((i for i, v in lay.items() if not v["equal"]), None),
             layer_rms={i: lay[i]["rms"] for i in (0, 3, 23, 47)})
    return r


gdn = [i for i, l in enumerate(layers) if isinstance(getattr(l, "linear_attn", None), GDN)]
for T in Ts:
    ids = torch.tensor(all_ids[:T], device=dev)[None]
    r = res[T] = {"steps": {}, "whole_model": {}}
    cap = {}
    hs = [layers[i].linear_attn.register_forward_pre_hook(
        lambda m, a, kw, i=i: cap.__setitem__(i, a[0] if a else kw["hidden_states"]), with_kwargs=True)
        for i in (gdn[0], gdn[1], gdn[len(gdn) // 2])]
    run(ids)
    for h in hs:
        h.remove()
    for i, x in cap.items():
        r["steps"][i] = steps(layers[i].linear_attn, x)
        print(T, "layer", i, json.dumps(r["steps"][i]), flush=True)
    del cap
    torch.cuda.empty_cache()
    for name, patch in (("default", {}), ("conv_torch", {"conv": 1}), ("delta_torch", {"delta": 1}),
                        ("both_torch", {"conv": 1, "delta": 1})):
        M.causal_conv1d_fn = TORCH["conv"] if "conv" in patch else FN["conv"]
        M.torch_chunk_gated_delta_rule = TORCH["delta"] if "delta" in patch else FN["delta"]
        try:
            r["whole_model"][name] = timed_a(ids)
        except Exception as e:  # noqa: BLE001
            r["whole_model"][name] = {"error": repr(e)[:300]}
        print(T, "whole model", name, json.dumps(r["whole_model"][name]), flush=True)
        torch.cuda.empty_cache()
    M.causal_conv1d_fn, M.torch_chunk_gated_delta_rule = FN["conv"], FN["delta"]
    json.dump(res, open(out_path, "w"), indent=1)
print("done", flush=True)
