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


def rep(f, n=40):
    """n calls of f() -> all bit-identical to the first, share of calls that differ, largest relative difference."""
    first = f()
    bad, worst, t0 = 0, 0.0, time.perf_counter()
    for _ in range(n - 1):
        e, r_ = diff(first, f())
        bad += not e
        worst = max(worst, r_)
    torch.cuda.synchronize()
    return {"identical": bad == 0, "differing_calls": f"{bad}/{n - 1}", "rel": worst, "s": (time.perf_counter() - t0) / (n - 1)}, first


from fla.modules.l2norm import l2norm_fwd  # noqa: E402
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h  # noqa: E402
from fla.ops.common.chunk_o import chunk_fwd_o  # noqa: E402
from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra  # noqa: E402
from fla.ops.utils import chunk_local_cumsum  # noqa: E402
from fla.ops.utils.constant import RCP_LN2  # noqa: E402


@torch.no_grad()
def stages(m, hidden_states):
    """The stages of fla.ops.gated_delta_rule.chunk.chunk_gated_delta_rule_fwd, each repeated on fixed inputs."""
    out = {}
    B, T, _ = hidden_states.shape
    mixed = m.in_proj_qkv(hidden_states).transpose(1, 2)
    conv = FN["conv"](mixed, m.conv1d.weight.squeeze(1), m.conv1d.bias, activation=m.activation)
    q, k, v = torch.split(conv.transpose(1, 2), [m.key_dim, m.key_dim, m.value_dim], dim=-1)
    q, k = q.reshape(B, T, -1, m.head_k_dim), k.reshape(B, T, -1, m.head_k_dim)
    v = v.reshape(B, T, -1, m.head_v_dim).contiguous()
    beta = m.in_proj_b(hidden_states).sigmoid()
    g = -m.A_log.float().exp() * F.softplus(m.in_proj_a(hidden_states).float() + m.dt_bias)
    r = m.num_v_heads // m.num_k_heads
    if r > 1:
        q, k = q.repeat_interleave(r, dim=2), k.repeat_interleave(r, dim=2)
    q, k = q.contiguous(), k.contiguous()
    kw = dict(cu_seqlens=None, chunk_indices=None, chunk_size=64)

    def stage(name, f, n=40):
        try:
            out[name], y = rep(f, n)
        except Exception as e:  # noqa: BLE001
            out[name], y = {"error": repr(e)[:300]}, None
        print("  stage", name, json.dumps(out[name]), flush=True)
        return y

    qk = stage("l2norm", lambda: (l2norm_fwd(q)[0], l2norm_fwd(k)[0]))
    qn, kn = qk
    gc = stage("cumsum", lambda: chunk_local_cumsum(g, scale=RCP_LN2, **kw))
    wua = stage("intra (kkt, solve_tril, w, u)", lambda: chunk_gated_delta_rule_fwd_intra(k=kn, v=v, g=gc, beta=beta, **kw))
    w, u, A = wua
    for name, x in (("intra.w", 0), ("intra.u", 1), ("intra.A", 2)):
        stage(name, lambda x=x: chunk_gated_delta_rule_fwd_intra(k=kn, v=v, g=gc, beta=beta, **kw)[x])
    hv = stage("h (scan over chunks)", lambda: chunk_gated_delta_rule_fwd_h(
        k=kn, w=w, u=u, g=gc, initial_state=None, output_final_state=False, state_v_first=False, **kw)[:2])
    h, v_new = hv
    stage("o", lambda: chunk_fwd_o(q=qn, k=kn, v=v_new, h=h, g=gc, scale=m.head_k_dim ** -0.5, state_v_first=False, **kw))
    stage("whole kernel fp32 inputs", lambda: FN["delta"](q.float(), k.float(), v.float(), g=g, beta=beta.float(),
                                                          initial_state=None, output_final_state=False,
                                                          use_qk_l2norm_in_kernel=True)[0])
    stage("whole kernel", lambda: FN["delta"](q, k, v, g=g, beta=beta, initial_state=None, output_final_state=False,
                                              use_qk_l2norm_in_kernel=True)[0], n=40)
    return out


gdn = [i for i, l in enumerate(layers) if isinstance(getattr(l, "linear_attn", None), GDN)]
import triton  # noqa: E402

res["versions"] = {"triton": triton.__version__, "torch": torch.__version__, "fla": __import__("fla").__version__}
print(res["versions"], flush=True)
for T in Ts:
    ids = torch.tensor(all_ids[:T], device=dev)[None]
    r = res[T] = {}
    cap = {}
    hs = [layers[i].linear_attn.register_forward_pre_hook(
        lambda m, a, kw, i=i: cap.__setitem__(i, a[0] if a else kw["hidden_states"]), with_kwargs=True)
        for i in (gdn[1], gdn[len(gdn) // 2])]
    run(ids)
    for h in hs:
        h.remove()
    for i, x in cap.items():
        print(T, "layer", i, flush=True)
        r[i] = stages(layers[i].linear_attn, x)
    json.dump(res, open(out_path, "w"), indent=1)
print("done", flush=True)
