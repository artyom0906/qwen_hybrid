"""Speed of the real model (Qwen3.8-Flash-Next, NVFP4 experts dequantised on the fly) on one B200 with the QSA layers
running on the forked NVIDIA kernels (kernels/nv/hybrid.py), for the stage-4 forecast.  The stock transformers
attention is unusable as a reference of speed: its indexer is a python loop over the queries (speed_model.py).

  teacher   the 12 QSA layers as plain QSA (top-512 blocks raw, window = sink = 0): the unmodified QSA kernel
  student   the hybrid layer (k_raw = 64, window 128, sink 4): the HYBRID kernel, with autograd
  rest      the same model with the attention replaced by zeros (everything that is not the QSA layers)

Per T: forward time of the three, the split of the attention time (projections / selection / kernel), a training step
of the student (KD-like loss, gradients to the attention + compressor parameters, layer-wise gradient checkpointing)
and a layer-local step of one attention layer alone.  At T = 2048 the teacher is compared with the stock model.

  python experiments/speed_model2.py text.bin out.json [T | BxT ...]
"""
import faulthandler
import functools
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "kernels", "nv"))
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
import hybrid  # noqa: E402
from flashnext.loader import load  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.qwen import HybridQwenAttention, _rope  # noqa: E402
from hybrid_attn.sparse import build_indices  # noqa: E402

PARTS = None      # dict -> synchronised time per part of the attention layers
SEL_CHUNK = 1024


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def part(name, t0):
    if PARTS is None:
        return 0.0
    t1 = sync()
    PARTS[name] = PARTS.get(name, 0.0) + t1 - t0
    return t1


def tic():
    return sync() if PARTS is not None else 0.0


class _Kernel(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, kc, vc, bias, sel, scale):
        t0 = tic()
        out, st = hybrid.forward(q, k, v, kc, vc, sel, bias, scale)
        ctx.save_for_backward(q, k, v, kc, vc, bias)
        ctx.sel, ctx.st, ctx.scale = sel, st, scale
        part("kernel_fwd", t0)
        return out

    @staticmethod
    def backward(ctx, g):
        q, k, v, kc, vc, bias = ctx.saved_tensors
        t0 = tic()
        dq, dk, dv, dkc, dvc, db = hybrid.backward(g.contiguous(), q, k, v, kc, vc, ctx.sel, bias, ctx.scale, ctx.st)
        part("kernel_bwd", t0)
        return dq, dk, dv, dkc, dvc, db.to(bias.dtype), None, None


class KernelAttention(HybridQwenAttention):
    """HybridQwenAttention with the attention itself on the B200 kernels.  Selection is not differentiated."""

    def forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kwargs):
        o, cfg = self.orig, self.cfg
        B, T, _ = hidden_states.shape
        assert T % cfg.block == 0
        cos, sin = (x[:, -T:, :] for x in position_embeddings)
        hd = o.head_dim
        t0 = tic()
        q, gate = torch.chunk(o.q_proj(hidden_states).view(B, T, -1, hd * 2), 2, dim=-1)
        q = _rope(o.q_norm(q).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
        k = _rope(o.k_norm(o.k_proj(hidden_states).view(B, T, -1, hd)).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
        v = o.v_proj(hidden_states).view(B, T, -1, hd).transpose(1, 2)
        if cfg.k_raw < cfg.top_blocks:
            wk, wv = self.compressor.weights(hidden_states)
            kc, vc = self.compressor.compress(k, wk), self.compressor.compress(v, wv)
        else:
            kc = vc = k.new_zeros(B, k.shape[1], 1, hd)
        t0 = part("proj", t0)
        with torch.no_grad():
            scores = self.block_scores(hidden_states, cos, sin)
            ri, ci = [], []
            for a in range(0, T, SEL_CHUNK):
                b = min(a + SEL_CHUNK, T)
                r_, c_ = build_indices(scores(a, b), torch.arange(a, b, device=q.device), cfg)
                ri.append(r_), ci.append(c_)
            ri, ci = torch.cat(ri, 1), torch.cat(ci, 1)
            sels = [hybrid.prepare(ri[b].contiguous(), ci[b].contiguous(), T, T // cfg.block) for b in range(B)]
        t0 = part("select", t0)
        f = lambda x, b: x[b].transpose(0, 1).contiguous()  # noqa: E731
        out = torch.stack([_Kernel.apply(f(q, b), f(k, b), f(v, b), f(kc, b), f(vc, b), self.cmp_bias, sels[b],
                                         o.scaling) for b in range(B)])
        t0 = tic()
        out = o.o_proj(out.reshape(B, T, -1) * torch.sigmoid(gate.reshape(B, T, -1)))
        part("proj", t0)
        return out, None


class ZeroAttention(nn.Module):
    def __init__(self, orig):
        super().__init__()
        self.n = orig.o_proj.out_features

    def forward(self, hidden_states, *a, **kw):
        return hidden_states.new_zeros(*hidden_states.shape[:-1], self.n), None


text_path, out_path = sys.argv[1], sys.argv[2]
faulthandler.dump_traceback_later(420, repeat=True)
SHAPES = [(int(x.split("x")[0]), int(x.split("x")[1])) if "x" in x else (1, int(x)) for x in sys.argv[3:]] or [(1, 8192)]
hybrid.compile_all()
model, tok, info = load(gpus=(0,))
dev = model.get_input_embeddings().weight.device
with open(text_path, "rb") as fh:
    all_ids = tok(fh.read().decode("utf-8", errors="ignore"), return_tensors="pt").input_ids
layers = model.model.language_model.layers
qsa = [i for i, l in enumerate(layers) if hasattr(l, "self_attn")]
stock = {i: layers[i].self_attn for i in qsa}
CFG = {"teacher": HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0),
       "student": HybridConfig(top_blocks=512, k_raw=64, window=128, sink=4)}
mods = {name: {i: KernelAttention(stock[i], c) for i in qsa} for name, c in CFG.items()}
mods["rest"] = {i: ZeroAttention(stock[i]) for i in qsa}
mods["stock"] = stock
for l in layers:
    l.gradient_checkpointing = True
    l._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=False)


def fix_routing(gate):
    """Layer-wise checkpointing recomputes a layer in the backward; the recomputation is not bit-identical, a token
    on a routing tie then goes to another expert and the checkpoint breaks.  The first call of a step stores the
    expert ids, the second (the recomputation) reuses them."""
    orig = gate.forward
    gate._idx = None

    def fwd(h):
        if not ROUTE_CACHE:
            return orig(h)
        logits = F.linear(h.reshape(-1, gate.hidden_dim), gate.weight)
        probs = torch.softmax(logits, dtype=torch.float, dim=-1)
        if gate._idx is None:
            gate._idx = probs.detach().topk(gate.top_k, dim=-1).indices
        val = probs.gather(-1, gate._idx)
        if gate.norm_topk_prob:
            val = val / val.sum(dim=-1, keepdim=True)
        return logits, val.to(logits.dtype), gate._idx

    gate.forward = fwd


ROUTE_CACHE = False
for l in layers:
    fix_routing(l.mlp.gate)
W = model.lm_head.weight
res = {"gpu": torch.cuda.get_device_name(0), "qsa_layers": qsa, "load_s": info["load_seconds"],
       "weights_gb": torch.cuda.memory_allocated() / 2 ** 30, "runs": {}}
print("tokens", all_ids.shape[1], "weights GB", res["weights_gb"], flush=True)


def use(name):
    for i in qsa:
        layers[i].self_attn = mods[name][i]


def backbone(ids):
    return model.model(input_ids=ids, use_cache=False).last_hidden_state


def fwd_time(ids):
    with torch.inference_mode():
        backbone(ids)
        t0 = sync(); backbone(ids); return sync() - t0


def fwd_parts(ids):
    """One synchronised forward -> seconds per part (attention parts, GDN, MoE)."""
    global PARTS
    PARTS, hs = {}, []

    def timer(key):
        def pre(mod, a, kw):
            mod._t0 = sync()

        def post(mod, a, kw, out):
            PARTS[key] = PARTS.get(key, 0.0) + sync() - mod._t0
        return pre, post

    for l in layers:
        for key, m in (("gdn", getattr(l, "linear_attn", None)), ("moe", l.mlp), ("attn", getattr(l, "self_attn", None))):
            if m is not None:
                pre, post = timer(key)
                hs += [m.register_forward_pre_hook(pre, with_kwargs=True), m.register_forward_hook(post, with_kwargs=True)]
    with torch.inference_mode():
        t0 = sync(); backbone(ids); PARTS["total"] = sync() - t0
    for h in hs:
        h.remove()
    p, PARTS = PARTS, None
    return p


def rel(a, b):
    return ((a.float() - b.float()).square().mean().sqrt() / b.float().square().mean().sqrt()).item()


def stage(r, name, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        r[name + "_error"] = repr(e)[:400]
        import traceback
        traceback.print_exc()
    torch.cuda.empty_cache()
    print(name, json.dumps({k: v for k, v in r.items() if k.startswith(name)}), flush=True)
    json.dump(res, open(out_path, "w"), indent=1)


# --- the kernel teacher against the stock model (T = 2048: the stock indexer is a python loop) -----------------------
chk = res["check_2048"] = {}


def check():
    ids = all_ids[:, :2048].to(dev)
    with torch.inference_mode():
        use("stock")
        io, hs = {}, []
        for i in qsa:
            hs.append(stock[i].register_forward_hook(
                lambda m, a, kw, out, i=i: io.__setitem__(i, (a, kw, out[0])), with_kwargs=True))
        h0 = backbone(ids)
        for h in hs:
            h.remove()
        for name in ("teacher", "student"):
            chk[f"check_layer_{name}_rel_rms"] = [rel(mods[name][i](*io[i][0], **io[i][1])[0], io[i][2]) for i in qsa]
        del io
        use("teacher"); chk["check_teacher_vs_stock_rel_rms"] = rel(backbone(ids), h0)
        use("student"); chk["check_student_init_vs_stock_rel_rms"] = rel(backbone(ids), h0)


stage(chk, "check", check)

for B, T in SHAPES:
    r = res["runs"][f"{B}x{T}"] = {"B": B, "T": T}
    ids = all_ids[:, : B * T].view(B, T).to(dev)
    n = B * T

    def forward_all(names=("rest", "student")):
        for name in names:
            print("forward", name, B, T, flush=True)
            use(name)
            torch.cuda.reset_peak_memory_stats()
            s = fwd_time(ids)
            r[f"fwd_{name}_s"], r[f"fwd_{name}_tok_s"] = s, n / s
            r[f"fwd_{name}_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
            r[f"fwd_{name}_parts"] = fwd_parts(ids)

    if B > 1:
        continue

    def local_step():
        """One student attention layer alone on its real input: forward + backward (the layer-local distillation)."""
        global PARTS
        use("student")
        mid = qsa[len(qsa) // 2]
        cap = {}
        h = layers[mid].self_attn.register_forward_pre_hook(lambda m, a, kw: cap.update(a=a, kw=kw), with_kwargs=True)
        with torch.no_grad():
            backbone(ids)
        h.remove()
        mod = layers[mid].self_attn
        ps = [p for p in mod.parameters()]
        for p in ps:
            p.requires_grad_(True)
        x = cap["a"][0].detach()
        rest, kw = cap["a"][1:], cap["kw"]
        tgt = torch.randn_like(x)
        try:
            for rep in range(3):
                if rep == 2:
                    PARTS = {}
                t0 = sync()
                loss = (mod(x, *rest, **kw)[0].float() - tgt.float()).square().mean()
                t1 = sync()
                loss.backward()
                t2 = sync()
                for p in ps:
                    p.grad = None
                if rep == 1:
                    r["local_fwd_s"], r["local_bwd_s"], r["local_step_s"] = t1 - t0, t2 - t1, t2 - t0
            r["local_parts"] = PARTS
        finally:
            PARTS = None
            for p in ps:
                p.requires_grad_(False)


    def full_step():
        """Student step through the whole model: KD-like loss, gradients to the attention parameters."""
        global PARTS
        global ROUTE_CACHE
        ROUTE_CACHE = True
        use("student")
        ps = [p for i in qsa for p in mods["student"][i].parameters()]
        pos = torch.randperm(T - 1, device=dev)[:2048]
        for p in ps:
            p.requires_grad_(True)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        try:
            for rep in range(3):
                if rep == 2:
                    PARTS = {}
                for l in layers:
                    l.mlp.gate._idx = None
                t0 = sync()
                h = backbone(ids)
                loss = F.cross_entropy((h[0, pos] @ W.T).float(), all_ids[0, (pos + 1).cpu()].to(dev))
                t1 = sync()
                loss.backward()
                t2 = sync()
                gn = sum(float(p.grad.float().square().sum()) for p in ps if p.grad is not None) ** 0.5
                for p in ps:
                    p.grad = None
                del h, loss
                if rep == 1:
                    r["step_fwd_s"], r["step_bwd_s"], r["step_s"] = t1 - t0, t2 - t1, t2 - t0
                    r["step_tok_s"], r["step_grad_norm"] = T / (t2 - t0), gn
                    r["step_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
            r["step_parts"] = PARTS
        finally:
            PARTS = None
            model.eval()
            ROUTE_CACHE = False
            for p in ps:
                p.requires_grad_(False)
                p.grad = None

    stage(r, "step", full_step)
    del ids
    torch.cuda.empty_cache()
for B, T in SHAPES:
    r = res["runs"][f"{B}x{T}"]
    ids = all_ids[:, : B * T].view(B, T).to(dev)
    n = B * T
    pass
print(json.dumps(res, indent=1))
