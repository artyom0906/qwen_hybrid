"""HybridQwenAttention with the attention itself on the B200 kernels of kernels/nv/hybrid.py (forward and backward).

One softmax over raw and compressed slots, exact gradients to Q / K / V / Kc / Vc / bias; the block selection is not
differentiated.  With `k_raw == top_blocks, window = sink = 0` the layer is plain QSA (the unmodified NVIDIA kernel):
that is the teacher.  The wrapped attention module may hold float32 weights (trainable master copies): the
projections then run under bf16 autocast, the selection always runs in the precision of the stock indexer.
"""
from __future__ import annotations

import os
import sys

import torch

from .qwen import HybridQwenAttention, _rope
from .sparse import build_indices

# HFA_KERNEL_DIR: another directory holding hybrid.py + hqsa/ (e.g. kernels/nv_bw), default kernels/nv
sys.path.insert(0, os.environ.get("HFA_KERNEL_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels", "nv"))
import hybrid  # noqa: E402

SEL_CHUNK = 1024


class _Kernel(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, kc, vc, bias, sel, scale):
        out, st = hybrid.forward(q, k, v, kc, vc, sel, bias, scale)
        ctx.save_for_backward(q, k, v, kc, vc, bias)
        ctx.sel, ctx.st, ctx.scale = sel, st, scale
        return out

    @staticmethod
    def backward(ctx, g):
        q, k, v, kc, vc, bias = ctx.saved_tensors
        dq, dk, dv, dkc, dvc, db = hybrid.backward(g.contiguous(), q, k, v, kc, vc, ctx.sel, bias, ctx.scale, ctx.st)
        return dq, dk, dv, dkc, dvc, db.to(bias.dtype), None, None


class KernelAttention(HybridQwenAttention):
    def forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kwargs):
        o, cfg = self.orig, self.cfg
        B, T, _ = hidden_states.shape
        assert T % cfg.block == 0
        cos, sin = (x[:, -T:, :] for x in position_embeddings)
        hd, bf = o.head_dim, torch.bfloat16
        cast = torch.autocast("cuda", dtype=bf, enabled=o.q_proj.weight.dtype != hidden_states.dtype)
        with cast:
            q, gate = torch.chunk(o.q_proj(hidden_states).view(B, T, -1, hd * 2), 2, dim=-1)
            q = _rope(o.q_norm(q).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
            k = _rope(o.k_norm(o.k_proj(hidden_states).view(B, T, -1, hd)).transpose(1, 2), cos.unsqueeze(1),
                      sin.unsqueeze(1))
            v = o.v_proj(hidden_states).view(B, T, -1, hd).transpose(1, 2)
            if cfg.k_raw < cfg.top_blocks:
                wk, wv = self.compressor.weights(hidden_states)
                kc, vc = self.compressor.compress(k, wk), self.compressor.compress(v, wv)
            else:
                kc = vc = k.new_zeros(B, k.shape[1], 1, hd)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            scores = self.block_scores(hidden_states, cos, sin)
            ri, ci = [], []
            for a in range(0, T, SEL_CHUNK):
                b = min(a + SEL_CHUNK, T)
                r_, c_ = build_indices(scores(a, b), torch.arange(a, b, device=q.device), cfg)
                ri.append(r_), ci.append(c_)
            ri, ci = torch.cat(ri, 1), torch.cat(ci, 1)
            sels = [hybrid.prepare(ri[b].contiguous(), ci[b].contiguous(), T, T // cfg.block) for b in range(B)]
        f = lambda x, b: x[b].transpose(0, 1).to(bf).contiguous()  # noqa: E731
        out = torch.stack([_Kernel.apply(f(q, b), f(k, b), f(v, b), f(kc, b), f(vc, b), self.cmp_bias, sels[b],
                                         o.scaling) for b in range(B)])
        with cast:
            out = o.o_proj(out.reshape(B, T, -1) * torch.sigmoid(gate.reshape(B, T, -1)).to(bf))
        return out.to(hidden_states.dtype), None
