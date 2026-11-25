"""Prefix cache + differentiable tail forward for Qwen3.8-Flash-Next with plain QSA on the B200 kernels
(HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0), the list path with every slot raw).

  tm = TailModel(model)
  pre = tm.prefill(ids[:, :P])            # no grad, whole-sequence path in pieces (works at ~0.5M tokens)
  h = tm.forward(ids[:, P:], pre)         # (1, L, hidden) final hidden states of the tail, differentiable
  loss, pred = tm.ce(h, targets, weights) # chunked lm_head; backward through the tail computation

Nothing of the model is replaced: the `forward` of the sub-modules is overridden on the instances (parameter names
stay the model's own), and the layer loop of the text model is run here (no T x T masks, optional gradient
checkpointing per decoder layer).  What a `Prefix` holds, all constants, never written after prefill:

  QSA layer   K, V of the prefix [P, Hkv, 256] bf16 (RoPE'd), block index keys [1, P/4, d] fp32
  GDN layer   the last conv_kernel-1 inputs of the conv, the recurrent state (fp32)
  PLE layer   the layer input at the last `over` prefix positions (the PLE of a tail position is recomputed with
              this causal overlap, as experiments/scale_eval.py does between pieces), and the last `over` token ids

Tail step: per-token modules (embedding, hyper-connections, MoE, mixer) run on the tail alone; GDN = conv over
[cached tail | new] and the chunked delta rule in fp32 from the cached state; QSA = queries of the tail against
[prefix K/V | tail K/V] (concatenated inside the autograd function, not stored per layer), lists from
`build_indices` for positions P..P+L over all complete blocks, kernel forward and backward; dK / dV come back for
all rows, the rows of the tail are passed on.  The block selection is not differentiated (as in kernel_layer.py),
so the indexers get no gradient.  P and L must be multiples of the block (4).
"""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .core import HybridConfig
from .qwen import _rope
from .sparse import build_indices

sys.path.insert(0, os.environ.get("HFA_KERNEL_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels", "nv"))
import hybrid  # noqa: E402

SEL_CHUNK = 1024     # queries per top-k
Q_PIECE = 65536      # queries per kernel launch (lists of one piece: 65536 x ~2064 int32)
CH = 16384           # tokens per piece of the per-token modules when a call is longer than this
GDN_PIECE = 65536


def prepare(raw_idx: torch.Tensor, near: int):
    """raw_idx (n, Nr) int32, -1 = empty -> the `sel` of hybrid.forward / backward on the list path with no
    compressed entries (8 empty slots).  `near` leading slots, then padding, so that the selected blocks start at
    a multiple of 4 (one tiled load per block in the backward)."""
    n, nr = raw_idx.shape
    split = (nr + 7) // 8 * 8
    both = torch.full((n, split + 8), -1, dtype=torch.int32, device=raw_idx.device)
    both[:, :near] = raw_idx[:, :near]
    both[:, split - (nr - near):split] = raw_idx[:, near:]
    end = ((both >= 0) * torch.arange(1, split + 9, dtype=torch.int32, device=raw_idx.device)).amax(1).to(torch.int32)
    return None, (both, end.contiguous(), split), None


class _TailKernel(torch.autograd.Function):
    """out[n, H, 256] = attention of q[n] over the rows [kp | k_t] listed in sel.  kp / vp are constants."""

    @staticmethod
    def _kv(k_t, v_t, kp, vp):
        if kp is None:
            return k_t, v_t
        return torch.cat([kp, k_t]), torch.cat([vp, v_t])

    @staticmethod
    def forward(ctx, q, k_t, v_t, kp, vp, sel, scale):
        k, v = _TailKernel._kv(k_t, v_t, kp, vp)
        zero = q.new_zeros(1, k.shape[1], k.shape[2])
        out, _ = hybrid.forward(q, k, v, zero, zero, sel, q.new_zeros(q.shape[1], dtype=torch.float32), scale)
        ctx.save_for_backward(q, k_t, v_t)
        ctx.kp, ctx.vp, ctx.sel, ctx.scale = kp, vp, sel, scale
        return out

    @staticmethod
    def backward(ctx, g):
        q, k_t, v_t = ctx.saved_tensors
        k, v = _TailKernel._kv(k_t, v_t, ctx.kp, ctx.vp)
        zero, bias = q.new_zeros(1, k.shape[1], k.shape[2]), q.new_zeros(q.shape[1], dtype=torch.float32)
        _, st = hybrid.forward(q, k, v, zero, zero, ctx.sel, bias, ctx.scale)   # out_fp32 / lse are not kept per layer
        dq, dk, dv = hybrid.backward(g.contiguous(), q, k, v, zero, zero, ctx.sel, bias, ctx.scale, st)[:3]
        p = 0 if ctx.kp is None else ctx.kp.shape[0]
        return dq, dk[p:p + k_t.shape[0]].clone(), dv[p:p + k_t.shape[0]].clone(), None, None, None, None


class Prefix:
    def __init__(self, P: int):
        self.P, self.qsa, self.gdn, self.ple, self.ids = P, {}, {}, {}, None

    def nbytes(self) -> int:
        ts = [t for d in (self.qsa, self.gdn, self.ple) for v in d.values() for t in (v if isinstance(v, tuple) else (v,))]
        return sum(t.numel() * t.element_size() for t in ts)


class TailModel:
    def __init__(self, model, cfg: HybridConfig | None = None, ple_over: int = 2048):
        import transformers.models.qwen4_exp.modeling_qwen4_exp as M
        self.cfg = cfg or HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0)
        assert self.cfg.k_raw == self.cfg.top_blocks, "plain QSA only (no compressed entries)"
        self.lm, self.W = model.model.language_model, model.lm_head.weight
        self.layers = self.lm.layers
        self.fla, self.conv = M.torch_chunk_gated_delta_rule, M.causal_conv1d_fn
        self.over = ple_over
        self.pre: Prefix | None = None      # read by the overridden forwards (also when a checkpoint recomputes)
        self.saving: Prefix | None = None   # being filled
        self.qsa = [i for i, l in enumerate(self.layers) if hasattr(l, "self_attn")]
        self.gdn = [i for i, l in enumerate(self.layers) if hasattr(l, "linear_attn")]
        for i, l in enumerate(self.layers):
            l.mlp.forward = self._pieces(l.mlp.forward)
            l.attn_hyper_connection.forward = self._hyper(l.attn_hyper_connection.forward)
            l.mlp_hyper_connection.forward = self._hyper(l.mlp_hyper_connection.forward)
            if l.ple is not None:
                l.ple.forward = self._ple(i, l.ple.forward)
            if hasattr(l, "linear_attn"):
                l.linear_attn.forward = self._gdn(i, l.linear_attn)
            else:
                l.self_attn.forward = self._qsa(i, l.self_attn)

    # ---- per-token modules: in pieces when the call is long ----
    @staticmethod
    def _pieces(stock):
        def fwd(x):
            if x.shape[1] <= CH:
                return stock(x)
            return torch.cat([stock(x[:, a:a + CH]) for a in range(0, x.shape[1], CH)], 1)
        return fwd

    @staticmethod
    def _hyper(stock):
        def fwd(x):
            if x.shape[1] <= CH:
                return stock(x)
            o = [stock(x[:, a:a + CH]) for a in range(0, x.shape[1], CH)]
            return torch.cat([p[0] for p in o], 1), x, torch.cat([p[2] for p in o], 1)
        return fwd

    def _ple(self, li, stock):
        def fwd(hidden_states, input_ids, past_key_values, conv_mask=None):
            assert past_key_values is None and conv_mask is None
            ov, pre, T = self.over, self.pre, hidden_states.shape[1]
            if pre is not None:                      # tail: the cached overlap in front
                hp, ip = pre.ple[li], pre.ids
                return stock(torch.cat([hp, hidden_states], 1), torch.cat([ip, input_ids], 1), None)[:, hp.shape[1]:]
            if self.saving is not None:
                self.saving.ple[li] = hidden_states[:, -ov:].clone()
            if T <= CH:
                return stock(hidden_states, input_ids, None)
            outs = []
            for a in range(0, T, CH):
                lo = max(0, a - ov)
                outs.append(stock(hidden_states[:, lo:a + CH], input_ids[:, lo:a + CH], None)[:, a - lo:])
            return torch.cat(outs, 1)
        return fwd

    def _gdn(self, li, m):
        def fwd(hidden_states, cache_params=None, attention_mask=None, **kw):
            assert cache_params is None and attention_mask is None
            B, T, _ = hidden_states.shape
            ks, w = m.conv_kernel_size, m.conv1d.weight.squeeze(1)
            r = m.num_v_heads // m.num_k_heads
            tail, state = self.pre.gdn[li] if self.pre is not None else (None, None)
            outs = []
            for a in range(0, T, GDN_PIECE):
                h = hidden_states[:, a:a + GDN_PIECE]
                n = h.shape[1]
                mixed = m.in_proj_qkv(h).transpose(1, 2)
                z = m.in_proj_z(h).reshape(B, n, -1, m.head_v_dim)
                b_, a_ = m.in_proj_b(h), m.in_proj_a(h)
                full = mixed if tail is None else torch.cat([tail, mixed], -1)
                tail = full[:, :, -(ks - 1):].detach().clone()
                conv = self.conv(full, w, m.conv1d.bias, activation=m.activation)[:, :, -n:].transpose(1, 2)
                q, k, v = torch.split(conv, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
                q, k = q.reshape(B, n, -1, m.head_k_dim), k.reshape(B, n, -1, m.head_k_dim)
                v = v.reshape(B, n, -1, m.head_v_dim)
                g = -m.A_log.float().exp() * F.softplus(a_.float() + m.dt_bias)
                if r > 1:
                    q, k = q.repeat_interleave(r, dim=2), k.repeat_interleave(r, dim=2)
                core, state = self.fla(q.float(), k.float(), v.float(), g=g.float(), beta=b_.sigmoid().float(),
                                       initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
                core = m.norm(core.to(h.dtype).reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim))
                outs.append(m.out_proj(core.reshape(B, n, -1)))
            if self.saving is not None:
                self.saving.gdn[li] = (tail, state.detach().clone())
            return outs[0] if len(outs) == 1 else torch.cat(outs, 1)
        return fwd

    def _qsa(self, li, o):
        ix, cfg = o.indexer, self.cfg
        m, hd, d = cfg.block, o.head_dim, o.indexer.index_head_dim
        near = cfg.sink + cfg.window + m - 1

        def fwd(hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kw):
            assert past_key_values is None
            B, T, _ = hidden_states.shape
            assert B == 1 and T % m == 0
            cos, sin = (x[:, -T:, :] for x in position_embeddings)
            q, gate = torch.chunk(o.q_proj(hidden_states).view(B, T, -1, hd * 2), 2, dim=-1)
            q = _rope(o.q_norm(q).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
            k = _rope(o.k_norm(o.k_proj(hidden_states).view(B, T, -1, hd)).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
            v = o.v_proj(hidden_states).view(B, T, -1, hd).transpose(1, 2)
            bf = torch.bfloat16
            qf, kt, vt = (x[0].transpose(0, 1).to(bf).contiguous() for x in (q, k, v))     # [T, heads, 256]
            pre = self.pre
            kp, vp, kbp = pre.qsa[li] if pre is not None else (None, None, None)
            P = 0 if pre is None else pre.P
            with torch.no_grad():
                qi, key = torch.split(ix.index_qk_proj(hidden_states), [ix.index_n_heads * d, d], dim=-1)
                qi = _rope(ix.q_layernorm(qi.reshape(B, T, ix.index_n_heads, d)), cos.unsqueeze(2), sin.unsqueeze(2)).float()
                pooled = key.reshape(B, T // m, m, d).float().mean(dim=2).to(key.dtype)
                kb_new = _rope(ix.k_layernorm(pooled), cos[:, ::m], sin[:, ::m]).float()
                kb = kb_new if kbp is None else torch.cat([kbp, kb_new], 1)
                del key, pooled
            if self.saving is not None:
                self.saving.qsa[li] = (kt.detach(), vt.detach(), kb_new)
            outs = []
            for a in range(0, T, Q_PIECE):
                b = min(a + Q_PIECE, T)
                with torch.no_grad():
                    ri = []
                    for c in range(a, b, SEL_CHUNK):
                        e = min(c + SEL_CHUNK, b)
                        sc = torch.relu(torch.einsum("bthd,bnd->btnh", qi[:, c:e], kb)).sum(-1) / math.sqrt(d)
                        ri.append(build_indices(sc, torch.arange(P + c, P + e, device=sc.device), cfg)[0][0])
                        del sc
                    sel = prepare(torch.cat(ri), near)
                    del ri
                outs.append(_TailKernel.apply(qf[a:b], kt, vt, kp, vp, sel, o.scaling))
            att = outs[0] if len(outs) == 1 else torch.cat(outs)
            out = o.o_proj(att.reshape(B, T, -1) * torch.sigmoid(gate.reshape(B, T, -1)).to(bf))
            return out.to(hidden_states.dtype), None
        return fwd

    # ---- the layer loop of the text model ----
    def _run(self, ids, pos0: int, ckpt: bool, mixer: bool = True):
        lm = self.lm
        x = lm.embed_tokens(ids)
        T = ids.shape[1]
        pos = torch.arange(pos0, pos0 + T, device=ids.device).view(1, 1, -1).expand(3, ids.shape[0], -1)
        pe = lm.rotary_emb(x, pos)
        h = x.repeat(1, 1, lm.config.hc_count)
        for layer in self.layers[: lm.config.num_hidden_layers]:
            def f(h_, layer=layer):
                return layer(h_, position_embeddings=pe, attention_mask=None, conv_mask=None, past_key_values=None,
                             ple_input_ids=ids)
            h = checkpoint(f, h, use_reentrant=False) if ckpt and torch.is_grad_enabled() else f(h)
        return lm.hyper_connection_mixer(h) if mixer else None

    @torch.no_grad()
    def prefill(self, ids: torch.Tensor) -> Prefix:
        """ids (1, P) -> the prefix cache."""
        P = ids.shape[1]
        assert ids.shape[0] == 1 and P % self.cfg.block == 0
        pre = Prefix(P)
        pre.ids = ids[:, -self.over:].clone()
        self.pre, self.saving = None, pre
        try:
            self._run(ids, 0, False, mixer=False)
        finally:
            self.saving = None
        return pre

    def forward(self, ids: torch.Tensor, pre: Prefix | None = None, ckpt: bool = False) -> torch.Tensor:
        """Final hidden states (1, T, hidden) of `ids` placed after the prefix (or at position 0 without one).
        `pre` stays attached (a checkpointed backward recomputes the layers with it) until the next call."""
        self.pre, self.saving = pre, None
        return self._run(ids, 0 if pre is None else pre.P, ckpt)

    def ce(self, h: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor, backward: bool = True, chunk: int = 2048):
        """sum_t w_t CE(lm_head(h_t), target_t) / sum_t w_t with the head in chunks of positions.  h (1, L, hidden),
        targets / weights (L,).  With `backward` the gradient is pushed into the graph of h.  Returns (loss, the
        argmax token per position)."""
        hd = h.detach()[0]
        g = torch.zeros_like(hd) if backward else None
        wsum, tot, pred = weights.sum(), 0.0, []
        for a in range(0, hd.shape[0], chunk):
            with torch.enable_grad():
                x = hd[a:a + chunk].clone().requires_grad_(backward)
                lg = (x @ self.W.T).float()
                l = (F.cross_entropy(lg, targets[a:a + chunk], reduction="none") * weights[a:a + chunk]).sum() / wsum
                if backward:
                    g[a:a + chunk] = torch.autograd.grad(l, x)[0]
            tot += float(l.detach())
            pred.append(lg.argmax(-1))
            del lg, l, x
        if backward:
            h.backward(g[None])
        return tot, torch.cat(pred)


def trainable_groups(model, hyper: bool = False) -> dict:
    """name -> parameter of the dense trainable part, by group.  Not the indexers (no gradient reaches them through
    the hard top-k), experts, embeddings, n-gram tables, PLE, lm_head."""
    g = {"gdn": {}, "qsa_proj": {}, "qsa_norm": {}, "hyper": {}}
    for n, p in model.named_parameters():
        if ".linear_attn." in n:
            g["gdn"][n] = p
        elif ".self_attn." in n and ".indexer." not in n:
            g["qsa_proj" if "_proj." in n else "qsa_norm"][n] = p
        elif hyper and (".attn_hyper_connection." in n or ".mlp_hyper_connection." in n):
            g["hyper"][n] = p
    return {k: v for k, v in g.items() if v}
