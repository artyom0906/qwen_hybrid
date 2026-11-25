"""The hybrid layer on top of a stock Qwen attention module.

  * `Qwen4ExpTextAttention` (the 12 QSA layers of Qwen3.8-Flash-Next): the layer's own, already trained QSA
    indexer is used as is.
  * `Qwen3_5MoeAttention` (the small GQA student of qfa/kd_autoresearch): there is no indexer, a fresh
    `BlockIndexer` of the same form is added and trained with `indexer_aux` (KL to the dense attention mass).

Q/K/V/O projections, norms and the output gate are the original modules (shared, not copied); the new parameters
are the compressor, the compressed-entry bias and, for the small model, the indexer.  Full-sequence forward only:
no KV cache, no padding (plain causal mask) -- enough for teacher-forced evaluation and distillation.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .core import HybridConfig, WindowCompressor, candidates, hybrid_attention


def _rope(x, cos, sin):
    """x (..., D), cos/sin broadcastable (..., R): rotate the first R dims (as transformers' apply_rotary_pos_emb)."""
    r = cos.shape[-1]
    xr, xn = x[..., :r], x[..., r:]
    rot = torch.cat((-xr[..., r // 2:], xr[..., : r // 2]), dim=-1)
    return torch.cat([xr * cos.to(x.dtype) + rot * sin.to(x.dtype), xn], dim=-1)


class BlockIndexer(nn.Module):
    """Same form and attribute names as transformers' Qwen4ExpTextQSAIndexer (multi-head query, one key head,
    keys mean-pooled per block, score = sum_h relu(q_h . k) / sqrt(d))."""

    def __init__(self, hidden: int, block: int, n_heads: int = 4, head_dim: int = 64, eps: float = 1e-6):
        super().__init__()
        self.index_n_heads, self.index_kv_heads, self.index_head_dim, self.compress_ratio = n_heads, 1, head_dim, block
        self.index_qk_proj = nn.Linear(hidden, (n_heads + 1) * head_dim, bias=False)
        self.q_layernorm = nn.RMSNorm(head_dim, eps=eps)
        self.k_layernorm = nn.RMSNorm(head_dim, eps=eps)


class HybridQwenAttention(nn.Module):
    def __init__(self, orig: nn.Module, cfg: HybridConfig, indexer_aux: bool = False):
        super().__init__()
        self.orig, self.cfg, self.indexer_aux = orig, cfg, indexer_aux
        p = orig.k_proj.weight
        hidden, hd = orig.k_proj.in_features, orig.head_dim
        self.n_kv, self.n_heads = orig.k_proj.out_features // hd, orig.o_proj.in_features // hd
        if hasattr(orig, "indexer"):
            self.indexer = None  # the stock one, reached through self.orig
        else:
            self.indexer = BlockIndexer(hidden, cfg.block).to(p.device, p.dtype)
        ix = self._ix
        assert ix.compress_ratio == cfg.block and ix.index_kv_heads == 1
        self.compressor = WindowCompressor(hidden, self.n_kv, cfg).to(p.device, p.dtype)
        bias = math.log(cfg.block) if cfg.cmp_bias_init is None else cfg.cmp_bias_init
        self.cmp_bias = nn.Parameter(torch.full((self.n_heads,), bias, device=p.device, dtype=p.dtype))
        self.stats: dict | None = None   # set to {} to collect attention mass per source on the next forward
        self.aux_loss = None             # indexer KL of the last forward (indexer_aux and training only)
        # False = run the original full attention (the "FA first" phase); the indexer can still be trained then.
        self.register_buffer("hybrid_on", torch.tensor(True))
        # indexer_aux == "self": the indexer sees detached hidden states and its KL is back-propagated right here
        # (its graph touches the indexer only), so a foreign training loop needs no extra loss term.
        self.aux_value = None

    @property
    def _ix(self):
        return self.indexer if self.indexer is not None else self.orig.indexer

    def hybrid_parameters(self):
        return [*self.compressor.parameters(), self.cmp_bias, *(self.indexer.parameters() if self.indexer else [])]

    def block_scores(self, hidden_states, cos, sin):
        """The indexer's scores for every (query, block) at once: callable (a, b) -> (B, b - a, NB) float32.
        Same arithmetic as Qwen4ExpTextQSAIndexer.forward for an unpadded causal sequence, where the blocks of
        every query are [m*j, m*j + m)."""
        ix = self._ix
        B, T, _ = hidden_states.shape
        m, d = ix.compress_ratio, ix.index_head_dim
        nb = T // m
        assert d >= cos.shape[-1], "indexer head narrower than the rotary section"
        q, key = torch.split(ix.index_qk_proj(hidden_states), [ix.index_n_heads * d, d], dim=-1)
        q = _rope(ix.q_layernorm(q.reshape(B, T, ix.index_n_heads, d)), cos.unsqueeze(2), sin.unsqueeze(2))
        pooled = key[:, : nb * m].reshape(B, nb, m, d).float().mean(dim=2).to(key.dtype)
        kb = _rope(ix.k_layernorm(pooled), cos[:, : nb * m: m], sin[:, : nb * m: m]).float()  # (B, NB, d)
        q = q.float()

        def scores(a, b):
            s = torch.einsum("bthd,bnd->btnh", q[:, a:b], kb)
            return torch.relu(s).sum(-1) / math.sqrt(d)

        return scores

    def _indexer_kl(self, q, k, scores):
        """KL(dense attention mass per candidate block, head-averaged || softmax of the indexer scores)."""
        B, H, T, D = q.shape
        m = self.cfg.block
        nb = T // m
        t = torch.arange(T, device=q.device)
        cand, _ = candidates(t, nb, self.cfg)
        with torch.no_grad():
            lg = torch.matmul(q.reshape(B, self.n_kv, -1, T, D), k.transpose(-1, -2).unsqueeze(2)) * self.orig.scaling
            lg = lg.float().masked_fill(t[None] > t[:, None], -math.inf)
            mass = torch.softmax(lg, -1).mean(dim=(1, 2))[..., : nb * m].reshape(B, T, nb, m).sum(-1)
            mass = mass.masked_fill(~cand, 0)
            tot = mass.sum(-1, keepdim=True)
            tgt = mass / tot.clamp_min(1e-9)
        logq = torch.log_softmax(scores(0, T).masked_fill(~cand, -math.inf), -1)
        kl = (tgt * (torch.log(tgt.clamp_min(1e-9)) - logq.masked_fill(~cand, 0))).sum(-1)   # (B, T)
        has = cand.any(-1)
        return kl[:, has].mean() if has.any() else kl.sum() * 0

    def _aux(self, q, k, scores, self_aux):
        loss = self._indexer_kl(q.detach(), k.detach(), scores)
        self.aux_value = loss.detach()
        if self_aux:
            loss.float().backward()
        else:
            self.aux_loss = loss

    def forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kwargs):
        if past_key_values is not None:
            raise NotImplementedError("hybrid layer: full-sequence forward only, call the model with use_cache=False")
        o, cfg = self.orig, self.cfg
        B, T, _ = hidden_states.shape
        cos, sin = (x[:, -T:, :] for x in position_embeddings)
        hd = o.head_dim
        want_aux = bool(self.indexer_aux) and self.training and torch.is_grad_enabled()
        self_aux = self.indexer_aux == "self"
        ix_in = hidden_states.detach() if self_aux else hidden_states
        if not bool(self.hybrid_on):
            if want_aux:
                with torch.no_grad():
                    q = o.q_norm(torch.chunk(o.q_proj(hidden_states).view(B, T, -1, hd * 2), 2, dim=-1)[0])
                    k = o.k_norm(o.k_proj(hidden_states).view(B, T, -1, hd))
                    q = _rope(q.transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
                    k = _rope(k.transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
                self._aux(q, k, self.block_scores(ix_in, cos, sin), self_aux)
            return o(hidden_states, position_embeddings, attention_mask=attention_mask, **kwargs)
        q, gate = torch.chunk(o.q_proj(hidden_states).view(B, T, -1, hd * 2), 2, dim=-1)
        q = o.q_norm(q).transpose(1, 2)
        k = o.k_norm(o.k_proj(hidden_states).view(B, T, -1, hd)).transpose(1, 2)
        v = o.v_proj(hidden_states).view(B, T, -1, hd).transpose(1, 2)
        q, k = _rope(q, cos.unsqueeze(1), sin.unsqueeze(1)), _rope(k, cos.unsqueeze(1), sin.unsqueeze(1))

        wk, wv = self.compressor.weights(hidden_states)
        kc, vc = self.compressor.compress(k, wk), self.compressor.compress(v, wv)
        scores = self.block_scores(ix_in, cos, sin)
        self.aux_loss = None
        if want_aux:
            self._aux(q, k, scores, self_aux)
        out = hybrid_attention(q, k, v, kc, vc, scores, cfg, self.cmp_bias, o.scaling, self.stats)
        out = out.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate.reshape(B, T, -1))
        return o.o_proj(out), None


def _layers(model):
    m = model.model
    return (m.language_model if hasattr(m, "language_model") else m).layers


def install(model, cfg: HybridConfig, layers=None, indexer_aux: bool = False) -> list[HybridQwenAttention]:
    """Swap the hybrid layer into every full-attention layer (or the given layer indices) of a Qwen HF model.
    Re-installing keeps the original attention underneath and replaces the hybrid parameters with fresh ones."""
    done = []
    for i, layer in enumerate(_layers(model)):
        if hasattr(layer, "self_attn") and (layers is None or i in layers):
            orig = layer.self_attn.orig if isinstance(layer.self_attn, HybridQwenAttention) else layer.self_attn
            layer.self_attn = HybridQwenAttention(orig, cfg, indexer_aux)
            done.append(layer.self_attn)
    return done


def uninstall(model):
    for layer in _layers(model):
        if isinstance(getattr(layer, "self_attn", None), HybridQwenAttention):
            layer.self_attn = layer.self_attn.orig
