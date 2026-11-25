"""Hybrid QSA + CSA attention: the model-agnostic reference (dense, O(T^2), full-sequence, no KV cache).

What one query at position t attends to, under a single softmax:

  raw tokens        sink            [0, sink)
                    window + tail   [win_start(t), t],  win_start(t) = max(0, floor_m(t + 1 - window))
                    top k_raw selected blocks, as their m original tokens each
  compressed        the other (K_B - k_raw) selected blocks, one entry per block

Blocks are the indexer's blocks, [m*j, m*j + m).  Candidates for selection are the blocks that lie entirely between
the sink and the window, `m*j >= sink` and `m*(j+1) <= win_start(t)`; the indexer score ranks them, the best K_B are
selected, the best k_raw of those are read raw.  So

  k_raw = K_B, window = 0, sink = 0   is exactly QSA (top blocks raw + the incomplete tail block)
  k_raw = 0                           is CSA (compressed entries + a raw window)

Compressed entry j is a softmax-weighted sum of the K (resp. V) of tokens [m*(j-1), m*(j+1)) -- its own block and,
with `overlap`, the block before it.  It carries a logit bias, initialised to log(m): an entry stands for m tokens,
and sum_i exp(q.k_i) ~= m * exp(q.mean(k)).  With zero weight logits and no overlap the entry is the block mean, and
a block whose tokens are identical is then reproduced exactly (tests/test_core.py).

Entry j is only ever read by queries with win_start(t) >= m*(j+1), so the layer is causal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class HybridConfig:
    block: int = 4              # m: tokens per indexer block / compressed entry
    top_blocks: int = 512       # K_B
    k_raw: int = 64             # of the K_B selected blocks, how many are read as original tokens
    window: int = 128           # recent raw tokens (rounded up to a block boundary)
    sink: int = 4               # raw tokens at the start of the sequence, always visible; multiple of `block`
    overlap: bool = True        # compressed entry also sees the previous block
    overlap_init: float = -4.0  # initial logit offset of the previous block's tokens (-inf: plain block mean)
    cmp_bias_init: float | None = None  # logit bias of a compressed entry; None -> log(block)
    q_chunk: int = 512          # queries per chunk in the dense reference

    def __post_init__(self):
        assert self.sink % self.block == 0 and 0 <= self.k_raw <= self.top_blocks


class WindowCompressor(nn.Module):
    """Softmax-weighted pooling of K and V over [previous block | own block], separate weights for K and V per KV
    head.  The weight logits are a zero-initialised linear map of `feat`, so at init the weights do not depend on
    the content: uniform over the own block, down-weighted by exp(overlap_init) on the previous one."""

    def __init__(self, feat_dim: int, n_kv_heads: int, cfg: HybridConfig):
        super().__init__()
        self.m, self.overlap, self.n_kv = cfg.block, cfg.overlap, n_kv_heads
        self.proj = nn.Linear(feat_dim, 4 * n_kv_heads, bias=False)  # (K|V) x (own|prev) x head
        nn.init.zeros_(self.proj.weight)
        self.overlap_bias = nn.Parameter(torch.full((2, n_kv_heads), float(cfg.overlap_init)))

    def weights(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """feat (B, T, F) -> (w_k, w_v), each (B, Hkv, NB, W) float32 (float64 for float64 input), W = m or 2m, summing to 1 over W."""
        B, T, _ = feat.shape
        m, nb = self.m, T // self.m
        lg = self.proj(feat[:, : nb * m]).to(_wide(feat.dtype)).view(B, nb, m, 2, 2, self.n_kv)  # [.., kv, role, head]
        logits = lg[:, :, :, :, 0]                                                # own: (B, NB, m, 2, Hkv)
        if self.overlap:
            prev = lg[:, :, :, :, 1] + self.overlap_bias.to(lg.dtype)
            prev = torch.cat([prev.new_full((B, 1, m, 2, self.n_kv), -math.inf), prev[:, :-1]], dim=1)
            logits = torch.cat([prev, logits], dim=2)                             # (B, NB, 2m, 2, Hkv)
        w = torch.softmax(logits, dim=2).permute(3, 0, 4, 1, 2)                   # (2, B, Hkv, NB, W)
        return w[0], w[1]

    def compress(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """x (B, Hkv, T, D), w (B, Hkv, NB, W) -> (B, Hkv, NB, D) in x.dtype."""
        B, H, _, D = x.shape
        m, nb = self.m, w.shape[2]
        xb = x[:, :, : nb * m].to(w.dtype).view(B, H, nb, m, D)
        if self.overlap:
            xb = torch.cat([torch.cat([xb.new_zeros(B, H, 1, m, D), xb[:, :, :-1]], dim=2), xb], dim=3)
        return (w.unsqueeze(-1) * xb).sum(3).to(x.dtype)


def _wide(dtype):
    """Softmax / pooling precision: float32, or float64 when the inputs already are (tests)."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def window_start(t: torch.Tensor, cfg: HybridConfig) -> torch.Tensor:
    return (torch.div(t + 1 - cfg.window, cfg.block, rounding_mode="floor") * cfg.block).clamp_(min=0)


def candidates(t: torch.Tensor, nb: int, cfg: HybridConfig):
    """Blocks a query at position t may select: (Tq, NB) bool, and win_start (Tq,)."""
    ws = window_start(t, cfg)
    blk = torch.arange(nb, device=t.device)
    return (blk * cfg.block >= cfg.sink) & ((blk[None] + 1) * cfg.block <= ws[:, None]), ws


def select_blocks(scores: torch.Tensor, t: torch.Tensor, cfg: HybridConfig):
    """scores (B, Tq, NB) indexer scores of every block for queries at absolute positions t (Tq,).
    Returns bool masks raw_sel, cmp_sel (B, Tq, NB) and win_start (Tq,)."""
    cand, ws = candidates(t, scores.shape[-1], cfg)
    s = scores.to(_wide(scores.dtype)).masked_fill(~cand, -math.inf)
    top = s.topk(min(cfg.top_blocks, s.shape[-1]), dim=-1)
    valid = top.values > -math.inf
    kr = cfg.k_raw
    raw_sel = torch.zeros_like(s, dtype=torch.bool).scatter_(-1, top.indices[..., :kr], valid[..., :kr])
    cmp_sel = torch.zeros_like(s, dtype=torch.bool).scatter_(-1, top.indices[..., kr:], valid[..., kr:])
    return raw_sel, cmp_sel, ws


def hybrid_attention(q, k, v, kc, vc, scores, cfg: HybridConfig, cmp_bias, scaling: float, stats: dict | None = None):
    """Dense reference.

    q (B, H, T, D); k, v (B, Hkv, T, D); kc, vc (B, Hkv, NB, D) compressed entries; H % Hkv == 0 (GQA).
    scores: (B, T, NB) tensor, or callable (a, b) -> (B, b - a, NB) for the queries [a, b).
    cmp_bias: (H,) logit bias of compressed entries.  Returns (B, H, T, D).
    If `stats` is a dict it receives the attention mass per source, averaged over batch, heads and queries.
    """
    B, H, T, D = q.shape
    hkv, nb, m = k.shape[1], kc.shape[2], cfg.block
    rep = H // hkv
    kt, kct = k.transpose(-1, -2).unsqueeze(2), kc.transpose(-1, -2).unsqueeze(2)  # (B, Hkv, 1, D, T|NB)
    v5, vc5 = v.unsqueeze(2), vc.unsqueeze(2)
    pos = torch.arange(T, device=q.device)
    bias = cmp_bias.to(q.dtype).view(1, hkv, rep, 1, 1)
    out = []
    acc = torch.zeros(4, dtype=torch.float64, device=q.device) if stats is not None else None
    for a in range(0, T, cfg.q_chunk):
        b = min(a + cfg.q_chunk, T)
        t = pos[a:b]
        sc = scores(a, b) if callable(scores) else scores[:, a:b]
        raw_sel, cmp_sel, ws = select_blocks(sc, t, cfg)
        causal = pos[None] <= t[:, None]
        near = causal & ((pos[None] >= ws[:, None]) | (pos[None] < cfg.sink))      # (Tq, T)
        far = torch.zeros(B, b - a, T, dtype=torch.bool, device=q.device)
        far[..., : nb * m] = raw_sel.repeat_interleave(m, dim=-1)
        raw_ok = (near[None] | far)[:, None, None]                                 # (B, 1, 1, Tq, T)
        qc = q[:, :, a:b].reshape(B, hkv, rep, b - a, D)
        fdt = _wide(q.dtype)
        neg = torch.finfo(fdt).min
        lr = (torch.matmul(qc, kt) * scaling).to(fdt).masked_fill(~raw_ok, neg)
        lc = (torch.matmul(qc, kct) * scaling + bias).to(fdt).masked_fill(~cmp_sel[:, None, None], neg)
        p = torch.softmax(torch.cat([lr, lc], dim=-1), dim=-1)
        pr, pc = p[..., :T].to(q.dtype), p[..., T:].to(q.dtype)
        out.append((torch.matmul(pr, v5) + torch.matmul(pc, vc5)).reshape(B, H, b - a, D))
        if acc is not None:
            pf = p[..., :T]
            acc += torch.stack([
                pf.masked_fill(~(near & (pos[None] < cfg.sink))[None, None, None], 0).sum(),
                pf.masked_fill(~(near & (pos[None] >= cfg.sink))[None, None, None], 0).sum(),
                pf.masked_fill(~far[:, None, None], 0).sum(),
                p[..., T:].sum(),
            ]).double()
    if acc is not None:
        acc = (acc / (B * H * T)).tolist()
        stats.update(mass_sink=acc[0], mass_window=acc[1], mass_raw_blocks=acc[2], mass_compressed=acc[3])
    return torch.cat(out, dim=2)


def hbm_bytes(T: int, cfg: HybridConfig, n_kv_heads: int, head_dim: int, bytes_per_el: float = 2.0) -> dict:
    """KV bytes of one layer for a context of T tokens: what QSA keeps in HBM (all raw K and V) against the hybrid
    (compressed K and V for every block + raw sink, window and tail), and the raw tokens fetched per decoded token
    from the host tier."""
    per_tok = 2 * n_kv_heads * head_dim * bytes_per_el
    near = min(T, cfg.sink + cfg.window + cfg.block - 1)
    hybrid = (T // cfg.block + near) * per_tok
    return {"qsa": T * per_tok, "hybrid": hybrid, "ratio": T * per_tok / hybrid,
            "host_tier": T * per_tok if cfg.k_raw else 0, "fetch_tokens_per_step": cfg.k_raw * cfg.block}
