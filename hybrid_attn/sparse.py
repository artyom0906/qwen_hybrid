"""The same layer as core.hybrid_attention, in the form a kernel implements: every query reads an explicit, fixed
length list of raw tokens and of compressed entries.  Cost O(T * (Nr + Nc)) instead of O(T^2).

  Nr = sink + window + block - 1 + block * k_raw      raw slots per query   (-1 = empty)
  Nc = K_B - k_raw                                    compressed slots      (-1 = empty)

`gathered_attention` is the torch reference of the kernel contract (forward; backward through autograd):

  O[b,h,t] = sum_j P_j V[b,g(h),raw_idx[b,t,j]] + sum_j P'_j Vc[b,g(h),cmp_idx[b,t,j]]
  (P, P') = softmax over the non-empty slots of
            scale * Q[b,h,t].K[b,g(h),raw_idx[b,t,j]]   and   scale * Q[b,h,t].Kc[b,g(h),cmp_idx[b,t,j]] + bias[h]

with g(h) = h // (H / Hkv) the KV head of query head h.
"""
from __future__ import annotations

import math

import torch

from .core import HybridConfig, _wide, candidates


def slot_counts(cfg: HybridConfig) -> tuple[int, int]:
    return cfg.sink + cfg.window + cfg.block - 1 + cfg.block * cfg.k_raw, cfg.top_blocks - cfg.k_raw


def build_indices(scores, t: torch.Tensor, cfg: HybridConfig):
    """scores (B, Tq, NB) for queries at positions t (Tq,) -> raw_idx (B, Tq, Nr), cmp_idx (B, Tq, Nc), int32,
    -1 padded.  Raw slots: sink, then window + tail (ascending), then the selected blocks; no token twice."""
    m = cfg.block
    B, tq, nb = scores.shape
    nr, nc = slot_counts(cfg)
    dev = scores.device
    # one top-k over the blocks; the chosen ids are then sorted among themselves (K_B values per query) instead of
    # being recovered from (B, Tq, NB) masks by two more top-k passes over all blocks.  Same lists as
    # core.select_blocks gives: the raw blocks are the first k_raw of the top-k, both groups ascending.
    cand, ws = candidates(t, nb, cfg)
    top = scores.to(_wide(scores.dtype)).masked_fill(~cand, -math.inf).topk(min(cfg.top_blocks, nb), dim=-1)
    valid = top.values > -math.inf

    def take(idx, ok, n):  # ids (B, Tq, j <= n) and their validity -> (B, Tq, n) ascending block ids, -1 padded
        if n == 0:
            return torch.empty(B, tq, 0, dtype=torch.long, device=dev)
        key = torch.where(ok, idx, nb).sort(dim=-1).values
        key = torch.where(key < nb, key, -1)
        return torch.nn.functional.pad(key, (0, n - key.shape[-1]), value=-1)

    kr = cfg.k_raw
    sink = torch.arange(cfg.sink, device=dev)[None].expand(tq, -1)
    sink = torch.where((sink <= t[:, None]) & (sink < ws[:, None]), sink, -1)       # window may already cover it
    win = ws[:, None] + torch.arange(cfg.window + m - 1, device=dev)[None]
    win = torch.where(win <= t[:, None], win, -1)
    near = torch.cat([sink, win], -1)[None].expand(B, -1, -1)
    blk = take(top.indices[..., :kr], valid[..., :kr], kr)
    far = torch.where(blk[..., None] >= 0, blk[..., None] * m + torch.arange(m, device=dev), -1).flatten(-2)
    return torch.cat([near, far], -1).int(), take(top.indices[..., kr:], valid[..., kr:], nc).int()


def gathered_attention(q, k, v, kc, vc, raw_idx, cmp_idx, cmp_bias, scaling: float):
    """q (B, H, Tq, D); k, v (B, Hkv, T, D); kc, vc (B, Hkv, NB, D); raw_idx (B, Tq, Nr), cmp_idx (B, Tq, Nc)."""
    B, H, tq, D = q.shape
    hkv = k.shape[1]
    rep = H // hkv
    fdt = _wide(q.dtype)

    def gather(x, idx):  # (B, Hkv, N, D), (B, Tq, n) -> (B, Hkv, Tq, n, D)
        i = idx.clamp(min=0).long()[:, None, :, :, None].expand(B, hkv, tq, idx.shape[-1], D)
        return torch.gather(x.unsqueeze(3).expand(-1, -1, -1, idx.shape[-1], -1), 2, i)

    ks = torch.cat([gather(k, raw_idx), gather(kc, cmp_idx)], 3)                    # (B, Hkv, Tq, N, D)
    vs = torch.cat([gather(v, raw_idx), gather(vc, cmp_idx)], 3)
    nr = raw_idx.shape[-1]
    qg = q.reshape(B, hkv, rep, tq, D).transpose(2, 3)                              # (B, Hkv, Tq, rep, D)
    lg = (torch.matmul(qg, ks.transpose(-1, -2)) * scaling).to(fdt)                 # (B, Hkv, Tq, rep, N)
    bias = cmp_bias.to(fdt).view(1, hkv, 1, rep, 1)
    lg = torch.cat([lg[..., :nr], lg[..., nr:] + bias], -1)
    empty = torch.cat([raw_idx, cmp_idx], -1) < 0
    p = torch.softmax(lg.masked_fill(empty[:, None, :, None, :], torch.finfo(fdt).min), -1).to(q.dtype)
    return torch.matmul(p, vs).transpose(2, 3).reshape(B, H, tq, D)


def hybrid_attention_sparse(q, k, v, kc, vc, scores, cfg: HybridConfig, cmp_bias, scaling: float):
    """Drop-in for core.hybrid_attention (same arguments, no stats)."""
    T = q.shape[2]
    out = []
    for a in range(0, T, cfg.q_chunk):
        b = min(a + cfg.q_chunk, T)
        sc = scores(a, b) if callable(scores) else scores[:, a:b]
        ri, ci = build_indices(sc, torch.arange(a, b, device=q.device), cfg)
        out.append(gathered_attention(q[:, :, a:b], k, v, kc, vc, ri, ci, cmp_bias, scaling))
    return torch.cat(out, dim=2)
