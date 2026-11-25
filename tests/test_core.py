"""Limits and invariants of the hybrid layer against independent loop references.  Run: python -m pytest tests -q"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hybrid_attn import HybridConfig, WindowCompressor, hbm_bytes, hybrid_attention  # noqa: E402

B, H, HKV, D, F = 2, 6, 2, 16, 24
SCALE = D ** -0.5


def make(T, seed=0, block_const=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, T, D, generator=g, dtype=torch.float64)
    k = torch.randn(B, HKV, T, D, generator=g, dtype=torch.float64)
    v = torch.randn(B, HKV, T, D, generator=g, dtype=torch.float64)
    if block_const:  # tokens of a block share K and V
        nb = T // block_const
        for x in (k, v):
            x[:, :, : nb * block_const] = x[:, :, : nb * block_const : block_const].repeat_interleave(block_const, 2)
    feat = torch.randn(B, T, F, generator=g, dtype=torch.float64)
    scores = torch.rand(B, T, T // 4, generator=g, dtype=torch.float64)
    return q, k, v, feat, scores


def run(q, k, v, feat, scores, cfg, comp=None, stats=None):
    comp = comp or WindowCompressor(F, HKV, cfg).double()
    wk, wv = comp.weights(feat)
    kc, vc = comp.compress(k, wk), comp.compress(v, wv)
    bias = torch.full((H,), math.log(cfg.block) if cfg.cmp_bias_init is None else cfg.cmp_bias_init, dtype=q.dtype)
    return hybrid_attention(q, k, v, kc, vc, scores, cfg, bias, SCALE, stats)


def masked_attention(q, k, v, mask):
    """mask (B, T, T) bool."""
    rep = H // HKV
    lg = torch.einsum("bhtd,bhsd->bhts", q, k.repeat_interleave(rep, 1)) * SCALE
    p = torch.softmax(lg.masked_fill(~mask[:, None], -math.inf), -1)
    return p @ v.repeat_interleave(rep, 1)


def qsa_mask(scores, T, m, top_blocks):
    """The selection of the stock QSA indexer, written as the per-query loop it is in transformers."""
    mask = torch.zeros(B, T, T, dtype=torch.bool)
    for b in range(B):
        for t in range(T):
            n = (t + 1) // m
            if n:
                for j in scores[b, t, :n].topk(min(top_blocks, n)).indices.tolist():
                    mask[b, t, j * m:(j + 1) * m] = True
            mask[b, t, n * m:t + 1] = True
    return mask


def test_qsa_limit():
    T = 203
    q, k, v, feat, scores = make(T)
    cfg = HybridConfig(top_blocks=7, k_raw=7, window=0, sink=0, q_chunk=50)
    ref = masked_attention(q, k, v, qsa_mask(scores, T, 4, 7))
    assert torch.allclose(run(q, k, v, feat, scores, cfg), ref, atol=1e-10)


def test_short_context_is_full_attention():
    T = 61
    q, k, v, feat, scores = make(T, 1)
    cfg = HybridConfig(top_blocks=8, k_raw=2, window=64, sink=4)
    ref = masked_attention(q, k, v, torch.ones(T, T, dtype=torch.bool).tril().expand(B, T, T))
    assert torch.allclose(run(q, k, v, feat, scores, cfg), ref, atol=1e-10)


def test_block_constant_kv_is_exact_for_any_k_raw():
    """Mean pooling + log(m) bias reproduces a block of identical tokens, so k_raw must not matter."""
    T = 240
    q, k, v, feat, scores = make(T, 2, block_const=4)
    outs = [run(q, k, v, feat, scores, HybridConfig(top_blocks=20, k_raw=kr, window=16, sink=4, overlap=False))
            for kr in (0, 5, 20)]
    assert torch.allclose(outs[0], outs[2], atol=1e-10) and torch.allclose(outs[1], outs[2], atol=1e-10)
    # and with all blocks selected it is full attention
    full = masked_attention(q, k, v, torch.ones(T, T, dtype=torch.bool).tril().expand(B, T, T))
    out = run(q, k, v, feat, scores, HybridConfig(top_blocks=T, k_raw=0, window=16, sink=4, overlap=False))
    assert torch.allclose(out, full, atol=1e-10)


def test_sources_partition_the_softmax():
    T = 300
    q, k, v, feat, scores = make(T, 3)
    cfg = HybridConfig(top_blocks=16, k_raw=4, window=32, sink=4)
    st = {}
    run(q, k, v, feat, scores, cfg, stats=st)
    assert abs(sum(st.values()) - 1) < 1e-9 and all(x > 0 for x in st.values())


def test_causal():
    T, p = 200, 131
    cfg = HybridConfig(top_blocks=12, k_raw=3, window=24, sink=4)
    comp = WindowCompressor(F, HKV, cfg).double()
    torch.nn.init.normal_(comp.proj.weight, std=0.3)
    q, k, v, feat, scores = make(T, 4)
    a = run(q, k, v, feat, scores, cfg, comp)
    for x in (q, k, v):
        x[:, :, p:] += 1.0
    feat[:, p:] += 1.0
    scores[:, p:] = torch.rand_like(scores[:, p:])  # scores of later queries
    scores[:, :, p // 4:] += 0.5                    # scores of blocks that contain tokens >= p
    b = run(q, k, v, feat, scores, cfg, comp)
    assert torch.equal(a[:, :, :p], b[:, :, :p]) and not torch.allclose(a[:, :, p:], b[:, :, p:])


def test_compressor_init_and_grad():
    cfg = HybridConfig(overlap=True, overlap_init=-4.0)
    comp = WindowCompressor(F, HKV, cfg).double()
    q, k, v, feat, scores = make(64, 5)
    wk, _ = comp.weights(feat)
    assert wk.shape == (B, HKV, 16, 8) and torch.allclose(wk.sum(-1), torch.ones(B, HKV, 16, dtype=wk.dtype))
    assert torch.allclose(wk[:, :, 0, :4], torch.zeros(1, dtype=wk.dtype))            # block 0 has no predecessor
    e = math.exp(-4.0)
    assert torch.allclose(wk[:, :, 1:, 4:], torch.full((1,), 1 / (4 + 4 * e), dtype=wk.dtype))
    out = run(q, k, v, feat, scores, HybridConfig(top_blocks=8, k_raw=2, window=8, sink=4), comp)
    out.square().sum().backward()
    assert comp.proj.weight.grad.abs().sum() > 0 and comp.overlap_bias.grad.abs().sum() > 0


def test_hbm_accounting():
    r = hbm_bytes(131072, HybridConfig(), n_kv_heads=2, head_dim=256)
    assert 3.9 < r["ratio"] < 4.0 and r["fetch_tokens_per_step"] == 256


def test_sparse_form_equals_dense():
    from hybrid_attn.sparse import hybrid_attention_sparse, slot_counts
    T = 277
    q, k, v, feat, scores = make(T, 6)
    for cfg in (HybridConfig(top_blocks=12, k_raw=3, window=24, sink=4, q_chunk=100),
                HybridConfig(top_blocks=7, k_raw=7, window=0, sink=0, q_chunk=64),
                HybridConfig(top_blocks=9, k_raw=0, window=16, sink=8, q_chunk=300)):
        comp = WindowCompressor(F, HKV, cfg).double()
        wk, wv = comp.weights(feat)
        kc, vc = comp.compress(k, wk), comp.compress(v, wv)
        bias = torch.linspace(0.5, 1.5, H, dtype=q.dtype)
        dense = hybrid_attention(q, k, v, kc, vc, scores, cfg, bias, SCALE)
        sparse = hybrid_attention_sparse(q, k, v, kc, vc, scores, cfg, bias, SCALE)
        assert torch.allclose(dense, sparse, atol=1e-10), (cfg, (dense - sparse).abs().max())
    assert slot_counts(HybridConfig()) == (391, 448)
