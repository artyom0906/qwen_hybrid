"""CPU check of hfa_native.cache against the dense reference of hybrid_attn (core.hybrid_attention + WindowCompressor).

    cd vllm_native && ../vllm_plugin/.venv/bin/python -m pytest tests/test_cache_cpu.py -q

Random q / k / v / index queries / raw index keys / compressor logits of one sequence; the reference computes the
whole sequence at once, the cache is fed in pieces (single tokens, random pieces, one piece).
"""
import math
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from hybrid_attn.core import HybridConfig, WindowCompressor, hybrid_attention  # noqa: E402

from hfa_native import cache as C  # noqa: E402

H, HKV, D, HI, DI, R = 4, 2, 16, 3, 8, 4


def make(T, cfg, seed=0):
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)  # noqa: E731
    x = dict(q=rn(T, H, D), k=rn(T, HKV, D), v=rn(T, HKV, D), qi=rn(T, HI, DI), key=rn(T, DI), feat=rn(T, 12))
    comp = WindowCompressor(12, HKV, cfg).double()
    comp.proj.weight.data = rn(4 * HKV, 12) * 0.5
    comp.overlap_bias.data = rn(2, HKV) * 0.3 - 1.0
    x["clg"] = comp.proj(x["feat"]).detach()
    x["comp"] = comp
    x["k_ln_w"] = rn(DI) * 0.1
    x["cmp_bias"] = rn(H) * 0.2 + math.log(cfg.block)
    freq = torch.arange(1, R // 2 + 1, dtype=torch.float64)[None] * torch.arange(4096, dtype=torch.float64)[:, None] * 0.01
    x["cs"] = torch.cat([freq.cos(), freq.sin()], -1)
    return x


def params(x, cfg, **kw):
    return C.LayerParams(cfg=cfg, n_heads=H, n_kv=HKV, head_dim=D, scaling=D ** -0.5, k_ln_weight=x["k_ln_w"],
                         k_ln_eps=1e-6, cos_sin_cache=x["cs"], cmp_bias=x["cmp_bias"].float(),
                         overlap_bias=x["comp"].overlap_bias.detach(), backend=None, store_dtype=torch.float64, **kw)


def reference(x, cfg, T):
    m = cfg.block
    nb = T // m
    P = params(x, cfg)
    f = lambda t: t.transpose(0, 1)[None]  # noqa: E731
    k, v = f(x["k"]), f(x["v"])
    with torch.no_grad():
        wk, wv = x["comp"].weights(x["feat"][None])
        kc, vc = x["comp"].compress(k, wk), x["comp"].compress(v, wv)
    pooled = x["key"][:nb * m].reshape(nb, m, DI).float().mean(1).to(x["key"].dtype)
    kb = P.block_keys(pooled, torch.arange(nb) * m)
    scores = C._scores(x["qi"].float(), kb)
    if cfg.k_raw == cfg.top_blocks:
        kc, vc = torch.zeros_like(kc), torch.zeros_like(vc)
    out = hybrid_attention(f(x["q"]), k, v, kc, vc, scores.double(), cfg, x["cmp_bias"], D ** -0.5)
    # positions whose top-k is ambiguous (fewer candidates with a score > 0 than slots: ties at exactly 0, see
    # hybrid_attn.decode.DecodeAttention.ties) are not compared
    cand, _ = C.candidates(torch.arange(T), nb, cfg)
    npos, ncand = ((scores[0] > 0) & cand).sum(-1), cand.sum(-1)
    clear = npos >= ncand.clamp(max=cfg.top_blocks)
    return out[0].transpose(0, 1), kc[0].transpose(0, 1), kb, clear


def run(x, cfg, T, pieces, **kw):
    P = params(x, cfg, **kw)
    st = C.LayerCache()
    out = torch.empty(T, H, D, dtype=torch.float64)
    a = 0
    for n in pieces:
        b = a + n
        C.attend(P, st, x["q"][a:b], x["k"][a:b], x["v"][a:b], x["qi"][a:b], x["key"][a:b], x["clg"][a:b], out[a:b])
        a = b
    assert a == T and st.n == T and st.nb == T // cfg.block
    return out, st, P


CFGS = {
    "hybrid": HybridConfig(block=4, top_blocks=8, k_raw=2, window=8, sink=4),
    "plain": HybridConfig(block=4, top_blocks=8, k_raw=8, window=0, sink=0),
    "csa": HybridConfig(block=4, top_blocks=8, k_raw=0, window=8, sink=4),
    "nooverlap": HybridConfig(block=4, top_blocks=6, k_raw=3, window=4, sink=0, overlap=False),
}


def splits(T, kind, seed=0):
    if kind == "one":
        return [T]
    if kind == "steps":
        return [1] * T
    g = torch.Generator().manual_seed(seed)
    out, left = [], T
    while left:
        n = min(left, int(torch.randint(1, 23, (1,), generator=g)))
        out.append(n)
        left -= n
    if kind == "prefill+steps":
        return [T - 40] + [1] * 40
    return out


@pytest.mark.parametrize("name", list(CFGS))
@pytest.mark.parametrize("kind", ["one", "steps", "random", "prefill+steps"])
def test_matches_dense_reference(name, kind):
    cfg, T = CFGS[name], 203
    x = make(T, cfg)
    if not cfg.overlap:
        x["comp"] = WindowCompressor(12, HKV, cfg).double()
        x["comp"].proj.weight.data = torch.randn(4 * HKV, 12, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
        x["clg"] = x["comp"].proj(x["feat"]).detach()
    ref, kc_ref, kb_ref, clear = reference(x, cfg, T)
    assert clear.sum() > T // 2
    out, st, P = run(x, cfg, T, splits(T, kind))
    assert torch.allclose(st.KB[:st.nb].double(), kb_ref.double(), atol=1e-5)
    if cfg.k_raw < cfg.top_blocks:
        assert torch.allclose(st.KC[:st.nb], kc_ref, atol=1e-5), (st.KC[:st.nb] - kc_ref).abs().max()
    err = (out - ref)[clear].abs().max().item()
    assert err < 2e-5, err
    if kind in ("steps", "prefill+steps"):
        assert P.stats["one"] >= 40        # the single-query path was taken
        out2, _, P2 = run(x, cfg, T, splits(T, kind), fast_one=False)
        assert P2.stats["one"] == 0
        assert (out - out2)[clear].abs().max().item() < 1e-6


@pytest.mark.parametrize("name", ["hybrid", "plain", "csa"])
def test_interleaved_requests_share_the_list_buffer(name):
    """Two sequences of different lengths stepped alternately on the same LayerParams (one list buffer)."""
    cfg = CFGS[name]
    xa, xb = make(203, cfg, seed=1), make(90, cfg, seed=2)
    xb["comp"], xb["k_ln_w"], xb["cmp_bias"], xb["cs"] = xa["comp"], xa["k_ln_w"], xa["cmp_bias"], xa["cs"]
    xb["clg"] = xa["comp"].proj(xb["feat"]).detach()
    P = params(xa, cfg)
    outs, sts = [torch.empty(203, H, D, dtype=torch.float64), torch.empty(90, H, D, dtype=torch.float64)], [C.LayerCache(), C.LayerCache()]
    order = [0] * 100 + [j % 2 for j in range(180)] + [0] * 13
    pos = [0, 0]
    for w in order:
        x, i = (xa, xb)[w], pos[w]
        C.attend(P, sts[w], x["q"][i:i + 1], x["k"][i:i + 1], x["v"][i:i + 1], x["qi"][i:i + 1], x["key"][i:i + 1],
                 x["clg"][i:i + 1], outs[w][i:i + 1])
        pos[w] += 1
    assert pos == [203, 90] and P.stats["one"] > 250
    for x, T, out in ((xa, 203, outs[0]), (xb, 90, outs[1])):
        ref, _, _, clear = reference(x, cfg, T)
        assert (out - ref)[clear].abs().max().item() < 2e-5


@pytest.mark.parametrize("name", list(CFGS))
@pytest.mark.parametrize("kind", ["one", "steps", "random", "prefill+steps"])
@pytest.mark.parametrize("window,slack", [(8, 16), (32, 5)])
def test_host_tier_is_bitwise_the_device_path(name, kind, window, slack):
    """Raw K / V in host memory behind a small device window: same outputs and same cache tables, bit for bit."""
    from hfa_native.tier import RawTier

    cfg, T = CFGS[name], 203
    x = make(T, cfg)
    if not cfg.overlap:
        x["comp"] = WindowCompressor(12, HKV, cfg).double()
        x["comp"].proj.weight.data = torch.randn(4 * HKV, 12, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
        x["clg"] = x["comp"].proj(x["feat"]).detach()
    pieces = splits(T, kind)
    ref, st0, _ = run(x, cfg, T, pieces)
    P = params(x, cfg)
    st = C.LayerCache(0, RawTier(window, slack, cfg.block))
    out = torch.empty(T, H, D, dtype=torch.float64)
    a = 0
    for n in pieces:
        C.attend(P, st, x["q"][a:a + n], x["k"][a:a + n], x["v"][a:a + n], x["qi"][a:a + n], x["key"][a:a + n],
                 x["clg"][a:a + n], out[a:a + n])
        a += n
    assert torch.equal(out, ref)
    assert torch.equal(st.KB[:st.nb], st0.KB[:st0.nb])
    if cfg.k_raw < cfg.top_blocks:
        assert torch.equal(st.KC[:st.nb], st0.KC[:st0.nb]) and torch.equal(st.VC[:st.nb], st0.VC[:st0.nb])
    st.tier.flush(st)
    assert torch.equal(st.tier.HK[:T], st0.K[:T]) and torch.equal(st.tier.HV[:T], st0.V[:T])
    assert st.n - st.base <= st.K.shape[0] <= window + max(max(pieces), slack, 16) and st.host_bytes() > 0
    if kind != "one":                      # one piece: everything is still in the device window
        assert st.base > 0 and st.tier.stats["host_rows"] > 0
