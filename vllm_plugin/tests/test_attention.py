"""AppendAttention (multi-token path on an existing state) against the dense whole-sequence reference
hybrid_attn.qwen.HybridQwenAttention, float64 on a random toy attention module -- the setup of
experiments/decode_unit.py.  Positions whose top-k is ambiguous (fewer than K_B candidates with a score > 0: the
choice among the zero-scored blocks depends on the tensor shape) are left out, as there."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import conftest  # noqa: F401
from hybrid_fa_vllm.attention import AppendAttention
from hybrid_attn import HybridConfig
from hybrid_attn.core import candidates
from hybrid_attn.qwen import HybridQwenAttention

HID, H, HKV, D, R = 48, 4, 2, 16, 8


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.head_dim, self.scaling, self.layer_idx = D, D ** -0.5, 0
        self.q_proj, self.k_proj = nn.Linear(HID, H * D * 2, bias=False), nn.Linear(HID, HKV * D, bias=False)
        self.v_proj, self.o_proj = nn.Linear(HID, HKV * D, bias=False), nn.Linear(H * D, HID, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(D), nn.RMSNorm(D)


def rope(T):
    ang = torch.arange(T)[:, None] * (1.0 / 50 ** (torch.arange(R // 2) / (R // 2)))[None]
    ang = torch.cat([ang, ang], -1)
    return ang.cos()[None], ang.sin()[None]


CONFIGS = {"student": HybridConfig(top_blocks=8, k_raw=2, window=8, sink=4),
           "teacher": HybridConfig(top_blocks=8, k_raw=8, window=0, sink=0),
           "no_overlap": HybridConfig(top_blocks=6, k_raw=0, window=4, sink=0, overlap=False)}
# pieces of the sequence fed one after another (lengths); they cover aligned and unaligned boundaries
SPLITS = ([32, 64], [8, 4, 84], [5, 91], [30, 31, 35], [4, 3, 8, 1, 80], [61, 35], [96])


@pytest.mark.parametrize("name", list(CONFIGS))
def test_append_matches_dense_reference(name):
    torch.manual_seed(0)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        cfg = CONFIGS[name]
        orig = Toy()
        ref = HybridQwenAttention(orig, cfg)
        nn.init.normal_(ref.indexer.index_qk_proj.weight, std=0.3)
        nn.init.normal_(ref.compressor.proj.weight, std=0.5)
        ref.compressor.overlap_bias.data.normal_()
        ref.cmp_bias.data.normal_()
        dec = AppendAttention(orig, cfg, append_min_blocks=1)
        dec.indexer, dec.compressor, dec.cmp_bias = ref.indexer, ref.compressor, ref.cmp_bias
        for B, T in ((1, 96), (2, 96)):
            x = torch.randn(B, T, HID)
            cos, sin = rope(T)
            with torch.no_grad():
                want = ref(x, (cos, sin))[0]
                sc = ref.block_scores(x, cos, sin)(0, T)
                cand, _ = candidates(torch.arange(T), T // cfg.block, cfg)
                ok = ((sc > 0) & cand).sum(-1) >= torch.minimum(cand.sum(-1), torch.tensor(cfg.top_blocks))
                assert ok.float().mean() > 0.5
                for split in SPLITS:
                    assert sum(split) == T
                    before = dict(dec.calls)
                    cache = SimpleNamespace(layers=[SimpleNamespace()])
                    outs, a = [], 0
                    for n in split:
                        outs.append(dec(x[:, a:a + n], (cos[:, a:a + n], sin[:, a:a + n]), past_key_values=cache)[0])
                        a += n
                    err = ((torch.cat(outs, 1) - want).abs().amax(-1) * ok).max().item()
                    assert err < 1e-9, (name, B, split, err)
                    st = cache.layers[0].hybrid_state
                    assert st.n == T and st.nb == T // cfg.block
                    used = {k: dec.calls[k] - before[k] for k in dec.calls}
                    assert sum(used.values()) == T
                    if len(split) > 1 and max(split[1:]) >= 2 * cfg.block:
                        assert used["append"] > 0, (split, used)
    finally:
        torch.set_default_dtype(old)


class FakeKernel:
    """A module with the kernel contract of AppendAttention._attend, computing in torch from the merged lists:
    checks the list layout and the launch plumbing (row / head order, queries < rows) without a kernel."""
    launches = 0

    @classmethod
    def forward(cls, q, k, v, kc, vc, sel, bias, scale):
        from hybrid_attn.sparse import gathered_attention

        _, (both, end, split), _ = sel
        assert both.dtype == torch.int32 and both.shape[0] == q.shape[0] and split % 8 == 0
        assert ((both >= 0).long() * torch.arange(1, both.shape[1] + 1)).amax(1).eq(end).all()
        cls.launches += 1
        t = lambda x: x.transpose(0, 1)[None].double()  # noqa: E731
        out = gathered_attention(t(q), t(k), t(v), t(kc), t(vc), both[None, :, :split], both[None, :, split:],
                                 bias.double(), scale)
        return out[0].transpose(0, 1).to(q.dtype), None


@pytest.mark.parametrize("name", list(CONFIGS))
def test_kernel_backend_plumbing(name):
    torch.manual_seed(0)
    cfg = CONFIGS[name]
    orig = Toy()
    ref = AppendAttention(orig, cfg, append_min_blocks=1)
    nn.init.normal_(ref.indexer.index_qk_proj.weight, std=0.3)
    nn.init.normal_(ref.compressor.proj.weight, std=0.5)
    ref.cmp_bias.data.normal_()
    ker = AppendAttention(orig, cfg, backend=FakeKernel, append_min_blocks=1)
    ker.indexer, ker.compressor, ker.cmp_bias = ref.indexer, ref.compressor, ref.cmp_bias
    ker.shadow = True
    # the kernel path hands bf16 to o_proj under CUDA autocast; on CPU the toy's fp32 o_proj needs the cast spelled out
    ker._out = lambda att, gate, hs: AppendAttention._out(ker, att.to(hs.dtype), gate, hs)
    assert ker.kernel and not ref.kernel
    x = torch.randn(1, 96, HID)
    cos, sin = rope(96)
    for split in ([96], [32, 64], [30, 31, 35]):
        outs = {}
        for key, mod in (("torch", ref), ("kernel", ker)):
            cache = SimpleNamespace(layers=[SimpleNamespace()])
            o, a = [], 0
            for n in split:
                o.append(mod(x[:, a:a + n], (cos[:, a:a + n], sin[:, a:a + n]), past_key_values=cache)[0])
                a += n
            outs[key] = torch.cat(o, 1)
        # the kernel path keeps its state and its rows in bf16: equal up to that rounding
        rel = (outs["kernel"] - outs["torch"]).norm(dim=-1) / outs["torch"].norm(dim=-1)
        assert rel.max() < 0.05, (name, split, rel.max())
    assert FakeKernel.launches > 0 and {"whole", "append"} <= set(ker.shadow_stats)
    assert all(s["rel_max"] < 0.05 for s in ker.shadow_stats.values()), ker.shadow_stats


def test_latent_identity_and_projection():
    """MLA latent in _qkv: the identity map changes nothing; a rank-deficient map changes K / V on every path alike
    (whole == pieces)."""
    torch.manual_seed(0)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        cfg = CONFIGS["student"]
        orig = Toy()
        base = AppendAttention(orig, cfg, append_min_blocks=1)
        nn.init.normal_(base.indexer.index_qk_proj.weight, std=0.3)
        x = torch.randn(1, 64, HID)
        cos, sin = rope(64)

        def run(latent, split):
            m = AppendAttention(orig, cfg, append_min_blocks=1, latent=latent)
            m.indexer, m.compressor, m.cmp_bias = base.indexer, base.compressor, base.cmp_bias
            cache = SimpleNamespace(layers=[SimpleNamespace()])
            o, a = [], 0
            for n in split:
                o.append(m(x[:, a:a + n], (cos[:, a:a + n], sin[:, a:a + n]), past_key_values=cache)[0])
                a += n
            return torch.cat(o, 1), cache.layers[0].hybrid_state

        eye = torch.eye(2 * D).expand(HKV, -1, -1).float()
        y0, _ = run(None, [64])
        y1, _ = run(eye, [64])
        assert (y0 - y1).abs().max() < 1e-5            # the map is applied in float32, as in hybrid_eval.py
        E = torch.randn(HKV, 2 * D, 12).float()
        P = E @ torch.linalg.pinv(E)                    # rank 12 projection per KV head
        y2, st2 = run(P, [64])
        y3, st3 = run(P, [16, 5, 43])
        assert (y2 - y0).abs().max() > 1e-3
        assert (st2.k[:, :, :64] - st3.k[:, :, :64]).abs().max() < 1e-5
        assert (st2.v[:, :, :64] - st3.v[:, :, :64]).abs().max() < 1e-5
    finally:
        torch.set_default_dtype(old)
