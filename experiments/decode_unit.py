"""Unit check of hybrid_attn/decode.py without the B200 kernel (CPU, float64): prefill + steps of DecodeAttention
against the dense whole-sequence HybridQwenAttention on a random toy attention module.

Positions where the top-k is ambiguous are left out: the score is a sum of ReLUs, so blocks can tie at exactly 0, and
when fewer than K_B candidates score > 0 the choice among the zero-scored ones depends on the shape of the tensor
torch.topk sees (all blocks of the sequence in the whole-sequence path, the complete ones in a step).

  python experiments/decode_unit.py
"""
import os
import sys
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.core import candidates  # noqa: E402
from hybrid_attn.decode import DecodeAttention  # noqa: E402
from hybrid_attn.qwen import HybridQwenAttention  # noqa: E402

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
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


worst = 0.0
for name, cfg in (("student", HybridConfig(top_blocks=8, k_raw=2, window=8, sink=4)),
                  ("teacher", HybridConfig(top_blocks=8, k_raw=8, window=0, sink=0)),
                  ("no_overlap", HybridConfig(top_blocks=6, k_raw=0, window=4, sink=0, overlap=False))):
    orig = Toy()
    ref = HybridQwenAttention(orig, cfg)
    nn.init.normal_(ref.indexer.index_qk_proj.weight, std=0.3)
    nn.init.normal_(ref.compressor.proj.weight, std=0.5)
    ref.compressor.overlap_bias.data.normal_()
    ref.cmp_bias.data.normal_()
    dec = DecodeAttention(orig, cfg, kernel=False)
    dec.indexer, dec.compressor, dec.cmp_bias = ref.indexer, ref.compressor, ref.cmp_bias
    for B, T in ((1, 96), (2, 64)):
        x = torch.randn(B, T, HID)
        cos, sin = rope(T)
        with torch.no_grad():
            want = ref(x, (cos, sin))[0]
            got = dec(x, (cos, sin))[0]
            sc = ref.block_scores(x, cos, sin)(0, T)
            cand, _ = candidates(torch.arange(T), T // cfg.block, cfg)
            ok = ((sc > 0) & cand).sum(-1) >= torch.minimum(cand.sum(-1), torch.tensor(cfg.top_blocks))  # (B, T)
        err = lambda y: ((y - want).abs().amax(-1) * ok).max().item()  # noqa: E731
        e = [err(got)]
        for P in (0, 1, 3, 4, 5, 8, 30, 61, 64):
            for full_pos in (False, True):   # positions of the whole history (stock model) or of the new tokens only
                cache = SimpleNamespace(layers=[SimpleNamespace()])
                outs = []
                for a, b in [(0, P)] * (P > 0) + [(i, i + 1) for i in range(P, T)]:
                    pe = (cos[:, :b], sin[:, :b]) if full_pos else (cos[:, a:b], sin[:, a:b])
                    outs.append(dec(x[:, a:b], pe, past_key_values=cache)[0])
                e.append(err(torch.cat(outs, 1)))
                st = cache.layers[0].hybrid_state
                assert st.n == T and st.nb == T // cfg.block
        print(name, "B", B, "T", T, "ambiguous positions", int((~ok).sum()), "max abs err", max(e), "ref scale", want.abs().mean().item(), flush=True)
        worst = max(worst, max(e))
assert worst < 1e-9, worst
print("OK")
