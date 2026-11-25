"""W4A4 emulation of the routed experts: what vLLM's NVFP4 MoE path does to the activations, in our PyTorch model.

    from hybrid_attn import a4
    a4.install(model)        # every layer.mlp.experts (flashnext QuantExperts) -> A4Experts wrapping it
    a4.uninstall(model)

The checkpoint (nvidia/Qwen3.8-Flash-Next-NVFP4) declares 4-bit weights AND 4-bit input activations for
`layers.*.mlp.experts` only (static scales: `experts.E.{gate,up,down}_proj.input_scale`); routers, shared experts,
attention, hyper connections, embeddings and the head are unquantised.  flashnext.loader ignores the input scales
and feeds bf16 activations to FP4 weights (W4A16).  vLLM 0.34 (backend VLLM_CUTLASS on the B200, see
vllm/model_executor/layers/fused_moe/experts/cutlass_moe.py: run_cutlass_moe_fp4) computes, per (token, expert e):

    x4, sx   = scaled_fp4_experts_quant(x, 1 / a13[e])               a13[e] = max(gate, up input_scale of e)
    c1       = bf16( (w13_fp4 * w13_blockscale) @ (x4 * sx) * (w13_scale_2[e] * a13[e]) )       gate | up
    h4, sh   = silu_and_mul_scaled_fp4_experts_quant(c1, 1 / a2[e])   a2[e] = down_proj.input_scale of e
    c3       = bf16( (w2_fp4 * w2_blockscale) @ (h4 * sh) * (w2_scale_2[e] * a2[e]) )
    out[t]   = bf16( sum_k  c3[t, k] * bf16(topk_weight[t, k]) )

  quantiser (nvfp4_quant kernels; python mirror: quantization/utils/nvfp4_emulation_utils.py ref_nvfp4_quant), per
  block of 16 consecutive elements, with g = 1 / input_scale:
    s   = fp8_e4m3( g * max|x| / 6 )         round to nearest even, saturating at 448
    q   = e2m1( clamp(x * g / s, -6, 6) )    round to nearest even: grid {0, .5, 1, 1.5, 2, 3, 4, 6}, s == 0 -> 0
    the GEMM consumes q * s; the factor 1 / g = input_scale is folded into the per-expert alpha above
  vLLM takes the gate's weight_scale_2 for the up projection too (modelopt.py: "Use a single gscale for w13");
  `info["w13_scale_2_gate_ne_up"]` counts the experts where the checkpoint has two different values.

GEMM operands here are q * s and e2m1 * blockscale: at most 6 significant bits each, exact in bf16 and in TF32.
  exact=True (default)  fp32 GEMMs, alphas applied to the fp32 accumulator, one rounding to bf16: the gate/up
                        values come out bit-identical to vLLM's cutlass_fp4_moe_mm (experiments/a4_kernel_stages.py).
                        tf32=True lets cuBLAS run them on tensor cores (TF32 keeps 10 mantissa bits of the operands,
                        enough for these; the accumulation stays fp32); the flag is restored after every call.
  exact=False           bf16 GEMMs: cuBLAS returns a bf16-rounded accumulator, so gate/up are rounded twice.  One
                        ulp there moves ~0.5 % of the 4-bit codes of the second quantiser: the expert output then
                        differs from the exact path by ~2 % (the quantiser is discontinuous), without bias.
The fused SiLU * up quantiser of vLLM quantises bf16(silu(gate) * up); that rounding is reproduced.

Memory: one chunk of CHUNK experts is unpacked at a time, as in the stock many-token path, plus fp32 scratch of
(pairs in the chunk) x hidden.  Any number of tokens per call.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F
from torch import nn

_BF16 = torch.bfloat16


def _fp8_table(device):
    return torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float().to(device)    # 0 .. 448, ascending


def fp8_rne(v: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Non-negative fp32 -> nearest FP8 E4M3 value (ties to the even code), saturating at 448."""
    v = v.clamp(max=448.0)
    lo = (torch.searchsorted(table, v.contiguous(), right=True) - 1).clamp_(0, 126)
    hi = (lo + 1).clamp_(max=126)
    tl, th = table[lo], table[hi]
    dl, dh = v - tl, th - v
    up = (dh < dl) | ((dh == dl) & (hi % 2 == 0))
    return torch.where(up, th, tl)


def e2m1_rne(z: torch.Tensor) -> torch.Tensor:
    """fp32 in [-6, 6] -> nearest E2M1 value, ties to even (thresholds of vLLM's cast_to_fp4)."""
    a = z.abs()
    q = ((a > 0.25).to(z.dtype) + (a >= 0.75).to(z.dtype) + (a > 1.25).to(z.dtype) + (a >= 1.75).to(z.dtype)) * 0.5
    q += (a > 2.5).to(z.dtype) + (a >= 3.5).to(z.dtype) + (a > 5.0).to(z.dtype) * 2.0
    return torch.copysign(q, z)


def quant(x: torch.Tensor, g: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """x (n, D) fp32, g (n, 1) fp32 = 1 / input_scale  ->  q * s (n, D) fp32: the dequantised value times g."""
    n, D = x.shape
    b = x.view(n, D // 16, 16)
    s = fp8_rne(g * (b.abs().amax(-1) * (1.0 / 6.0)), table)                    # (n, D/16)
    inv = torch.where(s != 0, 1.0 / (s * (1.0 / g)), torch.zeros_like(s))
    q = e2m1_rne((b * inv.unsqueeze(-1)).clamp_(-6.0, 6.0))
    return (q * s.unsqueeze(-1)).view(n, D)


class A4Experts(nn.Module):
    CHUNK = 24

    def __init__(self, stock, a13: torch.Tensor, a2: torch.Tensor, exact: bool = True, tf32: bool = True):
        super().__init__()
        self.stock = stock
        self.exact = exact
        self.tf32 = tf32
        self.num_experts, self.hidden_dim, self.intermediate_dim = stock.num_experts, stock.hidden_dim, stock.intermediate_dim
        dev = stock.gu_s2.device
        I = self.intermediate_dim
        self.g1, self.g2 = (1.0 / a13.float()).to(dev), (1.0 / a2.float()).to(dev)        # (E,)
        self.alpha1 = (stock.gu_s2[:, 0].float() * a13.float().to(dev))                   # gate's scale_2 for gate | up
        self.alpha2 = (stock.dn_s2.reshape(-1).float() * a2.float().to(dev))
        self.s2_mismatch = int((stock.gu_s2[:, 0] != stock.gu_s2[:, I]).sum())
        self.table = _fp8_table(dev)
        self.enabled = True

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("stock"), name)

    def _weights(self, idx, device):
        """e2m1 * blockscale of experts idx, exact in bf16: gate_up (n, 2I, H), down (n, H, I)."""
        st = self.stock
        H, I, c = self.hidden_dim, self.intermediate_dim, st._cuts
        n = idx.numel()
        if st.blob.device == device:
            raw = st.blob[idx]
        else:
            raw = torch.empty(n, c[4], dtype=torch.uint8, device=device)
            for j, e in enumerate(idx.tolist()):
                raw[j].copy_(st.blob[e], non_blocking=True)
        one = torch.ones(n, 1, dtype=torch.float32, device=device)
        dt = torch.float32 if self.exact else _BF16
        gu = st._dequant(raw[:, c[0]:c[1]].view(n, 2 * I, H // 2), raw[:, c[1]:c[2]].view(n, 2 * I, H // 16), one, dt)
        dn = st._dequant(raw[:, c[2]:c[3]].view(n, H, I // 2), raw[:, c[3]:c[4]].view(n, H, I // 16), one, dt)
        return gu, dn

    @torch.no_grad()
    def forward(self, hidden_states, top_k_index, top_k_weights):
        if not self.enabled:
            return self.stock(hidden_states, top_k_index, top_k_weights)
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = bool(self.exact and self.tf32)
        try:
            return self._forward(hidden_states, top_k_index, top_k_weights)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev

    def _forward(self, hidden_states, top_k_index, top_k_weights):
        T, K = top_k_index.shape
        dev, dt = hidden_states.device, hidden_states.dtype
        I = self.intermediate_dim
        wd = torch.float32 if self.exact else _BF16
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        srt = flat[order]
        experts, counts = torch.unique_consecutive(srt, return_counts=True)
        tok = torch.div(order, K, rounding_mode="floor")
        wts = top_k_weights.reshape(-1)[order].to(_BF16)
        ends = torch.cumsum(counts, 0).tolist()
        starts = [0] + ends[:-1]
        out = torch.zeros(T, self.hidden_dim, dtype=torch.float32, device=dev)
        for c in range(0, len(experts), self.CHUNK):
            ids = experts[c:c + self.CHUNK]
            n = ids.numel()
            r0, r1 = starts[c], ends[c + n - 1]
            gu, dn = self._weights(ids, dev)
            e_rows = srt[r0:r1]
            t_rows = tok[r0:r1]
            z1 = quant(hidden_states[t_rows].float(), self.g1[e_rows].unsqueeze(-1), self.table).to(wd)
            single = r1 - r0 == n                                    # one token per expert (a decode step)
            if single:
                c1 = torch.bmm(gu, z1.unsqueeze(-1)).squeeze(-1)
            else:
                c1 = torch.empty(r1 - r0, 2 * I, dtype=wd, device=dev)
                for j in range(n):
                    a, b = starts[c + j] - r0, ends[c + j] - r0
                    c1[a:b] = F.linear(z1[a:b], gu[j])
            del z1, gu
            c1 = (c1.float() * self.alpha1[e_rows].unsqueeze(-1)).to(_BF16).float()        # the bf16 workspace of vLLM
            g, u = c1.chunk(2, dim=-1)
            # the fused SiLU * up quantiser of vLLM sees the product rounded to bf16 (checked against its codes)
            z2 = quant((F.silu(g) * u).to(_BF16).float(), self.g2[e_rows].unsqueeze(-1), self.table).to(wd)
            del c1, g, u
            if single:
                c3 = torch.bmm(dn, z2.unsqueeze(-1)).squeeze(-1)
            else:
                c3 = torch.empty(r1 - r0, self.hidden_dim, dtype=wd, device=dev)
                for j in range(n):
                    a, b = starts[c + j] - r0, ends[c + j] - r0
                    c3[a:b] = F.linear(z2[a:b], dn[j])
            del z2, dn
            c3 = (c3.float() * self.alpha2[e_rows].unsqueeze(-1)).to(_BF16)
            out.index_add_(0, t_rows, (c3 * wts[r0:r1, None]).float())
            del c3
        return out.to(_BF16).to(dt)


def _layers(model):
    return model.model.language_model.layers


def read_input_scales(layer: int, num_experts: int, sh=None):
    """(a13 (E,), a2 (E,), gate_ne_up count) from the checkpoint, as vLLM's VLLM_CUTLASS backend reduces them."""
    if sh is None:
        sh = _shards()
    p = f"model.language_model.layers.{layer}.mlp.experts."
    g = torch.tensor([float(sh.np(f"{p}{e}.gate_proj.input_scale")) for e in range(num_experts)])
    u = torch.tensor([float(sh.np(f"{p}{e}.up_proj.input_scale")) for e in range(num_experts)])
    d = torch.tensor([float(sh.np(f"{p}{e}.down_proj.input_scale")) for e in range(num_experts)])
    return torch.maximum(g, u), d, int((g != u).sum())


_SH = None


def _shards():
    global _SH
    if _SH is None:
        sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
        from flashnext.loader import Shards, snapshot_dir
        _SH = Shards(snapshot_dir())
    return _SH


def install(model, exact: bool = True, tf32: bool = True, verbose: bool = True):
    """Wrap every flashnext QuantExperts of `model` in an A4Experts.  Returns info about the scales."""
    info = {"layers": 0, "input_scale_gate_ne_up": 0, "w13_scale_2_gate_ne_up": 0, "a13": [], "a2": []}
    for i, layer in enumerate(_layers(model)):
        ex = layer.mlp.experts
        if isinstance(ex, A4Experts):
            ex.exact, ex.tf32 = exact, tf32
            continue
        inner = getattr(ex, "stock", ex) if type(ex).__name__ == "FastExperts" else ex
        if not (hasattr(inner, "blob") and hasattr(inner, "_dequant")):
            continue
        a13, a2, ne = read_input_scales(i, inner.num_experts)
        m = A4Experts(inner, a13, a2, exact, tf32)
        layer.mlp.experts = m
        info["layers"] += 1
        info["input_scale_gate_ne_up"] += ne
        info["w13_scale_2_gate_ne_up"] += m.s2_mismatch
        info["a13"].append([float(a13.min()), float(a13.max())])
        info["a2"].append([float(a2.min()), float(a2.max())])
    if verbose:
        print(f"[a4] {info['layers']} expert modules emulate W4A4 (exact={exact}, tf32={tf32}); experts with gate != up input_scale: "
              f"{info['input_scale_gate_ne_up']}, with gate != up weight_scale_2: {info['w13_scale_2_gate_ne_up']}; "
              f"a13 range {min(a[0] for a in info['a13']):.4g}..{max(a[1] for a in info['a13']):.4g}, "
              f"a2 range {min(a[0] for a in info['a2']):.4g}..{max(a[1] for a in info['a2']):.4g}", flush=True)
    return info


def uninstall(model):
    for layer in _layers(model):
        if isinstance(layer.mlp.experts, A4Experts):
            layer.mlp.experts = layer.mlp.experts.stock


def set_enabled(model, on: bool):
    for layer in _layers(model):
        if isinstance(layer.mlp.experts, A4Experts):
            layer.mlp.experts.enabled = on
