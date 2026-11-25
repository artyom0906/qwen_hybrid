"""Stage-by-stage comparison of hybrid_attn.a4 with vLLM's NVFP4 MoE ops (vLLM venv, one GPU), on the dump of
experiments/a4_dump.py.  The end-to-end expert output is sensitive to rounding (a 1-ulp change of the bf16 gate/up
values moves 4-bit codes of the second quantiser), so each stage is checked on vLLM's own input to that stage:

  q1    4-bit codes of the input quantiser: vLLM scaled_fp4_experts_quant vs a4.quant           (share of equal codes)
  c1    GEMM 1 output (bf16): cutlass_fp4_moe_mm vs emulation
  q2    codes of silu_and_mul_scaled_fp4_experts_quant(c1 of vLLM) vs a4.quant(silu(g) * u of the same c1)
  c3    GEMM 2 output from vLLM's own codes vs emulation from vLLM's c1

  python experiments/a4_kernel_stages.py --dump runs/long/a4_dump.pt --out runs/long/a4_kernel_stages.json
"""
import argparse
import importlib.util
import json
import os
import sys

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--dump", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
from flashnext.loader import QuantExperts, Shards, snapshot_dir  # noqa: E402

spec = importlib.util.spec_from_file_location("a4", os.path.join(ROOT, "hybrid_attn", "a4.py"))
a4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a4)
from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import swizzle_blockscale  # noqa: E402

dev = torch.device("cuda:0")
sh = Shards(snapshot_dir())
cap = torch.load(args.dump)
H, I, E = 2560, 640, 512
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], device=dev)


def codes(b):                       # (n, D/2) u8 -> (n, D) values, low nibble first
    b = b.to(torch.int64)
    return torch.stack([E2M1[b & 15], E2M1[b >> 4]], -1).flatten(1)


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


res = {}
for li, c in cap.items():
    ex = QuantExperts(E, H, I, torch.nn.SiLU())
    ex.fill(li, sh)
    ex.place(dev, True)
    a13, a2, _ = a4.read_input_scales(li, E, sh)
    em = a4.A4Experts(ex, a13, a2, exact=True)
    x, idx = c["x"].to(dev), c["idx"].to(dev).to(torch.int32).contiguous()
    T, K = idx.shape
    cu = ex._cuts
    w13 = ex.blob[:, cu[0]:cu[1]].reshape(E, 2 * I, H // 2).contiguous()
    w13_scale = swizzle_blockscale(ex.blob[:, cu[1]:cu[2]].reshape(E, 2 * I, H // 16).contiguous().view(torch.float8_e4m3fn))
    w2 = ex.blob[:, cu[2]:cu[3]].reshape(E, H, I // 2).contiguous()
    w2_scale = swizzle_blockscale(ex.blob[:, cu[3]:cu[4]].reshape(E, H, I // 16).contiguous().view(torch.float8_e4m3fn))
    a13d, a2d = a13.to(dev), a2.to(dev)
    al1, al2 = (ex.gu_s2[:, 0] * a13d).contiguous(), (ex.dn_s2.reshape(-1) * a2d).contiguous()
    g1, g2 = (1.0 / a13d).contiguous(), (1.0 / a2d).contiguous()
    i32 = dict(dtype=torch.int32, device=dev)
    eo, bo = torch.empty(E + 1, **i32), torch.empty(E + 1, **i32)
    ps1, ps2 = torch.empty(E, 3, **i32), torch.empty(E, 3, **i32)
    a_map, c_map = torch.empty(T * K, **i32), torch.empty(T * K, **i32)
    ops.get_cutlass_moe_mm_data(idx, eo, ps1, ps2, a_map, c_map, E, I, H, bo, is_gated=True)
    a_s = ops.shuffle_rows(x, a_map)
    fp4_1, bs_1 = ops.scaled_fp4_experts_quant(a_s, g1, eo, bo, K)
    c1 = torch.empty(T * K, 2 * I, dtype=torch.bfloat16, device=dev)
    ops.cutlass_fp4_moe_mm(c1, fp4_1, w13, bs_1, w13_scale, al1, ps1, eo[:-1], bo[:-1])
    fp4_2, bs_2 = ops.silu_and_mul_scaled_fp4_experts_quant(c1, g2, eo, bo, K)
    c3 = torch.empty(T * K, H, dtype=torch.bfloat16, device=dev)
    ops.cutlass_fp4_moe_mm(c3, fp4_2, w2, bs_2, w2_scale, al2, ps2, eo[:-1], bo[:-1])
    torch.cuda.synchronize()
    off = eo.tolist()
    e_row = torch.repeat_interleave(torch.arange(E, device=dev), torch.tensor([off[e + 1] - off[e] for e in range(E)], device=dev))
    # emulation, stage by stage
    z1 = a4.quant(a_s.float(), g1[e_row].unsqueeze(-1), em.table)                       # q * s
    s1 = z1.view(-1, H // 16, 16).abs().amax(-1, keepdim=True)
    q1v, q1e = codes(fp4_1).view(-1, H // 16, 16), z1.view(-1, H // 16, 16)
    # compare codes through the block's own scale: q = z / s with s = max|z| / max|q|
    qmax = q1v.abs().amax(-1, keepdim=True)
    q1m = torch.where(s1 > 0, q1e * (qmax / s1.clamp_min(1e-30)), torch.zeros_like(q1e))
    c1e, c3e = torch.empty_like(c1), torch.empty_like(c3)
    g_, u_ = c1.float().chunk(2, dim=-1)
    z2 = a4.quant(F.silu(g_) * u_, g2[e_row].unsqueeze(-1), em.table)
    s2 = z2.view(-1, I // 16, 16).abs().amax(-1, keepdim=True)
    q2v, q2e = codes(fp4_2).view(-1, I // 16, 16), z2.view(-1, I // 16, 16)
    q2max = q2v.abs().amax(-1, keepdim=True)
    q2m = torch.where(s2 > 0, q2e * (q2max / s2.clamp_min(1e-30)), torch.zeros_like(q2e))
    # which arithmetic does the fused SiLU * up quantiser use?  codes equal to vLLM's for several candidates
    bf = lambda t: t.to(torch.bfloat16).float()  # noqa: E731
    cand = {"fp32 silu(g)*u": F.silu(g_) * u_, "bf16(silu(g)*u)": bf(F.silu(g_) * u_), "bf16(bf16(silu(g))*u)": bf(bf(F.silu(g_)) * u_),
            "g*sigmoid(g)*u": g_ * torch.sigmoid(g_) * u_, "g/(1+exp(-g))*u": g_ / (1 + torch.exp(-g_)) * u_,
            "bf16(g/(1+exp(-g)))*u": bf(g_ / (1 + torch.exp(-g_))) * u_, "bf16(sigmoid(g))*g*u": bf(torch.sigmoid(g_)) * g_ * u_,
            "f16(silu(g)*u)": (F.silu(g_) * u_).half().float(), "silu(g)*u, fma-free double": (F.silu(g_.double()) * u_.double()).float()}
    var = {}
    for name, hcand in cand.items():
        zc = a4.quant(hcand, g2[e_row].unsqueeze(-1), em.table).view(-1, I // 16, 16)
        sc = zc.abs().amax(-1, keepdim=True)
        qc = torch.where(sc > 0, zc * (q2max / sc.clamp_min(1e-30)), torch.zeros_like(zc))
        var[name] = [float(((qc - q2v).abs() < 1e-3).float().mean()), float(((qc - q2v).abs() < 1e-3).all(-1).float().mean())]
    # where do the fp32 candidate's codes differ: at block maxima (scale) or at rounding thresholds?
    bad = ~((q2m - q2v).abs() < 1e-3).all(-1)
    hb = (F.silu(g_) * u_).view(-1, I // 16, 16)
    var["_bad_blocks_scale_differs"] = float((q2max[bad].squeeze(-1) != q2e.abs().amax(-1)[bad] * 0 + q2max[bad].squeeze(-1)).float().mean()) if bad.any() else 0.0
    var["_bad_blocks_vllm_qmax"] = torch.bincount((q2max[bad].flatten() * 2).long(), minlength=13).tolist() if bad.any() else []
    var["_all_blocks_vllm_qmax"] = torch.bincount((q2max.flatten() * 2).long(), minlength=13).tolist()
    var["_bad_block_absmax_over_clip"] = float((hb.abs().amax(-1)[bad] * g2[e_row].unsqueeze(-1).expand(-1, I // 16)[bad] / (448 * 6)).median()) if bad.any() else 0.0
    used = [e for e in range(E) if off[e + 1] > off[e]]
    for cst in range(0, len(used), 16):
        ids = torch.tensor(used[cst:cst + 16], device=dev)
        gu, dn = em._weights(ids, dev)
        for j, e in enumerate(ids.tolist()):
            a, b = off[e], off[e + 1]
            c1e[a:b] = (F.linear(z1[a:b], gu[j]) * em.alpha1[e]).to(torch.bfloat16)
            c3e[a:b] = (F.linear(z2[a:b], dn[j]) * em.alpha2[e]).to(torch.bfloat16)
        del gu, dn
    r = {"pairs": T * K,
         "q1_codes_equal": float(((q1m - q1v).abs() < 1e-3).float().mean()), "q1_blocks_all_equal": float(((q1m - q1v).abs() < 1e-3).all(-1).float().mean()),
         "c1_rel": rel(c1e, c1), "c1_not_bit_equal": float((c1e.view(torch.int16) != c1.view(torch.int16)).float().mean()),
         "q2_codes_equal": float(((q2m - q2v).abs() < 1e-3).float().mean()), "q2_blocks_all_equal": float(((q2m - q2v).abs() < 1e-3).all(-1).float().mean()),
         "c3_rel_given_vllm_c1": rel(c3e, c3), "c3_not_bit_equal": float((c3e.view(torch.int16) != c3.view(torch.int16)).float().mean()),
         "x_clipped_share": float((codes(fp4_1).abs() == 6).float().mean()), "h_clipped_share": float((codes(fp4_2).abs() == 6).float().mean()),
         "q2_variants": var, "quant_err_x_rel": rel(z1 / g1[e_row].unsqueeze(-1), a_s), "quant_err_h_rel": rel(z2 / g2[e_row].unsqueeze(-1), F.silu(g_) * u_)}
    res[int(li)] = r
    print(li, json.dumps(r), flush=True)
    del ex, em, w13, w2, w13_scale, w2_scale
    torch.cuda.empty_cache()
json.dump(res, open(args.out, "w"), indent=1)
print("done", flush=True)
