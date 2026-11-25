"""hybrid_attn.a4 against vLLM's real NVFP4 MoE kernels (run in the vLLM venv, one GPU).

For every dumped layer (experiments/a4_dump.py: real expert inputs and routing) the layer's packed experts are read
from the checkpoint, laid out the way vLLM's VLLM_CUTLASS backend does (stacked gate|up codes, swizzled block
scales, alphas = weight_scale_2 * input_scale, gscale = 1 / input_scale) and pushed through vLLM's own
`run_cutlass_moe_fp4` (scaled_fp4_experts_quant -> cutlass_fp4_moe_mm -> silu_and_mul_scaled_fp4_experts_quant ->
cutlass_fp4_moe_mm).  Same inputs through A4Experts (bf16 and fp32 GEMMs) and through the stock W4A16 module.

  python experiments/a4_kernel_check.py --dump runs/long/a4_dump.pt --out runs/long/a4_kernel_check.json
"""
import argparse
import json
import os
import sys

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--dump", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
from flashnext.loader import QuantExperts, Shards, snapshot_dir  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("a4", os.path.join(ROOT, "hybrid_attn", "a4.py"))
a4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a4)
from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import MoEActivation  # noqa: E402
from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import run_cutlass_moe_fp4  # noqa: E402
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import swizzle_blockscale  # noqa: E402

dev = torch.device("cuda:0")
sh = Shards(snapshot_dir())
cap = torch.load(args.dump)
H, I, E = 2560, 640, 512


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


res = {"layers": {}}
for li, c in cap.items():
    ex = QuantExperts(E, H, I, torch.nn.SiLU())
    ex.fill(li, sh)
    ex.place(dev, True)
    a13, a2, ne = a4.read_input_scales(li, E, sh)
    x, idx, w = c["x"].to(dev), c["idx"].to(dev), c["w"].to(dev)
    T, K = idx.shape
    cu = ex._cuts
    w13 = ex.blob[:, cu[0]:cu[1]].reshape(E, 2 * I, H // 2).contiguous()
    w13_scale = swizzle_blockscale(ex.blob[:, cu[1]:cu[2]].reshape(E, 2 * I, H // 16).contiguous().view(torch.float8_e4m3fn))
    w2 = ex.blob[:, cu[2]:cu[3]].reshape(E, H, I // 2).contiguous()
    w2_scale = swizzle_blockscale(ex.blob[:, cu[3]:cu[4]].reshape(E, H, I // 16).contiguous().view(torch.float8_e4m3fn))
    a13d, a2d = a13.to(dev), a2.to(dev)
    g1 = (ex.gu_s2[:, 0] * a13d).contiguous()
    g2 = (ex.dn_s2.reshape(-1) * a2d).contiguous()
    outs = {}
    for tag, ids_ in (("i32", idx.to(torch.int32)), ("i64", idx)):
        try:
            out = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
            ws13 = torch.empty(T * K, max(2 * I, H), dtype=torch.bfloat16, device=dev)
            ws2 = torch.empty(T * K, I, dtype=torch.bfloat16, device=dev)
            run_cutlass_moe_fp4(output=out, a=x.clone(), a1_gscale=(1.0 / a13d).contiguous(), w1_fp4=w13, w1_blockscale=w13_scale,
                                w1_alphas=g1, a2_gscale=(1.0 / a2d).contiguous(), w2_fp4=w2, w2_blockscale=w2_scale, w2_alphas=g2,
                                topk_weights=w.clone(), topk_ids=ids_.contiguous(), activation=MoEActivation.SILU, workspace13=ws13,
                                workspace2=ws2, m=T, n=I, k=H, e=E, device=dev)
            torch.cuda.synchronize()
            outs[tag] = out
        except Exception as e_:
            outs[tag] = repr(e_)[:300]
    m = a4.A4Experts(ex, a13, a2, exact=False)
    o_a4 = m(x, idx, w)                       # bf16 GEMMs
    m.exact, m.tf32 = True, False
    o_fp32 = m(x, idx, w)                     # fp32 GEMMs without TF32
    m.tf32 = True
    o_a4x = m(x, idx, w)                      # the default: fp32 accumulation on tensor cores
    o_16 = ex(x, idx, w)
    r = {"T": T, "input_scale_gate_ne_up": ne, "a4_vs_a4x": rel(o_a4, o_a4x), "tf32_vs_plain_fp32": rel(o_a4x, o_fp32),
         "tf32_vs_plain_fp32_not_bit_equal": float((o_a4x.view(torch.int16) != o_fp32.view(torch.int16)).float().mean()), "a4_vs_w4a16": rel(o_a4, o_16),
         "w4a16_recomputed_vs_dump": rel(o_16, c["w4a16"].to(dev))}
    for tag, o in outs.items():
        if isinstance(o, str):
            r[f"vllm_{tag}_error"] = o
            continue
        r[f"vllm_{tag}_vs_a4"] = rel(o_a4, o)
        r[f"vllm_{tag}_vs_a4x"] = rel(o_a4x, o)
        r[f"vllm_{tag}_vs_w4a16"] = rel(o_16, o)
        r[f"vllm_{tag}_not_bit_equal_a4x"] = float((o.view(torch.int16) != o_a4x.view(torch.int16)).float().mean())
        r[f"vllm_{tag}_finite"] = bool(torch.isfinite(o.float()).all())
        # single (token, expert) pairs: the largest per-token deviation
        pt = ((o.float() - o_a4x.float()).norm(dim=-1) / o.float().norm(dim=-1))
        r[f"vllm_{tag}_per_token_rel_a4x"] = {"median": float(pt.median()), "max": float(pt.max())}
    res["layers"][int(li)] = r
    print(li, json.dumps(r), flush=True)
    del ex, w13, w13_scale, w2, w2_scale, m
    torch.cuda.empty_cache()
json.dump(res, open(args.out, "w"), indent=1)
print("done", flush=True)
