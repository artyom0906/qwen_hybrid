"""hfa_native.cache on a real GPU with the real kernel, without vLLM's engine and without the model:

    python tests/gpu_check.py [--ctx 6000] [--steps 200] [--kernel auto]

Random Q / K / V / index queries / keys / compressor logits of one layer in the model's dimensions (24 / 2 heads of
256, 4 index heads of 128, bf16).  A context is prefilled in pieces of 2048 tokens and then stepped token by token;
every variant is compared with the torch reference of the kernel contract (backend None) on the same data:

  kernel        kernels/nv/hybrid.py forward (B200) / kernels/sm120 (RTX 5090), bf16 output
  launcher      nv_launch.NvLauncher (B200 only), fp32 output
  launcher+coop the same with vLLM's cooperative_topk for the selection of the decode steps

and timed: microseconds per decode step of one layer (host + device, synchronised once at the end).
"""
import argparse
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--ctx", type=int, default=6000)
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--kernel", default="auto")
ap.add_argument("--ref-chunk", type=int, default=1024, help="queries per piece of the torch reference (memory)")
ap.add_argument("--long", type=int, default=0, help="also time decode steps on a context of this many tokens")
args = ap.parse_args()

import hfa_native  # noqa: E402,F401
from hybrid_attn.core import HybridConfig  # noqa: E402

from hfa_native import cache as C  # noqa: E402
from hfa_native.hub import load_backend  # noqa: E402

C.SEL_CHUNK = args.ref_chunk
dev = torch.device("cuda:0")
H, HKV, D, HI, DI = 24, 2, 256, 4, 128
bf = torch.bfloat16
backend, kname = load_backend(args.kernel, dev)
print("device", torch.cuda.get_device_name(0), "kernel", kname, flush=True)
try:
    import vllm._custom_ops  # noqa: F401  (registers torch.ops._C.cooperative_topk)
    has_coop = hasattr(torch.ops._C, "cooperative_topk") and torch.cuda.get_device_capability(0)[0] in (9, 10)
except Exception as e:  # noqa: BLE001
    has_coop = False
    print("no vllm ops:", e)


def data(T, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g, device=dev)  # noqa: E731
    return dict(q=(rn(T, H, D) * 0.5).to(bf), k=(rn(T, HKV, D) * 0.5).to(bf), v=rn(T, HKV, D).to(bf), qi=rn(T, HI, DI),
                key=rn(T, DI).to(bf), clg=rn(T, 4 * HKV))


def params(cfg, **kw):
    g = torch.Generator(device=dev).manual_seed(7)
    f = torch.arange(1, 33, device=dev)[None] * torch.arange(1 << 20, device=dev)[:, None] * 1e-4
    return C.LayerParams(cfg=cfg, n_heads=H, n_kv=HKV, head_dim=D, scaling=D ** -0.5,
                         k_ln_weight=torch.randn(DI, generator=g, device=dev) * 0.1, k_ln_eps=1e-6,
                         cos_sin_cache=torch.cat([f.cos(), f.sin()], -1),
                         cmp_bias=torch.full((H,), math.log(cfg.block), device=dev),
                         overlap_bias=torch.full((2, HKV), -4.0, device=dev), store_dtype=bf, **kw)


def run(P, x, ctx, steps, out_dtype, keep_lists=False, tier=None):
    from hfa_native import fused as FZ
    from hfa_native.tier import RawTier

    st = C.LayerCache(ctx + steps, RawTier(tier[0], tier[1], 4, ctx + steps) if tier else None)
    T = ctx + steps
    out = torch.empty(T, H, D, dtype=out_dtype, device=dev)
    a = 0
    P.keep_lists = keep_lists
    while a < ctx:
        b = min(a + 2048, ctx)
        C.attend(P, st, x["q"][a:b], x["k"][a:b], x["v"][a:b], x["qi"][a:b], x["key"][a:b], x["clg"][a:b], out[a:b])
        a = b
    lists = []
    P.keep_lists = False
    pre = P._tmpl.get("last_multi")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fz = FZ.usable(P, x["k"], x["key"], x["qi"], x["clg"])
    for i in range(ctx, T):
        if fz:
            FZ.attend_one(P, st, x["q"], x["k"], x["v"], x["qi"], x["key"], x["clg"], out, i)
        else:
            C.attend(P, st, x["q"][i:i + 1], x["k"][i:i + 1], x["v"][i:i + 1], x["qi"][i:i + 1], x["key"][i:i + 1],
                     x["clg"][i:i + 1], out[i:i + 1])
        if keep_lists:
            lists.append(P._tmpl["fused" if fz else "one"]["both"][0].clone())
    torch.cuda.synchronize()
    us = (time.perf_counter() - t0) / steps * 1e6
    st_pre = pre
    return out.float(), us, (lists, st_pre), st


def parts(both):
    """(raw token ids, compressed block ids) of a list row, as sets."""
    sp = SPLIT[0]
    v = both.tolist()
    return {e for e in v[:sp] if e >= 0}, {e for e in v[sp:] if e >= 0}


SPLIT = [0]


def rel(a, b):
    return ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-6))


res = {}
for name, cfg in (("plain", HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0)),
                  ("hybrid", HybridConfig(top_blocks=512, k_raw=64, window=128, sink=4))):
    x = data(args.ctx + args.steps, 1)
    SPLIT[0] = params(cfg, backend=None).split
    ref, us_ref, (l_ref, pre_ref), st_ref = run(params(cfg, backend=None), x, args.ctx, args.steps, torch.float32, True)
    variants = [("kernel", dict(backend=backend), bf)]
    from hfa_native.fused import Fused

    FU = Fused(dev)
    variants.append(("kernel_fused", dict(backend=backend, fused=FU), bf))
    variants.append(("kernel_fused_radix", dict(backend=backend, fused=FU, topk="radix"), bf))
    if kname == "ptx":                              # kernels/kernel_v2.cu instead of the nv kernel, same lists
        from hfa_native.ptx_launch import PtxLauncher

        PL = PtxLauncher(H, HKV, D, dev)
        variants.append(("ptx", dict(backend=backend, ptx=PL), torch.float32))
        variants.append(("ptx_fused_radix", dict(backend=backend, ptx=PL, fused=FU, topk="radix"), torch.float32))
        variants.append(("ptx_fused_radix_multi", dict(backend=backend, ptx=PL, fused=FU, topk="radix",
                                                        multi_kernel=True), torch.float32))
    if kname in ("nv", "ptx"):
        from hfa_native.nv_launch import NvLauncher

        L = NvLauncher(H, HKV, D, dev)
        variants.append(("launcher", dict(backend=backend, launcher=L), torch.float32))
        variants.append(("launcher_nosort", dict(backend=backend, launcher=L, sort_lists=False), torch.float32))
        if has_coop:
            variants.append(("launcher_coop", dict(backend=backend, launcher=L, topk="coop"), torch.float32))
        variants.append(("launcher_fused", dict(backend=backend, launcher=L, fused=FU), torch.float32))
        variants.append(("launcher_fused_radix", dict(backend=backend, launcher=L, fused=FU, topk="radix"), torch.float32))
        variants.append(("launcher_fused_radix_multi", dict(backend=backend, launcher=L, fused=FU, topk="radix",
                                                             multi_kernel=True), torch.float32))
        if has_coop:
            variants.append(("launcher_fused_coop_multi", dict(backend=backend, launcher=L, fused=FU, topk="coop",
                                                            multi_kernel=True), torch.float32))
    outs = {}
    for vname, kw, od in list(variants):                                 # the same with the raw K / V host tier
        if "fused_radix" in vname and "multi" not in vname:
            variants.append((vname + "_hosttier", dict(kw, _tier=(1024, 512)), od))
    for vname, kw, od in variants if backend is not None else []:
        try:
            kw = dict(kw)
            tier = kw.pop("_tier", None)
            P = params(cfg, **kw)
            run(P, x, args.ctx, 8, od, tier=tier)                        # compile / warm
            out, us, (lists, pre_v), st_v = run(P, x, args.ctx, args.steps, od, True, tier=tier)
            outs[vname] = out
            if tier:
                tabs_h = {"bitwise_equal_to_device_path": bool(torch.equal(out, outs[vname[:-9]])),
                          "tier": dict(st_v.tier.stats), "device_rows": st_v.n - st_v.base,
                          "host_gb": round(st_v.host_bytes() / 2 ** 30, 3)}
                st_v.tier.flush(st_v)
                st_v.K, st_v.V = st_v.tier.HK[:st_v.n].to(dev), st_v.tier.HV[:st_v.n].to(dev)   # for the table comparison
            tabs = {}
            for nm, n_ in (("K", st_v.n), ("V", st_v.n), ("KB", st_v.nb), ("KC", st_v.nb), ("VC", st_v.nb)):
                a_, b_ = getattr(st_v, nm), getattr(st_ref, nm)
                if a_ is not None and b_ is not None:
                    tabs[nm] = float((a_[:n_].float() - b_[:n_].float()).abs().max())
            r_pre, r_dec = rel(out[:args.ctx], ref[:args.ctx]), rel(out[args.ctx:], ref[args.ctx:])
            same = sum(parts(a) == parts(b) for a, b in zip(lists, l_ref))
            miss = sum(len(parts(b)[0] - parts(a)[0]) + len(parts(b)[1] - parts(a)[1]) for a, b in zip(lists, l_ref)) / max(len(lists), 1)
            res[f"{name}/{vname}"] = {
                "us_per_step": round(us, 1), "prefill_rel_mean": r_pre.mean().item(), "prefill_rel_max": r_pre.max().item(),
                "decode_rel_mean": r_dec.mean().item(), "decode_rel_max": r_dec.max().item(),
                "steps_with_the_same_list_set": f"{same}/{len(lists)}", "mean_missing_entries_per_step": round(miss, 2),
                "tables_max_abs_diff_vs_reference": tabs,
                "host_tier": tabs_h if tier else None,
                "last_prefill_piece_rows_with_the_same_lists": (
                    None if pre_v is None or pre_ref is None else
                    f"{sum(parts(a) == parts(b) for a, b in zip(pre_v, pre_ref))}/{pre_v.shape[0]}"),
                "stats": dict(P.stats)}
        except Exception as e:  # noqa: BLE001
            import traceback

            res[f"{name}/{vname}"] = {"error": traceback.format_exc()[-1500:]}
        print(name, vname, json.dumps(res[f"{name}/{vname}"])[:1200], flush=True)
    res[f"{name}/torch_reference_us_per_step"] = round(us_ref, 1)
    if args.long and backend is not None:
        xl = data(args.long + args.steps, 2)
        for vname, kw, od in variants[1:]:
            try:
                kw = dict(kw)
                tier = kw.pop("_tier", None)
                P = params(cfg, **kw)
                _, us, _, st = run(P, xl, args.long, args.steps, od, tier=tier)
                C.PROF, C.PROF_SYNC = {}, True
                run(P, xl, args.long, args.steps, od, tier=tier)
                prof, C.PROF, C.PROF_SYNC = C.PROF, None, False
                res[f"{name}/{vname}@{args.long}"] = {"us_per_step": round(us, 1), "sync_parts_us": {
                    k: round(v / args.steps * 1e6, 1) for k, v in prof.items() if k in ("append", "list", "launch")}}
            except Exception as e:  # noqa: BLE001
                import traceback

                res[f"{name}/{vname}@{args.long}"] = {"error": traceback.format_exc()[-1500:]}
            print(name, vname, args.long, json.dumps(res[f"{name}/{vname}@{args.long}"])[:600], flush=True)
        del xl
print(json.dumps(res, indent=1))
