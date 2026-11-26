# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for the hybrid_fa project; the original is in kernels/nv/hqsa_orig/.

"""Miles-compatible packed QSA forward and backward."""

from __future__ import annotations

import importlib
from functools import lru_cache

import torch
from torch import Tensor

from cudnn._device import device_info

from ._contract import check_inputs, check_tensor


def _implementation(q, direction):
    from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_requirement_error, cutedsl_state, cutedsl_too_old

    installed, version = cutedsl_state()
    if not installed or cutedsl_too_old(version):
        raise ImportError(cutedsl_requirement_error("QSA") or "QSA requires nvidia-cutlass-dsl")
    cc = device_info(q.device.index).compute_capability
    if cc not in ((10, 0), (10, 3), (10, 7)):
        raise NotImplementedError(f"QSA requires SM100, SM103 or SM107, got SM{cc[0]}{cc[1]}")
    reason = cutedsl_arch_requirement_error(cc)
    if reason:
        raise NotImplementedError(reason)
    arch = cc[0] * 10 + cc[1]
    family = 107 if arch == 107 else 100
    if direction == "bprop" and q.shape[1] == 12:
        family = 100
    return importlib.import_module(f".kernels.{direction}_sm{family}", __package__), arch


def _compact(sel_blocks, lo, hi, block_first, block_last, arch, stream):
    from ._metadata import compile_kernel

    ids = torch.empty(sel_blocks.shape, dtype=torch.int32, device=sel_blocks.device)
    counts = torch.empty((sel_blocks.shape[0],), dtype=torch.int32, device=sel_blocks.device)
    compile_kernel(arch)(sel_blocks, lo, hi, block_first, block_last, ids, counts, stream)
    return ids, counts


def _compact_backward(sel_blocks, lo, hi, block_first, block_last, arch, stream, kv_heads):
    if kv_heads == 1:
        from ._metadata import compile_group_kernel
        from .kernels.bprop_sm100 import NQ, BLK_BITS

        total, blocks = sel_blocks.shape
        if blocks > 1 << BLK_BITS:
            raise NotImplementedError(f"Paired QSA requires NB <= {1 << BLK_BITS} for block-owner encoding")
        groups = (total + NQ - 1) // NQ
        ids = torch.empty((groups, blocks), dtype=torch.int32, device=sel_blocks.device)
        counts = torch.empty(groups, dtype=torch.int32, device=sel_blocks.device)
        compile_group_kernel(arch, NQ, BLK_BITS)(sel_blocks, lo, hi, block_first, block_last, ids, counts, total, stream)
        return ids, counts
    return _compact(sel_blocks, lo, hi, block_first, block_last, arch, stream)


@lru_cache(maxsize=1)
def _forward_runtime():
    """Resolve forward imports after the DSL gate."""
    from cuda.bindings import driver as cuda
    from cudnn.api_base import TupleDict, _raw_stream
    from . import _forward

    return cuda, TupleDict, _raw_stream, _forward


def qsa_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sel_blocks: Tensor,
    lo: Tensor,
    hi: Tensor,
    blk_base: Tensor,
    tok_base: Tensor,
    block_first: Tensor,
    block_last: Tensor,
    scale: float,
    block_size: int = 4,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(out, out_fp32, lse)`` for packed THD QSA.

    Selection and inclusive token bounds follow Miles. Block spans and bases must
    describe the same packed sequences. See ``docs/fe-oss-apis/qsa.md``.
    """
    total, hq, hkv, _ = check_inputs(q, k, v, sel_blocks, lo, hi, blk_base, tok_base, block_first, block_last, scale, block_size)
    with torch.cuda.device(q.device):
        impl, arch = _implementation(q, "fprop")
        cuda, TupleDict, raw_stream, _forward = _forward_runtime()
        stream = cuda.CUstream(raw_stream(torch)(q.device.index))
        out, out_fp32 = torch.empty_like(q), torch.empty_like(q, dtype=torch.float32)
        lse = torch.empty((hq, total), dtype=torch.float32, device=q.device)
        _forward.launch(impl, arch, q, k, v, sel_blocks, lo, hi, blk_base, tok_base, block_first, block_last, out, out_fp32, lse, float(scale), stream)
        return TupleDict(out=out, out_fp32=out_fp32, lse=lse)


def qsa_backward(
    grad_out: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out_fp32: Tensor,
    lse: Tensor,
    sel_blocks: Tensor,
    lo: Tensor,
    hi: Tensor,
    blk_base: Tensor,
    tok_base: Tensor,
    block_first: Tensor,
    block_last: Tensor,
    scale: float,
    block_size: int = 4,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(dq, dk, dv)`` using forward's FP32 output and natural-log LSE."""
    total, hq, hkv, _ = check_inputs(q, k, v, sel_blocks, lo, hi, blk_base, tok_base, block_first, block_last, scale, block_size)
    check_tensor("grad_out", grad_out, q.shape, q.dtype, q.device, 16)
    check_tensor("out_fp32", out_fp32, q.shape, torch.float32, q.device, 16)
    check_tensor("lse", lse, (hq, total), torch.float32, q.device)
    with torch.cuda.device(q.device):
        impl, arch = _implementation(q, "bprop")
        import cutlass
        from cuda.bindings import driver as cuda
        from cudnn.api_base import TupleDict

        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        compiled = impl.compile_kernel(cutlass.BFloat16, hq, hkv, arch)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        scratch = {
            "delta": torch.empty((total, hq), dtype=torch.float32, device=q.device),
            "dq_acc": torch.empty_like(q, dtype=torch.float32),
            "dk_acc": torch.empty_like(k, dtype=torch.float32),
            "dv_acc": torch.empty_like(v, dtype=torch.float32),
        }
        ids, counts = _compact_backward(sel_blocks, lo, hi, block_first, block_last, arch, stream, hkv)
        num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        impl.launch(
            compiled, grad_out, q, k, v, out_fp32, lse, ids, counts, lo, hi, block_first, block_last, dq, dk, dv, scratch, float(scale), stream, num_sms
        )
        return TupleDict(dq=dq, dk=dk, dv=dv)


def _rows_check(q, k, v, ids, counts):
    total, hq, dim = q.shape
    rows, hkv, _ = k.shape
    if dim != 256 or (hq, hkv) != (24, 2) or q.dtype != torch.bfloat16:
        raise NotImplementedError("rows-mode QSA requires BF16, D = 256 and 24/2 heads")
    check_tensor("q", q, (total, hq, dim), torch.bfloat16, q.device, 16)
    for name, tensor in (("k", k), ("v", v)):
        check_tensor(name, tensor, (rows, hkv, dim), torch.bfloat16, q.device, 16)
    if ids.ndim != 2 or ids.shape[0] != total or ids.shape[1] < 1:
        raise ValueError("ids must have shape [T, capacity >= 1]")
    check_tensor("ids", ids, ids.shape, torch.int32, q.device)
    check_tensor("counts", counts, (total,), torch.int32, q.device)
    return total, hq, hkv


def qsa_rows_forward(q: Tensor, k: Tensor, v: Tensor, ids: Tensor, counts: Tensor, scale: float):
    """Rows mode of the gathered forward: query t attends the rows ``ids[t, :counts[t]]`` of k / v (``-1`` = empty
    slot), one key per entry, no blocks, spans or bounds.  k / v: [R, Hkv, 256] with any R.  Returns
    ``(out, out_fp32, lse)`` like ``qsa_forward``."""
    total, hq, hkv = _rows_check(q, k, v, ids, counts)
    with torch.cuda.device(q.device):
        _, arch = _implementation(q, "fprop")
        import cutlass
        from cuda.bindings import driver as cuda
        from cudnn.api_base import TupleDict
        from .kernels import fprop_sm100

        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        compiled = fprop_sm100.compile_rows_kernel(cutlass.BFloat16, hq, hkv, arch)
        out, out_fp32 = torch.empty_like(q), torch.empty_like(q, dtype=torch.float32)
        lse = torch.empty((hq, total), dtype=torch.float32, device=q.device)
        compiled(q, k, v, out, out_fp32, lse, ids, counts, cutlass.Float32(float(scale)), stream)
        return TupleDict(out=out, out_fp32=out_fp32, lse=lse)


def qsa_hyb_forward(q: Tensor, k: Tensor, v: Tensor, kc: Tensor, vc: Tensor, ids: Tensor, counts: Tensor, split: int, bias: Tensor, scale: float):
    """Hybrid forward, ONE softmax over two tables: query t attends ``ids[t, :counts[t]]`` (``-1`` = empty slot
    anywhere); the entries ``< split`` are rows of k / v, the entries ``>= split`` rows of kc / vc whose scores get
    ``+ bias[query head]`` (natural-log units, fp32 [Hq]).  ``split`` must be a multiple of 8.  Returns
    ``(out, out_fp32, lse)``, lse = the log-sum-exp over both kinds of keys, bias included."""
    total, hq, hkv = _rows_check(q, k, v, ids, counts)
    for name, tensor in (("kc", kc), ("vc", vc)):
        check_tensor(name, tensor, (kc.shape[0], hkv, 256), torch.bfloat16, q.device, 16)
    check_tensor("bias", bias, (hq,), torch.float32, q.device, 16)
    if split % 8 or not 0 <= split <= ids.shape[1]:
        raise ValueError("split must be a multiple of 8 inside the list")
    with torch.cuda.device(q.device):
        _, arch = _implementation(q, "fprop")
        import cutlass
        from cuda.bindings import driver as cuda
        from cudnn.api_base import TupleDict
        from .kernels import fprop_sm100

        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        compiled = fprop_sm100.compile_hyb_kernel(cutlass.BFloat16, hq, hkv, arch)
        out, out_fp32 = torch.empty_like(q), torch.empty_like(q, dtype=torch.float32)
        lse = torch.empty((hq, total), dtype=torch.float32, device=q.device)
        compiled(q, k, v, kc, vc, out, out_fp32, lse, ids, counts, bias, cutlass.Int32(int(split)), cutlass.Float32(float(scale)), stream)
        return TupleDict(out=out, out_fp32=out_fp32, lse=lse)


def qsa_rows_backward(grad_out: Tensor, q: Tensor, k: Tensor, v: Tensor, out_fp32: Tensor, lse: Tensor, ids: Tensor, counts: Tensor, scale: float):
    """Rows mode of the backward (see ``qsa_rows_forward``): returns ``(dq, dk, dv, dsum)``, dk / dv shaped like
    k / v; dsum fp32 [Hq] = sum over the queries and the rows of dS = scale * dL/dscore, i.e. ``scale`` times the
    gradient of a per-head bias added to the scores of these rows."""
    total, hq, hkv = _rows_check(q, k, v, ids, counts)
    check_tensor("grad_out", grad_out, q.shape, q.dtype, q.device, 16)
    check_tensor("out_fp32", out_fp32, q.shape, torch.float32, q.device, 16)
    check_tensor("lse", lse, (hq, total), torch.float32, q.device)
    with torch.cuda.device(q.device):
        _, arch = _implementation(q, "bprop")
        import cutlass
        from cuda.bindings import driver as cuda
        from cudnn.api_base import TupleDict
        from .kernels import bprop_sm100_base
        from .kernels.bprop_helpers import launch_backward

        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        compiled = bprop_sm100_base.compile_kernel(cutlass.BFloat16, hq, hkv, arch, row_ids=True)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        scratch = {
            "delta": torch.empty((total, hq), dtype=torch.float32, device=q.device),
            "dq_acc": torch.empty_like(q, dtype=torch.float32),
            "dk_acc": torch.empty_like(k, dtype=torch.float32),
            "dv_acc": torch.empty_like(v, dtype=torch.float32),
        }
        num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        dsum = torch.zeros(hq, dtype=torch.float32, device=q.device)
        # lo / hi / first / last are not read in rows mode: counts stands in for all four
        launch_backward(
            compiled, grad_out, q, k, v, out_fp32, lse, ids, counts, counts, counts, counts, counts, dq, dk, dv, scratch, float(scale), stream, num_sms, (dsum,)
        )
        return TupleDict(dq=dq, dk=dk, dv=dv, dsum=dsum)


def qsa_hyb_backward(
    grad_out: Tensor, q: Tensor, k: Tensor, v: Tensor, kc: Tensor, vc: Tensor, out_fp32: Tensor, lse: Tensor, ids: Tensor, counts: Tensor, split: int,
    bias: Tensor, scale: float, more=(), num_sms=None,
):  # fmt: skip
    """more: further parts (ids, counts, split, offs) = entries ids[q, offs[q] : offs[q] + counts[q]], each run as one more launch of the
    main kernel that adds into the same accumulators (the kernel adds its dQ to dq_acc, which the prep pass zeroes).
    Backward of ``qsa_hyb_forward`` in ONE launch (same ``ids / counts / split / bias``; ``out_fp32`` and ``lse``
    from that forward): returns ``(dq, dk, dv, dkc, dvc, dsum)``.  dk / dv and dkc / dvc are views of one tensor
    [R + Rc, Hkv, 256]; dsum fp32 [Hq] = sum over the queries and the kc / vc rows of dS = scale * dL/dscore, i.e.
    ``scale`` times the gradient of ``bias``."""
    total, hq, hkv = _rows_check(q, k, v, ids, counts)
    rows, crows = k.shape[0], kc.shape[0]
    for name, tensor in (("kc", kc), ("vc", vc)):
        check_tensor(name, tensor, (crows, hkv, 256), torch.bfloat16, q.device, 16)
    check_tensor("bias", bias, (hq,), torch.float32, q.device, 16)
    check_tensor("grad_out", grad_out, q.shape, q.dtype, q.device, 16)
    check_tensor("out_fp32", out_fp32, q.shape, torch.float32, q.device, 16)
    check_tensor("lse", lse, (hq, total), torch.float32, q.device)
    if split % 4 or not 0 <= split <= ids.shape[1]:
        raise ValueError("split must be a multiple of 4 inside the list")
    with torch.cuda.device(q.device):
        _, arch = _implementation(q, "bprop")
        import cutlass
        from cuda.bindings import driver as cuda
        from cudnn.api_base import TupleDict
        from .kernels import bprop_sm100_base

        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        compiled = bprop_sm100_base.compile_hyb_kernel(cutlass.BFloat16, hq, hkv, arch)
        dq = torch.empty_like(q)
        dk_all = torch.empty((rows + crows, hkv, 256), dtype=q.dtype, device=q.device)
        dv_all = torch.empty_like(dk_all)
        delta = torch.empty((total, hq), dtype=torch.float32, device=q.device)
        dq_acc = torch.empty_like(q, dtype=torch.float32)
        dk_acc, dv_acc = torch.empty_like(dk_all, dtype=torch.float32), torch.empty_like(dk_all, dtype=torch.float32)
        dsum = torch.zeros(hq, dtype=torch.float32, device=q.device)
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        blocks = max(1, min(sms * 8, (q.numel() // 8 + 255) // 256))
        num_sms = num_sms or sms
        compiled["prep"](out_fp32, grad_out, delta, dq_acc, dk_acc, dv_acc, blocks, stream)
        compiled["main"](
            q, k, v, kc, vc, grad_out, lse, delta, dq_acc, dk_acc, dv_acc, ids, counts, torch.zeros_like(counts), dsum, bias, int(split), float(scale),
            min(total, num_sms), stream
        )  # fmt: skip
        if more and "dqstore" in bprop_sm100_base.ABL:
            raise RuntimeError("several launches need the kernel that adds dQ")
        for ids_b, counts_b, split_b, offs_b in more:
            compiled["main"](
                q, k, v, kc, vc, grad_out, lse, delta, dq_acc, dk_acc, dv_acc, ids_b, counts_b, offs_b, dsum, bias, int(split_b), float(scale),
                min(total, num_sms), stream
            )  # fmt: skip
        compiled["finish"](dq_acc, dk_acc, dv_acc, dq, dk_all, dv_all, blocks, stream)
        return TupleDict(dq=dq, dk=dk_all[:rows], dv=dv_all[:rows], dkc=dk_all[rows:], dvc=dv_all[rows:], dsum=dsum)
