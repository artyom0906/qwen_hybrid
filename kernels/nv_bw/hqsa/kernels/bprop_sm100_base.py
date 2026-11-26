# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for the hybrid_fa project; the original is in kernels/nv/hqsa_orig/.
# Adapted from sdpa/bwd/kernels/sm100/bprop_sparse_d256_f16.py.

"""Native packed QSA backward for Blackwell SM100/103.

Each CTA reuses gathered K/V blocks across 12 or 24 query heads.
The pipeline overlaps score, derivative, and gradient tensor-core work.
"""

import hashlib
import os
from pathlib import Path

import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
from cutlass._mlir.dialects import arith
from cuda.bindings import driver as cuda_driver
from cutlass.cute.runtime import make_fake_stream
from cutlass.experimental import primitives as prims

from cutlass.experimental.cuda import tensor_map as tmap

from cudnn.frost.compiled_cache import compile_cached, template_key
from cudnn.frost.tile_dsl.tma import TMA_L2_EVICT_LAST, opaque_i64, tma_gather4

FROST_SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


I32 = cutlass.Int32
I64 = cutlass.Int64
F32 = cutlass.Float32
BF16 = cutlass.BFloat16

GQ = 12
D = 256
LOG2E = 1.4426950408889634

NTHREADS = 768 if "dr16" in os.environ.get("HFA_BW", "").split(",") else 512  # dr16: 16 drain warps, 2 slices each
# experiment switches of the nv_bw copy (comma list in $HFA_BW); they enter the compile cache key
ABL = frozenset(x for x in os.environ.get("HFA_BW", "").split(",") if x)
ABL_KEY = ",".join(sorted(ABL))
NCOMP = 1 if "c1" in ABL else 2 if "c2" in ABL else 3  # bf16 parts of dS in the dQ MMAs
# Use whole 16-row dQ steps within the three operand stages.
CHB = 12 if "chb12" in ABL else 8 if "chb8" in ABL else 10


OFF_Q = 0  # Reserve 32 shared rows per slab; MMA padding stays zero.
OFF_DO = 16384
QSLAB = 4096
OFF_K = 32768  # MMA row = 8 * block + 2 * token + head, so one block covers both KV heads
BLK_SMEM = 4096  # Four slabs of eight SW128 rows per gathered block.
SLAB = 1024
K_STAGE = CHB * BLK_SMEM  # blocks sit at the 8-row-group stride of the MMA operand
OFF_V = OFF_K + 2 * K_STAGE
OFF_DS = OFF_V + K_STAGE
DS_BYTES = 6144 if CHB == 10 else CHB * 384
NDRAIN = 16 if "dr16" in ABL else 8
EP_BYTES = 4096
OFF_EP = OFF_DS + NCOMP * DS_BYTES
SMEM_BYTES = OFF_EP + NDRAIN * EP_BYTES
# rows mode with g_dsum: 12 fp32 per MMA row (128 rows), the running sum of dS of the lane that owns the row
OFF_DSUM = SMEM_BYTES
DSUM_BYTES = 128 * 48 if CHB == 10 else CHB * 8 * 48

TM_S = 0
TM_DP = 32
TM_PT = 64
TM_DST = 96
TM_DQ = 128
TM_SL = 192
NSL = 5  # the most 64-column dV/dK slices that fit in the 512 TMEM columns after TM_SL
L2_EVICT_FIRST = 0x12F0000000000000
TM_COLS = 512

Q_BOX_BYTES = 24 * 128


@cute.jit
def _wait(bar, parity):
    while not prims.mbarrier_try_wait_parity(bar, parity):
        pass


@cute.jit
def _select_i64(p, a, b):
    return I64(arith.select(p.ir_value(), I64(a).ir_value(), I64(b).ir_value()))


def _desc(addr, lbo, sbo, swz):
    return prims.Tcgen05SmemDesc.build(start_address=addr, leading_byte_offset=lbo, stride_byte_offset=sbo, layout=swz)


@cute.jit
def _bwd_slice(j, cgb, pb, b_le, b_lf, tmem_raw, d_do_mn, d_q_mn, idesc_kv, HKV: cutlass.Constexpr[int]):
    gs = cgb * 8 + j
    slot = gs % NSL
    _wait(b_le.subview(slot), ((gs // NSL) & 1) ^ 1)
    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
    d_sl = prims.make_tmem_ptr(tmem_raw + (TM_SL + slot * 64), F32)
    if prims.elect_sync():
        for k2 in cutlass.range_constexpr(1 if HKV == 1 else 2):
            if cutlass.const_expr(j < 4):
                a_op = prims.make_tmem_ptr(tmem_raw + (TM_PT + pb * 16 + k2 * 8), BF16)
                b_op = d_do_mn.advance_start_address(j * QSLAB + k2 * 2048)
            else:
                a_op = prims.make_tmem_ptr(tmem_raw + (TM_DST + pb * 16 + k2 * 8), BF16)
                b_op = d_q_mn.advance_start_address((j - 4) * QSLAB + k2 * 2048)
            prims.tcgen05_mma(
                prims.Tcgen05MMAKind.F16,
                prims.CTAGroup.CTA_1,
                d_sl,
                a_op,
                b_op,
                idesc_kv,
                k2 > 0,
            )
        prims.tcgen05_commit(b_lf.subview(slot), group=prims.CTAGroup.CTA_1)


# Block-diagonal masking shares each gathered block across both KV heads.
@cute.kernel
def frost_qsa_bprop_sm100(
    tma_q: cutlass.GridConstant[cuda.TensorMap],
    tma_do: cutlass.GridConstant[cuda.TensorMap],
    tma_k: cutlass.GridConstant[cuda.TensorMap],
    tma_v: cutlass.GridConstant[cuda.TensorMap],
    tma_kc: cutlass.GridConstant[cuda.TensorMap],
    tma_vc: cutlass.GridConstant[cuda.TensorMap],
    tma_kb: cutlass.GridConstant[cuda.TensorMap],
    tma_vb: cutlass.GridConstant[cuda.TensorMap],
    g_sparse_dv_acc: cute.Tensor,
    g_lse: cute.Tensor,
    g_delta: cute.Tensor,
    g_dq: cute.Tensor,
    g_sparse_dk_acc: cute.Tensor,
    g_sparse_blocks: cute.Tensor,
    g_counts: cute.Tensor,
    g_lo: cute.Tensor,
    g_hi: cute.Tensor,
    g_first: cute.Tensor,
    g_last: cute.Tensor,
    T: I32,
    KT: I32,
    KC: I32,
    split: I32,
    nctas: I32,
    scale: F32,
    HQ: cutlass.Constexpr[int],
    HKV: cutlass.Constexpr[int],
    nonfinite,
    ROWS: cutlass.Constexpr[bool] = False,
    g_dsum=None,
    g_bias=None,
):
    # HYBRID (g_bias is not None; needs ROWS and g_dsum): one list over TWO tables.  The entries < split (a multiple
    # of 4, so a block slot never mixes) are rows of K / V (KT rows, tma_k / tma_v), the entries >= split rows of
    # Kc / Vc (KC rows, tma_kc / tma_vc) whose scores get + g_bias[query head] (fp32 [HQ], natural-log units) inside
    # P; g_lse is the lse over both kinds.  The accumulators hold KT + KC rows: the gradient of row x of Kc / Vc is
    # added to row KT + x.  g_dsum sums dS over the compressed rows only.  A raw slot whose four entries are four
    # consecutive tokens is loaded with one tiled 8-row box of tma_kb / tma_vb (the block-mode 4-D maps of K / V)
    # instead of eight gather4.  Outside this mode tma_kc / tma_vc / tma_kb / tma_vb, KC and split are not read.
    # ROWS: g_sparse_blocks[query, :g_counts[query]] are K/V ROW ids (-1 = empty slot), one key per entry; four
    # consecutive entries share a block slot (gathered with tile::gather4, tma_k / tma_v are 2-D row maps of
    # [KT * HKV, 256]); lo / hi / first / last are not read.  KT = rows of K/V (T of the queries otherwise).
    # g_dsum (fp32 [HQ], zeroed by the caller): += sum over all queries and rows of dS (= scale * dL/dscore), per
    # query head -- the gradient of a per-head logit bias on these rows, times scale.
    if cutlass.const_expr(nonfinite is not None):
        if nonfinite[0] == 0:
            cute.arch.nvvm.exit()
    HYB = cutlass.const_expr(g_bias is not None)
    hint_ld = cutlass.Int64(L2_EVICT_FIRST)
    tidx, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    warp = cute.arch.warp_idx()
    lane = tidx % 32

    smem_bytes = SMEM_BYTES + (DSUM_BYTES if cutlass.const_expr(g_dsum is not None) else 0)
    smem = cutlass.Array(I32, smem_bytes // 4, space=cutlass.AddressSpace.smem, alignment=1024)
    b_qf = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    b_qe = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    b_kf = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    b_ke = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    b_kr = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    b_vf = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    b_ve = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    b_sf = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    b_pf = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    b_pe = cutlass.Array(cutlass.Int64, 2, space=cutlass.AddressSpace.smem, alignment=8)
    b_lf = cutlass.Array(cutlass.Int64, NSL, space=cutlass.AddressSpace.smem, alignment=8)
    b_le = cutlass.Array(cutlass.Int64, NSL, space=cutlass.AddressSpace.smem, alignment=8)
    b_dqf = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    b_dqe = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
    tmem_slot = cutlass.Array(I32, 1, space=cutlass.AddressSpace.smem, alignment=4)

    # Keep unused K rows finite for the masked dQ MMA.
    zero4 = cutlass.Vector.from_elements([I32(0), I32(0), I32(0), I32(0)], I32)
    sbase = smem.data_ptr()
    for it in cutlass.range(tidx, smem_bytes // 16, NTHREADS, unroll=1):
        (sbase + it * 4).store(zero4, alignment=16)

    if warp == 0:
        if prims.elect_sync():
            prims.prefetch_tensormap(tma_q.get_ptr())
            prims.prefetch_tensormap(tma_do.get_ptr())
            prims.prefetch_tensormap(tma_k.get_ptr())
            prims.prefetch_tensormap(tma_v.get_ptr())
            if cutlass.const_expr(HYB):
                prims.prefetch_tensormap(tma_kc.get_ptr())
                prims.prefetch_tensormap(tma_vc.get_ptr())
                prims.prefetch_tensormap(tma_kb.get_ptr())
                prims.prefetch_tensormap(tma_vb.get_ptr())
            prims.mbarrier_init(b_qf, 1)
            prims.mbarrier_init(b_qe, 1)
            for s in cutlass.range_constexpr(2):
                prims.mbarrier_init(b_kf.subview(s), 1)
                prims.mbarrier_init(b_ke.subview(s), 1)
                prims.mbarrier_init(b_kr.subview(s), 1)
                prims.mbarrier_init(b_pf.subview(s), 4)
                prims.mbarrier_init(b_pe.subview(s), 1)
            prims.mbarrier_init(b_sf, 1)
            prims.mbarrier_init(b_vf, 1)
            prims.mbarrier_init(b_ve, 1)
            for s in cutlass.range_constexpr(NSL):
                prims.mbarrier_init(b_lf.subview(s), 1)
                prims.mbarrier_init(b_le.subview(s), 4)
            prims.mbarrier_init(b_dqf, 1)
            prims.mbarrier_init(b_dqe, 4)
    if warp == 2:
        prims.tcgen05_alloc(tmem_slot, TM_COLS, group="cta_1")
        prims.tcgen05_relinquish_alloc_permit(group="cta_1")
    prims.fence_mbarrier_init()
    prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
    prims.barrier_cta_sync(0)

    tmem_raw = tmem_slot.load()
    tmem_col0 = tmem_raw & I32(0xFFFF)
    tmem_row0 = tmem_raw >> I32(16)

    p_lse = g_lse.iterator.raw_ptr()
    p_delta = g_delta.iterator.raw_ptr()
    p_dq = g_dq.iterator.raw_ptr()
    p_sparse_dk_acc = g_sparse_dk_acc.iterator.raw_ptr()
    p_sparse_dv_acc = g_sparse_dv_acc.iterator.raw_ptr()
    p_sparse_blocks = g_sparse_blocks.iterator.raw_ptr()
    p_counts = g_counts.iterator.raw_ptr()
    p_lo = g_lo.iterator.raw_ptr()
    p_hi = g_hi.iterator.raw_ptr()
    p_first = g_first.iterator.raw_ptr()
    p_last = g_last.iterator.raw_ptr()
    capacity = I64(g_sparse_blocks.shape[1])

    # Each role fits the 128-register budget.
    wg = warp // 4
    if wg == 0:
        # The TMA unit zero-fills tokens past T, which keeps the masked rows of a tail block finite.
        # HYBRID: two loader warps run this loop, warp 0 issues Q / dO and K, warp 3 issues V (the V stage is released
        # as soon as the dP MMAs of the previous chunk are done, see the b_ve commit), so the 2 x 80 gather4 requests
        # of a compressed chunk are issued in parallel and neither waits behind the other.  Otherwise warp 0 loads all.
        ldw = warp
        if cutlass.const_expr(HYB):
            if warp == 3:
                ldw = I32(0)
        if ldw == 0:
            ld_k = warp == 0
            ld_v = warp == (3 if cutlass.const_expr(HYB) else 0)
            gc = I32(0)
            nq = I32(0)
            for qq in cutlass.range(bid, T, nctas, unroll=1):
                qi = qq
                nblk = (p_counts + (qi // 2 if cutlass.const_expr(nonfinite is not None) else qi)).load()
                nrow = nblk
                if cutlass.const_expr(ROWS):
                    nblk = (nrow + 3) // 4
                if nblk > 0:
                    lrow = p_sparse_blocks + I64(qi // 2 if cutlass.const_expr(nonfinite is not None) else qi) * capacity
                    if cutlass.const_expr(HYB):
                        # g_lo[query] = first entry of this launch's part of the query's list (see hybrid.py, bins)
                        lrow = lrow + I64((p_lo + qi).load())
                    nchunks = (nblk + (CHB - 1)) // CHB
                    if ld_k:
                        _wait(b_qe, (nq & 1) ^ 1)
                        if prims.elect_sync():
                            prims.mbarrier_arrive_expect_tx(b_qf, 8 * Q_BOX_BYTES)
                            for s in cutlass.range_constexpr(4):
                                prims.cp_async_bulk_tensor_shared_cta_global(
                                    sbase + (OFF_Q + s * QSLAB) // 4,
                                    tma_q.get_ptr(),
                                    (s * 64, 0, qi),
                                    b_qf,
                                )
                                prims.cp_async_bulk_tensor_shared_cta_global(
                                    sbase + (OFF_DO + s * QSLAB) // 4,
                                    tma_do.get_ptr(),
                                    (s * 64, 0, qi),
                                    b_qf,
                                )
                    # Prefetch the next chunk with in-bounds index loads.
                    m0 = lane
                    if m0 >= nblk:
                        m0 = I32(0)
                    xnext = (lrow + m0).load()
                    for c in cutlass.range(nchunks, unroll=1):
                        cgc = gc + c
                        st = cgc & 1
                        kpar = (cgc >> 1) & 1
                        xcur = xnext
                        if c + 1 < nchunks:
                            m1 = (c + 1) * CHB + lane
                            if m1 >= nblk:
                                m1 = I32(0)
                            xnext = (lrow + m1).load()
                        m = c * CHB + lane
                        blk = xcur
                        if cutlass.const_expr(nonfinite is not None):
                            blk = blk & I32((1 << 28) - 1)
                        ok = m < nblk
                        if lane >= CHB:
                            ok = False
                        nval = nblk - c * CHB
                        if nval > CHB:
                            nval = I32(CHB)
                        tbytes = nval * BLK_SMEM
                        if cutlass.const_expr(ROWS):
                            # Lane = 2 * slot + half owns entries 2 * lane, 2 * lane + 1 of the chunk: both KV heads of
                            # the two rows are one gather4 quad (smem rows 2 * token + head).  Empty entries are TMA-OOB
                            # rows (-2, -1): zero-filled and still counted, so a slot always delivers BLK_SMEM bytes.
                            ok = lane < 2 * nval
                            e0 = c * (CHB * 4) + lane * 2
                            i0 = e0
                            if (lane >= 2 * nval) | (e0 >= nrow):
                                i0 = I32(0)
                            i1 = e0 + 1
                            if (lane >= 2 * nval) | (e0 + 1 >= nrow):
                                i1 = I32(0)
                            x0 = (lrow + i0).load()
                            x1 = (lrow + i1).load()
                            klim = KT
                            if cutlass.const_expr(HYB):
                                second = e0 >= split
                                if second:
                                    klim = KC
                                src_k = _select_i64(second, I64(tma_kc.get_ptr().toint()), I64(tma_k.get_ptr().toint()))
                                src_v = _select_i64(second, I64(tma_vc.get_ptr().toint()), I64(tma_v.get_ptr().toint()))
                                # the slot's four entries in order (the partner lane holds the other two)
                                p0 = I32(prims.shfl_sync(0xFFFFFFFF, x0, 1, 0x1F, prims.Shfl.BFLY))
                                p1 = I32(prims.shfl_sync(0xFFFFFFFF, x1, 1, 0x1F, prims.Shfl.BFLY))
                                t0, t1, t2, t3 = x0, x1, p0, p1
                                if (lane & 1) != 0:
                                    t0, t1, t2, t3 = p0, p1, x0, x1
                                es = c * (CHB * 4) + (lane >> 1) * 4
                                run = (lane < 2 * nval) & (es + 3 < nrow) & (es + 3 < split)
                                run = run & (t0 >= 0) & (t0 + 3 < KT) & (t1 == t0 + 1) & (t2 == t0 + 2) & (t3 == t0 + 3)
                            else:
                                src_k = tma_k
                                src_v = tma_v
                            ra = x0 * HKV
                            if (e0 >= nrow) | (x0 < 0) | (x0 >= klim):
                                ra = I32(-2)
                            rb = x1 * HKV
                            if (e0 + 1 >= nrow) | (x1 < 0) | (x1 >= klim):
                                rb = I32(-2)
                            hint_g = opaque_i64(TMA_L2_EVICT_LAST)
                            quad = (lane >> 1) * BLK_SMEM + (lane & 1) * (SLAB // 2)
                            if cutlass.const_expr(HYB):
                                # a run is one tiled load issued by the even lane of the slot; the odd lane is idle
                                tiled = ok & run & ((lane & 1) == 0)
                                ok = ok & (not run)
                        if ld_k:
                            _wait(b_ke.subview(st), kpar ^ 1)
                            if prims.elect_sync():
                                prims.mbarrier_arrive_expect_tx(b_kf.subview(st), tbytes)
                            prims.bar_warp_sync(0xFFFFFFFF)
                            if cutlass.const_expr(HYB):
                                if tiled:
                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                        sbase + (OFF_K + st * K_STAGE + (lane >> 1) * BLK_SMEM) // 4,
                                        tma_kb.get_ptr(),
                                        (0, 0, t0, 0),
                                        b_kf.subview(st),
                                        l2_cache_hint=hint_ld,
                                    )
                            if ok:
                                if cutlass.const_expr(ROWS):
                                    for s in cutlass.range_constexpr(4):
                                        tma_gather4(
                                            src_k,
                                            sbase + (OFF_K + st * K_STAGE + quad + s * SLAB) // 4,
                                            b_kf.subview(st),
                                            s * 64,
                                            ra,
                                            ra + 1,
                                            rb,
                                            rb + 1,
                                            l2_hint=hint_g,
                                        )
                                else:
                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                        sbase + (OFF_K + st * K_STAGE + lane * BLK_SMEM) // 4,
                                        tma_k.get_ptr(),
                                        (0, 0, (p_first + blk).load(), 0),
                                        b_kf.subview(st),
                                        l2_cache_hint=hint_ld,
                                    )
                        if ld_v:
                            _wait(b_ve, (cgc & 1) ^ 1)
                            if prims.elect_sync():
                                prims.mbarrier_arrive_expect_tx(b_vf, tbytes)
                            prims.bar_warp_sync(0xFFFFFFFF)
                            if cutlass.const_expr(HYB):
                                if tiled:
                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                        sbase + (OFF_V + (lane >> 1) * BLK_SMEM) // 4,
                                        tma_vb.get_ptr(),
                                        (0, 0, t0, 0),
                                        b_vf,
                                        l2_cache_hint=hint_ld,
                                    )
                            if ok:
                                if cutlass.const_expr(ROWS):
                                    for s in cutlass.range_constexpr(4):
                                        tma_gather4(
                                            src_v,
                                            sbase + (OFF_V + quad + s * SLAB) // 4,
                                            b_vf,
                                            s * 64,
                                            ra,
                                            ra + 1,
                                            rb,
                                            rb + 1,
                                            l2_hint=hint_g,
                                        )
                                else:
                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                        sbase + (OFF_V + lane * BLK_SMEM) // 4,
                                        tma_v.get_ptr(),
                                        (0, 0, (p_first + blk).load(), 0),
                                        b_vf,
                                        l2_cache_hint=hint_ld,
                                    )
                    gc = gc + nchunks
                    nq = nq + 1

        # Mask K before the dQ MMA: multiplying zero dS by NaN must not leak across a packed boundary.
        if warp == 1:
            gc = I32(0)
            for qi in cutlass.range(bid, T, nctas, unroll=1):
                nblk = (p_counts + (qi // 2 if cutlass.const_expr(nonfinite is not None) else qi)).load()
                nrow = nblk
                if cutlass.const_expr(ROWS):
                    nblk = (nrow + 3) // 4
                if nblk > 0:
                    lrow = p_sparse_blocks + I64(qi // 2 if cutlass.const_expr(nonfinite is not None) else qi) * capacity
                    if cutlass.const_expr(HYB):
                        # g_lo[query] = first entry of this launch's part of the query's list (see hybrid.py, bins)
                        lrow = lrow + I64((p_lo + qi).load())
                    lower, upper = (p_lo + qi).load(), (p_hi + qi).load()
                    nchunks = (nblk + CHB - 1) // CHB
                    for c in cutlass.range(nchunks, unroll=1):
                        cgc = gc + c
                        st = cgc & 1
                        _wait(b_kf.subview(st), (cgc >> 1) & 1)
                        # Fully valid chunks need no shared-memory writes.
                        needs_mask = False
                        if cutlass.const_expr(ROWS):
                            # a loaded slot is complete (empty entries arrive as zero rows): only unused slots are stale
                            needs_mask = (lane < CHB) & (c * CHB + lane >= nblk)
                        elif lane < CHB:
                            needs_mask = True
                            if c * CHB + lane < nblk:
                                block = (lrow + c * CHB + lane).load()
                                owned = True
                                if cutlass.const_expr(nonfinite is not None):
                                    owned = ((block >> (28 + qi % 2)) & 1) != 0
                                    block = block & I32((1 << 28) - 1)
                                begin, end = (p_first + block).load(), (p_last + block).load()
                                needs_mask = not (owned & (begin >= lower) & (begin + 3 <= upper) & (begin + 3 <= end) & (begin >= 0) & (begin + 3 < T))
                        if cute.arch.vote_ballot_sync(needs_mask) != 0:
                            for b in cutlass.range(CHB, unroll=1):
                                selected = c * CHB + b < nblk
                                first, last = I32(0), I32(-1)
                                if cutlass.const_expr(not ROWS):
                                    if selected:
                                        block = (lrow + c * CHB + b).load()
                                        if cutlass.const_expr(nonfinite is not None):
                                            selected = ((block >> (28 + qi % 2)) & 1) != 0
                                            block = block & I32((1 << 28) - 1)
                                        first, last = (p_first + block).load(), (p_last + block).load()
                                for half in cutlass.range_constexpr(2):
                                    token = first + lane // 16 + half * 2
                                    valid = selected & (token >= lower) & (token <= upper) & (token <= last) & (token >= 0) & (token < T)
                                    if cutlass.const_expr(ROWS):
                                        valid = selected
                                    if not valid:
                                        row = lane // 8 + half * 4
                                        for slab in cutlass.range_constexpr(4):
                                            offset = OFF_K + st * K_STAGE + b * BLK_SMEM + slab * SLAB + row * 128 + (lane % 8) * 16
                                            (sbase + offset // 4).store(zero4, alignment=16)
                        prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                        prims.bar_warp_sync(0xFFFFFFFF)
                        if prims.elect_sync():
                            prims.mbarrier_arrive(b_kr.subview(st))
                    gc = gc + nchunks

        # Interleave dV/dK(c) with scores(c+1). Finish dQ(c) before reusing dS shared memory.
        if warp == 2:
            idesc_s = prims.Tcgen05InstrDesc.build(
                c_dtype=F32,
                a_dtype=BF16,
                b_dtype=BF16,
                n_dim=16 if HKV == 1 else 24,
                m_dim=128,
                a_major=0,
                b_major=0,
            )
            idesc_kv = prims.Tcgen05InstrDesc.build(
                c_dtype=F32,
                a_dtype=BF16,
                b_dtype=BF16,
                n_dim=64,
                m_dim=128,
                a_major=0,
                b_major=1,
            )
            idesc_q = prims.Tcgen05InstrDesc.build(
                c_dtype=F32,
                a_dtype=BF16,
                b_dtype=BF16,
                n_dim=16 if HKV == 1 else 24,
                m_dim=128,
                a_major=1,
                b_major=1,
            )
            SW128 = prims.Tcgen05SmemSwizzle.SWIZZLE_128B
            SWN = prims.Tcgen05SmemSwizzle.NONE
            # K/V tile, K-major SW128: 8-row atoms (one block) at 4 KB, slabs of 64 dims at 1 KB inside a block
            d_k_kmaj = _desc(sbase + OFF_K // 4, 16, BLK_SMEM, SW128)
            d_v_kmaj = _desc(sbase + OFF_V // 4, 16, BLK_SMEM, SW128)
            # K tile read as K^T (MN-major SW128): leading byte offset = next 64-dim slab (1 KB), stride byte offset = next 8 rows
            d_k_mn = _desc(sbase + OFF_K // 4, SLAB, BLK_SMEM, SW128)
            # Q/dO as B of S^T/dP^T (K-major SW128, 24 rows) and as B of dK/dV (MN-major SW128)
            d_q_kmaj = _desc(sbase + OFF_Q // 4, 16, 1024, SW128)
            d_do_kmaj = _desc(sbase + OFF_DO // 4, 16, 1024, SW128)
            d_q_mn = _desc(sbase + OFF_Q // 4, QSLAB, 1024, SW128)
            d_do_mn = _desc(sbase + OFF_DO // 4, QSLAB, 1024, SW128)
            # dS^T as B of dQ^T (MN-major, no swizzle): leading byte offset = next 8 K-rows, stride byte offset = next 8 columns
            d_ds_mn = _desc(sbase + OFF_DS // 4, 384, 128, SWN)

            gc = I32(0)
            nq = I32(0)
            for qq in cutlass.range(bid, T, nctas, unroll=1):
                qi = qq
                nblk = (p_counts + (qi // 2 if cutlass.const_expr(nonfinite is not None) else qi)).load()
                nrow = nblk
                if cutlass.const_expr(ROWS):
                    nblk = (nrow + 3) // 4
                if nblk > 0:
                    lrow = p_sparse_blocks + I64(qi // 2 if cutlass.const_expr(nonfinite is not None) else qi) * capacity
                    if cutlass.const_expr(HYB):
                        # g_lo[query] = first entry of this launch's part of the query's list (see hybrid.py, bins)
                        lrow = lrow + I64((p_lo + qi).load())
                    nchunks = (nblk + (CHB - 1)) // CHB
                    _wait(b_qf, nq & 1)
                    for c in cutlass.range(nchunks + 1, unroll=1):
                        # Interleave dQ, S, and dP with eight dV/dK slices. Wait before reusing S/dP.
                        cgc = gc + c
                        st = cgc & 1
                        cgb = cgc - 1  # chunk whose backward half is issued this iteration
                        pb = cgb & 1
                        if c >= 1:
                            _wait(b_pf.subview(pb), (cgb >> 1) & 1)
                            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                        if c < nchunks:
                            _wait(b_kr.subview(st), (cgc >> 1) & 1)
                            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                        dk_st = d_k_kmaj.advance_start_address(st * K_STAGE)
                        dk_mn = d_k_mn.advance_start_address(pb * K_STAGE)
                        acc_q = c > 1  # the first chunk of a query initialises the dQ accumulator
                        for j in cutlass.range_constexpr(8):
                            if c >= 1:
                                _bwd_slice(j, cgb, pb, b_le, b_lf, tmem_raw, d_do_mn, d_q_mn, idesc_kv, HKV)
                            if cutlass.const_expr(j >= 2 and j < 4):
                                if c < nchunks:
                                    for kk in cutlass.range(8, unroll=1):
                                        k16 = kk + 8 * (j - 2)
                                        if prims.elect_sync():
                                            prims.tcgen05_mma(
                                                prims.Tcgen05MMAKind.F16,
                                                prims.CTAGroup.CTA_1,
                                                prims.make_tmem_ptr(tmem_raw + TM_S, F32),
                                                dk_st.advance_start_address((k16 >> 2) * SLAB + (k16 & 3) * 32),
                                                d_q_kmaj.advance_start_address((k16 >> 2) * QSLAB + (k16 & 3) * 32),
                                                idesc_s,
                                                k16 > 0,
                                            )
                            elif cutlass.const_expr(j < 2):
                                if c >= 1:
                                    if cutlass.const_expr(j == 0):
                                        if c == 1:
                                            _wait(b_dqe, (nq & 1) ^ 1)
                                            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                                    hh = j
                                    for component in cutlass.range_constexpr(NCOMP):
                                        for kk in cutlass.range(CHB // 2, unroll=1):
                                            if prims.elect_sync():
                                                prims.tcgen05_mma(
                                                    prims.Tcgen05MMAKind.F16,
                                                    prims.CTAGroup.CTA_1,
                                                    prims.make_tmem_ptr(tmem_raw + (TM_DQ + hh * 32), F32),
                                                    dk_mn.advance_start_address(hh * 2 * SLAB + kk * 2 * BLK_SMEM),
                                                    d_ds_mn.advance_start_address(component * DS_BYTES + kk * 768),
                                                    idesc_q,
                                                    acc_q | (kk > 0) | (component > 0),
                                                )
                                    if cutlass.const_expr(j == 1):
                                        if prims.elect_sync():
                                            prims.tcgen05_commit(b_ke.subview(pb), group=prims.CTAGroup.CTA_1)
                                            if cutlass.const_expr(not HYB):
                                                prims.tcgen05_commit(b_ve, group=prims.CTAGroup.CTA_1)
                                            if c == nchunks:
                                                prims.tcgen05_commit(b_dqf, group=prims.CTAGroup.CTA_1)
                            elif cutlass.const_expr(j < 6):
                                if c < nchunks:
                                    if cutlass.const_expr(j == 4):
                                        _wait(b_vf, cgc & 1)
                                        prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                                        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                                    for kk in cutlass.range(8, unroll=1):
                                        k16 = kk + 8 * (j - 4)
                                        if prims.elect_sync():
                                            prims.tcgen05_mma(
                                                prims.Tcgen05MMAKind.F16,
                                                prims.CTAGroup.CTA_1,
                                                prims.make_tmem_ptr(tmem_raw + TM_DP, F32),
                                                d_v_kmaj.advance_start_address((k16 >> 2) * SLAB + (k16 & 3) * 32),
                                                d_do_kmaj.advance_start_address((k16 >> 2) * QSLAB + (k16 & 3) * 32),
                                                idesc_s,
                                                k16 > 0,
                                            )
                                    if cutlass.const_expr(j == 5):
                                        if prims.elect_sync():
                                            prims.tcgen05_commit(b_sf, group=prims.CTAGroup.CTA_1)
                                            if cutlass.const_expr(HYB):
                                                # dP is the only reader of the V stage: release it for the next chunk
                                                # here (the n-th commit follows dP of global chunk n, as before) and
                                                # not one iteration later with the K stage, so that V(c + 1) is in
                                                # smem long before its dP instead of being loaded inside the cycle.
                                                prims.tcgen05_commit(b_ve, group=prims.CTAGroup.CTA_1)
                        if c >= 1:
                            if prims.elect_sync():
                                prims.tcgen05_commit(b_pe.subview(pb), group=prims.CTAGroup.CTA_1)
                    if prims.elect_sync():
                        prims.tcgen05_commit(b_qe, group=prims.CTAGroup.CTA_1)
                    gc = gc + nchunks
                    nq = nq + 1

    elif wg == 1:
        qd = warp % 4
        row = qd * 32 + lane
        hrow = lane & 1
        trow = (lane & 7) >> 1
        jrow = row >> 3
        gc = I32(0)
        nq = I32(0)
        ds_off = (OFF_DS + jrow * 384 + (row & 7) * 16) // 4
        if cutlass.const_expr(HYB):
            p_bias = g_bias.iterator.raw_ptr()
            bia_a = (p_bias + (hrow % HKV) * GQ).load(count=4, alignment=16)
            bia_b = (p_bias + (hrow % HKV) * GQ + 4).load(count=4, alignment=16)
            bia_c = (p_bias + (hrow % HKV) * GQ + 8).load(count=4, alignment=16)
        for qq in cutlass.range(bid, T, nctas, unroll=1):
            qi = qq
            nblk = (p_counts + (qi // 2 if cutlass.const_expr(nonfinite is not None) else qi)).load()
            nrow = nblk
            if cutlass.const_expr(ROWS):
                nblk = (nrow + 3) // 4
            if nblk > 0:
                lrow = p_sparse_blocks + I64(qi // 2 if cutlass.const_expr(nonfinite is not None) else qi) * capacity
                if cutlass.const_expr(HYB):
                    # g_lo[query] = first entry of this launch's part of the query's list (see hybrid.py, bins)
                    lrow = lrow + I64((p_lo + qi).load())
                nchunks = (nblk + (CHB - 1)) // CHB
                lbase = qi * HQ + (hrow % HKV) * GQ
                del_a = (p_delta + lbase).load(count=4, alignment=16)
                del_b = (p_delta + lbase + 4).load(count=4, alignment=16)
                del_c = (p_delta + lbase + 8).load(count=4, alignment=16)
                ljs = []
                if cutlass.const_expr("hoist" in ABL):
                    for j in cutlass.range_constexpr(GQ):
                        ljs.append((p_lse + ((hrow % HKV) * GQ + j) * T + qi).load())
                for c in cutlass.range(nchunks, unroll=1):
                    cgc = gc + c
                    st = cgc & 1
                    par = (cgc >> 1) & 1
                    _wait(b_sf, cgc & 1)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    t_s = prims.TmemAddr.from_row_col(tmem_row0 + qd * 32, tmem_col0 + TM_S).as_ptr(F32)
                    t_dp = prims.TmemAddr.from_row_col(tmem_row0 + qd * 32, tmem_col0 + TM_DP).as_ptr(F32)
                    sv = prims.tcgen05_ld("32x32b", t_s, num=32)
                    dpv = prims.tcgen05_ld("32x32b", t_dp, num=32)
                    prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)

                    m = c * CHB + jrow
                    valid = m < nblk
                    if jrow >= CHB:
                        valid = False
                    if cutlass.const_expr(ROWS):
                        entry = m * 4 + trow
                        live = (jrow < CHB) & (entry < nrow) & (hrow < HKV)
                        if not live:
                            entry = I32(0)
                        rid = (lrow + entry).load()
                        rlim = KT
                        if cutlass.const_expr(HYB):
                            # 1 on the rows of the second table: their score has the bias, their dS goes to g_dsum
                            cmpf = F32(0.0)
                            if live & (m * 4 + trow >= split):
                                rlim = KC
                                cmpf = F32(1.0)
                        valid = live & (rid >= 0) & (rid < rlim)
                    elif valid:
                        blk = (lrow + m).load()
                        owned = True
                        if cutlass.const_expr(nonfinite is not None):
                            owned = ((blk >> (28 + qi % 2)) & 1) != 0
                            blk = blk & I32((1 << 28) - 1)
                        token = (p_first + blk).load() + trow
                        valid = owned & (hrow < HKV) & (token >= (p_lo + qi).load()) & (token <= (p_hi + qi).load())
                        valid = valid & (token <= (p_last + blk).load()) & (token >= 0) & (token < T)
                    pw = []
                    dw = []
                    for j in cutlass.range_constexpr(GQ):
                        if cutlass.const_expr(j < 4):
                            ej = del_a[j]
                        elif cutlass.const_expr(j < 8):
                            ej = del_b[j - 4]
                        else:
                            ej = del_c[j - 8]
                        if cutlass.const_expr("hoist" in ABL):
                            lj = ljs[j]
                        else:
                            lj = (p_lse + ((hrow % HKV) * GQ + j) * T + qi).load()
                        s0 = sv[j]
                        d0 = dpv[j]
                        if hrow == 1:
                            s0 = sv[GQ + j]
                            d0 = dpv[GQ + j]
                        pj = F32(0.0)
                        dsj = F32(0.0)
                        if cutlass.const_expr(HYB):
                            if cutlass.const_expr(j < 4):
                                bj = bia_a[j]
                            elif cutlass.const_expr(j < 8):
                                bj = bia_b[j - 4]
                            else:
                                bj = bia_c[j - 8]
                            lj = lj - cmpf * bj
                        if valid:
                            pj = cute.math.exp2((s0 * scale - lj) * F32(LOG2E), fastmath=True)
                            dsj = pj * (d0 - ej) * scale
                        pw.append(pj)
                        dw.append(dsj)
                    # Zeroing the other KV head's columns makes the shared dV/dK MMAs block-diagonal.
                    zero = F32(0.0)
                    pfull = []
                    dfull = []
                    for n in cutlass.range_constexpr(32):
                        if cutlass.const_expr(n < GQ):
                            pv = pw[n]
                            dv_ = dw[n]
                            if hrow == 1:
                                pv = zero
                                dv_ = zero
                        elif cutlass.const_expr(n < 2 * GQ):
                            pv = zero
                            dv_ = zero
                            if hrow == 1:
                                pv = pw[n - GQ]
                                dv_ = dw[n - GQ]
                        else:
                            pv = zero
                            dv_ = zero
                        pfull.append(pv)
                        dfull.append(dv_)
                    if cutlass.const_expr(g_dsum is not None):
                        # a masked row has dw = 0; the cell is private to the lane
                        if jrow < CHB:
                            for nc in cutlass.range_constexpr(3):
                                cell = sbase + (OFF_DSUM + row * 48 + nc * 16) // 4
                                if cutlass.const_expr(HYB):
                                    part = cutlass.Vector.from_elements([x * cmpf for x in dw[nc * 4 : nc * 4 + 4]], F32)
                                else:
                                    part = cutlass.Vector.from_elements(dw[nc * 4 : nc * 4 + 4], F32)
                                cell.store((cell.load(count=4, alignment=16).bitcast(F32) + part).bitcast(I32), alignment=16)
                    pvec = cutlass.Vector.from_elements(pfull, F32).to(BF16).bitcast(I32)
                    dvec = cutlass.Vector.from_elements(dfull, F32).to(BF16).bitcast(I32)

                    # Buffer st was last read by the dV/dK MMAs of chunk c - 2.
                    _wait(b_pe.subview(st), par ^ 1)
                    t_pt = prims.TmemAddr.from_row_col(tmem_row0 + qd * 32, tmem_col0 + TM_PT + st * 16).as_ptr(I32)
                    t_dst = prims.TmemAddr.from_row_col(tmem_row0 + qd * 32, tmem_col0 + TM_DST + st * 16).as_ptr(I32)
                    prims.tcgen05_st("32x32b", t_pt, pvec)
                    prims.tcgen05_st("32x32b", t_dst, dvec)
                    # Preserve cancellation in dQ with three BF16 parts of dS.
                    ds_float = cutlass.Vector.from_elements(dfull, F32)
                    ds_high = ds_float.to(BF16)
                    ds_middle = (ds_float - ds_high.to(F32)).to(BF16)
                    ds_low = ((ds_float - ds_high.to(F32)) - ds_middle.to(F32)).to(BF16)
                    dq_components = [ds_high.bitcast(I32), ds_middle.bitcast(I32), ds_low.bitcast(I32)]
                    if jrow < CHB:  # the rows past CHB slots are never live (their dS is zero and no MMA reads them)
                        for component in cutlass.range_constexpr(NCOMP):
                            for nc in cutlass.range_constexpr(3):
                                (sbase + ds_off + component * DS_BYTES // 4 + nc * 32).store(dq_components[component][nc * 4 : nc * 4 + 4], alignment=16)
                    prims.tcgen05_wait(prims.Tcgen05Wait.STORE)
                    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                    prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                    prims.bar_warp_sync(0xFFFFFFFF)
                    if prims.elect_sync():
                        prims.mbarrier_arrive(b_pf.subview(st))

                # Each CTA owns its query's complete dQ.
                _wait(b_dqf, nq & 1)
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                dqv = []
                for hh in cutlass.range_constexpr(2):
                    t_q = prims.TmemAddr.from_row_col(tmem_row0 + qd * 32, tmem_col0 + TM_DQ + hh * 32).as_ptr(F32)
                    dqv.append(prims.tcgen05_ld("32x32b", t_q, num=32))
                prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                prims.bar_warp_sync(0xFFFFFFFF)
                if prims.elect_sync():
                    prims.mbarrier_arrive(b_dqe)
                for hh in cutlass.range_constexpr(2):
                    dim = hh * 128 + qd * 32 + lane
                    qb = p_dq + (qi * (HQ * D) + dim)
                    for n in cutlass.range_constexpr(HQ):
                        if cutlass.const_expr("dqstore" not in ABL):
                            # several launches over disjoint parts of a query's list (see hybrid.py): dq_acc is zeroed
                            # by the prep pass and one CTA owns a query within a launch, so a plain add is enough
                            (qb + n * D).store((qb + n * D).load() + dqv[hh][n])
                        else:
                            (qb + n * D).store(dqv[hh][n])
                gc = gc + nchunks
                nq = nq + 1
        if cutlass.const_expr(g_dsum is not None):
            p_dsum = g_dsum.iterator.raw_ptr()
            if jrow < CHB:
                for nc in cutlass.range_constexpr(3):
                    total4 = (sbase + (OFF_DSUM + row * 48 + nc * 16) // 4).load(count=4, alignment=16).bitcast(F32)
                    prims.red(prims.ReductionOp.ADD, prims.ReductionType.F32, p_dsum + ((hrow % HKV) * GQ + nc * 4), total4, mem_order=prims.MemOrder.RELAXED)

    else:
        # Stage FP32 slices in coalesced 16-byte vectors for global reduction.
        grp = (warp - 8) >> 2
        qd = warp % 4
        g_l = lane >> 3
        y_l = lane & 7
        ep = sbase + (OFF_EP + (warp - 8) * EP_BYTES) // 4
        sofs = [(g_l * 1024 + y_l * 128 + ((y_l ^ cc) * 16)) // 4 for cc in range(8)]
        gc = I32(0)
        for qq in cutlass.range(bid, T, nctas, unroll=1):
            qi = qq
            nblk = (p_counts + (qi // 2 if cutlass.const_expr(nonfinite is not None) else qi)).load()
            nrow = nblk
            if cutlass.const_expr(ROWS):
                nblk = (nrow + 3) // 4
            if nblk > 0:
                lrow = p_sparse_blocks + I64(qi // 2 if cutlass.const_expr(nonfinite is not None) else qi) * capacity
                if cutlass.const_expr(HYB):
                    # g_lo[query] = first entry of this launch's part of the query's list (see hybrid.py, bins)
                    lrow = lrow + I64((p_lo + qi).load())
                nchunks = (nblk + (CHB - 1)) // CHB
                # Prefetch the next chunk with in-bounds index loads.
                nx = []
                for g in cutlass.range_constexpr(4):
                    m = qd * 4 + g
                    if m >= nblk:
                        m = I32(0)
                    nx.append((lrow + m).load())
                nx0 = nx[0]
                nx1 = nx[1]
                nx2 = nx[2]
                nx3 = nx[3]
                for c in cutlass.range(nchunks, unroll=1):
                    cgc = gc + c
                    cur = [nx0, nx1, nx2, nx3]
                    if c + 1 < nchunks:
                        nn = []
                        for g in cutlass.range_constexpr(4):
                            m = (c + 1) * CHB + qd * 4 + g
                            if m >= nblk:
                                m = I32(0)
                            nn.append((lrow + m).load())
                        nx0 = nn[0]
                        nx1 = nn[1]
                        nx2 = nn[2]
                        nx3 = nn[3]
                    grow = []
                    bok = []
                    for g in cutlass.range_constexpr(4):
                        m = c * CHB + qd * 4 + g
                        blk = cur[g]
                        if cutlass.const_expr(nonfinite is not None):
                            blk = blk & I32((1 << 28) - 1)
                        ok = m < nblk
                        if qd * 4 + g >= CHB:
                            ok = False
                        first = I32(0)
                        if ok:
                            first = (p_first + blk).load()
                        grow.append(first)
                        bok.append(ok)
                    srow = []
                    if cutlass.const_expr(ROWS):
                        # smem row yy = 4 * (kk & 1) + (lane >> 3) of slot kk >> 1 is entry 2 * (kk & 1) + (lane >> 4)
                        for kk in cutlass.range_constexpr(8):
                            entry = (c * CHB + qd * 4 + (kk >> 1)) * 4 + (kk & 1) * 2 + (lane >> 4)
                            dead = (qd * 4 + (kk >> 1) >= CHB) | (entry >= nrow)
                            dlim = KT
                            if cutlass.const_expr(HYB):
                                dbase = I32(0)
                                if entry >= split:
                                    dlim = KC
                                    dbase = KT
                            if dead:
                                entry = I32(0)
                            x = (lrow + entry).load()
                            if cutlass.const_expr(HYB):
                                # the rows of the second table follow the KT rows of the first in the accumulators
                                xa = x + dbase
                                if dead | (x < 0) | (x >= dlim):
                                    xa = I32(-1)
                                x = xa
                            elif dead | (x >= dlim):
                                x = I32(-1)
                            srow.append(x)
                    for jj in cutlass.range_constexpr(2 if "dr16" in ABL else 4):
                        if cutlass.const_expr("dr16" in ABL):
                            # four warp groups: group grp drains slice grp (dV) and slice 4 + grp (dK) of a chunk
                            dblk = grp
                            gs = cgc * 8 + 4 * jj + grp
                        else:
                            dblk = 2 * (jj % 2) + grp
                            gs = cgc * 8 + 2 * jj + grp
                        slot = gs % NSL
                        _wait(b_lf.subview(slot), (gs // NSL) & 1)
                        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                        if cutlass.const_expr("nodrain" not in ABL):
                            ta = prims.TmemAddr.from_row_col(tmem_row0 + qd * 32, tmem_col0 + TM_SL + slot * 64)
                            va = prims.tcgen05_ld("32x32b", ta.as_ptr(F32), num=32)
                            prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                            ta1 = prims.TmemAddr.from_row_col(tmem_row0 + qd * 32, tmem_col0 + TM_SL + slot * 64 + 32)
                            vb = prims.tcgen05_ld("32x32b", ta1.as_ptr(F32), num=32)
                            prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                        prims.bar_warp_sync(0xFFFFFFFF)
                        if prims.elect_sync():
                            prims.mbarrier_arrive(b_le.subview(slot))
                        for pg in cutlass.range_constexpr(0 if "nodrain" in ABL else 2):
                            prims.bar_warp_sync(0xFFFFFFFF)
                            for cc in cutlass.range_constexpr(8):
                                if cutlass.const_expr(pg == 0):
                                    w0 = va[4 * cc : 4 * cc + 4].bitcast(I32)
                                else:
                                    w0 = vb[4 * cc : 4 * cc + 4].bitcast(I32)
                                (ep + sofs[cc]).store(w0, alignment=16)
                            prims.bar_warp_sync(0xFFFFFFFF)
                            cl = lane & 7
                            for kk in cutlass.range_constexpr(8):
                                yy = ((kk & 1) << 2) + (lane >> 3)
                                token = grow[kk >> 1] + yy // 2
                                head = yy & 1
                                live = bok[kk >> 1] & (head < HKV) & (token >= 0) & (token < T)
                                if cutlass.const_expr(ROWS):
                                    token = srow[kk]
                                    live = (head < HKV) & (token >= 0)
                                if live:
                                    v4 = (ep + ((kk >> 1) * 256 + yy * 32 + ((yy ^ cl) * 4))).load(count=4, alignment=16).bitcast(F32)
                                    goff = (token * HKV + head) * D + dblk * 64 + pg * 32 + cl * 4
                                    if cutlass.const_expr(jj >= (1 if "dr16" in ABL else 2)):
                                        ptr = p_sparse_dk_acc + goff
                                    else:
                                        ptr = p_sparse_dv_acc + goff
                                    if cutlass.const_expr("noatom" not in ABL):
                                        prims.red(prims.ReductionOp.ADD, prims.ReductionType.F32, ptr, v4, mem_order=prims.MemOrder.RELAXED)
                            prims.bar_warp_sync(0xFFFFFFFF)
                gc = gc + nchunks

    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
    prims.barrier_cta_sync(0)
    if warp == 2:
        prims.tcgen05_dealloc(prims.make_tmem_ptr(tmem_raw, F32), TM_COLS, group="cta_1")


frost_qsa_bprop_sm100.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _bprop_host(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    dout: cute.Tensor,
    lse: cute.Tensor,
    delta: cute.Tensor,
    dq_acc: cute.Tensor,
    dk_acc: cute.Tensor,
    dv_acc: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    lo: cute.Tensor,
    hi: cute.Tensor,
    first: cute.Tensor,
    last: cute.Tensor,
    scale: F32,
    nctas: I32,
    stream: cuda_driver.CUstream,
    nonfinite=None,
    rows: cutlass.Constexpr = False,
    dsum=None,
):
    total = q.shape[0]
    hq, hkv = cutlass.const_expr(q.shape[1]), cutlass.const_expr(k.shape[1])
    tma_q = cuda.create_tensor_map_tiled_from_view(q, box_dims=(1, 24, 64), stride_order=(2, 1, 0), swizzle=cuda.TensorMapSwizzle.s128b)
    tma_do = cuda.create_tensor_map_tiled_from_view(dout, box_dims=(1, 24, 64), stride_order=(2, 1, 0), swizzle=cuda.TensorMapSwizzle.s128b)
    if cutlass.const_expr(rows):
        # 2-D row maps for tile::gather4: row = token * hkv + head of [k.shape[0] * hkv, 256], one 64-dim box-row
        tma_k = tmap.create_tensor_map_tiled(
            global_address=k.iterator.toint(),
            dtype=k.element_type,
            global_dims=(D, k.shape[0] * k.shape[1]),
            global_strides=(I64(k.stride[1]) // 8,),
            box_dims=(64, 1),
            swizzle=tmap.TensorMapSwizzle.s128b,
            l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
        )
        tma_v = tmap.create_tensor_map_tiled(
            global_address=v.iterator.toint(),
            dtype=v.element_type,
            global_dims=(D, v.shape[0] * v.shape[1]),
            global_strides=(I64(v.stride[1]) // 8,),
            box_dims=(64, 1),
            swizzle=tmap.TensorMapSwizzle.s128b,
            l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
        )
    else:
        layout = cute.make_layout((total, hkv, 4, 64), stride=(hkv * D, D, 64, 1))
        tma_k = cuda.create_tensor_map_tiled_from_view(
            cute.make_tensor(k.iterator, layout), box_dims=(4, 2, 4, 64), stride_order=(3, 1, 0, 2), swizzle=cuda.TensorMapSwizzle.s128b
        )
        tma_v = cuda.create_tensor_map_tiled_from_view(
            cute.make_tensor(v.iterator, layout), box_dims=(4, 2, 4, 64), stride_order=(3, 1, 0, 2), swizzle=cuda.TensorMapSwizzle.s128b
        )
    frost_qsa_bprop_sm100(
        tma_q,
        tma_do,
        tma_k,
        tma_v,
        tma_k,
        tma_v,
        tma_k,
        tma_v,
        dv_acc,
        lse,
        delta,
        dq_acc,
        dk_acc,
        ids,
        counts,
        lo,
        hi,
        first,
        last,
        I32(total),
        I32(k.shape[0]),
        I32(0),
        I32(0),
        nctas,
        scale,
        hq,
        hkv,
        nonfinite,
        rows,
        dsum,
    ).launch(grid=(nctas, 1, 1), block=(NTHREADS, 1, 1), min_blocks_per_mp=1, stream=stream)


@cute.jit
def _bprop_rows_host(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    dout: cute.Tensor,
    lse: cute.Tensor,
    delta: cute.Tensor,
    dq_acc: cute.Tensor,
    dk_acc: cute.Tensor,
    dv_acc: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    lo: cute.Tensor,
    hi: cute.Tensor,
    first: cute.Tensor,
    last: cute.Tensor,
    dsum: cute.Tensor,
    scale: F32,
    nctas: I32,
    stream: cuda_driver.CUstream,
):
    _bprop_host(q, k, v, dout, lse, delta, dq_acc, dk_acc, dv_acc, ids, counts, lo, hi, first, last, scale, nctas, stream, None, True, dsum)


@cute.jit
def _bprop_row_map(x):
    """2-D row map for tile::gather4: row = token * hkv + head of [x.shape[0] * hkv, 256], one 64-dim box-row."""
    return tmap.create_tensor_map_tiled(
        global_address=x.iterator.toint(),
        dtype=x.element_type,
        global_dims=(D, x.shape[0] * x.shape[1]),
        global_strides=(I64(x.stride[1]) // 8,),
        box_dims=(64, 1),
        swizzle=tmap.TensorMapSwizzle.s128b,
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )


@cute.jit
def _bprop_block_map(x):
    """4-D map of the block mode: one box = 4 consecutive tokens x both KV heads x 4 slabs of 64 dims (4 KiB)."""
    layout = cute.make_layout((x.shape[0], x.shape[1], 4, 64), stride=(x.shape[1] * D, D, 64, 1))
    return cuda.create_tensor_map_tiled_from_view(
        cute.make_tensor(x.iterator, layout), box_dims=(4, 2, 4, 64), stride_order=(3, 1, 0, 2), swizzle=cuda.TensorMapSwizzle.s128b
    )


@cute.jit
def _bprop_hyb_host(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    kc: cute.Tensor,
    vc: cute.Tensor,
    dout: cute.Tensor,
    lse: cute.Tensor,
    delta: cute.Tensor,
    dq_acc: cute.Tensor,
    dk_acc: cute.Tensor,
    dv_acc: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    offs: cute.Tensor,
    dsum: cute.Tensor,
    bias: cute.Tensor,
    split: I32,
    scale: F32,
    nctas: I32,
    stream: cuda_driver.CUstream,
):
    """offs int32 [T]: the launch reads ids[query, offs[query] : offs[query] + counts[query]] (split counts from there).
    HYBRID backward: q, dout [T, Hq, 256]; k, v [R, Hkv, 256]; kc, vc [Rc, Hkv, 256]; dk_acc, dv_acc fp32
    [R + Rc, Hkv, 256] (rows of the second table after the R rows of the first); ids [T, capacity], counts [T];
    dsum, bias fp32 [Hq].  lo / hi / first / last are not read in rows mode: counts stands in for them."""
    total = q.shape[0]
    hq, hkv = cutlass.const_expr(q.shape[1]), cutlass.const_expr(k.shape[1])
    tma_q = cuda.create_tensor_map_tiled_from_view(q, box_dims=(1, 24, 64), stride_order=(2, 1, 0), swizzle=cuda.TensorMapSwizzle.s128b)
    tma_do = cuda.create_tensor_map_tiled_from_view(dout, box_dims=(1, 24, 64), stride_order=(2, 1, 0), swizzle=cuda.TensorMapSwizzle.s128b)
    frost_qsa_bprop_sm100(
        tma_q,
        tma_do,
        _bprop_row_map(k),
        _bprop_row_map(v),
        _bprop_row_map(kc),
        _bprop_row_map(vc),
        _bprop_block_map(k),
        _bprop_block_map(v),
        dv_acc,
        lse,
        delta,
        dq_acc,
        dk_acc,
        ids,
        counts,
        offs,
        counts,
        counts,
        counts,
        I32(total),
        I32(k.shape[0]),
        I32(kc.shape[0]),
        split,
        nctas,
        scale,
        hq,
        hkv,
        None,
        True,
        dsum,
        bias,
    ).launch(grid=(nctas, 1, 1), block=(NTHREADS, 1, 1), min_blocks_per_mp=1, stream=stream)


def compile_hyb_kernel(dtype, query_heads, kv_heads, arch):
    """HYBRID backward (one list per query over K / V and Kc / Vc, see the kernel): {"prep", "main", "finish"}."""
    from .bprop_helpers import compile_helpers, fake

    if dtype != BF16 or (query_heads, kv_heads) != (24, 2):
        raise ValueError("hybrid QSA backward requires BF16, D256 and 24/2 heads")
    if arch not in (100, 103):
        raise ValueError(f"Blackwell QSA backward requires SM100 or SM103, got SM{arch}")
    key = template_key(globals(), {"query_heads": query_heads, "kv_heads": kv_heads, "arch": arch, "abl": ABL_KEY}, "compile_hyb_kernel")
    total, capacity, krows, crows, arows = cute.sym_int64(), cute.sym_int64(), cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
    q, kv, kvc = fake(BF16, (total, query_heads, D)), fake(BF16, (krows, kv_heads, D)), fake(BF16, (crows, kv_heads, D))
    aq, ak = fake(F32, (total, query_heads, D)), fake(F32, (arows, kv_heads, D))
    lse, delta = fake(F32, (query_heads, total), 4), fake(F32, (total, query_heads))
    ids, counts = fake(I32, (total, capacity), 4), fake(I32, (total,), 4)
    per_head = fake(F32, (query_heads,), 16)
    compiled = dict(compile_helpers(query_heads, kv_heads, arch, True))
    compiled["main"] = compile_cached(
        _bprop_hyb_host,
        q,
        kv,
        kv,
        kvc,
        kvc,
        q,
        lse,
        delta,
        aq,
        ak,
        ak,
        ids,
        counts,
        counts,
        per_head,
        per_head,
        I32(0),
        F32(1),
        I32(1),
        make_fake_stream(use_tvm_ffi_env_stream=False),
        options=f"--enable-tvm-ffi --gpu-arch=sm_{arch}a",
        cache_key=key,
        symbol="qsa_backward_hyb",
    )
    return compiled


def compile_kernel(dtype, query_heads, kv_heads, arch, row_ids=False):
    """Compile native THD geometry; tensor extents remain dynamic.  row_ids: the rows mode of the kernel (K/V of
    their own row count, addressed by a per-query list of row ids; pass counts for lo / hi / first / last)."""
    from .bprop_helpers import compile_helpers, fake

    if dtype != BF16 or (query_heads, kv_heads) not in ((12, 1), (24, 2)):
        raise ValueError("QSA backward requires BF16, D256, and head counts 12/1 or 24/2")
    if arch not in (100, 103):
        raise ValueError(f"Blackwell QSA backward requires SM100 or SM103, got SM{arch}")
    if row_ids and kv_heads != 2:
        raise ValueError("rows-mode QSA backward requires 24/2 heads")
    key = template_key(globals(), {"query_heads": query_heads, "kv_heads": kv_heads, "arch": arch, "row_ids": bool(row_ids), "abl": ABL_KEY}, "compile_kernel")
    total, capacity, blocks = cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
    krows = cute.sym_int64() if row_ids else total
    q, kv = fake(BF16, (total, query_heads, D)), fake(BF16, (krows, kv_heads, D))
    aq, ak = fake(F32, (total, query_heads, D)), fake(F32, (krows, kv_heads, D))
    lse, delta = fake(F32, (query_heads, total), 4), fake(F32, (total, query_heads))
    ids = fake(I32, (total, capacity), 4)
    rows, spans = fake(I32, (total,), 4), fake(I32, (total if row_ids else blocks,), 4)
    compiled = dict(compile_helpers(query_heads, kv_heads, arch, bool(row_ids)))
    compiled["main"] = compile_cached(
        _bprop_rows_host if row_ids else _bprop_host,
        q,
        kv,
        kv,
        q,
        lse,
        delta,
        aq,
        ak,
        ak,
        ids,
        rows,
        rows,
        rows,
        spans,
        spans,
        *((fake(F32, (query_heads,), 16),) if row_ids else ()),
        F32(1),
        I32(1),
        make_fake_stream(use_tvm_ffi_env_stream=False),
        options=f"--enable-tvm-ffi --gpu-arch=sm_{arch}a",
        cache_key=key,
        symbol="qsa_backward_rows" if row_ids else "qsa_backward",
    )
    return compiled


def launch(compiled, grad_out, q, k, v, out_fp32, lse, ids, counts, lo, hi, first, last, dq, dk, dv, scratch, scale, stream, num_sms):
    """Launch with caller-owned outputs and scratch."""
    from .bprop_helpers import launch_backward

    launch_backward(compiled, grad_out, q, k, v, out_fp32, lse, ids, counts, lo, hi, first, last, dq, dk, dv, scratch, scale, stream, num_sms)
