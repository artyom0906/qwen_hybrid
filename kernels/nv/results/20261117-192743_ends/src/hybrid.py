"""Hybrid QSA+CSA attention on the forked NVIDIA QSA kernels (./hqsa, a copy of cudnn.QSA of nvidia-cudnn-frontend
1.32.3).  Contract: see bench.py.  This is the file (with ./hqsa) that the loop of program.md optimises.

  forward           ONE kernel, one softmax (HYBRID rows mode of the forked gather kernel): per query the merged list
                    [raw token ids, padded to a multiple of 8 | compressed ids] is read directly; a gather quad takes
                    its four rows from K / V or from Kc / Vc by its position in the list, bias[h] is added to the
                    scores of the compressed keys before the max / exp.  No bitmap, no compaction, no torch glue.
  backward          two calls, each computes dS = P (dO.V - dO.out), P = exp(S - lse) with the UNION out and lse, so
                    it returns the exact gradients of the union softmax for its own slots:
                    raw slots         the unmodified QSA backward over K / V with the block bitmap (sink block,
                                      window blocks, raw-read blocks; the partial current block is cut by hi = t);
                    compressed slots  the ROWS mode over Kc / Vc with `cmp_idx` and lse - bias; the kernel also sums
                                      dS over its rows per head: d bias = that sum / scale.
  no compressed slots at all (k_raw = K_B): the unmodified QSA forward / backward on the bitmap.
"""

import torch

from hqsa.api import qsa_backward, qsa_forward, qsa_hyb_forward, qsa_rows_backward

ARCH = 100
HEADS = (24, 2)


def compile_all():
    """Compile every kernel this file can launch for sm_100a, without a B200 (run by check.py on the workstation
    before a job is submitted).  Keep it complete when kernels are added or changed."""
    import cutlass

    from hqsa import _forward, _metadata
    from hqsa.kernels import bprop_sm100, bprop_sm100_base, fprop_sm100

    hq, hkv = HEADS
    for gated in (False, True):
        _forward.compile_kernel(hq, hkv, ARCH, gated)
    _metadata.compile_kernel(ARCH)
    bprop_sm100.compile_kernel(cutlass.BFloat16, hq, hkv, ARCH)
    fprop_sm100.compile_hyb_kernel(cutlass.BFloat16, hq, hkv, ARCH)                 # the forward (both slot kinds)
    bprop_sm100_base.compile_kernel(cutlass.BFloat16, hq, hkv, ARCH, row_ids=True)  # compressed call, backward


def prepare(raw_idx, cmp_idx, T: int, NB: int, block: int = 4):
    dev = raw_idx.device
    row = torch.arange(T, device=dev)[:, None]
    sel_raw = torch.zeros(T, NB, dtype=torch.uint8, device=dev)
    ok = raw_idx >= 0
    sel_raw[row.expand_as(raw_idx)[ok], (raw_idx[ok] // block).long()] = 1
    i32 = dict(dtype=torch.int32, device=dev)
    zero, first = torch.zeros(T, **i32), torch.arange(0, T, block, **i32)
    meta = (zero, torch.arange(T, **i32), zero, zero, first, (first + block - 1).clamp(max=T - 1))
    cmp = None
    nr, nc = raw_idx.shape[1], cmp_idx.shape[1]
    if nc:
        # the kernels read the lists themselves and skip -1 anywhere in them; count = end of the last live entry
        split = (nr + 7) // 8 * 8                                      # a gather warp (8 keys) never mixes the tables
        both = torch.full((T, split + nc), -1, **i32)
        both[:, :nr] = raw_idx
        both[:, split:] = cmp_idx
        end = ((both >= 0) * torch.arange(1, split + nc + 1, **i32)).amax(1).to(torch.int32)
        ids = cmp_idx.to(torch.int32).contiguous()
        cmp = (ids, (end - split).clamp_(min=0).contiguous(), both, end.contiguous(), split)
    return sel_raw, cmp, meta


def forward(q, k, v, kc, vc, sel, bias, scale: float):
    sel_raw, cmp, meta = sel
    if cmp is None:                                                    # no compressed slots at all (k_raw = K_B)
        out, out32, lse = qsa_forward(q, k, v, sel_raw, *meta, scale)
        return out, dict(out32=out32, lse=lse)
    _, _, both, end, split = cmp
    out, out32, lse = qsa_hyb_forward(q, k, v, kc, vc, both, end, split, bias.float().contiguous(), scale)
    return out, dict(out32=out32, lse=lse)


def backward(grad_out, q, k, v, kc, vc, sel, bias, scale: float, st):
    sel_raw, cmp, meta = sel
    out32, lse = st["out32"], st["lse"]
    dq_r, dk, dv = qsa_backward(grad_out, q, k, v, out32, lse, sel_raw, *meta, scale)
    if cmp is None:
        return dq_r, dk, dv, torch.zeros_like(kc), torch.zeros_like(vc), torch.zeros_like(bias, dtype=torch.float32)
    lse_c = (lse - bias.float()[:, None]).contiguous()                 # the kernel's P = exp(S - lse_c) has the bias
    dq_c, dkc, dvc, dsum = qsa_rows_backward(grad_out, q, kc, vc, out32, lse_c, cmp[0], cmp[1], scale)
    return (dq_r.float() + dq_c.float()).to(q.dtype), dk, dv, dkc, dvc, dsum / scale
