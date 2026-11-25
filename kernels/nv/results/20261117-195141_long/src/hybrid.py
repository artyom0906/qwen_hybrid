"""Hybrid QSA+CSA attention on the forked NVIDIA QSA kernels (./hqsa, a copy of cudnn.QSA of nvidia-cudnn-frontend
1.32.3).  Contract: see bench.py.  This is the file (with ./hqsa) that the loop of program.md optimises.

Both directions read ONE merged list per query, [raw token ids, padded to a multiple of 8 | compressed ids]: a gather
quad / a block slot (4 entries) takes its rows from K / V or from Kc / Vc by its position in the list.  No bitmap, no
compaction, no torch glue.

  forward           ONE kernel, one softmax (HYBRID rows mode of the forked gather kernel): bias[h] is added to the
                    scores of the compressed keys before the max / exp.
  backward          ONE launch of the HYBRID rows mode of the forked backward kernel (+ its prep / finish passes):
                    dS = P (dO.V - dO.out), P = exp(S + bias on the compressed rows - lse); dQ in one accumulator,
                    dK / dV and dKc / dVc scattered into one fp32 table [T + NB], d bias = the kernel's sum of dS
                    over the compressed rows / scale.  A raw slot of 4 consecutive tokens is one tiled TMA load.
  no compressed slots at all (k_raw = K_B): the unmodified QSA forward / backward on the block bitmap.
"""

import torch

from hqsa.api import qsa_backward, qsa_forward, qsa_hyb_backward, qsa_hyb_forward

ARCH = 100
HEADS = (24, 2)
NEAR = 4 + 128 + 3      # sink + window + block - 1: the raw slots before the whole selected blocks (sparse.slot_counts)


def compile_all():
    """Compile every kernel this file can launch for sm_100a, without a B200 (run by check.py on the workstation
    before a job is submitted).  Keep it complete when kernels are added or changed."""
    import cutlass

    from hqsa import _forward, _metadata
    from hqsa.kernels import bprop_sm100, bprop_sm100_base, fprop_sm100

    hq, hkv = HEADS
    for gated in (False, True):                                                     # Nc = 0 only
        _forward.compile_kernel(hq, hkv, ARCH, gated)
    _metadata.compile_kernel(ARCH)
    bprop_sm100.compile_kernel(cutlass.BFloat16, hq, hkv, ARCH)
    fprop_sm100.compile_hyb_kernel(cutlass.BFloat16, hq, hkv, ARCH)                 # the forward (both slot kinds)
    bprop_sm100_base.compile_hyb_kernel(cutlass.BFloat16, hq, hkv, ARCH)            # the backward (both slot kinds)


def prepare(raw_idx, cmp_idx, T: int, NB: int, block: int = 4):
    dev = raw_idx.device
    i32 = dict(dtype=torch.int32, device=dev)
    nr, nc = raw_idx.shape[1], cmp_idx.shape[1]
    if nc == 0:                                                        # the block bitmap of the unmodified QSA
        row = torch.arange(T, device=dev)[:, None]
        sel_raw = torch.zeros(T, NB, dtype=torch.uint8, device=dev)
        ok = raw_idx >= 0
        sel_raw[row.expand_as(raw_idx)[ok], (raw_idx[ok] // block).long()] = 1
        zero, first = torch.zeros(T, **i32), torch.arange(0, T, block, **i32)
        return sel_raw, None, (zero, torch.arange(T, **i32), zero, zero, first, (first + block - 1).clamp(max=T - 1))
    # the kernels read the list themselves and skip -1 anywhere in it; count = end of the last live entry.  The
    # padding goes between the near part and the whole blocks, so that every block starts a slot of 4 entries (the
    # backward loads such a slot with one TMA; any other layout is still correct, only slower).
    split = (nr + 7) // 8 * 8                                          # a gather warp (8 keys) never mixes the tables
    near = min(NEAR, nr)
    both = torch.full((T, split + nc), -1, **i32)
    both[:, :near] = raw_idx[:, :near]
    both[:, split - (nr - near):split] = raw_idx[:, near:]
    both[:, split:] = cmp_idx
    end = ((both >= 0) * torch.arange(1, split + nc + 1, **i32)).amax(1).to(torch.int32)
    return None, (both, end.contiguous(), split), None


def forward(q, k, v, kc, vc, sel, bias, scale: float):
    sel_raw, cmp, meta = sel
    if cmp is None:                                                    # no compressed slots at all (k_raw = K_B)
        out, out32, lse = qsa_forward(q, k, v, sel_raw, *meta, scale)
        return out, dict(out32=out32, lse=lse)
    both, end, split = cmp
    out, out32, lse = qsa_hyb_forward(q, k, v, kc, vc, both, end, split, bias.float().contiguous(), scale)
    return out, dict(out32=out32, lse=lse)


def backward(grad_out, q, k, v, kc, vc, sel, bias, scale: float, st):
    sel_raw, cmp, meta = sel
    out32, lse = st["out32"], st["lse"]
    if cmp is None:
        dq, dk, dv = qsa_backward(grad_out, q, k, v, out32, lse, sel_raw, *meta, scale)
        return dq, dk, dv, torch.zeros_like(kc), torch.zeros_like(vc), torch.zeros_like(bias, dtype=torch.float32)
    both, end, split = cmp
    dq, dk, dv, dkc, dvc, dsum = qsa_hyb_backward(
        grad_out, q, k, v, kc, vc, out32, lse, both, end, split, bias.float().contiguous(), scale
    )
    return dq, dk, dv, dkc, dvc, dsum / scale
