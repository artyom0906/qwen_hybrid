"""Hybrid QSA+CSA attention on the forked NVIDIA QSA kernels (./hqsa, a copy of cudnn.QSA of nvidia-cudnn-frontend
1.32.3).  Contract: see bench.py.  This is the file (with ./hqsa) that the loop of program.md optimises.

Two kernel calls glued by an exact log-sum-exp identity:
  raw slots         one unmodified QSA call over K / V with the block bitmap (sink block, window blocks, raw-read
                    blocks; the partial current block is cut by hi = t);
  compressed slots  one call of the ROWS mode of the forked kernels over Kc / Vc: the per-query list `cmp_idx` is read
                    directly (one row of Kc / Vc per entry, four unrelated entries per gather quad; no bitmap, no
                    compaction, no repeat of Kc / Vc);
  one softmax       lse = logaddexp(lse_raw, lse_cmp + bias),  out = sum_i exp(lse_i' - lse) out_i;
  backward          the kernel computes dS = P (dO.V - dO.out), P = exp(S - lse): called with the UNION out and lse
                    (shifted by the bias for the compressed call) it returns the exact gradients of the union softmax
                    for its own slots.  d bias[h] = sum_t w_cmp (dO . (out_cmp - out)).
"""

import torch

from hqsa.api import qsa_backward, qsa_forward, qsa_rows_backward, qsa_rows_forward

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
    fprop_sm100.compile_rows_kernel(cutlass.BFloat16, hq, hkv, ARCH)                # compressed call, forward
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
    nc = cmp_idx.shape[1]
    if nc:
        # the kernel reads the list itself and skips -1 anywhere in it; count = end of the last live entry
        ids = cmp_idx.to(torch.int32).contiguous()
        count = ((ids >= 0) * torch.arange(1, nc + 1, **i32)).amax(1).to(torch.int32).contiguous()
        cmp = (ids, count)
    return sel_raw, cmp, meta


def forward(q, k, v, kc, vc, sel, bias, scale: float):
    sel_raw, cmp, meta = sel
    out_r, o_r, l_r = qsa_forward(q, k, v, sel_raw, *meta, scale)
    if cmp is None:                                                    # no compressed slots at all (k_raw = K_B)
        return out_r, dict(out32=o_r, lse=l_r)
    _, o_c, l_c = qsa_rows_forward(q, kc, vc, *cmp, scale)
    shift = bias.float()[:, None]                                      # [H, 1]
    l_c = l_c + shift
    lse = torch.logaddexp(l_r, l_c)
    live = torch.isfinite(lse)
    safe = torch.where(live, lse, 0.0)
    w_r = torch.where(live, torch.exp(l_r - safe), 0.0).T.contiguous()[..., None]  # [T, H, 1]
    w_c = torch.where(live, torch.exp(l_c - safe), 0.0).T.contiguous()[..., None]
    out32 = (w_r * o_r + w_c * o_c).contiguous()
    return out32.to(q.dtype), dict(out32=out32, lse=lse, shift=shift, o_c=o_c, w_c=w_c)


def backward(grad_out, q, k, v, kc, vc, sel, bias, scale: float, st):
    sel_raw, cmp, meta = sel
    out32, lse = st["out32"], st["lse"]
    dq_r, dk, dv = qsa_backward(grad_out, q, k, v, out32, lse, sel_raw, *meta, scale)
    if cmp is None:
        return dq_r, dk, dv, torch.zeros_like(kc), torch.zeros_like(vc), torch.zeros_like(bias, dtype=torch.float32)
    lse_c = (lse - st["shift"]).contiguous()
    dq_c, dkc, dvc = qsa_rows_backward(grad_out, q, kc, vc, out32, lse_c, *cmp, scale)
    dbias = (st["w_c"][..., 0] * (grad_out.float() * (st["o_c"] - out32)).sum(-1)).sum(0)
    return (dq_r.float() + dq_c.float()).to(q.dtype), dk, dv, dkc, dvc, dbias
