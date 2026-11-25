"""Hybrid QSA+CSA attention on NVIDIA's official QSA kernels (cudnn-frontend >= 1.32, `cudnn.ops.qsa_forward /
qsa_backward`, B200 / SM100).  Same result as `sparse.gathered_attention`, forward and backward, without a kernel of
our own:

  raw slots         one QSA call over K / V with the block bitmap (sink block, window blocks, raw-read blocks; the
                    partial current block is cut by hi = t);
  compressed slots  one QSA call over Kc / Vc with every entry repeated 4 times, so that an entry is an ordinary
                    4-token block of that kernel.  Four equal keys weigh 4x, i.e. add log 4 to the logit, which is
                    taken off the bias.
  one softmax       the two calls return (out_i, lse_i); the softmax over the union is
                        lse = logaddexp(lse_raw, lse_cmp + bias - log 4),   out = sum_i exp(lse_i' - lse) out_i.
  backward          the kernel's backward is dS = P (dO.V - dO.out) with P = exp(S - lse): called with the UNION out
                    and lse (shifted by the bias for the compressed call) it returns the exact gradients of the
                    union softmax for its own slots.  d bias[h] = sum_t w_cmp (dO . (out_cmp - out)).

Layout (cudnn): q, out [T, H, 256]; k, v [T, Hkv, 256]; kc, vc [NB, Hkv, 256], NB = T / 4; sel_raw, sel_cmp [T, NB]
uint8; bias [H] fp32.  One sequence, T a multiple of 4.  Selection is not differentiated.
"""
import math

import torch


def bitmaps(raw_idx, cmp_idx, t, nb: int, block: int = 4):
    """(Tq, Nr) raw token ids and (Tq, Nc) compressed entry ids of `sparse.build_indices` (-1 = empty) for the
    queries at positions t -> sel_raw, sel_cmp (Tq, NB) uint8.  Checks that the raw slots are whole blocks up to t."""
    tq = raw_idx.shape[0]
    dev = raw_idx.device
    row = torch.arange(tq, device=dev)[:, None]
    sel_raw = torch.zeros(tq, nb, dtype=torch.uint8, device=dev)
    sel_cmp = torch.zeros(tq, nb, dtype=torch.uint8, device=dev)
    ok = raw_idx >= 0
    sel_raw[row.expand_as(raw_idx)[ok], (raw_idx[ok] // block).long()] = 1
    ok_c = cmp_idx >= 0
    sel_cmp[row.expand_as(cmp_idx)[ok_c], cmp_idx[ok_c].long()] = 1
    first = torch.arange(nb, device=dev) * block
    seen = ((torch.minimum(first[None] + block - 1, t[:, None]) - first[None] + 1).clamp(min=0) * sel_raw).sum(-1)
    assert torch.equal(seen, ok.sum(-1)), "raw slots are not whole blocks cut at t"
    return sel_raw, sel_cmp


class Meta:
    """Per-sequence metadata of the bitmap QSA API (one sequence of T tokens, 4-token blocks)."""

    def __init__(self, T: int, device, block: int = 4):
        i32 = dict(dtype=torch.int32, device=device)
        self.lo = torch.zeros(T, **i32)
        self.hi = torch.arange(T, **i32)
        self.base = torch.zeros(T, **i32)
        self.first = torch.arange(0, T, block, **i32)
        self.last = (self.first + block - 1).clamp(max=T - 1)

    def args(self, sel):
        return (sel, self.lo, self.hi, self.base, self.base, self.first, self.last)


def forward(q, k, v, kc, vc, sel_raw, sel_cmp, bias, scale: float, meta: Meta = None):
    """-> out (bf16), state for `backward`."""
    from cudnn.ops import qsa_forward

    meta = meta or Meta(q.shape[0], q.device)
    kc4, vc4 = kc.repeat_interleave(4, 0), vc.repeat_interleave(4, 0)
    _, o_r, l_r = qsa_forward(q, k, v, *meta.args(sel_raw), scale)
    _, o_c, l_c = qsa_forward(q, kc4, vc4, *meta.args(sel_cmp), scale)
    shift = (bias.float() - math.log(4.0))[:, None]                    # [H, 1]
    l_c = l_c + shift
    lse = torch.logaddexp(l_r, l_c)
    live = torch.isfinite(lse)
    safe = torch.where(live, lse, 0.0)
    w_r = torch.where(live, torch.exp(l_r - safe), 0.0).T.contiguous()[..., None]  # [T, H, 1]
    w_c = torch.where(live, torch.exp(l_c - safe), 0.0).T.contiguous()[..., None]
    out32 = (w_r * o_r + w_c * o_c).contiguous()
    return out32.to(q.dtype), dict(out32=out32, lse=lse, shift=shift, o_c=o_c, w_c=w_c, kc4=kc4, vc4=vc4, meta=meta)


def backward(grad_out, q, k, v, sel_raw, sel_cmp, scale: float, st):
    """-> dq, dk, dv, dkc, dvc (bf16), dbias (fp32)."""
    from cudnn.ops import qsa_backward

    meta, out32, lse = st["meta"], st["out32"], st["lse"]
    dq_r, dk, dv = qsa_backward(grad_out, q, k, v, out32, lse, *meta.args(sel_raw), scale)
    lse_c = (lse - st["shift"]).contiguous()
    dq_c, dk4, dv4 = qsa_backward(grad_out, q, st["kc4"], st["vc4"], out32, lse_c, *meta.args(sel_cmp), scale)
    nb = dk4.shape[0] // 4
    dkc = dk4.float().view(nb, 4, *dk4.shape[1:]).sum(1).to(dk4.dtype)
    dvc = dv4.float().view(nb, 4, *dv4.shape[1:]).sum(1).to(dv4.dtype)
    dbias = (st["w_c"][..., 0] * (grad_out.float() * (st["o_c"] - out32)).sum(-1)).sum(0)
    return (dq_r.float() + dq_c.float()).to(q.dtype), dk, dv, dkc, dvc, dbias
