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

import os

import torch

from hqsa.api import qsa_backward, qsa_forward, qsa_hyb_backward, qsa_hyb_forward

ARCH = 100
# nv_bw: rows of K / V per scatter bin of the backward (0 = one launch over the whole list, as nv).  The selected
# whole blocks of a query are spread over all of [0, t): at long T the fp32 dK / dV table they are scattered into no
# longer stays in the L2 cache.  With a bin size the backward runs the near part + the compressed entries in one
# launch and the whole blocks in one launch per range of BIN key rows (lists built once in prepare); the compressed
# entries likewise per BIN rows of Kc / Vc when there are more.  Measured on the B200 at T = 131072: 16384 is the best
# of 8192 / 12288 / 16384 / 32768 / 65536; at T <= 32768 the extra launches cost more than they save (k_raw = 64).
BIN = int(os.environ.get("HFA_BIN", "16384"))
BIN_MIN_T = int(os.environ.get("HFA_BIN_MIN_T", "32768"))  # bins only when T > this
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
    bins = None
    if BIN > 0 and T > max(BIN, BIN_MIN_T) and (nr - near) % 4 == 0:
        # Parts of the list for the launches of the backward, as (ids, counts, split, offs): a launch reads
        # ids[q, offs[q] : offs[q] + counts[q]].  Any partition is correct (every launch adds into the same
        # accumulators); no per-part list is built: the whole blocks are read from `both` and the compressed entries
        # from `first` by ranges of entries, which only needs them ascending per query (as build_indices returns
        # them; sorted here otherwise).
        big = 1 << 30

        def ascending(key, items):                                     # key [T, n] (empty = big), items [T, n, w]
            if bool((key[:, 1:] >= key[:, :-1]).all()):
                return key, None
            key, perm = torch.sort(key, dim=1, stable=True)
            return key, items.gather(1, perm[:, :, None].expand(-1, -1, items.shape[2]))

        def starts(key, rows):                                         # entries before each range of BIN rows
            edges = torch.arange(0, rows + BIN, BIN, **i32)[: (rows + BIN - 1) // BIN + 1]
            return torch.searchsorted(key, edges[None].expand(T, -1).contiguous())

        i32c = lambda x: x.to(torch.int32).contiguous()  # noqa: E731
        more = []
        nbk = (nr - near) // 4
        if nbk:
            blk = raw_idx[:, near:].reshape(T, nbk, 4)                 # whole blocks: keep the 4-entry slots together
            key = blk.amax(2)
            key, srt = ascending(torch.where(key < 0, big, key), blk)
            ids_r, base = (both, split - 4 * nbk) if srt is None else (srt.reshape(T, nbk * 4).contiguous(), 0)
            st = starts(key, T)
            for b in range(st.shape[1] - 1):                           # split = big: rows of K / V only
                more.append((ids_r, i32c((st[:, b + 1] - st[:, b]) * 4), big, i32c(st[:, b] * 4 + base)))
        split0 = (near + 7) // 8 * 8
        first = torch.full((T, split0 + nc), -1, **i32)                # launch 0: the near part + the compressed entries
        first[:, :near] = raw_idx[:, :near]
        if NB > BIN:                                                   # ... of the first BIN rows of Kc / Vc
            key, srt = ascending(torch.where(cmp_idx < 0, big, cmp_idx), cmp_idx[:, :, None])
            first[:, split0:] = cmp_idx if srt is None else srt[:, :, 0]
            st = starts(key, NB)
            end0 = i32c(split0 + st[:, 1])
            for b in range(1, st.shape[1] - 1):                        # split = 0: rows of Kc / Vc only
                more.append((first, i32c(st[:, b + 1] - st[:, b]), 0, i32c(split0 + st[:, b])))
        else:
            first[:, split0:] = cmp_idx
            end0 = ((first >= 0) * torch.arange(1, first.shape[1] + 1, **i32)).amax(1).to(torch.int32).contiguous()
        bins = (first, end0, split0, more)
    return None, (both, end.contiguous(), split, bins), None


def forward(q, k, v, kc, vc, sel, bias, scale: float):
    sel_raw, cmp, meta = sel
    if cmp is None:                                                    # no compressed slots at all (k_raw = K_B)
        out, out32, lse = qsa_forward(q, k, v, sel_raw, *meta, scale)
        return out, dict(out32=out32, lse=lse)
    both, end, split, _ = cmp
    out, out32, lse = qsa_hyb_forward(q, k, v, kc, vc, both, end, split, bias.float().contiguous(), scale)
    return out, dict(out32=out32, lse=lse)


def backward(grad_out, q, k, v, kc, vc, sel, bias, scale: float, st):
    sel_raw, cmp, meta = sel
    out32, lse = st["out32"], st["lse"]
    if cmp is None:
        dq, dk, dv = qsa_backward(grad_out, q, k, v, out32, lse, sel_raw, *meta, scale)
        return dq, dk, dv, torch.zeros_like(kc), torch.zeros_like(vc), torch.zeros_like(bias, dtype=torch.float32)
    both, end, split, bins = cmp
    more = ()
    if bins is not None:
        both, end, split, more = bins
    dq, dk, dv, dkc, dvc, dsum = qsa_hyb_backward(
        grad_out, q, k, v, kc, vc, out32, lse, both, end, split, bias.float().contiguous(), scale, more
    )
    return dq, dk, dv, dkc, dvc, dsum / scale
