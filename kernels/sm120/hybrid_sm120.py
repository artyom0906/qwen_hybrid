"""Hybrid QSA+CSA attention forward on the RTX 5090 (sm_120): one fused kernel (hybrid_sm120.cu), inference only.

Same list-path contract as kernels/nv/hybrid.py, so a caller can switch backends:

    sel = prepare(raw_idx, cmp_idx, T, NB)            # raw_idx (n, Nr), cmp_idx (n, Nc) int32, -1 = empty
    out, _ = forward(q, k, v, kc, vc, sel, bias, scale)

  q            [n, H, 256] bf16      queries (n = rows of the lists)
  k, v         [T, Hkv, 256] bf16    raw tables;  kc, vc [NB, Hkv, 256] bf16 compressed tables
  bias         [H] float             added to the logits of the compressed entries
  out          [n, H, 256] bf16
  sel          (None, (both, end, split), None): both (n, split + nc) int32 = [raw ids padded to a multiple of 8 |
               compressed ids], end (n,) int32 = 1 + the last live entry, split = first compressed slot

Differences from the B200 backend:
  * no backward, no out32 / lse (the second return value is an empty dict);
  * prepare() always returns the list form: with no compressed slots (Nc = 0, plain QSA) the list gets 8 empty
    compressed slots, as hybrid_attn/tail.py:prepare does (kernels/nv/hybrid.py returns the block bitmap there);
  * the tables need not be contiguous: any view whose last dim is contiguous is read in place through its strides,
    e.g. the decoder state `st.k[b, :, :n].transpose(0, 1)` ([Hkv, T, 256] storage) costs no copy;
  * `split` may be any value (the kernel decides raw / compressed per entry), lists of one call share one length.

The .so is built by ./build.sh on first use (and when the .cu is newer); HFA120_SO=<path> loads another build.
`warps` (or HFA120_W): warps per (query, KV head) CTA, 1 / 2 / 4 / 8.  Default: 8 while n * Hkv <= 600 CTAs (the
warps of a CTA split the list: lowest latency; measured best up to ~300 queries on the 170 SMs of a 5090), else 1
(every warp is a query on its own: highest throughput).
"""
import ctypes
import sys
import os
import subprocess

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ARCH = 120
HEADS = (24, 2)
D = 256
NEAR = 4 + 128 + 3      # sink + window + block - 1: the raw slots before the whole selected blocks
DECODE_MAX_CTAS = 600   # n * Hkv up to which the 8-warp kernel is used

_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    so = os.environ.get("HFA120_SO")
    if not so:
        src, so = os.path.join(HERE, "hybrid_sm120.cu"), os.path.join(HERE, "build", "hybrid_sm120_sm_120.so")
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            r = subprocess.run([os.path.join(HERE, "build.sh")], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError("building hybrid_sm120.cu failed:\n" + r.stdout + r.stderr)
    lib = ctypes.CDLL(so)
    vp, i = ctypes.c_void_p, ctypes.c_int
    lib.hfa120_fwd.restype = i
    lib.hfa120_fwd.argtypes = [i, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ctypes.c_float, i, i, i, i, i, i]
    lib.hfa120_fwd_s.restype = i
    lib.hfa120_fwd_s.argtypes = lib.hfa120_fwd.argtypes + [vp]
    _lib = lib
    return lib


def compile_all():
    _load()


def prepare(raw_idx, cmp_idx, T: int = 0, NB: int = 0, block: int = 4):
    """raw_idx (n, Nr), cmp_idx (n, Nc) -> sel.  T, NB, block are unused (kept for the signature of nv/hybrid.py)."""
    i32 = dict(dtype=torch.int32, device=raw_idx.device)
    n, nr = raw_idx.shape
    nc = cmp_idx.shape[1]
    split = (nr + 7) // 8 * 8
    near = min(NEAR, nr)
    both = torch.full((n, split + max(nc, 8)), -1, **i32)
    both[:, :near] = raw_idx[:, :near]
    both[:, split - (nr - near):split] = raw_idx[:, near:]
    if nc:
        both[:, split:] = cmp_idx
    end = ((both >= 0) * torch.arange(1, both.shape[1] + 1, **i32)).amax(1).to(torch.int32)
    return None, (both, end.contiguous(), split), None


_BF16, _I32, _F32 = torch.bfloat16, torch.int32, torch.float32
_ENV_W = int(os.environ.get("HFA120_W", 0))
_strides = {}           # (10 strides) -> ctypes array
_warned = False


def _bad(x, name):
    raise ValueError(f"{name}: expected [rows, heads, {D}] bf16 with a contiguous last dim and 16-byte aligned rows, "
                     f"got shape {tuple(x.shape)}, strides {tuple(x.stride())}, {x.dtype}")


def forward(q, k, v, kc, vc, sel, bias, scale: float, warps: int | None = None, out=None):
    """-> (out [n, H, 256] bf16, {}).  `out`: an existing contiguous [n, H, 256] bf16 tensor to write into.
    The launch is asynchronous on torch's current stream of q's device (like any torch op)."""
    cmp = sel[1]
    if cmp is None:
        raise NotImplementedError("hybrid_sm120 implements the list path only: build `sel` with hybrid_sm120.prepare")
    both, end, split = cmp
    n, H, _ = q.shape
    hkv = k.shape[1]
    L = both.shape[1]
    if both.dtype != _I32 or end.dtype != _I32 or both.shape[0] != n or end.shape[0] != n or not both.is_contiguous() \
            or not end.is_contiguous():
        raise ValueError("lists: both (n, L) / end (n,) must be contiguous int32 with one row per query")
    if H % hkv or H // hkv > 16 or bias.shape[0] != H:
        raise ValueError("heads: H % Hkv == 0, H / Hkv <= 16, bias [H]")
    lib = _lib or _load()
    if out is None:
        out = torch.empty(n, H, D, dtype=_BF16, device=q.device)
    elif out.shape != (n, H, D) or out.dtype != _BF16 or not out.is_contiguous():
        raise ValueError("out: expected a contiguous [n, H, 256] bf16 tensor")
    if n == 0:
        return out, {}
    ptrs, st = [], []
    for x, name in ((q, "q"), (k, "k"), (v, "v"), (kc, "kc"), (vc, "vc")):
        s0, s1, s2 = x.stride()
        p = x.data_ptr()
        if x.dtype != _BF16 or x.shape[2] != D or s2 != 1 or (p | s0 * 2 | s1 * 2) & 15 or (name != "q" and x.shape[1] != hkv):
            _bad(x, name)
        ptrs.append(p)
        st.append(s0 * 2)
        st.append(s1 * 2)
    st = tuple(st)
    cst = _strides.get(st)
    if cst is None:
        cst = _strides[st] = (ctypes.c_int64 * 10)(*st)
    if bias.dtype != _F32 or not bias.is_contiguous():
        bias = bias.detach().to(_F32).contiguous()
    if warps is None:
        warps = _ENV_W or (8 if n * hkv <= DECODE_MAX_CTAS else 1)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    global _warned
    if stream and not _warned:
        _warned = True
        print(f"hybrid_sm120: launching on a non-default stream ({stream:#x})", file=sys.stderr, flush=True)
    rc = lib.hfa120_fwd_s(q.device.index or 0, ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], cst, both.data_ptr(), end.data_ptr(),
                          bias.data_ptr(), out.data_ptr(), scale, H, hkv, n, L, split, warps, stream)
    if rc:
        raise RuntimeError(f"hfa120_fwd failed: {rc}")
    return out, {}
