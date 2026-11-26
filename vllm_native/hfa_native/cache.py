"""Our attention cache and the attention step on it.  No vLLM import here: torch + hybrid_attn only (CPU-testable).

One `LayerCache` per (request, QSA layer):

  K, V    [cap, Hkv, D]   store dtype (bf16 on the device)   RoPE'd keys / values of every token (MLA latent applied)
  KC, VC  [capB, Hkv, D]  store dtype                        compressed entries (hybrid config only)
  KB      [capB, d]       fp32                               index key of every complete block
  CLG     [cap, 4 * Hkv]  fp32                               compressor weight logits of every token (hybrid only)
  pend    [m, d]                                             raw index keys of the tokens of the open block
  GK      [capG, C, d]    fp32                               two-stage selection only (HFA_TWO_STAGE): the C coarse
                                                             keys of every complete group of G blocks

With a host tier (`LayerCache.tier`, tier.py) K and V hold only the rows [base, n) of the device window and a
launch reads a gathered table instead of the whole K / V (`_launch`).

`LayerParams` holds what does not depend on the request (norm weight of the block keys, RoPE table, compressor
bias, entry bias, scale, kernel).

`attend(P, st, q, k, v, qi, key, clg, out)` appends T tokens (any T, any alignment to the block size) and writes
the attention output of these T queries into `out`: the arithmetic of hybrid_attn.decode / vllm_plugin
AppendAttention._append, with the selection and the kernel launch for every T (one query included).
A single token goes to `_attend_one`, which builds the same list with a dozen torch calls and no masks (the
candidates of one query are a contiguous range of blocks).  On a GPU the serving path does not use `_attend_one`
but fused.attend_one, the same step as CUDA kernels; this file stays the reference they are tested against
(tests/test_cache_cpu.py against hybrid_attn's dense layer, tests/gpu_check.py fused against this).

Nothing here reads a value back from the device: all sizes come from host-side counters, so a call only enqueues.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch

from hybrid_attn.core import HybridConfig, candidates, window_start
from hybrid_attn.sparse import build_indices, gathered_attention, slot_counts

SEL_CHUNK = 1024


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Gemma-style RMSNorm ((x / rms) * (1 + w), arithmetic in fp32, result in x.dtype)."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + weight.float())).to(x.dtype)


def rope_neox(x: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
    """x (..., D), cos_sin (..., R) = [cos (R/2) | sin (R/2)] rows of vLLM's `cos_sin_cache`: rotate the first R
    dims, neox style (x1 = x[:R/2], x2 = x[R/2:R]).  Same rotation as hybrid_attn.qwen._rope."""
    r = cos_sin.shape[-1]
    h = r // 2
    cos, sin = cos_sin[..., :h].to(x.dtype), cos_sin[..., h:].to(x.dtype)
    x1, x2 = x[..., :h], x[..., h:r]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., r:]], dim=-1)


def list_sel(raw_idx: torch.Tensor, cmp_idx: torch.Tensor, near: int):
    """(copy of vllm_plugin attention.list_sel)  raw_idx (Tq, Nr), cmp_idx (Tq, Nc) int32, -1 = empty -> the `sel`
    of the list path of the kernels: [raw ids, padded to a multiple of 8 | compressed ids]."""
    tq, nr = raw_idx.shape
    nc = cmp_idx.shape[1] or 8
    split = (nr + 7) // 8 * 8
    near = min(near, nr)
    both = torch.full((tq, split + nc), -1, dtype=torch.int32, device=raw_idx.device)
    both[:, :near] = raw_idx[:, :near]
    both[:, split - (nr - near):split] = raw_idx[:, near:]
    if cmp_idx.shape[1]:
        both[:, split:] = cmp_idx
    end = ((both >= 0) * torch.arange(1, split + nc + 1, dtype=torch.int32, device=raw_idx.device)).amax(1)
    return None, (both, end.to(torch.int32).contiguous(), split), None


@dataclass
class LayerParams:
    cfg: HybridConfig
    n_heads: int
    n_kv: int
    head_dim: int
    scaling: float
    k_ln_weight: torch.Tensor                 # indexer k_layernorm weight [d]
    k_ln_eps: float
    cos_sin_cache: torch.Tensor               # [max_pos, R]
    cmp_bias: torch.Tensor | None = None      # [H] fp32
    overlap_bias: torch.Tensor | None = None  # [2, Hkv] fp32
    backend: object = None                    # kernel module (forward(q, k, v, kc, vc, sel, bias, scale)) or None
    store_dtype: torch.dtype = torch.bfloat16
    select_bytes: int = 8 << 30
    sort_lists: bool = True
    fast_one: bool = True
    topk: str = "torch"                       # decode steps: "radix" (fused.hfa_topk, exact) | "coop" (vLLM's op)
    launcher: object = None                   # nv_launch.NvLauncher: direct launch into an fp32 output
    ptx: object = None                        # ptx_launch.PtxLauncher: kernels/kernel_v2.cu instead of the nv kernel
    fused: object = None                      # fused.Fused: CUDA kernels of the single-query path
    keep_lists: bool = False                  # tests: keep the lists of the last multi-token call
    multi_kernel: bool = False                # multi-token calls select with the row-wise top-k kernel too
    coarse: dict | None = None                # two-stage selection of the multi-token calls (`_select_two_stage`):
    #                                           G (blocks per group), u [C, d], A [C, d, d] (train_coarse.py), budget
    stats: dict = field(default_factory=lambda: {"one": 0, "multi": 0, "tokens": 0, "launch": 0})
    _tmpl: dict = field(default_factory=dict)

    def __post_init__(self):
        self.hybrid = self.cfg.k_raw < self.cfg.top_blocks
        self.nr, self.nc = slot_counts(self.cfg)
        self.near = self.cfg.sink + self.cfg.window + self.cfg.block - 1
        self.split = (self.nr + 7) // 8 * 8
        self.arch = getattr(self.backend, "ARCH", None)

    def block_keys(self, pooled: torch.Tensor, first_pos: torch.Tensor) -> torch.Tensor:
        """pooled (nb, d) mean raw index keys, first_pos (nb,) long position of each block's first token."""
        return rope_neox(rms_norm(pooled, self.k_ln_weight, self.k_ln_eps), self.cos_sin_cache[first_pos]).float()


def _grow(buf, used: int, need: int, like: torch.Tensor, tail: tuple, dtype, cap_hint: int = 0):
    """Buffer [cap, *tail] with the first `used` rows kept and room for `need` rows (25 % slack)."""
    if buf is not None and buf.shape[0] >= need:
        return buf
    cap = max(need + max(need // 4, 1024), cap_hint)
    new = torch.empty((cap, *tail), dtype=dtype, device=like.device)
    if buf is not None and used:
        new[:used].copy_(buf[:used])
    return new


class LayerCache:
    __slots__ = ("n", "nb", "K", "V", "KC", "VC", "KB", "CLG", "pend", "hint", "tier", "base", "GK", "ng")

    def __init__(self, hint: int = 0, tier=None):
        self.n = self.nb = 0
        self.hint = hint          # tokens the sequence is known to reach (the prompt): allocated at once
        self.K = self.V = self.KC = self.VC = self.KB = self.CLG = self.pend = None
        self.tier = tier          # tier.RawTier: K / V then hold only the rows [base, n) (at offset row - base)
        self.base = 0
        self.GK, self.ng = None, 0   # two-stage selection: coarse keys of the first ng groups of blocks

    def nbytes(self) -> int:
        """Device bytes in use."""
        tot = 0
        for x, n in ((self.K, self.n - self.base), (self.V, self.n - self.base), (self.KC, self.nb),
                     (self.VC, self.nb), (self.KB, self.nb), (self.CLG, self.n)):
            if x is not None:
                tot += x[0].numel() * x.element_size() * n
        if self.GK is not None:
            tot += self.GK[0].numel() * self.GK.element_size() * self.ng
        return tot

    def host_bytes(self) -> int:
        return self.tier.nbytes(self)[0] if self.tier is not None else 0

    def rewind(self, n: int, block: int, group: int = 0) -> None:
        """Forget the tokens from position n on (context reuse, HFA_REUSE: a kept context continues from the
        prefix it shares with the next request).  Every table is append-only and row / block j depends on the
        tokens up to its own end only, so the first n rows, the first n // block block keys and compressed
        entries and the coarse keys of the complete groups (`group` blocks each) are what a request that stopped
        at n holds; the raw index keys of an open block are not kept, hence n on a block boundary."""
        if n == self.n:
            return
        if not 0 <= n < self.n or n % block:
            raise ValueError(f"rewind to {n}: the cache holds {self.n} tokens, blocks of {block}")
        if self.tier is not None:
            self.tier.rewind(self, n)
        self.n, self.nb = n, n // block
        if group:
            self.ng = min(self.ng, self.nb // group)


def _scores(qi: torch.Tensor, kb: torch.Tensor) -> torch.Tensor:
    """qi (Tq, hi, d) fp32, kb (NB, d) fp32 -> (1, Tq, NB)."""
    return (torch.relu(torch.einsum("thd,nd->tnh", qi, kb)).sum(-1) / math.sqrt(qi.shape[-1]))[None]


def _append(P: LayerParams, st: LayerCache, k, v, key, clg) -> tuple[int, int]:
    """Rows of T new tokens into the cache: K / V, the index keys and compressed entries of the blocks they
    complete.  Returns (n0, nb0), the sizes before."""
    cfg, m = P.cfg, P.cfg.block
    T, n0, nb0 = k.shape[0], st.n, st.nb
    sd, d = P.store_dtype, key.shape[-1]
    if st.tier is not None:
        st.tier.make_room(st, T, k, sd)
    else:
        st.K = _grow(st.K, n0, n0 + T, k, tuple(k.shape[1:]), sd, st.hint)
        st.V = _grow(st.V, n0, n0 + T, k, tuple(k.shape[1:]), sd, st.hint)
    o = st.base                                 # 0 without the host tier
    st.K[n0 - o:n0 - o + T].copy_(k)
    st.V[n0 - o:n0 - o + T].copy_(v)
    if P.hybrid:
        st.CLG = _grow(st.CLG, n0, n0 + T, k, (clg.shape[-1],), torch.float32, st.hint)
        st.CLG[n0:n0 + T].copy_(clg)
    if st.pend is None:
        st.pend = torch.empty(m, d, dtype=key.dtype, device=key.device)
    r = n0 % m
    nbn = (r + T) // m
    if nbn == 0:
        st.pend[r:r + T].copy_(key)
        st.n = n0 + T
        return n0, nb0
    keys = torch.cat([st.pend[:r], key]) if r else key
    pooled = keys[:nbn * m].reshape(nbn, m, d).float().mean(1).to(key.dtype)
    first = torch.arange(nb0, nb0 + nbn, device=key.device) * m
    st.KB = _grow(st.KB, nb0, nb0 + nbn, k, (d,), torch.float32, st.hint // m)
    st.KB[nb0:nb0 + nbn].copy_(P.block_keys(pooled, first))
    rem = r + T - nbn * m
    if rem:
        st.pend[:rem].copy_(keys[nbn * m:])
    st.n, st.nb = n0 + T, nb0 + nbn
    if P.hybrid:
        # entry j reads the tokens [m (j - 1), m (j + 1)): softmax weights over [previous block | own block]
        hkv, D = P.n_kv, P.head_dim
        b0 = max(nb0 - 1, 0)
        span = nb0 + nbn - b0
        lg = st.CLG[b0 * m:(nb0 + nbn) * m].view(span, m, 2, 2, hkv)             # [block, token, kv, role, head]
        own = lg[span - nbn:, :, :, 0]                                             # (nbn, m, 2, Hkv)
        if cfg.overlap:
            prev = lg[:, :, :, 1] + P.overlap_bias.to(lg.dtype)
            if nb0 == 0:
                prev = torch.cat([prev.new_full((1, m, 2, hkv), -math.inf), prev[:-1]], 0)
            else:
                prev = prev[:-1]
            w = torch.softmax(torch.cat([prev, own], 1), dim=1)                     # (nbn, 2m, 2, Hkv)
        else:
            w = torch.softmax(own, dim=1)
        st.KC = _grow(st.KC, nb0, nb0 + nbn, k, (hkv, D), sd, st.hint // m)
        st.VC = _grow(st.VC, nb0, nb0 + nbn, k, (hkv, D), sd, st.hint // m)
        for kv, (src, dst) in enumerate(((st.K, st.KC), (st.V, st.VC))):
            x = src[b0 * m - o:(nb0 + nbn) * m - o].float().view(span, m, hkv, D)
            xo = x[span - nbn:]
            if cfg.overlap:
                xp = torch.cat([x.new_zeros(1, m, hkv, D), x[:-1]], 0) if nb0 == 0 else x[:-1]
                xo = torch.cat([xp, xo], 1)                                         # (nbn, 2m, Hkv, D)
            dst[nb0:nb0 + nbn].copy_((w[:, :, kv, :, None] * xo).sum(1))
    return n0, nb0


TIER_QUERY_CHUNK = 4096      # host tier: queries per launch on one temporary table


def _launch(P: LayerParams, st: LayerCache, q, sel, out, ri=None, ci=None) -> None:
    """Attention of the queries q over the cache.  sel: the kernels' list form (None, (both, end, split), None);
    ri / ci: the same lists as raw / compressed ids for the torch reference (backend None)."""
    if st.tier is None or st.base == 0:         # no tier, or the whole context is still in the device window
        _launch_tables(P, st, q, st.K[:st.n], st.V[:st.n], sel, out, ri, ci)
        return
    tq = q.shape[0]
    if tq == 1 and P.fused is not None and sel is not None and q.dtype == torch.bfloat16 and st.K.dtype == q.dtype:
        from .fused import tier_launch_one        # decode step: one kernel builds the table

        tier_launch_one(P, st, q, sel, out)
        return
    for a in range(0, tq, TIER_QUERY_CHUNK):
        b = min(a + TIER_QUERY_CHUNK, tq)
        if P.backend is None:
            kt, vt, loc = st.tier.table(st, ri[a:b])
            _launch_tables(P, st, q[a:b], kt, vt, None, out[a:b], loc, ci[a:b])
        else:
            both, end, split = sel[1]
            kt, vt, loc = st.tier.table(st, both[a:b, :split])
            both2 = torch.cat([loc, both[a:b, split:]], 1) if both.shape[1] > split else loc.contiguous()
            _launch_tables(P, st, q[a:b], kt, vt, (None, (both2, end[a:b], split), None), out[a:b])
        del kt, vt


def _launch_tables(P: LayerParams, st: LayerCache, q, K, V, sel, out, ri=None, ci=None) -> None:
    """One launch: raw tables K, V [rows, Hkv, D], the compressed tables of the cache."""
    nb = st.nb
    P.stats["launch"] += 1
    if P.backend is None:                      # torch reference of the kernel contract (tests, no kernel)
        f = lambda x: x.float().transpose(0, 1)[None]  # noqa: E731   (1, heads, rows, D)
        kc = f(st.KC[:nb]) if P.hybrid and nb else q.new_zeros(1, P.n_kv, 1, P.head_dim, dtype=torch.float32)
        vc = f(st.VC[:nb]) if P.hybrid and nb else kc
        bias = P.cmp_bias if P.cmp_bias is not None else q.new_zeros(P.n_heads, dtype=torch.float32)
        tq = q.shape[0]
        for a in range(0, tq, SEL_CHUNK):
            o = gathered_attention(f(q[a:a + SEL_CHUNK]), f(K), f(V), kc, vc, ri[None, a:a + SEL_CHUNK],
                                   ci[None, a:a + SEL_CHUNK], bias, P.scaling)
            out[a:a + SEL_CHUNK].copy_(o[0].transpose(0, 1))
        return
    if P.hybrid and nb:
        kc, vc, bias = st.KC[:nb], st.VC[:nb], P.cmp_bias
    else:
        kc = vc = P._tmpl.get("zkc")
        if kc is None:
            kc = vc = P._tmpl["zkc"] = torch.zeros(1, P.n_kv, P.head_dim, dtype=torch.bfloat16, device=q.device)
            P._tmpl["zbias"] = torch.zeros(P.n_heads, dtype=torch.float32, device=q.device)
        bias = P._tmpl["zbias"]
    if P.ptx is not None and (q.shape[0] > 1 or P.ptx.decode or P.launcher is None or out.dtype != torch.float32):
        both, end, split = sel[1]                # one query: the host knows where its list ends (-1 = unknown)
        eh = P._tmpl.get("end_host", -1) if q.shape[0] == 1 else -1
        P.ptx.forward(q, K, V, kc, vc, both, end, split, bias, P.scaling, out, eh if eh >= 0 else None,
                      nb <= P.cfg.top_blocks, P.nc > 0)
    elif P.arch == 120:
        if out.dtype == torch.bfloat16:
            P.backend.forward(q, K, V, kc, vc, sel, bias, P.scaling, out=out)
        else:
            out.copy_(P.backend.forward(q, K, V, kc, vc, sel, bias, P.scaling)[0])
    elif P.launcher is not None and out.dtype == torch.float32:
        both, end, split = sel[1]                # the kernel writes its fp32 output into `out`
        P.launcher.forward(q, K, V, kc, vc, both, end, split, bias, P.scaling, out)
    else:
        o, extra = P.backend.forward(q, K, V, kc, vc, sel, bias, P.scaling)
        out.copy_(extra["out32"] if out.dtype == torch.float32 else o)     # fp32: no rounding before the gate


def _select_multi_coop(P: LayerParams, st: LayerCache, qi, n0: int):
    """Lists of the queries at positions n0.. with a row-wise top-k kernel: per piece of rows one score matrix
    [rows, blocks], one top-k launch, lists by row-wise torch ops.  P.topk == "radix": fused.hfa_topk (exact);
    "coop": vLLM's `persistent_topk` (what its QSA indexer runs on prefill rows,
    models/qwen4_exp/nvidia/ops/qsa_indexer.py:477; approximate at a crowded boundary bin).  The selected set is
    unsorted, possibly with -1 holes; the best k_raw of a row are ranked out by a top-k over its selected
    scores."""
    cfg, m = P.cfg, P.cfg.block
    kr, top_k = cfg.k_raw, cfg.top_blocks
    tq, nb, dev = qi.shape[0], st.nb, qi.device
    lo = cfg.sink // m
    ncap = top_k if P.nc else 8
    L = P.split + ncap
    width = max(64, (nb + 63) // 64 * 64)
    per_query = width * (qi.shape[1] + 2) * 4
    step = max(16, min(SEL_CHUNK, P.select_bytes // per_query))
    qf = qi.float()
    kb = st.KB[:nb]
    ws_buf = P._tmpl.get("ws_multi")
    if ws_buf is None:
        ws_buf = P._tmpl["ws_multi"] = torch.empty(1 << 20, dtype=torch.uint8, device=dev)
    ar_m = torch.arange(m, dtype=torch.int32, device=dev)
    ar_sink = torch.arange(cfg.sink, dtype=torch.int32, device=dev)[None]
    ar_win = torch.arange(P.near - cfg.sink, dtype=torch.int32, device=dev)[None]
    ar_l = torch.arange(1, L + 1, dtype=torch.int32, device=dev)
    boths, ends = [], []
    for a in range(0, tq, step):
        b = min(a + step, tq)
        rows = b - a
        t = torch.arange(n0 + a, n0 + b, device=dev)
        ws = (torch.div(t + 1 - cfg.window, m, rounding_mode="floor") * m).clamp_(min=0)
        hi = torch.div(ws, m, rounding_mode="floor")
        sc = torch.full((rows, width), -math.inf, dtype=torch.float32, device=dev)
        if nb:
            sc[:, :nb] = torch.relu(torch.einsum("thd,nd->tnh", qf[a:b], kb)).sum(-1)
            if lo:
                sc[:, :lo] = -math.inf
        if P.topk == "radix":                     # exact, fused.hfa_topk: one block per row
            F = P.fused
            top = torch.empty((rows, top_k), dtype=torch.int32, device=dev)
            hi32 = hi.to(torch.int32).contiguous()
            F._launch(F.stream(), F.cfg(rows, 1024), F.k_topk, sc.data_ptr(), F.i64(width), F.i32(lo),
                      hi32.data_ptr(), F.i32(0), F.i32(top_k), top.data_ptr(), F.i32(0))
        else:
            top = torch.full((rows, top_k), -1, dtype=torch.int32, device=dev)
            torch.ops._C.persistent_topk(sc, hi.to(torch.int32).contiguous(), top, ws_buf, top_k, width)
            top = torch.where((top >= lo) & (top < hi[:, None]), top, -1)   # rows shorter than k take every column
        both = torch.full((rows, L), -1, dtype=torch.int32, device=dev)
        n_sink = torch.minimum(ws, t + 1).clamp_(max=cfg.sink)
        if cfg.sink:
            both[:, :cfg.sink] = torch.where(ar_sink < n_sink[:, None], ar_sink, -1)
        win = ws[:, None].to(torch.int32) + ar_win
        both[:, cfg.sink:P.near] = torch.where(win <= t[:, None], win, -1)
        raw = top
        if P.nc:
            if kr:
                ssc = sc.gather(1, top.clamp(min=0).long()).masked_fill_(top < 0, -math.inf)
                r = ssc.topk(kr, dim=1).indices
                raw = top.gather(1, r)
                both[:, P.split:] = top.scatter(1, r, -1)
            else:
                both[:, P.split:] = top
        if kr:
            far = torch.where(raw[..., None] >= 0, raw[..., None] * m + ar_m, -1)
            both[:, P.split - m * kr:P.split] = far.flatten(1)
        boths.append(both)
        ends.append(((both >= 0) * ar_l).amax(1).to(torch.int32))
        del sc
    both = boths[0] if len(boths) == 1 else torch.cat(boths)
    end = ends[0] if len(ends) == 1 else torch.cat(ends)
    return both, end.contiguous()


def _coarse_keys(P: LayerParams, st: LayerCache) -> int:
    """Two-stage selection: the coarse keys of the groups of G blocks that became complete since the last call,
    from the block keys (experiments/train_coarse.py `Coarse.keys`):  w_cj = softmax_j(kb_j . u_c),
    gk_c = (sum_j w_cj kb_j) A_c.  A group's keys never change once written.  Returns the number of groups."""
    co = P.coarse
    G = co["G"]
    ng = st.nb // G
    if ng > st.ng:
        x = st.KB[st.ng * G:ng * G].view(ng - st.ng, G, st.KB.shape[-1])
        w = torch.einsum("ngd,cd->ncg", x, co["u"]).softmax(-1)
        gk = torch.einsum("ncd,cde->nce", torch.einsum("ncg,ngd->ncd", w, x), co["A"])
        st.GK = _grow(st.GK, st.ng, ng, st.KB, tuple(gk.shape[1:]), torch.float32, st.hint // (P.cfg.block * G))
        st.GK[st.ng:ng].copy_(gk)
        st.ng = ng
    return ng


TS_ROWS = 8192               # two-stage selection: queries per piece at most
TS_PART = 2048               # blocks per CTA of fused.hfa_group_scores
TS_SLICE = 2048              # rows per CTA of fused.hfa_group_scores16
TS_KERNEL = "groups"         # second-stage scores: "groups" (hfa_group_scores16, G == 16) | "rows" (hfa_group_scores)


def _select_two_stage(P: LayerParams, st: LayerCache, qi, n0: int):
    """Lists of the queries at positions n0.. with the two-stage selection of experiments/hybrid_eval.py
    (`two_stage` with a learned variant): per query the groups of G consecutive blocks that hold a candidate block
    are ranked by their coarse keys (max over the C keys of sum_h relu(q_h . gk_c)), the best budget / G groups are
    kept, and the exact selection (index score of every block, top K_B, the best k_raw raw) runs over the
    candidate blocks of the kept groups only.  Returns raw_idx (Tq, Nr), cmp_idx (Tq, Nc) int32 in the form of
    hybrid_attn.sparse.build_indices (ascending, -1 padded).

    With P.fused (device): group scores by one GEMM, both top-k by fused.hfa_topk (exact; of equal scores the
    lowest ids), the block scores of the kept groups by fused.hfa_group_scores.  Otherwise torch ops, the same
    arithmetic (CPU tests; ties between exactly equal scores may resolve differently, as in torch.topk).
    A group is only scored once all its blocks exist: with window >= G * block every group holding a candidate
    block of a query is complete (hub.py refuses the switch otherwise)."""
    cfg, m = P.cfg, P.cfg.block
    co = P.coarse
    G = co["G"]
    kr = cfg.k_raw
    tq, dev = qi.shape[0], qi.device
    hi_n, d = qi.shape[1], qi.shape[2]
    ng = _coarse_keys(P, st)
    kg = min(co["budget"] // G, ng)
    c2 = kg * G
    K = min(cfg.top_blocks, c2)
    lo = cfg.sink // m
    gk, kb = st.GK[:ng], st.KB
    qf = qi.float().contiguous()
    F = P.fused
    kern = F is not None and dev.type == "cuda" and hi_n <= 8 and hi_n * d <= 2048 and kb.dtype == torch.float32
    per_query = (ng * (hi_n * gk.shape[1] + 3) + 4 * c2 + (0 if kern else c2 * (d + hi_n))) * 4
    step = max(16, min(TS_ROWS, P.select_bytes // per_query))
    ar_g = torch.arange(G, device=dev)
    ar_m = torch.arange(m, device=dev)
    ar_ng = None if kern else torch.arange(ng, device=dev)[None]
    ris, cis = [], []
    for a in range(0, tq, step):
        b = min(a + step, tq)
        rows = b - a
        t = torch.arange(n0 + a, n0 + b, device=dev)
        ws = window_start(t, cfg)
        hi = torch.div(ws, m, rounding_mode="floor")                  # candidate blocks of a row: [lo, hi)
        hig = torch.div(hi + G - 1, G, rounding_mode="floor").clamp_(max=ng)     # its groups: [lo // G, hig)
        if gk.shape[1] == 1:
            gs = torch.relu(torch.einsum("thd,nd->tnh", qf[a:b], gk[:, 0])).sum(-1)
        else:
            gs = torch.relu(torch.einsum("thd,ncd->tnch", qf[a:b], gk)).sum(-1).amax(-1)
        if kern:
            stream, i32 = F.stream(), F.i32
            topg = torch.empty((rows, kg), dtype=torch.int32, device=dev)
            hig32, hi32 = hig.to(torch.int32).contiguous(), hi.to(torch.int32).contiguous()
            gs = gs.contiguous()
            F._launch(stream, F.cfg(rows, 1024), F.k_topk, gs.data_ptr(), F.i64(ng), i32(lo // G), hig32.data_ptr(),
                      i32(0), i32(kg), topg.data_ptr(), i32(0))
            if PROF is not None:
                _tick("ts_coarse")
            if TS_KERNEL == "groups" and G == 16 and d <= 128:
                # group-major: slot[r, g] = position of group g in the kept list of row r (-1: not kept)
                slot = torch.full((rows, ng + 1), -1, dtype=torch.int32, device=dev)
                slot.scatter_(1, torch.where(topg >= 0, topg, ng).long(),
                              torch.arange(kg, dtype=torch.int32, device=dev)[None].expand(rows, -1))
                sc2 = torch.full((rows, c2), -math.inf, dtype=torch.float32, device=dev)
                g0 = lo // G
                g1 = min(ng, (max(0, (n0 + b - cfg.window) // m) + G - 1) // G)      # groups of the last row
                nsl = -(-rows // TS_SLICE)
                if g1 > g0:
                    F._launch(stream, F.cfg((g1 - g0) * nsl, 256), F.k_gscores16, kb.data_ptr(),
                              qf.data_ptr() + a * hi_n * d * 4, slot.data_ptr(), F.i64(ng + 1), sc2.data_ptr(),
                              i32(rows), i32(g0), i32(kg), i32(lo), hi32.data_ptr(), i32(hi_n), i32(d), i32(nsl),
                              i32(TS_SLICE))
                del slot
            else:
                sc2 = torch.empty((rows, c2), dtype=torch.float32, device=dev)
                parts = -(-c2 // TS_PART)
                F._launch(stream, F.cfg(rows * parts, 256), F.k_gscores, kb.data_ptr(),
                          qf.data_ptr() + a * hi_n * d * 4, topg.data_ptr(), sc2.data_ptr(), i32(kg), i32(G), i32(lo),
                          hi32.data_ptr(), i32(hi_n), i32(d), i32(parts), i32(TS_PART))
            if PROF is not None:
                _tick("ts_scores")
            cols = torch.empty((rows, K), dtype=torch.int32, device=dev)
            F._launch(stream, F.cfg(rows, 1024), F.k_topk, sc2.data_ptr(), F.i64(c2), i32(0), 0, i32(c2), i32(K),
                      cols.data_ptr(), i32(0))
            cl = cols.long()                                           # c2 >= K: every slot is a column
            srt = sc2.gather(1, cl).sort(dim=1, descending=True)
            cl = cl.gather(1, srt.indices)
            vals = srt.values
            ids = topg.gather(1, torch.div(cl, G, rounding_mode="floor")).long() * G + cl % G
            del sc2, cols
        else:
            gs.masked_fill_(ar_ng >= hig[:, None], -math.inf)
            if lo // G:
                gs[:, :lo // G] = -math.inf
            tg = gs.topk(kg, dim=1)
            topg = torch.where(tg.values > -math.inf, tg.indices, -1)
            if PROF is not None:
                _tick("ts_coarse")
            bid = (topg[:, :, None] * G + ar_g).flatten(1)             # (rows, c2) block ids, negative = no group
            ok = (bid >= lo) & (bid < hi[:, None])
            s2 = torch.relu(torch.einsum("thd,tnd->tnh", qf[a:b], kb[bid.clamp(min=0)])).sum(-1)
            top = s2.masked_fill_(~ok, -math.inf).topk(K, dim=1)
            vals, ids = top.values, bid.gather(1, top.indices)
            del s2, bid, ok
        if PROF is not None:
            _tick("ts_fine")
        # ids: the selected blocks in descending score order -> the lists of sparse.build_indices
        valid = vals > -math.inf
        nbx = st.nb

        def take(idx, okk, n):
            if n == 0:
                return torch.empty(rows, 0, dtype=torch.int32, device=dev)
            key = torch.where(okk, idx, nbx).sort(dim=-1).values
            key = torch.where(key < nbx, key, -1)
            return torch.nn.functional.pad(key, (0, n - key.shape[-1]), value=-1).int()

        sink = torch.arange(cfg.sink, device=dev)[None].expand(rows, -1)
        sink = torch.where((sink <= t[:, None]) & (sink < ws[:, None]), sink, -1)
        win = ws[:, None] + torch.arange(cfg.window + m - 1, device=dev)[None]
        win = torch.where(win <= t[:, None], win, -1)
        blk = take(ids[:, :kr], valid[:, :kr], kr)
        far = torch.where(blk[..., None] >= 0, blk[..., None] * m + ar_m, -1).flatten(-2)
        ris.append(torch.cat([sink, win, far], -1).int())
        cis.append(take(ids[:, kr:], valid[:, kr:], P.nc))
        del gs
    P.stats["two_stage"] = P.stats.get("two_stage", 0) + 1
    return (ris[0], cis[0]) if len(ris) == 1 else (torch.cat(ris), torch.cat(cis))


def _attend_multi(P: LayerParams, st: LayerCache, q, qi, out, n0: int) -> None:
    cfg, tq = P.cfg, q.shape[0]
    P._tmpl["end_host"] = -1
    nb = st.nb
    dev = q.device
    if P.multi_kernel and P.topk in ("coop", "radix") and P.backend is not None and nb > cfg.top_blocks \
            and (P.topk == "coop" or P.fused is not None):
        both, end = _select_multi_coop(P, st, qi, n0)
        if P.keep_lists:
            P._tmpl["last_multi"] = both
        if PROF is not None:
            _tick("multi_select")
        _launch(P, st, q, (None, (both, end, P.split), None), out)
        return
    co = P.coarse
    if co is not None and nb // co["G"] > co["budget"] // co["G"]:    # else every group would be kept: exact below
        ri, ci = _select_two_stage(P, st, qi, n0)
        sel = list_sel(ri, ci, P.near) if P.backend is not None else None
        if P.keep_lists:
            P._tmpl["last_multi"] = _relist(ri, ci, P)
        if PROF is not None:
            _tick("multi_select")
        _launch(P, st, q, sel, out, ri, ci)
        return
    kb = st.KB[:nb] if nb else qi.new_zeros(0, qi.shape[-1], dtype=torch.float32)
    per_query = max(1, nb) * (qi.shape[1] + 3) * 4
    step = max(16, min(SEL_CHUNK, P.select_bytes // per_query))
    ris, cis = [], []
    qf = qi.float()
    for a in range(0, tq, step):
        b = min(a + step, tq)
        r_, c_ = build_indices(_scores(qf[a:b], kb), torch.arange(n0 + a, n0 + b, device=dev), cfg)
        ris.append(r_[0]), cis.append(c_[0])
    ri, ci = (ris[0], cis[0]) if len(ris) == 1 else (torch.cat(ris), torch.cat(cis))
    sel = list_sel(ri, ci, P.near) if P.backend is not None else None
    if P.keep_lists:
        P._tmpl["last_multi"] = torch.cat([ri, torch.full((tq, P.split - P.nr), -1, dtype=ri.dtype, device=dev), ci], 1) \
            if P.backend is None else _relist(ri, ci, P)
    if PROF is not None:
        _tick("multi_select")
    _launch(P, st, q, sel, out, ri, ci)


def _relist(ri, ci, P):
    """(tests) [raw ids | pad to split | compressed ids] of exact lists, the layout of `_select_multi_coop`."""
    return torch.cat([ri, torch.full((ri.shape[0], P.split - P.nr), -1, dtype=ri.dtype, device=ri.device), ci], 1)


def _one_tmpl(P: LayerParams, dev):
    t = P._tmpl.get("one")
    if t is None:
        cfg, m = P.cfg, P.cfg.block
        nc = cfg.top_blocks if P.nc else 8        # room for every selected block (the coop path leaves holes)
        both = torch.full((1, P.split + nc), -1, dtype=torch.int32, device=dev)
        t = P._tmpl["one"] = dict(
            both=both,
            sink=both[0, :cfg.sink],
            win=both[0, cfg.sink:P.near],
            far=both[0, P.split - m * cfg.k_raw:P.split].view(cfg.k_raw, m),
            cmp=both[0, P.split:],
            ar_sink=torch.arange(cfg.sink, dtype=torch.int32, device=dev),
            ar_win=torch.arange(P.near - cfg.sink, dtype=torch.int32, device=dev),
            ar_m=torch.arange(m, dtype=torch.int32, device=dev)[None],
            ar_far=torch.arange(m * cfg.k_raw, dtype=torch.int32, device=dev).view(cfg.k_raw, m),
            end=torch.zeros(1, dtype=torch.int32, device=dev),
            # host-side: what the buffers hold from the last call
            end_val=0, sink_live=0, far_live=0, cmp_live=0, len_val=-1,
        )
    return t


def _coop_buffers(P: LayerParams, tm: dict, width: int, dev):
    sc = tm.get("sc")
    if sc is None or sc.shape[1] < width:
        cap = (width + max(width // 4, 4096) + 3) // 4 * 4
        # the columns below the first candidate block are never written: they stay -inf
        sc = tm["sc"] = torch.full((1, cap), -math.inf, dtype=torch.float32, device=dev)
        tm["len"] = torch.zeros(1, dtype=torch.int32, device=dev)
        tm["top"] = torch.empty(1, P.cfg.top_blocks, dtype=torch.int32, device=dev)
        tm["ws"] = torch.empty(1 << 20, dtype=torch.uint8, device=dev)
        tm["len_val"] = -1
    return sc


def _attend_one(P: LayerParams, st: LayerCache, q, qi, out, t: int) -> None:
    """One query at position t: the list of build_indices + list_sel for that query, without masks (its candidate
    blocks are the contiguous range [lo, hi)).  The list buffer is shared by all calls (launches are in stream
    order); the host remembers how much of it is live, so only what changes is written.

    P.topk == "coop" (decode steps with more candidates than top_blocks): the selection is vLLM's
    `cooperative_topk`, the op of its own QSA indexer (models/qwen4_exp/nvidia/ops/qsa_indexer.py:477): an
    unsorted set, -1 where its boundary bin overflowed (contract: models/deepseek_v41/nvidia/specialized_decode/
    attention/candidate_topk.py).  The best k_raw of the set are ranked out with a small top-k; the compressed
    part of the list is the set with those entries blanked."""
    cfg, m = P.cfg, P.cfg.block
    kr, top_k = cfg.k_raw, cfg.top_blocks
    tm = _one_tmpl(P, q.device)
    ws = max(0, (t + 1 - cfg.window) // m * m)
    lo, hi = cfg.sink // m, ws // m
    cnt = max(0, hi - lo)
    n_sink = min(cfg.sink, ws, t + 1)
    if n_sink != tm["sink_live"]:
        if n_sink > tm["sink_live"]:
            tm["sink"][:n_sink].copy_(tm["ar_sink"][:n_sink])
        else:
            tm["sink"][n_sink:] = -1
        tm["sink_live"] = n_sink
    nwin = t - ws + 1
    torch.add(tm["ar_win"], ws, out=tm["win"])
    if nwin < P.near - cfg.sink:
        tm["win"][nwin:] = -1
    n_raw = min(cnt, kr)
    n_cmp = min(cnt, top_k) - n_raw
    if cnt > top_k and P.topk == "coop":
        w = (hi + 3) // 4 * 4
        sc = _coop_buffers(P, tm, w, q.device)
        torch.sum(torch.relu(st.KB[lo:hi] @ qi[0].float().T), 1, out=sc[0, lo:hi])
        if hi != tm["len_val"]:
            tm["len"].fill_(hi)
            tm["len_val"] = hi
        top = tm["top"]
        top.fill_(-1)
        torch.ops._C.cooperative_topk(sc[:, :w], tm["len"], top, tm["ws"], top_k, w)
        raw = top = top[0]                        # absolute block ids
        if P.nc:
            tm["cmp"].copy_(top)
            if kr:
                r = sc[0].gather(0, top.clamp(min=0).long()).topk(kr).indices
                raw = top.gather(0, r)
                tm["cmp"].index_fill_(0, r, -1)
            n_cmp = top_k                         # all slots written (holes inside)
        if kr:
            torch.add((raw * m)[:, None], tm["ar_m"], out=tm["far"])
            tm["far"].masked_fill_((raw < 0)[:, None], -1)
    elif cnt > kr:                             # the indexer decides what is raw / compressed / dropped
        s = torch.relu(st.KB[lo:hi] @ qi[0].float().T).sum(1)
        top = s.topk(min(cnt, top_k)).indices
        if kr:
            raw = top[:kr]
            if P.sort_lists:
                raw = raw.sort().values
            torch.add(((raw + lo) * m).to(torch.int32)[:, None], tm["ar_m"], out=tm["far"])
        if n_cmp:
            cmp = top[kr:]
            if P.sort_lists:
                cmp = cmp.sort().values
            tm["cmp"][:n_cmp].copy_(cmp + lo)
    elif n_raw:                                # every candidate block is read raw: no scores needed
        torch.add(tm["ar_far"][:n_raw], lo * m, out=tm["far"][:n_raw])
    if n_raw < tm["far_live"]:
        tm["far"][n_raw:tm["far_live"]] = -1
    if n_cmp < tm["cmp_live"]:
        tm["cmp"][n_cmp:tm["cmp_live"]] = -1
    tm["far_live"], tm["cmp_live"] = n_raw, n_cmp
    if n_cmp:
        end = P.split + n_cmp
    elif n_raw:
        end = P.split - m * (kr - n_raw)
    else:
        end = cfg.sink + nwin if nwin > 0 else n_sink
    if end != tm["end_val"]:
        tm["end"].fill_(end)
        tm["end_val"] = end
    P._tmpl["end_host"] = end
    if PROF is not None:
        _tick("list")
    if P.backend is None:
        both = tm["both"]
        ri = torch.cat([both[:, :P.near], both[:, P.split - (P.nr - P.near):P.split]], 1)
        ci = both[:, P.split:] if P.nc else both[:, :0]
        _launch(P, st, q, None, out, ri, ci)
    else:
        _launch(P, st, q, (None, (tm["both"], tm["end"], P.split), None), out)


PROF: dict | None = None      # set to {} to accumulate host seconds per part of `attend` (no synchronisation)
_T = [0.0]
PROF_SYNC = False            # True: synchronise CUDA at every tick (device time per part instead of host time)


def _tick(name: str) -> None:
    if PROF_SYNC:
        torch.cuda.synchronize()
    now = time.perf_counter()
    PROF[name] = PROF.get(name, 0.0) + now - _T[0]
    _T[0] = now


def attend(P: LayerParams, st: LayerCache, q, k, v, qi, key, clg, out) -> None:
    """Append T tokens and attend.  q (T, H, D), k / v (T, Hkv, D): RoPE'd, in the kernel's dtype; qi (T, hi, d)
    normed + RoPE'd index queries; key (T, d) raw index keys; clg (T, 4 Hkv) compressor logits or None;
    out (T, H, D) bf16 or fp32: written in place (not gated)."""
    cfg, m = P.cfg, P.cfg.block
    T = q.shape[0]
    if PROF is not None:
        if PROF_SYNC:
            torch.cuda.synchronize()
        _T[0] = time.perf_counter()
    n0, _ = _append(P, st, k, v, key, clg)
    if PROF is not None:
        _tick("append" if T == 1 else "append_multi")
    P.stats["tokens"] += T
    if T == 1 and P.fast_one:
        P.stats["one"] += 1
        _attend_one(P, st, q, qi, out, n0)
        if PROF is not None:
            _tick("launch")
        return
    P.stats["multi"] += 1
    _attend_multi(P, st, q, qi, out, n0)
    if PROF is not None:
        _tick("multi")


__all__ = ["HybridConfig", "LayerCache", "LayerParams", "attend", "candidates", "list_sel", "rms_norm", "rope_neox"]
