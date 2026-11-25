"""DecodeAttention with a multi-token path on an existing layer state, a selectable attention kernel and the MLA
latent of the distilled student.

hybrid_attn.decode.DecodeAttention runs the whole-sequence path only on an empty state; every later token is a
single step.  Two things the server needs are therefore per-token there: filling a long context in pieces, and
appending the new part of a prompt (a tool result, the next user turn) to a context kept from the last request.

`AppendAttention._append` runs T = j * block new tokens at once on a state whose length is a multiple of the block:
the same arithmetic as `_whole` for the positions [n, n + T) -- projections and compressed entries of the new
tokens (the first new entry also reads the last cached block, as in `_step`), index keys of the new blocks, block
selection of the new queries over all complete blocks, then one attention launch of the new queries over the
cached + new rows.  Tokens before the state is block-aligned and after the last complete block are single steps of
the parent class (gathered attention in torch, fp32; one query needs no kernel).

Attention launch (`_attend`), for `_whole` and `_append` alike -- `backend`:
  None      gathered attention in torch (hybrid_attn.sparse.gathered_attention)
  a module  with the contract of the list path of kernels/nv/hybrid.py:
              forward(q [Tq, H, D], k [n, Hkv, D], v, kc [NB, Hkv, D], vc, sel, bias [H] fp32, scale) -> (out, _)
              sel = (None, (both [Tq, split + Nc] int32, end [Tq] int32, split), None)
            kernels/nv/hybrid.py (B200, sm_100a) and kernels/sm120/hybrid_sm120.py (RTX 5090) are such modules.
            The lists are laid out here (`list_sel`, the layout of hybrid.prepare / hybrid_attn.tail.prepare), so a
            launch of fewer queries than rows and a config without compressed slots take the same path; the block
            bitmap of the unmodified QSA kernel (one query per row, O(T * NB) bytes) is not used.

MLA latent (`latent` = the per-KV-head map P of experiments/distill_latent.py, [Hkv, 2D, 2D] of rank r): the
normed key and the value of every token are replaced by [k | v] P before RoPE, as the hooks of
experiments/hybrid_eval.py do for the whole-sequence layer; here it is part of `_qkv`, so the steps and the append
path see the same K / V.

Host tier (`raw_tier="host"`, rawstore.HostRaw; batch size 1): the raw K / V of the context live in host memory.
A launch then reads a temporary table: per chunk of `query_chunk` queries the union of the rows their lists name
is fetched (the recent rows from a device window, the rest from the host), the lists are renumbered to that table,
and the same `_attend` runs on it.  Single steps do the same with one query (`_step_host`, otherwise the
arithmetic of DecodeAttention._step).  The gathered values are the rows the all-on-device state would read, so
the torch path is bitwise the same on both tiers.

`shadow` (tests, the B200 check): every kernel launch is repeated in torch on the same Q / K / V / lists and the
relative difference of the two outputs is recorded in `shadow_stats`.

Nothing here differentiates; inference only.
"""
from __future__ import annotations

import torch

from .paths import add_project_to_path

add_project_to_path()
from hybrid_attn.decode import SEL_CHUNK, STATE_ATTR, DecodeAttention, LayerState, _put, _up  # noqa: E402
from hybrid_attn.qwen import _rope  # noqa: E402
from hybrid_attn.sparse import build_indices, gathered_attention  # noqa: E402

from .rawstore import HostRaw  # noqa: E402

LAT_PIECE = 32768


def list_sel(raw_idx: torch.Tensor, cmp_idx: torch.Tensor, near: int):
    """raw_idx (Tq, Nr), cmp_idx (Tq, Nc) int32, -1 = empty -> the `sel` of the list path: one merged list per
    query, [raw ids, padded to a multiple of 8 | compressed ids]; the `near` leading raw slots stay in front, the
    whole selected blocks end at the split so that each starts a slot of 4 entries.  With Nc == 0 the compressed
    part is 8 empty slots (as hybrid_attn.tail.prepare)."""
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


class AppendAttention(DecodeAttention):
    def __init__(self, orig, cfg, backend=None, append_min_blocks: int = 2, latent: torch.Tensor | None = None,
                 kernel: bool | None = None, raw_tier: str = "device", raw_window: int = 4096, raw_capacity: int | None = None,
                 query_chunk: int = 4096):
        if kernel:                                         # the signature of DecodeAttention: kernels/nv
            from hybrid_attn.kernel_layer import hybrid as backend
        super().__init__(orig, cfg, kernel=backend is not None)
        self.backend = backend
        self.append_min_blocks = max(1, int(append_min_blocks))
        self.latent = latent
        assert raw_tier in ("device", "host") and query_chunk > 0
        self.raw_tier, self.raw_window, self.raw_capacity, self.query_chunk = raw_tier, raw_window, raw_capacity, query_chunk
        self.union_stats = {"launches": 0, "queries": 0, "rows": 0, "max_rows": 0}
        self.select_bytes = 8 << 30                        # see _select; the session lowers it on small cards
        self.calls = {"whole": 0, "append": 0, "step": 0}   # tokens per path (tests, logs)
        self.shadow = False
        self.shadow_stats: dict = {}

    @property
    def backend(self):
        return self._backend

    @backend.setter
    def backend(self, b):
        self._backend, self.kernel = b, b is not None      # `kernel` also picks the state dtype in the parent

    # ---- projections (+ MLA latent) ----
    def _qkv(self, hs, cos, sin):
        if self.latent is None:
            return super()._qkv(hs, cos, sin)
        o, hd = self.orig, self.orig.head_dim
        B, T, _ = hs.shape
        q, gate = torch.chunk(o.q_proj(hs).view(B, T, -1, hd * 2), 2, dim=-1)
        q = _rope(o.q_norm(q).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
        k = o.k_norm(o.k_proj(hs).view(B, T, -1, hd))
        v = o.v_proj(hs).view(B, T, -1, hd)
        k2, v2 = torch.empty_like(k), torch.empty_like(v)
        for a in range(0, T, LAT_PIECE):                   # in pieces: the float32 pair is 4 KB per token
            sl = slice(a, a + LAT_PIECE)
            z = torch.einsum("bthd,hde->bthe", torch.cat([k[:, sl], v[:, sl]], -1).float(), self.latent)
            k2[:, sl], v2[:, sl] = z[..., :hd].to(k.dtype), z[..., hd:].to(v.dtype)
            del z
        k = _rope(k2.transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
        return q, gate, k, v2.transpose(1, 2)

    # ---- attention of Tq queries over n >= Tq rows ----
    def _attend(self, q, k, v, kc, vc, ri, ci, path: str):
        """q (B, H, Tq, D); k, v (B, Hkv, n, D); kc, vc (B, Hkv, NB, D); lists (B, Tq, Nr / Nc) -> (B, Tq, H, D)."""
        cfg, tq = self.cfg, q.shape[2]

        def torch_rows(q_, k_, v_, kc_, vc_):
            return torch.cat([gathered_attention(q_[:, :, a:a + SEL_CHUNK], k_, v_, kc_, vc_, ri[:, a:a + SEL_CHUNK],
                                                 ci[:, a:a + SEL_CHUNK], self.cmp_bias, self.orig.scaling)
                              for a in range(0, tq, SEL_CHUNK)], 2).transpose(1, 2)

        if self.backend is None:
            return torch_rows(q, k, v, kc, vc)
        if getattr(self.backend, "ARCH", None) == 120:     # reads its tables through their strides: no copy
            f = lambda x, b: x[b].transpose(0, 1).to(torch.bfloat16)  # noqa: E731   (rows, heads, D)
        else:
            f = lambda x, b: x[b].transpose(0, 1).to(torch.bfloat16).contiguous()  # noqa: E731
        near = cfg.sink + cfg.window + cfg.block - 1
        has_c = ci.shape[-1] > 0
        outs = []
        for b in range(q.shape[0]):
            sel = list_sel(ri[b], ci[b], near)
            if has_c:
                kc_b, vc_b, bias = f(kc, b), f(vc, b), self.cmp_bias.float().contiguous()
            else:
                kc_b = vc_b = q.new_zeros(1, k.shape[1], k.shape[-1], dtype=torch.bfloat16)
                bias = q.new_zeros(q.shape[1], dtype=torch.float32)
            outs.append(self.backend.forward(f(q, b).contiguous(), f(k, b), f(v, b), kc_b, vc_b, sel, bias,
                                             self.orig.scaling)[0])
        att = torch.stack(outs)
        if self.shadow:
            g = lambda x: x.to(torch.bfloat16).float()  # noqa: E731   the kernel's inputs, arithmetic in fp32
            ref = torch_rows(g(q), g(k), g(v), g(kc), g(vc))
            rel = (att.float() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-6)
            s = self.shadow_stats.setdefault(path, {"launches": 0, "queries": 0, "rel_sum": 0.0, "rel_max": 0.0})
            s["launches"] += 1
            s["queries"] += rel.numel()
            s["rel_sum"] += rel.sum().item()
            s["rel_max"] = max(s["rel_max"], rel.max().item())
        return att

    # ---- raw K / V of the state: on the device (as DecodeAttention) or in the host tier ----
    def _raw_put(self, st: LayerState, n0: int, k, v, sd) -> None:
        if self.raw_tier == "device":
            st.k, st.v = _put(st.k, n0, k.to(sd), 2), _put(st.v, n0, v.to(sd), 2)
            return
        assert k.shape[0] == 1, "host tier: one sequence per state"
        host = getattr(st, "host", None)
        if host is None:
            host = st.host = HostRaw(k.device, self.raw_window, self.raw_capacity)
        host.append(n0, k[0].transpose(0, 1).to(sd), v[0].transpose(0, 1).to(sd))

    @staticmethod
    def _renumber(host: HostRaw, idx: torch.Tensor):
        """idx (..., N) row ids, -1 = empty -> K, V tables [1, Hkv, U, D] of the rows named, idx renumbered to them."""
        valid = idx >= 0
        uniq = torch.unique(idx[valid].long())
        kt, vt = host.rows(uniq)
        local = torch.where(valid, torch.searchsorted(uniq, idx.clamp(min=0).long()), -1)
        return kt.transpose(0, 1)[None], vt.transpose(0, 1)[None], local, uniq.numel()

    def _attend_host(self, q, st: LayerState, kc, vc, ri, ci, path: str):
        outs, tq, us = [], q.shape[2], self.union_stats
        for a in range(0, tq, self.query_chunk):
            b = min(a + self.query_chunk, tq)
            kt, vt, local, u = self._renumber(st.host, ri[:, a:b])
            us["launches"] += 1
            us["queries"] += b - a
            us["rows"] += u
            us["max_rows"] = max(us["max_rows"], u)
            outs.append(self._attend(q[:, :, a:b], kt, vt, kc, vc, local.to(ri.dtype), ci[:, a:b], path))
            del kt, vt
        return outs[0] if len(outs) == 1 else torch.cat(outs, 1)

    def _step_host(self, hs, cos, sin, st: LayerState):
        """DecodeAttention._step with the raw rows read through the host tier."""
        o, cfg = self.orig, self.cfg
        B, m, t = hs.shape[0], cfg.block, st.n
        sd = torch.bfloat16 if self.kernel else hs.dtype
        with self._cast(hs):
            q, gate, k, v = self._qkv(hs, cos, sin)
        self._raw_put(st, t, k, v, sd)
        first = st.tail_k is None
        st.tail_k = k if first else torch.cat([st.tail_k, k], 2)
        st.tail_v = v if first else torch.cat([st.tail_v, v], 2)
        st.tail_h = hs if first else torch.cat([st.tail_h, hs], 1)
        with torch.autocast("cuda", enabled=False):
            qi, key = self._index_qk(hs, cos, sin)
        if st.pend_key is None or st.pend_key.shape[1] == 0:
            st.pend_key, st.pend_cs = key, (cos, sin)
        else:
            st.pend_key = torch.cat([st.pend_key, key], 1)
        st.n = t + 1
        if st.n % m == 0:
            with torch.autocast("cuda", enabled=False):
                st.kb = _put(st.kb, st.nb, self._block_keys(st.pend_key.unsqueeze(1), *st.pend_cs), 1)
            if self.hybrid:
                with self._cast(hs):
                    wk, wv = self.compressor.weights(st.tail_h)
                    kc = self.compressor.compress(st.tail_k, wk)[:, :, -1:]
                    vc = self.compressor.compress(st.tail_v, wv)[:, :, -1:]
                st.kc, st.vc = _put(st.kc, st.nb, kc.to(sd), 2), _put(st.vc, st.nb, vc.to(sd), 2)
            st.nb += 1
            st.tail_k, st.tail_v, st.tail_h = st.tail_k[:, :, -m:], st.tail_v[:, :, -m:], st.tail_h[:, -m:]
            st.pend_key, st.pend_cs = st.pend_key[:, :0], None
        with torch.autocast("cuda", enabled=False):
            kb = st.kb[:, :st.nb] if st.nb else qi.new_zeros(B, 0, qi.shape[-1])
            ri, ci = build_indices(self._scores(qi, kb), torch.tensor([t], device=hs.device), cfg)
            ri, ci = ri[:, 0].long(), ci[:, 0].long()                          # (1, Nr), (1, Nc)
            hkv, D = k.shape[1], k.shape[-1]
            kt, vt, loc, _ = self._renumber(st.host, ri)                       # tables (1, Hkv, U, D)

            def rows(x, idx):                                                  # slot order, as the parent gathers
                i = idx.clamp(min=0)[:, None, :, None].expand(B, hkv, idx.shape[-1], D)
                return _up(x.gather(2, i))

            def local(idx):
                return torch.where(idx >= 0, torch.arange(idx.shape[-1], device=idx.device), -1)[:, None]

            if ci.shape[-1] and st.kc is not None:
                kcs, vcs = rows(st.kc, ci), rows(st.vc, ci)
            else:
                kcs = vcs = qi.new_zeros(B, hkv, 1, D, dtype=_up(k).dtype)
            # an empty slot reads table row 0 here and state row 0 in the parent: both are multiplied by exactly 0
            att = gathered_attention(_up(q.to(sd)), rows(kt, loc), rows(vt, loc), kcs, vcs, local(ri), local(ci),
                                     self.cmp_bias, o.scaling)
            att = att.transpose(1, 2).to(sd)
        return self._out(att, gate, hs)

    def _step(self, hs, cos, sin, st: LayerState):
        if self.raw_tier == "host":
            return self._step_host(hs, cos, sin, st)
        return super()._step(hs, cos, sin, st)

    def _select(self, qi, kb, t0: int):
        """Lists of the queries qi at positions t0.. over the blocks kb.  SEL_CHUNK queries at a time, fewer when
        the scores of a chunk (queries x blocks x index heads, fp32) would exceed `select_bytes`."""
        cfg, tq = self.cfg, qi.shape[1]
        ri, ci = [], []
        per_query = max(1, kb.shape[1]) * (qi.shape[2] + 3) * 4
        step = max(16, min(SEL_CHUNK, self.select_bytes // per_query))
        for a in range(0, tq, step):
            b = min(a + step, tq)
            r_, c_ = build_indices(self._scores(qi[:, a:b], kb), torch.arange(t0 + a, t0 + b, device=qi.device), cfg)
            ri.append(r_), ci.append(c_)
        return torch.cat(ri, 1), torch.cat(ci, 1)

    # ---- whole sequence (T % block == 0) on an empty state; as DecodeAttention._whole, launch through _attend ----
    def _whole(self, hs, cos, sin, st: LayerState | None):
        o, cfg = self.orig, self.cfg
        B, T, _ = hs.shape
        m, hd, nb = cfg.block, o.head_dim, T // cfg.block
        sd = torch.bfloat16 if self.kernel else hs.dtype
        with self._cast(hs):
            q, gate, k, v = self._qkv(hs, cos, sin)
            if self.hybrid:
                wk, wv = self.compressor.weights(hs)
                kc, vc = self.compressor.compress(k, wk), self.compressor.compress(v, wv)
            else:
                kc = vc = k.new_zeros(B, k.shape[1], 1, hd)
        with torch.autocast("cuda", enabled=False):
            qi, key = self._index_qk(hs, cos, sin)
            kb = self._block_keys(key.reshape(B, nb, m, -1), cos[:, ::m], sin[:, ::m])
            ri, ci = self._select(qi, kb, 0)
        att = self._attend(q, k, v, kc, vc, ri, ci, "whole")
        if st is not None:
            st.k = st.v = None
            if getattr(st, "host", None) is not None:
                st.host = None
            self._raw_put(st, 0, k, v, sd)
            if self.hybrid:
                st.kc, st.vc = _put(None, 0, kc.to(sd), 2), _put(None, 0, vc.to(sd), 2)
            st.kb = _put(None, 0, kb, 1)
            st.n, st.nb = T, nb
            st.tail_k, st.tail_v, st.tail_h = k[:, :, T - m:].clone(), v[:, :, T - m:].clone(), hs[:, T - m:].clone()
            st.pend_key, st.pend_cs = key[:, :0].clone(), None
        return self._out(att, gate, hs)

    # ---- T = j * block tokens on a block-aligned, non-empty state ----
    def _append(self, hs, cos, sin, st: LayerState):
        o, cfg = self.orig, self.cfg
        B, T, _ = hs.shape
        m, hd = cfg.block, o.head_dim
        n0, nb0, nbn = st.n, st.nb, T // m
        assert n0 > 0 and n0 % m == 0 and T % m == 0 and st.tail_k.shape[2] == m
        sd = torch.bfloat16 if self.kernel else hs.dtype
        with self._cast(hs):
            q, gate, k, v = self._qkv(hs, cos, sin)
            if self.hybrid:   # entries of the new blocks; entry i reads [block i - 1 | block i], block -1 = cached tail
                wk, wv = self.compressor.weights(torch.cat([st.tail_h, hs], 1))
                kc = self.compressor.compress(torch.cat([st.tail_k, k], 2), wk)[:, :, 1:]
                vc = self.compressor.compress(torch.cat([st.tail_v, v], 2), wv)[:, :, 1:]
        self._raw_put(st, n0, k, v, sd)
        if self.hybrid:
            st.kc, st.vc = _put(st.kc, nb0, kc.to(sd), 2), _put(st.vc, nb0, vc.to(sd), 2)
        with torch.autocast("cuda", enabled=False):
            qi, key = self._index_qk(hs, cos, sin)
            st.kb = _put(st.kb, nb0, self._block_keys(key.reshape(B, nbn, m, -1), cos[:, ::m], sin[:, ::m]), 1)
        n, nb = n0 + T, nb0 + nbn
        st.n, st.nb = n, nb
        st.tail_k, st.tail_v, st.tail_h = k[:, :, T - m:].clone(), v[:, :, T - m:].clone(), hs[:, T - m:].clone()
        st.pend_key, st.pend_cs = key[:, :0].clone(), None

        if self.hybrid:
            kca, vca = st.kc[:, :, :nb], st.vc[:, :, :nb]
        else:
            kca = vca = k.new_zeros(B, k.shape[1], 1, hd, dtype=sd)
        with torch.autocast("cuda", enabled=False):
            ri, ci = self._select(qi, st.kb[:, :nb], n0)
        if self.raw_tier == "host":
            att = self._attend_host(q.to(sd), st, kca, vca, ri, ci, "append")
        else:
            att = self._attend(q.to(sd), st.k[:, :, :n], st.v[:, :, :n], kca, vca, ri, ci, "append")
        return self._out(att, gate, hs)

    @torch.no_grad()
    def forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kwargs):
        if past_key_values is None:
            return super().forward(hidden_states, position_embeddings, attention_mask, None, **kwargs)
        B, T, _ = hidden_states.shape
        m = self.cfg.block
        cos, sin = (x[:, -T:, :] for x in position_embeddings)
        slot = past_key_values.layers[self.orig.layer_idx]
        st = getattr(slot, STATE_ATTR, None)
        if st is None:
            st = LayerState()
            setattr(slot, STATE_ATTR, st)
        outs, a = [], 0

        def steps(upto):
            nonlocal a
            while a < upto:
                outs.append(self._step(hidden_states[:, a:a + 1], cos[:, a:a + 1], sin[:, a:a + 1], st))
                a += 1
                self.calls["step"] += 1

        if st.n == 0:
            if T >= m:
                a = T - T % m
                outs.append(self._whole(hidden_states[:, :a], cos[:, :a], sin[:, :a], st))
                self.calls["whole"] += a
        else:
            steps(min(T, (-st.n) % m))                      # up to the next block boundary
            nblk = (T - a) // m
            if nblk >= self.append_min_blocks and st.n % m == 0:
                b = a + nblk * m
                outs.append(self._append(hidden_states[:, a:b], cos[:, a:b], sin[:, a:b], st))
                self.calls["append"] += b - a
                a = b
        steps(T)
        return (outs[0] if len(outs) == 1 else torch.cat(outs, 1)), None
