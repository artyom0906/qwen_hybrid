"""Token-by-token decoding for the hybrid layer (inference only; kernel_layer.KernelAttention stays the training path).

`DecodeAttention` is a drop-in for KernelAttention in a Qwen4Exp decoder layer:

  past_key_values is None      whole sequence, stateless (same arithmetic as KernelAttention.forward, T % block == 0)
  past_key_values given        the layer keeps a `LayerState` on the HF cache object, at
                               `past_key_values.layers[layer_idx].hybrid_state` (the stock K/V/indexer slots of that
                               cache layer stay empty), so a new cache object is a new sequence.
      empty state  (prefill)   the first T - T % block tokens run through the whole-sequence path (B200 kernel) and
                               fill the state; the remaining T % block tokens are single steps
      otherwise    (step)      per token: project q/k/v, append; when the token completes a block: its index key and
                               its compressed entry; score the query against all complete blocks; build_indices for
                               that one position; sparse.gathered_attention (fp32) on the gathered rows; o_proj.

State per layer, for B sequences of equal length n (no padding):
  k, v      (B, Hkv, n, D)   bf16   RoPE'd keys / values, as the kernel reads them
  kc, vc    (B, Hkv, n//m, D) bf16  compressed entries (hybrid config only)
  kb        (B, n//m, d)     fp32   index key of every complete block (pooled, normed, RoPE'd at the block start)
  tail_*    the last complete block + the pending tokens (< 2m tokens): K, V in the layer's own precision and the
            layer input, i.e. what the compressor needs for the next entry
  pend_key  raw index keys of the pending tokens, pend_cs = cos / sin of the first of them

`Decoder` runs the whole text model with the stock cache for everything else (GDN states, conv tails, n-gram, PLE).
It passes the positions explicitly: the stock `Cache.get_seq_length()` reads the K/V slot of the first indexed layer,
which this layer never fills, so the model's default positions would restart at 0 on every call.
"""
from __future__ import annotations

import math
import time

import torch

from .core import HybridConfig, candidates
from .qwen import HybridQwenAttention, _rope
from .sparse import build_indices, gathered_attention

SEL_CHUNK = 1024
STATE_ATTR = "hybrid_state"
PARTS = ("proj", "block", "score", "lists", "attn", "oproj")


def _put(buf, used: int, x: torch.Tensor, dim: int):
    """Append x along `dim` to a buffer whose first `used` entries are filled; reallocates with 25 % slack."""
    need = used + x.shape[dim]
    if buf is None or buf.shape[dim] < need:
        shape = list(x.shape)
        shape[dim] = need + max(need // 4, 1024)
        new = x.new_empty(shape)
        if buf is not None and used:
            new.narrow(dim, 0, used).copy_(buf.narrow(dim, 0, used))
        buf = new
    buf.narrow(dim, used, x.shape[dim]).copy_(x)
    return buf


def _up(x):
    return x if x.dtype == torch.float64 else x.float()


class LayerState:
    def __init__(self):
        self.n = self.nb = 0
        self.k = self.v = self.kc = self.vc = self.kb = None
        self.tail_k = self.tail_v = self.tail_h = None
        self.pend_key = self.pend_cs = None

    def nbytes(self) -> int:
        """Bytes in use (not the allocated capacity)."""
        tot = 0
        for x, n in ((self.k, self.n), (self.v, self.n), (self.kc, self.nb), (self.vc, self.nb), (self.kb, self.nb)):
            if x is not None:
                dim = 1 if x is self.kb else 2
                tot += x.numel() // x.shape[dim] * n * x.element_size()
        return tot


class DecodeAttention(HybridQwenAttention):
    def __init__(self, orig, cfg: HybridConfig, kernel: bool = True):
        super().__init__(orig, cfg)
        self.kernel = kernel            # False: whole-sequence path in torch (tests without a B200)
        self.hybrid = cfg.k_raw < cfg.top_blocks
        self.timing: dict | None = None  # set to {} to collect seconds per part of the step (synchronises CUDA)
        self.ties: int | None = None     # set to 0 to count the steps whose top-k is ambiguous (ties at score 0)
        self._t0 = 0.0

    # ---- pieces shared by the whole-sequence path and the step ----
    def _cast(self, hs):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.orig.q_proj.weight.dtype != hs.dtype)

    def _qkv(self, hs, cos, sin):
        o, hd = self.orig, self.orig.head_dim
        B, T, _ = hs.shape
        q, gate = torch.chunk(o.q_proj(hs).view(B, T, -1, hd * 2), 2, dim=-1)
        q = _rope(o.q_norm(q).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
        k = _rope(o.k_norm(o.k_proj(hs).view(B, T, -1, hd)).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
        v = o.v_proj(hs).view(B, T, -1, hd).transpose(1, 2)
        return q, gate, k, v

    def _index_qk(self, hs, cos, sin):
        """Index queries (B, T, heads, d) float, RoPE'd, and the raw per-token index keys (B, T, d)."""
        ix = self._ix
        B, T, _ = hs.shape
        d = ix.index_head_dim
        q, key = torch.split(ix.index_qk_proj(hs), [ix.index_n_heads * d, d], dim=-1)
        q = _rope(ix.q_layernorm(q.reshape(B, T, ix.index_n_heads, d)), cos.unsqueeze(2), sin.unsqueeze(2))
        return _up(q), key

    def _block_keys(self, key, cos0, sin0):
        """key (B, NB, m, d) raw index keys per block, cos0 / sin0 (B, NB, R) of each block's first token."""
        pooled = _up(key).mean(dim=2).to(key.dtype)
        return _up(_rope(self._ix.k_layernorm(pooled), cos0, sin0))

    def _scores(self, qi, kb):
        return torch.relu(torch.einsum("bthd,bnd->btnh", qi, kb)).sum(-1) / math.sqrt(qi.shape[-1])

    def _out(self, att, gate, hs):
        B, T, _ = hs.shape
        with self._cast(hs):
            out = self.orig.o_proj(att.reshape(B, T, -1) * torch.sigmoid(gate.reshape(B, T, -1)).to(att.dtype))
        return out.to(hs.dtype)

    def _tick(self, name):
        if self.timing is None:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.perf_counter()
        if name is not None:
            self.timing[name] = self.timing.get(name, 0.0) + now - self._t0
        self._t0 = now

    # ---- whole sequence (T % block == 0); fills `st` when given ----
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
            ri, ci = [], []
            for a in range(0, T, SEL_CHUNK):
                b = min(a + SEL_CHUNK, T)
                r_, c_ = build_indices(self._scores(qi[:, a:b], kb), torch.arange(a, b, device=hs.device), cfg)
                ri.append(r_), ci.append(c_)
            ri, ci = torch.cat(ri, 1), torch.cat(ci, 1)
        if self.kernel:
            from .kernel_layer import _Kernel, hybrid
            sels = [hybrid.prepare(ri[b].contiguous(), ci[b].contiguous(), T, nb) for b in range(B)]
            f = lambda x, b: x[b].transpose(0, 1).to(sd).contiguous()  # noqa: E731
            att = torch.stack([_Kernel.apply(f(q, b), f(k, b), f(v, b), f(kc, b), f(vc, b), self.cmp_bias, sels[b],
                                             o.scaling) for b in range(B)])
        else:
            att = torch.cat([gathered_attention(q[:, :, a:a + SEL_CHUNK], k, v, kc, vc, ri[:, a:a + SEL_CHUNK],
                                                ci[:, a:a + SEL_CHUNK], self.cmp_bias, o.scaling)
                             for a in range(0, T, SEL_CHUNK)], 2).transpose(1, 2)
        if st is not None:
            st.k, st.v = _put(None, 0, k.to(sd), 2), _put(None, 0, v.to(sd), 2)
            if self.hybrid:
                st.kc, st.vc = _put(None, 0, kc.to(sd), 2), _put(None, 0, vc.to(sd), 2)
            st.kb = _put(None, 0, kb, 1)
            st.n, st.nb = T, nb
            st.tail_k, st.tail_v, st.tail_h = k[:, :, T - m:].clone(), v[:, :, T - m:].clone(), hs[:, T - m:].clone()
            st.pend_key, st.pend_cs = key[:, :0].clone(), None
        return self._out(att, gate, hs)

    # ---- one token ----
    def _step(self, hs, cos, sin, st: LayerState):
        o, cfg = self.orig, self.cfg
        B, m, t = hs.shape[0], cfg.block, st.n
        sd = torch.bfloat16 if self.kernel else hs.dtype
        self._tick(None)
        with self._cast(hs):
            q, gate, k, v = self._qkv(hs, cos, sin)
        st.k, st.v = _put(st.k, t, k.to(sd), 2), _put(st.v, t, v.to(sd), 2)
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
        self._tick("proj")
        if st.n % m == 0:                      # the token completes block st.nb
            with torch.autocast("cuda", enabled=False):
                st.kb = _put(st.kb, st.nb, self._block_keys(st.pend_key.unsqueeze(1), *st.pend_cs), 1)
            if self.hybrid:                    # entry of [previous block | this block]: the last one of the tail
                with self._cast(hs):
                    wk, wv = self.compressor.weights(st.tail_h)
                    kc = self.compressor.compress(st.tail_k, wk)[:, :, -1:]
                    vc = self.compressor.compress(st.tail_v, wv)[:, :, -1:]
                st.kc, st.vc = _put(st.kc, st.nb, kc.to(sd), 2), _put(st.vc, st.nb, vc.to(sd), 2)
            st.nb += 1
            st.tail_k, st.tail_v, st.tail_h = st.tail_k[:, :, -m:], st.tail_v[:, :, -m:], st.tail_h[:, -m:]
            st.pend_key, st.pend_cs = st.pend_key[:, :0], None
            self._tick("block")
        with torch.autocast("cuda", enabled=False):
            kb = st.kb[:, :st.nb] if st.nb else qi.new_zeros(B, 0, qi.shape[-1])
            scores = self._scores(qi, kb)
            if self.ties is not None:          # top-k ambiguous: fewer than K_B candidates with a score > 0
                cand = candidates(torch.tensor([t], device=hs.device), st.nb, cfg)[0]
                npos, ncand = ((scores > 0) & cand).sum(-1), cand.sum(-1)
                self.ties += int((npos < ncand.clamp(max=cfg.top_blocks)).sum())
            self._tick("score")
            ri, ci = build_indices(scores, torch.tensor([t], device=hs.device), cfg)
            self._tick("lists")
            ri, ci = ri[:, 0].long(), ci[:, 0].long()                          # (B, Nr), (B, Nc)
            hkv, D = k.shape[1], k.shape[-1]

            def rows(x, idx):
                i = idx.clamp(min=0)[:, None, :, None].expand(B, hkv, idx.shape[-1], D)
                return _up(x.gather(2, i))

            def local(idx):                                                    # row j of the gathered table, or -1
                return torch.where(idx >= 0, torch.arange(idx.shape[-1], device=idx.device), -1)[:, None]

            if ci.shape[-1] and st.kc is not None:
                kcs, vcs = rows(st.kc, ci), rows(st.vc, ci)
            else:
                kcs = vcs = qi.new_zeros(B, hkv, 1, D, dtype=_up(k).dtype)
            att = gathered_attention(_up(q.to(sd)), rows(st.k, ri), rows(st.v, ri), kcs, vcs, local(ri), local(ci),
                                     self.cmp_bias, o.scaling)
            att = att.transpose(1, 2).to(sd)                                   # (B, 1, H, D)
        self._tick("attn")
        out = self._out(att, gate, hs)
        self._tick("oproj")
        return out

    @torch.no_grad()
    def forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kwargs):
        B, T, _ = hidden_states.shape
        m = self.cfg.block
        cos, sin = (x[:, -T:, :] for x in position_embeddings)
        if past_key_values is None:
            assert T % m == 0, "without a cache the sequence length must be a multiple of the block size"
            return self._whole(hidden_states, cos, sin, None), None
        slot = past_key_values.layers[self.orig.layer_idx]
        st = getattr(slot, STATE_ATTR, None)
        if st is None:
            st = LayerState()
            setattr(slot, STATE_ATTR, st)
        outs, a = [], 0
        if st.n == 0 and T >= m:
            a = T - T % m
            outs.append(self._whole(hidden_states[:, :a], cos[:, :a], sin[:, :a], st))
        for i in range(a, T):
            outs.append(self._step(hidden_states[:, i:i + 1], cos[:, i:i + 1], sin[:, i:i + 1], st))
        return (outs[0] if len(outs) == 1 else torch.cat(outs, 1)), None


class Decoder:
    """Prefill + single-token steps on the text model of a Qwen4ExpForConditionalGeneration whose QSA layers are
    DecodeAttention modules.  Text only, equal-length unpadded sequences, positions 0..n-1."""

    def __init__(self, model):
        self.lm = model.model.language_model
        self.head = model.lm_head
        self.ix_layer = self.lm.config.layer_types.index("indexed_attention")
        self.cache, self.n = None, 0

    def reset(self):
        self.cache, self.n = None, 0

    @torch.no_grad()
    def feed(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (B, T) appended to the context -> final hidden states (B, T, hidden) of these tokens."""
        from transformers import DynamicCache
        if self.cache is None:
            self.cache = DynamicCache(config=self.lm.config)
        B, T = ids.shape
        pos = torch.arange(self.n, self.n + T, device=ids.device)[None].expand(B, -1)
        # masks as a ready dict: no T x T causal mask is built (the layers here need none without padding)
        out = self.lm(input_ids=ids, position_ids=pos, past_key_values=self.cache, use_cache=True,
                      attention_mask={"indexed_attention": None, "linear_attention": None})
        # the text model appends every call's positions here and re-derives cos / sin of the whole history per
        # call; this layer keeps what it needs itself, so only the current positions are passed
        self.cache.layers[self.ix_layer].indexer_position_ids = None
        self.n += T
        return out.last_hidden_state

    def prefill(self, ids):
        self.reset()
        return self.feed(ids)

    def logits(self, h):
        return (h @ self.head.weight.T).float()

    @torch.no_grad()
    def generate(self, ids: torch.Tensor, max_new: int, eos: int | None = None) -> torch.Tensor:
        """Greedy continuation of ids (B, T) -> (B, <= max_new) new tokens."""
        h = self.prefill(ids)
        new = []
        for i in range(max_new):
            nxt = self.logits(h[:, -1]).argmax(-1, keepdim=True)
            new.append(nxt)
            if i + 1 == max_new or (eos is not None and bool((nxt == eos).all())):
                break
            h = self.feed(nxt)
        return torch.cat(new, 1)

    def cache_bytes(self) -> int:
        return sum(getattr(l, STATE_ATTR).nbytes() for l in self.cache.layers if hasattr(l, STATE_ATTR))
