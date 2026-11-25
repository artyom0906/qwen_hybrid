"""Runtime, Session, SessionPool: the per-sequence state and the context cache built on hybrid_attn.decode.Decoder.

  Runtime       the model (built by backend.build), the config, the pool.  One per process.
  Session       one sequence: its token ids and the Decoder holding the state of all 48 layers (QSA: raw K/V,
                compressed K/V, block index keys; GDN: recurrent state + conv tail; PLE: conv tail + n-gram ids).
                Batch size 1.  `feed` appends tokens (in pieces of cfg.prefill_chunk), `mark` records a light rewind
                point (constant size), `rewind` goes back to one, `save` / `load` move the whole state to / from disk.
  SessionPool   the context cache.  `acquire(key, prompt)` returns a session and the number of leading prompt
                tokens whose state it already holds; the caller feeds the rest.  Sources, best first:
                  1. an idle session on the device whose tokens (up to its end or to one of its marks) are a prefix
                     of the prompt -- the next turn of the same conversation costs only its new tokens;
                  2. a snapshot on disk whose tokens are a prefix of the prompt;
                  3. an empty session.
                `release(key)` makes the session idle; it stays on the device until evicted (least recently used).

Why a rewind needs a mark: the GDN layers carry a recurrent state that cannot be run backwards, so a session can
only return to a position where that state was copied.  The growing QSA buffers are append-only and need no copy.

Not thread-safe; one caller at a time (the vLLM worker loop, or the standalone server under its lock).
"""
from __future__ import annotations

import logging
import time

import numpy as np
import torch

from . import state as S
from . import store
from .config import PluginConfig
from .paths import add_project_to_path

log = logging.getLogger("hybrid_fa_vllm")


class Runtime:
    def __init__(self, cfg: PluginConfig, model, tokenizer=None, info: dict | None = None, kernel: str = "torch",
                 fingerprint: str = ""):
        add_project_to_path()
        self.cfg, self.model, self.tokenizer, self.info, self.kernel = cfg, model, tokenizer, info or {}, kernel
        self.fingerprint = fingerprint
        self.lm, self.head = model.model.language_model, model.lm_head
        w = self.lm.embed_tokens.weight
        self.device, self.dtype = w.device, w.dtype
        self.hidden_size, self.vocab_size = self.head.weight.shape[1], self.head.weight.shape[0]
        self.pool = SessionPool(self)

    @classmethod
    def from_config(cls, cfg: PluginConfig) -> "Runtime":
        from .backend import build

        model, tok, info, kernel, fp = build(cfg)
        return cls(cfg, model, tok, info, kernel, fp)

    @torch.no_grad()
    def logits(self, h: torch.Tensor) -> torch.Tensor:
        w = self.head.weight
        return (h.to(w.device, w.dtype) @ w.T).float()

    def describe(self) -> dict:
        return {"backend": self.cfg.backend, "kernel": self.kernel, "device": str(self.device),
                "fingerprint": self.fingerprint, "attention": self.cfg.attention_key(), "info": self.info}


class Session:
    def __init__(self, rt: Runtime, sid: int):
        from hybrid_attn.decode import Decoder

        self.rt, self.id = rt, sid
        self.dec = Decoder(rt.model)
        self._tok = np.zeros(1024, dtype=np.int32)
        self.n = 0
        self.last_h: torch.Tensor | None = None       # final hidden state of the last token, (hidden,)
        self.marks: dict[int, tuple] = {}             # position -> (snapshot without the growing buffers, last_h)
        self.last_used = time.monotonic()
        self.source = "new"

    @property
    def tokens(self) -> np.ndarray:
        return self._tok[:self.n]

    def _push(self, ids: np.ndarray) -> None:
        need = self.n + ids.size
        if need > self._tok.size:
            self._tok = np.concatenate([self._tok[:self.n], np.zeros(max(need, 2 * self._tok.size) - self.n, np.int32)])
        self._tok[self.n:need] = ids
        self.n = need

    @torch.no_grad()
    def feed(self, ids, out: torch.Tensor | None = None, keep: bool = True) -> torch.Tensor | None:
        """Append tokens.  Returns their final hidden states (T, hidden); with `out` (a (T, hidden) buffer) they
        are written there instead and nothing is returned; with keep=False nothing is kept but `last_h` (a long
        prompt: T x hidden would not fit next to the model)."""
        ids = np.asarray(ids, dtype=np.int32).reshape(-1)
        if ids.size == 0:
            return None if (out is not None or not keep) else torch.empty(0, self.rt.hidden_size, device=self.rt.device)
        hs, chunk = [], self.rt.cfg.prefill_chunk
        for a in range(0, ids.size, chunk):
            x = torch.from_numpy(ids[a:a + chunk].astype(np.int64))[None].to(self.rt.device)
            h = self.dec.feed(x)[0]
            self._push(ids[a:a + chunk])
            self.last_h = h[-1].clone()
            if out is not None:
                out[a:a + h.shape[0]] = h.to(out.device, out.dtype)
            elif keep:
                hs.append(h)
            del h
        self.last_used = time.monotonic()
        return None if (out is not None or not keep) else (hs[0] if len(hs) == 1 else torch.cat(hs))

    # ---- rewind points ----
    def mark(self) -> int:
        """Record a rewind point at the current end.  Constant size (GDN / conv states and the QSA tails): about
        0.12 GB on Qwen3.8-Flash-Next, whatever the context length."""
        if self.n and self.n not in self.marks:
            self.marks[self.n] = (S.capture(self.dec.cache, bulk=False), self.last_h.clone())
            for p in sorted(self.marks)[:-max(1, self.rt.cfg.max_marks)]:
                del self.marks[p]
        return self.n

    def resumable(self, prompt: np.ndarray) -> int:
        """The longest prefix of `prompt` this session can continue from: its end or one of its marks."""
        m = min(self.n, prompt.size)
        if m == 0:
            return 0
        diff = np.flatnonzero(self._tok[:m] != prompt[:m])
        lcp = int(diff[0]) if diff.size else m
        return max((p for p in (self.n, *self.marks) if p <= lcp), default=0)

    def rewind(self, pos: int) -> None:
        if pos == self.n:
            return
        if pos == 0:
            self.reset()
            return
        snap, last_h = self.marks[pos]
        S.restore(self.dec.cache, snap, copy=True)
        self.dec.n = self.n = pos
        self.last_h = last_h.clone()
        self.marks = {p: v for p, v in self.marks.items() if p <= pos}

    def reset(self) -> None:
        self.dec.reset()
        self.n, self.last_h, self.marks = 0, None, {}

    # ---- disk ----
    def save(self, path: str, extra: dict | None = None) -> dict:
        assert self.n > 0, "empty session"
        snap = S.capture(self.dec.cache, bulk=True, clone=False)
        snap.append({"last_h": self.last_h})
        meta = {"fingerprint": self.rt.fingerprint, "attention": self.rt.cfg.attention_key(), **(extra or {})}
        return store.save_snapshot(path, self.tokens, snap, meta)

    def load(self, path: str) -> dict:
        from transformers import DynamicCache

        tokens, snap, meta = store.load_snapshot(path)
        if meta.get("fingerprint") != self.rt.fingerprint:
            raise ValueError(f"{path}: snapshot of another model / attention config")
        self.reset()
        self.dec.cache = DynamicCache(config=self.rt.lm.config)
        self.last_h = snap.pop()["last_h"]
        S.restore(self.dec.cache, snap, copy=False)
        cfg = self.rt.cfg                                  # a snapshot of the other tier is converted on load
        S.retier(self.dec.cache, cfg.raw_tier, cfg.raw_window, cfg.raw_capacity)
        self._tok, self.n = tokens.astype(np.int32).copy(), int(tokens.size)
        self.dec.n = self.n
        self.source = "disk"
        return meta

    def nbytes(self) -> int:
        """State bytes in use on the devices (QSA buffers; with the host tier also its device windows)."""
        if self.dec.cache is None:
            return 0
        return self.dec.cache_bytes() + sum(h.nbytes()[1] for h in self._hosts())

    def host_bytes(self) -> int:
        """Raw K / V bytes held in host memory (host tier)."""
        return sum(h.nbytes()[0] for h in self._hosts())

    def _hosts(self):
        if self.dec.cache is None:
            return []
        sts = [getattr(l, "hybrid_state", None) for l in self.dec.cache.layers]
        return [st.host for st in sts if st is not None and getattr(st, "host", None) is not None]


class SessionPool:
    def __init__(self, rt: Runtime):
        self.rt, self.cfg = rt, rt.cfg
        self.sessions: dict[int, Session] = {}
        self.busy: dict[object, Session] = {}
        self._next = 0
        self.disk = store.DiskIndex(self.cfg.cache_dir, rt.fingerprint) if self.cfg.cache_dir else None
        self.stats = {"requests": 0, "prompt_tokens": 0, "reused_live": 0, "reused_disk": 0, "evicted": 0,
                      "saved": 0}

    def _idle(self) -> list[Session]:
        busy = {id(s) for s in self.busy.values()}
        return [s for s in self.sessions.values() if id(s) not in busy]

    def _new(self) -> Session:
        if len(self.sessions) >= self.cfg.max_sessions:
            idle = self._idle()
            if not idle:
                raise RuntimeError(f"all {self.cfg.max_sessions} sessions are in use (raise max_sessions, or lower "
                                   "the number of concurrent sequences)")
            victim = min(idle, key=lambda s: s.last_used)
            del self.sessions[victim.id]
            victim.reset()
            self.stats["evicted"] += 1
        s = Session(self.rt, self._next)
        self._next += 1
        self.sessions[s.id] = s
        return s

    def acquire(self, key, prompt, reuse_context: bool = True) -> tuple[Session, int]:
        """-> (session, reused): the session holds the state of prompt[:reused]; feed prompt[reused:].  If
        reused == len(prompt) nothing is left to feed and `session.last_h` is the hidden state to sample from.
        reuse_context=False: an empty session, for callers that need the hidden states of the whole prompt."""
        if key in self.busy:
            raise KeyError(f"request {key!r} already holds a session")
        prompt = np.asarray(prompt, dtype=np.int32).reshape(-1)
        best, reuse = None, 0
        for s in self._idle() if reuse_context else ():
            r = s.resumable(prompt)
            if r > reuse:
                best, reuse = s, r
        name, n_disk = (self.disk.longest_prefix(prompt, more_than=reuse) if self.disk and reuse_context
                        else (None, 0))
        if name is not None:
            try:
                s = best if (best is not None and len(self.sessions) >= self.cfg.max_sessions) else self._new()
                s.load(self.disk.path(name))
                best, reuse = s, n_disk
                self.stats["reused_disk"] += n_disk
            except (OSError, ValueError, AssertionError) as e:
                log.warning("snapshot %s not usable (%s); dropped from the index", name, e)
                self.disk.entries.pop(name, None)
                s.reset()
                best, reuse = s, 0
        elif best is not None:
            best.rewind(reuse)
            best.source = "live"
            self.stats["reused_live"] += reuse
        if best is None:
            empty = [s for s in self._idle() if s.n == 0]
            best = empty[0] if empty else self._new()
        best.last_used = time.monotonic()
        self.busy[key] = best
        self.stats["requests"] += 1
        self.stats["prompt_tokens"] += int(prompt.size)
        return best, reuse

    def prompt_done(self, session: Session, fed: int) -> None:
        """Call when the prompt is in: rewind point at the prompt end, snapshot to disk if the policy says so."""
        if self.cfg.mark_prompt_end:
            session.mark()
        if self.disk and self.cfg.persist == "prompt" and fed >= self.cfg.persist_min_tokens:
            self.save(session)

    def release(self, key) -> None:
        s = self.busy.pop(key, None)
        if s is not None:
            s.last_used = time.monotonic()

    def save(self, session: Session, name: str | None = None) -> dict:
        if self.disk is None:
            raise RuntimeError("no cache_dir configured")
        name = name or f"ctx-{session.n}-{store.token_hash(session.tokens)[:16]}"
        meta = session.save(self.disk.path(name))
        self.disk.add(name, session.tokens.copy(), meta)
        self.stats["saved"] += 1
        return {"name": name, **meta}

    def describe(self) -> dict:
        return {"stats": dict(self.stats), "disk": self.disk.list() if self.disk else None,
                "sessions": [{"id": s.id, "tokens": s.n, "marks": sorted(s.marks), "state_bytes": s.nbytes(),
                              "host_bytes": s.host_bytes(),
                              "busy": any(s is b for b in self.busy.values()), "source": s.source}
                             for s in self.sessions.values()]}
