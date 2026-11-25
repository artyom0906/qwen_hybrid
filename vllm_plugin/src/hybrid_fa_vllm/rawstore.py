"""Host tier of the raw K / V of one QSA layer of one sequence.

At 32 KB of state per token the raw keys and values are 3/4 of it (2 KV heads x 256 x bf16, K and V: 2 KB per token
and layer; 24 GiB per 2^20 tokens over the 12 QSA layers), and a query reads only a few hundred of those rows:
sink + window + the tokens of k_raw selected blocks.  `HostRaw` keeps all rows in host memory and hands out the
rows a launch asks for:

  host      one table per tensor, [capacity, Hkv, D], allocated once for `capacity` rows.  The allocation is
            virtual: the kernel commits pages as rows are written, so a short context costs what it holds and the
            table never has to be reallocated or copied as the context grows (beyond `capacity` it is doubled).
            Rows are written once and never rewritten.  The table is not page-locked: a gather copies the rows it
            needs into a fresh buffer anyway, which is what then goes to the device.
            (A first version kept 64 MiB segments; a decode step then paid ~0.5 ms per segment and layer for the
            per-segment gathers -- 100 ms per token at 1M tokens.  One table makes a gather two index_selects.)
  device    the last `window` rows (and always the rows of the piece appended last), so the near part of every
            list -- the query's own block, the 128-token window -- and the tokens being appended never touch the
            host; only the far rows (selected blocks older than the window) and the 4 sink rows are fetched

`rows(ids)` takes sorted unique row ids (on the device) and returns K and V of those rows on the device,
[len(ids), Hkv, D]: the caller remaps its lists to this small table (attention.AppendAttention).

Batch size 1.  The values are the bf16 (or, in tests, the layer's own dtype) rows the all-on-device state would
hold, so the two tiers give the same attention inputs bit for bit.
"""
from __future__ import annotations

import torch

CAPACITY = 1 << 21          # rows reserved (virtually) per table: 2 GiB of address space for bf16 [*, 2, 256]


class HostRaw:
    def __init__(self, device, window: int = 4096, capacity: int | None = None):
        self.device, self.window = torch.device(device), max(0, int(window))
        self.capacity = int(capacity or CAPACITY)
        self.k = self.v = None              # [capacity, Hkv, D] on the CPU
        self.n = 0
        self.dev_k = self.dev_v = None      # rows [dev_start, n) at the front of these buffers
        self.dev_start = 0
        self.stats = {"host_rows": 0, "dev_rows": 0, "calls": 0}

    # ---- host ----
    def _reserve(self, need: int, like_k: torch.Tensor, like_v: torch.Tensor) -> None:
        if self.k is not None and need <= self.k.shape[0]:
            return
        cap = max(self.capacity, need) if self.k is None else max(2 * self.k.shape[0], need)
        nk = torch.empty((cap, *like_k.shape[1:]), dtype=like_k.dtype)      # untouched pages are not committed
        nv = torch.empty((cap, *like_v.shape[1:]), dtype=like_v.dtype)
        if self.k is not None and self.n:
            nk[:self.n].copy_(self.k[:self.n])
            nv[:self.n].copy_(self.v[:self.n])
        self.k, self.v = nk, nv

    def _host_write(self, n0: int, k: torch.Tensor, v: torch.Tensor) -> None:
        self._reserve(n0 + k.shape[0], k, v)
        self.k[n0:n0 + k.shape[0]].copy_(k.detach())
        self.v[n0:n0 + v.shape[0]].copy_(v.detach())

    def _host_rows(self, ids: torch.Tensor):
        """ids: int64 on the CPU -> (k, v) on the CPU."""
        return self.k.index_select(0, ids), self.v.index_select(0, ids)

    # ---- device window ----
    def _dev_write(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """Rows [n, n + T) arrive (self.n not advanced yet)."""
        T = k.shape[0]
        keep = max(self.window, T) if self.window else 0
        if keep == 0:
            self.dev_k = self.dev_v = None
            self.dev_start = self.n + T
            return
        used = self.n - self.dev_start
        if self.dev_k is None or used + T > self.dev_k.shape[0]:
            old = min(used, keep - min(keep, T)) if self.dev_k is not None else 0       # rows carried over
            cap = keep + max(keep // 2, 16)
            nk, nv = k.new_empty((cap, *k.shape[1:])), v.new_empty((cap, *v.shape[1:]))
            if old:
                nk[:old].copy_(self.dev_k[used - old:used])
                nv[:old].copy_(self.dev_v[used - old:used])
            self.dev_k, self.dev_v = nk, nv
            self.dev_start, used = self.n - old, old
        self.dev_k[used:used + T].copy_(k)
        self.dev_v[used:used + T].copy_(v)

    def _dev_rebuild(self) -> None:
        self.dev_k = self.dev_v = None
        self.dev_start = self.n
        if self.window and self.n:
            a = max(0, self.n - self.window)
            k, v = self.k[a:self.n], self.v[a:self.n]
            n, self.n = self.n, a
            self.dev_start = a
            self._dev_write(k.to(self.device), v.to(self.device))
            self.n = n

    # ---- the interface ----
    def append(self, n0: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """k, v [T, Hkv, D] on the device: rows n0 .. n0 + T - 1 (n0 must be the current length)."""
        assert n0 == self.n, f"rows must be appended in order: have {self.n}, got {n0}"
        self._host_write(n0, k, v)
        self._dev_write(k, v)
        self.n = n0 + k.shape[0]

    def rows(self, ids: torch.Tensor):
        """ids: sorted unique row ids < n (int64, any device) -> K, V [len(ids), Hkv, D] on the device."""
        ids = ids.to(self.device)
        nh = int(torch.searchsorted(ids, torch.tensor(self.dev_start, device=ids.device)))
        self.stats["calls"] += 1
        self.stats["host_rows"] += nh
        self.stats["dev_rows"] += ids.numel() - nh
        parts_k, parts_v = [], []
        if nh:
            k, v = self._host_rows(ids[:nh].cpu())
            parts_k.append(k.to(self.device, non_blocking=True)), parts_v.append(v.to(self.device, non_blocking=True))
        if nh < ids.numel():
            loc = ids[nh:] - self.dev_start
            parts_k.append(self.dev_k.index_select(0, loc)), parts_v.append(self.dev_v.index_select(0, loc))
        if len(parts_k) == 1:
            return parts_k[0], parts_v[0]
        return torch.cat(parts_k), torch.cat(parts_v)

    def truncate(self, n: int) -> None:
        """Back to the first n rows (rewind to a mark); the host rows below n were never rewritten."""
        assert n <= self.n
        if n != self.n:
            self.n = n
            self._dev_rebuild()

    def nbytes(self) -> tuple[int, int]:
        """(host bytes in use, device bytes allocated)."""
        if self.k is None:
            return 0, 0
        per_row = sum(x[0].numel() * x.element_size() for x in (self.k, self.v))
        dev = 0 if self.dev_k is None else 2 * self.dev_k.numel() * self.dev_k.element_size()
        return per_row * self.n, dev

    # ---- snapshots (state.py) ----
    def snapshot(self, bulk: bool, clone: bool) -> dict:
        out = {"n": self.n, "window": self.window}
        if bulk:
            out["k"] = self.k[:self.n].clone() if clone else self.k[:self.n]
            out["v"] = self.v[:self.n].clone() if clone else self.v[:self.n]
        return out

    @classmethod
    def from_snapshot(cls, snap: dict, device, window: int | None = None, capacity: int | None = None) -> "HostRaw":
        self = cls(device, snap["window"] if window is None else window, capacity)
        self._host_write(0, snap["k"], snap["v"])
        self.n = snap["n"]
        self._dev_rebuild()
        return self
