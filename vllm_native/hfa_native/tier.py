"""Host tier of the raw K / V of one QSA layer of one request (the idea of vllm_plugin rawstore.HostRaw, in the
layout of cache.LayerCache).

Raw keys and values are 2 KB per token and layer and a query reads a few hundred of those rows.  With the tier

  host      HK, HV [capacity, Hkv, D]: every row older than the device window.  Allocated once, virtually (the OS
            commits pages as rows are written), not page-locked
  device    st.K, st.V hold the rows [st.base, st.n) at offset row - st.base: the last `window` tokens plus the
            piece being appended (so the near part of every list, the compressor's two blocks and the new rows
            never touch the host).  New rows are only written here; when the buffer is full the rows the host
            does not have yet go down in one copy and the newest `window` rows move to the front

A launch reads a temporary table: the sorted union of the raw rows its lists name is gathered (device rows from the
window, the others from the host), the lists are renumbered to it (`table`).  The rows are the bf16 rows the
all-on-device cache would hold, the slots of a list keep their order, and the kernels do not look at row ids
beyond fetching the row, so the output is the same bit for bit (tests/test_cache_cpu.py, tests/gpu_check.py).

Cost of the tier: a launch needs the list on the host (one device -> host copy, i.e. a synchronisation per layer
and step) and the far rows back (host gather + host -> device copy).
"""
from __future__ import annotations

import torch

CAPACITY = 1 << 20          # rows reserved (virtually) per host table when the prompt length is not known


_STAGE: dict = {}           # (row shape, dtype) -> page-locked K / V staging shared by all layers and requests


def _staging(rows: int, like: torch.Tensor):
    """Page-locked buffers for the rows a launch fetches from the host.  One pair for the process: a gather writes
    them only after the list of the launch has been copied to the host, which waits for everything queued before,
    including the previous copy out of these buffers."""
    key = (tuple(like.shape[1:]), like.dtype)
    st = _STAGE.get(key)
    if st is None or st[0].shape[0] < rows:
        cap = max(rows + rows // 4, 1 << 15)
        st = _STAGE[key] = (torch.empty((cap, *like.shape[1:]), dtype=like.dtype, pin_memory=True),
                            torch.empty((cap, *like.shape[1:]), dtype=like.dtype, pin_memory=True))
    return st


class RawTier:
    def __init__(self, window: int = 4096, slack: int = 2048, block: int = 4, hint: int = 0):
        self.window = max(int(window), 2 * block)      # the compressor reads the previous block
        self.slack = max(int(slack), 16)
        self.hint = hint
        self.HK = self.HV = None
        self.host_n = 0                     # the host holds the rows [0, host_n)
        self.stats = {"flushes": 0, "launches": 0, "host_rows": 0, "dev_rows": 0, "max_table": 0}

    # ---- host ----
    def _reserve(self, need: int, like: torch.Tensor) -> None:
        if self.HK is not None and need <= self.HK.shape[0]:
            return
        cap = max(CAPACITY, self.hint, need) if self.HK is None else max(2 * self.HK.shape[0], need)
        nk = torch.empty((cap, *like.shape[1:]), dtype=like.dtype)          # untouched pages are not committed
        nv = torch.empty((cap, *like.shape[1:]), dtype=like.dtype)
        if self.HK is not None and self.host_n:
            nk[:self.host_n].copy_(self.HK[:self.host_n])
            nv[:self.host_n].copy_(self.HV[:self.host_n])
        self.HK, self.HV = nk, nv

    def flush(self, st) -> None:
        """Rows the host does not have yet: device -> host (one copy per table)."""
        if st.n > self.host_n:
            self._reserve(st.n, st.K)
            a, b = self.host_n - st.base, st.n - st.base
            self.HK[self.host_n:st.n].copy_(st.K[a:b])
            self.HV[self.host_n:st.n].copy_(st.V[a:b])
            self.host_n = st.n
            self.stats["flushes"] += 1

    # ---- device window ----
    def make_room(self, st, T: int, like: torch.Tensor, dtype) -> None:
        """Room for T more rows behind row st.n in st.K / st.V."""
        used = st.n - st.base
        if st.K is not None and used + T <= st.K.shape[0]:
            return
        tail = tuple(like.shape[1:])
        if st.K is None:
            cap = self.window + max(T, self.slack)
            st.K = torch.empty((cap, *tail), dtype=dtype, device=like.device)
            st.V = torch.empty((cap, *tail), dtype=dtype, device=like.device)
            return
        self.flush(st)
        keep = min(used, self.window)
        cap = self.window + max(T, self.slack)
        if cap > st.K.shape[0]:
            nk = torch.empty((cap, *tail), dtype=dtype, device=like.device)
            nv = torch.empty((cap, *tail), dtype=dtype, device=like.device)
            if keep:
                nk[:keep].copy_(st.K[used - keep:used])
                nv[:keep].copy_(st.V[used - keep:used])
            st.K, st.V = nk, nv
        elif keep:
            st.K[:keep].copy_(st.K[used - keep:used].clone())
            st.V[:keep].copy_(st.V[used - keep:used].clone())
        st.base = st.n - keep

    def rewind(self, st, n: int) -> None:
        """The rows from n on are dropped (LayerCache.rewind, called before st.n changes).  Inside the device
        window nothing moves; below it the window is filled again with the last rows before n from the host
        (every row below st.base is there)."""
        if st.K is None:
            return
        if n < st.base:
            keep = min(n, self.window)
            if keep:
                st.K[:keep].copy_(self.HK[n - keep:n])
                st.V[:keep].copy_(self.HV[n - keep:n])
            st.base = n - keep
            self.stats["reloads"] = self.stats.get("reloads", 0) + 1
        self.host_n = min(self.host_n, n)

    # ---- a launch ----
    def table(self, st, ids: torch.Tensor):
        """ids (..., N) raw row ids on the device, -1 = empty -> (Kt, Vt [U, Hkv, D] on the device, ids renumbered
        to them, same shape and dtype)."""
        valid = ids >= 0
        uniq = torch.unique(ids[valid].long())                         # sorted
        if uniq.numel() == 0:
            z = st.K[:1]
            return z, z, ids
        nh = int(torch.searchsorted(uniq, torch.tensor(st.base, device=uniq.device)))
        if nh and uniq[nh - 1] >= self.host_n:                         # asked for a row not flushed yet
            self.flush(st)
        ks, vs = [], []
        if nh:
            hi = uniq[:nh].cpu()                 # a synchronisation: every earlier copy out of the staging is done
            if ids.device.type == "cuda" and nh >= 1024:
                sk, sv = _staging(nh, self.HK)   # page-locked: the copy to the device is several times faster
                torch.index_select(self.HK, 0, hi, out=sk[:nh])
                torch.index_select(self.HV, 0, hi, out=sv[:nh])
                ks.append(sk[:nh].to(ids.device, non_blocking=True))
                vs.append(sv[:nh].to(ids.device, non_blocking=True))
            else:
                ks.append(self.HK.index_select(0, hi).to(ids.device))
                vs.append(self.HV.index_select(0, hi).to(ids.device))
        if nh < uniq.numel():
            loc = uniq[nh:] - st.base
            ks.append(st.K.index_select(0, loc))
            vs.append(st.V.index_select(0, loc))
        kt = ks[0] if len(ks) == 1 else torch.cat(ks)
        vt = vs[0] if len(vs) == 1 else torch.cat(vs)
        local = torch.where(valid, torch.searchsorted(uniq, ids.clamp(min=0).long()), -1).to(ids.dtype)
        s = self.stats
        s["launches"] += 1
        s["host_rows"] += nh
        s["dev_rows"] += uniq.numel() - nh
        s["max_table"] = max(s["max_table"], uniq.numel())
        return kt, vt, local

    def nbytes(self, st) -> tuple[int, int]:
        """(host bytes in use, device bytes allocated for the window)."""
        if st.K is None:
            return 0, 0
        row = st.K[0].numel() * st.K.element_size()
        return 2 * row * self.host_n, 2 * row * st.K.shape[0]
