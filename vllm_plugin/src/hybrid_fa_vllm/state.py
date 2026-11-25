"""Snapshot / restore of the state of one sequence.

The state lives on a transformers `DynamicCache` (one layer object per decoder layer), as hybrid_attn.decode.Decoder
keeps it:

  GDN layer  (LinearAttentionLayer)   conv_states / recurrent_states (dicts of tensors of constant size): conv tail
                                      and recurrent state of the gated delta rule, on PLE layers also the short-conv
                                      tail and the last n-gram token ids
  QSA layer  (DynamicIndexedLayer)    `hybrid_state`, a hybrid_attn.decode.LayerState: raw K/V, compressed K/V and
                                      block index keys (they grow with the context), plus the tail of < 2 blocks.
                                      With the host tier the raw K/V are `hybrid_state.host` (rawstore.HostRaw:
                                      segments in host memory + a device window) instead of the k / v buffers

A snapshot is a list (one entry per cache layer) of plain trees: dict / tuple / tensor / int / bool / None.  The
attributes of a cache layer are walked generically, so a new field of the cache classes is carried along; values
of other kinds (device, dtype) are dropped and re-derived on restore.

Two flavours:
  bulk=False   "mark": the constant-size parts are cloned, of the growing buffers only the lengths (n, nb) are
               recorded.  This is enough to rewind the SAME cache to that length later, because the growing buffers
               are append-only: rows below n are never rewritten.  A mark has the size of the GDN recurrent states
               (~0.12 GB for the 36 GDN layers of Qwen3.8-Flash-Next), regardless of the context length.
  bulk=True    everything, the growing buffers cut to their used length; for the disk tier and for copies.
"""
from __future__ import annotations

import torch

from .paths import add_project_to_path

add_project_to_path()
from hybrid_attn.decode import STATE_ATTR, LayerState  # noqa: E402

# growing buffers of LayerState: field -> (length field, token/block dimension)
BULK = {"k": ("n", 2), "v": ("n", 2), "kc": ("nb", 2), "vc": ("nb", 2), "kb": ("nb", 1)}
SMALL = ("tail_k", "tail_v", "tail_h", "pend_key", "pend_cs")
HOST = "host"
_DROP = object()
TORCH_META = "__torch_meta__"


def _cap(v, clone: bool):
    if torch.is_tensor(v):
        return v.detach().clone() if clone else v.detach()
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, dict):
        out = {k: _cap(x, clone) for k, x in v.items()}
        return _DROP if any(x is _DROP for x in out.values()) else out
    if isinstance(v, (tuple, list)):
        out = tuple(_cap(x, clone) for x in v)
        return _DROP if any(x is _DROP for x in out) else out
    return _DROP


def _layer_state(st: LayerState, bulk: bool, clone: bool) -> dict:
    out = {"n": st.n, "nb": st.nb}
    for name in SMALL:
        out[name] = _cap(getattr(st, name), True)        # always cloned: the steps replace / slice them
    if bulk:
        for name, (ln, dim) in BULK.items():
            x = getattr(st, name)
            out[name] = None if x is None else _cap(x.narrow(dim, 0, getattr(st, ln)), clone)
    host = getattr(st, HOST, None)
    if host is not None:                                  # raw K / V in the host tier (rawstore.HostRaw)
        out[HOST] = host.snapshot(bulk, clone)
    return out


def capture(cache, bulk: bool, clone: bool = True) -> list[dict]:
    """Snapshot of every layer of `cache`.  clone=False (bulk only) returns views of the live buffers: valid until
    the cache is fed again, meant for writing to disk right away."""
    snap = []
    for layer in cache.layers:
        d = {}
        for name, v in vars(layer).items():
            if name == STATE_ATTR:
                d[name] = _layer_state(v, bulk, clone)
                continue
            c = _cap(v, True)
            if c is _DROP:
                if isinstance(v, (torch.device, torch.dtype)):
                    d[TORCH_META] = True
                continue
            d[name] = c
        snap.append(d)
    return snap


def _first_tensor(tree):
    if torch.is_tensor(tree):
        return tree
    if isinstance(tree, dict):
        tree = tuple(tree.values())
    if isinstance(tree, tuple):
        for x in tree:
            t = _first_tensor(x)
            if t is not None:
                return t
    return None


def _own(v, copy: bool):
    if torch.is_tensor(v):
        return v.detach().clone() if copy else v
    if isinstance(v, dict):
        return {k: _own(x, copy) for k, x in v.items()}
    if isinstance(v, tuple):
        return tuple(_own(x, copy) for x in v)
    return v


def restore(cache, snap: list[dict], copy: bool = True) -> None:
    """Put a snapshot back.  A bulk snapshot fills any cache of the same model (e.g. a fresh DynamicCache); a mark
    only rewinds the cache it was taken from (it must still hold at least the marked rows).  copy=False hands the
    tensors of the snapshot over to the cache (a snapshot just read from disk)."""
    assert len(snap) == len(cache.layers), "snapshot of another model"
    for layer, d in zip(cache.layers, snap):
        for name, v in d.items():
            if name == TORCH_META:
                continue
            if name != STATE_ATTR:
                setattr(layer, name, _own(v, copy))
                continue
            st = getattr(layer, STATE_ATTR, None)
            if st is None:
                st = LayerState()
                setattr(layer, STATE_ATTR, st)
            hs = v.get(HOST)
            if any(k in v for k in BULK):
                for k in BULK:
                    setattr(st, k, _own(v[k], copy))
            else:
                for k, (ln, dim) in BULK.items():
                    x = getattr(st, k)
                    if x is None and (k in ("kc", "vc") or (hs is not None and k in ("k", "v"))):
                        continue                              # plain QSA: no compressed entries; host tier: no k / v
                    have = 0 if x is None else x.shape[dim]
                    assert have >= v[ln], f"mark at {v['n']} tokens cannot be restored: {k} holds {have} rows"
            st.n, st.nb = v["n"], v["nb"]
            for k in SMALL:
                setattr(st, k, _own(v[k], copy))
            if hs is not None:
                if "k" in hs:                                 # bulk: rebuild the host tier and its device window
                    from .rawstore import HostRaw

                    dev = (st.kb if st.kb is not None else st.tail_k).device
                    st.host = HostRaw.from_snapshot(hs, dev)
                    if not copy:                              # handed over: free the loaded rows layer by layer
                        hs["k"] = hs["v"] = None
                else:                                         # mark: the rows below the mark are still there
                    st.host.truncate(hs["n"])
        if d.get(TORCH_META):
            t = _first_tensor({k: x for k, x in d.items() if k not in (STATE_ATTR, TORCH_META)})
            if t is not None:
                layer.device, layer.dtype = t.device, t.dtype


def retier(cache, tier: str, window: int = 4096, capacity: int | None = None) -> None:
    """Move the raw K / V of every QSA layer state to the tier the runtime uses ("device" / "host"), e.g. after a
    snapshot written by a runtime of the other kind was restored.  Device -> host goes layer by layer."""
    from .rawstore import HostRaw

    for layer in cache.layers:
        st = getattr(layer, STATE_ATTR, None)
        if st is None or st.n == 0:
            continue
        host = getattr(st, HOST, None)
        if tier == "host" and host is None and st.k is not None:
            assert st.k.shape[0] == 1, "host tier: one sequence per state"
            h = HostRaw(st.k.device, window, capacity)
            for a in range(0, st.n, 65536):
                h.append(a, st.k[0, :, a:min(a + 65536, st.n)].transpose(0, 1), st.v[0, :, a:min(a + 65536, st.n)].transpose(0, 1))
            st.k = st.v = None
            st.host = h
        elif tier == "host" and host is not None:
            host.window = max(0, int(window))
        elif tier == "device" and host is not None:
            k, v = host.rows(torch.arange(host.n, device=host.device))
            st.k, st.v = k.transpose(0, 1)[None].contiguous(), v.transpose(0, 1)[None].contiguous()
            st.host = None


def nbytes(snap) -> int:
    if torch.is_tensor(snap):
        return snap.numel() * snap.element_size()
    if isinstance(snap, dict):
        return sum(nbytes(x) for x in snap.values())
    if isinstance(snap, (tuple, list)):
        return sum(nbytes(x) for x in snap)
    return 0
