"""Host tier of the raw K / V (rawstore.HostRaw) on the tiny model: the same numbers as the all-on-device state.

The tiny model runs on the CPU, so "host" and "device" are the same memory here; what is tested is the bookkeeping:
host table (reserved capacity, growth), device window, renumbered lists, marks, snapshots.  The reserved capacity is
shrunk to 64 rows and the window to 16 so that every boundary is crossed.
"""
import numpy as np
import pytest
import torch

from conftest import tiny_runtime
from hybrid_fa_vllm import rawstore
from hybrid_fa_vllm.session import Session

RNG = np.random.default_rng(3)
IDS = RNG.integers(3, 300, size=420).astype(np.int32)


@pytest.fixture(autouse=True)
def small_segments(monkeypatch):
    monkeypatch.setattr(rawstore, "CAPACITY", 64)


def pair(tmp=None, **kw):
    dev = tiny_runtime(tmp, **kw)
    host = tiny_runtime(tmp, raw_tier="host", raw_window=16, **kw)
    assert dev.fingerprint == host.fingerprint           # one model, two placements of its state
    return dev, host


def gen(rt, s, n):
    out = []
    for _ in range(n):
        out.append(int(rt.logits(s.last_h[None]).argmax(-1)))
        s.feed([out[-1]])
    return out


def hosts(s):
    return [l.hybrid_state.host for l in s.dec.cache.layers
            if hasattr(l, "hybrid_state") and getattr(l.hybrid_state, "host", None) is not None]


def test_rawstore_rows_and_window():
    h = rawstore.HostRaw("cpu", window=16)
    k = torch.arange(300 * 2 * 4, dtype=torch.float32).view(300, 2, 4)
    for a, b in ((0, 64), (64, 71), (71, 72), (72, 200), (200, 300)):      # pieces, single rows, across segments
        h.append(a, k[a:b], -k[a:b])
    assert h.n == 300 and h.k.shape[0] >= 300 and h.dev_start <= 300 - 16
    ids = torch.tensor([0, 3, 63, 64, 127, 128, 250, 283, 284, 299])
    kk, vv = h.rows(ids)
    assert torch.equal(kk, k[ids]) and torch.equal(vv, -k[ids])
    assert h.stats["host_rows"] > 0 and h.stats["dev_rows"] > 0
    h.truncate(130)
    assert h.n == 130 and h.dev_start == 114
    h.append(130, k[:10] + 0.5, k[:10])
    kk, _ = h.rows(torch.tensor([5, 129, 130, 139]))
    assert torch.equal(kk, torch.stack([k[5], k[129], k[0] + 0.5, k[9] + 0.5]))
    h2 = rawstore.HostRaw.from_snapshot(h.snapshot(bulk=True, clone=False), "cpu")
    assert h2.n == 140 and torch.equal(h2.rows(torch.arange(140))[0], h.rows(torch.arange(140))[0])
    assert h.nbytes()[0] == 140 * 2 * 2 * 4 * 4


def test_prefill_pieces_and_steps_bitwise():
    dev, host = pair()
    a, b = Session(dev, -1), Session(host, -1)
    ha = torch.cat([a.feed(IDS[:130]), a.feed(IDS[130:301])])           # whole, appends, unaligned ends, steps
    hb = torch.cat([b.feed(IDS[:130]), b.feed(IDS[130:301])])
    assert torch.equal(ha, hb)
    assert gen(dev, a, 12) == gen(host, b, 12)
    assert torch.equal(a.last_h, b.last_h)
    hs = hosts(b)
    assert hs and all(h.n == b.n and h.k.shape[0] >= b.n for h in hs)
    assert all(h.stats["host_rows"] > 0 and h.stats["dev_rows"] > 0 for h in hs)
    assert all(l.hybrid_state.k is None for l in b.dec.cache.layers if hasattr(l, "hybrid_state"))
    att = [l.self_attn for l in host.lm.layers if hasattr(l, "self_attn")]
    assert all(m.union_stats["launches"] > 0 and m.calls["step"] > 0 for m in att)
    assert b.host_bytes() > 0 and b.nbytes() < a.nbytes()                # the raw rows left the device state


def test_small_query_chunks_close():
    """Several temporary tables per piece (query_chunk below the piece): same lists, other batch shapes."""
    dev, host = pair()
    for l in host.lm.layers:
        if hasattr(l, "self_attn"):
            l.self_attn.query_chunk = 8
    a, b = Session(dev, -1), Session(host, -1)
    ha, hb = a.feed(IDS[:200]), b.feed(IDS[:200])
    rel = (ha - hb).norm(dim=-1) / ha.norm(dim=-1)
    assert rel.max() < 1e-4, rel.max()
    att = [l.self_attn for l in host.lm.layers if hasattr(l, "self_attn")]
    assert all(m.union_stats["launches"] >= 4 * 5 for m in att)


def test_mark_rewind_bitwise():
    dev, host = pair()
    a, b = Session(dev, -1), Session(host, -1)
    for s in (a, b):
        s.feed(IDS[:150])
        s.mark()
    h1 = b.feed(IDS[150:260])
    assert torch.equal(a.feed(IDS[150:260]), h1)
    g1 = gen(host, b, 5)
    b.rewind(150)
    assert all(h.n == 150 for h in hosts(b))
    assert torch.equal(b.feed(IDS[150:260]), h1) and gen(host, b, 5) == g1
    b.rewind(150)
    a.rewind(150)
    assert torch.equal(a.feed(IDS[300:360]), b.feed(IDS[300:360]))        # another continuation after the rewind


def test_disk_roundtrip_and_cross_tier(tmp_path):
    dev, host = pair(tmp_path)
    p = IDS[:203]
    s = Session(host, -1)
    s.feed(p)
    s.save(str(tmp_path / "from_host"))
    h_live = s.feed(IDS[300:350])
    g_live = gen(host, s, 5)
    d = Session(dev, -1)
    d.feed(p)
    d.save(str(tmp_path / "from_dev"))
    for rt, name in ((host, "from_host"), (host, "from_dev"), (dev, "from_host"), (dev, "from_dev")):
        x = Session(rt, -1)
        x.load(str(tmp_path / name))
        tiered = bool(hosts(x))
        assert tiered == (rt is host) and x.n == 203, (name, tiered)
        assert torch.equal(x.feed(IDS[300:350]), h_live), name
        assert gen(rt, x, 5) == g_live, name

    pool = host.pool                                                        # the pool finds it by prefix, too
    s2, _ = pool.acquire("a", p)
    s2.feed(p)
    pool.save(s2)
    pool.release("a")
    s2.reset()
    s3, reused = pool.acquire("b", np.concatenate([p, IDS[300:350]]))
    assert reused == 203 and s3.source == "disk" and bool(hosts(s3))
    assert torch.equal(s3.feed(IDS[300:350]), h_live)
