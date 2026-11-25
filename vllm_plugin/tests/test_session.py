"""Cache plumbing on CPU with the tiny model: feeding in pieces, marks / rewind, pool reuse, disk snapshots.

The reference for "same state" is always the same code path on a fresh session (bitwise), not the whole-sequence
forward: with random weights the indexer scores tie at 0 for many blocks and the top-k among ties depends on the
tensor shape (see experiments/decode_unit.py), so paths that select differently are both valid.
"""
import numpy as np
import torch

from conftest import tiny_runtime
from hybrid_fa_vllm.session import Session

RNG = np.random.default_rng(0)
IDS = RNG.integers(3, 300, size=400).astype(np.int32)


def fresh(rt):
    return Session(rt, -1)


def gen(rt, s, steps):
    """Greedy continuation, returns the new tokens."""
    out = []
    for _ in range(steps):
        t = int(rt.logits(s.last_h[None]).argmax(-1))
        out.append(t)
        s.feed([t])
    return out


def test_feed_pieces_match_tokenwise_continuation(rt):
    a, b = fresh(rt), fresh(rt)
    ha = a.feed(IDS[:200])                 # pieces of 32: whole, then appends
    hb = torch.cat([b.feed(IDS[:64]), b.feed(IDS[64:131]), b.feed(IDS[131:200])])   # unaligned boundaries
    assert a.n == b.n == 200 and ha.shape == (200, rt.hidden_size)
    att = [l.self_attn for l in rt.lm.layers if hasattr(l, "self_attn")]
    assert all(m.calls["append"] > 0 and m.calls["whole"] > 0 for m in att)
    # different piece boundaries -> same arithmetic up to float32 rounding wherever the top-k is unambiguous
    rel = ((ha - hb).norm(dim=-1) / hb.norm(dim=-1))
    assert rel.median() < 1e-4, rel.median()


def test_mark_and_rewind_is_bitwise(rt):
    s = fresh(rt)
    s.feed(IDS[:150])
    s.mark()
    h1 = s.feed(IDS[150:230])
    g1 = gen(rt, s, 6)
    s.rewind(150)
    assert s.n == 150 and s.dec.n == 150
    h2 = s.feed(IDS[150:230])
    assert torch.equal(h1, h2)
    assert gen(rt, s, 6) == g1
    s.rewind(150)                           # a mark survives being used
    assert torch.equal(s.feed(IDS[150:230]), h1)


def test_pool_continues_conversation_and_rewinds_to_prompt_end(rt):
    pool = rt.pool
    for s in list(pool.sessions.values()):
        s.reset()
    p1 = IDS[:120]
    s, reused = pool.acquire("r1", p1)
    assert reused == 0
    s.feed(p1[reused:])
    pool.prompt_done(s, 120)
    out1 = gen(rt, s, 5)
    pool.release("r1")

    # turn 2 = turn 1 + its output + new text: only the new text is fed
    p2 = np.concatenate([p1, out1, IDS[300:340]]).astype(np.int32)
    s2, reused = pool.acquire("r2", p2)
    assert s2 is s and reused == 125
    h_live = s2.feed(p2[reused:])
    pool.prompt_done(s2, p2.size - reused)
    pool.release("r2")
    ref = fresh(rt)
    ref.feed(p1)
    for t in out1:
        ref.feed([t])
    assert torch.equal(ref.feed(p2[125:]), h_live)

    # a prompt that drops the old output (edited history): back to the mark at the end of prompt 1
    p3 = np.concatenate([p1, IDS[350:380]]).astype(np.int32)
    s3, reused = pool.acquire("r3", p3)
    assert s3 is s and reused == 120 and s3.n == 120
    h3 = s3.feed(p3[120:])
    pool.release("r3")
    ref = fresh(rt)
    ref.feed(p1)
    assert torch.equal(ref.feed(p3[120:]), h3)

    # the identical prompt again: nothing to feed, the stored hidden state is the one to sample from
    s4, reused = pool.acquire("r4", p3)
    assert reused == p3.size and torch.equal(s4.last_h, h3[-1])
    pool.release("r4")


def test_pool_eviction_and_busy_limit():
    rt = tiny_runtime(max_sessions=2)
    pool = rt.pool
    a, _ = pool.acquire("a", IDS[:40])
    a.feed(IDS[:40])
    b, _ = pool.acquire("b", IDS[100:140])
    b.feed(IDS[100:140])
    try:
        pool.acquire("c", IDS[200:240])
        raise AssertionError("third concurrent sequence must be refused")
    except RuntimeError:
        pass
    pool.release("a")
    c, reused = pool.acquire("c", IDS[200:240])      # evicts the idle session (no common prefix)
    assert reused == 0 and c is not a and pool.stats["evicted"] == 1 and len(pool.sessions) == 2


def test_disk_snapshot_roundtrip_bitwise(tmp_path):
    rt = tiny_runtime(tmp_path, persist="prompt", persist_min_tokens=64)
    pool = rt.pool
    p = IDS[:203]                                     # not block aligned: pending tokens are part of the state
    s, _ = pool.acquire("r1", p)
    s.feed(p)
    pool.prompt_done(s, p.size)
    assert pool.stats["saved"] == 1 and len(pool.disk.list()) == 1
    cont = np.concatenate([p, IDS[300:360]]).astype(np.int32)
    h_live = s.feed(cont[203:])
    g_live = gen(rt, s, 5)
    pool.release("r1")

    rt2 = tiny_runtime(tmp_path)                      # "restart": same model, empty device cache
    assert rt2.fingerprint == rt.fingerprint
    s2, reused = rt2.pool.acquire("x", cont)
    assert reused == 203 and s2.source == "disk" and rt2.pool.stats["reused_disk"] == 203
    assert torch.equal(s2.feed(cont[203:]), h_live)
    assert gen(rt2, s2, 5) == g_live

    rt3 = tiny_runtime(tmp_path, k_raw=4)             # another attention config must not see the snapshot
    assert rt3.fingerprint != rt.fingerprint and rt3.pool.disk.list() == []
    _, reused = rt3.pool.acquire("y", cont)
    assert reused == 0


def test_ft_weights_and_latent_maps(tmp_path):
    """The two checkpoint loaders that only run with real checkpoints otherwise: fine-tuned dense weights
    ({"params": {name: fp32}}) and the MLA latent map P = (E D) / sc_in * sc_out."""
    from types import SimpleNamespace

    from hybrid_fa_vllm.backend import latent_maps, load_ft

    lin = torch.nn.Linear(4, 3, bias=False).to(torch.bfloat16)
    model = SimpleNamespace(named_parameters=lambda: [("a.weight", lin.weight)])
    new = torch.randn(3, 4)
    torch.save({"params": {"a.weight": new}, "step": 7}, tmp_path / "ft.pt")
    info = load_ft(model, str(tmp_path / "ft.pt"))
    assert info["tensors"] == 1 and info["step"] == 7 and info["max_abs_dw"] > 0
    assert torch.equal(lin.weight.data, new.to(torch.bfloat16))

    hkv, d2, r = 2, 8, 3
    E, Dm, sc = torch.randn(hkv, d2, r), torch.randn(hkv, r, d2), torch.rand(hkv, d2) + 0.5
    P = latent_maps({5: {"E": E, "D": Dm, "sc": sc}}, [5])[5]
    z = torch.randn(hkv, d2)
    want = torch.stack([((z[h] / sc[h]) @ E[h] @ Dm[h]) * sc[h] for h in range(hkv)])    # scale, encode, decode, unscale
    assert torch.allclose(torch.einsum("hd,hde->he", z, P), want, atol=1e-5)
    assert torch.linalg.matrix_rank(P[0]) == r
