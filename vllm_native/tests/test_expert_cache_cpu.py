"""CPU check of the bookkeeping of hfa_native.expert_cache (RefLRU, the Python twin of the xc_book kernel; the
kernel itself is compared with it on a GPU by tests/expert_cache_gpu.py).

    cd vllm_native && ../vllm_plugin/.venv/bin/python -m pytest tests/test_expert_cache_cpu.py -q
"""
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from hfa_native.expert_cache import RefLRU  # noqa: E402


def stream(rng, E, n, steps, hot=40, p_hot=0.8, drift=0.02):
    """Routed ids with a slowly drifting popular set; ids repeat inside a call when n > 10 (several tokens)."""
    pop = rng.sample(range(E), hot)
    for _ in range(steps):
        if rng.random() < drift:
            pop[rng.randrange(hot)] = rng.randrange(E)
        ids = []
        for _tok in range(n // 10):
            tok = set()
            while len(tok) < 10:
                tok.add(rng.choice(pop) if rng.random() < p_hot else rng.randrange(E))
            ids += sorted(tok, key=lambda _: rng.random())
        yield ids


@pytest.mark.parametrize("C,n", [(20, 10), (64, 10), (128, 10), (128, 40), (40, 40)])
def test_invariants_and_lru(C, n):
    rng = random.Random(C * 100 + n)
    E = 512
    c = RefLRU(E, C)
    last_use: dict[int, int] = {}                 # independent model: expert -> last call that routed it
    resident: set[int] = set()
    for step, ids in enumerate(stream(rng, E, n, 3000), 1):
        before = set(resident)
        out, jobs = c.step(ids)
        # the answer: every id maps to the slot that holds it, distinct experts to distinct slots
        assert all(0 <= s < C for s in out)
        assert all(c.s2e[s] == e for e, s in zip(ids, out))
        assert len({(e, s) for e, s in zip(ids, out)}) == len(set(ids)) == len(set(out))
        # the copies: exactly the experts that were not resident, each once, into slots not used by this call
        assert sorted(e for e, _ in jobs) == sorted(set(ids) - before)
        hit_slots = {s for e, s in zip(ids, out) if e in before}
        assert not ({t for _, t in jobs} & hit_slots) and len({t for _, t in jobs}) == len(jobs)
        # eviction order: nothing evicted was used more recently than something that stayed (and was not used now)
        resident = {e for e in c.s2e if e >= 0}
        evicted = before - resident
        stayed = (before & resident) - set(ids)
        if evicted and stayed:
            assert max(last_use[e] for e in evicted) <= min(last_use[e] for e in stayed)
        assert len(resident) <= C and set(ids) <= resident
        assert sum(1 for s in c.e2s if s >= 0) == len(resident)
        for e in ids:
            last_use[e] = step
    assert c.hits + c.misses == 3000 * n and c.loads <= c.misses


def test_invalid_ids_pass_through():
    c = RefLRU(16, 8)
    out, jobs = c.step([3, -1, 5, 99])
    assert out[1] == -1 and out[3] == 99 and len(jobs) == 2 and c.hits == 0 and c.misses == 2
    out2, jobs2 = c.step([5, 3])
    assert out2 == [out[2], out[0]] and not jobs2 and c.hits == 2


def test_hit_rate_grows_with_slots():
    rates = []
    for C in (32, 64, 128, 256):
        c = RefLRU(512, C)
        for ids in stream(random.Random(1), 512, 10, 4000, hot=60, p_hot=0.85):
            c.step(ids)
        rates.append(c.hits / (c.hits + c.misses))
    assert rates == sorted(rates) and rates[-1] > rates[0]
