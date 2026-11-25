"""CPU check of the two-stage block selection of hfa_native (cache._select_two_stage, HFA_TWO_STAGE) against the
research implementation, experiments/hybrid_eval.py (`learned_scores`, `two_stage`).

    cd vllm_native && ../vllm_plugin/.venv/bin/python -m pytest tests/test_two_stage_cpu.py -q

The two functions of the script are run unchanged on the test's tensors (tests/two_stage_ref.py).  The reference
sees the whole sequence at once, the cache is fed in pieces and keeps the coarse keys of complete groups between
the calls.
"""
import math
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from hybrid_attn.core import HybridConfig, candidates  # noqa: E402
from hybrid_attn.sparse import build_indices  # noqa: E402
from test_cache_cpu import DI, D, H, make, params  # noqa: E402

from two_stage_ref import compare, reference_functions  # noqa: E402

from hfa_native import cache as C  # noqa: E402

G = 4
CFG = HybridConfig(block=4, top_blocks=8, k_raw=2, window=16, sink=4)
T = 640                                             # 160 blocks, 40 groups


def heads(n_keys, seed=3):
    g = torch.Generator().manual_seed(seed)
    return {"u": torch.randn(n_keys, DI, generator=g) * 0.3,
            "A": torch.eye(DI).repeat(n_keys, 1, 1) + torch.randn(n_keys, DI, DI, generator=g) * 0.2}


def pieces(kind, seed=0):
    if kind == "one":
        return [T]
    if kind == "chunks":
        return [64] * (T // 64)
    g = torch.Generator().manual_seed(seed)
    out, left = [], T
    while left:
        n = min(left, int(torch.randint(2, 90, (1,), generator=g)))
        if left - n == 1:
            n += 1
        out.append(n)
        left -= n
    return out


def run_native(x, hd, budget, pcs, tier=None):
    P = params(x, CFG, coarse={"G": G, "u": hd["u"], "A": hd["A"], "budget": budget}, keep_lists=True)
    st = C.LayerCache(0, tier)
    out = torch.empty(T, H, D, dtype=torch.float64)
    lists, a = [], 0
    for n in pcs:
        C.attend(P, st, x["q"][a:a + n], x["k"][a:a + n], x["v"][a:a + n], x["qi"][a:a + n], x["key"][a:a + n],
                 x["clg"][a:a + n], out[a:a + n])
        lists.append(P._tmpl["last_multi"].clone())
        a += n
    return torch.cat(lists), out, st, P


def sets(row, split):
    v = row.tolist()
    return {e for e in v[:split] if e >= 0}, {e for e in v[split:] if e >= 0}


@pytest.mark.parametrize("variant", ["4x1", "4x3"])
@pytest.mark.parametrize("budget", [32, 16])
@pytest.mark.parametrize("kind", ["one", "chunks", "random"])
def test_native_two_stage_selects_what_the_reference_selects(variant, budget, kind):
    x = make(T, CFG)
    hd = heads(int(variant.split("x")[1]))
    both, _, st, P = run_native(x, hd, budget, pieces(kind))
    assert P.stats.get("two_stage", 0) > 0 and st.ng == T // CFG.block // G
    # ---- the reference on the whole sequence: same index queries, block keys, coarse heads ----
    ns = reference_functions()
    qf, kb = x["qi"].float(), st.KB[:st.nb].clone()
    t = torch.arange(T)
    scores = C._scores(qf, kb)
    ns["HEADS"][(7, variant)] = hd
    ns["ST2"].update(q=qf, kb=kb, d=DI, li=7)
    ns["LAYER_C"][7] = budget                          # the per-layer budget overrides the mode's
    ns["MODE"][0] = (variant, G, 9999)
    ri, ci = ns["two_stage"](scores, t, CFG)
    ref = C._relist(ri[0], ci[0], P)
    assert ns["ST2"]["kept"] < ns["ST2"]["cand"]       # the budget did drop candidates
    # ---- rows whose selection is decided by scores that differ (no ties, no boundary within rounding) ----
    cand, _ = candidates(t, st.nb, CFG)
    ng, kg = st.nb // G, budget // G
    gs = ns["learned_scores"](7, variant, qf, kb).masked_fill(~cand.view(T, ng, G).any(-1), -math.inf)
    gsort = gs.sort(-1, descending=True).values
    clear = (gsort[:, kg - 1] - gsort[:, kg] > 1e-5) | (gsort[:, kg] == -math.inf)
    keep = torch.zeros(T, ng, dtype=torch.bool).scatter_(1, gs.topk(kg, -1).indices, True).repeat_interleave(G, 1)
    s = scores[0].masked_fill(~(keep & cand), -math.inf)
    ssort = s.sort(-1, descending=True).values
    for k in (CFG.k_raw, CFG.top_blocks):
        clear &= (ssort[:, k - 1] - ssort[:, k] > 1e-5) | (ssort[:, k - 1] == -math.inf)
    assert clear.float().mean() > 0.8, clear.float().mean()
    same = [sets(both[i], P.split) == sets(ref[i], P.split) for i in range(T)]
    bad = [i for i in range(T) if clear[i] and not same[i]]
    assert not bad, (len(bad), bad[:10])
    # the comparison is not vacuous: the two-stage lists differ from the exact ones for some queries
    r0, c0 = build_indices(scores, t, CFG)
    exact = C._relist(r0[0], c0[0], P)
    assert sum(sets(ref[i], P.split) != sets(exact[i], P.split) for i in range(T)) > T // 20


def test_coarse_keys_are_incremental_and_the_host_tier_changes_nothing():
    from hfa_native.tier import RawTier

    x = make(T, CFG)
    hd = heads(1)
    b1, o1, st1, _ = run_native(x, hd, 32, pieces("one"))
    b2, o2, st2, _ = run_native(x, hd, 32, pieces("random", 1))
    assert torch.allclose(st1.GK[:st1.ng], st2.GK[:st2.ng], atol=1e-6)
    b3, o3, st3, _ = run_native(x, hd, 32, pieces("random", 1), tier=RawTier(32, 5, CFG.block))
    assert st3.base > 0 and torch.equal(b2, b3) and torch.equal(o2, o3)
    assert torch.equal(st2.GK[:st2.ng], st3.GK[:st3.ng])


def test_switch_off_is_the_exact_path():
    """Without `coarse` nothing of the two-stage code runs; a budget that keeps every group is the exact path too."""
    x = make(T, CFG)
    P0 = params(x, CFG, keep_lists=True)
    st0 = C.LayerCache()
    out0 = torch.empty(T, H, D, dtype=torch.float64)
    C.attend(P0, st0, x["q"], x["k"], x["v"], x["qi"], x["key"], x["clg"], out0)
    assert st0.GK is None and st0.ng == 0 and "two_stage" not in P0.stats
    both, out, st, P = run_native(x, heads(1), 4096, pieces("one"))
    assert "two_stage" not in P.stats and torch.equal(out, out0) and torch.equal(both, P0._tmpl["last_multi"])


def test_compare_helper_agrees():
    """two_stage_ref.compare (used on the device and inside the engine) on the lists of one call."""
    x = make(T, CFG)
    hd = heads(1)
    both, _, st, P = run_native(x, hd, 32, pieces("one"))
    nr = P.nr
    r = compare(P, st, x["qi"].float(), torch.arange(T), both[:, :nr], both[:, P.split:], reference_functions(), "4x1")
    assert r["clear_rows_differing"] == 0 and r["rows_clear"] > 0.8 * T and r["rows_same_lists"] >= r["rows_clear"] - 0
    assert 0.3 < r["exact_top_blocks_kept_native"] <= 1.0 and r["candidates_kept_share"] < 1.0
