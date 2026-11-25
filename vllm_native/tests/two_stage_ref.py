"""The research implementation of the two-stage block selection, experiments/hybrid_eval.py (`learned_scores`,
`two_stage`), as callables, and the comparison of native lists with it.

hybrid_eval.py is a script (it loads the model when imported), so its two functions are taken out of its source
(ast) and run unchanged; the names they read from the script (HEADS, ST2, MODE, LAYER_C, DIAG, dev, candidates,
the next build_indices) are provided here.  Used by tests/test_two_stage_cpu.py, tests/gpu_two_stage.py and the
`ts` phase of bench/run_engine.py.
"""
import ast
import math
import os

import torch

from hybrid_attn.core import candidates
from hybrid_attn.sparse import build_indices

HERE = os.path.dirname(os.path.abspath(__file__))


def reference_functions(dev=torch.device("cpu"), root=None):
    """Namespace with `learned_scores` and `two_stage` of experiments/hybrid_eval.py, compiled from its source."""
    path = os.path.join(root or os.path.join(HERE, "..", ".."), "experiments", "hybrid_eval.py")
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("learned_scores", "two_stage")]
    assert len(fns) == 2
    ns = {"torch": torch, "math": math, "INF": float("inf"), "dev": dev, "candidates": candidates,
          "_next": build_indices, "HEADS": {}, "ST2": {}, "MODE": [None], "LAYER_C": {},
          "DIAG": {"lut": None, "span": None, "rows": []}}
    exec(compile(ast.Module(body=fns, type_ignores=[]), path, "exec"), ns)
    return ns


class _Rows:
    """ST2["q"] of the script is indexed with the absolute positions of the queries; here it holds only them."""

    def __init__(self, q):
        self.q = q

    def __getitem__(self, t):
        return self.q


def compare(P, st, qf, t, ri, ci, ns, variant="16x1", eps=1e-5):
    """Native lists ri (rows, Nr), ci (rows, Nc) of the queries at positions t (index queries qf (rows, hi, d)
    fp32) on the cache `st` against the reference functions `ns` on the same block keys and coarse heads.
    Returns counts: rows with the same lists, rows that differ although no decision of the reference is within
    `eps` (relative) of a tie, and how much of the exact selection the two-stage selection keeps."""
    from hfa_native import cache as C

    cfg, m, co = P.cfg, P.cfg.block, P.coarse
    G, budget = co["G"], co["budget"]
    rows = qf.shape[0]
    nb = st.nb // G * G                           # the script needs whole groups; later blocks are no candidates
    kb = st.KB[:nb]
    scores = C._scores(qf, kb)
    li = 0
    ns["HEADS"][(li, variant)] = {"u": co["u"], "A": co["A"]}
    ns["ST2"].clear()
    ns["ST2"].update(q=_Rows(qf), kb=kb, d=qf.shape[-1], li=li)
    ns["LAYER_C"][li] = budget
    ns["MODE"][0] = (variant, G, budget)
    r_ref, c_ref = ns["two_stage"](scores, t, cfg)
    r_ref, c_ref = r_ref[0], c_ref[0]
    same = (ri == r_ref).all(1) & (ci == c_ref).all(1)       # both ascending, -1 padded: equal rows = equal sets
    # rows where every decision of the reference is clear of a tie
    cand, _ = candidates(t, nb, cfg)
    ng, kg = nb // G, min(budget // G, nb // G)
    gs = ns["learned_scores"](li, variant, qf, kb).masked_fill(~cand.view(rows, ng, G).any(-1), -math.inf)
    kept = torch.zeros(rows, ng, dtype=torch.bool, device=qf.device).scatter_(1, gs.topk(kg, -1).indices, True)
    keep = kept.repeat_interleave(G, 1) & cand
    clear = torch.ones(rows, dtype=torch.bool, device=qf.device)
    if kg < ng:
        gsort = gs.topk(kg + 1, -1).values
        clear &= (gsort[:, kg - 1] - gsort[:, kg] > eps * gsort[:, kg - 1].abs().clamp(min=1.0)) | (gsort[:, kg] == -math.inf)
    s = scores[0].masked_fill(~keep, -math.inf)
    ssort = s.topk(min(cfg.top_blocks + 1, nb), -1).values
    for k in (cfg.k_raw, cfg.top_blocks):
        if 0 < k < ssort.shape[1]:
            clear &= (ssort[:, k - 1] - ssort[:, k] > eps * ssort[:, k - 1].abs().clamp(min=1.0)) | (ssort[:, k - 1] == -math.inf)
    # the selected blocks (raw or compressed) as a mask, native / reference / exact
    nr0 = cfg.sink + cfg.window + m - 1

    def mask(r, c, raw_only=False):
        mk = torch.zeros(rows, nb + 1, dtype=torch.bool, device=qf.device)
        far = torch.div(r[:, nr0::m], m, rounding_mode="floor").long()
        mk.scatter_(1, torch.where(r[:, nr0::m] >= 0, far, nb), True)
        if not raw_only:
            mk.scatter_(1, torch.where(c >= 0, c.long(), nb), True)
        return mk[:, :nb]

    e_r, e_c = build_indices(scores, t, cfg)
    ex, ex_raw = mask(e_r[0], e_c[0]), mask(e_r[0], e_c[0], True)
    nat, ref = mask(ri, ci), mask(r_ref, c_ref)
    out = {
        "rows": rows, "blocks": int(st.nb), "budget": budget,
        "rows_same_lists": int(same.sum()), "rows_clear": int(clear.sum()),
        "clear_rows_differing": int((clear & ~same).sum()),
        "rows_same_selected_set": int((nat == ref).all(1).sum()),
        "mean_blocks_differing_per_row": float((nat != ref).sum(1).float().mean()) / 2,
        "candidates_kept_share": float(keep.sum() / cand.sum().clamp(min=1)),
        "exact_top_blocks_kept_native": float((nat & ex).sum() / ex.sum().clamp(min=1)),
        "exact_top_blocks_kept_reference": float((ref & ex).sum() / ex.sum().clamp(min=1)),
        "exact_raw_blocks_selected_native": float((nat & ex_raw).sum() / ex_raw.sum().clamp(min=1)),
        "exact_raw_blocks_raw_native": float((mask(ri, ci, True) & ex_raw).sum() / ex_raw.sum().clamp(min=1)),
        "rows_with_zero_score_in_selection": int(((scores[0] <= 0) & nat).any(1).sum()),
    }
    return out
