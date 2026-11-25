"""Summary of hybrid_eval.py --diag: where the two-stage selection loses the needle of the `kv2` retrieval test.

  python experiments/coarse_diag_report.py runs/long/diag_c524.json [more.json]
"""
import collections
import json
import sys

for path in sys.argv[1:]:
    d = json.load(open(path))
    print("=====", path)
    rows = d.get("rows", {})
    for lab, r in rows.items():
        print("%-28s exact %d / %d" % (lab, sum(x["exact"] for x in r), len(r)))
    ex = rows.get("exact")
    for lab, eps in d.get("diag", {}).items():
        G = int(lab.split()[1].split("x")[0]) if lab.startswith("learned") else 16
        C = int(lab.split("C")[-1]) if "C" in lab else 0
        ok = [x["exact"] for x in rows[lab]]
        n_ep = len(rows[lab]) // len(eps)
        per = collections.defaultdict(list)                       # (query, layer) -> rows of its answer positions
        for e, rr in enumerate(eps):
            for x in rr:
                per[(e * n_ep + x["q"], x["layer"])].append(x)
        layers = sorted({k[1] for k in per})
        print("--", lab, "(exact mode rows only where it was run)" if not lab.startswith("learned") else "")
        if not lab.startswith("learned"):
            continue
        print("layer | needle in exact top-512 (share of positions) | of those: group kept at C | median / p90 / max group rank"
              " | budget for 99% | oracle group kept")
        for li in layers:
            xs = [x for (q, l), v in per.items() if l == li for x in v]
            sel = [x for x in xs if x["exact_rank"] < 512]
            if not sel:
                print("%5d | %5.3f | -" % (li, 0.0))
                continue
            gr = sorted(x["group_rank_best"] for x in sel)
            kept = sum(x["group_rank_best"] < C // G for x in sel) / len(sel)
            okept = sum(x["oracle_group_rank"] < C // G for x in sel) / len(sel)
            print("%5d | %5.3f | %5.3f | %5d / %5d / %5d | %6d | %5.3f" % (
                li, len(sel) / len(xs), kept, gr[len(gr) // 2], gr[int(len(gr) * 0.9)], gr[-1],
                (gr[min(len(gr) - 1, int(len(gr) * 0.99))] + 1) * G, okept))
        # the queries the two-stage selection gets wrong: in which layers the needle was selected by the exact scores
        # at any answer position but its group was dropped
        wrong = [q for q, o in enumerate(ok) if not o]
        print("wrong queries:", len(wrong), "| of them wrong with the exact selection too:",
              sum(1 for q in wrong if ex and not ex[q]["exact"]) if ex else "n/a")
        for q in wrong:
            lost = []
            for li in layers:
                v = per.get((q, li), [])
                s = [x for x in v if x["exact_rank"] < 512]
                dr = [x for x in s if x["group_rank_best"] >= C // G]
                if dr:
                    lost.append("%d:%d/%d(rank %d)" % (li, len(dr), len(s), max(x["group_rank_best"] for x in dr)))
            print("  q%-3d exact-mode %s  dropped in layers: %s" % (q, ("ok" if ex[q]["exact"] else "WRONG") if ex else "?",
                                                                 " ".join(lost) or "none"))
        right = [q for q, o in enumerate(ok) if o]
        nd = sum(1 for q in right if any(x["exact_rank"] < 512 and x["group_rank_best"] >= C // G
                                         for li in layers for x in per.get((q, li), [])))
        print("right queries with at least one dropped needle:", nd, "/", len(right))
