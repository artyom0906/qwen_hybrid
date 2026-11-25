import json, sys
r = json.load(open(sys.argv[2]))
g = r.get("grad", {})
print(sys.argv[1], f"T={r['T']} k_raw={r['k_raw']} prep={r['ms_prep']:.2f} fwd={r['ms_fwd']:.2f} bwd={r['ms_bwd']:.2f} step={r['ms_step']:.2f}",
      "gate=%s" % r["gate"], "grad_gate=%s" % r.get("grad_gate"),
      " ".join(f"{n}:{e['rel_rms']:.2e}/{e['mean_dev']:+.1e}" for n, e in g.items()))
