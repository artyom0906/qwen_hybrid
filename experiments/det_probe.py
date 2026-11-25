"""Where the run-to-run non-determinism of the forward pass comes from (one B200, teacher = plain QSA on the kernel).

  A  two identical forwards: relative difference of the output of every decoder layer (rms and per-token median)
  B  every module of the model is re-run twice on the very input it has just received (inside its forward hook):
     the modules whose output is not bit-identical, innermost ones only, grouped by class
  C  A again under torch.use_deterministic_algorithms / cudnn.deterministic (warnings name the offending ops)

  python experiments/det_probe.py runs/long/det.json [T ...]
"""
import json
import os
import sys
import warnings

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
from flashnext.loader import NGramTable, load  # noqa: E402
from hybrid_attn import HybridConfig  # noqa: E402
from hybrid_attn.kernel_layer import KernelAttention  # noqa: E402

out_path = sys.argv[1]
Ts = [int(x) for x in sys.argv[2:]] or [32768]
model, tok, info = load(gpus=(0,))
dev = model.get_input_embeddings().weight.device
for m in model.modules():
    if isinstance(m, NGramTable):
        a, b = int(m.offsets.min()), int(m.offsets.max()) + m.rows_per_shard * m.dim
        m.mm, m.offsets = np.array(m.mm[a:b]), m.offsets - a
layers = model.model.language_model.layers
qsa = [i for i, l in enumerate(layers) if hasattr(l, "self_attn")]
for i in qsa:
    layers[i].self_attn = KernelAttention(layers[i].self_attn, HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0))
with open("runs/speed/text.bin", "rb") as fh:
    all_ids = tok(fh.read().decode("utf-8", errors="ignore"), add_special_tokens=False).input_ids
names = {m: n for n, m in model.named_modules()}
res = {}


def tensors(o):
    if torch.is_tensor(o):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from tensors(v)
    elif isinstance(o, (tuple, list)):
        for v in o:
            yield from tensors(v)


def diff(a, b):
    """-> bit-identical, relative rms difference (over all tensors of the two outputs)."""
    eq, num, den = True, 0.0, 0.0
    for x, y in zip(tensors(a), tensors(b)):
        if x.shape != y.shape:
            return False, float("inf")
        if not torch.equal(x, y):
            eq = False
            xf, yf = x.float().nan_to_num(0, 0, 0), y.float().nan_to_num(0, 0, 0)
            num += (xf - yf).square().sum().item()
            den += xf.square().sum().item()
    return eq, (num / den) ** 0.5 if den else 0.0


@torch.no_grad()
def run(ids, hook_layers=None):
    hs = []
    if hook_layers is not None:
        for i, l in enumerate(layers):
            hs.append(l.register_forward_hook(lambda m, a, o, i=i: hook_layers(i, next(tensors(o))[0])))
    try:
        return model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    finally:
        for h in hs:
            h.remove()


def stage_a(ids):
    keep, div = {}, {}

    def first(i, h):
        keep[i] = h.clone()

    def second(i, h):
        d = (h.float() - keep[i].float()).square().sum(-1).sqrt() / keep[i].float().square().sum(-1).sqrt()
        div[i] = {"rms": ((h.float() - keep[i].float()).square().sum() / keep[i].float().square().sum()).sqrt().item(),
                  "median_tok": d.median().item(), "equal": bool(torch.equal(h, keep.pop(i)))}

    h1 = run(ids, first)
    h2 = run(ids, second)
    eq, rel = diff(h1, h2)
    return {"final_equal": eq, "final_rel": rel, "layers": div}


def stage_b(ids):
    rec, busy = {}, [False]

    def hook(m, args, kwargs, out):
        if busy[0]:
            return
        busy[0] = True
        try:
            o1 = m.forward(*args, **kwargs)
            o2 = m.forward(*args, **kwargs)
            e1, r1 = diff(out, o1)
            e2, r2 = diff(o1, o2)
            rec[names[m]] = {"cls": type(m).__name__, "equal": e1 and e2, "rel": max(r1, r2)}
        except Exception as e:  # noqa: BLE001
            rec[names[m]] = {"cls": type(m).__name__, "error": repr(e)[:200]}
        finally:
            busy[0] = False

    hs = [m.register_forward_hook(hook, with_kwargs=True) for m in names]
    try:
        run(ids)
    finally:
        for h in hs:
            h.remove()
    bad = {n: r for n, r in rec.items() if not r.get("equal", True)}
    inner = {n: r for n, r in bad.items() if not any(o != n and o.startswith(n + ".") for o in bad)}
    by_cls = {}
    for n, r in inner.items():
        c = by_cls.setdefault(r["cls"], {"n_bad": 0, "rel": [], "examples": []})
        c["n_bad"] += 1
        c["rel"].append(r["rel"])
        c["examples"].append(n)
    total = {}
    for r in rec.values():
        total[r["cls"]] = total.get(r["cls"], 0) + 1
    for c, v in by_cls.items():
        v.update(n_called=total[c], rel_mean=sum(v["rel"]) / len(v["rel"]), rel_max=max(v["rel"]), examples=v["examples"][:4])
        del v["rel"]
    return {"modules_called": len(rec), "not_identical": len(bad), "innermost_by_class": by_cls,
            "errors": {n: r["error"] for n, r in rec.items() if "error" in r},
            "classes_all_identical": sorted(c for c in total if c not in {r["cls"] for r in bad.values()})}


for T in Ts:
    ids = torch.tensor(all_ids[:T], device=dev)[None]
    r = res[T] = {}
    run(ids)                                               # warm-up
    r["A_default"] = stage_a(ids)
    print(T, "A", json.dumps({k: v for k, v in r["A_default"].items() if k != "layers"}),
          {i: round(v["rms"], 5) for i, v in r["A_default"]["layers"].items()}, flush=True)
    r["B_modules"] = stage_b(ids)
    print(T, "B", json.dumps(r["B_modules"], indent=1), flush=True)
    json.dump(res, open(out_path, "w"), indent=1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r["C_deterministic_flags"] = stage_a(ids)
        r["C_warnings"] = sorted({str(x.message)[:200] for x in w})
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    print(T, "C", json.dumps({k: v for k, v in r["C_deterministic_flags"].items() if k != "layers"}),
          {i: round(v["rms"], 5) for i, v in r["C_deterministic_flags"]["layers"].items()}, r["C_warnings"], flush=True)
    json.dump(res, open(out_path, "w"), indent=1)
print("done", flush=True)
