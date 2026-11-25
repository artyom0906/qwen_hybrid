"""hybrid_attn.fast_moe on the real model: cost split of the stock expert step, correctness, before / after timings,
expert usage (LRU simulation).  One model load.

  python experiments/moe_bench.py --out runs/long/moe_bench.json [--P 4096] [--steps 64] [--usage-steps 3000]

  A  stock: decode step ms (unsynchronised), per-module ms (synchronised hooks on mlp and its children), captured
     mlp inputs / routing of the first --cap steps, final hidden states and top-1 of --steps teacher-forced steps
  B  inside the stock experts.forward (T = 1): every sub-step synchronised, on the captured inputs; whole
     experts.forward for the 48 layers chained without synchronisation: stock / kernel / bf16 cache of unpacked
     experts with every lookup a hit (design b)
  C  correctness: experts and mlp output, kernel vs stock, per captured (layer, step)
  D  end to end: teacher-forced hidden states / top-1, free-running greedy tokens (stock twice, kernel twice)
  E  decode step ms and per-module ms with the kernel
  F  routing of --usage-steps decode steps on the book and on code -> LRU miss rates for several cache sizes
"""
import argparse
import collections
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--book", default="runs/long/book.txt")
ap.add_argument("--P", type=int, default=4096)
ap.add_argument("--steps", type=int, default=64)
ap.add_argument("--cap", type=int, default=8)
ap.add_argument("--gen", type=int, default=128)
ap.add_argument("--usage-steps", type=int, default=3000)
ap.add_argument("--k-raw", type=int, default=64)
ap.add_argument("--gpus", type=int, nargs="+", default=[0])
ap.add_argument("--no-kernel", action="store_true", help="attention: torch path instead of the B200 kernel")
ap.add_argument("--cache-gb", type=float, default=0.0)
ap.add_argument("--keep-ngram-mmap", action="store_true")
ap.add_argument("--skip-b", action="store_true", help="no bf16-cache alternative (needs ~7 GB of free VRAM)")
ap.add_argument("--mt", type=int, nargs="*", default=[2, 4, 8, 16, 32, 64])
args = ap.parse_args()

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
from flashnext.loader import NGramTable, load  # noqa: E402
from hybrid_attn import HybridConfig, fast_moe  # noqa: E402
from hybrid_attn.decode import DecodeAttention, Decoder  # noqa: E402

model, tok, info = load(gpus=tuple(args.gpus))
dev = model.get_input_embeddings().weight.device
if not args.keep_ngram_mmap:
    for m in model.modules():
        if isinstance(m, NGramTable):
            a, b = int(m.offsets.min()), int(m.offsets.max()) + m.rows_per_shard * m.dim
            m.mm, m.offsets = np.array(m.mm[a:b]), m.offsets - a
lm = model.model.language_model
layers = lm.layers
NL = len(layers)
qsa = [i for i, l in enumerate(layers) if hasattr(l, "self_attn")]
cfg = HybridConfig(top_blocks=512, k_raw=args.k_raw, window=128, sink=4)
for i in qsa:
    layers[i].self_attn = DecodeAttention(layers[i].self_attn, cfg, kernel=not args.no_kernel)
with open(args.book, encoding="utf-8-sig") as fh:
    book = tok(fh.read()[:2_000_000], add_special_tokens=False).input_ids
code_txt = "".join(f"\n\n# ===== file: {os.path.basename(f)} =====\n" + open(f).read()
                   for f in sorted(glob.glob(os.path.join(ROOT, "hybrid_attn", "*.py"))
                                   + glob.glob(os.path.join(ROOT, "experiments", "*.py"))))
code = tok(code_txt, add_special_tokens=False).input_ids
D = Decoder(model)
ex0 = layers[0].mlp.experts
H, I, E = ex0.hidden_dim, ex0.intermediate_dim, ex0.num_experts
res = {"args": vars(args), "info": {k: v for k, v in info.items() if k != "snapshot"},
       "gpu": [torch.cuda.get_device_name(g) for g in args.gpus], "H": H, "I": I, "E": E,
       "expert_bytes_packed": ex0.blob.shape[1], "expert_bytes_bf16": 3 * H * I * 2,
       "mem_after_load_gib": [torch.cuda.memory_allocated(g) / 2 ** 30 for g in args.gpus],
       "packed_experts_gib": sum(l.mlp.experts.nbytes() for l in layers) / 2 ** 30,
       "packed_on_gpu_gib": sum(l.mlp.experts.nbytes() for l in layers if l.mlp.experts.blob.is_cuda) / 2 ** 30}
res["dense_gib"] = sum(res["mem_after_load_gib"]) - res["packed_on_gpu_gib"]
print({k: res[k] for k in ("gpu", "mem_after_load_gib", "packed_experts_gib", "packed_on_gpu_gib", "dense_gib")}, flush=True)


def save():
    json.dump(res, open(args.out, "w"), indent=1)


def sync():
    for g in args.gpus:
        torch.cuda.synchronize(g)


def tf_run(x, P, n, warm=4):
    """Prefill P, `warm` + n teacher-forced steps -> (hidden (n, H) float cpu, top1 (n,), ms per step)."""
    D.prefill(x[:, :P])
    hs, top = [], []
    for t in range(P, P + warm):
        D.logits(D.feed(x[:, t:t + 1])[:, -1]).argmax(-1)
    sync(); t0 = time.perf_counter()
    for t in range(P + warm, P + warm + n):
        h = D.feed(x[:, t:t + 1])[:, -1]
        hs.append(h)
        top.append(D.logits(h).argmax(-1))
    sync(); ms = (time.perf_counter() - t0) / n * 1e3
    return torch.cat(hs).float().cpu(), torch.cat(top).cpu(), ms


def module_ms(x, P, n):
    """Synchronised time per token in mlp and its children, summed over the layers (continues the current context)."""
    acc, hooks = collections.defaultdict(float), []

    def add(mod, name):
        st = []

        def pre(m, a):
            sync(); st.append(time.perf_counter())

        def post(m, a, o):
            sync(); acc[name] += time.perf_counter() - st.pop()
        hooks.append(mod.register_forward_pre_hook(pre))
        hooks.append(mod.register_forward_hook(post))
    for l in layers:
        add(l.mlp, "mlp")
        for n_, c in l.mlp.named_children():
            add(c, "mlp." + n_)
    sync(); t0 = time.perf_counter()
    for t in range(D.n, D.n + n):
        D.logits(D.feed(x[:, t:t + 1])[:, -1]).argmax(-1)
    sync(); tot = (time.perf_counter() - t0) / n * 1e3
    for h in hooks:
        h.remove()
    r = {k: v / n * 1e3 for k, v in sorted(acc.items(), key=lambda kv: -kv[1])}
    r["instrumented_step"] = tot
    return r


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


# ------------------------------------------------------------------ A: stock
x = torch.tensor(book[1000:1000 + args.P + 2 * args.steps + 64], device=dev)[None]
CAP = []          # per captured step: list over layers of (mlp input, mlp output, idx, wts)
cur = {}


def cap_hooks():
    hs = []
    for li, l in enumerate(layers):
        def gate_post(m, a, o, li=li):
            cur.setdefault(li, {})["idx"], cur[li]["w"] = o[2].clone(), o[1].clone()

        def mlp_post(m, a, o, li=li):
            cur[li]["x"], cur[li]["y"] = a[0].clone(), o.clone()
        hs.append(l.mlp.gate.register_forward_hook(gate_post))
        hs.append(l.mlp.register_forward_hook(mlp_post))
    return hs


with torch.no_grad():
    h_stock, top_stock, ms0 = tf_run(x, args.P, args.steps)
    h_stock2, top_stock2, ms0b = tf_run(x, args.P, args.steps)
    res["stock"] = {"step_ms": [ms0, ms0b], "rerun_hidden_rel": rel(h_stock2, h_stock),
                    "rerun_top1_agree": (top_stock == top_stock2).float().mean().item(),
                    "top1_vs_text": (top_stock == x[0, args.P + 5:args.P + 5 + args.steps].cpu()).float().mean().item()}
    res["stock"]["module_ms"] = module_ms(x, args.P, 24)
    hooks = cap_hooks()
    for t in range(D.n, D.n + args.cap):
        cur.clear()
        D.feed(x[:, t:t + 1])
        CAP.append([dict(cur[li]) for li in range(NL)])
    for h in hooks:
        h.remove()
print("A stock", json.dumps(res["stock"]), flush=True)
save()

# ------------------------------------------------------------------ B: inside stock experts.forward
stock_ex = [l.mlp.experts for l in layers]


def split_once(ex, xin, idx, w, acc):
    c, dt = ex._cuts, xin.dtype
    n = idx.shape[1]
    t = [0.0]

    def tick(name):
        sync()
        now = time.perf_counter()
        acc[name] += now - t[0]
        t[0] = now
    sync(); t[0] = time.perf_counter()
    if ex.blob.device == xin.device:
        raw = ex.blob[idx[0]]
    else:
        raw = torch.empty(n, c[4], dtype=torch.uint8, device=xin.device)
        for j, e in enumerate(idx[0].tolist()):
            raw[j].copy_(ex.blob[e], non_blocking=True)
    tick("1 fetch packed (index / RAM copy)")
    pair, fp8 = ex._lut(xin.device)
    codes, scale = raw[:, c[0]:c[1]].view(n, 2 * I, H // 2), raw[:, c[1]:c[2]].view(n, 2 * I, H // 16)
    ci = codes.int(); tick("2a gate_up codes.int()")
    wv = pair[ci].view(n, 2 * I, H // 16, 16); tick("2b gate_up LUT index")
    s = fp8[scale.int()] * ex.gu_s2[idx[0]].unsqueeze(-1); tick("2c gate_up scales")
    gu = (wv * s.unsqueeze(-1)).view(n, 2 * I, H); tick("2d gate_up mul")
    gu = gu.to(dt); tick("2e gate_up to bf16")
    del ci, wv
    dn = ex._dequant(raw[:, c[2]:c[3]].view(n, H, I // 2), raw[:, c[3]:c[4]].view(n, H, I // 16), ex.dn_s2[idx[0]], dt)
    tick("3 down dequant (all)")
    g, u = torch.matmul(gu, xin[0]).chunk(2, dim=-1); tick("4 gate_up matmul")
    y = torch.bmm(dn, (ex.act_fn(g) * u).unsqueeze(-1)).squeeze(-1); tick("5 act + down bmm")
    out = (y * w[0].to(dt).unsqueeze(-1)).sum(0, keepdim=True); tick("6 weighted sum")
    return out


def chain(fn, reps=3):
    """ms per token of fn(layer, x, idx, w) over the captured steps, 48 layers chained, one sync at the end."""
    best = 1e9
    for _ in range(reps):
        sync(); t0 = time.perf_counter()
        for step in CAP:
            for li, c in enumerate(step):
                fn(li, c["x"].view(-1, H), c["idx"], c["w"])
        sync()
        best = min(best, (time.perf_counter() - t0) / len(CAP) * 1e3)
    return best


def chain_synced(fn):
    sync(); t0 = time.perf_counter()
    for step in CAP:
        for li, c in enumerate(step):
            fn(li, c["x"].view(-1, H), c["idx"], c["w"])
            sync()
    return (time.perf_counter() - t0) / len(CAP) * 1e3


with torch.no_grad():
    acc = collections.defaultdict(float)
    for rep in range(2):
        if rep == 1:
            acc.clear()
        for step in CAP:
            for li, c in enumerate(step):
                split_once(stock_ex[li], c["x"].view(-1, H), c["idx"], c["w"], acc)
    res["stock_split_ms_per_token"] = {k: v / len(CAP) * 1e3 for k, v in sorted(acc.items())}
    res["stock_split_ms_per_token"]["sum"] = sum(acc.values()) / len(CAP) * 1e3
    res["experts_ms_per_token"] = {"stock_chained": chain(lambda li, a, b, c: stock_ex[li](a, b, c)),
                                   "stock_synced": chain_synced(lambda li, a, b, c: stock_ex[li](a, b, c))}
    if not args.skip_b:
        # design (b): unpacked bf16 experts already on the GPU, every lookup a hit
        sub = list(range(0, NL, 6))
        caches = {}
        for li in sub:
            ids = torch.unique(torch.cat([s[li]["idx"].reshape(-1) for s in CAP]))
            gu, dn = stock_ex[li].weights(ids, dev, torch.bfloat16)
            lut = torch.full((E,), -1, dtype=torch.long, device=dev)
            lut[ids] = torch.arange(len(ids), device=dev)
            caches[li] = (gu, dn, lut)
        act = ex0.act_fn

        def b_gather(li, xin, idx, w):
            gu, dn, lut = caches[li]
            sl = lut[idx[0]]
            g, u = torch.matmul(gu[sl], xin[0]).chunk(2, dim=-1)
            y = torch.bmm(dn[sl], (act(g) * u).unsqueeze(-1)).squeeze(-1)
            return (y * w[0].unsqueeze(-1)).sum(0, keepdim=True)

        def b_loop(li, xin, idx, w):          # needs the ids on the host (one sync per layer), no 98 MB gather
            gu, dn, lut = caches[li]
            out = None
            for k, s in enumerate(lut[idx[0]].tolist()):
                g, u = torch.mv(gu[s], xin[0]).chunk(2)
                y = torch.mv(dn[s], act(g) * u) * w[0, k]
                out = y if out is None else out + y
            return out[None]

        def sub_chain(fn):
            best = 1e9
            for _ in range(3):
                sync(); t0 = time.perf_counter()
                for step in CAP:
                    for li in sub:
                        c = step[li]
                        fn(li, c["x"].view(-1, H), c["idx"], c["w"])
                sync()
                best = min(best, (time.perf_counter() - t0) / len(CAP) / len(sub) * NL * 1e3)
            return best
        res["experts_ms_per_token"]["b_cache_hit_gather_bmm"] = sub_chain(b_gather)
        res["experts_ms_per_token"]["b_cache_hit_loop_mv"] = sub_chain(b_loop)
        res["experts_ms_per_token"]["stock_chained_same_layers"] = sub_chain(lambda li, a, b, c: stock_ex[li](a, b, c))
        res["b_rel_vs_stock"] = max(rel(b_gather(li, c["x"].view(-1, H), c["idx"], c["w"]),
                                        stock_ex[li](c["x"].view(-1, H), c["idx"], c["w"])) for li in sub for c in [CAP[0][li]])
        del caches
        torch.cuda.empty_cache()
print("B split", json.dumps(res["stock_split_ms_per_token"], indent=1), flush=True)
save()

# ------------------------------------------------------------------ C: correctness of the kernel, per layer
fast = fast_moe.install(model, cache_gb=args.cache_gb, verbose=True)
fast_ex = [l.mlp.experts for l in layers]
with torch.no_grad():
    e_rel, m_rel, e_neq, m_neq, stock_rep = [], [], [], [], []
    for step in CAP:
        for li, c in enumerate(step):
            xin = c["x"].view(-1, H)
            a, b = stock_ex[li](xin, c["idx"], c["w"]), fast_ex[li](xin, c["idx"], c["w"])
            e_rel.append(rel(b, a)); e_neq.append((a.view(torch.int16) != b.view(torch.int16)).float().mean().item())
            fast_moe.set_enabled(model, False)
            ms_ = layers[li].mlp(c["x"])
            fast_moe.set_enabled(model, True)
            mf_ = layers[li].mlp(c["x"])
            m_rel.append(rel(mf_, ms_)); m_neq.append((ms_.view(torch.int16) != mf_.view(torch.int16)).float().mean().item())
            stock_rep.append(rel(ms_, c["y"]))
    e_rel, m_rel = np.array(e_rel).reshape(len(CAP), NL), np.array(m_rel).reshape(len(CAP), NL)
    res["correct"] = {
        "experts_rel": {"mean": float(e_rel.mean()), "median": float(np.median(e_rel)), "max": float(e_rel.max()),
                        "per_layer_max": e_rel.max(0).tolist()},
        "mlp_rel": {"mean": float(m_rel.mean()), "median": float(np.median(m_rel)), "max": float(m_rel.max()),
                    "per_layer_max": m_rel.max(0).tolist()},
        "experts_elements_not_bit_equal": float(np.mean(e_neq)), "mlp_elements_not_bit_equal": float(np.mean(m_neq)),
        "stock_replay_vs_captured_mlp_rel_max": float(np.max(stock_rep))}
    res["experts_ms_per_token"]["kernel_chained"] = chain(lambda li, a, b, c: fast_ex[li](a, b, c), reps=5)
    res["experts_ms_per_token"]["kernel_synced"] = chain_synced(lambda li, a, b, c: fast_ex[li](a, b, c))
    # multi-token calls: T tokens of one layer at once, kernel vs stock (stock uses its many-token path)
    mt = {}
    for T in args.mt:
        li = NL // 2
        xin = torch.cat([CAP[s % len(CAP)][(li + s // len(CAP)) % NL]["x"].view(-1, H) for s in range(T)])
        _, wts, idx = layers[li].mlp.gate(xin)
        for m in fast_ex:
            m.max_tokens = 64
        a, b = stock_ex[li](xin, idx, wts), fast_ex[li](xin, idx, wts)
        tm = {}
        for name, f in (("stock", stock_ex[li]), ("kernel", fast_ex[li])):
            sync(); t0 = time.perf_counter()
            for _ in range(10):
                f(xin, idx, wts)
            sync(); tm[name] = (time.perf_counter() - t0) / 10 * 1e3
        mt[T] = {"rel": rel(b, a), "stock_ms": tm["stock"], "kernel_ms": tm["kernel"]}
        for m in fast_ex:
            m.max_tokens = 16
    res["multi_token"] = mt
print("C correct", json.dumps({k: v for k, v in res["correct"].items()}, indent=1)[:1500], flush=True)
print("experts ms / token", json.dumps(res["experts_ms_per_token"], indent=1), "\nmulti", json.dumps(mt), flush=True)
save()

# ------------------------------------------------------------------ D / E: end to end
with torch.no_grad():
    h_fast, top_fast, ms1 = tf_run(x, args.P, args.steps)
    mod_fast = module_ms(x, args.P, 24)
    h_fast2, top_fast2, ms1b = tf_run(x, args.P, args.steps)
    fast_moe.set_enabled(model, False)
    _, _, ms0c = tf_run(x, args.P, args.steps)
    fast_moe.set_enabled(model, True)
    _, _, ms1c = tf_run(x, args.P, args.steps)
    per_step = ((h_fast - h_stock).norm(dim=-1) / h_stock.norm(dim=-1))
    res["fast"] = {"step_ms": [ms1, ms1b, ms1c], "stock_step_ms_wrapper_disabled": ms0c, "module_ms": mod_fast,
                   "tf_hidden_rel": {"mean": per_step.mean().item(), "max": per_step.max().item(),
                                     "first8": per_step[:8].tolist(), "last8": per_step[-8:].tolist()},
                   "tf_top1_agree": (top_fast == top_stock).float().mean().item(),
                   "tf_top1_mismatch_steps": (top_fast != top_stock).nonzero().flatten().tolist(),
                   "rerun_hidden_rel": rel(h_fast2, h_fast), "stats": fast_moe.stats(model)}
    print("D/E fast", json.dumps(res["fast"]), flush=True)
    save()
    gens = {}
    for name, on in (("stock", False), ("fast", True), ("stock2", False), ("fast2", True)):
        fast_moe.set_enabled(model, on)
        sync(); t0 = time.perf_counter()
        gens[name] = D.generate(x[:, :args.P], args.gen)[0].cpu()
        sync(); res.setdefault("gen_s", {})[name] = time.perf_counter() - t0
    fast_moe.set_enabled(model, True)

    def first_div(a, b):
        ne = (a != b).nonzero().flatten()
        return int(ne[0]) if len(ne) else -1
    res["greedy"] = {"n": args.gen, "first_divergence_fast_vs_stock": first_div(gens["fast"], gens["stock"]),
                     "first_divergence_stock_vs_stock2": first_div(gens["stock"], gens["stock2"]),
                     "first_divergence_fast_vs_fast2": first_div(gens["fast"], gens["fast2"]),
                     "equal_tokens_fast_vs_stock": (gens["fast"] == gens["stock"]).float().mean().item(),
                     "first_divergence_fast2_vs_stock": first_div(gens["fast2"], gens["stock"]),
                     "first_divergence_fast2_vs_stock2": first_div(gens["fast2"], gens["stock2"]),
                     "tokens": {k: v.tolist() for k, v in gens.items()},
                     "text_stock": tok.decode(gens["stock"]), "text_fast": tok.decode(gens["fast"])}
print("greedy", json.dumps({k: v for k, v in res["greedy"].items() if k != "tokens"}, ensure_ascii=False)[:1200], flush=True)
save()


# ------------------------------------------------------------------ G: how far is vLLM's W4A4 arithmetic (emulated)
# vLLM's NVFP4 MoE backends quantise the expert INPUTS to FP4 as well (checkpoint: input_activations num_bits 4,
# static per-expert input_scale); flashnext keeps bf16 activations.  Emulation after vllm ... nvfp4_emulation_utils
# .ref_nvfp4_quant_dequant: block scale = fp8(global * max|x| / 6), value rounded to the E2M1 grid.
try:
    from flashnext.loader import Shards, snapshot_dir
    sh = Shards(snapshot_dir())
    GRID = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=dev)

    def qdq(v, gscale):                       # v (n, D) float32, gscale (n, 1)
        n, Dm = v.shape
        b = v.view(n, Dm // 16, 16)
        sc = (gscale[:, :, None] * b.abs().amax(-1, keepdim=True) / 6.0).clamp(max=448)
        sc = sc.to(torch.float8_e4m3fn).float()
        out_scale = torch.where(sc > 0, gscale[:, :, None] / sc, torch.zeros_like(sc))
        z = (b * out_scale).clamp(-6, 6)
        q = GRID[(z.abs()[..., None] - GRID).abs().argmin(-1)] * z.sign()
        return (q * torch.where(sc > 0, sc / gscale[:, :, None], torch.zeros_like(sc))).view(n, Dm)

    a4 = {"layers": [], "experts_rel_w4a4_vs_w4a16": [], "mlp_rel_w4a4_vs_w4a16": [], "input_scale_gate_eq_up": True}
    with torch.no_grad():
        for li in range(0, NL, 4):
            p_ = f"model.language_model.layers.{li}.mlp.experts."
            for c in (CAP[0][li], CAP[-1][li]):
                xin, idx, w = c["x"].view(-1, H), c["idx"], c["w"]
                ids = idx[0].tolist()
                s13 = torch.tensor([float(sh.np(f"{p_}{e}.gate_proj.input_scale")) for e in ids], device=dev)[:, None]
                s13u = torch.tensor([float(sh.np(f"{p_}{e}.up_proj.input_scale")) for e in ids], device=dev)[:, None]
                s2 = torch.tensor([float(sh.np(f"{p_}{e}.down_proj.input_scale")) for e in ids], device=dev)[:, None]
                a4["input_scale_gate_eq_up"] &= bool((s13 == s13u).all())
                gu, dn = stock_ex[li].weights(idx[0], dev, torch.float32)
                xf = xin.float().expand(len(ids), -1)

                def run(quant):
                    xi = qdq(xf, 1.0 / s13) if quant else xf
                    g_, u_ = torch.bmm(gu, xi.unsqueeze(-1)).squeeze(-1).chunk(2, dim=-1)
                    a_ = torch.nn.functional.silu(g_) * u_
                    a_ = qdq(a_, 1.0 / s2) if quant else a_
                    y_ = torch.bmm(dn, a_.unsqueeze(-1)).squeeze(-1)
                    return (y_ * w[0].float().unsqueeze(-1)).sum(0, keepdim=True)
                y16, y4 = run(False), run(True)
                ref = stock_ex[li](xin, idx, w)
                shared = c["y"].view(-1, H).float() - ref.float()
                a4["layers"].append(li)
                a4["experts_rel_w4a4_vs_w4a16"].append(rel(y4, y16))
                a4["mlp_rel_w4a4_vs_w4a16"].append(rel(y4 + shared, y16 + shared))
                a4.setdefault("fp32_emul_vs_stock_rel", []).append(rel(y16, ref))
                del gu, dn
    res["w4a4_emulation"] = a4
    print("G w4a4", json.dumps(a4), flush=True)
    save()
except Exception as ex_:                      # informational only
    import traceback
    traceback.print_exc()
    res["w4a4_emulation"] = {"error": repr(ex_)}
    save()

# ------------------------------------------------------------------ F: expert usage over real decode steps
if args.usage_steps:
    traces = {}
    for name, ids in (("book", book[20000:]), ("code", code)):
        n = min(args.usage_steps, len(ids) - 1024 - 8)
        xs = torch.tensor(ids[:1024 + n], device=dev)[None]
        rec = [[] for _ in range(NL)]
        hooks = [l.mlp.gate.register_forward_hook(lambda m, a, o, li=li: rec[li].append(o[2])) for li, l in enumerate(layers)]
        with torch.no_grad():
            D.prefill(xs[:, :1024])
            for r in rec:
                r.clear()
            sync(); t0 = time.perf_counter()
            for t in range(1024, 1024 + n):
                D.feed(xs[:, t:t + 1])
            sync(); el = time.perf_counter() - t0
        for h in hooks:
            h.remove()
        tr = torch.stack([torch.cat(r) for r in rec], 1).cpu().numpy().astype(np.int16)     # (n, NL, K)
        traces[name] = tr
        np.save(args.out.replace(".json", f"_trace_{name}.npy"), tr)
        res.setdefault("usage", {})[name] = {"steps": n, "ms_per_step": el / n * 1e3}
        print("usage trace", name, tr.shape, f"{el / n * 1e3:.1f} ms / step", flush=True)

    def lru(tr, cap, layer_set):
        od, miss, tot, warm_miss = collections.OrderedDict(), 0, 0, 0
        n = tr.shape[0]
        for t in range(n):
            for li in layer_set:
                for e in tr[t, li].tolist():
                    k = li * 1024 + e
                    if k in od:
                        od.move_to_end(k)
                    else:
                        if t >= n // 4:
                            miss += 1
                        od[k] = 1
                        if len(od) > cap:
                            od.popitem(last=False)
                    if t >= n // 4:
                        tot += 1
        return miss / max(tot, 1)
    pk, bf = res["expert_bytes_packed"], res["expert_bytes_bf16"]
    for name, tr in traces.items():
        u = res["usage"][name]
        u["distinct_experts_used"] = int(len(np.unique(tr.astype(np.int64) + np.arange(NL)[None, :, None] * 1024)))
        u["lru_all_layers"] = {}
        for frac in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
            cap = int(frac * NL * E)
            mr = lru(tr, cap, range(NL))
            u["lru_all_layers"][str(frac)] = {"experts": cap, "packed_gib": cap * pk / 2 ** 30, "bf16_gib": cap * bf / 2 ** 30,
                                              "miss_rate": mr, "misses_per_token": mr * NL * tr.shape[2]}
        print("usage", name, json.dumps(u), flush=True)
    save()
print("done", flush=True)
