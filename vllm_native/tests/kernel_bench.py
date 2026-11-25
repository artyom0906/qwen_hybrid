"""Device time of every piece of the decode step, one at a time: 300 launches back to back, one synchronise.

    python tests/kernel_bench.py          (B200: also vLLM's cooperative_topk and the nv launcher)
"""
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import hfa_native  # noqa: E402,F401
from hybrid_attn.core import HybridConfig  # noqa: E402

from hfa_native import cache as C  # noqa: E402
from hfa_native import fused as FZ  # noqa: E402
from hfa_native.hub import load_backend  # noqa: E402

dev = torch.device("cuda:0")
H, HKV, D, HI, DI = 24, 2, 256, 4, 128
bf = torch.bfloat16
F = FZ.Fused(dev)
backend, kname = load_backend("auto", dev)
try:
    import vllm._custom_ops  # noqa: F401
    has_coop = hasattr(torch.ops._C, "cooperative_topk") and torch.cuda.get_device_capability(0)[0] in (9, 10)
except Exception:  # noqa: BLE001
    has_coop = False
g = torch.Generator(device=dev).manual_seed(0)
rn = lambda *s: torch.randn(*s, generator=g, device=dev)  # noqa: E731
i32, i64, f32 = F.i32, F.i64, F.f32
N = 300


def bench(fn):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(N):
        fn()
    host = (time.perf_counter() - t) / N * 1e6
    torch.cuda.synchronize()
    return round((time.perf_counter() - t) / N * 1e6, 1), round(host, 1)


res = {"device": torch.cuda.get_device_name(0), "kernel": kname, "columns": "us per call (300 back to back), host us"}
st = F.stream()
for nb in (1500, 32768, 131072):
    KB = rn(nb, DI)
    qi = rn(1, HI, DI)
    sc = torch.full((1, (nb + 3) // 4 * 4), -math.inf, device=dev)
    top = torch.empty(1, 512, dtype=torch.int32, device=dev)
    ln = torch.zeros(1, dtype=torch.int32, device=dev)
    tm = dict(top=top)
    r = {}
    r["scores"] = bench(lambda: F._launch(st, F.cfg(-(-nb // 16), 128), F.k_scores, KB.data_ptr(), qi.data_ptr(), sc.data_ptr(),
                                          i32(0), i32(nb), i32(HI), i32(DI), 0, i32(0), 0))
    r["scores_torch"] = bench(lambda: torch.sum(torch.relu(KB @ qi[0].T), 1, out=sc[0, :nb]))
    r["topk_radix"] = bench(lambda: FZ.topk_row(F, st, tm, sc, 0, nb, 512))
    r["topk_torch"] = bench(lambda: sc[0, :nb].topk(512).indices)
    if has_coop:
        ws = torch.empty(1 << 20, dtype=torch.uint8, device=dev)
        ln.fill_(nb)
        w = sc.shape[1]

        def coop():
            top.fill_(-1)
            torch.ops._C.cooperative_topk(sc, ln, top, ws, 512, w)
        r["topk_coop"] = bench(coop)
    FZ.topk_row(F, st, tm, sc, 0, nb, 512)
    for name, cfg in (("plain", HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0)),
                      ("hybrid", HybridConfig(top_blocks=512, k_raw=64, window=128, sink=4))):
        P = C.LayerParams(cfg=cfg, n_heads=H, n_kv=HKV, head_dim=D, scaling=D ** -0.5, k_ln_weight=torch.zeros(DI, device=dev),
                          k_ln_eps=1e-6, cos_sin_cache=torch.zeros(8, 64, device=dev))
        both = torch.full((1, P.split + (512 if P.nc else 8)), -1, dtype=torch.int32, device=dev)
        end = torch.zeros(1, dtype=torch.int32, device=dev)
        head = (both.data_ptr(), end.data_ptr(), i32(both.shape[1]), i32(P.split), i32(P.near), i32(cfg.sink), i32(4),
                i32(cfg.k_raw), i32(cfg.sink), i64(nb * 4), i32(3))
        for ranked in (0, 1):
            r[f"list_{name}_ranked{ranked}"] = bench(lambda: F._launch(
                st, F.cfg_list, F.k_list, *head, top.data_ptr(), i32(0), i32(0), i32(512), sc.data_ptr(), i32(ranked),
                i32(both.shape[1])))
    res[f"blocks_{nb}"] = r
    print(nb, json.dumps(r), flush=True)

# append (one token, a block completed every 4th) and the attention launch on a 131072-token table
n = 131072
for name, cfg in (("plain", HybridConfig(top_blocks=512, k_raw=512, window=0, sink=0)),
                  ("hybrid", HybridConfig(top_blocks=512, k_raw=64, window=128, sink=4))):
    f = torch.arange(1, 33, device=dev)[None] * torch.arange(1 << 18, device=dev)[:, None] * 1e-4
    kw = {}
    if kname == "nv":
        from hfa_native.nv_launch import NvLauncher

        kw["launcher"] = NvLauncher(H, HKV, D, dev)
    P = C.LayerParams(cfg=cfg, n_heads=H, n_kv=HKV, head_dim=D, scaling=D ** -0.5, k_ln_weight=torch.zeros(DI, device=dev),
                      k_ln_eps=1e-6, cos_sin_cache=torch.cat([f.cos(), f.sin()], -1),
                      cmp_bias=torch.full((H,), math.log(4.0), device=dev), overlap_bias=torch.full((2, HKV), -4.0, device=dev),
                      store_dtype=bf, backend=backend, fused=F, topk="radix", **kw)
    stt = C.LayerCache(n + 4096)
    for a in range(0, n, 8192):
        kk = (rn(8192, HKV, D) * 0.5).to(bf)
        C._append(P, stt, kk, kk, rn(8192, DI).to(bf), rn(8192, 4 * HKV))
    T = 1024
    x = dict(q=(rn(T, H, D) * 0.5).to(bf), k=(rn(T, HKV, D) * 0.5).to(bf), v=rn(T, HKV, D).to(bf), qi=rn(T, HI, DI),
             key=rn(T, DI).to(bf), clg=rn(T, 4 * HKV))
    out = torch.empty(T, H, D, dtype=torch.float32 if kname == "nv" else bf, device=dev)
    it = [0]

    def step():
        FZ.attend_one(P, stt, x["q"], x["k"], x["v"], x["qi"], x["key"], x["clg"], out, it[0] % T)
        it[0] += 1
    r = {"decode_step_total": bench(step)}
    tmf = P._tmpl["fused"]
    r["attention_launch"] = bench(lambda: C._launch(P, stt, x["q"][0:1], tmf["sel"], out[0:1]))
    res[f"{name}_131072"] = r
    print(name, json.dumps(r), flush=True)
    del stt
print(json.dumps(res))
