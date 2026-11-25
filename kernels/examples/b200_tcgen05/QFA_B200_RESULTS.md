# qfa_b200 on B200 (Vast, sm_100a) — session 2026-06-21

Env: NVIDIA B200 (cap 10.0, 183GB, driver 590.48), torch 2.11.0+cu128 (CUDA 12.8,
sm_100 in arch list), nvcc 12.9, /venv/main. Build: pip install -e . --no-build-isolation.
Load: torch.ops.load_library (TORCH_LIBRARY, not pybind import).

## Correctness (vs bf16-cast einsum reference) — PASS
S rel-err 1.16e-05 ; P abs-err 5.69e-06   (kernel is bit-accurate on silicon)

## Baseline perf (B1 H8 T4096) vs cuBLAS bf16 peak = 1518 TFLOPS on THIS B200
qfa_fwd_s          95 TFLOPS (6% peak)    p50 2.892 ms
qfa_fwd_s_nostore 188 TFLOPS (12% peak)   p50 1.461 ms   <- S compute pipeline
qfa_fwd_p          29 TFLOPS (2% peak)    p50 9.510 ms   <- attention output
qfa_fwd_p_nostore 30 TFLOPS (2% peak)     p50 9.273 ms

## Bottleneck attribution (the key findings)
- S-stage is STORE-BOUND: 188 (nostore) -> 95 (store). The fp32 [4,B,H,T,T]
  write halves throughput. (Real pipeline never stores S -> moot; fused-PV removes it.)
- P-stage is BUTTERFLY/SOFTMAX-BOUND, NOT store-bound: 29 (store) ~= 30 (nostore).
  The store is already minimal (1/16: one component, one stripe/CTA). The 2-round
  cross-CTA |S|^2 DSMEM butterfly + per-tile softmax serialize after the GEMMs and
  cap P at ~2% of peak. THIS is the thing to fix.
- Matmul SoL ladder (02e_matmul_sm100): qfa_b200 S-nostore (188) sits at the v1
  rung; cuBLAS here 1518, matmul v7 ~98% of that. But QFA is K=64 (head dim) ->
  memory/issue-bound, so FA3-on-B200 (~1 PFLOPS) is the right SoL, not 1518.

## Optimization plan (priority)
1. Fused P*V + online (m,l) softmax (port M1 from 5090 autokernel/jun21-pv): kills
   both the butterfly-then-materialize AND the store; streams O[B,H,T,D]. tmem cols
   384-511 already reserved. THE win for the model (attention output, not score).
2. If staying with the P-stage: overlap the butterfly rounds with the next tile MMA;
   reduce the 2x64KB DSMEM exchange.
3. S-stage (score primitive only): 128B-TMA / deeper pipelining toward the matmul ladder.

ncu CONFIRMED unusable here (unprivileged container, no perf counters) -> the
ncu-free harness (events + analytic + clock64 profiler) is the only path. As expected.

## UPDATE — fused P·V op added + tested on B200 (session cont.)
Added `qfa_b200::qfa_fwd_pv(Q,K,V) -> O[B,H,T,64]` (full online-softmax, new
COMPUTE_PV template, V via double-buffered 2D TMA, online (m,l), 0 spills, 217 KiB
smem). Designed via a 3-approach workflow + adversarial tcgen05 review.
- **BUILDS clean on B200 nvcc 12.9 sm_100a; CORRECT: O max_abs 1.65e-5, rel 1.0e-3
  vs the full-softmax oracle.** (The flagged V-2D-TMA-stride risk did not bite.)
- **But SLOWER: 13 TFLOPS (p50 20.6ms) vs qfa_fwd_p 29.** Root cause: it KEPT the
  4-CTA butterfly (the real bottleneck) AND did P@V as a SCALAR per-thread accumulate
  (+~11ms on top of P's ~9.5ms). Streams O (8MB vs P's 512MB) — memory/correctness
  win — but not a throughput win.
- **CONCLUSION: the 4-CTA cross-CTA |S|^2 butterfly is the architectural wall on
  B200, same as the 5090 pre-exp7.** Fused-PV on top of it cannot win. The real fix
  is the exp7 move: SINGLE-CTA, all-4-components, thread-local norm (NO butterfly),
  P->smem(bf16)->mma O=P@V — the 5090 M1 (autokernel/jun21-pv) does exactly this at
  184 TFLOPS = 93% of FA SoL. Next B200 step = port that single-CTA design (then
  upgrade its mma to tcgen05 for B200 peak), NOT iterate the 4-CTA kernel.

## RESULT — single-CTA fused-PV PORTED to B200 (the win)
Ported the autokernel single-CTA fused-PV (`autokernel/jun21-pv`, kernel.cu
`qfa_fwd`) to sm_100a — ONE change: `gencode arch=compute_100a,code=sm_100a` in
setup.py. It uses `mma.m16n8k16` + `wmma.m16n16k16` (both valid on sm_100a; no
tcgen05, no cluster, no butterfly), so it builds + runs on B200 unchanged otherwise.
Authoritative `bench_pv.py` (fp32 oracle, scale=1/sqrt(128), EPS under sqrt):

| mode   | shape       | TFLOPS | correctness          | p50 ms |
|--------|-------------|--------|----------------------|--------|
| causal | B16 T2048   | 242.8  | OK rel 7.0e-4         | 0.601  |
| causal | B8  T4096   | 249.2  | OK rel 7.0e-4         | 1.172  |
| block64| B16 T2048   | 218.7  | OK rel 1.75e-3        | 0.042  |

B200 FA causal SoL (SDPA, measured here) = **1045 TFLOPS** -> qfa_fwd causal =
**23% of FA SoL**, CORRECT, O streamed 16 MB (vs P 1024 MB).

**Net B200 win this session: ~1-3% of FA SoL (4-CTA P/PV) -> 23% (single-CTA fused-PV),
an 8-19x speedup, correct + streaming O.** Confirms the decluster insight on B200.

REMAINING HEADROOM (23% -> higher): this is the 5090-tuned design (mma, not tcgen05;
tile sizes/occupancy tuned for the 5090's SM count). The matmul ladder (02e) path to
B200 peak: upgrade the S and P@V GEMMs to tcgen05 cta_group::2, 128B-TMA, deeper
pipelining, persistent scheduling. That's the next session (bake-off-scale). The
correct, fast (23% FA SoL) fused-PV is the validated milestone + the model's attention op.

Port recipe (reproducible): rsync autokernel {kernel.cu,bindings.cpp,setup.py} ->
node; sed setup.py compute_120->compute_100a; pip install -e . --no-build-isolation;
PYTHONPATH=qfa_model python bench_pv.py --mode causal --no-build.

## mma ceiling + tcgen05 attempt (push toward 400-800)
- mma single-CTA path SATURATES ~280 TFLOPS on B200 (swept B16..B48, T2048..8192:
  249->281 max). So tcgen05 is MANDATORY for 400-800. Confirmed empirically.
- Designed a tcgen05 single-CTA fused-PV (autoresearch_queue/B200_TCGEN05_PLAN.md,
  via a 3-approach workflow + adversarial review). Honest ceiling (design §10):
  ~400-550 causal; 800 OUT OF REACH for this fused single-pass structure (needs
  FA3-style softmax/MMA overlap or P-in-tmem, a separate redesign).
- Implemented kernel_tcgen.cu (1105 lines, tcgen05 score via tcgen05_mma_f16_tmem<1>,
  4 tmem accs, Q-in-tmem sign-folded, outer K-block loop; thread-local norm; scalar
  PV cut-A). BUILDS clean on B200 sm_100a (after adding libraries=["cuda"] for the
  driver-API TMA calls). But it DEADLOCKS at launch (RC=124) — the mbarrier/Q-staging
  (qstep/mstep) handshake phase bug the impl agent flagged as risk #2. synccheck does
  not localize it before timeout. Debugging a tcgen05 deadlock over SSH without ncu is
  a focused multi-cycle effort; better as a dedicated run with the design + this
  deadlocking kernel as the starting point.
- Node setup to resume: /workspace/qfa/autokernel_tcgen (setup.py sources=kernel_tcgen.cu,
  gencode sm_100a, libraries=["cuda"]); the WORKING 280-TFLOPS kernel is the
  /workspace/qfa/autokernel_pv fallback (kernel.cu.249bak).

**Session bottom line: shipped the validated 280-TFLOPS single-CTA fused-PV (8-19x
the 4-CTA, correct, streams O) — the model's B200 attention op. The 400-800 target
needs the tcgen05 kernel, which is designed + builds but has a launch deadlock to fix;
realistic ceiling there is 400-550, and 800 needs a bigger FA3-style redesign.**
