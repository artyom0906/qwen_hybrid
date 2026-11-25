# Kernel optimisation loop: hybrid QSA+CSA gathered attention on B200

You are one iteration of a self-looping optimiser. Each pass: read the state, make ONE change to the kernel, prove
it compiles for B200 here, measure it on a B200, keep or revert, log. Never report a number you did not measure.

## The op

`hybrid_attn/sparse.py::gathered_attention` is the contract, `kernels/kernel.cu` the implementation, entry point
`hfa_fwd` (signature fixed, see the header comment of `kernel.cu`). Per query: `Nr` raw slots (sink, window, the
raw-read blocks) and `Nc` compressed slots, one softmax over both, `-1` = empty slot.

Target shape (`bench.py --shape qwen`, the QSA layers of Qwen3.8-Flash-Next): H=24 query heads over Hkv=2 KV heads
(12 query heads share every gathered K/V row), D=256, K_B=512, window 128, sink 4; `k_raw=64` gives Nr=391, Nc=448.

Structure worth exploiting (ideas, not instructions):
- the window is the same contiguous K/V range for neighbouring queries, only the selected blocks differ per query;
- a block is 4 consecutive rows; 12 query heads per KV head make a 12 x 256 by N x 256 score GEMM per query, and
  `Tq` consecutive queries can share tiles (tcgen05 wants M of 64/128/256);
- the baseline is plain CUDA at ~1 TFLOPS on a 5090; dense bf16 on a B200 peaks around 1.5 PFLOPS.

## Required direction: tcgen05 CTA pairs

The score GEMM (12 query heads x 256 against the gathered K rows) and the P@V GEMM must run on `tcgen05.mma` with
`cta_group::2` (CTA pair, accumulator in tensor memory). A working B200 matmul of exactly that kind is in
`kernels/examples/b200_tcgen05/` (`matmul_v7.cu`, start with its `README.md`); port from it rather than deriving
the PTX from scratch. Until the kernel's GEMMs are on tcgen05 pairs, the one change of an iteration is a step of
that port (e.g. gather into tiles -> single-CTA tcgen05 score GEMM -> CTA pair -> P@V on tcgen05); plain-CUDA
micro-optimisations of the baseline are not an acceptable iteration. A port step may be kept without the 2 %
speed-up if it passes the gate and is the base of the next step; say so in `progress.md`.

## What can be done where

- **Workstation (2x RTX 5090, sm_120): planning and compilation only for B200 code.** `./build.sh kernel.cu sm_100a`
  must succeed before anything is sent. tcgen05 / tmem / cta_group::2 code cannot run here. A kernel without tcgen05
  may additionally be run locally for correctness: `./build.sh kernel.cu sm_120 && CUDA_VISIBLE_DEVICES=0 flock
  /tmp/qfa_gpu0.lock $PY bench.py build/kernel_sm_120.so` (5090 timings are not results).
- **B200 (cluster):** `./remote.sh bench kernel.cu [--T 32768] [--k-raw 64]` is one 15-minute single-GPU batch job that
  builds on the node, runs `bench.py` and pulls `results/<stamp>_kernel/bench.json`. One job at a time; no ncu on
  the cluster; nothing runs on the login node. A job that hangs (tcgen05 deadlock) dies at the time limit: read
  `job.out`, do not resubmit the same source.

`$PY` = the Python of the build environment. Always `-gencode=arch=compute_100a,code=sm_100a`
(`build.sh` does it), never `-arch=sm_100a`.

## Measurement (fixed: do not edit `bench.py`, `hfa.py`, `build.sh`, `remote.sh`, `hybrid_attn/`)

`bench.json` holds, for the shape:
- **speed**: `ms_p50`, `ms_p99`, `tflops`, `speedup_vs_torch`;
- **accuracy**: `rel_max`, `rel_rms` against the fp64 reference of the same bf16 inputs;
- **mean deviation**: `mean_dev`, signed, in units of the reference rms (a systematic bias; must stay ~0);
- `ref_bf16_*`: the same for torch bf16, i.e. the precision the model already runs at;
- `gate`: finite, `rel_rms <= 2 * ref_bf16_rel_rms + 1e-3`, `|mean_dev| <= 1e-3`.

A result counts only at **both** `--T 8192` and `--T 32768` (default `--Tq 2048`, `--k-raw 64`), and a kept kernel
is re-checked at `--k-raw 0` and `--k-raw 512` (the CSA and QSA ends) before it becomes the new best.

## Per-iteration procedure

1. Read `progress.md`: current best per shape, `no_progress`, everything already tried. Do not repeat a dead end.
2. Choose ONE change (the largest expected gain that is not yet tried). Write two lines in `progress.md` on what
   and why before touching the code.
3. Edit `kernel.cu` only (helpers may be copied into it from `examples/`; `examples/` itself is read-only). `./build.sh kernel.cu sm_100a`; check the ptxas log for spills.
4. `./remote.sh bench kernel.cu` at both T. KEEP iff `gate` passes at both and `ms_p50` is lower than the best at
   both by more than 2 %; then `cp kernel.cu kernel_best.cu`. Otherwise `cp kernel_best.cu kernel.cu`.
5. Append one line to `progress.md`: iter, change, ms/tflops/rel_rms/mean_dev before -> after per T, kept/reverted,
   result dir. Update the bests table; `no_progress` = 0 on a keep, else +1.

## Exit

Output `<promise>CONVERGED</promise>` only if `no_progress >= 10`, or if the kernel is within 1.5x of the B200
FlashAttention time for the same number of attended keys (measure that reference once and record it in
`progress.md`). Otherwise end the turn normally.

## Later, not in this loop

Backward (`dQ, dK, dV, dKc, dVc`, scatter-add over the slots) is needed before the kernel can train; it gets its own
gate against `torch.autograd` of the reference on captured activations, not on randn (see
`qfa/ak_dual_prec/RESULTS.md` section 8 for why).
