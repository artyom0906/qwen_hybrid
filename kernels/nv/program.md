# Kernel optimisation loop 2: hybrid QSA+CSA attention on the forked NVIDIA QSA kernels (B200)

You are one iteration of a self-looping optimiser. Each pass: read the state, make ONE change, prove that it compiles
for B200 here, measure it on a B200, keep or revert, log. Never report a number you did not measure. Everything
lives in `kernels/nv/` (run commands from there); do not touch anything outside it.

## The op and where it stands

`hybrid_attn/sparse.py::gathered_attention` is the contract. Per query: `Nr` raw slots (sink block, window blocks,
the raw-read blocks; 4-token blocks of K/V, the current block cut at the query position) and `Nc` compressed slots
(ONE row of Kc/Vc per selected block, plus a per-head logit bias), one softmax over both. Target shape: H=24 query
heads over Hkv=2 KV heads, D=256, K_B=512 blocks, window 128, sink 4; `k_raw=64` gives Nr=391, Nc=448.

Implementation = `hybrid.py` (entry points `prepare / forward / backward / compile_all`, signatures fixed by the
docstring of `bench.py`) + `hqsa/`, a private copy of NVIDIA's `cudnn.QSA` package (nvidia-cudnn-frontend 1.32.3,
CuTe DSL kernels: `hqsa/kernels/fprop_sm100.py` gathered forward, `fprop_dense.py` + `fprop_prepare.py` the dense
masked route used for 512 < T <= 16384, `bprop_sm100*.py` backward, `_metadata.py` bitmap -> block-id compaction).
`hqsa_orig/` is the untouched copy (read-only reference). Shared DSL helpers are imported from the installed
`cudnn.frost.*` (read them in `../../third_party/nvvenv/lib/python3.12/site-packages/cudnn/frost/`; if one must
change, copy it into `hqsa/` and import the copy). Newer upstream sources with docs are in
`../../third_party/cudnn-frontend` (develop branch: not identical to 1.32.3, ideas only).

The baseline is two unmodified QSA calls glued by an exact log-sum-exp identity (see the docstring of `hybrid.py`).
It is exact and has a backward, but it wastes most of its time:
- the QSA kernels only know 4-token blocks, so every compressed entry is repeated 4 times (`repeat_interleave`): the
  compressed call processes 4 x 448 rows per query and costs more than the raw call (T=32768 forward: raw call
  5.3 ms, compressed call 12.2 ms; backward: raw 12.6 ms, the rest of 67 ms is the compressed call), and the 4x copy
  of Kc/Vc cancels the memory saving that compression exists for;
- two calls = two launches, two compactions of a [T, NB] uint8 bitmap, Q loaded twice, torch glue on [T, 24, 256]
  fp32 tensors between them.

Reference points on the same B200 (all T positions are queries): plain QSA (top-512 blocks raw, one call of the
unmodified kernel) at T=32768 is 14.2 ms forward and 59.3 ms backward; our own CUDA kernel of loop 1
(`../kernel_best.cu`, forward only, one softmax over both slot kinds) is 1.48 ms per 2048 queries = 23.7 ms per
32768. The hybrid attends 839 rows per query against 2052 for QSA, so the goal is a step well BELOW plain QSA
(forward ~6-8 ms, backward ~25-30 ms at T=32768), not parity with it.

Ideas, largest expected gain first (not instructions; measure, do not assume):
1. Single-row compressed slots. `tma_gather4` takes four arbitrary row ids, and the kernels address tokens through
   the supplied spans `block_first / block_last` and mask `token > last`: check whether spans of length 1 (or four
   independent entry ids per gather quad) already let the compressed call run over Kc/Vc without the 4x repeat, in
   the forward, the dense route and the backward. Then pack 4 compressed entries per quad so that the compressed part
   is 448 rows = 4 tiles instead of 14-16.
2. One kernel, one softmax: raw quads from the K/V descriptors and compressed quads from Kc/Vc descriptors in the same
   tile stream, the bias added to the scores of compressed rows before the max/exp (per head column), one out/lse.
   Removes the second launch, the second Q load and the fp32 glue. Same for the backward: dS = P (dO.V - dO.out)
   with the bias inside P; dKc/dVc scatter to their own tables, dbias = sum of dS over compressed rows.
3. Take the index lists directly (`prepare` receives them) instead of building and compacting [T, NB] bitmaps.
4. The window (128 tokens) and the sink are the same contiguous K/V rows for neighbouring queries: the dense tile
   route already exploits contiguity for small T; the gathered route has a contiguous 8-row fast path.
5. Pipeline depth, tile size, CTA pairs (`cta_group::2`), sharing work between the forward and the backward.

## What can be done where

- **Workstation (2x RTX 5090): planning and compilation only.** `$PY check.py` imports `hybrid.py` and runs
  `hybrid.compile_all()` for sm_100a (about a second per kernel; no B200 needed). Keep `compile_all` complete: every
  kernel that `forward / backward / prepare` can launch at T=8192 (gated dense route) and T=32768 must be compiled
  there. tcgen05 code cannot run here; pure-torch parts of `hybrid.py` can be unit-tested locally on a 5090 with
  `CUDA_VISIBLE_DEVICES=0 flock /tmp/qfa_gpu0.lock $PY ...`.
- **B200 (cluster):** `./remote.sh bench` is one 15-minute single-GPU batch job: T=8192 and T=32768, k_raw=64, with the
  gradient check; prints one summary line per T and the result dir. `./remote.sh ends` (k_raw 0 and 512 at T=8192)
  and `./remote.sh long` (T=131072) likewise. One job at a time; no ncu; nothing runs on the login node. If no B200
  is free the job simply waits in the queue: do not cancel and resubmit. A job that hangs (tcgen05 / mbarrier
  deadlock) dies at the time limit: read `results/<dir>/*.log` and `job.out`, do not resubmit the same source.

`$PY` = `../../third_party/nvvenv/bin/python` (python 3.12, cudnn-frontend 1.32.3, cutlass-dsl 4.8.1; the same
versions as on the cluster).

Compile cache: `compile_cached` keys an artifact by the `cache_key` built from source digests
(`FROST_SOURCE_DIGEST`, `template_key`). When you add a module or a helper file, make sure its digest is part of the
key of every kernel that uses it, otherwise a stale object is silently reused and the measurement is of the old code.

## Measurement (fixed: do not edit `bench.py`, `check.py`, `remote.sh`, `hqsa_orig/`, `../../hybrid_attn/`)

Per T, `results/<dir>/T<T>_k<k>.json`:
- **speed**: `ms_prep`, `ms_fwd`, `ms_bwd`, `ms_step` = their sum (the layer's cost in one training step);
- **accuracy**: `fwd_first / fwd_last` `rel_rms`, `rel_max` against the fp64 reference of the same bf16 inputs; `grad.*`
  the six gradients (dq, dk, dv, dkc, dvc, dbias) against torch.autograd of the fp64 reference;
- **mean deviation**: `mean_dev`, signed, in units of the reference rms (must stay ~0);
- `peak_extra_gb`: peak extra GPU memory of prepare + forward + backward (report it; it must not grow);
- `gate`: forward finite, `rel_rms <= 2 * ref_bf16_rel_rms + 1e-3`, `|mean_dev| <= 1e-3`; every gradient finite,
  `rel_rms <= 5e-3`, `|mean_dev| <= 1e-3`.

A result counts only from `./remote.sh bench` (both T). The figure of merit is `ms_step` at T=32768.

## Per-iteration procedure

1. Read `progress.md`: the bests table, `no_progress`, everything already tried and the notes of the previous
   iterations (they describe how the kernels work; extend them, do not rediscover). Do not repeat a dead end.
2. Choose ONE change (the largest expected gain not yet tried). Write two lines in `progress.md` on what and why
   before touching the code. A large change may be split: a step that only moves the forward (or only the backward)
   is a valid iteration as long as the other direction keeps passing its gate.
3. Edit `hybrid.py` and `hqsa/` only. `$PY check.py` must pass.
4. `./remote.sh bench`. KEEP iff `gate` is true at both T, `ms_step` at T=32768 is lower than the best by more than
   2 % and `ms_step` at T=8192 is not higher than the best by more than 2 %. On a keep run `./remote.sh ends`: the
   gate must pass there too (otherwise it is not a keep), then
   `rm -rf best && mkdir best && cp -r hybrid.py hqsa best/`. Otherwise restore: `rm -rf hqsa && cp -r best/hqsa
   best/hybrid.py .` -- unless the change is a necessary base for the next step and passes the gate (say so).
5. Append one entry to `progress.md`: iter, change, prep/fwd/bwd/step ms + rel_rms + mean_dev + max grad rel_rms
   before -> after per T, kept/reverted, result dir, and what you learned about the kernel that the next iteration
   needs (where the time goes, what blocked you). Update the bests table; `no_progress` = 0 on a keep, else +1.

## Exit

Output `<promise>CONVERGED</promise>` as the last line only if `no_progress >= 6`, or if `ms_step` at T=32768 is below
30 ms with the gate passing at both T and at the ends. Otherwise end the turn normally.
