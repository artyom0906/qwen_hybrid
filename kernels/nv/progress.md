# Progress of loop 2 (kernels/nv/program.md)

no_progress: 0

## Best (B200, whole sequence, `./remote.sh bench`)

| T | k_raw | prep ms | fwd ms | bwd ms | step ms | fwd rel_rms | fwd mean_dev | max grad rel_rms | peak extra GB | result dir |
|---|---|---|---|---|---|---|---|---|---|---|
| 8192 | 64 | 0.07 | 1.42 | 5.34 | 6.83 | 1.74e-3 | 4.5e-7 | 2.40e-3 | 0.6 | results/20261117-194857_bench |
| 32768 | 64 | 0.25 | 5.65 | 23.19 | 29.09 | 1.73e-3 | -2.0e-7 | 2.39e-3 | 2.6 | results/20261117-194857_bench |

Ends and long sequence of the best (gate only, not part of the keep criterion for speed):

| T | k_raw | prep ms | fwd ms | bwd ms | step ms | gate | result dir |
|---|---|---|---|---|---|---|---|
| 8192 | 0 | 0.06 | 1.26 | 4.24 | 5.56 | pass | results/20261117-195031_ends |
| 8192 | 512 | 0.94 | 1.56 | 12.34 | 14.84 | pass (Nc = 0: the unmodified QSA forward / backward on the bitmap) | results/20261117-195031_ends |
| 131072 | 64 | 0.92 | 22.92 | 150.65 | 174.49 | pass (forward only; no gradient check in this mode), peak +10.4 GB; iter 4 source (iter 0 was 8.21 / 93.11 / 433.61 / 534.92, +38.8 GB) | results/20261117-195141_long |

## Reference points (same B200)

- plain QSA, unmodified kernel, top-512 raw blocks, T=32768: forward 14.2 ms, backward 59.3 ms; T=8192: forward
  1.56 ms (dense masked route), backward 11.8 ms.
- inside the baseline at T=32768: raw call forward 5.3 ms / backward 12.6 ms; compressed call (entries repeated 4x)
  forward 12.2 ms, backward ~54 ms. At T=8192 both forward calls take ~1.55 ms on the dense route.
- loop 1 CUDA kernel (`../kernel_best.cu`, forward only): 1.48 ms per 2048 queries at T=32768.

## Iterations

- iter 0 (baseline, not an optimisation): two unmodified QSA calls + exact LSE glue in torch, see `hybrid.py`.
- iter 1, KEPT: single-row compressed slots, 4 unrelated entries per gather quad ("rows mode"), forward and backward.
  The compressed call no longer goes through the bitmap / compaction / dense route: `prepare` hands `cmp_idx` itself
  to the kernels (+ a per-query count = end of the last live entry), Kc / Vc are read in place (no 4x repeat, no
  log 4 on the bias). The raw call is untouched (PTX of its kernels identical to iter 0 up to one extra parameter).
  Per T, before -> after (prep / fwd / bwd / step ms; fwd rel_rms; fwd mean_dev; max grad rel_rms; peak GB):
  - T=8192:  0.51 / 3.56 / 13.61 / 17.67 -> 0.29 / 2.94 / 7.51 / 10.73; 1.71e-3 -> 1.72e-3; 8.8e-7 -> 7.2e-7;
    2.39e-3 -> 2.40e-3; 1.3 -> 1.3. gate pass.
  - T=32768: 1.76 / 19.24 / 67.32 / 88.32 -> 0.94 / 10.84 / 32.21 / 43.99; 1.71e-3 -> 1.72e-3; -4.5e-7 -> -6.6e-7;
    2.41e-3 -> 2.42e-3; 5.6 -> 5.2. gate pass.
  - ends (T=8192): k_raw=0 step 17.62 -> 9.54, k_raw=512 step 17.96 -> 14.82, gate pass at both.
  Result dirs: results/20261117-191345_bench, results/20261117-191516_ends. `./remote.sh long` was not run.
  Not measured separately (inferred by subtracting the iter-0 raw-call times 5.3 / 12.6 ms from the new totals, so
  only a guide): at T=32768 the rows-mode compressed call + glue is now ~5.5 ms forward and ~19.6 ms backward. The
  backward of the compressed call is therefore still ~1.5x the raw backward although it has 12 chunks against 10:
  first suspect is its loader (see the notes), second the two prep / finish passes and the fp32 glue.

- iter 2, plan (written before the code): ONE forward kernel and one softmax for both slot kinds (idea 2, forward
  half): the rows mode reads a merged per-query list [raw token ids | compressed ids], a gather quad takes its rows
  from the K/V or the Kc/Vc descriptors by its position in the list, the bias is added to the compressed score columns
  before the max / exp. Why: two launches of 65536 CTAs with 4 tiles each + Q loaded twice + fp32 torch glue become
  one launch with 7 tiles (expected forward 10.8 -> ~7.5 ms at T=32768). The backward stays two calls; since the glue
  no longer has out_cmp / w_cmp, dbias = sum of dS over the compressed rows is accumulated inside the rows backward.
- iter 2, KEPT: exactly that plan. Forward = one launch of the new HYBRID rows kernel (no bitmap, no compaction, no
  dense route, no torch glue; out / out32 / lse come straight from the kernel); backward = the same two calls as
  iter 1, the rows backward additionally returns the per-head sum of dS (dbias = sum / scale), the torch dbias glue
  and the forward state o_c / w_c are gone. Raw backward kernel, compaction, prep / finish: PTX identical to iter 1.
  Per T, before -> after (prep / fwd / bwd / step ms; fwd rel_rms; fwd mean_dev; max grad rel_rms; peak GB):
  - T=8192:  0.29 / 2.94 / 7.51 / 10.73 -> 0.34 / 1.42 / 7.13 / 8.89; 1.72e-3 -> 1.74e-3; 7.2e-7 -> 4.7e-7;
    2.40e-3 -> 2.41e-3; 1.3 -> 1.1. gate pass.
  - T=32768: 0.94 / 10.84 / 32.21 / 43.99 -> 1.11 / 5.64 / 30.80 / 37.56; 1.72e-3 -> 1.73e-3; -6.6e-7 -> -2.0e-7;
    2.42e-3 -> 2.43e-3; 5.2 -> 4.6. gate pass.
  - ends (T=8192): k_raw=0 step 9.54 -> 7.55 (fwd 2.90 -> 1.26), k_raw=512 step 14.82 -> 14.83 (path unchanged),
    gate pass at both.
  Result dirs: results/20261117-192612_bench, results/20261117-192743_ends. `./remote.sh long` was not run.
  What the next iteration needs:
  - the step at T=32768 is now 82 % backward (30.8 of 37.6 ms); the forward is 5.64 ms for 7 tiles (840 list
    entries), i.e. inside the 6-8 ms target. The backward moved only 32.2 -> 30.8 ms (the removed dbias glue; the
    split of that gain was not measured). Everything left to win is in the backward.
  - prep went UP 0.94 -> 1.11 ms (T=32768): `prepare` now builds the merged list [T, 392 + Nc] AND still the
    [T, NB] bitmap, which only the raw backward (and the Nc = 0 path) reads. A backward that takes `raw_idx` (or the
    merged list) removes the bitmap from prep and the compaction from the backward.
  - dbias from the kernel is noisier than the old torch formula, still inside the gate: rel_rms 5.7e-4 -> 1.7e-3
    (k_raw=64), 2.8e-3 (k_raw=0); |mean_dev| 1.2e-4 -> 1.5e-4 .. 4.6e-4 against the limit 1e-3. Not measured why;
    my reading: delta = dO.out32 carries the bf16-P noise of the forward (rel 1.7e-3) and the old formula
    w_c dO.(o_c - out) cancelled part of it; mean_dev of dbias is a mean over only 24 numbers, so it sits at
    ~rel_rms / sqrt(24). Watch this number in every backward change (margin ~2x).

- iter 3, plan (written before the code): ONE backward launch over the merged list (candidate (e), idea 2 backward
  half): the ROWS backward kernel gets the two-table select of the hybrid forward in its loader, the bias inside P
  for the entries >= split, dK/dV and dKc/dVc scattered into one fp32 accumulator [T + NB] (compressed rows after
  the raw ones), g_dsum only over the compressed rows; a raw slot whose 4 entries are 4 consecutive tokens is loaded
  with ONE tiled 4 KiB TMA (the block-mode load) instead of 8 gather4. Why: removes the second prep + finish, the
  second fp32 dq accumulator, the dq_r + dq_c and lse - bias torch passes, the bitmap (prep) and its compaction, one
  Q/dO load and one dQ epilogue per query; 21 chunks instead of 10 + 12 (expected backward 30.8 -> ~26 ms, prep
  1.1 -> ~0.6 ms at T=32768).
- iter 3, KEPT: exactly that plan. Backward = prep + ONE launch of the HYBRID rows backward + finish (was: bitmap
  compaction, 2 x (prep + main + finish), two torch passes); `prepare` builds only the merged list (no bitmap unless
  Nc = 0) and puts the padding entry between the near part and the whole blocks (index 135), so that every raw block
  is one slot. The forward kernel is untouched (same source; its list only has the pad at another index).
  Per T, before -> after (prep / fwd / bwd / step ms; fwd rel_rms; fwd mean_dev; max grad rel_rms; peak GB):
  - T=8192:  0.34 / 1.42 / 7.13 / 8.89 -> 0.07 / 1.42 / 6.32 / 7.82; 1.74e-3 -> 1.74e-3; 4.7e-7 -> 4.5e-7;
    2.41e-3 -> 2.40e-3; 1.1 -> 0.6. gate pass.
  - T=32768: 1.11 / 5.64 / 30.80 / 37.56 -> 0.25 / 5.65 / 27.47 / 33.37 (-11.2 %); 1.73e-3 -> 1.73e-3;
    -2.0e-7 -> -2.0e-7; 2.43e-3 -> 2.39e-3; 4.6 -> 2.6. gate pass.
  - ends (T=8192): k_raw=0 step 7.55 -> 6.79 (bwd 6.04 -> 5.46), k_raw=512 step 14.83 -> 14.88 (path unchanged),
    gate pass at both.
  Result dirs: results/20261117-193818_bench, results/20261117-193953_ends. `./remote.sh long` was not run.
  Gradients: dq rel_rms 2.43e-3 -> 1.72e-3 (one fp32 accumulator instead of the sum of two bf16 results); dk / dv /
  dkc / dvc unchanged (2.28e-3 .. 2.40e-3); dbias unchanged: rel_rms 1.72e-3 (k_raw=64), 2.77e-3 (k_raw=0),
  |mean_dev| 1.6e-4 .. 4.6e-4 (limit 1e-3, same margin as iter 2).
  What the next iteration needs:
  - the step at T=32768 is still 82 % backward (27.47 of 33.37 ms); 3.4 ms to go to the 30 ms exit. The backward
    gained only 3.3 ms of the ~5 I expected. Nothing inside the backward was timed separately (prep / main / finish
    are three launches inside one `ms_bwd`), so the split below is NOT measured.
  - 21 chunks per query at k_raw=64 (210 slots: 98 raw, of which 94.7 on average are tiled runs and the rest gather4,
    + 112 compressed slots = 16 gather4 each for K and V, all issued by warp 0). At k_raw=0: 162 slots = 17 chunks,
    bwd 5.46 ms at T=8192 against 6.32 ms with 21 chunks: 0.215 ms per chunk-of-all-queries (slope of two points
    that also differ in the tiled / gather4 mix; a guide, not a measurement of the per-chunk cost).
  - the list is not compacted: the count is the END of the last live entry, so holes (-1) inside it cost full slots.

- iter 4, plan (written before the code): take the V load off the critical path of a chunk in the HYBRID backward:
  (1) commit `b_ve` right after the dP MMAs of a chunk (its only reader of the V smem) instead of after the dQ of that
  chunk one iteration later, (2) V is issued by the idle warp 3, K (and Q / dO) stay on warp 0, so V(c + 1) and
  K(c + 2) are prefetched in parallel. Why: V has ONE smem stage that is released at j = 1 of iteration c and needed
  at j = 4 of the same iteration, so its whole load latency (80 gather4 requests from one warp for a compressed
  chunk, issued before the 80 of the next K) sits inside every chunk cycle; the fit of the two T=8192 points
  (k_raw 0 / 64) gives a compressed slot ~1.5x the cost of a tiled raw slot, which only the loader explains
  (expected backward 27.5 -> 21-24 ms at T=32768 if that is right; no gain if the chunk is MMA / drain bound).
- iter 4, KEPT: exactly that plan, HYBRID backward only (`HYB` const_expr; PTX of the block-mode kernel of the Nc = 0
  path, of prep / finish and of the forward kernels identical to iter 3). Two edits in `bprop_sm100_base.py`: the
  loader loop now runs on warps 0 and 3 (`ld_k` = warp 0: Q / dO + K, `ld_v` = warp 3: V; same ids / run detection
  in both), and `tcgen05_commit(b_ve)` moved from j = 1 of the NEXT iteration (with `b_ke`) to j = 5 of the chunk's
  own iteration, next to `b_sf` (still one commit per chunk, the n-th after dP of global chunk n, so the parities of
  `b_ve` / `b_vf` are unchanged). `hybrid.py`, `api.py`, the forward: untouched.
  Per T, before -> after (prep / fwd / bwd / step ms; fwd rel_rms; fwd mean_dev; max grad rel_rms; peak GB):
  - T=8192:  0.07 / 1.42 / 6.32 / 7.82 -> 0.07 / 1.42 / 5.34 / 6.83 (-12.6 %); 1.74e-3 -> 1.74e-3; 4.5e-7 -> 4.5e-7;
    2.40e-3 -> 2.40e-3; 0.6 -> 0.6. gate pass.
  - T=32768: 0.25 / 5.65 / 27.47 / 33.37 -> 0.25 / 5.65 / 23.19 / 29.09 (-12.8 %); 1.73e-3 -> 1.73e-3;
    -2.0e-7 -> -2.0e-7; 2.39e-3 -> 2.39e-3; 2.6 -> 2.6. gate pass.
  - ends (T=8192): k_raw=0 step 6.79 -> 5.56 (bwd 5.46 -> 4.24, -22 %), k_raw=512 step 14.88 -> 14.84 (path
    unchanged), gate pass at both.
  Result dirs: results/20261117-194857_bench, results/20261117-195031_ends.
  Gradients: rel_rms unchanged to three digits (dq 1.72e-3, dk / dv / dkc / dvc 2.28e-3 .. 2.39e-3, dbias 1.72e-3 at
  k_raw=64 and 2.77e-3 at k_raw=0); dbias |mean_dev| 1.6e-4 (T=8192) / 3.9e-4 (T=32768), limit 1e-3 -- the same
  values as iter 3 (the change is timing only, the arithmetic is the same).
  The two parts were measured TOGETHER (one job): how much of the 4.3 ms is the early release and how much the second
  loader warp is not known.
  What the next iteration needs:
  - the same two-point fit as in the plan (T=8192, backward = F + a * raw slots + b * compressed slots, F assumed
    0.5 ms, NOT measured): before a = 0.0216, b = 0.0330 ms per slot; after a = 0.0230, b = 0.0231. The surcharge of
    a gather4-loaded slot is gone; a tiled slot did not get cheaper. So a chunk is no longer loader-bound, and what
    remains (~0.23 ms per chunk-of-all-queries at T=8192, ~1.03 ms at T=32768 if prep + finish are ~1.5 ms, i.e.
    4.2 .. 4.7 us per chunk on one CTA) is the MMA warp / P-dS warps / drain warps cycle. Which of those is not
    measured.
  - the step at T=32768 is 80 % backward (23.19 of 29.09 ms), forward 5.65, prep 0.25.
  - `./remote.sh long` (T=131072, run once after the keep, results/20261117-195141_long): prep 0.92 / fwd 22.92 /
    bwd 150.65 / step 174.49 ms, forward gate pass, peak +10.4 GB. Against T=32768 the forward scales 4.06x for 4x
    the queries, the backward 6.5x: per query the backward is 1.6x slower at T=131072. Not measured why; the fp32
    dK / dV accumulators alone are 671 MB there (168 MB at T=32768) and K / V + Kc / Vc 335 MB, so my reading is
    that the scatter atomics and the gathers stop fitting the L2 cache. The gradients are not checked in this mode.


## Notes on the kernels (extend, do not rediscover)

- forward gather kernel (`hqsa/kernels/fprop_sm100.py`): one CTA per query per KV head, 832 threads: 8 softmax warps
  (two groups of 128 lanes = the 128 keys of a tile, 8 + 4 head columns), 16 gather warps (each owns 2 blocks = 8 rows
  of a tile, `tma_gather4` per 64-dim box, or one contiguous 8-row TMA load when its two blocks are adjacent), 1 MMA
  warp (tcgen05, M=128 keys, N=16 heads, K=256), 1 Q-load warp; 3-stage K/V ring in smem, tile = 32 blocks = 128 keys.
  Keys are addressed as `first[block] .. last[block]` from a compact per-query block-id list streamed from gmem.
- `_forward.launch`: 512 < T <= 16384 goes through `fprop_prepare` + `fprop_dense` (dense masked tiles) and only the
  remaining queries through the gather kernel; otherwise bitmap compaction (`_metadata`) + gather kernel.
- backward kernel for 24/2 heads = `hqsa/kernels/bprop_sm100_base.py` (`bprop_sm100.py` only dispatches to it; its own
  kernel is the paired 12/1 one). One persistent CTA per SM, 512 threads, loop over queries `bid, bid + nctas, ..`.
  A chunk = CHB = 10 block slots = 80 MMA rows (row = 8 * slot + 2 * token + head, BOTH KV heads in one CTA), smem
  K: 2 stages, V: 1 stage, 4 KiB per slot (4 slabs of 64 dims x 8 rows, SW128). Roles: warp 0 TMA loader (Q/dO per
  query, K and V per chunk), warp 1 zeroes K rows of masked tokens (dQ = dS^T K must not see stale / NaN rows),
  warp 2 all tcgen05 MMAs (S, dP, 3-part bf16 dS for dQ, 8 dV/dK slices per chunk), warps 4-7 compute P and dS from
  TMEM (`lse`, `delta` = dO.out from the prep kernel), warps 8-15 drain the dV/dK slices and scatter them with
  `red.add` fp32 atomics into `dk_acc / dv_acc`. Around it: `bprop_helpers` prep (delta, zero the fp32 accumulators)
  and finish (fp32 -> bf16), i.e. three launches and three T x 24 x 256 fp32 passes per backward call.
- ROWS MODE (iter 1), the compressed call. Forward: `fprop_sm100.frost_qsa_fprop_rows_sm100` / `compile_rows_kernel`
  (`_fprop_gather_rows`, `_fprop_row_id`, `rows=True` in `_fprop_softmax` / `_fprop_body`): key j of tile i is entry
  128 i + j of `ids[query]`, tiles = ceil(count / 128), a gather warp reads its 8 ids and issues 2 x 4 `tma_gather4`;
  `-1` or `>= rows of K` = empty (TMA-OOB row, zero-filled, bytes still counted; masked to -inf in the softmax).
  Backward: `ROWS=True` of the same kernel (`compile_kernel(..., row_ids=True)`, host `_bprop_rows_host`): slot s of a
  chunk holds entries 4 s .. 4 s + 3, nblk = ceil(count / 4); tma_k / tma_v are 2-D row maps over
  [rows * Hkv, 256] (row = id * Hkv + head, 64-dim box-row), each lane 2 s + half of warp 0 issues 4 gather4
  (rows id0*2, id0*2+1, id1*2, id1*2+1 -> smem rows 2 * token + head; empty = rows -2, -1), i.e. 80 gather4 of 512 B
  per chunk for K and 80 for V from ONE warp, per-lane issue (works, same as the per-lane tiled loads of the
  original). lo / hi / first / last are not read (counts is passed for them); K/V have their own row count (`KT`,
  separate symbolic dims in the compile signatures, also in `compile_helpers(.., row_ids=True)`).
  Python entry points: `hqsa.api.qsa_rows_forward / qsa_rows_backward`.
- HYBRID forward (iter 2): `fprop_sm100.frost_qsa_fprop_hyb_sm100` / `compile_hyb_kernel` / `_fprop_hyb_host`,
  python entry `hqsa.api.qsa_hyb_forward(q, k, v, kc, vc, ids, counts, split, bias, scale)`. It is the rows mode with
  `cmp = (kc_desc, vc_desc, kc_rows, split, bias)` threaded through `_fprop_body` / `_fprop_softmax` /
  `_fprop_gather_rows(.., alt)`: entry e of `ids[query]` is a row of K/V if e < split, of Kc/Vc otherwise; `split` is
  a runtime kernel argument and must be a multiple of 4 (a gather quad = one gather4 = one descriptor; hybrid.py
  uses a multiple of 8 = one gather warp), so `prepare` pads the raw part 391 -> 392 with -1. The descriptor of a
  quad is chosen at run time: `tma_gather4` accepts an Int64 descriptor ADDRESS, `_fprop_select_i64(pred,
  desc2.get_ptr().toint(), desc.get_ptr().toint())` compiles to selp.b64 + cvta.param and works on the B200. The
  row-id limit (rows of K vs rows of Kc) is selected the same way in the gather and in the softmax; the softmax adds
  bias[head] * LOG2E to the log2-domain score of the compressed keys before the -inf mask / max / exp2, so lse is the
  union lse with the bias inside. Group of 12 heads only (8 + 4 softmax columns; bias is read per column once per
  CTA). counts = end of the last live entry of the merged list; tiles = ceil(counts / 128) = 7 at k_raw=64 (6.56
  needed), 6 at k_raw=0 (648 entries, 5.06 needed: the list is not compacted, -1 holes are loaded as zero rows).
  The single-table rows forward (`qsa_rows_forward` / `compile_rows_kernel`) is still in the source but no longer
  launched by `hybrid.py` and no longer in `compile_all`; `_forward.launch` (bitmap, dense route) now serves only
  the Nc = 0 path.
- dbias in the rows backward (iter 2): kernel argument `g_dsum` (fp32 [HQ], zeroed by `qsa_rows_backward`, None for
  the block-mode kernel). Warps 4-7 (one lane per MMA row, 12 dS values of its KV head per chunk) add their dS to a
  private 48 B smem cell (`OFF_DSUM + row * 48`, smem grows by 6144 B to 212992 + barriers; a per-lane smem cell
  avoids loop-carried Python lists, which the DSL does not carry through `cutlass.range` loops) and issue 3
  `red.add.v4.f32` per lane into g_dsum once, after the query loop. Extra main-kernel tensors go through
  `launch_backward(..., extra=(dsum,))`.
- candidates seen while doing iter 1 (not tried; (c) is done for the forward in iter 2): (a) the rows-mode backward loader is a single warp (warp 3 is
  idle: K and V loads could be split over warps 0 and 3, or issued by one elected lane in a loop); (b) the raw call
  still builds and compacts a [T, NB] uint8 bitmap twice per step (forward + backward) -- rows mode already accepts
  `raw_idx` as it is (391 rows = 4 tiles forward / 98 slots backward; costs the contiguous 8-row fast path) or the
  compacted block ids could be computed once in `prepare`; (c) one kernel for both slot kinds (idea 2): the rows
  mode is the base, the raw quads only need a second pair of descriptors and the bias on the compressed columns;
  (d) each of the two backward calls runs its own prep (delta) + finish and its own fp32 dq accumulator, summed in
  torch afterwards.
- candidates after iter 2, backward only (not tried), largest first by my estimate: (e) ONE backward launch over the
  merged list with the two-descriptor select of the hybrid forward in the ROWS loader, bias added to the compressed
  rows where P is computed (warps 4-7 know the entry index), dK/dV scattered to `dk_acc` or `dkc_acc` by the entry
  position, g_dsum only over entries >= split: removes one prep + finish, one fp32 dq accumulator and the
  dq_r + dq_c torch pass, the bitmap and its compaction, the `lse - bias` pass; but it moves the raw rows from the
  block loader (1 TMA per block) to the rows loader, so do (a) first or together; (f) CHB (block slots per chunk) is
  10 of the 16 that M = 128 allows, limited by smem (K 2 stages + V 1 stage at 4 KiB per slot; total 207 KiB of
  227 KiB): the drain warps with qd = 3 and half of qd = 2 never have live rows. CHB = 12 fits by arithmetic
  (226 KiB without the DSUM cells) and would cut the chunks per query 22 -> 19; not checked whether the per-chunk
  cost is fixed (MMA / sync bound) or proportional (atomics / load bound).
- HYBRID backward (iter 3): `bprop_sm100_base.frost_qsa_bprop_sm100` with `g_bias is not None` (`HYB`, implies
  ROWS and g_dsum), host `_bprop_hyb_host`, `compile_hyb_kernel` (dict prep / main / finish; the helpers are the
  `row_ids=True` ones, unchanged), python entry `hqsa.api.qsa_hyb_backward(grad_out, q, k, v, kc, vc, out_fp32, lse,
  ids, counts, split, bias, scale)` -> (dq, dk, dv, dkc, dvc, dsum), same list / counts / split as the forward,
  lse = the forward's union lse as it is. The kernel now has 8 descriptor parameters (q, dO, K rows, V rows, Kc rows,
  Vc rows, K blocks, V blocks; the block / rows hosts pass tma_k / tma_v for the four unused ones) and the scalars
  KC, split after KT. Per role:
  - loader (warp 0, lane = 2 * slot + half): table and row limit by `e0 >= split`; descriptor address through
    `_select_i64` (selp.b64 + cvta.param, as in the forward). The lane gets the other half's two ids with
    `shfl.sync.bfly 1`; a raw slot fully below `min(nrow, split)` whose entries are t, t+1, t+2, t+3 (t + 3 < KT) is
    a RUN: the even lane issues ONE `cp.async.bulk.tensor.4d` of the block map (coords (0, 0, t, 0), any t, not only
    multiples of 4) to the slot's 4 KiB, the odd lane nothing; otherwise each lane its 4 gather4. The smem layout of
    a slot is the same for both (rows 2 * token + head inside each 1 KiB slab), expect_tx stays nval * 4096.
    Works on the B200 (gate), i.e. mixing tiled and gather4 loads on one mbarrier in one chunk is fine.
  - P / dS warps: `cmpf` = 1 on the rows of the second table (0 otherwise): lj - cmpf * bias[head] (bias loaded once
    per CTA, 3 x 4 fp32 per lane), row limit KC, and only cmpf * dS goes to the DSUM cell.
  - drain warps: accumulators are ONE fp32 table [KT + KC, Hkv, 256] per K and V; row = id + KT for the second
    table. `finish` converts the whole table, dk / dkc (dv / dvc) are views of one bf16 tensor [T + NB, 2, 256].
  The two-call path (`qsa_rows_backward`, block-mode `qsa_backward` for the raw slots) is no longer launched when
  Nc > 0; `compile_kernel(.., row_ids=True)` is out of `compile_all`. Nc = 0 still uses bitmap + `qsa_backward`.
- candidates after iter 3 (not tried), backward first, my estimates only: (a) still open: the compressed half of the
  loader is 2 x 16 gather4 per slot from one warp (warp 3 idle): give V to warp 3; (f) CHB 10 -> 12 (21 -> 18 chunks
  at k_raw=64; smem: K 2 stages + V 1 stage = 3 * CHB * 4 KiB, check the total with DSUM against 227 KiB first);
  (g) store dQ as bf16 straight from the P / dS warps (they hold the fp32 dQ of their query in registers): drops the
  fp32 dq_acc (805 MB at T=32768 = most of the remaining 2.6 GB peak), its zeroing in prep and its pass in finish;
  needs a zero store for queries with count 0; (h) compact the list in `prepare` (holes cost slots; at k_raw=0 the
  count is 648 for 574 live entries on average) -- must keep "every raw block = one slot" and a split that is a
  multiple of 8, so only the compressed part and the tail of the raw part can move; (i) forward: the same run
  detection would let a gather warp load 8 contiguous raw rows with one tiled load (the block mode has it, the rows
  mode does not).
- loader / stage release in the HYBRID backward (iter 4): the chunk pipeline is sequential on the MMA warp --
  iteration c: wait `b_pf` (P / dS warps done with chunk c - 1) -> slice 0, dQ(c - 1) half 0, slice 1, dQ half 1,
  commit `b_ke[stage of c - 1]` (+ `b_dqf` on the last) -> slices 2, 3 interleaved with S(c) (needs `b_kr` = K(c)
  loaded and masked) -> slice 4, wait `b_vf`, dP(c), commit `b_sf` (wakes the P / dS warps) and, HYBRID, `b_ve`
  -> slices 5 .. 7 -> commit `b_pe`. K has two stages (K(c + 1) is released at iteration c, j = 1, and needed one
  iteration later), V one: its only reader is dP (dV = P^T dO reads TMEM + the dO smem, dK = dS^T Q likewise), so it
  can be released right after dP. In the block mode (Nc = 0 path, unchanged) `b_ve` is still committed with `b_ke`
  one iteration later and warp 0 issues V(c) then K(c + 1) after that commit: there the V load latency is inside
  every chunk cycle (10 tiled requests per chunk, not 80, so the loss is smaller; not measured).
  Loader warps in HYBRID: 0 (waits `b_qe`, loads Q / dO, then K per chunk) and 3 (V per chunk; it does not wait for
  `b_qe`, so V(0) of the next query is loaded while the previous query finishes -- nothing after dP reads the V
  stage). The DSL folds `ld_k` / `ld_v` away where they are constant: block-mode PTX is byte-identical.
- candidates after iter 4 (not tried), my estimates only: (j) the query boundary: warp 0 waits `b_qe` (ALL MMAs of the
  previous query, slices included) before it issues Q / dO and K(0) of the next one; K(0) only needs its K stage
  (`b_ke`), so it can be issued before the `b_qe` wait (move the Q / dO load after the K issue of c = 0); ~1 chunk
  latency per query of 21; (k) the same early `b_ve` commit for the block mode (speeds up the Nc = 0 path, k_raw =
  K_B, and plain QSA; changes the "unmodified" kernel); (f), (g), (h), (i) of the list after iter 3 are still open;
  (a) is done. Before another backward change it would pay to find out which role bounds the chunk now: e.g. one
  job with the drain atomics skipped (wrong gradients, timing only) is NOT possible through `remote.sh bench`
  without failing the gate -- the timings are still written to the json before the gate, so such a diagnostic run
  is readable from `results/<dir>/T*.json` (it must never be kept).
- local tools (workstation, in `build/`, not synced to the cluster): `build/dump_hyb_bwd.py DIR` compiles the HYBRID
  backward (use with the env below to get its PTX); the mock has `qsa_hyb_backward`. Compare two PTX dumps with `cmp` per file (iter 4: `build/ptx_new` vs `build/ptx_best`). `build/dump_ptx.py DIR` compiles the kernels of an
  implementation dir; with `CUDNN_FRONTEND_DISABLE_COMPILED_CACHE=1 CUTE_DSL_KEEP=ptx CUTE_DSL_DUMP_DIR=...` it leaves
  the PTX, which is how to check that a kernel you did not mean to change is unchanged (diff against `best/`).
  `build/mock/hybrid.py` replaces the kernel entry points (incl. `qsa_hyb_forward` and the dsum of the rows backward)
  by dense torch emulations, so the glue of `hybrid.py` can be run through the real gate on a 5090:
  `bench.py --impl build/mock --T 2048 --k-raw {64,0,512} --grad` (k_raw=512 with --grad needs 17 GB for the fp64
  reference: it ran out of memory in iter 2 because GPU 0 was shared; without --grad it runs). `dump_ptx.py` does
  not compile the hybrid forward yet (call `fprop_sm100.compile_hyb_kernel(cutlass.BFloat16, 24, 2, 100)`).
