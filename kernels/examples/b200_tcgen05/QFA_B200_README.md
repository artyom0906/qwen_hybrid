# qfa_b200 — Quaternion Flash Attention on B200 (sm_100a, tcgen05)

Port of the QFA forward kernel from sm_120 (RTX 5090, WMMA) to B200. The v2
design (current `src/qfa_fwd_sm100.cu`) is built around **CTA pairs with
merged tensor memory** (`tcgen05 cta_group::2`) inside a 4-CTA cluster; the
original 4-CTA ring design is kept in `src/qfa_fwd_sm100_v1_ring4.cu.bak`.

1. **Cluster of 4 = 2 MMA pairs, one component per CTA.** The score tensor
   `S = Q ⊗ Kᵀ` is 16 GEMMs (4 output components × 4 terms each). tcgen05
   pairs are `{0,1}` and `{2,3}` (peer = `rank^1`, even rank = leader); CTA
   `r` owns output component `S_r`. One `tcgen05.mma.cta_group::2` with
   **M = 256** computes TWO components per K tile: D rows 0–127 land in the
   even CTA's tmem, rows 128–255 in the odd CTA's — each CTA's 128×128 slice
   *is* its component's accumulator. The A operand comes from the pair's
   merged tmem the same way: at step `s` both CTAs hold, at the same tmem
   address, their own sign-folded Q component, so a single instruction does
   `(S_2p, S_2p+1) += (±Q_i, ±Q_j) × K_kᵀ`. Half the MMA instruction issue,
   and every K byte in smem feeds both SMs of the pair.

2. **K as half tiles + pair↔pair exchange.** The B operand of a
   `cta_group::2` MMA is split along N across the pair's smem: each CTA holds
   64 of the 128 K rows (8 KiB) at the same offset. Pair `p` consumes
   components in the order `k(p,s) = (s + 2p) & 3` — the two pairs always
   hold *different* components. Steps 0–1 are fresh TMA loads (each CTA loads
   its half); steps 2–3 arrive from the partner CTA `rank^2` over DSMEM
   (`cp.async.bulk.shared::cluster.shared::cta`). Every K byte is still read
   from gmem exactly once per cluster per n-tile.

   **Why 3 half-buffers, not a strict double buffer:** the exchange is a
   symmetric swap. With 2 buffers every receive target is also a send source,
   so each side may only admit the incoming write after its own outgoing read
   completes — and may only send after the other side admits the write: a
   rendezvous cycle. The third buffer (the step-2 receive target, never a
   send source) breaks the cycle. Fills: `s0→B0 (TMA), s1→B1 (TMA),
   s2→B2 (recv), s3→B0 (recv after MMA-s0 + send-read)`.

3. **Q: gmem → 2-buffer smem hop → tmem.** Q is loaded once per m-tile, one
   component at a time, through a 2 × 16 KiB smem ping-pong (TMA of slot
   `i+1` overlaps staging of slot `i`). Staging warps fold the Hamilton
   **sign in during `tcgen05.st`** by XOR-ing the bf16 sign bits
   (`0x80008000`); Q then lives in tmem for the whole row of n-tiles and is
   never re-read. The (output component, K component) → (Q component, sign)
   tables are in the kernel header and agree with `src/hamilton_math.cuh`
   under the substitution `k = (rank − step) mod 4`.

Per-CTA smem is **56 KiB** (3×8 KiB K halves + 2×16 KiB Q staging +
barriers), down from 128 KiB in v1. tmem: columns 0–255 double-buffered
accumulator, 256–383 Q, 384–511 free (reserved for P/V of the full FA
pipeline). Accumulators are drained to fp32 gmem by 4 epilogue warps with
`tcgen05.ld 32x32b.x16`.

## Layout and interface

Inputs are component-major quaternions, `bf16 [4, B, H, T, 64]`, contiguous;
output is `fp32 [4, B, H, T, T]`. `T % 128 == 0`, `head_dim == 64` in v1.

```python
import qfa_b200_ext
S = torch.ops.qfa_b200.qfa_fwd_s(Q, K)          # [4,B,H,T,T] fp32  (raw scores)
P = torch.ops.qfa_b200.qfa_fwd_p(Q, K)          # [B,H,T,T]   fp32  (norm+softmax)
_ = torch.ops.qfa_b200.qfa_fwd_s_nostore(Q, K)  # bench-only: no gmem epilogue
_ = torch.ops.qfa_b200.qfa_fwd_p_nostore(Q, K)  # bench-only: no gmem epilogue
```

All four run the **same kernel template** `qfa_fwd_s_kernel<DO_PROFILE,
COMPUTE_P, STORE_OUT>`; the host launcher picks the instantiation.

Build with `pip install -e .` (CUDA ≥ 12.8, arch `sm_100a`). Test with
`python test/test_qfa_s.py` / `python test/test_qfa_p.py`, which check
against einsum references and report TFLOPS (counting all 16 GEMMs). Both
take `--nostore` to benchmark the pipeline with the output store removed.

### Benchmarking without the epilogue store (`*_nostore`)

The S stage is epilogue-bound: at `T = 4096, B = 1, H = 8` it writes
**8 GB of fp32 S per call** (4 components × `B·H·T²`), i.e. the 16 bf16
GEMMs at `K = 64` produce 32 output bytes per 256 FLOPs. To measure what
the compute pipeline does *without* that wall, `STORE_OUT = false` replaces
the gmem `float4` stores with a per-thread running sum that is written to a
4-byte smem scratch slot through a **`volatile` inline-asm `st.shared`**
(`sink_store()` in the kernel). ptxas cannot prove the value dead, so the
whole `tcgen05.ld` drain — and everything upstream of it — survives
dead-code elimination; only the gmem traffic disappears. The torch ops
return a 1-element dummy tensor that is never written.

## P stage: butterfly |S|² reduction + per-tile softmax (`COMPUTE_P`)

`qfa_fwd_p` keeps the whole S machinery and adds the cross-CTA tail of the
sm_120 reference (`old/qfa_fwd_kernel.cu`): each CTA holds one *component*
of S, but the attention weight needs the quaternion **norm** across all
four. Per 128×128 n-tile, after the epilogue drains its `S_r` row into
registers (`float v[128]`, one full row per thread — row reductions are
thread-local, no shuffles):

1. **Release the accumulator first.** `L_epi[acc]` is armed immediately
   after the `tcgen05.ld` drain, *before* the butterfly, so the MMA warp
   starts the next tile while the epilogue does the reduction tail — the
   exchange hides under the next tile's GEMMs.
2. **Butterfly XOR exchange.** `v[i]²` goes to a 64 KiB smem send buffer;
   two rounds `r = 0, 1` swap full tiles with partner `rank ^ (1 << r)` via
   `cp.async.bulk.shared::cluster` (DSMEM), accumulating in place:
   after round 0, `xs += xr` (pairs hold 2-component sums); after round 1,
   `nsq = xs + xr` is the full `Sa²+Sb²+Sc²+Sd²` on **all four CTAs**, and
   `v[i] = nsq > 1e-6 ? nsq·rsqrt(nsq) : 0` (= `sqrt`, matching sm_120).
   Two mbarrier families guard it: `xf[r]` (partner's tile landed here,
   armed by the sender's `complete_tx`) and `xg[r]` (send **grant**: my
   partner's recv buffer is free). Grant-before-send bounds phase skew to
   one tile, the same discipline as the K ring; a generic→async
   `fence.proxy.async` orders the register writes before each bulk read.
3. **Per-tile softmax in registers.** `m = max(v)`,
   `v = exp2((v−m)·log2e)`, `l = Σv`, `v ·= 1/(l+1e−6)` — numerics
   identical to `compute_softmax_inplace` on sm_120. This is a **per-tile**
   (128-column-block) softmax, not an online/global one; online `(m, l)`
   tracking belongs to the PV stage.
4. **Single store.** All four CTAs finish with identical P, so the output
   is one `[B,H,T,T]` tensor and CTA `r` stores only its `warp_id == rank`
   32-row stripe — **¼ of the per-element write traffic of S, 1/16
   overall** (one component instead of four). Non-storing warps feed the
   anti-DCE sink instead.

Cost per CTA per n-tile: 2 × 64 KiB DSMEM out + 2 × 64 KiB in, overlapped
with the next tile's MMA. P-mode smem is ~185 KiB (56 KiB base + 2 × 64 KiB
exchange buffers), still under the 227 KiB opt-in limit
(`static_assert`ed).

## Ring handshake (the part worth reading twice)

Per CTA there are 4 K buffers, `kbuf[0..3]`, one per Hamilton step, plus a
small set of mbarriers:

- `k_full[s]` — `kbuf[s]` holds this n-tile's data. `s=0` is armed by the
  CTA's own TMA; `s≥1` is armed by the **upstream** sender, which does a
  remote `mbarrier.arrive.expect_tx` on our mbar and points its bulk copy's
  `complete_tx` at it.
- `send_ok[s]` (s=1..3) — "downstream's `kbuf[s]` is free, I may send into
  it." Two arrival sources, both from downstream: its MMA's `tcgen05.commit`
  after consuming `kbuf[s]` (a *remote* commit into our smem), and — for
  s=1,2 — its TMA warp after its own forward-send of `kbuf[s]` has finished
  *reading* the source (`cp.async.bulk.wait_group.read`). `kbuf[3]` is never
  forwarded, so `send_ok[3]` has count 1.
- `tma_ok` — own `kbuf[0]` consumed by the local MMA; the source-read of the
  `kbuf[0]`→downstream send is tracked locally by the sender's wait_group.

Buffers that start out free use the usual phase-init-1 trick so first-pass
waits fall through. Because every dependency points either to an earlier
step of the current n-tile or to the previous n-tile, the ring cannot
deadlock; the four CTAs of a cluster march through identical m/n loops in
lockstep. The s2s copy is a byte-exact move between identically-laid-out,
identically-aligned buffers, so the 128B swizzle written by the original TMA
survives every hop and the MMA smem descriptors are the same on every rank.

Warps: 0–3 epilogue + Q staging, 4 TMA + ring, 5 MMA. smem ≈ 131 KB
(8 × 16 KiB tiles + barriers) of the 227 KB budget; one CTA per SM; the grid
is persistent (`148/4 = 37` clusters on B200) over m-tiles.

## Files

- `src/qfa_fwd_sm100.cu` — kernel + torch-free launcher (full protocol
  walkthrough in the header comment)
- `src/common_sm100.cuh` — TMA/mbarrier/tcgen05 wrappers + new ring
  primitives (`mapa`, `bulk_copy_s2s`, `wait_group`)
- `src/hamilton_math.cuh`, `src/profiler.h` — unchanged from the 5090 project
- `src/qfa_torch.cpp`, `setup.py`, `test/test_qfa_s.py`, `test/test_qfa_p.py`
- `old/` — original uploads for reference

## Status / verify on silicon

This was written and syntax-checked without B200 access. Things to watch on
first hardware runs:

- `tcgen05.alloc/dealloc.cta_group::2` is executed by **both** CTAs of the
  pair here; if the ISA expects leader-only issue, drop the odd-CTA call
  (one-line change, flagged in the kernel);
- the instruction descriptor encodes **M = 256** for `cta_group::2`
  (per-pair M) — verify the field on silicon;
- the cross-CTA traffic (multicast `tcgen05.commit`, remote arrivals into
  the leader's `kf`/`q_ready`/`epi`, the DSMEM half-tile exchange) — run a
  small shape first under `compute-sanitizer --tool=synccheck`;
- tmem base address is assumed `0` after `tcgen05.alloc` of all 512 columns
  (same assumption as `matmul_v7.cu`);
- the closing cluster barrier is relied on to keep neighbours' smem alive
  for trailing remote arrivals;
- **P mode**: run `test_qfa_p.py` under `compute-sanitizer --tool=synccheck`
  first — the butterfly adds remote `expect_tx`/grant arrivals and two bulk
  s2s copies per tile to the protocol surface;
- **P mode**: the 128-float row buffer keeps the variants at ~150–160
  registers (0 spills under ptxas 12.9); if a future toolchain spills here,
  split the drain into two 64-column passes.

**Done: S stage + norm/softmax (P) stage.** The sm_120 reference
(`old/qfa_fwd_kernel.cu`) defines the ported semantics: butterfly norm
reduction + per-tile softmax, no 1/√d scaling, no causal mask. **Pending:**
online softmax `(m, l)` tracking, the `O = P·V` stage (tmem columns 384–511
reserved), and the V-representation decision (candidate: TurboQuant-style
latent-space compression — deferred).

## Compile validation (no GPU in this environment)

`test/compile_check.py` compiles the kernel TU through NVRTC to PTX and
assembles with `ptxas -arch=sm_100a` (CUDA 12.9). All 8 template variants
(`DO_PROFILE × COMPUTE_P × STORE_OUT`) build clean: S variants 38–64
registers, P variants 148–161 registers (the in-register 128-float row)
with **0 spill bytes**, 2 barriers.
This validates all inline-PTX strings (tcgen05, TMA, mbarrier, DSMEM bulk
copy) against the sm_100a ISA, but not runtime behaviour.

Note: a latent bug was found in `old/common.h` — the non-multicast
`tcgen05_commit` references asm operands `%1`/`%2` that don't exist (copied
from the `_mcast` variant). It never triggered in matmul_v7 because that
template was never instantiated. Fixed in `src/common_sm100.cuh`.
