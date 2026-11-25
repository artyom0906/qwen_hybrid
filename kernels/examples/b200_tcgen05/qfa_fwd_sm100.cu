// qfa_fwd_sm100.cu  (v2: CTA-pair / cta_group::2 design)
//
// Quaternion Flash Attention, forward S-stage (S = Q (x) K^T, Hamilton product)
// for B200 / sm_100a using tcgen05 MMA with *CTA pairs* and merged tensor
// memory.
//
// Math
// ----
// Q, K quaternion-valued, packed component-major bf16 [4, B, H, T, D=64];
// S fp32 [4, B, H, T, T]:
//
//   Sa = Qa Ka^T - Qb Kb^T - Qc Kc^T - Qd Kd^T
//   Sb = Qb Ka^T + Qa Kb^T - Qd Kc^T + Qc Kd^T
//   Sc = Qc Ka^T + Qd Kb^T + Qa Kc^T - Qb Kd^T
//   Sd = Qd Ka^T - Qc Kb^T + Qb Kc^T + Qa Kd^T
//
// (grouped by K component: the term of S_r containing K_k is
//  Q_NEG[r][k] * Q[Q_IDX[r][k]] * K_k -- tables below.)
//
// Topology: cluster of 4 = 2 MMA pairs
// ------------------------------------
// Cluster ranks {0,1,2,3}; tcgen05 pairs are {0,1} and {2,3} (peer = rank^1,
// even rank = leader).  CTA r computes output component S_r.
//
// One tcgen05.mma.cta_group::2 with M = 256 computes TWO components at once:
// D rows 0..127 live in the even CTA's tmem (its component), rows 128..255 in
// the odd CTA's tmem.  The A operand is read from *merged* tmem the same way:
// at step s both CTAs hold, at the same tmem address, their own sign-folded
// Q component -- so a single MMA does (S_2p, S_2p+1) += (+-Q_i, +-Q_j) x K_k^T.
//
// K: half tiles + pair<->pair exchange (not a 4-ring any more)
// ------------------------------------------------------------
// The B operand of a cta_group::2 MMA is split along N across the pair's smem:
// each CTA holds 64 of the 128 K rows (8 KiB) at the same smem offset.  Pair p
// consumes components in the order  k(p, s) = (s + 2p) & 3,  so at every step
// the two pairs hold *different* components, and:
//   steps 0,1: each CTA TMA-loads its half of k(p,0), k(p,1)   (fresh)
//   steps 2,3: halves arrive from the partner CTA  x = rank ^ 2  via DSMEM
//              (cp.async.bulk shared::cluster) -- a pair<->pair exchange.
// Every K byte is still read from gmem exactly once per cluster per n-tile.
//
// Why THREE half buffers (24 KiB) and not two: the exchange is a symmetric
// swap.  With 2 buffers every receive target is also a send source, so each
// side may only allow the incoming write after its own outgoing read -- and
// may only send after the other side allows the write: a cycle.  A third
// buffer (the step-2 receive target, never a send source) breaks it:
//   fills: s0 -> B0 (TMA),  s1 -> B1 (TMA),  s2 -> B2 (recv),  s3 -> B0 (recv)
//
// Q: gmem -> 2-buffer smem hop -> tmem
// ------------------------------------
// Q is loaded once per m-tile, one component at a time, through a 2 x 16 KiB
// smem ping-pong (TMA of slot i+1 overlaps staging of slot i); the staging
// warps fold the Hamilton sign in (bf16 sign-bit XOR) with tcgen05.st, after
// which Q lives in tmem for the whole row of n-tiles and is never re-read.
//
// Template modes (template <DO_PROFILE, COMPUTE_P, STORE_OUT>)
// ------------------------------------------------------------
// COMPUTE_P = false : S stage. Epilogue streams the fp32 accumulator to
//   S [4,B,H,T,T] (CTA r owns component slice r), exactly the original v2.
// COMPUTE_P = true  : softmax stage (no PV yet). After draining S_r into
//   registers (thread == tile row, so all row reductions are thread-local),
//   the 4 CTAs run a 2-step butterfly XOR exchange of the squared tiles over
//   DSMEM bulk copies (round r partner = rank ^ (1 << r)):
//     round 0: swap |S_r|^2 with the pair sibling   -> pair partial sums
//     round 1: swap pair sums with the other pair   -> Sa^2+Sb^2+Sc^2+Sd^2
//   then norm = sqrt(sum) (guarded, as in the sm_120 kernel), a per-128-tile
//   softmax (max, exp2, 1/(sum+1e-6)), and a SINGLE [B,H,T,T] P output: the
//   tile is identical in all 4 CTAs, so CTA r stores only rows [32r, 32r+32)
//   (its warp_id == rank stripe) -- 1/4 of the S-stage write traffic per
//   element and 1/16 overall.  The accumulator is released to the MMA
//   pipeline right after the tcgen05.ld drain, before the butterfly tail.
//   Exchange handshake: xf[r] (count 1, armed expect_tx by the receiver,
//   complete_tx by the partner's bulk copy) + xg[r] (count 1, remote grant
//   "recv free & armed, you may send").  Both flip once per n-tile; the
//   grant-before-send ordering makes >1-phase skew between pairs impossible
//   (same argument as the K ring).
// STORE_OUT = false : benchmark variant -- identical pipeline, but no gmem
//   stores at all.  Every upstream op (TMA, MMA, tcgen05.ld, DSMEM exchange)
//   is volatile inline PTX, and the drained values are folded into a per-
//   thread sum anchored by a volatile st.shared to a scratch slot, so neither
//   nvcc nor ptxas can dead-code-eliminate any part of the compute. Measures
//   the pure pipeline without paying for S/P materialization.
//
// Per-CTA resources
// -----------------
//   smem:  kbuf[0..2]   3 x  8 KiB   (128B-swizzled K *half* tiles)
//          qbuf[0..1]   2 x 16 KiB   (linear Q staging)
//          mbarriers + tmem-addr + sink scratch   (~56 KiB total, was 128)
//          COMPUTE_P only: xsend/xrecv 2 x 64 KiB butterfly buffers (~184 KiB)
//   tmem:  cols   0..255  ACC double buffer (2 x 128 fp32 = this CTA's
//                         M-half of the pair accumulator)
//          cols 256..383  Q slots (4 x 32, bf16 pairs)
//          cols 384..511  free (reserved for P/V of the full FA pipeline)
//
// Warp roles (6 warps, 192 threads):
//   warps 0-3 : epilogue (tmem -> gmem) + Q smem -> tmem staging
//   warp  4   : TMA / exchange protocol agent (one elected lane)
//   warp  5   : MMA issue (leader CTAs only; odd CTAs' warp 5 exits)
//
// mbarrier protocol (counts in parentheses; L = on leader only)
// -------------------------------------------------------------
//   kfl[0..3]  (1) : local fill-complete, tx-armed by the OWNER CTA:
//                    0: B0 TMA (8 KiB)   1: B1 TMA
//                    2: B2 recv          3: B0 second recv
//                    (for receives the owner arms, then grants `go`)
//   kf[0..3] L (2) : both halves of step s present; one arrival per half's
//                    TMA warp after its local kfl wait.
//   md[0..3]   (1) : step-s operands consumed; leader tcgen05.commit
//                    *multicast* to the pair after each step's MMA group.
//   go[0..1]   (1) : partner may send into me (recv buffer free + armed);
//                    go[0] covers his send B0 -> my B2, go[1] his B1 -> my B0.
//   qfull[0..1](1) : Q staging buffer landed (tx 16 KiB).
//   qfree[0..1](4) : staging warps done reading qbuf (one elected per warp).
//   q_ready  L (8) : all 4 Q slots staged to tmem in BOTH CTAs of the pair.
//   mainloop[2](1) : accumulator ready; leader commit multicast to the pair.
//   epi[2]   L (2) : both CTAs drained accumulator i (one elected arrival per
//                    CTA after an internal bar.sync of the 4 epilogue warps).
//   xf[0..1]   (1) : COMPUTE_P butterfly: round-r partner's tile landed in my
//                    xrecv (armed expect_tx by me, complete_tx by his copy).
//   xg[0..1]   (1) : COMPUTE_P butterfly: round-r send grant from my partner
//                    (his xrecv is free and armed; remote arrive).
//
// Wait-phase init (parity trick: 1 = first wait passes immediately):
//   kfl 0;  kf 0;  md[1..3] 1 (prev-tile frees), md[0] 0 (this tile);
//   go 0;  qfull 0;  qfree 1;  q_ready 0;  mainloop 0;  epi 1.
//
// Hardware-verification notes (no B200 in this sandbox):
//   * tcgen05.alloc/dealloc.cta_group::2 is executed by BOTH CTAs of the pair
//     here; if the ISA expects leader-only issue, drop the odd-CTA call.
//   * I_DESC encodes M = 256 for cta_group::2 (per-pair M); verify field.
//   * remote arrivals / multicast commits / DSMEM exchange: run first tests
//     under compute-sanitizer --tool synccheck.
//   * tmem base address is assumed 0 after allocating all 512 columns.

#include "common_sm100.cuh"
#include "hamilton_math.cuh"
#include "profiler.h"

#include <cuda_bf16.h>

namespace qfa {

constexpr int NUM_WARPS = 6;
constexpr int TB_SIZE   = NUM_WARPS * WARP_SIZE;   // 192
constexpr int WARP_TMA  = 4;
constexpr int WARP_MMA  = 5;

constexpr int CLUSTER   = 4;     // 2 tcgen05 pairs; CTA r -> component S_r
constexpr int BLOCK_M   = 128;   // Q rows per m-tile (per pair, M_mma = 256)
constexpr int BLOCK_N   = 128;   // K rows per n-tile (64 per CTA of a pair)
constexpr int HEAD_DIM  = 64;    // v1 supports exactly 64 (one swizzle block)
constexpr int MMA_K     = 16;
constexpr int NUM_STEPS = 4;     // Hamilton steps
constexpr int NUM_KBUF  = 3;     // see "why three half buffers" above

static_assert(HEAD_DIM == 64, "head_dim must be 64 (single 128B-swizzle block)");

constexpr int K_HALF_BYTES = (BLOCK_N / 2) * HEAD_DIM * sizeof(nv_bfloat16); // 8192
constexpr int Q_TILE_BYTES = BLOCK_M * HEAD_DIM * sizeof(nv_bfloat16);       // 16384

// smem map (dynamic smem, 1024-aligned base)
constexpr int SMEM_KBUF  = 0;
constexpr int SMEM_QBUF  = SMEM_KBUF + NUM_KBUF * K_HALF_BYTES;   // 24576
constexpr int SMEM_MBAR  = SMEM_QBUF + 2 * Q_TILE_BYTES;          // 57344
constexpr int MB_KFL      = SMEM_MBAR;            // 4 mbars
constexpr int MB_KF       = SMEM_MBAR + 32;       // 4 mbars (leader)
constexpr int MB_MD       = SMEM_MBAR + 64;       // 4 mbars
constexpr int MB_GO       = SMEM_MBAR + 96;       // 2 mbars
constexpr int MB_QFULL    = SMEM_MBAR + 112;      // 2 mbars
constexpr int MB_QFREE    = SMEM_MBAR + 128;      // 2 mbars
constexpr int MB_QREADY   = SMEM_MBAR + 144;      // (leader)
constexpr int MB_MAINLOOP = SMEM_MBAR + 152;      // 2 mbars
constexpr int MB_EPI      = SMEM_MBAR + 168;      // 2 mbars (leader)
constexpr int MB_XF       = SMEM_MBAR + 184;      // 2 mbars (butterfly recv full)
constexpr int MB_XG       = SMEM_MBAR + 200;      // 2 mbars (butterfly send grant)
constexpr int SMEM_TADDR  = SMEM_MBAR + 216;
constexpr int SMEM_SINK   = SMEM_MBAR + 220;      // 4B anti-DCE scratch (STORE_OUT=false)
constexpr int SMEM_BYTES  = SMEM_MBAR + 224;      // 57568  (COMPUTE_P = false)
// COMPUTE_PV only: 4 extra mbars (2x vfull, 2x vfree) live in the existing
// alignment slack between SMEM_BYTES (+224) and the 1024-aligned XSEND (+1024),
// so NO existing offset moves and the S/P layouts are byte-identical.
constexpr int MB_VFULL    = SMEM_MBAR + 224;      // 2 mbars (V tile landed)
constexpr int MB_VFREE    = SMEM_MBAR + 240;      // 2 mbars (V buffer reusable)

// COMPUTE_P only: butterfly-exchange buffers for the cross-CTA |S|^2 reduction
// (one full fp32 tile each; send doubles as the running partial-sum buffer)
constexpr int XCHG_BYTES   = BLOCK_M * BLOCK_N * (int)sizeof(float);    // 65536
constexpr int SMEM_XSEND   = (SMEM_BYTES + 1023) & ~1023;               // 58368
constexpr int SMEM_XRECV   = SMEM_XSEND + XCHG_BYTES;
constexpr int SMEM_BYTES_P = SMEM_XRECV + XCHG_BYTES;                   // 189440 (< 227 KiB)
static_assert(SMEM_BYTES_P <= 227 * 1024,
              "P-mode smem layout exceeds the sm_100a per-CTA opt-in limit");

// COMPUTE_PV only: double-buffered real-V tiles (128x64 bf16, non-swizzled,
// indexed linearly Vsm[i*64+d]) appended after the butterfly recv buffer.
constexpr int V_TILE_BYTES  = BLOCK_N * HEAD_DIM * (int)sizeof(nv_bfloat16); // 16384
constexpr int NUM_VBUF      = 2;
constexpr int SMEM_VBUF     = (SMEM_BYTES_P + 1023) & ~1023;                 // 189440
constexpr int SMEM_BYTES_PV = SMEM_VBUF + NUM_VBUF * V_TILE_BYTES;           // 222208
static_assert(SMEM_BYTES_PV <= 227 * 1024,
              "PV-mode smem layout exceeds the sm_100a per-CTA opt-in limit");

// tmem map (columns; base assumed 0 after allocating all 512)
constexpr int TMEM_ACC = 0;     // 2 x BLOCK_N fp32 (this CTA's M-half)
constexpr int TMEM_Q   = 256;   // 4 slots x (HEAD_DIM/2) bf16-pair columns
constexpr int Q_SLOT_COLS = HEAD_DIM / 2;  // 32

// tcgen05 instruction descriptor: FP32 acc, BF16 A and B, M = 256 (pair), N = 128
constexpr uint32_t I_DESC = (1U << 4U) | (1U << 7U) | (1U << 10U)
                          | ((uint32_t)BLOCK_N >> 3U << 17U)
                          | ((uint32_t)(2 * BLOCK_M) >> 4U << 24U);

// smem descriptor template for the K (B) operand, 128B swizzle, SBO = 8*128;
// OR in (addr >> 4) to finish.  Strides are row-local, so the same template
// serves the 64-row half tiles.  (see matmul_v7 / old/common.h)
constexpr uint64_t K_DESC = (desc_encode(8 * 128) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);

// ---------------------------------------------------------------------------
// Hamilton schedule, (output component, K component) indexed.
// k_comp(p, s): component consumed by pair p at step s.
// Q_IDX/Q_NEG: the term of S_r containing K_k is  (Q_NEG[r][k] ? - : +) Q_{Q_IDX[r][k]} K_k.
// Equivalent to hamilton_math.cuh's per-ring tables under k = (rank - step) & 3:
//   get_q_idx<FORWARD>(r, s) == Q_IDX[r][(r - s) & 3]   (verified offline).
// ---------------------------------------------------------------------------
__host__ __device__ constexpr int k_comp(int p, int s) { return (s + 2 * p) & 3; }

__device__ __constant__ constexpr int Q_IDX[4][4] = {
  {0, 1, 2, 3},   // Sa
  {1, 0, 3, 2},   // Sb
  {2, 3, 0, 1},   // Sc
  {3, 2, 1, 0},   // Sd
};
__device__ __constant__ constexpr bool Q_NEG[4][4] = {
  {false, true,  true,  true },
  {false, false, true,  false},
  {false, false, false, true },
  {false, true,  false, false},
};

// buffer consumed (and filled) at step s:  s0->B0, s1->B1, s2->B2, s3->B0
__host__ __device__ constexpr int buf_of(int s) { return s == 3 ? 0 : s; }

// ---------------------------------------------------------------------------
// smem -> tmem staging of one 16-element Q chunk for one lane (row), with the
// Hamilton sign folded in by flipping bf16 sign bits.
// ---------------------------------------------------------------------------
__device__ __forceinline__
void stage_q_chunk(int src_smem, int dst_tmem, bool negate) {
  uint32_t a[8];
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
              : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(src_smem));
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
              : "=r"(a[4]), "=r"(a[5]), "=r"(a[6]), "=r"(a[7]) : "r"(src_smem + 16));
  if (negate) {
    #pragma unroll
    for (int i = 0; i < 8; i++) a[i] ^= 0x80008000U;  // -x for both bf16 halves
  }
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
              :: "r"(dst_tmem),
                 "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                 "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]));
}

// ---------------------------------------------------------------------------
// anti-DCE anchor for STORE_OUT = false benchmark variants: a volatile-asm
// st.shared makes the whole dependency chain feeding `v` (tcgen05.ld drain,
// squaring, butterfly adds, exp/normalize) live for nvcc AND ptxas, while
// costing one smem store per thread per tile.  All threads hit the same 4-byte
// scratch slot; the race is irrelevant, only the dependency matters.
// ---------------------------------------------------------------------------
__device__ __forceinline__
void sink_store(int sink_smem, float v) {
  asm volatile("st.shared.f32 [%0], %1;" :: "r"(sink_smem), "f"(v) : "memory");
}

// ---------------------------------------------------------------------------
// kernel
// ---------------------------------------------------------------------------
template <bool DO_PROFILE, bool COMPUTE_P, bool STORE_OUT, bool COMPUTE_PV = false>
__global__
__cluster_dims__(CLUSTER, 1, 1)
__launch_bounds__(TB_SIZE)
void qfa_fwd_s_kernel(
  const __grid_constant__ CUtensorMap Q_tmap,   // 2D [4*B*H*T, 64], no swizzle
  const __grid_constant__ CUtensorMap K_tmap,   // 3D 128B-swizzle, 64-row box
  const __grid_constant__ CUtensorMap V_tmap,   // 2D [B*H*T, 64], no swizzle (PV only)
  float *S_ptr,                                 // COMPUTE_P=0: S [4,B,H,T,T] fp32
                                                // COMPUTE_P=1: P [B,H,T,T]   fp32
  float *O_ptr,                                 // COMPUTE_PV: O [B,H,T,64] fp32
  int B, int H, int T,
  int64_t *profiler_ptr,
  int num_entries
) {
  const int tid     = threadIdx.x;
  const int bid     = warp_uniform((int)blockIdx.x);
  const int num_bids = warp_uniform((int)gridDim.x);
  const int warp_id = warp_uniform(tid / WARP_SIZE);
  const int lane_id = tid % WARP_SIZE;

  const int rank    = warp_uniform(cluster_ctarank());
  const int pair    = rank >> 1;          // 0: {0,1}   1: {2,3}
  const int half    = rank & 1;           // which 64-row half of B we hold
  const int leader  = rank & ~1;          // even CTA of the pair issues MMAs
  const int partner = rank ^ 2;           // exchange partner (other pair)
  const uint16_t pair_mask = (uint16_t)(0b11 << (2 * pair));

  const int cluster_id   = bid / CLUSTER;
  const int num_clusters = num_bids / CLUSTER;

  const int n_tiles_seq = T / BLOCK_N;
  const int m_tiles_bh  = T / BLOCK_M;
  const int total_m     = B * H * m_tiles_bh;
  const int BHT         = B * H * T;       // component stride in rows

  Profiler profiler;
  if constexpr (DO_PROFILE) if (elect_sync()) {
    profiler.init(num_entries, profiler_ptr, bid * NUM_WARPS + warp_id);
    profiler.start(ProfilerTag::Setup);
  }

  extern __shared__ __align__(1024) char smem_ptr[];
  const int smem = static_cast<int>(__cvta_generic_to_shared(smem_ptr));

  auto kbuf  = [&](int b) { return smem + SMEM_KBUF + b * K_HALF_BYTES; };
  auto qbuf  = [&](int b) { return smem + SMEM_QBUF + b * Q_TILE_BYTES; };
  auto kfl   = [&](int i) { return smem + MB_KFL + i * 8; };
  auto kf    = [&](int s) { return smem + MB_KF + s * 8; };
  auto md    = [&](int s) { return smem + MB_MD + s * 8; };
  auto go    = [&](int j) { return smem + MB_GO + j * 8; };
  auto qfull = [&](int b) { return smem + MB_QFULL + b * 8; };
  auto qfree = [&](int b) { return smem + MB_QFREE + b * 8; };
  const int q_ready = smem + MB_QREADY;
  auto mainloop_mb = [&](int i) { return smem + MB_MAINLOOP + i * 8; };
  auto epi_mb      = [&](int i) { return smem + MB_EPI + i * 8; };
  auto xf          = [&](int r) { return smem + MB_XF + r * 8; };
  auto xg          = [&](int r) { return smem + MB_XG + r * 8; };
  auto vbuf        = [&](int b) { return smem + SMEM_VBUF + b * V_TILE_BYTES; };
  auto vfull       = [&](int b) { return smem + MB_VFULL + b * 8; };
  auto vfree       = [&](int b) { return smem + MB_VFREE + b * 8; };

  if (warp_id == 0 && elect_sync()) {
    for (int i = 0; i < 4; i++) {
      mbarrier_init(kfl(i), 1);
      mbarrier_init(kf(i), 2);       // one arrival per half of the pair
      mbarrier_init(md(i), 1);       // one multicast commit from the leader
    }
    mbarrier_init(go(0), 1);
    mbarrier_init(go(1), 1);
    for (int r = 0; r < 2; r++) {
      mbarrier_init(xf(r), 1);     // arm-arrive by the owner (expect_tx)
      mbarrier_init(xg(r), 1);     // one remote grant per tile from the round-r partner
    }
    if constexpr (COMPUTE_PV) {
      for (int b = 0; b < NUM_VBUF; b++) {
        mbarrier_init(vfull(b), 1);  // V tile TMA landed (expect_tx by TMA warp)
        mbarrier_init(vfree(b), 1);  // V buffer reusable (1 elected epilogue arrival)
      }
    }
    for (int i = 0; i < 2; i++) {
      mbarrier_init(qfull(i), 1);
      mbarrier_init(qfree(i), 4);    // one elected lane per staging warp
      mbarrier_init(mainloop_mb(i), 1);
      mbarrier_init(epi_mb(i), 2);   // one elected arrival per CTA of the pair
    }
    mbarrier_init(q_ready, 8);       // 4 staging warps x 2 CTAs
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  if (warp_id == WARP_MMA) {
    // allocate all of tmem *before* the cluster barrier: epilogue warps write
    // tmem (Q staging) as soon as the first Q tile lands.
    // NOTE (hw-verify): executed by BOTH CTAs of the pair with cta_group::2.
    tcgen05_alloc<2>(smem + SMEM_TADDR, 512);
  }
  // make mbar init visible cluster-wide before anyone arms a remote mbar
  asm volatile("barrier.cluster.arrive.relaxed.aligned;");
  asm volatile("barrier.cluster.wait.acquire.aligned;");
  if constexpr (DO_PROFILE) if (elect_sync()) profiler.stop();

  // =========================================================================
  if (warp_id == WARP_TMA) {
    if (elect_sync()) {
      // fixed remote (shared::cluster) addresses
      const uint32_t x_kbuf2  = mapa_shared_u32((uint32_t)kbuf(2), partner);
      const uint32_t x_kbuf0  = mapa_shared_u32((uint32_t)kbuf(0), partner);
      const uint32_t x_kfl2   = mapa_shared_u32((uint32_t)kfl(2),  partner);
      const uint32_t x_kfl3   = mapa_shared_u32((uint32_t)kfl(3),  partner);
      const uint32_t x_go0    = mapa_shared_u32((uint32_t)go(0),   partner);
      const uint32_t x_go1    = mapa_shared_u32((uint32_t)go(1),   partner);
      const uint32_t L_kf[NUM_STEPS] = {
        mapa_shared_u32((uint32_t)kf(0), leader),
        mapa_shared_u32((uint32_t)kf(1), leader),
        mapa_shared_u32((uint32_t)kf(2), leader),
        mapa_shared_u32((uint32_t)kf(3), leader),
      };

      const int comp0 = k_comp(pair, 0);   // our two fresh-loaded components
      const int comp1 = k_comp(pair, 1);

      int ph_md   = 1;   // md[1..3] waits are "previous n-tile": pass first
                         // (md[0] is "this n-tile": waited on ph_md ^ 1)
      int ph_fill = 0;   // kfl waits
      int ph_go   = 0;   // go waits
      int qf_ph0 = 1, qf_ph1 = 1;   // qbuf initially free
      int v_ph[NUM_VBUF];           // COMPUTE_PV: vfree waits (1 = initially free)
      #pragma unroll
      for (int b = 0; b < NUM_VBUF; b++) v_ph[b] = 1;

      for (int m = cluster_id; m < total_m; m += num_clusters) {
        const int bh = m / m_tiles_bh;
        const int ml = m % m_tiles_bh;

        // ---- Q: 4 components through the 2-buffer hop -----------------------
        // (overlaps the previous m-tile's tail: staging warps release each
        //  qbuf as soon as it has been read into tmem)
        if constexpr (DO_PROFILE) profiler.start(ProfilerTag::IssueTMA);
        #pragma unroll
        for (int s = 0; s < NUM_STEPS; s++) {
          const int b = s & 1;
          int &qf_ph = b ? qf_ph1 : qf_ph0;
          mbarrier_wait(qfree(b), qf_ph);
          qf_ph ^= 1;
          const int comp = Q_IDX[rank][k_comp(pair, s)];
          mbarrier_arrive_expect_tx(qfull(b), Q_TILE_BYTES);
          tma_2d_g2s(qbuf(b), &Q_tmap, 0, comp * BHT + bh * T + ml * BLOCK_M, qfull(b));
        }
        if constexpr (DO_PROFILE) profiler.stop();

        // ---- K halves: 2 fresh TMA loads + pair<->pair exchange -------------
        const int k_row = bh * T /* + nt*BLOCK_N below */ + half * (BLOCK_N / 2);
        for (int nt = 0; nt < n_tiles_seq; nt++) {
          const int y = k_row + nt * BLOCK_N;

          // ---- V (COMPUTE_PV): TMA the full 128x64 real-V tile of n-tile nt.
          // Independent of the K ring (own buffer + own mbars), so it cannot
          // perturb the K protocol. Every CTA loads its own copy (the epilogue
          // reads all 128 V rows per query row).  Non-swizzled 2D map -> rows
          // land row-major, Vsm[i*64 + d].
          if constexpr (COMPUTE_PV) {
            const int vb = nt % NUM_VBUF;
            mbarrier_wait(vfree(vb), v_ph[vb]);   // buffer reusable
            v_ph[vb] ^= 1;
            mbarrier_arrive_expect_tx(vfull(vb), V_TILE_BYTES);
            tma_2d_g2s(vbuf(vb), &V_tmap, 0, bh * T + nt * BLOCK_N, vfull(vb));
          }

          if constexpr (DO_PROFILE) profiler.start(ProfilerTag::WaitMMA);
          mbarrier_wait_cluster(md(3), ph_md);   // B0 free (prev s3 consumed)
          if constexpr (DO_PROFILE) profiler.stop();
          if constexpr (DO_PROFILE) profiler.start(ProfilerTag::IssueTMA);
          mbarrier_arrive_expect_tx(kfl(0), K_HALF_BYTES);
          tma_3d_g2s<1>(kbuf(0), &K_tmap, 0, comp0 * BHT + y, 0, kfl(0));
          if constexpr (DO_PROFILE) profiler.stop();

          if constexpr (DO_PROFILE) profiler.start(ProfilerTag::WaitMMA);
          mbarrier_wait_cluster(md(1), ph_md);   // B1 free (prev s1 consumed;
                                                 // prev send1 read waited below)
          if constexpr (DO_PROFILE) profiler.stop();
          mbarrier_arrive_expect_tx(kfl(1), K_HALF_BYTES);
          tma_3d_g2s<1>(kbuf(1), &K_tmap, 0, comp1 * BHT + y, 0, kfl(1));

          // B2 free (prev s2 consumed; B2 is never a send source) -> arm the
          // receive and grant the partner his send0.
          mbarrier_wait_cluster(md(2), ph_md);
          mbarrier_arrive_expect_tx(kfl(2), K_HALF_BYTES);
          mbarrier_arrive(x_go0);

          // own halves landed -> tell the leader
          mbarrier_wait(kfl(0), ph_fill);
          mbarrier_arrive(L_kf[0]);

          // send0: our B0 (comp k(p,0)) -> partner's B2 (his step 2)
          if constexpr (DO_PROFILE) profiler.start(ProfilerTag::WaitTMA);
          mbarrier_wait_cluster(go(0), ph_go);
          if constexpr (DO_PROFILE) profiler.stop();
          bulk_copy_s2s(x_kbuf2, kbuf(0), K_HALF_BYTES, x_kfl2);
          bulk_commit_group();

          mbarrier_wait(kfl(1), ph_fill);
          mbarrier_arrive(L_kf[1]);

          // B0 may be overwritten (second fill) only after BOTH the step-0
          // MMA consumed it and our send0 finished *reading* it.
          if constexpr (DO_PROFILE) profiler.start(ProfilerTag::WaitMMA);
          mbarrier_wait_cluster(md(0), ph_md ^ 1);  // this n-tile's s0
          bulk_wait_group_read<0>();                // send0 source read done
          if constexpr (DO_PROFILE) profiler.stop();
          mbarrier_arrive_expect_tx(kfl(3), K_HALF_BYTES);
          mbarrier_arrive(x_go1);

          // send1: our B1 (comp k(p,1)) -> partner's B0 (his step 3)
          if constexpr (DO_PROFILE) profiler.start(ProfilerTag::WaitTMA);
          mbarrier_wait_cluster(go(1), ph_go);
          if constexpr (DO_PROFILE) profiler.stop();
          bulk_copy_s2s(x_kbuf0, kbuf(1), K_HALF_BYTES, x_kfl3);
          bulk_commit_group();

          // received halves landed -> tell the leader
          if constexpr (DO_PROFILE) profiler.start(ProfilerTag::WaitTMA);
          mbarrier_wait(kfl(2), ph_fill);
          mbarrier_arrive(L_kf[2]);
          mbarrier_wait(kfl(3), ph_fill);
          mbarrier_arrive(L_kf[3]);
          bulk_wait_group_read<0>();   // send1 read done: B1 free next n-tile
          if constexpr (DO_PROFILE) profiler.stop();

          ph_md ^= 1;
          ph_fill ^= 1;
          ph_go ^= 1;
        }
      }
    }
  }
  // =========================================================================
  else if (warp_id == WARP_MMA) {
    // only the pair leader issues MMAs; the odd CTA's warp 5 exits here.
    if (half == 0 && elect_sync()) {
      int ph_kf = 0;
      int ph_qready = 0;
      int ph_epi = 1;     // accumulators initially free
      int acc = 0;

      for (int m = cluster_id; m < total_m; m += num_clusters) {
        // Q staged into the *merged* tmem of the pair?
        if constexpr (DO_PROFILE) profiler.start(ProfilerTag::WaitMainloop);
        mbarrier_wait_cluster(q_ready, ph_qready);
        ph_qready ^= 1;
        asm volatile("tcgen05.fence::after_thread_sync;");
        if constexpr (DO_PROFILE) profiler.stop();

        for (int nt = 0; nt < n_tiles_seq; nt++) {
          if constexpr (DO_PROFILE) profiler.start(ProfilerTag::WaitEpilogue);
          mbarrier_wait_cluster(epi_mb(acc), ph_epi);
          asm volatile("tcgen05.fence::after_thread_sync;");
          if constexpr (DO_PROFILE) profiler.stop();

          #pragma unroll
          for (int s = 0; s < NUM_STEPS; s++) {
            if constexpr (DO_PROFILE) profiler.start(ProfilerTag::WaitTMA);
            mbarrier_wait_cluster(kf(s), ph_kf);
            asm volatile("tcgen05.fence::after_thread_sync;");
            if constexpr (DO_PROFILE) profiler.stop();

            if constexpr (DO_PROFILE) profiler.start(ProfilerTag::IssueMMA);
            uint64_t b_desc = K_DESC | ((uint32_t)kbuf(buf_of(s)) >> 4);
            #pragma unroll
            for (int k = 0; k < HEAD_DIM / MMA_K; k++) {
              tcgen05_mma_f16_tmem<2>(TMEM_ACC + acc * BLOCK_N,
                                      TMEM_Q + s * Q_SLOT_COLS + k * (MMA_K / 2),
                                      b_desc, I_DESC, (s | k) != 0);
              b_desc += (32 >> 4);   // next MMA_K chunk: +32 bytes
            }
            // step-s operands consumed: free both CTAs' buffers
            tcgen05_commit_mcast<2>(md(s), pair_mask);
            if constexpr (DO_PROFILE) profiler.stop();
          }
          // accumulator ready in both CTAs' tmem halves
          tcgen05_commit_mcast<2>(mainloop_mb(acc), pair_mask);

          ph_kf ^= 1;
          acc ^= 1;
          if (acc == 0) ph_epi ^= 1;
        }
      }
    }
  }
  // =========================================================================
  else {
    // epilogue warps 0-3: Q smem -> tmem staging, then ACC tmem -> gmem
    auto epilogue_sync = []() {
      asm volatile("bar.sync %0, %1;" :: "r"(1), "r"(4 * WARP_SIZE) : "memory");
    };
    const uint32_t L_q_ready = mapa_shared_u32((uint32_t)q_ready, leader);
    const uint32_t L_epi[2]  = { mapa_shared_u32((uint32_t)epi_mb(0), leader),
                                 mapa_shared_u32((uint32_t)epi_mb(1), leader) };

    // butterfly-exchange remote addresses; round-r partner = rank ^ (1 << r)
    // (rank^1 = pair sibling, rank^2 = the other pair -- after both rounds
    //  every CTA holds sum over all 4 component CTAs)
    [[maybe_unused]] uint32_t x_recv[2] = {}, x_xf[2] = {}, x_xg[2] = {};
    if constexpr (COMPUTE_P) {
      #pragma unroll
      for (int r = 0; r < 2; r++) {
        const int p = rank ^ (1 << r);
        x_recv[r] = mapa_shared_u32((uint32_t)(smem + SMEM_XRECV), p);
        x_xf[r]   = mapa_shared_u32((uint32_t)xf(r), p);
        x_xg[r]   = mapa_shared_u32((uint32_t)xg(r), p);
      }
    }
    int ph_x = 0;

    int qfull_ph0 = 0, qfull_ph1 = 0;
    int mainloop_ph = 0;
    int acc = 0;

    // COMPUTE_PV per-thread online-softmax state (thread tid owns query row
    // ml*128+tid; o[] accumulates O[row, 0:64]). vfull_ph tracks the V mbars.
    int vfull_ph[NUM_VBUF];
    if constexpr (COMPUTE_PV) {
      #pragma unroll
      for (int b = 0; b < NUM_VBUF; b++) vfull_ph[b] = 0;
    }

    for (int m = cluster_id; m < total_m; m += num_clusters) {
      const int bh = m / m_tiles_bh;
      const int ml = m % m_tiles_bh;

      // COMPUTE_PV: reset the online accumulator for this query row.
      float o[COMPUTE_PV ? HEAD_DIM : 1];
      [[maybe_unused]] float m_run = -INFINITY, l_run = 0.0f;
      if constexpr (COMPUTE_PV) {
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; d++) o[d] = 0.0f;
      }

      // ---- stage Q into tmem (sign folded in) ----------------------------
      // safe vs the previous m-tile's MMAs: we only get here after draining
      // its last accumulator, which orders us after the MMA's final commit.
      if constexpr (DO_PROFILE) if (elect_sync()) profiler.start(ProfilerTag::Setup);
      #pragma unroll
      for (int s = 0; s < NUM_STEPS; s++) {
        const int b = s & 1;
        int &qfull_ph = b ? qfull_ph1 : qfull_ph0;
        mbarrier_wait(qfull(b), qfull_ph);   // all 4 staging warps wait
        qfull_ph ^= 1;

        const bool neg = Q_NEG[rank][k_comp(pair, s)];
        const int row_smem = qbuf(b) + (warp_id * WARP_SIZE + lane_id) * (HEAD_DIM * 2);
        #pragma unroll
        for (int c = 0; c < HEAD_DIM / MMA_K; c++) {
          const int dst = ((warp_id * WARP_SIZE) << 16)
                        | (TMEM_Q + s * Q_SLOT_COLS + c * (MMA_K / 2));
          stage_q_chunk(row_smem + c * (MMA_K * 2), dst, neg);
        }
        // smem was read synchronously into registers: qbuf(b) is reusable
        if (elect_sync()) mbarrier_arrive(qfree(b));
      }
      asm volatile("tcgen05.wait::st.sync.aligned;");
      asm volatile("tcgen05.fence::before_thread_sync;");  // visible to MMA
      if (elect_sync()) mbarrier_arrive(L_q_ready);        // 8 arrivals total
      if constexpr (DO_PROFILE) if (elect_sync()) profiler.stop();

      // ---- drain accumulators, one per n-tile -----------------------------
      // COMPUTE_P=0: this CTA's component slice of S [4,B,H,T,T]
      // COMPUTE_P=1: P [B,H,T,T] -- identical in all 4 CTAs after the
      //              butterfly, so CTA r stores only its warp_id == rank
      //              32-row stripe and P is written exactly once per cluster.
      const int64_t s_base = COMPUTE_P ? (int64_t)bh * T * T
                                       : ((int64_t)rank * B * H + bh) * T * T;
      for (int nt = 0; nt < n_tiles_seq; nt++) {
        if constexpr (DO_PROFILE) if (elect_sync()) profiler.start(ProfilerTag::WaitMainloop);
        if (warp_id == 0)
          mbarrier_wait_cluster(mainloop_mb(acc), mainloop_ph);
        epilogue_sync();
        asm volatile("tcgen05.fence::after_thread_sync;");
        if constexpr (DO_PROFILE) if (elect_sync()) profiler.stop();

        if constexpr (DO_PROFILE) if (elect_sync()) profiler.start(ProfilerTag::Epilogue);
        const int g_row = ml * BLOCK_M + tid;            // tid < 128 here
        // Only the S/P stores use out_row; in PV mode S_ptr is a dummy, so do
        // NOT form this (OOB) pointer.
        [[maybe_unused]] float *out_row =
            COMPUTE_PV ? nullptr : (S_ptr + s_base + (int64_t)g_row * T + nt * BLOCK_N);

        if constexpr (!COMPUTE_P) {
          // ---- S stage: stream chunks straight from tmem to gmem ----------
          [[maybe_unused]] float sink = 0.0f;
          #pragma unroll
          for (int n = 0; n < BLOCK_N / 16; n++) {
            float v[16];
            const int t_addr = ((warp_id * WARP_SIZE) << 16)
                             | (TMEM_ACC + acc * BLOCK_N + n * 16);
            asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
              "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n\t"
              "tcgen05.wait::ld.sync.aligned;"
              : "=f"(v[0]),  "=f"(v[1]),  "=f"(v[2]),  "=f"(v[3]),
                "=f"(v[4]),  "=f"(v[5]),  "=f"(v[6]),  "=f"(v[7]),
                "=f"(v[8]),  "=f"(v[9]),  "=f"(v[10]), "=f"(v[11]),
                "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
              : "r"(t_addr));
            if constexpr (STORE_OUT) {
              float4 *dst = reinterpret_cast<float4 *>(out_row + n * 16);
              dst[0] = make_float4(v[0],  v[1],  v[2],  v[3]);
              dst[1] = make_float4(v[4],  v[5],  v[6],  v[7]);
              dst[2] = make_float4(v[8],  v[9],  v[10], v[11]);
              dst[3] = make_float4(v[12], v[13], v[14], v[15]);
            } else {
              #pragma unroll
              for (int i = 0; i < 16; i++) sink += v[i];
            }
          }
          if constexpr (!STORE_OUT) sink_store(smem + SMEM_SINK, sink);
          if constexpr (DO_PROFILE) if (elect_sync()) profiler.stop();

          // accumulator drained: aggregate within the CTA, then one elected
          // arrival on the LEADER's epi barrier (count 2 = both CTAs).
          epilogue_sync();
          if (warp_id == 0 && elect_sync()) mbarrier_arrive(L_epi[acc]);
        } else {
          // ---- P stage: butterfly |S|^2 reduction + softmax ---------------
          // 1) drain this thread's full tile row into registers (row == tid,
          //    so all row reductions below are thread-local: no shuffles).
          float v[BLOCK_N];
          #pragma unroll
          for (int n = 0; n < BLOCK_N / 16; n++) {
            const int t_addr = ((warp_id * WARP_SIZE) << 16)
                             | (TMEM_ACC + acc * BLOCK_N + n * 16);
            asm volatile(
              "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
              "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n\t"
              "tcgen05.wait::ld.sync.aligned;"
              : "=f"(v[n*16+0]),  "=f"(v[n*16+1]),  "=f"(v[n*16+2]),  "=f"(v[n*16+3]),
                "=f"(v[n*16+4]),  "=f"(v[n*16+5]),  "=f"(v[n*16+6]),  "=f"(v[n*16+7]),
                "=f"(v[n*16+8]),  "=f"(v[n*16+9]),  "=f"(v[n*16+10]), "=f"(v[n*16+11]),
                "=f"(v[n*16+12]), "=f"(v[n*16+13]), "=f"(v[n*16+14]), "=f"(v[n*16+15])
              : "r"(t_addr));
          }
          // tmem accumulator is free as soon as the loads are done: release
          // the MMA pipeline *before* the long butterfly + softmax tail.
          epilogue_sync();
          if (warp_id == 0 && elect_sync()) mbarrier_arrive(L_epi[acc]);

          // 2) butterfly XOR exchange across the 4 component CTAs.
          //    send buffer doubles as the running partial sum; after round 0
          //    it holds the pair sum, after round 1 (in regs) the full sum.
          float *xs = reinterpret_cast<float *>(smem_ptr + SMEM_XSEND) + tid * BLOCK_N;
          float *xr = reinterpret_cast<float *>(smem_ptr + SMEM_XRECV) + tid * BLOCK_N;
          #pragma unroll
          for (int i = 0; i < BLOCK_N; i++) xs[i] = v[i] * v[i];
          // generic-proxy smem writes must be fenced before the async-proxy
          // bulk copy reads them (executed by every writing thread)
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          epilogue_sync();

          #pragma unroll
          for (int r = 0; r < 2; r++) {
            if (warp_id == 0 && elect_sync()) {
              // arm my receive, grant my round-r partner, await my own grant,
              // then push my (partial-)sums into the partner's recv buffer.
              mbarrier_arrive_expect_tx(xf(r), XCHG_BYTES);
              mbarrier_arrive(x_xg[r]);
              mbarrier_wait_cluster(xg(r), ph_x);
              bulk_copy_s2s(x_recv[r], (uint32_t)(smem + SMEM_XSEND), XCHG_BYTES, x_xf[r]);
              bulk_commit_group();
              // partner's data landed in my recv; my send fully read out
              mbarrier_wait_cluster(xf(r), ph_x);
              bulk_wait_group_read<0>();
            }
            epilogue_sync();
            if (r == 0) {
              #pragma unroll
              for (int i = 0; i < BLOCK_N; i++) xs[i] += xr[i];   // pair sum
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              epilogue_sync();
            } else if constexpr (!COMPUTE_PV) {
              // full |S|^2 across all 4 components; hardware sqrt (P stage).
              #pragma unroll
              for (int i = 0; i < BLOCK_N; i++) {
                const float ss = xs[i] + xr[i];
                v[i] = ss > 1e-6f ? ss * rsqrtf(ss) : 0.0f;
              }
            }
            // COMPUTE_PV: leave the full |S|^2 in smem (xs[i]+xr[i]); the PV
            // two-pass online softmax below reads it directly, so no v[128].
          }
          ph_x ^= 1;

          if constexpr (!COMPUTE_PV) {
            // 3) per-128-tile softmax (P stage; matches sm_120 / qfa_fwd_p).
            float mx = v[0];
            #pragma unroll
            for (int i = 1; i < BLOCK_N; i++) mx = fmaxf(mx, v[i]);
            float l = 0.0f;
            #pragma unroll
            for (int i = 0; i < BLOCK_N; i++) {
              v[i] = exp2f((v[i] - mx) * 1.44269504f);
              l += v[i];
            }
            const float inv = 1.0f / (l + 1e-6f);
            #pragma unroll
            for (int i = 0; i < BLOCK_N; i++) v[i] *= inv;

            // 4) store one copy of P per cluster (CTA r writes the rank-th
            //    32-row stripe) -- or anchor the chain when benchmarking.
            if constexpr (STORE_OUT) {
              if (warp_id == rank) {
                #pragma unroll
                for (int n = 0; n < BLOCK_N / 4; n++)
                  reinterpret_cast<float4 *>(out_row)[n] =
                    make_float4(v[4*n], v[4*n+1], v[4*n+2], v[4*n+3]);
              }
            } else {
              float sink = 0.0f;
              #pragma unroll
              for (int i = 0; i < BLOCK_N; i++) sink += v[i];
              sink_store(smem + SMEM_SINK, sink);
            }
            if constexpr (DO_PROFILE) if (elect_sync()) profiler.stop();
          } else {
            // ============== COMPUTE_PV: fused online-softmax O = P @ V ========
            // |S|[tid,key i] = sqrt(xs[i]+xr[i] + eps)  (eps UNDER sqrt, to
            // match backward.py L=sqrt(s+EPS)). scale = 1 (kernel uses none).
            // PASS 1: running max of THIS tile's |S| over the 128 keys.
            float m_tile = -INFINITY;
            #pragma unroll
            for (int i = 0; i < BLOCK_N; i++) {
              const float si = sqrtf(xs[i] + xr[i] + 1e-6f);
              m_tile = fmaxf(m_tile, si);
            }
            // online (m, l) update; nt==0 has m_run=-inf so seed from m_tile.
            const float m_new = (nt == 0) ? m_tile : fmaxf(m_run, m_tile);
            const float corr  = (nt == 0) ? 0.0f
                                          : exp2f((m_run - m_new) * 1.44269504f);
            #pragma unroll
            for (int d = 0; d < HEAD_DIM; d++) o[d] *= corr;   // rescale prior O
            l_run = l_run * corr;
            m_run = m_new;

            // wait for this n-tile's V tile; the mbarrier acquire orders the
            // async-proxy TMA write before our generic-proxy ld.shared (no
            // extra proxy fence needed -- complete_tx + acquire suffice).
            const int vb = nt % NUM_VBUF;
            mbarrier_wait(vfull(vb), vfull_ph[vb]);
            vfull_ph[vb] ^= 1;
            const nv_bfloat16 *Vs =
                reinterpret_cast<const nv_bfloat16 *>(smem_ptr + SMEM_VBUF
                                                      + vb * V_TILE_BYTES);
            // PASS 2: p_i = exp2((|S|_i - m_new)*log2e); accumulate p_i*V[i,:].
            #pragma unroll 4
            for (int i = 0; i < BLOCK_N; i++) {
              const float si = sqrtf(xs[i] + xr[i] + 1e-6f);
              const float p  = exp2f((si - m_new) * 1.44269504f);
              l_run += p;
              const nv_bfloat16 *vr = Vs + i * HEAD_DIM;
              #pragma unroll
              for (int d = 0; d < HEAD_DIM; d++)
                o[d] += p * __bfloat162float(vr[d]);
            }
            // release this V buffer (single elected arrival; the trailing
            // epilogue_sync guarantees all 4 warps finished reading it).
            if constexpr (DO_PROFILE) if (elect_sync()) profiler.stop();
          }
          // keep the CTA's warps together: nobody may re-enter the next
          // tile's exchange (re-arm xf / regrant xg) before every warp has
          // finished reading this tile's recv buffer.
          epilogue_sync();
          if constexpr (COMPUTE_PV) {
            if (warp_id == 0 && elect_sync())
              mbarrier_arrive(vfree(nt % NUM_VBUF));
          }
        }

        acc ^= 1;
        if (acc == 0) mainloop_ph ^= 1;
      }

      // ---- COMPUTE_PV: normalize O by the running denom and store O[row,:] ---
      // All 4 CTAs hold identical o[] (|S| identical post-butterfly, V loaded
      // identically), so rank 0 alone writes; each of its 128 threads writes
      // its own query row. O is [B,H,T,64], row = ml*128 + tid.
      if constexpr (COMPUTE_PV) {
        const float inv = 1.0f / (l_run + 1e-6f);
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; d++) o[d] *= inv;
        if constexpr (STORE_OUT) {
          if (rank == 0) {
            const int g_row = ml * BLOCK_M + tid;
            float *o_row = O_ptr + ((int64_t)bh * T + g_row) * HEAD_DIM;
            #pragma unroll
            for (int d = 0; d < HEAD_DIM / 4; d++)
              reinterpret_cast<float4 *>(o_row)[d] =
                make_float4(o[4*d], o[4*d+1], o[4*d+2], o[4*d+3]);
          }
        } else {
          float sink = 0.0f;
          #pragma unroll
          for (int d = 0; d < HEAD_DIM; d++) sink += o[d];
          sink_store(smem + SMEM_SINK, sink);
        }
      }
    }

    // keep our smem/mbars alive until every CTA's trailing remote arrivals
    // (go grants, kf arrivals, multicast commits, exchange sends) have landed.
    // TMA/MMA warps have exited: exited threads count as arrived.
    asm volatile("barrier.cluster.arrive.aligned;");      // release
    asm volatile("barrier.cluster.wait.acquire.aligned;");

    if (warp_id == 0)
      tcgen05_dealloc<2>(0, 512);   // hw-verify: both CTAs execute (see alloc)
  }

  if constexpr (DO_PROFILE) if (elect_sync()) profiler.flush();
}

}  // namespace qfa

// ---------------------------------------------------------------------------
// host launcher (torch-free; the torch binding lives in qfa_torch.cpp)
// ---------------------------------------------------------------------------
#if !defined(__CUDACC_RTC__)

#include <algorithm>

void qfa_fwd_launch(
  const nv_bfloat16 *Q_ptr,   // [4, B, H, T, 64] bf16, contiguous
  const nv_bfloat16 *K_ptr,   // [4, B, H, T, 64] bf16, contiguous
  const nv_bfloat16 *V_ptr,   // [B, H, T, 64]    bf16, contiguous (PV; else null)
  float *S_ptr,               // compute_p=0: S [4,B,H,T,T]; =1: P [B,H,T,T]
                              // store_out=0 / PV: untouched (1-elem dummy is fine)
  float *O_ptr,               // compute_pv=1: O [B,H,T,64] (else null)
  int B, int H, int T,
  bool compute_p,             // butterfly |S| reduction + per-tile softmax
  bool compute_pv,            // fused online-softmax O = P @ V (implies compute_p)
  bool store_out,             // false: benchmark variant, no gmem stores
  int64_t *profiler_ptr,      // nullptr -> no profiling
  int num_entries
) {
  using namespace qfa;

  const uint64_t rows = 4ULL * B * H * T;
  CUtensorMap Q_tmap, K_tmap, V_tmap;
  init_tmap_2d_simple(&Q_tmap, Q_ptr, rows, HEAD_DIM, BLOCK_M, HEAD_DIM,
                      CU_TENSOR_MAP_SWIZZLE_NONE);
  init_tmap_3d_128B(&K_tmap, K_ptr, rows, HEAD_DIM, BLOCK_N / 2, HEAD_DIM);
  // V is real [B,H,T,64]; non-swizzled 2D map -> linear Vsm[i*64+d] in smem.
  // Non-PV launches never dereference V_tmap; encode a valid dummy off Q_ptr.
  if (compute_pv) {
    const uint64_t v_rows = (uint64_t)B * H * T;
    init_tmap_2d_simple(&V_tmap, V_ptr, v_rows, HEAD_DIM, BLOCK_N, HEAD_DIM,
                        CU_TENSOR_MAP_SWIZZLE_NONE);
  } else {
    init_tmap_2d_simple(&V_tmap, Q_ptr, rows, HEAD_DIM, BLOCK_M, HEAD_DIM,
                        CU_TENSOR_MAP_SWIZZLE_NONE);
  }

  int dev = 0, sms = 0;
  check_cuda(cudaGetDevice(&dev));
  check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));

  const int total_m = B * H * (T / BLOCK_M);
  const int num_clusters = std::max(1, std::min(sms / CLUSTER, total_m));
  const int grid = num_clusters * CLUSTER;
  const int smem = compute_pv ? SMEM_BYTES_PV
                 : compute_p  ? SMEM_BYTES_P : SMEM_BYTES;
  const bool prof = profiler_ptr != nullptr;

  auto run = [&](auto kern) {
    check_cuda(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<grid, TB_SIZE, smem>>>(Q_tmap, K_tmap, V_tmap, S_ptr, O_ptr,
                                  B, H, T, profiler_ptr, num_entries);
  };
  if (compute_pv) {
    // PV implies COMPUTE_P (S + butterfly path); profiling-off in v1.
    if (store_out) run(qfa_fwd_s_kernel<false, true, true,  true>);
    else           run(qfa_fwd_s_kernel<false, true, false, true>);
  } else if (!prof) {
    if      (!compute_p &&  store_out) run(qfa_fwd_s_kernel<false, false, true >);
    else if (!compute_p && !store_out) run(qfa_fwd_s_kernel<false, false, false>);
    else if ( compute_p &&  store_out) run(qfa_fwd_s_kernel<false, true,  true >);
    else                               run(qfa_fwd_s_kernel<false, true,  false>);
  } else {
    if      (!compute_p &&  store_out) run(qfa_fwd_s_kernel<true,  false, true >);
    else if (!compute_p && !store_out) run(qfa_fwd_s_kernel<true,  false, false>);
    else if ( compute_p &&  store_out) run(qfa_fwd_s_kernel<true,  true,  true >);
    else                               run(qfa_fwd_s_kernel<true,  true,  false>);
  }
  check_cuda(cudaGetLastError());
}

// back-compat wrapper (original S-stage entry point)
void qfa_fwd_s_launch(
  const nv_bfloat16 *Q_ptr, const nv_bfloat16 *K_ptr, float *S_ptr,
  int B, int H, int T, int64_t *profiler_ptr, int num_entries
) {
  qfa_fwd_launch(Q_ptr, K_ptr, /*V=*/nullptr, S_ptr, /*O=*/nullptr, B, H, T,
                 /*compute_p=*/false, /*compute_pv=*/false, /*store_out=*/true,
                 profiler_ptr, num_entries);
}

#endif  // !__CUDACC_RTC__
