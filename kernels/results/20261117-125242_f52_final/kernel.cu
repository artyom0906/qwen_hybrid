// Hybrid QSA+CSA attention, gathered forward.  Contract: hybrid_attn/sparse.py::gathered_attention.
//
//   O[b,h,t,:] = sum_j P[j] * Vsrc_j,   P = softmax_j( scale * Q[b,h,t,:] . Ksrc_j  (+ bias[h] for compressed slots) )
//   slots j:  raw_idx[b,t,0..Nr)  -> rows of K/V   [B,Hkv,T ,D]
//             cmp_idx[b,t,0..Nc)  -> rows of Kc/Vc [B,Hkv,NB,D]        index -1 = empty slot
//   query head h reads KV head h / (H/Hkv).  All tensors bf16, contiguous; bias fp32 [H]; output bf16 [B,H,Tq,D].
//
// PORT STEPS 1 - 3: both GEMMs on tcgen05 CTA PAIRS (cta_group::2), after examples/b200_tcgen05 (matmul_v7 with
// CTA_GROUP = 2, qfa_fwd_sm100 for A in tensor memory).  One unit = one (b, kv head, query) per CTA, one CTA per SM;
// a cluster of 2 = two neighbouring units.  M = 256 over the pair's merged tmem: unit r's rep = H/Hkv head rows are
// rows 0..rep-1 of CTA r's tmem (rows r*128.. of the MMA).  CTA 0 issues every MMA; one multicast tcgen05.commit per
// tile arrives on an mbarrier in both CTAs; barrier.cluster orders both CTAs' gathers / st before an MMA group.
//   Q     own head rows -> own tmem (tcgen05.st), A operand; rows >= rep are zero
//   K     score tile: N = 2*TS slots, B split along N over the pair's smem: each CTA gathers TS of its OWN slots, laid
//         out as examples (TMA SWIZZLE_128B of init_tmap_3d_128B): D/64 blocks of [TS rows x 128 B], 16-byte chunk c
//         of row r stored at chunk c ^ (r & 7)
//   S     per tile D/16 x tcgen05.mma.cta_group::2.kind::f16 (K = 16 each), fp32 accumulator in tmem columns
//         [0, 2*TS); the columns of the other CTA's slots are a by-product that is never read.  CTA r drains its own
//         columns [r*TS, r*TS + TS) with tcgen05.ld into its fp32 logits (one accumulator row per lane = head).
//         The drain reads no gmem: its empty-slot mask is the slot list ix[] in smem (below), the logit rows have a
//         stride of NP = N rounded up to 16, so 16 scores = 4 int4 index loads + 4 float4 stores
//   ix    the slot lists of BOTH units of the pair, read from gmem once: ix[2][NP], -1 = empty / row padding / dead
//         unit.  No gather has a gmem load in front of an address or a branch: the K gather takes 8 indices from
//         smem, issues the 8 row-chunk loads and then stores them (an empty slot copies row 0: its column is masked
//         by the drain); the V^T gather reads its 8 indices as 2 int4 and issues its 8 loads unconditionally
//   softmax: all threads, one pass, P left UNNORMALISED.  The row max comes from the score drain (a running max
//         over the logits it stores); thread tid takes float4 chunks of head tid % rep: e = exp(x - max) as 4 bf16 in
//         the first 8 B of the same 16 B chunk (slot j of a row at byte (j / 4) * 16 + (j % 4) * 2), and its partial
//         sum of the ROUNDED e to smem.  O = sum_j bf16(e_j) V_j / sum_j bf16(e_j): the O drain scales its row
//   P     per tile of TV slots: own e as bf16 -> own tmem (tcgen05.st), A operand with K = slots.  Unit r
//         uses columns 256 + r*128..; they are ZERO in the other CTA, so an MMA group of unit r adds 0 to the rows of
//         the other unit and the two units can share the accumulator columns
//   V^T   N = D split along N over the pair's smem: CTA c holds dims [c*D/2, c*D/2 + D/2) of the transposed tile of
//         BOTH units (region r of its tile area): TV/64 blocks of [D/2 rows x 128 B = 64 slots], same 128B swizzle.
//         8 slots x 8 dims are read as 8 uint4, transposed in registers and written as 8 uint4; empty and padding
//         slots are written as zeros (P is 0 there, but 0 x stale smem must not be NaN): selected after the load
//   O     per tile, per unit: slots/16 x tcgen05.mma.cta_group::2 (N = D, K = 16 slots), accumulated over all tiles in
//         tmem columns [0, D); one tcgen05.ld drain per CTA -> bf16 -> out
// tmem: all 512 columns in both CTAs (accumulator 0..255, Q then P of unit 0 at 256.., P of unit 1 at 384..).
// TV = 256 on B200 (128 when the logits are large, k_raw = K_B), TS = min(TV, 128).
// An odd number of units is padded with a dead unit (no slots, no output).
// Shapes the tcgen05 path does not cover (D % 64, D > 256, logits that do not fit next to a tile, unaligned pointers)
// run the plain-CUDA baseline kernel below.
// On other architectures than sm_100 (the workstation's sm_120) the mma + ld pair is emulated in scalar code from the
// same smem tiles (the V^T halves through the peer's smem), so the gather / tile / pair scaffolding can be checked
// locally; timings of that are meaningless.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdint>

typedef __nv_bfloat16 bf16;

struct Args {
    const bf16 *q, *k, *v, *kc, *vc;
    const int *raw_idx, *cmp_idx;
    const float *bias;
    bf16 *out;
    float scale;
    int B, H, Hkv, T, Tq, NB, D, Nr, Nc, TN;
};

#define NT 256

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100
#define HFA_TCGEN05 1
#else
#define HFA_TCGEN05 0
#endif

// ---- stage 2: softmax per head (fp32), in place in lg[rep][stride >= N], one thread per head
__device__ __forceinline__ void softmax_rows(const Args &a, float *lg, int stride) {
    const int rep = a.H / a.Hkv, N = a.Nr + a.Nc;
    if (threadIdx.x < rep) {
        float *row = lg + threadIdx.x * stride, mx = -INFINITY, sum = 0.f;
        for (int j = 0; j < N; ++j) mx = fmaxf(mx, row[j]);
        for (int j = 0; j < N; ++j) { row[j] = __expf(row[j] - mx); sum += row[j]; }
        const float inv = 1.f / sum;
        for (int j = 0; j < N; ++j) row[j] *= inv;
    }
}

// ---- stage 3 of the baseline: O = P V, one output column per thread
__device__ __forceinline__ void pv_scalar(const Args &a, const float *lg, const int *ri, const int *ci, const bf16 *vb,
                                          const bf16 *vcb, size_t qrow0) {
    const int rep = a.H / a.Hkv, N = a.Nr + a.Nc;
    for (int d = threadIdx.x; d < a.D; d += NT) {
        float acc[32];
        for (int r = 0; r < rep; ++r) acc[r] = 0.f;
        for (int j = 0; j < N; ++j) {
            const bool raw = j < a.Nr;
            const int idx = raw ? ri[j] : ci[j - a.Nr];
            if (idx < 0) continue;
            const float x = __bfloat162float(((raw ? vb : vcb) + (size_t)idx * a.D)[d]);
            for (int r = 0; r < rep; ++r) acc[r] += lg[r * N + j] * x;
        }
        for (int r = 0; r < rep; ++r) a.out[qrow0 + (size_t)r * a.Tq * a.D + d] = __float2bfloat16(acc[r]);
    }
}

// ---- fallback: plain CUDA, no tensor cores, any architecture / shape
__global__ void hfa_fwd_baseline(Args a) {
    extern __shared__ float lg[];                       // [rep][N]
    const int rep = a.H / a.Hkv, N = a.Nr + a.Nc;
    const int t = blockIdx.x % a.Tq, g = (blockIdx.x / a.Tq) % a.Hkv, b = blockIdx.x / (a.Tq * a.Hkv);
    const int *ri = a.raw_idx + ((size_t)b * a.Tq + t) * a.Nr, *ci = a.cmp_idx + ((size_t)b * a.Tq + t) * a.Nc;
    const bf16 *kb = a.k + ((size_t)b * a.Hkv + g) * a.T * a.D, *vb = a.v + ((size_t)b * a.Hkv + g) * a.T * a.D;
    const bf16 *kcb = a.kc + ((size_t)b * a.Hkv + g) * a.NB * a.D, *vcb = a.vc + ((size_t)b * a.Hkv + g) * a.NB * a.D;
    const size_t qrow0 = (((size_t)b * a.H + (size_t)g * rep) * a.Tq + t) * a.D;  // head r: + r*Tq*D

    for (int j = threadIdx.x; j < N; j += NT) {         // logits: one slot per thread
        const bool raw = j < a.Nr;
        const int idx = raw ? ri[j] : ci[j - a.Nr];
        if (idx < 0) { for (int r = 0; r < rep; ++r) lg[r * N + j] = -INFINITY; continue; }
        const bf16 *krow = (raw ? kb : kcb) + (size_t)idx * a.D;
        for (int r = 0; r < rep; ++r) {
            const bf16 *qrow = a.q + qrow0 + (size_t)r * a.Tq * a.D;
            float s = 0.f;
            for (int d = 0; d < a.D; ++d) s += __bfloat162float(qrow[d]) * __bfloat162float(krow[d]);
            lg[r * N + j] = s * a.scale + (raw ? 0.f : a.bias[g * rep + r]);
        }
    }
    __syncthreads();
    softmax_rows(a, lg, N);
    __syncthreads();
    pv_scalar(a, lg, ri, ci, vb, vcb, qrow0);
}

// ---- sm_100a helpers, copied from examples/b200_tcgen05/common.h / common_sm100.cuh
__device__ inline uint32_t elect_sync() {
    uint32_t pred = 0;
    asm volatile("{\n\t.reg .pred %%px;\n\telect.sync _|%%px, %1;\n\t@%%px mov.s32 %0, 1;\n\t}" : "+r"(pred) : "r"(0xFFFFFFFF));
    return pred;
}
__device__ inline void mbarrier_init(int mbar_addr, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mbar_addr), "r"(count));
}
__device__ inline void mbarrier_wait(int mbar_addr, int phase) {
    uint32_t ticks = 0x989680;
    asm volatile("{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
                 "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, %2;\n\t"
                 "@P1 bra.uni DONE;\n\tbra.uni LAB_WAIT;\n\tDONE:\n\t}" :: "r"(mbar_addr), "r"(phase), "r"(ticks));
}
// D (tmem) (+)= A (tmem) x B (smem)^T over a CTA pair: M = 256 (rows 128.. in the odd CTA's tmem), B split along N
// over the two CTAs' smem; bf16 inputs, fp32 accumulate.  Issued by CTA 0 only.
__device__ inline void tcgen05_mma2_f16_tmem(int taddr, int a_tmem, uint64_t b_desc, uint32_t i_desc, int enable_input_d) {
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;\n\t}"
                 :: "r"(taddr), "r"(a_tmem), "l"(b_desc), "r"(i_desc), "r"(enable_input_d));
}
// all MMAs issued so far done -> one arrival on the mbarrier at this smem offset in BOTH CTAs of the pair
__device__ inline void tcgen05_commit2_mcast(int mbar_addr) {
    const int16_t cta_mask = 3;
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                 :: "r"(mbar_addr), "h"(cta_mask) : "memory");
}
__device__ inline constexpr uint64_t desc_encode(uint64_t x) { return (x & 0x3'FFFFULL) >> 4ULL; }
// every thread of both CTAs of the pair
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

constexpr int T_ACC = 0, T_Q = 256, T_PW = 128, T_COLS = 512;   // tmem columns: accumulator; Q, then P of unit r at T_Q + r*T_PW
constexpr int SM_PAD = 64;                              // mbarrier (8 B) + tmem base slot (4 B) between tiles and ix / lg
// M of a pair MMA: rows 0..127 in CTA 0's tmem, 128..255 in CTA 1's.  (M = 128 with the same row placement gives wrong
// results on the B200 and only 3.7 % less time, iter 3.)
constexpr int PAIR_M = 256;

// byte offset in a score tile of 16-byte chunk `ch` (8 bf16) of slot row `r`; TS rows per block
__device__ __forceinline__ int tile_off(int TS, int r, int ch) {
    return (ch >> 3) * (TS * 128) + r * 128 + (((ch & 7) ^ (r & 7)) << 4);
}

// element e (0..7) of the 8 bf16 in x
__device__ __forceinline__ uint32_t bf_el(const uint4 &x, int e) {
    const uint32_t w = e < 2 ? x.x : e < 4 ? x.y : e < 6 ? x.z : x.w;
    return (w >> ((e & 1) * 16)) & 0xFFFFu;
}
// two fp32 -> two bf16 (round to nearest) in one word, `lo` at the lower address
__device__ __forceinline__ uint32_t bf_pack(float lo, float hi) {
    return (uint32_t)__bfloat16_as_ushort(__float2bfloat16(lo)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(hi)) << 16);
}

struct Unit {                                            // one (b, kv head, query)
    const int *ri, *ci;                                  // its slot lists
    const bf16 *kb, *vb, *kcb, *vcb;                     // K / V / Kc / Vc of its KV head
    size_t qrow0;                                        // row of its first head in q / out; head r: + r*Tq*D
    int h0;                                              // its first query head
    bool live;                                           // false: the padding unit of an odd number of units
};
__device__ __forceinline__ Unit unit_of(const Args &a, int u) {
    const int rep = a.H / a.Hkv;
    Unit x;
    x.live = u < a.B * a.Hkv * a.Tq;
    if (!x.live) u = 0;                                  // valid pointers; a dead unit reads no slot and writes nothing
    const int t = u % a.Tq, g = (u / a.Tq) % a.Hkv, b = u / (a.Tq * a.Hkv);
    x.ri = a.raw_idx + ((size_t)b * a.Tq + t) * a.Nr, x.ci = a.cmp_idx + ((size_t)b * a.Tq + t) * a.Nc;
    x.kb = a.k + ((size_t)b * a.Hkv + g) * a.T * a.D, x.vb = a.v + ((size_t)b * a.Hkv + g) * a.T * a.D;
    x.kcb = a.kc + ((size_t)b * a.Hkv + g) * a.NB * a.D, x.vcb = a.vc + ((size_t)b * a.Hkv + g) * a.NB * a.D;
    x.qrow0 = (((size_t)b * a.H + (size_t)g * rep) * a.Tq + t) * a.D;
    x.h0 = g * rep;
    return x;
}
// row index of slot j of a unit, -1 = empty (also past N and in a dead unit)
__device__ __forceinline__ int slot_idx(const Args &a, const Unit &x, int j) {
    if (!x.live || j >= a.Nr + a.Nc) return -1;
    return j < a.Nr ? x.ri[j] : x.ci[j - a.Nr];
}

__global__ __cluster_dims__(2, 1, 1) void hfa_fwd_pair(Args a) {
    extern __shared__ __align__(1024) char sm[];        // [tiles: TV x 512 B][mbar, tmem base][ix: 2 x NP int][lg: rep x NP fp32][rst: 32 + NT fp32]
    const int rep = a.H / a.Hkv, N = a.Nr + a.Nc, TV = a.TN, TS = TV < 128 ? TV : 128, cpr = a.D / 8, Dh = a.D / 2;
    const int NP = (N + 15) & ~15;                       // logit row stride: 16 logits = 64 B, aligned
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int rank;                                            // 0 / 1 in the pair; unit = blockIdx.x
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(rank));
    const Unit un0 = unit_of(a, blockIdx.x - rank), un1 = unit_of(a, blockIdx.x - rank + 1), me = rank ? un1 : un0;
    int *ix = (int *)(sm + TV * 512 + SM_PAD);           // [2][NP] slot lists of the pair's units, 16 B aligned rows
    const int *ixm = ix + rank * NP;                     // the own unit's
    float *lg = (float *)(ix + 2 * NP);
    float *rmx = lg + rep * NP, *psum = rmx + 32;        // per head: row max, later 1 / sum; per thread: partial sum
    float mx = -INFINITY;                                // threads < rep: running max of the own head's logits
    const float bias = a.bias[me.h0 + (tid < rep ? tid : 0)];
    // slot lists of both units, once from gmem: row index, -1 = empty (also the row padding and a dead unit).
    // Read after the first barrier only.
    for (int j = tid; j < 2 * NP; j += NT) {
        const int r = j >= NP;
        ix[j] = slot_idx(a, r ? un1 : un0, j - r * NP);
    }
    auto logit = [&](int j, float s, int m) {           // logit of slot j for head `tid` from its score and slot index
        return m < 0 ? -INFINITY : s * a.scale + (j < a.Nr ? 0.f : bias);
    };

#if HFA_TCGEN05
    const int smem = (int)__cvta_generic_to_shared(sm), mbar = smem + TV * 512, tslot = mbar + 8;
    if (warp == 0 && elect_sync()) {
        mbarrier_init(mbar, 1);                          // CTA 0's multicast commit of a tile's MMAs -> all threads
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    } else if (warp == 1) {                              // issued by both CTAs of the pair, as in the examples
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(tslot), "r"(T_COLS) : "memory");
    }
    cluster_sync();
    const int tb = *(const volatile int *)(sm + TV * 512 + 8);   // tmem base written by the alloc
    // st / ld address the CTA's own 128 rows as lanes 0..127 in both CTAs (examples/qfa_fwd_sm100)
    const int trow = tb + ((warp * 32) << 16);

    // Q -> tmem: thread = accumulator row (lane of warp); rows >= rep are zero.  16 bf16 = 8 columns per st.
    if (warp < 4) {
        const uint32_t *qrow = (const uint32_t *)(a.q + me.qrow0 + (size_t)(tid < rep ? tid : 0) * a.Tq * a.D);
        const uint32_t live = tid < rep && me.live ? 0xFFFFFFFFu : 0u;
        for (int i = 0; i < a.D / 16; ++i) {
            uint32_t w[8];
            for (int e = 0; e < 8; ++e) w[e] = qrow[i * 8 + e] & live;
            asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                         :: "r"(trow + T_Q + i * 8), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]),
                            "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(w[7]));
        }
        asm volatile("tcgen05.wait::st.sync.aligned;");
        asm volatile("tcgen05.fence::before_thread_sync;");     // visible to tcgen05.mma after the next sync
    }
    const uint32_t s_desc = (1U << 4U) | (1U << 7U) | (1U << 10U)        // D fp32, A bf16, B bf16 (both K-major)
                          | ((uint32_t)(2 * TS) >> 3U << 17U) | ((uint32_t)PAIR_M >> 4U << 24U);   // N = 2*TS, M = PAIR_M
    int parity = 0;
#else
    __syncthreads();                                     // ix written
#endif

    // ---- scores.  Per tile: TS own slots per CTA, one MMA group over the pair.
    const int g_r0 = tid / cpr, g_c0 = tid % cpr, g_dr = NT / cpr, g_dc = NT % cpr;   // chunk tid + i*NT -> (row, chunk)
    for (int t0 = 0; t0 < N; t0 += TS) {
        // gather the K rows of own slots [t0, t0 + TS) into the tile: chunk c = tid + i*NT is 16 B chunk c % cpr of
        // row c / cpr (D = 256: a warp copies one 512 B row per i).  GB chunks per batch: the indices from smem, the
        // GB gmem loads, then the stores, so a thread waits for one gmem round trip per batch.  An empty slot copies
        // row 0 and rows past N are left as they are: a score column depends on its own row only, and those
        // columns are masked by the drain (empty) or not drained (past N).
        constexpr int GB = 8;
        for (int r = g_r0, ch = g_c0; r < TS && t0 + r < N;) {
            int rr[GB], cc[GB];
            const uint4 *src[GB];
            uint4 x[GB];
            #pragma unroll
            for (int i = 0; i < GB; ++i) {
                rr[i] = r, cc[i] = ch;
                r += g_dr, ch += g_dc;
                if (ch >= cpr) ch -= cpr, ++r;
                const int j = rr[i] < TS && t0 + rr[i] < N ? t0 + rr[i] : 0;   // not stored: any valid row
                const int idx = ixm[j];
                src[i] = (const uint4 *)((j < a.Nr ? me.kb : me.kcb) + (size_t)(idx < 0 ? 0 : idx) * a.D) + cc[i];
            }
            #pragma unroll
            for (int i = 0; i < GB; ++i) x[i] = *src[i];
            #pragma unroll
            for (int i = 0; i < GB; ++i)
                if (rr[i] < TS && t0 + rr[i] < N) *(uint4 *)(sm + tile_off(TS, rr[i], cc[i])) = x[i];
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");     // generic smem writes -> tcgen05.mma
        cluster_sync();                                  // both halves of the tile written; the previous drains done
#if HFA_TCGEN05
        if (rank == 0 && warp == 0 && elect_sync()) {
            asm volatile("tcgen05.fence::after_thread_sync;");
            for (int k1 = 0; k1 < a.D / 64; ++k1)       // k1: the [TS x 64] block, k2: 16 columns of it
                for (int k2 = 0; k2 < 4; ++k2) {
                    const uint64_t b_desc = desc_encode(smem + k1 * TS * 128 + k2 * 32) | (desc_encode(8 * 128) << 32ULL)
                                          | (1ULL << 46ULL) | (2ULL << 61ULL);   // SBO 1024, 128B swizzle
                    tcgen05_mma2_f16_tmem(tb + T_ACC, tb + T_Q + k1 * 32 + k2 * 8, b_desc, s_desc, (k1 | k2) != 0);
                }
            tcgen05_commit2_mcast(mbar);
        }
        mbarrier_wait(mbar, parity);                     // MMAs of this tile done: tile reusable, scores readable
        parity ^= 1;
        if (warp == 0) {                                 // own rows 0..31 = lanes of warp 0, own columns rank*TS..
            asm volatile("tcgen05.fence::after_thread_sync;");
            for (int n = 0; n < TS / 16 && t0 + n * 16 < N; ++n) {
                float s[16];
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                             "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                             : "=f"(s[0]), "=f"(s[1]), "=f"(s[2]), "=f"(s[3]), "=f"(s[4]), "=f"(s[5]), "=f"(s[6]), "=f"(s[7]),
                               "=f"(s[8]), "=f"(s[9]), "=f"(s[10]), "=f"(s[11]), "=f"(s[12]), "=f"(s[13]), "=f"(s[14]), "=f"(s[15])
                             : "r"(trow + T_ACC + rank * TS + n * 16));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                if (lane < rep) {                        // j0 % 16 == 0 and j0 < N: the 16 logits stay inside the row
                    const int j0 = t0 + n * 16;
                    const int4 m0 = ((const int4 *)(ixm + j0))[0], m1 = ((const int4 *)(ixm + j0))[1],
                               m2 = ((const int4 *)(ixm + j0))[2], m3 = ((const int4 *)(ixm + j0))[3];
                    const int m[16] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w,
                                       m2.x, m2.y, m2.z, m2.w, m3.x, m3.y, m3.z, m3.w};
                    float l[16], h[4];
                    #pragma unroll
                    for (int e = 0; e < 16; ++e) l[e] = logit(j0 + e, s[e], m[e]);
                    float4 *dst = (float4 *)(lg + lane * NP + j0);
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        dst[e] = make_float4(l[4 * e], l[4 * e + 1], l[4 * e + 2], l[4 * e + 3]);
                        h[e] = fmaxf(fmaxf(l[4 * e], l[4 * e + 1]), fmaxf(l[4 * e + 2], l[4 * e + 3]));
                    }
                    mx = fmaxf(mx, fmaxf(fmaxf(h[0], h[1]), fmaxf(h[2], h[3])));   // row max for the softmax
                }
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
        }
        // no sync here: the other warps gather the next tile while warp 0 drains; the next MMA group (which
        // overwrites the accumulator) is behind the cluster barrier that warp 0 of both CTAs joins after its drain
#else
        if (tid < rep) {                                 // emulation of mma + ld from the own half of the tile
            const bf16 *qrow = a.q + me.qrow0 + (size_t)tid * a.Tq * a.D;
            for (int r = 0; r < TS && t0 + r < N; ++r) {
                float s = 0.f;
                for (int ch = 0; ch < cpr; ++ch) {
                    const bf16 *kr = (const bf16 *)(sm + tile_off(TS, r, ch));
                    for (int e = 0; e < 8; ++e) s += __bfloat162float(qrow[ch * 8 + e]) * __bfloat162float(kr[e]);
                }
                lg[tid * NP + t0 + r] = logit(t0 + r, s, ixm[t0 + r]);
                mx = fmaxf(mx, lg[tid * NP + t0 + r]);
            }
            if (t0 + TS >= N)                            // the drain of the tcgen05 path writes the row padding too
                for (int j = N; j < NP; ++j) lg[tid * NP + j] = -INFINITY;
        }
        __syncthreads();
#endif
    }
    // ---- softmax, unnormalised: e = exp(x - row max) as bf16, in place (4 bf16 in the first 8 B of their float4)
    if (tid < rep) rmx[tid] = mx;
    __syncthreads();                                     // all logits and the row maxima written
    if (me.live) {                                       // (a dead unit has no finite logit; its P is never stored)
        const int h = tid % rep, nth = (NT - h + rep - 1) / rep;   // head of this thread, threads on that head
        const float m = rmx[h];
        float4 *row = (float4 *)(lg + h * NP);
        float sum = 0.f;
        for (int c = tid / rep; c < NP / 4; c += nth) {
            const float4 x = row[c];
            const uint32_t w0 = bf_pack(__expf(x.x - m), __expf(x.y - m)), w1 = bf_pack(__expf(x.z - m), __expf(x.w - m));
            *(unsigned long long *)(row + c) = (unsigned long long)w0 | ((unsigned long long)w1 << 32);
            sum += (__uint_as_float((w0 & 0xFFFFu) << 16) + __uint_as_float(w0 & 0xFFFF0000u))    // of the rounded e
                 + (__uint_as_float((w1 & 0xFFFFu) << 16) + __uint_as_float(w1 & 0xFFFF0000u));
        }
        psum[tid] = sum;
    }
    __syncthreads();
    float inv = 0.f;                                     // threads < rep: 1 / sum of the own head's row
    if (tid < rep && me.live) {
        float sum = 0.f;
        for (int i = tid; i < NT; i += rep) sum += psum[i];
        inv = 1.f / sum;
        rmx[tid] = inv;                                  // (read by the emulation only, after the next barrier)
    }

    // ---- O = P V.  Per tile of TV slots and per unit r of the pair: V^T of r's slots -> smem (D/2 dims in each CTA),
    // P of r -> r's tmem, one MMA per 16 slots; O accumulates in tmem (rows of unit r in CTA r).
    const int upq = (TV >> 6) * Dh;                      // gather units per query in this CTA
#if HFA_TCGEN05
    const uint32_t o_desc = (1U << 4U) | (1U << 7U) | (1U << 10U)        // D fp32, A bf16, B bf16 (both K-major)
                          | ((uint32_t)a.D >> 3U << 17U) | ((uint32_t)PAIR_M >> 4U << 24U);  // N = D, M = PAIR_M
    if (warp < 4) {                                      // the P columns of both units: zero in all 128 own rows
        for (int i = 0; i < 2 * T_PW / 8; ++i)
            asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %1, %1, %1, %1, %1, %1, %1};"
                         :: "r"(trow + T_Q + i * 8), "r"(0));
        asm volatile("tcgen05.wait::st.sync.aligned;");
        asm volatile("tcgen05.fence::before_thread_sync;");
    }
    __syncthreads();                                     // warp 0 overwrites its rows below
#else
    float oacc[32];                                      // emulation: thread = output column, persists over the tiles
    for (int r = 0; r < rep; ++r) oacc[r] = 0.f;
#endif
    for (int t0 = 0; t0 < N; t0 += TV) {
        const int nsl = N - t0 < TV ? N - t0 : TV, nch = (nsl + 15) >> 4;   // slots and 16-slot MMA chunks of the tile
        // gather V^T, own half of the dims, both units: unit = (r, block kb of 64 slots, 8-slot chunk c, 8-dim group
        // dg); a warp takes 8 chunks x 4 dim groups, so its 16-byte stores spread over all the banks of the 128 B rows.
        for (int u = tid; u < 2 * upq; u += NT) {
            const int r = u / upq, ur = u - r * upq, kb = ur / Dh, rem = ur - kb * Dh, c = rem & 7, dg = rem >> 3;
            if (kb * 8 + c >= nch * 2) continue;         // chunk not read by any MMA of this tile
            const bf16 *xv = r ? un1.vb : un0.vb, *xvc = r ? un1.vcb : un0.vcb;
            const int j0 = t0 + (kb * 8 + c) * 8;        // slots j0..j0+7 < NP, j0 % 8 == 0: the indices are 2 int4
            const int4 i0 = *(const int4 *)(ix + r * NP + j0), i1 = *(const int4 *)(ix + r * NP + j0 + 4);
            const int id[8] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
            uint4 in[8];
            #pragma unroll
            for (int s = 0; s < 8; ++s)                  // 8 loads in flight; an empty slot reads row 0
                in[s] = ((const uint4 *)((j0 + s < a.Nr ? xv : xvc) + (size_t)(id[s] < 0 ? 0 : id[s]) * a.D))[rank * (Dh >> 3) + dg];
            #pragma unroll
            for (int s = 0; s < 8; ++s)
                if (id[s] < 0) in[s] = make_uint4(0, 0, 0, 0);
            char *rows = sm + r * (TV * 256) + kb * (Dh * 128) + dg * 1024;   // rows (= own dims) dg*8.. of block kb
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                *(uint4 *)(rows + e * 128 + ((c ^ e) << 4)) =
                    make_uint4(bf_el(in[0], e) | (bf_el(in[1], e) << 16), bf_el(in[2], e) | (bf_el(in[3], e) << 16),
                               bf_el(in[4], e) | (bf_el(in[5], e) << 16), bf_el(in[6], e) | (bf_el(in[7], e) << 16));
        }
#if HFA_TCGEN05
        if (warp == 0) {                                 // own e of the tile -> tmem rows 0..31 (lane = head), 16 slots per st
            // 4 slots = the first 8 B of a float4 of the row; slots past N are exp(-inf) = 0 up to NP >= t0 + 16 * nch
            const float4 *prow = (const float4 *)(lg + (lane < rep ? lane : 0) * NP + t0);
            const uint32_t on = lane < rep && me.live ? 0xFFFFFFFFu : 0u;
            for (int i = 0; i < nch; ++i) {
                uint32_t w[8];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const unsigned long long p = *(const unsigned long long *)(prow + i * 4 + e);
                    w[2 * e] = (uint32_t)p & on, w[2 * e + 1] = (uint32_t)(p >> 32) & on;
                }
                asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                             :: "r"(trow + T_Q + rank * T_PW + i * 8), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]),
                                "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(w[7]));
            }
            asm volatile("tcgen05.wait::st.sync.aligned;");
            asm volatile("tcgen05.fence::before_thread_sync;");
        }
#endif
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        cluster_sync();                                  // both halves of both V^T tiles and both P written
#if HFA_TCGEN05
        if (rank == 0 && warp == 0 && elect_sync()) {
            asm volatile("tcgen05.fence::after_thread_sync;");
            for (int r = 0; r < 2; ++r)                  // unit r's slots; the other unit's rows of A are zero
                for (int i = 0; i < nch; ++i) {          // i >> 2: the [D/2 x 64 slots] block, i & 3: 16 slots of it
                    const uint64_t b_desc = desc_encode(smem + r * (TV * 256) + (i >> 2) * (Dh * 128) + (i & 3) * 32)
                                          | (desc_encode(8 * 128) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                    tcgen05_mma2_f16_tmem(tb + T_ACC, tb + T_Q + r * T_PW + i * 8, b_desc, o_desc, (t0 | r | i) != 0);
                }
            tcgen05_commit2_mcast(mbar);
        }
        mbarrier_wait(mbar, parity);                     // MMAs of this tile done: tiles and P columns reusable
        parity ^= 1;
#else
        if (tid < a.D) {                                 // emulation of st + mma: the bf16 e as the st stores them
            const int h = tid / Dh, dl = tid - h * Dh;   // dim tid of the own unit's tile: row dl in CTA h
            const char *tile = (const char *)cooperative_groups::this_cluster().map_shared_rank(sm, h) + rank * (TV * 256);
            for (int j = 0; j < nch * 16; ++j) {
                const float x = __bfloat162float(*(const bf16 *)(tile + (j >> 6) * (Dh * 128) + dl * 128
                                                                 + ((((j >> 3) & 7) ^ (dl & 7)) << 4) + (j & 7) * 2));
                if (j >= nsl && x != 0.f) oacc[0] = NAN; // padding slots must have been zeroed
                for (int r = 0; r < rep; ++r)
                    oacc[r] += __bfloat162float(*(const bf16 *)((const char *)(lg + r * NP) + ((t0 + j) >> 2) * 16
                                                                + ((t0 + j) & 3) * 2)) * x;
            }
        }
        cluster_sync();                                  // the peer read this CTA's tiles
#endif
    }
#if HFA_TCGEN05
    if (warp == 0) {                                     // drain O: own accumulator rows 0..31 = lanes of warp 0
        asm volatile("tcgen05.fence::after_thread_sync;");
        for (int n = 0; n < a.D / 16; ++n) {
            float s[16];
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                         "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                         : "=f"(s[0]), "=f"(s[1]), "=f"(s[2]), "=f"(s[3]), "=f"(s[4]), "=f"(s[5]), "=f"(s[6]), "=f"(s[7]),
                           "=f"(s[8]), "=f"(s[9]), "=f"(s[10]), "=f"(s[11]), "=f"(s[12]), "=f"(s[13]), "=f"(s[14]), "=f"(s[15])
                         : "r"(trow + T_ACC + n * 16));
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            if (lane < rep && me.live) {
                uint4 *dst = (uint4 *)(a.out + me.qrow0 + (size_t)lane * a.Tq * a.D + n * 16);
                #pragma unroll
                for (int e = 0; e < 16; ++e) s[e] *= inv;   // P was not normalised
                dst[0] = make_uint4(bf_pack(s[0], s[1]), bf_pack(s[2], s[3]), bf_pack(s[4], s[5]), bf_pack(s[6], s[7]));
                dst[1] = make_uint4(bf_pack(s[8], s[9]), bf_pack(s[10], s[11]), bf_pack(s[12], s[13]), bf_pack(s[14], s[15]));
            }
        }
        asm volatile("tcgen05.fence::before_thread_sync;");
    }
    cluster_sync();                                      // all tmem reads of both CTAs done before the dealloc
    if (warp == 1) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(tb), "r"(T_COLS));
#else
    if (tid < a.D && me.live)
        for (int r = 0; r < rep; ++r) a.out[me.qrow0 + (size_t)r * a.Tq * a.D + tid] = __float2bfloat16(oacc[r] * rmx[r]);
#endif
}

extern "C" int hfa_fwd(const void *q, const void *k, const void *v, const void *kc, const void *vc,
                       const int *raw_idx, const int *cmp_idx, const float *bias, void *out, float scale,
                       int B, int H, int Hkv, int T, int Tq, int NB, int D, int Nr, int Nc) {
    if (H % Hkv || H / Hkv > 32) return -1;
    Args a{(const bf16 *)q, (const bf16 *)k, (const bf16 *)v, (const bf16 *)kc, (const bf16 *)vc, raw_idx, cmp_idx,
           bias, (bf16 *)out, scale, B, H, Hkv, T, Tq, NB, D, Nr, Nc, 0};
    const size_t lgb0 = (size_t)(H / Hkv) * (Nr + Nc) * sizeof(float);                 // baseline: [rep][N]
    const size_t lgb = ((size_t)(H / Hkv + 2) * ((Nr + Nc + 15) & ~15) + 32 + NT) * sizeof(float);  // pair: ix[2][NP] + lg[rep][NP] + row max [32] + partial sums [NT]
    int dev = 0, cap = 0;                                // 227 KiB on B200; less on the workstation (emulated path)
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cap, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return -2;
    // largest V^T tile (TV slots per unit) that fits next to the logits (B200: 256 slots, 128 at k_raw = K_B)
    // (a multiple of 64: the V^T tile is made of blocks of 64 slots)
    if (D % 64 == 0 && D <= 256 && Nr + Nc > 0 && (((uintptr_t)q | (uintptr_t)k | (uintptr_t)kc | (uintptr_t)v |
                                                    (uintptr_t)vc | (uintptr_t)out) & 15) == 0)
        for (int tn = 256; tn >= 64 && !a.TN; tn /= 2)
            if ((size_t)tn * 512 + SM_PAD + lgb <= (size_t)cap) a.TN = tn;
    if (a.TN) {
        // a CTA takes all 512 tmem columns, so it must be alone on its SM: ask for more than half of the smem
        size_t smem = (size_t)a.TN * 512 + SM_PAD + lgb;
        if (smem < (size_t)cap / 2 + 1024) smem = (size_t)cap / 2 + 1024;
        cudaError_t e = cudaFuncSetAttribute(hfa_fwd_pair, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (e != cudaSuccess) return (int)e;
        const int units = B * Hkv * Tq;                  // clusters of 2: an odd count gets a dead unit
        hfa_fwd_pair<<<(units + 1) & ~1, NT, smem>>>(a);
        return (int)cudaGetLastError();
    }
    cudaError_t e = cudaFuncSetAttribute(hfa_fwd_baseline, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)lgb0);
    if (e != cudaSuccess) return (int)e;
    hfa_fwd_baseline<<<B * Hkv * Tq, NT, lgb0>>>(a);
    return (int)cudaGetLastError();
}
