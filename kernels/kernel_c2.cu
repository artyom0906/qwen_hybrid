// Hybrid QSA+CSA attention, gathered forward.  Contract: hybrid_attn/sparse.py::gathered_attention (see kernel.cu).
//
// CUDA + inline PTX rewrite of the CuTe DSL forward `frost_qsa_fprop_hyb_sm100` (kernels/nv/hqsa/kernels/
// fprop_sm100.py), structure and descriptor constants taken from its dumped PTX (kernels/nv/dump/fprop_hyb_host.ptx).
//
// One CTA per (batch, KV head, query), no cluster.  Roles (NT = 800 threads):
//   warps 0..7    softmax: thread = key `lane` (0..127) of the 128-key tile x column group (group 0: query heads
//                 0..7, group 1: heads 8..15); online softmax in the log2 domain, P^T written to smem, the O
//                 accumulators in tensor memory rescaled when the running max moves
//   warps 8..23   gather: per tile 8 rows each = 2 quads x 4 boxes of 64 columns by TMA gather4
//   warp 24       MMA: S^T[128 keys, 16 heads] = Ktile . Q^T (M=128, N=16, K=256) and
//                 O^T[2 x 128 dims, 16 heads] += Vtile^T . P^T (two halves, M=128, N=16, K=128 keys)
// Pipeline: ring of 3 K/V tiles (K0, K1, V0, K2, V1, ...), 2 score / P^T stages, mbarriers:
//   kv_full[3] (16 gather warps + tx bytes)   kv_empty[3] (MMA commit)
//   s_full[2] (MMA commit)   s_empty[2] (256 softmax threads)   p_full[2] (256 threads)   value_done[2] (commit)
//   release (256 threads: O drained, tmem may be freed)
// The list of a query: raw slots [0, Nr), padded with empty slots to Nr4 = a multiple of 4, then the Nc compressed
// slots: a gather quad never mixes the two tables.
// Entry point `hfa_fwd` (signature fixed).  sm_100a only.
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

typedef __nv_bfloat16 bf16;

struct Args {
    const bf16 *q, *k, *v, *kc, *vc;
    const int *raw_idx, *cmp_idx;
    const float *bias;
    bf16 *out;
    float scale;
    int B, H, Hkv, T, Tq, NB, D, Nr, Nc;
};

#define D_ 256
#define NQ 16            // head columns = MMA N
#define TILE 128         // keys per tile = MMA M of the score GEMM
#define KV_ST 3
#define S_ST 2
#define SM_WARPS 8
#define GA_WARPS 16
#define SM_LANES 256
#define NT ((SM_WARPS + GA_WARPS + 1) * 32)
#define KV_BYTES (TILE * D_ * 2)             // 65536
#define OFF_SQ 0                             // [4 blocks][16 rows][128 B]
#define OFF_SP (NQ * D_ * 2)                 // 8192: [S_ST][128 keys][32 B]
#define OFF_KV (OFF_SP + S_ST * TILE * NQ * 2)  // 16384
#define OFF_MISC (OFF_KV + KV_ST * KV_BYTES) // 212992
#define LOG2E 1.4426950408889634f

__device__ __forceinline__ uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void *src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float exp2_fast(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) {  // {hi, lo} packed, round to nearest
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ void mbar_init(uint32_t addr, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(addr), "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint32_t addr, int parity) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
#ifndef NO_WAIT_HINT
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 1;\n\t"
#else
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n\t"
#endif
        "@P1 bra.uni DONE;\n\t"
        "bra.uni LAB_WAIT;\n\t"
        "DONE:\n\t"
        "}" ::"r"(addr),
        "r"(parity)
        : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t addr) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(addr) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t addr, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(bytes) : "memory");
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
// rows r0..r3 (-1 = out of bounds -> zeros) x 64 columns at column x -> 4 x 128 B at dst (hardware 128B swizzle)
__device__ __forceinline__ void tma_gather4(uint32_t dst, const void *map, uint32_t mbar, int x, int r0, int r1, int r2, int r3) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint "
        "[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;" ::"r"(dst),
        "l"(map), "r"(x), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(mbar), "l"(0x14F0000000000000ull)
        : "memory");
}
__device__ __forceinline__ void mma1(uint32_t tmem_d, uint64_t ad, uint64_t bd, uint32_t idesc, int acc) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%0], %1, %2, %3, p;\n\t"
        "}" ::"r"(tmem_d),
        "l"(ad), "l"(bd), "r"(idesc), "r"(acc)
        : "memory");
}
__device__ __forceinline__ void commit1(uint32_t mbar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(mbar) : "memory");
}
__device__ __forceinline__ void tmem_ld8(uint32_t taddr, float *x) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n\t"
        "tcgen05.wait::ld.sync.aligned;"
        : "=f"(x[0]), "=f"(x[1]), "=f"(x[2]), "=f"(x[3]), "=f"(x[4]), "=f"(x[5]), "=f"(x[6]), "=f"(x[7])
        : "r"(taddr)
        : "memory");
}
__device__ __forceinline__ void tmem_st8(uint32_t taddr, const float *x) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%8], {%0, %1, %2, %3, %4, %5, %6, %7};" ::"f"(x[0]), "f"(x[1]),
                 "f"(x[2]), "f"(x[3]), "f"(x[4]), "f"(x[5]), "f"(x[6]), "f"(x[7]), "r"(taddr)
                 : "memory");
}
__device__ __forceinline__ void tmem_st_wait() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }

// one thread of the (converged) warp: the compiler then issues the warp-level ops under it once, with no
// per-thread elect loop (as cute::elect_one_sync)
__device__ __forceinline__ bool elect_one() {
    uint32_t p;
    asm volatile(
        "{\n\t"
        ".reg .pred P;\n\t"
        "elect.sync _|P, 0xffffffff;\n\t"
        "selp.u32 %0, 1, 0, P;\n\t"
        "}"
        : "=r"(p));
    return p != 0;
}

struct Pipe {  // PipelineState of the CuTe kernel: stage index and phase parity of the next use
    int idx, phase;
    __device__ __forceinline__ void adv(int stages) {
        if (++idx == stages) { idx = 0; phase ^= 1; }
    }
};

__global__ void __launch_bounds__(NT, 1)
    hfa_fwd_c2(Args a, const __grid_constant__ CUtensorMap tk, const __grid_constant__ CUtensorMap tkc,
               const __grid_constant__ CUtensorMap tv, const __grid_constant__ CUtensorMap tvc) {
    // aligned by declaration, not by pointer arithmetic: the compiler keeps the accesses in the shared address
    // space (LDS / STS instead of generic LD / ST)
    extern __shared__ __align__(1024) unsigned char smem[];
    const uint32_t sbase = __shfl_sync(0xffffffffu, smem_u32(smem), 0);
    float *red = (float *)(smem + OFF_MISC);                 // [192] per-warp maxima (2 stages x 64) and sums (64)
    uint64_t *bars = (uint64_t *)(red + 192);
    const uint32_t b0 = smem_u32(bars);
    const uint32_t b_kv_full = b0, b_kv_empty = b0 + 8 * KV_ST, b_s_full = b_kv_empty + 8 * KV_ST,
                   b_s_empty = b_s_full + 8 * S_ST, b_p_full = b_s_empty + 8 * S_ST, b_vdone = b_p_full + 8 * S_ST,
                   b_release = b_vdone + 8 * S_ST, b_q_full = b_release + 8;
    uint32_t *tmem_slot = (uint32_t *)(bars + 2 * KV_ST + 4 * S_ST + 2);
    int *sidx = (int *)(tmem_slot + 2);                      // [N] global row of each list entry, -1 = empty

    // lane 0's value broadcast = a warp-uniform value for the compiler (no WARPSYNC before the aligned ops)
    const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), wl = tid & 31;
#ifdef FORCE_TILES
    const int rep = a.H / a.Hkv, Nr4 = (a.Nr + 3) & ~3, N = Nr4 + a.Nc, tiles = FORCE_TILES;
#else
    const int rep = a.H / a.Hkv, Nr4 = (a.Nr + 3) & ~3, N = Nr4 + a.Nc, tiles = (N + TILE - 1) / TILE;
#endif
    const int qi = blockIdx.x;
    const int t = qi % a.Tq, g = (qi / a.Tq) % a.Hkv, b = qi / (a.Tq * a.Hkv);
#ifdef LAYOUT_THD  // q, out [Tq, H, D]; k, v [T, Hkv, D]; kc, vc [NB, Hkv, D]  (B = 1), as the CuTe kernel
    const int rowk = 0, rowc = 0, gx = g * D_;
    const size_t qrow0 = ((size_t)t * a.H + (size_t)g * rep) * (size_t)D_, qstep = D_;
#else
    const int rowk = (b * a.Hkv + g) * a.T, rowc = (b * a.Hkv + g) * a.NB, gx = 0;
    const size_t qrow0 = (((size_t)b * a.H + (size_t)g * rep) * a.Tq + t) * (size_t)D_, qstep = (size_t)a.Tq * D_;
#endif

#if defined(EARLY) && EARLY == 0
    return;
#endif
    // ---- setup
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < KV_ST; ++s) { mbar_init(b_kv_full + 8 * s, GA_WARPS); mbar_init(b_kv_empty + 8 * s, 1); }
#pragma unroll
        for (int s = 0; s < S_ST; ++s) {
            mbar_init(b_s_full + 8 * s, 1);
            mbar_init(b_s_empty + 8 * s, SM_LANES);
            mbar_init(b_p_full + 8 * s, SM_LANES);
            mbar_init(b_vdone + 8 * s, 1);
        }
        mbar_init(b_release, SM_LANES);
        mbar_init(b_q_full, SM_LANES);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    const int *ri = a.raw_idx + ((size_t)b * a.Tq + t) * a.Nr, *ci = a.cmp_idx + ((size_t)b * a.Tq + t) * a.Nc;
    auto entry_row = [&](int j) -> int {  // list entry -> global row of the K/V (Kc/Vc) map, -1 = empty
        int row = -1;
        if (j < a.Nr) { const int x = ri[j]; if (x >= 0) row = rowk + x; }
        else if (j >= Nr4 && j < N) { const int x = ci[j - Nr4]; if (x >= 0) row = rowc + x; }
        return row;
    };
    if (tid < SM_LANES) {  // Q tile [16 rows x D], 128B-swizzled K-major, rows >= rep zero
        for (int c = tid; c < NQ * 32; c += SM_LANES) {
            const int r = c >> 5, ch = c & 31;
            const bf16 *src = a.q;
            int bytes = 0;
            if (r < rep) { src = a.q + qrow0 + (size_t)r * qstep + ch * 8; bytes = 16; }
            cp_async16(sbase + OFF_SQ + (uint32_t)((ch >> 3) * NQ * 128 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, bytes);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    for (int j = tid; j < N; j += NT) sidx[j] = entry_row(j);  // the index vector, once, by every thread
    __syncthreads();  // barriers and the index vector; the Q tile is NOT waited for here (q_full)
    if (tid < SM_LANES) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        fence_async();
        mbar_arrive(b_q_full);
    }

#if defined(EARLY) && EARLY == 1
    if (warp == SM_WARPS + GA_WARPS) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(tmem_slot)), "r"(64) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
        __syncwarp();
        const uint32_t tm = *(volatile uint32_t *)tmem_slot;
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tm), "r"(64) : "memory");
    }
    return;
#endif
    if (warp < SM_WARPS) {
        // ================================================================== softmax
        const int group = warp >> 2, lane = tid & 127, column = group * 8, ncols = group ? 4 : 8;
        bar_sync(1, SM_LANES + 32);  // tmem allocated by the MMA warp
        const uint32_t tm = __shfl_sync(0xffffffffu, *(volatile uint32_t *)tmem_slot, 0) + ((uint32_t)((warp & 3) * 32) << 16);
        float bh[8], m[8], norm[8], s[8], alpha[8], p[8], raw[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            bh[c] = (column + c < rep) ? a.bias[g * rep + column + c] * LOG2E : 0.f;
            m[c] = -INFINITY;
            norm[c] = 0.f;
        }
        const float sc = a.scale * LOG2E;
        Pipe score{0, 0}, value{0, 0};
        for (int tile = 0; tile < tiles; ++tile) {
            mbar_wait(b_s_full + 8 * score.idx, score.phase);
            fence_after();
            if (group == 0) tmem_ld8(tm + score.idx * 16, raw);
            else {
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0, %1, %2, %3}, [%4];\n\t"
                    "tcgen05.wait::ld.sync.aligned;"
                    : "=f"(raw[0]), "=f"(raw[1]), "=f"(raw[2]), "=f"(raw[3])
                    : "r"(tm + score.idx * 16 + 8)
                    : "memory");
            }
            fence_before();
            mbar_arrive(b_s_empty + 8 * score.idx);
            const int e = tile * TILE + lane;
            const bool valid = e < N && sidx[e] >= 0, compressed = e >= Nr4;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c < ncols) {
                    s[c] = valid ? raw[c] * sc + (compressed ? bh[c] : 0.f) : -INFINITY;
                    const float wm = warp_max(s[c]);
                    if (wl == 0) red[score.idx * 64 + warp * 8 + c] = wm;
                }
            }
#ifndef NO_SM_MATH
            bar_sync(2 + group, 128);
            bool rescale = false;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c < ncols) {
                    float mx = m[c];
#pragma unroll
                    for (int w = 0; w < 4; ++w) mx = fmaxf(mx, red[score.idx * 64 + group * 32 + w * 8 + c]);
                    const float so = (m[c] == -INFINITY) ? 0.f : m[c], sn = (mx == -INFINITY) ? 0.f : mx;
                    alpha[c] = exp2_fast(fminf(so - sn, 0.f));
                    p[c] = exp2_fast(s[c] - sn);
                    m[c] = mx;
                    norm[c] = norm[c] * alpha[c] + p[c];
                    rescale |= alpha[c] != 1.f;
                } else {
                    p[c] = 0.f;
                }
            }
            rescale = __shfl_sync(0xffffffffu, (int)rescale, 0) != 0;
            {   // P^T row of this key: 16 heads x bf16 = 32 B, this group's 16 B chunk, 32B swizzle
                const uint32_t addr = sbase + OFF_SP + score.idx * (TILE * NQ * 2) + lane * 32 + (uint32_t)((group ^ ((lane >> 2) & 1)) << 4);
                const uint32_t w0 = bf16x2(p[0], p[1]), w1 = bf16x2(p[2], p[3]);
                const uint32_t w2 = group ? 0u : bf16x2(p[4], p[5]), w3 = group ? 0u : bf16x2(p[6], p[7]);
                asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
            }
#else
            bool rescale = false;
#endif
            fence_async();
            if (tile > 0) {
                mbar_wait(b_vdone + 8 * value.idx, value.phase);
                value.adv(S_ST);
                fence_after();
                if (rescale) {  // identical in every thread of the group: alpha comes from the shared maxima
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const uint32_t op = tm + 32 + half * 16 + column;
                        float o[8];
                        if (group == 0) {
                            tmem_ld8(op, o);
#pragma unroll
                            for (int c = 0; c < 8; ++c) o[c] *= alpha[c];
                            tmem_st8(op, o);
                        } else {
                            asm volatile(
                                "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0, %1, %2, %3}, [%4];\n\t"
                                "tcgen05.wait::ld.sync.aligned;"
                                : "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3])
                                : "r"(op)
                                : "memory");
#pragma unroll
                            for (int c = 0; c < 4; ++c) o[c] *= alpha[c];
                            asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%4], {%0, %1, %2, %3};" ::"f"(o[0]), "f"(o[1]),
                                         "f"(o[2]), "f"(o[3]), "r"(op)
                                         : "memory");
                        }
                    }
                    tmem_st_wait();
                }
            }
            fence_before();
            mbar_arrive(b_p_full + 8 * score.idx);
            score.adv(S_ST);
        }
        mbar_wait(b_vdone + 8 * value.idx, value.phase);
        fence_after();
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < ncols) {
                const float ws = warp_sum(norm[c]);
                if (wl == 0) red[128 + warp * 8 + c] = ws;
            }
        }
        bar_sync(2 + group, 128);
        float inv[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            float den = 0.f;
            if (c < ncols) {
#pragma unroll
                for (int w = 0; w < 4; ++w) den += red[128 + group * 32 + w * 8 + c];
            }
            inv[c] = den > 0.f ? 1.f / den : 0.f;
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float o[8];
            const uint32_t op = tm + 32 + half * 16 + column;
            if (group == 0) tmem_ld8(op, o);
            else {
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0, %1, %2, %3}, [%4];\n\t"
                    "tcgen05.wait::ld.sync.aligned;"
                    : "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3])
                    : "r"(op)
                    : "memory");
            }
#pragma unroll
            for (int c = 0; c < 8; ++c)
                if (c < ncols && column + c < rep)
                    a.out[qrow0 + (size_t)(column + c) * qstep + lane + half * 128] = __float2bfloat16(o[c] * inv[c]);
        }
        fence_before();
        mbar_arrive(b_release);
    } else if (warp < SM_WARPS + GA_WARPS) {
        // ================================================================== gather
        const int w = warp - SM_WARPS;
        Pipe st{0, 0};
        auto gather = [&](int tile, bool is_v) {
            const int e0 = tile * TILE + w * 8;
            int row = -1, rows[8];  // lanes 0..7 read one entry each; broadcast = warp-uniform TMA operands
            if (wl < 8 && e0 + wl < N) row = sidx[e0 + wl];
#pragma unroll
            for (int r = 0; r < 8; ++r) rows[r] = __shfl_sync(0xffffffffu, row, r);
            mbar_wait(b_kv_empty + 8 * st.idx, st.phase ^ 1);
            if (elect_one()) {
                const uint32_t fb = b_kv_full + 8 * st.idx;
#ifdef NO_GATHER
                mbar_arrive(fb);
#else
                mbar_expect_tx(fb, 4096);
#pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    const bool cmp = e0 + blk * 4 >= Nr4;
                    const void *map = is_v ? (cmp ? (const void *)&tvc : (const void *)&tv) : (cmp ? (const void *)&tkc : (const void *)&tk);
                    const uint32_t dst = sbase + OFF_KV + st.idx * KV_BYTES + (uint32_t)((w * 2 + blk) * 512);
#pragma unroll
                    for (int box = 0; box < 4; ++box)
                        tma_gather4(dst + box * (TILE * 128), map, fb, gx + box * 64, rows[blk * 4], rows[blk * 4 + 1], rows[blk * 4 + 2], rows[blk * 4 + 3]);
                }
#endif
            }
            st.adv(KV_ST);
        };
        gather(0, false);
        for (int tile = 0; tile < tiles; ++tile) {
            if (tile + 1 < tiles) gather(tile + 1, false);
            gather(tile, true);
        }
#pragma unroll
        for (int s = 0; s < KV_ST; ++s) {
            mbar_wait(b_kv_empty + 8 * st.idx, st.phase ^ 1);
            st.adv(KV_ST);
        }
    } else {
        // ================================================================== MMA
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(tmem_slot)), "r"(64) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
        __syncwarp();
        bar_arrive(1, SM_LANES + 32);
        const uint32_t tm = __shfl_sync(0xffffffffu, *(volatile uint32_t *)tmem_slot, 0);
        const uint32_t idesc_qk = 0x08040490u, idesc_pv = 0x08058490u;
        const uint64_t d128 = 0x4000404000000000ull;                 // 128B swizzle, SBO 1024 B
        const uint64_t dv = 0x4000404004000000ull;                   // + LBO 16384 B (next 64-dim block)
        const uint64_t dp = 0xC000401000000000ull;                   // 32B swizzle, SBO 256 B
        Pipe kv{0, 0}, score{0, 0}, prob{0, 0};
        mbar_wait(b_q_full, 0);
        auto qk = [&]() {
            mbar_wait(b_kv_full + 8 * kv.idx, kv.phase);
            mbar_wait(b_s_empty + 8 * score.idx, score.phase ^ 1);
            fence_after();
            if (elect_one()) {
                const uint32_t ka = (sbase + OFF_KV + kv.idx * KV_BYTES) >> 4, qa = (sbase + OFF_SQ) >> 4;
#pragma unroll
                for (int kb = 0; kb < 4; ++kb)
#pragma unroll
                    for (int k2 = 0; k2 < 4; ++k2)
                        mma1(tm + score.idx * 16, d128 | (uint64_t)(ka + kb * 0x400 + k2 * 2), d128 | (uint64_t)(qa + kb * 0x80 + k2 * 2), idesc_qk, (kb | k2) != 0);
                commit1(b_s_full + 8 * score.idx);
                commit1(b_kv_empty + 8 * kv.idx);
            }
            kv.adv(KV_ST);
            score.adv(S_ST);
        };
        qk();
        for (int tile = 0; tile < tiles; ++tile) {
            if (tile + 1 < tiles) qk();
            mbar_wait(b_kv_full + 8 * kv.idx, kv.phase);
            mbar_wait(b_p_full + 8 * prob.idx, prob.phase);
            fence_after();
            if (elect_one()) {
                const uint32_t va = (sbase + OFF_KV + kv.idx * KV_BYTES) >> 4, pa = (sbase + OFF_SP + prob.idx * (TILE * NQ * 2)) >> 4;
#pragma unroll
                for (int half = 0; half < 2; ++half)
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks)
                        mma1(tm + 32 + half * 16, dv | (uint64_t)(va + half * 0x800 + ks * 0x80), dp | (uint64_t)(pa + ks * 0x20), idesc_pv, (tile > 0) | (ks != 0));
                commit1(b_vdone + 8 * prob.idx);
                commit1(b_kv_empty + 8 * kv.idx);
            }
            kv.adv(KV_ST);
            prob.adv(S_ST);
        }
        mbar_wait(b_release, 0);
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tm), "r"(64) : "memory");
    }
}

extern "C" int hfa_fwd(const void *q, const void *k, const void *v, const void *kc, const void *vc,
                       const int *raw_idx, const int *cmp_idx, const float *bias, void *out, float scale,
                       int B, int H, int Hkv, int T, int Tq, int NB, int D, int Nr, int Nc) {
    if (H % Hkv || H / Hkv > NQ) return -1;
    if (D != D_) return -2;
    if (Nr + Nc < 1) return -3;
    static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
    static CUtensorMap maps[4];
    static const void *mptr[4] = {nullptr, nullptr, nullptr, nullptr};
    static uint64_t mrows[4] = {0, 0, 0, 0};
    if (!encode) {
        void *fn = nullptr;
        cudaDriverEntryPointQueryResult qr;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &qr) != cudaSuccess || !fn)
            return -4;
        encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
    }
    const void *ptrs[4] = {k, kc, v, vc};
    const uint64_t rows[4] = {(uint64_t)B * Hkv * T, (uint64_t)B * Hkv * NB, (uint64_t)B * Hkv * T, (uint64_t)B * Hkv * NB};
    for (int m = 0; m < 4; ++m) {
        if (ptrs[m] == mptr[m] && rows[m] == mrows[m]) continue;
#ifdef LAYOUT_THD
        const cuuint64_t gdim[2] = {(cuuint64_t)D * Hkv, (cuuint64_t)rows[m] / Hkv};
        const cuuint64_t gstride[1] = {(cuuint64_t)D * Hkv * 2};
#else
        const cuuint64_t gdim[2] = {(cuuint64_t)D, (cuuint64_t)rows[m]};
        const cuuint64_t gstride[1] = {(cuuint64_t)D * 2};
#endif
        const cuuint32_t box[2] = {64, 1}, estr[2] = {1, 1};
        if (encode(&maps[m], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void *)ptrs[m], gdim, gstride, box, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
            mptr[m] = nullptr;
            return -5;
        }
        mptr[m] = ptrs[m];
        mrows[m] = rows[m];
    }
    Args a{(const bf16 *)q, (const bf16 *)k, (const bf16 *)v, (const bf16 *)kc, (const bf16 *)vc, raw_idx, cmp_idx,
           bias, (bf16 *)out, scale, B, H, Hkv, T, Tq, NB, D, Nr, Nc};
    const int N = ((Nr + 3) & ~3) + Nc;
    const size_t smem = OFF_MISC + 192 * 4 + (2 * KV_ST + 4 * S_ST + 2) * 8 + 8 + (size_t)N * 4;
    if (smem > (size_t)227 * 1024) return -3;
    cudaError_t e = cudaFuncSetAttribute(hfa_fwd_c2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return (int)e;
    hfa_fwd_c2<<<B * Hkv * Tq, NT, smem>>>(a, maps[0], maps[1], maps[2], maps[3]);
    return (int)cudaGetLastError();
}
