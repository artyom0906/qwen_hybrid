// Final forward kernel of the CUDA + inline-PTX rewrite (2026-11-21): kernel_sbr.cu with ROW16 and QUADLOOP on.
#define ROW16
#define QUADLOOP
// kernel_sbq + the gather-side findings of kernel_sc_best, each behind its own switch (all off = kernel_sbq, except
// that the two list buffers are padded with -1 to whole tiles and 16 B aligned):
//   ROW16       the 8 rows of a gather warp by two 16 B smem loads instead of a load on lanes 0..7 + 8 shuffles;
//               softmax `valid` without the bound check
//   QUADLOOP    the 4 boxes of a quad as a PTX loop (one operand block for the 4 gather4 ops)
//   NO_L2_HINT  no L2 evict_last cache hint on the K / V gather4 ops (the CuTe kernel and kernel_c2 pass it)
//   UNI         the per-query loop counter of every role through an opaque shfl (warp-uniform for ptxas)
//   CNT         tiles per query = up to its last live entry: the Q warp scans the list it has just copied and leaves
//               the count next to it (before `l_full`); every role reads it at the start of the query.  The carried
//               pipeline states stay consistent because all roles advance by the same number of stages.
// kernel_sbp + the softmax specialisation of kernel_sa: the softmax role is instantiated twice (8 columns / group 0,
// 4 columns / group 1, chosen by `warp < 4`) instead of one body with runtime `group` / `c < ncols` branches, and the
// list of the first query is copied with one unconditional load per entry (NO_IDX_FLAT: the branchy copy).
// Hybrid QSA+CSA attention, gathered forward: kernel_c2 as ONE CONTINUOUS PIPELINE per CTA.
//
// One CTA processes QPC consecutive queries of one KV head (grid = ceil(Tq / QPC) x Hkv x B).  Tensor memory is
// allocated once, the mbarriers are initialised once, and there is no barrier between the queries: every role keeps
// its pipeline state (stage, phase) and simply goes on with the next query, so the K tiles of query n+1 are gathered
// and its first scores computed while the softmax threads still finish query n.
//   gather warps : ..., K(n,last), V(n,last-1), V(n,last), K(n+1,0), K(n+1,1), V(n+1,0), ...  (ring of 3, as before)
//   MMA warp     : the same order; PV(n+1,0) (which restarts the O accumulators) needs P(n+1,0), which the softmax
//                  threads write only after they have read O of query n
//   Q warp (25)  : prepares query n while n-1 runs: copies its index list to list buffer n&1 (when query n-2 is
//                  done: `done[n&1]`), then loads its Q tile (when the last QK MMA of n-1 is done: `q_empty`)
// Extra mbarriers: q_empty (MMA commit after the last QK of a query), l_full[2] (list n in place), done[2] (256
// softmax threads: query n finished, out written).
#define QTMA
#define GRID3
#ifndef QPC_MAX
#define QPC_MAX 512
#endif
#define NBARS (2 * KV_ST + 4 * S_ST + 6)
#ifndef KEEP_REGS
#define KEEP_REGS 0
#endif
#ifndef LB
#define LB 8        // list loads issued back to back by a lane of the Q warp
#endif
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
    int B, H, Hkv, T, Tq, NB, D, Nr, Nc, rep, qpc;
};

#define D_ 256
#define NQ 16            // head columns = MMA N
#define TILE 128         // keys per tile = MMA M of the score GEMM
#define KV_ST 3
#define S_ST 2
#define SM_WARPS 8
#define GA_WARPS 16
#define SM_LANES 256
// How the list reaches the consumers.
// GMODE (gather warps): 0 = smem copy `sidx` made by every thread before the barrier (kernel_c2)
//                       1 = lanes 0..7 read global memory at every stage (CuTe kernel)
//                       2 = each warp keeps 4 tiles of its rows in a register (lane = tile % 4 * 8 + row), two
//                           registers = 8 tiles, refilled 3+ tiles ahead; the first read is issued before the barrier
// SMODE (softmax threads): 0 = `sidx` of GMODE 0;  1 = global memory at every tile (CuTe kernel)
//                       2 = `sidx` filled by the softmax threads themselves while they wait for the first scores
//                       3 = validity bit mask (bit = tile) filled before the loop
// GMODE 4 (with SMODE 2): the first K gather reads global memory (starts right after the barrier), the later ones
//                       `sidx`, which the softmax threads fill meanwhile (named barrier 5 = softmax + gather)
#ifdef IDSG
#define GMODE 1
#define SMODE 1
#endif
#ifndef GMODE
#define GMODE 0
#endif
#ifndef SMODE
#define SMODE 0
#endif
#if (GMODE == 0) != (SMODE == 0)
#error "GMODE 0 and SMODE 0 go together"
#endif
#ifdef QTMA
#define NT ((SM_WARPS + GA_WARPS + 2) * 32)   // + warp 25: Q tile by TMA (as the CuTe kernel)
#else
#define NT ((SM_WARPS + GA_WARPS + 1) * 32)
#endif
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

#ifdef PF
#ifndef PFD
#define PFD 256       // prefetch distance in queries (148 SMs x 1 CTA: at least one CTA lifetime ahead)
#endif
#ifndef PFSTEP
#define PFSTEP 64     // bytes between touches
#endif
__device__ __forceinline__ void prefetch(const void *p) {
#if PF == 2
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p) : "memory");
#else
    uint32_t x;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(x) : "l"(p) : "memory");
    (void)x;
#endif
}
#endif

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

// lane 0's value for the whole warp, as opaque PTX (kernel_sc_best): ptxas keeps treating it as warp-uniform
__device__ __forceinline__ int uniform_i32(int x) {
    int r;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 31, -1;" : "=r"(r) : "r"(x));
    return r;
}
#ifdef UNI
#define STEP_LT(step, n) (uniform_i32((step) + wl) < (n))
#else
#define STEP_LT(step, n) ((step) < (n))
#endif
__device__ __forceinline__ void tma_gather4_nh(uint32_t dst, const void *map, uint32_t mbar, int x, int r0, int r1, int r2, int r3) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::1 "
        "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::"r"(dst),
        "l"(map), "r"(x), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(mbar)
        : "memory");
}
// one quad = 4 boxes of 64 columns (dst + box * 16384, column x + box * 64) of the same 4 rows, as a PTX loop
__device__ __forceinline__ void tma_gather4_quad(uint32_t dst, const void *map, uint32_t mbar, int x, int r0, int r1, int r2, int r3) {
    asm volatile(
        "{\n\t.reg .u32 d, x, e;\n\t.reg .pred p;\n\t"
        "mov.u32 d, %0;\n\tmov.u32 x, %2;\n\tadd.u32 e, %0, 65536;\n\t"
        "LG4:\n\t"
#ifndef NO_L2_HINT
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint "
        "[d], [%1, {x, %3, %4, %5, %6}], [%7], %8;\n\t"
#else
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::1 "
        "[d], [%1, {x, %3, %4, %5, %6}], [%7];\n\t"
#endif
        "add.u32 d, d, 16384;\n\tadd.u32 x, x, 64;\n\t"
        "setp.ne.u32 p, d, e;\n\t@p bra.uni LG4;\n\t}" ::"r"(dst),
        "l"(map), "r"(x), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(mbar)
#ifndef NO_L2_HINT
        , "l"(0x14F0000000000000ull)
#endif
        : "memory");
}

struct Pipe {  // PipelineState of the CuTe kernel: stage index and phase parity of the next use
    int idx, phase;
    __device__ __forceinline__ void adv(int stages) {
        if (++idx == stages) { idx = 0; phase ^= 1; }
    }
};

template <int NC>
__device__ __forceinline__ void tmem_ldn(uint32_t taddr, float *x) {
    if (NC == 8) tmem_ld8(taddr, x);
    else
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0, %1, %2, %3}, [%4];\n\t"
            "tcgen05.wait::ld.sync.aligned;"
            : "=f"(x[0]), "=f"(x[1]), "=f"(x[2]), "=f"(x[3])
            : "r"(taddr)
            : "memory");
}
template <int NC>
__device__ __forceinline__ void tmem_stn(uint32_t taddr, const float *x) {
    if (NC == 8) tmem_st8(taddr, x);
    else
        asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%4], {%0, %1, %2, %3};" ::"f"(x[0]), "f"(x[1]), "f"(x[2]),
                     "f"(x[3]), "r"(taddr)
                     : "memory");
}

// softmax role of one column group over all the queries of the CTA: NC columns (8: heads 0..7, 4: heads 8..11)
template <int NC, int GROUP>
__device__ __forceinline__ void softmax_role(const Args &a, const uint32_t sbase, float *red, const int *sidx,
                                             const uint32_t *tmem_slot, const uint32_t b_s_full, const uint32_t b_s_empty,
                                             const uint32_t b_p_full, const uint32_t b_vdone, const uint32_t b_done,
                                             const uint32_t b_l_full, const int *tcell, const int NP,
                                             const int tid, const int warp, const int rep, const int g, const int b,
                                             const int Nr4, const int N, const int tiles_full, const int t0, const int nsteps,
                                             const size_t qstep) {
    const int lane = tid & 127, column = GROUP * 8, wl = tid & 31;
    bar_sync(1, SM_LANES + 32);  // tmem allocated by the MMA warp
    const uint32_t tm = __shfl_sync(0xffffffffu, *(volatile const uint32_t *)tmem_slot, 0) + ((uint32_t)((warp & 3) * 32) << 16);
    float bh[NC], m[NC], norm[NC], s[NC], alpha[NC], p[NC], raw[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) bh[c] = (column + c < rep) ? a.bias[g * rep + column + c] * LOG2E : 0.f;
    const float sc = a.scale * LOG2E;
#if KEEP_REGS > 0
    uint32_t keep[KEEP_REGS];
#pragma unroll
    for (int i = 0; i < KEEP_REGS; ++i) asm volatile("mad.lo.u32 %0, %1, %1, %2;" : "=r"(keep[i]) : "r"(tid), "r"(i + 1));
#endif
    Pipe score{0, 0}, value{0, 0};
#pragma unroll 1
    for (int step = 0; STEP_LT(step, nsteps); ++step) {
        const int t = t0 + step;
        const int *sl = sidx + (step & 1) * NP;
#ifdef CNT
        mbar_wait(b_l_full + 8 * (step & 1), (step >> 1) & 1);  // the list and its tile count are in place
        const int tiles = uniform_i32(*(volatile const int *)(tcell + (step & 1)) + wl);
#else
        const int tiles = tiles_full;
#endif
#ifdef LAYOUT_THD
        const size_t qrow0 = ((size_t)t * a.H + (size_t)g * rep) * (size_t)D_;
#else
        const size_t qrow0 = (((size_t)b * a.H + (size_t)g * rep) * a.Tq + t) * (size_t)D_;
#endif
#pragma unroll
        for (int c = 0; c < NC; ++c) { m[c] = -INFINITY; norm[c] = 0.f; }
#pragma unroll 1
        for (int tile = 0; tile < tiles; ++tile) {
            mbar_wait(b_s_full + 8 * score.idx, score.phase);
            fence_after();
            tmem_ldn<NC>(tm + score.idx * 16 + column, raw);
            fence_before();
            mbar_arrive(b_s_empty + 8 * score.idx);
            const int e = tile * TILE + lane;
#ifdef ROW16
            const bool valid = sl[e] >= 0, compressed = e >= Nr4;  // entries >= N: -1 (padding)
#else
            const bool valid = e < N && sl[e] >= 0, compressed = e >= Nr4;
#endif
            float wm[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) s[c] = valid ? raw[c] * sc + (compressed ? bh[c] : 0.f) : -INFINITY;
#pragma unroll
            for (int c = 0; c < NC; ++c) wm[c] = s[c];
#pragma unroll
            for (int o = 16; o; o >>= 1) {
#pragma unroll
                for (int c = 0; c < NC; ++c) wm[c] = fmaxf(wm[c], __shfl_xor_sync(0xffffffffu, wm[c], o));
            }
            if (wl == 0) {
#pragma unroll
                for (int c = 0; c < NC; ++c) red[score.idx * 64 + warp * 8 + c] = wm[c];
            }
            bar_sync(2 + GROUP, 128);
            bool rescale = false;
            float mx[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                mx[c] = m[c];
#pragma unroll
                for (int w = 0; w < 4; ++w) mx[c] = fmaxf(mx[c], red[score.idx * 64 + GROUP * 32 + w * 8 + c]);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float so = (m[c] == -INFINITY) ? 0.f : m[c], sn = (mx[c] == -INFINITY) ? 0.f : mx[c];
                alpha[c] = exp2_fast(fminf(so - sn, 0.f));
                p[c] = exp2_fast(s[c] - sn);
                m[c] = mx[c];
                norm[c] = norm[c] * alpha[c] + p[c];
                rescale |= alpha[c] != 1.f;
            }
            {   // P^T row of this key: 16 heads x bf16 = 32 B, this group's 16 B chunk, 32B swizzle
                const uint32_t addr = sbase + OFF_SP + score.idx * (TILE * NQ * 2) + lane * 32 + (uint32_t)((GROUP ^ ((lane >> 2) & 1)) << 4);
                const uint32_t w0 = bf16x2(p[0], p[1]), w1 = bf16x2(p[2], p[3]);
                const uint32_t w2 = NC == 8 ? bf16x2(p[NC - 4], p[NC - 3]) : 0u, w3 = NC == 8 ? bf16x2(p[NC - 2], p[NC - 1]) : 0u;
                asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
            }
            fence_async();
            if (tile > 0) {
                mbar_wait(b_vdone + 8 * value.idx, value.phase);
                value.adv(S_ST);
                fence_after();
                if (rescale) {  // identical in every thread of the group: alpha comes from the shared maxima
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const uint32_t op = tm + 32 + half * 16 + column;
                        float o[NC];
                        tmem_ldn<NC>(op, o);
#pragma unroll
                        for (int c = 0; c < NC; ++c) o[c] *= alpha[c];
                        tmem_stn<NC>(op, o);
                    }
                    tmem_st_wait();
                }
            }
            fence_before();
            mbar_arrive(b_p_full + 8 * score.idx);
            score.adv(S_ST);
        }
        mbar_wait(b_vdone + 8 * value.idx, value.phase);
        value.adv(S_ST);  // the pipeline goes on with the next query
        fence_after();
        float ws[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) ws[c] = norm[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
            for (int c = 0; c < NC; ++c) ws[c] += __shfl_xor_sync(0xffffffffu, ws[c], o);
        }
        if (wl == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c) red[128 + warp * 8 + c] = ws[c];
        }
        bar_sync(2 + GROUP, 128);
        float inv[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float den = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) den += red[128 + GROUP * 32 + w * 8 + c];
            inv[c] = den > 0.f ? 1.f / den : 0.f;
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float o[NC];
            tmem_ldn<NC>(tm + 32 + half * 16 + column, o);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (column + c < rep)
                    a.out[qrow0 + (size_t)(column + c) * qstep + lane + half * 128] = __float2bfloat16(o[c] * inv[c]);
        }
        fence_before();
        mbar_arrive(b_done + 8 * (step & 1));  // query finished: its list buffer and O are free
    }
#if KEEP_REGS > 0
    {   // keeps KEEP_REGS extra values live across the loops (register-count experiment of kernel_sa; never changes the result)
        uint32_t acc = 0;
#pragma unroll
        for (int i = 0; i < KEEP_REGS; ++i) asm volatile("xor.b32 %0, %0, %1;" : "+r"(acc) : "r"(keep[i]));
        if (acc == 0x12345u && tiles_full > 100000) red[0] = 0.f;
    }
#endif
}

__global__ void __launch_bounds__(NT, 1)
    hfa_fwd_c2(Args a, const __grid_constant__ CUtensorMap tk, const __grid_constant__ CUtensorMap tkc,
               const __grid_constant__ CUtensorMap tv, const __grid_constant__ CUtensorMap tvc,
               const __grid_constant__ CUtensorMap tq) {
    extern __shared__ __align__(1024) unsigned char smem[];
    const uint32_t sbase = __shfl_sync(0xffffffffu, smem_u32(smem), 0);
#ifdef QBUF2  // second Q tile (after the K/V ring): Q of query n+1 is loaded while query n still uses its own
    float *red = (float *)(smem + OFF_MISC + NQ * D_ * 2);
#define QOFF(n) (((n) & 1) ? OFF_MISC : OFF_SQ)
#define QFULL(n) (b_q_full + 8 * ((n) & 1))
#define QPAR(n) (((n) >> 1) & 1)
#else
    float *red = (float *)(smem + OFF_MISC);                 // [192] per-warp maxima (2 stages x 64) and sums (64)
#define QOFF(n) OFF_SQ
#define QFULL(n) b_q_full
#define QPAR(n) ((n) & 1)
#endif
    uint64_t *bars = (uint64_t *)(red + 192);
    const uint32_t b0 = smem_u32(bars);
    const uint32_t b_kv_full = b0, b_kv_empty = b0 + 8 * KV_ST, b_s_full = b_kv_empty + 8 * KV_ST,
                   b_s_empty = b_s_full + 8 * S_ST, b_p_full = b_s_empty + 8 * S_ST, b_vdone = b_p_full + 8 * S_ST,
                   b_q_full = b_vdone + 8 * S_ST, b_q_empty = b_q_full + 8, b_l_full = b_q_empty + 8,
                   b_done = b_l_full + 16;
    uint32_t *tmem_slot = (uint32_t *)(bars + NBARS);
    int *tcell = (int *)(tmem_slot + 2);                     // [2] tiles of the query in list buffer 0 / 1 (CNT)
    int *sidx = (int *)(tmem_slot + 4);                      // [2][NP] global row of each list entry, -1 = empty; 16 B aligned

    const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), wl = tid & 31;
    const int rep = a.rep, Nr4 = (a.Nr + 3) & ~3, N = Nr4 + a.Nc, tiles = (N + TILE - 1) / TILE, NP = tiles * TILE;
    const int qpc = a.qpc;   // queries per CTA, chosen by the host (from the SM count)
    const int t0 = blockIdx.x * qpc, g = blockIdx.y, b = blockIdx.z;
    const int nsteps = min(qpc, a.Tq - t0);
#ifdef LAYOUT_THD
    const int rowk = 0, rowc = 0, gx = g * D_;
    const size_t qstep = D_;
#else
    const int rowk = (b * a.Hkv + g) * a.T, rowc = (b * a.Hkv + g) * a.NB, gx = 0;
    const size_t qstep = (size_t)a.Tq * D_;
#endif
    const int *ri0 = a.raw_idx + ((size_t)b * a.Tq + t0) * a.Nr, *ci0 = a.cmp_idx + ((size_t)b * a.Tq + t0) * a.Nc;

    // ---- setup, once per CTA
    if (warp == 0) {
        if (elect_one()) {
            mbar_init(b_q_full, 1);
            mbar_init(b_q_empty, 1);
            mbar_init(b_l_full, 1);
            mbar_init(b_l_full + 8, 1);
            mbar_init(b_done, SM_LANES);
            mbar_init(b_done + 8, SM_LANES);
#pragma unroll
            for (int s = 0; s < KV_ST; ++s) { mbar_init(b_kv_full + 8 * s, GA_WARPS); mbar_init(b_kv_empty + 8 * s, 1); }
#pragma unroll
            for (int s = 0; s < S_ST; ++s) {
                mbar_init(b_s_full + 8 * s, 1);
                mbar_init(b_s_empty + 8 * s, SM_LANES);
                mbar_init(b_p_full + 8 * s, SM_LANES);
                mbar_init(b_vdone + 8 * s, 1);
            }
        }
    }
    if (warp < SM_WARPS) {  // zero the Q tile once: the TMA loads overwrite rows < rep only
        for (int c = tid; c < NQ * 32; c += SM_LANES)
            asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};" ::"r"(sbase + OFF_SQ + (uint32_t)(c * 16)), "r"(0) : "memory");
#ifdef QBUF2
        for (int c = tid; c < NQ * 32; c += SM_LANES)
            asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};" ::"r"(sbase + OFF_MISC + (uint32_t)(c * 16)), "r"(0) : "memory");
#endif
        fence_async();
    }
#pragma unroll 1
    for (int j = tid; j < NP; j += NT) {  // list of the first query, by every thread; one unconditional load per entry
        const bool raw = j < a.Nr, cmp = j >= Nr4 && j < N;
        const int *ptr = raw ? ri0 + j : (cmp ? ci0 + (j - Nr4) : (a.Nr > 0 ? ri0 : ci0));
        const int x = *ptr;
        sidx[j] = ((raw | cmp) && x >= 0) ? (cmp ? rowc : rowk) + x : -1;
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncthreads();

    if (warp < SM_WARPS) {
        // ================================================================== softmax
        if (warp < 4) softmax_role<8, 0>(a, sbase, red, sidx, tmem_slot, b_s_full, b_s_empty, b_p_full, b_vdone, b_done, b_l_full, tcell, NP, tid, warp, rep, g, b, Nr4, N, tiles, t0, nsteps, qstep);
        else softmax_role<4, 1>(a, sbase, red, sidx, tmem_slot, b_s_full, b_s_empty, b_p_full, b_vdone, b_done, b_l_full, tcell, NP, tid, warp, rep, g, b, Nr4, N, tiles, t0, nsteps, qstep);
    } else if (warp < SM_WARPS + GA_WARPS) {
        // ================================================================== gather
        const int w = warp - SM_WARPS;
        Pipe st{0, 0};
#pragma unroll 1
        for (int step = 0; STEP_LT(step, nsteps); ++step) {
            const int *sl = sidx + (step & 1) * NP;
            mbar_wait(b_l_full + 8 * (step & 1), (step >> 1) & 1);
#ifdef CNT
            const int tiles = uniform_i32(*(volatile const int *)(tcell + (step & 1)) + wl);
#endif
#ifdef ROW16
            const uint32_t slu = smem_u32(sidx) + (uint32_t)((uniform_i32(step + wl) & 1) * NP) * 4u;
#endif
            auto gather = [&](int tile, bool is_v) {
                const int e0 = tile * TILE + w * 8;
                int rows[8];
#ifdef ROW16    // two 16 B loads from a warp-uniform address (the buffer is padded with -1 to whole tiles)
                {
                    const uint32_t sa = slu + (uint32_t)e0 * 4u;
                    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(rows[0]), "=r"(rows[1]), "=r"(rows[2]), "=r"(rows[3]) : "r"(sa) : "memory");
                    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(rows[4]), "=r"(rows[5]), "=r"(rows[6]), "=r"(rows[7]) : "r"(sa + 16u) : "memory");
                }
#else
                int row = -1;  // lanes 0..7 read one entry each; broadcast = warp-uniform TMA operands
                if (wl < 8 && e0 + wl < N) row = sl[e0 + wl];
#pragma unroll
                for (int r = 0; r < 8; ++r) rows[r] = __shfl_sync(0xffffffffu, row, r);
#endif
                mbar_wait(b_kv_empty + 8 * st.idx, st.phase ^ 1);
                if (elect_one()) {
                    const uint32_t fb = b_kv_full + 8 * st.idx;
                    mbar_expect_tx(fb, 4096);
#pragma unroll
                    for (int blk = 0; blk < 2; ++blk) {
                        const bool cmp = e0 + blk * 4 >= Nr4;
                        const void *map = is_v ? (cmp ? (const void *)&tvc : (const void *)&tv) : (cmp ? (const void *)&tkc : (const void *)&tk);
                        const uint32_t dst = sbase + OFF_KV + st.idx * KV_BYTES + (uint32_t)((w * 2 + blk) * 512);
#ifdef QUADLOOP
                        tma_gather4_quad(dst, map, fb, gx, rows[blk * 4], rows[blk * 4 + 1], rows[blk * 4 + 2], rows[blk * 4 + 3]);
#else
#pragma unroll
                        for (int box = 0; box < 4; ++box)
#ifdef NO_L2_HINT
                            tma_gather4_nh(dst + box * (TILE * 128), map, fb, gx + box * 64, rows[blk * 4], rows[blk * 4 + 1], rows[blk * 4 + 2], rows[blk * 4 + 3]);
#else
                            tma_gather4(dst + box * (TILE * 128), map, fb, gx + box * 64, rows[blk * 4], rows[blk * 4 + 1], rows[blk * 4 + 2], rows[blk * 4 + 3]);
#endif
#endif
                    }
                }
                st.adv(KV_ST);
            };
            gather(0, false);
#pragma unroll 1
            for (int tile = 0; tile < tiles; ++tile) {
                if (tile + 1 < tiles) gather(tile + 1, false);
                gather(tile, true);
            }
        }
#pragma unroll
        for (int s = 0; s < KV_ST; ++s) {
            mbar_wait(b_kv_empty + 8 * st.idx, st.phase ^ 1);
            st.adv(KV_ST);
        }
    } else if (warp == SM_WARPS + GA_WARPS) {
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
#pragma unroll 1
        for (int step = 0; STEP_LT(step, nsteps); ++step) {
            mbar_wait(QFULL(step), QPAR(step));
#ifdef CNT
            const int tiles = uniform_i32(*(volatile const int *)(tcell + (step & 1)) + wl);
#endif
            auto qk = [&](bool last) {
                mbar_wait(b_kv_full + 8 * kv.idx, kv.phase);
                mbar_wait(b_s_empty + 8 * score.idx, score.phase ^ 1);
                fence_after();
                if (elect_one()) {
                    const uint32_t ka = (sbase + OFF_KV + kv.idx * KV_BYTES) >> 4, qa = (sbase + QOFF(step)) >> 4;
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb)
#pragma unroll
                        for (int k2 = 0; k2 < 4; ++k2)
                            mma1(tm + score.idx * 16, d128 | (uint64_t)(ka + kb * 0x400 + k2 * 2), d128 | (uint64_t)(qa + kb * 0x80 + k2 * 2), idesc_qk, (kb | k2) != 0);
                    commit1(b_s_full + 8 * score.idx);
                    commit1(b_kv_empty + 8 * kv.idx);
#ifndef QBUF2
                    if (last) commit1(b_q_empty);  // the Q tile may be replaced
#endif
                }
                kv.adv(KV_ST);
                score.adv(S_ST);
            };
            qk(tiles == 1);
#pragma unroll 1
            for (int tile = 0; tile < tiles; ++tile) {
                if (tile + 1 < tiles) qk(tile + 2 == tiles);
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
        }
        mbar_wait(b_done + 8 * ((nsteps - 1) & 1), ((nsteps - 1) >> 1) & 1);  // O of the last query read
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tm), "r"(64) : "memory");
    } else {
        // ================================================================== Q warp: prepares query `step`
#pragma unroll 1
        for (int step = 0; STEP_LT(step, nsteps); ++step) {
            const int t = t0 + step;
#ifdef LAYOUT_THD
            const int QC1 = g * rep, QC2 = t;                 // Q map dims (D, H, Tq), box (64, rep, 1)
#else
            const int QC1 = t, QC2 = b * a.H + g * rep;       // Q map dims (D, Tq, B*H), box (64, 1, rep)
#endif
            // list buffer (and Q buffer) step & 1 was last used by query step - 2
            if (step >= 2) mbar_wait(b_done + 8 * (step & 1), ((step - 2) >> 1) & 1);
#ifdef QBUF2
            if (elect_one()) {
                mbar_expect_tx(QFULL(step), (uint32_t)rep * (D_ * 2));
#pragma unroll
                for (int box = 0; box < 4; ++box)
                    asm volatile(
                        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                        ::"r"(sbase + QOFF(step) + box * (NQ * 128)), "l"((const void *)&tq), "r"(box * 64), "r"(QC1), "r"(QC2), "r"(QFULL(step))
                        : "memory");
            }
#endif
            if (step > 0) {
                const int *rn = ri0 + (size_t)step * a.Nr, *cn = ci0 + (size_t)step * a.Nc;
                int *dst = sidx + (step & 1) * NP;
                const int *safe = a.Nr > 0 ? rn : cn;
#pragma unroll 1
                for (int j0 = wl; j0 < NP; j0 += 32 * LB) {  // loads issued LB at a time
                    int x[LB];
#pragma unroll
                    for (int k = 0; k < LB; ++k) {
                        const int j = j0 + 32 * k;
                        const int *ptr = j < a.Nr ? rn + j : ((j >= Nr4 && j < N) ? cn + (j - Nr4) : safe);
                        x[k] = *ptr;
                    }
#pragma unroll
                    for (int k = 0; k < LB; ++k) {
                        const int j = j0 + 32 * k;
                        const bool ok = j < a.Nr || (j >= Nr4 && j < N);
                        const int row = (ok && x[k] >= 0) ? x[k] + (j < a.Nr ? rowk : rowc) : -1;
                        if (j < NP) dst[j] = row;
                    }
                }
                __syncwarp();
            }
#ifdef CNT
            {   // tiles of this query: scan the buffer from its last tile backwards (nearly always one step)
                const int *buf = sidx + (step & 1) * NP;
                int tt = tiles - 1;
                while (tt > 0) {
                    int acc = -1;  // sign bit stays set only if all 4 entries are empty
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc &= buf[tt * TILE + wl * 4 + i];
                    if (__ballot_sync(0xffffffffu, acc >= 0) != 0u) break;
                    --tt;
                }
                if (wl == 0) tcell[step & 1] = tt + 1;
                __syncwarp();
            }
#endif
            if (elect_one()) mbar_arrive(b_l_full + 8 * (step & 1));
#ifndef QBUF2
            if (step > 0) mbar_wait(b_q_empty, (step - 1) & 1);  // last QK MMA of the previous query finished
            if (elect_one()) {
                mbar_expect_tx(QFULL(step), (uint32_t)rep * (D_ * 2));
#pragma unroll
                for (int box = 0; box < 4; ++box)
                    asm volatile(
                        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                        ::"r"(sbase + QOFF(step) + box * (NQ * 128)), "l"((const void *)&tq), "r"(box * 64), "r"(QC1), "r"(QC2), "r"(QFULL(step))
                        : "memory");
            }
#endif
#ifdef PF   // pull the K / V rows of query `step` into L2 while query step-1 runs (non-THD layout only)
            {
                const int *buf = sidx + (step & 1) * NP;
#pragma unroll 1
                for (int j = wl; j < NP; j += 32) {
                    const int row = buf[j];
                    if (row >= 0) {
                        const char *pk = (const char *)(j < Nr4 ? a.k : a.kc) + (size_t)row * (D_ * 2);
                        const char *pv = (const char *)(j < Nr4 ? a.v : a.vc) + (size_t)row * (D_ * 2);
#pragma unroll
                        for (int o = 0; o < D_ * 2; o += PFSTEP) {
                            prefetch(pk + o);
#ifndef PFK
                            prefetch(pv + o);
#endif
                        }
                    }
                }
                __syncwarp();
            }
#endif
        }
        mbar_wait(QFULL(nsteps - 1), QPAR(nsteps - 1));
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
    static CUtensorMap qmap;
    static const void *qptr = nullptr;
    static uint64_t qkey[3] = {0, 0, 0};
    const int rep = H / Hkv;
    if (q != qptr || qkey[0] != (uint64_t)Tq || qkey[1] != (uint64_t)B * H || qkey[2] != (uint64_t)rep) {
#ifdef LAYOUT_THD
        const cuuint64_t gdim[3] = {(cuuint64_t)D, (cuuint64_t)H, (cuuint64_t)Tq};
        const cuuint64_t gstride[2] = {(cuuint64_t)D * 2, (cuuint64_t)D * 2 * H};
        const cuuint32_t box[3] = {64, (cuuint32_t)rep, 1}, estr[3] = {1, 1, 1};
#else
        const cuuint64_t gdim[3] = {(cuuint64_t)D, (cuuint64_t)Tq, (cuuint64_t)B * H};
        const cuuint64_t gstride[2] = {(cuuint64_t)D * 2, (cuuint64_t)D * 2 * Tq};
        const cuuint32_t box[3] = {64, 1, (cuuint32_t)rep}, estr[3] = {1, 1, 1};
#endif
        if (encode(&qmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void *)q, gdim, gstride, box, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
            qptr = nullptr;
            return -6;
        }
        qptr = q; qkey[0] = Tq; qkey[1] = (uint64_t)B * H; qkey[2] = rep;
    }
#ifdef QPC
    int qpc = QPC;
#else
    // Queries per CTA: one CTA runs on an SM at a time, so the launch takes ceil(CTAs / SMs) rounds of (qpc queries
    // + the start of a CTA, about two queries' worth).  Take the qpc with the shortest estimate.
    static int n_sm = 0;
    if (!n_sm) {
        int dev = 0;
        cudaDeviceProp prop;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return -7;
        n_sm = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 1;
    }
    int qpc = 1;
    {
        long best = -1;
        for (int c = 1; c <= QPC_MAX && c <= Tq; ++c) {
            const long ctas = (long)((Tq + c - 1) / c) * Hkv * B, cost = ((ctas + n_sm - 1) / n_sm) * (long)(c + 2);
            if (best < 0 || cost <= best) { best = cost; qpc = c; }
        }
    }
#endif
    const int N = ((Nr + 3) & ~3) + Nc;
#ifdef QBUF2
    const size_t fixed = OFF_MISC + NQ * D_ * 2 + 192 * 4 + NBARS * 8 + 16;
#else
    const size_t fixed = OFF_MISC + 192 * 4 + NBARS * 8 + 16;
#endif
    const size_t NP = (size_t)((N + TILE - 1) / TILE) * TILE;  // list buffers padded to whole tiles
    size_t smem = fixed + NP * 8;                               // two list buffers
    if (smem > (size_t)227 * 1024) {                            // a very long list: one buffer, one query per CTA
        qpc = 1;
        smem = fixed + NP * 4;
        if (smem > (size_t)227 * 1024) return -3;
    }
    Args a{(const bf16 *)q, (const bf16 *)k, (const bf16 *)v, (const bf16 *)kc, (const bf16 *)vc, raw_idx, cmp_idx,
           bias, (bf16 *)out, scale, B, H, Hkv, T, Tq, NB, D, Nr, Nc, rep, qpc};
    cudaError_t e = cudaFuncSetAttribute(hfa_fwd_c2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return (int)e;
    hfa_fwd_c2<<<dim3((Tq + qpc - 1) / qpc, Hkv, B), NT, smem>>>(a, maps[0], maps[1], maps[2], maps[3], qmap);
    return (int)cudaGetLastError();
}
