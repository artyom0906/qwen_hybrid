// Hybrid QSA+CSA attention, gathered forward.  Contract: hybrid_attn/sparse.py::gathered_attention.
//
//   O[b,h,t,:] = sum_j P[j] * Vsrc_j,   P = softmax_j( scale * Q[b,h,t,:] . Ksrc_j  (+ bias[h] for compressed slots) )
//   slots j:  raw_idx[b,t,0..Nr)  -> rows of K/V   [B,Hkv,T ,D]
//             cmp_idx[b,t,0..Nc)  -> rows of Kc/Vc [B,Hkv,NB,D]        index -1 = empty slot
//   query head h reads KV head h / (H/Hkv).  All tensors bf16, contiguous; bias fp32 [H]; output bf16 [B,H,Tq,D].
//
// tcgen05 port, step 4 (iteration 4): one CTA PAIR (cluster of 2 x 8 warps, tcgen05.mma.cta_group::2, M = 256)
// per (b, kv head, query); rank r = %cluster_ctarank, rank 0 issues every MMA, the commit is multicast to the
// mbarrier of both CTAs.  A pair tile is TP = 256 keys.
//   * score GEMM:  S^T[256 keys, 16 heads] = Ktile[256 x D] . Qtile[16 x D]^T.  CTA r gathers (cp.async, 16 B per
//     thread, zero-filled for empty slots) the keys [r*128, +128) of the tile into its own 128-key x D smem tile in
//     the 128B-swizzled K-major layout (per 64-column block a [128 rows x 128 B] array, 16 B chunk c of row r at
//     chunk c ^ (r & 7)); the B operand is split along N over the pair: CTA r stages the query heads [r*8, +8) as an
//     [8 x D] swizzled tile.  M = 256 = both CTAs' 128 keys, N = 16 (the 12 query heads of the KV head padded with
//     zero rows), K = D in 16-wide steps; CTA r receives S^T of ITS 128 keys x 16 heads in its tensor memory (16
//     columns per pair tile, all tiles of the query stay in tmem: N <= 7936 keys).  The softmax is exact and
//     two-pass: pass 1 reads each tile once (tcgen05.ld, thread = key) for the running per-head (max, sum) of the
//     CTA's own keys; the two halves are merged once over DSMEM between the passes; pass 2 reads the tile again for
//     P = exp(x - m).
//   * P @ V:  O^T[256 dims, 16 heads] = Vtile[256 keys x 256 dims]^T . P^T[16 x 256 keys]^T on the pair: CTA r
//     gathers the dims [r*128, +128) of ALL 256 keys of the tile (two 64-dim blocks of [256 keys x 128 B]); this is
//     the A operand read MN-major (transpose-A bit, LBO = 256 x 128 B between the 64-dim blocks, SBO = 1024 B per 8
//     keys), M = 256 = the full D over the pair, N = 16 heads, K = 256 keys in 16-key steps.  B = P^T split along N:
//     CTA r holds heads [r*8, +8) x 256 keys as a swizzled K-major [8][256] bf16 tile (double buffered); each CTA
//     computes P for its own keys and all 16 heads from its tmem and writes the other 8 heads straight into the
//     peer's tile (st.shared::cluster).  O^T accumulates in tmem (16 columns after the S tiles) over all tiles; CTA r
//     drains dims [r*128, +128) once at the end (tcgen05.ld, thread = dim), 1/l applied there in fp32.
//   * synchronisation: one cluster barrier per tile before the MMA (both gathers landed, P tiles complete), one
//     mbarrier per CTA for "MMA done" (multicast commit), cluster barriers around the (m, l) merge and the tmem
//     dealloc; the query's slot indices are loaded into smem once at setup.
//   * sm_120 build (local correctness run only, RTX 5090): the same cluster kernel with the score GEMM replaced by a
//     plain dot product (K row from gmem, Q rows from the local / peer Q tile over DSMEM, exactly the rows the pair
//     MMA would read) and P @ V by a plain loop over the local V tile and the local / peer P^T tiles; no tcgen05.
// Entry point `hfa_fwd` (signature fixed).  Returns -1 for H/Hkv > 16, -2 for D not in {128, 256} (sm_100a build;
// 64 .. 256 step 64 for sm_120), -3 for more than 7936 slots per query.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

typedef __nv_bfloat16 bf16;

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define HFA_TCGEN05 1  // device pass for sm_100a
#else
#define HFA_TCGEN05 0
#endif
#if defined(__CUDA_ARCH_LIST__) && (__CUDA_ARCH_LIST__ == 1000)
#define HFA_SM100 1    // host and device passes of the sm_100a build (one -gencode, see build.sh)
#else
#define HFA_SM100 0
#endif

struct Args {
    const bf16 *q, *k, *v, *kc, *vc;
    const int *raw_idx, *cmp_idx;
    const float *bias;
    bf16 *out;
    float scale;
    int B, H, Hkv, T, Tq, NB, D, Nr, Nc;
};

#define NT 256          // threads per CTA: 8 warps; warps 0..KW-1 own the TK key lanes of a tile
#if HFA_SM100
#define TK 128          // keys per CTA per pair tile (= MMA M / 2)
#else
#define TK 64           // sm_120 correctness build: 99 KB smem per block -> half tiles (no MMA there)
#endif
#define TP (2 * TK)     // keys per pair tile
#define KW (TK / 32)    // key warps
#define NH 16           // head columns = MMA N (rep <= 16, zero padded)
#define QR (NH / 2)     // Q / P^T rows per CTA: the B operand is split along N over the pair
#define DMAX 256
#define DH (DMAX / 2)   // output dims per CTA in P @ V (M = 256 over the pair)
#define TMEM_COLS 512   // tmem columns: (512 - NH O^T columns) / NH S tiles = 31 pair tiles = 7936 keys per query
#define TILE_BYTES (TK * DMAX * 2)  // K tile [TK x D] (D <= DMAX) and V tile [TP x DH] are both <= this

// ------------------------------------------------------------------ PTX helpers (ported from examples/b200_tcgen05)
__device__ __forceinline__ uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void cp_async16(uint32_t dst, const void *src, int bytes) {  // bytes = 16 or 0 (zero fill)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// byte offset of 16-byte chunk `ch` (0 .. D/8) of row `r` in a swizzled tile of `rows` rows
__device__ __forceinline__ uint32_t swz(int r, int ch, int rows) {
    return (uint32_t)((ch >> 3) * rows * 128 + r * 128 + (((ch & 7) ^ (r & 7)) << 4));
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

// ---- cluster (CTA pair) helpers
__device__ __forceinline__ uint32_t cluster_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
__device__ __forceinline__ void cluster_sync() {  // all threads of both CTAs; release / acquire at cluster scope
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t local, uint32_t rank) {  // shared::cta -> shared::cluster of `rank`
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local), "r"(rank));
    return r;
}
__device__ __forceinline__ void st_cluster_b16(uint32_t caddr, bf16 v) {
    asm volatile("st.shared::cluster.b16 [%0], %1;" ::"r"(caddr), "h"(*(const unsigned short *)&v) : "memory");
}
__device__ __forceinline__ void st_cluster_f32(uint32_t caddr, float v) {
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(caddr), "f"(v) : "memory");
}
__device__ __forceinline__ bf16 ld_cluster_b16(uint32_t caddr) {
    unsigned short v;
    asm volatile("ld.shared::cluster.b16 %0, [%1];" : "=h"(v) : "r"(caddr) : "memory");
    return *(const bf16 *)&v;
}
__device__ __forceinline__ uint4 ld_cluster_b128(uint32_t caddr) {
    uint4 v;
    asm volatile("ld.shared::cluster.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(caddr) : "memory");
    return v;
}
// generic-proxy smem writes (cp.async data, P^T stores, local and remote) -> visible to the async proxy (MMA)
__device__ __forceinline__ void fence_async_proxy() { asm volatile("fence.proxy.async.shared::cluster;" ::: "memory"); }

#if HFA_TCGEN05
__device__ __forceinline__ void mbar_init(uint32_t addr, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(addr), "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint32_t addr, int parity) {  // arrivals may come from the peer's commit
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n\t"
        "@P1 bra.uni DONE;\n\t"
        "bra.uni LAB_WAIT;\n\t"
        "DONE:\n\t"
        "}" ::"r"(addr),
        "r"(parity)
        : "memory");
}
__device__ __forceinline__ void mma_pair(uint32_t tmem_d, uint64_t ad, uint64_t bd, uint32_t idesc, int acc) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
        "}" ::"r"(tmem_d),
        "l"(ad), "l"(bd), "r"(idesc), "r"(acc));
}
__device__ __forceinline__ void commit_pair(uint32_t mbar) {  // MMA done -> the mbarrier of BOTH CTAs (same offset)
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" ::"r"(mbar),
                 "h"((unsigned short)3)
                 : "memory");
}
// one pair key tile:  tmem[128 lanes x 16 cols per CTA] = Ktile[256 x D] . Qtile[16 x D]^T, M = 256 over the pair,
// both operands smem (same offsets in both CTAs), 128B swizzle, K-major; 8-row groups 1024 B apart (SBO), K advanced
// 32 B per 16-element step inside the 128 B atom, 64-column blocks TK * 128 B (K) / QR * 128 B (Q) apart.
__device__ __forceinline__ void mma_tile(uint32_t kbuf, uint32_t qbuf, uint32_t tmem_d, int D) {
    static_assert(TK == 128 && KW == 4, "tcgen05 path: M = 256 keys per pair tile, lanes 0..127 = warps 0..3");
    const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | ((uint32_t)(NH >> 3) << 17) | ((uint32_t)(TP >> 4) << 24);
    const uint64_t dbase = ((uint64_t)(1024 >> 4) << 32) | (1ull << 46) | (2ull << 61);
    for (int kb = 0; kb < D / 64; ++kb) {
#pragma unroll
        for (int k2 = 0; k2 < 4; ++k2) {
            const uint64_t ad = dbase | ((kbuf + kb * TK * 128 + k2 * 32) >> 4);
            const uint64_t bd = dbase | ((qbuf + kb * QR * 128 + k2 * 32) >> 4);
            mma_pair(tmem_d, ad, bd, idesc, (kb | k2) != 0);
        }
    }
}
// one pair key tile of P @ V:  tmem[128 dims x 16 heads per CTA] (+)= Vtile[256 keys x 256 dims]^T . P^T[16 x 256]^T.
// A = the V tile read MN-major (transpose-A bit): per CTA two 64-dim blocks of [TP keys x 128 B], so LBO (next
// 64-dim block) = TP * 128 B and SBO (next 8 keys) = 1024 B; a 16-key K step is 16 rows = 2048 B.  B = P^T [QR][TP]
// per CTA, K-major like the Q tile: 64-key blocks QR * 128 B apart, 16-key step = 32 B.
__device__ __forceinline__ void mma_pv(uint32_t vbuf, uint32_t pbuf, uint32_t tmem_d, int accumulate) {
    const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | (1u << 15) | ((uint32_t)(NH >> 3) << 17) | ((uint32_t)(DMAX >> 4) << 24);
    const uint64_t adesc = ((uint64_t)((TP * 128) >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 46) | (2ull << 61);
    const uint64_t bdesc = ((uint64_t)(1024 >> 4) << 32) | (1ull << 46) | (2ull << 61);
#pragma unroll
    for (int ks = 0; ks < TP / 16; ++ks) {
        const uint64_t ad = adesc | ((vbuf + ks * 16 * 128) >> 4);
        const uint64_t bd = bdesc | ((pbuf + (ks >> 2) * QR * 128 + (ks & 3) * 32) >> 4);
        mma_pair(tmem_d, ad, bd, idesc, accumulate | (ks != 0));
    }
}
__device__ __forceinline__ void tmem_ld16(uint32_t taddr, float *x) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n\t"
        "tcgen05.wait::ld.sync.aligned;"
        : "=f"(x[0]), "=f"(x[1]), "=f"(x[2]), "=f"(x[3]), "=f"(x[4]), "=f"(x[5]), "=f"(x[6]), "=f"(x[7]), "=f"(x[8]),
          "=f"(x[9]), "=f"(x[10]), "=f"(x[11]), "=f"(x[12]), "=f"(x[13]), "=f"(x[14]), "=f"(x[15])
        : "r"(taddr));
}
#endif

// ------------------------------------------------------------------ diagnostic (iter 6): per-phase cycle stamps
#define HFA_PROF 1
#include <cstdio>
#define PSTAMP(acc) do { long long _n = clock64(); acc += (unsigned)(_n - tlast); tlast = _n; } while (0)

// ------------------------------------------------------------------ kernel
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NT, 1) hfa_fwd_v1(Args a) {
    extern __shared__ unsigned char smem_raw[];
    unsigned char *smem = (unsigned char *)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);  // swizzle atoms
    const int D = a.D, rep = a.H / a.Hkv, N = a.Nr + a.Nc, nt = (N + TP - 1) / TP;  // nt = pair tiles per query
    unsigned char *kv0 = smem, *kv1 = smem + TILE_BYTES, *qs = smem + 2 * TILE_BYTES;  // Q tile [QR x D]
    unsigned char *ps0 = qs + QR * DMAX * 2, *ps1 = ps0 + QR * TP * 2;  // P^T bf16 [QR][TP] tiles, swizzled K-major
    float *red = (float *)(ps1 + QR * TP * 2);  // [KW][NH]  per-warp reductions
    float *mrow = red + KW * NH;               // [NH]      running max per head
    float *lrow = mrow + NH;                   // [NH]      running sum per head (later 1/sum)
    float *xm = lrow + NH, *xl = xm + NH;      // [NH] x 2  the peer's (max, sum), written by the peer over DSMEM
    uint64_t *mbar = (uint64_t *)(xl + NH);    // MMA-done barrier (arrivals: the leader's multicast commit)
    uint32_t *tmem_slot = (uint32_t *)(mbar + 1);
    int *sidx = (int *)(tmem_slot + 2);        // [N]  slot indices of the query (raw_idx | cmp_idx), loaded once

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t rank = cluster_rank(), peer = rank ^ 1u;  // cluster = blocks (2c, 2c + 1), one query per cluster
    const int qi = blockIdx.x >> 1;
    long long tlast = clock64(); const long long t0 = tlast;
    unsigned c_setup = 0, a_gi = 0, a_cw = 0, a_cs = 0, a_mma = 0, a_mb = 0, a_tl = 0, a_s1 = 0, a_s2 = 0, a_s3 = 0, a_s4 = 0,
             c_merge = 0, b_mb = 0, b_gi = 0, b_cw = 0, b_sy = 0, b_tl = 0, b_ps = 0, b_cs = 0, b_mma = 0, e_mb = 0, e_st = 0, e_cs = 0;
    const int t = qi % a.Tq, g = (qi / a.Tq) % a.Hkv, b = qi / (a.Tq * a.Hkv);
    const int *ri = a.raw_idx + ((size_t)b * a.Tq + t) * a.Nr, *ci = a.cmp_idx + ((size_t)b * a.Tq + t) * a.Nc;
    const bf16 *kb = a.k + ((size_t)b * a.Hkv + g) * a.T * D, *vb = a.v + ((size_t)b * a.Hkv + g) * a.T * D;
    const bf16 *kcb = a.kc + ((size_t)b * a.Hkv + g) * a.NB * D, *vcb = a.vc + ((size_t)b * a.Hkv + g) * a.NB * D;
    const size_t qrow0 = (((size_t)b * a.H + (size_t)g * rep) * a.Tq + t) * (size_t)D;  // head r: + r*Tq*D
    const int cpr = D >> 3;                                   // 16-byte chunks per row
    const int cps = cpr == 32 ? 5 : cpr == 16 ? 4 : cpr == 24 ? 0 : 3;  // log2(cpr), 0 = use division
    const int vch = DH / 8;                                   // 16-byte chunks per key row of the V half tile (16)
    const int d0 = (int)rank * DH;                            // first output dim of this CTA

    auto slot_idx = [&](int j) -> int { return sidx[j]; };  // j < N; valid after the setup cluster barrier
    // K tile i of this CTA: keys [i*TP + rank*TK, +TK), all D columns, [TK x D] swizzled K-major -> buf
    auto gather_k = [&](int i, unsigned char *buf) {
        const uint32_t base = smem_u32(buf);
        const int j0 = i * TP + (int)rank * TK;
#pragma unroll 4
        for (int c = tid; c < TK * cpr; c += NT) {
            const int r = cps ? c >> cps : c / cpr, ch = c - r * cpr, j = j0 + r;
            const int idx = j < N ? slot_idx(j) : -1;
            const bf16 *src = kb;
            if (idx >= 0) src = (j < a.Nr ? kb : kcb) + (size_t)idx * D + ch * 8;
            cp_async16(base + swz(r, ch, TK), src, idx >= 0 ? 16 : 0);
        }
    };
    // V tile i of this CTA: keys [i*TP, +TP), dims [d0, +DH), two 64-dim blocks of [TP x 128 B] swizzled -> buf
    auto gather_v = [&](int i, unsigned char *buf) {
        const uint32_t base = smem_u32(buf);
        const int j0 = i * TP;
#pragma unroll 4
        for (int c = tid; c < TP * vch; c += NT) {
            const int r = c >> 4, ch = c & 15, j = j0 + r, dd = d0 + ch * 8;
            const int idx = (j < N && dd < D) ? slot_idx(j) : -1;
            const bf16 *src = vb;
            if (idx >= 0) src = (j < a.Nr ? vb : vcb) + (size_t)idx * D + dd;
            cp_async16(base + swz(r, ch, TP), src, idx >= 0 ? 16 : 0);
        }
    };

    // ---- setup: Q tile (heads rank*QR .. +QR, rows >= rep zero), barriers, tmem, first K tile
    {
        const uint32_t base = smem_u32(qs);
        for (int c = tid; c < QR * cpr; c += NT) {
            const int r = cps ? c >> cps : c / cpr, ch = c - r * cpr, h = (int)rank * QR + r;
            const bf16 *src = a.q;
            int bytes = 0;
            if (h < rep) { src = a.q + qrow0 + (size_t)h * a.Tq * D + ch * 8; bytes = 16; }
            cp_async16(base + swz(r, ch, QR), src, bytes);
        }
    }
    for (int j = tid; j < N; j += NT) sidx[j] = j < a.Nr ? ri[j] : ci[j - a.Nr];  // slot indices -> smem, once
    if (tid < NH) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
    __syncthreads();  // sidx visible to every thread before the first gather
    gather_k(0, kv0);
    cp_async_commit();
    uint32_t tmem_base = 0;
#if HFA_TCGEN05
    const uint32_t tmem_o = NH * nt;  // O^T columns follow the S tiles
    if (tid == 0) {
        mbar_init(smem_u32(mbar), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 0) {  // both CTAs of the pair allocate (cta_group::2), the whole tmem: base 0 in both
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(tmem_slot)), "r"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
#endif
    cluster_sync();  // barriers initialised and tmem allocated in both CTAs before any MMA / remote arrive
#if HFA_TCGEN05
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    tmem_base = *(volatile uint32_t *)tmem_slot;
#endif
    PSTAMP(c_setup);

    float bh[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) bh[h] = h < rep ? a.bias[g * rep + h] : 0.f;

#if !HFA_TCGEN05
    // plain-CUDA stand-in for the score GEMM (sm_120 correctness build): K row from gmem, Q row h from the Q tile of
    // CTA h / QR (local, or the peer's over DSMEM) -- the rows the pair MMA reads
    const uint32_t qs_peer = mapa(smem_u32(qs), peer);
    auto score_plain = [&](int j, bool valid, float *x) {
#pragma unroll
        for (int h = 0; h < NH; ++h) x[h] = 0.f;
        if (!valid) return;
        const int idx = slot_idx(j);
        const bf16 *krow = (j < a.Nr ? kb : kcb) + (size_t)idx * D;
        for (int ch = 0; ch < cpr; ++ch) {
            const uint4 kk = *(const uint4 *)(krow + ch * 8);
            const bf16 *kp = (const bf16 *)&kk;
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const uint32_t off = swz(h & (QR - 1), ch, QR);
                const uint4 qq = (h / QR) == (int)rank ? *(const uint4 *)(qs + off) : ld_cluster_b128(qs_peer + off);
                const bf16 *qp = (const bf16 *)&qq;
#pragma unroll
                for (int e = 0; e < 8; ++e) x[h] += __bfloat162float(qp[e]) * __bfloat162float(kp[e]);
            }
        }
    };
#endif

    // ---- pass 1: score tiles into tmem, running (max, sum) per head over this CTA's keys
    float x[NH];
    for (int i = 0; i < nt; ++i) {
        unsigned char *buf = (i & 1) ? kv1 : kv0;
        if (i + 1 < nt) { gather_k(i + 1, (i & 1) ? kv0 : kv1); cp_async_commit(); PSTAMP(a_gi); cp_async_wait<1>(); }
        else cp_async_wait<0>();
        fence_async_proxy();
        PSTAMP(a_cw);
        cluster_sync();  // K tile i of both CTAs landed (the MMA reads the peer's smem too)
        PSTAMP(a_cs);
        const int j = i * TP + (int)rank * TK + tid;
        const bool valid = warp < KW && j < N && slot_idx(j) >= 0;
#if HFA_TCGEN05
        if (rank == 0 && tid == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            mma_tile(smem_u32(buf), smem_u32(qs), tmem_base + NH * i, D);
            commit_pair(smem_u32(mbar));
        }
        PSTAMP(a_mma);
        mbar_wait(smem_u32(mbar), i & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        PSTAMP(a_mb);
        if (warp < KW) tmem_ld16(tmem_base + ((uint32_t)(warp * 32) << 16) + NH * i, x);
#else
        if (warp < KW) score_plain(j, valid, x);
#endif
        PSTAMP(a_tl);
        if (warp < KW) {
            const float bb = j >= a.Nr ? 1.f : 0.f;
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                x[h] = valid ? x[h] * a.scale + bb * bh[h] : -INFINITY;
                const float m = warp_max(x[h]);
                if (lane == 0) red[warp * NH + h] = m;
            }
        }
        __syncthreads();
        PSTAMP(a_s1);
        if (tid < NH) {
            float mt = red[tid];
#pragma unroll
            for (int w = 1; w < KW; ++w) mt = fmaxf(mt, red[w * NH + tid]);
            const float mo = mrow[tid], mn = fmaxf(mo, mt);
            lrow[tid] *= (mn == -INFINITY) ? 0.f : __expf(mo - mn);
            mrow[tid] = mn;
        }
        __syncthreads();
        PSTAMP(a_s2);
        if (warp < KW) {
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const float p = valid ? __expf(x[h] - mrow[h]) : 0.f;
                const float s = warp_sum(p);
                if (lane == 0) red[warp * NH + h] = s;
            }
        }
        __syncthreads();
        PSTAMP(a_s3);
        if (tid < NH) {
            float s = red[tid];
#pragma unroll
            for (int w = 1; w < KW; ++w) s += red[w * NH + tid];
            lrow[tid] += s;
        }
        PSTAMP(a_s4);
    }
    __syncthreads();  // all score MMAs done (waited above), K buffers free; (mrow, lrow) of this CTA final

    // ---- merge the (max, sum) halves of the pair: each CTA pushes its pair into the peer's (xm, xl)
    if (tid < NH) {
        const uint32_t pm = mapa(smem_u32(xm + tid), peer), pl = mapa(smem_u32(xl + tid), peer);
        st_cluster_f32(pm, mrow[tid]);
        st_cluster_f32(pl, lrow[tid]);
    }
    cluster_sync();
    if (tid < NH) {
        const float m0 = mrow[tid], m1 = xm[tid], mn = fmaxf(m0, m1);
        const float l = (m0 == -INFINITY ? 0.f : lrow[tid] * __expf(m0 - mn)) + (m1 == -INFINITY ? 0.f : xl[tid] * __expf(m1 - mn));
        mrow[tid] = mn;                                 // global max (identical in both CTAs)
        lrow[tid] = l > 0.f ? 1.f / l : 0.f;            // 1 / global sum
    }
    PSTAMP(c_merge);

    // ---- pass 2: V tiles; P^T = exp(x - m) as bf16 [QR][TP] swizzled tiles (this CTA's heads local, the other
    // heads straight into the peer's tile); O^T[256 dims over the pair, NH] += V^T . P^T on the pair (sm_120: plain
    // loop over the local V tile and the local / peer P^T tiles, thread = output dim).  MMA i runs while tile i+1 is
    // gathered and its P is computed; the wait for MMA i-1 at the top of iteration i frees V buffer (i+1)&1 and P
    // buffer i&1 in both CTAs.
    gather_v(0, kv0);
    cp_async_commit();
    const uint32_t ps0_peer = mapa(smem_u32(ps0), peer), ps1_peer = mapa(smem_u32(ps1), peer);
    float o[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) o[h] = 0.f;
    const int dd = tid;  // local output dim (tid < DH), global dim d0 + dd
    for (int i = 0; i < nt; ++i) {
        unsigned char *buf = (i & 1) ? kv1 : kv0, *pb = (i & 1) ? ps1 : ps0;
        const uint32_t pb_peer = (i & 1) ? ps1_peer : ps0_peer;
#if HFA_TCGEN05
        if (i > 0) mbar_wait(smem_u32(mbar), (nt + i - 1) & 1);  // P.V MMA of tile i-1 (commit nt+i-1) done
#endif
        PSTAMP(b_mb);
        if (i + 1 < nt) { gather_v(i + 1, (i & 1) ? kv0 : kv1); cp_async_commit(); PSTAMP(b_gi); cp_async_wait<1>(); }
        else cp_async_wait<0>();
        PSTAMP(b_cw);
        __syncthreads();  // mrow / lrow final (iteration 0), P buffer i&1 free (sm_120: cluster barrier below)
        PSTAMP(b_sy);
        const int kk = (int)rank * TK + tid;  // key column of this thread in the pair tile
        const int j = i * TP + kk;
        const bool valid = warp < KW && j < N && slot_idx(j) >= 0;
#if HFA_TCGEN05
        if (warp < KW) tmem_ld16(tmem_base + ((uint32_t)(warp * 32) << 16) + NH * i, x);
#else
        if (warp < KW) score_plain(j, valid, x);
#endif
        PSTAMP(b_tl);
        if (warp < KW) {  // key column kk: P^T[h][kk] at swz(h % QR, kk / 8, QR) + (kk % 8) * 2 of CTA h / QR
            const float bb = j >= a.Nr ? 1.f : 0.f;
            const uint32_t coff = ((uint32_t)(kk & 7) << 1);
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const float p = valid ? __expf(x[h] * a.scale + bb * bh[h] - mrow[h]) : 0.f;
                const bf16 pv = __float2bfloat16(p);
                const uint32_t off = swz(h & (QR - 1), kk >> 3, QR) + coff;
                if ((h / QR) == (int)rank) *(bf16 *)(pb + off) = pv;
                else st_cluster_b16(pb_peer + off, pv);
            }
        }
        PSTAMP(b_ps);
        fence_async_proxy();  // V tile i + P^T writes (local and into the peer) -> MMA
        cluster_sync();       // both V tiles landed, both P^T tiles complete
        PSTAMP(b_cs);
#if HFA_TCGEN05
        if (rank == 0 && tid == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            mma_pv(smem_u32(buf), smem_u32(pb), tmem_base + tmem_o, i != 0);
            commit_pair(smem_u32(mbar));
        }
        PSTAMP(b_mma);
#else
        if (dd < DH && d0 + dd < D) {
            const unsigned char *vt = buf + (dd >> 6) * TP * 128 + ((dd & 7) << 1);
            const int vcc = (dd >> 3) & 7;
            for (int key = 0; key < TP; ++key) {
                const float v = __bfloat162float(*(const bf16 *)(vt + key * 128 + ((vcc ^ (key & 7)) << 4)));
                const uint32_t koff = ((uint32_t)(key & 7) << 1);
#pragma unroll
                for (int h = 0; h < NH; ++h) {
                    const uint32_t off = swz(h & (QR - 1), key >> 3, QR) + koff;
                    const bf16 pv = (h / QR) == (int)rank ? *(const bf16 *)(pb + off) : ld_cluster_b16(pb_peer + off);
                    o[h] += __bfloat162float(pv) * v;
                }
            }
        }
        cluster_sync();  // P (both tiles) and V reads done before the next tile overwrites them
#endif
    }
#if HFA_TCGEN05
    mbar_wait(smem_u32(mbar), (2 * nt - 1) & 1);  // last P.V MMA (commit 2nt-1) done
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (dd < DH) tmem_ld16(tmem_base + tmem_o + ((uint32_t)(warp * 32) << 16), o);
#endif
    PSTAMP(e_mb);
    if (dd < DH && d0 + dd < D) {
#pragma unroll
        for (int r = 0; r < NH; ++r)
            if (r < rep) a.out[qrow0 + (size_t)r * a.Tq * D + d0 + dd] = __float2bfloat16(o[r] * lrow[r]);
    }
    PSTAMP(e_st);
    cluster_sync();  // all tmem reads and all remote smem traffic of the pair done
    PSTAMP(e_cs);
    if (tid == 0 && (qi == 0 || qi == 2048))
        printf("PROF r%u qi%d tot %llu | setup %u | p1: gi %u cw %u cs %u mma %u mb %u tl %u s1 %u s2 %u s3 %u s4 %u | merge %u | p2: mb %u gi %u cw %u sy %u tl %u ps %u cs %u mma %u | end: mb %u st %u cs %u\n",
               rank, qi, (unsigned long long)(clock64() - t0), c_setup, a_gi, a_cw, a_cs, a_mma, a_mb, a_tl, a_s1, a_s2, a_s3, a_s4,
               c_merge, b_mb, b_gi, b_cw, b_sy, b_tl, b_ps, b_cs, b_mma, e_mb, e_st, e_cs);
#if HFA_TCGEN05
    if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(tmem_base), "r"(TMEM_COLS));
#endif
}

extern "C" int hfa_fwd(const void *q, const void *k, const void *v, const void *kc, const void *vc,
                       const int *raw_idx, const int *cmp_idx, const float *bias, void *out, float scale,
                       int B, int H, int Hkv, int T, int Tq, int NB, int D, int Nr, int Nc) {
    if (H % Hkv || H / Hkv > NH) return -1;
    if (D % (HFA_SM100 ? 128 : 64) || D > DMAX || D < 64) return -2;
    if (Nr + Nc < 1 || (HFA_SM100 && Nr + Nc > ((TMEM_COLS - NH) / NH) * TP)) return -3;
    Args a{(const bf16 *)q, (const bf16 *)k, (const bf16 *)v, (const bf16 *)kc, (const bf16 *)vc, raw_idx, cmp_idx,
           bias, (bf16 *)out, scale, B, H, Hkv, T, Tq, NB, D, Nr, Nc};
    const size_t smem = 1024 + (size_t)2 * TILE_BYTES + QR * DMAX * 2 + 2 * QR * TP * 2 + KW * NH * 4 + 4 * NH * 4 + 16 +
                        (size_t)(Nr + Nc) * 4;  // + the slot index vector
    cudaError_t e = cudaFuncSetAttribute(hfa_fwd_v1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return (int)e;
    hfa_fwd_v1<<<2 * B * Hkv * Tq, NT, smem>>>(a);  // one cluster (CTA pair) per query
    return (int)cudaGetLastError();
}
