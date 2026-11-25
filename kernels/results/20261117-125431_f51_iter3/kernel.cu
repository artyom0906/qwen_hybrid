// Hybrid QSA+CSA attention, gathered forward.  Contract: hybrid_attn/sparse.py::gathered_attention.
//
//   O[b,h,t,:] = sum_j P[j] * Vsrc_j,   P = softmax_j( scale * Q[b,h,t,:] . Ksrc_j  (+ bias[h] for compressed slots) )
//   slots j:  raw_idx[b,t,0..Nr)  -> rows of K/V   [B,Hkv,T ,D]
//             cmp_idx[b,t,0..Nc)  -> rows of Kc/Vc [B,Hkv,NB,D]        index -1 = empty slot
//   query head h reads KV head h / (H/Hkv).  All tensors bf16, contiguous; bias fp32 [H]; output bf16 [B,H,Tq,D].
//
// tcgen05 port, step 1 (iteration 1): one CTA (8 warps) per (b, kv head, query).
//   * the gathered K rows (and later the V rows) of the query are staged by cp.async, 16 B per thread, zero-filled
//     for empty slots, into 128-key x D smem tiles in the 128B-swizzled K-major layout tcgen05 reads (per 64-column
//     block a [128 rows x 128 B] array, 16 B chunk c of row r stored at chunk c ^ (r & 7)); two tile buffers, the
//     gather of tile i+1 overlaps the MMA / softmax / P.V of tile i;
//   * score GEMM on tensor cores:  S^T[128 keys, 16 heads] = Ktile[128 x D] . Qtile[16 x D]^T  with
//     tcgen05.mma.cta_group::1 (M = 128 keys, N = 16 = the 12 query heads of the KV head padded with zero rows,
//     K = D in 16-wide steps), fp32 accumulator in tensor memory, 16 columns per key tile; the S tiles of all keys
//     of the query stay in tmem (N <= 4096 keys), so the softmax is exact (no accumulator rescaling):
//     pass 1 reads each tile once (tcgen05.ld, thread = key) for the running per-head (max, sum), pass 2 reads it
//     again for P = exp(x - m) / l;
//   * P @ V on tensor cores (step 3, iteration 2):  O^T[D, 16] = Vtile[128 x D]^T . P^T[16 x 128]^T, i.e. the
//     gathered V tile is the A operand read MN-major (its swizzled K-major-by-key layout is exactly the canonical
//     128B-swizzled MN-major layout when M = d: LBO = 64-column block stride, SBO = 8-key group stride; the
//     transpose-A bit of the instruction descriptor), M = 128 output dims per MMA (D / 128 MMAs), N = 16 heads,
//     K = 128 keys in 16-key steps; the B operand is P^T = exp(x - m) in bf16, written by the softmax pass as a
//     [16 heads][128 keys] swizzled K-major tile (double buffered); O^T accumulates in tmem (16 columns per
//     128 dims, after the S tiles) over all key tiles and is read once at the end (tcgen05.ld, thread = dim),
//     1/l applied there in fp32;
//   * gather stage (iteration 3): the query's N slot indices are loaded into smem once at setup; the cp.async loop
//     and the validity tests read them from there (no dependent gmem index load per 16 B chunk);
//   * sm_120 build (local correctness run only): the same kernel with the score GEMM replaced by a plain dot
//     product (K row from gmem, Q from the swizzled smem tile) and P @ V by a plain loop over the same bf16 P^T
//     tile; no tcgen05 / tmem.
// Entry point `hfa_fwd` (signature fixed).  Returns -1 for H/Hkv > 16, -2 for D not in {128, 256} (sm_100a build;
// 64 .. 256 step 64 for sm_120), -3 for more than 3840 slots per query.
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
#define TK 128          // keys per tile = MMA M
#else
#define TK 64           // sm_120 correctness build: 99 KB smem per block -> half tiles (no MMA there)
#endif
#define KW (TK / 32)    // key warps
#define NH 16           // head columns = MMA N (rep <= 16, zero padded)
#define DMAX 256
#define TMEM_COLS 512   // tmem columns: (512 - O^T columns) / NH S tiles = 3840 keys per query at D = 256
#define OCOLS ((DMAX / 128) * NH)  // O^T accumulator columns (16 per 128 output dims)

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

#if HFA_TCGEN05
__device__ __forceinline__ void mbar_init(uint32_t addr, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(addr), "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint32_t addr, int parity) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
        "@P1 bra.uni DONE;\n\t"
        "bra.uni LAB_WAIT;\n\t"
        "DONE:\n\t"
        "}" ::"r"(addr),
        "r"(parity)
        : "memory");
}
// one key tile:  tmem[128 lanes x 16 cols] = Ktile[128 x D] . Qtile[16 x D]^T, both operands smem, 128B swizzle,
// K-major; 8-row groups 1024 B apart (SBO), K advanced 32 B per 16-element step inside the 128 B atom.
__device__ __forceinline__ void mma_tile(uint32_t kbuf, uint32_t qbuf, uint32_t tmem_d, int D) {
    static_assert(TK == 128 && KW == 4, "tcgen05 path: M = 128 keys per tile, lanes 0..127 = warps 0..3");
    const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | ((uint32_t)(NH >> 3) << 17) | ((uint32_t)(TK >> 4) << 24);
    const uint64_t dbase = ((uint64_t)(1024 >> 4) << 32) | (1ull << 46) | (2ull << 61);
    for (int kb = 0; kb < D / 64; ++kb) {
#pragma unroll
        for (int k2 = 0; k2 < 4; ++k2) {
            const uint64_t ad = dbase | ((kbuf + kb * TK * 128 + k2 * 32) >> 4);
            const uint64_t bd = dbase | ((qbuf + kb * NH * 128 + k2 * 32) >> 4);
            const int acc = (kb | k2) != 0;
            asm volatile(
                "{\n\t"
                ".reg .pred p;\n\t"
                "setp.ne.b32 p, %4, 0;\n\t"
                "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t"
                "}" ::"r"(tmem_d),
                "l"(ad), "l"(bd), "r"(idesc), "r"(acc));
        }
    }
}
// one key tile of P @ V:  tmem[128 dims x 16 heads] (+)= Vtile[128 keys x 128 dims]^T . Ptile[16 heads x 128 keys]^T
// per 128-dim half.  A = the V tile read MN-major (transpose-A bit): its layout per 64-dim block is [128 keys x
// 128 B] swizzled, so LBO (next 64-dim block) = TK * 128 B and SBO (next 8 keys) = 1024 B; a 16-key K step is
// 16 rows = 2048 B.  B = P^T, K-major like the Q tile: 64-key blocks NH * 128 B apart, 16-key step = 32 B.
__device__ __forceinline__ void mma_pv(uint32_t vbuf, uint32_t pbuf, uint32_t tmem_d, int D, int accumulate) {
    const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | (1u << 15) | ((uint32_t)(NH >> 3) << 17) | ((uint32_t)(128 >> 4) << 24);
    const uint64_t adesc = ((uint64_t)((TK * 128) >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 46) | (2ull << 61);
    const uint64_t bdesc = ((uint64_t)(1024 >> 4) << 32) | (1ull << 46) | (2ull << 61);
    for (int mh = 0; mh < D / 128; ++mh) {
#pragma unroll
        for (int ks = 0; ks < TK / 16; ++ks) {
            const uint64_t ad = adesc | ((vbuf + mh * 2 * TK * 128 + ks * 16 * 128) >> 4);
            const uint64_t bd = bdesc | ((pbuf + (ks >> 2) * NH * 128 + (ks & 3) * 32) >> 4);
            const int acc = accumulate | (ks != 0);
            asm volatile(
                "{\n\t"
                ".reg .pred p;\n\t"
                "setp.ne.b32 p, %4, 0;\n\t"
                "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t"
                "}" ::"r"(tmem_d + mh * NH),
                "l"(ad), "l"(bd), "r"(idesc), "r"(acc));
        }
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

// ------------------------------------------------------------------ kernel
__global__ void __launch_bounds__(NT, 1) hfa_fwd_v1(Args a) {
    extern __shared__ unsigned char smem_raw[];
    unsigned char *smem = (unsigned char *)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);  // swizzle atoms
    const int D = a.D, rep = a.H / a.Hkv, N = a.Nr + a.Nc, nt = (N + TK - 1) / TK;
    const int tile_bytes = TK * D * 2, q_bytes = NH * D * 2;
    unsigned char *kv0 = smem, *kv1 = smem + tile_bytes, *qs = smem + 2 * tile_bytes;
    unsigned char *ps0 = qs + q_bytes, *ps1 = ps0 + NH * TK * 2;  // P^T bf16 [NH][TK] tiles, swizzled K-major
    float *red = (float *)(ps1 + NH * TK * 2); // [KW][NH]  per-warp reductions
    float *mrow = red + KW * NH;               // [NH]      running max per head
    float *lrow = mrow + NH;                   // [NH]      running sum per head (later 1/sum)
    uint64_t *mbar = (uint64_t *)(lrow + NH);  // MMA-done barrier
    uint32_t *tmem_slot = (uint32_t *)(mbar + 1);
    int *sidx = (int *)(tmem_slot + 2);        // [N]  slot indices of the query (raw_idx | cmp_idx), loaded once

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int t = blockIdx.x % a.Tq, g = (blockIdx.x / a.Tq) % a.Hkv, b = blockIdx.x / (a.Tq * a.Hkv);
    const int *ri = a.raw_idx + ((size_t)b * a.Tq + t) * a.Nr, *ci = a.cmp_idx + ((size_t)b * a.Tq + t) * a.Nc;
    const bf16 *kb = a.k + ((size_t)b * a.Hkv + g) * a.T * D, *vb = a.v + ((size_t)b * a.Hkv + g) * a.T * D;
    const bf16 *kcb = a.kc + ((size_t)b * a.Hkv + g) * a.NB * D, *vcb = a.vc + ((size_t)b * a.Hkv + g) * a.NB * D;
    const size_t qrow0 = (((size_t)b * a.H + (size_t)g * rep) * a.Tq + t) * (size_t)D;  // head r: + r*Tq*D
    const int cpr = D >> 3;                                   // 16-byte chunks per row
    const int cps = cpr == 32 ? 5 : cpr == 16 ? 4 : cpr == 24 ? 0 : 3;  // log2(cpr), 0 = use division

    auto slot_idx = [&](int j) -> int { return sidx[j]; };  // j < N; valid after the setup __syncthreads
    auto gather = [&](int i, const bf16 *rb, const bf16 *cb, unsigned char *buf) {   // tile i of (rb | cb) -> buf
        const uint32_t base = smem_u32(buf);
        const int j0 = i * TK;
#pragma unroll 4
        for (int c = tid; c < TK * cpr; c += NT) {
            const int r = cps ? c >> cps : c / cpr, ch = c - r * cpr, j = j0 + r;
            const int idx = j < N ? slot_idx(j) : -1;
            const bf16 *src = rb;
            if (idx >= 0) src = (j < a.Nr ? rb : cb) + (size_t)idx * D + ch * 8;
            cp_async16(base + swz(r, ch, TK), src, idx >= 0 ? 16 : 0);
        }
    };

    // ---- setup: Q tile (rows >= rep zero), barriers, tmem, first K tile
    {
        const uint32_t base = smem_u32(qs);
        for (int c = tid; c < NH * cpr; c += NT) {
            const int r = cps ? c >> cps : c / cpr, ch = c - r * cpr;
            const bf16 *src = a.q;
            int bytes = 0;
            if (r < rep) { src = a.q + qrow0 + (size_t)r * a.Tq * D + ch * 8; bytes = 16; }
            cp_async16(base + swz(r, ch, NH), src, bytes);
        }
    }
    for (int j = tid; j < N; j += NT) sidx[j] = j < a.Nr ? ri[j] : ci[j - a.Nr];  // slot indices -> smem, once
    if (tid < NH) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
    __syncthreads();  // sidx visible to every thread before the first gather
    gather(0, kb, kcb, kv0);
    cp_async_commit();
    uint32_t tmem_base = 0;
#if HFA_TCGEN05
    const uint32_t tmem_o = NH * nt;  // O^T columns follow the S tiles
    int ncols = 32;
    while (ncols < NH * nt + (D / 128) * NH) ncols <<= 1;
    if (tid == 0) {
        mbar_init(smem_u32(mbar), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(tmem_slot)), "r"(ncols));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    tmem_base = *(volatile uint32_t *)tmem_slot;
#else
    __syncthreads();
#endif

    float bh[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) bh[h] = h < rep ? a.bias[g * rep + h] : 0.f;

#if !HFA_TCGEN05
    // plain-CUDA stand-in for the score GEMM (sm_120 correctness build): K row from gmem, Q from the swizzled tile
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
                const uint4 qq = *(const uint4 *)(qs + swz(h, ch, NH));
                const bf16 *qp = (const bf16 *)&qq;
#pragma unroll
                for (int e = 0; e < 8; ++e) x[h] += __bfloat162float(qp[e]) * __bfloat162float(kp[e]);
            }
        }
    };
#endif

    // ---- pass 1: score tiles into tmem, running (max, sum) per head
    float x[NH];
    for (int i = 0; i < nt; ++i) {
        unsigned char *buf = (i & 1) ? kv1 : kv0;
        if (i + 1 < nt) { gather(i + 1, kb, kcb, (i & 1) ? kv0 : kv1); cp_async_commit(); cp_async_wait<1>(); }
        else cp_async_wait<0>();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // generic-proxy smem writes -> async proxy (MMA)
        __syncthreads();
        const int j = i * TK + tid;
        const bool valid = warp < KW && j < N && slot_idx(j) >= 0;
#if HFA_TCGEN05
        if (tid == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            mma_tile(smem_u32(buf), smem_u32(qs), tmem_base + NH * i, D);
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(smem_u32(mbar)) : "memory");
        }
        mbar_wait(smem_u32(mbar), i & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if (warp < KW) tmem_ld16(tmem_base + ((uint32_t)(warp * 32) << 16) + NH * i, x);
#else
        if (warp < KW) score_plain(j, valid, x);
#endif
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
        if (tid < NH) {
            float mt = red[tid];
#pragma unroll
            for (int w = 1; w < KW; ++w) mt = fmaxf(mt, red[w * NH + tid]);
            const float mo = mrow[tid], mn = fmaxf(mo, mt);
            lrow[tid] *= (mn == -INFINITY) ? 0.f : __expf(mo - mn);
            mrow[tid] = mn;
        }
        __syncthreads();
        if (warp < KW) {
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const float p = valid ? __expf(x[h] - mrow[h]) : 0.f;
                const float s = warp_sum(p);
                if (lane == 0) red[warp * NH + h] = s;
            }
        }
        __syncthreads();
        if (tid < NH) {
            float s = red[tid];
#pragma unroll
            for (int w = 1; w < KW; ++w) s += red[w * NH + tid];
            lrow[tid] += s;
        }
    }
    __syncthreads();  // all score MMAs done (waited above), K buffers free
    if (tid < NH) lrow[tid] = lrow[tid] > 0.f ? 1.f / lrow[tid] : 0.f;

    // ---- pass 2: V tiles; P^T = exp(x - m) as a bf16 [NH][TK] swizzled tile; O^T[D, NH] += V^T . P^T on tcgen05
    // (sm_120: plain loop over the same P^T tile, thread = output column).  MMA i runs while tile i+1 is gathered
    // and its P is computed; the wait for MMA i-1 at the top of iteration i frees V buffer (i+1)&1 and P buffer i&1.
    gather(0, vb, vcb, kv0);
    cp_async_commit();
    float o[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) o[h] = 0.f;
    const int d = tid;
#if !HFA_TCGEN05
    const int dkb = d >> 6, dcc = (d >> 3) & 7, dwi = d & 7;
#endif
    for (int i = 0; i < nt; ++i) {
        unsigned char *buf = (i & 1) ? kv1 : kv0, *pb = (i & 1) ? ps1 : ps0;
#if HFA_TCGEN05
        if (i > 0) mbar_wait(smem_u32(mbar), (nt + i - 1) & 1);  // P.V MMA of tile i-1 (commit nt+i-1) done
#endif
        if (i + 1 < nt) { gather(i + 1, vb, vcb, (i & 1) ? kv0 : kv1); cp_async_commit(); cp_async_wait<1>(); }
        else cp_async_wait<0>();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // V tile i (generic-proxy writes) -> MMA
        __syncthreads();  // V tile i landed in every thread's view
        const int j = i * TK + tid;
        const bool valid = warp < KW && j < N && slot_idx(j) >= 0;
#if HFA_TCGEN05
        if (warp < KW) tmem_ld16(tmem_base + ((uint32_t)(warp * 32) << 16) + NH * i, x);
#else
        if (warp < KW) score_plain(j, valid, x);
#endif
        if (warp < KW) {  // key row tid of the tile: P^T[h][tid] at swz(h, tid / 8) + (tid % 8) * 2
            const float bb = j >= a.Nr ? 1.f : 0.f;
            unsigned char *pr = pb + ((tid & 7) << 1);
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const float p = valid ? __expf(x[h] * a.scale + bb * bh[h] - mrow[h]) : 0.f;
                *(bf16 *)(pr + swz(h, tid >> 3, NH)) = __float2bfloat16(p);
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // P^T writes -> MMA
        __syncthreads();
#if HFA_TCGEN05
        if (tid == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            mma_pv(smem_u32(buf), smem_u32(pb), tmem_base + tmem_o, D, i != 0);
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(smem_u32(mbar)) : "memory");
        }
#else
        if (d < D) {
            const unsigned char *vt = buf + dkb * TK * 128 + dwi * 2;
            for (int key = 0; key < TK; ++key) {
                const float v = __bfloat162float(*(const bf16 *)(vt + key * 128 + ((dcc ^ (key & 7)) << 4)));
                const unsigned char *pk = pb + ((key & 7) << 1);
#pragma unroll
                for (int h = 0; h < NH; ++h) o[h] += __bfloat162float(*(const bf16 *)(pk + swz(h, key >> 3, NH))) * v;
            }
        }
        __syncthreads();  // P and V buffer reads done before the next tile overwrites them
#endif
    }
#if HFA_TCGEN05
    mbar_wait(smem_u32(mbar), (2 * nt - 1) & 1);  // last P.V MMA (commit 2nt-1) done
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (d < D) tmem_ld16(tmem_base + tmem_o + (uint32_t)(warp >> 2) * NH + ((uint32_t)((warp & 3) * 32) << 16), o);
#endif
    if (d < D) {
#pragma unroll
        for (int r = 0; r < NH; ++r)
            if (r < rep) a.out[qrow0 + (size_t)r * a.Tq * D + d] = __float2bfloat16(o[r] * lrow[r]);
    }
#if HFA_TCGEN05
    __syncthreads();  // all tmem reads done
    if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem_base), "r"(ncols));
#endif
}

extern "C" int hfa_fwd(const void *q, const void *k, const void *v, const void *kc, const void *vc,
                       const int *raw_idx, const int *cmp_idx, const float *bias, void *out, float scale,
                       int B, int H, int Hkv, int T, int Tq, int NB, int D, int Nr, int Nc) {
    if (H % Hkv || H / Hkv > NH) return -1;
    if (D % (HFA_SM100 ? 128 : 64) || D > DMAX || D < 64) return -2;
    if (Nr + Nc < 1 || (HFA_SM100 && Nr + Nc > ((TMEM_COLS - OCOLS) / NH) * TK)) return -3;
    Args a{(const bf16 *)q, (const bf16 *)k, (const bf16 *)v, (const bf16 *)kc, (const bf16 *)vc, raw_idx, cmp_idx,
           bias, (bf16 *)out, scale, B, H, Hkv, T, Tq, NB, D, Nr, Nc};
    const size_t smem = 1024 + (size_t)2 * TK * D * 2 + NH * D * 2 + 2 * NH * TK * 2 + KW * NH * 4 + 2 * NH * 4 + 16 +
                        (size_t)(Nr + Nc) * 4;  // + the slot index vector
    cudaError_t e = cudaFuncSetAttribute(hfa_fwd_v1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return (int)e;
    hfa_fwd_v1<<<B * Hkv * Tq, NT, smem>>>(a);
    return (int)cudaGetLastError();
}
