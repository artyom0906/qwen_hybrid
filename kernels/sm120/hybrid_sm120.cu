// Fused hybrid (QSA + CSA) attention forward for the RTX 5090 (sm_120), inference only.  CUDA + inline PTX.
//
//   out[t, h, :] = sum_j P_j V_j,   P = softmax_j( scale * q[t, h] . K_j + (j compressed ? bias[h] : 0) )
//
// over the entries j of the list of query t (list[t, :L] int32, -1 = empty; entries < split index the raw tables
// k / v, entries >= split the compressed tables kc / vc).  One launch: gather of the rows, scores, online softmax
// and the weighted V sum.  No tcgen05 on sm_120 (ptxas rejects it, probes/p3_tcgen05.cu), so the two GEMMs are
// warp-level mma.sync.m16n8k16 (bf16 x bf16 -> fp32), and -- the point of this design -- the gathered rows never
// pass through shared memory: every lane loads from GLOBAL memory exactly the 16 B chunks of the K / V rows that
// its own MMA fragment registers need.
//
// Grid = (queries, Hkv).  A CTA = W warps (template parameter, 1 / 2 / 4 / 8) and serves one (query, KV head): the
// `rep` query heads of that KV head (rep <= 16) are the M = 16 rows of every MMA.  Warp w owns the 16-key groups
// G = w, w + W, w + 2W, ... of the list and runs a complete online softmax (log2 domain) over them, with its own
// running maxima and its own fp32 accumulator O[16 heads x 256 dims] = 128 registers per lane (~244 registers per
// thread in total, no spills: 8 warps per SM).
//   W = 1  no shared state between warps at all: 8 independent (query, head) CTAs per SM, the result goes from the
//          registers to the output row.  Throughput mode (prefill).
//   W = 8  the 8 warps of a CTA split one list; their partial results (max, sum, O) are merged through shared
//          memory at the end.  Latency mode (decode: few queries, most SMs idle anyway).
//
// One 16-key group, lane = (gi = lane / 4, j = lane % 4):
//   list   lanes 0..15 load the 16 entries, 6 shuffles hand every lane the ids it needs
//   QK     twice (keys 0..7, 8..15):  S[16 heads x 8 keys] = sum over 16 k-steps of mma(A = Q, B = K^T).
//          B fragment of key gi: 2 words per k-step.  The 256 dims are contracted, so their order is free: k-step
//          s = 2i + h of lane j uses words {2h, 2h + 1} of the 16 B chunk 4i + j of the row.  => 8 x ld.global.v4
//          per lane, and one load instruction of the warp covers 64 contiguous bytes of each of the 8 rows.
//          The A fragments of Q in the same dim order are prepared once per CTA in shared memory (8 KB).
//   softmax S * scale (+ bias, -inf for empty), max over the group per head (2 shuffles), P = 2^(S - max);
//          the accumulators are rescaled only when some maximum of the warp moved.
//          The C fragments of the two QK results are, repacked to bf16 pairs, exactly the A fragment
//          P[16 heads x 16 keys] of the second GEMM (no shuffle, no smem).
//   PV     O[16 heads x 8 dims] += mma(A = P, B = V[16 keys x 8 dims]) for 32 dim tiles.  A B register holds one
//          dim of two neighbouring keys: the lane loads the same chunk of keys 2j, 2j + 1 (and 8 + 2j, 9 + 2j) and
//          interleaves the halves.  Dim tile nt = 8i + e of lane gi is element e of chunk gi + 8i.
//          => 16 x ld.global.v4 per lane, one instruction covers 128 contiguous bytes of each of 4 rows.
// All loads of a phase are issued before its first MMA, and the list entries are read one group ahead.
// Shared memory is only ever accessed lane-contiguously (address = ... + lane * const <= 16 B): a staging layout
// with a 64 - 256 B stride between lanes made the merge 10 x slower on this GPU.
//
// Tables are addressed as base + row * row_stride + head * head_stride (bytes), so [T, Hkv, 256] and
// [Hkv, T, 256] (the decoder state) both work without a copy.  Row addresses must be 16 B aligned.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#ifndef VPF
#define VPF 0   // experiment, off: before the QK MMAs of a group, 1 = touch its V rows (one dead load per row),
                // 2 = prefetch.global.L2 them.  Measured: 1 no change; 2 cold decode +-0 at W = 8, -7 % at W = 1,
                // prefill on uniform lists 9 % slower.
#endif

#ifndef DBG_VI
#define DBG_VI 4   // ablation builds only: PV dim quarters actually computed (wrong results below 4)
#endif
#ifndef DBG_KI
#define DBG_KI 8   // ablation builds only: QK chunk pairs actually computed (wrong results below 8)
#endif

struct Args {
    const char *q, *k, *v, *kc, *vc;
    int64_t q_rs, q_hs, k_rs, k_hs, v_rs, v_hs, kc_rs, kc_hs, vc_rs, vc_hs;   // strides in bytes
    const int *list, *end;
    const float *bias;
    char *out;              // [nq, H, 256] bf16, contiguous
    float scale;
    int H, Hkv, rep, nq, L, split;
};

#define LOG2E 1.4426950408889634f
#define SQ_BYTES 8192            // Q fragments [16 k-steps][32 lanes][16 B]; W > 1: later the bf16 output [16 heads][256]
#define STAGE_FLOATS 16384       // W > 1: staging area of the merge (64 KB)
#define RSTAGE(W) (STAGE_FLOATS / ((W) * 32) < 128 ? STAGE_FLOATS / ((W) * 32) : 128)   // accumulators staged per round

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
__device__ __forceinline__ void mma(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg16(const char *p) {
    uint4 r;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
    return r;
}
__device__ __forceinline__ void touch(const char *p) {
#if VPF == 2
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p) : "memory");
#else
    uint32_t x;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(x) : "l"(p) : "memory");
#endif
}

#ifndef MINB
#define MINB 1   // W = 1: CTAs per SM that ptxas must make room for (65536 registers / (32 threads x MINB)); 1 = no cap
#endif
template <int W>
__global__ void __launch_bounds__(W * 32, W == 1 ? MINB : 1) hfa120_kernel(const Args a) {
    extern __shared__ __align__(16) unsigned char smem[];
    uint4 *sq = (uint4 *)smem;
    float *red = (float *)(smem + SQ_BYTES);   // [W][32]: m (16 heads), l (16 heads) of each warp
    float *stage = red + W * 32;               // W > 1: [RSTAGE][W][32 lanes]
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gi = lane >> 2, j = lane & 3;
    const int t = blockIdx.x, g = blockIdx.y, rep = a.rep;

    // ---- Q fragments, once per CTA: k-step s of lane (gi, j) = {Q[gi] w0, Q[gi + 8] w0, Q[gi] w1, Q[gi + 8] w1}
    {
        const char *qrow = a.q + (int64_t)t * a.q_rs + (int64_t)(g * rep) * a.q_hs + j * 16;
        for (int i = w; i < 8; i += W) {
            uint4 q0 = make_uint4(0, 0, 0, 0), q1 = q0;
            if (gi < rep) q0 = ldg16(qrow + (int64_t)gi * a.q_hs + i * 64);
            if (gi + 8 < rep) q1 = ldg16(qrow + (int64_t)(gi + 8) * a.q_hs + i * 64);
            sq[(2 * i) * 32 + lane] = make_uint4(q0.x, q1.x, q0.y, q1.y);
            sq[(2 * i + 1) * 32 + lane] = make_uint4(q0.z, q1.z, q0.w, q1.w);
        }
    }
    const float bh0 = gi < rep ? a.bias[g * rep + gi] * LOG2E : 0.f;
    const float bh1 = gi + 8 < rep ? a.bias[g * rep + gi + 8] * LOG2E : 0.f;
    const float sc = a.scale * LOG2E;
    const int *lp = a.list + (int64_t)t * a.L;
    const int ng = (a.end[t] + 15) >> 4;
    if (W > 1) __syncthreads(); else __syncwarp();

    float acc[32][4];
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    // the list entries of a group are read one group ahead (lanes 0..15; -1 beyond the list)
    auto list16 = [&](int G) {
        int x = -1;
        if (G < ng && lane < 16 && G * 16 + lane < a.L) x = lp[G * 16 + lane];
        return x;
    };
    int xn = list16(w);
#pragma unroll 1
    for (int G = w; G < ng; G += W) {
        const int e0 = G * 16;
        const int x = xn;
        xn = list16(G + W);
        if (__ballot_sync(0xffffffffu, x >= 0) == 0u) continue;   // 16 empty slots
        int kid[2], vid[4];
        kid[0] = __shfl_sync(0xffffffffu, x, gi);
        kid[1] = __shfl_sync(0xffffffffu, x, 8 + gi);
#pragma unroll
        for (int r = 0; r < 4; ++r) vid[r] = __shfl_sync(0xffffffffu, x, (r >> 1) * 8 + 2 * j + (r & 1));
        const char *vp[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const bool cmp = e0 + (r >> 1) * 8 + 2 * j + (r & 1) >= a.split;
            vp[r] = (cmp ? a.vc : a.v) + (int64_t)max(vid[r], 0) * (cmp ? a.vc_rs : a.v_rs) + (int64_t)g * (cmp ? a.vc_hs : a.v_hs) + gi * 16;
        }
#if VPF
#pragma unroll
        for (int r = 0; r < 4; ++r) touch(vp[r] + (gi & 3) * 128 - gi * 16);
#endif
        // ---- QK, 8 keys at a time; all 16 loads of the lane are issued before the first MMA needs one
        float s[2][4];
        uint4 kw[2][8];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const bool cmp = e0 + sub * 8 + gi >= a.split;
            const char *p = (cmp ? a.kc : a.k) + (int64_t)max(kid[sub], 0) * (cmp ? a.kc_rs : a.k_rs) + (int64_t)g * (cmp ? a.kc_hs : a.k_hs) + j * 16;
#pragma unroll
            for (int i = 0; i < DBG_KI; ++i) kw[sub][i] = ldg16(p + i * 64);
        }
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < DBG_KI; ++i) {
                uint4 qa = sq[(2 * i) * 32 + lane];
                mma(c, qa.x, qa.y, qa.z, qa.w, kw[sub][i].x, kw[sub][i].y);
                qa = sq[(2 * i + 1) * 32 + lane];
                mma(c, qa.x, qa.y, qa.z, qa.w, kw[sub][i].z, kw[sub][i].w);
            }
            const int ec = e0 + sub * 8 + 2 * j;                 // this lane holds keys ec, ec + 1 of heads gi, gi + 8
            const bool ok0 = vid[sub * 2] >= 0, ok1 = vid[sub * 2 + 1] >= 0, c0 = ec >= a.split, c1 = ec + 1 >= a.split;
            s[sub][0] = ok0 ? c[0] * sc + (c0 ? bh0 : 0.f) : -INFINITY;
            s[sub][1] = ok1 ? c[1] * sc + (c1 ? bh0 : 0.f) : -INFINITY;
            s[sub][2] = ok0 ? c[2] * sc + (c0 ? bh1 : 0.f) : -INFINITY;
            s[sub][3] = ok1 ? c[3] * sc + (c1 ? bh1 : 0.f) : -INFINITY;
        }
        // ---- online softmax over the 16 keys
        float x0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        float x1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
        x0 = fmaxf(fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2)), m0);
        x1 = fmaxf(fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2)), m1);
        const float n0 = x0 == -INFINITY ? 0.f : x0, n1 = x1 == -INFINITY ? 0.f : x1;
        const float al0 = exp2_fast(fminf((m0 == -INFINITY ? 0.f : m0) - n0, 0.f));
        const float al1 = exp2_fast(fminf((m1 == -INFINITY ? 0.f : m1) - n1, 0.f));
        m0 = x0;
        m1 = x1;
        float p[2][4];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            p[sub][0] = exp2_fast(s[sub][0] - n0);
            p[sub][1] = exp2_fast(s[sub][1] - n0);
            p[sub][2] = exp2_fast(s[sub][2] - n1);
            p[sub][3] = exp2_fast(s[sub][3] - n1);
        }
        l0 = l0 * al0 + (p[0][0] + p[0][1]) + (p[1][0] + p[1][1]);
        l1 = l1 * al1 + (p[0][2] + p[0][3]) + (p[1][2] + p[1][3]);
        if (__ballot_sync(0xffffffffu, al0 != 1.f || al1 != 1.f) != 0u) {
#pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                acc[nt][0] *= al0;
                acc[nt][1] *= al0;
                acc[nt][2] *= al1;
                acc[nt][3] *= al1;
            }
        }
        const uint32_t a0 = bf16x2(p[0][0], p[0][1]), a1 = bf16x2(p[0][2], p[0][3]);
        const uint32_t a2 = bf16x2(p[1][0], p[1][1]), a3 = bf16x2(p[1][2], p[1][3]);
        // ---- PV; again all 16 loads first
        uint4 vw[4][4];
#pragma unroll
        for (int i = 0; i < DBG_VI; ++i)
#pragma unroll
            for (int r = 0; r < 4; ++r) vw[i][r] = ldg16(vp[r] + i * 128);
#pragma unroll
        for (int i = 0; i < DBG_VI; ++i) {
#pragma unroll
            for (int wd = 0; wd < 4; ++wd) {
                const uint32_t u0 = ((const uint32_t *)&vw[i][0])[wd], u1 = ((const uint32_t *)&vw[i][1])[wd];
                const uint32_t u2 = ((const uint32_t *)&vw[i][2])[wd], u3 = ((const uint32_t *)&vw[i][3])[wd];
                mma(acc[i * 8 + wd * 2], a0, a1, a2, a3, (u0 & 0xffffu) | (u1 << 16), (u2 & 0xffffu) | (u3 << 16));
                mma(acc[i * 8 + wd * 2 + 1], a0, a1, a2, a3, (u0 >> 16) | (u1 & 0xffff0000u), (u2 >> 16) | (u3 & 0xffff0000u));
            }
        }
    }

    // ---- merge the W partial softmaxes; acc[nt][c] = O[head gi + 8 (c >> 1)][dim (2j + (c & 1) + 8 (nt >> 3)) * 8 + (nt & 7)]
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    __nv_bfloat16 *ob = (__nv_bfloat16 *)smem;   // the Q fragments are dead once every warp is here
    float f0, f1;
    char *orow = a.out + ((int64_t)t * a.H + (int64_t)g * rep) * 512;
    if (W == 1) {
        // the lane holds, per i = nt >> 3 and head, the 16 consecutive dims (2j + 8i) * 8 ...: two 16 B stores each,
        // straight from the registers to the output row
        f0 = l0 > 0.f ? 1.f / l0 : 0.f;
        f1 = l1 > 0.f ? 1.f / l1 : 0.f;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            if (gi + hh * 8 < rep) {
                const float f = hh ? f1 : f0;
                char *op = orow + (gi + hh * 8) * 512 + j * 32;
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        uint32_t o[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) o[e] = bf16x2(acc[i * 8 + 2 * e][hh * 2 + c] * f, acc[i * 8 + 2 * e + 1][hh * 2 + c] * f);
                        asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(op + i * 128 + c * 16), "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]) : "memory");
                    }
            }
        }
        return;
    } else {
        if (j == 0) {
            red[w * 32 + gi] = m0;
            red[w * 32 + gi + 8] = m1;
            red[w * 32 + 16 + gi] = l0;
            red[w * 32 + 24 + gi] = l1;
        }
        __syncthreads();
        float M0 = -INFINITY, M1 = -INFINITY, L0 = 0.f, L1 = 0.f;
#pragma unroll
        for (int ww = 0; ww < W; ++ww) {
            M0 = fmaxf(M0, red[ww * 32 + gi]);
            M1 = fmaxf(M1, red[ww * 32 + gi + 8]);
        }
#pragma unroll
        for (int ww = 0; ww < W; ++ww) {
            const float la = red[ww * 32 + 16 + gi], lb = red[ww * 32 + 24 + gi];
            if (la > 0.f) L0 += la * exp2_fast(red[ww * 32 + gi] - M0);
            if (lb > 0.f) L1 += lb * exp2_fast(red[ww * 32 + gi + 8] - M1);
        }
        f0 = (L0 > 0.f && m0 > -INFINITY) ? exp2_fast(m0 - M0) / L0 : 0.f;
        f1 = (L1 > 0.f && m1 > -INFINITY) ? exp2_fast(m1 - M1) / L1 : 0.f;
        // every thread stages its (scaled) accumulators, R at a time; then thread (w, lane) sums over the warps the
        // values xx = w, w + W, ... of its lane and stores them as bf16 at their place in the output row
        const int R = RSTAGE(W);
#pragma unroll
        for (int r = 0; r < 128 / R; ++r) {
#pragma unroll
            for (int xx = 0; xx < R; ++xx) {       // stage[xx][warp][lane]: one store of the warp = 128 contiguous bytes
                const int id = r * R + xx;
                stage[(xx * W + w) * 32 + lane] = acc[id >> 2][id & 3] * ((id & 2) ? f1 : f0);
            }
            __syncthreads();
#pragma unroll 1
            for (int xx = w; xx < R; xx += W) {
                float sum = 0.f;
#pragma unroll
                for (int ww = 0; ww < W; ++ww) sum += stage[(xx * W + ww) * 32 + lane];
                const int id = r * R + xx, nt = id >> 2, c = id & 3;
                const int head = gi + (c >> 1) * 8, dim = (2 * j + (c & 1) + 8 * (nt >> 3)) * 8 + (nt & 7);
                if (head < rep) ob[head * 256 + dim] = __float2bfloat16(sum);
            }
            __syncthreads();
        }
    }
    for (int c = tid; c < rep * 32; c += W * 32) {
        const uint4 o = ((const uint4 *)ob)[c];
        asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(orow + c * 16), "r"(o.x), "r"(o.y), "r"(o.z), "r"(o.w) : "memory");
    }
}

static int g_smem_pad = 0;   // experiment: extra shared memory per CTA = fewer CTAs per SM
extern "C" void hfa120_set_smem_pad(int bytes) { g_smem_pad = bytes; }

template <int W>
static int launch(const Args &a, cudaStream_t stream) {
    const size_t smem = SQ_BYTES + (W > 1 ? (size_t)W * 32 * 4 + (size_t)W * 32 * RSTAGE(W) * 4 : 0) + g_smem_pad;
    static bool attr[64] = {false};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 64 && !attr[dev]) {
        cudaError_t e = cudaFuncSetAttribute(hfa120_kernel<W>, cudaFuncAttributeMaxDynamicSharedMemorySize, 101376);
        if (e != cudaSuccess) return (int)e;
        attr[dev] = true;
    }
    hfa120_kernel<W><<<dim3(a.nq, a.Hkv), W * 32, smem, stream>>>(a);
    return (int)cudaGetLastError();
}

// strides[10] = row / head stride in bytes of q, k, v, kc, vc.  Returns 0, a negative argument error or a CUDA error.
// `stream`: the CUDA stream to launch on (torch's current stream; 0 = the default stream).
extern "C" int hfa120_fwd_s(int device, const void *q, const void *k, const void *v, const void *kc, const void *vc,
                            const int64_t *strides, const int *list, const int *end, const float *bias, void *out,
                            float scale, int H, int Hkv, int nq, int L, int split, int W, void *stream_) {
    cudaStream_t stream = (cudaStream_t)stream_;
    if (Hkv < 1 || H % Hkv || H / Hkv > 16) return -1;
    if (nq < 1 || L < 1 || Hkv > 65535) return -2;
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess) return -3;
    if (cur != device && cudaSetDevice(device) != cudaSuccess) return -3;
    Args a;
    a.q = (const char *)q; a.k = (const char *)k; a.v = (const char *)v; a.kc = (const char *)kc; a.vc = (const char *)vc;
    a.q_rs = strides[0]; a.q_hs = strides[1]; a.k_rs = strides[2]; a.k_hs = strides[3]; a.v_rs = strides[4]; a.v_hs = strides[5];
    a.kc_rs = strides[6]; a.kc_hs = strides[7]; a.vc_rs = strides[8]; a.vc_hs = strides[9];
    a.list = list; a.end = end; a.bias = bias; a.out = (char *)out; a.scale = scale;
    a.H = H; a.Hkv = Hkv; a.rep = H / Hkv; a.nq = nq; a.L = L; a.split = split;
    int rc;
    switch (W) {
        case 1: rc = launch<1>(a, stream); break;
        case 2: rc = launch<2>(a, stream); break;
        case 4: rc = launch<4>(a, stream); break;
        case 8: rc = launch<8>(a, stream); break;
        default: rc = -4;
    }
    if (cur != device) cudaSetDevice(cur);
    return rc;
}

extern "C" int hfa120_fwd(int device, const void *q, const void *k, const void *v, const void *kc, const void *vc,
                          const int64_t *strides, const int *list, const int *end, const float *bias, void *out,
                          float scale, int H, int Hkv, int nq, int L, int split, int W) {
    return hfa120_fwd_s(device, q, k, v, kc, vc, strides, list, end, bias, out, scale, H, Hkv, nq, L, split, W, nullptr);
}

extern "C" int hfa120_sync(int device) {   // for benchmarks without torch
    int cur = -1;
    cudaGetDevice(&cur);
    if (cur != device) cudaSetDevice(device);
    const int rc = (int)cudaDeviceSynchronize();
    if (cur != device) cudaSetDevice(cur);
    return rc;
}
