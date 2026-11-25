// Hybrid QSA+CSA attention, gathered forward.  Contract: hybrid_attn/sparse.py::gathered_attention.
//
//   O[b,h,t,:] = sum_j P[j] * Vsrc_j,   P = softmax_j( scale * Q[b,h,t,:] . Ksrc_j  (+ bias[h] for compressed slots) )
//   slots j:  raw_idx[b,t,0..Nr)  -> rows of K/V   [B,Hkv,T ,D]
//             cmp_idx[b,t,0..Nc)  -> rows of Kc/Vc [B,Hkv,NB,D]        index -1 = empty slot
//   query head h reads KV head h / (H/Hkv).  All tensors bf16, contiguous; bias fp32 [H]; output bf16 [B,H,Tq,D].
//
// THIS FILE IS THE BASELINE: plain CUDA, no tensor cores, one CTA per (b, kv head, query).  It exists to be correct
// and to run on any architecture (sm_120 locally, sm_100a on B200).  The optimisation loop replaces the body, not
// the entry point `hfa_fwd`.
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

#define NT 256

__global__ void hfa_fwd_baseline(Args a) {
    extern __shared__ float lg[];                       // [rep][N]
    const int rep = a.H / a.Hkv, N = a.Nr + a.Nc;
    const int t = blockIdx.x % a.Tq, g = (blockIdx.x / a.Tq) % a.Hkv, b = blockIdx.x / (a.Tq * a.Hkv);
    const int *ri = a.raw_idx + ((size_t)b * a.Tq + t) * a.Nr, *ci = a.cmp_idx + ((size_t)b * a.Tq + t) * a.Nc;
    const bf16 *kb = a.k + ((size_t)b * a.Hkv + g) * a.T * a.D, *vb = a.v + ((size_t)b * a.Hkv + g) * a.T * a.D;
    const bf16 *kcb = a.kc + ((size_t)b * a.Hkv + g) * a.NB * a.D, *vcb = a.vc + ((size_t)b * a.Hkv + g) * a.NB * a.D;
    const size_t qrow0 = (((size_t)b * a.H + (size_t)g * rep) * a.Tq + t) * a.D;  // head r: + r*Tq*D

    // 1. logits: one slot per thread
    for (int j = threadIdx.x; j < N; j += NT) {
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
    // 2. softmax per head (fp32)
    if (threadIdx.x < rep) {
        float *row = lg + threadIdx.x * N, mx = -INFINITY, sum = 0.f;
        for (int j = 0; j < N; ++j) mx = fmaxf(mx, row[j]);
        for (int j = 0; j < N; ++j) { row[j] = __expf(row[j] - mx); sum += row[j]; }
        const float inv = 1.f / sum;
        for (int j = 0; j < N; ++j) row[j] *= inv;
    }
    __syncthreads();
    // 3. O = P V: one output column per thread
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

extern "C" int hfa_fwd(const void *q, const void *k, const void *v, const void *kc, const void *vc,
                       const int *raw_idx, const int *cmp_idx, const float *bias, void *out, float scale,
                       int B, int H, int Hkv, int T, int Tq, int NB, int D, int Nr, int Nc) {
    if (H % Hkv || H / Hkv > 32) return -1;
    Args a{(const bf16 *)q, (const bf16 *)k, (const bf16 *)v, (const bf16 *)kc, (const bf16 *)vc, raw_idx, cmp_idx,
           bias, (bf16 *)out, scale, B, H, Hkv, T, Tq, NB, D, Nr, Nc};
    const size_t smem = (size_t)(H / Hkv) * (Nr + Nc) * sizeof(float);
    cudaError_t e = cudaFuncSetAttribute(hfa_fwd_baseline, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return (int)e;
    hfa_fwd_baseline<<<B * Hkv * Tq, NT, smem>>>(a);
    return (int)cudaGetLastError();
}
