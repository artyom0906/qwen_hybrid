// MoE expert step straight from NVFP4-packed weights (flashnext.loader.QuantExperts layout), for a handful of tokens.
//
//   out[t] = sum_k  wt[t,k] * down_e( silu(gate_e x_t) * up_e x_t ),   e = idx[t,k]
//
// The weights are never materialised: every 16-weight block is decoded in registers while it is multiplied.
// Two launches per call (plain CUDA, no tensor cores: runs on sm_100 and sm_120 alike):
//   stage 1  one warp per (pair, i): the gate row i and the up row i of the expert -> act[pair, i]  (fp32 scratch)
//   stage 2  8 lanes per (token, h): row h of the K down matrices against act, weighted sum -> out[t, h] bf16
//
// Arithmetic mirrors the stock torch path so the result differs from it only by fp32 summation order:
//   w      = bf16( e2m1[code] * (fp8[scale] * s2) )            (the loader rounds the dequantised weights to bf16)
//   g, u   = bf16( sum_j w_j x_j )  (fp32 accumulation), a = bf16( bf16(silu(g)) * u )
//   y_k    = bf16( bf16( sum_i w_i a_i ) * wt_k )
//   out    = mode 0 (T == 1):  bf16( fp32 sum_k y_k )                    (torch .sum(0) accumulates in fp32)
//            mode 1 (T  > 1):  bf16 running sum in ascending expert id   (the stock loop's index_add_ order)
// Per block the 8 magnitudes e2m1 * s take two rounded values a = bf16(s), b = bf16(1.5 s) times a power of two, so
// a block costs  a * sum(pa_j x_j) + b * sum(pb_j x_j)  with pa / pb from a 256-entry byte table in shared memory.
#include <cuda_runtime.h>
#include <cstdint>

struct Layer {              // static per expert module
    const uint8_t *blob;    // (slots, stride) u8
    int64_t stride;
    int64_t off[4];         // gate_up codes | gate_up scales | down codes | down scales
    const float *gu_s2;     // (E, 2I)
    const float *dn_s2;     // (E)
    const float *fp8;       // (256) value of every FP8 E4M3 byte
    int H, I, K, pad;
};

struct Call {
    const int64_t *idx;     // (T, K) expert ids
    const int32_t *slot;    // (T * K) row of `blob` per pair, or null: the expert id
    const uint16_t *x;      // (T, H) bf16
    const uint16_t *wt;     // (T, K) bf16
    float *act;             // (T * K, I) scratch
    uint16_t *out;          // (T, H) bf16
    int T, mode, rp1, rp2;
};

__device__ __forceinline__ float bf16r(float f) {       // fp32 -> bf16 -> fp32, round to nearest even
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xFFFF0000u);
}
__device__ __forceinline__ float bf2f(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }

__device__ __forceinline__ void build_luts(float4 *lut, float *fp8s, const float *fp8) {
    const float pa[8] = {0.f, .5f, 1.f, 0.f, 2.f, 0.f, 4.f, 0.f};
    const float pb[8] = {0.f, 0.f, 0.f, 1.f, 0.f, 2.f, 0.f, 4.f};
    for (int v = threadIdx.x; v < 256; v += blockDim.x) {
        const int lo = v & 15, hi = v >> 4;
        const float sl = (lo & 8) ? -1.f : 1.f, sh = (hi & 8) ? -1.f : 1.f;
        lut[v] = make_float4(sl * pa[lo & 7], sl * pb[lo & 7], sh * pa[hi & 7], sh * pb[hi & 7]);
        fp8s[v] = fp8[v];
    }
}

// one 16-weight block against 16 floats
__device__ __forceinline__ float block_dot(uint64_t c, float s, const float *xp, const float4 *lut) {
    float A = 0.f, B = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const float4 m = lut[(c >> (8 * j)) & 255u];
        const float x0 = xp[2 * j], x1 = xp[2 * j + 1];
        A += m.x * x0 + m.z * x1;
        B += m.y * x0 + m.w * x1;
    }
    return bf16r(s) * A + bf16r(1.5f * s) * B;
}

// ---- stage 1: act[p, i] for the rows i in [blockIdx.x * rp1, +rp1) of pair p = blockIdx.y; 32 lanes per row ----
__global__ void moe_stage1(Layer L, Call C) {
    extern __shared__ __align__(16) unsigned char smem[];
    float4 *lut = (float4 *)smem;
    float *fp8s = (float *)(smem + 256 * 16);
    float *xs = fp8s + 256;
    const int p = blockIdx.y, t = p / L.K;
    const int e = (int)C.idx[p];
    const int64_t sl = C.slot ? C.slot[p] : e;
    build_luts(lut, fp8s, L.fp8);
    const uint16_t *x = C.x + (int64_t)t * L.H;
    for (int j = threadIdx.x; j < L.H; j += blockDim.x) xs[j] = bf2f(x[j]);
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int nblk = L.H >> 4, hb = L.H >> 1;
    const uint8_t *base = L.blob + sl * L.stride;
    const uint8_t *codes = base + L.off[0], *scales = base + L.off[1];
    const float *s2 = L.gu_s2 + (int64_t)e * 2 * L.I;
    const int i_end = min(L.I, (int)(blockIdx.x + 1) * C.rp1);
    for (int i = blockIdx.x * C.rp1 + warp; i < i_end; i += nw) {
        float d[2];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r = i + h * L.I;
            const uint64_t *cr = (const uint64_t *)(codes + (int64_t)r * hb);
            const uint8_t *sr = scales + (int64_t)r * nblk;
            const float rs2 = s2[r];
            float acc = 0.f;
            for (int b = lane; b < nblk; b += 32)
                acc += block_dot(cr[b], fp8s[sr[b]] * rs2, xs + 16 * b, lut);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            d[h] = bf16r(acc);
        }
        if (lane == 0) {
            const float g = d[0];
            const float sg = bf16r(g / (1.f + expf(-g)));
            C.act[(int64_t)p * L.I + i] = bf16r(sg * d[1]);
        }
    }
}

// ---- stage 2: out[t, h] for the rows h in [blockIdx.x * rp2, +rp2) of token t = blockIdx.y; 8 lanes per row ----
__global__ void moe_stage2(Layer L, Call C) {
    extern __shared__ __align__(16) unsigned char smem[];
    float4 *lut = (float4 *)smem;
    float *fp8s = (float *)(smem + 256 * 16);
    int *ord = (int *)(fp8s + 256);          // 16 ints
    float *as = fp8s + 256 + 16;             // (K, I)
    const int t = blockIdx.y, K = L.K;
    build_luts(lut, fp8s, L.fp8);
    const float *act = C.act + (int64_t)t * K * L.I;
    for (int j = threadIdx.x; j < K * L.I; j += blockDim.x) as[j] = act[j];
    const int64_t *idx = C.idx + (int64_t)t * K;
    if (threadIdx.x < K) {                    // rank of every expert: its place in ascending id (mode 1) or k (mode 0)
        int r = threadIdx.x;
        if (C.mode) {
            r = 0;
            const int64_t me = idx[threadIdx.x];
            for (int k = 0; k < K; k++) r += (idx[k] < me) || (idx[k] == me && k < (int)threadIdx.x);
        }
        ord[r] = threadIdx.x;
    }
    __syncthreads();
    const int l8 = threadIdx.x & 7, grp = threadIdx.x >> 3, ng = blockDim.x >> 3;
    const int nblk = L.I >> 4, hb = L.I >> 1;
    const int h_end = min(L.H, (int)(blockIdx.x + 1) * C.rp2);
    for (int h = blockIdx.x * C.rp2 + grp; h < h_end; h += ng) {
        float sum = 0.f;
        for (int kk = 0; kk < K; kk++) {
            const int k = ord[kk];
            const int e = (int)idx[k];
            const int64_t sl = C.slot ? C.slot[t * K + k] : e;
            const uint8_t *base = L.blob + sl * L.stride;
            const uint64_t *cr = (const uint64_t *)(base + L.off[2] + (int64_t)h * hb);
            const uint8_t *sr = base + L.off[3] + (int64_t)h * nblk;
            const float s2 = L.dn_s2[e];
            const float *ak = as + k * L.I;
            float acc = 0.f;
            for (int b = l8; b < nblk; b += 8)
                acc += block_dot(cr[b], fp8s[sr[b]] * s2, ak + 16 * b, lut);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            const float y = bf16r(bf16r(acc) * bf2f(C.wt[t * K + k]));
            sum = (C.mode && kk) ? bf16r(sum + y) : (C.mode ? y : sum + y);
        }
        if (l8 == 0) C.out[(int64_t)t * L.H + h] = (uint16_t)(__float_as_uint(C.mode ? sum : bf16r(sum)) >> 16);
    }
}

static int g_nt1 = 256, g_nt2 = 256;   // threads per CTA (B200 sweep: 256 / 256 with rp1 16, rp2 32 is best; 5090 flat)
extern "C" void moe_fp4_set_threads(int nt1, int nt2) { g_nt1 = nt1; g_nt2 = nt2; }

// Returns 0, a negative argument error or a CUDA error.  Asynchronous on the default stream of `device`.
extern "C" int moe_fp4_fwd(int device, const Layer *L, const Call *C) {
    if (L->H % 16 || L->I % 16 || L->K < 1 || L->K > 16 || C->T < 1 || C->rp1 < 1 || C->rp2 < 1) return -1;
    if (((uintptr_t)L->blob | (uint64_t)L->stride | (uint64_t)L->off[0] | (uint64_t)L->off[2]) & 7) return -2;
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess) return -3;
    if (cur != device && cudaSetDevice(device) != cudaSuccess) return -3;
    const size_t tab = 256 * 16 + 256 * 4;
    const size_t sm1 = tab + (size_t)L->H * 4, sm2 = tab + 64 + (size_t)L->K * L->I * 4;
    static bool attr[64] = {false};
    if (device < 64 && !attr[device]) {
        cudaFuncSetAttribute(moe_stage1, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        cudaFuncSetAttribute(moe_stage2, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr[device] = true;
    }
    int rc = -4;
    if (sm1 <= 96 * 1024 && sm2 <= 96 * 1024) {
        moe_stage1<<<dim3((L->I + C->rp1 - 1) / C->rp1, C->T * L->K), g_nt1, sm1>>>(*L, *C);
        moe_stage2<<<dim3((L->H + C->rp2 - 1) / C->rp2, C->T), g_nt2, sm2>>>(*L, *C);
        rc = (int)cudaGetLastError();
    }
    if (cur != device) cudaSetDevice(cur);
    return rc;
}
