// Random-row gather rate on sm_120: R rows of 512 B out of a table of N rows, every row read once (a random
// permutation, or the identity = sequential), three mechanisms.  Checksum = xor of all words, compared with the host.
//   ld      ld.global.v4.u32 straight into registers (what hybrid_sm120.cu does): 32 lanes x 16 B = one row per instruction
//   bulk    cp.async.bulk.shared::cta.global (one 512 B copy per row into smem, 16 rows in flight per warp), then smem loads
//   gather4 cp.async.bulk.tensor.2d tile::gather4 (TMA, 4 rows x 128 B per op), 16 rows in flight per warp, then smem loads
#include "probe_common.h"
#include <chrono>
#include <vector>
#include <random>
#include <algorithm>
#define ROWB 512
template <int MODE>
__global__ void kern(const char *tab, const __grid_constant__ CUtensorMap map, const int *idx, uint32_t *res, int rows_per_warp) {
    extern __shared__ __align__(1024) unsigned char smem[];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, W = blockDim.x >> 5;
    const int *my = idx + ((size_t)blockIdx.x * W + w) * rows_per_warp;
    uint32_t acc = 0;
    if (MODE == 0) {
        for (int r = 0; r < rows_per_warp; r += 8) {
            uint4 x[8];
            for (int u = 0; u < 8; ++u) {
                const char *p = tab + (size_t)my[r + u] * ROWB + lane * 16;
                asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x[u].x), "=r"(x[u].y), "=r"(x[u].z), "=r"(x[u].w) : "l"(p) : "memory");
            }
            for (int u = 0; u < 8; ++u) acc ^= x[u].x ^ x[u].y ^ x[u].z ^ x[u].w;
        }
    } else {
        unsigned char *buf = smem + w * (16 * ROWB + 128);
        uint64_t *bar = (uint64_t *)(buf + 16 * ROWB);
        const uint32_t b = smem_u32(bar), d = smem_u32(buf);
        if (lane == 0) { mbar_init(b, 1); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
        __syncwarp();
        int par = 0;
        for (int r = 0; r < rows_per_warp; r += 16) {
            int row = my[r + (lane & 15)];
            if (lane == 0) mbar_expect_tx(b, 16 * ROWB);
            __syncwarp();
            if (MODE == 1) {
                if (lane < 16)
                    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(d + lane * ROWB), "l"(tab + (size_t)row * ROWB), "r"(ROWB), "r"(b) : "memory");
            } else {
                int r1 = __shfl_down_sync(0xffffffffu, row, 1), r2 = __shfl_down_sync(0xffffffffu, row, 2), r3 = __shfl_down_sync(0xffffffffu, row, 3);
                if (lane < 16 && (lane & 3) == 0)     // lanes 0, 4, 8, 12: 4 rows each, 4 boxes of 64 bf16
                    for (int box = 0; box < 4; ++box)
                        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                                     ::"r"(d + (lane >> 2) * 2048 + box * 512), "l"((const void *)&map), "r"(box * 64), "r"(row), "r"(r1), "r"(r2), "r"(r3), "r"(b) : "memory");
            }
            mbar_wait(b, par);
            par ^= 1;
            for (int c = lane; c < 16 * ROWB / 16; c += 32) { const uint4 x = *(const uint4 *)(buf + c * 16); acc ^= x.x ^ x.y ^ x.z ^ x.w; }
            __syncwarp();
        }
    }
    for (int o = 16; o; o >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) res[blockIdx.x * W + w] = acc;
}
int main(int argc, char **argv) {
    CK(cudaSetDevice(argc > 1 ? atoi(argv[1]) : 0));
    const size_t N = (size_t)(argc > 2 ? atol(argv[2]) : 4 << 20);      // rows in the table (4M x 512 B = 2 GiB)
    const int W = 4, RPW = 64;
    const size_t R = (N / (W * RPW)) * (W * RPW), nwarps = R / RPW;
    char *tab; int *idx; uint32_t *res;
    CK(cudaMalloc(&tab, N * ROWB)); CK(cudaMalloc(&idx, R * 4)); CK(cudaMalloc(&res, nwarps * 4));
    std::vector<uint32_t> h(N * ROWB / 4); std::mt19937 g(1); uint32_t x = 12345, sum = 0;
    for (auto &e : h) { x = x * 1664525u + 1013904223u; e = x; }
    CK(cudaMemcpy(tab, h.data(), N * ROWB, cudaMemcpyHostToDevice));
    std::vector<int> perm(N); for (size_t i = 0; i < N; ++i) perm[i] = (int)i;
    for (size_t i = 0; i < R; ++i) for (int c = 0; c < ROWB / 4; ++c) sum ^= h[(size_t)i * (ROWB / 4) + c];
    void *fn = nullptr; cudaDriverEntryPointQueryResult qr;
    CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &qr));
    CUtensorMap map; const cuuint64_t gdim[2] = {256, N}, gstride[1] = {ROWB}; const cuuint32_t box[2] = {64, 1}, estr[2] = {1, 1};
    if (((PFN_cuTensorMapEncodeTiled_v12000)fn)(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, tab, gdim, gstride, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) { printf("encode failed\n"); return 1; }
    char *junk; CK(cudaMalloc(&junk, 256 << 20));
    const size_t sm = W * (16 * ROWB + 128);
    printf("table %zu rows x 512 B = %.2f GB, every row read once, %d warps/CTA, %d rows/warp\n", N, N * 512.0 / 1e9, W, RPW);
    for (int order = 0; order < 2; ++order) {
        if (order == 1) std::shuffle(perm.begin(), perm.end(), g);
        CK(cudaMemcpy(idx, perm.data(), R * 4, cudaMemcpyHostToDevice));
        if (order == 1) { sum = 0; }
        for (int mode = 0; mode < 3; ++mode) {
            double best = 1e9; bool ok = true;
            for (int rep = 0; rep < 4; ++rep) {
                CK(cudaMemset(junk, rep, 256 << 20)); CK(cudaDeviceSynchronize());
                auto t0 = std::chrono::high_resolution_clock::now();
                if (mode == 0) kern<0><<<nwarps / W, W * 32, 0>>>(tab, map, idx, res, RPW);
                if (mode == 1) kern<1><<<nwarps / W, W * 32, sm>>>(tab, map, idx, res, RPW);
                if (mode == 2) kern<2><<<nwarps / W, W * 32, sm>>>(tab, map, idx, res, RPW);
                CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
                best = std::min(best, std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count());
            }
            std::vector<uint32_t> hr(nwarps); CK(cudaMemcpy(hr.data(), res, nwarps * 4, cudaMemcpyDeviceToHost));
            uint32_t s = 0; for (auto e : hr) s ^= e;
            uint32_t want = 0;
            if (R == N) { static uint32_t all = 0; static bool have = false; if (!have) { for (auto e : h) all ^= e; have = true; } want = all; } else { for (size_t i = 0; i < R; ++i) for (int c = 0; c < ROWB / 4; ++c) want ^= h[(size_t)perm[i] * (ROWB / 4) + c]; }
            ok = s == want;
            printf("  %-10s %-8s %7.3f ms  %6.0f GB/s  checksum %s\n", order ? "random" : "sequential", mode == 0 ? "ld" : mode == 1 ? "bulk" : "gather4", best * 1e3, R * 512.0 / best / 1e9, ok ? "ok" : "WRONG");
        }
    }
    return 0;
}
