#include "probe_common.h"
template <int G4>
__global__ void kern(const __grid_constant__ CUtensorMap map, uint16_t *dst, int r0, int r1, int r2, int r3) {
    __shared__ __align__(1024) uint16_t buf[4 * 64];
    __shared__ uint64_t bar;
    if (threadIdx.x == 0) { mbar_init(smem_u32(&bar), 1); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
    __syncthreads();
    if (threadIdx.x == 0) {
        mbar_expect_tx(smem_u32(&bar), 4 * 64 * 2);
        if (G4)
            asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                         ::"r"(smem_u32(buf)), "l"((const void *)&map), "r"(64), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(smem_u32(&bar)) : "memory");
        else
            asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                         ::"r"(smem_u32(buf)), "l"((const void *)&map), "r"(64), "r"(r0), "r"(smem_u32(&bar)) : "memory");
    }
    mbar_wait(smem_u32(&bar), 0);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) dst[i] = buf[i];
}
int main(int argc, char **argv) {
    CK(cudaSetDevice(argc > 1 ? atoi(argv[1]) : 0));
    const int R = 4096, D = 256; uint16_t *s, *d; CK(cudaMalloc(&s, R * D * 2)); CK(cudaMalloc(&d, 512));
    uint16_t *h = (uint16_t *)malloc(R * D * 2); for (int i = 0; i < R * D; ++i) h[i] = (uint16_t)(i * 2654435761u >> 16);
    CK(cudaMemcpy(s, h, R * D * 2, cudaMemcpyHostToDevice));
    void *fn = nullptr; cudaDriverEntryPointQueryResult qr;
    CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &qr));
    auto encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
    const cuuint64_t gdim[2] = {D, R}, gstride[1] = {D * 2}; const cuuint32_t estr[2] = {1, 1};
    for (int g4 = 0; g4 < 2; ++g4) {
        CUtensorMap map; const cuuint32_t box[2] = {64, g4 ? 1u : 4u};
        CUresult r = encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, s, gdim, gstride, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (r != CUDA_SUCCESS) { printf("encode failed %d\n", (int)r); continue; }
        const int rows[4] = {g4 ? 3000 : 100, g4 ? 7 : 101, g4 ? 4095 : 102, g4 ? 1234 : 103};
        memset(h, 0, 512); CK(cudaMemset(d, 0, 512));
        if (g4) kern<1><<<1, 64>>>(map, d, rows[0], rows[1], rows[2], rows[3]); else kern<0><<<1, 64>>>(map, d, rows[0], 0, 0, 0);
        cudaError_t e = cudaGetLastError(); if (e == cudaSuccess) e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("TMA %s: launch/run error: %s\n", g4 ? "gather4" : "tiled 2D", cudaGetErrorString(e)); return 0; }
        uint16_t o[256]; CK(cudaMemcpy(o, d, 512, cudaMemcpyDeviceToHost));
        int bad = 0; for (int r_ = 0; r_ < 4; ++r_) for (int c = 0; c < 64; ++c) bad += o[r_ * 64 + c] != (uint16_t)((uint32_t)(rows[r_] * D + 64 + c) * 2654435761u >> 16);
        printf("TMA tensor map %s (cp.async.bulk.tensor.2d%s): %s (%d bad)\n", g4 ? "gather4" : "tiled", g4 ? ".tile::gather4" : "", bad ? "WRONG" : "OK", bad);
    }
    return 0;
}
