#include "probe_common.h"
__global__ void kern(const uint32_t *src, uint32_t *dst, int n) {
    __shared__ __align__(128) uint32_t buf[1024];
    __shared__ uint64_t bar;
    if (threadIdx.x == 0) { mbar_init(smem_u32(&bar), 1); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
    __syncthreads();
    if (threadIdx.x == 0) {
        mbar_expect_tx(smem_u32(&bar), n * 4);
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(buf)), "l"(src), "r"(n * 4), "r"(smem_u32(&bar)) : "memory");
    }
    mbar_wait(smem_u32(&bar), 0);
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = buf[i] + 1;
}
int main(int argc, char **argv) {
    CK(cudaSetDevice(argc > 1 ? atoi(argv[1]) : 0));
    cudaDeviceProp p; int dev; CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&p, dev));
    printf("device %s sm_%d%d SMs %d smem/block %zu optin %zu smem/SM %zu regs/SM %d regs/block %d L2 %d MB warp %d maxthr/SM %d\n", p.name, p.major, p.minor,
           p.multiProcessorCount, p.sharedMemPerBlock, p.sharedMemPerBlockOptin, p.sharedMemPerMultiprocessor, p.regsPerMultiprocessor, p.regsPerBlock, p.l2CacheSize >> 20, p.warpSize, p.maxThreadsPerMultiProcessor);
    const int n = 1024; uint32_t *s, *d; CK(cudaMalloc(&s, n * 4)); CK(cudaMalloc(&d, n * 4));
    uint32_t h[1024]; for (int i = 0; i < n; ++i) h[i] = i * 7u;
    CK(cudaMemcpy(s, h, n * 4, cudaMemcpyHostToDevice));
    kern<<<1, 128>>>(s, d, n); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    uint32_t o[1024]; CK(cudaMemcpy(o, d, n * 4, cudaMemcpyDeviceToHost));
    int bad = 0; for (int i = 0; i < n; ++i) bad += o[i] != i * 7u + 1;
    printf("mbarrier + cp.async.bulk (1D shared<-global): %s (%d bad)\n", bad ? "WRONG" : "OK", bad);
    return 0;
}
