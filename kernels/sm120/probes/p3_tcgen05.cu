#include "probe_common.h"
__global__ void kern(uint32_t *dst) {
    __shared__ uint32_t slot;
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(&slot)), "r"(32) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    dst[threadIdx.x] = slot;
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(slot), "r"(32) : "memory");
}
int main() { uint32_t *d; CK(cudaMalloc(&d, 256)); kern<<<1, 32>>>(d); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); printf("tcgen05 ran\n"); return 0; }
