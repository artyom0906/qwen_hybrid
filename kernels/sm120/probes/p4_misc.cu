#include "probe_common.h"
// mma.sync bf16 m16n8k16, cvt.rn.bf16x2.f32, ex2.approx, elect.sync, prefetch.global.L2, ld.global with L2 cache hint? (not probed)
__global__ void kern(const __nv_bfloat16 *A, const __nv_bfloat16 *B, float *C, uint32_t *misc) {
    const int lane = threadIdx.x, g = lane >> 2, j = lane & 3;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(A) : "memory");
    asm volatile("prefetch.global.L1 [%0];" ::"l"(B) : "memory");
    uint32_t a[4], b[2]; float c[4] = {0, 0, 0, 0};
    a[0] = *(const uint32_t *)(A + g * 16 + j * 2); a[1] = *(const uint32_t *)(A + (g + 8) * 16 + j * 2);
    a[2] = *(const uint32_t *)(A + g * 16 + j * 2 + 8); a[3] = *(const uint32_t *)(A + (g + 8) * 16 + j * 2 + 8);
    // B stored as [n][k] (col-major K x N): b0 = k 2j,2j+1 of col g
    b[0] = *(const uint32_t *)(B + g * 16 + j * 2); b[1] = *(const uint32_t *)(B + g * 16 + j * 2 + 8);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    C[g * 8 + j * 2] = c[0]; C[g * 8 + j * 2 + 1] = c[1]; C[(g + 8) * 8 + j * 2] = c[2]; C[(g + 8) * 8 + j * 2 + 1] = c[3];
    uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(2.0f), "f"(1.0f));
    float e; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(3.0f));
    uint32_t p; asm volatile("{\n\t.reg .pred P;\n\telect.sync _|P, 0xffffffff;\n\tselp.u32 %0, 1, 0, P;\n\t}" : "=r"(p));
    if (lane == 0) { misc[0] = r; misc[1] = (uint32_t)e; }
    if (p) misc[2] = lane + 100;
}
int main(int argc, char **argv) {
    CK(cudaSetDevice(argc > 1 ? atoi(argv[1]) : 0));
    __nv_bfloat16 *A, *B; float *C; uint32_t *m; CK(cudaMalloc(&A, 512)); CK(cudaMalloc(&B, 256)); CK(cudaMalloc(&C, 512)); CK(cudaMalloc(&m, 16));
    float ha[256], hb[128]; __nv_bfloat16 xa[256], xb[128];
    for (int i = 0; i < 256; ++i) { ha[i] = (float)((i * 37) % 17 - 8); xa[i] = __float2bfloat16(ha[i]); }
    for (int i = 0; i < 128; ++i) { hb[i] = (float)((i * 13) % 11 - 5); xb[i] = __float2bfloat16(hb[i]); }
    CK(cudaMemcpy(A, xa, 512, cudaMemcpyHostToDevice)); CK(cudaMemcpy(B, xb, 256, cudaMemcpyHostToDevice));
    kern<<<1, 32>>>(A, B, C, m); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    float hc[128]; uint32_t hm[4]; CK(cudaMemcpy(hc, C, 512, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hm, m, 16, cudaMemcpyDeviceToHost));
    int bad = 0; for (int r = 0; r < 16; ++r) for (int n = 0; n < 8; ++n) { float s = 0; for (int k = 0; k < 16; ++k) s += ha[r * 16 + k] * hb[n * 16 + k]; bad += s != hc[r * 8 + n]; }
    printf("mma.sync m16n8k16 bf16: %s (%d bad); cvt.rn.bf16x2.f32(2.0,1.0) = 0x%08x (expect 0x40003f80); ex2.approx(3) = %u; elect.sync lane %u; prefetch.global.L1/L2 assembled and ran\n", bad ? "WRONG" : "OK", bad, hm[0], hm[1], hm[2] - 100);
    return 0;
}
