// common_sm100.cuh
// Helpers for sm_100a (B200/GB200) kernels: TMA, mbarrier, tcgen05, and
// cluster-ring (DSMEM) primitives. Torch-free so the kernel TU can be
// compiled standalone; the torch binding lives in qfa_torch.cpp.
//
// Most wrappers are lifted verbatim from old/common.h (matmul_v7 project);
// new additions for the K-ring exchange are at the bottom:
//   cluster_ctarank, mapa_shared_u32, bulk_copy_s2s,
//   bulk_commit_group, bulk_wait_group_read.
#pragma once

#include <cuda_bf16.h>

#if defined(__CUDACC_RTC__)
// NVRTC: no host headers / driver API. Only the kernel needs CUtensorMap's
// size + alignment (it is passed by value via __grid_constant__).
using uint16_t = unsigned short;
using uint32_t = unsigned int;
using uint64_t = unsigned long long;
typedef struct alignas(64) CUtensorMap_st { uint64_t opaque[16]; } CUtensorMap;
#else
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <cudaTypedefs.h>   // CUtensorMap, cuTensorMapEncodeTiled
#endif

constexpr int WARP_SIZE = 32;

__host__ __device__ inline
constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }

template <typename T>
__device__ inline
T warp_uniform(T x) { return __shfl_sync(0xFFFF'FFFF, x, 0); }

// https://github.com/NVIDIA/cutlass/blob/v4.2.1/include/cute/arch/cluster_sm90.hpp#L180
__device__ inline
uint32_t elect_sync() {
  uint32_t pred = 0;
  asm volatile(
    "{\n\t"
    ".reg .pred %%px;\n\t"
    "elect.sync _|%%px, %1;\n\t"
    "@%%px mov.s32 %0, 1;\n\t"
    "}"
    : "+r"(pred)
    : "r"(0xFFFFFFFF)
  );
  return pred;
}

__device__ inline
void mbarrier_init(int mbar_addr, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mbar_addr), "r"(count));
}

// NOTE: try_wait only works on mbarriers in the *local* CTA's smem.
__device__ inline
void mbarrier_wait(int mbar_addr, int phase) {
  uint32_t ticks = 0x989680;
  asm volatile(
    "{\n\t"
    ".reg .pred P1;\n\t"
    "LAB_WAIT:\n\t"
    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, %2;\n\t"
    "@P1 bra.uni DONE;\n\t"
    "bra.uni LAB_WAIT;\n\t"
    "DONE:\n\t"
    "}"
    :: "r"(mbar_addr), "r"(phase), "r"(ticks)
  );
}

// works on local *and* remote (cluster) mbarriers (32-bit shared::cluster address)
__device__ inline
void mbarrier_arrive_expect_tx(int mbar_addr, int size) {
  asm volatile("mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [%0], %1;"
              :: "r"(mbar_addr), "r"(size) : "memory");
}

__device__ inline
void mbarrier_arrive(int mbar_addr) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(mbar_addr) : "memory");
}

__device__ inline
void tma_2d_g2s(int dst, const void *tmap_ptr, int x, int y, int mbar_addr) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
              :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(mbar_addr) : "memory");
}

template <int CTA_GROUP = 1>
__device__ inline
void tma_3d_g2s(int dst, const void *tmap_ptr, int x, int y, int z, int mbar_addr) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::%6 "
              "[%0], [%1, {%2, %3, %4}], [%5];"
              :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z), "r"(mbar_addr), "n"(CTA_GROUP)
              : "memory");
}

template <int CTA_GROUP = 1>
__device__ inline
void tcgen05_alloc(int smem_addr, int size) {
  asm volatile("tcgen05.alloc.cta_group::%2.sync.aligned.shared::cta.b32 [%0], %1;"
              :: "r"(smem_addr), "r"(size), "n"(CTA_GROUP));
}

template <int CTA_GROUP = 1>
__device__ inline
void tcgen05_dealloc(int taddr, int size) {
  asm volatile("tcgen05.dealloc.cta_group::%2.sync.aligned.b32 %0, %1;"
              :: "r"(taddr), "r"(size), "n"(CTA_GROUP));
}

// D (tmem) += A (tmem) x B (smem)^T, BF16 inputs, FP32 accumulate
template <int CTA_GROUP = 1>
__device__ inline
void tcgen05_mma_f16_tmem(int taddr, int a_tmem, uint64_t b_desc, uint32_t i_desc, int enable_input_d) {
  asm volatile(
    "{\n\t"
    ".reg .pred p;\n\t"
    "setp.ne.b32 p, %4, 0;\n\t"
    "tcgen05.mma.cta_group::%5.kind::f16 [%0], [%1], %2, %3, p;\n\t"
    "}"
    :: "r"(taddr), "r"(a_tmem), "l"(b_desc), "r"(i_desc), "r"(enable_input_d), "n"(CTA_GROUP)
  );
}

// tcgen05.commit can target a *remote* CTA's mbarrier (shared::cluster address),
// which we use to free K ring buffers directly into the upstream neighbour.
template <int CTA_GROUP = 1>
__device__ inline
void tcgen05_commit(int mbar_addr) {
  asm volatile("tcgen05.commit.cta_group::%1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
              :: "r"(mbar_addr), "n"(CTA_GROUP) : "memory");
}

// multicast commit: signals the mbarrier at the same smem offset in every CTA
// of the cluster selected by cta_mask (bit i = cluster rank i).
template <int CTA_GROUP = 1>
__device__ inline
void tcgen05_commit_mcast(int mbar_addr, uint16_t cta_mask) {
  asm volatile("tcgen05.commit.cta_group::%2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
              :: "r"(mbar_addr), "h"(cta_mask), "n"(CTA_GROUP) : "memory");
}

// cluster-scope acquire wait: required when the data ordered by this barrier
// was produced by another CTA (remote arrive / remote commit / DSMEM write)
// and will be consumed through the cluster fabric.
__device__ inline
void mbarrier_wait_cluster(int mbar_addr, int phase) {
  uint32_t ticks = 0x989680;
  asm volatile(
    "{\n\t"
    ".reg .pred P1;\n\t"
    "LAB_WAIT_CL:\n\t"
    "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1, %2;\n\t"
    "@P1 bra.uni DONE_CL;\n\t"
    "bra.uni LAB_WAIT_CL;\n\t"
    "DONE_CL:\n\t"
    "}"
    :: "r"(mbar_addr), "r"(phase), "r"(ticks)
  );
}

__device__ inline
constexpr uint64_t desc_encode(uint64_t x) { return (x & 0x3'FFFFULL) >> 4ULL; };

// ---------------------------------------------------------------------------
// New: cluster ring primitives
// ---------------------------------------------------------------------------

__device__ inline
int cluster_ctarank() {
  int r;
  asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

// translate a local shared::cta address into a shared::cluster address of
// the CTA with the given rank in the cluster
__device__ inline
uint32_t mapa_shared_u32(uint32_t local_addr, uint32_t target_rank) {
  uint32_t remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
              : "=r"(remote) : "r"(local_addr), "r"(target_rank));
  return remote;
}

// push `bytes` from local smem to a (possibly remote) cluster smem buffer.
// completion (complete_tx) is signalled on the destination CTA's mbarrier,
// whose shared::cluster address is passed in dst_mbar.
__device__ inline
void bulk_copy_s2s(uint32_t dst_cluster_addr, uint32_t src_local_addr, uint32_t bytes, uint32_t dst_mbar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
              :: "r"(dst_cluster_addr), "r"(src_local_addr), "r"(bytes), "r"(dst_mbar)
              : "memory");
}

__device__ inline
void bulk_commit_group() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

// wait until the *source reads* of all but N pending bulk-async groups have
// completed; this is what lets the sender know its smem buffer can be reused.
template <int N = 0>
__device__ inline
void bulk_wait_group_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(N) : "memory");
}

// ---------------------------------------------------------------------------
// host-side helpers (torch-free)
// ---------------------------------------------------------------------------
#if !defined(__CUDACC_RTC__)

inline
void check_cu(CUresult err) {
  if (err == CUDA_SUCCESS) return;
  fprintf(stderr, "CU driver error %d\n", (int)err);
  abort();
}

inline
void check_cuda(cudaError_t err) {
  if (err == cudaSuccess) return;
  fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
  abort();
}

inline
void init_tmap_2d_simple(
  CUtensorMap *tmap,
  const nv_bfloat16 *ptr,
  uint64_t global_height, uint64_t global_width,
  uint32_t shared_height, uint32_t shared_width,
  CUtensorMapSwizzle swizzle
) {
  constexpr uint32_t rank = 2;
  uint64_t globalDim[rank]       = {global_width, global_height};
  uint64_t globalStrides[rank-1] = {global_width * sizeof(nv_bfloat16)};
  uint32_t boxDim[rank]          = {shared_width, shared_height};
  uint32_t elementStrides[rank]  = {1, 1};

  auto err = cuTensorMapEncodeTiled(
    tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, (void *)ptr,
    globalDim, globalStrides, boxDim, elementStrides,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    swizzle,
    CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
  );
  check_cu(err);
}

// input layout for tcgen05 B operand: contiguous blocks of (rows, 64),
// 128-byte swizzled within the block (see old/common.h for derivation)
inline
void init_tmap_3d_128B(
  CUtensorMap *tmap,
  const nv_bfloat16 *ptr,
  uint64_t global_height, uint64_t global_width,
  uint32_t shared_height, uint32_t shared_width
) {
  constexpr uint32_t rank = 3;
  uint64_t globalDim[rank]         = {64, global_height, global_width / 64};
  uint64_t globalStrides[rank - 1] = {global_width * sizeof(nv_bfloat16), 128};
  uint32_t boxDim[rank]            = {64, shared_height, shared_width / 64};
  uint32_t elementStrides[rank]    = {1, 1, 1};

  auto err = cuTensorMapEncodeTiled(
    tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, (void *)ptr,
    globalDim, globalStrides, boxDim, elementStrides,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
  );
  check_cu(err);
}

#endif  // !__CUDACC_RTC__
