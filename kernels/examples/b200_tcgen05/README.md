# Working B200 tcgen05 code (copied from qfa/qfa_b200, read-only reference)

- `matmul_v7.cu` + `common.h` (+ `profiler.h`): a complete bf16 GEMM on sm_100a. TMA -> smem -> `tcgen05.mma`
  with the accumulator in tensor memory, drained by 4 epilogue warps with `tcgen05.ld`. Template parameter
  `CTA_GROUP` = 1 or 2: with 2 the kernel is a **CTA pair** (`__cluster_dims__(2,1,1)`, `tcgen05.mma.cta_group::2`,
  M = 256 split over the two CTAs' tmem, the B operand split along N over the two CTAs' smem, cluster barriers,
  multicast). This is the pattern to port. It includes torch headers for its wrapper: take the kernel body and the
  helpers of `common.h`, not the binding.
- `_matmul_tmem.cu`: the minimal tmem alloc / st / mma / ld round trip.
- `qfa_fwd_sm100.cu` + `common_sm100.cuh`: a full attention forward built on CTA pairs (score GEMM, softmax, P@V).
- `QFA_B200_README.md`: the design notes and the pitfalls that cost days (pair ordering "bid must run along M
  first", the 3-buffer exchange, mbarrier phases, what deadlocks). `QFA_B200_RESULTS.md`: measured numbers on this
  very node type (cuBLAS bf16 peak 1518 TFLOPS, single-CTA mma saturates near 280 TFLOPS, FA causal 1045 TFLOPS).

None of this runs on the workstation; it must compile there (`-gencode=arch=compute_100a,code=sm_100a`).
