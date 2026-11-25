// kernels/kernel_v2.cu (CUDA + inline-PTX hybrid forward, sm_100a) built for the tensor layout of hfa_native's cache:
// q / out [T, heads, D], K / V [rows, kv heads, D], compressed tables [blocks, kv heads, D] (LAYOUT_THD, the
// kernel's own compile switch), from the copy with list row strides (ptx/kernel_v2_stride.cu, see
// ptx/make_stride_copy.py for the five edits).  Build: ptx/build.sh -> build/hfa_ptx_thd_sm_100a.so
#define LAYOUT_THD
#include "kernel_v2_stride.cu"
