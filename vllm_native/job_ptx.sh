#!/bin/bash
#SBATCH -p gpu --gres=gpu:b200-180g:1 -c 16 --mem=200G -t 01:10:00 -J hfan
#SBATCH -o hybrid_fa/vllm_native/runs/%j.out
# Build the PTX forward kernel (kernels/kernel_v2.cu, LAYOUT_THD) into vllm_native/build, then the runs of
# job_multi.sh.  From $HOME: sbatch hybrid_fa/vllm_native/job_ptx.sh "NAME|ENV|impl|args" ...
cd $HOME/hybrid_fa/vllm_native
NVCC=${NVCC:-/usr/local/cuda-13.3/bin/nvcc} ./ptx/build.sh || exit 2
exec bash $HOME/hybrid_fa/vllm_native/job_multi.sh "$@"
