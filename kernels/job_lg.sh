#!/bin/bash
#SBATCH -p gpu --gres=gpu:b200-180g:1 -c 8 --mem=160G -t 00:40:00 -J hfa_lg
#SBATCH -o hybrid_fa/kernels/results/lg_%j.out
cd $HOME/hybrid_fa/kernels
for n in kernel_v2 kernel_lg_pf1 kernel_lg_pf2 kernel_lg_pfk; do
  NVCC=/usr/local/cuda-13.3/bin/nvcc ./build.sh $n.cu sm_100a > build/$n.log 2>&1 || { cat build/$n.log; exit 2; }
done
export CUDNN_FRONTEND_COMPILED_CACHE=$HOME/hybrid_fa/kernels/nv/build/cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/hfa_ref/venv/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
F='^(T |check|time|kvmod|bw)|rror|Killed'
for T in 32768 131072 262144 524288; do
  echo "== T $T"
  timeout 500 $PY bench_lg.py --T $T --k-raw 64 --rounds 2 --reps 5 build/kernel_v2_sm_100a.so build/kernel_lg_pf1_sm_100a.so build/kernel_lg_pf2_sm_100a.so build/kernel_lg_pfk_sm_100a.so 2>&1 | grep -E "$F" | cut -c1-200
done
echo DONE
