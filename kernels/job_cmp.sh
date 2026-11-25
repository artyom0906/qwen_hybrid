#!/bin/bash
#SBATCH -p gpu --gres=gpu:b200-180g:1 -c 8 --mem=160G -t 01:30:00 -J hfa_cmp
#SBATCH -o hybrid_fa/kernels/results/cmp_%j.out
cd $HOME/hybrid_fa/kernels
NVCC=/usr/local/cuda-13.3/bin/nvcc ./build.sh kernel_v2.cu sm_100a > build/kernel_v2.log 2>&1 || { cat build/kernel_v2.log; exit 2; }
export CUDNN_FRONTEND_COMPILED_CACHE=$HOME/hybrid_fa/kernels/nv/build/cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/hfa_ref/venv/bin/python
for cfg in "32768 0" "32768 16" "32768 64" "32768 128" "32768 256" "32768 512" "8192 64" "131072 0" "131072 64" "131072 256" "131072 512" "262144 64" "524288 64"; do
  set -- $cfg
  echo "== cmp T $1 k_raw $2"
  $PY bench_cmp.py --T $1 --k-raw $2 --rounds 2 --reps 5 build/kernel_v2_sm_100a.so 2>&1 | grep -E "^(T |nv lists|check|time)|rror|Killed" | cut -c1-150
done
for B in 1 2 4 8; do
  echo "== batch B $B (T 32768, Tq 8192, k_raw 64; ours only)"
  $HOME/kd/venv/bin/python bench.py build/kernel_v2_sm_100a.so --no-ref-timing --T 32768 --Tq 8192 --k-raw 64 --B $B 2>&1 | grep -E "^(rel_rms|mean_dev|ms_p50|gate|.*rror)" | tr '\n' ' '; echo
done
echo DONE
