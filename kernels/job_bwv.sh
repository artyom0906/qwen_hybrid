#!/bin/bash
#SBATCH -p gpu --gres=gpu:b200-180g:1 -c 8 --mem=128G -t 00:30:00 -J hfa_bwv
#SBATCH -o hybrid_fa/kernels/results/bwv_%j.out
cd $HOME/hybrid_fa/kernels
PY=$HOME/hfa_ref/venv/bin/python
for impl in nv nv_bw; do
  export CUDNN_FRONTEND_COMPILED_CACHE=$HOME/hybrid_fa/kernels/$impl/build/cache
  for a in "--T 32768 --grad" "--T 131072" "--T 8192 --grad"; do
    echo "== $impl $a"
    $PY nv/bench.py --impl $impl $a 2>&1 | grep -E '"ms_|grad_gate|"gate"|rror' | tr -d '\n' | cut -c1-260; echo
  done
done
