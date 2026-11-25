#!/bin/bash
#SBATCH -p gpu --gres=gpu:b200-180g:1 -c 8 --mem=64G -t 00:30:00 -J hfa_c2
#SBATCH -o hybrid_fa/kernels/results/c2_%j.out
cd $HOME/hybrid_fa/kernels
for v in $VARIANTS; do
  NVCC=/usr/local/cuda-13.3/bin/nvcc ./build.sh $v.cu sm_100a > build/$v.log 2>&1 || { cat build/$v.log; continue; }
done
for cfg in $CFGS; do
  cfg=${cfg//_/ }
  for v in $VARIANTS; do
    echo "== $v $cfg"
    $HOME/kd/venv/bin/python bench.py build/${v}_sm_100a.so --no-ref-timing $cfg 2>&1 | grep -E "^(rel_rms|mean_dev|ms_p50|gate|.*rror)" | tr '\n' ' '; echo
  done
done
if [ -n "$NVBENCH" ]; then
  export CUDNN_FRONTEND_COMPILED_CACHE=$HOME/hybrid_fa/kernels/nv/build/cache
  cd nv; for kr in ${NVKR:-64 0}; do $HOME/hfa_ref/venv/bin/python bench.py --T 32768 --k-raw $kr 2>&1 | grep -E "ms_fwd" ; done
fi
