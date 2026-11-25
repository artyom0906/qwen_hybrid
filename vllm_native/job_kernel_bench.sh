#!/bin/bash
#SBATCH -p gpu --gres=gpu:b200-180g:1 -c 8 --mem=48G -t 00:08:00 -J hfan
#SBATCH -o hybrid_fa/vllm_native/runs/%j.out
# tests/kernel_bench.py on one B200 (no model, about a minute).  From $HOME: sbatch hybrid_fa/vllm_native/job_kernel_bench.sh
cd $HOME/hybrid_fa/vllm_native
export HFA_ROOT=$HOME/hybrid_fa CUDNN_FRONTEND_COMPILED_CACHE=$HOME/hybrid_fa/vllm_native/runs/kcache
$HOME/hybrid_fa/vllm_plugin/.venv_vllm/bin/python -u tests/kernel_bench.py "$@" 2>&1 | grep -v -E "Warning|warn" | cut -c1-1500
