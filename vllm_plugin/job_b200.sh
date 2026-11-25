#!/bin/bash
#SBATCH -p gpu --gres=gpu:b200-180g:1 -c 16 --mem=200G -t 03:00:00 -J hfa_plugin
#SBATCH -o hybrid_fa/vllm_plugin/runs/%j.out
# The plugin's session path on the B200 kernels against the torch path (tests/b200_check.py).  Submit from $HOME:
#   sbatch hybrid_fa/vllm_plugin/job_b200.sh NAME [args of b200_check.py]
# Uses the project venv as it is (no vLLM there; the script does not need it).
NAME=$1; shift
cd $HOME/hybrid_fa
export FLASHNEXT_DIR=$HOME/hfa_ref HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDNN_FRONTEND_COMPILED_CACHE=$HOME/hybrid_fa/kernels/nv/build/cache
mkdir -p vllm_plugin/runs/ctx
$HOME/hfa_ref/venv/bin/python -u vllm_plugin/tests/b200_check.py --kernel nv --out vllm_plugin/runs/$NAME.json \
    --disk-dir vllm_plugin/runs/ctx "$@" > vllm_plugin/runs/$NAME.log 2>&1
grep -E "^(ROW|disk|shadow|torch|second_turn|done)|Error|Traceback" vllm_plugin/runs/$NAME.log | cut -c1-1500
