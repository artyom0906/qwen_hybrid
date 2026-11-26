#!/bin/bash
#SBATCH -p gpu --gres=gpu:b200-180g:1 -c 16 --mem=200G -t 01:00:00 -J xcache
#SBATCH -o hybrid_fa/vllm_native/runs/%j.out
# Expert cache (hfa_native/expert_cache.py) on one B200 with the experts offloaded to host memory.  Submit from $HOME:
#   sbatch hybrid_fa/vllm_native/job_expert_cache.sh "test" "xc_off|0|" "xc_128|128|--ref runs/xc_off.json"
# spec "test": tests/expert_cache_gpu.py (no model);  otherwise "NAME|slots|extra args of bench/expert_cache_bench.py"
cd $HOME/hybrid_fa/vllm_native
PY=$HOME/hybrid_fa/vllm_plugin/.venv_vllm/bin/python
export HF_HUB_OFFLINE=1 HFA_ROOT=$HOME/hybrid_fa
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
for spec in "$@"; do
  if [ "$spec" = "test" ]; then
    $PY -u tests/expert_cache_gpu.py 2>&1 | grep -v -E "Warning|warn|^W1" > runs/xc_test.log
    grep -E "^sources|^book|^graph|^moe|^time|^ALL|^SOME|Error" runs/xc_test.log | cut -c1-600
    grep -B2 -A14 -m1 "Traceback" runs/xc_test.log | cut -c1-300
    continue
  fi
  IFS='|' read -r NAME SLOTS ARGS <<< "$spec"
  echo "=== $NAME  slots=$SLOTS  $ARGS"
  $PY -u bench/expert_cache_bench.py --slots $SLOTS --out runs/$NAME.json $ARGS > runs/$NAME.log 2>&1
  echo "exit $?"
  grep -E "^engine up|^chat|^long|^code|^prefill|^verify|^vs_ref|^gpu GiB|^PHASE|NvFp4 MoE backend|offloaded parameters|expert cache|Error|^done" runs/$NAME.log | cut -c1-1500 | tail -40
  grep -B2 -A14 -m1 "Traceback" runs/$NAME.log | cut -c1-300 | tail -30
done
