#!/bin/bash
#SBATCH -p gpu --gres=gpu:b200-180g:1 -c 16 --mem=200G -t 00:40:00 -J hfan
#SBATCH -o hybrid_fa/vllm_native/runs/%j.out
# Several engine runs on one B200, one after another.  Submit from $HOME:
#   sbatch hybrid_fa/vllm_native/job_multi.sh "NAME|ENV=1 ENV2=x|stock or hfa|run_engine args" "NAME2|...|...|..."
# (implementation "kbench" / "gpucheck": tests/kernel_bench.py / tests/gpu_check.py with the given args, no model)
cd $HOME/hybrid_fa/vllm_native
PY=$HOME/hybrid_fa/vllm_plugin/.venv_vllm/bin/python
export HF_HUB_OFFLINE=1 HFA_ROOT=$HOME/hybrid_fa
export CUDNN_FRONTEND_COMPILED_CACHE=$HOME/hybrid_fa/vllm_native/runs/kcache
mkdir -p runs/kcache
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
for spec in "$@"; do
  IFS='|' read -r NAME ENVS IMPL ARGS <<< "$spec"
  echo "=== $NAME  [$ENVS]  $IMPL  $ARGS"
  if [ "$IMPL" = "kbench" ] || [ "$IMPL" = "gpucheck" ] || [ "$IMPL" = "uva" ] || [ "$IMPL" = "ts2" ]; then      # no model: a script of tests/
    T=tests/kernel_bench.py; [ "$IMPL" = "gpucheck" ] && T=tests/gpu_check.py; [ "$IMPL" = "uva" ] && T=tests/uva_probe.py
    [ "$IMPL" = "ts2" ] && T=tests/gpu_two_stage.py
    env $ENVS $PY -u $T $ARGS 2>&1 | grep -v -E "Warning|warn|^W1|FlashInfer" > runs/$NAME.log
    grep -E "^[0-9]+ \{|^[0-9]+ [0-9]+ \{|^plain|^hybrid|Error" runs/$NAME.log | cut -c1-1300 | tail -30
    continue
  fi
  env $ENVS $PY -u bench/run_engine.py --impl $IMPL --out runs/$NAME.json $ARGS > runs/$NAME.log 2>&1
  echo "exit $?"
  grep -E "^chat\[|^plp|^gen|^long|^reuse|^self|^dec |^pair |^ts |^   long-phase|^   step detail|^PHASE|break profile|weight substitution|Graph capturing|Error|^done" runs/$NAME.log | cut -c1-1600 | tail -60
  grep -B2 -A12 -m1 "Traceback" runs/$NAME.log | cut -c1-300 | tail -30
done
