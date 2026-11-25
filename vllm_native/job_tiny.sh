#!/bin/bash
#SBATCH -p gpu --gres=gpu:b200-180g:1 -c 8 --mem=48G -t 00:15:00 -J hfan
#SBATCH -o hybrid_fa/vllm_native/runs/%j.out
# tests/tiny_engine.py on one B200: a small unquantised Qwen4Exp through transformers, stock vLLM and hfa_native.
# From $HOME: sbatch hybrid_fa/vllm_native/job_tiny.sh
cd $HOME/hybrid_fa/vllm_native
PY=$HOME/hybrid_fa/vllm_plugin/.venv_vllm/bin/python
export HF_HUB_OFFLINE=1 HFA_ROOT=$HOME/hybrid_fa CUDNN_FRONTEND_COMPILED_CACHE=$HOME/hybrid_fa/vllm_native/runs/kcache
D=runs/tiny_model; R=runs
rm -rf $D
$PY tests/tiny_engine.py make $D 2>&1 | tail -n 1 | cut -c1-300
$PY tests/tiny_engine.py hf $D $R/tiny_hf.json > $R/tiny_hf.log 2>&1; echo "hf exit $?"; tail -n 1 $R/tiny_hf.log | cut -c1-200
$PY tests/tiny_engine.py run $D stock $R/tiny_stock.json > $R/tiny_stock.log 2>&1; echo "stock exit $?"; grep -E "^stock|Traceback" -A3 $R/tiny_stock.log | tail -n 6 | cut -c1-300
for v in "hfa HFA_MODE=ours" "hfa_torch HFA_MODE=ours HFA_FUSED=0 HFA_TOPK=torch"; do
  set -- $v; n=$1; shift
  env "$@" $PY tests/tiny_engine.py run $D hfa $R/tiny_$n.json > $R/tiny_$n.log 2>&1; echo "$n exit $?"
  grep -E "^hfa|Traceback" -A3 $R/tiny_$n.log | tail -n 6 | cut -c1-300
done
tail -n 4 $R/tiny_stock.log | cut -c1-300
for p in "hf stock" "hf hfa" "stock hfa" "hfa hfa_torch" "hf hfa_torch"; do set -- $p; [ -f $R/tiny_$1.json ] && [ -f $R/tiny_$2.json ] && $PY tests/tiny_engine.py cmp $R/tiny_$1.json $R/tiny_$2.json | sed "s/^/[$1 vs $2] /"; done
