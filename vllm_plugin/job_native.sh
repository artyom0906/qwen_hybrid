#!/bin/bash
#SBATCH -p gpu --gres=gpu:b200-180g:1 -c 16 --mem=200G -t 01:00:00 -J hfa_native
#SBATCH -o hybrid_fa/vllm_plugin/runs/%j.out
# Baseline: the stock model on vLLM 0.34.0's own Qwen4Exp implementation (no plugin), decode speed at batch 1.
cd $HOME/hybrid_fa
V=$HOME/hybrid_fa/vllm_plugin/.venv_vllm/bin
export HF_HUB_OFFLINE=1
R=vllm_plugin/runs
SNAP=$(ls -d $HOME/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/* | tail -1)
$V/vllm serve $SNAP --served-model-name stock --max-num-seqs 4 --max-model-len 32768 --port 8012 "$@" > $R/native_serve.log 2>&1 &
PID=$!
for i in $(seq 1 120); do curl -s -m 2 localhost:8012/health > /dev/null && break; kill -0 $PID 2>/dev/null || break; sleep 10; done
B='{"model": "stock", "temperature": 0, "chat_template_kwargs": {"enable_thinking": false}, "messages": [{"role": "user", "content": "Write a detailed explanation of how a hash map works, with a C implementation."}]'
for n in 16 256 512; do
  t0=$(date +%s.%N)
  curl -s -m 600 localhost:8012/v1/chat/completions -H 'Content-Type: application/json' -d "$B, \"max_tokens\": $n}" > $R/native_$n.json
  t1=$(date +%s.%N)
  python3 -c "import json,sys; d=json.load(open('$R/native_$n.json')); u=d.get('usage',d); print('max_tokens $n', u, 'seconds', $t1-$t0)" | cut -c1-400
done
kill $PID; sleep 5
grep -E "ERROR|Traceback|Error" $R/native_serve.log | head -8 | cut -c1-300
tail -n 5 $R/native_serve.log | cut -c1-300
