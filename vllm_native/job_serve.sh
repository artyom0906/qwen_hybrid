#!/bin/bash
#SBATCH -p gpu --gres=gpu:b200-180g:1 -c 16 --mem=200G -t 00:25:00 -J hfan
#SBATCH -o hybrid_fa/vllm_native/runs/%j.out
# hfa_native behind `vllm serve` (multi-process server), the requests of vllm_plugin/job_native.sh.  From $HOME:
#   sbatch [--export=ALL,HFA_...] hybrid_fa/vllm_native/job_serve.sh NAME [extra vllm serve args]
NAME=$1; shift
cd $HOME/hybrid_fa/vllm_native
V=$HOME/hybrid_fa/vllm_plugin/.venv_vllm/bin
export HF_HUB_OFFLINE=1 HFA_ROOT=$HOME/hybrid_fa CUDNN_FRONTEND_COMPILED_CACHE=$HOME/hybrid_fa/vllm_native/runs/kcache
SNAP=$(ls -d $HOME/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/* | tail -1)
$V/python serve.py $SNAP --served-model-name hybrid --no-enable-prefix-caching --max-num-seqs 4 --max-model-len 32768 \
    --host 127.0.0.1 --port 8013 "$@" > runs/${NAME}_serve.log 2>&1 &
PID=$!
for i in $(seq 1 120); do curl -s -m 2 localhost:8013/health > /dev/null && break; kill -0 $PID 2>/dev/null || break; sleep 10; done
B='{"model": "hybrid", "temperature": 0, "chat_template_kwargs": {"enable_thinking": false}, "messages": [{"role": "user", "content": "Write a detailed explanation of how a hash map works, with a C implementation."}]'
for n in 16 256 512 512; do
  t0=$(date +%s.%N)
  curl -s -m 600 localhost:8013/v1/chat/completions -H 'Content-Type: application/json' -d "$B, \"max_tokens\": $n}" > runs/${NAME}_$n.json
  t1=$(date +%s.%N)
  python3 -c "import json,sys; d=json.load(open('runs/${NAME}_$n.json')); u=d.get('usage',d); print('max_tokens $n', u, 'seconds', $t1-$t0, 'tok/s', u.get('completion_tokens',0)/($t1-$t0) if isinstance(u,dict) else None)" | cut -c1-400
done
# two requests at once (two caches in one engine batch)
curl -s -m 600 localhost:8013/v1/chat/completions -H 'Content-Type: application/json' -d "$B, \"max_tokens\": 256}" > runs/${NAME}_pa.json &
curl -s -m 600 localhost:8013/v1/chat/completions -H 'Content-Type: application/json' -d "$B, \"max_tokens\": 256}" > runs/${NAME}_pb.json
wait %2 2>/dev/null
python3 -c "
import json
a,b=(json.load(open('runs/${NAME}_p%s.json'%x)) for x in 'ab'); c=json.load(open('runs/${NAME}_256.json'))
t=lambda d: d['choices'][0]['message']['content']
print('parallel pair equal:', t(a)==t(b), '| equal to the single request:', t(a)==t(c), '|', t(a)[:80].replace(chr(10),' '))"
kill $PID; sleep 8
grep -E "hfa_native|Capturing CUDA graphs.*100%|Graph capturing|ERROR|Traceback|Error" runs/${NAME}_serve.log | cut -c1-400 | tail -12
