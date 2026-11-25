#!/bin/bash
#SBATCH -p gpu --gres=gpu:b200-180g:1 -c 16 --mem=200G -t 01:30:00 -J hfa_vllm
#SBATCH -o hybrid_fa/vllm_plugin/runs/%j.out
# vLLM 0.34.0 with the plugin on one B200 (kernels/nv): (1) the engine in process, chat + a long prompt and its next
# turn; (2) `vllm serve` as a real multi-process server, two chat requests over HTTP.  Submit from $HOME:
#   sbatch hybrid_fa/vllm_plugin/job_vllm.sh NAME
# Venv: hybrid_fa/vllm_plugin/.venv_vllm (vllm==0.34.0 + accelerate + this package, editable); the project venv
# is not touched.  That venv has no flash-linear-attention / causal_conv1d: the GDN layers run on the slow torch
# reference there, so its timings are an upper bound.
NAME=$1; shift
cd $HOME/hybrid_fa
V=$HOME/hybrid_fa/vllm_plugin/.venv_vllm/bin
export FLASHNEXT_DIR=$HOME/hfa_ref HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDNN_FRONTEND_COMPILED_CACHE=$HOME/hybrid_fa/vllm_plugin/runs/kcache
export HYBRID_FA_KERNEL=nv HYBRID_FA_GPUS=0 HYBRID_FA_MAX_SESSIONS=2 HYBRID_FA_ROOT=$HOME/hybrid_fa
export HYBRID_FA_STUDENT_CKPT=$HOME/hybrid_fa/runs/distill/lat384_131k/ckpt.pt HYBRID_FA_FT_CKPT=$HOME/hybrid_fa/runs/ft/run0/ckpt.pt
R=vllm_plugin/runs
$V/python -u vllm_plugin/tests/smoke_vllm_real.py --long ${LONG:-131072} --out $R/$NAME.json > $R/$NAME.log 2>&1
echo "in-process exit $?"; tail -c 2500 $R/$NAME.log

SNAP=$(ls -d $HOME/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/* | tail -1)
$V/vllm serve $SNAP --served-model-name hybrid --hf-overrides '{"architectures": ["HybridFlashNextForCausalLM"]}' \
    --load-format hybrid_fa --enforce-eager --max-num-seqs 2 --max-model-len 16384 --max-num-batched-tokens 16384 \
    --port 8011 > $R/${NAME}_serve.log 2>&1 &
PID=$!
for i in $(seq 1 60); do curl -s -m 2 localhost:8011/health > /dev/null && break; sleep 10; done
B='{"model": "hybrid", "max_tokens": 32, "temperature": 0, "chat_template_kwargs": {"enable_thinking": false}, "messages": [{"role": "user", "content": "Explain in two sentences why the sky is blue."}'
curl -s -m 300 localhost:8011/v1/chat/completions -H 'Content-Type: application/json' -d "$B]}" | tee $R/${NAME}_http1.json | cut -c1-600; echo
curl -s -m 300 localhost:8011/v1/chat/completions -H 'Content-Type: application/json' -d "$B, {\"role\": \"assistant\", \"content\": \"Sunlight is scattered by air molecules.\"}, {\"role\": \"user\", \"content\": \"And why are sunsets red?\"}]}" | tee $R/${NAME}_http2.json | cut -c1-600; echo
kill $PID; sleep 5
grep -E "request .*prompt tokens|hybrid layers|Disabling chunked|ERROR|Traceback" $R/${NAME}_serve.log | cut -c1-300 | tail -12
