#!/bin/bash
# vLLM server for the workstation (2 x RTX 5090 + host RAM): hybrid model, raw K / V in the host tier, sm120 kernel.
# Listens on 127.0.0.1 only.  Usage:  API_KEY=... ./serve_workstation.sh [port]
#   OpenAI style     POST /v1/chat/completions, /v1/completions      header  Authorization: Bearer $API_KEY
#   Anthropic style  POST /v1/messages (+ /v1/messages/count_tokens) header  Authorization: Bearer $API_KEY
#                    (vLLM 0.34.0 does not accept x-api-key: clients must send the key as a bearer token)
# Needs >= 60 GB of free RAM and both cards free: check `free -g` first.
set -e
: "${API_KEY:?set API_KEY}"
PORT=${1:-8000}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
SNAP=$(ls -d $HOME/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/* | tail -1)

export FLASHNEXT_DIR=${FLASHNEXT_DIR:-$HOME/src/neuaral-research} HF_HUB_OFFLINE=1 HYBRID_FA_ROOT=$ROOT
export HYBRID_FA_FORCE_CUDA_PLATFORM=1          # NVML is broken on this host until a reboot; harmless otherwise
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1          # the checkpoint's config says 262144 positions
export HYBRID_FA_GPUS="0 1" HYBRID_FA_RESERVE_GB="15 10" HYBRID_FA_KERNEL=sm120
export HYBRID_FA_STUDENT_CKPT=$ROOT/runs/distill/lat384_131k/ckpt.pt HYBRID_FA_FT_CKPT=$ROOT/runs/ft/run0/ckpt.pt
export HYBRID_FA_RAW_TIER=host HYBRID_FA_RAW_WINDOW=4096 HYBRID_FA_PREFILL_CHUNK=8192 HYBRID_FA_SELECT_GB=2
export HYBRID_FA_MAX_SESSIONS=1
export HYBRID_FA_CACHE_DIR=${HYBRID_FA_CACHE_DIR:-}   # set to a directory to keep contexts on disk (HYBRID_FA_PERSIST=prompt)

exec "$HERE/.venv/bin/vllm" serve "$SNAP" --served-model-name hybrid-flash-next \
    --host 127.0.0.1 --port "$PORT" --api-key "$API_KEY" \
    --hf-overrides '{"architectures": ["HybridFlashNextForCausalLM"]}' --load-format hybrid_fa \
    --enforce-eager --max-num-seqs 1 --max-model-len ${MAX_LEN:-1048576} --max-num-batched-tokens ${MAX_LEN:-1048576}
