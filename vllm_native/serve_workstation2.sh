#!/bin/bash
# vLLM's native Qwen4Exp + our hybrid attention on both RTX 5090 cards of the workstation.  127.0.0.1 only.
#   API_KEY=... ./serve_workstation2.sh [port]
#
# Layout (measured with bench/run_engine.py, see report section 11):
#   card 0 (fast link)   LAYERS0 (default 34) layers; OFFLOAD_GB (default 46 = all of them) GiB of their expert weights
#                        live in host RAM and an on-card LRU cache of CACHE (default 128) experts per layer serves the
#                        decode steps (HFA_EXPERT_CACHE)
#   card 1 (slow link)   the remaining layers, all weights resident: it never reads weights from host RAM
#   host RAM             the offloaded experts (page-locked, packed without the allocator's rounding) and the raw K / V
#                        of the context (HFA_RAW_TIER=host)
#   disk                 the PLE n-gram table (engram disk_offload)
# One sequence at a time; a follow-up request that extends the previous one continues from the kept context
# (HFA_REUSE=1 with vLLM's prefix caching).  Needs both cards and about OFFLOAD_GB + 12 GiB of free RAM plus 24 GiB
# per million tokens of context: check `free -g` and `nvidia-smi` first.
# For 1M tokens: MAX_LEN=1048576 OFFLOAD_GB=40 CACHE=64 TWO_STAGE=1 (card 0 has no room for more).
set -e
: "${API_KEY:?set API_KEY}"
PORT=${1:-8000}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
SNAP=$(ls -d $HOME/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/* | tail -1)
L0=${LAYERS0:-34}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1} HF_HUB_OFFLINE=1 HFA_ROOT=$ROOT PYTHONPATH=$HERE${PYTHONPATH:+:$PYTHONPATH}
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1          # the checkpoint's config says 262144 positions
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HFA_MODE=ours HFA_KERNEL=sm120 HFA_RAW_TIER=host HFA_RAW_WINDOW=4096 HFA_MAX_POS=1048576 HFA_SELECT_GB=1 HFA_PIN_ARENA=1
export HFA_STUDENT_CKPT=${HFA_STUDENT_CKPT:-$ROOT/runs/distill/lat384_131k/ckpt.pt} HFA_FT_CKPT=${HFA_FT_CKPT:-$ROOT/runs/ft/run0/ckpt.pt}
export HFA_ALLOW_PP=1 VLLM_PP_LAYER_PARTITION=$L0,$((48 - L0)) HFA_OFFLOAD_GB_BY_RANK=${OFFLOAD_GB:-46},0
export HFA_EXPERT_CACHE=${CACHE:-128} HFA_REUSE=1
if [ "${TWO_STAGE:-0}" = 1 ]; then
    export HFA_TWO_STAGE=1 HFA_COARSE_CKPT=${HFA_COARSE_CKPT:-$ROOT/runs/coarse/c2_524k/ckpt.pt}
fi

exec "$ROOT/vllm_plugin/.venv/bin/python" "$HERE/serve.py" "$SNAP" --served-model-name hybrid-flash-next \
    --host 127.0.0.1 --port "$PORT" --api-key "$API_KEY" --enable-prefix-caching \
    --max-num-seqs 1 --max-model-len ${MAX_LEN:-532480} --max-num-batched-tokens ${CHUNK:-8192} \
    --kv-cache-memory-bytes $((1 << 30)) --pipeline-parallel-size 2 --scheduler-cls hfa_native.sched.HfaScheduler \
    --cpu-offload-gb ${OFFLOAD_GB:-46} --cpu-offload-params experts --engram-config '{"disk_offload": true}'
