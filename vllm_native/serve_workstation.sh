#!/bin/bash
# vLLM's native Qwen4Exp + our hybrid attention on the workstation (RTX 5090 card 0 + host RAM).  127.0.0.1 only.
#   API_KEY=... ./serve_workstation.sh [port]
#
# Layout (emulated on a B200, see runs/j18_hyb_uva54.json; NOT yet started on this machine):
#   card 0 (PCIe 5 x16, 35 GiB/s)   dense weights + the expert layers that fit (~20 GiB of weights), CUDA graphs,
#                                   our compressed entries / index keys / device window of raw K / V
#   host RAM                        OFFLOAD_GB (default 54) GiB of expert weights, page-locked, read by the MoE
#                                   kernels through UVA (vLLM --cpu-offload-gb); the raw K / V of the context
#                                   (HFA_RAW_TIER=host, 2 KB per token and QSA layer: 11.6 GiB at 524288 tokens)
#   disk                            the 47.7 GiB PLE n-gram table (engram disk_offload)
# Card 1 sits on a PCIe 3 x1 slot (0.8 GiB/s): it is not used here.
# Needs about OFFLOAD_GB + 10 GiB of free RAM plus the context's raw K / V: check `free -g` first, and that no other
# server holds card 0.
set -e
: "${API_KEY:?set API_KEY}"
PORT=${1:-8000}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
SNAP=$(ls -d $HOME/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/* | tail -1)

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} HF_HUB_OFFLINE=1 HFA_ROOT=$ROOT
export HYBRID_FA_FORCE_CUDA_PLATFORM=1          # NVML is broken on this host until a reboot; harmless otherwise
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1          # the checkpoint's config says 262144 positions
export HFA_MODE=ours HFA_KERNEL=sm120 HFA_RAW_TIER=host HFA_RAW_WINDOW=4096 HFA_MAX_POS=1048576
export HFA_STUDENT_CKPT=$ROOT/runs/distill/lat384_131k/ckpt.pt HFA_FT_CKPT=$ROOT/runs/ft/run0/ckpt.pt
export HFA_SELECT_GB=${HFA_SELECT_GB:-1} HFA_PIN_ARENA=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec "$ROOT/vllm_plugin/.venv/bin/python" "$HERE/serve.py" "$SNAP" --served-model-name hybrid-flash-next \
    --host 127.0.0.1 --port "$PORT" --api-key "$API_KEY" --no-enable-prefix-caching \
    --max-num-seqs 1 --max-model-len ${MAX_LEN:-532480} --max-num-batched-tokens ${CHUNK:-8192} \
    --kv-cache-memory-bytes $((1 << 29)) \
    --cpu-offload-gb ${OFFLOAD_GB:-54} --cpu-offload-params experts --engram-config '{"disk_offload": true}'
