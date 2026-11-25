#!/bin/bash
# Hybrid + host tier at 524288 tokens on RTX 5090 card 0 (native vLLM).  OFFLOAD_GB of experts in host RAM (default 54).
# Needs about OFFLOAD_GB + 22 GiB of free RAM.  Result: runs/ws_hyb_host524.json, log runs/ws_hyb_host524.log
cd "$(dirname "$0")"
R=$(cd .. && pwd)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 HYBRID_FA_FORCE_CUDA_PLATFORM=1 HF_HUB_OFFLINE=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 HFA_ROOT=$R HFA_MODE=ours HFA_KERNEL=sm120 HFA_RAW_TIER=host HFA_RAW_WINDOW=4096
export HFA_PIN_ARENA=${HFA_PIN_ARENA:-1} HFA_MAX_POS=1048576 HFA_SELECT_GB=${HFA_SELECT_GB:-1}
export HFA_STUDENT_CKPT=$R/runs/distill/lat384_131k/ckpt.pt HFA_FT_CKPT=$R/runs/ft/run0/ckpt.pt
../vllm_plugin/.venv/bin/python -u bench/run_engine.py --impl hfa --phases ${PHASES:-chat,long} --long ${LONG:-524288} \
    --max-model-len 532480 --kv-gb ${KV_GB:-0.5} --batched-tokens 8192 --out ${OUT:-runs/ws_hyb_host524.json} \
    --engine-kwargs "{\"cpu_offload_gb\": ${OFFLOAD_GB:-54}, \"cpu_offload_params\": [\"experts\"], \"engram_config\": {\"disk_offload\": true}, \"max_num_seqs\": 1}" \
    > runs/ws_hyb_host524.log 2>&1
echo "exit $?"
grep -E "^chat|^long|OutOfMemoryError: CUDA|RuntimeError" runs/ws_hyb_host524.log | cut -c1-300
