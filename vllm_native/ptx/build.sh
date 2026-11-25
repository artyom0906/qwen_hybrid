#!/usr/bin/env bash
# ptx/build.sh : vllm_native/build/hfa_ptx_thd_sm_100a.so from kernels/kernel_v2.cu (flags of kernels/build.sh).
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${NVCC:-}" ]; then
    for c in /usr/local/cuda-13*/bin/nvcc /opt/cuda/bin/nvcc "$(command -v nvcc || true)"; do
        [ -x "$c" ] && { NVCC=$c; break; }
    done
fi
: "${NVCC:?nvcc not found, set NVCC=}"
mkdir -p ../build
OUT=../build/hfa_ptx_thd_sm_100a
"$NVCC" -O3 -std=c++17 -gencode=arch=compute_100a,code=sm_100a --expt-relaxed-constexpr \
    -Xptxas -v -shared -Xcompiler -fPIC hfa_ptx_thd.cu -o "$OUT.so" 2> "$OUT.ptxas.log" || { cat "$OUT.ptxas.log"; exit 2; }
grep -E "Used [0-9]+ registers|spill" "$OUT.ptxas.log" | sort | uniq -c || true
echo "built $OUT.so ($("$NVCC" --version | grep -o 'release [0-9.]*'))"
