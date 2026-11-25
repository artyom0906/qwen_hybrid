#!/usr/bin/env bash
# build.sh [extra nvcc flags]  ->  build/moe_fp4.so, one fat binary for the B200 (sm_100) and the RTX 5090 (sm_120).
#   NVCC=<path>   compiler (default: /opt/cuda/bin/nvcc, then /usr/local/cuda-13*/bin/nvcc, then PATH)
#   ARCHS="100 120"  architectures to generate code for
# hybrid_attn/fast_moe.py runs this on first use and whenever moe_fp4.cu is newer than the .so.
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${NVCC:-}" ]; then
    for c in /opt/cuda/bin/nvcc /usr/local/cuda-13*/bin/nvcc "$(command -v nvcc || true)"; do
        [ -x "$c" ] && { NVCC=$c; break; }
    done
fi
: "${NVCC:?nvcc not found, set NVCC=}"
mkdir -p build
GEN=""
for a in ${ARCHS:-100 120}; do GEN="$GEN -gencode=arch=compute_$a,code=sm_$a"; done
OUT=build/${OUT:-moe_fp4}
"$NVCC" -O3 -std=c++17 $GEN -Xptxas -v -shared -Xcompiler -fPIC "$@" moe_fp4.cu \
    -o "$OUT.so.tmp.$$" 2> "$OUT.ptxas.log" || { cat "$OUT.ptxas.log"; rm -f "$OUT.so.tmp.$$"; exit 2; }
mv "$OUT.so.tmp.$$" "$OUT.so"
grep -E "Used [0-9]+ registers" "$OUT.ptxas.log" | sort -u || true
echo "built $OUT.so ($("$NVCC" --version | grep -o 'release [0-9.]*'))"
