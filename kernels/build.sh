#!/usr/bin/env bash
# build.sh [kernel.cu] [arch]   arch: sm_100a (default; B200 -- on the workstation this only proves it compiles)
#                                     sm_120  (RTX 5090: runs locally, for kernels without tcgen05)
# Writes build/<name>_<arch>.so and build/<name>_<arch>.ptxas.log (registers / spills per kernel).
# NOTE: -gencode, never -arch=sm_100a: nvcc 13.2+ then adds a compute_100 pass and ptxas rejects tcgen05.
set -euo pipefail
cd "$(dirname "$0")"
SRC=${1:-kernel.cu}; ARCH=${2:-sm_100a}
if [ -z "${NVCC:-}" ]; then
    for c in /usr/local/cuda-13*/bin/nvcc /opt/cuda/bin/nvcc "$(command -v nvcc || true)"; do
        [ -x "$c" ] && { NVCC=$c; break; }
    done
fi
: "${NVCC:?nvcc not found, set NVCC=}"
mkdir -p build
OUT=build/$(basename "${SRC%.cu}")_${ARCH}
"$NVCC" -O3 -std=c++17 -gencode=arch=compute_${ARCH#sm_},code=${ARCH} --expt-relaxed-constexpr \
    -Xptxas -v -shared -Xcompiler -fPIC "$SRC" -o "$OUT.so" 2> "$OUT.ptxas.log" || { cat "$OUT.ptxas.log"; exit 2; }
grep -E "Used [0-9]+ registers|spill" "$OUT.ptxas.log" | sort | uniq -c || true
echo "built $OUT.so ($("$NVCC" --version | grep -o 'release [0-9.]*'))"
