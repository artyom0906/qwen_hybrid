#!/usr/bin/env bash
# build.sh [kernel.cu [extra nvcc flags, e.g. -DVPF=2 -DMINB=10 -DDBG_VI=0]]
# Builds build/<name>_sm_120.so (RTX 5090) and build/<name>_sm_120.ptxas.log (registers / spills per kernel).
#   OUT=<basename>  another output name (variants built with -D flags)
#   NVCC=<path>     compiler (default: /opt/cuda/bin/nvcc, then /usr/local/cuda-13*/bin/nvcc, then PATH)
# hybrid_sm120.py runs this on first use and whenever the .cu is newer than the .so.
set -euo pipefail
cd "$(dirname "$0")"
SRC=${1:-hybrid_sm120.cu}
shift || true
if [ -z "${NVCC:-}" ]; then
    for c in /opt/cuda/bin/nvcc /usr/local/cuda-13*/bin/nvcc "$(command -v nvcc || true)"; do
        [ -x "$c" ] && { NVCC=$c; break; }
    done
fi
: "${NVCC:?nvcc not found, set NVCC=}"
mkdir -p build
OUT=build/${OUT:-$(basename "${SRC%.cu}")}_sm_120
"$NVCC" -O3 -std=c++17 -gencode=arch=compute_120,code=sm_120 -Xptxas -v -shared -Xcompiler -fPIC "$@" "$SRC" \
    -o "$OUT.so.tmp" 2> "$OUT.ptxas.log" || { cat "$OUT.ptxas.log"; rm -f "$OUT.so.tmp"; exit 2; }
mv "$OUT.so.tmp" "$OUT.so"
grep -E "Compiling entry|Used [0-9]+ registers|spill" "$OUT.ptxas.log" | sed -E 's/.*Compiling entry function .(_Z[0-9]*hfa120_kernelILi([0-9]+)E)?.* for .*/W=\2/' | paste - - - | sort -u || true
echo "built $OUT.so ($("$NVCC" --version | grep -o 'release [0-9.]*'))"
