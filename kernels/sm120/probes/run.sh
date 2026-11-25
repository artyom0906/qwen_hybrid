#!/usr/bin/env bash
# run.sh [device]   compile for sm_120 and run the feature probes (p3 is expected to fail in ptxas: no tcgen05)
cd "$(dirname "$0")"
NVCC=${NVCC:-/opt/cuda/bin/nvcc}
for p in p1_bulk p2_tma p3_tcgen05 p4_misc p5_gather; do
    echo "== $p"
    "$NVCC" -O2 -std=c++17 -gencode=arch=compute_120,code=sm_120 $p.cu -o /tmp/$p.sm120.bin 2>&1 | grep -v "^$" | head -4
    [ -x /tmp/$p.sm120.bin ] && /tmp/$p.sm120.bin "${1:-0}" && rm -f /tmp/$p.sm120.bin
done
