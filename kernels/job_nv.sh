#!/bin/bash
#SBATCH -p gpu --gres=gpu:b200-180g:1 -c 8 --mem=128G -t 00:40:00 -J hfa_nv
#SBATCH -o hybrid_fa/kernels/results/nv/job.out
cd $HOME/hybrid_fa/kernels
PY=$HOME/hfa_ref/venv/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
$PY bench_nv.py --T 8192  --k-raw 64 --grad --json results/nv/T8192_k64.json   > results/nv/T8192_k64.log 2>&1;  tail -n 3 results/nv/T8192_k64.log
$PY bench_nv.py --T 32768 --k-raw 64 --grad --json results/nv/T32768_k64.json > results/nv/T32768_k64.log 2>&1; tail -n 3 results/nv/T32768_k64.log
$PY bench_nv.py --T 32768 --k-raw 0   --json results/nv/T32768_k0.json   > results/nv/T32768_k0.log 2>&1
$PY bench_nv.py --T 32768 --k-raw 512 --json results/nv/T32768_k512.json > results/nv/T32768_k512.log 2>&1
$PY bench_nv.py --T 131072 --k-raw 64 --json results/nv/T131072_k64.json > results/nv/T131072_k64.log 2>&1
echo DONE
