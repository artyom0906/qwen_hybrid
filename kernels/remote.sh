#!/usr/bin/env bash
# One B200 measurement of one kernel source on the cluster: push -> build on the node -> bench -> pull.
#
#   ./remote.sh bench kernel.cu [bench.py args...]     e.g. ./remote.sh bench kernel.cu --T 32768 --k-raw 64
#
# Runs as ONE short batch job on ONE B200 (sbatch --wait, 15 min limit); nothing is started on the login node.
# Result: results/<utc>_<name>/{bench.json,job.out,build.log,kernel.cu} locally; exit code = bench gate (0 pass).
# The source must already compile here:  ./build.sh <kernel.cu> sm_100a   (checked first, the job is not submitted
# otherwise -- B200 time is never spent on a compile error).
set -euo pipefail
cd "$(dirname "$0")"
HOST=${HFA_HOST:?set HFA_HOST=user@login-node}
RDIR=${HFA_RDIR:-hybrid_fa}
RPY=${HFA_RPY:-\$HOME/kd/venv/bin/python}
GRES=${HFA_GRES:-gpu:b200-180g:1}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
[ "${1:-}" = bench ] || { sed -n 2,11p "$0"; exit 64; }
SRC=$2; shift 2
NAME=$(basename "${SRC%.cu}")
./build.sh "$SRC" sm_100a > /dev/null || { echo "local sm_100a compile failed" >&2; exit 2; }
STAMP=$(date -u +%Y%m%d-%H%M%S)_$NAME
OUT=results/$STAMP
mkdir -p "$OUT"; cp "$SRC" "$OUT/kernel.cu"
rsync -az -e "$SSH" --delete --exclude build --exclude results --exclude __pycache__ ../hybrid_attn ../kernels "$HOST:$RDIR/"
$SSH "$HOST" "mkdir -p $RDIR/kernels/results/$STAMP && cp $RDIR/kernels/$SRC $RDIR/kernels/results/$STAMP/kernel.cu"
JOB=$(cat <<SB
#!/bin/bash
#SBATCH -A ${HFA_ACCOUNT:?set HFA_ACCOUNT to the Slurm account} -p gpu --gres=$GRES -c 8 --mem=64G -t 00:15:00 -J hfa_$NAME
#SBATCH -o $RDIR/kernels/results/$STAMP/job.out
cd \$HOME/$RDIR/kernels
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
NVCC=/usr/local/cuda-13.3/bin/nvcc ./build.sh results/$STAMP/kernel.cu sm_100a > results/$STAMP/build.log 2>&1 || { cat results/$STAMP/build.log; exit 2; }
$RPY bench.py build/kernel_sm_100a.so --json results/$STAMP/bench.json $*
SB
)
set +e
echo "$JOB" | $SSH "$HOST" "sbatch --wait --parsable"
RC=$?
set -e
rsync -az -e "$SSH" "$HOST:$RDIR/kernels/results/$STAMP/" "$OUT/"
[ -f "$OUT/bench.json" ] && cat "$OUT/bench.json" || tail -30 "$OUT/job.out"
exit $RC
