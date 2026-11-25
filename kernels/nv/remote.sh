#!/usr/bin/env bash
# One B200 measurement of the working implementation (hybrid.py + hqsa/) on the UT HPC cluster.
#
#   ./remote.sh bench            T=8192 and T=32768, k_raw=64, with the gradient check   (the result of an iteration)
#   ./remote.sh ends             T=8192, k_raw=0 and k_raw=512, with the gradient check  (re-check of a kept result)
#   ./remote.sh long             T=131072, k_raw=64, forward gate + timings
#
# ONE batch job on ONE B200 (sbatch --wait, 15 min limit); nothing runs on the login node.  check.py (compile of all
# kernels for sm_100a on the workstation) must pass first, otherwise no job is submitted.
# Result: results/<utc>_<mode>/{T*_k*.json,*.log,job.out,src/} locally; exit code 0 = every gate passed.
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-}
case "$MODE" in
  bench) RUNS="8192:64:--grad 32768:64:--grad" ;;
  ends)  RUNS="8192:0:--grad 8192:512:--grad" ;;
  long)  RUNS="131072:64:" ;;
  *) sed -n 2,11p "$0"; exit 64 ;;
esac
LPY=../../third_party/nvvenv/bin/python
SSH="ssh -F ../../third_party/ssh_cfg"
HOST=${HFA_HOST:?set HFA_HOST to the ssh host of the cluster}
RDIR=hybrid_fa
$LPY check.py > build/check.log 2>&1 || { tail -30 build/check.log >&2; echo "local sm_100a compile failed" >&2; exit 2; }
STAMP=$(date -u +%Y%m%d-%H%M%S)_$MODE
OUT=results/$STAMP
mkdir -p "$OUT/src"; cp -r hybrid.py hqsa "$OUT/src/"; find "$OUT/src" -name __pycache__ -prune -exec rm -rf {} +
rsync -az -e "$SSH" --delete --exclude build --exclude results --exclude __pycache__ --exclude best --exclude hqsa_orig \
  --exclude loop_logs ../../hybrid_attn "$HOST:$RDIR/"
rsync -az -e "$SSH" --delete --exclude build --exclude results --exclude __pycache__ --exclude best --exclude hqsa_orig \
  --exclude loop_logs ./ "$HOST:$RDIR/kernels/nv/"
$SSH "$HOST" "mkdir -p $RDIR/kernels/nv/results/$STAMP"
LINES=""
for r in $RUNS; do
  IFS=: read -r T K G <<< "$r"
  LINES+="\$PY bench.py --T $T --k-raw $K $G --json results/$STAMP/T${T}_k$K.json > results/$STAMP/T${T}_k$K.log 2>&1 || RC=1; tail -n 4 results/$STAMP/T${T}_k$K.log"$'\n'
done
JOB=$(cat <<SB
#!/bin/bash
#SBATCH -A ${HFA_ACCOUNT:?set HFA_ACCOUNT to the Slurm account} -p gpu --gres=gpu:b200-180g:1 -c 8 --mem=128G -t 00:15:00 -J hfa_nv
#SBATCH -o $RDIR/kernels/nv/results/$STAMP/job.out
cd \$HOME/$RDIR/kernels/nv
PY=\$HOME/hfa_ref/venv/bin/python
export CUDNN_FRONTEND_COMPILED_CACHE=\$HOME/$RDIR/kernels/nv/build/cache
nvidia-smi --query-gpu=name --format=csv,noheader
RC=0
$LINES
exit \$RC
SB
)
set +e
echo "$JOB" | $SSH "$HOST" "sbatch --wait --parsable"
RC=$?
set -e
rsync -az -e "$SSH" "$HOST:$RDIR/kernels/nv/results/$STAMP/" "$OUT/"
python3 - "$OUT" <<'PY'
import glob, json, sys
for f in sorted(glob.glob(sys.argv[1] + "/T*.json")):
    d = json.load(open(f))
    g = d.get("grad", {})
    print(f"T={d['T']} k_raw={d['k_raw']} gate={d['gate']} prep {d['ms_prep']:.2f} fwd {d['ms_fwd']:.2f} bwd {d['ms_bwd']:.2f} "
          f"step {d['ms_step']:.2f} ms | fwd rel_rms {d['fwd_last']['rel_rms']:.2e} mean_dev {d['fwd_last']['mean_dev']:.1e} | "
          f"grad rel_rms max {max([e['rel_rms'] for e in g.values()] or [float('nan')]):.2e} | peak +{d['peak_extra_gb']:.1f} GB")
PY
ls "$OUT"/T*.json > /dev/null 2>&1 || tail -40 "$OUT"/*.log "$OUT/job.out"
echo "result dir: $OUT (exit $RC)"
exit $RC
