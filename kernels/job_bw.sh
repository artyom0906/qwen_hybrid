#!/bin/bash
#SBATCH -p gpu --gres=gpu:b200-180g:1 -c 8 --mem=128G -t 00:30:00 -J hfa_bw
#SBATCH -o hybrid_fa/kernels/results/bw_%j.out
# runs nv_bw/run_$STEP.sh on one B200 (STEP passed with sbatch --export=ALL,STEP=..)
cd $HOME/hybrid_fa/kernels
export PY=$HOME/hfa_ref/venv/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
base() { CUDNN_FRONTEND_COMPILED_CACHE=$HOME/hybrid_fa/kernels/nv/build/cache HFA_BW= "$@"; }
bw() { local v=$1; shift; CUDNN_FRONTEND_COMPILED_CACHE=$HOME/hybrid_fa/kernels/nv_bw/build/cache HFA_BW=$v "$@"; }
# gate TAG IMPL VARIANT T KRAW : bench.py --grad, one summary line
gate() {
  local out=results/bw_tmp_$SLURM_JOB_ID.json
  if [ "$2" = nv ]; then base $PY nv/bench.py --impl nv --T $4 --k-raw $5 --grad --json $out > /dev/null 2>results/bw_err_$SLURM_JOB_ID.log
  else bw "$3" $PY nv/bench.py --impl $2 --T $4 --k-raw $5 --grad --json $out > /dev/null 2>results/bw_err_$SLURM_JOB_ID.log; fi
  echo "rc=$? $(test -f $out && $PY nv_bw/summ.py $1 $out || tail -n 3 results/bw_err_$SLURM_JOB_ID.log)"; rm -f $out
}
source nv_bw/run_$STEP.sh
echo DONE
