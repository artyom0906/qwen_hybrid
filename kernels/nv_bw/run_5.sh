ng() { # ng TAG IMPL VARIANT T KRAW : bench.py without --grad
  local out=results/bw_tmp_$SLURM_JOB_ID.json
  if [ "$2" = nv ]; then base $PY nv/bench.py --impl nv --T $4 --k-raw $5 --json $out > /dev/null 2>&1
  else bw "$3" $PY nv/bench.py --impl $2 --T $4 --k-raw $5 --json $out > /dev/null 2>&1; fi
  echo "rc=$? $($PY nv_bw/summ.py $1 $out)"; rm -f $out
}
for T in 8192 32768 65536 131072; do ng base nv "" $T 64; ng new nv_bw "" $T 64; done
ng base nv "" 131072 0; ng new nv_bw "" 131072 0
gate base nv "" 8192 64;  gate new nv_bw "" 8192 64
gate base nv "" 32768 64; gate new nv_bw "" 32768 64
gate new nv_bw "" 8192 0; gate new nv_bw "" 8192 512; gate new nv_bw "" 32768 0
# the launches per range forced on at short T, under the real gate
export HFA_BIN_MIN_T=0
HFA_BIN=1024 gate new,bin1024 nv_bw "" 8192 64
HFA_BIN=1024 gate new,bin1024 nv_bw "" 8192 0
HFA_BIN=4096 gate new,bin4096 nv_bw "" 32768 64
unset HFA_BIN_MIN_T
bw "" $PY nv_bw/grad_long.py --impl nv_bw --tag new --T 131072 2>&1 | tail -n 1
bw "" $PY nv_bw/grad_long.py --impl nv_bw --tag new --T 131072 --k-raw 0 2>&1 | tail -n 1
bw "" $PY nv_bw/grad_long.py --impl nv_bw --tag new --T 65536 2>&1 | tail -n 1
base $PY nv_bw/grad_long.py --impl nv --tag base --T 65536 2>&1 | tail -n 1
base $PY nv_bw/grad_long.py --impl nv --tag base --T 32768 --k-raw 512 2>&1 | tail -n 1
bw "" $PY nv_bw/grad_long.py --impl nv_bw --tag new --T 32768 --k-raw 512 2>&1 | tail -n 1
