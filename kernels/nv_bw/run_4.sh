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
gate new nv_bw "" 8192 0; gate new nv_bw "" 8192 512
bw "" $PY nv_bw/grad_long.py --impl nv_bw --tag new --T 8192 2>&1 | tail -n 1
date
bw "" $PY nv_bw/grad_long.py --impl nv_bw --tag new --T 131072 2>&1 | tail -n 1
date
base $PY nv_bw/grad_long.py --impl nv --tag base --T 131072 2>&1 | tail -n 1
date
bw "" $PY nv_bw/grad_long.py --impl nv_bw --tag new --T 65536 2>&1 | tail -n 1
gate new nv_bw "" 32768 0; gate new nv_bw "" 32768 512
T3=8192,32768
bw chb12,hoist,c2 $PY nv_bw/bwtime.py --impl nv_bw --tag chb12,hoist,c2 --T $T3 --k-raw 64
for v in nodrain nodrain,c1 nodrain,chb12 nodrain,hoist; do bw $v $PY nv_bw/bwtime.py --impl nv_bw --tag $v --T 32768 --k-raw 64; done
