base $PY nv_bw/grad_long.py --impl nv --tag base --T 131072 --k-raw 0 2>&1 | tail -n 1
HFA_BIN=0 bw "" $PY nv_bw/grad_long.py --impl nv_bw --tag new,nobins --T 131072 --k-raw 0 2>&1 | tail -n 1
