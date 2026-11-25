T3=8192,32768,131072
base $PY nv_bw/bwtime.py --impl nv --tag base --T $T3 --k-raw 64
for b in 16384 12288 8192; do
  HFA_BIN=$b bw dqadd $PY nv_bw/bwtime.py --impl nv_bw --tag dqadd,bin$b --T 131072 --k-raw 64
done
bw chb8 $PY nv_bw/bwtime.py --impl nv_bw --tag chb8 --T 8192,32768 --k-raw 64
bw chb8,dr16 $PY nv_bw/bwtime.py --impl nv_bw --tag chb8,dr16 --T 8192,32768 --k-raw 64
# bins forced on at short T: correctness of the multi-launch path under the real gate
HFA_BIN=1024 gate dqadd,bin1024 nv_bw dqadd 8192 64
HFA_BIN=4096 gate dqadd,bin4096 nv_bw dqadd 32768 64
HFA_BIN=1024 gate dqadd,bin1024 nv_bw dqadd 8192 0
gate chb8,dr16 nv_bw chb8,dr16 8192 64
date
HFA_BIN=16384 bw dqadd $PY nv_bw/grad_long.py --impl nv_bw --tag dqadd,bin16384 --T 131072 2>&1 | tail -n 2
date
base $PY nv_bw/grad_long.py --impl nv --tag base --T 131072 2>&1 | tail -n 2
date
