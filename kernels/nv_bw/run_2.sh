T3=8192,32768,131072
base $PY nv_bw/bwtime.py --impl nv --tag base --T $T3 --k-raw 64
base $PY nv_bw/bwtime.py --impl nv --tag base --T 32768 --k-raw 64 --sms 74
bw noatom $PY nv_bw/bwtime.py --impl nv_bw --tag noatom --T 32768 --k-raw 64 --sms 74
bw dqadd $PY nv_bw/bwtime.py --impl nv_bw --tag dqadd --T $T3 --k-raw 64
for b in 65536 32768 16384 8192; do
  HFA_BIN=$b bw dqadd $PY nv_bw/bwtime.py --impl nv_bw --tag dqadd,bin$b --T 131072 --k-raw 64
done
for b in 16384 8192; do
  HFA_BIN=$b bw dqadd $PY nv_bw/bwtime.py --impl nv_bw --tag dqadd,bin$b --T 32768 --k-raw 64,256
done
HFA_BIN=4096 bw dqadd $PY nv_bw/bwtime.py --impl nv_bw --tag dqadd,bin4096 --T 8192 --k-raw 64
HFA_BIN=4096 gate dqadd,bin4096 nv_bw dqadd 8192 64
HFA_BIN=16384 gate dqadd,bin16384 nv_bw dqadd 32768 64
date
HFA_BIN=32768 gate dqadd,bin32768 nv_bw dqadd 131072 64
date
gate base nv "" 131072 64
date
