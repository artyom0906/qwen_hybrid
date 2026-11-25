T3=8192,32768,131072
base $PY nv_bw/bwtime.py --impl nv --tag base --T $T3 --k-raw 64
base $PY nv_bw/bwtime.py --impl nv --tag base --T 32768 --k-raw 0,16,128,256
base $PY nv_bw/bwtime.py --impl nv --tag base --T 32768,131072 --k-raw 64 --local 4096
for v in noatom nodrain c2 c1 chb12 c2,chb12 c1,chb12 hoist; do
  bw $v $PY nv_bw/bwtime.py --impl nv_bw --tag $v --T $T3 --k-raw 64 2>&1 | tail -n 4
done
bw noatom $PY nv_bw/bwtime.py --impl nv_bw --tag noatom --T 32768 --k-raw 0,256
bw noatom $PY nv_bw/bwtime.py --impl nv_bw --tag noatom --T 32768,131072 --k-raw 64 --local 4096
bw nodrain $PY nv_bw/bwtime.py --impl nv_bw --tag nodrain --T 32768 --k-raw 0,256
bw c1,chb12 $PY nv_bw/bwtime.py --impl nv_bw --tag c1,chb12 --T 32768 --k-raw 0,256
gate base nv "" 8192 64
for v in c2 c1 c2,chb12 c1,chb12; do gate $v nv_bw $v 8192 64; done
