"""Workstation check before a B200 job: import the implementation and compile all its kernels for sm_100a.
  ../../third_party/nvvenv/bin/python check.py [DIR]      exit 0 = everything compiles."""
import os
import sys
import time

d = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDNN_FRONTEND_COMPILED_CACHE", os.path.join(d, "build", "cache"))
sys.path.insert(0, d)
t = time.time()
import hybrid  # noqa: E402

hybrid.compile_all()
print(f"compile_all for sm_100a ok, {time.time() - t:.1f} s")
