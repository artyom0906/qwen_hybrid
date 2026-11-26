"""`vllm serve` with hfa_native in place of the stock Qwen4Exp classes:

    HFA_MODE=ours [HFA_STUDENT_CKPT=... HFA_FT_CKPT=...] python serve.py <snapshot dir> --no-enable-prefix-caching \
        --served-model-name hybrid --max-num-seqs 4 --max-model-len 32768 --host 127.0.0.1 --port 8013 \
        --kv-cache-memory-bytes 4294967296

The registration is module-level code of this file on purpose.  vLLM starts the engine core in another process;
with the spawn start method (which it forces whenever CUDA is initialised in the API-server process: vllm/utils/
system_utils.py:123) the child imports the main module again before it does anything else, so the stock
architecture names are taken over there too; with fork the registry is inherited.  Nothing has to be installed
into the environment.  Prefix caching must be off: our caches are per request (hfa_native refuses to start
otherwise).

Context reuse between requests (a follow-up request continues from the caches of the previous one instead of
prefilling the shared prefix again, hfa_native/hub.py HFA_REUSE): one sequence at a time, vLLM's prefix caching on

    HFA_REUSE=1 HFA_MODE=ours ... python serve.py <snapshot dir> --enable-prefix-caching --max-num-seqs 1 ...
"""
import os as _os
if _os.environ.get("HFA_PIN_ARENA") == "1":          # pinned arenas for vLLM's expert offload (pin_arena.py)
    import importlib.util as _ilu
    _sp = _ilu.spec_from_file_location("hfa_pin_arena", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "hfa_native/pin_arena.py"))
    _pa = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_pa); _pa.install()
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# vLLM inspects a registered model class in a helper process (`python -m vllm.model_executor.models.registry`):
# it finds hfa_native through PYTHONPATH
os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (HERE, os.environ.get("PYTHONPATH")) if p)

import hfa_native  # noqa: E402

hfa_native.register()

if os.environ.get("HFA_GUARD_ALL", "1") == "1":
    # vLLM's --api-key only guards /v1, /v2, /inference and /cohere.  /invocations (inference), /tokenize, /detokenize,
    # /metrics, /load, /docs and the elastic-EP endpoints answer without a key, which matters as soon as the port is
    # reachable through a tunnel.  Guard every path, /health included (a 401 there still means "up").
    from vllm.entrypoints.serve.middleware import authenticate as _auth

    _auth.GUARDED_PREFIX = ("/",)

if __name__ == "__main__":
    from vllm.entrypoints.cli.main import main

    sys.argv = ["vllm", "serve", *sys.argv[1:]]
    sys.exit(main())
