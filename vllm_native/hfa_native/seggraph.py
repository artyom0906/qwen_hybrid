"""Host-side breaks inside vLLM's FULL CUDA graphs.

vLLM 0.34.0 runs decode batches of Qwen4Exp from one FULL graph per batch size
(v1/worker/gpu/cudagraph_utils.py:524-547: `graph = torch.cuda.CUDAGraph()`, `with torch.cuda.graph(graph, pool,
stream): forward_fn(NONE)`, replay through `self.graphs[desc].replay()` at :617).  Inside such a capture
`eager_break_during_capture` (compilation/breakable_cudagraph.py:75) does nothing: it only breaks vLLM's own
BreakableCUDAGraphCapture, which is used for the PIECEWISE (prefill / mixed) graphs; there every GDN core, the PLE
layer and the n-gram embedding are breaks as well.

An attention step with host-side state needs Python between two pieces of the decode graph, and nothing else of
the decode graph should leave the graph.  `SegmentedCUDAGraph` is a torch.cuda.CUDAGraph that can be cut while it
is being captured:

    graph.add_eager(fn)     end the current segment, run fn() now, start the next segment (same pool)
    graph.replay()          segment 0, fn(), segment 1, fn(), ... in capture order

`install()` makes `torch.cuda.CUDAGraph` name this class (a subclass: a graph nobody cuts behaves as before), so
the graph object vLLM creates for a FULL capture is one of these, without touching vLLM's sources.

`host_break(fn)` is the decorator for the op: under a FULL capture it cuts the graph, under vLLM's breakable
(PIECEWISE) capture it registers with that capture exactly like `eager_break_during_capture`, otherwise it calls fn.
The same rules as there apply: fn writes into caller-provided tensors, takes tensors only as arguments (kept as
weak references), and returns nothing that is needed.

Two things learned the hard way:
  * nothing may be freed inside a segment that owns pinned host memory (e.g. an old forward context with its
    attention metadata): the host allocator then records an event into the graph being captured and its next
    allocation fails with "CUDA error: invalid argument" (attention.py keeps such objects alive instead);
  * a cut must not fall between a stream fork and its join.  Qwen4Exp starts the PLE prefetch of layer L + 1 before
    layer L runs (nvidia/model.py:584); the checkpoint's only PLE layer is layer 1, far from a QSA layer.  A test
    model with a PLE layer right behind a QSA layer failed in capture_end ("markCaptureEnd called with no captures
    in progress"); the cause is inferred from that one observation, not traced.
"""
from __future__ import annotations

import functools
import threading

import torch

_Orig = torch.cuda.CUDAGraph
_tls = threading.local()
STATS = {"full_graphs_cut": 0, "segments": 0, "pw_breaks": 0, "installed": False}


class SegmentedCUDAGraph(_Orig):
    def _seg_init(self):
        if not hasattr(self, "_segs"):
            self._segs = []                  # [(fn, graph)] after segment 0 (= self)
            self._cap_args, self._cap_kwargs, self._cur = (), {}, None

    def capture_begin(self, *args, **kwargs):
        self._seg_init()
        self._cap_args, self._cap_kwargs = args, kwargs
        self._cur = None                     # None: segment 0 is being captured
        _tls.active = self
        return super().capture_begin(*args, **kwargs)

    def capture_end(self):
        self._seg_init()
        if getattr(_tls, "active", None) is self:
            _tls.active = None
        if self._cur is None:
            return super().capture_end()
        cur, self._cur = self._cur, None
        return cur.capture_end()

    def add_eager(self, fn):
        """Called during capture, on the capturing thread."""
        cur = self._cur
        if cur is None:
            _Orig.capture_end(self)
        else:
            cur.capture_end()
        result = fn()
        g = _Orig()
        g.capture_begin(*self._cap_args, **self._cap_kwargs)
        self._segs.append((fn, g))
        self._cur = g
        if len(self._segs) == 1:
            STATS["full_graphs_cut"] += 1
        STATS["segments"] += 1
        return result

    def replay(self):
        _Orig.replay(self)
        segs = getattr(self, "_segs", None)
        if segs:
            for fn, g in segs:
                fn()
                g.replay()


def current() -> SegmentedCUDAGraph | None:
    return getattr(_tls, "active", None)


def install() -> None:
    if not STATS["installed"]:
        torch.cuda.CUDAGraph = SegmentedCUDAGraph
        STATS["installed"] = True


def host_break(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture, _weak_ref_capture_arg

        cap = BreakableCUDAGraphCapture.current()
        if cap is not None and cap._capturing:
            wa = tuple(_weak_ref_capture_arg(a) for a in args)
            wk = {k: _weak_ref_capture_arg(v) for k, v in kwargs.items()}
            STATS["pw_breaks"] += 1
            return cap.add_eager(lambda: fn(*wa, **wk))
        seg = current()
        if seg is not None:
            wa = tuple(_weak_ref_capture_arg(a) for a in args)
            wk = {k: _weak_ref_capture_arg(v) for k, v in kwargs.items()}
            return seg.add_eager(lambda: fn(*wa, **wk))
        return fn(*args, **kwargs)

    return wrapper
