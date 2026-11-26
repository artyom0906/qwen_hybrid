"""What the QSA layers of one model share: configuration, kernel, the per-request caches and the batch of the
current engine step.

Configuration (environment, read once when the model is built):

  HFA_MODE            ours | native | shadow | off          (default ours)
                        ours    our cache + our kernel decide the output
                        native  vLLM's own indexer + QSA kernel run from the same host-side break (needs
                                HFA_NATIVE_BODY=1); measures the break alone
                        shadow  both run on the same inputs, `HFA_USE` (ours | native) picks the output, the
                                relative difference per layer is accumulated on the device
                        off     the layer is vLLM's, unchanged (FULL graph without breaks)
                      `Hub.mode` / `Hub.use` may be changed between requests when HFA_NATIVE_BODY=1.
  HFA_NATIVE_BODY     1: the native body may run (output gate applied inside the break instead of the graph)
  HFA_K_RAW, HFA_TOP_BLOCKS, HFA_WINDOW, HFA_SINK    attention config; plain QSA = k_raw == top_blocks, window = sink = 0
                      defaults: top_blocks = indexer_budget / block; with a student: k_raw of the checkpoint (else
                      64), window 128, sink 4; without a student: plain QSA
  HFA_STUDENT_CKPT    distilled student (compressor, entry bias, student projections, MLA latent)
  HFA_FT_CKPT         fine-tuned dense weights
  HFA_LATENT          auto | off
  HFA_RAW_TIER        device (default) | host: raw K / V of the context in host memory, the last HFA_RAW_WINDOW
                      (4096) tokens on the device (tier.py); compressed entries, index keys, logits stay on
                      the device.  Same outputs bit for bit; one synchronisation per layer and step
  HFA_KERNEL          auto | nv | ptx | sm120 | torch   (auto on sm_100: ptx when its library is built, else nv)
  HFA_FAST_ONE        1 (default): single-query list builder for decode steps
  HFA_SORT            1 (default): ascending lists, as hybrid_attn.sparse.build_indices
  HFA_OUT_FP32        1 (default): gate the kernel's fp32 output (one rounding); 0: bf16 output, then gate
  HFA_TOPK            top-k of the decode steps: radix (fused.hfa_topk, exact, one launch) | torch (torch.topk)
                      | coop (vLLM's cooperative_topk, the native indexer's op: approximate at a crowded
                      boundary bin and not reproducible run to run) | auto (default: radix with HFA_FUSED,
                      else torch)
  HFA_FUSED           1 (default): decode steps through the CUDA kernels of fused.py (row append, block key,
                      compressed entry, scores, list) instead of torch ops
  HFA_GRAPH_KERNELS   1 (default, needs HFA_FUSED): the index queries, the MLA latent (batches up to
                      HFA_LATENT_KERNEL_MAX = 64 tokens) and the output gate of the captured part are one CUDA
                      kernel each instead of chains of torch ops
  HFA_FAST_LAUNCH     1 (default): nv kernel through nv_launch.NvLauncher (no per-call compile-key work / copies)
  HFA_NO_KV           1 (default without HFA_NATIVE_BODY): the QSA layers' main K/V cache and their indexer
                      caches are removed from vLLM's KV-cache spec; only the Mamba pages (GDN, PLE) remain.
                      Give the freed memory to torch with --kv-cache-memory-bytes (a few GiB are enough)
  HFA_MAX_POS         extend the RoPE tables to this many positions (the checkpoint's limit is 262144)
  HFA_SELECT_GB       device memory of one selection chunk (default 8)
  HFA_TWO_STAGE       1: two-stage block selection of the multi-token (prefill) calls, hybrid config only (default
                      0: exact selection, the outputs of before).  Groups of G blocks are ranked by a learned
                      coarse key, the exact selection then runs inside the best budget / G groups
                      (cache._select_two_stage = experiments/hybrid_eval.py --coarse).  Decode steps stay exact.
                      The coarse keys of complete groups are kept per request and layer (LayerCache.GK)
  HFA_COARSE_CKPT     checkpoint of experiments/train_coarse.py (required with HFA_TWO_STAGE=1; the working one:
                      runs/coarse/c2_524k/ckpt.pt)
  HFA_COARSE_VARIANT  GxC of the checkpoint: G blocks per group, C keys per group (default 16x1)
  HFA_COARSE_BUDGET   candidate blocks kept per query (default 8192)
  HFA_COARSE_LAYER_BUDGET  per-layer budgets, layer:budget,...  (default: the working setting of the report,
                      16384 for layers 3, 7, 15, 23 and 4096 for layers 27-47; "none": HFA_COARSE_BUDGET everywhere)
  HFA_REUSE           1: context reuse between requests (default 0: every request prefills its whole prompt and
                      prefix caching must be off, as before).  Run with vLLM's prefix caching ON and
                      --max-num-seqs 1.  vLLM keeps the state of the GDN / PLE layers at the last block boundary
                      of a prompt (its Mamba "align" checkpoints, hash-addressed) and starts a request whose
                      prompt begins with the same tokens at that boundary; we keep the caches of the last
                      finished request (one context: device tables, and the host tier's rows with
                      HFA_RAW_TIER=host) and the next request continues on them from the boundary vLLM reports
                      (`LayerCache.rewind`).  The kept context is freed when the next request starts anywhere
                      else (it starts cold) and replaced when a request finishes.  sched.HfaScheduler (installed
                      by model._attach) limits vLLM's prefix-cache hits to the prefix the new prompt shares with
                      the kept context, so a checkpoint of an older context is never used
"""
from __future__ import annotations

import logging
import os
import sys
import time

import numpy as np
import torch

log = logging.getLogger("hfa_native")
COARSE_LAYER_BUDGET = "3:16384,7:16384,15:16384,23:16384,27:4096,31:4096,35:4096,39:4096,43:4096,47:4096"
HUBS: list = []          # the hubs of this process (the in-process harness reads them)


def _env(name: str, default=None):
    v = os.environ.get(name)
    return default if v is None or v == "" else v


def project_root() -> str:
    root = _env("HFA_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    if not os.path.isdir(os.path.join(root, "hybrid_attn")):
        raise RuntimeError(f"hybrid_attn/ not found under {root!r}: set HFA_ROOT to the hybrid_fa project directory")
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def load_ckpt(path: str) -> dict:
    """A checkpoint of the project: .safetensors (hybrid_attn/ckpt.py) or the older torch pickle."""
    project_root()
    from hybrid_attn.ckpt import load

    return load(os.path.expanduser(path), map_location="cpu")


def load_backend(name: str, device):
    """'torch' -> None, 'nv' -> kernels/nv/hybrid.py, 'ptx' -> the same + ptx_launch, 'sm120' -> kernels/sm120/hybrid_sm120.py."""
    root = project_root()
    if name == "auto":
        cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else None
        name = {(10, 0): "nv", (12, 0): "sm120"}.get(cap, "torch")
        if name == "nv":                          # the PTX forward when ptx/build.sh has built it (same results, faster prefill)
            from .ptx_launch import default_path

            if os.path.exists(default_path()):
                name = "ptx"
    if name == "torch":
        return None, name
    if name in ("nv", "ptx"):                 # ptx: kernels/kernel_v2.cu for the attention launch (ptx_launch.py),
        os.environ.setdefault("CUDNN_FRONTEND_COMPILED_CACHE", os.path.expanduser("~/.cache/hybrid_fa_vllm/kernels"))
        os.makedirs(os.environ["CUDNN_FRONTEND_COMPILED_CACHE"], exist_ok=True)
        from hybrid_attn.kernel_layer import hybrid      # kernels/nv/hybrid.py (+ hqsa) through HFA_KERNEL_DIR

        return hybrid, name                      # the nv module stays the backend object (never launched for ptx)
    if name == "sm120":
        d = os.path.join(root, "kernels", "sm120")
        if d not in sys.path:
            sys.path.insert(0, d)
        import hybrid_sm120

        return hybrid_sm120, name
    raise ValueError(f"HFA_KERNEL={name!r}")


def latent_maps(lat: dict, layers: list[int]) -> dict:
    """(as vllm_plugin backend.latent_maps)  MLA latent of experiments/distill_latent.py as one map per layer:
    P [Hkv, 2D, 2D] with [k | v] -> [k | v] P."""
    out = {}
    for i in layers:
        E, Dm, sc = lat[i]["E"].float(), lat[i]["D"].float(), lat[i]["sc"].float()
        out[i] = (E @ Dm) / sc[:, :, None] * sc[:, None, :]
    return out


class ReqState:
    __slots__ = ("req_id", "layers", "t_open", "prompt_len", "tokens")

    def __init__(self, req_id: str, layer_ids, prompt_len: int, tier: tuple | None = None, block: int = 4):
        from .cache import LayerCache
        from .tier import RawTier

        self.req_id, self.prompt_len, self.t_open = req_id, prompt_len, time.time()
        self.tokens = None        # HFA_REUSE: token ids of the request (int32; of the cached rows once it is kept)
        hint = prompt_len + 2048
        self.layers = {i: LayerCache(hint, RawTier(tier[0], tier[1], block, hint) if tier else None)
                       for i in layer_ids}

    def nbytes(self) -> int:
        return sum(s.nbytes() for s in self.layers.values())

    def rows(self) -> int | None:
        """Tokens every layer holds, None when the layers disagree (a step that failed half way)."""
        ns = {s.n for s in self.layers.values()}
        return ns.pop() if len(ns) == 1 else None

    def host_bytes(self) -> int:
        return sum(s.host_bytes() for s in self.layers.values())


class Hub:
    def __init__(self, text_config):
        project_root()
        from hybrid_attn.core import HybridConfig

        self.mode = _env("HFA_MODE", "ours")
        self.use = _env("HFA_USE", "ours")
        self.native_body = _env("HFA_NATIVE_BODY", "0") == "1"
        if self.mode in ("native", "shadow") and not self.native_body:
            raise ValueError("HFA_MODE=native/shadow needs HFA_NATIVE_BODY=1")
        self.block = int(text_config.indexer_compress_ratio)
        self.layer_ids = [i for i, t in enumerate(text_config.layer_types) if t != "linear_attention"]
        self.student_path, self.ft_path = _env("HFA_STUDENT_CKPT"), _env("HFA_FT_CKPT")
        self.student = self.latent = None
        self.info: dict = {}
        k_raw_ck = None
        if self.student_path:
            ck = load_ckpt(self.student_path)
            self.student = {i: {k: v for k, v in ck["student"][i].items() if not k.startswith("orig.indexer.")}
                            for i in self.layer_ids}
            k_raw_ck = (ck.get("args") or {}).get("k_raw")
            if ck.get("latent") is not None and _env("HFA_LATENT", "auto") == "auto":
                self.latent = latent_maps(ck["latent"], self.layer_ids)
                self.info["latent_rank"] = int(ck["latent"][self.layer_ids[0]]["E"].shape[-1])
            self.info["student"] = {"path": self.student_path, "k_raw": k_raw_ck,
                                    "keys": sorted(self.student[self.layer_ids[0]])}
            del ck
        top = int(_env("HFA_TOP_BLOCKS", int(text_config.indexer_budget) // self.block))
        if self.student is not None:
            k_raw, window, sink = (64 if k_raw_ck is None else int(k_raw_ck)), 128, 4
        else:
            k_raw, window, sink = top, 0, 0
        self.cfg = HybridConfig(block=self.block, top_blocks=top, k_raw=int(_env("HFA_K_RAW", k_raw)),
                                window=int(_env("HFA_WINDOW", window)), sink=int(_env("HFA_SINK", sink)))
        self.hybrid = self.cfg.k_raw < self.cfg.top_blocks
        if self.hybrid and self.student is None:
            log.warning("hybrid config without HFA_STUDENT_CKPT: compressed entries are plain block means")
        self.kernel_name = _env("HFA_KERNEL", "auto")
        self.backend = None
        self.launcher = None
        self.ptx = None
        self.fast_one = _env("HFA_FAST_ONE", "1") == "1"
        self.sort_lists = _env("HFA_SORT", "1") == "1"
        self.select_bytes = int(float(_env("HFA_SELECT_GB", "8")) * 2 ** 30)
        self.reqs: dict[str, ReqState] = {}
        self.batch = None           # [(req_id, a, b, pos0)] of the engine step being run; None: no requests
        self.params: dict = {}      # layer index -> LayerParams
        self.shadow_acc: dict = {}  # layer index -> device tensor [sum rel, max rel, count]
        self.stats = {"steps": 0, "tokens": 0, "opened": 0, "closed": 0, "dummy_calls": 0}
        self.timing = None          # set to {} to time the break (synchronises CUDA)
        self.host_time = None       # set to [0.0, 0] to accumulate host seconds / calls of the break (no sync)
        self.out_fp32 = _env("HFA_OUT_FP32", "1") == "1"
        self.fast_launch = _env("HFA_FAST_LAUNCH", "1") == "1"
        self.use_fused = _env("HFA_FUSED", "1") == "1"
        self.fused = None
        self.graph_kernels = self.use_fused and _env("HFA_GRAPH_KERNELS", "1") == "1"
        self.latent_kernel_max = int(_env("HFA_LATENT_KERNEL_MAX", "64"))
        # host tier of the raw K / V: (device window in tokens, slack) or None
        self.raw_tier = ((int(_env("HFA_RAW_WINDOW", "4096")), int(_env("HFA_RAW_SLACK", "2048")))
                         if _env("HFA_RAW_TIER", "device") == "host" else None)
        self.tier_peak = {"host_bytes": 0, "device_bytes": 0}
        self.topk = _env("HFA_TOPK", "auto")          # resolved with the device (ensure_backend)
        self.reuse = _env("HFA_REUSE", "0") == "1"
        self.kept: ReqState | None = None      # HFA_REUSE: the caches of the last finished request
        self.coarse = None          # two-stage selection: layer index -> {"G", "u", "A", "budget"} (cpu tensors)
        if _env("HFA_TWO_STAGE", "0") == "1":
            self._load_coarse()
        HUBS.append(self)
        log.info("hfa_native hub: mode=%s use=%s native_body=%s cfg=%s layers=%s info=%s", self.mode, self.use,
                 self.native_body, self.cfg, self.layer_ids, self.info)

    def _load_coarse(self) -> None:
        path = _env("HFA_COARSE_CKPT")
        if not path:
            raise ValueError("HFA_TWO_STAGE=1 needs HFA_COARSE_CKPT (checkpoint of experiments/train_coarse.py)")
        name = _env("HFA_COARSE_VARIANT", "16x1")
        G = int(name.split("x")[0])
        budget = int(_env("HFA_COARSE_BUDGET", "8192"))
        lb = _env("HFA_COARSE_LAYER_BUDGET", COARSE_LAYER_BUDGET)
        layer_budget = {} if lb == "none" else {int(a): int(b) for a, b in (x.split(":") for x in lb.split(",") if x)}
        if not self.hybrid or self.cfg.window < G * self.block:
            # a group holding a candidate block of a query must be complete: window >= G * block tokens
            log.warning("HFA_TWO_STAGE ignored: needs a hybrid config with window >= %d (cfg %s)", G * self.block, self.cfg)
            self.info["two_stage"] = {"enabled": False, "reason": "config"}
            return
        heads = load_ckpt(path)["heads"]
        self.coarse = {}
        for i in self.layer_ids:
            c = layer_budget.get(i, budget)
            if c % G or c < G:
                raise ValueError(f"two-stage budget {c} of layer {i} is not a multiple of the group size {G}")
            self.coarse[i] = {"G": G, "u": heads[i][name + ".u"].float(), "A": heads[i][name + ".A"].float(), "budget": c}
        self.info["two_stage"] = {"enabled": True, "ckpt": path, "variant": name,
                                  "budgets": {i: c["budget"] for i, c in self.coarse.items()}}

    # ---- request lifecycle (model state) ----
    def open(self, req_id: str, prompt_len: int, start: int = 0, tokens=None) -> None:
        """A request enters the engine.  start: the tokens vLLM's prefix cache covers (0 without HFA_REUSE);
        tokens: the token ids the request starts with (HFA_REUSE)."""
        kept, self.kept = self.kept, None       # whatever happens the kept context is used up or freed here
        ids = np.asarray(tokens, dtype=np.int32) if self.reuse and tokens is not None else None
        if start:
            have = kept.rows() if kept is not None else None
            if (have is None or have < start or ids is None or len(ids) < start
                    or not np.array_equal(kept.tokens[:start], ids[:start])):
                raise RuntimeError(
                    f"hfa_native: request {req_id} starts at token {start} but the kept context "
                    f"({'none' if kept is None else f'{have} tokens of {kept.req_id}'}) does not hold that prefix: "
                    "HFA_REUSE=1 needs sched.HfaScheduler and --max-num-seqs 1; without HFA_REUSE run with "
                    "--no-enable-prefix-caching")
            for i, st in kept.layers.items():
                st.rewind(start, self.block, self.coarse[i]["G"] if self.coarse else 0)
                st.hint = max(st.hint, prompt_len + 2048)
            kept.req_id, kept.prompt_len, kept.t_open, kept.tokens = req_id, prompt_len, time.time(), ids
            self.reqs[req_id] = kept
            self.stats["reused"] = self.stats.get("reused", 0) + 1
            self.stats["reused_tokens"] = self.stats.get("reused_tokens", 0) + start
            self.stats["last_start"] = start
        else:
            del kept                            # freed before the new request allocates
            r = self.reqs[req_id] = ReqState(req_id, self.layer_ids, prompt_len, self.raw_tier, self.block)
            r.tokens = ids
            self.stats["last_start"] = 0
        self.stats["opened"] += 1

    def close(self, req_id: str, tail=None) -> None:
        """The request leaves the engine.  tail(a, b) -> the token ids [a, b) of the request (HFA_REUSE: those
        behind the ids given to `open`, i.e. the generated tokens that were fed back)."""
        r = self.reqs.pop(req_id, None)
        if r is not None:
            if self.reuse:
                n, ids = r.rows(), r.tokens
                if n and ids is not None and len(ids) < n and tail is not None:
                    ids = np.concatenate([ids, np.asarray(tail(len(ids), n), dtype=np.int32)])
                if n and ids is not None and len(ids) >= n:
                    r.tokens = ids[:n].copy()
                    self.kept = r               # replaces (frees) the context kept before
            self.stats["closed"] += 1
            self.tier_peak["host_bytes"] = max(self.tier_peak["host_bytes"], r.host_bytes())
            self.tier_peak["device_bytes"] = max(self.tier_peak["device_bytes"], r.nbytes())
            if self.raw_tier:
                agg = self.stats.setdefault("tier", {})
                for st in r.layers.values():
                    for k, v in st.tier.stats.items():
                        agg[k] = max(agg.get(k, 0), v) if k == "max_table" else agg.get(k, 0) + v

    def set_batch(self, batch) -> None:
        self.batch = batch
        if batch is not None:
            self.stats["steps"] += 1
            self.stats["tokens"] += sum(b - a for _, a, b, _ in batch)

    def ensure_backend(self, device) -> None:
        if self.backend is None and self.kernel_name != "torch":
            self.backend, self.kernel_name = load_backend(self.kernel_name, device)
            log.info("hfa_native kernel: %s", self.kernel_name)

    def describe(self) -> dict:
        d = {"mode": self.mode, "use": self.use, "cfg": vars(self.cfg), "kernel": self.kernel_name,
             "stats": dict(self.stats), "info": self.info, "live_requests": len(self.reqs),
             "state_bytes": sum(r.nbytes() for r in self.reqs.values()),
             "host_bytes": sum(r.host_bytes() for r in self.reqs.values()), "raw_tier": self.raw_tier,
             "closed_peak": dict(self.tier_peak)}
        if self.reuse:
            k = self.kept
            d["reuse"] = {"kept_tokens": k.rows() if k is not None else 0, "kept_bytes": k.nbytes() if k is not None else 0,
                          "kept_host_bytes": k.host_bytes() if k is not None else 0}
        if self.ptx is not None:
            d["ptx"] = dict(self.ptx.stats, decode=self.ptx.decode, so=self.ptx.path)
        if self.params:
            agg: dict = {}
            for p in self.params.values():
                for k, v in p.stats.items():
                    agg[k] = agg.get(k, 0) + v
            d["layer_stats"] = agg
        if self.shadow_acc:
            sh = {}
            for i, acc in sorted(self.shadow_acc.items()):
                s, mx, n = acc.tolist()
                sh[i] = {"mean_rel": s / max(n, 1), "max_rel": mx, "queries": int(n)}
            d["shadow"] = sh
        return d
