"""Plugin configuration.

Sources, later ones win:  defaults  <  JSON file named by HYBRID_FA_CONFIG  <  environment HYBRID_FA_<FIELD>
(upper case, e.g. HYBRID_FA_K_RAW=64, HYBRID_FA_CACHE_DIR=/scratch/ctx)  <  keyword overrides of `load_config`.

Attention (what one query reads; see hybrid_attn/core.py):
  block        tokens per indexer block / compressed entry (4 for Qwen3.8-Flash-Next)
  top_blocks   K_B, blocks selected per query by the indexer
  budget       the same limit in tokens (the model's `indexer_budget`); if set, top_blocks = budget // block
  k_raw        of the selected blocks, how many are read as raw tokens; the other top_blocks - k_raw are read as one
               compressed entry each.  k_raw == top_blocks with window = sink = 0 is plain QSA (no student needed)
  window       recent raw tokens, sink: raw tokens at the start of the sequence

Model:
  backend      "flashnext": flashnext.loader.load (FLASHNEXT_DIR) + the hybrid layers of this project
               "tiny": a small randomly initialised Qwen4Exp text model (tests, CPU)
  student_ckpt checkpoint with the trained compressor / compressed-entry bias / student projections
               (the `student` dict written by experiments/distill_*.py); without it a hybrid config runs on the
               untrained compressor (block mean), which is only good for plumbing tests
  kernel       "nv": B200 CuTe kernels (kernels/nv), "torch": gathered attention in torch, "auto": nv on sm_100
  kernel_warmup  compile all kernels at start (cached in kernel_cache_dir) instead of at the first launch

Host tier (the long-context setting for cards that cannot hold the raw K / V; see rawstore.py):
  raw_tier     "device": all state on the device (B200).  "host": the raw K / V of the context in host memory,
               compressed entries, block index keys and GDN state on the device; batch size 1
  raw_window   host tier: recent tokens whose raw rows are also kept on the device (the near part of every list
               and the piece being appended never go through the host); at least the piece appended last
  raw_capacity host tier: rows reserved per table (address space only; memory is committed as rows are written);
               None = 2^21 tokens
  query_chunk  host tier: queries per launch on a temporary table (multiple of 1024); the table holds the union
               of the rows these queries read, at most query_chunk * (raw slots per query) rows
  select_gb    device memory one block-selection chunk may take (queries x blocks x index heads, fp32); at 1M
               tokens 1024 queries need ~7 GiB, so small cards select in smaller chunks
  reserve_gb   flashnext loader: GiB per GPU kept free of packed experts (for the state on the device and the
               activations of a prefill piece); None = the loader's default (4, 3)
  expert_pin   experts the loader leaves in host memory: "exact" = page-locked in power-of-two chunks (no
               allocator round-up: 1.42 instead of 2 GiB per layer), "loader" = as flashnext.loader pins them
  hidden_keep_max  vLLM path: prompts longer than this many tokens return the hidden state of the last token
               only (tokens x hidden would not fit next to the model); prompt logprobs are not available for them

Context cache:
  max_sessions       sequences whose state is kept on the device between requests (in use + idle)
  prefill_chunk      tokens per forward when a context is filled (multiple of block)
  mark_prompt_end    keep a rewind point at the end of every prompt
  max_marks          rewind points kept per session (newest win).  One costs the constant-size state of the model
                     (GDN recurrent states, conv tails, QSA tails): ~0.12 GB on Qwen3.8-Flash-Next, independent of
                     the context length
  cache_dir          directory of snapshots on disk; None = no disk tier
  persist            "off" | "prompt": write a snapshot after a prompt of >= persist_min_tokens new tokens was filled
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any

ENV_PREFIX = "HYBRID_FA_"


@dataclass
class PluginConfig:
    # attention
    block: int = 4
    top_blocks: int = 512
    budget: int | None = None
    k_raw: int | None = None       # None: the student checkpoint's k_raw, else 64
    window: int = 128
    sink: int = 4
    overlap: bool = True
    # model
    backend: str = "flashnext"
    ft_ckpt: str | None = None
    student_ckpt: str | None = None
    latent: str = "auto"
    gpus: tuple[int, ...] = (0,)
    kernel: str = "auto"
    kernel_warmup: bool = True
    kernel_cache_dir: str | None = None
    gdn_fp32: bool = True          # chunked delta rule in fp32, as experiments/decode_check.py runs it
    append_min_blocks: int = 2     # multi-token path on an existing state from this many complete blocks on
    tiny: dict[str, Any] = field(default_factory=dict)   # overrides of the tiny model's config (backend "tiny")
    # host tier
    raw_tier: str = "device"
    raw_window: int = 4096
    raw_capacity: int | None = None
    query_chunk: int = 4096
    select_gb: float = 8.0
    reserve_gb: tuple[float, ...] | None = None
    expert_pin: str = "exact"
    hidden_keep_max: int = 65536
    # context cache
    max_sessions: int = 2
    prefill_chunk: int = 32768
    mark_prompt_end: bool = True
    max_marks: int = 4
    cache_dir: str | None = None
    persist: str = "off"
    persist_min_tokens: int = 4096

    def __post_init__(self):
        if self.budget is not None:
            if self.budget % self.block:
                raise ValueError(f"budget {self.budget} is not a multiple of block {self.block}")
            self.top_blocks = self.budget // self.block
        self.budget = self.top_blocks * self.block
        self.gpus = tuple(int(g) for g in self.gpus)
        self.k_raw_explicit = self.k_raw is not None
        if self.k_raw is None:
            self.k_raw = min(64, self.top_blocks)
        if not 0 <= self.k_raw <= self.top_blocks:
            raise ValueError(f"k_raw {self.k_raw} must be within [0, top_blocks = {self.top_blocks}]")
        if self.sink % self.block:
            raise ValueError("sink must be a multiple of block")
        if self.prefill_chunk % self.block or self.prefill_chunk <= 0:
            raise ValueError("prefill_chunk must be a positive multiple of block")
        if self.raw_tier not in ("device", "host"):
            raise ValueError(f"raw_tier: {self.raw_tier!r}")
        if self.query_chunk <= 0 or self.query_chunk % 1024:
            raise ValueError("query_chunk must be a positive multiple of 1024")
        if self.reserve_gb is not None:
            self.reserve_gb = tuple(float(x) for x in self.reserve_gb)
        if self.latent not in ("auto", "off"):
            raise ValueError(f"latent: {self.latent!r}")
        if self.kernel not in ("auto", "nv", "sm120", "torch"):
            raise ValueError(f"kernel: {self.kernel!r}")
        if self.backend not in ("flashnext", "tiny"):
            raise ValueError(f"backend: {self.backend!r}")
        if self.persist not in ("off", "prompt"):
            raise ValueError(f"persist: {self.persist!r}")
        if self.max_sessions < 1:
            raise ValueError("max_sessions must be >= 1")

    @property
    def is_plain_qsa(self) -> bool:
        return self.k_raw == self.top_blocks

    def hybrid(self):
        """The HybridConfig of hybrid_attn for these settings."""
        from .paths import add_project_to_path

        add_project_to_path()
        from hybrid_attn import HybridConfig

        return HybridConfig(block=self.block, top_blocks=self.top_blocks, k_raw=self.k_raw, window=self.window,
                            sink=self.sink, overlap=self.overlap)

    def attention_key(self) -> dict:
        """The settings a stored state depends on."""
        return {k: getattr(self, k) for k in ("block", "top_blocks", "k_raw", "window", "sink", "overlap")}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["gpus"] = list(self.gpus)
        d["reserve_gb"] = None if self.reserve_gb is None else list(self.reserve_gb)
        return d


def _parse(name: str, typ: str, raw: str):
    low = raw.strip().lower()
    if "bool" in typ:
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"{ENV_PREFIX}{name.upper()}: not a boolean: {raw!r}")
    if "tuple" in typ:
        if low in ("", "none", "null") and "None" in typ:
            return None
        return tuple((float if "float" in typ else int)(x) for x in raw.replace(",", " ").split())
    if "dict" in typ:
        return json.loads(raw)
    if low in ("", "none", "null") and "None" in typ:
        return None
    if "float" in typ:
        return float(raw)
    if "int" in typ:
        return int(raw)
    return raw


def load_config(env: dict | None = None, **overrides) -> PluginConfig:
    env = os.environ if env is None else env
    values: dict[str, Any] = {}
    path = env.get(ENV_PREFIX + "CONFIG")
    if path:
        with open(path, encoding="utf-8") as fh:
            values.update(json.load(fh))
    known = {f.name: str(f.type) for f in fields(PluginConfig)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"unknown keys in {path}: {sorted(unknown)}")
    for name, typ in known.items():
        raw = env.get(ENV_PREFIX + name.upper())
        if raw is not None:
            values[name] = _parse(name, typ, raw)
    values.update(overrides)
    if values.get("budget") is not None and "top_blocks" in values:
        if values["budget"] != values["top_blocks"] * values.get("block", 4):
            raise ValueError("top_blocks and budget disagree; set one of them")
    return PluginConfig(**values)
