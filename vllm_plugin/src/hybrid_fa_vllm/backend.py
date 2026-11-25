"""Building the model the sessions run on: the stock transformers Qwen4Exp text model with `AppendAttention` in the
QSA layers.

  flashnext   Qwen3.8-Flash-Next through flashnext.loader.load (NVFP4 experts dequantised on demand, n-gram table
              from disk), then the hybrid layers; with `student_ckpt` the trained student parameters are loaded the
              way experiments/decode_check.py does it (fp32 copies of the attention modules, shared stock indexer)
  tiny        a small random Qwen4Exp text model with the same layer kinds (GDN, QSA + indexer, MoE, PLE, n-gram)
              for tests on CPU
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import os
from types import SimpleNamespace

import torch

from .config import PluginConfig
from .paths import add_flashnext_to_path, add_project_to_path

log = logging.getLogger("hybrid_fa_vllm")

TINY = dict(vocab_size=300, hidden_size=64, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=4,
            linear_num_value_heads=8, moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=8,
            num_experts_per_tok=2, hc_count=2, hc_lowrank=8, ple_layer_ids=[1, 5], ngram_vocab_size_base=500,
            make_ngram_vocab_size_divisible_by=8, split_ngram_parts=2, heads_per_ngram=2, indexer_n_heads=4,
            indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=32, indexer_compress_ratio=4,
            max_position_embeddings=1 << 20, eos_token_id=1, bos_token_id=0, pad_token_id=2)
TINY_EXTRA = ("seed", "dtype", "device", "init_std")      # keys of cfg.tiny that are not model config fields


class ByteTokenizer:
    """Tokenizer of the tiny model: ids 0..2 = bos / eos / pad, 3 + b = byte b."""
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b + 3 for b in text.encode("utf-8")]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return bytes(i - 3 for i in ids if 3 <= i < 259).decode("utf-8", errors="replace")

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True, **kw):
        text = "".join(f"<{m['role']}>{m['content']}\n" for m in messages) + ("<assistant>" if add_generation_prompt else "")
        return self.encode(text) if tokenize else text


@contextlib.contextmanager
def neutral_torch_defaults():
    """vLLM builds models under `torch.device(target)` and a default dtype of the model's dtype; the loaders here
    create CPU / float32 tensors without saying so (and call .numpy() on them)."""
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        with torch.device("cpu"):
            yield
    finally:
        torch.set_default_dtype(dtype)


class ChunkedBlob:
    """Packed experts of one layer in page-locked host memory without the allocator's round-up.

    flashnext.loader pins one [E, bytes] tensor per layer; torch's pinned allocator rounds every request up to a
    power of two, so a 1.42 GiB layer takes 2 GiB of RAM (14 GiB lost over 24 layers).  Here the rows sit in chunks
    whose allocation is exactly a power of two, each holding as many experts as fit.  Only what QuantExperts does
    with a host blob is provided: `.device`, `blob[e]` (one expert, a pinned row) and `numel()`."""

    def __init__(self, blob: torch.Tensor, chunk_bytes: int = 1 << 29):
        E, row = blob.shape
        self.shape, self.device, self.dtype = blob.shape, torch.device("cpu"), blob.dtype
        self.per = max(1, chunk_bytes // row)
        self.chunks = []
        for a in range(0, E, self.per):
            n = min(self.per, E - a)
            size = 1 << (n * row - 1).bit_length()
            flat = torch.empty(size, dtype=blob.dtype, pin_memory=True)
            c = flat[:n * row].view(n, row)
            c.copy_(blob[a:a + n])
            self.chunks.append(c)

    def __getitem__(self, e):
        e = int(e)
        return self.chunks[e // self.per][e % self.per]

    def numel(self) -> int:
        return self.shape[0] * self.shape[1]

    def is_pinned(self) -> bool:
        return True


@contextlib.contextmanager
def exact_expert_pinning(loader, on: bool):
    """While loading: host-side experts go into ChunkedBlob instead of one rounded-up pinned tensor."""
    cls = loader.QuantExperts
    stock = cls.place
    if on:
        def place(self, exec_device, on_gpu: bool):
            if on_gpu:
                return stock(self, exec_device, on_gpu)
            self.gu_s2, self.dn_s2 = self.gu_s2.to(exec_device), self.dn_s2.to(exec_device)
            self.blob = ChunkedBlob(self.blob)
            return self

        cls.place = place
    try:
        yield
    finally:
        cls.place = stock


def latent_maps(lat: dict, layers: list[int]) -> dict:
    """The MLA latent of experiments/distill_latent.py as one map per layer: P [Hkv, 2D, 2D] with
    [k | v] -> [k | v] P (encoder E, decoder D, per-dimension scale sc; rank = E.shape[-1]).  Same expression as
    experiments/hybrid_eval.py."""
    out = {}
    for i in layers:
        E, Dm, sc = lat[i]["E"].float(), lat[i]["D"].float(), lat[i]["sc"].float()
        out[i] = (E @ Dm) / sc[:, :, None] * sc[:, None, :]
    return out


def _tail(path: str) -> str:
    """run directory / file name: what identifies a checkpoint on any machine (with its size and mtime)."""
    return "/".join(os.path.abspath(path).split(os.sep)[-2:])


def load_ft(model, path: str) -> dict:
    """Fine-tuned dense weights ({"params": {name: fp32}}) into the model, as experiments/hybrid_eval.py --ft."""
    ft = torch.load(path, map_location="cpu")
    named = dict(model.named_parameters())
    moved = 0.0
    with torch.no_grad():
        for n, v in ft["params"].items():
            new = v.to(named[n])
            moved = max(moved, float((new.float() - named[n].float()).abs().max()))
            named[n].copy_(new)
    st = os.stat(path)
    return {"path": os.path.abspath(path), "name": _tail(path), "size": st.st_size, "mtime": int(st.st_mtime),
            "step": ft.get("step"),
            "tensors": len(ft["params"]), "max_abs_dw": moved}


def _install(lm, cfg: PluginConfig, backend, student: dict | None, latent: dict | None = None):
    add_project_to_path()
    from .attention import AppendAttention

    hyb = cfg.hybrid()
    done = []
    for i, layer in enumerate(lm.layers):
        if not hasattr(layer, "self_attn"):
            continue
        stock = layer.self_attn
        lat = None if latent is None else latent[i].to(stock.k_proj.weight.device)     # layers may sit on several cards
        kw = dict(backend=backend, append_min_blocks=cfg.append_min_blocks, latent=lat,
                  raw_tier=cfg.raw_tier, raw_window=cfg.raw_window, raw_capacity=cfg.raw_capacity, query_chunk=cfg.query_chunk)
        if student is None:
            mod = AppendAttention(stock, hyb, **kw)
        else:
            # as experiments/decode_check.py: an fp32 copy of the attention module holds the student projections,
            # the stock (bf16) indexer is shared
            ix = stock.indexer
            del stock.indexer
            own = copy.deepcopy(stock).float()
            stock.indexer = ix
            own.indexer = ix
            mod = AppendAttention(own, hyb, **kw)
            mod.compressor.float()
            mod.cmp_bias.data = mod.cmp_bias.data.float()
            missing, unexpected = mod.load_state_dict(student[i], strict=False)
            bad = [k for k in missing if not k.startswith("orig.indexer.")]
            if unexpected or bad:
                raise RuntimeError(f"student checkpoint does not fit layer {i}: missing {bad}, unexpected {unexpected}")
        mod.select_bytes = int(float(cfg.select_gb) * 2 ** 30)
        layer.self_attn = mod.eval()
        done.append(i)
    return done


def _fingerprint(parts: dict) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:24]


def build_tiny(cfg: PluginConfig):
    from transformers import Qwen4ExpTextConfig
    import transformers.models.qwen4_exp.modeling_qwen4_exp as M

    opts = dict(cfg.tiny)
    seed, dtype = int(opts.pop("seed", 0)), getattr(torch, opts.pop("dtype", "float32"))
    device, std = torch.device(opts.pop("device", "cpu")), float(opts.pop("init_std", 0.3))
    mcfg = {**TINY, **opts}
    with neutral_torch_defaults():
        gen = torch.random.get_rng_state()
        torch.manual_seed(seed)
        model = M.Qwen4ExpForCausalLM(Qwen4ExpTextConfig(**mcfg)).eval()
        lm = model.model
        from . import kernels

        kname = "torch" if cfg.kernel == "auto" else cfg.kernel
        qsa = _install(lm, cfg, kernels.load_backend(kname, cfg), None)
        for i in qsa:      # a compressor that depends on the content, so that the compressed path is not trivial
            torch.nn.init.normal_(lm.layers[i].self_attn.compressor.proj.weight, std=std)
        torch.random.set_rng_state(gen)
    model.to(device=device, dtype=dtype)
    wrap = SimpleNamespace(model=SimpleNamespace(language_model=lm), lm_head=model.lm_head)
    info = {"backend": "tiny", "config": mcfg, "seed": seed, "dtype": str(dtype), "init_std": std}
    return wrap, ByteTokenizer(), info, kname


def build_flashnext(cfg: PluginConfig):
    add_flashnext_to_path()
    add_project_to_path()
    with neutral_torch_defaults():
        import transformers.models.qwen4_exp.modeling_qwen4_exp as M
        from flashnext import loader

        lkw = {} if cfg.reserve_gb is None else {"reserve_gb": tuple(cfg.reserve_gb)}
        with exact_expert_pinning(loader, cfg.expert_pin == "exact"):
            model, tok, linfo = loader.load(gpus=tuple(cfg.gpus), **lkw)
        if cfg.gdn_fp32 and not getattr(M.torch_chunk_gated_delta_rule, "_hybrid_fa_fp32", False):
            stock = M.torch_chunk_gated_delta_rule

            def fp32_delta(q, k, v, g, beta, **kw):
                o, st = stock(q.float(), k.float(), v.float(), g=g.float(), beta=beta.float(), **kw)
                return o.to(q.dtype), st

            fp32_delta._hybrid_fa_fp32 = True
            M.torch_chunk_gated_delta_rule = fp32_delta
        lm = model.model.language_model
        dev = model.get_input_embeddings().weight.device
        from . import kernels

        kname = kernels.resolve(cfg, dev)
        backend = kernels.load_backend(kname, cfg)
        finfo = load_ft(model, os.path.expanduser(cfg.ft_ckpt)) if cfg.ft_ckpt else None
        if finfo:
            log.info("fine-tuned dense weights: %s", finfo)
        student, sinfo, latent = None, None, None
        qsa_ids = [i for i, l in enumerate(lm.layers) if hasattr(l, "self_attn")]
        if cfg.student_ckpt:
            path = os.path.expanduser(cfg.student_ckpt)
            ck = torch.load(path, map_location=dev)
            student = ck["student"]
            st = os.stat(path)
            sinfo = {"path": os.path.abspath(path), "name": _tail(path), "size": st.st_size, "mtime": int(st.st_mtime)}
            k_raw = (ck.get("args") or {}).get("k_raw")
            if k_raw is not None and k_raw != cfg.k_raw:
                if cfg.k_raw_explicit:
                    log.warning("student checkpoint was trained with k_raw=%s, the server runs k_raw=%s", k_raw, cfg.k_raw)
                else:
                    cfg.k_raw = int(k_raw)
            if ck.get("latent") is not None and cfg.latent == "auto":
                latent = latent_maps(ck["latent"], qsa_ids)
                sinfo["latent_rank"] = int(ck["latent"][qsa_ids[0]]["E"].shape[-1])
            del ck
        elif not cfg.is_plain_qsa:
            log.warning("hybrid attention (k_raw=%d < top_blocks=%d) without student_ckpt: the compressed entries "
                        "come from an untrained compressor (block means)", cfg.k_raw, cfg.top_blocks)
        qsa = _install(lm, cfg, backend, student, latent)
        log.info("hybrid layers %s, kernel=%s", qsa, kname)
    try:
        snap = os.path.basename(loader.snapshot_dir())
    except Exception:  # noqa: BLE001
        snap = None
    info = {"backend": "flashnext", "snapshot": snap, "student": sinfo, "ft": finfo, "gdn_fp32": cfg.gdn_fp32,
            "loader": {k: v for k, v in (linfo or {}).items() if isinstance(v, (int, float, str, bool))}
            if isinstance(linfo, dict) else None}
    return model, tok, info, kname


def build(cfg: PluginConfig):
    """-> (model with .model.language_model and .lm_head, tokenizer or None, info dict, kernel name, fingerprint).
    The fingerprint covers what a stored state depends on; the kernel is not part of it (bf16 state either way on
    the real model), so a context written on one kernel can be read on another."""
    model, tok, info, kernel = build_tiny(cfg) if cfg.backend == "tiny" else build_flashnext(cfg)
    ident = {k: v for k, v in info.items() if k != "loader"}
    for key in ("ft", "student"):                      # the same checkpoint files under another root are the same model
        if ident.get(key):
            ident[key] = {k: v for k, v in ident[key].items() if k not in ("max_abs_dw", "path")}
    fp = _fingerprint({"model": ident, "attention": cfg.attention_key()})
    return model, tok, info, kernel, fp
