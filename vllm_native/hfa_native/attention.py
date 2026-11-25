"""The QSA layer of vLLM's native Qwen4Exp with the attention itself replaced by ours.

`HfaQSAAttention` subclasses vllm/models/qwen4_exp/nvidia/qsa.py `Qwen4ExpQSAAttention`:

  in the graph (fixed shapes, captured)     the fused q/k/v/indexer GEMM (`qkv_proj`), vLLM's fused QK RMSNorm +
                                            RoPE + gate split (`_project_qkv_gate`), the MLA latent on K / V, the
                                            index queries (norm + RoPE), the compressor logits, the output gate,
                                            `o_proj`.  The small pieces are one CUDA kernel each (fused.py:
                                            hfa_latent_kv, hfa_index_q, hfa_gate), launched on the capturing
                                            stream and so recorded into the graph; chains of torch ops otherwise
  at a host-side break (`_hfa_run`)         per request of the batch: rows into our cache, block keys / compressed
                                            entries of completed blocks, block selection, list, kernel launch.
                                            One token of a request: fused.attend_one (three or four launches +
                                            the attention kernel); several tokens (prefill): cache.attend

The break is `seggraph.host_break`: a cut of the FULL decode graph, a vLLM breakable break in PIECEWISE graphs, a
plain call in eager batches.  Which requests the rows belong to comes from `Hub.batch` (set by the model state
before every forward; None for capture / warm-up / profiling runs, which get zeros).

With HFA_NATIVE_BODY=1 the same break can also run vLLM's own body (`Qwen4ExpQSAAttention._run_qsa`: fused
prepare + indexer + QSA kernel on the paged caches) for the A/B measurements, see hub.py.
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from vllm.forward_context import get_forward_context, is_forward_context_available, override_forward_context
from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention

from . import cache as C
from . import fused as FZ
from .hub import Hub
from .seggraph import current as seggraph_current
from .seggraph import host_break

_NATIVE_BODY = Qwen4ExpQSAAttention._run_qsa.__wrapped__      # the function under eager_break_during_capture


class HfaQSAAttention(Qwen4ExpQSAAttention):
    hfa_hub: Hub | None = None

    def hfa_setup(self, hub: Hub, layer_idx: int) -> None:
        object.__setattr__(self, "hfa_hub", hub)
        self.hfa_idx = layer_idx
        self._hfa_ctx: dict = {}              # padded token count -> forward context of the last capture
        self._hfa_lat = None
        self._hfa_cw = None
        self._hfa_kw1 = None
        self._hfa_qw1 = None
        if not self.fuse_indexer_projection:
            raise NotImplementedError("hfa_native expects the indexer projection fused into qkv_proj")

    # ---- per-layer constants, built once the weights are loaded ----
    def _hfa_params(self) -> C.LayerParams:
        hub = self.hfa_hub
        P = hub.params.get(self.hfa_idx)
        if P is not None:
            return P
        dev = self.qkv_proj.weight.device
        hub.ensure_backend(dev)
        cmp_bias = overlap_bias = None
        if hub.hybrid:
            import math

            st = hub.student[self.hfa_idx] if hub.student is not None else {}
            cmp_bias = st["cmp_bias"].float().to(dev) if "cmp_bias" in st else torch.full(
                (self.num_heads,), math.log(hub.cfg.block), dtype=torch.float32, device=dev)
            overlap_bias = st["compressor.overlap_bias"].float().to(dev) if "compressor.overlap_bias" in st else \
                torch.full((2, self.num_kv_heads), float(hub.cfg.overlap_init), dtype=torch.float32, device=dev)
        fz = self._hfa_fused(dev) if hub.backend is not None else None
        if hub.topk == "auto":
            hub.topk = "radix" if fz is not None else "torch"
        ix = self.indexer
        P = C.LayerParams(
            cfg=hub.cfg, n_heads=self.num_heads, n_kv=self.num_kv_heads, head_dim=self.head_dim,
            scaling=float(self.scaling), k_ln_weight=ix.k_layernorm.weight.detach(),
            k_ln_eps=float(ix.k_layernorm.variance_epsilon), cos_sin_cache=self.rotary_emb.cos_sin_cache,
            cmp_bias=cmp_bias, overlap_bias=overlap_bias, backend=hub.backend,
            store_dtype=torch.bfloat16, select_bytes=hub.select_bytes, sort_lists=hub.sort_lists,
            fast_one=hub.fast_one, topk=hub.topk, fused=fz)
        if hub.kernel_name in ("nv", "ptx") and hub.fast_launch and hub.out_fp32 and not hub.native_body:
            if hub.launcher is None:
                from .nv_launch import NvLauncher

                hub.launcher = NvLauncher(self.num_heads, self.num_kv_heads, self.head_dim, dev)
            P.launcher = hub.launcher
        if hub.kernel_name == "ptx":
            if hub.ptx is None:
                from .ptx_launch import PtxLauncher

                hub.ptx = PtxLauncher(self.num_heads, self.num_kv_heads, self.head_dim, dev)
            P.ptx = hub.ptx
        if hub.coarse is not None:             # two-stage selection of the prefill calls (HFA_TWO_STAGE)
            co = hub.coarse[self.hfa_idx]
            P.coarse = {"G": co["G"], "budget": co["budget"], "u": co["u"].to(dev).contiguous(),
                        "A": co["A"].to(dev).contiguous()}
        hub.params[self.hfa_idx] = P
        return P

    def _hfa_fused(self, dev):
        """The compiled CUDA kernels of fused.py (one set per model), or None."""
        hub = self.hfa_hub
        if hub.use_fused and hub.fused is None and dev.type == "cuda":
            try:
                hub.fused = FZ.Fused(dev)
            except Exception as e:  # noqa: BLE001  (no NVRTC / cuda.core: the torch path does the same)
                hub.use_fused = False
                hub.info["fused_error"] = repr(e)[:500]
        return hub.fused

    def _hfa_graph_consts(self, dev):
        """Tensors the captured part reads: MLA latent map and compressor projection of this layer."""
        hub = self.hfa_hub
        if hub.latent is not None and self._hfa_lat is None:
            self._hfa_lat = hub.latent[self.hfa_idx].float().to(dev)
        if hub.hybrid and self._hfa_cw is None:
            st = hub.student[self.hfa_idx] if hub.student is not None else {}
            w = st.get("compressor.proj.weight")
            if w is None:                      # untrained compressor: zero logits = block mean
                w = torch.zeros(4 * self.num_kv_heads, self.hidden_size)
            self._hfa_cw = w.to(dev, torch.bfloat16)
        return self._hfa_lat, self._hfa_cw

    def _hfa_latent_torch(self, qkv, positions, lat):
        """MLA latent in torch ops: [RMSNorm(k) | v] -> [k | v] P, then RoPE on k (long batches; see
        fused.latent_kv for the kernel that does the same for decode batches)."""
        T = qkv.shape[0]
        hkv, D = self.num_kv_heads, self.head_dim
        _, k, v = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
        k = C.rms_norm(k.reshape(T, hkv, D), self.k_norm.weight, self.k_norm.variance_epsilon)
        z = torch.einsum("thd,hde->the", torch.cat([k, v.reshape(T, hkv, D)], -1).float(), lat)
        k2, v2 = z[..., :D].to(qkv.dtype), z[..., D:].to(qkv.dtype)
        return C.rope_neox(k2, self._hfa_cos_sin(positions)), v2

    def _hfa_cos_sin(self, positions):
        """[cos | sin] rows (T, 1, R) of the tokens.  Text only: the three MRoPE axes carry the same position, so
        the interleaved MRoPE table is the plain one.  The module's table is read as it is (the fused kernels of
        the other layers read the same tensor; `_match_cos_sin_cache_dtype` would replace it)."""
        pos = positions[0] if positions.ndim == 2 else positions
        return self.rotary_emb.cos_sin_cache[pos][:, None, :]

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        hub = self.hfa_hub
        if hub is None or hub.mode == "off":
            return super().forward(positions, hidden_states)
        T = hidden_states.shape[0]
        H, hkv, D = self.num_heads, self.num_kv_heads, self.head_dim
        ix = self.indexer
        lat, cw = self._hfa_graph_consts(hidden_states.device)
        # the kernels of fused.py for the small fixed-shape pieces of the captured part: a launch through
        # cuda.core on the capturing stream is recorded into the CUDA graph like any other
        Fz = self._hfa_fused(hidden_states.device) if hub.graph_kernels else None
        cs32 = FZ.f32_table(self.rotary_emb.cos_sin_cache) if Fz is not None else None
        qkv, _ = self.qkv_proj(hidden_states)
        qkv, projected_qk = qkv.split([2 * self.q_size + 2 * self.kv_size, self.index_qk_size], dim=-1)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)      # vLLM's fused QK-norm + RoPE + gate split
        if lat is not None:
            kv = None
            if Fz is not None and T <= hub.latent_kernel_max:
                if self._hfa_kw1 is None:
                    self._hfa_kw1 = (1.0 + self.k_norm.weight.detach().float()).contiguous()
                _, kraw, vraw = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
                kv = FZ.latent_kv(Fz, kraw, vraw, positions, self._hfa_kw1, float(self.k_norm.variance_epsilon), lat,
                                  cs32, hkv, D)
            k, v = kv if kv is not None else self._hfa_latent_torch(qkv, positions, lat)
        q = q.reshape(T, H, D)
        k = k.reshape(T, hkv, D)
        v = v.reshape(T, hkv, D)
        hi, d = ix.index_n_heads, ix.index_head_dim
        pq, key = projected_qk.split([hi * d, ix.index_kv_heads * d], dim=-1)
        qi = None
        if Fz is not None:
            if self._hfa_qw1 is None:
                self._hfa_qw1 = (1.0 + ix.q_layernorm.weight.detach().float()).contiguous()
            qi = FZ.index_q(Fz, pq, positions, self._hfa_qw1, float(ix.q_layernorm.variance_epsilon), cs32, hi, d)
        if qi is None:
            qi = C.rms_norm(pq.reshape(T, hi, d), ix.q_layernorm.weight, ix.q_layernorm.variance_epsilon)
            qi = C.rope_neox(qi, self._hfa_cos_sin(positions)).float()
        clg = F.linear(hidden_states, cw).float() if cw is not None else None
        # pure-ours build: the kernel's fp32 output is gated in fp32 and rounded once (as a kernel that gates
        # inside would); with the native body in the build the buffer is the bf16 one that body writes
        fp32 = not hub.native_body and hub.out_fp32
        out = qkv.new_empty(T, H, D, dtype=torch.float32) if fp32 else qkv.new_empty(T, H, D)
        if hub.native_body and seggraph_current() is not None and is_forward_context_available():
            # FULL capture: its metadata buffers are what a replay of the native body reads.  Appended, never
            # replaced: dropping a forward context here would free its pinned host tensors inside the capture
            # (the host allocator then records an event into the graph and fails on its next allocation).
            self._hfa_ctx.setdefault(T, []).append(get_forward_context())
        self._hfa_run(q, k, v, qi, key, clg, out, gate, projected_qk, positions, qkv)
        if not hub.native_body:
            gated = FZ.gate_out(Fz, out, gate) if fp32 and Fz is not None else None
            if gated is not None:
                out = gated
            elif fp32:
                out = (out * torch.sigmoid(gate.view(T, H, D).float())).to(qkv.dtype)
            else:
                out = out * torch.sigmoid(gate.view(T, H, D))
        output, _ = self.o_proj(out.view(T, -1))
        return output

    def _hfa_native(self, projected_qk, positions, q, k, v, gate, qkv, out) -> None:
        T = out.shape[0]
        if self.use_fused_qsa_prepare:
            args = (projected_qk, positions, None, None, None, out, None, qkv)
        else:
            args = (projected_qk, positions, q, k, v, out, gate, qkv)
        if is_forward_context_available():
            _NATIVE_BODY(self, *args)
        else:                                  # FULL graph replay: the metadata buffers of the capture
            with override_forward_context(self._hfa_ctx[T][-1]):
                _NATIVE_BODY(self, *args)

    @host_break
    def _hfa_run(self, q, k, v, qi, key, clg, out, gate, projected_qk, positions, qkv) -> None:
        hub = self.hfa_hub
        batch, mode = hub.batch, hub.mode
        T, H, D = out.shape
        if batch is None:                      # capture / warm-up / profiling: no requests behind the rows
            hub.stats["dummy_calls"] += 1
            out.zero_()
            return
        tm = hub.timing
        if tm is not None:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        ht = hub.host_time
        if ht is not None:
            h0 = time.perf_counter()
        if mode == "native":
            self._hfa_native(projected_qk, positions, q, k, v, gate, qkv, out)
        else:
            P = self._hfa_params()
            end = 0
            fz = P.fused is not None and FZ.usable(P, k, key, qi, clg)
            if "fused_decode" not in hub.info:
                hub.info["fused_decode"] = {"usable": bool(fz), "cos_sin_dtype": str(P.cos_sin_cache.dtype),
                                            "topk": P.topk, "launcher": P.launcher is not None}
            for rid, a, b, p0 in batch:
                st = hub.reqs[rid].layers[self.hfa_idx]
                if st.n != p0:
                    raise RuntimeError(f"hfa_native: request {rid} layer {self.hfa_idx}: engine is at position "
                                       f"{p0}, our cache holds {st.n} tokens (prefix caching must be off)")
                if fz and b - a == 1:
                    FZ.attend_one(P, st, q, k, v, qi, key, clg, out, a)
                else:
                    C.attend(P, st, q[a:b], k[a:b], v[a:b], qi[a:b], key[a:b], None if clg is None else clg[a:b],
                             out[a:b])
                end = max(end, b)
            if end < T:
                out[end:].zero_()
            if hub.native_body:                # the graph does not gate in this build
                out.mul_(torch.sigmoid(gate.view(T, H, D)))
            if mode == "shadow":
                ref = torch.empty_like(out)
                self._hfa_native(projected_qk, positions, q, k, v, gate, qkv, ref)
                rel = (out[:end].float() - ref[:end].float()).norm(dim=-1) / ref[:end].float().norm(dim=-1).clamp_min(1e-6)
                acc = hub.shadow_acc.get(self.hfa_idx)
                if acc is None:
                    acc = hub.shadow_acc[self.hfa_idx] = torch.zeros(3, dtype=torch.float64, device=out.device)
                acc[0] += rel.sum()
                acc[1] = torch.maximum(acc[1], rel.max())
                acc[2] += rel.numel()
                if hub.use == "native":
                    out.copy_(ref)
        if ht is not None:
            ht[0] += time.perf_counter() - h0
            ht[1] += 1
        if tm is not None:
            torch.cuda.synchronize()
            tm[self.hfa_idx] = tm.get(self.hfa_idx, 0.0) + time.perf_counter() - t0
            tm["calls"] = tm.get("calls", 0) + 1
