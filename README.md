# hybrid_fa: Hybrid Sparse Attention for Qwen3.8-Flash-Next (500k–1M Context)

Hybrid sparse-attention replacement, custom Blackwell CUDA/PTX kernels (`sm_100` / `sm_120`), length-extension fine-tuning, and a native vLLM integration for serving Qwen3.8-Flash-Next at 512k–1M context with host-RAM KV tiering.

Status as of 26 November 2026. All numbers are measured on one B200 (180 GB) unless stated otherwise.

- **Technical report:** [`report/report.html`](report/report.html)
- **Checkpoints** (distilled hybrid layer, tail fine-tuning, coarse key): https://huggingface.co/Artem0906/Qwen3.8-Flash-Next-hybrid-attention. The repository's `runs/` paths below refer to these files.

## Architecture

The model has 48 layers: 12 sparse-attention (QSA) layers at indices 3, 7, ..., 47 and 36 gated delta-network (GDN) layers, with FP4-packed MoE experts. This project replaces the 12 QSA layers.

- **Hybrid selection.** Stock QSA scores every 4-token block and attends to the 512 best (2048 tokens). The hybrid layer attends to the strongest 64 of those blocks as raw tokens and to the other 448 as one compressed key/value each, plus a 128-token sliding window and 4 sink tokens: about 840 attended entries instead of 2048.
- **MLA latent.** Raw keys and values are stored through a 384-dimensional latent bottleneck.
- **Teacher.** The same layer with 512 raw blocks and no window is plain QSA, and serves as the distillation teacher.
- **Tiered KV cache.** Raw K/V live in host RAM with the most recent tokens on the GPU; compressed entries and block index keys stay on the GPU.

| Part of the QSA state, per 1 048 576 tokens | Size | Where |
| :--- | ---: | :--- |
| Raw K/V (latent form) | 19.3 GB | Host RAM, recent tokens on GPU |
| Compressed K/V | 6.4 GB | GPU |
| Block index keys | 0.8 GB | GPU |

## Key Findings and Quality

- **Distillation (32k → 512k).** Layer-local distillation on 100M tokens at 32 768 (85 min on 4× B200) keeps the student within about 0.01 nat of the teacher at every length up to 524 288.
- **Cause of the retrieval loss past 262k.** Not positional encoding. Attention over the distant prefix causes most of it, and GDN recurrent state adds damage that sits entirely in GDN layers 0–15.
- **Tail fine-tuning at 524k.** A 491 520-token prefix is run once and cached; gradients flow through 32 768-token tails (384 steps, 8× B200, 6.5 h). This fixes long-context retrieval at a cost of about 0.5 points on general benchmarks.
- **W4A4.** The fine-tuning gain survives 4-bit activations on the routed experts without retraining.

### Exact retrieval at 524 288 tokens (codes / flights, of 128)

| Variant | Stock W4A16 | Stock W4A4 | Fine-tuned W4A16 | Fine-tuned W4A4 |
| :--- | :---: | :---: | :---: | :---: |
| Teacher (plain QSA) | 114 / 109 | 112 / 114 | 127 / 127 | 127 / 128 |
| Hybrid, exact selection | 98 / 103 | 105 / 99 | 125 / 125 | 125 / 124 |
| Hybrid, learned coarse key, per-layer budgets | – | 102 / 104 | 124 / 120 | 123 / 117 |

### General benchmarks (thinking disabled)

| Task (items) | Stock | Stock W4A4 | Fine-tuned | Fine-tuned W4A4 |
| :--- | :---: | :---: | :---: | :---: |
| MMLU (2000) | 87.45 | 87.15 | 87.30 | 86.65 |
| ARC (1172) | 97.53 | 97.18 | 96.93 | 96.93 |
| HellaSwag (1000) | 96.30 | 96.20 | 95.70 | 96.00 |
| GSM8K (300) | 97.00 | 96.00 | 95.00 | 95.67 |
| HumanEval (164) | 92.68 | 93.29 | 92.07 | 93.90 |
| Wikitext-2 perplexity | 4.48 | 4.52 | 3.92 | 3.96 |

No accuracy difference between W4A16 and W4A4 is significant on paired items.

## Kernels

| Kernel | Written in | Target | Result |
| :--- | :--- | :--- | :--- |
| `kernels/nv` | NVIDIA CuTe DSL | B200 (`sm_100`) | Forward and backward. Training step of one layer at 32 768: 29 ms against 88 ms from stock QSA |
| `kernels/kernel_v2.cu` | CUDA + inline PTX, rewritten from the CuTe forward | B200 (`sm_100a`) | Forward only. Hybrid forward 10–36 % faster than CuTe (5.66 → 3.74 ms at 32 768; 103.8 → 93.2 ms at 524 288) |
| `kernels/sm120` | CUDA + inline PTX | RTX 5090 (`sm_120`) | Hybrid forward with `mma.sync` + TMA / `mbarrier` (no `tcgen05`). Decode 57 µs per call (5–84× PyTorch), prefill 4.1–6.0M tok/s |
| `kernels/moe` | CUDA | B200, RTX 5090 | Fused FP4 MoE: expert step 32.0 → 4.9 ms per token on B200 |
| `vllm_native/hfa_native/fused.py` | CUDA, compiled with NVRTC at start | B200, RTX 5090 | Scoring, exact top-k, list building, single-query attention. One layer's decode step at 131 072: 311 → 84 µs |

Inside vLLM the PTX rewrite gains about 1 % of hybrid prefill and nothing for plain QSA, because the attention kernel is only about 5 % of prefill time. Block selection dominates: 37 % of prefill at 131 072 and about 75 % of a prefill chunk near 500k.

## Serving

### Native vLLM, decode speed on 1× B200 (tok/s)

| Configuration | Short prompt | 4k | 131k | 524k | Device KV at 524k |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Stock native vLLM | 112.0 | 108.4 | 107.1 | – | – |
| Ours, plain QSA | 109.6 | 100.1 | 97.9 | 91.5 | – |
| Ours, hybrid, all on device | 101.2 | 94.2 | 92.2 | 87.2 | 15.9 GB |
| Ours, hybrid, raw K/V in host RAM | 101.3 | 94.5 | 73.3 | 70.1 | 4.4 GB |
| Eager plugin, hybrid | 13.5 | – | 13 | 13 | – |

Hybrid prefill takes 5.2 s at 131 072 and 36.3 s at 524 288 (stock: 3.7 s at 131 072). The host tier is bitwise equal to the all-on-device path.

### Workstation (2× RTX 5090, 96 GB RAM, 94 GiB usable)

Native vLLM with the hybrid on the workstation, raw K/V in host RAM, against the eager plugin on both cards. One card: card 0 with 54 GiB of experts in host RAM. Two cards: vLLM pipeline parallelism, 32–34 layers on card 0 and the rest resident on card 1 (it sits on a PCIe 3 x1 link, so it never reads weights from host RAM), 29–36 GiB of experts in host RAM.

| Context | One card: prefill s / decode tok/s | Two cards: prefill s / decode tok/s | Plugin: prefill s / decode tok/s |
| :--- | :---: | :---: | :---: |
| Short prompt | – / 16.6–17.0 | – / 27.2–30.3 | – / 9.2 |
| 4 096 | 2.7 / 16.4–16.7 | 1.7 / 26.9 | – |
| 131 072 | 54–57 / 15.6–15.7 | 36–38 / ~24 | 156 / 9.2 |
| 524 288 | 264–287 / 15.4 | 180–189 / ~25 | 872 / 8.8 |
| 1 040 000 | does not fit | 404 / ~23.5 (two-stage selection) | 2254 / 8.6 (1 048 576) |

Two-card decode figures marked ~ are estimated from request times; the others are measured over 512 tokens or from step timestamps. Stock native vLLM on one card decodes at 16.9 tok/s, so speed is set by reading experts from host RAM, not by attention; the second card helps because fewer experts are read from host RAM per token. Memory at the limits: one card at 524 288 is full (29.2 GB, peaks to 32.1 of 32.6 GB, 11.1 GB of host RAM free); two cards at 1 040 000 peak at 28.9 and 31.1 GB with 9.9 GB of host RAM free. Two-stage selection saves 7 % of prefill at 524 288 on one card.

**Expert cache and context reuse (26 November).** Expert use is concentrated (a per-layer LRU cache of 128 of 512 experts serves 85–91 % of routed slots), so `HFA_EXPERT_CACHE=<slots per layer>` keeps such a cache on the card for layers whose experts are in host RAM, maintained by two small CUDA kernels inside the decode graph. `HFA_REUSE=1` with vLLM's prefix caching keeps the last request's context, and a follow-up request that extends it prefills only its tail.

| Workstation, hybrid in native vLLM | Short prompt, tok/s | Decode at 524 288, tok/s | Cold prefill of 524 288, s | Follow-up turn at 524 288, s to first token |
| :--- | :---: | :---: | :---: | :---: |
| One card, no cache | 16.8 | 15.4 | 264–287 | same as cold |
| One card, cache 128 | 62.3 | not run (host RAM) | – | – |
| Two cards, no cache | 27–30 | ~25 | 180–189 | same as cold |
| Two cards, cache 128, reuse | 59.5–65.6 | ~43 | 224–227 | 1.7 |

At 1 040 000 tokens the two-card layout with cache and reuse still runs (cold prefill 427 s, a repeated prompt answers after 1.1 s) but decodes at about 23 tok/s with 4.6 GB of host RAM left, so 524 288 is the practical limit of this machine. Over HTTP (`vllm_native/serve_workstation2.sh`, key-protected, 127.0.0.1): 52 tok/s on a short prompt; with 107 000 tokens of context the first answer starts after 42 s and the follow-up turn after 0.9 s. Low-rank compression of the experts was measured and ruled out (an expert needs about 470 of 640 singular values for 90 % of its energy).

`HFA_PIN_ARENA=1` packs offloaded experts into 2 GiB pinned arenas; without it PyTorch's pinned allocator rounds every expert tensor up to a power of two and 54 GiB of experts take 68.7 GB of host RAM instead of 56.2 GB. `HFA_OFFLOAD_GB_BY_RANK=32,0` with `VLLM_PP_LAYER_PARTITION=34,14` sets the two-card layout.

## Quickstart

Plugin server on the workstation (binds 127.0.0.1, every endpoint needs the key):

```bash
API_KEY=... vllm_plugin/serve_workstation.sh 8000
```

Native server for one RTX 5090 (binds 127.0.0.1, ready about 2 minutes after start, up to 524 288 tokens):

```bash
API_KEY=... vllm_native/serve_workstation.sh 8000
```

Native server for both cards with the expert cache and context reuse (ready about 4 minutes after start):

```bash
API_KEY=... vllm_native/serve_workstation2.sh 8000
```

PTX forward for B200 (picked automatically by `HFA_KERNEL=auto` once built):

```bash
vllm_native/ptx/build.sh
```

Native integration switches (`HFA_MODE`, `HFA_KERNEL`, `HFA_RAW_TIER`, `HFA_MAX_POS`, ...) are documented at the top of `vllm_native/hfa_native/hub.py`. vLLM's prefix caching must be off (`--no-enable-prefix-caching`) unless `HFA_REUSE=1` is set, which needs it on.

## Layout

| Path | Content |
| :--- | :--- |
| `hybrid_attn/` | Hybrid layer, chunked forward, tail fine-tuning support, `fast_moe.py`, W4A4 emulation `a4.py` |
| `kernels/` | `nv` (CuTe), `kernel_v2.cu` (PTX, B200), `sm120` (RTX 5090), `moe` (fused FP4 experts) |
| `experiments/` | Evaluation, coarse-key training, benchmarks, W4A4 checks |
| `vllm_plugin/` | Eager vLLM plugin, host-RAM tier, workstation server |
| `vllm_native/` | Native vLLM integration (`hfa_native/`), tests, benchmarks, job scripts |
| `runs/` | Checkpoints: `distill/lat384_131k` (student, MLA latent 384), `ft/run0` (tail fine-tuning), `coarse/` (coarse keys) |
| `report/` | Technical report (HTML) and the PDF report of 19 November |

## Limitations

- Context reuse in the native integration keeps one context and serves one sequence at a time; rewind marks and disk snapshots of the plugin are not ported.
- On the RTX 5090s, outputs have not been compared with the B200 runs, context reuse across two cards is behind an experimental switch, and at 1M tokens the machine has no memory headroom.
- Two-stage coarse block selection is available only in native vLLM prefill, off by default (`HFA_TWO_STAGE=1`, `HFA_COARSE_CKPT`): prefill of 524 288 tokens takes 22.9 s instead of 36.1 s, with retrieval at 124 / 120 against 125 / 125 for exact selection. Decode steps and the plugin use exact selection.
- The general-benchmark loss of about 0.5 points from length-only fine-tuning is not recovered.
- The original model's end-of-turn failure on some long code contexts remains; the hybrid layer does not cause it.

## License

The code is under the Apache License 2.0 (`LICENSE`). `kernels/nv` contains files from NVIDIA's cudnn-frontend under their own Apache-2.0 and MIT headers; see `NOTICE`. No model weights are in this repository: the checkpoints are derivative works of Qwen3.8-Flash-Next and are distributed under the Qwen Community License 1.0, with the notice required by the NVIDIA Open Model License for the NVFP4 checkpoint they were trained on.
