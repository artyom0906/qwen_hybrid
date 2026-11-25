"""Speed of the real model (Qwen3.8-Flash-Next, NVFP4 experts dequantised on the fly) on one GPU, for the stage-4
forecast.  Per context length T, one sequence:

  fwd          teacher-style forward of the backbone (inference_mode), tokens / s, with the time spent inside the 12
               QSA attention modules and inside the MoE blocks (hooks, synchronised);
  step         student-style step: forward + backward through the whole model with gradients to the attention
               parameters of the QSA layers, KD-like loss on 2048 sampled positions;
  attn layer   one stock QSA attention module alone on its captured input: forward, forward + backward.

  python experiments/speed_model.py text.bin out.json [T ...]
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get("FLASHNEXT_DIR", os.path.expanduser("~/src/neuaral-research")))
from flashnext.loader import load  # noqa: E402

text_path, out_path = sys.argv[1], sys.argv[2]
Ts = [int(x) for x in sys.argv[3:]] or [8192, 32768]
model, tok, info = load(gpus=(0,))
dev = model.get_input_embeddings().weight.device
with open(text_path, "rb") as f:
    all_ids = tok(f.read().decode("utf-8", errors="ignore"), return_tensors="pt").input_ids
print("tokens available", all_ids.shape[1], "attn impl", model.config.text_config._attn_implementation, flush=True)
layers = model.model.language_model.layers
qsa = [i for i, l in enumerate(layers) if hasattr(l, "self_attn")]
tc = model.config.text_config
res = {"gpu": torch.cuda.get_device_name(0), "load": {k: v for k, v in info.items() if k != "layer_devices"},
       "qsa_layers": qsa, "hidden": tc.hidden_size, "heads": tc.num_attention_heads, "kv_heads": tc.num_key_value_heads,
       "runs": {}}
W = model.lm_head.weight


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def backbone(ids):
    return model.model(input_ids=ids, use_cache=False).last_hidden_state


def kd_loss(h, pos):
    return F.cross_entropy((h[0, pos] @ W.T).float(), all_ids[0, pos + 1].to(dev))


for T in Ts:
    r = res["runs"][T] = {}
    try:
        ids = all_ids[:, :T].to(dev)
        assert ids.shape[1] == T, "not enough text"
        pos = torch.randperm(T - 1, device=dev)[:2048]
        acc = {"attn": 0.0, "mlp": 0.0}
        cap = {}
        hs = []

        def timer(key):
            def pre(mod, a, kw):
                mod._t0 = sync()

            def post(mod, a, kw, out):
                acc[key] += sync() - mod._t0
            return pre, post

        with torch.inference_mode():
            backbone(ids)                                  # warm-up
            t0 = sync(); backbone(ids); r["fwd_s"] = sync() - t0
            for i, l in enumerate(layers):
                for key, m in (("attn", getattr(l, "self_attn", None)), ("mlp", l.mlp)):
                    if m is not None:
                        pre, post = timer(key)
                        hs += [m.register_forward_pre_hook(pre, with_kwargs=True),
                               m.register_forward_hook(post, with_kwargs=True)]
            mid = qsa[len(qsa) // 2]
            hs.append(layers[mid].self_attn.register_forward_pre_hook(
                lambda mod, a, kw: cap.update(a=a, kw=kw), with_kwargs=True))
            backbone(ids)
            for h_ in hs:
                h_.remove()
        r.update(fwd_tok_s=T / r["fwd_s"], fwd_attn_s=acc["attn"], fwd_mlp_s=acc["mlp"],
                 fwd_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
        print(T, "fwd", r, flush=True)

        # one stock attention module alone
        mod = layers[mid].self_attn
        a = [x.clone() if torch.is_tensor(x) else x for x in cap["a"]]
        kw = dict(cap["kw"])
        with torch.inference_mode():
            x0 = a[0].clone()
        try:
            with torch.no_grad():
                mod(x0, *a[1:], **kw)
                t0 = sync(); mod(x0, *a[1:], **kw); r["attn1_fwd_s"] = sync() - t0
            xg = x0.detach().clone().requires_grad_(True)
            t0 = sync(); o = mod(xg, *a[1:], **kw)[0]; o.float().square().mean().backward(); r["attn1_fwd_bwd_s"] = sync() - t0
        except Exception as e:  # noqa: BLE001
            r["attn1_error"] = repr(e)[:300]
        del cap, a, kw
        torch.cuda.empty_cache()
        print(T, "attn1", {k: v for k, v in r.items() if k.startswith("attn1")}, flush=True)

        # student-style step
        params = [p for i in qsa for p in layers[i].self_attn.parameters()]
        for p in params:
            p.requires_grad_(True)
        torch.cuda.reset_peak_memory_stats()
        try:
            for rep in range(2):
                t0 = sync()
                loss = kd_loss(backbone(ids), pos)
                t1 = sync()
                loss.backward()
                r["step_fwd_s"], r["step_bwd_s"] = t1 - t0, sync() - t1
                for p in params:
                    p.grad = None
            r["step_s"] = r["step_fwd_s"] + r["step_bwd_s"]
            r["step_tok_s"] = T / r["step_s"]
            r["step_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        except Exception as e:  # noqa: BLE001
            r["step_error"] = repr(e)[:300]
        for p in params:
            p.requires_grad_(False)
            p.grad = None
        loss = None
        torch.cuda.empty_cache()
    except Exception as e:  # noqa: BLE001
        r["error"] = repr(e)[:300]
    print(T, json.dumps(r), flush=True)
    json.dump(res, open(out_path, "w"), indent=1)
