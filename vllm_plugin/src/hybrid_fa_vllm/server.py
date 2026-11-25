"""Standalone OpenAI-compatible server on the same Runtime / SessionPool as the vLLM model class.

For environments without vLLM (the cluster venv has none) and as the reference of what the vLLM path must
reproduce.  Standard library only; one generation at a time (a lock), batch size 1.

  hybrid-fa-serve --port 8000            (or: python -m hybrid_fa_vllm.server; configuration: see config.py)

  POST /v1/completions         {"prompt": "text" | [token ids], "max_tokens", "temperature", "top_p", "seed",
                                "stop": ["..."], "stream": bool}
  POST /v1/chat/completions    {"messages": [...], ...}     chat template of the model's tokenizer
  GET  /v1/models, /health
  GET  /v1/cache               sessions on the device, snapshots on disk, reuse counters
  POST /v1/cache/save          {"name": optional}   write the most recently used idle session to cache_dir

`usage.prompt_tokens_details.cached_tokens` reports how many prompt tokens came from the context cache.
"""
from __future__ import annotations

import argparse
import json
import logging
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

from .config import load_config
from .session import Runtime

log = logging.getLogger("hybrid_fa_vllm")


def sample(logits: torch.Tensor, temperature: float, top_p: float, gen: torch.Generator | None) -> int:
    if temperature <= 0:
        return int(logits.argmax(-1))
    p = torch.softmax(logits.float().cpu() / temperature, -1)
    if top_p < 1:
        sp, si = p.sort(descending=True)
        keep = sp.cumsum(-1) - sp < top_p
        p = torch.zeros_like(p).scatter_(0, si[keep], sp[keep])
        p /= p.sum()
    return int(torch.multinomial(p, 1, generator=gen))


class Engine:
    def __init__(self, rt: Runtime, model_name: str = "hybrid-flash-next"):
        self.rt, self.name, self.lock = rt, model_name, threading.Lock()
        tok = rt.tokenizer
        eos = getattr(getattr(rt.model, "generation_config", None), "eos_token_id", None)
        if eos is None:
            eos = getattr(tok, "eos_token_id", None)
        self.eos = set(eos if isinstance(eos, (list, tuple)) else [] if eos is None else [eos])

    def encode(self, prompt) -> list[int]:
        if isinstance(prompt, str):
            return list(self.rt.tokenizer.encode(prompt, add_special_tokens=False))
        return [int(t) for t in prompt]

    def chat_prompt(self, messages, **kw) -> list[int]:
        text = self.rt.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
        return self.encode(text)

    def generate(self, prompt_ids, max_tokens=256, temperature=0.0, top_p=1.0, seed=None, stop=(), on_text=None):
        """-> dict(tokens, text, finish_reason, usage).  on_text(delta) is called as text becomes final."""
        rt, pool, tok = self.rt, self.rt.pool, self.rt.tokenizer
        ids = np.asarray(prompt_ids, dtype=np.int32)
        if ids.size == 0:
            raise ValueError("empty prompt")
        gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        key = object()
        t0 = time.time()
        with self.lock:
            s, reused = pool.acquire(key, ids)
            try:
                s.feed(ids[reused:])
                pool.prompt_done(s, int(ids.size) - reused)
                t1 = time.time()
                out, text, sent, finish = [], "", 0, "length"
                for i in range(max_tokens):
                    t = sample(rt.logits(s.last_h[None])[0], temperature, top_p, gen)
                    if t in self.eos:
                        finish = "stop"
                        break
                    out.append(t)
                    text = tok.decode(out, skip_special_tokens=True)
                    cut = min((text.find(x) for x in stop if x and x in text), default=-1)
                    if cut >= 0:
                        text, finish = text[:cut], "stop"
                        break
                    # hold back what could still become a stop string or an incomplete character
                    safe = len(text) - max([len(x) for x in stop if x] + [0])
                    if on_text and safe > sent and not text.endswith("�"):
                        on_text(text[sent:safe])
                        sent = safe
                    if i + 1 < max_tokens:
                        s.feed([t])
                if on_text and len(text) > sent:
                    on_text(text[sent:])
            finally:
                pool.release(key)
        t2 = time.time()
        usage = {"prompt_tokens": int(ids.size), "completion_tokens": len(out),
                 "total_tokens": int(ids.size) + len(out), "prompt_tokens_details": {"cached_tokens": int(reused)}}
        return {"tokens": out, "text": text, "finish_reason": finish, "usage": usage,
                "timing": {"prompt_s": t1 - t0, "decode_s": t2 - t1}}


def make_handler(engine: Engine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            log.info("%s %s", self.address_string(), fmt % args)

        def _json(self, code: int, obj) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                return self._json(200, {"status": "ok"})
            if self.path == "/v1/models":
                return self._json(200, {"object": "list", "data": [{"id": engine.name, "object": "model",
                                                                    "owned_by": "hybrid_fa"}]})
            if self.path == "/v1/cache":
                return self._json(200, {"runtime": engine.rt.describe(), **engine.rt.pool.describe()})
            self._json(404, {"error": {"message": f"no route {self.path}"}})

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/v1/cache/save":
                    with engine.lock:
                        idle = [s for s in engine.rt.pool._idle() if s.n]
                        if not idle:
                            return self._json(409, {"error": {"message": "no idle session to save"}})
                        s = max(idle, key=lambda x: x.last_used)
                        return self._json(200, engine.rt.pool.save(s, req.get("name")))
                chat = self.path == "/v1/chat/completions"
                if not chat and self.path != "/v1/completions":
                    return self._json(404, {"error": {"message": f"no route {self.path}"}})
                ids = engine.chat_prompt(req["messages"]) if chat else engine.encode(req["prompt"])
                stop = req.get("stop") or []
                kw = dict(max_tokens=int(req.get("max_tokens") or req.get("max_completion_tokens") or 256),
                          temperature=float(req.get("temperature", 0.0)), top_p=float(req.get("top_p", 1.0)),
                          seed=req.get("seed"), stop=[stop] if isinstance(stop, str) else list(stop))
                rid, created = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24], int(time.time())
                base = {"id": rid, "created": created, "model": engine.name,
                        "object": "chat.completion" if chat else "text_completion"}

                def choice(text, finish, delta=False):
                    if not chat:
                        return {"index": 0, "text": text, "finish_reason": finish}
                    body = {"role": "assistant", "content": text} if not delta else ({"content": text} if text else {})
                    return {"index": 0, "delta" if delta else "message": body, "finish_reason": finish}

                if not req.get("stream"):
                    r = engine.generate(ids, **kw)
                    return self._json(200, {**base, "choices": [choice(r["text"], r["finish_reason"])],
                                            "usage": r["usage"]})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                sbase = {**base, "object": "chat.completion.chunk" if chat else "text_completion"}

                def emit(obj):
                    self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                    self.wfile.flush()

                r = engine.generate(ids, on_text=lambda d: emit({**sbase, "choices": [choice(d, None, True)]}), **kw)
                emit({**sbase, "choices": [choice("", r["finish_reason"], True)], "usage": r["usage"]})
                self.wfile.write(b"data: [DONE]\n\n")
                self.close_connection = True
            except (KeyError, ValueError, TypeError) as e:
                self._json(400, {"error": {"message": f"{type(e).__name__}: {e}"}})
            except RuntimeError as e:
                log.exception("generation failed")
                self._json(500, {"error": {"message": str(e)}})

    return Handler


def serve(rt: Runtime, host: str, port: int, model_name: str) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(Engine(rt, model_name)))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--served-model-name", default="hybrid-flash-next")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    rt = Runtime.from_config(load_config())
    log.info("runtime: %s", rt.describe())
    srv = serve(rt, args.host, args.port, args.served_model_name)
    log.info("listening on http://%s:%d", args.host, args.port)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
