"""The standalone server on the tiny model (CPU): completions, chat, streaming, cache reuse across requests."""
import json
import threading
import urllib.request

import pytest

from conftest import tiny_runtime
from hybrid_fa_vllm.server import serve


@pytest.fixture(scope="module")
def url(tmp_path_factory):
    rt = tiny_runtime(tmp_path_factory.mktemp("ctx"))
    srv = serve(rt, "127.0.0.1", 0, "tiny")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def call(url, path, body=None):
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def test_completion_chat_stream_and_cache(url):
    assert json.loads(call(url, "/health"))["status"] == "ok"
    assert json.loads(call(url, "/v1/models"))["data"][0]["id"] == "tiny"
    prompt = "The quick brown fox jumps over the lazy dog. " * 3
    r1 = json.loads(call(url, "/v1/completions", {"prompt": prompt, "max_tokens": 6}))
    assert r1["usage"]["prompt_tokens"] == len(prompt.encode()) and r1["usage"]["completion_tokens"] <= 6
    assert r1["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    # the same prompt again: served from the cache, same greedy continuation
    r2 = json.loads(call(url, "/v1/completions", {"prompt": prompt, "max_tokens": 6}))
    assert r2["usage"]["prompt_tokens_details"]["cached_tokens"] == len(prompt.encode())
    assert r2["choices"][0]["text"] == r1["choices"][0]["text"]
    # a longer prompt with the same start
    r3 = json.loads(call(url, "/v1/completions", {"prompt": prompt + "And then?", "max_tokens": 4}))
    assert r3["usage"]["prompt_tokens_details"]["cached_tokens"] == len(prompt.encode())

    chat = {"messages": [{"role": "user", "content": "hi there"}], "max_tokens": 5}
    c1 = json.loads(call(url, "/v1/chat/completions", chat))
    assert c1["object"] == "chat.completion" and c1["choices"][0]["message"]["role"] == "assistant"
    raw = call(url, "/v1/chat/completions", {**chat, "stream": True}).decode()
    events = [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: {")]
    assert raw.rstrip().endswith("data: [DONE]") and events[-1]["choices"][0]["finish_reason"] in ("stop", "length")
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in events) == c1["choices"][0]["message"]["content"]

    saved = json.loads(call(url, "/v1/cache/save", {"name": "snap1"}))
    assert saved["name"] == "snap1" and saved["n_tokens"] > 0
    cache = json.loads(call(url, "/v1/cache"))
    assert cache["disk"][0]["name"] == "snap1" and cache["stats"]["reused_live"] > 0 and cache["sessions"]
