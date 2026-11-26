"""Smoke test of a running server (serve_workstation*.sh): key check, a chat turn, and a follow-up turn on a long
shared context (time to first token of the first and of the follow-up request, tokens per second from the stream).

  API_KEY=... python tests/api_check.py --port 8011 --context-tokens 100000
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--model", default="hybrid-flash-next")
ap.add_argument("--context-tokens", type=int, default=100000)
ap.add_argument("--book", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs", "long", "book.txt"))
ap.add_argument("--out", default="")
args = ap.parse_args()
BASE, KEY = f"http://127.0.0.1:{args.port}", os.environ["API_KEY"]
res = {}


def code(path, key):
    req = urllib.request.Request(BASE + path, headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        return urllib.request.urlopen(req, timeout=30).status
    except urllib.error.HTTPError as e:
        return e.code


def chat(messages, max_tokens):
    """-> (text, seconds to the first token, seconds in total, completion tokens, prompt tokens)."""
    body = {"model": args.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t0, first, text, usage = time.time(), None, [], {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            for c in d.get("choices", []):
                piece = c.get("delta", {}).get("content")
                if piece:
                    first = first or time.time()
                    text.append(piece)
    t1 = time.time()
    return "".join(text), (first or t1) - t0, t1 - t0, usage.get("completion_tokens"), usage.get("prompt_tokens")


res["auth"] = {"no_key": code("/v1/models", None), "wrong_key": code("/v1/models", "wrong"), "key": code("/v1/models", KEY)}
print("auth", res["auth"], flush=True)
text, ttft, total, n, p = chat([{"role": "user", "content": "Explain in three sentences what a hash map is."}], 200)
res["short"] = {"ttft_s": ttft, "total_s": total, "completion_tokens": n, "prompt_tokens": p,
                "tok_s": (n - 1) / max(total - ttft, 1e-9) if n else None, "text": text[:300]}
print("short", json.dumps(res["short"]), flush=True)
if args.context_tokens:
    with open(args.book, encoding="utf-8-sig") as fh:
        book = fh.read()[5000:5000 + int(args.context_tokens * 4.3)]
    ctx = [{"role": "user", "content": "Here is a long text.\n\n" + book + "\n\nIn two sentences: who is Anna Pavlovna in this text?"}]
    text, ttft, total, n, p = chat(ctx, 120)
    res["long_first"] = {"ttft_s": ttft, "total_s": total, "completion_tokens": n, "prompt_tokens": p,
                         "tok_s": (n - 1) / max(total - ttft, 1e-9) if n else None, "text": text[:400]}
    print("long_first", json.dumps(res["long_first"]), flush=True)
    ctx += [{"role": "assistant", "content": text}, {"role": "user", "content": "And in one sentence: who is Prince Vasili?"}]
    text, ttft, total, n, p = chat(ctx, 120)
    res["long_followup"] = {"ttft_s": ttft, "total_s": total, "completion_tokens": n, "prompt_tokens": p,
                            "tok_s": (n - 1) / max(total - ttft, 1e-9) if n else None, "text": text[:400]}
    print("long_followup", json.dumps(res["long_followup"]), flush=True)
if args.out:
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1)
