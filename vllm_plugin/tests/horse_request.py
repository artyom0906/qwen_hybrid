"""One chat request to the local server (streaming, to time the first token), response saved as it came.

  API_KEY=... python tests/horse_request.py --out runs/horse [--context-tokens 500000] [--max-tokens 8192]

Sampling: nothing is sent but max_tokens, so the server's defaults apply (vLLM takes them from the model's
generation_config.json); thinking: whatever the chat template does by default.
--context-tokens N: the user message is N tokens of the book followed by the prompt.
"""
import argparse
import glob
import json
import os
import re
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--model", default="hybrid-flash-next")
ap.add_argument("--prompt", default="create realistic 3d horse in three.js")
ap.add_argument("--max-tokens", type=int, default=8192)
ap.add_argument("--context-tokens", type=int, default=0)
ap.add_argument("--book", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs", "long", "book.txt"))
ap.add_argument("--out", required=True, help="prefix: <out>_response.md, <out>.html, <out>.json")
ap.add_argument("--no-think", action="store_true")
args = ap.parse_args()

content = args.prompt
if args.context_tokens:
    from transformers import AutoTokenizer

    snap = sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/*")))[-1]
    tok = AutoTokenizer.from_pretrained(snap)
    with open(args.book, encoding="utf-8-sig") as fh:
        ids = tok(fh.read(), add_special_tokens=False).input_ids
    content = tok.decode(ids[1000:1000 + args.context_tokens]) + "\n\n" + args.prompt

body = {"model": args.model, "messages": [{"role": "user", "content": content}], "max_tokens": args.max_tokens,
        "stream": True, "stream_options": {"include_usage": True}}
if args.no_think:
    body["chat_template_kwargs"] = {"enable_thinking": False}
req = urllib.request.Request(args.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json",
                                      "Authorization": "Bearer " + os.environ["API_KEY"]})
t0 = time.time()
first = first_content = None
text, reasoning, usage, finish, chunks = [], [], None, None, 0
with urllib.request.urlopen(req, timeout=4 * 3600) as r:
    for line in r:
        line = line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        ev = json.loads(line[6:])
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices", []):
            d = ch.get("delta", {})
            piece, rpiece = d.get("content") or "", d.get("reasoning") or d.get("reasoning_content") or ""
            if piece or rpiece:
                chunks += 1
                first = first or time.time()
                if piece:
                    first_content = first_content or time.time()
            text.append(piece)
            reasoning.append(rpiece)
            finish = ch.get("finish_reason") or finish
t1 = time.time()
text, reasoning = "".join(text), "".join(reasoning)
ct = (usage or {}).get("completion_tokens")
res = {"prompt": args.prompt, "context_tokens": args.context_tokens, "max_tokens": args.max_tokens, "usage": usage,
       "finish_reason": finish, "time_to_first_token_s": None if first is None else first - t0,
       "time_to_first_content_s": None if first_content is None else first_content - t0, "total_s": t1 - t0,
       "decode_tok_s": None if not (ct and first) else (ct - 1) / max(t1 - first, 1e-9),
       "reasoning_chars": len(reasoning), "content_chars": len(text), "stream_chunks": chunks}
with open(args.out + "_response.md", "w", encoding="utf-8") as fh:
    if reasoning:
        fh.write("<!-- reasoning field of the response -->\n" + reasoning + "\n<!-- end of reasoning -->\n\n")
    fh.write(text)
blocks = re.findall(r"```([a-zA-Z]*)\n(.*?)```", text, flags=re.S)
res["code_blocks"] = [(lang, len(code)) for lang, code in blocks]
res["unclosed_code_fence"] = text.count("```") % 2 == 1
html = [c for lang, c in blocks if lang.lower() in ("html", "") and "<html" in c.lower()]
pick = html[0] if html else (max((c for _, c in blocks), key=len) if blocks else "")
if not pick and res["unclosed_code_fence"]:                 # cut off inside its only code block: keep what there is
    pick = text.split("```", 1)[1].split("\n", 1)[-1]
res["extracted"] = {"chars": len(pick), "is_html_document": "<html" in pick.lower(), "from_unclosed_block": not blocks}
with open(args.out + ".html", "w", encoding="utf-8") as fh:
    fh.write(pick)
with open(args.out + ".json", "w") as fh:
    json.dump(res, fh, indent=1)
print(json.dumps(res, indent=1))
