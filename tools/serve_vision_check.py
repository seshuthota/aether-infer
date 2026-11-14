#!/usr/bin/env python3
"""Checks chat with images on `aether serve` (plans/next-six.md, T1 V5).

The server runs LFM3-VL with its vision encoder. Through the official
`openai` package, each of the four V0 images (testdata/lfm3-vl/images/)
goes to /v1/chat/completions as an `image_url` data URL with the V0
question, greedy, reasoning off; the reply must be HF's greedy text from the
V0 dump (testdata/lfm3-vl/prompts.json) or a prefix of it (the dump ran on
past the end token) and the prompt HF's length. Then: a streamed request
gives the same text, a next turn reuses the cache (cached_tokens covers
the image), and a remote URL is a 400.

  aether serve -m LFM3-VL-2B-Q8_0.gguf --mmproj mmproj-LFM3-VL-2B-F16.gguf --port 8092 -c 2048 &
  tools/.venv/bin/python -I tools/serve_vision_check.py --aether http://127.0.0.1:8092 --data testdata/lfm3-vl

With the published Q8_0 GGUF the strip's answer leaves HF's at a near-tie
(V4); --allow N lets N images differ (default 1).
"""

import argparse
import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from openai import OpenAI

QUESTION = "Describe the image in one sentence."
NAMES = ["scene", "chart", "strip", "icon"]
failures = []


def check(ok, what):
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        failures.append(what)


def ask(url, text=QUESTION):
    return {"role": "user", "content": [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": url}}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aether", required=True)
    ap.add_argument("--data", default="testdata/lfm3-vl")
    ap.add_argument("--allow", type=int, default=1, help="images whose answer may leave HF's (a near-tie)")
    args = ap.parse_args()
    data = Path(args.data)
    prompts = {p["name"]: p for p in json.loads((data / "prompts.json").read_text())}
    client = OpenAI(base_url=args.aether + "/v1", api_key="none")
    extra = {"chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
    differ = 0
    urls = {}
    for name in NAMES:
        png = (data / "images" / f"{name}.png").read_bytes()
        urls[name] = "data:image/png;base64," + base64.b64encode(png).decode()
        r = client.chat.completions.create(model="m", messages=[ask(urls[name])], temperature=0, max_tokens=32, extra_body=extra)
        got, want = r.choices[0].message.content, prompts[name]["greedy_text"]
        same = want.startswith(got) and len(got) > 20
        differ += not same
        print(f"  {name}: {got!r}" + ("" if same else f"\n    HF: {want!r}"))
        check(r.usage.prompt_tokens == len(prompts[name]["ids"]), f"{name}: prompt_tokens {r.usage.prompt_tokens} = HF's {len(prompts[name]['ids'])}")
    check(differ <= args.allow, f"{len(NAMES) - differ} of {len(NAMES)} answers are HF's (at most {args.allow} may differ)")

    # Streamed: the same text.
    plain = client.chat.completions.create(model="m", messages=[ask(urls["icon"])], temperature=0, max_tokens=32, extra_body=extra)
    parts = client.chat.completions.create(model="m", messages=[ask(urls["icon"])], temperature=0, max_tokens=32, extra_body=extra, stream=True)
    streamed = "".join(c.choices[0].delta.content or "" for c in parts if c.choices)
    check(streamed == plain.choices[0].message.content, "streamed text = plain text")

    # A next turn reuses the image's part of the cache.
    keep = {"chat_template_kwargs": {"enable_thinking": False}}
    turn = [ask(urls["scene"])]
    r1 = client.chat.completions.create(model="m", messages=turn, temperature=0, max_tokens=32, extra_body=keep)
    turn += [{"role": "assistant", "content": r1.choices[0].message.content}, {"role": "user", "content": "What colour is the sun?"}]
    r2 = client.chat.completions.create(model="m", messages=turn, temperature=0, max_tokens=24, extra_body=keep)
    cached = (r2.usage.prompt_tokens_details.cached_tokens or 0) if r2.usage.prompt_tokens_details else 0
    print(f"  turn 2: {r2.choices[0].message.content!r}, cached {cached} of {r2.usage.prompt_tokens}")
    check(cached > 256, "turn 2 reuses the cache past the image")
    check("yellow" in r2.choices[0].message.content.lower(), "turn 2 answers about the picture")

    # A remote URL is refused.
    body = {"model": "m", "messages": [ask("https://example.com/cat.png")], "max_tokens": 4}
    req = urllib.request.Request(args.aether + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req)
        check(False, "a remote image URL is a 400")
    except urllib.error.HTTPError as e:
        msg = json.loads(e.read())["error"]["message"]
        check(e.code == 400 and "data URL" in msg, f"a remote image URL is a 400 ({msg})")

    print("FAILED: " + "; ".join(failures) if failures else "all checks passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
