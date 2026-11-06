#!/usr/bin/env python3
"""Checks `aether serve` against `llama-server` (plan release-and-llamacpp-compat.md, 4.4).

Both servers run the same GGUF; every request is greedy (temperature 0).
Through the official `openai` package and raw HTTP it compares:

  - the text of chat and text completions, plain and streamed, with
    llama-server's (the external reference);
  - the JSON shape: the keys of responses, usage, timings and stream chunks,
    the finish reasons and the SSE framing ending in `data: [DONE]`;
  - a multi-turn chat: the next turn reuses the slot's KV cache
    (`usage.prompt_tokens_details.cached_tokens`), and gives the text a
    fresh server gives;
  - concurrency: N clients at once give the same text as one at a time
    (start aether with -np N);
  - the errors: unsupported fields named in a 400, a missing key a 401.

  aether serve -m M.gguf --port 8091 -np 4 -t 8 &
  llama-server -m M.gguf --port 8090 -c 4096 &
  python3 tools/serve_check.py --aether http://127.0.0.1:8091 --llama http://127.0.0.1:8090

Without --llama only the aether-side checks run. Needs `openai` (pip).
"""

import argparse
import concurrent.futures
import json
import sys
import urllib.error
import urllib.request

from openai import OpenAI

PROMPTS = [
    "Why is the sky blue? Answer in two sentences.",
    "Write a haiku about a phone that runs a language model.",
    "List three prime numbers greater than 50.",
    "Translate to French: The cat sleeps on the warm windowsill.",
    "What is 17 times 23? Show the steps.",
    "Name the planets of the solar system in order.",
]
TEXT_PROMPTS = ["The capital of France is", "Once upon a time, in a small village,", "def fibonacci(n):"]
MAX = 48

failures = []
KEY = None  # --key, sent with every raw request


def check(ok, what):
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        failures.append(what)


def post(base, path, body, key=None):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    key = key or KEY
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def shape(v):
    """The keys of a JSON value, recursively (lists by their first item)."""
    if isinstance(v, dict):
        return {k: shape(x) for k, x in v.items()}
    if isinstance(v, list):
        return [shape(v[0])] if v else []
    return None


def sse(base, path, body):
    """The `data:` payloads of a streamed answer, raw."""
    status, text = post(base, path, dict(body, stream=True))
    assert status == 200, (status, text)
    events = [e for e in text.split("\n\n") if e.strip()]
    return events


def spacer(client, chat=True):
    """A short unrelated request, so the next one finds the same cache state
    (only the template's shared start reused) whatever ran before it. On the
    GPU a prompt run as one batched prefill and the same prompt's last token
    run as a decode step over a reused cache differ in the last bits, which
    can turn a near-tie (docs/serve.md)."""
    if chat:
        client.chat.completions.create(model="m", messages=[{"role": "user", "content": "Spacer."}], temperature=0, max_tokens=1)
    else:
        client.completions.create(model="m", prompt="Spacer.", temperature=0, max_tokens=1)


def chat(client, messages, **kw):
    r = client.chat.completions.create(model="m", messages=messages, temperature=0, max_tokens=MAX, **kw)
    return r.choices[0].message.content, r


def chat_stream(client, messages):
    out, finish = [], None
    for c in client.chat.completions.create(model="m", messages=messages, temperature=0, max_tokens=MAX, stream=True):
        if c.choices:
            out.append(c.choices[0].delta.content or "")
            finish = c.choices[0].finish_reason or finish
    return "".join(out), finish


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aether", required=True)
    ap.add_argument("--llama")
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--key", help="the --api-key aether was started with, to check the 401")
    a = ap.parse_args()
    global KEY
    KEY = a.key
    key = a.key or "none"
    aeth = OpenAI(base_url=a.aether + "/v1", api_key=key)
    ref = OpenAI(base_url=a.llama + "/v1", api_key="none") if a.llama else None

    print("chat completions, greedy:")
    same = 0
    for p in PROMPTS:
        msgs = [{"role": "user", "content": p}]
        spacer(aeth)
        text, r = chat(aeth, msgs)
        spacer(aeth)
        stext, sfinish = chat_stream(aeth, msgs)
        check(stext == text and sfinish == r.choices[0].finish_reason, f"stream = plain: {p[:40]!r}")
        if ref:
            rtext, rr = chat(ref, msgs)
            eq = rtext == text
            same += eq
            n = next((i for i, (x, y) in enumerate(zip(text, rtext)) if x != y), min(len(text), len(rtext)))
            print(f"  {'same' if eq else f'parts at char {n}'}: {p[:40]!r}")
            check(r.usage.prompt_tokens == rr.usage.prompt_tokens, f"prompt_tokens {r.usage.prompt_tokens} = llama-server's {rr.usage.prompt_tokens}")
            if eq:
                check(r.choices[0].finish_reason == rr.choices[0].finish_reason, "finish_reason as llama-server's")
    if ref:
        print(f"  greedy text equal to llama-server's on {same} of {len(PROMPTS)} chat prompts")

    print("text completions, greedy:")
    tsame = 0
    for p in TEXT_PROMPTS:
        spacer(aeth, chat=False)
        r = aeth.completions.create(model="m", prompt=p, temperature=0, max_tokens=MAX)
        if ref:
            rr = ref.completions.create(model="m", prompt=p, temperature=0, max_tokens=MAX)
            x, y = r.choices[0].text, rr.choices[0].text
            tsame += x == y
            n = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            print(f"  {'same' if x == y else f'parts at char {n}'}: {p!r}")
        spacer(aeth, chat=False)
        events = sse(a.aether, "/v1/completions", {"prompt": p, "temperature": 0, "max_tokens": MAX})
        streamed = "".join(json.loads(e[6:])["choices"][0]["text"] for e in events[:-1])
        check(streamed == r.choices[0].text, f"streamed text = plain: {p!r}")
    if ref:
        print(f"  greedy text equal to llama-server's on {tsame} of {len(TEXT_PROMPTS)} text prompts")

    print("JSON shape:")
    body = {"messages": [{"role": "user", "content": "Say hi"}], "temperature": 0, "max_tokens": 4}
    tbody = {"prompt": "Hello", "temperature": 0, "max_tokens": 3}
    ours = {
        "chat": json.loads(post(a.aether, "/v1/chat/completions", body)[1]),
        "text": json.loads(post(a.aether, "/v1/completions", tbody)[1]),
        "chat stream": sse(a.aether, "/v1/chat/completions", dict(body, stream_options={"include_usage": True})),
        "text stream": sse(a.aether, "/v1/completions", tbody),
    }
    for name in ("chat stream", "text stream"):
        ev = ours[name]
        check(all(e.startswith("data: ") for e in ev) and ev[-1] == "data: [DONE]", f"{name}: data: lines, ending in [DONE]")
    if a.llama:
        theirs = {
            "chat": json.loads(post(a.llama, "/v1/chat/completions", body)[1]),
            "text": json.loads(post(a.llama, "/v1/completions", tbody)[1]),
            "chat stream": sse(a.llama, "/v1/chat/completions", dict(body, stream_options={"include_usage": True})),
            "text stream": sse(a.llama, "/v1/completions", tbody),
        }
        for name in ("chat", "text"):
            check(shape(ours[name]) == shape(theirs[name]), f"{name}: same keys as llama-server's")
        for name in ("chat stream", "text stream"):
            o = [shape(json.loads(e[6:])) for e in ours[name][:-1]]
            t = [shape(json.loads(e[6:])) for e in theirs[name][:-1]]
            # Chunk by chunk, the first two and the last two (the text in
            # between may take a different number of chunks).
            check(o[:2] == t[:2] and o[-2:] == t[-2:], f"{name}: same chunk keys as llama-server's")
        for path in ("/v1/models", "/health"):
            o = json.loads(urllib.request.urlopen(a.aether + path).read())
            t = json.loads(urllib.request.urlopen(a.llama + path).read())
            print(f"  {path}: aether {sorted(o)}; llama-server {sorted(t)}")

    print("multi-turn chat (prefix reuse):")
    msgs = [{"role": "user", "content": "My name is Ada. Remember it."}]
    t1, _ = chat(aeth, msgs)
    msgs += [{"role": "assistant", "content": t1}, {"role": "user", "content": "What is my name?"}]
    t2, r2 = chat(aeth, msgs)
    cached = r2.usage.prompt_tokens_details.cached_tokens
    check(cached > 10, f"second turn reused {cached} of {r2.usage.prompt_tokens} prompt tokens")
    if ref:
        rt1, _ = chat(ref, msgs[:1])
        if rt1 == t1:
            rt2, _ = chat(ref, msgs)
            check(rt2 == t2, "second turn's text = llama-server's")

    print(f"concurrency ({a.clients} clients at once):")
    one = []
    for p in PROMPTS[: a.clients]:
        spacer(aeth)
        one.append(chat(aeth, [{"role": "user", "content": p}])[0])
    with concurrent.futures.ThreadPoolExecutor(a.clients) as ex:
        many = list(ex.map(lambda p: chat(aeth, [{"role": "user", "content": p}])[0], PROMPTS[: a.clients]))
    check(one == many, "same greedy text as one at a time")

    print("errors:")
    for field, value in [("n", 2), ("tools", [{"type": "function", "function": {"name": "f"}}]), ("response_format", {"type": "json_object"}), ("logprobs", True)]:
        status, text = post(a.aether, "/v1/chat/completions", dict(body, **{field: value}), key)
        check(status == 400 and field in json.loads(text)["error"]["message"], f"{field}: 400 naming it")
    status, _ = post(a.aether, "/v1/chat/completions", dict(body, messages=[{"role": "user", "content": "x " * 100000}]), key)
    check(status == 400, "a prompt longer than the context: 400")
    if a.key:
        status, _ = post(a.aether, "/v1/chat/completions", body, "wrong")
        check(status == 401, "a wrong key: 401")

    print(f"\n{len(failures)} failure(s)" + "".join(f"\n  {f}" for f in failures))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
