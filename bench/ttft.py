#!/usr/bin/env python3
"""Time to first token through `aether serve` and `llama-server` (plan
next-six.md, T6/W3; release-and-llamacpp-compat.md, section 7).

The same client script and the same GGUF against both servers. For each
prompt length (64, 256, 512, 2048 tokens) it warms up once per server, then
runs `--runs` times, alternating which server goes first. Every request is
`/v1/completions` with `stream: true`, greedy, `max_tokens 16` and
`cache_prompt: false`; the time from the request to the first non-empty
content chunk is the number. The prompt is built from the first N tokens of
`--text` with the servers' own tokenizer (`/tokenize` + `/detokenize`) and
both servers must tokenize it back to N tokens.

  aether serve -m M.gguf --port 8091 -c 4096 -t 8 -np 1 &
  llama-server -m M.gguf --port 8090 -c 4096 -t 8 -np 1 &
  python3 bench/ttft.py --aether http://127.0.0.1:8091 \
      --llama http://127.0.0.1:8090 --out ttft.json

Needs the official `openai` package (pip). Logs the median, min and max per
cell; `--out` writes the JSON (with the conditions) and a Markdown table.
"""

import argparse
import datetime
import json
import platform
import statistics
import sys
import time
import urllib.request

from openai import OpenAI

DEFAULT_TEXT = "testdata/wikitext/wikitext-2-raw/wiki.test.raw"


def post(base, path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def models(base):
    with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
        d = json.load(r)
    return [m["id"] for m in d["data"]]


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def build_prompt(aether, llama, text, n):
    """The first n tokens of text, as a string both servers tokenize to n."""
    tokens = post(aether, "/tokenize", {"content": text})["tokens"]
    if len(tokens) < n:
        raise SystemExit(f"the text has {len(tokens)} tokens, fewer than {n}")
    prompt = post(aether, "/detokenize", {"tokens": tokens[:n]})["content"]
    for name, base in (("aether", aether), ("llama", llama)):
        got = len(post(base, "/tokenize", {"content": prompt})["tokens"])
        if got != n:
            raise SystemExit(f"{name} tokenizes the {n}-token prompt as {got}")
    return prompt


def one(client, model, prompt, max_tokens):
    """Seconds to the first content chunk, and the server's usage/timings."""
    t0 = time.perf_counter()
    stream = client.completions.create(
        model=model,
        prompt=prompt,
        stream=True,
        temperature=0,
        max_tokens=max_tokens,
        extra_body={"cache_prompt": False},
        stream_options={"include_usage": True},
    )
    first = None
    usage = None
    timings = None
    try:
        for chunk in stream:
            if first is None and chunk.choices and chunk.choices[0].text:
                first = time.perf_counter() - t0
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            extra = getattr(chunk, "model_extra", None) or {}
            if extra.get("timings"):
                timings = extra["timings"]
    finally:
        stream.close()
    if first is None:
        raise SystemExit("no content chunk arrived")
    return first, usage, timings


def summary(values):
    return {
        "n": len(values),
        "median_ms": round(statistics.median(values) * 1000, 2),
        "min_ms": round(min(values) * 1000, 2),
        "max_ms": round(max(values) * 1000, 2),
        "mean_ms": round(statistics.mean(values) * 1000, 2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aether", default="http://127.0.0.1:8091")
    ap.add_argument("--llama", default="http://127.0.0.1:8090")
    ap.add_argument("--model", help="model name sent to both (default: each server's first model)")
    ap.add_argument("--text", default=DEFAULT_TEXT)
    ap.add_argument("--prompts", default="64,256,512,2048")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--out", help="write the JSON and a Markdown table here")
    args = ap.parse_args()

    prompts = [int(x) for x in args.prompts.split(",") if x]
    with open(args.text) as f:
        text = f.read() * 4

    engines = {
        "aether": (args.aether, OpenAI(base_url=args.aether + "/v1", api_key="none", timeout=600)),
        "llama": (args.llama, OpenAI(base_url=args.llama + "/v1", api_key="none", timeout=600)),
    }
    names = {k: (args.model or models(base)[0]) for k, (base, _) in engines.items()}

    rows = []
    for n in prompts:
        prompt = build_prompt(args.aether, args.llama, text, n)
        for key, (base, client) in engines.items():
            one(client, names[key], prompt, args.max_tokens)  # warm-up, not counted
        times = {k: [] for k in engines}
        actual = {k: 0 for k in engines}
        for run in range(args.runs):
            order = ["llama", "aether"] if run % 2 == 0 else ["aether", "llama"]
            for key in order:
                base, client = engines[key]
                secs, usage, _ = one(client, names[key], prompt, args.max_tokens)
                times[key].append(secs)
                if usage and usage.prompt_tokens:
                    actual[key] = usage.prompt_tokens
        for key in ("aether", "llama"):
            row = {"prompt": n, "prompt_tokens": actual[key] or n, "engine": key, **summary(times[key])}
            rows.append(row)
            print(f"{n:5d} {key:7s} median {row['median_ms']:8.2f} ms  min {row['min_ms']:8.2f}  max {row['max_ms']:8.2f}  ({actual[key] or n} prompt tokens)")
        sys.stdout.flush()

    conditions = {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": platform.node(),
        "cpu": cpu_model(),
        "threads": 8,
        "model": names,
        "aether": args.aether,
        "llama": args.llama,
        "runs": args.runs,
        "max_tokens": args.max_tokens,
        "cache_prompt": False,
        "text": args.text,
        "prompts": prompts,
    }
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"conditions": conditions, "rows": rows}, f, indent=2)
            f.write("\n")
        md = args.out.rsplit(".", 1)[0] + ".md"
        with open(md, "w") as f:
            f.write("| tokens | engine | median ms | min ms | max ms | n |\n| ---: | --- | ---: | ---: | ---: | ---: |\n")
            for r in rows:
                f.write(f"| {r['prompt']} | {r['engine']} | {r['median_ms']} | {r['min_ms']} | {r['max_ms']} | {r['n']} |\n")
        print(f"wrote {args.out} and {md}")


if __name__ == "__main__":
    main()
