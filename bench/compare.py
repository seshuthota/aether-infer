#!/usr/bin/env python3
"""One Markdown table from llama-bench and aether bench JSON.

    bench/compare.py llama.cpp:r1-llama.json aether:r1-aether.json \
                     aether:r2-aether.json llama.cpp:r2-llama.json > table.md

Each argument is ENGINE:FILE, FILE the output of `llama-bench -o json` or
`aether bench -o json` (the same columns). Records are matched on the model
file's name, the backend class (CPU, GPU, NPU), the thread count and the
test (n_prompt, n_gen, n_depth); the samples of every file for one engine
(the rounds of docs/benchmarks.md) are pooled. Each cell is the median
tokens per second with the min and max, as the method reports them, and the
last column is Aether's median over llama.cpp's.

Only the standard library: no install needed.
"""

import json
import os
import statistics
import sys
from collections import defaultdict


def backend_class(rec):
    """CPU, GPU or NPU from llama-bench's `backends` and `n_gpu_layers`."""
    b = rec.get("backends", "").lower()
    if any(k in b for k in ("hexagon", "htp", "npu")):
        return "NPU"
    if rec.get("n_gpu_layers", 0) == 0 or b in ("cpu", ""):
        return "CPU"
    return "GPU"


def test_name(p, g, d):
    name = f"pp{p}" if g == 0 else f"tg{g}" if p == 0 else f"pp{p}+tg{g}"
    return name + (f" @ d{d}" if d else "")


def load(args):
    cells = defaultdict(lambda: defaultdict(list))
    engines = []
    for arg in args:
        engine, sep, path = arg.partition(":")
        if not sep:
            sys.exit(f"{arg}: expected ENGINE:FILE (e.g. llama.cpp:run1.json)")
        if engine not in engines:
            engines.append(engine)
        with open(path) as f:
            text = f.read().strip()
        # -o json is one array; -o jsonl one object per line.
        recs = json.loads(text) if text.startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
        for r in recs:
            key = (
                os.path.basename(r["model_filename"].rstrip("/")),
                backend_class(r),
                r["n_threads"],
                r["n_prompt"],
                r["n_gen"],
                r.get("n_depth", 0),
            )
            cells[key][engine].extend(r["samples_ts"])
    return cells, engines


def cell(samples):
    if not samples:
        return "—"
    return f"{statistics.median(samples):.1f} ({min(samples):.1f}–{max(samples):.1f})"


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0 if len(sys.argv) > 1 else 2)
    cells, engines = load(sys.argv[1:])
    head = ["model", "backend", "threads", "test"] + [f"{e} t/s" for e in engines]
    ratio = len(engines) == 2
    if ratio:
        head.append(f"{engines[1]} / {engines[0]}")
    print("| " + " | ".join(head) + " |")
    print("| " + " | ".join("---" if i < 2 else "---:" for i in range(len(head))) + " |")
    for key in sorted(cells, key=lambda k: (k[0], k[1], k[2], k[5], k[4] > 0, k[3], k[4])):
        model, be, threads, p, g, d = key
        row = [model, be, str(threads), test_name(p, g, d)] + [cell(cells[key][e]) for e in engines]
        if ratio:
            a, b = (cells[key][e] for e in engines)
            row.append(f"{statistics.median(b) / statistics.median(a):.2f}×" if a and b else "—")
        print("| " + " | ".join(row) + " |")
    print()
    print("Median tokens per second (min–max over every repetition of every round).")


if __name__ == "__main__":
    main()
