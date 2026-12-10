"""plans/minicpm5-moe.md M0a: expert-cache hit rates and next-layer prediction from the routing traces.

    PYTHONPATH=$LLAMA_CPP/gguf-py tools/.venv/bin/python -I tools/moe_trace/analyze.py \
        hostdata/minicpm5/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf hostdata/minicpm5/trace [--flash-gbs 2.0] [--ram-gbs 20]

Reads every OUT/<chat>/ the trace tool wrote. Reports:
  1. the router recomputed from the traced hidden states (RMSNorm with the
     layer's ffn_norm, sigmoid(W x), top 16 of score + bias) against the
     experts llama.cpp chose: a check of the trace and of our reading of
     the router, before anything is built on it;
  2. next-layer prediction: layer l+1's (and l+2's) router applied to layer
     l's hidden state before its FFN norm (the state the engine has after
     layer l's attention), recall of the real choice, also when the top
     16 + extra are predicted;
  3. expert-cache hit rates on the generated tokens, the cache warmed by the
     prompt as it was processed: one LRU shared by all layers (byte budget),
     one LRU a layer (the budget split evenly), and a static cache of each
     layer's most used experts (chosen in-sample: an optimistic bound);
  4. flash MB and a tok/s estimate a generated token, from the GGUF's real
     tensor sizes: resident bytes + hit experts at the RAM bandwidth, missed
     experts at the flash bandwidth (serial: no overlap), and the same if
     the predicted part of the misses overlaps the layer's compute.
"""

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

BUDGETS_GB = [1.0, 1.5, 2.0, 3.0, 4.0]


def load_model(path):
    r = GGUFReader(path)
    t = {x.name: x for x in r.tensors}
    n_layer = 1 + max(int(n.split(".")[1]) for n in t if n.startswith("blk."))
    first_moe = min(int(n.split(".")[1]) for n in t if n.endswith("ffn_gate_inp.weight"))

    def f32(name):
        x = t[name]
        a = dequantize(x.data, x.tensor_type)
        return np.asarray(a, dtype=np.float32).reshape([int(d) for d in reversed(x.shape)])

    router = {}
    for l in range(first_moe, n_layer):
        router[l] = (f32(f"blk.{l}.ffn_norm.weight"), f32(f"blk.{l}.ffn_gate_inp.weight"), f32(f"blk.{l}.exp_probs_b.bias"))
    n_expert = router[first_moe][1].shape[0]
    expert_bytes = {}
    routed = 0
    for l in range(first_moe, n_layer):
        b = sum(int(t[f"blk.{l}.ffn_{p}_exps.weight"].n_bytes) for p in ("gate", "up", "down"))
        routed += b
        expert_bytes[l] = b / n_expert
    total = sum(int(x.n_bytes) for x in r.tensors)
    emb = int(t["token_embd.weight"].n_bytes)
    # a decode reads every non-routed tensor but the embedding table (one row)
    resident_read = total - routed - emb
    return dict(n_layer=n_layer, first_moe=first_moe, n_expert=n_expert, router=router, expert_bytes=expert_bytes,
                total=total, routed=routed, emb=emb, resident_read=resident_read)


def route(h, norm_w, W, bias, k):
    """h [T, d] f32 before the norm -> top-k expert ids [T, k] (by score + bias)."""
    x = h / np.sqrt(np.mean(h * h, axis=1, keepdims=True) + 1e-6) * norm_w
    s = 1.0 / (1.0 + np.exp(-(x @ W.T)))
    sel = s + bias
    return np.argsort(-sel, axis=1, kind="stable")[:, :k]


def load_trace(d):
    m = json.loads((d / "meta.json").read_text())
    N, L, E, k = m["n_tokens"], m["n_layer"], m["n_embd"], m["k"]
    topk = np.fromfile(d / "topk.u8", dtype=np.uint8).reshape(N, L, k)
    hid = np.memmap(d / "hid.f16", dtype=np.float16, mode="r", shape=(N, L, E))
    phase = np.fromfile(d / "phase.u8", dtype=np.uint8)
    return topk, hid, phase


class LRU:
    def __init__(self, cap_bytes):
        self.cap, self.used, self.d = cap_bytes, 0.0, OrderedDict()

    def access(self, key, size):
        if key in self.d:
            self.d.move_to_end(key)
            return True
        self.d[key] = size
        self.used += size
        while self.used > self.cap:
            _, s = self.d.popitem(last=False)
            self.used -= s
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("trace_dir")
    ap.add_argument("--flash-gbs", type=float, default=2.0)
    ap.add_argument("--ram-gbs", type=float, default=20.0)
    a = ap.parse_args()

    M = load_model(a.gguf)
    L0, L = M["first_moe"], M["n_layer"]
    eb = M["expert_bytes"]
    per_tok_experts = sum(eb[l] for l in range(L0, L)) * 16
    print(f"model: {M['total'] / 1e9:.2f} GB; routed experts {M['routed'] / 1e9:.2f} GB "
          f"({min(eb.values()) / 1e6:.2f}-{max(eb.values()) / 1e6:.2f} MB an expert); embedding {M['emb'] / 1e9:.2f} GB; "
          f"resident read a token {M['resident_read'] / 1e9:.3f} GB; experts a token {per_tok_experts / 1e9:.3f} GB")

    chats = sorted(p.parent for p in Path(a.trace_dir).glob("*/meta.json"))
    traces = {c.name: load_trace(c) for c in chats}
    n_gen = sum(int((ph == 1).sum()) for _, _, ph in traces.values())
    n_all = sum(len(ph) for _, _, ph in traces.values())
    print(f"chats: {len(traces)}, tokens {n_all}, generated {n_gen}")

    # 1. router check
    agree = tot = 0
    for topk, hid, _ in traces.values():
        for l in range(L0, L):
            nw, W, b = M["router"][l]
            pred = route(np.asarray(hid[:, l, :], dtype=np.float32), nw, W, b, 16)
            real = topk[:, l, :]
            agree += sum(len(set(p) & set(r)) for p, r in zip(pred.tolist(), real.tolist()))
            tot += real.size
    print(f"\n1. router recomputed vs llama.cpp's choice: {100 * agree / tot:.3f} % of choices equal")

    # 2. next-layer prediction
    print("\n2. prediction from layer l's hidden state before its FFN norm (generated tokens; recall of the real 16)")
    for ahead in (1, 2):
        for extra in (0, 8, 16):
            hit = tot = 0
            per_layer = []
            for l in range(max(L0 - ahead, 0), L - ahead):
                t = l + ahead
                lh = lt = 0
                for topk, hid, ph in traces.values():
                    g = ph == 1
                    nw, W, b = M["router"][t]
                    pred = route(np.asarray(hid[g, l, :], dtype=np.float32), nw, W, b, 16 + extra)
                    real = topk[g, t, :]
                    lh += sum(len(set(p) & set(r)) for p, r in zip(pred.tolist(), real.tolist()))
                    lt += real.size
                per_layer.append(lh / lt)
                hit += lh
                tot += lt
            pl = np.array(per_layer)
            print(f"  l+{ahead}, top {16 + extra}: recall {100 * hit / tot:.1f} % (layers min {100 * pl.min():.1f}, median {100 * np.median(pl):.1f})")

    # 3./4. caches
    print(f"\n3./4. expert caches, generated tokens (cache warmed by the prompt); flash {a.flash_gbs} GB/s, RAM {a.ram_gbs} GB/s")
    print(f"  all resident: {(M['resident_read'] + per_tok_experts) / 1e9:.3f} GB a token, {a.ram_gbs * 1e9 / (M['resident_read'] + per_tok_experts):.1f} tok/s at most")
    # predicted part of each generated token's misses (l+1 from l, top 16)
    pred_sets = {}
    for name, (topk, hid, ph) in traces.items():
        g = np.nonzero(ph == 1)[0]
        ps = {}
        for t in range(L0 + 1, L):
            nw, W, b = M["router"][t]
            ps[t] = route(np.asarray(hid[g, t - 1, :], dtype=np.float32), nw, W, b, 16)
        pred_sets[name] = (g, ps)
    freq = np.zeros((L, M["n_expert"]))
    for topk, _, _ in traces.values():
        for l in range(L0, L):
            np.add.at(freq[l], topk[:, l, :].ravel(), 1)
    for kind in ("shared LRU", "per-layer LRU", "static top"):
        for gb in BUDGETS_GB:
            cap = gb * 1e9
            hits = acc = 0
            miss_b = miss_unpred_b = hit_b = 0.0
            for name, (topk, hid, ph) in traces.items():
                if kind == "shared LRU":
                    caches = {l: c for c in [LRU(cap)] for l in range(L0, L)}
                elif kind == "per-layer LRU":
                    caches = {l: LRU(cap / (L - L0)) for l in range(L0, L)}
                else:
                    keep = {}
                    for l in range(L0, L):
                        n = int(cap / (L - L0) / eb[l])
                        keep[l] = set(np.argsort(-freq[l])[:n].tolist())
                g_idx, ps = pred_sets[name]
                gpos = {int(i): j for j, i in enumerate(g_idx)}
                for i in range(len(ph)):
                    gen = ph[i] == 1
                    for l in range(L0, L):
                        for e in topk[i, l].tolist():
                            if kind == "static top":
                                h = e in keep[l]
                            else:
                                h = caches[l].access((l, e), eb[l])
                            if gen:
                                acc += 1
                                if h:
                                    hits += 1
                                    hit_b += eb[l]
                                else:
                                    miss_b += eb[l]
                                    if l == L0 or e not in set(ps[l][gpos[i]].tolist()):
                                        miss_unpred_b += eb[l]
            mb = miss_b / n_gen
            ram_t = (M["resident_read"] + hit_b / n_gen) / (a.ram_gbs * 1e9)
            serial = 1.0 / (ram_t + mb / (a.flash_gbs * 1e9))
            # predicted misses read under the previous layer's compute: only
            # the unpredicted ones wait, unless the flash time is the larger
            overlap = 1.0 / max(ram_t + (miss_unpred_b / n_gen) / (a.flash_gbs * 1e9), mb / (a.flash_gbs * 1e9))
            print(f"  {kind:14s} {gb:3.1f} GB: hit {100 * hits / acc:5.1f} %, flash {mb / 1e6:6.1f} MB a token, "
                  f"~{serial:5.1f} tok/s serial, ~{overlap:5.1f} with prefetch")


if __name__ == "__main__":
    main()
