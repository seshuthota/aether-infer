"""Merge LFM3-Audio-2B-Full-Duplex's LoRA into the GGUFs, in F32 (plans/lfm3-duplex.md, D1).

    tools/.venv/bin/python -I tools/merge_lfm3_duplex.py \
        hostdata/lfm3-audio/hf/model.safetensors \
        hostdata/lfm3-duplex/adapter/adapter_model.safetensors \
        hostdata/lfm3-audio/gguf/LFM3-Audio-2B-BF16.gguf \
        hostdata/lfm3-audio/gguf/mmproj-LFM3-Audio-2B-F16.gguf \
        hostdata/lfm3-duplex/gguf [--peft]

Writes `LFM3-Duplex-2B-F32.gguf` and `mmproj-LFM3-Duplex-F32.gguf` next to
`merge-report.json`, and merges `W' = W + (alpha/r)·B·A` in f32 into the 163
tensors the adapter targets (142 in the LM, 21 in the depth decoder).

- `W` is the HF checkpoint's value (bf16 widened to f32), not the input GGUF's
  copy: the F16 mmproj holds bf16 values rounded to F16, and its subnormal
  ones (|x| < 6.1e-5) are not bit-identical to the checkpoint's.
- The 163 merged tensors are written as F32; every other tensor keeps its
  dtype and data bytes. The file is rewritten because their size changes; the
  header and the metadata block are copied byte for byte, and after the write
  every untouched tensor's bytes and every merged tensor's values are read
  back and checked.
- For every target the transform T (identity, a transpose, a q/k head-half
  row swap, or the block order of a fused conv's in_proj) is found by
  comparing T(HF base), rounded to the file's dtype, with the GGUF base bit
  for bit. A target with no exact T stops the run.
- `--peft` also loads the model with transformers, merges with peft's own
  `merge_and_unload()` in f32 and compares all 163 tensors with the merged
  values (about 10 GB of RAM; run it alone).

The input GGUFs are memory-mapped and tensors are merged and written one at a
time, so the run holds one matrix, not the model. `merge-report.json` has,
per tensor, the GGUF name, the transform, the base residual, and the BF16
rounding loss `‖bf16(W') − W'‖ / ‖Δ‖` that writing BF16 would add.
"""

import argparse
import json
import mmap
import struct
from pathlib import Path

import numpy as np
from safetensors import safe_open

GGML_F32, GGML_F16, GGML_BF16 = 0, 1, 30
SIZES = {GGML_F32: 4, GGML_F16: 2, GGML_BF16: 2}
NAMES = {GGML_F32: "F32", GGML_F16: "F16", GGML_BF16: "BF16"}
KV_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

LM_MAP = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "feed_forward.w1": "ffn_gate",
    "feed_forward.w2": "ffn_down",
    "feed_forward.w3": "ffn_up",
    "conv.in_proj": "shortconv.in_proj",
    "conv.out_proj": "shortconv.out_proj",
}
DEPTH_MAP = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_out",
    "feed_forward.w1": "ffn_gate",
    "feed_forward.w2": "ffn_down",
    "feed_forward.w3": "ffn_up",
}
GOLD_ROWS = {
    "language_model.layers.2.self_attn.q_proj.weight": [0, 1, 1024],
    "language_model.layers.0.conv.in_proj.weight": [0, 1, 3, -1],
    "depth_decoder.model.layers.0.self_attn.k_proj.weight": None,
}


def align_up(n, a):
    return (n + a - 1) // a * a


def round_to(x, typ):
    if typ == GGML_F32:
        return x
    if typ == GGML_F16:
        return x.astype(np.float16).astype(np.float32)
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)


class Gguf:
    """A GGUF file, memory-mapped: the header and KV block, the alignment, and the tensor table."""

    def __init__(self, path):
        self.path = path
        self.file = open(path, "rb")
        self.data = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        magic, version, n_tensors, n_kv = struct.unpack_from("<4sIQQ", self.data, 0)
        if magic != b"GGUF" or version != 3:
            raise SystemExit(f"{path}: not a GGUF v3 file")
        off, align = 24, 32

        def read_str(o):
            n, = struct.unpack_from("<Q", self.data, o)
            return self.data[o + 8 : o + 8 + n].decode("utf-8"), o + 8 + n

        for _ in range(n_kv):
            key, off = read_str(off)
            typ, = struct.unpack_from("<I", self.data, off)
            off += 4
            if typ == 8:
                _, off = read_str(off)
            elif typ == 9:
                sub, count = struct.unpack_from("<IQ", self.data, off)
                off += 12
                if sub == 8:
                    for _ in range(count):
                        _, off = read_str(off)
                else:
                    off += KV_SIZES[sub] * count
            else:
                if key == "general.alignment":
                    align = int(struct.unpack_from("<I" if typ == 4 else "<Q", self.data, off)[0])
                off += KV_SIZES[typ]
        self.kv = self.data[24:off]
        tensors = []
        for _ in range(n_tensors):
            start = off
            name, off = read_str(off)
            nd, = struct.unpack_from("<I", self.data, off)
            dims_off = off + 4
            dims = struct.unpack_from("<%dQ" % nd, self.data, dims_off)
            off = dims_off + 8 * nd
            typ, = struct.unpack_from("<I", self.data, off)
            off += 4
            prefix = self.data[start:off]
            toff, = struct.unpack_from("<Q", self.data, off)
            off += 8
            t = dict(name=name, dims=dims, typ=typ, offset=toff, prefix=prefix)
            t["n_elements"] = int(np.prod(dims, dtype=np.int64))
            t["n_bytes"] = t["n_elements"] * SIZES[typ]
            tensors.append(t)
        self.tensors = tensors
        self.by_name = {t["name"]: t for t in tensors}
        self.align = align
        self.data_start = align_up(off, align)
        for t in tensors:
            t["at"] = self.data_start + t["offset"]
        from gguf import GGUFReader

        if self.data_start != GGUFReader(str(path)).data_offset:
            raise SystemExit(f"{path}: data section at {self.data_start}, the reader says another")
        self.header = self.data[:24]

    def matrix(self, t):
        raw = self.data[t["at"] : t["at"] + t["n_bytes"]]
        shape = [int(d) for d in t["dims"]]
        if len(shape) == 1:
            if t["typ"] == GGML_F32:
                return np.frombuffer(raw, dtype=np.float32).copy()
            if t["typ"] == GGML_F16:
                return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        out_n, in_n = shape[1], shape[0]
        if t["typ"] == GGML_F32:
            return np.frombuffer(raw, dtype=np.float32).reshape(out_n, in_n).copy()
        if t["typ"] == GGML_F16:
            return np.frombuffer(raw, dtype=np.float16).reshape(out_n, in_n).astype(np.float32)
        return (np.frombuffer(raw, dtype=np.uint16).reshape(out_n, in_n).astype(np.uint32) << 16).view(np.float32)

    def raw(self, t):
        return self.data[t["at"] : t["at"] + t["n_bytes"]]


def candidates(base, want):
    yield "identity", base
    n, m = base.shape
    if (n, m) == (want.shape[1], want.shape[0]):
        yield "transpose", base.T
    for heads in (8, 16, 32, 64):
        if n % heads == 0 and (n // heads) % 2 == 0:
            h = n // heads
            v = base.reshape(heads, h, m)
            yield f"qk-half/{heads}", np.concatenate([v[:, h // 2 :], v[:, : h // 2]], 1).reshape(n, m)
    if n % 3 == 0:
        b = n // 3
        for order in ((1, 0, 2), (2, 1, 0), (0, 2, 1), (1, 2, 0), (2, 0, 1)):
            yield "blocks" + "".join(map(str, order)), np.concatenate([base[i * b : (i + 1) * b] for i in order], 0)


def find_transform(base, want, typ):
    for name, cand in candidates(base, want):
        if cand.shape == want.shape and np.array_equal(round_to(cand, typ), want):
            return name
    return None


def targets(adapter_path):
    out = []
    with safe_open(str(adapter_path), framework="pt", device="cpu") as f:
        shapes = {k.split(".lora_")[0]: f.get_slice(k).get_shape() for k in f.keys() if k.endswith("lora_A.weight")}
    for module in sorted(shapes):
        name = module.replace("base_model.model.", "")
        parts = name.split(".")
        if name.startswith("model.language_model.layers."):
            layer, mod = int(parts[3]), ".".join(parts[4:])
            out.append(dict(module=name, hf=f"lfm.model.layers.{layer}.{mod}.weight", gguf=f"blk.{layer}.{LM_MAP[mod]}.weight", where="lm"))
        elif name.startswith("model.depth_decoder.model.layers."):
            layer, mod = int(parts[4]), ".".join(parts[5:])
            out.append(dict(module=name, hf=f"depthformer.model.layers.{layer}.{mod}.weight", gguf=f"a.gen.code.blk.{layer}.{DEPTH_MAP[mod]}.weight", where="mm"))
        else:
            raise SystemExit(f"unmapped adapter module {module}")
    return out


def merged_tensor(hf, ad, t, scale):
    base = hf.get_tensor(t["hf"]).float().numpy()
    A = ad.get_tensor(f"base_model.model.{t['module']}.lora_A.weight").float().numpy()
    B = ad.get_tensor(f"base_model.model.{t['module']}.lora_B.weight").float().numpy()
    return base, base + (B @ A) * np.float32(scale)


def peft_check(a, out, todo, scale, torch, rep=None):
    """Merge with peft's own merge_and_unload() in f32 and compare all 163 tensors."""
    from peft import PeftModel
    from transformers import AutoModelForMultimodalLM

    if rep is None:
        rep = json.loads((out / "merge-report.json").read_text())
    print("peft: loading in bf16, then f32, merging", flush=True)
    model = AutoModelForMultimodalLM.from_pretrained(str(Path(a.hf).parent), dtype=torch.bfloat16, trust_remote_code=True).eval()
    model = model.float()
    model = PeftModel.from_pretrained(model, str(Path(a.adapter).parent)).merge_and_unload().eval()
    params = dict(model.named_parameters())
    files = {k: Gguf(v) for k, v in (("lm", out / "LFM3-Duplex-2B-F32.gguf"), ("mm", out / "mmproj-LFM3-Duplex-F32.gguf"))}
    worst = []
    for t in todo:
        name = t["hf"].replace("lfm.model.", "model.language_model.").replace("depthformer.model.", "model.depth_decoder.model.")
        ref = params[name].detach().float().cpu().numpy()
        ours = files[t["where"]].matrix(files[t["where"]].by_name[t["gguf"]])
        worst.append((float(np.abs(ours - ref).max()) / max(float(np.abs(ref).max()), 1e-30), t["gguf"], float(np.abs(ours - ref).max())))
    worst.sort()
    print(f"peft all {len(worst)}: max relative {worst[-1][0]:.2e} ({worst[-1][1]}), median {worst[len(worst) // 2][0]:.2e}", flush=True)
    for w in worst[:3] + worst[-3:]:
        print("  ", w, flush=True)
    rep["peft"] = dict(tensors=len(worst), max_relative=worst[-1][0], max_relative_name=worst[-1][1],
                       median_relative=worst[len(worst) // 2][0], max_abs=worst[-1][2],
                       rows=[[w[1], w[0], w[2]] for w in worst[-5:]])
    (out / "merge-report.json").write_text(json.dumps(rep, indent=1))
    del model


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("hf")
    ap.add_argument("adapter")
    ap.add_argument("lm")
    ap.add_argument("mmproj")
    ap.add_argument("out")
    ap.add_argument("--peft", action="store_true")
    ap.add_argument("--peft-only", action="store_true", help="compare the written files with peft, merging nothing")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import torch

    cfg = json.loads((Path(a.adapter).parent / "adapter_config.json").read_text())
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    if cfg.get("use_dora") or cfg.get("use_rslora"):
        raise SystemExit("DoRA/rsLoRA: not the shipped adapter")
    print(f"adapter r {cfg['r']}, alpha {cfg['lora_alpha']}, scale {scale}", flush=True)

    todo = targets(a.adapter)
    src = {}
    if not a.peft_only:
        src = {"lm": Gguf(a.lm), "mm": Gguf(a.mmproj)}
        for t in todo:
            t["file"] = src[t["where"]]
            t["tensor"] = t["file"].by_name.get(t["gguf"])
            if t["tensor"] is None:
                raise SystemExit(f"{t['gguf']}: not in the {t['where']} GGUF")
    print(f"{len(todo)} targets: {sum(1 for t in todo if t['where'] == 'lm')} LM, {sum(1 for t in todo if t['where'] == 'mm')} depth decoder", flush=True)
    if a.peft_only:
        peft_check(a, out, todo, scale, torch)
        return

    report = []
    with safe_open(a.hf, framework="pt", device="cpu") as hf, safe_open(a.adapter, framework="pt", device="cpu") as ad:
        for t in todo:
            want = t["file"].matrix(t["tensor"])
            base = hf.get_tensor(t["hf"]).float().numpy()
            name = find_transform(base, want, t["tensor"]["typ"])
            if name is None:
                raise SystemExit(f"{t['gguf']}: no exact transform of {t['hf']} ({base.shape} -> {want.shape}, {NAMES[t['tensor']['typ']]})")
            _, w = merged_tensor(hf, ad, t, scale)
            delta = w - base
            t["transform"] = name
            t["loss"] = float(np.linalg.norm(round_to(w, GGML_BF16) - w) / max(np.linalg.norm(delta), 1e-30))
            report.append(dict(gguf=t["gguf"], where=t["where"], hf=t["hf"], shape=list(int(d) for d in w.shape), transform=name,
                               base_dtype=NAMES[t["tensor"]["typ"]],
                               base_residual=float(np.abs(want - round_to(base, t["tensor"]["typ"])).max()),
                               bf16_loss=t["loss"], delta_norm=float(np.linalg.norm(delta)), weight_norm=float(np.linalg.norm(w))))
            if len(report) % 40 == 0:
                print(f"  {len(report)} checked", flush=True)

    def write(kind, path):
        s = src[kind]
        layout, pos = [], 0
        for t in s.tensors:
            newtyp = GGML_F32 if any(x["gguf"] == t["name"] for x in todo) else t["typ"]
            pos = align_up(pos, s.align)
            layout.append((t, newtyp, pos))
            pos += t["n_elements"] * SIZES[newtyp]
        info = bytearray()
        for t, newtyp, off in layout:
            # the prefix ends with the input's 4-byte dtype: replace it, then the offset
            info += t["prefix"][:-4] + struct.pack("<I", newtyp) + struct.pack("<Q", off)
        head = bytearray(s.header + s.kv + bytes(info))
        head += b"\0" * (align_up(len(head), s.align) - len(head))
        with open(path, "wb") as f:
            f.write(head)
            written = len(head)
            for i, (t, newtyp, off) in enumerate(layout):
                if written - s.data_start != off:
                    raise SystemExit(f"{path}: layout drift at {t['name']}")
                hit = next((x for x in todo if x["gguf"] == t["name"]), None)
                if hit is not None:
                    _, w = merged_tensor(hf_file, ad_file, hit, scale)
                    f.write(w.astype("<f4").tobytes())
                else:
                    f.write(s.raw(t))
                written += t["n_elements"] * SIZES[newtyp]
                if i + 1 < len(layout):
                    pad = align_up(written, s.align) - written
                    f.write(b"\0" * pad)
                    written += pad
        print(f"{Path(path).name}: {len(layout)} tensors, {len(todo) and sum(1 for x in todo if x['where'] == kind)} merged f32, "
              f"{Path(path).stat().st_size / 1e9:.2f} GB", flush=True)

    with safe_open(a.hf, framework="pt", device="cpu") as hf_file, safe_open(a.adapter, framework="pt", device="cpu") as ad_file:
        write("lm", out / "LFM3-Duplex-2B-F32.gguf")
        write("mm", out / "mmproj-LFM3-Duplex-F32.gguf")

    # read back: metadata and untouched bytes identical, merged tensors are ours
    for kind, path in (("lm", out / "LFM3-Duplex-2B-F32.gguf"), ("mm", out / "mmproj-LFM3-Duplex-F32.gguf")):
        s, o = src[kind], Gguf(path)
        if o.kv != s.kv or o.header != s.header:
            raise SystemExit(f"{path}: header or metadata changed")
        untouched = merged = 0
        with safe_open(a.hf, framework="pt", device="cpu") as hf, safe_open(a.adapter, framework="pt", device="cpu") as ad:
            for t in s.tensors:
                nt = o.by_name[t["name"]]
                hit = next((x for x in todo if x["gguf"] == t["name"]), None)
                if [int(d) for d in nt["dims"]] != [int(d) for d in t["dims"]] or (nt["typ"] != (GGML_F32 if hit else t["typ"])):
                    raise SystemExit(f"{path}: {t['name']} changed shape or type")
                if hit is None:
                    if o.raw(nt) != s.raw(t):
                        raise SystemExit(f"{path}: {t['name']} data changed")
                    untouched += 1
                else:
                    _, w = merged_tensor(hf, ad, hit, scale)
                    if not np.array_equal(o.matrix(nt), w):
                        raise SystemExit(f"{path}: {t['name']} is not the merged f32 tensor")
                    merged += 1
        print(f"{path.name}: {untouched} untouched byte for byte, {merged} merged tensors verified", flush=True)

    gold_rows = []
    gold = Path("testdata/lfm3-duplex/merged.safetensors")
    if gold.exists():
        from safetensors.numpy import load_file

        g = load_file(str(gold))
        with safe_open(a.hf, framework="pt", device="cpu") as hf, safe_open(a.adapter, framework="pt", device="cpu") as ad:
            for suffix, rows in GOLD_ROWS.items():
                key = f"merged.{suffix}"
                if key not in g:
                    continue
                hit = next(x for x in todo if x["hf"].replace("lfm.model.", "language_model.").replace("depthformer.model.", "depth_decoder.model.") == suffix)
                _, w = merged_tensor(hf, ad, hit, scale)
                want = w if rows is None else w[rows]
                gold_rows.append([key, float(np.abs(g[key] - want).max())])
        print("D0 peft rows:", gold_rows, flush=True)

    rep = dict(scale=scale, adapter_r=cfg["r"], adapter_alpha=cfg["lora_alpha"], targets=len(report), tensors=report, gold=gold_rows)
    (out / "merge-report.json").write_text(json.dumps(rep, indent=1))

    if a.peft:
        peft_check(a, out, todo, scale, torch, rep)


if __name__ == "__main__":
    main()
