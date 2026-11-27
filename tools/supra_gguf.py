"""Supra2.5's GGUFs with the tokenizer named right (plans/supra.md).

    PYTHONPATH=$LLAMA_CPP/gguf-py tools/.venv/bin/python -I tools/supra_gguf.py \
        hostdata/Supra2.5-Pro-Instruct/tokenizer.json \
        testdata/gguf/Supra2.5-65M.Q8_0.gguf testdata/gguf/Supra2.5-65M-fixed.Q8_0.gguf

The published files (and llama.cpp's converter, which does not know the
tokenizer's hash) say `tokenizer.ggml.pre = default`, so llama.cpp splits
text with its default regex. The tokenizer.json's regex is exactly
llama.cpp's `qwen35`; it has no normalizer, so the checkpoint's
tokenizer.json also goes in as the GGUF spec's `tokenizer.huggingface.json`,
which Aether tokenizes from and llama.cpp ignores. Tensors and every other
key are copied unchanged, by gguf-py's own `gguf_new_metadata` copier.
"""

import sys
from pathlib import Path

import gguf
from gguf.scripts.gguf_new_metadata import MetadataDetails, copy_with_new_metadata


def main() -> None:
    tok_json, src, dst = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    reader = gguf.GGUFReader(src, "r")
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    pre = reader.fields[gguf.Keys.Tokenizer.PRE].contents()
    assert pre in ("default", "qwen35"), f"{src}: tokenizer.ggml.pre is {pre!r}"
    writer = gguf.GGUFWriter(dst, arch=arch, endianess=reader.endianess)
    alignment = reader.fields.get(gguf.Keys.General.ALIGNMENT)
    if alignment is not None:
        writer.data_alignment = alignment.contents()
    new = {
        gguf.Keys.Tokenizer.PRE: MetadataDetails(gguf.GGUFValueType.STRING, "qwen35"),
        gguf.Keys.Tokenizer.HF_JSON: MetadataDetails(gguf.GGUFValueType.STRING, tok_json.read_text(encoding="utf-8")),
    }
    copy_with_new_metadata(reader, writer, new, [])
    print(f"{dst}: tokenizer.ggml.pre {pre} -> qwen35, tokenizer.huggingface.json {tok_json.stat().st_size} bytes")


if __name__ == "__main__":
    main()
