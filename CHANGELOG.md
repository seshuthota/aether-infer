# Changelog

The format is a plain list per release; this file starts with the split of
the engine out of its learning journal (2026-11-05). The C ABI
(`include/aether.h`) is the stable surface; the Rust API stays 0.x and may
change between minor versions.

## Unreleased

First public version, `0.1.0`.

### Models

- llama2.c (`stories15M`): `.bin` weights + `tokenizer.bin`.
- SmolLM2 (135M, 360M): byte-level BPE, ChatML.
- Qwen2.5 (0.5B): byte-level BPE, ChatML, base and instruct.
- LFM3 (1.7B): hybrid conv / attention layers, reasoning turn.
- Gemma 4 E2B (text): per-layer head sizes, sliding window,
  SentencePiece-style BPE, channel delimiters. Verified on the PC on the
  CPU and the GPU; the phone checks and the full DSP path are open.

### Formats

- GGUF, Hugging Face checkpoint directories (`config.json`,
  `tokenizer.json`, safetensors) and llama2.c `.bin`.
- f32, f16, bf16, Q8_0, Q4_0, Q5_0, and the K-quants Q4_K / Q6_K (Q4_K_M),
  byte-compatible with llama.cpp's; importance-matrix quantization
  (`aether-quantize --imatrix`, `aether-imatrix`).

### Backends

- CPU: scalar + NEON, dotprod and i8mm fast paths, one thread per core.
- GPU: Vulkan compute on the Adreno (Q4_0, Q4_K_M), decode and batched
  prompt passes, prompt lookup decoding.
- Hexagon DSP (v79): HVX decode kernels, HMX batched prefill, FastRPC;
  unsigned modules load on some phones only.

### Decoding

- Greedy and temperature / top-k / top-p sampling, matching llama2.c's on
  the same seed; chat templates per family; a thinking-span filter.
- Speculative decoding: prompt lookup and a draft model, with a draft
  length that adapts to acceptance.

### Interfaces

- CLI (`aether`): generate / chat, `--ppl`, `--kl`, `--gpu`, `--dsp`,
  lookup and draft-model decoding.
- C ABI (`libaether.so`, `include/aether.h`) and an Android sample app
  (CPU, GPU, DSP).
- Examples on the public API: `generate` (greedy, reply streamed),
  `chat` (chat template, system message, backend as an option) and
  `examples/c/smoke.c` for the C ABI. A logits example waits for the
  low-level layer.

### Testing

- Goldens from `tools/` (llama2.c, numpy, Hugging Face `transformers` /
  `tokenizers`, llama.cpp); the large ones are regenerated, not committed.
- CI on the host: `cargo test` with stories15M, the kernel references and
  the NFC cases, run with `AETHER_REQUIRED_GOLDENS` so a missing golden
  fails instead of skipping; `cargo clippy`; and an `aarch64-linux-android`
  check. The phone suite and the big-model checks are the release
  checklist, run from `scripts/` and `bench/`.

### Not yet

- Issue templates and `docs/` come with the restructure plan's R3 step.
- The low-level layer exists (`Session::eval`, `Sampler`, `Session::piece`),
  but the CLI and the C ABI still drive the session types directly; they move
  onto it with R2, and `ErrorKind::Backend` is not returned before then.
