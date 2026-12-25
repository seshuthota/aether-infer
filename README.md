# Aether

**An LLM inference engine written from scratch in Rust, built for phones.**
One library drives all three compute units of a Snapdragon SoC: the CPU
(NEON / i8mm), the Adreno GPU (Vulkan compute) and the Hexagon NPU
(HVX / HMX). There is no ggml underneath. Every kernel is hand-written for
its architecture, and every model is checked against an external reference
(PyTorch, Hugging Face `transformers` / `tokenizers`, llama.cpp) before any
of its numbers are published.

- **Text, vision and speech on the device:** chat and tool calls, image
  chat, speech to text, text to speech, and full-duplex voice conversation.
- **Faster than llama.cpp on most rows** measured on the same phone: Gemma 4
  E2B decodes at 27.7 tok/s on the CPU against llama.cpp's 12.9 (tables
  below, including the rows where llama.cpp wins).
- **A 15B mixture-of-experts model in 3 GB of RAM:** MiniCPM5-15B-A2.5B with
  its experts streamed from flash storage, 16 tok/s decode on the phone.
- **Verified, not assumed:** ~450 tests; kernels against numpy/PyTorch
  goldens, models against Hugging Face logits layer by layer, quantization
  and perplexity against llama.cpp.
- **Usable from any app:** a Rust API, a stable C ABI (`libaether.so`), an
  Android library (AAR), and `aether serve`, an OpenAI-compatible server.

**Status: 0.1.0, pre-release.** Verified end to end on a PC and on an iQOO 13
(Snapdragon 8 Elite). The Rust API is 0.x and will change before 1.0; the C
ABI (`crates/aether-capi/include/aether.h`) is the surface meant to stay
stable. Not on crates.io yet, and there are no prebuilt binaries: build from
source.

How the engine was built, concept by concept and with every measurement, is
written up on the companion site: <https://seshuthota.github.io/Aether/>
(source: [seshuthota/Aether](https://github.com/seshuthota/Aether)).

## What it runs

| Capability | Models | Backends |
| --- | --- | --- |
| Text chat, tool calls | Gemma 4 E2B, Gemma 3 (270M, 1B), LFM3-1.7B, Qwen3.5, Qwen3 (0.6B, 1.7B), Qwen2.5, Llama 3.2 (1B, 3B), SmolLM2, llama2.c | CPU for all; GPU and DSP for Gemma 4, LFM3, Qwen2.5, SmolLM2 |
| Mixture of experts | MiniCPM5-15B-A2.5B, experts streamed from flash with a learned read-ahead predictor | CPU |
| Looped latent reasoning | Nemotron-Labs Dory2.0-4B: 1 to 4 loops per token, chosen at load (`--loops`) or changed in a session (`Session::set_loops`) | CPU; prompts on the DSP |
| 1-bit and ternary weights | PrismML Bonsai (ggml `Q1_0`, `Q2_0`) | CPU |
| Image chat | LFM3-VL (Qwen3.5's vision encoder for typed decisions) | CPU, GPU, DSP |
| Speech to text | Whisper (tiny, base, small; timestamps, long audio), Moonshine Streaming (tiny, small) | CPU; Whisper also on the GPU and DSP |
| Text to speech | Qwen3-TTS 0.6B (nine voices, streamed audio) | CPU |
| Full-duplex voice | LFM3-Audio-2B: listens and speaks at the same time | CPU, GPU, DSP |
| Typed decisions | choice / score / yes-no with calibrated probabilities from one forward pass | CPU |

Formats: f32, f16, bf16, Q8_0, Q4_0, Q5_0, the K-quants Q4_K and Q6_K
(Q4_K_M), and Q1_0 / Q2_0. Read from GGUF files (including Hugging Face's
`convert_hf_to_gguf.py` output), Hugging Face checkpoint directories
(`config.json` + `tokenizer.json` + safetensors, quantized at load time with
`-q`) and llama2.c `.bin` files. Chat templates are read from the model and
match `apply_chat_template` in text and token ids.

## Measured against llama.cpp

iQOO 13 (Snapdragon 8 Elite), both engines on the same phone with the same
flags (`-p 64,256,512 -n 128 -d 0,512 -r 5`), rounds in alternating engine
order, the SoC cooled below 45 °C before every run. Median tok/s, measured
2026-11-06/07 (llama.cpp `d02b4c0d6` on the CPU, `d00685831` OpenCL on the
GPU). Method: [`docs/benchmarks.md`](docs/benchmarks.md); full tables with
min–max:
[`Aether/results/release/`](https://github.com/seshuthota/Aether/blob/main/results/release/README.md).

**CPU** (6 threads, cores 2–7):

| model | prompt 512 (aether / llama.cpp) | decode 128 (aether / llama.cpp) |
| --- | --- | --- |
| Qwen2.5-0.5B Q4_0 | 674 / **730** | 180.5 / 182.9 |
| Qwen2.5-0.5B Q4_K_M | **482** / 168 | **113.4** / 94.7 |
| LFM3-1.7B Q4_K_M | 132.6 / **139.1** | **45.7** / 41.6 |
| Gemma 4 E2B Q4_K_M | **75.6** / 36.3 | **27.7** / 12.9 |

**Adreno 830 GPU** (aether's Vulkan, llama.cpp's OpenCL with `-ngl 99`):

| model | prompt 512 (aether / llama.cpp) | decode 128 (aether / llama.cpp) |
| --- | --- | --- |
| Qwen2.5-0.5B Q4_0 | **1315** / 1199 | **91.0** / 59.4 |
| Qwen2.5-0.5B Q4_K_M | **959** / 124 | **72.1** / 9.8 |

Where llama.cpp is faster, the table says so: its CPU prompt on Qwen Q4_0
(by about 8 % at 512 tokens) and on LFM3 (5–29 %, most at short prompts).
The GPU Q4_K_M rows compare against an OpenCL build without a fast Q4_K
path.

**Hexagon NPU** (aether only: llama.cpp's Hexagon build aborts on this phone
and cannot load Gemma 4):

- Qwen2.5-0.5B Q4_0: prompt 755 tok/s (241 tokens, HMX), decode 123 tok/s
  ([phase-l5](https://github.com/seshuthota/Aether/blob/main/results/phase-l5.md)).
- Gemma 4 E2B Q4_0: prompt 193 tok/s at 128 tokens, decode 24.5 tok/s
  ([phase-gemma4](https://github.com/seshuthota/Aether/blob/main/results/phase-gemma4.md)).
- LFM3-1.7B Q4_K_M: prompt 370 tok/s at 192 tokens (HMX), decode 26 tok/s;
  perplexity 24.8266 against llama.cpp's 24.8278
  ([phase-lfm3-devices](https://github.com/seshuthota/Aether/blob/main/results/phase-lfm3-devices.md)).

**MiniCPM5-15B-A2.5B** (MoE, 2026-12-10): with a 3 GB memory budget and the
experts read from flash on demand, decode runs at 16.0 tok/s (12.3 tok/s at
2 GB); memory-mapped, aether decodes at 20.2 tok/s against llama.cpp's 12.3.
Decode is now bound by flash bandwidth (2.9 of 3.5 GB/s)
([`plans/minicpm5-moe.md`](plans/minicpm5-moe.md)).

## What is verified

- Every kernel against numpy / PyTorch goldens; every model against Hugging
  Face's logits layer by layer; quantization formats, perplexity and KL
  divergence against llama.cpp.
- CPU: all models above, all formats, NEON + i8mm fast paths, threading.
- GPU (Vulkan, Adreno 830): Qwen2.5 / SmolLM2, Llama-style models, Gemma 4
  E2B and LFM3-1.7B; Q4_0 and Q4_K_M.
- NPU (Hexagon v79): Qwen2.5, SmolLM2, Gemma 4 E2B and LFM3-1.7B on the phone,
  checked for perplexity and KL against the GPU and llama.cpp's CPU; the
  attention and element-wise kernels also on the SDK simulator.
- Whisper: features, every encoder and decoder block, logits, greedy tokens,
  timestamps and long-form segments against `transformers`.
- Engine code is original: other engines are used only as references to
  check numbers against, never as code to copy.

## Quick start

```sh
git clone https://github.com/seshuthota/aether-infer && cd aether-infer
cargo build --release                    # CPU only; add --features vulkan for the Adreno GPU

tools/fetch_models.sh qwen2.5            # fetches Qwen2.5-0.5B-Instruct and makes a GGUF
./target/release/aether run -m qwen2.5-0.5b-q4_0.gguf -cnv -p "Why is the sky blue?" --temp 0 -n 128 -t 6
./target/release/aether bench -m qwen2.5-0.5b-q4_0.gguf -p 256 -n 128 -t 6
./target/release/aether serve -m qwen2.5-0.5b-q4_0.gguf          # OpenAI-compatible server
```

Rust 1.98 or newer. On x86 the kernels are scalar: correct, but slow. The
engine is built for ARM64. The subcommands (`run`, `bench`, `perplexity`,
`quantize`, `imatrix`, `serve`, `transcribe`) take llama.cpp's and
whisper.cpp's flags, so existing command lines carry over:
[`docs/llama-cpp-migration.md`](docs/llama-cpp-migration.md).

From Rust (add `aether-infer = { git = "https://github.com/seshuthota/aether-infer" }`):

```rust
use aether::{Backend, GenerateOptions, LoadOptions, Model};

fn main() -> Result<(), aether::Error> {
    let model = Model::load("qwen2.5-0.5b-q4_0.gguf", &LoadOptions {
        backend: Backend::Cpu { cores: Some(vec![2, 3, 4, 5, 6, 7]) },
        context: 4096,
        ..Default::default()
    })?;
    let mut session = model.session()?;
    let stats = session.generate("Why is the sky blue?", &GenerateOptions {
        chat: true, temperature: Some(0.0), max_tokens: 128, ..Default::default()
    }, |piece| { print!("{}", String::from_utf8_lossy(piece)); true })?;
    eprintln!("\n{:.1} tok/s", stats.decode_tokens as f64 / stats.decode.as_secs_f64());
    Ok(())
}
```

`Backend::Gpu`, `Backend::Dsp` and `Backend::GpuWithCpuDecode` (prompt on the
GPU, decode on the CPU) select the other backends. A build without their
feature returns `ErrorKind::Unsupported`.

## Building for a phone

- `vulkan`: needs `glslc` at build time (on PATH or from the NDK) and a
  Vulkan loader at run time.
- `hexagon`: needs your own Hexagon SDK and `qaic` (see
  [`docs/backends.md`](docs/backends.md)). Unsigned DSP modules load on some
  devices only, so the CPU and GPU are the portable paths.
- Copy `.cargo/config.toml.example` to `.cargo/config.toml` and set your NDK
  path: it sets the Android linker and runs tests on the phone through
  `scripts/adb-run.sh`. Always benchmark with `--release`.

## Documentation

| Topic | Doc |
| --- | --- |
| Build, fetch a model, first run | [Getting started](docs/getting-started.md) |
| Coming from llama.cpp | [Migration](docs/llama-cpp-migration.md) |
| OpenAI-compatible server | [`aether serve`](docs/serve.md) |
| Tool calls | [Tools](docs/tools.md) |
| Images in chat | [Vision](docs/vision.md) |
| Speech to text / text to speech | [Speech](docs/speech.md), [TTS](docs/text-to-speech.md) |
| Full-duplex voice | [Duplex](docs/duplex.md) |
| Typed decisions | [Decision models](docs/decision.md) |
| CPU, GPU and NPU backends | [Backends](docs/backends.md) |
| Internals | [Architecture](docs/architecture.md) |
| C ABI for apps and bindings | [C API](docs/c-api.md) |
| Numbers and how to rerun them | [Benchmarks](docs/benchmarks.md) |

## Repository layout

- `crates/aether/`: the library. `src/api.rs` is the public `Model` /
  `Backend` / `Session` API; formats, tokenizers, models and kernels are
  internal. `shaders/` (Vulkan) and `dsp/` (Hexagon) are built by `build.rs`.
- `crates/aether-capi/`: the C ABI, built as `libaether.so` with
  `include/aether.h`.
- `crates/aether-cli/`: the `aether` binary.
- `android/`: the Android library (AAR) and a sample chat app. The full app
  built on the engine is [aether-chat](https://github.com/seshuthota/aether-chat).
- `bench/`: the micro-benchmarks and the llama.cpp comparisons behind every
  published number.
- `tools/`: Python generators for the reference outputs the tests check
  against.
- `plans/`: the design notes and measurements for each feature, written as
  the work was done.

## License

MIT OR Apache-2.0, at your option: see `LICENSE-MIT` and `LICENSE-APACHE`.
The Unicode tables in `crates/aether/src/tokenizer/unicode_tables.rs` come
from the Unicode Character Database (`LICENSE-UNICODE`).

Model weights are never shipped; each model keeps its own license (Gemma has
its own terms of use, and LFM3-Audio's full-duplex weights are licensed for
non-commercial use only).
