# Aether

An LLM inference engine written from scratch in Rust, for Snapdragon
phones: the CPU (NEON / i8mm), the Adreno GPU (Vulkan compute) and the
Hexagon NPU/DSP (HVX / HMX), in one library. There is no ggml underneath;
every kernel is hand-written per architecture, and every model is checked
against an external reference (PyTorch, Hugging Face `transformers` /
`tokenizers`, llama.cpp) before its numbers are published.

**Status: 0.1.0, pre-release.** The engine runs and is verified end to end
on the PC and on an iQOO 13 (Snapdragon 8 Elite); the public Rust API is
still 0.x and will move around until 1.0. The C ABI
(`crates/aether-capi/include/aether.h`) is the surface meant to stay
stable.

## Install

The library is the crate `aether-infer`; the code imports it as `aether`:

```toml
[dependencies]
aether-infer = "0.1"                                     # CPU
# aether-infer = { version = "0.1", features = ["vulkan"] }   # + Adreno / Vulkan GPU, needs glslc to build
```

Rust 1.98 or newer. Each release on GitHub also carries the CLI with
`libaether.so` and `aether.h` for Android arm64, Linux arm64 and Linux
x86-64 (built with `vulkan`), the Android library as an `.aar`, and
`SHA256SUMS`. The Hexagon DSP backend is built from source with your own
Hexagon SDK (`docs/backends.md`). On x86 the kernels are scalar: correct,
and slow.

## Quick start

Built and run on the phone or the PC. Model files are not shipped:
`tools/fetch_models.sh qwen2.5` fetches Qwen2.5-0.5B-Instruct from
Hugging Face (`Qwen/Qwen2.5-0.5B-Instruct`) and makes the GGUF with
llama.cpp's converter; `tools/fetch_models.sh stories15m` fetches
stories15M and its `tokenizer.bin` from llama2.c's repository.

```
cargo build --release
./target/release/aether run -m qwen2.5-0.5b-q4_0.gguf -cnv -p "Why is the sky blue?" --temp 0 -n 128 -t 6
./target/release/aether bench -m qwen2.5-0.5b-q4_0.gguf -p 256 -n 128 -t 6
./target/release/aether perplexity -m qwen2.5-0.5b-q4_0.gguf -f wiki.test.raw -c 512
./target/release/aether stories15M.bin -i "Once upon a time" -n 256
```

The subcommands take llama.cpp's flags (`aether run` as
`llama-completion`, `bench` as `llama-bench`, `perplexity`, `quantize`,
`imatrix`), so a llama.cpp command line carries over by its name:
[docs/llama-cpp-migration.md](docs/llama-cpp-migration.md) has the pairs
and the differences. The bare `aether MODEL` form keeps llama2.c's flags.

From Rust:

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

`Backend::Gpu`, `Backend::GpuWithCpuPrompt { cores }` and `Backend::Dsp`
select the other backends; a build without their feature returns an
`ErrorKind::Unsupported` error. `emit` receives bytes, not text, because a
character can be split across tokens.

## Examples

Runnable examples, and the experiments and benchmarks the numbers in this
repository came from:

```
cargo run --release -p aether-infer --example generate -- testdata/models/stories15M/stories15M.bin "Once upon a time"
cargo run --release -p aether-infer --example chat -- testdata/models/Qwen2.5-0.5B-Instruct "Why is the sky blue?" [--gpu | --dsp] [--cores 2-7]
cargo run --release -p aether-infer --example logits -- testdata/models/Qwen2.5-0.5B-Instruct "The capital of France is"
cc -O2 -Icrates/aether-capi/include crates/aether-capi/examples/c/smoke.c -Ltarget/release -laether -o smoke
LD_LIBRARY_PATH=target/release ./smoke testdata/models/stories15M/stories15M.bin "Once upon a time"
```

`generate` is greedy decoding with the reply streamed out; `chat` sets the
family's chat template and a system message, and takes the backend as an
option; `logits` is the low-level loop (`Session::eval`, then a sampler of
your own) with the five likeliest tokens at each step;
`crates/aether-capi/examples/c/smoke.c` and `logits.c` are the same engine
through `crates/aether-capi/include/aether.h`.
`--gpu` and `--dsp` want a GGUF (`tools/fetch_models.sh gguf` makes the
Q4_0 and Q8_0 files with llama.cpp's tools); the CPU path loads the
Hugging Face checkpoint above as it is.

## Models

| Family | Tested with | Notes |
| --- | --- | --- |
| llama2.c | stories15M | llama2.c `.bin` weights + `tokenizer.bin`; BOS ends the story |
| Llama 3.2 | 1B, 3B Instruct | `llama` files with `llama3` RoPE frequency scaling; byte-level BPE with a BOS |
| SmolLM2 | 135M, 360M | byte-level BPE, ChatML |
| Qwen2.5 | 0.5B | byte-level BPE, ChatML; also the base (non-chat) models |
| Qwen3 | 0.6B, 1.7B | `qwen3`: Qwen2 without q/k/v biases, an RMSNorm per head on Q and K; thinking-mode template |
| Supra2.5 | 65M Pro Instruct | `qwen3` with a 16k vocabulary and a 512-token context; plain ChatML. The published GGUFs mislabel their pre-tokenizer: use the re-labelled copies from `tools/supra_gguf.py` ([`plans/supra.md`](plans/supra.md)) |
| LFM3 | 1.7B | hybrid conv / attention layers; ChatML with a reasoning turn |
| Gemma 4 | E2B (text) | SentencePiece-style BPE, per-layer head sizes and a sliding window |
| Gemma 3 | 270M, 1B Instruct | `gemma3`: 5 local layers to 1 global, two RoPE bases (10^4 local, 10^6 global), no KV sharing or per-layer table, no logit softcap |
| Whisper | tiny, base (small loads) | speech to text: log-mel front end, encoder-decoder, timestamps and long audio; HF checkpoint directories, CPU ([`docs/speech.md`](docs/speech.md)) |

Formats: f32, f16, bf16, Q8_0, Q4_0 and Q5_0, plus the K-quants Q4_K and
Q6_K (Q4_K_M), read from GGUF files or made at load time (`-q`) from a
Hugging Face checkpoint. GGUF (including Hugging Face's
`convert_hf_to_gguf.py` output), Hugging Face checkpoint directories
(`config.json` + `tokenizer.json` + safetensors) and llama2.c `.bin`.

## Backends, measured

iQOO 13 (Snapdragon 8 Elite), against llama.cpp on the same phone, by the
method in [`docs/benchmarks.md`](docs/benchmarks.md): `aether bench` and
`llama-bench` with the same flags (`-p 64,256,512 -n 128 -d 0,512 -r 5`),
rounds in opposite engine order, cooled below 45 °C before every run.
Median tok/s over every repetition (2026-11-06/07; llama.cpp `d02b4c0d6` on
the CPU, `d00685831` OpenCL on the GPU; full tables with min–max in
[`results/release/`](https://github.com/seshuthota/Aether/blob/main/results/release/README.md)).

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

**Hexagon DSP** (aether only: llama.cpp's Hexagon build aborts on this phone
and cannot load Gemma 4). Qwen2.5-0.5B Q4_0: prompt 755 tok/s (241
tokens, HMX), decode 123 tok/s
([phase-l5](https://github.com/seshuthota/Aether/blob/main/results/phase-l5.md)). Gemma 4 E2B Q4_0: prompt 193 tok/s at 128
tokens, decode 24.5 tok/s ([phase-gemma4](https://github.com/seshuthota/Aether/blob/main/results/phase-gemma4.md)).
LFM3-1.7B Q4_K_M: prompt 370 tok/s at 192 tokens (HMX), decode 26 tok/s,
PPL 24.8266 (decode) / 24.8928 (HMX prompt) against llama.cpp's 24.8278
([phase-lfm3-devices](https://github.com/seshuthota/Aether/blob/main/results/phase-lfm3-devices.md)).

LFM3 on the Adreno 830 GPU: decode 24.7 tok/s (Q4_K_M, 1.1 GB a token)
and a prompt pass of 52 tok/s, slower than the phone's CPU for the same
reason; its 8-chunk PPL 18.3443 / KL 0.09268 and Q8_0 17.2892 / 0.000704
are in `phase-lfm3-devices.md`.

Where llama.cpp is faster, it says so above: its CPU prompt on Qwen Q4_0
(by about 8 % at 512 tokens) and on LFM3 (5–29 %, most at short
prompts). Decode is level on Qwen Q4_0 and ours elsewhere. Gemma 4 on the
Adreno (19.2 tok/s decode) is slower than on the CPU, so the CPU or the
DSP is the backend to use for it. The Q4_K_M rows on the GPU compare
against an OpenCL build without a fast Q4_K path.

## What is verified

- Every kernel against numpy / PyTorch goldens; models against Hugging
  Face's own logits at each step; quantization formats, perplexity and KL
  against llama.cpp.
- CPU: all models above, all formats, NEON + i8mm fast paths, threads.
- GPU (Vulkan): Qwen2.5/SmolLM2, Llama-style, Gemma 4 E2B and LFM3-1.7B,
  on an Adreno 830; Q4_0 and Q4_K_M (LFM3 also Q8_0/QAD-Q4_0).
- DSP (Hexagon v79): Qwen2.5, SmolLM2, Gemma 4 E2B and LFM3-1.7B on the
  phone (Gemma 4 Q4_0 and LFM3: perplexity and KL against the GPU and
  llama.cpp's CPU, `plans/gemma4-close.md`, `plans/lfm3-devices.md`); its
  attention and element-wise kernels also on the SDK simulator.
- Whisper: features, every encoder and decoder block, logits, greedy
  tokens, timestamps and long-form segments against transformers.
- A C ABI (`crates/aether-capi/include/aether.h`, `libaether.so`) and an
  Android sample app.

## Repository

A small Cargo workspace:

- `crates/aether/` — the library (`src/`, with `shaders/` and `dsp/` built by
  its `build.rs`): `format`, `tokenizer`, `model`, `session` and `kernels`;
  `src/api.rs` is the public `Model` / `Backend` / `Session` API (the rest
  is internal), and `examples/` holds the `generate`, `chat` and `logits`
  examples above.
- `crates/aether-capi/` — the C ABI (`src/lib.rs`, `include/aether.h`), built
  as `libaether.so`.
- `crates/aether-cli/` — the `aether` binary (`run`, `bench`, `perplexity`,
  `quantize`, `imatrix` with llama.cpp's flags, and the llama2.c-style bare
  form), and the older `aether-quantize` and `aether-imatrix`.
- `bench/` — the micro-benchmarks and llama.cpp comparisons behind the
  published numbers (`bench_suite` among them), as examples of the
  `aether-bench` package.
- `android/` — the sample chat app (Kotlin + a JNI shim) on top of
  `libaether.so`.
- `tools/` — the Python reference generators that produce the goldens.
- `scripts/` — the phone runner and the session scripts.
- `docs/` — getting started, moving from llama.cpp, backends, architecture,
  the C API, benchmarks.
- `plans/` — the engine's own plans.

This is the engine half of a two-part project: how it was built, step by
step with the measurements, is at
<https://seshuthota.github.io/Aether/>.

## Building

Default is CPU only and builds on any Rust target. Optional features:

- `vulkan` — needs `glslc` at build time (PATH or the NDK's) and a Vulkan
  loader at run time;
- `hexagon` — needs the Hexagon SDK and `qaic` (`build.rs`); unsigned
  modules load on some devices only, so CPU and GPU are the portable paths.

On the phone, `.cargo/config.toml` sets the NDK linker and
`scripts/adb-run.sh` as the test runner (copy
`.cargo/config.toml.example`). Always benchmark with `--release`.

## License

MIT OR Apache-2.0, at your option — see `LICENSE-MIT` and
`LICENSE-APACHE`. The Unicode tables generated into
`crates/aether/src/tokenizer/unicode_tables.rs` come from the Unicode Character
Database and are covered by `LICENSE-UNICODE` (Unicode License V3).

Model files are never shipped; each model keeps its own license (Gemma has
its own terms of use).
