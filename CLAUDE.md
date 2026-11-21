# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Aether is a from-scratch LLM inference engine in Rust, aimed at Snapdragon Android phones first: CPU (NEON / i8mm), Adreno (Vulkan) and Hexagon (HVX / HMX) in one library. Inference code is written by hand, per architecture, on purpose; there is no ggml equivalent. Models are checked against external references at every step and the measured numbers are published.

**Current state (2026-11-13):** the engine has built and verified Phases 0–8 of the plan (`../Aether/From_Scratch_Android_Inference_Engine_Plan.md`) and the later phases (K-quants and imatrix, i8mm, flash-decoding, speculative decoding, Vulkan GPU, Hexagon NPU). Text models: llama2.c, SmolLM2, Qwen2.5, Gemma 4 E2B and LFM3-1.7B on CPU, GPU and DSP; Llama 3.2, Qwen3, Qwen3.5 and Gemma 3 on the CPU. Images: Qwen3.5's vision encoder, through the decision API only (`Session::decide_images`). Speech to text: Whisper tiny/base/small and Moonshine Streaming (CPU). Text to speech: Qwen3-TTS 0.6B (CPU), shipped as one quantized GGUF (`docs/text-to-speech.md`). **Next: `plans/next-six.md`** (LFM3-VL image chat, LFM3-Audio, the smaller KV cache, TTS follow-ups, Gemma 4 GPU decode, `aether serve`'s owed items). Results live in the learning repo (`../Aether/results/`).

The split out of the learning repo is done (`../Aether/plans/open-source-library.md`, progress table at its top): the workspace, the `Model` / `Backend` / `Session` / `Error` API (`crates/aether/src/api.rs`), the C ABI, `docs/`, the AAR and app (checked on the phone), REVIEW 1–4. The repo is on GitHub as `seshuthota/aether-infer`, **private**. GitHub Actions are disabled (2026-11-14: the runners cost money); the same checks run on this machine with `scripts/ci-local.sh` (about 2 minutes: fmt, clippy, and the tests without the big models, GitHub CI's scope; `--changed`: plus the model tests of what the branch changed, or `--full` if it changed shared code; `--full`: every model and the GPU tests, about an hour, once before merging a branch that changed shared code; `--quick`: fmt and clippy, also the pre-push hook; `--install-hook` installs it). Going public (R5, REVIEW 5: `docs/releasing.md`) is not planned for now. After it, `plans/release-and-llamacpp-compat.md` section 8: P2–P4 are merged, P5 (`aether serve`) is merged with three items owed (Open WebUI by hand, a Docker image, a TTFT row); status of the day: `plans/HANDOFF-2026-11-07.md`.

## Target phone

iQOO 13, Snapdragon 8 Elite (SM8750), connected over adb. Cores 0–5 are 3.53 GHz performance cores, cores 6–7 are 4.32 GHz prime cores (all Oryon; no efficiency cores). CPU features include dotprod, i8mm, bf16, fp16; no SVE.

## Commands

```
cargo test                                                    # on the host (PC)
cargo test --release --target aarch64-linux-android          # on the phone, via the runner
cargo test --release --target aarch64-linux-android -p aether-infer --lib tensor::   # one module / one test: pass a name filter
cargo run --release --target aarch64-linux-android -p aether-bench --example bench_sum
cargo build --release --features vulkan,hexagon               # the full build
```

- `.cargo/config.toml` sets the NDK clang (`aarch64-linux-android31-clang`, i.e. min Android 12) as linker and `scripts/adb-run.sh` as runner. It is **gitignored** (absolute, machine-specific linker path); a new setup copies `.cargo/config.toml.example` and edits the path.
- The runner pushes the binary to `/data/local/tmp/aether/`, runs it with `adb shell`, deletes it, and returns the exit code. `/sdcard` cannot execute binaries.
- Always benchmark with `--release` (the release profile keeps debug symbols for `simpleperf`). Doc-tests run on the host, not the phone.
- Benchmarks: use `aether::bench::bench` and wrap inputs/results in `black_box`; the compiler otherwise collapses repeated pure calls (observed: 10 identical sums ran as 1).
- Build features: default is CPU only; `vulkan` needs `glslc` at build time (PATH or the NDK's) and a Vulkan loader at run time; `hexagon` needs the Hexagon SDK and `qaic` (`build.rs`).
- One phone and one runner: `scripts/adb-run.sh` serializes runs. Check the SoC temperature before trusting a benchmark; another session may just have heated it.

## PC memory

The full test suite and the big models do not fit comfortably in the PC's RAM beside anything else:
- run the full suite with `--test-threads=1`;
- run the BF16 test on its own;
- never run a Gemma job beside another Gemma job (tests, `vk_ppl`, `dsp_ppl`).

## Correctness

Correctness comes from **external references only**: numpy / PyTorch for kernels, llama2.c for stories15M, HF `transformers` / `tokenizers` for SmolLM2 / Qwen / LFM3 / Gemma, llama.cpp for quantization formats and for perplexity / KL, and `llama-bench` for speed. Never write a second implementation of our own as a test oracle. `tools/` holds the host-side generators for the golden data; `testdata/` holds the goldens (large files are regenerated, not committed); `hostdata/` holds host-only data (imatrix, non-golden models); both are gitignored.

## Rules

- **Engine code is written from scratch.** No code is copied from llama.cpp or any other inference engine; other engines are references to check numbers against, never sources. Formats (GGUF) and interfaces (CLI flags) are followed from their descriptions, which is fine.
- **Mobile constraints drive design:** memory bandwidth, small shared RAM, thermals, energy per token, heterogeneous cores, and a phone that is often memory-bound before it is compute-bound.
- **rustfmt and clippy.** The tree is formatted with `cargo fmt` (`rustfmt.toml`: max width 160, small heuristics at max) and `scripts/ci-local.sh` checks it. `cargo clippy --workspace --all-targets -- -D warnings` is clean, on the host and on `aarch64-linux-android`; the lints allowed on purpose are in the root `Cargo.toml` with their reasons. Comments follow the surrounding style.
- **The public surface is `api.rs`.** Every other module is `pub(crate)`; the `internals` feature (enabled by `aether-cli` and `bench`) makes them public for the workspace's tools. New user-facing functionality goes into the API (and the C ABI mirrors it), not into a newly public module.
- **Results:** each run's raw numbers and its conditions (cores, thermal state, power) are committed in the learning repo (`../Aether/results/`) next to the plan they belong to, since `results/` was not carried into this repo. Small, reproducible runs are preferred over one long sweep.
- Commits end with the user's attribution lines; no `perf.data`, binaries, `.venv` or `__pycache__` in them.

## Layout

A Cargo workspace: `crates/aether/` (the library: `api.rs` public, the formats, tokenizers, models, kernels and sessions `pub(crate)`; `shaders/` and `dsp/` built by its `build.rs`; `examples/generate.rs`, `chat.rs`, `logits.rs`), `crates/aether-capi/` (the C ABI: `src/lib.rs` + `include/aether.h`, `libaether.so`), `crates/aether-cli/` (`aether` with the llama.cpp-flag subcommands `run`, `serve` (the OpenAI-compatible server, `docs/serve.md`), `bench`, `perplexity`, `quantize`, `imatrix` and the llama2.c-style bare form; `aether-quantize`, `aether-imatrix`), `bench/` (the experiments and micro-benchmarks, including `bench_suite`, as examples of the `aether-bench` package; `compare.sh` / `compare.py` / `migrate-check.sh`, the comparison with llama.cpp), `android/` (`aether/`, the Android library that builds the AAR, and `app/`, the sample chat app on it), `docs/` (user documentation), `tools/` (Python reference generators), `scripts/` (phone runner and session scripts), `plans/` (the engine's own plans: Gemma 4, KV cache, flash attention, K-quant decode, LFM3, LFM3 on the devices).
