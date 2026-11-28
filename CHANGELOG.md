# Changelog

The format is a plain list per release; this file starts with the split of
the engine out of its learning journal (2026-11-05). The C ABI
(`crates/aether-capi/include/aether.h`) is the stable surface; the Rust API stays 0.x and may
change between minor versions.

## Unreleased

- Prompt progress, stop while reading, options per call (`plans/app-api.md`).
  Rust: `Session::chat_with_progress` / `generate_with_progress` call
  `on_prompt(done, total)` before the prompt and after each chunk of
  `PROMPT_CHUNK` (256) new tokens; returning `false` ends the call with
  `Finish::Stopped` and keeps the chunks read in the cache for the next
  call. C: `AetherOptions` (+ `aether_options_default`),
  `aether_chat_opts` and `aether_chat_json_opts` with an
  `AetherProgressCallback`; nothing is kept in the session. AAR:
  `Aether.ChatOptions` (a data class; null = the family's default),
  `Aether.OnPrompt`, `chat(messages, options, onPrompt, onText)` and
  `chatJson(messages, tools, options, onPrompt, onText)`. **Changed:** with
  prompt lookup or a draft model, min-p and the penalties are dropped and
  reported (`Stats::dropped`, `AetherStatsV2.dropped`,
  `Aether.Stats.dropped`) instead of failing the call (the CLI still
  refuses the flags together).

- Errors an app can act on. The C ABI adds `AETHER_ERR_UNSUPPORTED` (5:
  this build, phone or backend cannot do it; another backend may) and
  `AETHER_ERR_CONTEXT` (6: the prompt plus `max_tokens` does not fit), and
  `aether_last_error_code()`. **Changed codes:** what was
  `AETHER_ERR_LOAD` for a missing feature, GPU or DSP, a model or format a
  backend has no path for, or a session without the asked-for part (no
  chat template, vision or audio encoder, not a decision model) is now
  `AETHER_ERR_UNSUPPORTED`; a turn past the context, `AETHER_ERR_ARGUMENT`
  before, is now `AETHER_ERR_CONTEXT`. The GPU and DSP check the
  architecture first: Qwen3 (Supra2.5) on the GPU said "layer 0 has no
  post-attention norm", now that it has no GPU path. The AAR throws
  `dev.aether.AetherException` (an `IOException`, so existing catches
  hold) with `code` and `kind`; `Aether.Finish` gains `UNKNOWN` for a
  finish reason the Kotlin layer does not know, instead of `LENGTH`.

- GPU prompt, CPU decode: `Backend::GpuWithCpuDecode { cores }` (with
  `aether_open_gpu_cpu_decode`, `Aether.openGpuCpuDecode` and
  `aether --cpu-decode`) runs the prompt batched on the GPU, copies its KV
  cache (and LFM3's conv states) into a CPU copy of the model, and decodes
  there — Gemma 4 and LFM3 only. The handover is 1.93 ms for Gemma 4 at
  2048 tokens; the second copy of the weights peaks at 4.6 GB PSS with the
  GPU's mapped pages kept, 3.3 GB with them released (the backend releases
  them), and 3.3 / 2.3 GB for LFM3. Later turns prompt on the CPU; lookup
  and draft decoding are refused. The Rust `Backend` enum grows a variant
  (0.x API), the C ABI and the AAR add symbols only.
- A smaller KV cache on the CPU: `LoadOptions::kv_cache` and
  `SynthesizerOptions::kv_cache` (`KvCache::F32`, the default, or `F16`),
  llama.cpp's `-ctk` / `-ctv` on `aether run`, `serve`, `perplexity`,
  `bench` and `speak`, `aether_open_kv` in the C ABI and `Aether.open(...,
  kvCache)` in the AAR. f16 halves the cache's memory and the bytes
  attention reads per token; on wikitext-2 it moves perplexity by at most
  0.023 and stays within 0.016 of llama.cpp's f16 cache
  (`plans/kv-cache.md`). With f32 every result is as before. The default
  is decided on the phone.
- Speech to text: Whisper (tiny, base, small; multilingual), from Hugging
  Face checkpoint directories, on the CPU. `audio.rs` (`Audio`, a
  mixed-radix FFT, Slaney's mel filter bank, Whisper's log-mel for one
  window or a whole clip), `model/whisper.rs` (the conv stem, the encoder,
  the decoder with a self-attention cache and per-window cross-attention
  K/V, greedy decoding under transformers' rules, language detection,
  timestamps and long-form decoding), the public `Transcriber` /
  `TranscribeOptions` / `Transcript`, and `aether transcribe` with
  whisper.cpp's flags and a WAV reader. Checked against transformers on
  tiny and base: features to 1.9e-5, every block and the logits to 3e-5,
  and the greedy tokens, detected language, timestamped tokens and an 86 s
  clip's 13 segments and text identical (`docs/speech.md`). Also through
  the C ABI (`aether_transcribe`), `aether serve --whisper` (OpenAI's
  `/v1/audio/transcriptions` and `/translations`) and the AAR
  (`dev.aether.Transcriber`).
- Fixed: the GPU's uniform path panicked on heads wider than 64 (Llama 3.2
  3B, Qwen3) and on layers with different RoPE; it now refuses them with an
  error.
- Fixed: a refused core pin (an Android app in the background cpuset may
  not use the cores it asks for) failed the model load with "Invalid
  argument"; the calling thread now stays unpinned, as the workers already
  did, and the load goes on.
- Chat templates come from the model: the engine reads the GGUF's (or HF
  directory's) `chat_template` and renders ChatML with that template's own
  default system message (SmolLM2-Instruct no longer gets Qwen's and so no
  longer calls itself Qwen), Qwen3.5's template (thinking off by default),
  LFM3's, Gemma 4's and Llama 3's. A template it does not render is an
  error from `render_chat`/`chat` instead of a silent ChatML. Every family's
  multi-turn rendering matches `apply_chat_template` in text and ids.
- Model family: Gemma 3 (270M and 1B Instruct), from GGUF files: the
  `gemma3` entry of the `Arch` table — `gemma4` without the V norm, the KV
  sharing, the per-layer table and the logit softcap, full RoPE pairs, a
  sliding-window pattern the file does not list (every sixth layer global,
  as llama.cpp reads it) and the local layers' 10^4 RoPE base as a family
  default for files that leave out `rope.freq_base_swa` (unsloth's Q8_0;
  without it the 270M measured PPL 109.8 instead of 63.3). The RoPE divisors
  moved into each layer's `config::Rope` (`Config::rope_freqs` is gone), and
  the GPU and DSP rotation tables read them per layer.
  `tokenizer/spm_bpe.rs` reads SentencePiece vocabularies without a merge
  list too (`tokenizer.ggml.model = llama`), taking the merges from the
  tokens' scores; a long text no longer costs quadratic time when the
  vocabulary holds `\n` as an added token. `Text::Spm { family }` and
  `chat::gemma3_messages` give Gemma 3 its template (a system message folds
  into the first user turn). Every layer's output and the logits (batched
  and one token at a time, a 600-token prompt around the 512 window
  included) match `transformers` at 4.8e-6 (270M) and 2.4e-6 (1B); the
  tokenizer matches HF `tokenizers` on 438 strings and the template matches
  `apply_chat_template` on 7 conversations; Q8_0 perplexity on wikitext-2
  agrees with llama.cpp to 0.34 % (63.3043 / 63.5209) and 0.13 % (31.5369 /
  31.5784), mean KL 4.5e-3 and 2.6e-3, same top token 96.6 % and 97.8 %.
- Model family: Qwen3 dense (0.6B and 1.7B), from GGUF files and Hugging Face
  checkpoints (sharded ones followed through `model.safetensors.index.json`):
  the `qwen3` entry of the `Arch` table — `qwen2` without q/k/v biases, with an
  RMSNorm per head on Q and K before RoPE — its thinking-mode chat template,
  and the Qwen2 tokenizer. Every layer's residual, the logits (batched and one
  token at a time, a 1100-token prompt included) and 16 greedy tokens match
  `transformers`; an f32 GGUF matches at 1.3e-5; Q8_0 perplexity against
  llama.cpp on wikitext-2 agrees to 0.0004 % and the KL between the two
  engines is 1.6e-3.
- Model family: Llama 3.2 (1B and 3B Instruct), from GGUF files and Hugging
  Face checkpoints: the `llama` layout with `llama3` RoPE frequency scaling
  (GGUF `rope_freqs`, HF `rope_scaling`), tied embeddings, the `llama-bpe`
  pre-tokenizer and its chat template. Every layer's residual, the logits
  and 16 greedy tokens match `transformers`, at positions up to 8447; Q8_0
  perplexity against llama.cpp on wikitext-2 agrees to 0.11 % (1B: 15.5982
  against 15.6106; 3B: 12.2059 against 12.1926), and the 1B runs on the
  phone's CPU, Adreno and Hexagon. The loader's per-family switches are now
  one `Arch` table per family, with no change in any family's output.
- Fixed: with the reasoning span hidden (`aether_set_hide_think`, which the
  app always sets), the last bytes of the prompt (`stant\n` of
  `<|im_start|>assistant\n`) were emitted at the start of every ChatML reply.
- C ABI: `aether_set_sampling(session, top_k, min_p, repeat_penalty,
  repeat_last_n)`; the AAR mirrors it as `Aether.setSampling(...)`.
- C ABI: multi-turn chat and richer stats, the slice of C API v2 a chat
  app needs. `aether_chat(session, msgs, n, …)` takes an `AetherMessage`
  list (`AETHER_ROLE_*`), renders it in the family's chat template and
  reuses the KV cache of the turns before; `aether_chat_prompt_len` counts
  a conversation's tokens and `aether_n_ctx` gives the context, so an app
  knows when to drop old turns; `AetherStatsV2` (size-prefixed) adds
  `reused_tokens`, `reply_tokens` and `finish` (`AETHER_FINISH_*`), and
  `aether_last_stats` gives it after `aether_generate` too. A negative
  temperature or top-p now takes the family's sampling defaults (it was an
  error). `aether_generate` and `AetherStats` are unchanged. The AAR
  mirrors it: `Aether.chat(messages, …)`, `promptLength(messages)`,
  `contextLength`, and `Stats` gains `reusedTokens`, `replyTokens` and
  `finish`; the sample app's chat mode is now one conversation (New starts
  another). Example: `crates/aether-capi/examples/c/chat.c`.
- LFM3-1.7B on the GPU (`Backend::Gpu`, `-dev gpu`) and the Hexagon DSP
  (`Backend::Dsp`, `-dev dsp`): the per-layer device paths gain a gated
  short-conv mixer, its 6-row state, LFM3's output gate and SwiGLU, with
  PLE, shared KV, layer scale and soft-cap now optional per model. Phone:
  GPU Q4_K_M 8 chunks PPL 18.3443 / KL 0.09268, Q8_0 17.2892 / 0.000704;
  DSP Q4_K_M 24.8928, Q8_0 23.4725, QAD-Q4_0 27.1759 (llama.cpp 24.8278 /
  23.5508 / 27.1383), and the existing Gemma 4 / Qwen guards unchanged.
  `GpuWithCpuPrompt` refuses LFM3 (`Unsupported`); the DSP lookup pass
  decodes one token at a time for it. The DSP one-token decode matches its
  HMX prompt pass (20 × 512 decode: Q4_K_M 24.8266, QAD-Q4_0 27.1670,
  Q8_0 23.5837) after a fix to the output gate's threading.
- Gemma 4 E2B on the Hexagon DSP (`Backend::Dsp`, `-dev dsp`): its own
  pass on the DSP (`dsp/gemma.c`: per-layer shapes, shared KV, per-layer
  inputs from the CPU, HMX prompt products, attention streamed through
  VTCM by blocks at long contexts). Checked on the phone: Q4_0 perplexity
  and KL against the GPU and llama.cpp, decode 24.5 tok/s, prompt 193
  tok/s at 128 tokens.
- `aether run`, `bench`, `perplexity`, `quantize` and `imatrix`: the
  `aether` binary's subcommands, with the flags of `llama-completion`,
  `llama-bench`, `llama-perplexity`, `llama-quantize` and `llama-imatrix`
  (`docs/llama-cpp-migration.md`). `aether bench` writes llama-bench's
  Markdown, CSV, JSON and JSONL columns. The bare `aether MODEL` form keeps
  its llama2.c flags; `aether-quantize` and `aether-imatrix` stay for one
  release.
- `bench/compare.sh` and `bench/compare.py`: the comparison with llama.cpp
  by the method in `docs/benchmarks.md` (rounds in opposite order,
  cool-down, medians with min–max from JSON); `bench/migrate-check.sh`.
- `Session::eval` with one token takes the decode step (as `generate`
  does), so a caller's own loop decodes at generate's speed on the GPU and
  the DSP; `Session::batch` gives the most tokens one `eval` takes.
- For serving (plan P4): a `Model` is a shared, `Send + Sync` handle and
  `Model::session(&self)` makes any number of CPU sessions on one copy of
  the weights (GPU / DSP: one at a time); `Session::chat` with
  `Message` / `Role` renders whole conversations (ChatML, LFM3, Gemma 4,
  matching HF `apply_chat_template`); a session reuses the KV cache of
  the prompt and reply before; `GenerateOptions::stop`, `min_p` and
  `penalties` (llama.cpp's repeat / frequency / presence); `Stats` gains
  `finish`, `reply_tokens` and `reused_tokens`; `Model::is_eog` /
  `eog_tokens`. `max_tokens` is now the exact number of reply tokens (it
  was one more). `aether run` takes them as llama.cpp's `--min-p`,
  `--repeat-penalty`, `--frequency-penalty`, `--presence-penalty` and
  `--repeat-last-n`.

- `aether serve`: an OpenAI-compatible server with `llama-server`'s
  endpoints (`/v1/chat/completions` and `/v1/completions`, streamed or
  not, `/v1/models`, `/health`, `/tokenize`, `/detokenize`), JSON shapes
  and flags (`-np` slots, `--api-key`, `--host` / `--port`, `-a`), in
  `docs/serve.md`; `tools/serve_check.py` checks it against `llama-server`.
  `Model::session_on(cores)` gives a CPU session cores of its own (a
  server's slot); `Session::clear` forgets the cached prompt (the server's
  `cache_prompt: false`).

## 0.1.0 (unreleased)

First public version. The library is the crate `aether-infer` (imported as
`aether`); the downloads are the CLI and `libaether.so` + `aether.h` for
Android arm64, Linux arm64 and Linux x86-64, built with `vulkan`, and the
Android library as an `.aar`. The Hexagon DSP backend is built from source
with your own Hexagon SDK (`docs/backends.md`); no prebuilt DSP module is
shipped, so the downloads' DSP option (`--dsp`, `aether_open_dsp`, the
AAR's DSP backend) returns an "unsupported" error.

### Measured

iQOO 13 (Snapdragon 8 Elite), Qwen2.5-0.5B Q4_0, against llama.cpp
`d00685831` on the same phone, cooled below 40 °C, two rounds in opposite
orders (tok/s, round 1 / round 2):

| | prefill | decode |
| --- | --- | --- |
| Aether, CPU (6 threads) | 973 / 852 (256 tok) | **192 / 194** |
| llama.cpp, CPU (6 threads) | 937 / 843 (256 tok) | 172 / 166 |
| Aether, Adreno GPU | 267 / 240 (345 tok) | **106.5 / 101.6** |
| Aether, CPU prompt + GPU decode | 876 / 804 (345 tok) | 109.9 / 106.0 |
| llama.cpp, Adreno GPU (OpenCL) | **1387 / 1216** (256 tok) | 58 / 49 |
| Aether, Hexagon DSP | **755** (241 tok, HMX) | **123** |
| llama.cpp, Hexagon NPU | 330 / 327 (256 tok) | 74.5 / 74.0 |

llama.cpp's Adreno prefill is ahead (about 1.7× against our f16 prompt
pass); the raw runs and their conditions are in the learning repository's
`results/` (<https://github.com/seshuthota/Aether/tree/main/results>).

### Models

- llama2.c (`stories15M`): `.bin` weights + `tokenizer.bin`.
- SmolLM2 (135M, 360M): byte-level BPE, ChatML.
- Qwen2.5 (0.5B): byte-level BPE, ChatML, base and instruct.
- LFM3 (1.7B): hybrid conv / attention layers, reasoning turn.
- Gemma 4 E2B (text): per-layer head sizes, sliding window,
  SentencePiece-style BPE, channel delimiters. Verified on the PC on the
  CPU and the GPU, and on the phone's Adreno GPU (perplexity and KL as on
  the PC; the GPU is slower than the CPU for this model), with its NEON
  GELU-tanh and soft-cap kernels checked on the phone. Still open: its
  full CPU checks on the phone, its DSP path (only the element-wise
  kernels, on the SDK simulator, and the weight-layout probe have run) and
  the app with Gemma 4.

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
- The Rust API (`aether::Model` / `Session` / `Backend` / `Error`):
  `generate`, and the low-level `eval(tokens, pos) -> logits` with
  `Sampler` and `piece`. Every failure is an `aether::Error`; bad input,
  a bad file and a GPU / DSP failure while running return one instead of
  panicking. The engine's modules are internal (the `internals` feature
  opens them for the workspace's tools, with no stability promise).
- CLI and C ABI both run on that API. C ABI (`libaether.so`,
  `crates/aether-capi/include/aether.h`): open on CPU / GPU / DSP,
  generate, prompt lookup, plus `aether_version`, `aether_tokenize`,
  `aether_detokenize`, `aether_eval`, `aether_vocab_size` and
  `AETHER_ERR_BACKEND`. An Android library (`android/aether`, an AAR with
  `dev.aether.Aether` in Kotlin) and a sample app (CPU, GPU, DSP) on it.
- Examples: `generate` (greedy, reply streamed), `chat` (chat template,
  system message, backend as an option), `logits` (the eval / sample loop,
  top-5 per step), and `smoke.c` / `logits.c` for the C ABI.

### Testing

- Goldens from `tools/` (llama2.c, numpy, Hugging Face `transformers` /
  `tokenizers`, llama.cpp); the large ones are regenerated, not committed.
- CI on the host: `cargo test` with stories15M, the kernel references and
  the NFC cases, run with `AETHER_REQUIRED_GOLDENS` so a missing golden
  fails instead of skipping; `cargo fmt --check`; `cargo clippy -D
  warnings` on the host and on `aarch64-linux-android` (where the NEON
  kernels compile). The lints allowed on purpose are listed with their
  reasons in the root `Cargo.toml`. The phone suite and the big-model checks are the release
  checklist, run from `scripts/` and `bench/`.

### Packaging

- crates.io metadata for `aether-infer`: repository, docs.rs (the CPU
  build), keywords, the license files in the package. Minimum Rust 1.98,
  the first stable release with the NEON dot-product intrinsics the arm64
  kernels use (the host alone builds on 1.88).
- `release.yml`: a `v*` tag runs CI and `cargo publish --dry-run`, builds
  the tarballs and the AAR, writes `SHA256SUMS` and a build provenance
  attestation, and opens a draft release with this section as its notes.
  `docs/releasing.md` is the checklist around it (the phone checks, the
  publish).

### Docs

- `docs/`: getting started, backends (requirements, Hexagon signing),
  architecture, the C API, benchmarks. Issue templates.

### Not yet

- KV cache save / restore in the API.
- `--features vulkan` from crates.io needs `glslc` at build time (the
  shaders are compiled by `build.rs`); shipping compiled SPIR-V is planned.
- The CLI on crates.io (`cargo install`); for now it is in the downloads,
  or built from the repository.
