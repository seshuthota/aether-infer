# Plan: releases, and swapping Aether in for llama.cpp

Written 2026-11-06, from the tree at `cf7872f` and from
`plans/open-source-library.md` in the learning repo (`../Aether`), whose
section 8 ends at R5 (repo public, v0.1.0 tagged, the crate published).
This plan starts where R5 ends. Planning only: nothing here is built yet.

**The goal (seshu):** a fast open-source local inference engine that
people can try in minutes and swap in for llama.cpp with little work.

**How to read it:** section 1 says what the current plan already covers,
section 2 lists what stands between today's code and "swap in for
llama.cpp", sections 3–7 are the five pieces asked for, section 8 orders
them into steps after R5, and section 9 records seshu's decisions.

The project's rules hold throughout: engine code from scratch, no code
copied from llama.cpp or any engine, correctness from external references
only. Section 1 of `open-source-library.md` already allows compatible
**formats and interfaces** (GGUF, CLI flags, an OpenAI-shaped server);
this plan uses exactly that permission and no more.

## 1. What `open-source-library.md` already covers

| Topic | Covered there | Left for this plan |
| --- | --- | --- |
| License, README, CONTRIBUTING, CHANGELOG, issue templates | L1, R3 (done) | — |
| One `Model` / `Backend` / `Session` API, `Error`, no panics | L2, R2 (done) | Sessions sharing one model's weights (2.4) |
| Low-level `eval` + `Sampler` | R2 (done) | KV truncate / save / restore, end-of-generation query |
| C ABI | R2: `aether_version`, open per backend, `generate`, `tokenize`, `detokenize`, `eval`, `vocab_size`, errors | Parity with common `llama.h` use (section 6) |
| crates.io | R5: publish `aether-infer` | Features usable from crates.io without `glslc` (3.2); the CLI on crates.io |
| GitHub | R5: make public, tag v0.1.0, release notes | Prebuilt binaries, checksums, a release workflow (3.1) |
| Homebrew, install script, PyPI | Not covered | 3.3–3.5 |
| CLI flags "close to llama.cpp's" | Section 1, one line | The flags clash; a concrete scheme (section 5) |
| OpenAI-compatible server | Section 1: "later, perhaps" | `aether serve` (section 4) |
| Benchmarks vs llama.cpp | Measured on one phone, one model; `docs/benchmarks.md` | A method anyone can rerun, more models and devices (section 7) |
| CI | L4: x86 tests with small models, fmt, clippy, Android clippy | Release builds per target; server and C API tests |
| Android AAR | R4 (built on the PC, phone check owed) | Maven Central (3.6) |

## 2. What stands between today and "swap in for llama.cpp"

Read from the code; each item is a gap a llama.cpp user would hit.

1. **x86 runs the scalar path.** No AVX2 / AVX-512 kernels exist
   (`grep` finds no `x86_64` code outside `kernels/hexagon.rs`). Most
   llama.cpp users run on x86 desktops and laptops, where Aether today is
   many times slower. Apple Silicon is arm64 and should take the NEON
   paths, but it has never been built or measured there.
2. **Five model families**, written by hand (llama2.c, SmolLM2, Qwen2.5,
   LFM3, Gemma 4 E2B). A GGUF of Llama 3.x, Mistral, Qwen3 or Phi does not
   load. People who swap engines bring the model they already use.
3. **Chat templates are hard-coded per family** (`chat.rs`: `chatml`,
   `lfm3`, `gemma4`) and take one system and one user message. A server
   or a chat UI sends whole conversations; llama.cpp renders the GGUF's
   own `tokenizer.chat_template`.
4. **One session per model.** `Model::session(self)` consumes the model,
   so two conversations need two copies of the weights. A server with
   more than one client needs sessions that share one model.
5. **KV cache control.** `Session::eval` can restart or (on
   rewindable models) step back, which covers prefix reuse; there is no
   save / restore of a session, and LFM3 / Gemma 4 can only restart at 0.
   `plans/kv-cache.md` is the related open work.
6. **Sampling** has temperature, top-p, top-k and a seed; no repetition /
   presence / frequency penalties, min-p, stop strings, grammar or JSON
   mode. The OpenAI API and llama.cpp users expect at least stop strings
   and the penalties.
7. **Distribution.** Building from source with an NDK, `glslc` for
   Vulkan and the Hexagon SDK for the DSP is the only way in today.

Items 1–3 decide who can use Aether at all; 4–6 decide whether a server
works; 7 decides whether anyone tries it. Section 8 orders them.

The honest positioning until items 1 and 2 are done: **a drop-in for
llama.cpp on Snapdragon phones (and probably Apple Silicon), for the
supported models**, with measured numbers. That claim is already true on
the iQOO 13 for Qwen2.5-0.5B; the steps below widen it.

## 3. Release venues

### 3.1 GitHub Releases (first; with R5 or right after)

A `release.yml` workflow, run on a `v*` tag, builds and uploads:

| Target | Features | Artifact | Note |
| --- | --- | --- | --- |
| `aarch64-linux-android` | `vulkan` | `aether-<v>-android-arm64.tar.gz`: `aether`, `aether-quantize`, `libaether.so`, `aether.h` | For adb and Termux; the main target |
| `aarch64-linux-android` | — | `aether-<v>-android-arm64.aar` | The R4 AAR |
| `aarch64-apple-darwin` | — (Vulkan via MoltenVK later) | `.tar.gz` | Not for now (decision 9.5): no Mac to test on |
| `aarch64-unknown-linux-gnu` | `vulkan` | `.tar.gz` | Raspberry Pi 5, Graviton, Snapdragon X laptops on Linux |
| `x86_64-unknown-linux-gnu` | `vulkan` | `.tar.gz` | Marked "scalar CPU, slow" until x86 kernels exist |

- `SHA256SUMS` next to the files, and GitHub's build provenance
  attestation (`actions/attest-build-provenance`), so downloads can be
  checked.
- **No `hexagon` build in releases** until section 7 of
  `open-source-library.md` (the SDK's redistribution terms) is read. The
  release notes say how to build it.
- Release notes list the measured numbers for that tag (section 7) and
  the verified / experimental status per backend.

### 3.2 crates.io

- `aether-infer` (the library) is published in R5. Two fixes make it
  usable from crates.io:
  - **Ship compiled SPIR-V in the crate** (`shaders/*.spv`, checked in or
    generated by a script and checked by CI), and let `build.rs` call
    `glslc` only when a shader is newer than its `.spv`. Then
    `--features vulkan` builds without the Vulkan SDK.
  - `hexagon` stays a feature that needs the SDK, documented as such.
- **Publish the CLI** as `aether-infer-cli` (today `publish = false`),
  binary still named `aether`, so `cargo install aether-infer-cli` works.
  `aether-capi` stays unpublished (C users take the release tarball).

### 3.3 Install script

`install.sh` at the repo root, served from GitHub
(`curl -fsSL https://raw.githubusercontent.com/seshuthota/aether-infer/main/install.sh | sh`):
detects OS and arch (including Termux on Android), downloads the matching
release tarball, checks it against `SHA256SUMS`, installs to
`~/.local/bin` (Termux: `$PREFIX/bin`). It never uses `sudo`. Short
enough to read before running, and the README says so.

### 3.4 Homebrew

A tap, `seshuthota/homebrew-aether`, with a formula that installs the
release tarball, Linux only for now (decision 9.5); macOS arm64 once the Apple Silicon build
is verified; a tap needs no review, `homebrew-core` can come later if
people use it.

### 3.5 Later: PyPI, Termux, Docker, Maven Central

- **PyPI** (`aether-infer`): Python bindings over the Rust API with PyO3,
  built with `maturin` into wheels for the release targets. A small
  surface (`Model`, `Session.generate`, `eval`, `tokenize`), shaped like
  the Rust API rather than like `llama-cpp-python`. After the C API v2
  (section 6) so both surfaces settle together.
- **Termux package**: a PR to `termux-packages` once releases are
  regular; until then the install script covers Termux.
- **Docker image** for `aether serve` (Linux arm64 / x86), so the server
  is one `docker run`.
- **Maven Central** for the AAR, once it has run on the phone (REVIEW 3)
  and has a second user.

## 4. `aether serve`: an OpenAI-compatible server

Why: clients written for OpenAI or for `llama-server` (Open WebUI,
LangChain, editors, scripts using the `openai` package) then work by
changing the base URL. This is the cheapest way to "swap in".

### 4.1 Endpoints (first version)

| Endpoint | Notes |
| --- | --- |
| `POST /v1/chat/completions` | `messages`, `stream` (server-sent events, `data: [DONE]`), `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `seed`, `stop`, `usage` in the last chunk / the response |
| `POST /v1/completions` | Plain prompt, same parameters |
| `GET /v1/models` | The one loaded model |
| `GET /health` | `ok` once loaded, as `llama-server` answers |
| `POST /tokenize`, `POST /detokenize` | `llama-server`'s extras, cheap with the API we have |

Later: `logprobs` / `top_logprobs` (the logits are already there),
`response_format` JSON (needs a grammar sampler), tools / function calls
(needs template support), `/v1/embeddings` (needs a pooling path), `n > 1`.

Unknown request fields are ignored; known fields we do not support
(`n > 1`, `tools`, `response_format`) return a 400 that names them, so a
client never gets silently wrong output.

### 4.2 What the library needs first (section 2, items 3–6)

- **Multi-turn chat rendering:** `chat::render(family, &[Message])` for
  each family, verified against HF `apply_chat_template` on multi-turn
  conversations (the external reference, as `chat.rs` already does for one
  turn). Rendering the GGUF's own Jinja template is a larger step (a
  template interpreter written from scratch); start with per-family
  renderers and list the families supported.
- **Shared weights:** `Model` behind an `Arc`, `model.session()` taking
  `&self`, each session its own KV cache. Then the server runs one session
  per slot (`--parallel N`, as `llama-server -np`).
- **Prefix reuse** between turns: keep each slot's token history; on a new
  request, `eval` from the first differing position (rewindable models)
  or from 0 (LFM3, Gemma 4 until `plans/kv-cache.md` gives them
  snapshots). This is what makes chat UIs feel fast.
- **Stop strings** and an end-of-generation check in `GenerateOptions`;
  the repetition / presence / frequency penalties, checked against
  llama.cpp's sampler output on fixed logits (an external reference).

### 4.3 Shape

- A subcommand of the `aether` binary, in `aether-cli`, not in the
  library: the engine stays free of networking.
- HTTP from a small, well-known crate (decision 9.3). The from-scratch rule
  is about the inference engine; an HTTP parser is not something the
  project teaches.
- Threads, not async at first: one thread per slot plus an accept loop;
  the engine's own thread pool does the work. A queue when all slots are
  busy, with a 503 past a limit.
- Flags as `llama-server`'s where they mean the same thing (section 5):
  `-m`, `--host`, `--port`, `-c`, `-t`, `-np`, `--api-key`, `-a` / `--alias`.
- Binds to `127.0.0.1` by default; `--host 0.0.0.0` is an explicit choice,
  and `--api-key` checks `Authorization: Bearer`.

### 4.4 Checks

- The official `openai` Python package and `curl`, against `aether serve`
  and `llama-server` on the same GGUF, greedy: the same text, and the
  same JSON shape (fields, `finish_reason`, `usage`, the SSE framing).
- Concurrency: N clients at once give the same greedy text as one at a
  time.
- A chat UI (Open WebUI) pointed at it, by hand, once per release.

## 5. llama.cpp-compatible CLI flags

### 5.1 The clash

Today's `aether` follows llama2.c's `run`, on purpose, so the two compare
run for run. Three short flags mean something else in llama.cpp:

| Flag | `aether` today (llama2.c) | llama.cpp |
| --- | --- | --- |
| `-t` | temperature | threads |
| `-p` | top-p | prompt |
| `-c` | cores list | context size |
| `-i` | prompt | interactive |
| `-n` | positions, prompt included | tokens to predict |

So one flag set cannot serve both.

### 5.2 Proposal: subcommands with llama.cpp's flags; the bare form stays

- `aether <model> [llama2.c flags]` keeps working exactly as today (the
  learning track's comparisons with llama2.c use it).
- New subcommands, named after llama.cpp's tools, take **llama.cpp's flags**:

| Subcommand | Mirrors | Main flags |
| --- | --- | --- |
| `aether run` | `llama-cli` / `llama-simple` | `-m`, `-p`, `-f`, `-n`, `-c`, `-t`, `--temp`, `--top-k`, `--top-p`, `--min-p`, `-s` / `--seed`, `--repeat-penalty`, `-sys`, `-cnv`, `-no-cnv`, `-r` / `--reverse-prompt`, `--no-display-prompt` |
| `aether serve` | `llama-server` | section 4.3 |
| `aether perplexity` | `llama-perplexity` | `-m`, `-f`, `-c`, `--chunks`, `--kl-divergence-base`, `--kl-divergence` |
| `aether bench` | `llama-bench` | `-m`, `-p`, `-n`, `-pg`, `-d`, `-r`, `-t`, `-o md\|csv\|json`, same output columns |
| `aether quantize` | `llama-quantize` | `in.gguf out.gguf TYPE`, `--imatrix`, `--pure` |
| `aether imatrix` | `llama-imatrix` | `-m`, `-f`, `-o` |

`aether-quantize` and `aether-imatrix` stay as aliases for a release, then
go.

### 5.3 Where the engines differ

- **Backend:** llama.cpp offloads layers with `-ngl N`; Aether runs a
  whole model on one backend. `-ngl 0` means CPU, any `-ngl > 0` means the
  GPU, and the clearer `--device cpu|gpu|dsp` plus `--cpu-prompt` (today's
  `--gpu -c`) say the rest. `-dev` is accepted as llama.cpp spells it.
- **Threads and cores:** `-t N` picks N threads; `--cpu-mask` /
  `-C` (llama.cpp's) or `--cores 2-7` pin them. Without pinning, the
  phone defaults to the performance and prime cores.
- **Flags we accept and ignore** with one warning line, because they are
  common in copied commands and harmless: `--mlock`, `--no-mmap`, `-fa`,
  `-b` / `-ub`, `--log-disable`. Anything else unknown is an error that
  names the flag (never silently ignored).
- **`-hf user/repo`** (download from Hugging Face): useful for "try it in
  a minute", later; it needs an HTTPS client and a cache directory, and
  the docs must point at each model's license.

### 5.4 Check

A table in `docs/llama-cpp-migration.md` maps each `llama-*` command line
in llama.cpp's README to the `aether` one, and a script runs both on the
same GGUF, greedy, and compares the text (and `llama-bench` /
`aether bench` columns).

## 6. C API parity with common `llama.h` use

Decision 5 of the current plan keeps llama.cpp's **names** out, so the
goal is the same **shapes**: a program written against `llama.h` ports
with a mechanical rename, guided by a mapping table in the docs. The
typical `llama.h` program (llama.cpp's `simple` and `simple-chat`
examples) and where we stand:

| Common `llama.h` use | Aether today | To add (C API v2) |
| --- | --- | --- |
| `llama_backend_init` / `llama_log_set` | — | `aether_log_set(callback, user)`; no init needed |
| `llama_model_default_params` + `llama_model_load_from_file` | `aether_open` / `_gpu` / `_dsp` (model and context together) | `aether_model_params_default()`, `aether_model_load(path, &params, &model)`; backend as a field |
| `llama_context_default_params` + `llama_init_from_model` | — | `aether_context_params_default()`, `aether_context_new(model, &params, &ctx)`: many contexts, one model (2.4) |
| `llama_tokenize`, `llama_token_to_piece`, `llama_detokenize` | `aether_tokenize`, `aether_detokenize` | `aether_token_to_piece` (`Session::piece` exists) |
| `llama_vocab_n_tokens`, `llama_n_ctx` | `aether_vocab_size` | `aether_n_ctx` |
| `llama_vocab_is_eog`, `llama_vocab_bos` / `eos` | — | `aether_token_is_eog`, `aether_token_bos` / `eos` |
| `llama_batch_get_one` + `llama_decode` + `llama_get_logits_ith(-1)` | `aether_eval` (tokens, pos, logits out) | Keep; add an `all_logits` option for scoring |
| `llama_sampler_chain_*` (temp, top-k, top-p, min-p, penalties, dist / greedy) | Sampler in Rust only | `aether_sampler_new(&sampler_params)`, `aether_sampler_sample(s, logits)`, `aether_sampler_accept`, `aether_sampler_free` (one configurable sampler, not a chain) |
| `llama_model_chat_template` + `llama_chat_apply_template` | `chat` flag in `aether_generate` | `aether_chat_apply(model, messages, n, add_assistant, buf, cap)` (4.2) |
| `llama_memory_clear` / `llama_memory_seq_rm` | Implicit: `eval` at pos 0 or earlier | `aether_kv_clear`, `aether_kv_truncate(ctx, pos)` (refused where the model cannot rewind) |
| `llama_state_get_data` / `set_data`, `state_save_file` | — | After `plans/kv-cache.md`: `aether_state_size` / `save` / `load` |
| `llama_free`, `llama_model_free` | `aether_close` | `aether_context_free`, `aether_model_free` |
| `llama_set_abort_callback` | `generate`'s callback returning 0 | Fine as is |
| Batches over several sequences (`n_seq_max`) | — | Not planned: one context per sequence |

ABI rules for v2:
- Every params struct starts with a `size_t size` field, so new fields can
  be added without breaking old callers; `*_default()` fills it.
- The v1 functions (`aether_open*`, `aether_generate`) stay and become thin
  wrappers, so the Android app and the AAR keep working.
- A C test for each function, run in CI (four C ABI tests exist today).
- `aether.h` gets a version macro; semver on the C ABI from 1.0, as the
  current plan says.

Not planned: a `llama.h`-named shim (`libllama.so` with llama.cpp's
symbols). It would contradict decision 5 and chase every change upstream
makes to that header (decision 9.2 asks to confirm).

## 7. Benchmarks against llama.cpp: the method

The numbers are what people will judge "swap in" by, so the method must be
one a stranger can rerun and get the same picture.

### 7.1 Same everything, recorded

- **Same file:** the same GGUF for both engines, its SHA-256 in the
  results. Quantized with llama.cpp's tools (`tools/fetch_models.sh`), so
  the format is not ours to tune.
- **Same build care:** llama.cpp at a recorded commit, built with its
  recommended flags for that target (and its `-DGGML_*` backend options
  listed); Aether at a tag, `--release`.
- **Same hardware and threads:** the same cores pinned for both (on the
  phone `taskset` or our `-C`, llama.cpp's `--cpu-mask`), the same thread
  count, the same backend class (CPU vs CPU, Adreno vs Adreno, Hexagon vs
  Hexagon).
- **Conditions:** SoC temperature before each run (cooled below 40 °C, as
  today), battery level and charger state, screen off, airplane mode;
  on desktops, the governor and whether other load runs.

### 7.2 What is measured

| Measure | How | Why |
| --- | --- | --- |
| Prefill tok/s | `-p 64, 256, 512, 2048` (both `llama-bench` and `aether bench`) | Short prompts and long ones stress different code |
| Decode tok/s | `-n 128`, at depths `-d 0, 512, 2048` | Decode slows with KV length; one depth hides it |
| Time to first token | Through the servers, the same client script against `llama-server` and `aether serve` | What a chat user feels |
| Peak memory | `/proc/<pid>/status` VmHWM (Linux / Android), `/usr/bin/time -l` (macOS) | Phones have little RAM |
| Energy per token | Battery current × voltage over the run (`monitor.rs` reads them on the phone) | Battery is the phone's real budget |
| Quality, same run | Perplexity on wikitext-2 (fixed chunks) and KL against llama.cpp's f16 / bf16 logits | Speed bought with wrong math does not count |

### 7.3 Repeats and reporting

- At least 5 repetitions per cell (`-r 5`), two rounds in opposite engine
  order, cooling between rounds. Report the median and the min–max, not
  only the best.
- A cell where llama.cpp is faster is reported the same way, and the
  README says so in words (as it does today for Adreno prefill).
- Output is JSON per run (both engines' `-o json`), then one script
  (`bench/compare.py`) makes the Markdown tables for the README, the docs
  and the release notes from the JSON. Raw JSON goes to the journal repo's
  `results/` as today.

### 7.4 The matrix, growing

| | Now | Next | Later |
| --- | --- | --- | --- |
| Devices | iQOO 13 (8 Elite) | A second Snapdragon phone (8 Gen 2 or 3) | x86 desktop (after AVX2 kernels), Snapdragon X laptop, an Apple Silicon Mac |
| Models | Qwen2.5-0.5B Q4_0 | + Q4_K_M, SmolLM2-360M, LFM3-1.7B, Gemma 4 E2B | The new families of step P7 |
| Backends | CPU, Adreno, Hexagon | Same | Metal / MoltenVK, if built |

`bench/compare.sh` runs the whole matrix for one device, so anyone with a
phone can add a row; contributed rows are marked as such.

## 8. Steps after R5

One step at a time, each with its own check, in the order that gets
people trying it soonest. Steps marked **(learning)** are new inference
concepts and fit the learning track's pace; the rest are engineering.

| Step | What | Check | Release |
| --- | --- | --- | --- |
| P1 | Release pipeline: `release.yml` for the targets of 3.1 (no macOS for now), `SHA256SUMS`, attestations; compiled SPIR-V in the crate; `aether-infer-cli` on crates.io; `install.sh` | A clean container (and Termux on the phone) runs the README quick start from the release alone, and from `cargo install` | v0.2 |
| P2 | `aether bench` and `aether perplexity` with llama.cpp's flags and output; `bench/compare.sh` / `compare.py`; the section 7 method in `docs/benchmarks.md`; the matrix's "Next" column measured | Same columns as `llama-bench -o json`; the published table regenerates from JSON | v0.2 |
| P3 | `aether run` and `aether quantize` / `imatrix` with llama.cpp's flags; `docs/llama-cpp-migration.md` | The migration script (5.4) gives the same greedy text as llama.cpp's commands | v0.2 |
| P4 | Library for serving: shared-weight sessions, multi-turn chat rendering per family, prefix reuse, stop strings, penalties, min-p, EOG query | Multi-turn renders equal HF `apply_chat_template`; penalties match llama.cpp's sampler on fixed logits; two sessions on one model give the same greedy text as one each | v0.3 |
| P5 | `aether serve` (section 4); Docker image | Section 4.4 | v0.3 |
| P6 | C API v2 (section 6), v1 as wrappers; PyPI wheels over the Rust API; Homebrew tap | C tests per function in CI; the app unchanged on v1; a port of llama.cpp's `simple.c` to `aether.h` gives the same text | v0.4 |
| P7 | **(learning)** Wider models: Llama 3.x (1B / 3B), Qwen3, then by demand. Each verified against HF `transformers` as the existing families were | Logits per step against HF; PPL / KL against llama.cpp | v0.5+ |
| P8 | **(learning)** x86 kernels (AVX2, then AVX-512 VNNI) for the quant formats, run-time detected like the NEON ones | Kernel goldens against numpy; `aether bench` against `llama-bench` on the same x86 machine | v0.5+ |
| P9 | **(learning)** KV snapshots / state save and load (`plans/kv-cache.md`), then `aether_state_*`; GGUF Jinja templates; grammar / JSON mode | Per item | Later |

Progress (2026-11-06, branch `p2-cli`, PC only, no phone):
- P2: `aether bench` (llama-bench's flags, procedure, md / csv / json /
  jsonl columns) and `aether perplexity` (llama-perplexity's flags and
  output; KL from its base file) done; `bench/compare.sh` /
  `bench/compare.py` and the section 7 method in `docs/benchmarks.md`
  written. Left: the matrix's "Next" column, measured on the phone(s);
  writing a `--kl-divergence-base` file ourselves.
- P3: `aether run`, `aether quantize`, `aether imatrix` with llama.cpp's
  flags and `docs/llama-cpp-migration.md` done; `bench/migrate-check.sh`
  (5.4) run on the PC against llama.cpp `d02b4c0d6`: quantized files
  byte-equal, perplexity within 0.1 %, greedy text equal on 5 of 8 prompts
  (the rest part at near-ties after 56–142 characters; the scalar x86 path
  against llama.cpp's). Left: the same on the phone; interactive `-cnv`;
  removing `aether-quantize` / `aether-imatrix` a release later.
- P3 + P4 (2026-11-06, `main`): `aether run` takes `--min-p`,
  `--repeat-penalty`, `--frequency-penalty`, `--presence-penalty` and
  `--repeat-last-n` (-1 = the context) into `GenerateOptions`; values the
  sampler rejects fail before the load, as do min-p / penalties with
  `--lookup` or `-md`. Through the CLI, `tools/penalty_text_golden.sh`'s
  three settings equal `llama-completion`'s text byte for byte. One extra
  setting (repeat 1.5, presence 0.5, 30 tokens) parts after 13 tokens at a
  near-tie: HF f32 picks Aether's token, with a 0.05 logit margin.

Notes on the order:
- P1–P3 need no new engine features and make Aether easy to try and to
  compare on the hardware it is good at. They are what "try it in minutes"
  means.
- P4–P5 make it a server people can point existing clients at, the main
  "swap in" path.
- P7–P8 decide whether it is a llama.cpp alternative beyond phones. They
  are the largest work and the most interesting to learn, so they are
  worth starting as learning phases in parallel with P1–P5, not after.
- Each step's README and `docs/` claims are checked against its measured
  results before the release, as REVIEW 5 does for v0.1.

### P4 status (2026-11-06, branch `p4-library`)

Done, on the PC (CPU, and the GPU on the Intel iGPU):

- **Shared weights.** `Model` is a `Clone + Send + Sync` handle and
  `Model::session(&self) -> Result<Session>`. CPU sessions each own a KV
  cache and a thread pool around one `Arc<Weights>`
  (`Transformer::share` / `Transformer::on`); the GPU and the DSP hold one
  model state on the device, so one session at a time (`Unsupported`
  otherwise), and a dropped session hands its state back. Checked: two
  sessions, interleaved and on two threads, give llama2.c's greedy text.
- **Multi-turn chat.** `Message` / `Role`, `Session::chat`,
  `Model::render_chat` for ChatML (Qwen2.5's default system), LFM3 and
  Gemma 4, equal to HF `apply_chat_template` (text and ids) on 40
  conversations (`tools/chat_multiturn_golden.py`). GGUF Jinja templates
  stay P9.
- **Prefix reuse.** The session keeps the tokens its cache holds; the next
  prompt runs from the first differing token (all-attention models), only
  as a continuation on LFM3 / Gemma 4, else from 0. With
  `GpuWithCpuPrompt`, up to 32 new tokens run as GPU decode steps, more
  restart on the CPU. `Stats::reused_tokens`. Lookup and draft-model
  decoding still run from 0.
- **Stop strings, EOG, finish reason, penalties, min-p.**
  `GenerateOptions::stop`, `min_p`, `penalties`; `Model::is_eog` /
  `eog_tokens`; `Stats::finish` / `reply_tokens`. Penalties and min-p are
  bit-exact against libllama's samplers on fixed logits
  (`tools/sampler_golden.c`), and greedy text with penalties equals
  `llama-completion`'s (`tools/penalty_text_golden.sh`).
- `max_tokens` is now the exact reply length (it emitted one more token).
  **At the merge with `p2-cli`:** drop `aether run`'s N-1 workaround, and
  merge `Session::eval` (p2-cli's decode-step path for one token and
  `Session::batch()`; here eval only tracks `history` instead of `filled`).

Open:

- On the phone: the DSP's `prefill` from a position > 0 (written, compiled,
  not run), `unsafe impl Send` for `DspSession` across threads, and the
  GPU paths on the Adreno.
- Concurrent CPU sessions on the same cores each spin their own pool; P5
  (`--parallel N`) should give slots separate cores or take turns.
- Penalties / min-p with lookup or a draft model are refused for now.
- The C ABI does not expose sessions per model, chat messages, stop
  strings or penalties yet (P6, C API v2).

### P5 status (2026-11-06, branch `p5-serve`)

Done, on the PC (CPU, and the GPU on the Intel iGPU); user docs in
`docs/serve.md`:

- **`aether serve`** in `aether-cli` (`serve.rs`), HTTP from `tiny_http`,
  JSON from `serde_json` (the CLI's only dependencies; the library has
  neither). The endpoints of 4.1 (`/v1` optional), the JSON and SSE shapes
  of `llama-server` (`usage` with `cached_tokens`, `timings`, the first
  role chunk, the finish chunk, `include_usage`'s chunk, `data: [DONE]`),
  and 400s that name the unsupported fields. Flags as `llama-server`'s
  (`-m`, `--host`, `--port`, `-c`, `-t`, `-C`, `-np`, `--api-key`,
  `--api-key-file`, `-a`, `-n`, `-ngl`, `-dev`, the sampling defaults),
  127.0.0.1 by default, `/health` and `/v1/models` open with a key.
- **Slots:** a thread per slot with its own session, made there; on the CPU
  the cores are dealt out among the slots, fastest first, through the new
  `Model::session_on(cores)` (P4's open item: concurrent CPU sessions no
  longer spin on the same cores). A request takes the free slot whose last
  conversation shares the longest start with it; a thread per request waits
  for one, up to `--queue` (then 503). A client that goes away stops its
  generation. `-c` is each slot's context, as `llama-server`'s unified
  cache; the GPU / DSP serve one slot.
- **Checked** with `tools/serve_check.py` (the official `openai` package and
  raw HTTP) against `llama-server` (llama.cpp `d02b4c0d6`) on
  qwen2.5-0.5b-q4_0, greedy, 48 tokens: the same keys in responses and
  stream chunks; the same `prompt_tokens`; the server's text equal to
  `aether run`'s; greedy text equal to `llama-server`'s on 4 of 6 chat and
  1 of 3 text prompts on the CPU (2 of 3 on the GPU), the rest parting at
  near-ties after 34–83 characters, as P3 found for `aether run`; a second
  chat turn reusing 51 of its 66 prompt tokens; 4 clients at once (`-np 4
  -t 8`; GPU: 2 on one slot) giving the text of one at a time; the errors.
- **Found:** the same prompt run fresh and run again over a cache that
  holds all of it (its last token then a decode step, not part of the
  batched prefill) can take a different branch at a near-tie (the PC's GPU,
  the phone's CPU); both are repeatable for their cache state, and
  `llama-server` reuses its cache the same way. Requests take
  `llama-server`'s `cache_prompt: false` (`Session::clear`), and the check
  runs its compared prompts fresh.
- **On the phone** (2026-11-06; logs in the journal's
  `results/release/p5-serve/`): 0 failures on the CPU (`-np 4 -t 8`, slots
  on cores {6,2} {7,3} {0,4} {1,5}), the Adreno and the DSP, against
  `llama-server` built for Android and run on the phone. Greedy text equal
  on 4/6 chat + 2/3 text (CPU), 3/6 + 2/3 (Adreno), 3/6 + 3/3 (DSP). One
  64-token sample each, decode: 74 tok/s (a 2-core CPU slot), 95 (Adreno),
  128 (DSP).

The three items that were owed are done (2026-11-13, branch
`serve-owed`):

- **Open WebUI** v0.13.3, driven with Chrome; the checklist is in
  `docs/serve.md` ("Checked with Open WebUI v0.13.3"). Two findings: its
  built-in `tools` need turning off for the model (Aether answers 400 for
  `tools` by design), and its speech-to-text converts uploads to MP3 while
  Aether takes 16 kHz WAV only, so Open WebUI STT is still open.
- **The Docker image**: `Dockerfile` at the root, 118 MB amd64, built in
  CI, no push. arm64 is untested (no QEMU binfmt).
- **Time to first token** through both servers: `bench/ttft.py`, PC and
  phone, 64/256/512/2048 tokens; results and conditions in
  `../Aether/results/release/README-ttft.md`. On the phone Aether is level
  at 512, 4 % behind at 64, 12 % ahead at 256 and 11 % ahead at 2048 (both
  servers on cores 2–7, the phone throttling during the run).

Open:

- Later (4.1): `logprobs`, JSON mode, tools, embeddings, `n` > 1;
  `reasoning_content`; batching across slots.


## 9. Decisions (taken 2026-11-06, seshu: "go with your suggestions, no mac test for now")

1. **CLI flags (5.2):** subcommands (`run`, `serve`, `perplexity`,
   `bench`, `quantize`, `imatrix`) take llama.cpp's flags; the bare
   `aether <model>` form keeps llama2.c's, so the learning track's
   comparisons and `scripts/` keep working.
2. **No `llama.h`-named shim (6):** shapes like `llama.h`, our own names,
   and a mapping table in the docs. Keeps decision 5 of
   `open-source-library.md`.
3. **The server's HTTP layer (4.3):** a small existing crate (for example
   `tiny_http`, or `hyper` if streaming needs it). The from-scratch rule
   is for the engine.
4. **Order after P1–P3:** the server and C API (P4–P6) first, with P7
   (wider models) started as the next learning phase in parallel.
5. **Apple Silicon: not tested for now.** macOS is left out of releases,
   the Homebrew formula is Linux-only, and the Mac drops out of the
   benchmark matrix, until a Mac is available to build and measure on.
6. **Python (3.5):** PyO3 bindings shaped like the Rust API, after C API
   v2.
