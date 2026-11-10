# Getting started

## Build

```
cargo build --release                         # CPU only, any Rust target
cargo build --release --features aether-cli/vulkan   # + the Adreno / Vulkan GPU path
```

The default build has no dependencies beyond `libc` and runs on any target;
the NEON / i8mm / dotprod fast paths are picked at run time on arm64, and the
scalar path runs everywhere else. `vulkan` and `hexagon` need build tools of
their own (see [backends](backends.md)).

For the phone, copy `.cargo/config.toml.example` to `.cargo/config.toml` and
set the NDK's clang as the linker. `scripts/adb-run.sh` is then the cargo
runner: `cargo run --target aarch64-linux-android` pushes the binary to
`/data/local/tmp/aether/` and runs it there.

## A model

Model files are never shipped. `tools/fetch_models.sh` downloads them from
Hugging Face (or llama2.c's repository) and converts them with llama.cpp's
tools where a GGUF is wanted:

```
tools/fetch_models.sh stories15m   # llama2.c's 15M story model + tokenizer.bin
tools/fetch_models.sh qwen2.5      # Qwen2.5-0.5B-Instruct (HF checkpoint)
tools/fetch_models.sh gguf         # Q4_0 / Q8_0 GGUFs for the GPU and the DSP
```

Any GGUF of a supported family works as it is (the README lists them):
llama.cpp's `convert_hf_to_gguf.py` output, or a file from Hugging Face.

## The CLI

The subcommands take llama.cpp's flags:

```
aether run -m MODEL -p PROMPT [-n N] [-c CTX] [-t THREADS] [--temp T] [-cnv] [-ngl 99] …
aether bench -m MODEL [-p 512] [-n 128] [-d 0] [-r 5] [-t THREADS] [-o md|csv|json|jsonl]
aether perplexity -m MODEL -f TEXT [-c 512] [--chunks N] [--kl-divergence-base F --kl-divergence]
aether quantize [--imatrix FILE] [--pure] IN.gguf OUT.gguf Q8_0|Q4_0|Q5_0|Q4_K_M
aether imatrix -m MODEL -f TEXT -o OUT.gguf [-c 512] [--chunks N]
```

`aether <command> --help` lists each command's flags, and
[Moving from llama.cpp](llama-cpp-migration.md) puts them next to
llama.cpp's commands. Examples:

```
aether run -m qwen2.5-0.5b-q4_0.gguf -p "The capital of France is" -n 64 --temp 0 -t 6
aether run -m qwen2.5-0.5b-q4_0.gguf -cnv -p "Why is the sky blue?" -ngl 99
aether bench -m qwen2.5-0.5b-q4_0.gguf -p 64,256 -n 128 -d 0,512 -t 6 -o json
aether perplexity -m qwen2.5-0.5b-q4_0.gguf -f wiki.test.raw -c 512 --chunks 4
```

The older form, `aether MODEL [flags]`, follows llama2.c's `run` instead
(`-t` the temperature, `-p` top-p, `-c` the cores, `-i` the prompt, `-n`
positions counting the prompt), so the two can be compared run for run:

```
aether MODEL [-i PROMPT] [-n POSITIONS] [-t TEMP] [-p TOP_P] [-k TOP_K] [-s SEED]
             [-c CORES] [--chat] [--gpu] [--dsp] [--lookup K] [--draft MODEL] …
aether MODEL --ppl FILE [--ctx 512] [--chunks N] [--kl]
aether-quantize [--imatrix FILE] IN.gguf OUT.gguf q8_0|q4_0|q5_0|q4_k_m
aether-imatrix MODEL.gguf TEXT OUT.gguf [CTX] [CHUNKS]
```

`crates/aether-cli/src/main.rs` lists its flags. Examples:

```
aether stories15M.bin -i "Once upon a time" -t 0 -n 256
aether qwen2.5-0.5b-q4_0.gguf --chat -i "Why is the sky blue?" -t 0 -c 2-7
aether qwen2.5-0.5b-q4_0.gguf --chat -i "Why is the sky blue?" --gpu -c 2-7
aether qwen2.5-0.5b-q4_0.gguf --ppl wiki.test.raw --ctx 512 --chunks 4
```

The reply goes to stdout; a timing line (prefill and decode, tokens per
second, peak memory) goes to stderr.

## From Rust

```toml
[dependencies]
aether = { package = "aether-infer", path = "…/aether-infer/crates/aether" }
```

```rust
use aether::{Backend, GenerateOptions, LoadOptions, Model};

let model = Model::load("qwen2.5-0.5b-q4_0.gguf", &LoadOptions {
    backend: Backend::Cpu { cores: Some(vec![2, 3, 4, 5, 6, 7]) },
    context: 4096,
    ..Default::default()
})?;
let mut session = model.session()?;
session.generate("Why is the sky blue?", &GenerateOptions {
    chat: true, temperature: Some(0.0), max_tokens: 256, ..Default::default()
}, |piece| { print!("{}", String::from_utf8_lossy(piece)); true })?;
```

- `emit` receives **bytes**: one character can be split across two tokens,
  so collect bytes or decode them with a decoder that keeps its state (the
  `generate` example has one).
- Sampling fields are `Option`; `None` takes the model family's default.
  Temperature 0 is greedy, the mode every correctness check uses.
- `max_tokens` counts the reply only, exactly. A prompt that does not fit
  the context is an `ErrorKind::InvalidInput` error. `Stats::finish` says
  why the reply ended (`Length`, `EndOfGeneration`, `StopString`,
  `Stopped`).
- `stop` strings end the reply (they are not emitted); `min_p` and
  `penalties` (repeat / frequency / presence over the last `last_n` tokens,
  prompt included) work as llama.cpp's samplers of the same names.
- Every failure is an `aether::Error` with a kind (`InvalidInput`,
  `Unsupported`, `Load`, `Backend`) and a message; bad input does not panic.

### Several conversations, one model

A `Model` is a cheap handle (`Clone`, `Send + Sync`) and `model.session()`
borrows it, so on the CPU any number of sessions share one copy of the
weights, each with its own KV cache (the GPU and the DSP make one session
at a time). A session keeps the tokens its cache holds: send the whole
conversation each turn with `Session::chat` and only the new part runs
(`Stats::reused_tokens`).

```rust
use aether::{GenerateOptions, Message};

let mut chat = vec![Message::system("You are terse."), Message::user("Name a colour.")];
let mut reply = Vec::new();
session.chat(&chat, &GenerateOptions { temperature: Some(0.0), ..Default::default() }, |p| { reply.extend_from_slice(p); true })?;
chat.push(Message::assistant(String::from_utf8_lossy(&reply)));
chat.push(Message::user("Another one."));
// Runs from the end of the first reply, not from the start.
let stats = session.chat(&chat, &GenerateOptions { temperature: Some(0.0), ..Default::default() }, |p| { print!("{}", String::from_utf8_lossy(p)); true })?;
```

`Model::render_chat` gives the rendered prompt (ChatML for Qwen2.5 and
SmolLM2, LFM3, Gemma 3, Gemma 4; checked against Hugging Face's
`apply_chat_template`). LFM3 and Gemma 4 carry a running state besides the
KV cache, so they reuse a prompt only when it continues the cache exactly
(LFM3's template drops earlier replies' reasoning, so its next turn
usually restarts).

For a loop of your own (a server, a binding, an experiment), use
`Session::eval(tokens, pos)`, which returns the last token's logits, with
`Sampler` and `Session::piece`; `crates/aether/examples/logits.rs` shows it.

Runnable examples:

```
cargo run --release -p aether-infer --example generate -- MODEL "Once upon a time"
cargo run --release -p aether-infer --example chat -- MODEL "Why is the sky blue?" [--gpu | --dsp] [--cores 2-7]
cargo run --release -p aether-infer --example logits -- MODEL "The capital of France is"
```

## Tests

```
cargo test                                   # host; tests whose golden is missing print SKIP
cargo test --release --target aarch64-linux-android   # on the phone, through the runner
```

Goldens come from external references only (numpy, PyTorch, Hugging Face,
llama2.c, llama.cpp) and are regenerated by `tools/`, not committed. On a PC
with little memory, run the full suite with `--test-threads=1`.
