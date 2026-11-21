# Contributing

Thanks for looking. Aether is one person's engine, so the fastest path for
a patch is: say what you measured, and how you measured it.

## The two rules

1. **Correctness comes from external references only.** Every kernel and
   every model step is checked against something outside this repository:
   numpy or PyTorch for kernels, Hugging Face `transformers` and
   `tokenizers` for models and tokenizers, and llama.cpp for quantization
   formats, perplexity and KL divergence. Never write a second
   implementation of our own as a test oracle.
2. **The engine code is written from scratch.** No code is copied from
   llama.cpp or any other inference engine. Formats (GGUF) and interfaces
   (CLI flags) are followed from their descriptions, which is fine; other
   engines are references to check numbers against, never sources.

## How to add a model

A model family brings three things: a config, a tokenizer/chat template,
and a forward pass. The order that has worked:

1. **Read the reference.** Load the model with `transformers` and dump
   per-layer activations and logits for a few tokens (`tools/hf_dump.py`
   is the pattern; `hf_dump_lfm3.py` and `hf_dump_gemma4.py` are the
   model-specific versions).
2. **Load it.** Add the config/tensor mapping to `src/model/` (GGUF
   metadata, Hugging Face `config.json` + safetensors, or llama2.c `.bin`),
   keeping every shape and name from the reference.
3. **Tokenize it.** The tokenizer is part of correctness: byte-level BPE,
   SentencePiece-style BPE, NFC normalization and the chat template all
   come from the model's own `tokenizer.json` / `tokenizer_config.json`.
   Compare token ids with Hugging Face `tokenizers` on a corpus.
4. **Match the logits.** With the reference's weights, logits should agree
   to ~1e-6 relative (f32) at every step: after embedding, each layer's
   norm and attention and MLP, and the final head. Add a golden generated
   by `tools/` and a test in the module, or match the reference text.
5. **Score it.** Perplexity on wikitext-2 against `llama-perplexity`, and
   KL divergence against a f32 reference; then greedy text at
   temperature 0. Publish the numbers the way the existing plans do.
6. **Only then** the fast paths: NEON/i8mm, Vulkan, Hexagon. Each is
   optional and checked against the same external goldens as the scalar
   path, never against the scalar code as an oracle.

Keep the goldens regenerable (`tools/`, `testdata/`) rather than committed
where the files are large. `testdata/` and `hostdata/` are gitignored.

## Running the tests

On the PC (the full suite does not fit in RAM beside anything else):

```
cargo test --release --features vulkan,hexagon -- --skip gemma4_matches_transformers --test-threads=1
cargo test --release --features vulkan,hexagon -p aether-infer --lib gemma4_matches_transformers -- --test-threads=1   # that one alone
```

- `--features vulkan` needs `glslc` at build time and a Vulkan loader at
  run time; `--features hexagon` needs the Hexagon SDK and `qaic`.
- Run the BF16 test on its own, and never beside another Gemma job: the
  models are big.
- Doc-tests run on the host, not the phone.
- A test whose golden is missing prints `SKIP` and passes. `scripts/ci-local.sh` (the checks GitHub's CI ran, now run locally) sets
  `AETHER_REQUIRED_GOLDENS` to the testdata it fetched (comma-separated
  prefixes of the paths under `testdata/`, or `all`), and a missing golden
  under one of them fails instead, so the job cannot pass by checking
  nothing.
- `scripts/ci-local.sh` runs the tests against `target/ci-small-testdata`
  (`AETHER_TESTDATA`): `testdata/` by links, without the models in
  `testdata/models` (stories15M kept) and `testdata/gguf`, and without
  `hostdata/`. That is GitHub CI's old scope: about 95 tests check something,
  the rest print `SKIP`, and the whole script takes about 2 minutes.
  `--changed` adds the model tests of what the branch changed against its
  merge base with `origin/main` (one model's file: that model's tests; GPU
  code: the GPU tests; docs, plans and scripts: none), and falls back to
  `--full` when a file every model goes through changed (the session, the
  API, the CPU kernels, the shared model code, `Cargo.toml`). Use it for
  each step. `--full` runs every model, one test at a time, in about an
  hour: run it once before merging a branch that changed shared code.
  Both run the GPU tests with the `vulkan` feature, which the workspace's
  default build leaves out; the DSP's tests need the phone.

On the phone (iQOO 13, over adb), `.cargo/config.toml` sets the NDK linker
and `scripts/adb-run.sh` as the runner:

```
cargo test --release --target aarch64-linux-android
cargo test --release --target aarch64-linux-android -p aether-infer --lib tensor::   # one module
cargo run --release --target aarch64-linux-android -p aether-bench --example bench_sum
```

The runner pushes each binary to `/data/local/tmp/aether/`, runs it and
deletes it; it serializes runs, so one phone is enough. Check the SoC
temperature before trusting a benchmark; another run may just have heated
it.

## Benchmarks

Always `--release` (the release profile keeps debug symbols for
`simpleperf`). Use `aether::bench::bench` and wrap inputs and results in
`black_box`: the compiler otherwise collapses repeated pure calls (ten
identical sums once ran as one). `bench/examples/bench_suite.rs` is the suite
used for the published numbers; small, reproducible runs on a cooled phone
beat one long sweep. Report the conditions (cores, temperature, commit)
with the numbers.

## Style

The code keeps its hand-formatted style: long one-line signatures, aligned
where it helps. `rustfmt.toml` describes it (`max_width` 160,
`use_small_heuristics = "Max"`); the existing files are formatted in one
commit with the workspace move, and `scripts/ci-local.sh` checks `cargo fmt --check` from then
on. Until then, write new code in the surrounding style rather than running
`cargo fmt` over a file.

## License

Contributions are accepted under the project's terms, MIT OR Apache-2.0,
at your option (the Rust ecosystem's default). Unless you explicitly state
otherwise, any contribution intentionally submitted for inclusion in the
work by you, as defined in the Apache-2.0 license, shall be dual licensed
as above, without any additional terms or conditions. By opening a pull
request you confirm you wrote the code and can license it this way, and
that it is not copied from another engine.
