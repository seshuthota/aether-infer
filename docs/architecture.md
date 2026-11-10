# Architecture

```
Model::load ──► Backend ──► session (CPU / GPU / DSP) ──► model ──► kernels
   api.rs                     session.rs                 model/     kernels/
                                   │
                         tokenizer/, chat.rs (text in, text out)
                         format/ (GGUF, safetensors, llama2.c)
```

Everything below `api.rs` is `pub(crate)`. The `internals` feature opens it
for the workspace's own tools and benchmarks, with no stability promise.

## The layers

- **`api.rs`: the public API.** `Model::load(path, &LoadOptions)` opens the
  file on one `Backend` and checks the inputs; `model.session()` gives a
  `Session` with a KV cache. A `Model` is a shared handle: on the CPU any
  number of sessions run on one copy of the weights (`Transformer::share`),
  the GPU and the DSP make one session at a time. `Session::generate` renders the chat template,
  runs the prompt, samples and streams pieces; `Session::eval` is one
  batched pass for callers with their own loop. All errors are
  `aether::Error`.
- **`session.rs`: one session type per backend.** `Session` (CPU),
  `GpuSession`, `DspSession`: each holds its model, its tokenizer (`Text`)
  and the decode loop for plain, prompt-lookup and (CPU) draft-model
  generation. `Stats` records prefill and decode separately.
- **`model/`: the models.** `config.rs` describes a model (layer kinds:
  attention with an optional sliding window, or LFM3's short convolution;
  head sizes per layer; RoPE layout, including its scaling divisors) and
  holds one `Arch` per family — the properties a family fixes (norm
  placement, Q/K and V norms, RoPE layout, layer kinds, gates, activation,
  embedding scale) that the loaders read once and fill into the `Config`.
  What a file may or may not carry (QKV biases, a separate output matrix
  rather than tied embeddings) is read from its tensors. `transformer.rs` is the CPU forward
  pass, written once for every family from that description, token by
  token (`forward`) or a prompt at a time (`forward_batch`).
  `gpu.rs` / `gpu/gemma.rs` and `dsp.rs` are the same pass on the other
  backends. `gguf.rs`, `hf.rs` and `llama2c.rs` load the three file kinds;
  `sampler.rs` is temperature, top-k and top-p sampling.
- **`kernels/`: the arithmetic.** `scalar.rs` is the plain-Rust version of
  every kernel (and the path on non-arm64 targets); `neon.rs` and
  `neon_quant.rs` are the arm64 versions (NEON, `sdot`, `smmla` for i8mm),
  chosen at run time; `vulkan.rs` drives the GLSL shaders in
  `crates/aether/shaders/`; `hexagon.rs` talks to the DSP library in
  `crates/aether/dsp/` (C with HVX and HMX intrinsics) over FastRPC.
- **`weight.rs`, `quant.rs`, `tensor.rs`, `aligned.rs`:** weight storage
  (mapped from the file where possible, repacked for the dot-product
  instructions), the quantization formats (Q8_0, Q4_0, Q5_0, Q4_K, Q6_K,
  Q8_K), and aligned buffers.
- **`format/`:** GGUF reading and writing, safetensors, the importance
  matrix, quantizing a file (`aether-quantize`), and a small JSON reader for
  `config.json` / `tokenizer.json`.
- **`tokenizer/`:** llama2.c's SentencePiece-style tokenizer, byte-level BPE
  (SmolLM2, Qwen2.5, Qwen3, LFM3) and Gemma's SentencePiece BPE, with NFC normalization from
  generated Unicode tables. `chat.rs` holds the chat templates and the
  filter that hides a reasoning span.
- **`pool.rs`, `sys/`:** a thread pool pinned to chosen cores, CPU feature
  and topology detection, and the thermal / battery readings
  (`monitor.rs`) that benchmark runs record.
- **`eval.rs`:** perplexity and KL divergence, against our own f32 model or
  against a llama.cpp `--kl-divergence-base` file.

## A decode step on the CPU

1. The token's embedding row is read (dequantized if needed).
2. Per layer: RMSNorm, then attention (Q/K/V projections, RoPE, the new K/V
   written to the cache, attention over the cached positions) or the short
   convolution, then the feed-forward block (gate/up, SwiGLU or GeGLU,
   down), each with its residual add.
3. The final norm and the output projection give one logit per vocabulary
   token; the sampler picks the next token.

The matrix-vector products dominate: each decode step reads every weight
once, so decode speed is set by memory bandwidth, and the quantized formats
are as much about bytes moved as about size on disk. The prompt is
different: `forward_batch` runs many tokens through each matrix at once,
which turns the products into matrix-matrix ones that are compute-bound.

## Correctness

Each piece is checked against an external reference, never a second
implementation of our own: kernels against numpy / PyTorch goldens, models
against Hugging Face `transformers` (logits at every layer) and llama2.c,
tokenizers against Hugging Face `tokenizers`, quantization formats,
perplexity and KL against llama.cpp. `tools/` generates the goldens;
`CONTRIBUTING.md` has the rules.
