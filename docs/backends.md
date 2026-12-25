# Backends

One `Model::load` call, the backend as an option (`aether::Backend`):

| Backend | Build | Runs | Model files |
| --- | --- | --- | --- |
| `Cpu { cores }` | default | any target; NEON, dotprod, i8mm picked at run time on arm64 | every format and family |
| `Gpu` | `--features vulkan` | a Vulkan 1.1 GPU with compute; tuned on the Adreno 830 | quantized GGUF (Q4_0, Q5_0, Q8_0, Q4_K, Q6_K), including LFM3 |
| `GpuWithCpuPrompt { cores }` | `--features vulkan` | prompt batched on the CPU, its KV cache copied to the GPU, decode on the GPU | as `Gpu`; not Gemma 4 or LFM3 (`Unsupported`) |
| `GpuWithCpuDecode { cores }` | `--features vulkan` | prompt batched on the GPU, its KV cache (and LFM3's conv states) copied to a CPU copy of the model, decode on the CPU; later turns prompt on the CPU | Gemma 4 and LFM3 (the per-layer GPU path); uniform models (Qwen, SmolLM2, Llama) are `Unsupported` |
| `Dsp { dir, threads }` | `--features hexagon` | Hexagon v79 cDSP (Snapdragon 8 Elite) through FastRPC | `--pure` Q4_0 GGUF, or Q4_K_M; including LFM3 |
| `DspWithCpuDecode { dir, threads, cores }` | `--features hexagon` | prompt on the DSP, its KV cache (and LFM3's conv states) copied to a CPU copy of the model, decode on the CPU; later turns prompt on the CPU | LFM3 and Gemma 4 (the DSP's per-layer path); uniform models are `Unsupported`. Dory2 too: its prompts' matrix products (32 tokens or more, later turns' as well) run on the DSP over the CPU's one copy of the weights |

A build without a backend's feature loads to an `ErrorKind::Unsupported`
error; so do a phone without a usable GPU or DSP, and a model or a matrix
format the backend has no path for (Qwen3 and Qwen3.5 on the GPU and the
DSP). The CPU may still run it; a `Load` error (a bad file) it would not.
In the C ABI that is `AETHER_ERR_UNSUPPORTED`, in the AAR an
`AetherException` of kind `UNSUPPORTED`.

## CPU

- **Threads.** `cores` pins one thread per listed core (the calling thread
  is the first); `None` is one unpinned thread. On the Snapdragon 8 Elite
  (cores 0–5 at 3.53 GHz, 6–7 the 4.32 GHz prime cores) `2-7` was the
  fastest set measured for Qwen2.5-0.5B Q4_0 decode.
- **Decode's work split.** Each product's rows go to the threads in pieces
  that shrink toward its end (sized by bytes of weights), so the threads
  finish together: decode 3-5 % faster on LFM3-1.7B and Gemma 4 E2B,
  same results. `AETHER_DECODE_GUIDED=0` returns to even blocks.
  The attention of wide heads (Gemma's 256 and 512) is shared by chunks of
  the context rather than by head; `AETHER_DECODE_OFF=wide-heads` turns
  that off.
  `AETHER_POOL_PROFILE=1` prints where a decode token's time goes (each
  thread's work, waits and idle time, by call site) to stderr.
- **Formats.** f32, f16, bf16, Q8_0, Q4_0, Q5_0, and the K-quants Q4_K /
  Q6_K from GGUF. `LoadOptions::format` quantizes f32 / f16 checkpoints at
  load time (with an importance matrix if given).
- **Memory.** GGUF weights are memory-mapped, not copied; repacked layouts
  (four rows interleaved for `sdot` / `smmla`) are built once at load.
- **Loops** (Dory2.0-4B, on the CPU or `DspWithCpuDecode`). The model runs its 24 middle layers 1
  to 4 times a token: `LoadOptions::loops`, `--loops N` (or llama.cpp's
  `--override-kv dory2.num_loops=int:N`), `aether_open_loops`. The file's
  own count is 4; NVIDIA recommends 2. More loops answer better, and cost
  time and KV cache per token (52, 76, 100 or 124 layers).
  `Session::set_loops` (`aether_set_loops`) changes the count without
  loading again; it empties the KV cache, which is kept per loop
  (llama.cpp's `per_loop`). Lookup and draft models are not supported.
- **Mixture of experts** (MiniCPM5-15B-A2.5B, CPU only).
  `LoadOptions::expert_cache` (bytes; `aether run`, `bench` and `perplexity --expert-cache MB`,
  `aether_open_experts`) reads the routed experts (8.2 GB of the 9.1 GB
  Q4_K_M) from the file with direct I/O into a cache of that size, one LRU
  for all layers, instead of mapping all of them. While a layer computes,
  the next layer's 12 likeliest experts are read ahead
  (`AETHER_EXPERT_PREFETCH_N`, `AETHER_EXPERT_PREFETCH=0` turns it off), and
  each of the layer's own experts is computed as soon as it is in memory; a
  layer's own misses are read before any read-ahead, and read-ahead it did
  not choose is dropped if its read has not started. The output is the same
  bits as with every expert mapped; the speed depends on the hit rate (about
  88 % of a token's experts at 2 GB, 92 % at 3 GB on the phone) and the
  storage's bandwidth. On the iQOO 13, 256 tokens of decode: 10.3 tok/s at
  2 GB, 13.7 at 3 GB (cores 2-7). `Model::expert_cache_stats` gives the
  hits, misses, bytes read and time spent waiting for experts. An
  **expert pack** (`aether pack-experts -m MODEL -o FILE`,
  `Model::pack_experts`, `aether_pack_experts`; 8.2 GB, 14 s on the phone)
  holds the same expert bytes with each expert's three matrices side by
  side: with `LoadOptions::expert_pack` (`--expert-pack FILE`) a miss is one
  read of about 2 MB instead of three, about 20 % faster decode on the
  phone's flash; same output.
  The cache's slots are sized per class of layer (MiniCPM5 Q4_K_M: 13
  layers of 2.04 MB experts, 14 of 1.77 MB), every layer getting the same
  number of slots: 1103 experts in 2 GB instead of 1028
  (`AETHER_EXPERT_SLOT_CLASSES=0` sizes them all for the largest).
  `AETHER_EXPERT_IO` sets the reading threads (default 4), pinned to the
  cores the products leave (`AETHER_EXPERT_IO_CORES` to choose them): on the
  phone, unpinned readers cost about 9 %.
  A **trained expert predictor** (`LoadOptions::expert_predictor`,
  `--expert-predictor FILE`, `aether_open_experts`' `expert_predictor`;
  MiniCPM5: OpenBMB's `MiniCPM5-15B-A2_5B-expert_prefetch_predictor.safetensors`
  from `openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF`, 35 MB, kept as 19 MB of
  Q8_0) chooses the read-ahead instead of the next layer's router: it sees
  this layer's normed input and the next layer's of the token before, and
  also reads ahead layer 1 from the dense layer 0. Same output. On the
  routing traces it finds 85 % of a layer's experts in its top 16 (the
  router's guess 75 %), for 13 % fewer reads at 2 GB with the top 12; on
  the PC, 24 tokens at about 1 GB: 15 % fewer misses, 5 % fewer bytes.
  With it the cache reads ahead all 16 predicted experts (12 without):
  on the iQOO 13, 256 tokens from the pack, 11.9 -> 12.5 tok/s at 2 GB
  and 15.1 -> 16.5 at 3 GB against the router's top 12.
  An opt-in approximation, off by default, changes the output for speed: a
  token's lowest-weighted experts that are not in the cache are left out
  instead of read, at most `AETHER_EXPERT_SKIP=K` of them, or only those
  under a share of the token's router weight (`AETHER_EXPERT_SKIP_SHARE`,
  e.g. 0.03); `AETHER_EXPERT_SKIP_RENORM=1` rescales the kept weights (worse
  on the phone). At 2 GB from the pack: K=2 +14 % decode at KL 0.0161,
  share 0.03 +20 % at 0.0190, against exact's 0.0142 (KL to llama.cpp).
  The counts' `skipped` says how many were left out.

## GPU (Vulkan)

- **Build.** `glslc` compiles `crates/aether/shaders/*.comp` to SPIR-V at
  build time: `$GLSLC`, else the one in `PATH`, else the Android NDK's
  (`shader-tools/`). At run time it needs a Vulkan loader (`libvulkan.so`,
  present on Android).
- **What runs there.** Decode (one token a step), the prompt as batched
  passes, and few-token checking passes for prompt lookup. Greedy decoding
  takes the GPU's argmax instead of reading back the logits.
- **Prompt submissions.** A prompt is one command buffer per layer, and
  they are queued four deep instead of waited for one at a time, so the CPU
  records the next layer while the GPU runs this one (`Gpu::submit_async`).
  On the Adreno 830 that share fell from 10–12 % of the pass's wall to
  **2 %** (Gemma 4, 512 tokens: 278.8 → 325.0 tok/s at 2.40/2.44 GHz). A
  whole pass in one submission is not sent: the PC's Intel GPU watchdog
  stops it part-way (kept per layer for that reason).
- **GPU prompt, CPU decode.** `GpuWithCpuDecode` runs the prompt on the
  GPU, copies its KV cache — and LFM3's 13 conv states — into a CPU copy
  of the model, and decodes there (Gemma 4 and LFM3 only). The copy is
  1.93 ms for Gemma 4 at 2048 tokens (42.0 MiB, 22.8 GB/s measured on the
  phone; `HOST_CACHED` is no faster). It costs a second copy of the
  weights: 4.6 GB peak PSS for Gemma 4 Q4_0 with both models, 3.3 GB with
  the GPU's mapped weight pages released (`GemmaGpu::release_uploaded`,
  done by this backend), and 3.3 / 2.3 GB for LFM3. Later turns prompt on
  the CPU, whose cache is the live one; lookup/draft decoding is refused.
  Measured on the phone (3 rounds, 2.00/2.25 GHz caps): the prompt is
  3.5–4.2 % below `Gpu`'s (the second model's 1.1 GB on a 13/15 GB phone,
  not the pass), and decode is the CPU's — Gemma 4 35.2 against the GPU's
  18.8 tok/s, LFM3 53.1 against 32.9.
- **Accuracy.** Decode rounds activations to 8 bits where the GPU has int8
  dot products; greedy text can part from the CPU's at a near tie a few
  tokens on. Perplexity and KL are checked against llama.cpp's.
- **Portability.** Developed on an Adreno 830; the host's GPU runs the same
  shaders for the PC tests (an Intel iGPU here). Other mobile GPUs are not
  tested yet.

## Hexagon DSP

- **Build.** Needs the Hexagon SDK (`$HEXAGON_SDK_ROOT`, else
  `~/.hexagon-sdk/6.4.0.2`) with `qaic` and `hexagon-clang`; `build.rs`
  builds `crates/aether/dsp/` into `libaether_dsp.so` and embeds it. No
  part of the SDK is in this repository, and no prebuilt DSP library is
  shipped (its redistribution terms are not checked yet).
- **Loading.** At run time the library is written to `dir` (a writable
  directory: an app's files directory, or next to the executable by
  default) and loaded by FastRPC from there. **Unsigned modules load only
  on some devices**: those that allow unsigned cDSP processes (the iQOO 13
  used here does). On a locked phone the load fails with an `Unsupported` error;
  CPU and GPU are the portable paths.
- **What runs there.** The prompt in batches on HMX (the matrix unit) for
  Q4_0, in 8-token passes on HVX for Q4_K_M, then one DSP call per decode
  step. `threads` is the DSP threads (6 was fastest).
- **DSP prompt, CPU decode.** `DspWithCpuDecode` (CLI: `-dev dsp
  --cpu-decode`) runs the prompt on HMX, then copies the DSP's f16 KV
  cache (widened to f32) and LFM3's conv states into a CPU copy of the
  model, which decodes. The DSP's prompt is faster than the CPU's and its
  decode slower (LFM3: 25–27 against 48–51 tok/s), so this route takes
  the better of each. On the phone (2026-11-27, charging): LFM3-VL image
  chat (275-token prompt, 63 tokens) 2.85–2.96 s against the CPU's
  3.95–4.0 and the DSP's 4.0–4.15; LFM3-Audio voice chat with an 11 s clip:
  first audio after 0.86 s against the CPU's 1.60, at the CPU's 1.65–1.86x
  real time (the DSP alone: 1.04–1.16x). It costs a second copy of the
  weights (peak RSS 2.5 GB against 1.4–1.5 for LFM3-VL). For a short
  prompt the CPU alone is as fast. Gemma 4 works too; its first CPU steps
  page in the CPU copy's weights (29 tok/s over 63 tokens), and over 200
  tokens decode is a CPU session's (33.6–35.1 against 34.2–34.8 tok/s).
- **Simulator.** The DSP kernels are tested on the PC with the SDK's
  `hexagon-sim` (HVX v79), without a phone.

## Speculative decoding

On every backend, `GenerateOptions::lookup` turns on prompt lookup
decoding: draft tokens copied from an earlier match in the text, checked in
one batched pass. On the CPU a draft model (`LoadOptions::draft`, same
vocabulary) can propose them instead. Greedy text stays the model's
(up to near ties in the batched pass); sampled text keeps the sampler's
distribution.
