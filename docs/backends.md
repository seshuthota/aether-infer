# Backends

One `Model::load` call, the backend as an option (`aether::Backend`):

| Backend | Build | Runs | Model files |
| --- | --- | --- | --- |
| `Cpu { cores }` | default | any target; NEON, dotprod, i8mm picked at run time on arm64 | every format and family |
| `Gpu` | `--features vulkan` | a Vulkan 1.1 GPU with compute; tuned on the Adreno 830 | quantized GGUF (Q4_0, Q5_0, Q8_0, Q4_K, Q6_K), including LFM3 |
| `GpuWithCpuPrompt { cores }` | `--features vulkan` | prompt batched on the CPU, its KV cache copied to the GPU, decode on the GPU | as `Gpu`; not Gemma 4 or LFM3 (`Unsupported`) |
| `GpuWithCpuDecode { cores }` | `--features vulkan` | prompt batched on the GPU, its KV cache (and LFM3's conv states) copied to a CPU copy of the model, decode on the CPU; later turns prompt on the CPU | Gemma 4 and LFM3 (the per-layer GPU path); uniform models (Qwen, SmolLM2, Llama) are `Unsupported` |
| `Dsp { dir, threads }` | `--features hexagon` | Hexagon v79 cDSP (Snapdragon 8 Elite) through FastRPC | `--pure` Q4_0 GGUF, or Q4_K_M; including LFM3 |
| `DspWithCpuDecode { dir, threads, cores }` | `--features hexagon` | prompt on the DSP, its KV cache (and LFM3's conv states) copied to a CPU copy of the model, decode on the CPU; later turns prompt on the CPU | LFM3 and Gemma 4 (the DSP's per-layer path); uniform models are `Unsupported` |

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
- **Formats.** f32, f16, bf16, Q8_0, Q4_0, Q5_0, and the K-quants Q4_K /
  Q6_K from GGUF. `LoadOptions::format` quantizes f32 / f16 checkpoints at
  load time (with an importance matrix if given).
- **Memory.** GGUF weights are memory-mapped, not copied; repacked layouts
  (four rows interleaved for `sdot` / `smmla`) are built once at load.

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
