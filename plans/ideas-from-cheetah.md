# Notes: what to borrow from Cheetah (a comparison, not a port)

Written 2026-11-19 from `main` at `935a70e`. Cheetah was read at
`f2f2fd91bb5454d0241a59a32910b67f37958a34` (`v1.0.0-rc5.0`), built from source
for `aarch64-linux-android` (NDK 27.3, `vulkan` feature, shaders with the
NDK's `glslc`) and run beside Aether on the iQOO 13 (SM8750), screen forced
awake (`svc power stayon`, 30-minute timeout, `KEYCODE_WAKEUP` before each
run), 8 threads, greedy, Qwen2.5-0.5B-Instruct.

Numbers are one session, alternated between engines, 3 runs each unless
noted; temperatures from `thermal_zone0` (39–63 °C, and 41–51 °C for the GPU
runs). They are here to justify the conclusions, not as published results —
the raw runs did not go to `../Aether/results/`.

## The measurements

Decode, 128 generated tokens; prefill from a 128-token prompt.

| Backend | Cheetah | Aether |
| --- | --- | --- |
| CPU, BF16 | 8.15 tok/s (8.37 / 7.98 / 8.11) | 29.1 tok/s (29.42 / 29.17 / 28.84) |
| CPU, Q8_0 | — (no CPU quantization) | 96.3 tok/s, prefill 899 |
| CPU, Q4_K_M | — | 124.3 tok/s, prefill 703 |
| GPU, BF16 | 0.99 tok/s | load refused (see below) |
| GPU, Q8_0 | 1.13 tok/s (`CHEETAH_QUANT_Q8=1`) | 72.0 tok/s, prefill 1209 |
| GPU, Q4_K_M | — (Q8 only) | 77.4 tok/s, prefill 1030 |

Two side observations, both useful on their own:

- **A 0.5B model decodes faster on this phone's CPU than on its Adreno**
  (Q8_0: 96.3 vs 72.0 tok/s). The GPU wins prefill (1209 vs 899). Anything
  that assumes "GPU is faster" needs the model size in front of it.
- Cheetah's prompt is processed about as fast as its decode, so first token
  costs ~4 s on CPU and ~5 s on the GPU (wall time line through
  `--max-tokens 1 / 33 / 65`). Aether's batched prefill is 312 tok/s on the
  same prompt, BF16 CPU.

## Why Cheetah is slow here (diagnosis, for the record)

- Its only SIMD kernel is `#[cfg(target_arch = "x86_64")]` AVX2
  (`src/chat/models/native/kernels.rs:104`); aarch64 falls through to
  `dot_row_bf16_fused_portable`, a scalar loop. On a PC the same build does
  21.4 tok/s, above its README's 8 tok/s claim — the AVX2 path is real, it
  just does not exist on ARM.
- `cheetah_vulkan.c` submits and waits per operation: every `vkCmdDispatch`
  is followed by `vkQueueSubmit` and `vkWaitForFences(UINT64_MAX)`, with no
  command-buffer batching and no barriers. ~200 ops per token × one round
  trip each ≈ 1 s per token, which is what the Adreno measured.
- Its Vulkan shaders are found through the **host** `OUT_DIR` path baked into
  the binary; the artifact only runs on the build machine unless the
  `*.spv` files are pushed to that exact directory.
- No CI; `cargo clippy` fails out of the box with 9
  `not_unsafe_ptr_arg_deref` errors, and `/v1/models`-level tests exist but
  no workflow runs them.

None of this reads as a fake engine — 185 unit tests test real contracts
(quantization round-trips, nibble packing, MoE top-k, FFI layouts), the docs
are real, and its greedy text matches ours token for token. It is an
x86-first engine that was never brought up on ARM or a phone GPU, with a
README that lists hardware nobody exercised.

## Ideas worth adopting (ranked)

### 1. Partial residency, RAM↔VRAM only (L)

The one real architectural gap on our side. `Backend` (`api.rs:199`) is
whole-model (`Cpu | Gpu | GpuWithCpuPrompt | Dsp`), and
`plans/release-and-llamacpp-compat.md` §5.3 records that as deliberate.
Cheetah's Ant (`src/ant.rs`, `docs/ANT_MEMORY.md`) does per-tensor tiers, a
planner with eviction policy, prefetch stages, pinned units and a persisted
plan.

What to take: per-layer (or per-tensor) GPU residency with layer *i+1*
uploaded while layer *i* computes, one command buffer per token.
`Backend::Gpu { keep: Offload::Layers(n) }` on the API side; the layout
blocker is that `parts()` stacks `wq/wk/wv` and `w_gate/w_up` into single
buffers (`model/gpu.rs:149`), so placement granularity has to be a layout
decision.

Payoff: a model larger than usable VRAM keeps GPU speed for its resident
part (Gemma 4 BF16 on the Adreno; attention on the GPU with the MLP on the
CPU).

**Skip the disk tier.** `plans/architectures-and-audio.md:1368` already
concludes that paging from flash makes decode storage-bound; Cheetah's third
tier is the part not to copy.

Do it **after T5** (`plans/next-six.md`): with a submit+fence per op,
streaming weights cannot pay off regardless of layout.

### 2. A remembered device profile (S–M)

Ant persists its presets next to the model. We measure a lot and remember
nothing; `--cores 2-7`, threads and backend are re-guessed every run.
`aether tune -m model.gguf` writes `model.gguf.aether.json`
(`{soc, device, cores, threads, placement, t/s, date}`), which `run`,
`serve` and the AAR read when present. Explicit flags always win; nothing
silent.

### 3. `aether inspect` (S)

Their `inspect` + `formats` are the best part of their CLI. Print
architecture, a **format histogram** (mixed-format files are the norm: our
BF16 GGUF has `attn_norm` in F32), context length, tokenizer family, template
presence, and *this build's* verdict — arch supported, backend compiled, and
why not. `--json` for tooling; range validation as they do. This is the
surface that would have made our own BF16-on-GPU refusal self-explaining.

### 4. Capability banner and runtime device choice (S)

Cheetah prints `backends: native, vulkan` and switches with
`CHEETAH_DEVICE` without a rebuild. We require `--features vulkan`, and the
failure is a load-time `Unsupported`. Print compiled backends and detected
CPU features (dotprod / i8mm / bf16) at `bench`/`serve` startup and in
`aether info`; make sure phone artifacts carry Vulkan and Hexagon so
`--device gpu` cannot fail on an install that looks capable.

### 5. Prepared shard cache — only as an enabler for (1) (M)

`cheetah init` writes page-aligned per-layer shards plus a manifest with
unit ids, hiding padding tensors. We mmap the GGUF and already release pages
(`Mmap::release`, `MADV_DONTNEED`, `format/mmap.rs:58`). The useful part is
page alignment per layer — prefetch order, `mlock` of hot layers, release of
consumed layers. Keep GGUF as the input; the prepared directory is a cache
(`aether prepare`), so compatibility is untouched.

### Not worth taking

No-GGUF stance, load-time Q8, saved chat context archives, per-request
`resident_units`, their tool-call parser (we 400 `tools` on purpose,
`docs/serve.md`), and the tiering marketing that ships without an Adreno
number.

Low value but cheap if it ever comes up: `--model-dir` name resolution for
`serve` (their `cheetah serve qwen --model-dir ./models`).

## Guardrails to adopt from their failures

Each is a test we do not have:

- **Submit/fence budget.** Assert ≤ 1 queue submit and ≤ 1 fence wait per
  decode token. This is T5's P1 shape ("record once, one submit, at most one
  wait"); a counter in a test keeps per-op synchronisation from creeping
  back. Cheetah is the counter-example at 0.99 tok/s.
- **Self-contained artifact.** Run the release binary from a temp directory
  with the build tree moved away, and assert it still loads a model. Their
  SPIR-V path is baked in from the host `OUT_DIR`; we use `include_bytes!`
  (`kernels/vulkan.rs:30`), so this is a regression fence, not a fix.
- **Docs = code support matrix.** Generate models × backends from the
  `Arch` table and fail when `docs/backends.md` disagrees. Their README lists
  Adreno support nobody measured.

## Open questions

- Does per-layer residency help on Adreno's UMA once T5 removes the per-op
  overhead, or is a second copy of weights cheaper than the uploads? Needs a
  measurement, not an argument.
- `parts()` stacking versus placement granularity: is `wq/wk/wv` split worth
  it, or do the fused buffers stay and only whole layers move?
- Whether a device profile belongs next to the model file or in one
  per-device file (the AAR would prefer the latter).
