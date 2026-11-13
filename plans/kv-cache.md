# Plan: a smaller KV cache on the CPU (f16, then Q8_0)

Written 2026-11-04 on branch `phone-prep`. C1–C2 are implemented (2026-11-13,
branch `kv-f16-cache`; see §4.1); C0, C3 and C4 still need the phone and the
reference runs. It touches
`model/transformer.rs` and the attention kernels, and `plans/kquant-decode.md`
touches the matmul dispatch next to them, so it starts after `kquant-decode`
is merged.

## 1. Why

- **The CPU cache is f32.** `State::key_cache` / `value_cache` are
  `AlignedBuf` of f32 (`src/model/transformer.rs`). llama.cpp's default cache
  is f16, and our accuracy numbers have been compared against its f16 cache all
  along.
- **Decode slows with depth.** Qwen2.5-0.5B Q4_0 on the CPU: 180 tok/s at
  depth 0, 159 at depth 512 (results/phase-7.md, 2026-10-31). Attention reads
  every cached position every token, so its bytes grow with the context while
  the weights stay fixed. Halving the cache halves those bytes.
- **Memory.** Per position, K + V over all layers (calculated):

  | model | layers with a cache × KV width | f32 | f16 | at 4096 positions, f32 → f16 |
  | --- | --- | --- | --- | --- |
  | Qwen2.5-0.5B | 24 × 128 | 24,576 B | 12,288 B | 100.7 → 50.3 MB |
  | LFM3-1.7B | 6 full × 512 (+5 sliding rings of 512 rows) | 24,576 B | 12,288 B | 100.7 → 50.3 MB (+ rings) |
  | Gemma 4 E2B (planned) | 3 full × 512 + 12 sliding × 256 rings | — | — | `plans/gemma4.md` G5 |

- **It has been done once already.** The DSP keeps an f16 K/V cache
  (results/phase-l5.md, "f16 K/V cache", 2026-10-31). Perplexity moved by
  less than 0.1 on every file, and the CPU-side conversion cost showed up in
  the store (+90–123 µs on a 64-token prefix), not in decode.

## 2. Scope

- **In:** f16 K and V on the CPU for decode, the batched prompt pass,
  flash-decoding parts and the sliding rings; then Q8_0 K and V (llama.cpp's
  `-ctk q8_0 -ctv q8_0`) as a second step, measurement-gated.
- **Out:** the GPU (its cache is its own) and the DSP (already f16).
- **Kept:** f32 stays selectable (`--kv f32|f16|q8_0`, default decided in C4),
  and with f32 every model is bit-identical to today.

## 3. Steps

Each step is one commit with its check.

### C0. Baseline (phone)

`bench_suite --tg 64 --depth 0,512,2048,4096` on Qwen Q4_0 and LFM3 Q4_K_M,
cooled, battery, caps recorded; a profile at depth 2048 for the attention
share. Same session: `llama-bench -d 0,512,2048,4096` with its default f16
cache and with `-ctk q8_0 -ctv q8_0 -fa 1`.

### C1. Conversion kernels against numpy

f32 → f16 on store and f16 → f32 on load (NEON `fcvtn` / `fcvtl`; the phone
has fp16; the PC's scalar path uses the same rounding). Golden:
`numpy.astype(float16)`, tails and half-ulp cases included, as
`sim_f16_kv_convert_matches_numpy` did for the DSP.

### C2. The f16 cache through every attention path

The store in the decode step, the prompt pass, the sliding rings, LFM3's
conv rollback (positions only, no conv state), and every attention kernel
(`attention_head`, `attention_group`, `attention_group_part`, the window
variants) reading f16. Check: the existing attention goldens with the inputs
rounded to f16 first (numpy), within the existing bounds; decode against
batched prompt, as today.

### C3. Accuracy

PPL 20 × 512 and KL for Qwen Q4_0, Qwen Q4_K_M and LFM3 Q4_K_M with
`--kv f16`, against today's f32-cache digits and llama.cpp's (same f16
cache). LFM3 context 2048 against HF, as A5. Expect movement under 0.1, as on
the DSP; anything larger is a bug until shown otherwise.

### C4. Speed and the default

C0's runs again with `--kv f16`, alternated with f32 in the same session.
f16 becomes the default if it is not slower at depth 0 and faster from depth
512 up; the results write-up says which.

### C5. Optional: Q8_0 K and V

Blocks of 32 with one scale, as llama.cpp's Q8_0 cache. The score `q · k`
can then use the integer dot products (`sdot`, as the matmuls do) with q
rounded to Q8_0 per head. Check: llama.cpp's quantizer bytes for the store
(`tools/gen_quant.py`), PPL and KL against llama.cpp's `-ctk q8_0 -ctv q8_0`
run from C0. Kept only if C4's method shows a gain over f16.

## 4. What the review will check

- f32 mode bit-identical to today for every model.
- Every attention path reads the same format it was written in (sliding
  rings and rollback included).
- PPL and KL against llama.cpp's matching cache type, not just against our
  own f32.
- Same-session, alternated timings with conditions recorded.

## 4.1 Progress (2026-11-13)

C1 and C2 are in, on branch `kv-f16-cache` (a worktree):

- **C1:** `kernels::f16_to_f32` / `f32_to_f16` convert with F16C on x86
  (`_mm256_cvtph_ps` / `_mm256_cvtps_ph`), FP16 NEON on AArch64
  (`vcvt_f32_f16` / `vcvt_f16_f32`), and the scalar round-to-nearest-even
  path elsewhere. One test checks every f16 bit pattern against
  `quant::f16_to_f32` and the f32→f16 rounding at subnormal and overflow
  edges.
- **C2:** the cache is `Cache::{F32, F16}` in `model/transformer.rs`
  (`State::key_cache` / `value_cache`), written from one f32 K/V row per
  token: decode, the batched prompt pass and the sliding rings all store
  through it and read it back before attention, so a later token reads the
  same rounded values. Attention kernels take `kernels::Row`
  (`F32`/`F16`) closures; the f16 paths widen four (NEON) or eight (AVX2)
  values per load. A CPU without FP16/F16C keeps the scalar kernel.
- **API:** `LoadOptions::kv_cache` (`aether::KvCache::{F32, F16}`), default
  F32; `--kv f32|f16` in `run`, `serve`, `bench` and `perplexity`, with
  `-ctk`/`-ctv` and `--cache-type-k`/`-v` as aliases. The GPU handoff
  (`kv_cache()`) converts once; a pure GPU or DSP session keeps its own
  cache.
- **Validated here** on stories15M (stories15M.bin, 58 MB): a new test runs
  64 positions through an f32 and an f16 model; every greedy token is
  unchanged, the worst logit movement is 8.8e-4 (relative to each vector's
  largest magnitude), and f16 batched prefill (5+12+13 tokens) then decode
  picks the same tokens as f16 one-at-a-time. A CLI smoke test on 8 chunks
  of 128 positions gave PPL 8913.7575 (f32) against 8913.7698 (f16) on
  unrelated README text — not a C3 corpus, just a plumbing check.
- **Not yet:** C0 (phone baseline), C3 (PPL/KL against llama.cpp on
  wikitext) and C4 (same-session timings, the default). The default
  therefore stays f32 until C4.
- **Out of scope, as planned:** Q8_0 (C5), the Vulkan cache and the DSP
  (already f16). Whisper and Moonshine keep their own f32 caches.

## 5. References

- results/phase-l5.md, "f16 K/V cache" (the DSP's version)
- llama.cpp: `--cache-type-k`, `--cache-type-v` (`llama-bench -ctk/-ctv`),
  `ggml_cpy` to f16 / q8_0 in the KV store
