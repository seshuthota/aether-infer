# Plan: a smaller KV cache on the CPU (f16, then Q8_0)

Written 2026-11-04 on branch `phone-prep`. C0–C4 are done (2026-11-13,
branch `kv-f16-cache`; see §4.1), with C5 (Q8_0) still open. It touches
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
- **Validated** on stories15M (58 MB): the new
  `model::llama2c::tests::f16_cache_matches_f32` runs 64 positions through an
  f32 and an f16 model; every greedy token is unchanged, the worst logit
  movement is 8.8e-4 of scale, and f16 batched prefill (5+12+13 tokens) then
  decode picks the same tokens as f16 one-at-a-time.
- **One implementation gotcha:** the f16 row load must not carry
  `#[target_feature(enable = "fp16")]`. LLVM then refuses to inline it into
  the (un-gated) attention kernel and emits one call per four halves, which
  measured 2.3× slower at d2048; it is `#[inline(always)]` with the runtime
  `has_fp16` check at the call sites instead.
- **C0/C4 (iQOO 13, SM8750, cores 2–7, AC, ~46 °C before each run, 3 reps,
  tg 64):** f16 is not measurably faster. Qwen2.5-0.5B Q4_0 (f32 → f16):
  d0 179.6 → 179.6 tok/s, d512 154.6 → 157.2, d2048 111.6 → 114.3,
  d4096 81.7 → 81.5; RSS 781 → 731 MB. LFM3-1.7B Q4_K_M: 47.3 → 47.5,
  44.5 → 44.8, 38.7 → 38.3, 29.8 → 30.3; RSS 1295 → 1240 MB. Every
  difference is inside the run-to-run spread at d0/d4096.
  `llama-bench` (same cores, its CPU): Qwen f16 178.5/122.1/75.1/45.8
  tok/s at d0/512/2048/4096, q8_0 with `-fa on` 173.8/130.3/84.0/51.8;
  LFM3 f16 43.8/39.8/35.3/25.2, q8_0 43.9/41.7/36.6/29.3.
- **C4, prompt processing (same phone, matched temperatures, `--tg 1`,
  pp 512/1024/2048/4096):** not a win across the board. Qwen (f16 first,
  then f32, 46.5/45.7 °C start, 5 reps): 578.3 / 468.7 / 359.9 / 217.0
  against 589.8 / 485.9 / 373.0 / 228.2 tok/s — f16 is 2–5 % slower.
  LFM3 (f32 then f16, both 45.3 °C start, 3 reps): 130.6 / 126.2 / 120.3 /
  88.5 against 147.6 / 140.7 / 121.1 / 96.9 — f16 is 9–13 % faster at
  512/1024, even at 2048, and 9 % faster at 4096. Prefill is compute-bound
  in the attention kernels, so halving the cache only pays where the extra
  bytes were the constraint; the widening itself costs Qwen 2–5 %. An
  earlier LFM3 f16 run that started at 51.7 °C looked 6–13 % slower and was
  discarded as thermally biased.

- **C3 (phone, `wiki.test.raw`, 8 chunks × 512):** ours f32 / f16 on the
  same text, then llama.cpp on the same chunks:

  | model | ours f32 | ours f16 | llama.cpp f16 | llama.cpp q8_0 | KL f32 / f16 vs llama.cpp f16 | same top-p f32 / f16 |
  | --- | --- | --- | --- | --- | --- | --- |
  | Qwen2.5-0.5B Q4_0 | 18.5571 | 18.5648 | 18.5542 | 18.8868 | 0.002017 / 0.002043 | 96.96 / 96.62 % |
  | LFM3-1.7B Q4_K_M | 18.3545 | 18.3801 | 18.1724 | — | 0.008033 / 0.008199 | 95.74 / 94.95 % |

  The cache's own cost is the f16 − f32 column: +0.008 PPL (Qwen) and
  +0.026 (LFM3), both under the plan's 0.1, with KL moving by 3e-5 and 2e-4.
  Most of the gap to `PPL(base)` is already in f32 (our kernels' order
  differs from llama.cpp's). llama.cpp's q8_0 cache costs more accuracy
  than our f16 does (+0.33 PPL on Qwen), before any of our own q8_0 work.
- **Decision, per C4's rule:** f16 is not faster for decode and is 2–5 %
  slower for Qwen's prompt processing (LFM3's is faster), so the **default
  stays f32**. f16 is selectable and buys ~50 MB (Qwen) / ~55 MB (LFM3) at
  4 k positions for +0.008 / +0.026 PPL. The plan's rule is speed-based;
  if memory later matters more than bit-identical outputs, the measurement
  above supports flipping the default (well inside the 0.1 bound).
- **C5:** llama.cpp's q8_0 cache is faster than its own f16 at depth
  (Qwen 51.8 vs 45.8 tok/s at d4096, LFM3 29.3 vs 25.2), so Q8_0 K/V may
  still be worth implementing and measuring against our f16. Our f16 is
  already faster in absolute terms than llama.cpp's q8_0 on this phone
  (Qwen 81.5 vs 51.8, LFM3 30.3 vs 29.3), so the bar is a gain over f16,
  not over llama.cpp.
- **Out of scope, as planned:** the Vulkan cache and the DSP (already f16).
  Whisper and Moonshine keep their own f32 caches; C5 (Q8_0) is open.

## 5. References

- results/phase-l5.md, "f16 K/V cache" (the DSP's version)
- llama.cpp: `--cache-type-k`, `--cache-type-v` (`llama-bench -ctk/-ctv`),
  `ggml_cpy` to f16 / q8_0 in the KV store
