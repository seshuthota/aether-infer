# Plan: a smaller KV cache on the CPU (f16, then Q8_0)

Written 2026-11-04 on branch `phone-prep`. Not started. It touches
`model/transformer.rs` and the attention kernels, and `plans/kquant-decode.md`
touches the matmul dispatch next to them, so it starts after `kquant-decode`
is merged.

## Progress (2026-11-14, branch `kv-f16`, `plans/next-six.md` T3)

| Step | State | Result |
| --- | --- | --- |
| C0 | done | below: f32 cache, and llama.cpp's f16 and q8_0 caches, in one session |
| C1 | done | store/load bit for bit against numpy; every attention kernel with f16 K/V within the f32 bounds |
| C2 | done | `LoadOptions::kv_cache`, `SynthesizerOptions::kv_cache`, `-ctk`/`-ctv`, `aether_open_kv`, the AAR's `KvCache`; batch = decode bit for bit on the host (Gemma 3, LFM3, Qwen2.5), f32 unchanged |
| C3 | done on the PC | PPL f16 − f32: Qwen Q4_0 +0.011, Q4_K_M +0.002, LFM3 −0.023; within 0.016 of llama.cpp's f16 (below). Qwen3-TTS: Q4_K_M codes agree with the reference as often as with f32 (148 vs 147 of 173); the shipped GGUF as intelligible (Whisper, 24 clips) |
| C4 | done | f16 is slower on the phone (prompt at depth up to 20%, decode up to 7%) for 32–70 MB less memory: **the default stays f32**, f16 is an opt-in for memory. The likely cause, and a follow-up, below |
| C5 | written; PC done, phone owed | branch `duplex-q8kv` (for LFM3-Duplex at depth). Store = llama.cpp's quantizer byte for byte; kernels = f32 kernels on the dequantized rows. PPL/KL equal llama.cpp's q8_0 **without its Hadamard rotation** (within 0.09 PPL, 0.0024 KLD); against f32: Qwen +0.75 / +0.55, LFM3 +0.04. llama.cpp's default rotates Q/K/V and halves Qwen's cost: a follow-up (C5b). Phone speed and the NEON load owed |

C3, 20 × 512 wikitext-2, KL against the f32 / bf16 bases (raw output:
`../Aether/results/next-six/t3-kv-f16/`):

| model | llama.cpp f16 | Aether f32 | Aether f16 | llama.cpp q8_0 |
| --- | --- | --- | --- | --- |
| Qwen2.5 0.5B Q4_0 | 19.7283 / 0.18101 | 19.7254 / 0.18129 | 19.7366 / 0.18128 | 20.0143 / 0.19704 |
| Qwen2.5 0.5B Q4_K_M | 16.7508 / 0.03276 | 16.7394 / 0.03312 | 16.7414 / 0.03294 | 16.9846 / 0.04539 |
| LFM3 1.7B Q4_K_M | 24.8278 / 0.11797 | 24.8663 / 0.11872 | 24.8431 / 0.11988 | 24.9045 / 0.11686 |

(PPL / mean KLD.) llama.cpp's `-ctk f32` run equals its f16 run to the last
digit although it stores f32 (48 against 24 MiB): with `-fa on` its CPU
attention apparently works at f16 precision either way, so it has no f32
row of its own here.

C0 / C4 on the phone (2026-11-14; raw output: `../Aether/results/next-six/t3-kv-f16/c4-phone.txt`).
iQOO 13, `aether bench --cores 2-7 -p 512 -n 64 -d 0,512,2048,4096 -r 1`,
f32 and f16 alternated three times (f32 f16 / f16 f32 / f32 f16), each run
started below 47 °C, on the charger; llama-bench d02b4c0d6 (`taskset fc`,
`-t 6 -fa 1`) once with each of its caches in the same session. tok/s, the
mean of the three runs (the first, coolest f32 run included); peak RSS from
`toybox time -v` over the whole run (to depth 4096):

| | Aether f32 | Aether f16 | llama.cpp f16 | llama.cpp q8_0 |
| --- | --- | --- | --- | --- |
| **Qwen2.5 0.5B Q4_0** pp512 | 542 | 498 | 504 | 380 |
| tg64 | 158 | 152 | 142 | 137 |
| pp512 @ d512 / d2048 / d4096 | 423 / 244 / 158 | 353 / 201 / 126 | 329 / 177 / 111 | 212 / 91 / 53 |
| tg64 @ d512 / d2048 / d4096 | 140 / 105 / 79 | 132 / 102 / 76 | 103 / 62 / 38 | 108 / 70 / 45 |
| peak RSS | 777–818 MB | 728–742 MB | 749 MB | 691 MB |
| **LFM3-1.7B Q4_K_M** pp512 | 104 | 100 | 102 | 65 |
| tg64 | 39.3 | 38.6 | 33.9 | 18.4 |
| pp512 @ d512 / d2048 / d4096 | 98.8 / 85.4 / 64.8 | 90.3 / 71.9 / 52.0 | 73.0 / 70.2 / 60.1 | 56.1 / 44.8 / 41.8 |
| tg64 @ d512 / d2048 / d4096 | 37.2 / 34.2 / 29.7 | 36.6 / 32.4 / 27.5 | 20.4 / 23.4 / 13.4 | 23.3 / 19.3 / 20.5 |
| peak RSS | 1330 MB | 1298 MB | 2309 MB | 2280 MB |

C4's rule (f16 the default if not slower at depth 0 and faster from 512 up)
is not met: f16 is slower at every depth, most in the prompt at depth
(Qwen −20%, LFM3 −20% at 4096) and by up to 7% in decode (LFM3 at 4096).
It saves 50–70 MB on Qwen and 32 MB on LFM3 (6 attention layers). Aether's
f32 decode stays ahead of llama.cpp's f16 at every depth (Qwen 79 against
38 tok/s at 4096).

Why f16 loses, read from the kernel (not yet measured on its own): in
`group_fixed` (NEON) every query head of a group re-reads the group's key
and value rows, and an f16 row is widened (`fcvtl`) again for each head:
7 times per row on Qwen (14 query heads over 2 K/V heads). The
rows of one `POS_BLOCK` stay in cache across the heads, so the halved bytes
barely show and the repeated widening is pure cost; the prompt pass, with
more heads' work per row, loses most. A follow-up (C4b, not started): widen
each block of rows once into an f32 scratch shared by the group's heads,
checked by the existing f16 goldens bit for bit and this table re-run.
(Branch `kv-f16-cache`, a separate implementation of T3, measured f16
neutral in decode on the same phone after fixing an out-of-line f16 load.)

Left out, with their own caches: Whisper (self-attention cache, per-window
cross-attention K/V), Moonshine, the GPU (its own buffers) and the DSP
(already f16). Qwen3.5's Gated DeltaNet layers keep a recurrent state, not
a KV cache.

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

Result (2026-12-04, PC; raw `../Aether/results/next-six/t3-kv-f16/c5/`):
llama.cpp (since PR 21038) rotates Q, K and V with a Walsh–Hadamard matrix
when the cache is quantized, and C0/C3's q8_0 row was taken that way. With
`LLAMA_ATTN_ROT_DISABLE=1` it gives what Aether gives:

| model | llama.cpp rotated | llama.cpp unrotated | Aether |
| --- | --- | --- | --- |
| Qwen2.5 0.5B Q4_0 | 20.0143 / 0.1970 | 20.5623 / 0.2216 | 20.4749 / 0.2192 |
| Qwen2.5 0.5B Q4_K_M | 16.9846 / 0.0454 | 17.3561 / 0.0563 | 17.2941 / 0.0545 |
| LFM3 1.7B Q4_K_M | 24.9045 / 0.1169 | 24.9681 / 0.1180 | 24.9106 / 0.1201 |

C5b, later: the rotation. Rotate each head's q and k by the same
orthonormal Hadamard matrix (scores unchanged in exact arithmetic) before
k is quantized, and v before it is stored, with the inverse applied to the
attention output. It is worth doing for models with outlier key channels
(Qwen); LFM3 gains 0.06 PPL from it.

## 4. What the review will check

- f32 mode bit-identical to today for every model.
- Every attention path reads the same format it was written in (sliding
  rings and rollback included).
- PPL and KL against llama.cpp's matching cache type, not just against our
  own f32.
- Same-session, alternated timings with conditions recorded.

## 5. References

- results/phase-l5.md, "f16 K/V cache" (the DSP's version)
- llama.cpp: `--cache-type-k`, `--cache-type-v` (`llama-bench -ctk/-ctv`),
  `ggml_cpy` to f16 / q8_0 in the KV store
