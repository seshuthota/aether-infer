# Plan: 1-bit models (PrismML's Bonsai, ggml Q1_0)

Started 2026-11-22 on branch `one-bit` from `main` at `cfcf36c`. Model
facts come from the Hugging Face cards of `prism-ml/Bonsai-*-gguf` and
`prism-ml/Ternary-Bonsai-*-gguf` (read 2026-11-21). Format facts come
from upstream llama.cpp's `ggml-common.h` and gguf-py's `quants.py` at
`d02b4c0d6` (2026-11-02). Results go to
`../Aether/results/one-bit/`.

## Why

Decode on the phone is limited by memory bandwidth, so its speed is set
by bytes read per token, not by parameter count. A Q1_0 weight is 1.125
bits (one sign bit, plus one f16 scale per 128 weights), against 4.5 for
Q4_0. An 8B model in Q1_0 (1.16 GB) reads about as many bytes per token as
Gemma 4 E2B in Q4_0 does today. The models are trained for the format.
Squeezing an ordinary model to 1 bit after training (llama.cpp's IQ1_S)
is not the target.

| Model (PrismML) | File | Architecture | Quality (card) |
| --- | --- | --- | --- |
| Bonsai 1.7B / 4B / 8B, Q1_0 | 0.25 / 0.57 / 1.16 GB | `qwen3` | 8B: 70.5 avg vs Qwen3 8B's 79.3 |
| Ternary Bonsai 1.7B / 4B, Q2_0 (g64) | 0.49 / 1.14 GB | `qwen3` (unverified) | — |
| Bonsai 27B Q1_0, Ternary 27B Q2_0 | 3.9 / 7.2 GB | Qwen3.6 (hybrid attention) | 89.5 % / 94.6 % of FP16 |

The only phone number published is llama.cpp's OpenCL build on an S25
Ultra: 8B decode 19.6 tok/s, prompt pp512 30.4 tok/s. That prompt speed
is the gap Aether's int8 GPU prompt path closes for Gemma.

## Format

- **Q1_0** (ggml type 41): 128 weights a block, 18 bytes: f16 `d`, then 16
  bytes of bits. Bit `j % 8` of byte `j / 8` set: `+d`, clear: `−d`.
  llama.cpp pairs it with Q8_0 activations. A 32-value activation block
  `k` of the 128 gives `Σ sign·q = 2·Σ_set q − Σ q`.
- **Q2_0** (type 42, the ternary files): 64 weights a block, 18 bytes: f16
  `d`, then 2-bit codes, value `(code − 1)·d`, four codes per byte from the
  low bits. The PrismML fork's `PQ2_0` is a 128-group variant. Upstream
  runs the `Q2_0_g64` file.

## Steps

| # | Step | Where | State |
| --- | --- | --- | --- |
| B1 | Q1_0 load + scalar kernel, YaRN RoPE; Bonsai 1.7B runs on the CPU, checked against llama.cpp | PC | done |
| B2 | NEON `sdot` Q1_0 × Q8_0 GEMV (sign bytes from a table or `vtst`) and a 4-row variant; then `smmla` for the prompt | PC, phone | done: pp128 210.05, tg64 53.15 vs llama 235.18 / 55.42 |
| B3 | Phone measurements, 4B then 8B (1.7B in B2): decode/prompt tok/s against Gemma 4 E2B Q4_0 and llama.cpp's CPU build; PPL/KL against llama.cpp | PC, phone | done: 4B 77.13/21.44, 8B 41.08/11.63 vs llama 82.58/23.92, 46.75/13.13; phone KLD 0.000169 / 0.000186 |
| B4 | Q1_0 on the GPU (decode GEMV and the int8 prompt GEMM, the formats of `qx_gemm_q8`) | phone | |
| B5 | Q2_0 (ternary) on CPU and GPU, Ternary Bonsai 1.7B → 4B | PC, phone | |
| B6 | The 27B models (Qwen3.6 architecture: check against the Qwen3.5 support first) | PC, phone | |

## B1 results (2026-11-22, PC: i7-13620H, CPU)

On `hostdata/bonsai/Bonsai-1.7B-Q1_0.gguf` (231 MiB, every matrix Q1_0
including the tied embedding/classifier; `qwen3` with YaRN factor 4 over
8192):

- Greedy "The capital of France is" gives the same first 26 tokens as
  `llama-completion`. After that the outputs differ at a near-tie.
- wikitext-2 test, 16 chunks of 512: Aether PPL 27.175 against llama.cpp's
  logits on the same file (base PPL 27.090). **KLD 0.000291**, same top
  token 98.95 %. (Qwen3 1.7B Q8_0 measured 0.0020 against llama.cpp
  before, `phase-qwen3-gemma3-phone.md`.)
- Quality on the same chunks (llama-perplexity): Bonsai 1.7B Q1_0 27.20,
  Qwen3 0.6B Q8_0 (610 MB) 25.22, Qwen3 1.7B Q8_0 (1.8 GB) 19.21.
- PC speed: decode ~10 tok/s (portable scalar kernel) against llama.cpp's
  53 tok/s. The NEON kernel is B2.

Tests: `kernels::tests::q1_0_matches_gguf_py` (`tools/gen_q1_0.py`:
dequantization exact, products against float64) and
`model::gguf::tests::yarn_matches_transformers` (`tools/gen_yarn.py`).

Noted, not part of B1: peak RSS is 1.2 GB at the default 4096-token
context and 412 MB at `-c 512`. The difference is the f32 KV cache (28
layers · K and V · 1024 · 4 bytes · 4096 ≈ 940 MB). The f16 cache (T3, PR
#9) would halve it, which matters more for a 240 MB model than for a
2.7 GB one.

## B2 results (2026-11-22, PC and phone; aarch64 under qemu too)

Raw notes: `../Aether/results/one-bit/b2-pc-2026-11-22.md`.

- `neon_quant`: `dot_q1_0_q8_0` (`sdot`), `dot4_q1_0_q8_0` (four rows,
  `fold4`) and `mmla4_q1_0<P>`; wired into `dot1`/`dot4`/`mmla4`, and
  Q1_0 left `has_mmla_for`. No `Q1_0x4` repack (an expanded copy would be
  8× the file; the expansion is not a load-layout problem).
- Sign expansion in registers: `tbl` to replicate each sign byte to its
  eight lanes, `cmtst` against {1,2,4,…,128}, OR 1 for −1/+1. Rust's
  `vtstq_u8` becomes three instructions (and/cmeq/orn), so `cmtst` is
  written with `asm!` (one instruction after `tbl`). The `SIGNS`-table
  alternative is kept behind `internals` and tested bit-identical; on the
  phone it is slower (below). At
  llama.cpp's 50 tok/s a 248 MB model reads 12.4 GB/s, well under the
  phone's LPDDR bandwidth, so decode is expected to be bound by this
  expansion and the `sdot`s, not by the weight stream; the table would
  add 16 L1 loads per 128-weight block (four rows) on top.
- Correctness: `q1_0_matches_gguf_py` and the A/B test pass on
  aarch64-unknown-linux-musl under qemu 8.2.2 (dotprod + i8mm) and **on
  the phone** (the real `dot4`/`dot1`/`mmla4` dispatch). The goldens
  gained a t=9 case so the NP=4 `smmla` tile runs; rows 5 and 17 cover
  the `dot1` tail.
- Phone KL: wikitext-2, 2 chunks of 512, against llama.cpp's logits —
  PPL(Q) 20.2117 (base 19.8878), **KLD 0.000264, same top 99.608 %**
  (B1 scalar: 0.000271 / 99.608 %). 510 tokens in 7.0 s (B1: 222.8 s),
  an uncooled correctness run, not a benchmark. Notes:
  `../Aether/results/one-bit/b2-phone-2026-11-22.md`.
- Speed (phone, `phone_ab.py`, 3 alternated cooled rounds, 6 threads,
  cores 2–7, caps 2.75/2.65 GHz throughout, battery): Aether pp128
  **210.05** (210.05/210.42/203.32) and tg64 **53.15**
  (52.95/53.15/53.93) against llama.cpp's **235.18**
  (238.46/235.18/233.77) and **55.42** (55.42/56.55/55.00) — 89.3 % and
  95.9 % of llama.cpp, and ~40× / ~13× B1's scalar kernel. The expansion
  A/B on `ffn_gate` chose registers: 3.89 vs 3.42 GB/s at t=1 (+13.7 %)
  and 13.74 vs 12.54 GB/s at t=8 (+9.6 %). Notes:
  `../Aether/results/one-bit/b2-phone-speed-2026-11-22.md`.
  `kquant_bench` keeps `--q1_0`, `--tokens` and `--ab` for later.
- For later phone runs, `phone_bench.py` / `phone_ab.py` from
  `prompt-speed-2` wake the screen, cool on zone0 + `quiet_therm` and
  restore the settings; a hand-run command needs
  `adb shell svc power stayon true` (a locked screen drops adb and the
  vendor's clock caps).
- `scripts/ci-local.sh --changed` passes (full scope: the CPU kernels are
  shared code): 243 CPU tests (1 ignored), 23 Vulkan tests, fmt and clippy
  on host and `aarch64-linux-android`. The aarch64 kernels themselves were
  tested under qemu (above).

## B3 results, PC part (2026-11-22)

Raw notes: `../Aether/results/one-bit/b3-pc-2026-11-22.md`.

- **4B** (`Bonsai-4B-Q1_0.gguf`, 572,270,624 B): `qwen3`, hidden 2560,
  FFN 9728, 36 layers, 32/8 heads, YaRN factor 4 over 8192, theta 5e6,
  classifier tied (398 tensors: 253 Q1_0, 145 F32).
- **8B** (`Bonsai-8B-Q1_0.gguf`, 1,158,654,496 B): hidden 4096, FFN
  12288, 36 layers, 32/8 heads, YaRN factor 4 over 16384, theta 1e6, and
  **`output.weight` is a separate Q1_0 tensor** (399 tensors: 254 Q1_0).
  No engine change was needed: `Weights.classifier` already exists and the
  logit path uses it; the 8B greedy run confirms it.
- Accuracy, wikitext-2, 2 chunks of 512, against llama.cpp's
  `--kl-divergence-base`: 4B PPL(Q) 14.5282 (base 14.3550),
  **KLD 0.000188**, same top 99.020 %; 8B PPL(Q) 13.1726 (base 13.0465),
  **KLD 0.000192**, same top 98.824 %. llama-perplexity's final estimates
  are 14.5341 and 13.1558. Both match B2's 1.7B level (0.000264).
- Greedy "The capital of France is" agrees with
  `llama-completion --no-conversation` on both files (same repeated
  completion).
- Host speed only, not the target: with the portable scalar kernel (the
  NEON paths are aarch64-only) Aether is pp128/tg64 4.97/4.33 (4B) and
  2.41/2.44 (8B) against llama.cpp's AVX2 50.59/28.01 and 27.20/17.53.
- Peak RSS at `-c 512`: 1.30 GB (4B) and 1.83 GB (8B).
- The phone runs followed once the phone was reachable; see the next
  section.

## B3 results, phone (2026-11-22)

Raw notes: `../Aether/results/one-bit/b3-phone-2026-11-22.md` and
`b3-phone-speed-2026-11-22.md`.

- Both models load and run on the phone: `kernels` are B2's NEON paths, no
  new code. The 8B's separate Q1_0 `output.weight` is used (greedy output
  is byte-identical to `llama-completion --no-conversation` on the host).
- KL on the phone, wikitext-2, 2 chunks of 512, against llama.cpp's base
  files: 4B PPL(Q) 14.5369 (base 14.3550), **KLD 0.000169**, same top
  99.216 %; 8B PPL(Q) 13.1675 (base 13.0465), **KLD 0.000186**, same top
  98.824 %. The PC scalar path gave 0.000188 / 0.000192. Peak RSS at
  `-c 512`: 757 MB (4B) and 1.25 GB (8B).
- Speed, 3 alternated cooled rounds, 24 jobs all exit 0, 6 threads, cores
  2–7, on battery, pp128/tg64 medians:

  | model | Aether | llama.cpp | Aether / llama |
  | --- | --- | --- | --- |
  | 4B | 77.13 / 21.44 | 82.58 / 23.92 | 93.4 % / 89.6 % |
  | 8B | 41.08 / 11.63 | 46.75 / 13.13 | 87.9 % / 88.6 % |

- **Caps caveat.** Every job started and ended at the vendor's second step
  (2.40/2.44 GHz), not B2's top step (2.75/2.65 GHz): the board stayed at
  36.8–37.0 °C in this session. After the session, idle, the board fell to
  35.8 °C and the caps returned to 2.7456/2.6496 GHz. The absolute numbers
  are therefore ~10–14 % under a top-cap run; the engine ratios are at the
  same caps. B2's 1.7B, at the top step, was 89.3 % / 95.9 % of llama.
- Absolute speed scales with parameters, not with Q1_0's byte count: 4B
  tg64 21.44 and 8B 11.63 (1.84× for 2.03× the bytes). As in B2, the
  stream is not the limit at these speeds; the sign expansion and `sdot`
  are. Gemma 4 E2B Q4_0 on the same phone (2026-11-14, top caps) was
  Aether 156 / 34.5 against llama 91 / 23.9 tok/s (171 % / 144 %), so
  Bonsai Q1_0 is slower on the CPU than that Q4_0 model even though it
  reads fewer bytes. The 1-bit win so far is memory size, not CPU speed.
- 8B Aether pp128's first round (35.98) is 15 % below its next two (41.33,
  41.08); llama.cpp stayed at 46.69–46.77 and the caps did not change, so
  the median is used.
