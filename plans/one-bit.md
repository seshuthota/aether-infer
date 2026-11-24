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
| B2b | Q1_0 decode: load-time bit transpose (H1), activation sums shared across rows (H2), dynamic/static split check (H3) | phone | done: 1.7B 227.49/68.33, 8B 43.67/16.53 at 2.75/2.65 vs llama 235.58/56.09, 45.29/12.84 |
| B4 | Q1_0 on the GPU: decode GEMV first (the gate), then a Qwen3 path | phone | done: gate 23.75–24.42 tok/s / 25.3–26.0 GB/s (cold), 1.62–1.67× the CPU at 2.40; below the 25 tok/s gate, no model path built |
| B5 | Q2_0 (ternary) on the CPU, Ternary Bonsai 1.7B; GPU not built | PC, phone | done: load, NEON/i8mm, KLD 0.000227 (PC) / 0.000240 (phone), second-step 138.24/43.27 vs llama 47.96/37.90 |
| B5b | Ternary-Bonsai-2 2B/4B/9B (`qwen35`, folded Hadamard + Q2_0) | PC, phone | done: PC KLD 0.000187/0.000191/0.000222, phone KLD 0.000200/0.000186/0.000214; second-step phone 104.62/43.10/24.97 pp128 |
| B6 | The 27B models (Qwen3.6 architecture: check against the Qwen3.5 support first) | PC, phone | |
| B7 | Inkling 2 Mini (AtomicChat AD-IQ1_S, `inkling2_loop`): go/no-go, and the IQ1_S format | PC, phone | done: **no-go** for this phone (6.87 GB of weights against 6.1 GB free, and no MoE or looped layers in the engine); IQ1_S load, dequant and scalar dot with gguf-py goldens, host and phone |
| B8 | Decode overhead: untie `cmtst`'s output (fix 1), Q8_K activations for Q1_0/Q2_0 decode (fix 2) | PC, phone | done: fix 1 no change; fix 2 decode 1.7B +38/+44 %, 8B +46/+51 %, ternary-2 4B +4 %; PC KLD 1.7B 0.000954 (was 0.000269), all under 0.001 |
| B9 | Q2_0 regrouped at load (`BlockQ2_0t`: and/ushr unpack instead of tbl/ushl/and) | phone | done: ternary decode 4B 16.53 → 19.70, 1.7B 46.28 → 57.27 tok/s (+19/+24 %); phone KLD unchanged (0.000186 / 0.000240) |
| B10 | Why 1-bit decode is still slow: profile the 8B, measure the cores' vector pipes | phone | done (measurement): kernel at the performance cores' 2 vector ops/cycle; cores 0–7 vs 2–7 inconclusive (throttled) |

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

## B2b results (2026-11-22)

Raw notes: `../Aether/results/one-bit/b2b-micro-2026-11-22.md`,
`b2b-phone-speed-2026-11-22.md`, `b2b-phone-2026-11-22.md`.

- **H1, kept.** `BlockQ1_0t` / `Weight::Q1_0t`: at load, each block's 8×16
  bit matrix is transposed (two 8×8 `transpose8x8`, 3 steps each); byte
  `i` bit `k` is weight `16·k + i`. One 16-byte load and eight `cmtst`
  against `1 << k` replace the `tbl` + `cmtst` + `orr 1` expansion, and
  `sum(sign·q) = −2·sdot(mask, q) − sum(q)`. `dot4_q1_0t_q8_0` and
  `mmla4_q1_0t` are wired into `dot4`/`mmla1`/`mmla4`; `dot1` uses the
  scalar transposed kernel for the ≤3 tail rows. On 8B `attn_q`
  4096×4096 at 2.40/2.44 GHz: dot4 t=1 603.8 → 527.8 µs (+14.4 %),
  full `linear` 616.2 → 543.1 µs single (+13.5 %) and 176.9 → 153.4 µs on
  6 threads (+13.3 %); `mmla4` t=8 1346.6 → 1277.3 µs (+5.4 %). The
  gate was +10 % on the 4096×4096 GEMV; it passed.
- **H2, kept in the activation-sum form.** `q8_0_sums` computes `Σq` once
  per matvec and `dot4_q1_0t_q8_0_sums` reuses it for every group of four
  rows, removing two `vaddlvq_s8` per quarter per group. Paired at
  2.40/2.44 GHz, H1 591.7/590.6 → H1+H2 515.6/500.3 µs single (+16.4 %)
  and 172.8/173.6 → 146.2/146.8 µs on 6 threads (+18.2 %) on the same
  4096×4096 GEMV. At the top step the full `linear` is 616.2 → 460.5 µs
  single (+25.3 %) and 176.9 → 133.4 µs on 6 threads (+24.6 %) from the
  original. `mmla4` is unchanged (the sums are not computed on that path).
  8-row tiles were tried and dropped: after H2 only one scale multiply and
  one FMA per quarter are shared, ~2 of ~28 instructions per block per row
  (~7 %), against 8 accumulators + 8 weight-vector registers.
- **H3, already done.** Every kernel already uses `ThreadPool::for_blocks`
  (atomic dynamic row blocks); a temporary static `for_ranges` build was
  3 alternated cooled rounds at 2.40/2.44: Bonsai 1.7B tg64 **53.88
  dynamic vs 44.07 static (+22.3 %)**, Gemma 4 E2B Q4_0 34.95 vs 34.49
  (+1.3 %). The static build was reverted.
- **H4, not tried.** Popcount only computes `sign(w)·sign(x)` with 1-bit
  activations, which changes the model; keeping Q8 activations and
  popcounting bit planes costs more than `sdot`'s 16 MACs per
  instruction.
- **Speed, top step 2.75/2.65 (H1+H2), 6 threads, cores 2–7** (1.7B n=2,
  8B pp n=3, 8B tg Aether n=3 / llama n=2; every job started and ended at
  the top step, board 35.4–37.0 °C):

  | model | Aether pp128 / tg64 | llama.cpp | ratio |
  | --- | --- | --- | --- |
  | 1.7B | 227.49 / **68.33** | 235.58 / 56.09 | 96.6 % / **121.8 %** |
  | 8B | 43.67 / **16.53** | 45.29 / 12.84 | 96.4 % / **128.8 %** |

  The top-step table is H1+H2; the second-step numbers below are **H1
  only**, so their ratio mixes H2's gain with the clock step and says
  nothing on its own about clock sensitivity. The controlled H2 A/B is the
  paired 4096×4096 kernel measurement above.
- **Second step 2.40/2.44, H1 only, 3 full rounds** (the like-for-like
  comparison with B3, but on hot starts): 1.7B pp128/tg64 189.32/53.88
  against llama 205.35/51.53; 8B 43.27/12.98 against 46.75/13.19.
- **Second step, H1+H2, cooled starts (B4's baseline)** — the model-level
  gains to quote, not the hot-start pair above: 1.7B 186.16/61.63,
  8B 41.59/14.64 at 2.40/2.44 against llama's 206.76/51.01 and
  45.03/13.03. Against B3 at the same step (8B 41.08/11.63) that is
  +1.2 % prompt and +25.9 % decode, but the decode gain mixes H2 with
  cooling the SoC before each job (B4: +13–14 % at the same cap); only the
  paired kernel measurement isolates H2.
- **Correctness.** KLD unchanged to every printed digit (1.7B 0.000264,
  4B 0.000169, 8B 0.000186, same top 99.608/99.216/98.824 %); greedy
  output byte-identical to the pre-repack binary and llama-completion.
  Integer sums are exact; the float order differs by at most 1.05e-6
  relative on the goldens (test bound 1e-5). Tests: `q1_0_matches_gguf_py`
  now runs both layouts on the host and phone, plus
  `q1_0_transposed_matches_row_major` for `dot4`/`mmla4`.
- **Load/repartition.** Repacking costs +0.16 s (1.7B), +0.33 s (4B) and
  +0.99 s (8B), in 1.18 MB chunks with each source chunk `madvise`d
  behind it. Peak RSS after a run: 1.7B 410 → 405 MB, 4B 759 → 754 MB,
  8B 1,247 → 1,252 MB (+4.4 MB). The 8B's untied token embedding stays
  mapped (it is only row-looked-up, never multiplied).
- **Next.** The remaining cost is the eight `cmtst` and eight `sdot` per
  block per row plus the fold. An 8-row tile was tried and dropped (see
  H2 above); the remaining candidate is a different sign-mask
  representation that lets `sdot` do the identity without the
  activation-sum FMA.
- **Checks.** `cargo fmt --all --check` and clippy (host and
  `aarch64-linux-android`, workspace/all targets) clean; the Q1_0 goldens
  pass for both layouts on the host and on the phone, and
  `q1_0_transposed_matches_row_major` passes on the phone. The full model
  suite (`ci-local --changed`, which escalates to `--full` because the CPU
  kernels are shared) was stopped at the user's request; it had passed fmt
  and every clippy step and was in the C-ABI tests.

## B4: Q1_0 on the GPU (2026-11-22)

### Phase 0: what the GPU path has, and what Qwen3 needs

The engine has two whole-model Vulkan paths: `GpuModel` (`model/gpu.rs`,
the uniform path: Llama, Qwen2.5, LFM3 dense) and `GemmaGpu`
(`model/gpu/gemma.rs`, Gemma 4's per-layer shapes). `GpuNet::with` sends a
model to the first only when `Config::uniform()` holds, and that predicate
excludes `qk_norm`, so **Qwen3 (Bonsai) has no GPU path today**: it falls
to `GemmaGpu`, which refuses it (Gemma's sandwich norms, PLE, soft-cap).

Shared with the uniform path and working for Qwen3 unchanged:

- RMSNorm (`rmsnorm.comp`), SwiGLU (`swiglu.comp`) and the residual adds.
- GQA: q/k/v stacked into one dispatch, K/V heads shared by n_heads/n_kv
  query heads, the CPU's grouping.
- RoPE: the rotation table is built on the CPU by `Config::rope` into the
  `params` buffer, so YaRN's baked per-pair frequencies (Bonsai's factor 4)
  need no shader change.
- The f32 KV cache, and its copy from a CPU prefill (`GpuModel::load_kv`).
- The Q1_0 matrices: `MatQ` uploads `Weight::Q1_0` as its file bytes (a
  32-value piece is the block's four-byte bit word) and `qx_gemv_q8.comp`
  decodes it (Phase 1). A separate Q1_0 `output.weight` (the 8B) is the
  classifier matrix like any other.

**Repack trap for a future GPU path.** On the phone `repack_weights()` is
true (i8mm and dotprod, `kernels/mod.rs` ~491), so a loaded model's
matrices are `Q1_0t`, and `MatQ::new` accepts only `Q1_0` and the
K-quants (`kernels/vulkan.rs` ~815): a GPU model built from the CPU's
`Weights` refuses every Bonsai matrix. Any Qwen3 GPU path must either skip
the CPU repack when it will upload to the GPU or un-transpose the bits
before upload; B4's GEMV bench uploaded the file's `Q1_0` by hand and did
not go through `Weights`.

Missing for a Qwen3 decode path:

1. **Per-head QK RMSNorm.** `qkv_post.comp` adds the biases, rotates and
   stores K/V but has no norm between the projection and RoPE; Qwen3 needs
   one over each 128-value q and k head, with q_norm / k_norm per layer
   (the CPU's `rmsnorm_heads`).
2. **Head size 128.** Decode (`attention.comp`) already sums a head in
   64-value rounds, up to 512, so decode is covered. The prompt shaders
   (`attention_flash.comp`, `attention_tile.comp`) are 64-wide and
   `GpuModel::with` refuses hs > 64; the hybrid path (CPU prefill, GPU
   decode) leaves the prompt on the CPU.
3. **Q1_0 in the f32 and prompt shaders.** `qx_gemv_q8` (decode, int8) is
   done; `qx_gemv`, `qx_gemv_n`, `qx_gemm`, `qx_gemm_q8` and `qx_gemm_h`
   still take only the five K-quant ids, and `GpuModel::with` builds some
   of them eagerly.

The three Bonsai files are all `qwen3` with 128-value heads (16/8 heads on
the 1.7B, 32/8 on the 4B and 8B), YaRN factor 4, and Q1_0 everywhere; the
8B's classifier is a separate tensor, the other two tie it.

The device answers the shader's needs: Adreno 830 at Vulkan 1.3.284
(driver `0x80320050`), subgroups of **64** lanes with BASIC, VOTE,
ARITHMETIC, BALLOT, SHUFFLE, SHUFFLE_RELATIVE, QUAD and ROTATE,
`VK_EXT_subgroup_size_control`, `VK_KHR_shader_integer_dot_product`
(`OpSDot`), and `VK_KHR_8bit_storage` / `VK_KHR_16bit_storage` /
`VK_KHR_shader_float16_int8`. `qx_gemv_q8` asks for 32-lane groups inside
the 64-lane subgroup, which the existing shaders already do.

### B4 Phase A: the CPU baseline (2026-11-22)

The top clock step was not reachable this session (the phone idled at
37.9–38.5 °C board with the screen off; the room was warmer than during
B2b). Every job below started and ended at **2.40/2.44 GHz**, n=3:
1.7B 186.16/61.63, 4B 82.30/27.82, 8B 41.59/14.64 against llama.cpp's
206.76/51.01, 85.33/23.71, 45.03/13.03 (pp128/tg64). Aether is 90.0 /
96.4 / 92.4 % of llama.cpp's prompt and 120.8 / 117.3 / 112.4 % of its
decode. Cooling the *SoC* (zone0 < 43 °C) before each job, not just the
board, is what the 13–14 % higher rates than B2b's second-step runs come
from. Details: `../Aether/results/one-bit/b4-cpu-baseline-2026-11-22.md`.

### B4 Phase 1: the Q1_0 GEMV on the Adreno (the gate)

- **Format.** `qx_gemv_q8.comp` gained FMT 41: Q1_0 keeps the file's bytes
  (`MatQ::new` copies each block's 16 sign bytes and two f16 scales a
  word), and a 32-value piece is the block's four-byte bit word, whose bit
  `p` is weight `32i + p`. One nibble becomes four `0x01`/`0xFF` (+1/−1)
  bytes with IMAD + AND + IMAD + IADD, then one `OpSDot` per group of four
  against `quant_x.comp`'s Q8_0 codes: eight sign expansions and eight
  sdots a piece. No activation sums are needed (the signs are already
  ±1, unlike the nibble formats' offset). MatQ's scale indexing is one f16
  per 128-value block.
- **Correctness.** `q1_0_gemv_q8_matches_gguf_py` (six cases from
  `tools/gen_q1_0.py`) passes on the PC's Intel GPU; on the phone the
  shader's output matches the CPU's `linear_on` on the same Q8_0 codes
  within 5.2e-7 relative on every shape (the integer sums are equal; only
  f32 accumulation order differs).
- **Speed** (Adreno 830, Vulkan 1.3.284, subgroup 64, int8 dot; 6-thread
  CPU arm cores 2–7; cold = median of 5 after 0.3 s; sustained = 30 s by
  wall clock):

  | shape | CPU GB/s | GPU cold | GPU sustained |
  | --- | ---: | ---: | ---: |
  | 1024×4096 (k+v) | 14.14 | 17.67 | 14.55 |
  | 4096×4096 (q+o) | 16.57 | 24.95 | 22.00 |
  | 4096×12288 (down) | 17.45 | 26.95 | 21.23 |
  | 12288×4096 (gate+up) | 15.10 | 26.56 | 22.03 |
  | 151669×4096 (output) | 15.30 | 28.20 | 22.75 |

  The device's plain read bandwidth is 66–68 GB/s (4–64 MB) and 57.3 GB/s
  at 256 MB, so 26.0 GB/s cold / 22 GB/s sustained is 39 / 33 % of the
  stream. That was read as ALU-bound (8 nibble expansions + 8 `OpSDot`s a
  piece) rather than memory-bound, but the kernel was **never profiled**:
  the inference is from the read ceiling alone. The model's 36 layers'
  matrices + classifier
  total 1.064 GB: **40.95 ms of cold GPU time per token, 24.42 tok/s at
  26.0 GB/s** (the CPU's
  per-shape sum is 67.3 ms, 14.86 tok/s; its measured whole decode is
  14.64). The GPU is 1.5–1.8× the CPU on every shape, 1.67× at the same
  clock step, but sustained it falls to 21–23 GB/s as the GPU zone goes
  44→65 °C and the board 38.9→43.4 °C (about 85 % of the cold rate).
- **Gate: not passed.** The gate (25 tok/s, 1.5× the CPU) was written
  **after** the measurement and compared 24.42 against the top-step CPU
  16.53 tok/s from another session; that is 1.48×, and 1.44–1.48× over
  two runs. Against the CPU measured in the same session at the same
  2.40/2.44 step (14.64 tok/s, `b4-cpu-baseline`), the GPU is
  1.62–1.67× (24.42 and 23.75) and passes a like-for-like 1.5×. The
  conclusion — do not build the path — still stands, because 24.42 tok/s
  is a matrix-only upper bound: a real decode also pays attention, norms
  and 36 layers of launches. Sustained, the margin is thinner still.
  **No Qwen3 GPU model path was built.** What it would need (per-head QK
  norm, 128-wide prompt attention, Q1_0 in the f32/prompt shaders) is
  listed under Phase 0 above.
- **What would change the answer**: a tiled 8-row GEMV (the current one
  reloads each piece's codes per 4 rows), f16 scales (one add), or the
  int8 prompt GEMM (`qx_gemm_q8`) where the GPU's advantage is larger at
  8+ tokens. The sustained ~22 GB/s is the stream the GPU can hold on
  this phone under load, ~14 % over the CPU's ~19 GB/s at the top step;
  the margin is too thin to pay for the missing model stages.

Raw: `../Aether/results/one-bit/b4-phone-gpu-2026-11-22.md`,
`b4-cpu-baseline-2026-11-22.md`, `b4-phone-gpu-2026-11-22.txt`.

## B5: Q2_0 (ternary) on the CPU (2026-11-22)

Raw numbers and conditions: `../Aether/results/one-bit/b5-pc-2026-11-22.md`,
`b5-micro-2026-11-22.txt`, `b5-phone-2026-11-22.txt`,
`b5-phone-speed-2026-11-22.txt`.

### The file

`hostdata/bonsai/Ternary-Bonsai-1.7B-Q2_0_g64.gguf`
(490,163,968 B): `qwen3`, file type 41 (mostly Q2_0), 28 layers, dim
2048, FFN 6144, 16/8 heads of 128, YaRN factor 4 over 8192, theta 1e6,
**tied** (there is no `output.weight`), 197 Q2_0 matrices + 113 F32, and
the token embedding itself is Q2_0. Every shape is the Q1_0 1.7B's.

The 4B and 8B ternary files are the same family: 4B `qwen3`, 36 layers,
dim 2560, theta 5e6, tied, 253 Q2_0; 8B `qwen3`, 36 layers, dim 4096,
theta 1e6, and a separate Q2_0 `output.weight`, 254 Q2_0. The
**Ternary-Bonsai-2** line (2B / 4B / 9B) is `qwen35` (the Qwen3.5 hybrid
attention, already supported by the engine): 2B 24 layers of dim 2048 tied,
4B 32 of 2560 tied, 9B 32 of 4096 with `output.weight`; no YaRN, theta
1e7. The 27B is derived from Qwen3.8-27B per its card and was not
inspected. None of these was run: 1.7B first, as planned.

**Legacy layout is refused.** PrismML's older group-128 `Q2_0` / `PQ2_0`
files store type 42 with one scale per 128 weights (34 bytes per 128), not
the upstream 18 bytes per 64. GGUF has no per-tensor size, so
`format::gguf` now checks each type-42 tensor's span to the next tensor (or
EOF) against the aligned 64-weight size and fails with a "legacy
group-128" message. `format::gguf::tests::legacy_q2_0_layout_is_refused`
builds such a file. The real 1.7B file passes the check.

### Format and kernels

- `BlockQ2_0` (18 B, 64 weights), `Weight::Q2_0`, GGML type 42, and the
  scalar `dot_q2_0_q8_0`. Value `(code − 1)·d`; code 3 (`+2d`) is decoded
  by every kernel and is in every golden case.
- **No load-time transpose.** The file layout is already the cheap one for
  `vqtbl1q_u8`: four index vectors replicate the four bytes of a 16-byte
  group four times, one per-lane `vshlq_u8` picks each 2-bit field, and a
  mask keeps it. That is 4 `tbl` + 4 shift + 4 and + 4 `sdot` per 64
  weights per row, against Q1_0t's 4 `cmtst` + 4 `sdot` per 64. There is no
  repacked `Q2_0t`: a transpose cannot reduce this expansion, and an
  expanded one-code-per-byte copy would be four times the file.
- Decode uses the H2 identity `Σ(c − 1)q = Σ c·q − Σ q`; `Σq` is the
  existing per-activation sum. `dot4_q2_0_q8_0` keeps one accumulator per
  row and one sum vector for the group of four.
- The i8mm prompt path is `mmla4_q2_0`: the two 16-byte code vectors of a
  32-value half, minus one (`vsubq_s8`), go through the existing
  `interleave4`/`smmla`; no activation sums.

### Microbenchmark, 4096×4096 dot4 (phone, second step 2.40/2.44)

`kquant_bench-b5 --shape 4096x4096 --tokens 1,8`, 3 cooled rounds,
median; the Q1_0 arm is repacked (`Q1_0t`) exactly as a model is on the
phone:

| threads | tokens | Q1_0 µs / GB/s | Q2_0 µs / GB/s | Q2 time / Q1 | Q2 GB/s / Q1 |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 518.6 / 4.55 | 731.5 / 6.45 | 1.41× | 1.42× |
| 1 | 8 | 1538.8 / 12.27 | 2285.6 / 16.52 | 1.49× | 1.35× |
| 6 | 1 | 147.8 / 15.96 | 205.6 / 22.95 | 1.39× | 1.44× |
| 6 | 8 | 461.1 / 40.93 | 609.4 / 61.94 | 1.32× | 1.51× |

So Q2_0 decode is slower per token but **faster in bytes per second** at
every arm (1.35–1.51×): the extra expansion buys enough throughput that
the 2× bytes are not paid 2× in time.

### Whole model, phone

Second step only: every job started and ended at 2.40/2.44 GHz (board
36.7–37.2 °C, zone0 37–42 °C, battery 90 % on battery). Cooling to board
36.9 °C did not restore the top step in this session, so these are
second-step numbers. 3 alternated rounds, 6 threads on cores 2–7,
pp128/tg64, medians (all values in the raw file). A later rerun with the
final binary reached the top step for round 0 and fell back for rounds
1–2; its mixed cells are recorded but not tabulated (its second-step
rounds agree within ~1 % prompt, ~1–4 % decode):

| model | engine | pp128 | tg64 |
| --- | --- | --- | --- |
| Q1_0 1.7B | Aether | 192.16 (193.44, 191.97, 192.16) | 61.71 (61.71, 61.74, 61.50) |
| Q1_0 1.7B | llama.cpp | 206.19 (206.19, 205.10, 215.82) | 50.81 (50.81, 50.42, 51.48) |
| Q2_0 1.7B | Aether | **138.24** (136.79, 139.35, 138.24) | **43.27** (43.27, 43.26, 43.38) |
| Q2_0 1.7B | llama.cpp | 47.96 (47.96, 48.27, 47.84) | 37.90 (38.04, 37.90, 37.68) |

Aether / llama: Q2_0 **288 % prompt and 114 % decode**. Q2_0 / Q1_0 in
Aether: 71.9 % / 70.1 % — the same ratio as the bytes (2.00×), and
Q2_0's effective decode stream is 20.9 GB/s against Q1_0's 15.0 GB/s.
llama.cpp's Q2_0 prompt path is far slower (48 against its own Q1_0's
206); Aether's prompt is the i8mm path.

### Correctness

- Greedy "The capital of France is", 16 tokens: identical to
  `llama-completion --no-conversation` at `d02b4c0d6` (16 after which that
  file's near-ties are not stable; the golden records 16), and the
  5 prompt ids match `llama-tokenize`.
- KL, wikitext-2, two chunks of 512, against `llama-perplexity
  --kl-divergence-base` (the base has 4 chunks): **PC KLD 0.000227**,
  same top 99.020 %, PPL 15.7179 against the base 15.6167; **phone KLD
  0.000240**, same top 99.216 %, PPL 15.69588. Both are inside the
  0.00017–0.00029 band of the 1-bit models and far under the 0.001 flag.
- Tests: `kernels::tests::q2_0_matches_gguf_py` (`tools/gen_q2_0.py`;
  dequantization exact, float64 products, one and batched, 1/3 threads,
  code 3 in every case) passes on the host and on the phone (dot1, dot4
  and mmla), `format::gguf::tests::legacy_q2_0_layout_is_refused`,
  `model::gguf::tests::bonsai_q2_0_greedy_matches_llama` and
  `bonsai_q2_0_kl_matches_llama`.

### Memory

| | Q1_0 1.7B | Q2_0 1.7B |
| --- | ---: | ---: |
| file | 248,302,272 B | 490,163,968 B |
| weights read per token | 242.4 MB | 484.2 MB |
| peak RSS, phone `-c 512` | 407,380 kB | 648,964 kB |
| decode, second step | 61.71 tok/s | 43.27 tok/s |
| effective weight stream | 15.0 GB/s | 20.9 GB/s |

The Q1_0 peak RSS is after its load-time repack; Q2_0 stays in the mapped
file (no repack), so the extra 242 MB is the file itself.

### Checks

`cargo fmt --all --check` and clippy (workspace/all targets, host and
`aarch64-linux-android`) clean. `scripts/ci-local.sh --full` on the final
tree: **250 CPU tests passed, 1 ignored, 24 Vulkan tests passed, 3
doc-tests**, in 6369 s + 200 s, `all checks passed`
(`../Aether/results/one-bit/b5-full-2026-11-23.txt`). The first `--full`
on the Part 1 commits passed the CPU suite (246 tests, 1 ignored) but its
GPU stage recompiled the then-unfinished Q2_0 edits and failed to build;
that log is kept as `b5-full-first-run-2026-11-22.txt`. The final run
above is the clean one that includes both Parts.

### Not done / open

- **GPU:** B5's plan row said CPU and GPU; the task's steps stop at the
  CPU. `MatQ` does not accept `Q2_0`, and no Qwen3 GPU model path exists
  (B4). A GPU Q2_0 would need the same `MatQ`/shader work plus the repack
  trap noted under B4.
- **4B / 8B ternary and Ternary-Bonsai-2** were not run (1.7B first).
  Their headers are above; the 2-line is `qwen35`, whose engine path
  already exists.
- **Ticket:** no Q4_0 or Q8_0 GGUF on this machine has a separate
  `output.weight`, so the untied-classifier branch is covered only by
  Bonsai 8B Q1_0 (`model::gguf::tests::untied_embedding_stays_mapped`).
  Fetch or convert a small untied Q4_0/Q8_0 model when one is wanted.

## B5b: Ternary-Bonsai-2 (qwen35, folded Hadamard basis)

Files: `prism-ml/Ternary-Bonsai-2-{2B,4B,9B}-gguf`, Q2_0 (type 42):
546,689,504 / 1,212,103,520 / 2,556,640,128 B. No Q1_0 pack; the repos
also ship `PTQ1_0` (dense trits, ~1.83 bits/weight) and `PQ2_0`, neither
tested. All three are `qwen35`, no YaRN (theta 1e7, 64 rotated dims, M-RoPE
sections [11,11,10]), with `full_attention_interval=4` and Gated DeltaNet
layers: 2B 24 layers / dim 2048 / 16 v heads; 4B 32 / 2560 / 32 v heads;
9B 32 / 4096 / 32 v heads. 2B and 4B tie the classifier, 9B has an
`output.weight`. The 2B is 18 DeltaNet + 6 full layers, ~18.9 MB of
recurrent state; 4B/9B are 24 + 8, ~50.3 MB, plus the conv rows.

**The blocker was not Q2_0.** The files fold `W_f = W·D·H` into every
Q2_0 linear matrix (150 in the 2B) and store `token_embd` latent
(`prism.hadamard`: block 512, explicit signs, 150 names, inverse
`token_embd`, version 2 tied output; 9B block 4096 and version 1). The
runtime must apply `H(D x)` at every folded matmul, inverse (`H` then
`D`) after the embedding lookup, and the classifier input gets the
forward transform even when the classifier is the tied table. The 4B/9B
also need the 32 v heads over 16 q/k heads (repeat `h % 16`) and
`gdn_v_grouped`, which permutes the mixer's v heads from tiled to grouped
before the folded `ssm_out`.

Engine changes: `Config.hadamard`, `Hadamard` (Sylvester WHT + signs),
`full_attention_interval` as an alternative to `attention.recurrent_layers`,
`DeltaShape.v_heads`, the q/k repeat, the grouped permutation, and the
activation transforms on both the one-token and batched paths.
`format::gguf` validates the `prism.hadamard` metadata.

### Results, PC

Greedy "The capital of France is", against llama.cpp `d02b4c0d6` (the
same build; it supports the Hadamard runtime): **2B 16/16, 4B 15/15, 9B
16/16 tokens**, byte-identical to `llama-completion --no-conversation`.

KL, wikitext-2, 2 chunks of 512 against `llama-perplexity
--kl-divergence-base` (4-chunk base):

| model | PPL(Q) | PPL(base) | KLD | same top |
| --- | ---: | ---: | ---: | ---: |
| 2B | 23.9408 | 23.8700 | **0.000187** | 99.608 % |
| 2B, 4 chunks | 24.8773 | 24.7436 | **0.000211** | 99.412 % |
| 4B | 16.6816 | 16.6754 | **0.000191** | 99.216 % |
| 4B, 4 chunks | 16.1245 | 16.0902 | **0.000204** | 99.118 % |
| 9B, 2 chunks | 15.6819 | 15.6717 | **0.000222** | 99.608 % |

Memory at `-c 512` on the PC: peak RSS 644,900 / 1,358,392 / 2,392,580 kB
for 2B/4B/9B; weights read per token 535.7 / 1201.0 / 2545.6 MB.

Tests: `model::gguf::tests::bonsai_2b_q2_0_{greedy,kl}_matches_llama`,
`bonsai_2b_q2_0_4b_{greedy,kl}_matches_llama`,
`bonsai_2b_q2_0_9b_greedy_matches_llama`, and the Hadamard unit test in
`model::config::tests::hadamard_matches_sylvester_and_inverts`. Goldens:
`testdata/bonsai/q2_0_t2_{2b,4b,9b}_greedy.txt`, bases
`hostdata/bonsai/kl-base-llama-q2_0-t2-{2b,4b}-wiki2.bin`.

### Checks

`cargo fmt --all --check` and clippy (workspace/all targets, host and
`aarch64-linux-android`) clean. `scripts/ci-local.sh --full` on the final
tree: **256 CPU tests passed, 1 ignored, 24 Vulkan tests, 3 doc-tests**,
in 9808 s + 196 s, `all checks passed`
(`../Aether/results/one-bit/b5b-full-2026-11-23.txt`).

### Phone results (2026-11-23)

iQOO 13, 6 threads on cores 2–7, screen kept on, settings restored.
Greedy is byte-identical to llama.cpp for 2B, 4B and 9B.

KLD, 2 chunks of 512 (phone): 2B **0.000200** (99.608 %), 4B
**0.000186** (99.216 %), 9B **0.000214** (99.804 %); 510 tokens in
13.1 / 28.6 / 57.9 s.

Peak RSS at `-c 512`: 652,168 / 1,354,044 / 2,395,672 kB; MemAvailable
stayed above 6.7 GB. Recurrent state and KV: 18.9 MB + 24 KiB/token
(2B); 50.3 MB + 64 KiB/token (4B/9B).

Speed, 3 alternated cooled rounds, all 48 jobs at the second step
2.40/2.44 GHz (board 36.7–39.4 °C start, 36.8–37.5 °C end), pp128/tg64:

| model | Aether | llama.cpp | ratio |
| --- | --- | --- | --- |
| 2B | 104.62 / 35.65 | 47.88 / 30.45 | 218.5 % / 117.1 % |
| 4B | 43.10 / 15.89 | 18.59 / 14.18 | 231.8 % / 112.1 % |
| 9B | 24.97 / 7.98 | 10.05 / 7.99 | 248.5 % / 99.9 % |
| 1.7B Q2_0 ref | 137.16 / 43.27 | 48.07 / 37.75 | 285.3 % / 114.6 % |

Effective decode GB/s: Aether 19.10 / 19.08 / 20.31 / 20.95; llama
16.31 / 17.03 / 20.34 / 18.28. The hybrid stack does not lose the Q2_0
picture. Raw: `../Aether/results/one-bit/b5b-phone-{kl,speed}-2026-11-23.txt`
and the two `.md` records.

## B7: Inkling 2 Mini (go/no-go) and IQ1_S (2026-11-23)

The model is `hostdata/inkling/Inkling-2-Mini-AD-IQ1_S.gguf`
(AtomicChat's "Atomic Dynamic" build of `thinkingmachines/Inkling-2-Mini`,
26.4B total / 3.4B active MoE with a looped core). The question was
whether to build it, and the answer is **no-go for this phone**: it does
not fit, and the engine work is a project of its own. IQ1_S, the one
format the engine could not read, was implemented anyway, because it is
small, isolated, and needed by any later attempt. That does not change
the "Why" above: IQ1_S is *read*, never produced — the file ships in it
(as do Unsloth's UD-IQ1_S builds).

### The file

6,881,463,904 bytes: 6,869.5 MB of tensor data behind a 12.0 MB header,
704 tensors and 62 metadata entries, architecture `inkling2_loop` (the
`inkling2` architecture plus the loop; the local oracle build
`d02b4c0d6` has neither — upstream master has `inkling2`, and PR #32695
at `6196d98` adds the loop. That build would be the correctness oracle).

| fact | value |
| --- | --- |
| layers | 24 physical, the middle 12 (6..<18) run 3 times: **48 applications a token** |
| width / experts | 2304; 128 experts of 1152, 8 routed a token |
| attention | 24 q / 8 kv heads × 128; sliding window 1024 on 5 of every 6 layers, one full layer; **no RoPE** |
| positions | learned relative logits (16 × 1024 bias table), a learned sink per head, log-scaled positions (`alpha` 0.1, floor 8192) on full layers |
| clips and norms | q/k L2 clip 22.627, relative clip 8, V RMS norm, output gate, separate q/k/v input norms on full layers |
| short convolutions | `l_cache` 4 on K, V, attention output and FFN output; input-dependent taps on full layers |
| MoE | sigmoid router, 8 of 128, weights normalized and × 8, SiTU β 4 / linear β 25, fused gate+up |
| residuals | a new residual stream every 6 layers; every layer and the output mix the streams with learned queries |
| loop messages | rank-64 down/gain/forget controllers for q, k, v and MLP, gated on the previous pass |
| vocab | 201024 padded / 200058 real, final logit soft cap 30 |
| quant types | IQ1_S gate+up (3185.0 MB), Q2_0 down (2293.2 MB), Q8_0 attention and controllers (716.5 MB), Q4_K embedding (260.5 MB), Q6_K output (379.9 MB), F32 norms/clips/convs (34.3 MB) |

Every expert down matrix is the supported 64-weight Q2_0 layout (its
128 × 746,496 bytes land exactly on the next tensor), so after B7 the
file needs **no new format**: all six types are readable.

### Memory: the gate

- weights 6869 MB;
- KV is separate per pass: 40 sliding-window caches (× 1024) and 8 full
  ones, 8 KiB a token a layer → **201 MB at 512**, 604 MB at 4096;
- convolution state 3.8 MB; scratch ~100–300 MB;
- RSS at `-c 512` ≈ **7.1 GB**.

The phone has `MemTotal` 15,473,892 kB but **`MemAvailable` 6,128,200 kB**
(`MemFree` 256,892, `Cached` 4,906,864) with the usual apps; the 28 GB
swap is not a plan for 2.6 GB of weights a token. The weights alone
exceed what is available by 0.75 GB, and the run needs ~1 GB more. The
publishers' own guidance is 18 GB minimum (LM Studio) / 32 GB recommended
(AtomicChat), and this is a 16 GB phone.

### Speed, if it fit

Decode reads **2.60 GB a token**: 1.53 GB of attention, norms and
controllers across the 48 applications, 0.69 GB of routed experts
(8/128 of 1.78 MB a layer a visit) and 0.38 GB of output matrix. At the
9B's measured 20.3 GB/s that is a **7.8 tok/s ceiling**, i.e. the 9B's
ballpark (7.98 tok/s at 2.4/2.44 GHz), not a fast model. Prompt traffic
with all 128 experts live is 12.87 GB a 128-token chunk (~200 tok/s of
bandwidth alone), so prompt would be compute-bound well below that.

### Why it is not plumbing

Aether has **no MoE at all** (no router, no top-k, no expert gather), no
looped layers, no attention without RoPE, no relative-position bias, no
sinks, no short convolutions, no SiTU, no depth attention over residual
streams. B5b needed two mechanisms (the Hadamard basis, v-head groups)
inside a dense model whose attention already existed; this is roughly
ten mechanisms plus a MoE subsystem, and the loop multiplies every
per-layer state by up to 3. A realistic build is three or four steps of
the size of B5b, with a new oracle build, and would end at ~8 tok/s on
a device that cannot hold it.

### IQ1_S groundwork (implemented)

IQ1_S (ggml type 19) is 256 weights in 50 bytes: f16 `d`, 32 bytes `qs`,
eight u16 `qh`. Every 32 weights carry a 3-bit scale (`dl = d·(2·s + 1)`)
and a delta sign (±1/8); each 8 weights are one of 2048 learned grids of
−1/0/+1, found by an 11-bit index (`qs` low 8 bits, 3 more from `qh`).

- `quant.rs`: `BlockIq1S`, `dequantize_iq1_s`, and the scalar reference
  `dot_iq1_s_q8_0` (a group's integer grid dot plus the delta times the
  activation's sum);
- `quant/iq1_s_grid.rs`: the 2048-entry grid, generated from gguf-py;
- `format/gguf.rs`: type 19, 50 bytes a 256 weights; `Weight::IQ1_S`
  (row-major, in place in the mapping) with its row lookup and loader;
- `kernels/mod.rs`: the scalar path on both hosts; no four-row or
  `smmla` kernel yet (the dispatch keeps IQ1_S off those paths), which is
  the next piece if the model is ever built;
- `tools/gen_iq1_s.py`: six golden cases with random blocks (gguf-py has
  no IQ1_S quantizer, so gguf-py's dequantizer is the reference) and the
  grid table. The row lookup equals gguf-py bit for bit; the dot matches
  `dequant(Q8_0(x)) @ dequant(W)ᵀ` in float64 up to f32 rounding; the
  phone (`aarch64`) runs the same test;
- a header test opens the real file: all 704 spans are whole blocks of
  their types, which is the end-to-end check of the mixed layout.

### Checks

`cargo fmt --all --check` and clippy (workspace, all targets, host and
`aarch64-linux-android`) clean. `scripts/ci-local.sh --full` on this
tree: **258 CPU tests passed, 1 ignored, 24 Vulkan tests, 3 doc-tests**
(9995 s + 198 s), `all checks passed`
(`../Aether/results/one-bit/b7-full-2026-11-24.txt`). The two new tests
are `iq1_s_matches_gguf_py` and `inkling_2_mini_ad_iq1_s_header`.

### Revisit when

A 16 GB phone cannot run this file. Revisit on a device with ≥ 12 GB
free (a 24 GB phone would do), or if a smaller quant appears (IQ1_S is
already the smallest published, 6.88 GB), and budget three or four steps
for the architecture. The IQ1_S reader stays useful either way: other
UD-IQ1_S files use the same type.

## B8: 1-bit decode overhead (2026-11-24)

**Where the time went.** The Q1_0t decode loop (`dot4_q1_0t_q8_0_sums`, NDK
`llvm-objdump`, largest backward-branch loop, 4 rows × 128 columns) ran 198
instructions: 32 `cmtst` + 32 `sdot` of work, 32 register copies, 21
zeroing `movi`, and 52 for folding each 32-value quarter into float (20
`scvtf`, 20 `fmla`, 12 `fmul`).

**Fix 1: `cmtst` with an `inout` operand.** The `asm!` helper tied its
output to its first input, so LLVM copied the register before every
`cmtst`. `out(vreg)` removes the 32 copies (198 → 175; the `smmla` prompt
loop 149 → 143). Phone A/B (3 alternated rounds, 2.40 step): 1.7B 57.67 →
59.18, 8B 14.99 → 14.63 tok/s median, noise. Register copies and zero
idioms cost Oryon no execution slot; counting them was the wrong measure.
The arithmetic that matters is the vector work (64 + 52).

**Fix 2: Q8_K activations for decode.** With Q8_0 (one scale per 32
values) every quarter of a weight block needs its own convert and
multiply-add per row. Q8_K (one f32 scale per 256, llama.cpp's K-quant
activation, already in the engine) lets a 128-weight block's eight
`cmtst`/`sdot` pairs stay in int32 and fold once
(`dot4_q1_0t_q8_k`, `dot4_q2_0_q8_k`; `Σq` from `bsums`). Loop: Q1_0t 175 →
123 (fold 52 → ~12 vector ops); Q2_0 123 → 123 per 64 columns (fold ~24 →
~12, the `tbl`/`ushl`/`and` unpack is unchanged). Applies to decode and to
every non-`smmla` product of rows that are whole 256-value blocks; the
phone's prompt path stays on Q8_0 `smmla`. `AETHER_ONEBIT_ACT=q8_0` keeps
the old path for A/B runs. Goldens: `tools/gen_onebit_q8k.py` (llama.cpp's
`quantize_row_q8_K_ref` through ctypes); the kernel tests check both paths.

Accuracy (PC, Q8_K for prompt and decode, 2 chunks, against llama.cpp
`d02b4c0d6`'s own run of each file); gate fixed before measuring: KLD ≤ 0.001.

| model | KLD Q8_0 | KLD Q8_K | PPL Q8_0 → Q8_K |
|---|---|---|---|
| Bonsai 1.7B | 0.000269 | 0.000954 | 20.18 → 20.21 |
| Bonsai 4B | 0.000188 | 0.000610 | 14.53 → 14.53 |
| Bonsai 8B | 0.000192 | 0.000700 | 13.17 → 13.15 |
| Ternary Bonsai 1.7B | 0.000227 | 0.000937 | 15.72 → 15.74 |
| Ternary-Bonsai-2 2B | 0.000187 | 0.000310 | 23.94 → 23.92 |
| Ternary-Bonsai-2 4B | 0.000191 | 0.000264 | 16.68 → 16.67 |

All pass; the 1.7B models pass narrowly. Greedy: 6 of 7 files match
llama.cpp for all tokens; the 9B ternary forks at token 8 at a near tie
(" not" 26.3 % vs " Paris" 25.9 %, gap 0.0145), and `bonsai_greedy` now
applies the near-tie rule (stop at a fork within 2e-2 of the largest
|logit|) instead of exact equality.

Phone (`../Aether/results/one-bit/b8-phone-2026-11-24.md`; board < 39.5 C,
not B3's 37 C, so these are A/B numbers only), decode tok/s, same-step pairs:
1.7B 59.03 → 81.33 and 56.33 → 81.38 (2.40); 8B 15.47 → 23.39 (2.75) and
14.56 → 21.27 (2.40); ternary-2 4B 16.00 → 16.64, 16.09 → 16.75. The 8B now
streams ~22 GB/s of weights, still under Q4_0's ~40: still compute-bound.

## B9: Q2_0 regrouped at load (2026-11-24)

`BlockQ2_0t` (`Weight::Q2_0t`, made by `Weight::repack` where the `smmla`
kernels run, a chunk at a time as Q1_0t): byte `i`, bits `2k..2k + 1` hold
weight `16k + i`, so the four code vectors are `and` / `ushr` of one load.
The Q2_0 kernels are written once over a `Q2Block` trait (`codes()`,
`scale()`), so decode (Q8_0 and Q8_K) and the `smmla` prompt kernel take
either layout. Q2_0t × Q8_K loop 123 → 99 instructions per 4 rows × 64
columns (unpack 48 → 26 vector ops). Kernel tests check both layouts.

Phone (`../Aether/results/one-bit/b9-phone-2026-11-24.md`, every run at
2.40/2.44 GHz, board < 39.5 C), decode tok/s, B8 → B9 medians:
Ternary-Bonsai-2 4B 16.53 → 19.70 (+19 %), Ternary Bonsai 1.7B 46.28 → 57.27
(+24 %). Phone KLD unchanged: 0.000186 (4B) and 0.000240 (1.7B), as B5b/B5.
Prompt speed not measured.

## B10: where 8B decode time goes (2026-11-24, measurement only)

`simpleperf` on Bonsai 8B decode (`aether-b9`, cores 2–7, 6 threads; raw:
`../Aether/results/one-bit/b10-profile-8b-*.txt`):

- Cycles: 79 % `dot4_q1_0t_q8_k`, 9.7 % thread-pool workers waiting
  (end-of-matmul tails and the serial parts), 5.3 % `quant_rows` (the
  per-call slicing around each 4-row kernel call: a call covers only 32
  blocks per row at dim 4096).
- Counters, decode only (n=144 minus n=16): IPC 2.92; backend stalls 26 %,
  frontend 14 % of cycles. Samples spread evenly over the kernel's
  `cmtst`/`sdot` body, no hot load: execution-bound, not memory-bound.
- `bench/examples/simd_tput.rs` (independent `sdot` / `cmtst` / `and` /
  the kernel's mix in `asm!` loops, under `simpleperf stat`): a
  performance core (core 2) issues **2.0** vector instructions per cycle
  for all four (even `and`); a prime core (core 6) issues **4.0** (`and`,
  mix) and 2.67 `sdot` with 8 accumulators (latency 3). The kernel runs at
  ~2 vector ops/cycle: the four performance cores of `--cores 2-7` are at
  their issue limit. The 8B streams ~22 GB/s because of that, not memory.

Levers left: more cores (cores 0–1 are performance cores, +2 × 2 issue);
fewer kernel calls (8-row variant: the 5 % call overhead, the activation
loads shared by 8 rows); a T-MAC-style lookup kernel (~1.3× with exact
int16 tables, more only with int8 tables, which coarsen the activations).
`--cores 0-7 -t 8` vs `--cores 2-7 -t 6` (`b10-cores-8b-2026-11-24.txt`):
inconclusive. The phone was hot after a long session and five of nine runs
dropped to the 1.79 GHz cap mid-run; the one same-step pair at 2.75
(16.09 vs 21.44) has an anomalously low 2–7 run. Rerun cold.
