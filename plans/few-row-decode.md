# Few-row decode: a 2-8 token pass that costs about one token

Status: **F0, F3 and F4 done; F1 and F2 stopped at section 5** (2026-12-13). Follows from `plans/gemma4-mtp.md`, whose M0 and M4
found that the check pass, not the draft head, is what keeps speculative decoding from paying on the phone. G1/G3
follow-ups measured 2026-12-14 (section 3).

| step | what | status |
| --- | --- | --- |
| F0 | Profile a 1/2/3/4/5/8-token pass on the phone, by matrix and by op | done 2026-12-13 (`../Aether/results/few-row-decode/f0-summary.md`): Q4_K_M C(4) 5.72 at position 256, 5.90 at 1024; Q4_0 2.05 / 2.22 (a hot leg; M0 held 1.44 at a fixed rung). On Q4_K_M `unpack_k4` is 846.7 ms of worker CPU a 4-token pass, half the pass over six threads. Q4_0's extra cost is gate/up 27 %, attention 20 %, activation quantize + interleave 13 %. |
| F1 | The few-row matmul: weights read once for all rows, decode's arithmetic | stopped at section 5 (`../Aether/results/few-row-decode/f1-summary.md`): the multi-token x4 kernels and an in-place Q4_K `smmla` bring C(4) from 5.72 to 2.46 on Q4_K_M and 2.05 to 1.96 on Q4_0 (pos 256). The per-matrix micro at `t` = 4, one stable rung: only the Q8_0 output layer meets 1.15 (1.005); Q4_K output 1.84, Q4_0 gate 2.55, Q4_K gate 2.78, Q6_K 2.84-3.60. `t` = 8 at 5-6x shows each extra token still costs 0.6-0.7 of a decode step (compute-bound at these shapes). |
| F2 | The rest of the pass: attention at Gemma's head sizes, norms, PLE, the output layer | stopped at section 5: the general head-size part (256/512) is in and checked against numpy (54 case/chunk pairs); few-row attention is bit-for-bit (864 cases), and sliding layers use it while the context is inside the window. C(4) after it: Q4_K_M 2.44 at 256, 2.72 at 1024 (one leg; the screen slept at its end and its caps fell); Q4_0's leg did not run (the cool gate). Still above 1.3 on both files. |
| F3 | The switch point between the few-row path and the `smmla` prefill path | done: at one rung (pos 256), Q4_K_M t=4 is 77.8 ms with few rows against 188.9 with `smmla`, and few wins every t<=8; Q4_0 is a tie at t=2-3 and `smmla` wins from t=4 (50.9 against 61.9). So Q4_0x4/Q5_0x4 switch at 3 and K-quants/Q8_0x4 stay at 8 (per-format `T_FEW`). With it Q4_0 C(4) is 1.635 at 256 and 1.729 at 1024; Q4_K_M stays 2.4-2.7 (a thermally noisy leg). No t is slower than F0. |
| F4 | Re-measure: `C(n)`, prompt lookup, and M4 of the MTP plan | done (`../Aether/results/few-row-decode/f4-summary.md`): Q4_0 C(4) 1.635/1.729 (F0 2.05/2.22), Q4_K_M 2.7 (clean legs 2.44-2.46; F0 5.72/5.90). Prompt lookup on Q4_K_M against forced smmla: story 0.941 vs 0.808, explain 0.955 vs 0.826, math 0.903 vs 0.575, code 1.039 vs 1.035 (it stops after 2 tokens); still below plain on three prompts. MTP M4 rebased and rerun, k=3: p_min 0.8 story 0.894 (Q4_K_M) / 1.059 (Q4_0), math 1.252 / 1.629; p_min 0 story 0.665 / 0.864. The 1.3x prose target is still missed. Phone tests kernels:: 26/26 and transformer:: 2/2; MTP gemma_mtp 7/7 on the PC. |

## 1. Why

Speculative decoding (prompt lookup, a draft model, the MTP head) only pays if checking `n` tokens in one pass costs
about as much as one decode step. Decode is bound by reading the weights; a pass that reads each weight once for all
`n` rows should cost `C(n)` of about 1.1-1.3 decode steps for `n` <= 5. Measured on the iQOO 13 (Gemma 4 E2B, cores
2-7, `gemma4-mtp` branch, `bench/examples/cpu_few.rs`; `../Aether/results/gemma4-mtp/`):

| target | one token | 4-token pass | `C(4)` |
| --- | --- | --- | --- |
| Q4_K_M | 30 ms | 170 ms | **5.6** (M0: 6.18 at position 256, 6.64 at 1024; a 2-token pass already 5.4) |
| Q4_0 | 30 ms | 43.5 ms | **1.44** (M0: 1.86 at 256, 2.38 at 1024) |

llama.cpp on the PC gets 1.33-1.77x end to end from the same head and the same Q4_K_M file, so the cost is ours.

**Targets** (phone, cores 2-7, same clock rung for the legs compared): `C(4)` <= 1.3 on Q4_K_M and on Q4_0 at position
256, <= 1.4 at 1024; `C(2)` <= 1.15. Plain decode (`t` = 1) and prefill (long prompts) unchanged in speed and in output.

## 2. What the code does today (line numbers from `main` a08aad9; check them)

- `kernels/mod.rs` `linear_batch_on` (~969) and `linear_many_batch_on` (~1026): any `t > 1` with i8mm takes the
  `smmla` prefill path (`mmla = t > 1 && has_mmla() && ...`), whatever `t` is.
- On that path `quant_rows_mmla` (~746) calls **`unpack_k4` (~653) for every group of four rows of every K-quant
  matrix**, on every call: it allocates a `Vec<KBlock4>`, rebuilds the blocks (for the repacked `Q4_Kx4` / `Q6_Kx4`, a
  byte shuffle back to the plain layout first), then runs `mmla4_k`. For prefill that is spread over hundreds of tokens;
  for 2-4 tokens it is most of the pass. This is the likely bulk of Q4_K_M's 5.6, **but measure it (F0) before
  assuming**.
- Activations: the `smmla` path quantizes to Q8_0 and interleaves pairs (`interleave_pairs`); decode quantizes
  K-quant matmuls to Q8_K. So today a check pass row and a decode step of the same token do different arithmetic,
  which is one reason the phone's batched logits are not bit-identical to decode (memory note: phone kernels not
  bit-identical; MTP M3 saw two near-tie forks).
- `quant_rows` (~817), the non-`smmla` path, already loops over `t` tokens with each group of four weight rows hot in
  L1 (`dot4`), but its `t == 1` fast path (`gemv_rows_q4_0x4` etc. with the broadcast `xb`) is decode-only, and
  `rows_block` (~891) and `decode_broadcast` treat every `t > 1` as prefill.
- Attention: `attention_rows_chunked` (`model/transformer.rs`, `ATTN_FEW_ROWS` = 8, ~532/661) is a few-row path for
  full layers at head sizes 64/48/128 only (written for the duplex). Gemma 4 has 256 (sliding) and 512 (full) and
  sliding windows, so its check pass falls back to the prefill attention. Measure whether that matters (F0).
- The output layer: `forward_batch_logits` (~2186) with `from` computes logits for every row asked; Gemma's is 262,144
  rows x 1536, the biggest single matrix in the pass. Its row-at-a-time cost under the current path is part of F0.
- Tests already there to keep passing and extend: `kernels::tests::quantized_linear_batch_matches_reference`
  (~1397), `matmul_batch_matches_numpy` (~1234), `model::transformer::tests::few_rows_equal_decode_bit_for_bit`
  (~2673, aarch64).

## 3. Steps

### F0. Profile (phone)

Bring `bench/examples/cpu_few.rs` over from the `gemma4-mtp` branch (`git checkout gemma4-mtp -- bench/examples/cpu_few.rs`;
it uses only the `internals` API; adjust if `main` lacks something). Extend it, or the pool profiler
(`AETHER_POOL_PROFILE`), so it reports for `n` = 1, 2, 3, 4, 5, 8 at positions 256 and 1024, Q4_K_M and Q4_0:

- time per matrix kind (q/k/v, o, gate/up, down, PLE, output layer), activation quantize + interleave, `unpack_k4`,
  attention, everything else;
- `C(n)` as M0 measured it, so the numbers are comparable with M0's table.

Write the table into `../Aether/results/few-row-decode/f0-*.md` with the conditions. **Done when** the table shows where
the extra `C(n) - 1` goes, per op, for both files. If it is somewhere this plan did not expect, say so and adjust F1/F2
before writing kernels.

### F1. The few-row matmul

For `2 <= t <= T_FEW` (F3 sets `T_FEW`; start with 8), every quantized format Gemma 4 and our other phone models use
(`Q4_0x4`, `Q8_0x4`, `Q4_Kx4`, `Q6_Kx4`, and the plain layouts where a model loads them so), a kernel that:

- reads each group of four weight rows **once** and does all `t` tokens from registers/L1, no unpacking to another
  layout, no allocation per call;
- uses **decode's activation format and arithmetic per row** (Q8_K for K-quants, Q8_0 + broadcast for Q4_0x4 / Q5_0x4),
  so that each row's result equals what decode gives for that token, ideally bit for bit (it is the same dot product,
  done `t` times);
- splits rows across the pool with decode's block sizing (`rows_block`, `DECODE_BLOCK_BYTES`), not prefill's.

The natural shape is the existing `gemv_rows_*` decode kernels widened to `t` activations (one weight load, `t`
accumulators). Use `dotprod` (`sdot`); `smmla` is an option for `t` >= 4 only if F0 and a micro-benchmark show it
wins without the unpacking. Write it from scratch from the formats' descriptions; do not copy ggml's kernels.

**Done when:**
- a micro-benchmark (`bench/examples/`) on the phone: each Gemma matrix shape at `t` = 1..8, time over `t` = 1 time,
  at most 1.15 for `t` = 4 on every format above;
- correctness against the existing references: `quantized_linear_batch_matches_reference` covers the new path for
  every format and `t` in 2..=8 (and odd `t`, rows not a multiple of the block, `t` = `T_FEW` and `T_FEW` + 1);
- each row of a few-row product equals the `t` = 1 product of that token **bit for bit** on the phone and the PC
  (a consistency test, next to `few_rows_equal_decode_bit_for_bit`; the external reference stays numpy / llama.cpp);
- `t = 1` and `t > T_FEW` go through exactly the code they went through before (diff and a timing check).

### F2. The rest of the pass

Whatever F0 shows above about 5 % of a few-row pass outside the matmuls. Expected candidates:
- attention at Gemma's head sizes (256 sliding with window 512, 512 full): extend `attention_rows_chunked` or write
  the few-row case for them, with the same bit-for-bit test against `attention_chunked` (window edge included: a start
  at 510-514 with `t` = 4);
- per-pass allocations and buffer resizing in `batch_run`, the PLE lookup, norms, RoPE: one pass of `t` rows should not
  cost `t` times the per-step overhead;
- the output layer for `t` rows (it goes through F1's kernel; check that it does).

**Done when** `C(4)` on the phone meets the targets of section 1, or F0's numbers show which part cannot and why.

### F3. The switch point

Measure few-row vs `smmla` at `t` = 2..16 on the phone for both files; set `T_FEW` where they cross (one constant, or per
format if they differ by more than a few tokens), documented next to the constant with the measured numbers.
Short prompts of a chat turn (8-16 tokens) also land here; they must not get slower. **Done when** no `t` is slower
than before on either file (table in the results).

### F4. Re-measure

1. `cpu_few` at the M0 settings: the new `C(n)` table next to M0's.
2. Prompt lookup (`-lookup` / `draft_k` without a draft file) on the four MTP prompts: before and after.
3. Rebase `gemma4-mtp` onto this branch **in its own worktree** (`../aether-infer-mtp`; do not merge it) and re-run
   its M4 bench (`bench/examples/mtp_speed.rs`) at k = 1..4, `p_min` 0 and 0.8, both files.
4. Update this plan's status table and `plans/gemma4-mtp.md`'s M4 row with the new numbers (on the `gemma4-mtp`
   branch).
5. Run the PC test suite of the changed modules (`--test-threads=1`) and the phone tests of `kernels::` and
   `model::transformer::`.

**Stop and report** with the table. The MTP plan's M6 waits for the user's call on those numbers.

### Follow-ups (2026-12-14): end to end, and llama.cpp's own C(n)

Two measurements the F4 numbers raised, with no code change:

- **G1, main against this branch, phone** (`../Aether/results/few-row-decode/g1-summary.md`): `aether bench`
  512-token prefill and 128-token decode, both files, alternating legs at one clock rung, repeats for noise.
  Prefill: Q4_K_M +1.8 % / +2.5 % (main repeat spread 1.17 %), Q4_0 +2.1 % with one 9 %-low main repeat and
  otherwise -1.2 % / +2.6 %. Decode: 0.935-1.069 across rungs, inside the 4.8-8.6 % same-build repeat spread,
  no consistent change. Plain decode and prefill are not slower beyond noise.
- **G3, llama.cpp's C(2) and C(4)** (`../Aether/results/few-row-decode/g3-summary.md`): `llama-bench`
  `e5cd6e34b`, same Q4_K_M/Q4_0 files, cores 2-7, f32 K/V, no flash attention, position 256. At the fixed
  1.5552/1.6896 rung: Q4_0 1.37 / 1.48, Q4_K_M 1.31 / 1.69; higher fixed rungs 1.23 / 1.46 and 1.20 / 1.53.
  llama.cpp is 10-45 % below our C(4) but still above the 1.3 target, and its `pp` batch computes logits for
  the last row only, so it is a lower bound.

### Side task (any time, PC): the MTP acceptance gap

MTP M3/M4 measured 1.5-1.9 tokens a pass on prose (2.18 over the four prompts on the PC) against llama.cpp's
2.19-2.48 with the same head. Before trusting the head, on the `gemma4-mtp` branch: run ours and `llama-server`
(`plans/gemma4-mtp.md` section 1 has the command) on the **same target file** (Q4_K_M), same prompts, k = 3,
greedy, and compare per prompt. If ours is still lower, find the first draft step where our head's token differs from
llama.cpp's on the same context (llama.cpp's `--verbose` / its draft log), and check that step's inputs against the
`transformers` goldens. Report the per-prompt table and the cause or what was ruled out. Never run it beside another
Gemma job.

## 4. Rules

- Branch `few-row-decode` from `main` in its own worktree (`../aether-infer-few`). Commit after each finished step.
  Do not merge or push.
- Engine code from scratch; correctness only from external references (numpy, llama.cpp, `transformers`).
  A batched-vs-decode equality test is a consistency check, not the reference.
- PC: tests with `--test-threads=1`; never two Gemma jobs at once (llama-server included). Never run
  `scripts/ci-local.sh` unless the user asks; run targeted tests, `cargo fmt`, and clippy on the host and on
  `aarch64-linux-android`.
- Phone: check nothing else is running; every run keeps the screen awake and logs `mWakefulness`, clock caps, board and
  CPU temperature, battery and charging per leg; start each leg cool; compare only legs on the same clock rung.
- Results with their conditions in `../Aether/results/few-row-decode/`; commit only your own files there.
- No change to the public API (`api.rs`), the C ABI or Kotlin. Do not edit aether-chat.
- Plain decode (`t` = 1) and prefill must not change in output or get slower; show it.

## 5. Stop and ask

- F0 shows the extra cost is not where section 2 expects, and the fix would touch shared code beyond the kernels and
  `batch_run` (e.g. the weight layout at load).
- F1's kernel cannot reach 1.15 at `t` = 4 on some format: report the micro-benchmark and what bounds it.
- After F2, `C(4)` is above 1.3 on either file.
- F4 is done.
