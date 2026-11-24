# Plan: prompt speed (Gemma 4 on the GPU first, then long prompts on the CPU)

Written 2026-11-14 from `main` at `1f17099`, branch `prompt-speed`. The
measurements below were taken that day on the iQOO 13. Raw output and
scripts: `../Aether/results/prompt-speed-2026-11-14/`. The engine facts were
read from the tree at that commit.

## 0. Why

In a chat app, Aether writes faster than any other engine on the phone, but
it reads long prompts more slowly than Google's LiteRT-LM on the GPU.
Gemma 4 E2B, prompt tokens per second by prompt length, decode in tok/s:

| Engine, backend | 128 | 512 | 1024 | 2048 | decode |
| --- | --- | --- | --- | --- | --- |
| Aether CPU Q4_0 | 156 | 131 | 107 | 88 | **34.5** |
| Aether DSP Q4_0 | 150 | 131 | 118 | 105 | 25.2 |
| Aether GPU Q4_0 | 27 | 35 | 35 | 34 | 18.3 |
| llama.cpp CPU Q4_0 (d02b4c0d6) | 91 | 87 | 79 | 68 | 23.9 |
| LiteRT-LM CPU (Edge Gallery's model) | 41 | 81 | 95 | 107 | 16–21 |
| **LiteRT-LM GPU** (Edge Gallery's model) | 184 | 216 | **429** | **380** | 18–24 |

A 2048-token prompt (a pasted document, a long chat history, an image's
tokens) takes LiteRT's GPU 5.4 s before the first word, and Aether about
19 s on the CPU. The goal: **beat LiteRT's GPU on the prompt and keep
Aether's decode lead.**

Three problems, in order of size:

1. **Gemma 4's GPU prompt pass is about 12× slower than LiteRT's on the
   same GPU.** It runs on a separate, untuned path
   (`crates/aether/src/model/gpu/gemma.rs`, `GemmaGpu`). The tuned path
   (`model/gpu.rs`, `GpuModel`: Qwen, SmolLM2, Llama) does 1278 tok/s on
   Qwen2.5-0.5B pp512 on the same phone, 1.8× its CPU. Gemma 4's path never
   got that path's work (plans/gemma4-close.md, B7: "the f16/int8 second
   copy would not close a 2-4× gap; not built". LiteRT shows the gap is
   closable).
2. **On the CPU (and the DSP), prompt speed falls with prompt length.**
   Gemma 156 → 88 tok/s from 128 to 2048 tokens, Qwen 695 → 464 from 512
   to 2048, while LiteRT's CPU rises. The prompt's attention is computed
   token by token.
3. **The DSP's matrix unit (HMX)** is only as fast as the CPU on prompts.
   It comes after 1 and 2.

## 1. What the GPU prompt pass spends its time on

`bench/examples/profile_gemma_pp.rs` (added on this branch) splits a
`GemmaGpu::forward_batch` run into the GPU's stage timestamps and the rest.
Gemma 4 E2B Q4_0, Adreno 830, phone at 41–49 °C:

| Stage | 512 tokens (batch 128) | 2048 tokens (batch 63) |
| --- | --- | --- |
| gate/up (FFN) | 39.7% | 29.3% |
| down (FFN) | 21.3% | 26.7% |
| attention (+ merge) | 5.9% | 11.1% |
| wo | 5.4% | 6.8% |
| q/k/v | 6.3% | 5.3% |
| per-layer gate / proj | 2.2% | 3.0% |
| everything else on the GPU | 1.4% | 1.3% |
| **not GPU time** (CPU work, submits, waits) | **17.8%** | **16.3%** |
| tok/s | 51.9 | 36.6 |

(`aether bench` reports 35 tok/s at 512: it times shorter batches with the
first pass included. The profile warms up first.)

What the code does today, and what the tuned path does instead:

| | `GemmaGpu` (Gemma 4, LFM3) | `GpuModel` (tuned path) |
| --- | --- | --- |
| Prompt products | `qx_gemm.comp`, **f32**, every format | `q4_0_gemm_q8.comp` / `qx_gemm_q8.comp` (**int8** dot products, x quantized by `quant_x.comp`), f16 fallbacks `*_gemm_h.comp` |
| Prompt attention | `attention.comp` + `attention_merge.comp`: decode's split-K pair, per token | `attention_flash.comp`: one pass, online softmax, no `parts` |
| Batch | `PARTS_BUDGET` (32 MB) / parts per token, ≤ 128: **128 at 512, 63 at 2048** | 256 (`BATCH`), any depth |
| Submissions | one per layer (36 per batch: a watchdog on the PC's Intel GPU) | one per pass |
| Per-layer inputs (PLE) | CPU, **one thread** (`ple_inputs(None, …)` in `set_token`): a 1536 → 8960 projection (`proj`) and a row of the 1.3 GB table per token, serially before the GPU starts | – |
| Fusions | none (q/k/v norm, GeGLU, norms separate) | fused norms, SwiGLU |

The numbers point at the products first: gate/up and down are 56–61% of
the time and run in f32. At 2048 tokens the batch halves (63), and `down`
gets almost twice as slow per token.

Size of the target: Gemma 4 E2B's products are about 1.9 B multiply-adds
per token (35 layers; hidden 1536; FFN 6144, 12288 on the double-wide
layers; 8 query heads, 1 KV head; head size 256, 512 on the 7 full layers).
At 52 tok/s that is about 0.2 TFLOP/s. The tuned path's int8 products give
Qwen about 1.3 TFLOP/s. LiteRT's 429 tok/s is about 1.6 TFLOP/s.

## 2. Targets

On the iQOO 13, Gemma 4 E2B Q4_0, phone below 45 °C at the start, measured
as in section 6:

| | today | target |
| --- | --- | --- |
| GPU prompt, 1024 tokens | 35 tok/s | **≥ 450 tok/s** (LiteRT 429) |
| GPU prompt, 2048 tokens | 34 tok/s | **≥ 400 tok/s** (LiteRT 380) |
| Time to first token, 2048-token prompt, chat app | ~19 s (CPU) | **≤ 5.5 s** |
| CPU decode after a GPU prompt | – | **= CPU decode today** (34.5 tok/s at depth 0) |
| CPU prompt, 2048 / 128 ratio | 0.56 (88 / 156) | **≥ 0.80** |
| Accuracy | – | PPL / KL as today (section 5) |

Intermediate checkpoints: GPU ≥ 150 tok/s at 1024 after P2, ≥ 300 after
P4.

## 3. Rules (from CLAUDE.md, and what this plan adds)

- Engine code from scratch. llama.cpp and LiteRT-LM are references to
  measure against, never sources. Public descriptions of techniques (flash
  attention, int8 GEMM tiling) are fine.
- Correctness from external references only: numpy for kernels
  (`tools/gen_kernels.py`), transformers for models (the existing Gemma 4
  goldens in `testdata/gemma4/`, `hostdata/gemma4/`), llama.cpp for PPL /
  KL (`vk_gemma`, `dsp_ppl`). Never a second implementation of ours as an
  oracle.
- One branch (`prompt-speed`), **one commit per step**, each with its
  numbers in the message. Push and keep the draft PR up to date. **Never
  merge.**
- **GitHub Actions are off.** Before every push: `scripts/ci-local.sh
  --quick` (the pre-push hook runs it). Before asking for review:
  `scripts/ci-local.sh` (the full suite, about an hour, `--test-threads=1`).
  Never run two big-model jobs at once on the PC (23 GB).
- **Phone:** one at a time, through `/tmp/aether-phone.lock` (`exec
  9>/tmp/aether-phone.lock; flock 9`, as `scripts/adb-run.sh` does). Wait
  for the SoC zone below 45 °C before each timed run
  (`/sys/class/thermal/thermal_zone0/temp`); record temperature, battery
  and charging in every result. Q4 weights (Q4_0 first; Q4_K_M where a step
  says). Keep the screen on (`svc power stayon true`) and restore it after.
- **Never kill or wait on a process by a pattern that matches your own
  command line** (`pkill -f`, `while pgrep -f`): find the PID first.
- The public surface is `api.rs`, and the C ABI and the AAR mirror it. A
  new backend option is an API change: **stop and ask** (P6).
- `cargo fmt` (width 160) and `cargo clippy --workspace --all-targets -- -D
  warnings`, on the host and `--target aarch64-linux-android`, with and
  without `--features vulkan`.
- Stop and ask on: a step's check that fails for a reason you cannot
  explain, a design choice this plan leaves open, an API / ABI change, a
  phone that is missing or will not cool down.

## 4. Steps

Each step: what to build, the check that says it is right, and the
measurement that says it helped. Measure every step against the previous
build, alternated, in one session (section 6), and record the profile
(`profile_gemma_pp`) beside the speed.

### P0. Baseline and tools (this branch's first commit)

- `bench/examples/profile_gemma_pp.rs` (written, registered in
  `bench/Cargo.toml` with `required-features = ["vulkan"]`).
- `scripts/prompt-speed.sh`: the comparison of section 6 in one script
  (Aether CPU / GPU / DSP, `llama-bench`, LiteRT-LM), writing one result
  file with the conditions. The LiteRT-LM binary and Edge Gallery's
  `model.litertlm` are already on the phone in `/data/local/tmp/litert/`,
  with the prompt files `p128.txt` … `p2048.txt` (wikitext-2, Gemma
  tokens; the generator is in the results README). LiteRT's
  `--benchmark_prefill_tokens` is ignored by that build: it reads the
  prompt files.
- Check: the script reproduces section 0's table within 5% on a cool
  phone.

### P1. int8 products in the Gemma prompt pass

Today every `GemmaGpu` prompt product is `qx_gemm.comp` in f32. Give it the
tuned path's int8 products: activations quantized once per product input
(`quant_x.comp`), `q4_0_gemm_q8.comp` for Q4_0 matrices and
`qx_gemm_q8.comp` for the rest, with the f16 shaders (`*_gemm_h.comp`) as
the fallback where the device has no int8 dot product (the decision is
already made per device in `kernels/vulkan.rs`: `F16`, `int8`).

- Matrices: q/k/v, wo, gate/up, down, the per-layer gate / proj, and the
  classifier (262144 rows: only the last token's row unless
  `all_logits`). Decide per matrix whether it needs a second layout (the
  tuned path's int8 layout differs from `qx_gemv`'s `MatQ`). If it does,
  measure the memory it adds (peak RSS; Gemma's weights are 2.7 GB) and
  report it before going further. **Stop and ask if it adds more than
  300 MB.**
- Check: `vk_gemma` (`batch`) PPL / KL against llama.cpp's BF16 base within
  the f32 pass's numbers (Q4_0: PPL 24.4536, KL 0.33855,
  plans/gemma4-close.md), with the f32 path kept selectable
  (`Options::f32_gemm`) so the two can be compared on the same file; the
  existing `GemmaGpu` tests (`*_prompt_matches_decode`, the transformers
  comparisons) pass. The tuned path's int8 PPL change on Qwen is the bound
  to expect (`vk_ppl batch` against `batch-f32`).
- Measure: `profile_gemma_pp` at 512 and 2048, gate/up and down per token
  before and after.

### P2. Flash attention for the Gemma prompt pass, and a batch of 256

Replace the prompt pass's `attention.comp` + `attention_merge.comp` (per
token, split-K, `parts`) with a one-pass flash kernel, as the tuned path did
(plans/flash-attention.md, `attention_flash.comp`). Gemma needs what that
shader does not have: head size 256 and 512, the sliding window (a start
position on a full-length cache), shared-KV layers reading their source's
cache, score scale 1.0. Extend `attention_flash.comp` or write a sibling,
whichever keeps the tuned path's shader unchanged (its tests and numbers
must not move).

- Then the batch no longer depends on `PARTS_BUDGET`: use 256 at any
  depth, as `GpuModel` does (`prompt_batch`, `BATCH`), keeping decode's
  parts as they are.
- Check: numpy goldens for the new shader cases (head size 256/512, window,
  positions past the window, a 256-token tile at depth 2000) in
  `tools/gen_kernels.py`; `vk_gemma batch` PPL / KL unchanged within
  rounding against P1; `*_prompt_matches_decode`.
- Measure: attention per token at 512 and 2048, and the products per token
  at 2048 (they should stop slowing down when the batch stays 256).

**Capability.** The one-pass shader needs subgroup shuffles; a device
without them cannot run a Gemma/LFM3 prompt (the load errors rather than
keeping the old per-token path, which is decode-only now).

**Batch 256's memory.** With `Options::all_logits` (perplexity) the logits
buffer is 256 × 262144 × 4 = 268 MB (66 MB at the old 63-token batch at
2048); P2's 3.35 GB Max RSS includes it. The attention's `parts` buffer,
used by decode only, is now one token's rather than a batch's.

**f16 K/V staging (decision, P2).** The one-pass shader keeps the positions
it reads in shared memory as f16 pairs (4 positions × head size, 8 KiB at
head size 512). This is prompt-only: the K/V **cache stays f32**, decode
still runs `attention.comp` + `attention_merge.comp` on it, and the
unmerged f16-cache work (PR #9) is not involved. The cost is +0.35 % PPL on
Gemma 4 (24.5408 → 24.6278) and KL 0.33310 → 0.33638, still below
llama.cpp's own Q4_0 KL on the same base (0.33855); LFM3 moves less
(27.1311 → 27.1242; KL 0.18031 → 0.18111 against llama.cpp's 0.18319). It
is kept because it halves the staged bytes per tile, which is what lets the
workgroup keep serving all `n_heads / n_kv` query heads from one K/V read;
the accuracy loss is below the file's own Q4_0 error.

### P3. Per-layer inputs off the critical path

`set_token` computes each token's per-layer inputs on one CPU thread before
the batch is submitted (17% of the wall time today, more once the GPU work
shrinks). Options, in order of preference:

1. On the GPU, for the whole batch: the projection as one more int8 / f16
   product (`proj` is already Q8_0 for the GPU and the DSP:
   `Weights::ple_to_q8_0`, gated in plans/gemma4-close.md S4), the table rows gathered on
   the CPU (a row copy per token) or in a shader.
2. On the CPU, threaded over the batch's tokens (`ple_inputs(Some(pool),
   …)`, or a batched GEMM with the CPU's int8 kernels), overlapped with the
   previous batch's GPU work.

- Check: the per-layer inputs equal today's within the format's rounding
  (the Q8_0 conversion's gate from plans/gemma4-close.md S4 applies: KL
  must not get worse than llama.cpp's); `vk_gemma batch` PPL / KL.
- Measure: the profile's "not GPU time" share.

**Done (option 1).** The prompt batch's projection is one Q8_0 product
(`qx_gemm.comp`) over the batch. The table's projection is a separate
matrix from the per-layer ones `ple_to_q8_0` converts, so
`Weights::ple_table_to_q8_0` converts it too (the CPU's `--ple-q8` gate and
the DSP do not). `ple_finish.comp` then does the shared gain's norm, the
table row add and 1/√2 per (token, layer), the same arithmetic as the CPU's
`ple_finish`, the 1/√dim scale inside the norm included. The 1.3 GB table
stays on the CPU; its rows for the batch are dequantized into a 9 MB buffer
(one row a token, ~1 µs each). Decode keeps the CPU path — and its
projection is now Q8_0 as well, which is where its +11 % comes from; its
accuracy is unchanged (4 chunks PPL 43.6052 / KLD 0.342788, P1 43.6074 /
0.342819).

Phone, Gemma 4 E2B Q4_0, matched 2.40/2.44 GHz caps (warm one-pass
`profile_gemma_pp`, which is the like-for-like pair):

| warm one-pass | 512 P2 | 512 P3 | 2048 P2 | 2048 P3 |
| --- | --- | --- | --- | --- |
| tok/s | 152.8 | **232.6** (+52 %) | 124.6 | **173.1** (+39 %) |
| GPU stages | 1997 ms | 2065 ms | 10960 ms | 11239 ms |
| new PLE stages | – | 57 ms | – | 230 ms |
| rest (CPU, submits, waits) | 1353 ms (40 %) | **136 ms (6 %)** | 5480 ms (33 %) | **590 ms (5 %)** |
| wall | 3.35 s | 2.20 s | 16.44 s | 11.83 s |

(The P2 Progress row's 104.0/115.6 at 512 is `aether bench`, which includes
the cold first pass; the two tables use different instruments.)

The 1024 pass is 200.8 tok/s (269.7 ms of rest, 4.2 ms of
`per-layer inputs`); the single-size bench at 1024 moved 150.5 → 223.2
with P2 on the *higher* 2.92/3.07 GHz cap, so the bench gain is a lower
bound. The full `-p 128,512,1024,2048` run at 2.40/2.44: 275.8 / 229.6 /
197.6 / 173.5 tok/s, decode 19.2–19.7 (from 17.3–20.5). The 1024 ≥ 150
checkpoint is met. Gemma 4 1 chunk: PPL 24.4821 / KLD 0.335790 — KL
below llama.cpp's Q4_0 0.33855 (its PPL 24.4536 is 0.12 % under ours,
inside the run's spread); LFM3 20 chunks unchanged at 27.1242 / 0.181109. 52 shader goldens (two new `plefinish_` cases),
`gemma4_ple_matches_the_cpu` (1e-4 against the CPU's `ple_inputs`).
The projection itself is still the f32 `qx_gemm` (1.9 % of the 2048 wall,
128 GFLOP/s); `qx_gemm_q8` would halve that stage (P5).

### P4. Fewer submissions and fewer passes over the activations

- One submission per batch, or per few layers, instead of per layer, as
  long as a submission stays well inside the Adreno's watchdog (measure the
  longest submission; the per-layer split was for the PC's Intel GPU, so
  it may stay on the PC only).
- Record the next batch while the GPU runs this one, so the CPU's share
  overlaps the GPU's.
- Fuse what the tuned path fuses: the q/k/v norms with RoPE and the cache
  store, GeGLU with the quantization of `down`'s input, the post-norms with
  the residual add.
- Check: as P1. Measure: total GPU stages against wall time (target: wall
  within 5% of the GPU stages).

**Done: the submissions are queued, not waited for.** `GemmaGpu::forward_batch`
still records one command buffer per layer (a whole pass in one buffer is
what the PC's Intel GPU watchdog stopped part-way), but submits each
without waiting and waits only when four are in flight (`Gpu::submit_async`
/ `Gpu::wait`, and a compute→compute barrier at the end of every buffer so
the next submission's reads see this one's writes). Queueing all 37 at
once lost the PC's Intel RPL-P device ("timestamps: the logical device has
been lost"), so the window is bounded. The CPU's recording now overlaps
the GPU's work.

The fusions P4 listed were already in place: q/k/v norm + RoPE + cache
store (`qkv_norm.comp`), post-attention and post-FFN norm + residual
(`norm_add.comp`), the gated GELU/SiLU (`geglu.comp`). GeGLU still writes
f32 and `down`'s `quant_x` is a second dispatch; that is ~1.5 % of the
pass and was left.

Phone, Gemma 4 Q4_0, one session alternated (old is `1c56478`), one warm
pass: at 2.40/2.44 GHz caps, 512 **278.8 → 325.0 tok/s** (+16.6 %; the
CPU/submit share 214 → 35 ms, 11.7 → 2.2 % of the wall) and 2048
**268.8 → 305.9** (+13.8 %; 812 → 145 ms, 10.7 → 2.2 %), the wall 2 % over
the GPU stages (target 5 %). At 2.00/2.25 GHz the same absolute rest
disappears and the gains are 9.3 % (512) and 8.3 % (2048). Bench (2.00
caps, medians): 512 265.9 → 290.1, 1024 267.6 → **288.7**, 2048 257.7 →
284.1; at 2.40 the 512/2048 pair is 284.4 → 326.0 and 281.1 → 306.8, so the
≥ 300 checkpoint at 1024 holds on the plan's reference caps by
interpolation (~310–330), not measured at 1024 there today (battery 58 %
held the vendor cap at 2.00). Decode is unchanged (one submission, no
queue). `vk_gemma` is **bit-identical** (43.6921 / 0.342415, top 79.608 %)
and the 9 GPU tests pass.

### P5. Tune the products for Gemma's shapes

Gemma's products are wide and short: 1536 → 12288 (gate/up, double-wide
layers), 12288 → 1536 (down), 1536 → 2048/4096 (q). Tune tile sizes and
workgroup shapes for these on the Adreno 830 (`bench/examples/vk_gemm.rs`
measures one product in isolation), with subgroup operations where the
device has them. Keep the tuned path's numbers for Qwen unchanged, or
better.

- Check: numpy goldens for every shape touched; `vk_gemma batch`.
- Measure: TFLOP/s per product against section 1's estimate.

**Done (P5a, P5b): the attention, not the tiles.** The baseline
(`../Aether/results/prompt-speed/p5-baseline-2026-11-15.md`) showed the
products already at 71–99 % of the shader's own isolated rate
(1.29–1.47 TFLOP/s), while the attention was overhead-bound at
~0.07 TFLOP/s and 40 % of the GPU time. Re-tiling would not have found
2×; the two changes that did:

- **P5a.** The per-layer batch projection as one int8 product
  (`qx_gemm_q8` on a `MatQT::new_paired` copy): 222 → **45.6 ms** at 2048.
- **P5b.** The attention as plain products (`attn_stage.comp` gathers q ·
  scale, the transposed keys and the values in f16; `attn_mm.comp` is
  `S = K·Q` and `O = P·V`; `attn_softmax.comp` the masked softmax). The
  products are the default where a layer has one K/V head and the device
  has fp16 (every Gemma 4 layer); LFM3 (more than one K/V head) and
  devices without fp16 keep `attention_flash_gemma.comp`. At 2048:
  attention 4697 → **798 ms** (5.9×; the tiled gathers are 62 ms against
  362), the pass 174 → **285 tok/s**. At 512: 476 → **102 ms** (4.7×),
  233 → **300 tok/s**. SUB = 8 changes nothing (4744 against 4697 at
  2048, 477 against 476 at 512) and f16 score sums are no faster than
  f32. Accuracy (4 chunks): PPL 43.6921 / KLD **0.342415** against
  43.6280 / 0.344709. Buffers: 30 MiB at seq_len 2048, 58 MiB at 4096.
- The products are the wall again: gate/up and down are 4.27 s of the
  7.18 s pass at 2048 (59 %), still at 90–99 % of the isolated shader.
  Section 2's 400 tok/s needs a different product shader (or the adder
  work of P4), not different tiles.

### P6. GPU prompt, CPU decode, behind the existing API (stop and ask first)

Aether's CPU decodes Gemma 4 at 34.5 tok/s and its GPU at 18.3. An app wants
the GPU's prompt and the CPU's decode. `Backend::GpuWithCpuPrompt` does the
opposite and refuses Gemma 4. What is needed:

- After the GPU prompt pass, the KV cache of the layers that own one (15 of
  35), and the conv states for LFM3, copied into the CPU session's cache;
  the CPU then decodes from that position.
- A way for the app to ask for it. **This is an API, C ABI and AAR change:
  write the options down (a new `Backend` variant, an option on `Gpu`, or
  automatic), with what the copy costs at 2048 tokens, and stop for the
  user's decision before building it.**
- Check: decode after a GPU prompt gives the same greedy tokens as decode
  after a CPU prompt on the Gemma 4 goldens, up to near-ties (phone kernels
  are not bit-identical: compare the logits' top two, not the token alone).

**Done (P6a).** The user took the design's recommendations
(`plans/gpu-prompt-cpu-decode.md` §6): the new variant, P6a only (GPU
prompt at position 0, later turns on the CPU), `release_uploaded` part of
P6, the uniform models refused, the GPU's first-token logits, lookup/draft
refused, and the proposed names.
`Backend::GpuWithCpuDecode { cores }`, the C ABI
`aether_open_gpu_cpu_decode`, `Aether.openGpuCpuDecode`, `--cpu-decode`;
the cache and conv-state handover, the two model proofs and the docs are
`8d01b29` … `5a6f0bb` (`plans/gpu-prompt-cpu-decode.md`). The 2026-11-16
run's 3× prompt slowdown was a bench-accounting bug, not the mode:
`Engine::batch` still returned the GPU's 256-token batch, so `aether
bench` (and any caller chunking by `Session::batch`) fed the first 256
tokens to the GPU and every later chunk to the CPU. `Session::batch` now
has no fixed limit for this backend; `GpuSession::prefill` splits the GPU
pass itself. Old against new at the same start caps (2.00/2.25 GHz): pp512
153.5 → 251.0, pp2048 84.1 → **243.6**, pp2048+tg128 63.1 → 161.4.

Phone, 2026-11-21, 3 alternated rounds, start 2.00/2.25 GHz caps and
40–43 °C, 62–68 % on battery (round 0 of Gemma 4's plain run started at
2.75/2.65 after a long idle; the medians are the 2.00 rounds). Gemma 4
Q4_0: GPU 264.99 / 261.79 / 18.79 / 119.15 (pp512 / pp2048 / tg128 /
pp2048+tg128) against GPU+CPU-decode 237–253 / 247–253 / **35.18** /
163–164. LFM3 QAD-Q4_0: 327.5 / 291.4 / 32.9 / 181.5 against 314.3 /
279.0 / **53.1** / 213.3. The prompt is 3.5–4.2 % under the plain GPU in
both models; the GPU pass is the same bytes and the handover is 2–3 ms, so
that is the second model's 1.1 GB (the phone had 13 of 15 GB in use, with
zram) rather than the pass. Time to first token at 2048 is 8.1 s (at these
caps) against the CPU's 23.3 s; section 2's 5.5 s still needs the
products, not P6.

### P7. Long prompts on the CPU

The CPU's prompt attention (`attention_batch` in
`model/transformer.rs`) runs each token's attention separately: one
`attention_group_window` per (token, K/V head), so every cached key and
value row is read again for each token. Tile it: a block of query tokens
(8–32) per K/V head reads each K/V row once, scores with the CPU's matrix
kernels (NEON FMA in f32, or i8mm / f16 if the accuracy holds), and keeps
an online softmax (flash attention on the CPU). This helps every model on
the CPU (Qwen 695 → 464 from 512 to 2048 today).

- Check: numpy goldens for the tiled kernel (`tools/gen_kernels.py`:
  causal, window, group sizes 1/7/8, head size 64/128/256/512, positions
  around tile edges); the models' transformer goldens; `aether perplexity`
  equal to today within rounding on Qwen Q4_0 and Gemma 4 Q4_0.
- Measure: `aether bench -p 128,512,1024,2048` on Gemma 4 Q4_0 and Qwen
  Q4_0; target in section 2.

**Measured, not shipped: the tile is slower.** A tiled flash kernel
(`attention_tile`, 8 query tokens a tile, 64-position blocks, NEON, the
online softmax between them; scalar fallback) passes all 99 numpy cases
(head sizes 64/128/256/512, groups 1/7/8, tile and window edges; 3.5e-6 on
the phone's NEON) and every model's transformers goldens — but it is
slower. At matched 2.00/2.25 GHz caps, `aether bench -dev cpu`:
Gemma 4 Q4_0 pp2048 **80.92 → 77.69** tok/s (pp512 126.88 → 122.28),
Qwen2.5-0.5B Q4_0 pp2048 **448.07 → 291.03** (pp1024 617.9 → 442.6,
pp512 687.3 → 587.0); decode unchanged, as it does not use the path.
The attention is **f32-compute-bound, not K/V-bandwidth-bound** at these
shapes: the old `group_fixed` already reads a K row once for all `g` query
heads of a token, and the depth scaling is ~31 GFLOP/s (Gemma) / 46
(Qwen) of f32 work. The tile moves the repeated reads from DRAM to L1/L2
and adds the block rescale without saving arithmetic, so it loses 3–4 %
where the old path was generic and 35 % where `group_fixed` was strong.
Reverted. What would pay is the GPU's shape on the CPU: `S = K·Qᵀ` and
`O = P·V` as GEMMs with register blocking over several query rows (one K
load serves 4–8 queries), or i8mm/f16 scores under the accuracy gate —
a different kernel, not a tiling of this one. Results:
`../Aether/results/prompt-speed/p7-cpu-phone-2026-11-21.{txt,md}`. The
per-token path stays and section 2's CPU ratio target is open.

### P8. The DSP (later; plan it when P1–P7 are done)

Profile the HMX prompt pass the same way, with the attention and the
products split, and write the next plan from what it shows.

## 5. Accuracy gates (every step)

- `vk_gemma MODEL KLBASE CHUNKS batch` on Gemma 4 E2B Q4_0 (and Q4_K_M
  from P1): PPL and KL against llama.cpp's BF16 base. Today's prompt pass:
  Q4_0 24.4536 / 0.33855, Q4_K_M 138.0870 / 0.16511
  (plans/gemma4-close.md). A step may move them only by its own rounding
  (int8 activations): report the change, and **stop if KL rises by more
  than 0.01**.
- The transformers goldens for Gemma 4 and LFM3 that `GemmaGpu`'s tests
  read.
- The tuned path's numbers (Qwen, SmolLM2) must not move: `vk_ppl` on the
  files it ran before.

## 6. How to measure

- Phone below 45 °C before each run; screen on; record temperature,
  battery and charging.
- `aether bench -m gemma-4-E2B-it-Q4_0.gguf -dev gpu --cores 2-7 -p
  128,512,1024,2048 -n 64 -r 3`, and the same with `-dev cpu` and `-dev
  dsp`. A step is compared with the previous build alternated in one
  session (old, new, new, old, old, new).
- `profile_gemma_pp MODEL 512` and `2048` beside it.
- Each milestone (P2, P4, P7, end): the whole section 0 table again with
  `scripts/prompt-speed.sh`, including LiteRT-LM and llama.cpp, and a
  2048-token prompt through the chat app (`android/app`) for the time to
  first token.
- Results go to `../Aether/results/prompt-speed/` (one file per run, raw
  output and conditions), committed in that repo.

## 7. Done when

- Section 2's targets are met, or a step shows with measurements why one
  cannot be, and the user has agreed to stop there.
- The accuracy gates hold at every step.
- `docs/backends.md` and `docs/benchmarks.md` say what the GPU prompt does
  and its numbers.
- The draft PR is up to date with every step's numbers, `scripts/ci-local.sh`
  passes, and the user has reviewed it. Merging is the user's call.

## Progress

| Step | State |
| --- | --- |
| P0 | profile tool and comparison script written; the baseline check is blocked by the phone (2026-11-14: 37–44 % battery, throttled to 1.55–1.99 GHz; see `../Aether/results/prompt-speed/`) |
| P1 | Done: int8 products in the tuned `MatQ4_0T` layout (the Q4_0 matrices' only copy; decode through the new `q4_0_gemv_t`). Phone 2.7–4.2× over f32 and 1.7–2.0× over the row-major version, 132.8 / 95.5 tok/s at 512 / 2048; PPL 24.5408 / KL 0.33310 and decode 43.6074 / 0.34282 (the f32 values); Q4_K_M unchanged. Review fixes: conv layers on the int8 path (LFM3-QAD-Q4_0 GPU prompt PPL 27.1311 / KLD 0.18031 against llama.cpp's 27.1383 / 0.18319 and the CPU's 27.1557), decode groups `rows/64` (20.16 vs 17.61 tok/s at the same 2.00/2.25 GHz caps). A device without int8 dot products stays on the f32 `qx_gemm`; the f16 `q4_0_gemm_h` fallback is not built (the module's "not here yet"). Q4_K_M files are all Q4_K/Q6_K, so they get no prompt acceleration yet (every product stays f32); the classifier is f32 by design (a second int8 copy would add ~445 MB); `MatQ4_0T` is the same bytes a Q4_0 block as `MatQ` (no extra weight copy), the new buffers are ~50 MB, and `all_logits` at batch 256 is 268 MB. Attention (30 % at 2048) and the CPU share (35 %) are the next walls |
| P1b | Done: the K-quants on the int8 path. Every non-Q4_0 matrix of a Q4_K_M file (Q4_K, Q6_K, Q5_0, Q8_0) is stored once in `qx_gemm_q8`'s paired `MatQT` (`Mat::Qt`); the prompt's products are `qx_gemm_q8` (int8 dot products, x quantized with `PAIRS`; a mixed q/k/v stack is split and written with its `ostride`), and decode is the new `qx_gemv_q8t.comp` on the same copy (x quantized). `Options::f32_gemm` and a GPU without int8 dot products keep `qx_gemm`/`qx_gemv` on `qx_gemv`'s layout. Q4_0 stays `MatQ4_0T`/`q4_0_gemm_q8`; the Q4_0 file's per-layer `inp_gate`/`proj` are Q4_0, so they stay int8 too. PC (Intel RPL-P, one job at a time): Gemma 4 Q4_K_M 4 chunks, f32 137.7794 / 0.162738 → int8 **137.9446 / 0.169960** (KL +0.0072, inside the +0.01 gate), prompt 843.6 → 147.3 s; one chunk 50.9307 / 0.146345 → 50.8264 / 0.148650. LFM3 Q4_K_M 4 chunks: 15.1771 / 0.063543 → **15.2087 / 0.064166**, 539.7 → 91.2 s. LFM3-QAD-Q4_0 20 chunks 27.1242 / 0.181109 and Gemma 4 Q4_0 4 chunks 43.6921 / 0.342415, both unchanged to the digit. Memory: +86.9 MB of layer weights (1,167.0 → 1,253.9 MB; computed at `MatQ`/`MatQT`'s per-piece sizes); option (b), a second paired copy, would have been +1.25 GB and is not shipped. Phone to-do below (`pp512`/`pp2048`/`tg128`, old vs new). Results: `../Aether/results/prompt-speed/p1b-kquant-host-2026-11-21.md` |
| P2 | Done (`db5f372` + `88e0d5e`): `attention_flash_gemma.comp`, one workgroup per K/V head group (all 8 query heads share the staged K/V; 256 threads, 16 values a thread), head sizes 128/256/512, window and shared-KV offsets; 30 numpy goldens; prompt batch 256 at any depth, decode keeps `parts`. Phone, matched 2.40/2.44 GHz caps, P1 → P2: 128 105.3 → 165–168, 512 104.0 → 115.6–118.8, 1024 101.4 → 113.8–117.4, 2048 88.0 → 111.1–112.7 tok/s; decode 18.7 → 18.6–19.9. Attention 512 609 → 478 ms, 2048 6470 → 4696 (4224 at 2.75 GHz). Gemma 4 PPL 24.6278 / KLD 0.33638, LFM3 27.1242 / 0.18111. The 1024 ≥ 150 checkpoint is not met (117 at 2.4 GHz); the CPU rest (48 % at 512) and the products at 2048 are the next walls (P3/P4) |
| P3 | Done: the prompt's per-layer inputs on the GPU — the table's projection as one Q8_0 product over the batch (`ple_table_to_q8_0`, separate from `ple_to_q8_0`) plus `ple_finish.comp` (shared gain's norm, table row add, 1/√2), the 1.3 GB table's rows dequantized on the CPU; decode keeps the CPU path. Phone, Gemma 4 Q4_0, matched 2.40/2.44 caps: 512 152.8 → 232.6 tok/s (+52 %), 2048 124.6 → 173.1 (+39 %); the CPU/submit "rest" 40 → 6 % of the wall at 512 and 33 → 5 % at 2048, for 57 / 230 ms of new GPU stages. Bench at 2.40: 128/512/1024/2048 275.8/229.6/197.6/173.5, decode 19.2–19.7; 1024 ≥ 150 met. Gemma 4 PPL 24.4821 / KL 0.33579 (llama.cpp Q4_0 0.33855); LFM3 unchanged |
| P4 | Done: one submission per layer still (a whole pass in one buffer trips the PC's Intel watchdog), but queued four deep without waits (`Gpu::submit_async`/`wait`, a compute→compute barrier per buffer), so the CPU records the next layer while the GPU runs this one. Gemma 4 Q4_0, one session alternated: one warm pass at 512 278.8 → 325.0 tok/s (rest 214 → 35 ms, 11.7 → 2.2 % of wall), 2048 268.8 → 305.9 (812 → 145 ms, 10.7 → 2.2 %), wall 2 % over the GPU stages; at 2.00/2.25 GHz 512 267.5 → 292.5, 2048 261.7 → 283.4. Bench (2.00): 512 265.9 → 290.1, 1024 267.6 → 288.7, 2048 257.7 → 284.1; the ≥ 300 checkpoint at 1024 holds on the 2.40 reference caps by interpolation, not measured there today (battery 58 % pinned the cap at 2.00). Decode unchanged. `vk_gemma` bit-identical 43.6921 / 0.342415; 9 GPU tests pass. P4's fusions were already in place; GeGLU + `quant_x` (~1.5 %) left. **PC 2026-11-21:** the four-deep queue read stale rows on the Intel GPU for Q4_K_M (392–8194 against 51); a submission now waits for the previous fence before it is submitted, Q4_0 stays 43.6921. P4's gain must be re-timed on the phone |
| P4b | Done: `geglu_q8.comp`, the fused GeGLU + `quant_x` for `down`'s int8 product: it writes the gated activations' codes, scale and sums, so there is no f32 row and no second dispatch. The codes are bit-identical to `geglu` then `quant_x` (PAIRS) on the 52 numpy cases and a 224-value partial tile, and `vk_gemma` Gemma 4 Q4_0 4 chunks is 43.6921 / 0.342415 / 79.608 % to the digit. It keeps the f32 output where `down` is not int8 (`Options::f32_gemm`, no int dot) and in decode. Phone to-do below (`profile_gemma_pp` 512/2048, old vs new) |
| P5 | Done (P5a `8992a93`, P5b `f04ad47`): the per-layer projection as int8 (222 → 45.6 ms at 2048), and the attention as plain products where one K/V head and fp16 (now the default; LFM3 and no-fp16 keep the one-pass shader): 2048 attention 4697 → 798 ms (5.9×) and 174 → 285 tok/s, 512 476 → 102 ms and 233 → 300 tok/s. SUB 8 no gain (4744 against 4697); f16 score sums no faster. Accuracy 4 chunks PPL 43.6921 / KLD 0.342415 against 43.6280 / 0.344709; 30 MiB of buffers at 2048, 58 at 4096. Tiles were not the problem (the products already ran at 90–99 % of the isolated shader): gate/up + down are 59 % of the 7.18 s pass at 2048 |
| P6 | P6a done (`8d01b29`, `b02646d`, `a589af4`, reviews `5a6f0bb`/`5777432`): `Backend::GpuWithCpuDecode { cores }`, `aether_open_gpu_cpu_decode`, `Aether.openGpuCpuDecode`, `--cpu-decode`; every handed-over KV row and LFM3 conv state exact, 16 decode steps follow a CPU prompt up to near-ties; uniform models and lookup/draft refused. The 2026-11-16 3× prompt slowdown was `Session::batch` still returning the GPU's 256: the later chunks went to the CPU. Fixed (`1c56478`): 84.1 → 243.6 tok/s at 2048. Phone 2026-11-21, 3 rounds, 2.00/2.25 GHz, 40–43 °C: Gemma 4 pp2048 261.8 → 252.6 (plain → CPU decode), tg128 18.8 → **35.2**, pp2048+tg128 119.2 → 164.3; LFM3 291.4 → 279.0, 32.9 → **53.1**, 181.5 → 213.3. The prompt is 3.5–4.2 % under plain GPU (the second model's 1.1 GB, not the pass); later turns prompt on the CPU |
| P7 | Measured, not shipped: a tiled flash-attention kernel (8 tokens a tile, 64-position blocks, online softmax, NEON) is correct (99 numpy cases, 3.5e-6) but slower at matched 2.00/2.25 GHz caps: Gemma 4 pp2048 80.9 → 77.7 tok/s, Qwen2.5-0.5B pp2048 448.1 → 291.0 (pp1024 617.9 → 442.6). The CPU attention is f32-compute-bound, not K/V-bandwidth-bound; `group_fixed` already reads a K row once per token for all query heads. Reverted. The next shape is `S = K·Qᵀ` / `O = P·V` as GEMMs with register blocking over query rows, or i8mm/f16 scores; section 2's ratio is open. On hold (2026-11-21, the user's call): long prompts run on the GPU now, and the CPU prompt matters only on a device without Vulkan; if resumed, the f32 GEMM shape first, i8mm/f16 scores after it under the accuracy gate |
| P8 | not started |

### Phone to-do: P1b and P4b (not run)

`old` is `4735585` (prompt-speed-2), `new` is this branch. Build both, push
the `aether` binaries as `aether-kquant-old`/`aether-kquant-new` and the
`profile_gemma_pp` examples as `aether-kquant-profile-old`/`-new` into
`/data/local/tmp/aether` (with the Q4_K_M files under `testdata/gguf/`).

```
scripts/phone_ab.py ../Aether/results/prompt-speed/p1b-kquant-gemma4-phone.txt --rounds 3 \
  --run old='./aether-kquant-old bench -m testdata/gguf/gemma-4-E2B-it-Q4_K_M.gguf -dev gpu --cores 2-7 -p 512,2048 -n 128 -r 3' \
  --run new='./aether-kquant-new bench -m testdata/gguf/gemma-4-E2B-it-Q4_K_M.gguf -dev gpu --cores 2-7 -p 512,2048 -n 128 -r 3'

scripts/phone_ab.py ../Aether/results/prompt-speed/p1b-kquant-lfm3-phone.txt --rounds 3 \
  --run old='./aether-kquant-old bench -m testdata/gguf/LFM3-1.7B-Q4_K_M.gguf -dev gpu --cores 2-7 -p 512,2048 -n 128 -r 3' \
  --run new='./aether-kquant-new bench -m testdata/gguf/LFM3-1.7B-Q4_K_M.gguf -dev gpu --cores 2-7 -p 512,2048 -n 128 -r 3'

scripts/phone_ab.py ../Aether/results/prompt-speed/p4b-fusion-phone.txt --rounds 3 \
  --run old-512='./aether-kquant-profile-old testdata/gguf/gemma-4-E2B-it-Q4_K_M.gguf 512' \
  --run new-512='./aether-kquant-profile-new testdata/gguf/gemma-4-E2B-it-Q4_K_M.gguf 512' \
  --run old-2048='./aether-kquant-profile-old testdata/gguf/gemma-4-E2B-it-Q4_K_M.gguf 2048' \
  --run new-2048='./aether-kquant-profile-new testdata/gguf/gemma-4-E2B-it-Q4_K_M.gguf 2048'
```

For the fusion alone, `aether-kquant-new` has it and `aether-kquant-old`
does not (the same two builds as above are enough for the `down` stage's
timestamps in `profile_gemma_pp`).
