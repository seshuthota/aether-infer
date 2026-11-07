# Gemma 4 on the DSP: the checks owed on the phone

Written 2026-11-06 on branch **`gemma4-dsp`** (worktree
`../aether-infer-dsp`), with the phone unplugged. The code of
`plans/gemma4-close.md` C1, C2, C4–C6 is built and checked on the PC as
far as the PC can go; C7 is a measurement. Everything below needs the
phone. Nothing here is merged until steps 1–4 pass.

## What was built, and what the PC checked

- `dsp/gemma.c`: Gemma 4's pass on the DSP, separate from `dsp/model.c` so
  the verified uniform path (Qwen, SmolLM2) is unchanged. One function runs
  one token on HVX (decode), up to 8 on HVX (the few-token pass, C6) or up
  to 128 on HMX (a prompt, C5); the steps between the products are the same
  code. Per layer (C1): head size, q / K/V / FFN widths, window, RoPE table
  and rotated pairs, q's scale, output scale, cache offsets (layers 15–34
  point at layer 13 / 14's cache and store nothing).
- `dsp/gemma_attn.h` (C2): attention at head sizes 64–512 with the window
  as a first position, from DDR or by blocks of 256 positions (128 at head
  size 512, so a block of K and V is 256 KB either way) DMA'd into VTCM,
  partials merged. q is × √hs after its norm and RoPE, so the kernels'
  1/√hs gives Gemma's scale of 1.
- `src/model/dsp/gemma.rs`: the layout of both buffers and the `desc`.
  `DspModel::new` takes Gemma 4 now (it refused it before); the CPU writes
  per token the embedding × √dim, the per-layer inputs (`ple_inputs`) and
  one RoPE table per (head size, θ). Q4_K_M's F32 per-layer matrices go to
  Q8_0 at load, as on the GPU (S4).
- `bench/examples/dsp_gemma.rs`: greedy text, stage profile and speed, then
  PPL / KL against llama.cpp's BF16 base file through decode, `batch`
  (HMX) or `few`.

On the PC (`cargo test --features hexagon`):

- `sim_gemma_attention_matches_numpy`: the attention arithmetic on
  `hexagon-sim` (v79) against numpy, both ways of reading the f16 cache,
  head sizes 64–512, causal 8 × 1 heads, window 512 (see the results line
  at the end of this file).
- `sim_gemma_elementwise_matches_numpy` (C3, already passing): GELU,
  soft-cap, the norms, q/k/v norm + RoPE, the post-norm add.
- `model::dsp::gemma::tests`: the Rust `desc` constants equal
  `dsp/gemma.c`'s enums; the real Q4_0 and Q4_K_M files lay out with every
  matrix in a DSP format, HMX for every run, prompt batch 128, per-layer
  shapes, windows, RoPE tables and shared caches as the config says.
- The DSP library builds with `-Wall -Werror` (`--features hexagon`, for
  the host's tests and for `aarch64-linux-android`).

Not checkable on the PC: QuRT threads and barriers, DMA, VTCM, HMX,
FastRPC, and so every number below.

## Risks to watch on the first run

- **A hang.** DSP code can need a reboot. Run step 2 first with
  `AETHER_DSP_STREAM=0` (no DMA in attention) and 1 chunk.
- **HMX and Gemma's residual.** HMX rounds its inputs to fp16; the
  per-layer gate reads the raw residual (embedding × √1536 ≈ 39×), which
  could pass fp16's 65504 on some tokens. If `batch` PPL is far off decode
  while decode is right, this is the first suspect; the fix is an HVX
  product for `inp_gate` in prompts.
- **DSP heap.** Streamed attention's partials are a 4.2 MB `memalign` at
  4096 positions. If it fails, `gemma_load` still succeeds and every layer
  reads from DDR (same numbers, slower).
- **Q4_K_M's size.** Its weights buffer is 1754 MB (step 5), past what
  C0 proved could be mapped; run Q4_0 first.
- **CPU side of a prompt.** `ple_inputs` (a 27.5 MB BF16 GEMV) runs per
  token on one CPU thread; a 128-token prompt pays it 128 times. Step 5's
  prefill time shows whether it matters (plan risk 5).

## 0. Setup

```
cargo build --release --target aarch64-linux-android --features hexagon -p aether-bench --example dsp_gemma --example dsp_ppl
```

- `hostdata/gemma4/kl-base-bf16.bin` (1 GB, llama.cpp's BF16 base file)
  must be on the phone, as for B6 (`vk_gemma`).
- Check the SoC temperature before timed runs (step 6).

## 1. Existing models unchanged (gate)

`dsp/model.c` changed only by exporting `quantize_q8_0`, and the IDL grew
two methods at the end. Still, to the digit, built from `main` and from
`gemma4-dsp`:

```
cargo run --release --target aarch64-linux-android --features hexagon -p aether-bench --example dsp_ppl -- testdata/gguf/qwen2.5-0.5b-instruct-q4_0.gguf 4
cargo run --release --target aarch64-linux-android --features hexagon -p aether-bench --example dsp_ppl -- testdata/gguf/smollm2-135m-q4_k_m.gguf 4
cargo test --release --target aarch64-linux-android --features hexagon -p aether-infer --lib model::dsp
cargo test --release --target aarch64-linux-android --features hexagon -p aether-infer --lib kernels::hexagon
```

## 2. Decode accuracy, from DDR (C4)

Q4_0, decode, 1 chunk, attention from DDR:

```
AETHER_DSP_STREAM=0 cargo run --release --target aarch64-linux-android --features hexagon -p aether-bench --example dsp_gemma -- \
    testdata/gguf/gemma-4-E2B-it-Q4_0.gguf hostdata/gemma4/kl-base-bf16.bin 1 decode
```

- References (`../Aether/results/phase-gemma4.md`): the GPU's chunk 1
  24.4536 / KL 0.33855; llama.cpp CPU 24.5617 / 0.33477. The DSP rounds
  activations to Q8_0 before each product (as our CPU and llama.cpp's do)
  and keeps K/V in f16, so it should sit with those, inside llama.cpp's
  error bar. A larger gap is investigated, not accepted.
- The greedy line must read like the CPU's and the GPU's (" a young girl
  named Lily. Lily had a heart as bright as the summer sun…" on Q4_0).
- Then 4 chunks: GPU 43.6075 / 0.34282, llama.cpp 43.8254 / 0.34330,
  same top 79.9 %.
- Q4_K_M, 4 chunks: GPU 138.0871 / 0.16511.

## 3. Streamed attention, prompt pass and few-token pass (C2, C5, C6)

Same file, 1 chunk each, each against step 2's line:

| Run | Must give |
| --- | --- |
| `dsp_gemma … 1 decode` (stream on, the default) | step 2's PPL / KL within ~1e-4 (f16 block partials merged in another order) |
| `dsp_gemma … 1 few` | step 2's (or the stream run's) PPL / KL **to the digit**: the few-token pass adds the same products in the same order |
| `dsp_gemma … 1 batch` | step 2's within the GPU's prompt-pass bound: HMX rounds X and W to fp16 (Qwen's HMX PPL moved in the 3rd–4th digit) |

Chunks are 512 positions, so the stream's first block boundary (256) and
the window (512 on sliding layers, so positions 0..511 all seen) are both
crossed; the window only starts dropping positions past 512, which step 4
covers.

## 4. Past the window, and the existing DSP tests on Gemma

- `dsp_gemma MODEL window testdata/wikitext/wikitext-2-raw/wiki.test.raw`:
  the logits at 12 positions of 640 tokens (0 … 639, around the window's
  512) from decode from DDR, decode streamed, the few-token pass and the
  HMX prompt pass, each against the CPU path. Expect the GPU's picture
  (`../Aether/results/phase-gemma4.md`, "Past the window": 1.1–2.7e-2
  against the CPU, flat across 512, same top token at all 12). A window
  off by one, or a shared layer on the wrong cache, is a jump from 512 on.
- Greedy text: the 4 prompts of
  `../Aether/results/phase-gemma4/raw/greedy-Q4_0-pc.txt` through
  `aether run -m testdata/gguf/gemma-4-E2B-it-Q4_0.gguf -dev dsp --temp 0`
  (prompt by HMX, then decode), against llama.cpp's text there. A split
  must be a near-tie (check the logit gap, as the PC file does).
- Lookup (`--lookup 4`) on the code prompt: the greedy text must equal
  plain decoding's (C6).

## 5. Memory

PSS of `dsp_gemma` while decoding. `gemma4_layout` prints the buffers:
weights 1543 MB for Q4_0 and **1754 MB for Q4_K_M**, state 104 MB at
4096 positions (K/V 76 MB; logits 8 MB without all-logits, more with).
C0 mapped 1.6 GB + 192 MB at once, so Q4_0 is inside what was proven
and Q4_K_M is ~150 MB past it: if Q4_K_M's `DspModel::new` fails to map,
that is the cause, not the code.

## 6. Speed against llama.cpp (C7)

Cooled, caps recorded, alternated, two rounds, as B7. llama.cpp's Hexagon
build on the phone cannot load Gemma 4 (S0, 2026-11-05), so the reference
is llama.cpp's CPU (`llama-bench`, the step 8 numbers: decode 36.4 tok/s,
prompt 124–157 tok/s on our CPU path) and our own CPU / GPU.
  (Correction after the run: those are *our* CPU's numbers; llama.cpp's
  CPU gave 29.4 decode, 87.6–92.8 prompt.)

- Decode tg64 at depth 0 and 512 (`dsp_gemma`'s speed line; for depth,
  `dsp_ppl MODEL depth 0,512,2048` works on Gemma too).
- Prompt pp64 / 128: time `prefill` (`dsp_ppl MODEL 1 512 6 1f 128`
  prints prefill tok/s for 32..128 tokens).
- The stage profile: if barriers dominate (13 a layer), or the per-layer
  stages, that orders the optimisations; if `ple_inputs` on the CPU shows
  as a gap between DSP time and wall time, that is plan risk 5.
- **C6's decision:** `dsp_ppl MODEL 1 512 6 1f 1 few` prints the few-token
  pass's cost for 1–8 tokens against a decode step. Lookup stays opt-in
  (`--lookup`) for Gemma unless that shows a gain.

## 7. Record

- `../Aether/results/phase-gemma4.md`: a DSP phone section (steps 1–6).
- `plans/gemma4-close.md` status table: C1, C2, C4–C7.
- Then merge `gemma4-dsp` into `main` (after the `aether serve` branch, or
  before; they share no files except possibly `CHANGELOG.md`).

## Results on the PC (2026-11-06)

- `sim_gemma_attention_matches_numpy`: 78 cases (16 windowed, 10 at head
  size 256 / 512), each from DDR and by blocks of 64 and 256 (128 at
  head size 512): worst 3.87e-4 of max |v|, bound 1.95e-3 (4 f16 ulps).
  Contexts past 1100 positions are left to the phone (step 4).
- `gemma4_layout`: Q4_0 weights 1543 MB, Q4_K_M 1754 MB, state 104 MB
  at 4096 positions.

## Results on the phone (2026-11-06)

All steps passed; the numbers and their reading are in
`../Aether/results/phase-gemma4.md`, "DSP on the phone", raw files in
`../Aether/results/phase-gemma4/raw/dsp/`. In short: existing models to
the digit; Q4_0 24.4392 / KL 0.3318 (DDR), 43.7280 / 0.3430 over 4
chunks; Q4_K_M 139.33 / 0.1711; few-token pass = decode to the digit;
HMX 24.4521 / 0.3387; the window check flat; greedy splits at measured
near-ties (`dsp_gemma … split`); peak PSS 2.05 GB; decode 24.1–24.9 tok/s,
prompt 193 tok/s at 128. Streamed vs DDR moved chunk 1's PPL by 0.9 %
(summation order through Q8_0), not the 1e-4 guessed in step 3.
