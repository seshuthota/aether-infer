# Plan: LFM3-1.7B on the GPU (Vulkan) and the DSP (Hexagon)

Written 2026-11-07 from `main` at `00e6bb2` (after the `gemma4-dsp` and
`p5-serve` merges). Every engine fact below was read from the tree at that
commit; every LFM3 fact is from `plans/lfm3.md` and
`../Aether/results/phase-lfm3.md`. Numbers marked *calculated* are
arithmetic, not measurements. Implementation by seshu's agent; review by
the learning-track session at the checkpoints in section 10.

## 0. Where LFM3 stands, and what "done" means

| Backend | Today | Done when |
| --- | --- | --- |
| CPU | Verified (`phase-lfm3.md`): Q4_K_M PPL 24.8542 vs llama.cpp 24.8278, KL 0.115041 vs BF16; phone decode 45.7 tok/s vs llama.cpp 41.6 (`results/release/`, 2026-11-07) | unchanged by this plan, to the digit |
| GPU | **Refused**: `GpuModel::with` (`model/gpu.rs:528`) and `GemmaGpu::with` (`model/gpu/gemma.rs:132`): "LFM3's hybrid conv/attention stack is CPU-only" | decode and prompt pass run LFM3 (Q4_K_M, QAD-Q4_0, Q8_0); PPL / KL match the CPU's within the bounds of section 3; measured on the Adreno |
| DSP | **Refused**: `DspModel::new` (`model/dsp.rs:177`) | decode and HMX prompt run LFM3, same checks; measured on the phone |
| API / CLI / C ABI / app / `aether serve` | CPU only for LFM3 | `-dev gpu` / `-dev dsp` and `aether_open_gpu` / `aether_open_dsp` run LFM3; the app chats with it on each backend |

**Out of scope** (each a later plan if wanted):
- The few-token pass (prompt lookup) and draft models on the GPU / DSP.
  They need the conv state snapshotted and restored on the device; the
  first version runs `few = 1` as Gemma 4 does (lookup decodes plainly).
  B8 / C6 add it only if measurement says it pays.
- `GpuWithCpuPrompt` (CPU prefill, GPU decode) for LFM3. It would have to
  hand the conv state and the sliding layers' cache to the GPU. Keep it
  refused, with a clear error, as for Gemma 4.
- A sliding-window ring on the device. The device keeps a full-length
  cache and starts attention at `max(0, pos − 255)`, as Gemma 4 does.

**What to expect.** Decode reads the whole ~1.1 GB file per token. At
~55–60 GB/s that caps any backend at ~50 tok/s *calculated*, and the CPU
is already at 45.7. So GPU / DSP decode will not be much faster than the
CPU, and may be slower: Gemma 4's GPU decode was half its CPU's. The gains
to look for are prompt speed (Qwen's GPU prompt pass is about 2× its CPU
prompt) and energy per token. A slower backend, measured and explained, is
a finished result (`CLAUDE.md`: numbers are explained, not gates).

## 1. What LFM3 needs that the devices lack

From `plans/lfm3.md` section 2 and A8. Most of it Gemma 4 has already
added to both devices:

| LFM3 needs | GPU today | DSP today |
| --- | --- | --- |
| Per-layer kinds: 13 conv, 11 attention (6 full, 5 sliding) | `GemmaGpu` has per-layer shapes, no conv kind | `dsp/gemma.c` likewise |
| Head size 128, 16 q heads on 4 KV heads | `attention.comp` handles hs a multiple of 64 up to 512 (thread d sums d, d+64, …) | `gemma_attn.h` 64–512 (simulator cases to 512) |
| Sliding window 256 | yes (start position, full cache) | yes |
| QK-norm with gain, no v norm | `qkv_norm.comp` (`vnorm` flag) | `gemma.c` (`G.v_norm`) |
| RoPE: full layers θ 1e6 on the first 32 of 64 pairs, frequencies of a 128-wide head (the "zero tail"); sliding layers θ 1e4, all 64 pairs | per-token tables written by the CPU, "first `pairs` pairs" per layer | the same |
| Attention scale 1/√128 | `qkv_norm.comp`'s `qscale` (Gemma folds √hs; LFM3 passes 1) | the same |
| Sandwich norms (post-mixer, post-FFN) | `norm_add.comp`, scale 1 | `gemma.c` |
| **Output gate**: `o[head] *= sigmoid(gate_proj(xn))[head]`, before `o_proj` | **no** | **no** |
| **Gated short conv**: `in_proj` → B, C, x → `u = B⊙x` → depthwise causal conv, 7 taps over 6 saved rows + the current one → `C⊙y` → `out_proj` | **no** | **no** |
| **Conv state** (13 layers × 6 rows × 2048, 624 KB f32 *calculated*), zeroed at position 0 | **no** | **no** |
| SwiGLU FFN | `swiglu.comp` (the per-layer path uses `geglu.comp`) | model.c's HVX silu (`gemma.c` uses GELU) |
| Tied classifier, 128,000 rows, Q6_K (Q8_0 in the Q8_0 file) | any of Q4_0, Q5_0, Q8_0, Q4_K, Q6_K | the same |
| Gemma-only steps: per-layer inputs (PLE), shared KV, layer scale, soft-cap | required by `GemmaGpu::with` (`ple` is `ok_or`) | required by `gemma.c` | 

The matrices of all three official files are in formats both devices run
(read from the GGUFs 2026-11-07): Q4_K_M = Q4_K + Q6_K (`attn_v`, half
of `ffn_down`, `token_embd`), QAD-Q4_0 = Q4_0 + a Q6_K `token_embd`,
Q8_0 = Q8_0. Only `shortconv.conv` (13 × [2048 × 7]) and the norm gains
are F32, all small vectors. `attn_gate` is a [2048 → 16] matrix: 16 rows.

## 2. Design decisions

1. **Extend the per-layer path, not a third path.** `GemmaGpu` and
   `dsp/gemma.c` were split from the uniform path so that Qwen / SmolLM2
   stayed untouched; they already carry per-layer shapes, windows, norms,
   RoPE tables and every quant format. LFM3 adds two layer features
   (conv mixer, output gate) and takes away four (PLE, shared KV, layer
   scale, soft-cap). Make those four optional and add the two, behind
   per-layer and per-model flags. Renaming (`GemmaGpu` → e.g. `LayerGpu`)
   is optional and goes in its own commit if done. The uniform path
   (`GpuModel`, `dsp/model.c`) is not touched.
   **Guard:** Gemma 4's device numbers stay identical to the digit (section 3).
2. **The gate product is stacked with q / k / v.** It reads the same
   normed input, and a 16-row matrix alone is a poor fit for both devices'
   row blocking (HMX tiles are 32 rows). Stack its 16 rows after v in the
   layer's `qkv` stack. If a format needs whole tiles, pad to the next
   multiple of 32 with zero rows and ignore them. A small step applies
   `sigmoid` and the per-head multiply after attention's merge, before
   `o_proj`.
3. **The conv state lives on the device**, one buffer of 13 × 6 × 2048
   f32 (DSP: in the shared state buffer). It is zeroed when a pass starts
   at position 0, the CPU's rule (`transformer.rs` fills it at pos 0). The
   API already refuses to step LFM3 back (`Session::eval`, `can_rewind`),
   so with `few = 1` the device never needs to roll the state back.
4. **The conv step is one kernel per layer**, after `in_proj`'s product:
   for each channel, walk the batch's tokens in order (`u = B⊙x`; `y` = 7
   taps over the 6 saved `u` rows and the current one; out = `C⊙y`), then
   leave the last 6 `u` rows as the new state. Channels are independent,
   so parallelism is over channels (2048), and tokens are sequential
   within a channel. Tap order and B / C / x order follow the CPU
   (`transformer.rs` `conv_token` / `conv_batch`): `w[ch, 6]` multiplies
   the current token, and `in_proj`'s rows are B, then C, then x.
5. **RoPE tables come from the CPU per token**, as for Gemma: one table per
   distinct (head size, θ): (128, 1e6) and (128, 1e4). The full layers use
   the first 32 pairs of the (128, 1e6) table, which is exactly LFM3's zero
   tail. Take the pair count from `Config::rope(l)` (`gguf.rs` derives it
   from `rope_freqs.weight`), never hard-code 32.
6. **Memory** at a 4096-position context (*calculated*): K + V for 11
   layers × 4 KV heads × 128 = 5,632 floats each per position, 45 KB a
   position in f32, 185 MB on the GPU; half that in the DSP's f16 cache.
   The weights are ~1.1 GB (Q4_K_M), below Gemma 4's 1.6 GB, which already
   maps on both devices.
7. **HMX prompt batch on the DSP:** the widest product input is `ffn_down`'s
   7680, so `hmx_tokens(240)` = **192 tokens** *calculated*
   (`model/dsp/gemma.rs` `hmx_tokens`). `plan()` already caps by it.

## 3. How correctness is checked (external references only)

No second LFM3 implementation of our own as an oracle. The CPU path is
not the reference either: it is checked against the same external
references, and the devices are held to them.

- **numpy goldens** (`tools/gen_kernels.py`, already in `testdata/kernels/`):
  `shortconv_d{7,17,64,128,2048}_w7_t{1,3,7,16}` (batch shorter than,
  equal to and longer than the width, with the state carried), `gate_*`
  (incl. `gate_16x128`), `partial_rope_4x128_*_r32` (the zero tail, at
  positions 0 / 1 / 255 / 4000), `window_attention_128_n300_p{254..257}_w256`
  (the window edge), `attention_causal_4x{2,4}x128_*`, `qknorm`, `normadd`.
  GPU shaders run them through the host's Vulkan driver, then on the
  Adreno (subgroup 64 vs the PC's 32). HVX kernels run them on
  `hexagon-sim` (v79), then on the phone.
- **llama.cpp, same file:** `llama-perplexity` wikitext-2, 20 × 512: BF16
  23.4796, Q8_0 23.5508, Q4_K_M 24.8278, QAD-Q4_0 27.1383 (PC,
  `d02b4c0d6`).
- **KL against llama.cpp's BF16 logits.** The base file
  (`results/phase-lfm3/raw/bf16-kld-base.bin`, 1.3 GB) was generated, not
  kept: L0 regenerates it into `hostdata/lfm3/`, and writes an 8-chunk
  copy small enough to push to the phone (8 × 512 × 128,000 × 2 B ≈
  1.05 GB *calculated*; check free space first).
- **HF `transformers` logits** (`hostdata/lfm3/ref.safetensors`, the
  `lfm3_matches_transformers` reference) for a prompt longer than 256
  tokens, token by token and batched, on the PC's Vulkan.
- **Greedy text against `llama-completion`** on a few prompts. Every
  split must be a near-tie, with the logit gap recorded (as for Gemma 4).
- **Bounds:** PPL within llama.cpp's run-to-run spread (the CPU got
  0.1 %), KL within llama.cpp's error bar. A larger gap is investigated,
  not accepted.
- **Existing models unchanged on each backend, before and after every
  step, to the digit:**
  - GPU uniform path: `vk_ppl` Qwen2.5-0.5B Q4_0, 4 chunks: batch 15.8560,
    decode 15.8023 (PC).
  - GPU per-layer path: Gemma 4 Q4_0 prompt pass 24.4536 / KL 0.33855
    (phone, `phase-gemma4.md` B4).
  - DSP uniform path: `dsp_ppl` (20 × 512) SmolLM2 Q4_0 27.7234, Qwen Q4_0
    19.7275, SmolLM2 Q4_0 prefill 27.6933, SmolLM2 Q4_K_M HMX 20.6872, Qwen
    Q4_K_M HMX 16.7155 (REVIEW 3, 2026-11-06).
  - DSP per-layer path: Gemma 4 Q4_0, 1 chunk, attention from DDR 24.4392 /
    0.331835 (`phase-gemma4.md`, "DSP on the phone").
  - The host suite (`cargo test --release --workspace --features
    aether-infer/vulkan,aether-infer/hexagon -- --skip
    gemma4_matches_transformers --test-threads=1`, 198 passed at `fb8d144`)
    and clippy `-D warnings` on host and Android.

## 4. Part L0: references and baselines (PC, then the phone)

- Regenerate the BF16 KL base (20 × 512) with `llama-perplexity
  --kl-divergence-base` at `d02b4c0d6`, from `hostdata/gguf/LFM3-1.7B-BF16.gguf`;
  check it with our CPU's Q4_K_M KL, which must give 0.115041 again. Write
  the 8-chunk copy for the phone.
- **llama.cpp's OpenCL build on the phone cannot load LFM3** (checked
  2026-11-07: `llama-ocl` at `d00685831`, "failed to load model"). Rebuild
  it at `d02b4c0d6` (the CPU build's commit, which runs LFM3), with the
  same Adreno flags. If it then loads LFM3, it is the GPU speed and PPL
  reference. If not, the GPU is compared with llama.cpp's CPU, and the
  results say so. llama.cpp's Hexagon build aborts on this phone (seshu's
  decision 2026-11-07: no Hexagon comparison row), so the DSP is compared
  with both engines' CPUs.
- Record the section 3 guard numbers on the current `main` (PC and phone)
  before the first engine change.

Done when: `../Aether/results/phase-lfm3-devices.md` L0 lists the
versions, the base file's checksum and every guard number.

## 5. Part S: shared groundwork (PC)

**S1. Optional Gemma steps.** In the per-layer path's layout code (GPU
`gpu/gemma.rs`, DSP `model/dsp/gemma.rs` + `dsp/gemma.c`'s `desc`), make
PLE, shared KV, layer scale, soft-cap and GELU-vs-SwiGLU per-model or
per-layer flags, read from `Config` (`ple_dim`, `kv_source_of`,
`activation`, the soft-cap value). No LFM3 yet. Check: every Gemma 4
guard and test unchanged (PC Vulkan for the GPU; the `desc` host test and
the simulator for the DSP).

**S2. Layer kind in the layout.** Per layer: attention or conv. Conv
layers get `in_proj` (3 × 2048 rows), the taps (F32), `out_proj`, and no
cache. The conv state buffer's size and offsets come from the conv
layers' count. The gate's 16 rows go into the `qkv` stack (decision 2).
Check: the layout of all three LFM3 files builds on the PC (a pure
function, as `gemma::plan` is), with every matrix offset aligned. Gemma 4's
layout is byte-identical to before.

**S3. RoPE tables and flags for LFM3.** (128, 1e6) and (128, 1e4) tables,
`pairs` from `Config::rope(l)`, `qscale` 1, `v_norm` off. Check: the
`partial_rope_4x128_*_r32` goldens through the table path.

## 6. Part B: the GPU (Vulkan)

Branch `lfm3-devices` off `main`. Each step one commit, after its check.
B1–B6 run on the PC's Vulkan first.

**B1. `short_conv.comp`.** As in decision 4. Push constants: dim, width,
tokens, the state's offset, and whether to zero the state first
(position 0). Check: the `shortconv_*` goldens, including state carried
across two dispatches (t3 then t7) against the single t16 case where the
golden allows.

**B2. Output gate.** `sigmoid` and the per-head multiply on the merged
attention output (a small new shader, or a step in `attention_merge.comp`
behind a flag; the separate shader first, fused later if B7's profile
asks). Check: the `gate_*` goldens.

**B3. Head size 128 and the window, LFM3's shapes.** `attention.comp` /
`attention_merge.comp` at hs 128 (2 values per thread), 4 query heads per
KV head, window 256. Check: `attention_causal_4x{2,4}x128_*` and
`window_attention_128_*` (the edge at 254–257).

**B4. Decode end to end.** Lift the refusal at `gpu/gemma.rs:132` (and
route LFM3 there from `GpuNet::with`, leaving `gpu.rs:528`'s uniform-path
refusal in place). Per token: embedding row from the CPU, then per layer
`attn_norm` → mixer (conv, or qkv+gate → `qkv_norm` → attention → merge →
gate → `wo`) → `norm_add` (post-mixer) → `ffn_norm` → gate/up →
`swiglu` → down → `norm_add` (post-FFN); then `output_norm`, classifier,
argmax. Checks (PC):
- logits against HF for the >256-token prompt (`ref.safetensors`), within
  the bound the CPU's test uses;
- `vk_ppl` on LFM3 Q4_K_M, QAD-Q4_0, Q8_0 (20 × 512): PPL and KL (the L0
  base) within section 3's bounds;
- a context-2048 run, so the sliding layers drop positions;
- every guard unchanged.

**B5. Prompt pass.** `forward_batch`: products through `qx_gemm`, the conv
kernel over the batch, attention for the batch, the gate. Batch size from
`PARTS_BUDGET` as for Gemma. Checks: the prompt pass's PPL equals the
decode step's (as Gemma 4's did, 24.4536 both ways); first-token logits
of a batched prompt equal token-by-token within the f32 bound.

**B6. API and CLI on the GPU.** `Backend::Gpu` loads LFM3. `aether run
-dev gpu`, `aether bench -dev gpu`, `aether perplexity -dev gpu` run it.
`GpuWithCpuPrompt` still refuses LFM3, with a message that says so. Session
tests modelled on `gpu_generation_and_reuse`: a second turn continues the
cache (LFM3 reuses only as a continuation; a changed prefix restarts at
0, which zeroes the conv state). The thinking filter (`<think>`) works on
GPU output (`api.rs`'s filter is in the shared generate path; confirm with
a test).

**B7. On the phone (Adreno 830).** Everything of B1–B6 on the device:
goldens, `vk_ppl` with KL against the 8-chunk base, context 2048, greedy
text vs `llama-completion`, the guards. Then speed with `bench/compare.sh`
(`AETHER_ARGS="-dev gpu"`, against L0's OpenCL build if it loads LFM3,
else llama.cpp's CPU, labelled as such), two rounds, cooled below 45 °C.
Also peak PSS, and a `vk_*`-style profile of where the decode step goes.
Write `phase-lfm3-devices.md` part B with the numbers and their
explanation against the bandwidth ceiling.

**B8. (Only if B7's numbers make lookup look worthwhile.)** The few-token
pass for LFM3: conv-state snapshots on the device (`MAX_DRAFT + 1` slots
per conv layer, as the CPU's `conv_snap`) and a restore after rejected
drafts. Check: greedy text with lookup equals without.

## 7. Part C: the DSP (Hexagon)

On the same branch, after B4 (C reuses S1–S3; it does not wait for B7).

**C1. `desc` and the pass.** `dsp/gemma.c` gets the layer kind, the gate
rows and SwiGLU per S1 / S2. Check: the `desc` order host test, the
layout of all three files on the PC, Gemma 4's guard unchanged on the
phone (and SmolLM2 / Qwen through `dsp_ppl`, since the shared
`aether_dsp.so` is rebuilt).

**C2. HVX kernels on the simulator.** Short conv (decision 4, f32 on HVX;
the state in the shared state buffer) and the gate (sigmoid on the HVX
`exp` already used by SwiGLU, × per head). Check: `shortconv_*` and
`gate_*` on `hexagon-sim`, like `sim_gemma_attention_matches_numpy`.
Attention at hs 128 with window 256 is already covered by that test's
`window_attention_128_*` cases; confirm they run, both from DDR and by
VTCM blocks.

**C3. Decode end to end on the phone.** Lift the refusal at
`model/dsp.rs:177`. Checks: `dsp_ppl` on LFM3 Q4_K_M, QAD-Q4_0 and Q8_0,
PPL and KL against the 8-chunk base, `AETHER_DSP_STREAM=0` first (one
chunk, the DDR reference; Gemma's hang risk), then the stream; context
2048; greedy text; every guard. Peak PSS.

**C3 status (2026-11-07): done.** The one-token gap (streamed 10.9642,
DDR 16.6889 against the HMX prompt pass's 10.3570) was a race, not the
Q8_0 activations: `gate_heads_hvx` ran under `ROWS` on all 16 heads right
after `attend_all`, without a barrier, while other threads were still
writing their heads and quantizing them for `wo`. Each thread now gates
its own heads (`840f12c`). Phone, after the fix: chunk 1 streamed
10.3672, DDR 10.4069; `dsp_ppl` 20 × 512 decode Q4_K_M 24.8266
(llama.cpp 24.8278), QAD-Q4_0 27.1670 (27.1383), Q8_0 23.5837 (23.5508);
8 chunks with the KL base 18.3469 / KL 0.093721 (GPU 18.3443 / 0.092680);
context 2048, 1 chunk, 13.7980, and 13.8022 through the HMX prompt pass
(2026-11-07; our CPU with the same Q8_0 activations 13.7917, llama.cpp
13.9561);
Gemma 4 DSP guards unchanged (24.6625 / 0.332917 streamed, 24.4392 /
0.331835 DDR); decode 26 tok/s, unchanged. Numbers are in
`../Aether/results/phase-lfm3-devices.md`.

**C4. HMX prefill.** Batch ≤ 192 (decision 7). Checks: prefill logits
equal the decode step's (the `hmx_prefill` tests' pattern), and `dsp_ppl`
through the prefill equal to decode's within the f16 bound.

**C5. API and CLI on the DSP**, as B6 (`Backend::Dsp`, `-dev dsp`), plus a
reuse test on another thread as `dsp_reuse_across_threads`.

**C6. (Only if measured worth it.)** Few-token pass with conv snapshots,
as B8.

**C7. Speed on the phone**: decode at depth 0 / 512 / 2048 and prompt at
32 / 64 / 128 / 192, two rounds, against our CPU and llama.cpp's CPU (no
llama.cpp DSP row). Profile by stage (`m.stages()`), as Gemma's C7 did
(there the classifier was 22 % of decode; LFM3's classifier is 128,000
rows, so check it again).

## 8. Part D: C ABI, app, server, docs

- `aether_open_gpu` / `aether_open_dsp` accept LFM3; the C ABI tests cover
  it on the PC (GPU) and the phone (DSP). The app chats a few turns with
  LFM3 on CPU / GPU / DSP, thinking hidden, PSS recorded.
- `aether serve -dev gpu` / `-dev dsp` with LFM3: `tools/serve_check.py`
  against llama-server on the phone, 0 failures.
- `docs/backends.md` (drop "not LFM3" from the GPU and DSP rows), README
  ("What is verified" and the measured section), CHANGELOG.
- `../Aether/results/phase-lfm3-devices.md` complete; the learning repo's
  site gets a page on the conv layer on devices later (learning track).

## 9. Risks

1. **The 16-row gate in the device layouts.** Decision 2 stacks and pads
   it. If a format's repack needs whole 32-row tiles, padding costs
   nothing measurable but must be zero-filled and skipped.
2. **The conv kernel is sequential over tokens.** For a 192-token prompt
   that is 192 dependent steps per channel. With 2048 channels that is
   still cheap next to the products (*calculated* ~2048 × 192 × 7 MACs ≈
   2.8 M per layer), but measure it in B7 / C7 before optimizing.
3. **Rebuilding llama.cpp's OpenCL build may not help** (its Adreno path
   may not support LFM3's ops at that commit). Then the GPU has no
   llama.cpp GPU reference, as for Gemma 4; say so in the results.
4. **Touching the per-layer path can move Gemma 4's numbers.** S1 lands
   alone, with every Gemma guard rerun on the phone, before any LFM3 code.
5. **Device decode slower than the CPU** (section 0). Not a failure; it is
   measured, explained against bandwidth, and the docs say which backend
   to use for LFM3.
6. **Thermals:** a 1.1 GB model heats the phone; every timed run cools
   below 45 °C first and records the conditions (`compare.sh` does).

## 10. Order, branches, review

- Branch `lfm3-devices` off `main`, one commit per step with its check in
  the message. No `git push` and no merge without seshu's go. Phone runs
  take `/tmp/aether-phone.lock` (`scripts/adb-run.sh` does). PC memory:
  the suite with `--test-threads=1`, and never two LFM3 BF16 / Gemma BF16
  jobs at once.
- House rules (`CLAUDE.md`): code from scratch (no code copied from
  llama.cpp or any engine), rustfmt, clippy `-D warnings`, comments in the
  surrounding style, no second implementation as a test oracle.
- **Review checkpoints** (the learning-track session reviews, read-only):
  - **REVIEW A** after L0 and S1–S3: the guards, the optional-step flags,
    the layouts.
  - **REVIEW B** after B5 (PC) and again after B7 (phone).
  - **REVIEW C** after C4 (phone).
  - **REVIEW D** before the merge: D, the docs against the results, and
    the full guard list.
- Merge per backend once its phone steps pass (B after B7, C after C5),
  with seshu's go.

| Step | Needs the phone | Rough size |
| --- | --- | --- |
| L0 | yes (OpenCL rebuild, guard numbers) | small |
| S1–S3 | no (Gemma guard on the phone after S1) | small–medium |
| B1–B3 | PC, then the phone in B7 | small each |
| B4–B5 | PC | medium |
| B6 | PC | small |
| B7 | yes | one session |
| C1 | simulator + phone guard | medium |
| C2 | simulator | small |
| C3–C4 | yes | medium–large (the biggest part) |
| C5, C7 | yes | small |
| D | yes | small |

## 11. References

- `plans/lfm3.md` (the architecture; section 2 is the definition used here),
  `plans/gemma4-close.md` (how the per-layer device paths were built),
  `docs/benchmarks.md` (the comparison method).
- `../Aether/results/phase-lfm3.md` (CPU accuracy and speed),
  `phase-gemma4.md` (the device paths' checks), `results/release/` (the
  2026-11-07 matrix and the LFM3 re-run).
- Code: `model/transformer.rs` (`conv_token`, `conv_batch`, `restore_conv`,
  the gate), `model/config.rs` (`LayerKind`, `rope`), `model/gpu/gemma.rs`,
  `model/dsp/gemma.rs`, `dsp/gemma.c`, `shaders/{attention,attention_merge,
  qkv_norm,norm_add,swiglu}.comp`, `kernels/hexagon.rs` (simulator tests).
