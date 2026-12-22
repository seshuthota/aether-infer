# LFM3-1.7B with the DFlash2 drafter, on the NPU

Status: **S1 to S5 done** (2026-12-22), on branch `lfm3-dflash2`, worktree `../aether-infer-dflash`. The user chose to build the DSP drafter alone first and go on to the tree (S6) only if a draft takes about 14 ms or less. It takes 10.7.

| step | what | status |
| --- | --- | --- |
| S1 | Can HMX check ~35 tokens for about the price of one? | done: 37.9 ms for all of LFM3's products at 35 tokens (random Q4_0 weights), 332 ms before at 32; same bits |
| S2 | The real LFM3 pass on that kernel, every format of the file | done: **35 tokens in 54-57 ms** on QAD-Q4_0, every row's logits (limit 80; 32 tokens were 329 ms); Q4_K_M 100 ms (362). PPL and Gemma 4's guard hold. Q6_K keeps its f32 product: rounding the scale to fp16 first failed the DSP-to-CPU test (`../Aether/results/lfm3-dflash2/s2-summary.md`) |
| S3 | Conv state and cache rollback on the DSP; hidden states out | done: a pass keeps its conv rows and the next one starts from the right six (`PASS_FROM`, `DspModel::roll_back`), no extra call or copy; bit for bit what a model that never saw the rejected tokens gives, also across position 256; the five hidden states in `DspModel::features`. 57.9 ms at 35 tokens (57.4 without) |
| S4 | The drafter, on the CPU path, against its authors' model and llama.cpp | done (PC). Authors' PyTorch model in float32: layers within 3.5e-6, the same drafts, the same accepted length in all 21 passes of three prompts. llama.cpp, QAD-Q4_0 with the Q4_0 drafter: the same in 50 of 52 passes (`../Aether/results/lfm3-dflash2/s4/`) |
| S5 | The drafter on the DSP; chain drafting end to end | **done, the 14 ms gate is met**: a draft takes 10.7 ms of wall time (9.9 on the DSP), flat in the context up to 1,000 tokens; a check of 16 tokens 49 (short contexts). math 114 tok/s, code 73, explain 59, story 55, chat 50; plain CPU decode about 53 cold. Prose stays under 1.3x, as expected of a chain. Energy on prose is plain CPU decode's within the method's 10% (120-130 mJ a token against 121-122), sustained over 4.5 minutes 37-40 tok/s against 32-37, both throttled (`../Aether/results/lfm3-dflash2/s5b-summary.md`) |
| S6 | Tree checking | **next** (the gate is met). Simulated (`../Aether/results/lfm3-dflash2/tree/summary.md`): a tree of 16 is the size to build; prose 3.6-3.8 tokens a cycle. With 17 ms assumed besides the check that was 56-59 tok/s on prose; S5 measured about 13 (the draft, and what the check costs outside the DSP). The cost of the ancestor mask and the gathered conv rows is not known |
| S7 | API, CLI, C ABI; energy; defaults | not started |

## 1. Why

DFlash2 drafts a block of 15 tokens in one pass of a small model and the target checks them in one pass. Liquid AI
released drafters for LFM3-1.7B and LFM3-VL-2B on 2026-12-21 and reports, on a Galaxy S26 Ultra (Snapdragon 8 Elite
Gen 5, everything on the NPU, a tree of 34), 178 tok/s against 40 without a drafter, at 5.37 tokens a pass with the
model card's sampling. Our phone is one generation older (v79 against v81) and their number is not ours to assume.

Our LFM3 decode: CPU 45.7 tok/s (Q4_K_M), 53.1 (QAD-Q4_0, after a GPU prompt); DSP 34.8 (QAD-Q4_0). Drafting pays only
if a cycle (draft + check) stays well under 5.37 / 53.1 = **101 ms** (calculated).

On the CPU a check pass costs too much per extra row (`plans/few-row-decode.md`: C(4) 1.64 at best, Gemma 4), so
this plan is NPU only.

The files: `LiquidAI/LFM3-1.7B-DFlash2-GGUF`, Q4_0 232 MB. 5 attention layers (2048 wide, FFN 6144, 16 heads on 4 KV
heads of 128), 2-tap dynamic convolutions, a rank-256 selector over the top 16 candidates a position; it reads the
target's hidden states at layers 2, 6, 10, 18 and 22 and shares its embeddings and output head. Licence: LFM 1.0.

## 2. S1: what a many-token pass costs (done)

The probe is commit 84cf46c (`dsp/hmx_direct.c`, since folded into `hmx_rows`); raw output and conditions in `../Aether/results/lfm3-dflash2/`.
Products only, LFM3-1.7B's shapes, random Q4_0 blocks, 6 threads, milliseconds for the whole model:

| | 32 tokens | 35 | 64 |
| --- | --- | --- | --- |
| `hmx_rows` (l2fetch) | 332 | 292 | 299 |
| DMA into VTCM, the old expansion | 60.3 | | |
| DMA into VTCM, table-lookup expansion | **35.8** | **37.9** | **47.9** |

(The 35- and 64-token figures of `hmx_rows` are from the first run, where 32 tokens took 286.)

- The fixed cost was the weights' way in, not HMX: 32 more tokens cost about 12 ms. `hmx_rows` asks the L2 for them
  (`l2fetch`) and stops gaining at 3 workers. DMA of the raw weights into VTCM takes 18.4 ms for all of them.
- The nibble expansion as one `vlut16` takes 18.4 ms on 5 threads against 43.0.
- Every output equals `hmx_rows`' bit for bit at 1, 32, 35 and 64 tokens.
- A direct 4-bit x 8-bit HMX product (`weight.n`, `activation.ub`; both in the v79 toolchain) was the first idea. It is
  **not needed** to pass this gate, and its output scale is per row where Q4_0's is per 32 values, so it would need a
  weight format of its own. Not tried. Come back to it only if S5's cycle is bound by the expansion.

## 3. Steps

### S2. The real pass

1. `hmx_rows` itself takes the DMA route (all callers gain: LFM3, Gemma 4, Qwen, the encoders). The raw weights'
   buffers must fit beside up to 3 MB of activations; formats with bigger pieces (Q8_0, Q6_K) take smaller chunks.
2. Faster expansion for `Q6_K` (QAD-Q4_0's output layer, 128,000 rows) and `Q4_K`; Q8_0 and Q5_0 through DMA only.
3. Where the rest of a pass goes at 16, 35 and 64 tokens: attention, conv, norms, activation tiles, barriers.
   For checking, the output layer runs for every row.

**Done when** a 35-token pass on QAD-Q4_0 with every row's logits is timed on the phone. PPL and KL against llama.cpp
stay as they are in `phase-lfm3-devices.md` (QAD-Q4_0 27.1383, Q4_K_M 24.8278), Gemma 4's guard to the digit.
**Stop** if the pass is above 80 ms. This step is worth merging alone: it is the NPU's prompt speed.

### S3. Rollback

The conv state (13 layers x 6 rows x 2048) after k of n tokens: keep the pass's `u` rows and copy the six that end at
the last accepted token. Attention's cache rolls back by position. The five hidden states go to a shared buffer.
**Done when** a pass, a rollback to any k and the next token give the logits of plain decode within the paths' known
difference, across the sliding window's edge (255-257) too.

### S4. The drafter on the CPU

Load the GGUF (`general.architecture = dflash`), run it with the CPU kernels. References: llama.cpp
(`--spec-type draft-dflash2`, a build that has it; chain only) for drafted tokens and mean accepted length on the same
prompts; numpy goldens for the convolution and the selector. **Done when** the accepted length matches llama.cpp's with
QAD-Q4_0 as the target. Check the licence before any file of theirs goes into our releases.

### S5. The drafter on the DSP, chain

16 rows through 5 layers, then the shared output head for 15 rows (Liquid cut that head to 72k frequent tokens on the
phone; measure it full first). Speed on prose, code, math and chat, greedy and the model card's sampling, against plain
decode on the CPU and the DSP, with energy per token.
**Stop and ask** if it is below 1.3x the best plain decode on prose.

As built (`dsp/dflash.c`, `model/dsp/drafter.rs`):
- One call takes the accepted rows of the check before it as context and drafts the block; both share each layer's K/V
  product. The tapped rows and the output layer never leave the DSP. The selector's walk is the CPU's (0.2 ms).
- The output layer was half the draft (10.2 of 18.8 ms): the target's is Q6_K, 10 vectors a block. The drafter may have a
  Q4_0 copy of its first rows instead (`Head`): 4.7 ms for all 128k, 2.4 ms for the first 64k (82 MB more memory). Token ids follow
  the tokenizer's merges, so the first 64k are the frequent ones: 99% of WikiText, 94-97% of code and technical text. **Not
  checked on other languages**, which may lie mostly above them.
- Attention on HMX: 0.3 ms, flat in the context. On HVX it was 0.9 ms at 50 positions and about 18 ms more at 1,000.
- The check's argmaxes on the DSP (`DspModel::check`) save 5 ms a cycle of CPU time.
- `AETHER_DSP_LATENCY=1:100` (no deep CPU sleep during calls) saves about 1.5 ms a cycle; off by default.

### S6. The tree

The best K nodes by path probability (K from S2's cost curve), an ancestor mask in attention, and each node's last six
conv rows gathered from its own ancestors. RoPE positions are depths. Rejection sampling over the tree must keep the
target's distribution. Compare with S5 at equal settings.

### S7. Surface

`-md` / `aether_open_draft` as the MTP plan's M6 has them, off by default. LFM3-VL's drafter after the text one.

## 4. Rules

- Written from scratch from the papers, model cards and formats. llama.cpp and `lfm3-metal` are references for numbers.
- Only targeted tests; `scripts/ci-local.sh` only when the user asks. No merge or push without the user.
- Phone: screen kept awake, off the charger, `mWakefulness`, clock caps and temperature logged with every leg.
- Q4_0 first, then Q4_K_M.
