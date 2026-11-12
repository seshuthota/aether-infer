# Plan: more text architectures, speech in (STT), speech out (TTS), and whether MoE now

Written 2026-11-09 on `decision-vision` at `8dbd10b`, after seshu asked for
more architecture families and for TTS / STT models. It follows
`plans/new-architectures.md` (decision models, image input), whose Part D
(Llama 3.2) moves here as Part D.

Updated 2026-11-10: Part D's D0–D4 are done (branch `arch-table-llama`, from
`fdb7b38`), measured on the PC and the phone; D5 (Qwen3 dense 0.6B / 1.7B),
D6 (Qwen3.5-2B) and Part E's E0–E2 with half of E3 (Gemma 3 270M / 1B's
perplexity and KL against llama.cpp, on the CPU) are done on branch
`qwen3-gemma3`, merged as `98ed836`. Sections 1 and 2 record them in
detail.

Updated 2026-11-11 (later): Part F's F0–F5 are done on branch
`whisper-stt` (Whisper tiny and base against transformers, through the API,
CLI, C ABI, server and AAR; section 3.3), last commit `73dc024`, not pushed
or merged. Section 3.4's step 1 (F-speed) and step 4 (small) are now done
too (`f82857f` and the small commit after it), and step 2 (the phone) is
done: the suite, the AAR's `Transcriber` and the tiny/base/small timings;
so is step 3 (F7 against whisper.cpp: encoder ~2× faster, decoder slower
per token). Step 4 (small) was done earlier, and step 5 merged the branch
into `main` (PR #3, `de73cd3`). F6 is done for Moonshine Streaming tiny
and small (3.3): frontend, encoder, adapter, decoder, greedy decoding,
streaming prefixes and the API, with a windowed incremental encoder; the
decoder still re-runs the prefix per push. Part G has not started.

Updated 2026-11-11: the phone rows for D5 and E3 are measured (the whole
phone suite passes after three test fixes, `503ec46`; perplexity / KL and
`llama-bench` in the journal repository's `results/phase-qwen3-gemma3-phone.md`).
Gemma 3 runs on the Adreno and the Hexagon; Qwen3 runs on neither (E3 and D5
below).

Model facts below come from web searches on 2026-11-09 (model cards, vendor
blogs, roundups); the ones marked *unverified* rest on one secondary source.
Every fetch step (`x0`) starts by reading the checkpoint's own `config.json`,
model card and license, and corrects this file where they differ. Sizes are
relative (S / M / L), not days.

## Progress

| Step | State |
| --- | --- |
| D0 | done |
| D1 | done |
| D2 | done, except a >8192-position run on the GPU and the DSP, and the 3B on the GPU |
| D3 | done |
| D4 | done, except the 3B on the GPU; the phone suite passes |
| D5 | done on the CPU, PC and phone (PPL, KL, `llama-bench`); **Qwen3 on the GPU and the DSP owed** (see D5) |
| D6 | done on the CPU; the Q8_0 PPL / KL row and phone speed owed |
| E0, E1, E2 | done |
| E3 | done for 270M and 1B on the CPU, the Adreno and the Hexagon; the 4B owed |
| F0–F4 | done on the CPU for Whisper tiny, base and small (small's reduced dump is host-only; 3.3) |
| F5 | done: API (`Transcriber`), CLI (`aether transcribe`), C ABI (`aether_transcribe`), server (`--whisper`, `/v1/audio/*`), AAR (`dev.aether.Transcriber`). Owed: the AAR and the phone suite run on the phone (no phone connected 2026-11-11) |
| F-speed | done on the PC: base's encoder ~0.6 s and a whole 11 s transcription 0.71–0.79 s at 8 threads (was 6.2–6.6 s); decoder ~9.6 ms/token (3.3) |
| F7 | done on the phone against whisper.cpp: encoder ~2× faster, decoder 1.8–2.8× slower per token; same text on the five clips (3.3) |
| F6 | done for tiny (CPU, PC and phone) and small (CPU, PC): frontend, windowed encoder, adapter, RoPE decoder, greedy, streaming prefixes and the API (3.3); the stream re-encodes only a receptive-field window, though the decoder still re-runs per push |
| G0 | done: Qwen3-TTS-12Hz-0.6B-CustomVoice fetched, the reference read (G0 below), greedy goldens for four cases |
| G1–G4 | done on the CPU (PC): talker, code predictor, codec decoder and sampled, streamed generation, against `qwen_tts` (G1–G5 below) |
| G5 | done: API (`Synthesizer`), CLI (`aether speak`), C ABI (`aether_speak`), server (`--tts`, `/v1/audio/speech`), AAR (`dev.aether.Synthesizer`). Owed: the AAR test on the phone (no phone connected 2026-11-12) |
| G6 | Q8_0, Q5_0, Q4_0 and Q4_K_M (with an importance matrix) done and checked on the PC (G6 below); the phone's real-time factor, first-audio latency and energy owed (no phone 2026-11-12) |
| H, I | planned |

Part D's numbers, the files it touched and its findings are in section 1;
the raw runs, tables and conditions are in the journal repository's
`results/phase-llama32.md` (with `phase-llama32-phone/` and
`phase-llama32-phone-3b/`).

## 0. What the engine runs today, and the rule for adding a family

Families: `llama` (llama2.c, SmolLM2, Llama 3.2 1B / 3B), `qwen2`
(Qwen2.5), `qwen35` (Intern-Decision, text + image), `gemma4` (E2B),
`lfm3` (LFM3-1.7B). CPU, Vulkan and Hexagon for all but `lfm3` (CPU;
`plans/lfm3-devices.md`), `qwen35` (CPU) and Llama 3.2's 3B (CPU and DSP
only: the GPU's attention shaders take heads up to 64 elements, Part D).

A family is worth adding when it unlocks many fine-tunes or a new capability,
and costs little beyond what we have. Each one is checked the same way as
before: HF `transformers` (or the model's own reference code) for every layer
and the logits, llama.cpp for PPL / KL and quantization, and speed on the
phone against the matching llama.cpp / whisper.cpp tool. CPU first; the GPU
and the NPU come per family once the CPU numbers say the family is used.

## 1. Part D — the architecture table, then Llama 3.2 and Qwen3 (text) — S each

`gguf.rs` chose behaviour with per-family booleans (`lfm3`, `gemma4`,
`qwen35`), and five more families would have made that unreadable. D0
replaced them with one `Arch` description per family, read once at load:
norm placement, Q/K and V norms, RoPE layout, sliding-window pattern, layer
kinds, gates, activation, embedding scale. QKV biases and tied embeddings
stay properties of the file (which tensors it has), and RoPE scaling is
read from the file into `Config.rope_freqs`. The forward code
stays hand-written per family; only the plumbing is a table. D0–D4 are
done, D5 done (D6 next) — the records are below the table.

| Step | Work | Check | State |
| --- | --- | --- | --- |
| D0 | `Arch` table in `model/config.rs`, `gguf.rs` / `hf.rs` fill it; no behaviour change | the whole suite unchanged, bit for bit (logit goldens of every family) | done |
| D1 | Fetch `unsloth/Llama-3.2-1B-Instruct` (ungated copy), HF + GGUF | goldens | done |
| D2 | `llama3` RoPE frequency scaling (GGUF `rope_freqs`, HF `rope_scaling`): CPU, Vulkan, Hexagon | logits against HF below and above 8192 positions | CPU done; GPU / DSP carry it, PPL matches, no >8192 run on either yet |
| D3 | Llama 3 pre-tokenizer (`llama-bpe`) and chat template | tokenizer corpus against HF `tokenizers` | done |
| D4 | 1B then 3B on the three backends | PPL / KL against llama.cpp; `llama-bench` on the phone | 1B on all three; 3B on CPU and DSP; the 3B on the GPU waits for a wider-head shader |
| D5 | Qwen3 dense (0.6B, 1.7B, 4B): Qwen2 without QKV bias, plus an RMSNorm per head on Q and K; thinking-mode chat template | every layer against transformers, PPL / KL against llama.cpp | 0.6B and 1.7B done on the CPU (PC and phone); not on the GPU / DSP (their paths need Gemma's sandwich norms); 4B not fetched |
| D6 | Check whether the Qwen3.5 chat models (2B, 4B) load as they are on our `qwen35` path | logits against transformers | 2B loads unchanged (seen below); 4B not attempted (memory, and 32 v heads over 16) |
| **CHECKPOINT D** | | | |

### D as done (2026-11-10, branch `arch-table-llama`, from `fdb7b38`)

**What changed, by file.**

- `model/config.rs`: `Arch` (a family's fixed facts: its GGUF RoPE layout,
  where `pairs` comes from — `Full`, `rope_freqs`' finite entries, or
  `rope.dimension_count` — layer plan, sliding-window flag, shared KV,
  norm placement and the GGUF names of the norms, output gate, interleaved
  Q gate, M-RoPE, logit soft-capping, per-layer embeddings, activation,
  embedding scale, attention scale, and whether an HF checkpoint loads) and
  `Family`; five entries, `llama` / `qwen2` / `qwen35` / `gemma4` / `lfm3`.
  `Config` gained one field, `rope_freqs` (empty when a file has none).
- `model/gguf.rs`: one lookup by `general.architecture`, then every number
  and tensor from the entry; `rope_freqs.weight` widened into
  `Config.rope_freqs` when its length is `head_dim / 2` (the `1e30`
  "do not rotate" sentinel read as 1); `rope.scaling.type` other than
  `none` / `llama3` is an error; the tokenizer's `tokenizer.ggml.pre`
  selects `llama-bpe`.
- `model/hf.rs`: the same table by `model_type`; `rope_scaling` of type
  `llama3` (factor, original context, low / high frequency factors) becomes
  the per-pair divisors llama.cpp's converter would bake into a GGUF.
- `kernels/scalar.rs`, `kernels/mod.rs`: `rotations_div` and the
  `*_div` RoPE variants — pair `i` turns by
  `pos · θ^(-2i/d) / div[i]`; the plain functions stay for the kernel
  tests and for `HalvesPrefix` (Qwen3.5's partial RoPE, whose pairs carry
  no divisors).
- `model/transformer.rs`, `model/gpu.rs`, `model/gpu/gemma.rs`,
  `model/dsp.rs`: every rotation table (CPU per token and batched, the
  GPU's push constants, the DSP's, Gemma's per-layer kinds) divides by
  `c.rope_freqs`; an unscaled model's divisors are 1, so its arithmetic is
  bit-identical to before.
- `tokenizer/bytelevel.rs`: `llama-bpe` — the GPT2-family pre-tokenizer
  regex with contractions and `\p{N}{1,3}`, byte-level, merges over
  single-byte pieces; `add_special` puts the tokenizer's BOS first; decode
  drops a leading BOS.
- `session.rs`: `chunk_bos` returns the tokenizer's BOS, so
  `aether perplexity` writes a BOS at the first token of every chunk, as
  `llama-perplexity` does for a model whose vocabulary adds one. Without
  it the 1B's chunks differ from llama.cpp's by one token each and the
  perplexities do not line up.
- `chat.rs`: Llama 3's template (the "Cutting Knowledge Date" header with
  the model's fallback date, `<|eot_id|>` turns, an open assistant turn),
  reached from the GGUF's `chat_template`.
- `tools/hf_dump_llama3.py` (new): transformers on the CPU saves every
  layer's residual at 22 positions, all 128 256 logits there, 16 greedy
  tokens, the tokenizer corpus, and an 8448-token prompt's logits at
  positions 0, 1, 8000, 8191, 8192, 8193, 8400, 8447; `f16` rounds the
  matrices first, for the f16 GGUF's reference. `tools/fetch_models.sh`
  grows the `llama32` target.
- `README.md`, `CHANGELOG.md`, `docs/architecture.md` (the table),
  `docs/benchmarks.md` (the phone's PMIC thermal zone and how to name the
  CPU zones in `TEMP_CMD`).

**Checks.**

Logits against transformers (`transformers` 5.22.1, torch 2.15.0, CPU; measured 2026-11-10, release build):

| Check | Worst relative error | Bound |
| --- | --- | --- |
| f32 HF checkpoint: 22 positions, every layer's residual, 128k logits, 16 greedy tokens | layers 9.0e-5, logits 6.7e-6 | 1e-3 |
| f16 GGUF (our `convert_hf_to_gguf.py --outtype f16`) vs torch f16 | 5.9e-6 | 1e-3 |
| Q8_0 GGUF (unsloth) vs the f32 reference, same 16 greedy tokens | 3.5e-2 | 5e-2 (8-bit weights) |
| 8448-token prompt, positions 0, 1, 8000, 8191, 8192, 8193, 8400, 8447 (release, 16 threads) | 2.9e-6 – 6.7e-6 | 1e-3 |

Perplexity and KL against llama.cpp `d02b4c0d6`, Q8_0 files,
`wiki.test.raw` (289 077 tokens), 512-token chunks, 8 threads both engines,
CPU:

| Model | Chunks | Aether PPL | llama.cpp PPL | Mean KLD | Same top p |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1B Instruct Q8_0 | 20 | **15.5982** ± 0.6362 | 15.6106 ± 0.6371 | **6.83e-4** | 98.63 % |
| 3B Instruct Q8_0 | 10 | **12.2059** ± 0.6740 | 12.1926 ± 0.6730 | **3.85e-4** | 99.02 % |

The KL is between the two engines on the same Q8 weights: it measures
arithmetic, not quantization. PPL agrees to 0.11 %.

The phone (iQOO 13), same files, 5 chunks of 512:

| Where | 1B PPL | 3B PPL |
| --- | ---: | ---: |
| Aether, CPU (6 threads) | 12.4319 | 9.3339 |
| Aether, Adreno (Vulkan) | 12.4305 | not supported (see below) |
| Aether, Hexagon (HMX) | 12.4016 | 9.3462 |
| llama.cpp, CPU (reference) | 12.4048 | 9.3437 |

Speed, `bench/compare.sh` (two rounds in opposite order, cooled to the
phone's 42 °C idle floor, screen held, 5 repetitions, `-t 6 -C 0xfc`),
medians in tok/s:

| Test | 1B llama.cpp | 1B Aether | 3B llama.cpp | 3B Aether |
| --- | ---: | ---: | ---: | ---: |
| pp64 | 353.3 | 343.7 | 131.5 | 130.7 |
| pp256 | 285.8 | 328.2 | 112.3 | 108.3 |
| pp512 | 309.3 | 285.1 | 101.2 | 88.2 |
| tg128 | 45.6 | 44.6 | 17.7 | 17.8 |
| pp64 @ d512 | 212.6 | 233.2 | 68.1 | 65.1 |
| pp256 @ d512 | 215.6 | 222.6 | 70.5 | 59.8 |
| pp512 @ d512 | 202.7 | 209.5 | 69.8 | 57.2 |
| tg128 @ d512 | 37.7 | 42.4 | 14.5 | 15.8 |

Decode is level or ahead at depth 512 (1.09–1.12×); prefill at 512 tokens
is where llama.cpp leads on these two files (0.82–0.92×). The min–max over
repetitions, the conditions and the JSON are in the results directory.

**Findings.**

- The GPU path asserts `head_size <= 64` (`GpuModel::new`): the 1B
  (head 64) runs on the Adreno, the 3B (head 128) cannot. The attention
  shaders need a layout for wider heads before the 3B is a GPU contender;
  the DSP has no such limit (the 3B ran there).
- RoPE scaling lives in `Config`, so the three backends share one source of
  truth: the GPU and DSP read the divisors into their rotation tables.
  Their PPL matches llama.cpp's on the phone; the >8192-position regime has
  only the CPU check so far.
- llama.cpp's converter writes `rope_freqs.weight` as per-pair **divisors**
  (`1.0` unscaled, `factor` at the low frequencies), with `1e30` marking
  the pairs the file does not rotate; the HF side must compute the same
  numbers from `rope_scaling` or the two paths disagree above 8192.
- Perplexity parity with `llama-perplexity` needs the BOS on the first
  token of every chunk (see `chunk_bos`), and the token stream itself
  starts with BOS for this family: both now hold.
- Wireless adb drops when the phone sleeps (the run scripts reconnect), and
  the iQOO's hottest zone at idle is the charger's
  (`pmih010x_lite_tz`, ~50 °C, against the cores' ~42): a "hottest zone
  below 40 °C" cooldown never ends. `docs/benchmarks.md` now says how to
  name the CPU zones in `TEMP_CMD`.

**Owed.**

- A wider-head attention shader (the 3B on the Adreno), then `vk_ppl` and
  the GPU decode on the 3B.
- A >8192-position run on the GPU and the DSP (same `rotations_div`; no
  run yet).
- The phone test suite (`cargo test --release --target aarch64-linux-android`)
  with `AETHER_REQUIRED_GOLDENS` naming the `llama3.2` goldens; the model
  checks above ran through the CLI on the device.

Meta has no small Llama with image input (3.2 Vision is 11B / 90B with
cross-attention), so Part D is text only.

### D5 as done (2026-11-10, branch `qwen3-gemma3`)

**What changed, by file.**

- `model/config.rs`: the `qwen3` entry — `qwen2`'s facts with `norms.qk`
  set (an RMSNorm per head on q and on k, before RoPE); the QKV biases that
  Qwen2.5 has are absent from Qwen3's files, which the loader reads from the
  tensors, so no flag for them.
- `model/hf.rs`: q/k norm tensors (`self_attn.q_norm`, `k_norm`), every
  projection sized by its layer's head width (Qwen3's q projection is
  `n_heads · head_dim` = 2048 wide over a 1024-wide residual), and sharded
  checkpoints: `model.safetensors` when there is one, else the files
  `model.safetensors.index.json`'s `weight_map` names (Qwen3-1.7B is two
  shards).
- `chat.rs`: `ChatTemplate::Qwen3` and `qwen3_messages` — no default system
  message, contents not trimmed, an assistant message's reasoning kept as a
  `<think>…</think>` block only after the last user message and only when it
  ends the conversation or carries reasoning, a bare assistant turn with
  thinking on (the model writes the opening tag itself) and an empty
  `<think>\n\n</think>\n\n` block with it off. `detect` picks it by the
  template's `enable_thinking is false` marker (Qwen3.5's default is the
  `is true` form), and `thinks_by_default` is true for it.
- `tools/hf_dump_qwen3.py` (new): transformers' `qwen3` in f32 on the CPU —
  every layer's residual, the short prompt's full logits, 16 greedy tokens,
  8 positions of a 1100-token wikitext prompt (both sides of the 256-token
  prefill chunks), and the tokenizer corpus. `tools/fetch_models.sh` grows
  the `qwen3` target (revisions pinned 2026-11-10; Apache 2.0).

**Checks.**

Logits against transformers (5.22.1, torch 2.15.0, CPU; release build):

| Check | Worst relative error | Bound |
| --- | --- | --- |
| 0.6B HF checkpoint, f32: 28 layers' residuals at 29 positions, full logits (batched and one token at a time), 1100-token prompt at 8 positions | layers 2.2e-5, logits 1.3e-5, long 5.5e-6 | 1e-3 |
| 1.7B HF checkpoint, f32, two shards: same, without the long prompt | layers 3.5e-5, logits 7.4e-6 | 1e-3 |
| 0.6B f32 GGUF (our `convert_hf_to_gguf.py`) vs the same dump | 1.3e-5 | 1e-3 |
| 0.6B Q8_0 GGUF (official) vs the f32 reference | 2.1e-2 – 9.7e-2 per position, 4.4e-1 at position 0 | 5e-1 |
| 16 greedy tokens, all four files | identical to `transformers.generate` | |
| Tokenizer corpus, 435 strings, `tokenizer.json` and the Q8_0 GGUF's | encode and decode identical to HF `tokenizers` | |
| Chat: 16 conversations, thinking off and on, text and ids | identical to `apply_chat_template` | |

Position 0's 4.4e-1 is the 8-bit weights, not the engine: after one token the
residual stream is only its embedding row (~0.02 against ~20 at later
positions), so the same weight error is amplified there. Quantizing our own
f32 conversion gave 4.1e-1 at that position (1.9e-2 – 5.9e-2 elsewhere), and
the two Q8_0 files agree with each other to 9.7e-2 (3.4e-1 at position 0).

Perplexity and KL against llama.cpp `d02b4c0d6`, official Q8_0 files,
`wiki.test.raw`, 512-token chunks, 20 chunks, 8 threads both engines, CPU:

| Model | Aether PPL | llama.cpp PPL | Mean KLD | Same top p |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B Q8_0 | **23.6809** ± 1.1261 | 23.6808 ± 1.1258 | **1.61e-3** | 97.88 % |
| Qwen3-1.7B Q8_0 | **18.1385** ± 0.9274 | 18.1337 ± 0.9273 | **1.84e-3** | 97.73 % |

The KL is between the two engines on the same Q8 bytes: it measures
arithmetic, not quantization. PPL agrees to 0.0004 % (0.6B) and 0.026 %
(1.7B).

**Findings.**

- Qwen3 dense is Qwen2 without the q/k/v biases, plus a norm per head on Q
  and K; llama.cpp's converter does not permute the Q/K rows for it, so its
  GGUF files rotate halves, as the HF checkpoint does.
- Qwen3's checkpoints ship `lm_head.weight` although `tie_word_embeddings`
  is true (its values are the embedding table's), while the GGUFs leave
  `output.weight` out; both load.
- The first position's logits are ~10–20× more sensitive to 8-bit weights
  than the rest in this family (the residual starts at the embedding's
  scale); the Q8_0 logits check says so rather than hiding it.
- `ChatTemplate::detect` needed a second Qwen marker: both Qwen3 and Qwen3.5
  write `<think>` blocks, and only their `enable_thinking` defaults differ.

**On the phone (2026-11-11).** The suite passes. 5 chunks of 512 against
llama.cpp's own logits: 0.6B 19.5405 against 19.5426 (KL 0.0016), 1.7B
15.5342 against 15.6079 (KL 0.0020). `llama-bench`, two rounds: decode
1.04× / 0.92× at depth 0 and 1.15× / 1.11× at 512; pp64 1.14× / 1.11×;
pp512 0.97× / 0.86× (head-128 attention in the prompt pass, as on the
Llama 3.2 3B).

**Owed: Qwen3 on the Adreno and the Hexagon.** The earlier note that the
per-layer paths accept these shapes was wrong once run: Q/K norms make Qwen3
non-`uniform`, so it goes to `GemmaGpu` / `dsp/gemma.c`, and both require
Gemma's post-attention and post-FFN norms (`dsp_ppl`: "layer 0 lacks a
post-norm"); the uniform paths have no Q/K norm, and the GPU's asserts
`head_size <= 64`. Either the per-layer paths make the sandwich norms
optional, or the uniform paths grow Q/K norms (and the GPU wider heads, the
same work as the Llama 3.2 3B's).
### D6 as done (2026-11-10, branch `qwen3-gemma3`)

The Qwen3.5 chat models load on the existing `qwen35` path with no engine
change: Qwen3.5-2B is 24 layers (every fourth a full attention layer, the
rest Gated DeltaNet), 8 query heads of 256 over 2 K/V heads, 16 linear heads
of 128, a 2048-wide residual, a 248320-token vocabulary and an MTP layer at
the end of `block_count` (left out, as for Intern-Decision). Checked against
transformers' f32 run (`tools/hf_dump_qwen35.py`, CPU): every layer's output
7.9e-6 relative, the logits of the 29-token prompt 3.2e-6 (batched and one
token at a time), 16 greedy tokens identical.

`tools/fetch_models.sh` grows the `qwen35chat` target (HF checkpoint
revision pinned 2026-11-10, Apache 2.0; f32 / Q8_0 GGUFs are our own
conversion). The 4B was not attempted: 32 v heads over 16 q/k heads need the
reorder the Gated DeltaNet loader refuses, and its f32 reference would need
~30 GB (checkpoint plus model) against the PC's 23.

Owed: the Q8_0 perplexity / KL row (D6's check is the logits), the phone
suite and speed rows.

## 2. Part E — Gemma 3 (270M, 1B, 4B text) — S

Close to Gemma 4 (sliding window with a 5 : 1 local / global pattern,
Q/K norms, scaled embeddings, soft-capping gone). The 270M model is the
smallest serious chat model to measure the phone's floor with.

**First, RoPE scaling per layer.** Part D keeps the scaling divisors once
per model (`Config.rope_freqs`) and every attention layer applies them.
That is right for Llama 3, wrong for Gemma 3: its 4B scales only the global
layers (`rope_scaling` linear, factor 8), the sliding ones run at their own
θ unscaled. That is E0: the divisors move into each layer's
`config::Rope` (the CPU, GPU and DSP rotation tables read them from there),
with the whole suite unchanged as the check, as for D0.

| Step | Work | Check |
| --- | --- | --- |
| E0 | The RoPE divisors move into each layer's `config::Rope` | done: the whole suite passes unchanged |
| E1 | Fetch 270M and 1B (`google/gemma-3-*-it`, or an ungated copy) | done: goldens |
| E2 | The `gemma3` entry of the table; the differences from `gemma4` (no per-layer embeddings, no KV sharing) | done on the CPU: every layer against transformers, the tokenizer and the template against HF |
| E3 | Three backends | 270M and 1B done: PPL / KL against llama.cpp on the CPU, the Adreno and the Hexagon, `llama-bench` on the phone; the 4B owed |
| **CHECKPOINT E** | | |

### E0 as done (2026-11-10, branch `qwen3-gemma3`)

**What changed.** `config::Rope` holds `freqs` — the per-pair divisors of
the rotary frequency — and `Config::rope_freqs` is gone. `Config::rope(layer)`
returns the layer's `&Rope` (a layer that does not attend, a short
convolution or Gated DeltaNet, has none: every caller is on an attention
path) and `Config::all_attention` takes the divisors and gives them to every
layer. The GGUF loader clones the file's `rope_freqs.weight` into every
attention layer, so its behaviour is unchanged; the HF loader passes the
checkpoint's `rope_scaling` divisors. The forward pass reads `rope.freqs`
(and `rope.div(j)`) instead of the model-wide vector. The GPU's uniform path
asserts that every layer's RoPE agrees — it keeps one rotation table per
token, built from layer 0 — and the GPU's and DSP's Gemma 4 planners now key
their rotation tables by (head size, θ, divisors), refusing a model whose
layers with the same head size and θ scale differently.

**Check.** The whole suite in release passes unchanged; the RoPE arithmetic
runs the same kernel on the same values, so no number moved. This is what
the 4B needs, whose global layers scale (linear, factor 8) and whose sliding
layers do not: 270M and 1B have no scaling at all (`rope_scaling: null`,
GGUF `rope_pairs: Full`), so their two bases alone would not have required
it.

### E1 and E2 as done (2026-11-10, branch `qwen3-gemma3`)

**E1, fetch.** `tools/fetch_models.sh gemma3`: unsloth's ungated copies of
`gemma-3-270m-it` and `gemma-3-1b-it` (Google's are gated; revisions pinned
2026-11-10, license Gemma Terms of Use) with tokenizer, template and config
in `testdata/models/` and the checkpoint in `hostdata/`; unsloth's official
Q8_0 GGUFs in `testdata/gguf/`; our own f32 conversions in `hostdata/gguf/`
(llama.cpp `d02b4c0d6`). 0.5 GB and 2 GB of checkpoint, 0.3 GB and 1.1 GB of
Q8_0.

**E2, the entry.** `gemma3` is `gemma4` minus the V norm, the KV sharing,
the per-layer table and the logit softcap, with `rope_pairs: Full`,
`attn_scale: None` (HF's `query_pre_attn_scalar`^-0.5 is 1/√256, the head
size) and two new `Arch` facts:

- `swa_pattern: 6` — the files carry no `attention.sliding_window_pattern`
  array, so every sixth layer (5, 11, 17, 23) sees the whole prefix, which
  is llama.cpp's `load_swa_pattern(6)` for this architecture;
- `local_rope_theta: Some(10^4)` — the sliding layers' base when a file has
  no `rope.freq_base_swa`. Unsloth's Q8_0 files leave that key out; the f32
  conversions write it. Without the fallback our local layers rotated at
  10^6 and the 270M's perplexity was 109.8 instead of 63.3 (see below).

The tokenizer is SentencePiece BPE and its GGUF carries no merge list, so
`tokenizer/spm_bpe.rs` now also accepts `tokenizer.ggml.model = llama` and
takes the merges from the scores: a pair merges when its concatenation is a
vocabulary entry, ranked by that entry's score, which is SentencePiece's
order. Two consequences worth recording:

- Gemma 3's vocabulary holds `\n` as a **user-defined** added token (107),
  so a text splits at every newline. Re-scanning the rest of the text for
  each special token made the full wikitext file take minutes; the scan now
  resumes where the text was consumed. HF `tokenizers` and llama.cpp
  (`parse_special=false` still matches user-defined tokens) agree with the
  result, string for string.
- `session::Text`'s Gemma 4 variant became `Spm { family }`, and
  `chat::gemma3_messages` renders Gemma 3's template: a system message folds
  into the first user turn (its text, an empty line, then the user text),
  `user` / `model` turns with `<start_of_turn>` / `<end_of_turn>`, contents
  trimmed, no thinking mode.

**Checks** (f32 files, CPU, release; `tools/hf_dump_gemma3.py`,
transformers 5.22.1 / torch 2.15.0):

| Check | 270M | 1B | Bound |
| --- | --- | --- | --- |
| Every layer's output, 30 positions | 4.80e-6 | 2.44e-6 | 1e-3 |
| Logits: 30 positions batched and one token at a time, and a 600-token prompt at 9 positions around the 512 window (worst of all three) | 6.12e-6 | 6.03e-6 | 1e-3 |
| 16 greedy tokens | identical to HF | identical | |
| Tokenizer corpus, 438 strings | encode and decode identical to HF `tokenizers` | same | |
| Chat, 7 conversations, thinking off/on | text and ids identical to `apply_chat_template` | same | |

**E3, perplexity and KL** against llama.cpp `d02b4c0d6`, unsloth's Q8_0
files, `wiki.test.raw`, 512-token chunks, 20 chunks, 8 threads both engines:

| Model | Aether PPL | llama.cpp PPL | Mean KLD | Same top p |
| --- | ---: | ---: | ---: | ---: |
| Gemma 3 270M Q8_0 | **63.3043** ± 3.7088 | 63.5209 ± 3.7220 | **4.46e-3** | 96.61 % |
| Gemma 3 1B Q8_0 | **31.5369** ± 1.6578 | 31.5784 ± 1.6612 | **2.59e-3** | 97.78 % |

The PPLs differ by 0.34 % and 0.13 %. On the f32 file the same 1-chunk run
agrees to 0.01 % (24.8767 against 24.8792): the f32 arithmetic is the same,
and what is left on Q8_0 is the integer-dot versus widened-f32 difference,
larger here than for Qwen3-0.6B (0.0004 %) because a 270M model at PPL 63
spreads its mass across many more plausible tokens. This check is what found
the missing `freq_base_swa` fallback: with the local layers at 10^6 the
270M measured 109.84 against llama.cpp's 25.25 on the first chunk.

**On the phone (2026-11-11), Q8_0, 5 chunks of 512** against llama.cpp's
own logits (`results/phase-qwen3-gemma3-phone.md`):

| Model | llama.cpp | CPU | Adreno | Hexagon |
| --- | ---: | ---: | ---: | ---: |
| 270M | 48.2027 | 48.3605 (KL 0.0044) | 48.0097 (KL 0.0040) | 48.0167 (KL 0.0040) |
| 1B | 25.1669 | 25.0958 (KL 0.0029) | 25.1910 (KL 0.0022) | 25.1893 (KL 0.0022) |

The GPU and DSP paths ran Gemma 3 correctly on their first run. Speed on
the CPU against `llama-bench` (two rounds): decode 1.00× at depth 0 and
0.95–0.96× at 512; prompts 0.94–2.35× (pp64 @ d512: 2.35× on the 270M, 1.69×
on the 1B).

**Owed:** the 4B (whose scaled global layers are what E0 was for; the GGUF
loader refuses "linear" scaling).

## 3. Part F — speech to text (STT) — M

### 3.1 Which models

| Model | Size | License | Notes |
| --- | --- | --- | --- |
| **Whisper** (tiny, base, small; turbo later) | 39M / 74M / 244M | MIT | encoder-decoder, log-mel input, 99 languages, the most fine-tunes; reference: transformers, speed: whisper.cpp |
| **Moonshine v2 streaming** (tiny, small, medium) | 34M / 123M / 245M | MIT (English); other languages non-commercial | sliding-window encoder made for live dictation on small devices; in transformers (`MoonshineStreamingForConditionalGeneration`), but its transformers path does not stream efficiently |
| Parakeet TDT 0.6B v3 | 0.6B | CC-BY-4.0 | very accurate, 25 European languages; FastConformer + TDT decoder, a different decoding scheme: later, if wanted |
| Gemma 4 E2B audio encoder | ~300M encoder | Gemma | we already run the LM: adds ASR and audio understanding to a model we ship, the same shape of work as Part C |

Recommendation: **Whisper first** (one encoder-decoder done well covers the
most users, and whisper.cpp gives a speed baseline as llama.cpp does for
text), **then Moonshine streaming** for live dictation, the case a phone
needs most. The Gemma 4 audio encoder is optional, after.

### 3.2 What is new

- **Audio in**: an `Audio` type in `api.rs` (mono f32 PCM, a sample rate),
  as `Image` holds pixels: the library takes samples, not files. Decoding
  WAV / FLAC and resampling to 16 kHz live in the CLI and the app (the AAR
  takes `AudioRecord`'s PCM). Goldens use 16 kHz input, so resampling is not
  part of the check.
- **Log-mel frontend**: a framed, windowed FFT written here (Whisper:
  n_fft 400, hop 160, 80 or 128 mel bins; 400 is not a power of two, so a
  mixed-radix FFT or a direct DFT), the mel filter bank and log clamp. Checked
  against the processor's `input_features` alone, as C1 was for pixels.
- **Encoder-decoder**: a conv stem and a bidirectional encoder (the vision
  encoder's attention is already bidirectional), then a decoder with
  cross-attention. The cross-attention K / V are computed once per clip and
  kept; the decoder's self-attention uses the existing KV cache.
- **Decoding rules**: Whisper's special tokens (language, task, timestamps,
  no-timestamps), the suppress lists and timestamp rules the reference
  applies; 30-second windows and how long audio is stitched.
- **API**: `Transcriber::transcribe(audio, options) -> Transcript` (text,
  segments with times, language; a handle of its own rather than
  `Model::transcribe`, see 3.3) with a streaming variant for Moonshine;
  C ABI `aether_transcribe`; `aether transcribe -m … -f clip.wav`;
  `POST /v1/audio/transcriptions` (OpenAI's shape); `Aether.transcribe` in
  the AAR.

| Step | Work | Check |
| --- | --- | --- |
| F0 | Fetch Whisper tiny, base, small (HF + whisper.cpp GGML / GGUF); a small corpus of 16 kHz clips with licenses we can commit (LibriSpeech test-clean excerpts) | goldens: `input_features`, encoder taps, decoder logits, transcripts |
| F1 | `Audio`, the log-mel frontend | features equal to the processor's to f32 rounding |
| F2 | Whisper encoder | every block against transformers |
| F3 | Decoder with cross-attention, greedy decoding with the reference's rules | logits per step; transcripts equal on the corpus |
| F4 | Long audio (windows), timestamps | segments against transformers' pipeline |
| F5 | API, C ABI, CLI, server, AAR | the same transcripts through each |
| F6 | Moonshine streaming tiny / small: its preprocessor, the sliding-window encoder, the adapter, streaming state | against transformers, chunk by chunk |
| F7 (phone) | Real-time factor and first-word latency against whisper.cpp | phone |
| **CHECKPOINT F** | | |

### 3.3 F as done (2026-11-11, branch `whisper-stt`)

**What changed, by file.**

- `tools/fetch_models.sh whisper`: `openai/whisper-{tiny,base,small}` at
  pinned revisions (MIT; tiny and base whole in `testdata/models/`, small's
  weights in `hostdata/`), and five clips in `testdata/audio/`: whisper.cpp's
  `jfk.wav` and four utterances from `Narsil/asr_dummy` (LibriSpeech
  test-clean, CC BY 4.0; the fourth is in fact Spanish), decoded to 16 kHz
  mono WAV with ffmpeg.
- `tools/hf_dump_whisper.py`: per clip (the five plus a tone, noise and
  near-silence) the processor's features, the encoder's input and every
  block, and for speech the greedy tokens (English, no timestamps), every
  decoder block and the logits teacher-forced, the detected language, the
  text and the timestamped tokens; an 86 s clip (the speech clips twice,
  1 s of silence after each) through the long-form settings, its segments
  and text with English given and detected. transformers 5.22.1 records the
  last block of either stack **after** the final LayerNorm, and the
  encoder's hidden states carry the conv stem's transposed strides (saved
  with `ascontiguousarray`, or safetensors writes them scrambled).
- `audio.rs`: `Audio`; a mixed-radix FFT (Cooley–Tukey over 4, 2, 3, 5 and
  odd primes; 400 = 4·4·5·5); Slaney's mel filter bank; `LogMel::features`
  (one window, zero-padded to 30 s as the processor's default) and
  `features_long` / `window` (the whole clip, clamped at its own maximum,
  then 3000-frame windows zero-padded in feature space).
- `model/whisper.rs`: the conv stem as a matrix product over each
  position's 3-tap windows (torch's `[out, in, 3]` weight is already the
  matrix), the pre-norm encoder, the decoder (self-attention cache,
  cross-attention K/V once per window), greedy `generate` with the
  reference's processors in its order (begin-suppress, suppress, the
  timestamp rules last, its log-prob test included), `segments` (as
  `_retrieve_segment`, including where the next window starts) and the
  long-form `transcribe` loop with generate's defaults (no temperature
  fallback, no conditioning on earlier text, the language detected once).
- `api.rs`: `Transcriber`, `TranscribeOptions`, `Transcript`,
  `TranscriptSegment`, and `Audio` re-exported. **A deviation from 3.2**:
  not `Model::transcribe` but a handle of its own, because `Model` is a text
  LM's (tokenizer, KV-cache engine, sessions, chat) and none of that
  applies; `Transcriber` keeps `Model`'s shape (cheap clone, `Send + Sync`).
- `aether-cli`: `aether transcribe` (whisper.cpp's `-m -f -l -tr -nt`,
  segment lines as whisper-cli prints them) and `wav.rs` (PCM 8–32-bit and
  float, extensible headers, channels averaged).
- `model/vision.rs`: `layer_norm` and `gelu_erf` are `pub(crate)` for the
  speech model.

**Checks** (transformers 5.22.1, torch 2.15.0, f32, CPU; release build):

| Check | Measured | Bound |
| --- | --- | --- |
| Mel filter bank against the stored matrix | 1.3e-9 (its f32 rounding) | 1e-8 |
| Features, 8 clips | ≤ 1.4e-5 absolute | 1e-4 |
| Features of the 86 s clip, 8582 frames | 1.9e-5 | 1e-4 |
| Encoder, every block, 8 clips | tiny ≤ 2.9e-5, base ≤ 2.4e-5 relative; output ≤ 1.3e-4 / 1.6e-4 | 1e-3 |
| Decoder, every block and the logits at every position, 5 clips | ≤ 2.8e-5 / 1.6e-5 relative | 1e-3 |
| Greedy tokens (no timestamps), detected language, decoded text | identical | |
| Timestamped tokens, 5 clips | identical | |
| 86 s clip: 13 segments' tokens, start, end; the text; English and detected | identical (times to 1e-6) | |
| jfk.wav through `wav.rs` | the reference's samples exactly | |

**Findings.**

- The reference's "English" transcripts of librispeech-4 were poor because
  the clip is Spanish; both models detect `es`, and transcribe it well in
  Spanish.
- Timestamped decoding gives different text from no-timestamp decoding
  (a comma on jfk.wav): the API's text is checked against the timestamped
  tokens, which is what it runs.
- Speed: on the PC, base takes ~4 s for 11 s of audio (mel 22 ms, encoder
  ~3.6 s, decoder ~25 ms a token) and small ~30 s (4 threads, beside the
  test suite). The encoder always runs the full 30 s window (1500
  positions), whatever the clip's length. F7 against whisper.cpp needs a
  faster encoder first (3.4).
- The host suite does not fit beside a Gradle and a Kotlin daemon (~7.5 GB):
  `gemma4_matches_transformers` and `lfm3_matches_transformers` were
  OOM-killed in the full run and pass alone. Run the suite with
  `--skip model::gguf::tests`, then those tests one per process, or stop
  the daemons first (`cd android && ./gradlew --stop`).
- Pre-existing, fixed on the branch: `GpuModel::with` asserted
  `head_size <= 64` and uniform RoPE, so loading Llama 3.2 3B or Qwen3 on
  the GPU panicked; it returns an error now.

The C ABI followed: `aether_transcriber_open` / `aether_transcribe` /
`aether_transcriber_close`, the transcript as `Transcript::to_json` (the
server will use the same); checked to give the Rust API's transcript and
to refuse a wrong rate, an unknown language and null pointers with
`AETHER_ERR_ARGUMENT`.

The encoder's attention became per-head matrix products (Q·Kᵀ, then S·V)
on the engine's batched f32 kernel, the NEON GEMM on the phone; every tap
is unchanged against transformers. The PC shows no gain (its batched
kernel is a scalar dot per row); the phone was not connected, so the gain
there is unmeasured.

The server followed: `aether serve --whisper DIR` with OpenAI's
`POST /v1/audio/transcriptions` and `/v1/audio/translations` (multipart,
`crates/aether-cli/src/multipart.rs`; `response_format` json, text,
verbose_json, srt, vtt; a `prompt` or a non-zero `temperature` is a 400).
Checked with curl against the CLI on jfk.wav: the same text in every
format; the Spanish clip translates.

The AAR followed: `dev.aether.Transcriber` (`open(dir, cores)`,
`transcribe(samples, rate, language, translate)` → the transcript's JSON,
`close()`) over the C calls, through `aether_jni.c`. The release AAR builds
with the class and the three JNI symbols; not run on the phone (not
connected). The host suite passes (the big GGUF tests one per process,
see above); clippy is clean on the host and `aarch64-linux-android`.

### F-speed as done (2026-11-11, branch `whisper-stt`)

**How it was measured.** `perf` is unavailable on this PC: `kernel.perf_event_paranoid`
is 4 and lowering it needs root, so `perf stat` / `perf record` refuse every
process. The attribution below is instead from temporary `Instant` marks
inside `encode` / `step` (removed before the commit), one encode per run; the
checks are the same tests as F2–F4. Conditions: i7-13620H (6 P + 4 E
cores, 16 threads), `-t 8`, while an unrelated ML training held the machine
(load average 9.8–13.1 during the runs); the numbers therefore move by
10–20 % between runs and the medians, not single runs, are the record.

**Before / after** (`aether transcribe -m testdata/models/whisper-base -f
testdata/audio/jfk.wav -t 8 -nt`, 11.0 s of audio, internal timer):

| | before | after |
| --- | ---: | ---: |
| Whole transcription | 6.22–6.64 s | **0.71–0.79 s** |
| Encoder (stage trace) | — | ~0.55–0.60 s |
| Decoder, per token | ~25 ms | **9.6 ms** (30 tokens) |

The decoder is 30 steps (prompt + 25 text tokens + `<|endoftext|>`) plus one
`detect_language` step; the cross-attention K/V is now built once, not twice.
The stage trace of one encode (a loaded run): conv1 9.4, conv2 10.2, QKV
56.0, attention 344.9 (57.5 a layer), attention-out 19, MLP up 110.5, MLP
down 65.4, norms + ranches ~10 ms. The encoder's attention is the largest
single stage; its softmax is still scalar `exp`.

**What changed, by file.**

- `kernels/x86.rs` (new): AVX2 + FMA f32 `gemv`, `gemm`/`gemm_rows` (4 weight
  rows × 2 tokens, 8 vector accumulators, a 4-row weight panel held in L1
  while the token pairs sweep it) and `attention_head` (vector dots and
  value sums). `has_avx2` detects AVX2 + FMA once. Without them the scalar
  kernels stay, so the x86 host no longer re-reads a weight matrix once per
  token on batched products.
- `kernels/mod.rs`: `matmul`, `matmul_batch`, `matmul_batch_on` and
  `attention_head` dispatch to `x86` on x86-64 (AArch64 still uses `neon`;
  `attention_group`'s non-AArch64 path now uses the dispatched head).
  Threads still split output rows, and row blocks stay whole 4-row tiles, so
  the threaded and single-threaded results are bit-identical.
- `model/whisper.rs`: `full_attention` copies each head's Q/K once (and V
  transposed) and runs S = Q·Kᵀ, a per-row softmax and S·V **per block of 128
  query rows**, with (head, block) tasks handed round-robin to the pool; a
  thread's score scratch is `128 · n` floats, not a whole 9 MB `n²` head.
  `prepare` + `generate_from` reuse one `DecoderState` when the language is
  detected, so the cross-attention K/V and the `<|startoftranscript|>` step
  are not run twice; the length limit is now counted from `state.pos`.

**Checks.** `cargo test --release -p aether-infer --lib kernels` (the
dispatched GEMV/GEMM and attention against the numpy goldens, including the
odd shapes 1×8×8, 2×3×5, 5×17×33, 7×64×100; threads bit-identical), `--lib
whisper` (7 tests) and `--lib audio` (4) all pass with the existing bounds —
the attention products are the same values in the same order (block starts
are multiples of 4), so every tap is unchanged. No weights were quantized;
there is no new numeric bound to state, and the five clips' transcripts are
still identical.

**Owed.** F7 against whisper.cpp. A vectorized softmax (`exp`) is the next
encoder win if it is wanted; it would need its own bound. Quantized Whisper
weights (Q8_0) are not done, so the batched quantized path is not involved.
The phone numbers are in the step-2 subsection below.

### Whisper small as done (3.4 step 4, 2026-11-11, branch `whisper-stt`)

`tools/hf_dump_whisper.py` grew a `reduced` mode (an optional fourth
argument): it leaves out the per-block encoder and decoder taps and keeps
the processor's features, the encoder's output, the teacher-forced logits,
the greedy and timestamped tokens, and the long-form segments — 41 tensors,
**81 MB** instead of the ~1 GB full dump. It ran on the host's six P cores
(`taskset -c 0-5`, one model job) into `hostdata/whisper-small/` (not
committed; the checkpoint is there already, tokenizer and config included).

The tests resolve small through `hostdata/` (`model_dir` / `reference`, with
`host_golden`), so they skip on the phone (`AETHER_TESTDATA` set) and on a
checkout without the dump. `check_decoder` now skips a block tap the dump
does not carry instead of unwrapping it.

Against transformers 5.22.1, torch 2.15.0, f32, CPU, release build:

| Check | Measured | Bound |
| --- | --- | --- |
| Encoder output, 8 clips (5 speech, tone, noise, near-silence) | 2.69e-5 – **9.68e-5** relative | 1e-3 |
| Decoder logits, every position, 5 clips (30, 45, 16, 27, 25 tokens) | 2.43e-6 – **5.89e-6** | 1e-3 |
| Greedy tokens (no timestamps), detected language | identical (clip 4 is `es`, as in the reference) | |
| Timestamped tokens, 5 clips | identical | |
| 84.74 s clip: 15 segments' tokens, start and end; the text; `en` and detected | identical | |

No block taps are stored for small by design, so this is the encoder's
output and the logits, not every layer.

### The phone (3.4 step 2) as done (2026-11-11, branch `whisper-stt`)

**Suite.** `cargo test --release --target aarch64-linux-android --
--test-threads=1`: the library's **203 tests pass, 0 fail, 1 ignored** in
270 s (Whisper included; small's host-only dump skips as designed). The C
ABI separately: **11 pass**, `c_abi_transcribe` among them.

**AAR.** A new instrumented test,
`android/aether/src/androidTest/java/dev/aether/TranscriberTest.kt`, reads
jfk.wav's PCM, opens the pushed checkpoint through `Transcriber.open(…,
"0-5")`, and requires the CLI's text, `language: "en"` and one segment;
it skips when `/data/local/tmp/aether/testdata` is absent. Gradle gained
`android.useAndroidX=true`, `AndroidJUnitRunner` and the `androidx.test`
runner/junit dependencies. The `.so` was rebuilt CPU-only (the transcribe
path is CPU) with `cargo build -p aether-capi` and the script's strip + JNI
link. `./gradlew :aether:connectedDebugAndroidTest`: **1 test, 0 failures,
0 skipped**, 2.47 s. The Gradle daemon was stopped afterwards.

**Timings**, `aether transcribe -f jfk.wav --cores 0-5 -t 6` and
`--cores 6-7 -t 2`, one run per configuration at the cooled floor (max CPU
zone 40–44 °C, the phone's ~42 °C idle floor; a run itself heats the cores
to 49–59 °C, so these are floor numbers and the warm sweep is ~10–20 %
slower). The phone was on **battery** for these runs, not AC: the screen-on
cap is `scaling_max_freq` 2.4 GHz on 0–5 and 2.438 GHz on 6–7, against
3.53 / 4.32 GHz on AC. Both engines in F7 ran under the same caps. 11.0 s
of audio:

| Model | 0–5 (6 threads) | 6–7 (2 threads) |
| --- | ---: | ---: |
| tiny | **0.58 s (19.1×)** | 0.77 s (14.4×) |
| base | **1.22 s (9.0×)** | 1.51 s (7.3×) |
| small | **3.73 s (2.9×)** | 4.91 s (2.2×) |

Small's checkpoint was pushed to `/data/local/tmp/aether/models/whisper-small`
(it is host-only in the repo). The six performance cores beat the two prime
cores on all three: this is compute-bound and six threads win, unlike text
decode (D/E), where the prime cores' clock does.

### F7 as done (3.4 step 3, 2026-11-11, branch `whisper-stt`)

whisper.cpp at the pinned revision in `tools/fetch_models.sh`
(`d2c6f05a…`), built for `arm64-v8a` with NDK 27.3, Release, static,
OpenMP, CPU only; its own `convert-h5-to-ggml.py` made the f16 files from
the same checkpoints. It has no CPU-affinity flag, so `taskset 3f` pinned
the process to cores 0–5; `-t 6 -l en -bs 1 -bo 1 -nf` (greedy, one beam,
no fallback, timestamps on) matches Aether's greedy decoder. Aether:
`aether transcribe … -t 6 --cores 0-5 -l en`; its encoder / cross-K/V /
step split came from a temporary public-API example (removed after), 30
fixed-token steps.

jfk.wav, 11.0 s, cores 0–5, on battery (screen-on caps 2.4 / 2.438 GHz;
see the phone subsection), started at the cooled floor:

| Model | Engine | Total | RTF | Encode | Decode |
| --- | --- | ---: | ---: | ---: | ---: |
| tiny | Aether | **0.59 s** | **18.6×** | **329.2 ms** | 5.59 ms/token |
| tiny | whisper.cpp | 0.896 s | 12.3× | 641.4 ms | **2.44 ms/token** |
| base | Aether | **1.34 s** | **8.2×** | **727.5 ms** | 11.81 ms/token |
| base | whisper.cpp | 1.825 s | 6.0× | 1431.3 ms | **4.26 ms/token** |
| small | Aether | **3.87 s** | **2.8×** | **2527.7 ms** | 27.41 ms/token |
| small | whisper.cpp | 6.594 s | 1.7× | 5631.3 ms | **15.57 ms/token** |

Aether's total is mel + encode + decode, without model load; whisper.cpp's
includes its load (~180 ms on base), mel, encode and decode over 26
tokens. **The encoder is 1.95–2.23× faster than whisper.cpp; the decoder is
1.8–2.8× slower per token**, so the decoder is now the gap (its logits GEMM
is bandwidth-bound on the 106 MB embedding table and its cross-attention
still walks a strided K/V). The five clips give identical text in both
engines (base, language auto, timestamped), including the Spanish
`librispeech-4`. Raw runs and conditions:
`../Aether/results/phase-whisper-phone.md`.

### F6 fetch as done (2026-11-11, branch `moonshine-streaming`)

`tools/fetch_models.sh moonshine`: `moonshine-ai/moonshine-streaming-tiny`
(`f8e9dfd8…`) whole in `testdata/models/` (170 MB) and small
(`2c036506…`) with its config and tokenizer in testdata but its weights
host-only (`hostdata/moonshine-streaming-small/`, 537 MB). MIT, English.
Tiny is 34M: encoder 6 × 320 (8 heads × 40), FFN 1280, GELU, sliding
windows `[(16,4), (16,4), (16,0), (16,0), (16,4), (16,4)]`; decoder 6 ×
320, 8 heads, SiLU, RoPE θ 10000 with `partial_rotary_factor` 0.8, vocab
32 768, untied embeddings, no attention bias. Small is 10 / 10 layers,
encoder 620, decoder 512.

**It is not a log-mel model.** The preprocessor is
`Wav2Vec2FeatureExtractor` with `do_normalize=false`,
`pad_to_multiple_of=80`; the model computes its own frontend from raw
samples: 80-sample frames (5 ms, 200 Hz), per-frame CMVN (mean, RMS), an
`asinh(exp(log_k) · x)` compression with a learned `log_k` (init 0.75), a
bias-free `Linear(80 → hidden)` + SiLU, then two causal `Conv1d` (k5,
stride 2) with SiLU between them, 320 → 640 → 320, giving 50 Hz encoder
frames. The encoder has **no positional embeddings**; its per-layer mask
is a left/right window `(16, right)` in encoder frames (20 ms): 320 ms of
context and 0 or 80 ms of lookahead. The adapter adds a learned position
embedding (`decoder.pos_emb`, 4096 × encoder width) to the encoder output
before cross-attention; the decoder is a standard causal RoPE
transformer.

Next: a reference dump chunk by chunk (frontend frames, encoder taps,
adapter output, logits and tokens) and then the implementation.

### F6 as done (tiny and small, 2026-11-11/12, branches `moonshine-streaming`, `moonshine-small`)

**What changed, by file.**

- `tools/hf_dump_moonshine.py` (new): the frontend's output, every encoder
  layer and the final norm, the adapter, the teacher-forced logits and
  decoder layers, the greedy tokens and text, and the 1/2/4/8 s prefixes
  (tokens and text), and an `odd`-length prefix, for four English clips.
  35 MB, 72 tensors, in
  `testdata/moonshine-streaming-tiny/`.
- `model/moonshine.rs` (new): the time-domain frontend (frame CMVN, learned
  `asinh`, bias-free linear, two causal k5/stride-2 convs with the padding
  masks), the ergodic encoder (no positions, per-layer `(left, right)`
  windows, `gamma + 1` LayerNorms, exact GELU), the adapter (learned
  positions, optional projection), and the decoder (partial adjacent-pair
  RoPE, cached causal self-attention, cross-attention over the adapter,
  gated SiLU MLP, untied `proj_out`). Also `Stream`, which accumulates
  samples and returns the tokens of the prefix.
- `tokenizer/spm_bpe.rs`: `from_hf_json`, the same BPE from a Hugging Face
  `tokenizer.json` (vocab, merge list, special tokens, byte fallback) for
  Moonshine's no-pre-tokenizer, `▁`-normalized vocabulary.
- `api.rs`: `Transcriber` now holds a `Speech` enum (`Whisper` or
  `Moonshine` with its tokenizer); `load` selects it from `config.json`'s
  `model_type`. Moonshine returns one segment over the clip and refuses a
  rate other than 16 kHz, translation, and non-`en` languages. New
  `Transcriber::stream(rate, opts)` returns a `TranscribeStream` whose
  `push(samples)` transcribes the prefix so far.

**Checks** (transformers 5.22.1, torch 2.15.0, f32, CPU; release build):

| Check | Measured | Bound |
| --- | --- | --- |
| Frontend output, encoder layers, final norm and adapter, 4 clips | ≤ **3.8e-6** relative | 1e-3 |
| Decoder layers and logits at every teacher-forced position | ≤ **2.1e-6** | 1e-3 |
| Greedy tokens, 4 clips (28, 45, 16, 28 tokens) | identical to `generate` | |
| Prefixes at 1, 2, 4 and 8 s, and `Stream` pushing 1 s chunks | identical tokens | |
| API text and one segment; the streaming handle at 4 s and 8 s | identical to the prefixes | |
| Refusals: 8 kHz, `translate`, `language: "de"` | `InvalidInput` / `Unsupported` | |
| **Small** (host-only 10/10 layers, encoder 620, decoder 512, adapter projection): encoder/adapter, logits, tokens and prefixes | ≤ **4.84e-6** / ≤ **1.40e-6**, identical tokens | 1e-3 |

The frontend is checked before the encoder: it is not log-mel, and a wrong
frame or mask would show up as a frontend error first. Two dump bugs were
found and fixed on the way: the decoder adds its position embedding to the
encoder output **in place**, so `enc_out`/`enc5` must be copied before the
decoder call.

**Small (2026-11-12).** The same reduced dump (66 MB, 104 tensors) and
checks in `hostdata/moonshine-streaming-small/`, host-only like its
weights, so the phone skips them. Its encoder's attention width is
`8 × 64 = 512` over a 620-wide hidden; the first version sized the q/k/v
buffers to the hidden width, which only tiny (320 = 8 × 40) hid. The
decoder is 512 wide, so the adapter's projection is exercised too.

**C ABI and AAR (2026-11-12).** A `c_abi_moonshine_transcribe` test now
calls the C ABI on jfk and checks the transcript and the 8 kHz refusal (host
and phone); the AAR's instrumented suite is two tests, Whisper and
Moonshine, and both pass on the phone (2 tests, 0 skipped, 3.4 s).

**On the phone (2026-11-11).** The tiny Moonshine tests (model, prefixes,
API) pass on the aarch64 build (NEON), in 11.3 s including the 1 s pushes.
`aether transcribe` picks the model up through `Transcriber`: jfk at 6
threads (cores 0–5) takes 0.22 s (49.7× real time), one segment, the
reference text; the CPU zones were 42.6 °C before and 46.5 °C after. The
C ABI and the AAR were not run with it.

**Review fixes (2026-11-11, before the merge).** Every golden clip and
prefix was a whole number of 80-sample frames, so the partial-frame path
had never been checked. transformers masks the encoder's padding frames in
the decoder's cross-attention; the decoder now does too (`encode` returns
the number of valid frames). A new golden, `odd` (3 s + 37 samples, per
clip), checks it directly and through `Stream` in 4099-sample pushes:
identical tokens. Also: the self-attention cache grows per token instead of
being allocated at `max_position_embeddings` (63 MB for tiny, 168 MB for
small per transcription); the API refuses clips shorter than one frame or
longer than the adapter's positions cover (81.9 s) instead of panicking;
`Transcriber::stream` returns a `Result` (a rate of 0), and
`TranscribeStream` no longer copies the whole prefix on each push and
refuses a non-finite chunk without keeping it; `from_hf_json` also reads
the `["a", "b"]` merge form.

**Incremental encoder (2026-11-12).** `Stream` no longer re-encodes the
prefix: each push encodes only the new audio plus the layers' receptive
field (98 encoder frames on the left and 12 on the right for tiny; the
window is built from `sum(left−1) + 8` and `sum(right−1)`), keeps the
adapter rows before it, and drops the window's left margin where the audio
before the slice is missing. The stability test uses the previous prefix's
**valid** frames plus two, because a trailing partial 80-sample frame
changes the last conv frames while the conv masks still mark them valid.
The kept adapter is exactly the whole prefix's (1/2/4/8 s and the odd
lengths: relative error < 1e-6; tokens identical). The decoder still runs
on the prefix after each push — its cross-attention for earlier tokens
changes when new frames arrive — so the stream's cost is now the decoder:
on the PC, 66 s of jfk in 1 s pushes takes 43.6 s against 56.3 s for the
prefix re-run, and one full transcribe is 1.04 s. A test with a 25 s clip
also pins the position bound to the adapter's 4096 **encoder** frames, not
the 4096 frontend ones (which would have panicked at 20.5 s). The tiny
model/prefixes/API tests pass with the windowed encoder on the phone
(aarch64/NEON) too.

**Owed.** The decoder still re-decodes the prefix on each push; a
streaming decoder that continues its cache would return different partial
text (the reference's prefix re-attends to all frames), so that is a
separate API decision. Small has no phone run (its weights and dump are
host-only), which is by design.

### 3.4 Next, in order (written 2026-11-11)

Focus: **speed, then the phone, then breadth.** Whisper is correct; what
it is not yet is fast enough to be worth comparing with whisper.cpp, and
nothing of Part F has run on the phone. Do not start F6 or Part G before
steps 1 and 2.

1. **Encoder speed (F-speed), on the PC first — M — DONE 2026-11-11.** Profile one
   `encode` of base (`perf record` on the PC; `simpleperf` on the phone)
   and attribute the time to the conv stem, the linears (QKV, out, MLP),
   attention and the norms. Then, by what the profile says:
   - the linears over 1500 positions are GEMMs, not 1500 matvecs: run them
     on the engine's batched kernels (f32, or the weights quantized to
     Q8_0 / F16 with the batched quantized path the text models' prompts
     use), threaded over the pool;
   - attention: Q·Kᵀ and S·V by blocks of rows on the same GEMM, softmax
     fused per row, threaded over heads;
   - the conv stem as one GEMM per layer (it already is a matrix product;
     check it is batched and threaded);
   - the decoder: cross-attention K/V once per window (done); check the
     per-token cost (~25 ms on base is high for a 6-layer 512-wide stack).
   Every change keeps every tap against transformers within the existing
   bounds (`model::whisper::tests`); quantized weights get their own
   bound against the f32 reference and a transcript-identity check on the
   five clips. An `audio_ctx`-style shortened encoder (whisper.cpp's
   option) changes the output; leave it out, or add it off by default with
   its own check. Target: base's encoder well under 1 s on the PC at 8
   threads; record before / after in section 3.3.
2. **The phone — S — DONE 2026-11-11** (suite, AAR test and tiny/base/small
   timings in 3.3). The phone suite
   (`cargo test --release --target aarch64-linux-android -- --test-threads=1`,
   the Whisper tests included); the AAR's `Transcriber` in the sample app
   or an instrumented test on jfk.wav (the same transcript as the CLI);
   `aether transcribe` timings for tiny / base / small on cores 0–5 and
   6–7, the SoC temperature noted.
3. **F7 against whisper.cpp — S — DONE 2026-11-11** (3.3: encoder ~2× faster,
   decoder 1.8–2.8× slower; identical text on the five clips). whisper.cpp at a pinned commit, built
   for the phone with its own flags, the same checkpoints converted by its
   own script (f16, and q8_0 if step 1 quantizes), the same clips and
   threads: real-time factor, encoder ms and decoder ms per token, and the
   transcripts side by side. Raw numbers and conditions in the journal
   repository's `results/` (`phase-whisper-phone.md`).
4. **Whisper small against transformers — S — DONE 2026-11-11.** Its full dump is ~1 GB;
   dump only the encoder output, the logits and the tokens / segments
   (`hostdata/whisper-small/`, not committed) and test those, skipping
   when absent. One Python job at a time; never beside a Gemma test.
5. **Merge `whisper-stt` into `main`** (a PR; the user pushes or approves
   the push) once steps 1–2 pass, so F6 starts from main.
6. **F6, Moonshine streaming — M/L — DONE for tiny and small 2026-11-12;
   the stream's encoder is now windowed.** As in 3.2: fetch step reads its
   `config.json`, license (English model, MIT) and the transformers class;
   then preprocessor, sliding-window encoder, adapter, decoder, streaming
   state, each against transformers chunk by chunk. API: a streaming variant
   on `Transcriber` (feed samples, get partial text). The implementation and
   checks are in 3.3; the stream re-runs the prefix for now.
7. Then Part G (Qwen3-TTS 0.6B), per section 7.

Not Part F, still owed from D / E: Qwen3 and Llama 3.2 3B on the GPU
(heads wider than 64) and the DSP, >8192-position GPU / DSP runs, D6's
Q8_0 PPL / KL and phone speed, Gemma 3 4B (the loader refuses "linear"
RoPE scaling).

## 4. Part G — text to speech (TTS) — L

### 4.1 Which models

| Model | Size | License | Notes |
| --- | --- | --- | --- |
| **Qwen3-TTS-12Hz-0.6B** (Base, CustomVoice) | 0.6B | Apache 2.0 | a Qwen3 "talker" LM (28 layers) predicts the first codebook, a small code predictor (5 layers, 15 passes) the other 15, a causal conv decoder turns 12.5 Hz codes into 24 kHz audio; ~97 ms to the first audio reported; reference: the `qwen_tts` package, not transformers; 10 languages |
| Kokoro-82M | 82M | Apache 2.0 | StyleTTS 2 + iSTFTNet, very small and good; **but** needs a phonemizer (misaki, with espeak-ng, GPL, as fallback): the hard part is grapheme-to-phoneme, not the network |
| NeuTTS Air | 0.5B LM + codec | check | Qwen 0.5B backbone + NeuCodec, voice cloning; ships GGUF |
| Supertonic 3 | ~99M | check | 31 languages, CPU; *unverified*, one source |

Recommendation: **Qwen3-TTS 0.6B**. Its talker is Qwen3 (Part D5 builds it),
it reads text through Qwen's tokenizer (no phonemizer), it streams, and the
license is permissive. New work is the code predictor (a small transformer
run 15 times per frame) and the codec decoder (causal convolutions and
upsampling, a new kind of kernel for the engine). Kokoro stays an option if
an 82M English voice matters more than avoiding a phonemizer.

### 4.2 Steps

| Step | Work | Check |
| --- | --- | --- |
| G0 | Fetch Qwen3-TTS-12Hz-0.6B; read the `qwen_tts` code end to end; write down the prompt format, the codec's layers, the sampling the reference uses | goldens: talker logits, codes, codec output for fixed codes |
| G1 | Talker on the Qwen3 path (D5) with its text / audio embeddings | logits against the reference |
| G2 | Code predictor | the 15 codes per frame, greedy, equal |
| G3 | Codec decoder (conv, transposed conv / upsampling, activations) | waveform against the reference for the same codes (max error, SNR) |
| G4 | Sampling and streaming: audio chunks out while codes are generated | first-chunk latency; the same audio as the reference under fixed seeds where the reference allows it |
| G5 | API: `Model::speak(text, voice, options)` with a chunk callback, `Audio` out; C ABI; `aether speak … -o out.wav`; `POST /v1/audio/speech` (OpenAI's shape); `Aether.speak` → `AudioTrack` | the same waveform through each |
| G6 (phone) | Real-time factor, first-audio latency, energy | phone |
| **CHECKPOINT G** | | |

### G0 as done (2026-11-12, branch `qwen3-tts`)

`tools/fetch_models.sh qwen3tts`: `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`
(`85e237c1…`, Apache 2.0); config and tokenizer files in
`testdata/models/`, the checkpoint (1.8 GB, BF16) and the codec
(`speech_tokenizer/`, 682 MB, F32) host-only in `hostdata/`. CustomVoice
first: its voices are nine preset speaker ids, so no reference audio and no
speaker encoder; Base (voice cloning: an ECAPA-style speaker encoder on a
128-mel spectrogram, plus the codec's *encoder* for in-context reference
codes) is a later step. The 0.6B CustomVoice ignores `instruct` (the
reference drops it for `0b6`).

**The reference.** `qwen-tts` 0.1.1 (PyPI) pins transformers 4.57.3, so it
has its own host-only venv, `hostdata/venv-qwen-tts` (commands in
`tools/hf_dump_qwen3tts.py`); the `sox` binary it warns about is only used
by the 25 Hz tokenizer, which this model does not load.

**Text.** The BPE vocabulary is Qwen3-0.6B's exactly (`vocab.json` equals
its `tokenizer.json` vocab); the added tokens differ only from 151669 on
(`<|audio_start|>`, `<tts_pad>` 151671, `<tts_text_bos>` 151672,
`<tts_text_eod>` 151673, …), none of which the prompt's text contains. The
text is wrapped as `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`.

**Talker** (Qwen3, 28 layers, hidden 1024, 16 heads × 128, 8 KV heads, QK
RMS-norm, SwiGLU 3072, RoPE θ 1e6, eps 1e-6, no biases). Its "M-RoPE"
(`mrope_section [24, 20, 20]`, interleaved) gets the same position in all
three sections for TTS, so it is ordinary RoPE. Two embedding tables: text
(151 936 × **2048**, followed by `text_projection`, Linear 2048→2048 + SiLU
+ Linear 2048→1024, both with bias) and codec (3072 × 1024). The codec
vocabulary is 2048 audio codes plus control ids: pad 2148, bos 2149, eos
2150, think 2154, nothink 2155, think_bos 2156, think_eos 2157, languages
(english 2050, chinese 2055, …), speakers (ryan 3061, aiden 2861,
vivian 3065, serena 3066, …; two speakers carry a dialect id that replaces
the language for chinese / auto). The head is `codec_head`, 1024 → 3072,
untied.

**Prompt** (one input row = text projection + codec embedding, summed):

| rows | text side | codec side |
| --- | --- | --- |
| 3 | `<|im_start|>assistant\n` | — (text only) |
| 5 or 6 | `tts_pad` … then `tts_bos` on the last | `think, think_bos, lang, think_eos` (or `nothink, think_bos, think_eos` for auto), the speaker, `pad` |
| non-streaming: text + 1 | each text token, then `tts_eos` | `pad` |
| non-streaming: 1 | `tts_pad` | `bos` |
| streaming instead: 1 | the first text token | `bos` |

(`text` is the ids between `assistant\n` and the trailing
`<|im_end|>\n<|im_start|>assistant\n`.) Prefill: 23 rows for the 12-token
English case. Each generated frame's next input row is the sum of its 16
codes' embeddings (code 0 through the talker's codec table, codes 1–15
through the code predictor's 15 tables) plus a text row: `tts_pad` in
non-streaming mode; in streaming mode the next remaining text token (then
`tts_eos`, then `tts_pad`). CustomVoice's wrapper defaults to
non-streaming; "streaming" here is text in, not audio out.

**Code predictor** (5 Qwen3 layers, the same shapes as the talker's, RoPE
θ 1e6; 15 input tables and 15 heads, 2048 codes each). Per frame it starts
fresh (no cache across frames): prefill the talker's last hidden state
(after its final norm) and code 0's embedding, then 14 single steps, step
`j` feeding code `j`'s embedding from table `j−1` and reading head `j`.

**Generation.** Talker: `min_new_tokens 2`, every id ≥ 2048 suppressed
except eos, repetition penalty 1.05 over the first codes generated so far,
then top-k 50 / temperature 0.9 sampling (the reference's defaults;
`max_new_tokens` 8192). Code predictor: its own top-k 50 / temperature 0.9,
no penalty. Greedy is `do_sample=False` on both.

**Codec decoder** (12.5 Hz codes → 24 kHz, ×1920; F32): split RVQ (code 0
through `rvq_first`, codes 1–15 through `rvq_rest`; codebook = 
`embedding_sum / max(cluster_usage, 1e-5)`, 2048 × 256, summed, then a 1×1
conv 256 → 512 each, the two added) → causal conv k3 512 → 1024 → an
8-layer transformer (512 wide via `input_proj`/`output_proj`, 16 heads ×
64, no QK norm, RoPE θ 1e4, sliding window 72, layer scales on both
residuals) → two ×2 stages (causal transposed conv k2 s2, then a ConvNeXt
block: causal depthwise conv k7, LayerNorm, Linear ×4, GELU, Linear, a
gamma) → causal conv k7 1024 → 1536 → four blocks (SnakeBeta, causal
transposed conv with kernel 2·rate and stride rate for rates 8, 5, 4, 3,
halving the channels, then three residual units with dilations 1, 3, 9:
SnakeBeta, conv k7, SnakeBeta, conv k1) → SnakeBeta → conv k7 96 → 1 →
clamp to [−1, 1]. SnakeBeta is `x + sin²(eᵅ·x) / (eᵝ + 1e-9)`. "Causal" is
left padding of `kernel − stride` (plus right padding to a whole number of
strides); the transposed convs trim `kernel − stride` on the right. The
reference decodes in chunks of 300 frames with 25 frames of left context.

**Goldens** (`tools/hf_dump_qwen3tts.py`, 1 min 21 s on the PC;
`hostdata/Qwen3-TTS-12Hz-0.6B-CustomVoice/ref.safetensors`, 321 MB, and
`cases.json`): four cases, greedy, f32, forward hooks on the reference's
own modules: the text ids, every input row the talker received, the codec
head's logits per call, the talker's layer outputs (0–26, then the final
norm's) for the prefill and 4 frames, the codes, the code predictor's inputs and 15 logit rows per frame,
and the codec's stages (`q`, `pre_conv`, `pre_tf`, `up0/1`, `dec0`–`dec5`)
with the waveform. The script asserts that its codec taps reproduce the
reference's decode exactly.

| case | speaker, language, mode | prefill | frames | audio | Whisper base on it |
| --- | --- | --- | --- | --- | --- |
| 0 | ryan, english | 23 | 50 | 4.00 s | "Hello, this is a quick test of the speech engine." |
| 1 | aiden, auto | 16 | 25 | 2.00 s | "The weather is lovely today." |
| 2 | vivian, chinese | 21 | 49 | 3.92 s | 今天天氣很好,我們去公園散步吧! |
| 3 | serena, english, streaming text | 10 | 49 | 3.92 s | "1, 2, 3, 4, 5" |

All four stop on eos by themselves. Next: G1, the talker on the Qwen3 path
with the two embedding tables, `text_projection` and the prompt rows,
checked against `embeds`, `layer*` and `logits`.

### G1–G5 as done (2026-11-12, branch `qwen3-tts`)

All on the CPU, f32, against the goldens above (`crates/aether/src/model/qwen3tts.rs`,
`codec12hz.rs`; the API test in `api.rs`):

| Step | Test | Measured |
| --- | --- | --- |
| G1 talker | `talker_matches_qwen_tts`: the prompt rows, every layer, the logits of every frame, 4 cases | rows exact, layers ≤ 6.4e-6, logits ≤ 1.6e-6 |
| G2 code predictor | `code_predictor_matches_qwen_tts`: its two prefill rows and the 15 logit rows per frame | ≤ 2.4e-6, ≤ 5e-6; greedy codes equal |
| G3 codec | `codec_matches_qwen_tts`: every stage and the waveform for the reference's codes | stages ≤ 4.3e-5, waveform ≤ 5.6e-6, SNR 110–118 dB |
| G4 generation | `generation_matches_qwen_tts`: greedy codes and waveform, 4 cases; a seed reproduces; the callback stops | codes identical; streamed audio ≤ 9e-7 from the whole decode, SNR ≥ 126 dB |
| G5 surfaces | `synthesizer_matches_the_reference` (API: c0's waveform, chunking, stop, `max_seconds`, refusals), `c_abi_speak`, `tokenizer_matches_qwen_tts` (the six `tokens.json` texts), `written_files_read_back` (WAV); the server and the `openai` package by hand | identical |

What was new:

- **The talker is the Qwen3 path** (D5) with embedding rows in, not ids:
  `Transformer::forward_embed` / `forward_batch_embeds` (empty positions =
  plain RoPE; the reference's M-RoPE sections collapse to plain RoPE when all
  three position streams are equal, which they are for TTS). `hf.rs` gained
  `config_from_json` and `Names`, so another checkpoint's prefix (`talker.`)
  loads through the same code.
- **The code predictor** is a second, 5-layer Qwen3 with 15 heads and 15
  embedding tables; it runs per frame on two prefill rows and 14 steps, on
  the talker's thread pool.
- **The codec** is new code: convolutions as stacked taps through the GEMM
  (`linear_batch_on`), transposed convolutions the same way, SnakeBeta,
  ConvNeXt, and a pre-transformer that reuses Moonshine's windowed
  attention.
- **Streaming the codec exactly.** Re-decoding each chunk with 25 frames of
  left context, as the reference's chunked decode does, differs from the
  whole decode by 24–32 dB SNR (audible seams are unlikely, but it is not
  the same audio). Instead `CodecStream` keeps each causal stage's input
  history (the conv's last `kernel − stride` rows, the transposed conv's
  overlap, the pre-transformer's 72-row window of K/V with running
  positions), so feeding frames one at a time gives the whole decode's
  samples to f32 rounding (≥ 126 dB). The first chunk goes out after one
  frame.
- **Sampling** follows the reference: top-k 50, temperature 0.9 for both
  the first code and the 15 others (a separate sampler for the predictor,
  seeded from the same seed), repetition penalty 1.05 over all earlier first
  codes, the codec's control ids suppressed except eos, and no eos before
  frame 2. Sampled audio cannot equal the reference's (a different RNG);
  greedy equals it.
- **The tokenizer** is Qwen2's byte-level BPE from `vocab.json` and
  `merges.txt` (this checkpoint has no `tokenizer.json`); like the
  reference, a special token's spelling inside the user's text becomes that
  token.
- **The server** streams `response_format: "pcm"` with chunked encoding,
  writing the 200 only with the first audio, so a bad voice is still a 400;
  `wav` is buffered. OpenAI's voice names are refused with the list of ours.

Speed (PC, 8 threads, f32): about 190 ms per 80 ms frame, 0.37–0.4x real
time; first audio after 0.2–0.23 s. The talker and the predictor are
memory-bound in f32 (the talker once and the predictor 15 times per frame), so G6 starts with a Q8_0
talker and predictor (`Weights::convert`) checked for drift against the
f32 codes, then the phone's real-time factor, first-audio latency and
energy.

### G6 on the PC as done (2026-11-12, branch `qwen3-tts`)

`Qwen3Tts::load_as(dir, max_seq, Format::Q8_0)` (API `Synthesizer::load_as`,
`aether speak -q q8_0`, `aether serve --tts-format q8_0`, the C ABI's and
Kotlin's `format`): the talker's and the predictor's matrices, heads and the
text projection as Q8_0; the embedding tables (only looked up) and the codec
stay as they are.

- **Drift** (`q8_0_drift_against_qwen_tts`, teacher-forced on the
  reference's codes, 4 cases): talker logits within 2.2–3.0e-2 relative;
  greedy picks the reference's first code in 163/173 frames (94%) and its
  other codes in 2362/2595 (91%). Free-running greedy diverges within the
  first frames, and case 0's greedy run never chose eos (489 frames, cut by
  the test's 512-position cache); sampled runs, the default, stop normally.
- **Intelligibility** (`tools/tts_quality.py`, the external check for
  sampled audio): 24 clips per source, Whisper small (transformers) on each.
  English letter error rate (spaces removed, digits as words) / Chinese CER:
  `qwen_tts` 0.28% / 0%, Aether f32 0.83% / 0%, Aether Q8_0 0% / 0%; total
  audio 124 / 120 / 129 s. The errors are Whisper's on the tongue twister,
  for the reference too. Q8_0 is as intelligible as f32.
- **Speed on the PC means nothing for Q8_0**: the x86 host has AVX2 kernels
  for f32 only, so Q8_0 runs scalar (~155 ms/frame, the talker ~38 ms and
  the predictor ~109 ms; first audio ~0.97 s with the scalar prefill). The
  predictor's 15 sequential 5-layer steps read about 2.7× the talker's bytes
  per frame, so on the phone it is the part to watch.

**Q4_0** (`-q q4_0`, same surfaces): the layers' matrices as Q4_0, the
heads (codec head, the predictor's 15) and the text projection as Q8_0. The
predictor's heads and the text projection are now also repacked for `smmla`
where the layers are (they were not, at Q8_0 either); `by_rows` returns on
an empty matrix (it divided by zero on the embedding's placeholder).

- **Drift** (`q4_0_drift_against_qwen_tts`): talker logits within
  1.9–2.5e-1 relative; greedy first code 156/173 (90%), other codes
  1115/2595 (43%). With 4-bit heads too: 146/173 (84%), 1093/2595, and case
  0 never stopped; so the heads stay Q8_0.
- **Intelligibility**, same 24 clips: Q4_0 1.57% / 0% (135 s of audio);
  Q4_0 with the predictor kept Q8_0 1.20% / 0% (140 s). The errors: a short
  hiss before one clip ("Tss. Tss. Tss. Ten left"), "a main" for "the
  main", the tongue twister. Understandable, a little less clean than f32
  and Q8_0; keeping the predictor wide did not measurably help, so it is
  not offered.
**Q4_K_M, Q5_0 and importance matrices** (all formats are accepted now;
Q4 is the focus, as it is what a phone will run):

- `Format::Q4_K_M`: llama.cpp's mix made at load time (`Weights::convert`,
  `Weight::convert_k`), for any Hugging Face checkpoint (`aether run -q
  q4_k_m` too). `q4_k_m_conversion_matches_llama_quantize`: SmolLM2-135M and
  Qwen2.5-0.5B, every matrix the format llama-quantize chose and its bytes,
  with and without llama.cpp's imatrix. Under Q4_K_M the TTS heads are Q6_K.
- Importance matrices for the TTS: `aether imatrix -m TTS_DIR -f
  tools/tts_calibration.txt` speaks each line with the f32 model
  (`Synthesizer::collect_imatrix`, `Qwen3Tts::generate_observed`), one
  llama.cpp-format GGUF with `talker.` / `code_predictor.` prefixes; 1988
  frames in 30 min on 8 PC cores. Used by `--imatrix` (speak),
  `--tts-imatrix` (serve), `SynthesizerOptions::imatrix`, the C ABI's and
  Kotlin's `imatrix`. The calibration lines are not the scored sentences.
- Drift (teacher-forced greedy, first code / other codes): Q5_0 159/173,
  1618/2595 (62%); Q4_K_M 147/173, 1418 (55%); Q4_0 + imatrix 150/173, 1243
  (48%); Q4_K_M + imatrix 151/173, 1522 (59%), and its greedy case 0 now
  stops (64 frames).
- Intelligibility, the same 24 clips (English letter errors / Chinese CER /
  total errors): Q4_0 1.57% / 0% / 17; Q4_0 + imatrix 0.46% / 2.2% / 7;
  Q4_K_M 1.29% / 0% / 14; **Q4_K_M + imatrix 0.28% / 0% / 3**, the
  reference's own score (its errors on the tongue twister, as the
  reference's). Q5_0 not scored (dropped to focus on Q4).
- **Memory**: loading quantizes each matrix as it is read
  (`hf::load_weights_with`) and releases each tensor's file pages after
  reading it (`SafeTensors::release`; also the codec): peaks 3.2 / 1.6 /
  1.36 GB (f32 / Q8_0 / Q4_0), from 4.7 / 3.1 / 2.9. Q8_0 now quantizes on
  every core (`by_rows`). Q4_K_M loads in 14 s on the PC (2.5 s Q4_0): its
  quantizer searches; on the phone, consider caching the quantized weights.

**The shipped artifact: one GGUF** (Aether is an engine inside apps, so
quantizing and the importance matrix are offline steps, not runtime
inputs). `aether quantize [--imatrix FILE] TTS_DIR OUT.gguf TYPE`
(`qwen3tts::write_gguf`) writes the whole model: the stacks as `TYPE` with
the same converters as load-time quantization, heads and text projection
as `head_convert`, the text embedding in the lookup format (Q4_K under
Q4_K_M, as llama.cpp's token_embd; Q4_0; else Q8_0), the codec decoder in
f16 (codebooks and vectors f32; f32 for `F32`), everything else as stored
(bf16), and config.json, the codec config, vocab.json, merges.txt and
tokenizer_config.json verbatim in the metadata. Tensors keep the
checkpoint's names (`codec.decoder.…` for the codec). Loading
(`Qwen3Tts::load_gguf`, `Codec::load_gguf`, `Synthesizer::load(path)` for
a file) reads the matrices in place through `model::tensors::Tensors`, the
one loader both sources share; a format or imatrix with a GGUF is refused.

- Q4_K_M + imatrix: 837 MB (checkpoint 2.5 GB), written in 15 s; loads in
  0.8 s on the PC (14 s quantizing the directory at load time).
- `gguf_matches_qwen_tts`: the F32 GGUF gives the reference's greedy codes
  in all four cases and its waveform (≤ 1e-4); the Q4_K_M GGUF (table as
  stored) gives the same greedy codes as the directory loaded as Q4_K_M; its
  f16 codec decodes the reference's codes at 63–66 dB SNR.
  `synthesizer_loads_a_gguf`: the API path, and the refusals.
- The shipped Q4_K_M + imatrix GGUF (text embedding Q4_K, codec f16) on the
  24 scored clips: English 0.18% / Chinese 0% (one error: "kick-brown"),
  as good as the reference (0.28% / 0%); quantizing the table and the
  codec cost nothing measurable.
- On the phone (2026-11-12 22:15, iQOO 13 on battery at 78%, wireless adb;
  the governor capped cores 0–5 at 2.40 GHz and 6–7 at 2.44 GHz, against
  3.53 / 4.32 GHz in hardware; cores 2–7): the GGUF loads in 1.4–1.5 s
  (15.5 s quantizing the directory); a 4.2 s sentence at 1.32x real time,
  137 ms to first audio; a 20.6 s passage at 1.14x, 234 ms, the clocks flat
  at the cap throughout (SoC 38 → 64 °C), so the earlier 0.74x long run was
  the phone's clocks, not the engine; peak RSS 1.63 GB (the mapped file's
  pages, the codec widened to f32 ~460 MB, the KV caches). The AAR's
  `SynthesizerTest` passes on the phone with the GGUF (9.9 s).

**Later: mixed precision.** Rare checkpoints carry per-tensor precisions
(a GGUF made by `llama-quantize --tensor-type`, safetensors with some
tensors in f16/f32 and others quantized), and users may want to pick a
format per tensor (llama.cpp's `--tensor-type PATTERN=TYPE`). The pieces
exist (per-matrix conversion by llama.cpp name in `Weights::convert` and
`load_weights_with`; GGUF loading keeps each tensor's own format); what is
missing is a per-tensor override list in `LoadOptions` /
`SynthesizerOptions` and the CLI flag. Not now.

**First phone run** (iQOO 13, 2026-11-12 20:53–20:56, wireless adb, `aether
speak`, the same 13-word English sentence, voice aiden, seed 2; SoC 41 °C at
the start, 60–69 °C after):

| Format, cores | Audio | Took | Real time | First audio | Loaded in |
| --- | --- | --- | --- | --- | --- |
| Q4_K_M + imatrix, 2–7 | 5.04 s | 4.21 s | 1.20x | 146 ms | 15.5 s |
| Q4_K_M + imatrix, 0–7 | 5.04 s | 4.17 s | 1.21x | 136 ms | 16.6 s |
| Q4_0 + imatrix, 2–7 | 5.28 s | 4.24 s | 1.25x | 110 ms | 8.5 s |
| Q8_0, 2–7 | 4.40 s | 4.41 s | 1.00x | 119 ms | 2.7 s |
| f32, 2–7 | 4.00 s | 8.53 s | 0.47x | 279 ms | 2.3 s |

Longer text with Q4_K_M + imatrix on 2–7: 8.96 s of audio at 1.06x (178
ms to first audio), 17.6 s at 0.74x (292 ms); the 5 s sentence right after
was 1.21x again. On the PC the talker, the predictor and the codec each
take the same time per frame from frame 0 to 300, so the slowdown is not
the context's length; most likely the clocks dropping under sustained load
(to check: log the cores' frequencies during a long run). Whisper small
transcribes every phone clip correctly. Load time is mostly quantizing
(Q4_K_M's search, Q4_0's imatrix search); worth caching the quantized
weights. Owed: the clock trace, the AAR's `SynthesizerTest`, energy, and
speed work so that long passages stay above real time (the code predictor
is about two thirds of each frame on the PC).

Next (needs the phone): `aether speak` f32, `-q q8_0`, `-q q4_0` and `-q
q4_k_m --imatrix` on
cores 0–7 and 2–7, the real-time factor and the first-audio latency, the
SoC temperature noted; then the AAR's `SynthesizerTest`; then energy per
second of audio.

## 5. Part H — LFM3's audio and vision models — M each

Liquid released LFM3 on 2026-10-27: six ~2B models on one LFM3-1.7B
backbone (text, vision, audio, omni, two decision variants). The backbone is
the `lfm3` we already run, so each costs only its new parts:

- **LFM3-Audio-2B**: speech in and out, 18 languages, tool calls; a new
  audio encoder (16 kHz; *unverified*: 17 layers, LFM2-style) and
  LiquidCodec to 24 kHz. Speech-to-speech in one model: STT, TTS and a voice
  assistant together, after Parts F and G built the audio plumbing. Needs
  transformers ≥ 5.20.2 (we have 5.22.1). LiquidAI ships GGUF with an mmproj
  holding the codec.
- **LFM3-VL-2B**: the encoder only (`plans/new-architectures.md` section 6).
- **The two LFM3 decision variants**: worth a look for the decision track;
  they are ~2B, above the < 1B bar set for decision models, so later.

Steps follow Parts C, F and G (encoder against transformers, codec against
the reference, then the API), written when Part H starts.

## 6. Part I — mixture of experts: not now

Seshu's doubt is right, for now. The case for MoE on a phone is real: decode
is memory-bound, and only the active experts are read per token, so an
8B-total / 1B-active model decodes about as fast as a 1.5B dense one while
knowing more. The case against, today:

- **Memory**: the whole model must be resident or paged. LFM2.5-8B-A1B
  (8.3B total, 1.5B active, 32 experts, top 4) is ~5 GB at Q4 (*calculated*),
  beside everything else on a phone that shares RAM with the GPU. Paging
  experts from flash makes decode as slow as storage.
- **Choice**: the small MoEs are few (LFM2 / LFM2.5-8B-A1B, Granite 4.0 H
  Tiny ~7B-A1B, Arcee Trinity Nano 6B-A1B, OLMoE 1B-7B); LFM3 has no MoE yet.
- **Work**: routing, expert-major weight layout for mmap, batched prompts
  that hit many experts, and per-device kernels; it is a plan of its own.

Revisit when one of these holds: Liquid ships an LFM3 MoE (it would reuse
the `lfm3` code), users ask for 8B-class quality on 16 GB phones, or a
sub-1B-active MoE appears with a clear lead over dense 1–2B models. The
cheapest first MoE then is **LFM2.5-8B-A1B**, whose dense parts are close to
`lfm3`.

## 7. Order

1. D0 (the table), D1–D4 Llama 3.2 — **done 2026-11-10** — then D5–D6
   Qwen3 / Qwen3.5 chat.
2. E Gemma 3.
3. F Whisper, then Moonshine streaming.
4. G Qwen3-TTS 0.6B.
5. H LFM3-Audio-2B (and LFM3-VL-2B).
6. I MoE when its trigger holds.

All of D–H is checked on the PC; the speed rows are measured on the phone,
as Part D's now are.

## 8. Risks

- **Heads wider than 64 on the GPU.** The attention shaders take
  `head_size <= 64` (`GpuModel::new`), so Llama 3.2 3B (128) and Gemma 3's
  256-wide heads are CPU (and DSP) until a wider layout exists; found in
  Part D, and it decides how much of Part E reaches the Adreno.
- **References outside transformers** (Qwen3-TTS's `qwen_tts`, Kokoro):
  their code is read in full and run isolated (`python -I`, its own venv)
  before it becomes a golden source.
- **Sampling in TTS**: speech LMs sample; bit-exact audio needs the
  reference's RNG. The checks are greedy (or fixed codes into the codec)
  wherever the reference allows it, and listening tests are not correctness.
- **FFT and mel parity**: one off-by-one in framing or padding shifts every
  frame; F1 checks features alone, before the encoder.
- **Licenses**: Moonshine's non-English models are non-commercial; Gemma
  and LFM have their own licenses; each fetch step records the license
  next to the goldens.
- **PC memory**: one large reference job at a time (`CLAUDE.md`).

## Sources (2026-11-09)

- Qwen3-TTS: <https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base>, <https://www.mintlify.com/QwenLM/Qwen3-TTS/concepts/architecture>
- Moonshine streaming: <https://huggingface.co/moonshine-ai/moonshine-streaming-tiny>, <https://arxiv.org/abs/2602.12241>
- Kokoro: <https://huggingface.co/hexgrad/Kokoro-82M>
- STT roundups: <https://www.onresonant.com/resources/local-stt-models-2026>, <https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/>
- TTS roundups: <https://www.bentoml.com/blog/exploring-the-world-of-open-source-text-to-speech-models>, <https://www.yaps.ai/blog/best-local-tts-models>
- Gemma 4 audio: <https://ai.google.dev/gemma/docs/capabilities/audio?hl=en>
- LFM3: <https://www.liquid.ai/blog/lfm3>, <https://huggingface.co/blog/LiquidAI/lfm3>, <https://www.marktechpost.com/2026/10/27/liquid-ai-lfm3-open-weight-2b-multimodal-models/>
- MoE: <https://www.liquid.ai/blog/lfm2-8b-a1b-an-efficient-on-device-mixture-of-experts>, <https://www.liquid.ai/en/blog/lfm2-5-8b-a1b>, <https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight>
