# Plan: decision models (Intern-Decision on Qwen3.5), image input, then Llama 3.2

Written 2026-11-08 from `capi-chat` at `6ec88a6`; rewritten the same day
after seshu said the target is **decision models like Jev**, not chat VLMs
(the first version, built around LFM3-VL-2B, is commit `df0fc7a`; it is
kept as section 6). This is step P7 of `plans/release-and-llamacpp-compat.md`
("wider models"), widened to decision readout and image input.

Facts were read on 2026-11-08 from the checkpoints on Hugging Face
(`config.json`, `inference.py`, `added_tokens.json`, model cards), from
transformers 5.22.1 (`tools/.venv`, `models/qwen3_5/modeling_qwen3_5.py`)
and from llama.cpp `d02b4c0d6` (`src/models/qwen35.cpp`,
`tools/mtmd/models/qwen3vl.cpp`). Numbers marked *calculated* are
arithmetic, not measurements. Work goes on branch `new-archs`, one commit
per step, each with its check.

## Progress

| Step | State |
| --- | --- |
| A0, A1 | done (`aaf4d9e`): fetch + HF goldens; Qwen3.5 pre-tokenizer (`\p{M}` in words), 456 strings equal to HF `tokenizers` |
| A2–A3, A5 (CPU) | done (`748e2a5`): every layer of the f32 model against transformers (worst relative error 8.3e-6), 29 short + 12 long-prompt logit rows (1100 tokens, both sides of chunk edges), 16 greedy tokens equal. PPL 20 × 512 wikitext: Q8_0 20.0153 vs `llama-perplexity` 20.0139; Q4_K_M 20.3527 vs 20.3218 (+0.15 %, the K-quant gap LFM3 also shows: +0.11 %) |
| A4 | **deferred to the GPU/NPU work.** The prompt pass runs the recurrence token by token, heads in parallel, all matmuls batched: exact, and the recurrence is ~1 % of the work at 0.8B. The chunked form pays off where the recurrence is the bottleneck (a GPU) |
| A6 | phone not connected yet |
| B1 | done: the prompt equals the HF chat template byte for byte on 21 requests (`tools/gen_decision_goldens.py`; `compile_row` transcribed, every message trimmed as the template does) |
| B2 | done: `Transformer::forward_batch_rows`, the classifier on the read rows only |
| B3 | done, 21 requests / 42 fields against transformers: F32 worst probability error 5.3e-6, every decision equal; Q8_0 worst 2.6e-2 (≈ 0.3 raw logit), one flip at a 0.4995 / 0.5005 tie. Jevbench-Easy rows: not yet |
| B4 | done: `Session::decide` → `Decision` (`api.rs`), `aether_decide` (JSON in / out, owned by the session), `Aether.decide` in the AAR (Kotlin compiled, JNI checked with NDK clang; on the phone: pending) |
| B5 | done, with one change: the endpoint is `POST /v1/decide` (body = the request), not `/v1/systemone`, whose request schema was not checked against OpenJev's. `aether decide -m … -f/-r` |
| B6 | phone not connected yet |
| B1/B3 against `inference.py` itself | done (`tools/check_decision_engine.py`, f32 CPU eager): `DecisionEngine.predict` equals the goldens to 1.2e-6 on the 21 requests, same token counts, every decision equal. The response now has its shape and key order (`temperature` a number, `model` `Intern-Decision-0.8B`, `source`, `backend`), checked by `response_has_the_reference_shape` and in the long checks |
| C1 | done: `image::patches` (`smart_resize` with Python's rounding, torchvision's uint8 antialiased bicubic in fixed point, the fused normalize, merge-block order) equals the processor's `pixel_values` on every pixel of 4 images (scaled up, down, wide, capped) |
| C2 | done: `model::vision::Vision::load` reads llama.cpp's mmproj (`qwen3vl_merger`); the two temporal patch kernels are summed at load. F16 for use, F32 (host) for the checks |
| C3 | done: against transformers, relative to each tap's largest value: embedding 1.7e-6, blocks up to 6e-5, merged tokens up to 1.2e-4 (F32 and F16 alike: the checkpoint is bf16) |
| C4 | done: `decision::expand_images` + `Transformer::forward_batch_rows_mm` (given embeddings, interleaved M-RoPE [11, 11, 10]); ids and all three position rows equal the processor's and `get_rope_index`'s on 5 requests (one with 2 images). Text against `llama-mtmd-cli`: not run (not built here; the HF reference covers it) |
| C5 | done, against `DecisionEngine.predict` itself (5 requests, 9 fields, the pixel cap set to 256 tokens on both sides): F32 LM + F32 encoder worst probability error 1.5e-5, Q8_0 + F16 1.35e-2, every decision equal; the response shape equal. Callers: `Session::decide_images`, `aether decide --mmproj --image`, `/v1/decide` with data-URL images, `aether_open_vision` / `aether_decide_images`, `Aether.openVision` / `decide(request, images)` |
| C6 | phone not connected yet |

## 0. What a decision model is, and which ones

**Jev** (TypeSafe, 2026-09-15, hosted API only) started the category. A
request is a *state* (text, optionally images) plus a *schema* of named
questions. Each question is a `choice` (named options), a `score` (ordered
levels) or a `noul` (yes / no). The answer is a calibrated probability for
every option, **not generated text**. The open models copy its request
format ("Jev-compatible").

The open-weight ones, all checked on Hugging Face on 2026-11-08:

| Model | Released | Licence | Base | Input | Fits the phone |
| --- | --- | --- | --- | --- | --- |
| **internlm/Intern-Decision-0.8B / 2B / 4B** | 2026-09-26 | Apache-2.0 | Qwen3.5-0.8B / 2B / 4B, full fine-tune, unchanged architecture | text + images | **yes** (0.8B, 2B; 4B at Q4) |
| autotrust/JEV-9B (and 27B, 35B) | 2026-09-23 → 10-11 | Apache-2.0 | Qwen3.5-9B (27B: Qwen3.8) + LoRA r=16 + a 24-slot fp32 decision head (`head.safetensors`, `proj [24, 4096]`) | text (+ images via `vl/`) | 9B at Q4 ≈ 5.5 GB *calculated*: slow; later |
| openjev/openjev | 2026-09-20 | **CC-BY-NC-4.0** | Qwen3.5-family, 64 layers × 5120 | text + images | no |

**Scope (seshu, 2026-11-08): decision models under 1B only.** They run on
the phone inside loops, so they must be small and fast. Bigger ones (2B,
4B, JEV-9B) wait until later. The sub-1B decision models on Hugging Face
(tag `decision-model`, checked 2026-11-08), by parameter count from their
safetensors:

| Model | Params | Licence | Architecture | Notes |
| --- | --- | --- | --- | --- |
| **internlm/Intern-Decision-0.8B** | 853M | Apache-2.0 | Qwen3.5-0.8B (24 layers) + vision | **primary**: documented readout (`inference.py`), technical report, benchmarks |
| **OmniJev/OneJev1.6-0.8B** | 853M | Apache-2.0 | Qwen3.5-0.8B + vision | second check of the same architecture, its own readout to read |
| vllm-sr/d3-edge | 594M | Apache-2.0 | Qwen3.5-0.8B **pruned to 12 layers**, `Qwen3_5Model` (no LM head) | needs its own head; after the first two |
| fastino/GLiDE-0.8B | 752M | other | Qwen3.5 | licence to read first |
| startlux-models/StartLux-Decision-v1-0.8B | 873M | CC-BY-NC | Qwen3.5 | non-commercial: no |
| LiquidAI/d1-omni-600M | 587M | LFM | LFM2.5-Encoder-350M + SigLIP2 (`D1OmniModel`, bidirectional) | another architecture: later |
| fastino/GLiDE-0.4B | 395M | other | ModernBERT encoder | another architecture: later |

**Model choice: Intern-Decision-0.8B, then OneJev1.6-0.8B.** Both are
Qwen3.5-0.8B fine-tunes (the most common base by far). The engine work is
(1) the Qwen3.5 architecture, (2) the decision readout, (3) Qwen3.5's
vision encoder. All three carry over to every model in the Qwen rows above,
and to plain Qwen3.5-0.8B chat.

**How Intern-Decision answers** (its `inference.py`, `DecisionEngine`):

1. Options of each question map to single-token symbols `A…Z a…z 0…9`
   (≤ 62). `noul` is always `[no, yes]`. `score` with a list is `0, 1, …`.
2. A fixed prompt is rendered with the checkpoint's chat template
   (`enable_thinking=False`, empty thinking block). It has a system prompt,
   a user turn (`## State` as indented JSON, then `## Decision schema`, one
   line per field and per option), and an **assistant turn that is already
   written**: the JSON skeleton `{"field": <decision>, …}` with one
   `<decision>` token (id 248077) per field.
3. **One forward pass, no KV cache reuse, no sampling.** Logits are read at
   the position **just before each `<decision>`**. Later fields see the
   earlier markers, not earlier answers.
4. Per field, a softmax over that field's symbol-token logits only, then
   temperature scaling (`DEFAULT_TEMPERATURE`: 0.8B 2.747760550703,
   2B 2.100509348278, 4B 1.99241824). `noul` → `p(yes)`, `score` → the
   expected value, `choice` → argmax (ties broken by option name).

What it means for the engine: a decision is **a pure prompt pass**. There
is no decode, and the work is matmul-bound, not bandwidth-bound. On the
phone, time per decision ≈ prompt tokens / prompt tok/s. The reference
latency is 34 ms on an RTX 4090 (model card). Only the logit rows at the
marker positions are needed, so the classifier matmul (vocab 248320 × 1024,
the largest single matmul in 0.8B) runs on N field rows, not on every
prompt row.

## 1. Part A — the Qwen3.5 architecture (text), on the CPU

### 1.1 From transformers `qwen3_5` and Qwen3.5-0.8B's `config.json`

hidden 1024, 24 layers, MLP 3584 (SwiGLU), vocab 248320, tied embeddings,
RMSNorm eps 1e-6 (Qwen3.5's `(1 + w)` form must be checked against the
reference, not assumed). `layer_types` = (3 × `linear_attention`,
`full_attention`) × 6. A 1-layer MTP head (`mtp_num_hidden_layers: 1`) is
not used for decisions.

- **Full attention** (6 layers): 8 q / 2 kv heads, head_dim 256, q/k
  RMSNorm, an **output gate** (`attn_output_gate`: `q_proj` emits q and a
  gate; `o_proj(attn ⊙ σ(gate))`), and partial RoPE (25 % of the head,
  theta 1e7) with **interleaved M-RoPE** sections [11, 11, 10]. For text the
  three position axes are equal, so it reduces to 1D RoPE on 64 dims.
- **Gated DeltaNet** (18 layers; weights `in_proj_qkv`, `in_proj_z`,
  `in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`, `norm`,
  `out_proj`): 16 heads, k / v dim 128. A causal depthwise conv1d
  (width 4) and SiLU run over q/k/v, then L2-normalized q and k. The state is
  one 128 × 128 matrix per head, updated per token by the gated delta rule:
  `S ← g_t S + β_t (v_t − g_t S k_t) k_tᵀ`, output `o_t = S q_t`, where
  `g_t = exp(−exp(A_log) · softplus(a_t + dt_bias))` and `β_t = σ(b_t)`.
  The output goes through a gated RMSNorm (`norm(o) ⊙ silu(z)`) and then
  `out_proj`. Every symbol here is checked against `modeling_qwen3_5.py`
  in A3 before any code relies on it.
- State per sequence: 18 · 16 · 128 · 128 · 4 B ≈ 18.9 MB (f32,
  *calculated*) plus 3 conv rows. It is fixed whatever the context length.
  The KV cache exists only for the 6 attention layers.

### 1.2 Steps

| Step | Work | Check (external reference only) |
| --- | --- | --- |
| A0 | `tools/fetch_models.sh`: Qwen3.5-0.8B and Intern-Decision-0.8B (HF, `hostdata/`), GGUF Q8_0 / F16 (community `bombdefuser-124/Intern-Decision-0.8B-GGUF`, and our own conversion with llama.cpp's `convert_hf_to_gguf.py` to compare against). `tools/hf_dump_qwen35.py`: per-layer activations and logits for a fixed prompt | goldens in `testdata/qwen35/` |
| A1 | Tokenizer: Qwen3.5's `tokenizer.json` (248k vocab, the Qwen pre-tokenizer, added tokens incl. `<decision>`) | tokenizer corpus against HF `tokenizers` |
| A2 | GGUF `qwen35` loader; `LayerKind::DeltaNet`; gated attention with partial RoPE | loads; tensor shapes |
| A3 | Gated DeltaNet, **recurrent** form (one token at a time) | per-layer acts against HF, token by token |
| A4 | Gated DeltaNet, **chunked** form for the prompt pass (chunk 64, written from the equations of `torch_chunk_gated_delta_rule`) | equal to A3 over the same tokens, and to HF's prompt-pass acts; drift measured at 1k / 4k / 8k tokens |
| A5 | Whole model, CPU, f32 / Q8_0 / Q4_K_M | logits per step against HF; PPL / KL on wikitext against `llama-perplexity` |
| A6 | Phone: prompt tok/s and decode tok/s, Qwen3.5-0.8B | `llama-bench` on the same phone, same quant |

## 2. Part B — the decision readout and its API

| Step | Work | Check |
| --- | --- | --- |
| B1 | The prompt compiler: request JSON → (prompt text, field names, per-field symbol list), following `compile_row` byte for byte (JSON indent 2 for the state, indent 4 for the skeleton, `ensure_ascii=False`) | rendered prompt and token ids equal to `inference.py`'s for 30 fixed requests (all three types, unicode, 62 options, nested state) |
| B2 | `Session::prefill_logits_at(tokens, positions)`: one prompt pass, the classifier only on the requested rows | logit rows equal to HF's `logits_to_keep` rows |
| B3 | Readout: per-field softmax over symbol logits, temperature from the model (a GGUF metadata key we add, or a CLI flag, default from the card), `noul` / `score` / `choice` fields, tie-break by option name | probabilities equal to `DecisionEngine.predict` within 1e-4 (f32), argmax equal at Q8_0, on the 30 requests and on Jevbench-Easy's public rows |
| B4 | API: `Model::decide(&Request) -> Decision` in `api.rs`; C ABI `aether_decide` (JSON in, JSON out); AAR method | C ABI test against the Rust API |
| B5 | CLI `aether decide -m … --request file.json`; `aether serve` gains `POST /v1/systemone` (OpenJev's endpoint) | `tools/serve_check.py` extended: same answers as `inference.py` |
| B6 | Phone: ms per decision at 300 / 1.5k / 4k prompt tokens, Intern-Decision-0.8B and OneJev1.6-0.8B; KV/state reuse when many questions share one state (OpenJev's "cached page" case) | results to `../Aether/results/phase-decision/` |
| **CHECKPOINT B** | review: text decisions done end to end | |

## 3. Part C — image input (Qwen3.5's vision encoder)

From `config.json` (0.8B): ViT of 12 blocks, hidden 768, 12 heads, MLP 3072
(GELU-tanh), patch 16, `temporal_patch_size` 2, learned position embeddings
(`pos_embed`, 2304 = 48 × 48, interpolated to the image's grid), 2D RoPE,
then a patch merger (2 × 2 → `out_hidden_size` 1024: LayerNorm, fc1, GELU,
fc2). Image tokens get (t, h, w) M-RoPE positions in the LM. That is where
the interleaved sections [11, 11, 10] stop being 1D.

- **The library takes decoded RGB pixels**, not files: decoding is not
  inference, and `aether-infer` keeps `libc` as its only dependency. The
  CLI decodes PNG / JPEG with a crate; the AAR passes a `Bitmap`'s pixels.
- Weights from the `mmproj-f16.gguf` beside the model (llama.cpp's
  `--mmproj` split).
- A cap on image tokens (`--image-max-tokens`, default 256). The
  processor's own limits are far too large for a phone.

| Step | Work | Check |
| --- | --- | --- |
| C1 | Preprocessing: resize to a multiple of 32 (Qwen's `smart_resize`), bicubic as torchvision, normalize, patchify in merge-block order | `pixel_values` against HF, checked apart from the encoder |
| C2 | mmproj GGUF loader (`clip.*` keys) | tensors and shapes |
| C3 | Encoder + merger, CPU | per-block acts against HF |
| C4 | M-RoPE positions for image tokens; prompt with `<|vision_start|><|image_pad|>…<|vision_end|>` | logits against HF; text against `llama-mtmd-cli` |
| C5 | Image decisions: `images` in the request; `/v1/systemone` with images | probabilities against `DecisionEngine.predict` with images |
| C6 | Phone: encoder ms per image, ms per image decision | results |
| **CHECKPOINT C** | | |

## 4. Part D — Llama 3.2 1B / 3B (text)

Moved to `plans/architectures-and-audio.md` (Part D there, with the
architecture table, Qwen3, Gemma 3, speech in and out). Kept here as written.

1B: hidden 2048, 16 layers, 32 q / 8 kv heads, head_dim 64, vocab 128256,
tied, rope_theta 5e5 with `rope_scaling` `llama3` (factor 32, low/high freq
factors 1 / 4, original 8192). GGUF `llama` already loads (SmolLM2). What is
missing: the `llama3` frequency scaling, Llama 3's pre-tokenizer regex, its
chat template. Meta has released no small Llama model with image input:
3.2 Vision is 11B / 90B with cross-attention, and Llama 4 starts at 109B.
So Part D is text only.

| Step | Work | Check |
| --- | --- | --- |
| D0 | Fetch `unsloth/Llama-3.2-1B-Instruct` (ungated copy) HF + GGUF | goldens |
| D1 | `llama3` RoPE scaling (GGUF `rope_freqs` / HF `rope_scaling`), CPU, Vulkan, Hexagon | logits against HF below and above 8192 positions |
| D2 | Llama 3 pre-tokenizer (`llama-bpe`) and chat template | tokenizer corpus against HF |
| D3 | 1B then 3B, all three backends | PPL / KL against llama.cpp; `llama-bench` on the phone |
| **CHECKPOINT D** | | |

## 5. After

- **Devices for Qwen3.5**: Gated DeltaNet on Vulkan and Hexagon (the
  chunked form is matmul-shaped and suits HMX). Decisions are prompt
  passes, the work the GPU and NPU are best at.
- **JEV-9B**: merge its LoRA at conversion time, and add the 24-slot
  decision head (`head.safetensors`, a linear on the last hidden state, read
  at the marker positions). Its own readout and calibration come from its
  model card.
- Qwen3.5's MTP head as a draft model for speculative decoding.

## 6. Kept from the first version: LFM3-VL-2B

LiquidAI/LFM3-VL-2B (HF 2026-10-19, LFM Open License v1.0) is a chat VLM
whose language model is exactly LFM3-1.7B (already on all three backends).
Its encoder is 14 layers (8 gated depthwise-3 × 3-conv, 6 bidirectional GQA
with axial 2D RoPE) plus a 2 × 2-merge projector. Once Part C's image API
exists, it costs only the encoder. Details in `df0fc7a`.

## 7. Risks

- **Prompt-compiler parity** (B1). One differing byte in the rendered
  prompt changes the decision. The check compares token ids, not text.
- **DeltaNet numerics**: the chunked form against the recurrent form, over
  long prompts (A4).
- **Bicubic resize parity** with torchvision (C1), checked apart from the
  encoder.
- **Community GGUFs**: `bombdefuser-124`'s conversion is not InternLM's. A0
  converts its own with llama.cpp and compares the two before either is
  trusted.
- **PC memory**: the 2B goldens in f32 are about 8 GB, one job at a time
  (`CLAUDE.md`).
