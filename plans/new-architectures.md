# Plan: new architectures — image input (LFM3-VL-2B), Qwen3.5, then Llama 3.2

Written 2026-11-08 from `capi-chat` at `6ec88a6`. This is step P7 of
`plans/release-and-llamacpp-compat.md` ("wider models"), widened to include
image input. Model facts were read from the checkpoints' `config.json`,
`modeling_*.py` and `processor_config.json` on Hugging Face (2026-11-08), from
transformers 5.22.1 (`tools/.venv`) and from llama.cpp `d02b4c0d6`
(`src/models/qwen35.cpp`, `tools/mtmd/models/lfm3vl.cpp`). Numbers marked
*calculated* are arithmetic, not measurements. Work goes on branch
`new-archs`, one commit per step, each with its check.

## 0. The models, and why these

| Order | Model | Released | Licence | What is new to the engine | References |
| --- | --- | --- | --- | --- | --- |
| A | **LiquidAI/LFM3-VL-2B** (+ `-GGUF`, `mmproj-*.gguf`) | HF 2026-10-19, announced 2026-10-27 | LFM Open License v1.0 (same as LFM3) | **Image input**: a vision encoder, a projector, image embeddings put into the prompt. Its language model *is* LFM3-1.7B (`text_config` is identical: 24 layers, the same `layer_types`, vocab 128000), already verified on CPU, Adreno and Hexagon | HF `transformers` (remote code, `modeling_lfm3_vl.py`); llama.cpp `mtmd` `lfm3vl` |
| B | **Qwen/Qwen3.5-0.8B** then **-2B** (+ unsloth GGUFs, `mmproj`) | 2026-03-02 | Apache-2.0 | A new text architecture: 3 of 4 layers are **Gated DeltaNet** (linear attention, a fixed-size recurrent state), every 4th is gated full attention with partial interleaved M-RoPE; then its ViT (12 blocks, learned position embeddings + 2D RoPE, patch merger) | transformers `qwen3_5`; llama.cpp `qwen35`, `mtmd` `qwen3vl` |
| C | **meta-llama/Llama-3.2-1B-Instruct**, then **3B** | 2024-09 | Llama 3.2 Community (gated on HF; the unsloth copies are not) | Little: `llama3` RoPE frequency scaling, Llama 3's pre-tokenizer regex and 128256 vocab, its chat template. GGUF `llama` already loads (SmolLM2) | transformers `llama`; llama.cpp `llama` |

Why A first: it is the most recent model, it is phone-sized (1.92B params:
1.73B LM + 164M encoder + 25M projector), and it is the cheapest way to put
**image input** in the engine, because nothing on the language side is new.
Every new line of code is the vision path, checked on its own.

Why no Llama vision model: Llama 3.2 Vision is 11B / 90B and uses
cross-attention layers. It does not fit the phone. Llama 4 (Scout and
Maverick) is MoE at 109B and up. Meta has released no small Llama model
since 3.2 (checked 2026-11-08), so for Llama the plan is text only.

Not chosen: Gemma 4 E2B's own vision tower. Gemma 4 E2B is already
supported, so this would cost less than B, but it is a second SigLIP-style
ViT and teaches less than Qwen3.5's DeltaNet. It is a good follow-up once A's
image API exists (section 4, step D1).

## 1. Part A — LFM3-VL-2B image input

### 1.1 The architecture (from `modeling_lfm3_vl.py`)

**Preprocessing** (`Lfm3VlImageProcessor`): RGB → `smart_resize` to sides
that are multiples of 32 (patch 16 × merge 2), keeping the aspect ratio and
the pixel count within `[65536, 16777216]`. Resize is bicubic (`resample: 3`,
torchvision). Rescale by 1/255, normalize with mean 0.5 and std 0.5, giving
`[-1, 1]`. The image is cut into 16×16 patches **in merge-block order**
(for each 2×2 block, its 4 patches row-major). Each patch is flattened as
`[channel, temporal(2, the same frame repeated), 16, 16]` = 1536 values.

**Encoder** (`Lfm3VlVisionModel`, 14 layers, hidden 1024, MLP 2560):

    h = embedding_norm( patchifier(pixels) )          # Linear 1536 → 1024, no bias; RMSNorm
    layer types: C C A C A C A C A C A C A C          # 8 conv, 6 attention
    each layer:  h = h + op( operator_norm(h) );  h = h + mlp( ffn_norm(h) )     # pre-norm, no sandwich
    mlp(x) = w2( silu(w1 x) ⊙ w3 x )

- **Attention layers**: bidirectional (no mask), GQA 16 q / 8 kv heads,
  head_dim 64, RMSNorm on q and k per head, then **axial 2D RoPE**
  (theta 1e6). The first half of the head is rotated by the patch's row,
  the second half by its column, in rotate-half layout. It runs over the
  patches of one image.
- **Conv layers**: `[B, C, x] = in_proj(h)` (1024 → 3072), `u = B ⊙ x`,
  then a **depthwise 3×3 2D convolution** with zero padding over the patch
  grid. That is the `ShortConv` gating of the LM in 2D. Tokens are stored in
  merge-block order and the conv runs in raster order, so a reorder is
  needed around the conv. Output: `out_proj(C ⊙ conv(u))`.

**Projector** (`Lfm3VlMultiModalProjector`): LayerNorm (eps 1e-6, with
bias) on each 1024-vector, then each 2×2 merge block is concatenated into
4096 values. These go through `linear_1` (4096 → 4096, bias), GELU (erf)
and `linear_2` (4096 → 2048, bias). One LM token per 4 patches.

**Into the LM**: the prompt holds `<|vision_start|>`, then N copies of
`<|image|>` (id 125030), then `<|vision_end|>`, with N = grid_h · grid_w / 4.
The embeddings of the `<|image|>` positions are replaced by the projector's
rows. Positions stay 1D, with no M-RoPE, so **the LM forward pass is unchanged** except
that it must accept embedding rows in place of token ids.

*Calculated cost*: a 512×512 image gives a 32×32 patch grid, so 1024 patches
and 256 LM tokens. The encoder costs about 2 · 1024 · 160M ≈ 0.33 TFLOP, plus
attention (1024² · 64 · 16 heads · 6 layers · 4 ≈ 0.026 TFLOP). This is a
prompt-shaped (batched) workload: matmul-bound, not bandwidth-bound like
decode. The default `max_pixels` (16.7M px, 16384 LM tokens) is far beyond
what a phone should take, so the engine caps it with a `--image-max-tokens`
option (default 256, and HF can be given the same cap for the goldens).

### 1.2 Design decisions

- **The library takes decoded pixels** (`&[u8]` RGB8, width, height), not
  files. Image *decoding* is not inference. The CLI decodes PNG / JPEG with
  a crate (as it already uses `serde_json` / `tiny_http`), and the Android
  app passes a `Bitmap`'s pixels. `aether-infer` keeps `libc` as its only
  dependency.
- **Weights**: GGUF first (`LFM3-VL-2B-*.gguf` + `mmproj-LFM3-VL-2B-{F16,Q8_0}.gguf`,
  llama.cpp's split). That needs a second GGUF loaded beside the model, as
  llama.cpp's `--mmproj` does. HF safetensors later, if at all.
- **API** (`api.rs`, mirrored in the C ABI and the AAR): a chat message
  gets optional images. `Session` gets `prefill_embeddings` internally. The
  CPU path comes first; on GPU and DSP the encoder runs on the CPU at first
  and its rows are fed to the device's LM.
- **Bicubic resize**: written by hand to match torchvision's antialiased
  bicubic. Its golden is torchvision's output on fixed images. It is checked
  apart from the encoder, so a resize mismatch cannot hide an encoder bug
  (and the reverse).

### 1.3 Steps

| Step | Work | Check (external reference only) |
| --- | --- | --- |
| A0 | `tools/fetch_models.sh`: LFM3-VL-2B HF + GGUF + mmproj into `hostdata/lfm3-vl/`. `tools/hf_dump_lfm3_vl.py`: for 3 fixed test images (a photo, a chart, a 1×200-aspect strip), dump `pixel_values`, `grid_thw`, encoder output per layer, projector output, and the LM's logits for a fixed prompt | Script runs; goldens in `testdata/lfm3-vl/` (large ones regenerated, not committed) |
| A1 | `smart_resize` + bicubic + normalize + patchify in merge-block order (`model/vision/preprocess.rs`) | `pixel_values` equal to HF within 1e-5 (resize) / exact (layout) |
| A2 | mmproj GGUF loader (`clip.*` keys, the `lfm3vl` projector type, tensor names `v.blk.N.conv2d_*` etc.) | Every tensor present, shapes match `config.json` |
| A3 | Encoder on the CPU: patchifier, RMSNorm, the 2D depthwise conv with the block↔raster reorder, bidirectional GQA attention with axial RoPE and QK-norm (reusing the prompt-pass matmuls) | Per-layer hidden states against HF, rel. error < 1e-4 (f32 weights), < 1e-2 (F16 mmproj) |
| A4 | Projector (LayerNorm with bias, 2×2 concat, GELU-erf) | Projector rows against HF |
| A5 | Prompt assembly: `<|image|>` × N from the chat template, embeddings replaced at those positions; `Session` prefill from embedding rows | LM logits after an image prompt against HF (CPU, f32 / BF16 GGUF); top-1 equal to llama.cpp `llama-mtmd-cli` on the Q4_K_M GGUF |
| A6 | API + C ABI + CLI (`aether run --image PATH`, `--mmproj`); `aether serve` accepts OpenAI `image_url` parts (data URLs) | Greedy text on the 3 images matches `llama-mtmd-cli` (until a near-tie); serve check against llama-server |
| A7 | Phone: encoder speed on the CPU (prime cores, i8mm for Q8_0 mmproj), time to first token for a 256-token image; GPU / DSP LM decode after a CPU-encoded image | Same logits as the PC; numbers to `../Aether/results/phase-lfm3-vl/` |
| **CHECKPOINT A** | Review before Part B | |
| A8 (later) | Encoder on Vulkan (the matmuls already exist; new: 2D depthwise conv, bidirectional attention) | Against the CPU encoder |

## 2. Part B — Qwen3.5-0.8B / 2B (Gated DeltaNet hybrid, then its vision)

### 2.1 The architecture (from transformers `qwen3_5`, `config.json`)

0.8B: hidden 1024, 24 layers, `layer_types` = (3 × `linear_attention`,
`full_attention`) × 6, MLP 3584 (SwiGLU), vocab 248320, tied, RMSNorm eps
1e-6. There is also a 1-layer MTP head (`mtp_num_hidden_layers: 1`), which
is useful later for speculative decoding and ignored at first.

- **Full-attention layers**: 8 q / 2 kv heads, head_dim 256, QK-norm,
  **an output gate** (`attn_output_gate`), and partial RoPE (25 %, theta 1e7)
  with **interleaved M-RoPE** sections [11, 11, 10]. For text alone the 3
  position axes are equal, so it reduces to 1D RoPE; image tokens use
  (t, h, w) positions.
- **Gated DeltaNet layers** (`Qwen3_5GatedDeltaNet`): 16 heads with
  k/v dim 128. A causal depthwise **1D conv of width 4** runs over q/k/v (as
  in LFM3's conv layers), then L2-normalized q/k. The state is one 128×128
  matrix per head, updated per token by the gated delta rule
  `S ← α_t S + β_t (v_t − α_t S k_t) k_tᵀ`, with output `o_t = S q_t`. Then a
  gated RMSNorm (`Qwen3_5RMSNormGated`) and out_proj. The state is fixed:
  16 · 128 · 128 · 18 layers · 4 B ≈ 18.9 MB (f32, *calculated*), whatever
  the context length.
- The prompt pass uses the **chunked** form (`torch_chunk_gated_delta_rule`,
  chunk 64). Decode uses the recurrent form. Both are written from the
  equations in the reference, and both are checked against it.

### 2.2 Steps

| Step | Work | Check |
| --- | --- | --- |
| B0 | Fetch 0.8B (HF + GGUF Q4_K_M / Q8_0 / BF16); `tools/hf_dump_qwen35.py` | goldens |
| B1 | Tokenizer: Qwen3.5's `tokenizer.json` (pre-tokenizer of the Qwen family, 248k vocab) | Tokenizer corpus against HF `tokenizers` |
| B2 | GGUF `qwen35` loader; new `LayerKind::DeltaNet`; gated attention with partial 1D RoPE | Load + shapes |
| B3 | DeltaNet decode step (recurrent), CPU | Per-layer acts against HF, one token at a time |
| B4 | DeltaNet prompt pass (chunked) | Equal to B3 run token by token, **and** to HF's chunked output |
| B5 | Full model | Logits per step against HF; PPL / KL on wikitext against `llama-perplexity` |
| B6 | Qwen3.5 ViT + patch merger + M-RoPE positions for image tokens, on the image API from Part A | Encoder / logits against HF; text against `llama-mtmd-cli` |
| B7 | Phone: CPU decode / prompt; then 2B | `llama-bench` on the same phone |
| **CHECKPOINT B** | | |

## 3. Part C — Llama 3.2 1B / 3B (text)

1B: hidden 2048, 16 layers, 32 q / 8 kv heads, head_dim 64, vocab 128256,
tied, rope_theta 5e5 with `rope_scaling` `llama3` (factor 32, low/high freq
factors 1 / 4, original 8192).

| Step | Work | Check |
| --- | --- | --- |
| C0 | Fetch the unsloth copy (no gate) HF + GGUF; `tools/hf_dump.py` gains `llama3` | goldens |
| C1 | `llama3` RoPE frequency scaling in `Rope` (per-pair frequency, read from GGUF `rope_freqs` / HF `rope_scaling`), on CPU, Vulkan and Hexagon kernels | Logits against HF at positions > 8192 (the scaling only shows there) and < 8192 |
| C2 | Llama 3 pre-tokenizer regex (`llama-bpe`), the `<\|begin_of_text\|>` / header chat template | Tokenizer corpus against HF |
| C3 | Full model on CPU / GPU / DSP; 1B then 3B | PPL / KL vs llama.cpp; `llama-bench` on the phone |
| **CHECKPOINT C** | | |

## 4. After

- D1: Gemma 4 E2B's vision tower, on Part A's image API.
- D2: Qwen3.5's MTP head as a draft model for the existing speculative decoding.
- Video (LFM3-VL and Qwen3.5 both take it) is not planned.

## 5. Risks

- **Bicubic resize parity** with torchvision (antialias, edge handling).
  This is why step A1 is checked on its own.
- **LFM3-VL ships remote code** (transformers 5.22.1 has no `lfm3_vl`). The
  goldens script pins the HF revision and runs with `trust_remote_code`. A
  second reference is llama.cpp's `lfm3vl`.
- **DeltaNet numerics**: the chunked form with f32 accumulators can drift
  from the recurrent form over long prompts. B4 measures that against HF.
- **PC memory**: the 2B goldens in f32 are about 8 GB; one job at a time
  (`CLAUDE.md`, PC memory).
