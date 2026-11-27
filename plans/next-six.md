# Plan: the next six pieces of work

Written 2026-11-13 from `main` at `7773a31` (after the Qwen3-TTS merge, PR
#6). The engine facts below were read from the tree at that commit. The
model facts were read from the checkpoints' `config.json` and modeling code
on Hugging Face (2026-11-13); the earlier facts on LFM3-VL come from
`plans/new-architectures.md` (`df0fc7a`). The numbers come from the
learning repo's `../Aether/results/`. Numbers marked *calculated* are
arithmetic, not measurements. Anything marked *unverified* must be checked
in the task's first step before code depends on it.

| # | Task | Branch | Needs the phone | Size |
| --- | --- | --- | --- | --- |
| T1 | LFM3-VL-2B: images in chat | `lfm3-vl` | for speed (V7) | M |
| T2 | LFM3-Audio-2B: speech in, speech out | `lfm3-audio` | for speed (H9) | L |
| T3 | A smaller KV cache on the CPU (f16, then Q8_0) | `kv-f16` | baseline and speed | M |
| T4 | Text-to-speech follow-ups: energy, memory, speed | `tts-phone` | yes | S–M |
| T5 | GPU decode overhead (Gemma 4 first) | `gpu-decode` | yes | M |
| T6 | `aether serve`: Open WebUI, Docker image, time to first token | `serve-owed` | the TTFT row | S |

**Order.** T1 first, then T2, because T2 reuses T1's "chat message with
media" API. T3 does not depend on either. Do it before or after T1, but
not on the same branch, because both touch `model/transformer.rs`. Fit T4,
T5 and T6 in around the others: they are small, and T4 and T5 mostly need
the phone. A sensible sequence is **T6 → T1 → T3 → T2 → T4 → T5**. T6 is
a short warm-up on code that is already done. T3 goes before T2 so that
T2's long audio prompts get the smaller cache.

---

## 0. Rules for every task

These are from `CLAUDE.md` and how past branches were run.

- **One branch per task**, off the latest `main`. One commit per step, with
  the step's check in the commit message. When a task's checks pass, push
  and open a PR against `main`. **Do not merge without seshu's go.** Delete
  the branch after it is merged.
- **Engine code is written from scratch.** No code is copied from
  llama.cpp, transformers or any other engine. They are references to
  check numbers against. File formats (GGUF, mmproj) are followed from
  their descriptions.
- **Correctness comes from external references only:** HF `transformers`
  (or the checkpoint's own remote code) for every new model,
  numpy / PyTorch for kernels, llama.cpp for quantization formats,
  perplexity, KL and `llama-bench`. Never write a second implementation of
  our own as a test oracle. Generators go in `tools/`, goldens in
  `testdata/` (large ones are regenerated, not committed), host-only data
  in `hostdata/`.
- **Formatting and lints:** `cargo fmt` (max width 160), and `cargo clippy
  --workspace --all-targets -- -D warnings` clean on the host and on
  `--target aarch64-linux-android`. CI also builds with Rust 1.98 (the
  `rust-version`), so use no API newer than that (e.g.
  `AtomicUsize::try_update` is out).
- **The public surface is `api.rs`.** New user-facing functionality goes
  into the API, and the C ABI (`crates/aether-capi`, `include/aether.h`),
  the AAR (`android/aether`) and, where it fits, `aether serve` mirror it.
  Every other module stays `pub(crate)`.
- **Aether is an engine that other apps embed** (see the memory note
  "engine, not product"). Prefer explicit API inputs to implicit
  conveniences. One-time work (quantizing, importance matrices) goes in
  offline tooling that produces an artifact an app ships. For every
  feature, state what an app must ship (download size, load time, memory).
- **PC memory (23 GB):** run the full suite with `--test-threads=1`. Never
  run two big-model jobs at once (Gemma, LFM3 BF16, the TTS GGUF test, HF
  reference dumps). If Claude Code reports low memory, stop and wait.
- **The phone** (iQOO 13, SM8750, wireless adb, serial in
  `ANDROID_SERIAL`): `scripts/adb-run.sh` serializes runs (lock
  `/tmp/aether-phone.lock`). Check the SoC temperature before trusting a
  number. For every phone number, record: cores, temperature at start and
  end, battery or charger, and the clock caps (`scaling_cur_freq` of
  cores 0 and 6). On battery, the governor capped cores 0–5 at 2.40 GHz and
  6–7 at 2.44 GHz on 2026-11-12. Use cores 2–7 unless a step says
  otherwise.
- **Results:** each run's raw numbers and conditions go to
  `../Aether/results/` next to the plan they belong to. Each task's
  section in this file gets a "done" note with the numbers, as Part G's
  did in `plans/architectures-and-audio.md`.
- **Commits** end with the user's attribution lines. Never commit
  `perf.data`, binaries, `.venv` or `__pycache__`.

---

## T1. LFM3-VL-2B: images in chat

### Goal

`Session::chat` takes images with a user message, on LFM3-VL-2B (whose
language model is LFM3-1.7B, already on CPU, GPU and DSP). Today images go
in only through the decision API (`Session::decide_images`, Qwen3.5 with
the Qwen3-VL encoder). After T1, any app can send a picture and get an
answer back, through the API, the C ABI, the AAR, `aether run` and
`/v1/chat/completions`.

### What exists

- `crates/aether/src/image.rs`:
  - `Image::new(w, h, rgb)`.
  - `smart_resize`.
  - torchvision's antialiased bicubic `resize`, in fixed point.
  - `patches` in merge-block order (`Geometry`, `Patches`).
  - All of it is checked on every pixel against the Qwen3.5 processor.
- `crates/aether/src/model/vision.rs`: the Qwen3-VL ViT, loaded from
  llama.cpp's mmproj GGUF. It refuses any projector except
  `qwen3vl_merger` (`vision.rs:87`).
- `LoadOptions::mmproj` and `LoadOptions::image_max_tokens` (default 256)
  in `api.rs`. `Model::load` refuses an mmproj for any model without
  multimodal RoPE (`api.rs:327`).
- `decision::expand_images` and `Transformer::forward_batch_rows_mm`
  (given embeddings, with M-RoPE).
- `crates/aether/src/chat.rs`: `Message { role, content: String }`. There
  are no images in chat.
- `serve.rs`: `/v1/chat/completions` refuses `image_url` content parts
  (the test at `serve.rs:1322` asserts the refusal). `/v1/decide` takes
  data-URL images.
- `crates/aether-cli/src/images.rs`: data-URL and file decoding (PNG and
  JPEG) for the CLI.

### LFM3-VL-2B facts

From `config.json` (re-read 2026-11-13) and `modeling_lfm3_vl.py`
(`df0fc7a`):

- **Model:** `lfm3_vl`. Licence: LFM Open License v1.0. 1.92B parameters:
  the 1.73B LM, a 164M encoder and a 25M projector.
  - `text_config`: 24 layers, hidden 2048, vocab 128000, and the same
    `layer_types` as LFM3-1.7B. V0: the same config as LFM3-1.7B's except
    `max_position_embeddings` (128000 against 262144) and an added
    `initializer_range`; the weights are fine-tuned, so they differ.
- **Preprocessing** (`Lfm3VlImageProcessor`; `processor_config.json`):
  - Patch 16, merge 2, temporal 2. `resample: 3` (bicubic). Mean and std
    0.5; rescale by 1/255.
  - `size.shortest_edge` 65536 and `longest_edge` 16777216 are *pixel
    counts* (`smart_resize`'s min and max), with sides multiples of 32.
  - Patches go in merge-block order and are flattened as
    `[channel, temporal (the frame repeated), 16, 16]`, 1536 values.
  - So this is the same pipeline as Qwen3.5's, with different bounds.
    Verify that `image::patches` gives LFM3-VL's `pixel_values` unchanged.
- **Encoder** (`lfm3_vl_vision`): 14 layers, hidden 1024, MLP 2560 (SwiGLU:
  `w2(silu(w1 x) * w3 x)`).
  - `layer_types`: `C C A C A C A C A C A C A C` (8 conv, 6 attention).
    Pre-norm (RMSNorm), no sandwich norm.
  - Patchifier: Linear 1536 → 1024, no bias, then an RMSNorm
    (`embedding_norm`).
  - Attention: bidirectional, 16 q / 8 kv heads, head_dim 64, QK-RMSNorm
    per head. Axial 2D RoPE (theta 1e6): the first half of each head
    turns with the patch's row, the second half with its column, in
    rotate-half layout.
  - Conv: `in_proj` 1024 → 3072 gives `B, C, x`; then `u = B * x`; then
    a **depthwise 3×3 2D convolution**, zero-padded, over the patch grid
    in raster order. Tokens are stored in merge-block order, so they are
    reordered around the conv. Then `out_proj(C * conv(u))`.
- **Projector:** LayerNorm (eps 1e-6, with bias) per 1024-vector, then each
  2×2 block concatenated to 4096, then `linear_1` 4096 → 4096 (bias), erf
  GELU, `linear_2` 4096 → 2048 (bias). One LM token per 4 patches.
- **Prompt:** `<|vision_start|>` (125009), N × `<|image|>` (125030), then
  `<|vision_end|>` (125010), with N = grid_h · grid_w / 4. The rows at
  the `<|image|>` positions are replaced by the projector's rows.
  **Positions stay 1D (no M-RoPE)**, so the LM forward pass is LFM3's,
  fed embedding rows.
- **Files:**
  - `LiquidAI/LFM3-VL-2B` (safetensors, remote code).
  - `LiquidAI/LFM3-VL-2B-GGUF`: BF16, F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M,
    QAD-Q4_0, NVFP4, and `mmproj-LFM3-VL-2B-{BF16,F16,Q8_0}.gguf`.
  - V0: the mmproj's `clip.projector_type` is `lfm3vl` (see "V0
    findings" below for its keys and tensors).
- **Cost** (*calculated*): a 512×512 image is a 32×32 patch grid: 1024
  patches, 256 LM tokens, about 0.33 TFLOP in the encoder. It is
  matmul-bound, like a prompt pass.

### V0 findings (2026-11-13)

- **Pins:** HF `LiquidAI/LFM3-VL-2B` at `23387be`, GGUF repo at `1add221`,
  in `hostdata/lfm3-vl/{hf,gguf}/`. Sizes: checkpoint 3,836,417,920 B;
  Q4_K_M 1,099,627,808 B; Q8_0 1,846,238,496 B; mmproj F16 378,996,032 B;
  mmproj Q8_0 203,031,872 B. So an app ships about 1.3 GB (Q4_K_M + Q8_0
  mmproj) or 1.48 GB (with the F16 mmproj).
- **LM GGUF:** architecture `lfm3`, 287 tensors: LFM3's own loader.
- **mmproj** (`clip`, 139 tensors): `clip.vision.projector_type` `lfm3vl`;
  `embedding_length` 1024, `feed_forward_length` 2560, `block_count` 14,
  `head_count` 16, `head_count_kv` 8, `layer_norm_epsilon` 1e-5,
  `spatial_merge_size` 2, `patch_size` 16, `projection_dim` 2048,
  `image_min_pixels` 65536, `image_max_pixels` 16777216, mean and std 0.5.
  No key says which layers attend: a layer is attention when it has
  `attn_q` (layers 2, 4, …, 12), conv otherwise. Tensors:
  - `v.patch_embd.weight` and `.weight.1`: the patchifier's 1536 columns
    split into its two temporal halves (each `[1024, 3, 16, 16]`), summed
    at load for a still image, as the Qwen3.5 mmproj's;
  - `v.embedding_norm.weight` (RMSNorm);
  - per layer: `ln1` (operator norm), `ln2` (FFN norm), `ffn_gate` (w1),
    `ffn_up` (w3), `ffn_down` (w2); attention layers `attn_{q,k,v,out}`
    and `attn_{q,k}_norm` (64); conv layers `conv2d_in_proj` (1024 →
    3072), `conv2d_spatial` (`[1024, 1, 3, 3]`, F32), `conv2d_out_proj`;
  - projector `mm.input_norm.{weight,bias}`, `mm.0` (4096 → 4096, bias),
    `mm.2` (4096 → 2048, bias).
- **The projector is Qwen3.5's merger** under other names (LayerNorm per
  patch, 2×2 concat, linear, erf GELU, linear), and the axial RoPE is the
  Qwen3-VL encoder's (16 frequencies `θ^(-2j/32)`, the first 16 pairs with
  the patch row, the next 16 with its column, rotate-half), with θ 1e6.
  The new parts are the blocks: RMSNorm (`w · x`), SwiGLU, GQA with
  QK-norm, the gated depthwise 3×3 conv.
- **Pixels:** `Lfm3VlImageProcessor` is Qwen2-VL's pipeline (same
  `smart_resize`, bicubic, merge-block patch order), with `pixel_values`
  flattened `[c, t, y, x]` (the frame twice).
- **Goldens** (`tools/hf_dump_lfm3_vl.py` → `testdata/lfm3-vl/`): the
  prompt "Describe the image in one sentence." with each image, the
  template rendered with `enable_thinking=False`:
  `<|startoftext|><|im_start|>user\n<|vision_start|><|image|>…<|vision_end|>`
  text `<|im_end|>\n<|im_start|>assistant\n<think></think>` (the image
  before the text).

  | image | size | grid | patches | image tokens | prompt ids |
  | --- | --- | --- | --- | --- | --- |
  | scene | 512×512 | 32×32 | 1024 | 256 | 276 |
  | chart | 512×512 | 32×32 | 1024 | 256 | 276 |
  | strip | 1024×128 | 8×64 | 512 | 128 | 148 |
  | icon | 40×40 (to 256×256) | 16×16 | 256 | 64 | 84 |

  Greedy is 32 tokens with `min_new_tokens=32`, so HF suppresses the end
  tokens until then: the chart's answer runs past where it would stop
  ("…at 100%.\n\n\nThe bar chart shows"). The engine's check masks the
  same token (`eos_token_id` 124900, the only one configured) for the
  32 steps.
- **Code decision:** the merger and the geometry stay in `vision.rs`,
  shared; the encoder blocks become an enum there (Qwen3-VL's, and
  LFM3-VL's in a new `model/vision_lfm3.rs`). The LM side is a chunked
  batch pass with given embedding rows and plain 1D positions (the
  `Multimodal` struct with no positions already does this per chunk).

### Design

- **API:**
  - Add `images: Vec<Image>` to `chat::Message`, with constructors
    (`Message::user(text)`, `Message::user_with_images(text, images)`) so
    callers don't depend on the struct literal. Images go before the
    message's text, as the HF chat template puts them. Check the template
    in V0.
  - `Session::chat` encodes the images on the session's threads; the
    timing includes the encoding.
  - `Session::has_vision()` already exists.
  - `LoadOptions::mmproj` accepts an LFM3-VL mmproj with an LFM3 model,
    and refuses mismatched pairs with `InvalidInput`.
- **Code:**
  - Decide in V0 whether `vision.rs` becomes an enum over two encoders
    or the LFM3-VL encoder gets its own file (`model/vision_lfm3.rs`)
    behind a small `VisionEncoder` trait. Either way,
    `decide_images` keeps working unchanged.
  - The LM side needs "prefill with embedding rows" for LFM3's 1D
    positions. Check whether `forward_batch_rows_mm` covers it with
    positions `0..n`, or whether a plain `forward_batch_embeds` is
    cleaner.
- **Backends:** the encoder runs on the CPU. On the GPU and the DSP, chat
  with images returns `Unsupported` in the first version. Feeding the
  CPU's rows to the device LM is V8, optional.
- **Surfaces:**
  - C ABI: `aether_open_vision` already exists; add images to the chat
    call (an `AetherImage` array per message, or one array plus
    per-message counts; choose what reads best in `aether.h`).
  - AAR: `Aether.openVision` exists; add bitmaps to chat messages.
  - CLI: `aether run --mmproj F --image PATH` (repeatable).
  - Server: `/v1/chat/completions` accepts OpenAI's `image_url` parts as
    data URLs. Remote URLs stay refused; the server does not fetch.
- **What an app ships:** the LFM3-VL GGUF (Q4_K_M: about 1.1 GB, as LFM3)
  plus the mmproj (F16: about 0.38 GB *calculated* from 189M params; Q8_0
  about half). Record the real sizes.

### Steps

| Step | Work | Check (external only) |
| --- | --- | --- |
| V0 | Fetch into `hostdata/lfm3-vl/`: HF checkpoint, Q4_K_M and Q8_0 GGUFs, F16 and Q8_0 mmproj. Read the mmproj's keys and tensor names; diff `text_config` against LFM3-1.7B's. Write `tools/hf_dump_lfm3_vl.py` (transformers with remote code, f32 on the CPU): for 4 fixed images (a photo, a chart, a 1:8 strip, a tiny 40×40 icon) at a 256-token cap, dump `pixel_values`, the grid, every encoder layer, the projector rows, the full prompt ids from the chat template, the LM logits of the prompt's last position, and 32 greedy tokens. Record the findings in this section | the script runs; the goldens exist; the facts marked *unverified* above are confirmed or corrected here |
| V1 | Preprocessing with LFM3-VL's bounds through `image::patches` | `pixel_values` equal to HF (exact layout, resize ≤ 1e-5) on all 4 images |
| V2 | mmproj loader for LFM3-VL | every tensor present with the shape `config.json` implies; a wrong projector type is refused with a clear error |
| V3 | Encoder on the CPU: patchifier and norm, conv layers (raster reorder, depthwise 3×3), attention (QK-norm, axial RoPE, bidirectional GQA), MLP. Reuse the prompt-pass matmuls | per-layer hidden states against V0: relative error < 1e-4 with an f32 mmproj (made from HF safetensors, host only); < 1e-2 with the F16 mmproj |
| V4 | Projector and the prompt: `<|image|>` expansion, rows into LFM3's prefill | prompt ids equal to HF's template; last-position logits against V0 (f32: < 1e-4 relative to the largest logit); 32 greedy tokens equal on all 4 images (f32); with Q8_0 GGUF + F16 mmproj, the same answer text on at least 3 of 4, and any divergence at a near-tie (record the gap) |
| V5 | API and surfaces: `Message` images, `Session::chat`, C ABI, AAR, `aether run --image`, `/v1/chat/completions` `image_url` data URLs; update the refusing test | an api test through `Session::chat` matches V4; a C ABI test; the server test sends a data URL and gets V4's greedy text; the `openai` Python package with an image part works against `aether serve` |
| V6 | Second reference: `llama-mtmd-cli` with the same GGUF and mmproj (build it if missing) | the same greedy text on the 4 images, or a recorded explanation |
| V7 | Phone: encode time per image (256 and 64 token caps), prompt and decode speed with an image in the prompt, peak RSS, on cores 2–7 | numbers recorded with conditions; the AAR test for chat with a bitmap passes on the phone |
| V8 (optional) | GPU / DSP: encoder on the CPU, rows fed to the device LM | the device's greedy text equals the CPU's on V4's images (Q8_0), else an explained difference |

**Progress (2026-11-13):** V0–V6 done on branch `lfm3-vl`, docs written
(`docs/vision.md`, `c-api.md`, `serve.md`, `android/README.md`); results in
`../Aether/results/next-six/t1-lfm3-vl/`.
- V1: pixels equal HF's exactly. V3: every encoder layer and the projector
  within 2.3e-5 (f32 and F16 mmproj).
- V4: bf16 LM + f32 mmproj: last logits within 3e-6, 32 greedy tokens equal
  on 4 of 4. Q8_0 + F16: 3 of 4; the strip leaves HF at step 17, gap 0.31.
- V5: `Session::chat` with `Message::user_with_images`; the session tracks
  which image is where in its cache (a pixel hash) so a next turn reuses
  it; C ABI `aether_chat_vision` (+ `_prompt_len`, `AetherVisionMessage`);
  `aether run --mmproj --image`; `image_url` data URLs in the server
  (`tools/serve_vision_check.py` with the `openai` package); the AAR's
  `Message.images` (built; its instrumented test `VisionChatTest` waits for
  the phone).
- V6: llama-mtmd-cli cannot turn reasoning off, so llama-server (same mtmd)
  was the reference: it leaves HF only at near-ties (0.10–0.31 in HF's
  logits), including the strip's, where it gives Aether's text.
- V7 (2026-11-14, iQOO 13, cores 2–7, Q4_K_M LM + Q8_0 mmproj, on the
  charger, 46–62 °C): a 256-token image's prompt 3.65–3.80 s (276 tokens;
  the encoding about 1.2–1.4 s of it, against `aether bench`'s text pp276
  at 113 tok/s), 64 tokens 0.96–1.10 s; decode 43–46 tok/s with the image
  (44 without); peak RSS 1.53–1.55 GB (1.32 GB text only). Q4_K_M's icon
  answer is transformers' greedy one. The AAR's `VisionChatTest` passes
  (4.5 s and 3.0 s), split in two because the phone's vendor freezer
  freezes an instrumentation process about 10 s after it starts. Numbers
  in `docs/vision.md`; raw output in `../Aether/results/next-six/t1-lfm3-vl/`.

**Done when** V0–V7 pass and the docs say how to ship image chat: a new
`docs/vision.md` (or a section in `getting-started.md`), plus
`docs/c-api.md`, `docs/serve.md` and the Kotlin docs.

**Out of scope:** video (`video_token_id` 125029, `video_processing_lfm3_vl.py`),
Gemma 4's own vision tower, and fetching remote image URLs in the server.

---

## T2. LFM3-Audio-2B: speech in, speech out

### Goal

One model that hears and speaks, in this order of value:
1. **Audio in, text out:** ASR in 18 languages ("Perform ASR in
   `<language>`."), and questions about a recording.
2. **Text or audio in, speech out:** TTS, and replies in speech.
3. **Interleaved replies:** text and speech in one reply, for a voice
   assistant (voice chat is English only, per the model card).

LFM3-Audio is plan Part H in `plans/architectures-and-audio.md`. This
section replaces that section's sketch.

### LFM3-Audio-2B facts

Read 2026-11-13 from `config.json`, `audio_tokenizer/config.json`,
`generation_config.json`, `modeling_lfm3_audio.py` and
`modeling_liquid_codec.py` on HF.

- **Model:** `lfm3_audio`, `Lfm3AudioForConditionalGeneration`. Licence:
  LFM Open License v1.0. About 2B parameters. Context 32K. Needs
  `transformers >= 5.20.2` (`tools/.venv` has 5.22.1).
- **Files:**
  - `LiquidAI/LFM3-Audio-2B`: `model.safetensors`, the codec in
    `audio_tokenizer/model.safetensors`, remote code.
  - `LiquidAI/LFM3-Audio-2B-GGUF`: BF16, F16, Q8_0, Q4_0 and Q4_K_M, each
    with a matching `mmproj-LFM3-Audio-2B-*.gguf`.
  - *Unverified:* what the mmproj holds (encoder, projector, depth
    decoder, codec?) and under which names. Read it in H0. Also check
    whether llama.cpp's `mtmd` runs this model; if it does, it is the
    second reference for ASR text.
- **Input features:** log-mel, 16 kHz, 128 mels, n_fft 400, window 400,
  hop 160, periodic Hann window, `center: false`, power 2, slaney scale
  and norm, f 0–8000.
  - Then log10, floored at −12, then `(x + 4) / 4`. Right-padded to a
    multiple of 160 after a 400-sample offset; at least 400 samples.
  - This is close to Whisper's `audio::LogMel` (also 128 slaney mels,
    log10, `(x + 4) / 4`), but **not equal**: there is no centre padding,
    and the floor is fixed instead of `max − 8`. Parameterize, don't fork.
- **Audio encoder:**
  - Downsampler, 8× in time (100 mel frames per second becomes 12.5
    tokens per second), each step a stride-2 kernel-3 padding-1 2D conv
    with SiLU after it:
    - `conv_in`: 1 → 256 channels.
    - `conv_mid`: depthwise (groups 256), then the 1×1 `lin_mid`.
    - `conv_end`: depthwise, then the 1×1 `lin_end`.
    - `lin_out`: a 1×1 Conv1d over (128 mels / 8) × 256 = 4096 values
      → 768.
  - Then an **LFM2** model: 17 layers, hidden 768, MLP 2560, 8 heads /
    4 kv, `conv_L_cache` 3, no token embedding. Layer types:
    `c c A c c A c c A c c A c c A A A`.
  - Attention is **causal with a sliding window of 32** encoder tokens.
  - It is streamable: the reference's `stream()` encodes complete
    stride-8 windows with 7 frames of lookahead.
- **Audio projector:** LayerNorm(768), `linear_1` 768 → 2048, GELU,
  `linear_2` 2048 → 2048. The rows replace audio placeholder tokens in
  the prompt.
- **LM:** LFM3, 24 layers, hidden 2048, `layer_types` like LFM3-1.7B,
  sandwich norm, sliding window 256, vocab 128000.
  - Ids: bos 124894, eos 124900 (and 125014 in `generation_config`), pad
    124893.
  - Text sampling defaults to greedy.
- **Speech out:** 12 codebooks per 80 ms frame (12.5 Hz), 2017 entries
  each (`audio_vocab_size`; 8·7·6·6 = 2016 FSQ codes, plus, *probably*,
  an end-of-audio code: check in H0).
  - **Audio into the LM:** a speech frame enters as the *sum* of its 12
    codebooks' rows from one shared table (`codebook_embedding`, row
    `code + 2017 · codebook`).
  - **Depth decoder:** predicts one frame from the LM's hidden state h.
    - `depth_linear` 2048 → 12 × 1024 gives one slot per codebook.
    - Each slot adds its code's embedding, or a learned
      `mask_embedding` if that codebook is still hidden.
    - Then a **3-layer bidirectional LFM3** over the 12 slots: hidden
      1024, MLP 2816, 32 heads / 8 kv, head_dim 32, all attention, RoPE
      theta 1e6.
    - Then per codebook: RMSNorm, then logits through that codebook's
      own embedding table (tied).
  - **MaskGIT sampling:** `maskgit_steps` 3. Each frame draws a random
    order of the 12 codebooks (`torch.randperm`) and reveals them over 3
    passes, each pass running the depth decoder with the hidden ones
    masked.
  - Audio sampling defaults: temperature 1.0, top-k 128, repetition
    penalty 1.1 over a window of 4096.
- **Generation modes:**
  - Text is the default.
  - `<|audio_start|>` switches to speech until the depth decoder emits
    an end-of-audio frame.
  - `<|mixed_start|>` switches to blocks of 6 text tokens and 12 speech
    frames (`interleaved_n_text` / `interleaved_n_audio`) until
    `<|text_end|>` closes the text; the rest of the speech then ends with
    an end-of-audio frame.
  - Text-only replies set `suppress_mixed` and `suppress_audio_out`.
  - The prompt formats are in `chat_template.jinja` (218 lines).
- **LiquidCodec decoder** (24 kHz, 1920 samples per frame):
  - FSQ decode: each code becomes 4 levels from `[8, 7, 6, 6]`, scaled to
    [−1, 1]. 12 × 4 = 48 values, then `project_out` 48 → 256, then
    `from_quantizer` 256 → 512.
  - Nearest-exact upsampling ×6 (`stft_frame_stack`).
  - An **LFM3 model**: 8 layers, hidden 512, MLP 2304, 8 heads / 2 kv.
    Attention at layers 2, 4 and 6, with a sliding window of 30; conv
    elsewhere.
  - Then `lin` 512 → 2 × 641 gives log-magnitude and angle; then
    `polar(exp(logmag), angle)`.
  - iSTFT: n_fft 1280, hop 320, periodic Hann window, overlap-add
    divided by the summed squared-window envelope.
  - It streams with a cache (`LiquidCodecStreamingCache`).

### H0 findings (2026-11-13)

- **Pins:** HF `LiquidAI/LFM3-Audio-2B` at `2d6c1f9`, GGUF repo at
  `39670cb`, in `hostdata/lfm3-audio/{hf,gguf}/` (`hostdata/lfm3-audio/fetch.sh`
  fetches in 256 MiB ranges; the Xet download stalled twice). Sizes:
  checkpoint 4,004,729,320 B (BF16); LM Q4_K_M 1,099,626,016 B, Q8_0
  1,846,236,704 B; mmproj F16 570,846,400 B, Q8_0 303,811,840 B, Q4_K_M
  172,418,048 B. So an app ships **1.40 GB** (Q4_K_M + Q8_0 mmproj) or
  1.27 GB (both Q4_K_M).
- **LM GGUF:** architecture `lfm3`, 287 tensors: LFM3's own loader.
- **The mmproj holds everything else** (`clip`, 319 tensors), so nothing
  needs `aether quantize`:
  - the encoder (`clip.audio.projector_type` `lfm3a`): `a.conv1d.{0,2,3,5,6}`
    (conv_in, conv_mid, lin_mid, conv_end, lin_end; F32), `a.pre_encode.out`
    (lin_out), `a.blk.*` (LFM2: `ln1`/`ln2`, attention `attn_{q,k,v,out}` +
    `attn_{q,k}_norm` at layers 2, 5, 8, 11, 14, 15, 16, conv `conv_pw1` /
    `conv_dw` (width 3) / `conv_pw2` elsewhere, `ffn_{gate,up,down}`),
    `a.post_ln` (final norm), projector `mm.a.mlp.{0,1,3}`;
  - the depth decoder (`clip.gen.audio.projector_type` `lfm3a_gen`):
    `a.gen.code.proj_in` (depth_linear, bias), `mask_embd`, `embd`
    (`[12][2017][1024]`, the per-codebook tables, tied heads), `head_norm`
    (`[12][1024]`), `blk.{0,1,2}` (LFM3 attention with `attn_gate`),
    `output_norm`, and `out_embd` (`[12 · 2017][2048]`: the LM-side
    codebook table, for frames fed back);
  - the codec decoder `a.gen.wav.*`: `quant.first.codebook` (the FSQ table,
    `[2016][4]`), `quant.first.out_proj` (48 → 256), `tfm.in_proj` (256 →
    512, `from_quantizer`), `tfm.blk.*` (8 LFM3 blocks with
    `attn_post_norm` / `ffn_post_norm`: the sandwich; conv width 7;
    attention at 2, 4, 6), `tfm.output_norm`, `tfm.out_proj` (512 → 1282).
  - Keys carry the encoder's and the depth decoder's shapes, the window
    (32) and the speech sampling defaults; not the RoPE bases (1e6 for all
    three), the codec's shape or MaskGIT's 3 passes, which the engine
    takes from the checkpoint's config.
- **Corrections to the facts above:** the encoder's MLP is **1792** wide
  (LFM2's `block_auto_adjust_ff_dim` turns 2560 into 1792), not 2560. The
  end-of-audio code is **2016** (`audio_eos_code`); a frame with it in any
  codebook ends the speech and is fed back as twelve 2016s. MaskGIT's
  schedule is 4, 4, 4 codebooks. The LM template adds no `<think>` block.
- **The F16 mmproj is the checkpoint's values:** the checkpoint is BF16,
  and BF16 values in F16's range convert exactly. The checks hold it to the
  f32 tolerance; no f32 mmproj is needed. For the LM, a BF16 GGUF converted
  with llama.cpp's `convert_hf_to_gguf.py` (host only) is exact.
- **llama.cpp** (`d02b4c0d6`) has the model in `mtmd` (`lfm3a`, `lfm3a-gen`):
  the second reference for H4 / H8.
- **Goldens** (`tools/hf_dump_lfm3_audio.py` → `testdata/lfm3-audio/`): 4
  ASR clips (jfk and librispeech-1 from `testdata/audio`; Chinese and French
  spoken by Qwen3-TTS through `aether speak`, resampled with ffmpeg, in
  `hostdata/lfm3-audio/clips`). The reference transcribes all four
  correctly. 3 TTS prompts (two English, one Chinese; greedy speech ends by
  itself after 41, 37, 23 frames) and 2 interleaved replies (83 and 96 slots).
- **The reference's features are f32:** at near-silent mel bins (energy
  ~1e-10) its STFT is loose. An f64 numpy run of the same pipeline differs
  from it by 1.27e-3, as ours does; H1's check allows that.

### Progress (2026-11-14, branch `lfm3-audio`)

| Step | State |
| --- | --- |
| H0 | done (above) |
| H1 | done: features within 2e-3 worst (the reference's own f32 looseness) |
| H2–H4 | done: encoder ≤ 1.3e-6 (F16), ≤ 2e-2 (Q8_0); greedy ASR identical on all 4 clips with the BF16, Q8_0 and Q4_K_M LMs |
| H5 | done: `Session::chat` with clips, `Transcriber::from_model`, C ABI, CLI (`--mmproj`), server (the `openai` package transcribes JFK exactly against `aether serve -m LFM3-Audio --mmproj …`, on the PC and on the phone; `input_audio` parts in `/v1/chat/completions`), AAR (`AudioChatTest` passes on the phone) |
| H6 | done: depth logits ≤ 9.6e-7; Q8_0 tables read in place |
| H7 | done: SNR 114–118 dB; streamed = whole ≤ 1e-6 |
| H8 | done: Whisper small on 24 sampled clips (6 English and 2 Chinese texts, 3 seeds), English letter errors 0.18% for the reference (f32) and 0% for the engine (Q4_K_M on the phone), Chinese character errors 1.11% for both (one character each); greedy codes and interleaved slots identical with the reference's orders; `Synthesizer::from_model`, `Session::chat_speech` (`SpeechEvent`), C ABI, CLI, server, AAR; Whisper base hears the API's sampled speech word for word |
| H9 | done on the phone, Q4_K_M LM + Q8_0 mmproj, 6 threads (cores 2–7), on battery: ASR 4.7–6.0× real time (jfk 11 s in 1.84 s), transcripts identical; TTS 1.9–2.1× real time, first audio 283–363 ms; voice chat first text 212–418 ms, first audio 348–550 ms, speech 1.6–2.1× real time; peak RSS 1.35–1.58 GB. The AAR's `AudioChatTest` (3 tests: a clip in, speech out, the refusals) passes in 6.4, 6.9 and 3.0 s. Raw: `../Aether/results/next-six/t2-lfm3-audio/` |

Decisions taken here (open to change): LFM3-Audio is reached from a loaded
`Model` (`Transcriber::from_model`, `Synthesizer::from_model`), so an app
loads the 1.4 GB once for chat, ASR and TTS; the C ABI mirrors it with
`*_from_session`. `chat_speech` replaces the session's cache (no reuse
across calls yet). Audio-model chats map `thinking` to the card's prefills
(`<think>`, `<think></think>`, nothing by default). `/v1/chat/completions`
takes `input_audio` parts (base64 WAV, 16 kHz). Not done: the encoder's
streaming input (H10), llama.cpp's mtmd as the second reference. On the PC
the x86 path runs any LFM3 at about 8 tokens a second, and TTS at 0.2× real
time; the phone's numbers are H9's.

The iQOO 13's vendor freezer (`fast_freezer` in the events log) freezes an
instrumentation process about 10 s after it starts and ignores `am unfreeze
--sticky`; a longer AAR test never reports and later dies. `AudioChatTest`
is therefore three tests, each run as its own `am instrument -e class
dev.aether.AudioChatTest#NAME`.

### What exists to reuse

- LFM3 on CPU, GPU and DSP (`Arch::Lfm3`; `plans/lfm3.md`). Check whether
  the LFM2 encoder fits the same layer code with different
  hyperparameters: LFM2 has no sandwich norm and `conv_L_cache` 3.
- `audio.rs`: `Audio`, `LogMel` (Whisper).
- `Transcriber` and `TranscribeStream` (`api.rs`), and `Synthesizer` with
  its streaming callback.
- The serve endpoints `/v1/audio/transcriptions` and `/v1/audio/speech`.
- WAV I/O, and the Whisper-small intelligibility scoring from G6
  (`hostdata/whisper-small`, `tools/.venv`).
- T1's "message with media" API (`Message` with images). Audio follows the
  same shape.

### Design

- **Weights:** LiquidAI's GGUF and mmproj first, as T1. If the mmproj
  lacks the depth decoder or the codec, write one GGUF with
  `aether quantize`, as Qwen3-TTS does (`qwen3tts::write_gguf`): the
  artifact an app ships is **one file, or a model plus an mmproj**, never
  a checkpoint directory.
- **API, in phases:**
  1. Audio in: `Message` gets `audio: Vec<Audio>`, encoded into the
     prompt. `Session::chat` gives text. `Transcriber::load` also accepts
     LFM3-Audio, so the existing transcription surfaces get it for free.
     Whether that is worth it is a V0-style decision in H0.
  2. Speech out: `Synthesizer::load` accepts LFM3-Audio (TTS from text,
     same `speak` and callback).
  3. Mixed: a new `Session` call that streams text pieces and audio
     chunks through one callback with an enum event
     (`Text(&[u8])` / `Audio(&[f32])`). C ABI and AAR mirror it.
- **Reproducibility:** MaskGIT's random order makes sampled audio
  irreproducible across engines. Goldens therefore fix the order:
  - The dump script records the reference's `randperm` per frame (seed
    it, and capture the orders).
  - The engine gets a test-only hook to take a given order.
  - Greedy runs use `audio_top_k` 1.
- **Backends:** CPU first. The LM can later run on the GPU or the DSP
  (it is LFM3), with the encoder, depth decoder and codec on the CPU, as
  T1's V8.

### Steps

| Step | Work | Check (external only) |
| --- | --- | --- |
| H0 | Fetch `hostdata/lfm3-audio/` (HF checkpoint, Q4_K_M, Q8_0, F16 GGUFs and mmprojs). Read every mmproj key and tensor name; check what the end-of-audio code is; check llama.cpp `mtmd` support. Write `tools/hf_dump_lfm3_audio.py` (f32, CPU). For 4 clips (2 English, 1 Chinese, 1 French; reuse Whisper's test clips where possible), dump log-mel, downsampler output, every encoder layer, projector rows, prompt ids, and the greedy ASR text. For 3 TTS prompts, dump LM hidden states per frame, the MaskGIT orders, depth-decoder logits per pass, the codes, the codec's stages and the waveform. Write the findings into this section | goldens exist; *unverified* facts settled |
| H1 | Log-mel with LFM3-Audio's parameters (parameterize `LogMel`) | features equal to the reference ≤ 1e-5; Whisper's goldens still pass unchanged |
| H2 | Downsampler (2D convs as matrix products over windows, depthwise convs, SiLU, `lin_out`) | output ≤ 1e-4 relative error |
| H3 | Audio encoder: LFM2 stack with causal sliding-window attention (32) | every layer ≤ 1e-4 (f32), last layer ≤ 1e-2 (F16 / Q8_0 mmproj) |
| H4 | Projector, audio placeholders in the prompt, ASR | prompt ids equal; greedy ASR text equal to the reference on all 4 clips (f32), and Whisper-style WER against the reference transcript for Q8_0 / Q4_K_M |
| H5 | API phase 1 (audio in messages; `Transcriber` on LFM3-Audio); C ABI; AAR; `aether transcribe -m`; server transcription endpoint | API test equals H4; the `openai` package's transcription call works against `aether serve --whisper LFM3-Audio` (or a new `--asr` flag if the name misleads) |
| H6 | Depth decoder: `depth_linear`, mask embedding, 3-layer bidirectional LFM3 over 12 slots, tied per-codebook heads; MaskGIT with a given order | per-pass logits ≤ 1e-4 against H0's dump (f32), with the reference's codes and masks fed in; greedy codes equal with H0's orders |
| H7 | LiquidCodec decoder: FSQ decode, projections, ×6 upsampling, the 8-layer LFM3 with window 30, iSTFT with envelope division; streaming in chunks | waveform SNR ≥ 100 dB against the reference for the same codes (f32); the streamed audio equals the whole decode ≤ 1e-6 |
| H8 | Speech out (API phase 2): TTS through `Synthesizer`; audio frames fed back to the LM as summed codebook rows; end of audio; sampling with audio top-k 128 and repetition penalty 1.1/4096. Then phase 3: interleaved replies (the 6/12 blocks), the event callback, C ABI, AAR, `aether speak -m`, `/v1/audio/speech` | greedy codes equal to the reference for the 3 TTS prompts (f32, fixed orders); Whisper-small intelligibility on 24 sampled clips no worse than the reference's own audio by more than G6's margins; interleaved: the reference's text and codes for 2 prompts with fixed orders |
| H9 | Phone: ASR real-time factor; TTS real-time factor and first-audio latency; interleaved reply latency; peak RSS; on Q4_K_M | numbers with conditions; AAR tests for audio in and speech out pass on the phone |
| H10 (optional) | Streaming input: the encoder's streaming cache (7-frame lookahead, bounded left context), `TranscribeStream` on LFM3-Audio | streamed encoder rows equal to the whole-clip rows (the reference's `stream()` as the golden) |

**Done when** H0–H9 pass and `docs/speech.md` and
`docs/text-to-speech.md` cover LFM3-Audio: what to ship, the sizes, the
three modes.

**Risks:**
- The remote code may change on HF. Pin the revision hash in the dump
  script.
- The interleaved generation rules are long (`_generate`, about 400
  lines). Port the *behaviour*, checked by goldens, not the code.
- Memory: LM + encoder + depth decoder + codec on a phone. Measure peak
  RSS in H9 before promising anything.

---

## T3. A smaller KV cache on the CPU (f16, then Q8_0)

### Goal

The CPU cache is f32 today. f16 halves its memory and the bytes attention
reads every token, as llama.cpp's default cache does. Q8_0 roughly halves
it again. f32 stays selectable and bit-identical to today.

### Starting point

`plans/kv-cache.md` (2026-11-04) holds the method, steps C0–C5 and the
review checklist. **Follow it, with these updates:**

- It predates several models. The CPU models with a KV cache are now:
  - llama2.c, SmolLM2, Qwen2.5, Llama 3.2, Qwen3 dense;
  - Qwen3.5 (full-attention layers only; the Gated DeltaNet layers keep
    a recurrent state, which is out of scope);
  - Gemma 3 and Gemma 4 (sliding rings);
  - LFM3 (full and sliding attention layers);
  - Qwen3-TTS's talker and code predictor (they run on `Transformer`).
  
  Whisper and Moonshine keep their own caches: leave them out, but list
  them in the write-up.
- Find every place that writes or reads `State::key_cache` /
  `value_cache` (`model/transformer.rs`: about lines 912, 1090, 1164,
  1255 and 1269 at `7773a31`) and every attention kernel:
  - `kernels/mod.rs`: `attention_head`, `attention_group`,
    `attention_group_window`, `attention_head_window`;
  - `kernels/neon.rs`: `attention_group_part` and the others;
  - `kernels/x86.rs`, `kernels/scalar.rs`.
  
  Put the list in the C2 commit.
- **API:** `LoadOptions::kv_cache` (an enum `F32 | F16 | Q8_0`).
  - CLI: llama.cpp's `-ctk` / `-ctv` (`--cache-type-k` / `-v`), accepting
    `f32`, `f16` and `q8_0`; a K/V pair other than equal types can be
    refused at first.
  - C ABI: a field or argument in the open call.
  - Server: the same flags.
  - The default is decided in C4 by measurement.
- **Baselines** for C3:
  - Qwen2.5-0.5B GPU: PPL 15.8560 / 15.8023 (batch / decode, 4 chunks).
  - LFM3 Q4_K_M CPU: PPL 24.8542, against llama.cpp's 24.8278.
  - Get the f16 numbers from llama.cpp's `llama-perplexity` with its
    default f16 cache, and the Q8_0 ones with `-ctk q8_0 -ctv q8_0 -fa 1`.
  - Add Qwen3-TTS: greedy codes for the 4 golden cases with `--kv f16`
    (they may diverge at near-ties; report it), and Whisper
    intelligibility on 24 clips.
- C0 and C4 need the phone. C1–C3 are PC work.

**Done when** `plans/kv-cache.md`'s section 4 (review) holds, with C0–C4
done and C5 decided by measurement. Write the results in that file, and
put the default in `docs/` and the CHANGELOG.

---

## T4. Text-to-speech follow-ups: energy, memory, speed

### Where it stands

These numbers are from `plans/architectures-and-audio.md`, G6, 2026-11-12.

- **Phone**, shipped Q4_K_M + imatrix GGUF, 837 MB, cores 2–7, on battery
  with clocks capped at about 2.4 GHz:
  - loads in 1.4 s;
  - a 4.2 s sentence runs at 1.32× real time, 137 ms to first audio;
  - a 20.6 s passage runs at 1.14×;
  - peak RSS 1.63 GB.
- **PC:** the talker, the code predictor and the codec each cost the
  same per frame from frame 0 to 300.
  - The code predictor (5 layers, 15 sequential steps per frame) is about
    two thirds of each frame.
- **Codec memory:** the codec is stored in f16 in the GGUF but widened to
  f32 at load, about 460 MB. There is no f16 CPU weight format
  (`weight::Weight` has F32, Q8_0, Q4_0, Q5_0, Q4_K, Q6_K and their
  repacked forms).
- **Energy per second of audio** is not measured.
- **Q5_0** is not scored with Whisper.

### Steps

| Step | Work | Check |
| --- | --- | --- |
| S0 | Energy: `crate::monitor::Monitor` around `aether speak` on the phone, **on battery** (`current_now` is the charging current when plugged in), screen state recorded. Three passages (about 4, 10 and 20 s of audio), 3 runs each, cores 2–7 and 6–7 | joules per second of audio, average W, temperature and caps per run, in the results; compare with LFM3's energy per token for scale |
| S1 | Profile on the phone (`simpleperf`, cores 2–7, a 20 s passage): shares of the talker, the predictor (and inside it: matmuls, thread-pool wait, sampling), the codec | a table like `phase-gemma4.md`'s profile; it decides S2's order |
| S2 | Speed, from S1's evidence. Likely candidates: run the predictor's 15 small steps on fewer threads (the pool's wait/wake was 16 % of Gemma's decode); overlap the codec of frame t with the talker of frame t+1 (they are independent once frame t's codes exist); fuse the predictor's per-step matmuls. One change per commit, each measured alternated with the previous build in the same session | greedy codes unchanged (the GGUF test and `generation_matches_qwen_tts` pass bit for bit, unless a change is meant to alter rounding, then Whisper intelligibility unchanged); speed per change recorded; target ≥ 1.25× real time on the 20 s passage under the same cap |
| S3 | Codec memory. Measure SNR and Whisper intelligibility with the codec's matrices as Q8_0, which is already supported (keep convs' small kernels and codebooks in f32). If Q8_0 holds (SNR ≥ 35 dB against f32, intelligibility within G6's margins), make it the GGUF's codec format for Q4/Q8 models. Otherwise, consider an f16 weight path, a separate decision because it is new kernels | peak RSS on the phone before and after; SNR; Whisper scores |
| S4 | Score Q5_0 with Whisper (24 clips), for the G6 table | numbers in the G6 section |

**Done when** S0, S1 and S4 are recorded and S2 and S3 are each kept or
dropped on their measurements. Update `docs/text-to-speech.md` (size, RSS,
energy) and the G6 notes.

---

## T5. GPU decode overhead (Gemma 4 first)

### Where it stands

From `../Aether/results/phase-gemma4.md` and `phase-lfm3-devices.md`:

- **Gemma 4 E2B Q4_0 on the Adreno 830:**
  - decode 19.2 tok/s at depth 0 and **8.5 at depth 512**, with a p95 of
    314 ms per token at depth 512;
  - prompt 31–47 tok/s;
  - the CPU does 36.4 and 30.0 decode, and 124–157 prompt.
  - The Adreno is behind the CPU on every size.
  - llama.cpp's OpenCL can't load Gemma 4, so there is no GPU reference.
- **LFM3 on the GPU:** a decode step is about 34 ms, of which about
  **32 ms is submit/fence overhead** (the B7 profile). The results file
  names this "the next GPU optimization".
- **Qwen2.5-0.5B Q4_0 GPU decode:** about 9–11 ms per token.
- **Accuracy baselines** (must not move):
  - Gemma 4 GPU Q4_0, 1 chunk: PPL 24.4536, KL 0.338552
    (`vk_gemma MODEL KLBASE 1 decode`).
  - Qwen2.5-0.5B GPU Q4_0, 4 chunks: 15.8560 / 15.8023 (`vk_ppl`).
- **Code:** `kernels/vulkan.rs` (2456 lines), `model/gpu.rs`,
  `model/gpu/gemma.rs`, and `shaders/*.comp`, which include
  `attention_flash`, `attention_merge` and `attention_tile`.

### P0 findings (2026-11-25)

Full numbers: `../Aether/results/next-six/t5/p0.md`.

- **The "32 ms of submit/fence overhead" was a profiler bug.**
  `profile_lfm3` read the timestamps once, after the last of 16 steps, and
  divided one step's time by 16 (2.10 × 16 = 33.6 ms). A decode step is
  GPU time: Gemma 4 spends 41.8 ms of its 46.4 ms wall time on the GPU and
  LFM3 27.9 of 28.6 ms. Decode is already recorded once and submitted once
  a token, so the old P1 has nothing to gain.
- **Products:** wide matrices read at about 50 GB/s (the GPU's ceiling is
  about 66). Matrices with few rows (Gemma 4's down and wo, 1536 rows) read
  at 27–28 GB/s, because `q4_0_gemv_t` launches one thread a row, which
  for down is 24 workgroups.
- **Attention at depth:** Gemma 4 takes 26.0 ms at depth 2048 for about
  90 MB of K/V (about 2 ms of DRAM time); LFM3 takes 8.5 ms. `attention.comp`
  reads each K/V head once per query head (8× for Gemma 4) with scattered
  key reads.

### Steps (revised after P0)

| Step | Work | Check |
| --- | --- | --- |
| P0 | Done: `vk_gemma_decode` (wall, GPU, CPU part, stages, at depths) and the `profile_lfm3` fix; Qwen with `vk_decode` | table per model at 0 / 512 / 2048 (results above) |
| P1 | `q4_0_gemv_t` split along the blocks for matrices with few rows (`Gpu::q4_0_gemv_t_split`; `Options::gemv_unsplit` for the A/B) | the GEMV goldens at every split; PPL/KL identical to the unsplit path; phone time A/B |
| P2 | `attention_gqa.comp`: decode attention, a workgroup per (K/V head, chunk) for the whole query group, K and V through shared memory (`Options::attn_per_head` for the A/B) | the attention goldens (87 cases fit, windows included); PPL/KL identical to the per-head path; decode at depth 0, 512 and 2048 |
| P3 | Int8 decode for `GemmaGpu`'s matrices on `qx_gemv`'s layout (K-quants, Q8_0, the classifier): x quantized once per product (`quant_x`), `qx_gemv_q8`, as `GpuModel`; `Options::decode_f32` keeps f32. Gemma 4 Q4_0's `MatQ4_0T` products stay f32 (Qwen's Q4_0 gained nothing from int8) | GPU tests (`lfm3_int8_decode_matches_f32`; the prompt-vs-decode tests pinned to f32 decode); PPL/KL against f32 decode; phone A/B |
| P4 | The narrow K-quant products (`qx_gemv`, LFM3's down and out_proj) | goldens; PPL/KL; phone A/B |
| P5 | Re-measure all three models on the phone (cooled, same session, alternated with the CPU); write up why the GPU is still behind where it is | numbers with conditions in `../Aether/results/next-six/t5/` |

PC accuracy so far (Intel GPU, 2026-11-25): with P1 + P2, Gemma 4 Q4_0
decode gives 1 chunk PPL 24.4528 / KL 0.338459, the same to the digit as
the old path on the same build. The baseline recorded above (24.4536 /
0.338552) predates `main` `c1a5d12`. LFM3 Q4_K_M with 2 chunks of
`kl-base-bf16-8.bin` gives 14.0375 / 0.065498 on both paths.

P3 (PC): LFM3 Q4_K_M decode, 8 chunks: int8 **18.4232 / KL 0.098334**,
same top 84.853 %, against f32 18.3443 / 0.092680 (85.049 %) and the
CPU's 18.2242 / 0.085114. That is +0.4 % PPL and +6 % KL. The loss is
spread over the products: keeping one input in f32 (xb: q/k/v, in_proj,
gate/up; att: wo, out_proj; hg: down) recovers 0.0044, 0.0018 and
0.0015 of the 0.0057, so it is the 8-bit activations, not one stage. On
the PC's Intel GPU int8 decodes LFM3 at 22.7 tok/s against 11.2.
Gemma 4 Q4_0 (only its Q8_0 classifier changes): 24.4540 / 0.337853
against 24.4528 / 0.338459. Whether int8 stays the default is the phone
A/B's call.

P4 (read, not built): `qx_gemv` (f32) and `qx_gemv_q8` (int8) already
split each row along its blocks (lane l of 32 takes pieces l, l + 32, …),
so LFM3's 2048-row down and out_proj launch 512 subgroups, not the
32-workgroup launch that held `q4_0_gemv_t` back (P1). Their lower GB/s at
P0 (31–35 against 52) is not that occupancy problem; Q4_K_M's down mixes
in Q6_K, whose extra unpacking is a candidate. P4 is built only if the
phone A/B's int8 stage times still show it.

P5 (phone, 2026-11-26, `../Aether/results/next-six/t5/p5.md`; partly over
USB while charging). P1–P3 against the old paths, `vk_gemma_decode`:
Gemma 4 Q4_0 22.8–23.0 / 21.0–21.5 / 15.6–17.4 tok/s at depth 0 / 512 /
2048 against 21.5–21.7 / 17.5–18.5 / 13.4–13.8; LFM3 Q4_K_M (int8)
39.2–40.2 / 33.3–34.1 / 25.3–26.4 against 30.6–32.1 / 29.6 / 24.3–24.9.
Int8 stays the default. Through `aether bench` the GPU is still behind the
CPU on every model: Gemma 4 0.55–0.65×, LFM3 0.63–0.78×, Qwen2.5-0.5B
0.45–0.58×. Decode is GPU time (wall − GPU a few ms), the products read
below the GPU's ceiling, and the CPU's cores stream the same weights
faster. Gemma 4's depth-512 decode went from 8.5 to 17–19 tok/s. P4 not
built: LFM3's int8 path already gained what P4 aimed at, and at depth
attention, not the narrow products, decides.

**Done when** P0–P5 are done and the results say, for each model, the GPU
decode per-token time and what it is made of. Being faster than the CPU
is **not** required; an explained number is a finished result.

---

## T6. `aether serve`: the three owed items

### Where it stands

From `plans/release-and-llamacpp-compat.md`, section 8:

- P5 (`aether serve`) is merged and checked against `llama-server` with
  the `openai` package on the PC and the phone.
- Three items are owed:
  1. **Open WebUI** pointed at it, by hand (section 4.4);
  2. **a Docker image** (section 3.5: "for `aether serve` (Linux arm64 /
     x86), so the server is one `docker run`");
  3. **the time-to-first-token row** of section 7's table: "through the
     servers, the same client script against `llama-server` and
     `aether serve`".
- Since then the server gained `/v1/audio/transcriptions`,
  `/v1/audio/translations`, `/v1/audio/speech` and `/v1/decide`. After
  T1, chat also takes images.
- `docker` is installed on the PC (`/usr/bin/docker`).

### Steps

| Step | Work | Check |
| --- | --- | --- |
| W1 | Docker image: a multi-stage `Dockerfile` at the repo root. A Rust stage builds `aether` (CPU only; leave `vulkan` and `hexagon` out of the image), and a slim runtime stage with a non-root user. `EXPOSE 8080`; entrypoint `aether serve --host 0.0.0.0`; models mounted at `/models`. `.dockerignore` excludes `target/`, `hostdata/`, `testdata/`, `android/` and `graphify-out/`. Build `linux/amd64` locally; build `linux/arm64` with buildx if QEMU is available, else record that it is untested. A CI job builds the image (no push: the repo is private; publishing to GHCR waits for seshu's go) | `docker run -v …:/models -p 8080:8080 IMAGE -m /models/smollm2-360m-instruct-q8_0.gguf` (from `testdata/gguf/`), then `curl /v1/models` and a greedy chat through the `openai` package equal to the same request against the native binary; the image size recorded |
| W2 | Open WebUI: run it in Docker (`ghcr.io/open-webui/open-webui`, pinned tag) with `OPENAI_API_BASE_URL` pointing at `aether serve` on the host. Go through a checklist: the model list; a streamed chat; stop mid-reply (the client disconnect must stop generation); regenerate; a system prompt; two chats at once (`-np 2`); title generation; with `--whisper` and `--tts`, Open WebUI's speech-to-text and text-to-speech set to the OpenAI engine at the same base URL; after T1, an image in a chat. If no one can click through it, drive it with the browser automation tools, or leave the checklist for seshu | the checklist's results in `docs/serve.md` ("Checked with Open WebUI vX.Y on DATE"); any failure is a bug filed in this section, fixed on this branch if small |
| W3 | TTFT: `bench/ttft.py` (the `openai` package, `stream=True`): the time from request to the first content chunk, for prompts of 64, 256, 512 and 2048 tokens (from the same text as `llama-bench`'s `-p`), 5 runs each after one warm-up, `cache_prompt: false`. Same GGUF, `-np 1`, same threads, `llama-server` and `aether serve` alternated. On the PC, then on the phone (both servers run on the phone; the client on the PC over adb forward) | the section 7 row filled in `../Aether/results/release/` with conditions; median and spread per prompt length |

**W2 findings (2026-11-13, Open WebUI v0.13.3).** The checklist is in
`../Aether/results/next-six/t6-serve-owed/README.md`. Two format
mismatches, both from Open WebUI's choices, not engine bugs:

1. Open WebUI sends its built-in `tools` in every chat request, and
   `aether serve` answers 400 for `tools` by design. Chat works after the
   model's **Builtin Tools** are turned off in Admin Panel > Settings >
   Models. `docs/serve.md` says so.
2. Open WebUI converts an uploaded WAV to MP3 before calling
   `/v1/audio/transcriptions`; Aether accepts a 16 kHz WAV only, so Open
   WebUI's speech-to-text does not work with `--whisper` yet. Accepting
   MP3 needs a decoder (a new dependency and a new decision), so it is
   open. Text to speech works (Aether returns a WAV; Open WebUI transcodes
   it to MP3 for the browser).

**W3 on the PC (2026-11-13).** `bench/ttft.py` (the `openai` package,
`stream=True`, greedy, `max_tokens 16`, `cache_prompt: false`), the same
SmolLM2-360M Q8_0, both servers `-c 4096 -t 8 -np 1`, one warm-up and 5
measured runs per cell, the engine order alternating by run. Prompt: the
first N tokens of `testdata/wikitext/wikitext-2-raw/wiki.test.raw`, built
with the server's tokenizer and checked to be N on both. Median (min–max)
TTFT, ms:

| tokens | aether | llama-server |
| ---: | ---: | ---: |
| 64 | 990.74 (976.41–1007.77) | 170.40 (156.93–358.02) |
| 256 | 4033.23 (3989.04–4072.81) | 655.64 (638.61–703.32) |
| 512 | 8416.38 (8275.62–8428.46) | 1322.96 (1300.12–1366.55) |
| 2048 | 36197.73 (35756.38–36401.28) | 6276.30 (6197.03–6376.65) |

Aether's 6× gap is the x86 scalar path (plan section 2, item 1), not the
server: on the phone's NEON path P5 measured 660–778 prompt tok/s against
llama.cpp's 815–958. The same script and GGUF were then run on the phone
(below).
Files: `../Aether/results/release/README-ttft.md`, `ttft-pc.json`,
`ttft-pc.md`.

**Done (2026-11-13).** W1–W3 are recorded.

- W1: `aether:serve-owed`, amd64, 118,478,841 bytes (118 MB). The image
  and the native binary give byte-identical `/v1/models` and the same
  greedy chat on SmolLM2-360M Q8_0. arm64 untested (no QEMU).
- W2: Open WebUI v0.13.3's checklist is in `docs/serve.md`; all items pass
  except speech-to-text, which sends MP3 against Aether's WAV-only
  endpoint (open, with the decision on an MP3 decoder). Built-in tools
  must be off for the model; that is a documented setting.
- W3: PC and phone rows in `../Aether/results/release/README-ttft.md`.
  Phone (iQOO 13, cores 2–7, 6 threads, `-np 1`, both servers on the
  phone, client over adb forward, battery 59 % discharging, start
  41.5 °C, end 51.1 °C, caps 2.400/2.4384 GHz at the start and
  1.7856/1.9584 GHz at the end — the phone throttled, peak 87.2 °C;
  engines alternated within each cell). Medians, aether vs llama-server:
  90.13/86.37 ms at 64, 289.15/330.40 at 256, 719.08/718.24 at 512,
  5884.09/6603.13 at 2048. Aether is level at 512, 4 % behind at 64 and
  12 %/11 % ahead at 256/2048.

The first two phone attempts had llama's worker threads on `0xff`
(all cores); they are kept as `ttft-phone-run{1,2}.*` and are not the
comparison. Run 3 has every server thread in `0xfc`.

**Done when** W1–W3 are recorded and `docs/serve.md` gains a Docker
section and the Open WebUI line. Section 8 of
`plans/release-and-llamacpp-compat.md` then marks the three items done.

---

## Status

Update this table as tasks finish.

| Task | State |
| --- | --- |
| T1 | V0–V7 done (merged, PR #8) |
| T2 | H0–H9 done (PR #10); H10 (streaming input) and llama.cpp's mtmd as a second reference not done |
| T3 | C0–C4 done on `kv-f16` (PR #9), parked 2026-11-14 (f16 slower on the phone for the models then), merged into `supra` 2026-11-27: Supra2.5's 10 K/V heads make its cache big next to its weights, and f16 is +17 % decode at 6 threads and depth 256 there (`plans/supra.md`, S6), at no measurable quality cost. f32 stays the default; C4b and C5 not started |
| T4 | not started |
| T5 | done on `gpu-decode`: P0–P3 and P5 (P4 read, not built). GPU decode +6–30 % (Gemma 4 at depth 512: 8.5 → 17–19 tok/s), still 0.45–0.78× the CPU; why: `../Aether/results/next-six/t5/p5.md` |
| T6 | done (Open WebUI STT needs MP3, open) |
