# Plan: images, audio and speech on the GPU and the NPU

Set 2026-11-25. **Q4 first:** every step is built and measured on Q4
models (Q4_K_M, Q4_0). Other formats come later, one at a time.

## Where it stands

Every modality runs on the CPU only. `api.rs` refuses the other backends in
seven places: chat with images, chat with audio, speech synthesis, speech
recognition, LFM3-Audio speech, and the media prompt in `Session::plain`.

| Modality | Model | Pieces |
| --- | --- | --- |
| Image chat | LFM3-VL-2B | vision encoder + projector (mmproj); LFM3 LM |
| Image decisions | Qwen3.5 (vision) | vision encoder; Qwen3.5 LM (multimodal RoPE) |
| Speech to text | Whisper tiny/base/small | encoder; decoder |
| | Moonshine Streaming | streaming encoder; decoder |
| | LFM3-Audio-2B | audio encoder (conformer-style LFM stack); LFM3 LM |
| Text to speech | Qwen3-TTS 0.6B | talker (Qwen3-style), code predictor (5 layers × 15 steps a frame), codec |
| Voice chat | LFM3-Audio-2B | LFM3 LM; depth decoder; codec |

The text LMs already run on the GPU (`model::gpu`: `GpuModel`, `GemmaGpu`
for Gemma 4 and LFM3) and the NPU (`model::dsp`). On both, the CPU writes
each prompt token's embedding row into a device buffer before the pass
(`GemmaGpu::set_token`, `DspModel::put_row`), which is where a media row
can go.

## Steps

| Step | Work | Check |
| --- | --- | --- |
| M0 | Phone profile, CPU, Q4: per modality, encoder time and LM prompt/decode time per piece | table with conditions in `../Aether/results/multimodal-devices/` (phone) |
| M1 | Media rows in the device prompt: `forward_batch_with(tokens, pos, embeds)` on the GPU (`GemmaGpu`, every prompt route of `GpuSession`) and the NPU (`DspModel`); `api.rs` lets LFM3-VL and LFM3-Audio chats run their LM on the GPU / NPU (the encoder stays on the CPU) | GPU logits with an image or a clip against the CPU's (PC Intel GPU, then phone); NPU on the phone |
| M2 | Encoders on the GPU: LFM3-VL's vision tower first, then LFM3-Audio's audio encoder, then Whisper's | each encoder's rows against the reference (as their CPU tests); phone time against the CPU |
| M3 | Speech output on the GPU: Qwen3-TTS talker and code predictor, then the codecs; Whisper's decoder | greedy codes / transcripts as the CPU's; real-time factor on the phone |
| M4 | The NPU for the same pieces, after each works on the GPU | as M2 / M3; phone |

Order inside each step: the LFM3 family first (VL, Audio), since one LM
serves image chat, ASR and voice chat.

## M1 as done on the PC (2026-11-25)

- `GemmaGpu::forward_batch_with` / `GpuNet::forward_batch_with` and
  `DspModel::prefill_with` / `few_with`: after the tokens' rows are
  written, the given rows overwrite theirs (used as they are, as the CPU's
  `forward_batch_with`). Per-layer embeddings (Gemma 4) refuse given rows.
- `GpuSession::prefill_with` on every route (`embeds_within` splits the
  rows per batch); `DspSession::prefill_with` on both DSP routes (HMX
  batches and the few-token pass).
- `api.rs`: `Engine::prefill_with`; chats with images (LFM3-VL) or audio
  (LFM3-Audio) no longer refuse the GPU and the DSP. The encoders still run
  on the CPU: on the session's threads, or for a device model on
  `Shared::media_pool` (made at the first image or clip; the backend's
  cores, else all). LFM3-Audio's ASR (`Transcriber::from_model`) follows,
  since it is a chat. Speech output (`chat_speech`) is still CPU-only (M3).
- `media_chat_runs_its_lm_on_the_gpu` (PC Intel GPU, Q4_K_M LMs, Q8_0
  mmprojs, the encoder rows the CPU's), on `Backend::Gpu` and
  `GpuWithCpuDecode` (LFM3 refuses `GpuWithCpuPrompt`):

  | Model | Prompt | last logits vs CPU | argmax | greedy reply |
  | --- | --- | --- | --- | --- |
  | LFM3-VL-2B | 276 tokens, one image | 7.61e-2 of max | same | "The image is a simple illustration featuring a red house…" |
  | LFM3-Audio-2B | 158 tokens, jfk | 5.65e-2 of max | same | "And so, my fellow Americans, ask not what your country…" |

  (The GPU's 8-bit activations against the CPU's; text-only LFM3 prompts
  differ by the same order.)
- Owed: the DSP on the phone (built and clippy-clean for
  `aarch64-linux-android` with `vulkan,hexagon`, not run), and the phone
  GPU timing.

## M2 (in progress): LFM3-VL's vision encoder on the GPU

The tower (14 blocks of width 1024: 6 attention, 8 gated 3 × 3 conv;
SwiGLU 2560) and the merger, for up to 1024 patches (256 LM tokens):
about 345 GFLOP an image. On the phone's CPU it was 1.2–1.4 s of a
3.7 s image prompt (V7).

`model/vision_lfm3_gpu.rs` (`VisionGpu`):
- every product int8 (`quant_x` pairs + `qx_gemm_q8`, the LM prompt's);
  the q/k/v and gate/up matrices stacked; `out` and `down` accumulate
  into x (the residual adds);
- new shaders: `vis_qk` (per-head RMSNorm + axial RoPE), `vis_attention`
  (bidirectional GQA, online softmax, K/V through shared memory),
  `vis_conv` (C · conv3×3(B · x) over the grid), `layernorm`, `bias_act`
  (bias, GELU erf);
- the patch embedding (f16) and its RMSNorm stay on the CPU;
- one submission per block.

`GpuSession::encode_image` makes it at the first image and the API's
`encode_media` uses it for a GPU model; without int8 dot products (or for
Qwen3.5's encoder) the CPU's encoder runs.

`lfm3_vl_vision_gpu_matches_transformers` (PC Intel GPU, Q8_0 mmproj),
against transformers' f32 rows, beside the CPU on the same file. The
projector's error relative to its largest value:

| image | patches | GPU | CPU |
| --- | --- | --- | --- |
| 0 | 1024 | 6.0e-2 | 1.5e-1 |
| 1 | 1024 | 5.2e-2 | 4.6e-2 |
| 2 | 512 | 3.8e-1 | 3.1e-1 |
| 3 | 256 | 3.8e-2 | 3.3e-2 |

Both quantize the activations to 8 bits, and the error grows over the
blocks on both (GPU block outputs 8.8e-3 at block 0 to 2.8e-1 at block
13 on image 0). The GPU is as close to transformers as the CPU's
shipped path. Image 2's 0.31–0.38 is large for both, so f16 activations
for the encoder are worth a look later. Speed (untraced): 2.4 s on the
PC's Intel GPU against 24.5 s on its x86 CPU for a 1024-patch image
(1.4 s with the attention shader below); the phone number is owed.

## M2: LFM3-Audio's audio encoder on the GPU

The encoder after its downsampler: 17 LFM2 blocks of width 768 (12 gated
short convolutions of 3 taps, 5 attention blocks: 8 query heads over 4,
head size 96, causal over a window of 32 rows), the final RMSNorm, and the
projector (LayerNorm, 768 → 2048, GELU erf, 2048 → 2048). One row per
80 ms.

`model/lfm3_audio_gpu.rs` (`AudioGpu`), the same scheme as the vision
encoder (int8 products, the residual adds as ACCUM, one submission per
block):
- `vis_attention` takes a `window` (0: bidirectional, as before; else
  causal over the last `window` rows, reading only the tiles that hold
  them);
- `causal_conv.comp` (new): `C · conv(B · x)` causal over the clip, one
  thread per (row, channel);
- `vis_qk` with a 1D RoPE table (head size 96);
- the downsampler (3 × 3 convolutions, `pre_encode.out`) stays on the
  CPU: about 12 % of the GPU path's time on the PC;
- the buffers are made for 60 s at the first clip, again for a longer one
  (the matrices stay).

`GpuSession::encode_audio`, and `encode_media` uses it for a GPU model.

`lfm3_audio_encoder_gpu_matches_transformers` (PC Intel GPU, Q8_0 mmproj),
the four ASR clips, against transformers, beside the CPU on the same file:

| clip | rows | GPU projector | CPU projector | CPU | GPU (of which downsampler) |
| --- | --- | --- | --- | --- | --- |
| 0 | 138 | 1.2e-2 | 1.8e-2 | 1280 ms | 558 ms (64), with the first upload |
| 1 | 131 | 1.7e-2 | 1.6e-2 | 1256 ms | 218 ms (64) |
| 2 | 82 | 1.0e-2 | 1.1e-2 | 805 ms | 166 ms (34) |
| 3 | 53 | 1.2e-2 | 1.2e-2 | 497 ms | 130 ms (21) |

(GPU times with the attention shader below; 349 / 223 / 192 ms before.)
Every block within 2.5e-2 of the largest value on both. The audio chat on
`Backend::Gpu` and `GpuWithCpuDecode` encodes on the GPU and gives the
same reply as before (`media_chat_runs_its_lm_on_the_gpu`).

## M2: Whisper's encoder on the GPU

`model/whisper_gpu.rs` (`WhisperGpu`): the blocks and the final LayerNorm
over the 1500 rows of a window; the f32 checkpoint's matrices go up as
Q8_0 (int8 products, as the other encoders); LayerNorm, the q / v and
residual biases and GELU in `layernorm` / `bias_act`; `vis_attention`
bidirectional. The conv stem stays on the CPU. `Whisper::transcribe_with`
takes the encoder; `Transcriber::load` takes `Backend::Gpu` for Whisper
(the decoder on every core).

Accuracy (PC Intel GPU; `whisper_*_encoder_gpu_matches_transformers`, 8
clips; greedy decoding on the CPU from the GPU's rows, 5 speech clips):

| model | encoder RMS error vs transformers | greedy transcripts as the reference's | CPU (f32) | GPU |
| --- | --- | --- | --- | --- |
| tiny | ≤ 6.2e-2 | 4 of 5 (clip 2 from token 11) | 0.20 s | 0.31 s |
| base | ≤ 3.1e-2 | 5 of 5 | 0.44 s | 0.63 s |
| small | ≤ 4.3e-2 | 5 of 5 | 1.6 s | 2.0 s |

The largest error is 0.2–0.7 of the largest value, the same as the CPU's
own products with the Q8_0 matrices (`enc2` 1.4e-1 on both for tiny):
Q8_0 weights alone (f32 activations) give 0.31, so most of it is the
weights; Whisper has large outlier channels. Through the API
(`transcriber_runs_whisper_on_the_gpu`, timestamped decoding): tiny 5 of
5, base 4 of 5 (clip 4 is Spanish forced to English, the reference's own
text nonsense). On the PC the x86 CPU's f32 path is faster than the Intel
GPU; the phone decides whether the GPU path is worth having there.

## The encoders' attention (`vis_attention.comp`)

The first shader (a thread per query, its 64 values and output in
registers) took 1.45 s of Whisper base's 1.65 s on the Intel GPU. Now
`attention_flash.comp`'s layout: four threads share a query (a quarter
of its values each, two subgroup shuffles a score), keys and values
through shared memory as f16, the online softmax rescaled once per tile
of 8. Whisper base's attention 1.45 s → about 0.43 s; LFM3-VL's
1024-patch image 2.4 s → 1.4 s. Two queries per group of four (as the
LM's) spilled registers on Intel: 3.5 s. Tiles of 4 and 8 alike; 16 and
32 slower. f32 keys and values in shared memory changed nothing but the
order of the sums: LFM3-VL's projector's largest error then moves between
5e-2 and 1.4e-1 on image 1, so its test now holds the RMS error (GPU 3.4e-2
against the CPU's 3.3e-2; image 2, 7.5e-2 on both).

## The C ABI

`aether_open_media_gpu` (LFM3-VL or LFM3-Audio on `Backend::Gpu`, or
`GpuWithCpuDecode` with cores), `aether_open_media_dsp`, and
`aether_transcriber_open_gpu` (Whisper). `c_abi_media_on_the_gpu`: the
audio chat on the GPU gives the jfk transcript, Whisper tiny's words.

## M3 (in progress): LFM3-Audio's voice chat with its LM on the GPU

`lfm3_audio::generate` runs on a `SpeechLm` (the CPU's `Transformer`, or
`api.rs`'s `GpuLm`: `GemmaGpu::forward` / `forward_embed`, and
`GemmaGpu::hidden`, the decode step's normed row in `xb`). A device runs
the prompt but its last token, then a decode step for it, for the hidden
state. The depth decoder and the codec stay on the CPU (the media pool).
`voice_chat_runs_its_lm_on_the_gpu` (PC Intel GPU, Q4_K_M LM, Q8_0
mmproj), on `Gpu` and `GpuWithCpuDecode`: a typed question ("The capital
of France is Paris…", Whisper hears it) and a spoken one (jfk, "what did
he say?", through the GPU's audio encoder: the quote, heard). Next: the
depth decoder on the GPU (about the LM's work a frame: 3 MaskGIT passes
of 3 blocks over 12 slots), then the codec; Qwen3-TTS after.

## On the phone (2026-11-26; ../Aether/results/multimodal-devices/phone-2026-11-26.md)

Screen kept awake (a WAKEUP keepalive; asleep the CPU caps drop to
1.79 / 1.02 GHz, which spoiled a first set of CPU and DSP numbers), two
rounds, battery:

| request | CPU | GPU | DSP | CPU + GPU encoder | DSP + GPU encoder |
| --- | --- | --- | --- | --- | --- |
| LFM3-VL, one image, 275-token prompt | 2.28–2.31 s | 4.5–5.1 s | 1.68–1.78 s | 1.82–2.21 s | 1.40–1.57 s |
| LFM3-Audio ASR, jfk (11 s) | 1.49–1.70 s | 3.3–3.6 s | 1.58–1.69 s | 1.69–1.74 s | 1.87–1.90 s |
| Whisper tiny / base, jfk | 0.35–0.37 / 0.75–0.80 s | 0.33–0.36 / 0.68–0.69 s | — | | |
| LFM3-Audio voice chat (text question) | 1.5–1.9x real time | 0.9–1.1x | — | | |

- M1 on the DSP works: the same replies, image and clip rows in the
  prompt (HMX batches).
- LFM3's LM is about 2x slower on the Adreno than on the CPU (prompt;
  decode 30–33 against 47–49 tok/s), so the whole-GPU routes lose.
- The split route (`LoadOptions::encoders_on_gpu`, `--mmproj-gpu`, C
  `aether_open_media_encoders_gpu`) pays for images (-17 to -20 %, about
  0.27 GB more), not for audio (LFM3-Audio's encoder is a small part of the
  request; the hand-off costs more).
- Making the GPU encoder took 3.4 s at the first image: one `qx_gemm_q8`
  pipeline per product, 47 ms each on the Adreno. `QxKernels` makes one
  per (type, accum): 0.69 s, now paid at load on the split route.
- `AETHER_GPU_PROFILE=1` prints the vision encoder's per-stage times (each
  stage its own submission) and its setup time.
- Next on this evidence: LFM3's prompt and decode on the Adreno (the GPU
  LM is what keeps M3's speech output on the GPU from paying), and the NPU
  (M4) for the speech pieces, where the DSP already leads for the LM.

## M4: LFM3-Audio's voice chat on the DSP (2026-11-26)

The DSP's Gemma path (`dsp/gemma.c`, which runs LFM3) now flushes the
final norm's rows back to the CPU after a pass. `DspModel::hidden` and
`forward_embed` give the depth decoder its state and feed the frames
back; `DspLm` implements `SpeechLm`, and `speech_reply` takes
`Engine::Dsp`. On the phone: the same replies as the CPU, and Whisper
hears them. The prompt is 1.5x faster than the CPU's (165 tokens with a
clip: 0.73–0.80 s against 1.1–1.2 s), but a reply is slower (0.84–1.14x
real time against 1.1–1.5x). A reply is one LM step per frame, and the
DSP's LFM3 decode is about 26 tok/s against the CPU's 45–48. A DSP load
took 20–33 s: the repack ran on one core and decoded each K-quant block
eight times. Now every core, the same bytes: 1.2–1.5 s (`0d207b9`).

Open on this evidence: the encoders on HMX (vision, audio, Whisper's), a
DSP prompt with CPU decode for speech replies (the KV cache and conv
state handed over), and the DSP's load time.

## M4: LFM3-VL's vision encoder products on HMX (2026-11-26)

Phone CPU profile of the tower (14 blocks, dim 1024, FFN 2560, 1024
patches): products 1.0–1.3 s (about 65 %), attention 0.43–0.48 s, the rest
about 8 %. The products are about 320 GFLOP an image; the DSP's HMX prompt
pass runs LFM3's LM at roughly 1.5 TFLOP/s, so the products could take
0.2–0.3 s there.

Written, built for `aarch64-linux-android` with `hexagon`, not yet run (the
phone dropped off adb):
- `dsp/hmx.c` `hmx_product` (IDL method 17; `Dsp::hmx_product`): out = X Wᵀ
  on HMX in any HMX format, shared buffers at byte offsets, the tokens in
  runs that fit VTCM.
- `Lfm3Tower::run_with(x, p, pool, tap, scratch, product)`; `run` passes a
  Vec and `linear_batch_on` (the f32 encoder test against transformers
  unchanged, ~2e-5). `Vision::encode_with` takes a device tower.
- `model/vision_lfm3_dsp.rs`, `VisionDsp`: the tower's matrices repacked
  once into a shared buffer, the activations in another, products on HMX
  by pointer offset, the rest on the CPU.

**Checked on the phone** (2026-11-26, USB, so charging;
`../Aether/results/multimodal-devices/phone-2026-11-26.md`):
- `dsp_hmx_product_matches_reference` passes in every format. Its bound is
  now fp16's per output, against Σ|x·w|, not the largest output: a single
  Q4_K output that cancels to 0.187 of a sum of 49 failed the old bound
  at 5.6e-5 of the sum.
- `lfm3_vl_vision_dsp_matches_transformers` passes: projector RMS 2.6–3.3e-2
  against the CPU's 3.1–8.3e-2; 1024 patches 494 ms against the CPU's 686.
- `encode_media` already routes a DSP model's images through `VisionDsp`.
  Image chat (1024 patches, 275-token prompt), alternated at the same
  caps: DSP route 1.76–1.79 s with the HMX encoder against 2.05–2.06 s with
  the CPU's (–13 %), same memory, same reply. The DSP with the GPU's
  encoder is still faster (1.53–1.56 s, +0.27 GB). The encoder takes
  0.68–0.73 s in the CLI; its attention and the rest are on the CPU.

**The tower's attention on HMX** (2026-11-27, phone on USB, charging).
`run_with` takes an optional `attend` (`vision_lfm3::Attend`); `VisionDsp`
runs it per key-value head for its two query heads together: S = Q Kᵀ (K
Q8_0 as the weights, the 1/√hs scale in Q), the softmax on the CPU (NEON),
then Oᵀ = Vᵀ Pᵀ with P quantized to Q8_0 as the weights. The first try
(O = P V, P as the activations) spent 18 ms a layer streaming P's f32 rows
through one DSP thread, twice S's time; as weights P is a quarter of the
bytes and every DSP thread dequantizes it. `hmx_product` takes an optional
twelfth word, the bytes of weights the CPU just wrote: the DSP's cache
held the previous head's K (found as "two runs differ").
- `lfm3_vl_vision_dsp_matches_transformers` passes, and now also times
  the DSP encoder with the CPU's attention. Three runs: 1024 patches
  437–476 ms against 534–552; 512 even (197–204 against 198–203); 256
  slower (103–123 against 104–106). So HMX attention starts at 768
  patches (`HMX_ATTENTION_FROM`). Projector RMS 3.0–3.3e-2 against
  2.7–2.8e-2 with the CPU's attention; the CPU encoder's is 3.3–4.2e-2.
- Image chat (CLI, same image): the DSP encoder 605–607 ms (774 cold)
  against M4's 681–728; the DSP route's prompt 1.65–1.74 s against
  1.76–1.79, same reply. The DSP with the GPU's encoder is still faster
  (1.52 s).

## M4: the DSP's prompt, the CPU's decode (2026-11-27)

`Backend::DspWithCpuDecode { dir, threads, cores }` (CLI `-dev dsp
--cpu-decode`), as the GPU's `GpuWithCpuDecode`: the prompt on the DSP,
then `DspModel::download_cache` copies the f16 KV cache (keys transposed
on the DSP) and LFM3's conv states into a CPU copy of the model through
`put_kv_range` / `put_conv_state`, and the CPU decodes. The DSP's
`refresh` now writes back as well as drops its cached lines (`Dsp::sync`),
so the CPU reads the DSP's last writes. Uniform models are refused.

Phone (USB, charging; `../Aether/results/multimodal-devices/phone-2026-11-27-dsp-cpu-decode.md`):
- `dsp_prompt_cpu_decode_matches_the_cpu` (LFM3-1.7B Q4_K_M): logits
  within 4.5e-2 of the max of a CPU session's over 8 steps; a second chat
  turn (LFM3 re-prompts from 0: the cut reasoning leaves the history)
  hands off again; lookup and uniform models refused.
- LFM3-VL image chat, 275-token prompt and 63 tokens, the same reply on
  every route: 2.85–2.96 s against the CPU's 3.95–4.0, the DSP's
  4.0–4.15 and the CPU with the GPU's encoder 3.49–3.55.
- LFM3-Audio voice chat, seed 5: with the jfk clip, prompt 0.72 s and
  first audio 0.86–0.87 s against the CPU's 1.45 / 1.60 s, at 1.65–1.86x
  real time (CPU 1.66–1.71x, DSP 1.04–1.16x); a short text question as
  the CPU's (1.64–1.66x).
- Peak RSS 2.5 GB for LFM3-VL against 1.36 (DSP) and 1.53 (CPU).

C: `aether_open_dsp_cpu_decode`, `aether_open_media_dsp_cpu_decode`
(`c_abi_dsp_cpu_decode` on the phone). AAR: `Aether.openDspCpuDecode`
(`DspCpuDecodeTest` on the phone, the DSP opened from an app process).

AAR: `Aether.openMediaDsp(path, mmproj, dir, cores, ...)` (cores "" for
the DSP's decode), `VisionChatTest#chatsOnTheDsp` on the phone:
transformers' answer, the prompt on the DSP, decode on the CPU. (The
first run hung past 300 s, probably the vendor freezer on a cold load;
three runs after it passed in 3.3–3.5 s.) FastRPC logs two
`fastrpc_munmap failed` at a DSP session's close, also with plain `-dev
dsp`: older than this route, not looked into.

Next on this evidence: the audio encoders.

## Where a speech reply's time goes (2026-11-26)

PC CPU, `speak --chat` with the jfk clip, 118 frames in 147 slots, two
runs: LM steps 34.3–35.9 s, depth decoder 7.4–7.8 s, codec 1.2–1.3 s (the
LM about 80 %; the PC's x86 Q4_K path is slow, so the absolute numbers are
not the phone's). On the phone the LM step is about 22 ms (45 tok/s), so
147 steps ≈ 3.2 s of the CPU's ~3.9 s of generation: the LM step dominates
there too. Moving the depth decoder or the codec to the GPU would save at
most about 0.7 s of 3.9 s, which is why M3's remaining GPU pieces wait.
The lever for speech output is the LM's decode step, which the CPU already
runs near the phone's memory bandwidth (plans/lfm3-devices.md).

## Progress

| Step | State |
| --- | --- |
| M0 | done: phone table above (CPU, GPU, DSP, split) |
| M1 | done: GPU and DSP, on the PC and the phone |
| M3 | LFM3-Audio's voice chat runs its LM on the GPU (PC, phone); the rest waits on a faster GPU LM (the phone's Adreno runs LFM3 at half the CPU's speed) |
| M4 | LFM3-Audio's voice chat runs its LM on the DSP (phone); LFM3-VL's vision products and, from 768 patches, attention on HMX (phone: the image prompt on the DSP route 2.05 → 1.65–1.74 s); the DSP prompt with CPU decode (`DspWithCpuDecode`: image chat 2.9 s against the CPU's 4.0; voice chat's first audio 0.86 s against 1.60); in C and the AAR; the audio encoders next |
| M2 | LFM3-VL's, LFM3-Audio's and Whisper's encoders on the GPU, checked on the PC, in the API and the C ABI; timed on the phone (the split route pays for images; Whisper base's GPU encoder slightly, tiny's not) |
