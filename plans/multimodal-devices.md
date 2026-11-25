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

## Progress

| Step | State |
| --- | --- |
| M0 | waits for the phone |
| M1 | done on the PC (GPU); the DSP and the phone timing owed |
