# Plan: more text architectures, speech in (STT), speech out (TTS), and whether MoE now

Written 2026-11-09 on `decision-vision` at `8dbd10b`, after seshu asked for
more architecture families and for TTS / STT models. It follows
`plans/new-architectures.md` (decision models, image input), whose Part D
(Llama 3.2) moves here as Part D.

Model facts below come from web searches on 2026-11-09 (model cards, vendor
blogs, roundups); the ones marked *unverified* rest on one secondary source.
Every fetch step (`x0`) starts by reading the checkpoint's own `config.json`,
model card and license, and corrects this file where they differ. Sizes are
relative (S / M / L), not days.

## Progress

| Step | State |
| --- | --- |
| everything | planned |

## 0. What the engine runs today, and the rule for adding a family

Families: `llama` (llama2.c, SmolLM2), `qwen2` (Qwen2.5), `qwen35`
(Intern-Decision, text + image), `gemma4` (E2B), `lfm3` (LFM3-1.7B). CPU,
Vulkan and Hexagon for all but `lfm3` (CPU; `plans/lfm3-devices.md`) and
`qwen35` (CPU).

A family is worth adding when it unlocks many fine-tunes or a new capability,
and costs little beyond what we have. Each one is checked the same way as
before: HF `transformers` (or the model's own reference code) for every layer
and the logits, llama.cpp for PPL / KL and quantization, and speed on the
phone against the matching llama.cpp / whisper.cpp tool. CPU first; the GPU
and the NPU come per family once the CPU numbers say the family is used.

## 1. Part D — the architecture table, then Llama 3.2 and Qwen3 (text) — S each

`gguf.rs` chooses behaviour with per-family booleans (`lfm3`, `gemma4`,
`qwen35`). Five more families would make that unreadable. D0 turns the
switches into one `Arch` description per family, read once at load: norm
placement, Q/K norms, QKV bias, RoPE variant and scaling, sliding-window
pattern, tied embeddings, layer kinds. The forward code stays hand-written per
family; only the plumbing becomes a table.

| Step | Work | Check |
| --- | --- | --- |
| D0 | `Arch` table in `model/config.rs`, `gguf.rs` / `hf.rs` fill it; no behaviour change | the whole suite unchanged, bit for bit (logit goldens of every family) |
| D1 | Fetch `unsloth/Llama-3.2-1B-Instruct` (ungated copy), HF + GGUF | goldens |
| D2 | `llama3` RoPE frequency scaling (GGUF `rope_freqs`, HF `rope_scaling`): CPU, Vulkan, Hexagon | logits against HF below and above 8192 positions |
| D3 | Llama 3 pre-tokenizer (`llama-bpe`) and chat template | tokenizer corpus against HF `tokenizers` |
| D4 | 1B then 3B on the three backends | PPL / KL against llama.cpp; `llama-bench` on the phone |
| D5 | Qwen3 dense (0.6B, 1.7B, 4B): Qwen2 without QKV bias, plus an RMSNorm per head on Q and K; thinking-mode chat template | every layer against transformers, PPL / KL against llama.cpp |
| D6 | Check whether the Qwen3.5 chat models (2B, 4B) load as they are on our `qwen35` path | logits against transformers |
| **CHECKPOINT D** | | |

Meta has no small Llama with image input (3.2 Vision is 11B / 90B with
cross-attention), so Part D is text only.

## 2. Part E — Gemma 3 (270M, 1B, 4B text) — S

Close to Gemma 4 (sliding window with a 5 : 1 local / global pattern,
Q/K norms, scaled embeddings, soft-capping gone). The 270M model is the
smallest serious chat model to measure the phone's floor with.

| Step | Work | Check |
| --- | --- | --- |
| E0 | Fetch 270M and 1B (`google/gemma-3-*-it`, or an ungated copy) | goldens |
| E1 | The `gemma3` entry of the table; the differences from `gemma4` (no per-layer embeddings, no KV sharing) | every layer against transformers |
| E2 | Three backends | PPL / KL against llama.cpp; `llama-bench` |
| **CHECKPOINT E** | | |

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
- **API**: `Model::transcribe(audio, options) -> Transcript` (text,
  segments with times, language) with a streaming variant for Moonshine;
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

1. D0 (the table), D1–D4 Llama 3.2, D5–D6 Qwen3 / Qwen3.5 chat.
2. E Gemma 3.
3. F Whisper, then Moonshine streaming.
4. G Qwen3-TTS 0.6B.
5. H LFM3-Audio-2B (and LFM3-VL-2B).
6. I MoE when its trigger holds.

All of D–H is checked on the PC; each part's speed rows wait for the phone.

## 8. Risks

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
