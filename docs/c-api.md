# C API

`crates/aether-capi` builds `libaether.so` (a cdylib) with the header
`crates/aether-capi/include/aether.h`. It is the surface meant to stay
stable (semver from 1.0); the Android app reaches the engine through it.

```
cargo build --release -p aether-capi [--features vulkan,hexagon]
cc -O2 -Icrates/aether-capi/include app.c -Ltarget/release -laether
```

## Rules

- Every function returns a code: `AETHER_OK` (0), `AETHER_ERR_ARGUMENT`,
  `AETHER_ERR_LOAD` (the file is missing, unreadable or malformed),
  `AETHER_ERR_PANIC` (a bug), `AETHER_ERR_BACKEND` (the GPU or DSP failed
  while running), `AETHER_ERR_UNSUPPORTED` (this build, phone or backend
  cannot do it: no usable GPU or DSP, a model with no path there, a request
  the model has no part for; another backend may) or `AETHER_ERR_CONTEXT`
  (the prompt plus `max_tokens` does not fit). `aether_last_error()` gives
  the message for the calling thread, `aether_last_error_code()` the code
  (for a layer that keeps only "it failed", such as a JNI bridge). Nothing aborts the caller: a Rust panic is
  caught at the boundary and turned into `AETHER_ERR_PANIC`.
- An `AetherSession *` is opaque; free it once with `aether_close`. Do not
  use one session from two threads at the same time.
- Strings in are NUL-terminated UTF-8 and only read during the call. Text
  out is bytes: a piece passed to the callback can end inside a multi-byte
  character, and the next piece completes it.
- Output buffers follow one rule: the size always comes back in `*n_…`, the
  data only if `cap` is large enough (else `AETHER_ERR_ARGUMENT`; call again
  with a bigger buffer).

## Calls

| Call | What |
| --- | --- |
| `aether_version()` | the library version, e.g. `"0.1.0"` |
| `aether_open(path, cores, max_seq, &s)` | load on the CPU (`cores` e.g. `"2-7"`, or NULL) |
| `aether_open_kv(path, cores, max_seq, kv_cache, &s)` | `aether_open` with the KV cache's format, `AETHER_KV_F32` or `AETHER_KV_F16` (half the cache's memory) |
| `aether_open_experts(path, cores, max_seq, kv_cache, expert_cache_bytes, expert_pack, &s)` | `aether_open_kv` for a mixture-of-experts model (MiniCPM5) with its experts read through a cache of that many bytes (0: all mapped), from the model file or its expert pack (`NULL`: the file) ([backends.md](backends.md)) |
| `aether_open_loops(path, cores, max_seq, kv_cache, loops, &s)` | `aether_open_kv` for a looped model (Dory2) with its loops per token, 1 to 4 (0: the file's own count) ([backends.md](backends.md)) |
| `aether_pack_experts(path, out_path)` | writes a MoE model's expert pack: each expert's matrices side by side, one read an expert |
| `aether_expert_cache_stats(s, &stats)` | the expert cache's hits, misses, read-ahead (and how much of it was dropped unread), bytes read and time spent waiting for experts (`AetherExpertStats`) |
| `aether_open_gpu(path, cores, max_seq, &s)` | load for the GPU; with `cores`, prompts on the CPU |
| `aether_open_gpu_cpu_decode(path, cores, max_seq, &s)` | load for the GPU prompt and the CPU decode (Gemma 4, LFM3; twice the memory) |
| `aether_open_dsp(path, dir, max_seq, &s)` | load for the Hexagon DSP (`dir`: writable) |
| `aether_open_dsp_cpu_decode(path, dir, cores, max_seq, &s)` | the prompt on the DSP, decode on a CPU copy on `cores` (LFM3, Gemma 4) |
| `aether_generate(s, prompt, chat, temperature, top_p, max_tokens, seed, cb, user, &stats)` | generate and stream the reply |
| `aether_chat(s, msgs, n, temperature, top_p, max_tokens, seed, cb, user, &stats_v2)` | the assistant's next message of a conversation, in the chat template |
| `aether_chat_prompt_len(s, msgs, n, &len)` | the tokens a conversation takes in the template |
| `aether_last_stats(s, &stats_v2)` | the full stats of the last `aether_generate` / `aether_chat` |
| `aether_n_ctx(s)` | the context the session was opened with (`max_seq`) |
| `aether_set_lookup(s, k, ngram)` | prompt lookup decoding for later `aether_generate` calls |
| `aether_open_loops_dsp(path, dir, cores, max_seq, kv_cache, loops, &s)` | `aether_open_loops` with the prompts' matrix products on the DSP, over one copy of the weights |
| `aether_loops(s)` | a looped model's (Dory2) loops per token; 0 for a model without loops |
| `aether_set_loops(s, loops)` | another count from now on, without loading again; it empties the KV cache |
| `aether_prompt_on_cpu(s)` | 1 if prompts run on the CPU |
| `aether_decode_on_cpu(s)` | 1 if decode runs on the CPU behind a GPU prompt |
| `aether_vocab_size(s)` | the length of the logits |
| `aether_tokenize(s, text, tokens, cap, &n)` | text to token ids |
| `aether_detokenize(s, tokens, n, buf, cap, &n_bytes)` | token ids to bytes |
| `aether_eval(s, tokens, n, pos, logits, cap)` | one pass; the last token's logits |
| `aether_decide(s, request, &json)` | a decision model's typed answers, JSON in and out ([decision.md](decision.md)) |
| `aether_open_vision(path, mmproj, cores, max_seq, image_max_tokens, &s)` | `aether_open` with a vision encoder (an mmproj GGUF), for images |
| `aether_decide_images(s, request, images, n, &json)` | `aether_decide` with `n` `AetherImage`s (RGB pixels) |
| `aether_chat_vision(s, msgs, n, temperature, top_p, max_tokens, seed, cb, user, &stats_v2)` | `aether_chat` with pictures (LFM3-VL): `AetherVisionMessage`s ([vision.md](vision.md)) |
| `aether_chat_json(s, messages_json, tools_json, temperature, top_p, max_tokens, seed, cb, user, &stats_v2, &reply)` | `aether_chat` with OpenAI-style JSON messages and tools; `reply` the assistant message with its `tool_calls`, finish `AETHER_FINISH_TOOL_CALLS` ([tools.md](tools.md)) |
| `aether_options_default(&opts)` | an `AetherOptions` with the defaults (size set): every sampling setting of one call |
| `aether_chat_opts(s, msgs, n, &opts, cb, on_prompt, user, &stats_v2)` | `aether_chat` with all settings per call (none kept in the session) and `on_prompt(done, total, user)` told of the prompt's reading in chunks; returning 0 there stops with `AETHER_FINISH_CANCELLED`, the chunks read kept for the next call |
| `aether_chat_json_opts(s, messages_json, tools_json, &opts, cb, on_prompt, user, &stats_v2, &reply)` | `aether_chat_json` the same way |
| `aether_has_tools(s)` | 1 if the model renders tools |
| `aether_chat_vision_prompt_len(s, msgs, n, &len)` | the tokens such a conversation takes, its images included |
| `aether_open_audio(path, mmproj, cores, max_seq, &s)` | `aether_open` with LFM3-Audio's audio mmproj, for audio in and speech out |
| `aether_open_media_gpu(path, mmproj, cores, max_seq, image_max_tokens, &s)` | LFM3-VL or LFM3-Audio on the GPU, the encoder there too; `cores` given: decode on the CPU |
| `aether_open_media_dsp(path, mmproj, dir, max_seq, image_max_tokens, &s)` | LFM3-VL or LFM3-Audio with the LM on the DSP, the encoder on the CPU |
| `aether_open_media_dsp_cpu_decode(path, mmproj, dir, cores, max_seq, image_max_tokens, &s)` | the same with decode on a CPU copy on `cores` |
| `aether_open_media_encoders_gpu(path, mmproj, cores, dir, max_seq, image_max_tokens, &s)` | LFM3-VL or LFM3-Audio with the encoder on the GPU, the LM on the CPU (`dir` NULL) or the DSP |
| `aether_chat_audio(s, msgs, n, temperature, top_p, max_tokens, seed, cb, user, &stats_v2)` | `aether_chat` with clips (LFM3-Audio): `AetherAudioMessage`s ([speech.md](speech.md)) |
| `aether_chat_audio_prompt_len(s, msgs, n, &len)` | the tokens such a conversation takes, its clips included |
| `aether_chat_speech(s, msgs, n, temperature, top_p, max_tokens, seed, on_text, on_audio, user, &stats_v2)` | a reply in text and speech, interleaved (LFM3-Audio's voice chat; [text-to-speech.md](text-to-speech.md)) |
| `aether_transcriber_open(dir, cores, &t)` | load a Whisper or Moonshine checkpoint directory for speech to text ([speech.md](speech.md)) |
| `aether_transcriber_open_gpu(dir, &t)` | Whisper with its encoder on the GPU |
| `aether_transcriber_from_session(s, &t)` | a transcriber on an LFM3-Audio session's weights (shared; it may outlive the session) |
| `aether_transcribe(t, samples, n, rate, language, translate, &json)` | 16 kHz mono f32 samples to a transcript: text, language and timed segments as JSON |
| `aether_transcriber_close(t)` | free the transcriber |
| `aether_synthesizer_open(path, cores, format, imatrix, &s)` | load a Qwen3-TTS model for text to speech: the GGUF from `aether quantize` (`format` and `imatrix` NULL), or a checkpoint directory, its talker and code predictor quantized at load time as `format` (`"f32"` or NULL, `"q8_0"`, `"q5_0"`, `"q4_0"`, `"q4_k_m"`) with the importance matrix `imatrix` if not NULL ([text-to-speech.md](text-to-speech.md)) |
| `aether_synthesizer_from_session(s, &syn)` | a synthesizer on an LFM3-Audio session's weights (its mmproj with the speech generator) |
| `aether_synthesizer_info(s, &json)` | the voices, the languages and the sample rate (24000) as JSON |
| `aether_speak(s, text, voice, language, temperature, seed, on_audio, user)` | text to 24 kHz mono f32 audio, streamed through `on_audio` (returning 0 stops) |
| `aether_synthesizer_close(s)` | free the synthesizer |
| `aether_last_error()` | the last error's message on this thread |
| `aether_last_error_code()` | the last failed call's code on this thread |
| `aether_close(s)` | free the session |

`aether_eval` runs positions in order: `pos` may not skip past the
positions already run, and LFM3 and Gemma 4 (conv layers, sliding windows)
cannot step back except to 0. `aether_generate` starts over at 0.

## Chat

A conversation is an array of `AetherMessage { int role; const char *content; }`
(`AETHER_ROLE_SYSTEM`, `_USER`, `_ASSISTANT`). Send the whole conversation
each turn: the session keeps its KV cache, so the turns it already ran are
reused (`reused_tokens`) and only the new part runs. Models whose state is
all KV cache (Qwen, SmolLM2) reuse any common prefix; LFM3 and Gemma 4
(conv layers, sliding windows) reuse only a conversation that continues the
cache exactly, and start over otherwise. Before a turn, check
`aether_chat_prompt_len` + `max_tokens` against `aether_n_ctx` and drop old
turns if it does not fit (`aether_chat` refuses it).

With LFM3-VL (a session from `aether_open_vision` with its mmproj), user
messages can show pictures: `aether_chat_vision` takes
`AetherVisionMessage { int role; const char *content; const AetherImage
*images; size_t n_images; }`, each image's RGB pixels copied during the
call and placed before the message's text. The session remembers which
picture sits where in its cache, so a next turn keeping the same pictures
does not encode them again ([vision.md](vision.md)). CPU sessions only.

With LFM3-Audio (a session from `aether_open_audio`), user messages can
hold clips the same way: `aether_chat_audio` takes `AetherAudioMessage {
int role; const char *content; const AetherAudio *audio; size_t n_audio;
}`, each `AetherAudio { const float *samples; size_t n; uint32_t rate; }`
16 kHz mono, copied during the call ([speech.md](speech.md)).
`aether_chat_speech` answers in text and speech at once.

`AetherStatsV2` starts with `size`: set it to `sizeof(AetherStatsV2)`.
Fields are only added at the end and only `size` bytes are written, so a
program built against an older header keeps working. `finish` is one of
`AETHER_FINISH_LENGTH` (`max_tokens` or the context: the reply was cut),
`_EOG` (the model ended its turn), `_STOP` (a stop string), `_CANCELLED`
(the callback returned 0) and `_TOOL_CALLS` (the model called tools,
`aether_chat_json`). Values may be added later: treat an unknown one as `_LENGTH`.

Sampling: temperature 0 is greedy; a negative temperature or top-p takes
the model family's defaults (LFM3's differ: temperature 0.1, top-p 1.0,
top-k 50; a negative top-p brings the family's top-k too).

## Examples

- `crates/aether-capi/examples/c/smoke.c`: open, generate, print the stats.
- `crates/aether-capi/examples/c/chat.c`: two turns of a chat, with the
  length check and the reused tokens.
- `crates/aether-capi/examples/c/logits.c`: a greedy loop of one's own with
  `aether_tokenize`, `aether_eval` and `aether_detokenize`.
- `android/aether/`: the Android library (AAR): `dev.aether.Aether` and `dev.aether.Transcriber` (Whisper) in Kotlin and their JNI shim, `src/main/cpp/aether_jni.c`.
