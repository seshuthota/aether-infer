# Text to speech

Aether speaks text with **Qwen3-TTS 12 Hz 0.6B CustomVoice** (Qwen, Apache
2.0), from its Hugging Face directory: nine preset voices, ten languages,
24 kHz mono audio, streamed as it is made. It also speaks with
**LFM3-Audio-2B** (LiquidAI), a chat model that answers in speech, alone or
interleaved with its text ([below](#lfm3-audio-speech-from-a-chat-model)).
The CPU runs Qwen3-TTS; the GPU and the DSP refuse it (`Unsupported`) for
now. LFM3-Audio's voice chat also runs with its LM on the GPU
(`Backend::Gpu`, `GpuWithCpuDecode`; its depth decoder and codec on the
CPU) and on the DSP (`Backend::Dsp`, `-dev dsp`; the same). On the phone
(Q4_K_M, battery) the DSP runs the prompt faster than the CPU (165 tokens
with a clip: 0.73–0.80 s against 1.1–1.2 s) but a speech reply slower
(0.84–1.14x real time against 1.1–1.5x): each frame is an LM step, and
the DSP's decode step is the slower one.

```
tools/fetch_models.sh qwen3tts     # the small files in testdata/models/, the 1.8 GB checkpoint and
                                   # the codec (speech_tokenizer/) in hostdata/Qwen3-TTS-12Hz-0.6B-CustomVoice/
```

The model is three parts: a 28-layer Qwen3 *talker* that makes the first
of 16 codes for each 80 ms frame, a 5-layer *code predictor* that makes the
other 15, and the 12 Hz *codec decoder* that turns frames into audio. Each
frame is 1920 samples; the decoder streams, so the first audio comes after
one frame.

## The command

```
$ aether speak -m qwen3-tts-0.6b-q4_k_m.gguf -p "Hello there, how are you today?" --voice serena -l en -o hello.wav
$ aether speak -m qwen3-tts-0.6b-q4_k_m.gguf --list-voices
```

`-p` (the text) or `-f` (a text file), `-o` (the WAV file, 16-bit, default
`output.wav`), `--voice` (`aiden`, `dylan`, `eric`, `ono_anna`, `ryan`,
`serena`, `sohee`, `uncle_fu`, `vivian`; default the first), `-l` (`english`,
`chinese`, … or `en`, `zh`, …; default `auto`, the model's own guess),
sampling (`--temp`, `--top-k`, `--top-p`, `--repeat-penalty`, `-s`; the
reference's defaults: temperature 0.9, top-k 50, repetition penalty 1.05),
`--max-seconds`, and the thread flags of the other subcommands. `-m` is
the GGUF below or the checkpoint directory (f32, or quantized at load time
with `-q` and `--imatrix`).

## Shipping the model: one quantized GGUF

An app ships one GGUF file, made once on a PC, and loads it in place:

```
$ aether imatrix -m DIR -f tools/tts_calibration.txt -o imatrix.gguf     # once per checkpoint, from the f32 model
$ aether quantize --imatrix imatrix.gguf DIR qwen3-tts-0.6b-q4_k_m.gguf Q4_K_M
$ aether speak -m qwen3-tts-0.6b-q4_k_m.gguf -p "Hello there." -o hello.wav
```

The file holds the whole model: the talker and the code predictor
quantized, the codec decoder, the config and the tokenizer (the
checkpoint's own files, verbatim, in the metadata). It is 837 MB in Q4_K_M
(the checkpoint is 2.5 GB), loads in under a second on the PC (its matrices
are read in place from the mapped file; on Arm they are repacked for the
`smmla` kernels), and needs neither the checkpoint nor the importance
matrix on the device. Every surface takes it where it takes a checkpoint
directory: `Synthesizer::load`, `aether_synthesizer_open`, Kotlin's
`Synthesizer.open`, `aether serve --tts`.

**Use Q4_K_M with an importance matrix**: it measures as intelligible as
the f32 reference ("How it is checked" below). What `aether quantize` puts
in the file, by `TYPE`:

| `TYPE` | The stacks' matrices | Heads and text projection | Text embedding (looked up) | Codec decoder |
| --- | --- | --- | --- | --- |
| `F32` | as stored (bf16) | as stored | as stored | f32 |
| `Q8_0` | Q8_0 | Q8_0 | Q8_0 | f16 |
| `Q5_0` | Q5_0 | Q8_0 | Q8_0 | f16 |
| `Q4_0` | Q4_0 | Q8_0 | Q4_0 | f16 |
| `Q4_K_M` | llama.cpp's Q4_K_M mix: Q4_K, with Q6_K for attn_v and ffn_down in the first and last eighth of the layers and every third one between | Q6_K | Q4_K | f16 |

The heads stay wider than the layers, as llama.cpp keeps a model's
classifier wider (with 4-bit heads the talker drifted further from the
reference); the text embedding follows llama.cpp's `token_embd`. The small
tables of codec codes, the norms and the biases stay as stored, and the
codec's codebooks stay f32.

The importance matrix: `aether imatrix` with a Qwen3-TTS directory speaks
each line of the text (the voices in turn) with the f32 model and records,
for every layer matrix of the talker and of the code predictor, the mean x²
of each input column: llama.cpp's importance matrix, in its GGUF format
(entry names prefixed `talker.` and `code_predictor.`). The quantizers then
spend their accuracy on the columns the model leans on, as `llama-quantize
--imatrix` does. `tools/tts_calibration.txt` (34 lines, English and Chinese
and a line in each other language, none of them the sentences scored below)
took 30 minutes on 8 PC cores. It is needed only to make the GGUF.

For experiments, a checkpoint directory can also be quantized at load time
(`aether speak -m DIR -q q4_k_m --imatrix FILE`, `--tts-format` /
`--tts-imatrix` for the server, `SynthesizerOptions` in Rust, `format` and
`imatrix` in C and Kotlin): the same stacks and heads as the GGUF, the text
embedding and the codec as stored; it takes a while (14 s for Q4_K_M on the
PC) and the checkpoint's memory, so it is not what an app does.

## The library

```rust
use aether::{Backend, SpeakOptions, Synthesizer};

let tts = Synthesizer::load("qwen3-tts-0.6b-q4_k_m.gguf", &Backend::Cpu { cores: None })?;
let opts = SpeakOptions { voice: Some("ryan".into()), language: Some("en".into()), ..Default::default() };
let audio = tts.speak("Hello there.", &opts, &mut |chunk| {
    // play `chunk` (24 kHz f32 samples) as it arrives; false stops
    true
})?;
```

The first chunk comes after one frame (80 ms of audio), then about
`chunk_ms` (default 320) at a time. A `Synthesizer` is a cheap, `Send +
Sync` handle; calls on one handle take turns. As in the reference, a
special token's spelling inside the text (`<|im_end|>`) becomes that
special token.

From C: `aether_synthesizer_open`, `aether_synthesizer_info` (the voices,
languages and rate as JSON), `aether_speak` (the audio through a callback)
and `aether_synthesizer_close` ([c-api.md](c-api.md)).

Over HTTP: `aether serve -m MODEL --tts DIR` adds OpenAI's
`POST /v1/audio/speech` ([serve.md](serve.md)): `input`, `voice` (ours, not
OpenAI's names), `response_format` `wav` (the default here) or `pcm` (raw
24 kHz 16-bit little-endian, streamed as it is made), and Aether's
`language`, `seed`, `temperature`, `top_k`, `top_p`,
`repetition_penalty`, `max_seconds`:

```
curl localhost:8080/v1/audio/speech -d '{"input": "Hello there.", "voice": "ryan", "language": "en"}' -o hello.wav
curl -N localhost:8080/v1/audio/speech -d '{"input": "Hello there.", "voice": "ryan", "response_format": "pcm"}' \
  | ffplay -f s16le -ar 24000 -ac 1 -nodisp -autoexit -
```

The official `openai` package works (`client.audio.speech.create(...,
extra_body={"language": "en"})`, and `with_streaming_response` for `pcm`).

On Android, the AAR's `dev.aether.Synthesizer` wraps the C calls:

```kotlin
Synthesizer.open("$models/qwen3-tts-0.6b-q4_k_m.gguf", cores = "2-7").use { tts ->
    tts.speak("Hello there.", voice = "ryan", language = "en") { samples ->   // FloatArray, 24 kHz
        track.write(samples, 0, samples.size, AudioTrack.WRITE_BLOCKING)
        true
    }
}
```

## LFM3-Audio: speech from a chat model

LFM3-Audio-2B's mmproj ([speech.md](speech.md#lfm3-audio-a-chat-model-that-hears))
carries a speech generator: for each 80 ms frame, a depth decoder makes 12
codes from the LM's last hidden state (MaskGIT, three passes of a small
bidirectional transformer), and LiquidCodec turns frames into 24 kHz audio
(an inverse STFT). The frame goes back into the LM as the sum of its codes'
rows. The codec streams: the first audio comes after one frame.

Three ways to use it, all on one loaded model:

```
$ aether speak -m LFM3-Audio-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-Audio-2B-Q8_0.gguf -p "Hello there." --voice male -l en-gb -o hello.wav
$ aether speak -m LFM3-Audio-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-Audio-2B-Q8_0.gguf --chat -p "What is the capital of France?" -o reply.wav
$ aether speak -m LFM3-Audio-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-Audio-2B-Q8_0.gguf --chat --audio question.wav -o reply.wav
```

`--chat` answers the question (`-p`, or a 16 kHz clip with `--audio`) in
text and speech; the text goes to stdout as it comes, the speech to `-o`,
and `-n` bounds the reply's tokens.

```rust
use aether::{GenerateOptions, LoadOptions, Message, Model, SpeakOptions, SpeechEvent, Synthesizer};

let model = Model::load("LFM3-Audio-2B-Q4_K_M.gguf", &LoadOptions { mmproj: Some("mmproj-LFM3-Audio-2B-Q8_0.gguf".into()), ..Default::default() })?;

// 1. Text to speech: the card's prompt, "Perform TTS in <language> using a <voice> voice."
let tts = Synthesizer::from_model(&model)?;
tts.speak("Hello there.", &SpeakOptions { voice: Some("female".into()), language: Some("en".into()), ..Default::default() }, &mut |chunk| true)?;

// 2. Voice chat: text and speech interleaved (6 text tokens, then 12 frames, ...),
//    the question in text or as a clip (Message::user_with_audio).
let mut s = model.session()?;
s.chat_speech(&[Message::user("What is the capital of France?")], &GenerateOptions::default(), &SpeakOptions::default(), &mut |e| {
    match e {
        SpeechEvent::Text(piece) => print!("{}", String::from_utf8_lossy(piece)),
        SpeechEvent::Audio(samples) => { /* play, 24 kHz */ }
    }
    true
})?;
```

The voices are `female` and `male`; the languages the card's 19
(`american english` by default, `british english`, `arabic`, `chinese`, …,
or `en` / `en-us`, `en-gb`, `zh`, …). Sampling defaults to the card's
(temperature 1.0, top-k 128, a repetition penalty of 1.1 over each
codebook's last 4096 frames); `seed` fixes it. An interleaved reply's text
is greedy unless `GenerateOptions` says otherwise, and its speech says the
text.

From C: `aether_synthesizer_from_session` (then `aether_speak`) and
`aether_chat_speech` (two callbacks); on Android,
`Synthesizer.fromSession(session)` and `session.chatSpeech(...)`; over HTTP,
`aether serve -m MODEL --mmproj MMPROJ` serves `/v1/audio/speech` with the
model itself.

On the phone (iQOO 13, 6 threads on cores 2–7, the Q4_K_M LM and the Q8_0
mmproj, on battery; `plans/next-six.md`, T2 H9):

| Use | Real time | First audio | Peak RSS |
| --- | --- | --- | --- |
| Text to speech, 24 clips of 3.4–5.9 s (English and Chinese) | 1.5–2.2× | 297–488 ms | 1.47 GB |
| Voice chat, a typed question | 1.9–2.1× | 348–443 ms (first text 212–311 ms) | 1.48 GB |
| Voice chat, a spoken question (3 s) | 1.6× | 550 ms (first text 418 ms) | 1.58 GB |

The model load (about 1 s from a warm page cache) is not counted.

Checked against the checkpoint's own code (transformers, f32 CPU,
`tools/hf_dump_lfm3_audio.py`): the dump records the MaskGIT orders of its
seeded run, and the engine takes them in the test.

| Step | Check | Measured |
| --- | --- | --- |
| Depth decoder | the logits of every pass of every frame, with the reference's codes fed in | ≤ 9.6e-7 |
| Codec | the FSQ rows, the stack, the spectra and the waveform for the reference's codes | SNR 114–118 dB |
| Streaming codec | 1 frame, then 4 at a time, against the whole decode | ≤ 1e-6 |
| Speech, greedy | three prompts (English female and male, Chinese): every frame's codes, BF16 LM | identical |
| Interleaved, greedy | two questions: every text token and every frame's codes | identical |
| Through the API | sampled speech (Q8_0), transcribed by Whisper base | the words of the text |
| Intelligibility | 24 sampled clips (`tools/tts_quality.py`, the texts and seeds below, voices as genders), Whisper small: the reference (f32, the card's sampling, 110 s) against the engine (Q4_K_M LM, Q8_0 mmproj, on the phone, 108 s) | English letter errors 0.18% and 0%; Chinese character errors 1.11% for both |

## How it is checked

Against the reference package `qwen-tts` 0.1.1 (transformers 4.57.3) in f32
on the CPU (`tools/hf_dump_qwen3tts.py`), four cases: two English voices,
the language left to the model, Chinese, and the reference's streaming-text
prompt.

| Step | Check | Measured |
| --- | --- | --- |
| Tokenizer | the processor's ids for six texts (digits, mixed scripts, emoji, spaces, special tokens' text) | identical |
| Talker | the input rows, every layer's output, the codec head's logits at every frame | ≤ 6.4e-6 per layer, ≤ 1.6e-6 logits |
| Code predictor | its inputs and the logits of codes 1–15 of every frame | ≤ 2.4e-6, ≤ 5e-6 |
| Codec decoder | every stage (codebooks, pre-transformer, upsampling, decoder blocks) and the waveform | ≤ 4.3e-5 per stage; the waveform ≤ 5.6e-6, SNR 110–118 dB |
| Streaming decoder | frame by frame against the whole-clip decode | ≤ 9e-7, SNR ≥ 126 dB |
| Greedy generation | the codes of every frame and the waveform, all four cases | identical codes |

Sampled speech cannot equal the reference's sample for sample (another
random generator), so it is checked the way TTS papers check it
(`tools/tts_quality.py`): 24 clips (six English and two Chinese sentences,
three seeds each, five voices) from the reference and from the engine, all
transcribed by Whisper small (transformers):

| Audio from | English letter errors | Chinese character errors | Total audio |
| --- | --- | --- | --- |
| `qwen_tts` (f32, its default sampling) | 0.28% | 0% | 124 s |
| Aether f32 | 0.83% | 0% | 120 s |
| Aether Q8_0 (`-q q8_0`) | 0% | 0% | 129 s |
| Aether Q4_0 (`-q q4_0`) | 1.57% | 0% | 135 s |
| Aether Q4_0, importance matrix | 0.46% | 2.2% | 128 s |
| Aether Q4_K_M (`-q q4_k_m`) | 1.29% | 0% | 140 s |
| Aether Q4_K_M, importance matrix | 0.28% | 0% | 128 s |
| **The Q4_K_M GGUF an app ships** (importance matrix, text embedding Q4_K, codec f16) | **0.18%** | **0%** | 128 s |

The errors left at f32, Q8_0 and Q4_K_M with the importance matrix are
Whisper's on a tongue twister ("she sells sea shells …"), in the
reference's audio too. Without the importance matrix the 4-bit formats make
mistakes of their own: a short hiss before one clip, a filler "heh", a
repeated word, "ten left" for "turn left". Q4_0 with the importance matrix
garbled the end of one Chinese clip.

Quantizing changes the codes themselves. Fed the reference's codes
(teacher-forced, `*_drift_against_qwen_tts`), greedy decoding picks the
reference's code this often:

| Format | First code (talker) | Other 15 codes (code predictor) |
| --- | --- | --- |
| Q8_0 | 94% | 91% |
| Q5_0 | 92% | 62% |
| Q4_0 | 90% | 43% |
| Q4_0, importance matrix | 87% | 48% |
| Q4_K_M | 85% | 55% |
| Q4_K_M, importance matrix | 87% | 59% |

So quantized greedy output is a different take, not the reference's; the
first-code column moves by a few points from noise alone (173 frames). The
importance matrix shows most in the code predictor and in the listening
test.

Speed is not tuned yet: on the PC (f32), a frame takes about 190 ms, so
speech comes out at about 0.4x real time; the first audio comes after about
0.23 s (the PC has no SIMD kernels for Q8_0 or Q4_0, so they are no
faster there). Loading quantizes each matrix as it is read and lets go of
the file's pages, so loading peaks at 3.2 GB (f32), 1.6 GB (Q8_0) or 1.4 GB
(Q4_0, Q4_K_M) of memory; Q4_K_M takes longer to load (14 s on the PC
against 2.5 s for Q4_0: its quantizer searches each block's scales).
On the phone (iQOO 13, cores 2–7), the Q4_K_M GGUF loads in 1.4 s and
speaks a 4 s sentence at 1.32x real time, the first audio after 137 ms,
and a 20.6 s passage at 1.14x; peak memory 1.6 GB. That was on battery,
with the governor capping the cores at 2.4 GHz (3.5–4.3 GHz in hardware);
an earlier run with the clocks dropping further gave 0.74x on a long
passage, so speed work is still owed. Load-time quantization of the
directory, for comparison: Q4_K_M 1.20x, Q4_0 1.25x, Q8_0 1.00x, f32
0.47x on a 5 s sentence. `plans/architectures-and-audio.md`, G6, has the
details.
