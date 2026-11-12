# Text to speech

Aether speaks text with **Qwen3-TTS 12 Hz 0.6B CustomVoice** (Qwen, Apache
2.0), from its Hugging Face directory: nine preset voices, ten languages,
24 kHz mono audio, streamed as it is made. The CPU runs it; the GPU and the
DSP refuse it (`Unsupported`) for now.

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
$ aether speak -m hostdata/Qwen3-TTS-12Hz-0.6B-CustomVoice -p "Hello there, how are you today?" --voice serena -l en -o hello.wav
$ aether speak -m DIR --list-voices
```

`-p` (the text) or `-f` (a text file), `-o` (the WAV file, 16-bit, default
`output.wav`), `--voice` (`aiden`, `dylan`, `eric`, `ono_anna`, `ryan`,
`serena`, `sohee`, `uncle_fu`, `vivian`; default the first), `-l` (`english`,
`chinese`, … or `en`, `zh`, …; default `auto`, the model's own guess),
sampling (`--temp`, `--top-k`, `--top-p`, `--repeat-penalty`, `-s`; the
reference's defaults: temperature 0.9, top-k 50, repetition penalty 1.05),
`--max-seconds`, `-q` and `--imatrix` (the talker and the code predictor
quantized, below), and the thread flags of the other subcommands.

## Quantized: Q4_K_M with an importance matrix

On a phone, use **`-q q4_k_m` with an importance matrix**: it measures as
intelligible as the f32 reference (the table under "How it is checked"),
and the talker and code predictor read about a seventh of f32's bytes per
frame.

```
$ aether imatrix -m DIR -f tools/tts_calibration.txt -o DIR/imatrix.gguf   # once, from the f32 model
$ aether speak -m DIR -q q4_k_m --imatrix DIR/imatrix.gguf -p "Hello there." -o hello.wav
```

`aether imatrix` with a Qwen3-TTS directory speaks each line of the text
(the voices in turn) with the f32 model and records, for every layer matrix
of the talker and of the code predictor, the mean x² of each input column:
llama.cpp's importance matrix, in its GGUF format (entry names prefixed
`talker.` and `code_predictor.`). The quantizers then spend their accuracy
on the columns the model leans on, as `llama-quantize --imatrix` does.
`tools/tts_calibration.txt` (34 lines, English and Chinese and a line in
each other language, none of them the sentences scored below) took 30
minutes on 8 PC cores. Quantizing happens at load time, so the same file
serves every format.

The formats (`-q`; `--tts-format` for the server, `format` in C and
Kotlin, `SynthesizerOptions::format` in Rust):

| `-q` | The layers' matrices | The output heads and the text projection |
| --- | --- | --- |
| `f32` (default) | f32 | f32 |
| `q8_0` | Q8_0 | Q8_0 |
| `q5_0` | Q5_0 | Q8_0 |
| `q4_0` | Q4_0 | Q8_0 |
| `q4_k_m` | llama.cpp's Q4_K_M mix: Q4_K, with Q6_K for attn_v and ffn_down in the first and last eighth of the layers and every third one between | Q6_K |

The embedding tables (only looked up) and the codec stay as they are. The
heads stay wider than the layers, as llama.cpp keeps a model's classifier
wider: with 4-bit heads the talker drifted further from the reference.

## The library

```rust
use aether::{Backend, SpeakOptions, Synthesizer};

let tts = Synthesizer::load("Qwen3-TTS-12Hz-0.6B-CustomVoice", &Backend::Cpu { cores: None })?;
// or quantized: Synthesizer::load_with(dir, &backend, &SynthesizerOptions {
//     format: Format::Q4_K_M, imatrix: Some("…/imatrix.gguf".into()) })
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
Synthesizer.open(dir, cores = "2-7", format = "q4_k_m", imatrix = "$dir/imatrix.gguf").use { tts ->
    tts.speak("Hello there.", voice = "ryan", language = "en") { samples ->   // FloatArray, 24 kHz
        track.write(samples, 0, samples.size, AudioTrack.WRITE_BLOCKING)
        true
    }
}
```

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
| **Aether Q4_K_M, importance matrix** | **0.28%** | **0%** | 128 s |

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
On the phone (iQOO 13, cores 2–7, a 5 s sentence): Q4_K_M with the
importance matrix speaks at 1.20x real time, the first audio after 146 ms;
Q4_0 1.25x (110 ms), Q8_0 1.00x, f32 0.47x. A 17.6 s passage ran at 0.74x
on a phone that had warmed up (the clocks drop under sustained load), so
speed work is still owed; `plans/architectures-and-audio.md`, G6, has the
details.
