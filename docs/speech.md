# Speech to text

Aether transcribes speech with **Whisper** (OpenAI, MIT), the multilingual
tiny, base and small checkpoints, from their Hugging Face directories, with
**Moonshine Streaming**, and with **LFM3-Audio-2B** (LiquidAI, LFM Open
License v1.0), a chat model that also hears and speaks ([below](#lfm3-audio-a-chat-model-that-hears)).
The CPU runs them. On the GPU (`Backend::Gpu`, the `vulkan` feature):
Whisper's encoder (its matrices as Q8_0; the decoder stays on the CPU), and
LFM3-Audio's LM with its audio encoder; LFM3-Audio's LM also runs on the
DSP (its encoder then on the CPU, or on the GPU with
`LoadOptions::encoders_on_gpu`, `--mmproj-gpu`). Moonshine refuses the other backends
(`Unsupported`) for now.

| Whisper's encoder, one 30 s window, PC (x86 CPU f32 / Intel GPU Q8_0) | CPU | GPU |
| --- | --- | --- |
| tiny | 0.20 s | 0.31 s |
| base | 0.44 s | 0.63 s |
| small | 1.6 s | 2.0 s |

(On the PC the x86 CPU's f32 path is the faster one; the phone's numbers
are owed. On the GPU the transcripts match the reference's on 5 of 5
speech clips for base and small, 4 of 5 for tiny, whose clip 2 differs
from token 11; the encoder's output is within 3–6 % RMS of
transformers'.)

```
tools/fetch_models.sh whisper      # whisper-tiny and -base in testdata/models/, -small's weights in hostdata/,
                                   # and five 16 kHz test clips in testdata/audio/ (needs ffmpeg)
```

## The command

```
$ aether transcribe -m testdata/models/whisper-base -f testdata/audio/jfk.wav
[00:00:00.000 --> 00:00:11.000]  And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.
```

The flags are whisper.cpp's common ones: `-m` (the checkpoint directory),
`-f` (a WAV file; repeat for more), `-l` (`en`, `de`, …; default `auto`, the
language detected from the first 30 seconds), `-tr` (translate into
English), `-nt` (the text alone), and the thread flags of the other
subcommands (`-t`, `-C`, `--cores`).

The audio must be a 16 kHz WAV (PCM 8/16/24/32-bit or 32-bit float, any
number of channels, which are averaged). Anything else is converted first:

```
ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav
```

Audio longer than 30 seconds is decoded a window at a time, each window
starting where the last one's final complete segment ended, as transformers'
long-form `generate` does.

## The library

```rust
use aether::{Audio, Backend, TranscribeOptions, Transcriber};

let whisper = Transcriber::load("whisper-base", &Backend::Cpu { cores: None })?;
let audio = Audio::new(16000, samples)?;          // mono f32 PCM in [-1, 1]
let t = whisper.transcribe(&audio, &TranscribeOptions { language: Some("en".into()), ..Default::default() })?;
println!("{} ({})", t.text, t.language);
for s in &t.segments {
    println!("[{:.2} --> {:.2}] {}", s.start, s.end, s.text);
}
```

A `Transcriber` is separate from `Model`: a speech model has no chat,
sessions or KV cache to share. Like a `Model` it is a cheap, `Send + Sync`
handle; transcriptions on one handle take turns on its threads. The library
takes samples, not files: decoding and resampling are the caller's.

## How it is checked

Against transformers 5.22.1 in f32 on the CPU (`tools/hf_dump_whisper.py`),
on tiny and base:

| Step | Check | Measured |
| --- | --- | --- |
| Log-mel features | the processor's `input_features`, 8 clips (speech, a tone, noise, near-silence) and an 86 s clip's whole-clip features | ≤ 1.9e-5 absolute |
| Mel filter bank | the matrix the processor stores | f32 rounding |
| Encoder | every block's output, 8 clips | ≤ 2.9e-5 relative per block, ≤ 1.6e-4 at the output |
| Decoder | every block and the logits at every position, 5 speech clips | ≤ 3e-5 relative |
| Greedy decoding | tokens, without and with timestamps; the detected language | identical |
| Long audio | an 86 s clip: 13 segments' tokens, start and end, and the text, with the language given and detected | identical (times to 1e-6) |
| Text | the tokenizer's decode of the reference's tokens | identical |

From C: `aether_transcriber_open`, `aether_transcribe` (samples in, the
transcript as JSON out: `{"text", "language", "segments": [{"start", "end",
"text"}], "elapsed_ms"}`) and `aether_transcriber_close` ([c-api.md](c-api.md)).

Over HTTP: `aether serve -m MODEL --whisper DIR` adds OpenAI's
`POST /v1/audio/transcriptions` and `/v1/audio/translations`
([serve.md](serve.md)):

```
curl localhost:8080/v1/audio/transcriptions -F file=@clip.wav -F response_format=srt
```

On Android, the AAR's `dev.aether.Transcriber` wraps the C calls:

```kotlin
Transcriber.open(dir, cores = "2-7").use { w ->
    val json = w.transcribe(samples, rate = 16000, language = "en")   // samples: FloatArray
}
```

## LFM3-Audio: a chat model that hears

LFM3-Audio-2B is LFM3 (the text model Aether already runs) with an audio
encoder in front and a speech generator behind ([text-to-speech.md](text-to-speech.md)).
LiquidAI ships it as two files, and an app ships the same two:

| File | Size |
| --- | --- |
| `LFM3-Audio-2B-Q4_K_M.gguf` (the LM; `-Q8_0`: 1.85 GB) | 1.10 GB |
| `mmproj-LFM3-Audio-2B-Q8_0.gguf` (the encoder, depth decoder and codec; `-F16`: 571 MB) | 304 MB |

The mmproj loads with the model, so one load serves a chat with clips,
transcription and speech. Clips are 16 kHz mono; each becomes 12.5 tokens a
second of the context.

```
$ aether transcribe -m LFM3-Audio-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-Audio-2B-Q8_0.gguf -f jfk.wav -l en
[00:00:00.000 --> 00:00:11.000]  And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.
```

`-l` names the language in the model card's prompt (`Perform ASR in
English.`; 18 languages: `ar`, `da`, `de`, `el`, `en`, `es`, `fi`, `fr`,
`he`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `sv`, `tr`, `zh`); without it the
prompt is `Perform ASR.`. `-tr` translates into English and needs `-l`. The
transcript is one segment over the clip (the model gives no timestamps),
and the clip must fit the context (`-c`, default 4096: about five
minutes).

In the library, the model is loaded once and the transcriber shares it:

```rust
use aether::{Audio, LoadOptions, Message, Model, TranscribeOptions, Transcriber};

let model = Model::load("LFM3-Audio-2B-Q4_K_M.gguf", &LoadOptions { mmproj: Some("mmproj-LFM3-Audio-2B-Q8_0.gguf".into()), ..Default::default() })?;
let asr = Transcriber::from_model(&model)?;
let t = asr.transcribe(&Audio::new(16000, samples)?, &TranscribeOptions { language: Some("en".into()), ..Default::default() })?;

// Or any chat about a clip (the card's prompts: "Perform ASR in English.",
// "Translate the following speech from French to English in text form.",
// questions about the sound):
let mut s = model.session()?;
let ask = [Message::system("Answer questions about the provided audio clip."), Message::user_with_audio("What is said here?", vec![clip])];
s.chat(&ask, &opts, |piece| { print!("{}", String::from_utf8_lossy(piece)); true })?;
```

A next turn that keeps the same clips reuses their tokens from the cache.
From C: `aether_open_audio`, `aether_chat_audio`,
`aether_transcriber_from_session` ([c-api.md](c-api.md)); on Android,
`Aether.openAudio`, `Aether.Message(..., audio = listOf(Aether.Audio(samples)))`
and `Transcriber.fromSession`; over HTTP, `aether serve -m MODEL --mmproj
MMPROJ` serves `/v1/audio/transcriptions` with the model itself.

Checked against the checkpoint's own code (transformers, f32 CPU,
`tools/hf_dump_lfm3_audio.py`, four clips: two English, Chinese, French):

| Step | Check | Measured |
| --- | --- | --- |
| Log-mel features | the processor's | ≤ 2e-3 worst, < 1% of values over 1e-4 (the f32 reference is loose at near-silent bins: numpy in f64 differs from it by 1.3e-3 too) |
| Encoder | every layer, the projector's rows (F16 mmproj; Q8_0) | ≤ 1.3e-6 (F16), ≤ 2e-2 (Q8_0) |
| Prompt | the ids, the audio placeholders expanded | identical |
| ASR | the last prompt logits and greedy text, BF16 LM | ≤ 3e-6; all four transcripts identical |
| ASR, shipped | Q8_0 and Q4_K_M LMs with the Q8_0 mmproj | all four transcripts identical |

On the phone (iQOO 13, 6 threads on cores 2–7, the Q4_K_M LM and the Q8_0
mmproj, on battery; `plans/next-six.md`, T2 H9), each transcript identical
to the reference's:

| Clip | Audio | Time | Real time | Peak RSS |
| --- | --- | --- | --- | --- |
| jfk (English) | 11.0 s | 1.84 s | 6.0× | 1.42 GB |
| French | 4.2 s | 0.91 s | 4.7× | 1.35 GB |
| Chinese | 6.6 s | 1.25 s | 5.3× | 1.40 GB |

The model load (about 1 s from a warm page cache) is not counted. The PC's
x86 path is slow for any LFM3 (8 tokens a second).

Not done yet (`plans/architectures-and-audio.md`, Part F): speed on the
phone against whisper.cpp, and Moonshine's streaming models. Speed is not
tuned yet: on the PC, base transcribes an 11-second clip in about 4 s, most
of it in the encoder. Its attention runs as matrix products (the NEON GEMM
on the phone), not measured on the phone yet.
