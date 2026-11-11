# Speech to text

Aether transcribes speech with **Whisper** (OpenAI, MIT), the multilingual
tiny, base and small checkpoints, from their Hugging Face directories. The
CPU runs it; the GPU and the DSP refuse it (`Unsupported`) for now.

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

Not done yet (`plans/architectures-and-audio.md`, Part F): speed on the
phone against whisper.cpp, and Moonshine's streaming models. Speed is not
tuned yet: on the PC, base transcribes an 11-second clip in about 4 s, most
of it in the encoder. Its attention runs as matrix products (the NEON GEMM
on the phone), not measured on the phone yet.
