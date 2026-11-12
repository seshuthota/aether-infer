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
`--max-seconds`, `-q` (`f32`, the default, `q8_0` or `q4_0`: the talker
and the code predictor quantized, see below; under `q4_0` the output heads
and the text projection are Q8_0), and the thread flags of the other
subcommands.

## The library

```rust
use aether::{Backend, SpeakOptions, Synthesizer};

let tts = Synthesizer::load("Qwen3-TTS-12Hz-0.6B-CustomVoice", &Backend::Cpu { cores: None })?;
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
Synthesizer.open(dir, cores = "2-7").use { tts ->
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

The few errors are Whisper's on a tongue twister ("she sells sea shells …"),
in both the reference's and ours. Q8_0 changes the codes themselves: fed
the reference's codes, greedy Q8_0 picks the same first code 94% of the
time and the same other codes 91%, so greedy Q8_0 output is a different
(still intelligible) take, not the reference's. Q4_0 drifts further: the
same first code 90% of the time, the same other codes 43%. Its speech is
still understood (Whisper's errors: "ten left" for "turn left" after a
short hiss at the start of one clip, "a main" for "the main"), but it is
the least clean of the three. Keeping the code predictor in Q8_0 under a
Q4_0 talker measured about the same (1.2%), so it is not offered; with
4-bit output heads the talker drifts further (84%), so they stay Q8_0.

Speed is not tuned yet: on the PC (f32), a frame takes about 190 ms, so
speech comes out at about 0.4x real time; the first audio comes after about
0.23 s (the PC has no SIMD kernels for Q8_0 or Q4_0, so they are no
faster there). Loading widens the checkpoint to f32 before quantizing it,
so loading peaks at 4.7 GB (f32), 3.1 GB (Q8_0) or 2.9 GB (Q4_0) of memory.
The phone's numbers are the plan's next step
(`plans/architectures-and-audio.md`, G6).
