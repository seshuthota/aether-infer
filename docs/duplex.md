# Full-duplex voice chat (LFM3-Audio)

A conversation, not a turn: the model listens to 16 kHz audio as it arrives,
answers in speech and text when it hears a question, and murmurs ("mm-hmm")
while it listens. Everything runs in one stream of 80 ms steps, on the CPU.

The model is `MAdel121/LFM3-Audio-2B-Full-Duplex` (LiquidAI's LFM3-Audio-2B
with a LoRA adapter and an ear head), on reference commit `6e1cdbc`. **Its
weights, its backchannel clips and the ear head are released for
non-commercial use only.** They live in `hostdata/` (gitignored) and are
never bundled: not in the AAR, not in a release, not in a fetch default.
Re-read the model's license before you ship anything built on this.

```
hostdata/lfm3-duplex/fetch.sh       # the reference checkout at 6e1cdbc: adapter, ear head, clips
tools/merge_lfm3_duplex.py          # the LoRA merged into the base's tensors (F32)
aether quantize hostdata/lfm3-duplex/gguf/LFM3-Duplex-2B-F32.gguf \
    hostdata/lfm3-duplex/gguf/LFM3-Duplex-2B-Q4_K_M.gguf Q4_K_M
tools/make_lfm3_duplex_sidecar.py   # duplex.json and earhead.safetensors
```

The sidecar (`duplex.json`) is the reference's own numbers and data: the
quiet frames a listening step puts in the speech slot, the three approved
backchannel clips, the thresholds, the prompt's token ids and the ear head's
line and gates. `earhead.safetensors` next to it is the head's weights.

## The command

```
$ aether duplex -m LFM3-Duplex-2B-Q4_K_M.gguf \
      --mmproj mmproj-LFM3-Duplex-F32.gguf \
      --duplex duplex.json \
      -f question.wav -o answer.wav --json answer.json
duplex: question.wav: 10.48 s of audio, 1 turn, 0 murmurs, 54 speech frames in 9.1 s (1.2x real time)
```

The input is a 16 kHz mono WAV (more channels are averaged); anything else
first goes through ffmpeg: `ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`. The
output is stereo at 24 kHz: you on the left, the model on the right, each
turn where it sounded, as the reference's own `eval/demo.py` mixes it. The
left channel is resampled linearly (demo.py uses scipy's polyphase), so it
is for listening, not for measuring.

`--json` writes the reference's rows: `turns` and `backchannels` with
`start_s`, `end_s`, `speech_frames`, `ended_by_itself`, `r_end` and `text`,
and `listening` with each step's `p_start`, `p_start`'s decision, `p_bc`
and its decision (`p_audio_start` too when the sidecar has the ear head).
The top-level fields are the settings the run used; there is no `adapter`,
`code_sha256` or `torch` (the Python-only ones), and `engine` is `aether`.

Flags: `--start-over`, `--end-over`, `--bc on|off`, `--bc-gain`,
`--text-penalty`, `--speech-top-k`, `-s/--seed`, `-c/--ctx-size` and the
thread flags of the other subcommands. Every threshold defaults to the
sidecar's, which is the reference's champion.

`--bc off` keeps the model's readings but never opens a murmur. `--bc-gain`
scales a murmur's clip; the champion's is 0.5.

## The library

```rust,no_run
use aether::{DuplexEvent, DuplexOptions, DuplexSession, LoadOptions, Model};

# fn main() -> Result<(), aether::Error> {
let model = Model::load("LFM3-Duplex-2B-Q4_K_M.gguf", &LoadOptions {
    mmproj: Some("mmproj-LFM3-Duplex-F32.gguf".into()),
    ..Default::default()
})?;
let mut chat = DuplexSession::open(&model, "duplex.json", &DuplexOptions::default())?;
let block: Vec<f32> = vec![0.0; 1_600];           // 16 kHz mono, any length
let (mut tokens, mut audio) = (Vec::new(), Vec::new());
for event in chat.push(&block)? {
    match event {
        DuplexEvent::Audio(samples) => audio.extend_from_slice(&samples),   // 24 kHz
        DuplexEvent::Text(token) => tokens.push(token),
        DuplexEvent::TurnStart { .. } | DuplexEvent::TurnEnd { .. } | DuplexEvent::Listening(_) => {}
    }
}
for event in chat.finish()? {
    if let DuplexEvent::Audio(samples) = event { audio.extend_from_slice(&samples); }
}
let text = chat.detokenize(&tokens)?;             // a turn's text
# println!("{text} {} samples", audio.len());
# Ok(())
# }
```

`push` takes any number of samples (the front end buffers its 80 ms) and
returns the events of every step it completed, in order: the listening
reading, the turns that open, the text, the audio, then the turns that
close. `finish` flushes the codec's held-back tail and closes what is still
open. `settings()` reports the values the session runs with;
`detokenize` turns a turn's tokens into text with the model's own
tokenizer, dropping the speech markers as the reference does. The session
runs on the CPU; the GPU and the DSP refuse it (`Unsupported`) for now.

## How it is checked

The reference is the only oracle: its Python (`duplex/conversation.py`,
`duplex/bc_head.py`, `eval/demo.py`) at commit `6e1cdbc`, run through
`tools/hf_dump_lfm3_duplex.py` into the goldens under
`testdata/lfm3-duplex/` (regenerated, not committed).

- **The front end** (D2): the streaming ear against the whole-clip encode,
  rows ≤ 2.0e-6, no allocation per token, 13.7 ms a token on the PC.
- **Teacher-forced** (D3): every LM call's hidden state, `p_start`, `r` and
  the first MaskGIT pass, ≤ 3.2e-5.
- **End to end** (D3): fed the reference's own MaskGIT orders (the order is
  the RNG's only reach), the f32 greedy run reproduces all four clips
  exactly: every frame's codes and end flag, the text tokens, the turns and
  the streamed codec audio (≤ 7.6e-6). With the engine's own RNG the first
  divergence is q1's 63rd frame, as documented.
- **The ear head and murmurs** (D4): the head's reading on all 502 listening
  steps of the four clips (≤ 8.0e-7), the whole listening chain's gated
  `p_bc` and decisions against the reference's log (≤ 1.8e-6), a murmur's
  clip sample by sample (≤ 2.2e-6), and "an answer starts while a murmur
  plays" through a test-only reference variant.
- **The API** (D5): `DuplexSession` on q1 with the reference's orders gives
  its turn's start and stop frames, its 17 text tokens, its 5.52 s of audio
  (≤ 2.0e-6) and all 61 listening steps (≤ 6.2e-6).
- **The CLI** (D5): on the four clips with the champion's own sampling (the
  engine's RNG is not torch's, so the sampled speech differs), the turns
  still start where the reference's do and the text is the same; the table
  is in `plans/lfm3-duplex.md`.

## Limits

- **Headphones only.** There is no echo cancellation: with a speaker, the
  model hears itself. Android's `AcousticEchoCanceler` on the
  `VOICE_COMMUNICATION` source may be enough; it is not measured yet.
- **English, research use.** The reference's prompt and clips are English;
  the license is non-commercial.
- **CPU only for now**, and the real-time budget is the next plan phase
  (D6): the PC runs the f32 model at about 0.3x real time with 8 cores, the
  Q4_K_M model faster; the phone numbers come with D6.
- **One conversation per session.** The KV cache only grows; a long
  conversation fills `-c` (4096 tokens, about 5 minutes).
