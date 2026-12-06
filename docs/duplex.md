# Full-duplex voice chat (LFM3-Audio)

A conversation, not a turn: the model listens to 16 kHz audio as it arrives,
answers in speech and text when it hears a question, and murmurs ("mm-hmm")
while it listens. Everything runs in one stream of 80 ms steps: the LM on the
CPU, the GPU or the DSP, the ear and the speech on the CPU.

The model is `MAdel121/LFM3-Audio-2B-Full-Duplex` (LiquidAI's LFM3-Audio-2B
with a LoRA adapter and an ear head), on reference commit `6e1cdbc`. The base
model's LFM Open License allows commercial use below its revenue threshold,
but **the adapter and the ear head it adds are released non-commercially**
(see the two license texts in the reference's `LICENSE`), and the backchannel
clips are its voice. Treat the merged model, the clips and the head as
non-commercial. They live in `hostdata/` (gitignored) and are never bundled:
not in the AAR, not in a release, not in a fetch default. Re-read the
licenses before you ship anything built on this.

```
hostdata/lfm3-duplex/fetch.sh       # the reference checkout at 6e1cdbc: adapter, ear head, clips
LFM3_WEIGHTS=hostdata/lfm3-audio/hf \
  tools/.venv/bin/python tools/merge_lfm3_duplex.py hostdata/lfm3-duplex hostdata/lfm3-duplex/gguf
aether quantize hostdata/lfm3-duplex/gguf/LFM3-Duplex-2B-F32.gguf \
    hostdata/lfm3-duplex/gguf/LFM3-Duplex-2B-Q4_K_M.gguf Q4_K_M
LFM3_WEIGHTS=hostdata/lfm3-audio/hf \
  tools/.venv/bin/python tools/make_lfm3_duplex_sidecar.py \
      hostdata/lfm3-duplex hostdata/lfm3-duplex/gguf/duplex.json
```

For real time on the phone, quantize the LM and the mmproj (the ear, depth
decoder and codec read the mmproj every step):

```
aether quantize LFM3-Duplex-2B-F32.gguf LFM3-Duplex-2B-Q4_0.gguf Q4_0
aether quantize mmproj-LFM3-Duplex-F32.gguf mmproj-LFM3-Duplex-Q8_0.gguf Q8_0
aether duplex ... -ctk f16 -ctv f16
```

`hostdata/lfm3-audio/hf` is the base checkpoint's Hugging Face directory (the
tokenizer and the chat template the reference reads); the merge tool's
arguments are the reference checkout and the directory to write into.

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
duplex: question.wav: 10.48 s of audio, 1 turn, 0 murmurs, 54 speech frames in 34.2 s (0.31x real time)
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
The top-level fields are the settings the run used (the two bars, the gain,
the penalties, the speech top-k, the seed, the offset, the context's frame
count). It drops what demo.py knows and the engine does not log: `adapter`,
`bar`, `mode`, `bc_clips`, `bc_head`'s path and sha, `input_sha256`,
`text_repetition_penalty` (here `text_penalty`), `torch`, `code_sha256` and
the dtype's provenance; it adds `engine`.

Flags: `--start-over`, `--end-over`, `--bc on|off`, `--bc-gain`,
`--text-penalty`, `--speech-top-k`, `-s/--seed`, `-c/--ctx-size` and the
thread flags of the other subcommands. Every threshold defaults to the
sidecar's, which is the reference's champion.

`--bench` times the parts of a step instead of running a conversation
(`--depths 0,2000,6000`, `--steps N`, `--json out`): the ear's row, a
listening step (the LM's two rows and the ear head), the depth decoder's
three passes, and a codec frame, at KV depths, as p50/p95/max. It is D6's
instrument for the 80 ms budget.

`--bc off` keeps the model's readings but never opens a murmur. `--bc-gain`
scales a murmur's clip (the champion's 0.5); the audio the API and the WAV
carry for a murmur is already at that gain, as the reference's `on_step`
hands it over, so a player must not apply it again.

`-t` threads the LM only: the ear encoder, the depth decoder and the codec
run on the calling thread for now (D6 measures threading them).

## Live (microphone and speaker)

```
$ cargo build --release -p aether-cli --features live   # Linux: libasound2-dev
$ aether duplex -m LFM3-Duplex-2B-Q4_0.gguf \
      --mmproj mmproj-LFM3-Duplex-Q8_0.gguf --duplex duplex.json \
      --live -o talk.wav --json talk.json -c 8192 -t 8 -ctk f16 -ctv f16
duplex: live on Default Audio Device -> Default Audio Device (16000 Hz in, 24000 Hz out); headphones only, there is no echo cancellation
duplex: press Enter to stop
duplex: answer at 4.64 s (63 frames): The capital of Australia is Canberra. Anything else you'd like to know?
duplex: 10.48 s, 130 steps, AUDIO_ENDED: listening median 242.4 ms, p95 265.4 ms, slowest 334.2 ms (65 steps), speaking median 322.5 ms, p95 372.0 ms, slowest 1003.3 ms (64 steps); 129 steps over 80 ms; behind the microphone: median 13,552.1 ms, 95th 28,974.0 ms
duplex: speaker: 432 underruns (16,185 ms of silence while a turn was open), 220 ms high water, 0 ms dropped; microphone dropped 0 ms; wrote talk.wav and talk.json
```

`--live` runs the same conversation from the microphone and the speaker
instead of a file: 16 kHz mono in, 24 kHz out, one 80 ms step at a time.
It is behind the `live` cargo feature (cpal), so the library and a default
CLI build gain no dependency. The engine is paced by the microphone — a
step starts when its ear row's last sample has arrived, as the reference's
`eval/live.py` does — so the model never runs ahead of the talker, and a
step that takes longer than 80 ms pushes the next one back.

- `--devices` lists the input and output devices; `--mic NAME` /
  `--speaker NAME` pick one by a substring of its name. The default device
  is the host's.
- The host converts when it can: a mono 16 kHz capture mode and a 24 kHz
  playback mode are asked for directly, and the OS (PipeWire, PulseAudio,
  ALSA's plug layer, CoreAudio) does the conversion. A device that offers
  neither mode gets a linear resampler, named on stderr.
- `--replay FILE` makes the microphone a 16 kHz WAV played at real time:
  the same loop, rings and log, reproducible without a talker. `--silent`
  runs without a speaker (the WAV still records). `--seconds N` stops after
  N seconds; otherwise Enter does.
- `--buffer MS` is the speaker's jitter buffer (160 ms by default: that
  much is collected before the first sound, so a step boundary does not
  starve the device). `--max-late MS` bounds the microphone's backlog
  (30 s): while the model is behind, the oldest audio goes first and is
  counted, never dropped silently.
- The JSON has the offline log's `turns`, `backchannels`, `listening` and
  settings, plus `timing` and `steps` exactly as `eval/live.py` writes them
  (`frame`, `speaking`, `ms` — the engine's own time, microphone waits
  excluded — and `behind_ms`, how long ago the step's last input sample
  arrived), `late_steps` (over 80 ms), the speaker's `underruns` and
  `underrun_ms` (frames played as silence while a turn was open), its
  `high_water_ms`, its `dropped_ms` (an output stream that stalls must not
  grow memory), and the microphone's `dropped_ms`. `ended` is
  `AUDIO_ENDED`, `TURN_CLOSED`, `SECONDS`, `STOPPED` (Enter), `CONTEXT`
  (the context is full but its last 256 positions, `live.py`'s rule; a
  clean end), `MIC_ERROR` (the device was lost) or `ERROR` (the engine
  failed); the last two exit non-zero.
- The WAV is the offline two-sided mix: the microphone on the left (what
  was heard, including what a stopped run never stepped through) and each
  turn at its start frame on the right; `frames` in the JSON is the
  conversation's length (`the session's next frame`), and the WAV is that
  or the mic's length, whichever is longer. The step's log goes to
  `--json`, the audio to `-o`.

The caveat is the one the budget table has: the loop is exact and adds no
time of its own (on the PC a replay of a clip gives the offline run's turns,
readings and a byte-identical WAV, and the step's `ms` matches the
`--bench` parts within 4 ms either way), but
a machine that cannot run a step in 80 ms cannot talk in real time. This
PC's i7 takes 230–320 ms a step with the quantized files (the LM's two rows
are 207 ms), so its speech lags and its speaker starves; the phone (D6:
33–57 ms listening, 45–72 ms speaking) is where `--live`'s timing is meant
to close. Headphones only: there is no echo cancellation.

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
reading, then the audio, the text and the turn events of the step (a step's
audio is made before its turns are decided, so it comes first: an overlay's
last row plays while its murmur is still open). `finish` flushes the codec's
held-back tail and closes what is still open. `set_audio_end(last)` tells an
offline run where the audio ends, so its last listening row is heard but not
read, as the reference's offline loop does; a live stream leaves it unset.
`settings()` reports the values the session runs with; `detokenize` turns a
turn's tokens into text, dropping the speech markers (the reference's
`skip_special_tokens`). The session runs on the CPU, or with its LM steps on
the GPU (`Backend::Gpu`, LFM3's per-layer path) or the DSP (`Backend::Dsp`);
the ear and the speech run on the CPU's cores either way. The CLI's `-dev gpu`
/ `-dev dsp` choose them.

## The AAR and the C ABI

The C ABI (`crates/aether-capi/include/aether.h`) mirrors the Rust API:

- `aether_duplex_open(model, mmproj, sidecar, opts, &d)`, with an
  `AetherDuplexOptions` filled by `aether_duplex_options_default`: the
  context, the KV cache's format, the cores, the seed, the two bars, a
  murmur's gain, the text penalty, the speech top-k, murmurs, and the
  `device`: `AETHER_DUPLEX_AUTO` (the default: the GPU where the build and
  the phone open it, else the CPU), `_CPU`, `_GPU` or `_DSP` (with
  `dsp_dir`); `aether_duplex_device(d)` says which one it got. (A
  size-prefixed struct, as `AetherOptions`, rather than the plan's
  `opts_json`: the C ABI has no JSON parser, and C callers get the schema
  in the header.)
- `aether_duplex_push(d, samples, n, cb, user)` feeds 16 kHz mono and hands
  every event of the completed 80 ms steps to `cb` as one JSON object, with
  `pcm` (24 kHz, `n_pcm`) when it is audio: `listening` (the readings),
  `audio`, `text` (a token id), `turn_start` and `turn_end`. The callback
  returns 0 to stop the conversation. `aether_duplex_finish` flushes the
  codec's tail and the open turns; `aether_duplex_frame` is the
  conversation's length in frames (the reference's `seq.k`);
  `aether_duplex_done` says whether the conversation is over (the model
  closed the turn, the context is full but its last 256 positions, or the
  callback stopped it) and `aether_duplex_ended` which of the three
  (`AETHER_DUPLEX_CLOSED`, `_FULL`, `_STOPPED`; `_RUNNING` while it runs);
  `aether_duplex_positions` and `aether_duplex_context` give the positions
  used (about 25 a second) and allowed, so the time left;
  `aether_duplex_detokenize` turns a turn's tokens into text;
  `aether_duplex_close` frees the handle.
- `crates/aether-capi/examples/c/duplex.c` is the smoke test:
  `cc -O2 -Iinclude examples/c/duplex.c -Ltarget/release -laether`; on
  `q1.wav` it prints the CLI's turn (4.64-9.68 s, 63 frames, the same text)
  and `frames 131, positions 294 of 8192, audio ended`.

Kotlin `dev.aether.Duplex` in the AAR wraps it: `Duplex.open(model, mmproj,
sidecar, cores, context, kvCache, ..., device)` (`Duplex.Device.AUTO` by
default; `duplex.device` is the one it got) and a `Listener` with the same
events (`onListening`, `onText`, `onTurnStart`, `onTurnEnd`, `onAudio`).
`push`/`finish` drive it from a file; `start(input, output, usage)`/`stop()`
run the microphone (`AudioRecord`, `VOICE_COMMUNICATION`, 16 kHz mono
float) and the speaker (`AudioTrack`, 24 kHz mono float, `USAGE_MEDIA`
unless told otherwise; `input`/`output` pin the route with
`setPreferredDevice`) on their own threads with the engine on a third, a
bounded ring between each. Under `start` the listener also gets
`onInput` (each 80 ms microphone block, as the engine takes it) and, once,
`onEnded(reason, error)`: `CLOSED`, `CONTEXT`, `STOPPED`, `MIC_LOST` or
`FAILED`. `positions` and `contextLength` give the room left (cached after
each push, safe from any thread), and `liveStats` the loop's steps, the
late ones (engine time over 80 ms), the longest, the drops and the
speaker's underruns. `RECORD_AUDIO` is in the
library's manifest but must be granted by the app at run time; headphones
only, as there is no echo cancellation.

The AAR bundles nothing of the model: 1.7 MB, the classes, the manifest and
the two `.so` files (`libaether.so`, the C ABI, and `libaether_jni.so`).
The weights, the clips and the ear head are the user's own files, and the
release's license is non-commercial. `docs/duplex-app.md` is the handover
to the Aether Chat app (the Talk screen: the API, the files, the states).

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
- **The CLI** (D5): on the four clips with the champion's own sampling, the
  engine's RNG is not torch's, so the sampled speech differs. The turn
  starts agree in 5 of the reference's 8 turns, and q1's and monologue's
  text is identical; the whole table is in `plans/lfm3-duplex.md`.

## Limits

- **Headphones only.** There is no echo cancellation: with a speaker, the
  model hears itself. Android's `AcousticEchoCanceler` on the
  `VOICE_COMMUNICATION` source may be enough; it is not measured yet.
- **English, research use.** The reference's prompt and clips are English;
  the license is non-commercial.
- **The devices.** On the iQOO 13 the GPU is the default and the best
  route: a listening step 30 / 41 / 50 ms at 2000 / 6000 / 12000 positions,
  119-143 mJ a frame on battery, no late ticks; the DSP (nominal clock vote)
  48-58 ms and 144-207 mJ; the CPU is the slowest and the hottest
  (`plans/lfm3-duplex.md`, L8). The GPU's reply on `q1` is the CPU's (start
  and text); its length is the sampler's, as across seeds on the CPU. On
  the CPU (8 threads) the quantized
  configuration (Q4_0 LM, Q8_0 mmproj, f16 KV) runs a listening step in
  33-57 ms and a speaking frame in 45-72 ms at 0-6000 positions: 1.2-1.8x
  real time end to end, depending on the phone's temperature. **Q4_K_M**
  misses the budget (0.5x; its k-quant blocks cost 3.6x a step on this CPU),
  and the f32 model is 0.3x on a PC. The quantized mmproj changes the
  audio: on the phone `q1` gave 60 frames against the f32 mmproj's 63 (the
  same turn start and text; the PC's Q8_0 runs give 63, so it is drift, not
  a fixed count). The f32 mmproj and KV are the reference-faithful
  configuration. The numbers are in `plans/lfm3-duplex.md`, D6.
- **One conversation per session.** The KV cache only grows: `-c` 4096 is
  about 2.7 minutes of conversation (about 25 rows a second). The session
  ends cleanly when all but the last 256 positions are used (`eval/live.py`'s
  `CONTEXT_ROOM`): `DuplexSession::is_full` (`aether_duplex_done` in C,
  `done()` in Kotlin) turns true, later pushes do nothing, and `finish`
  delivers the tail and closes the open turns.
