# LFM3-Audio full duplex (plan, 2026-11-30)

Run **MAdel121/LFM3-Audio-2B-Full-Duplex** on the engine: the model listens
and speaks at the same time in 80 ms steps. It decides on its own when to
start a reply, when to stop, and when to murmur a backchannel ("mm-hmm"), and
it yields when the user talks over it.

This file is the source of truth for the work. Phases D0–D9 run in order.
Each phase ends with a check against the reference. **REVIEW** gates (A–D) are
points where the agent stops and hands back to seshu for review before going on.

## 0. What the model is

- **Base:** `LiquidAI/LFM3-Audio-2B`, the model the engine already runs
  (`docs/speech.md`, `docs/text-to-speech.md`). The adapter pins base revision
  `9d49701c372d6011d900f6abb40c6b296fb706dd`. Our `hostdata/lfm3-audio/hf` is
  at `2d6c1f99…`, a later commit that changed no weights (the head commit only
  touched a nav icon). D0 confirms this by sha256 of `model.safetensors`.
- **Duplex repo** (about 70 MB, no base weights):
  - `adapter/adapter_model.safetensors` (68 MB): a PEFT LoRA, r 16, alpha 32
    (scale 2.0), no DoRA or rsLoRA. Target regex:
    `model\.(language_model|depth_decoder)\..*\.(q_proj|k_proj|v_proj|o_proj|in_proj|out_proj|w1|w2|w3)`.
    It touches the **LM** and the **depth decoder**, so both the LM GGUF and
    the mmproj change.
  - `earhead/head-isolated-v4.pt` (1.4 MB): the backchannel head, a
    91K-parameter causal Conv1D over the projected ear rows.
  - `clips/silence-pool.json`: `{"frames": [[12 codes] × ~203]}`, the codec
    frames written while listening.
  - `clips/pool-tight.json` plus `clips/codes/*.npy`: the backchannel clips.
    The champion set is `voice_chat_mmhmm_22`, `voice_chat_mmhmm_07` and
    `voice_chat_yeah_00`.
  - `duplex/*.py` (the runtime: `sequence.py`, `timeline.py`, `runtime.py`,
    `decide.py`, `conversation.py`, `bc_head.py`, `loader.py`) and
    `eval/demo.py`, `eval/live.py`. This code is **the reference**.
- **License:** the base is under the LFM Open License v1.0. The duplex release
  is a *non-commercial research prototype*, and its training data (oto turn-104h,
  Open Yap) is non-commercial. Fine for us to run and study. **Do not** put its
  weights, clips or converted GGUFs in a release, the AAR, `fetch_models.sh`
  defaults, or anything public. Converted files live in `hostdata/` only. Say
  this in the docs page.

## 1. How duplex works (what we must reproduce)

Clock: one **step = 80 ms**, 1280 samples at 16 kHz in and 1920 samples at
24 kHz out. Frame index k starts at 1. Offset **o = 1** (the default
everywhere, `--champion` included).

**Prompt prefix.** The chat template is rendered for
`[system: "Respond with interleaved text and audio.", assistant: ""]` with
`continue_final_message=True` and tokenized with `add_special_tokens=False`.
Expected:
`<|startoftext|><|im_start|>system\nRespond with interleaved text and audio.<|im_end|>\n<|im_start|>assistant\n`.
This is inferred, so D0 dumps the real ids. The prefix has no `<|audio|>`
rows. It is prefilled at the first read.

**Rows** (each takes one KV position, and RoPE counts every row):

- `u(j)`: ear token j, the encoder and projector output (2048-wide) put in
  place of a `<|audio|>` embedding. Ear token j reads samples up to
  `1280·j + 1519` (a 15 ms look-ahead).
- `a(k)`: own frame k, `get_audio_out_embeds(codes)` (we have this as
  `DepthDecoder::frame_embedding`; D0 confirms it is the same function).
- text token rows: `embed_tokens`.

**Listening step** (TEXT mode, nothing open):

1. Append `u(k−o)`, then `a(k)` = `silence[quiet % len]`. `quiet` counts
   listening steps from 0 per conversation. The choice is deterministic and
   cyclic.
2. Run the LM over the pending rows in **one call** (the chunking is part of
   the reference). The rows are `[a(k−1) if it was speaking, u(k−o), a(k)]`.
3. Start reading: take `lm_head` of the hidden at the **last** row (the
   silence `a(k)`). Set every placeholder token id to −∞ and take the softmax
   over the text vocab, on raw logits (no temperature, no penalty).
   `p_start = P(<|mixed_start|>)`, `p_audio_start = P(<|audio_start|>)`.
4. `started = p_start > 0.40` (**strict**; the card's `>=` is wrong).
   - With the ear head (champion): `bc = !started && !resting && p_bc > head.line`
     (strict). An answer always wins.
   - Without a head: `bc = p_audio_start > 0.5`, and if both fire the larger
     wins.
   - `resting` = a backchannel overlay is playing, or `(k + 1) − last_own ≤ 31`
     (2.48 s), where `k` is the listening row's step: the reference reads
     `s.seq.k`, and its `put_silence` has already stepped past `k`.
     `last_own` is updated on every own frame.
5. If `started`: write `<|mixed_start|>` and enter interleaved mode. Nothing
   goes to the speaker on a listening step (the codec does not run).

**Speaking step** (interleaved mode: 6 text slots, then 12 frames, repeated.
Text slots take no time. `<|text_end|>` closes the text and the rest is
speech):

- Text slot: `lm_head(hidden at the last row)`. Greedy, with a text
  repetition penalty of **1.12** over a window of 32 (the champion and live
  default; offline without `--champion` it is 1.0). Write the token row.
- Frame slot k:
  1. Append `u(k−o)` and run the LM over the pending `[a(k−1), u(k−o)]` in
     one call. The hidden at the `u(k−o)` row drives the frame.
  2. Stop score: run the depth decoder's first MaskGIT pass with all 12
     codebooks masked and no codes known, giving raw logits `[12, 2017]`.
     `r = mean over codebooks of softmax(logits)[2016]`, in f32.
  3. If `r >= 0.5` (**non-strict**): the frame is all 2016 (the stop frame).
     It is written to the KV, **not** decoded. Flush the codec (the 480-sample
     hold-back), go back to TEXT mode (listening), and draw no random numbers.
  4. Otherwise: run MaskGIT as we already do (a random order of 12, a
     4/4/4 split, 3 passes) with **2016 suppressed in every pass**. Audio
     sampling uses temperature 1.0, top-k 128, and a repetition penalty of
     1.1 over 4096 frames per codebook. The history holds only drawn frames
     and is never reset in a conversation. Append `a(k)`, and stream-decode
     the frame through the codec (1920 samples out, 480 of overlap held back).
- KV only grows. There is no rollback and no crop, and nothing is removed on
  barge-in. Barge-in is just the `r` rule firing while the user's audio keeps
  flowing in.
- Context: stop cleanly at `positions > 32000 − 256`. Two rows per step is
  about 21 minutes. The card's "~3 minutes" is a Mac MPS speed limit, not
  ours.

**Backchannel head** (`bc_head.py`, champion `head-isolated-v4.pt`):

- Input: the last 61 projected ear rows (a deque of 96). Each row: `z = (x − mean)/std`,
  then `z @ componentsᵀ` (128 PCA components), plus a 129th channel
  `(‖x‖ − norm_mean)/norm_std`. That is 129 channels per row.
- Net: `Conv1d(129→64, k1)`, then 4 residual blocks with dilations 1, 2, 4, 8.
  Each block left-pads `4·d` and computes `h + gelu_erf(Conv1d(64→64, k5, dil d))`.
  Then `Conv1d(64→1, k1)`. `p_bc = sigmoid(last logit)`.
- Checkpoint keys: `state` (`projection.{mean,std,components,norm_mean,norm_std}`,
  `inp.*`, `blocks.{0..3}.conv.*`, `out.*`), `line` (the threshold), `meta`,
  and optional gates (`recent_rms_min`, `isolate_kv`, `min_voiced_frames`,
  `voiced_over`, `voiced_window`, `rms_window`, `quiet_reset_tokens`,
  `pc0_speech_sign`). **D0 reads every value.** Their meaning has to be read in
  `bc_head.py` and `conversation.py` and written down here.
- Playback when `isolate_kv` is true: the LM keeps taking **silence listening
  steps**. The clip's frames are decoded on a **second codec stream** scaled
  by `bc_gain` 0.5, and never enter the KV. When it is false:
  `<|audio_start|>`, then the clip frames plus a stop frame, all forced into
  the KV. Clips are chosen cyclically (`played % 3`).

**Output** (offline `eval/demo.py`): a 24 kHz stereo WAV (left: the user
resampled 3/2 with `resample_poly`; right: the model) and a JSON with `turns`
(`start_s`, `end_s`, `speech_frames`, `ended_by_itself`, `r_end`, `text`),
`backchannels`, and per listening step `listening` (`t`, `p_start`, `p_bc`,
`started`, `backchannel`).

## 1a. D0 findings (2026-11-30)

Everything below is read from the reference, not inferred.

### Fetched and pinned

- Duplex repo `MAdel121/LFM3-Audio-2B-Full-Duplex` at
  `6e1cdbcc1bc68c8173c5d90be188c267320197b8` (the plan's `6e1cdbc`), in
  `hostdata/lfm3-duplex/` by `hostdata/lfm3-duplex/fetch.sh`: adapter, ear
  head, clips, `duplex/`, `eval/`. 70 MB.
- The base is pinned `9d49701c372d6011d900f6abb40c6b296fb706dd`; its
  `model.safetensors` LFS sha256 is
  `9abe5e402f163296e0988f94ad67f65dab61c723e260fea9374109b3775e28f7`
  at **both** revisions, and `hostdata/lfm3-audio/hf/model.safetensors` has
  exactly that sha256. `chat_template.jinja` is the template
  `sequence.py` pins (`sha256 8769fc2a…`).
- The `.pt` was loaded with `torch.load(..., weights_only=True)` in
  `tools/.venv` (torch 2.15.0+cpu).

### The prefix (dumped, not inferred)

16 ids, `<|startoftext|><|im_start|>system\nRespond with interleaved text and
audio.<|im_end|>\n<|im_start|>assistant\n`:

```
[124894, 124899, 23630, 207, 89056, 415, 117727, 2803, 309, 13551, 22,
 124900, 207, 124899, 63514, 207]
```

No `<|audio|>` rows. The last id is `\n`, so the sequence opens in TEXT mode
(`Sequence._open`). The prefix is **not** prefilled on its own: it is put in
the pending queue at session init and the first read feeds it together with
the first listening step's `u(0), a(1)` — one LM call over 18 rows.

Ids: `<|startoftext|>` 124894, `<|im_start|>` 124899, `<|im_end|>` 124900,
`<|endoftext|>` 124895, `<|audio|>` 125031, `<|audio_out|>` 125032,
`<|mixed_start|>` 125015, `<|audio_start|>` 125012, `<|text_end|>` 125014.
The end-of-turn ids are `[124900, 125014]` (generation config). The text
vocabulary is 128000 (`lm_head`), the audio vocabulary 2017.

### Placeholders, maskGIT, `_sample`

- `_placeholder_token_ids` = `[125031, 125032]` (`<|audio|>`,
  `<|audio_out|>`). The start reading is `softmax(logits.float())` over all
  128000 text ids with **both** at −∞; `p_start = P(125015)`,
  `p_audio_start = P(125012)`.
- `maskgit_schedule` = `[4, 4, 4]` (`maskgit_steps` 3, `codebooks` 12). One
  `torch.randperm(12)` per drawn frame; `order.split([4, 4, 4])`. Pass 0
  reuses the fully masked logits computed for `r`; passes 1 and 2 run the
  depth decoder again with the revealed codebooks unmasked. Within a pass the
  4 codes are drawn one at a time, in the randperm's order, from the *same*
  logits. A stop frame draws nothing and costs 1 depth pass; a drawn frame 3.
- `_sample`, in this order, on that codebook's raw logits: (1) `.float()`;
  (2) the repetition penalty, if `!= 1.0` and a history exists (`score<0 ?
  score·p : score/p`, applied once per id in the history); (3) the suppressed
  ids to −∞; (4) the warpers in the order they were built — temperature, then
  top-k (speech: 1.0, 128; text: greedy, none, because `do_sample` is false);
  (5) `argmax` if no warpers, else one `multinomial` on the softmax. So the
  penalty acts on raw logits and top-k cuts after it; `r` is read before all
  of it, from raw logits, in f32.

### The ear head (`head-isolated-v4.pt`, sha256 `7ebf01b3…`)

| Field | Value | Meaning |
| --- | --- | --- |
| `line` | 0.51 | backchannel fires at `p_bc > line`, strict |
| `isolate_kv` | True | clip on a second codec stream, out of the KV |
| `recent_rms_min` | 0.0025 | after `probability`: if the max of the last `rms_window` chunk RMS is below it, `p_bc = 0` |
| `rms_window` | 2 | chunks (80 ms each) |
| `min_voiced_frames` | 52 | inside `probability`: needs 52 voiced rows |
| `pc0_speech_sign` | −1.0 | a row is voiced when `−PC0 > voiced_over` |
| `voiced_over` | 12.5 | on the projection's first component |
| `voiced_window` | 96 | rows counted (the deque's length) |
| `quiet_reset_tokens` | 19 | 19 listening steps in a row with chunk RMS below `recent_rms_min` drop every ear row |

Architecture: standardise (2048 means/stds), 128 PCA components, plus the
standardised L2 norm as a 129th channel; `Conv1d(129→64, k1)`, four residual
blocks (`h + gelu_erf(Conv1d(64→64, k5, dil d))`, left pad `4d`, d = 1,2,4,8),
`Conv1d(64→1, k1)`, `sigmoid`. Receptive field 61 rows (4.88 s). The values
`meta` also give the calibration.

Order at a listening step (all in `conversation.py`): the quiet counter and
reset → `probability()` (net, then the voiced gate) → the RMS gate → `resting`
→ `bc = not started and not resting and p_bc > line`. An answer always wins.
`resting` is the overlay playing, or `(k + 1) − last_own ≤ 31` **inclusive**
(`k` is the listening row; the reference reads `s.seq.k` after `put_silence`
stepped it); `last_own` is set by every frame the model speaks or ends —
replies and backchannels both — and **not** by a listening silence row (the
plan's "every own frame" needs this correction).

### The clock and the rows

- One step 80 ms; ear token j reads samples through `1280·j + 1519` (15 ms
  look-ahead). `EarStream.upto(j)` asks the source for exactly the samples to
  that point: 1520 for token 0, 1280 for each later token.
- `chunk_rms` is the RMS of the samples that call read: `[0, 1520)` for token
  0, `[1280j + 240, 1280j + 1520)` for token j ≥ 1. The head's gates read
  this deque (maxlen 16).
- `first_frame = 1`, `offset = 1`: the first listening step is k = 1, hears
  `u(0)` and fills `a(1)`; there is no `a(0)`. With n input samples the last
  step is `(n − 1520) // 1280 + 1` and `while seq.k < last` runs.
- Rows `u(j)` and `a(k)` are the LM's input embeddings (`codebook_embedding`
  summed per frame = our `DepthDecoder::frame_embedding`; the codebook table
  is the GGUF's `a.gen.code.out_embd.weight`). Text rows are
  `embed_tokens`. Every row takes one position; positions are absolute from
  0; the mask is all ones; KV only grows.

### One LM call per pending-row group (the chunking)

- listen: `[a(k−1)]` only if the previous step ended a turn (the all-2016
  frame queued by `_feed_frame`) then `u(k−1)`, then `a(k)` = the silence
  frame. So 2 rows, or 3 at a turn's end.
- frame: `[a(k−1), u(k−1)]`, 2 rows. If text slots run first, each is its own
  1-row call and puts its token row; the first frame of a block follows the
  user row: `[text…, u, a]`.
- text slot: 1 row (the previous text token, or the `<|mixed_start|>` row for
  the first slot after a start).
- `Backbone.hidden()` concatenates every pending row and runs **one** LM call;
  the hidden read is at the last row. The reference refuses if the number of
  positions differs from the sequence's ids.

### Decisions, layout, bookkeeping

- `started = p_start > 0.4` (strict; the card's `≥` is wrong). Without a
  head: `bc = p_audio_start > 0.5` (strict), and if both fire the larger wins
  (`started, bc = p ≥ p_bc, p_bc > p`). With the head: the rule above.
- `r ≥ 0.5` non-strict (`decide.fires`, a plain Python float bar). The stop
  frame is all 2016, is fed to the KV through `get_audio_out_embeds`, sets
  TEXT mode, is **not** decoded, and draws nothing; the codec stream closes.
- Layout: 6 text slots, then 12 frames, repeated. `<|text_end|>` at a text
  slot ends the text and starts the speech (no more text, and the frame
  counters stop counting); `<|im_end|>` closes the turn. Inside a mixed text
  block `<|audio_start|>`/`<|mixed_start|>` are ordinary text tokens
  (`put_text`, the `elif mixed: pass` branch).
- `quiet` counts listening steps from 0; the silence frame is
  `silence[quiet % 203]` (203 frames in `clips/silence-pool.json`).
- Speech repetition history: the drawn frames only, last 4096, per codebook.
  Text history: the last 32 **sampled** text tokens (forced markers such as
  `<|mixed_start|>` are not in it). Neither is reset in one conversation
  (`next_turn` would reset both; the demo loop never calls it).
- `last` steps means `last − 1` listening/frame decisions; an open turn at
  the end of the audio is closed with `end_frame=None`.

### The codec stream's `finalize`

- `trim = (1280 − 320)/2 = 480`, `tail = 960`. A frame computes 1920 samples
  (6 ISTFT frames, hop 320, window 1280). The first chunk trims 480 from the
  front and holds back 960 → **1440 samples emitted**; every later chunk
  emits 1920; `finalize` (an empty chunk) prepends the held tail, drops the
  last 480 → **480 emitted**. A turn of N frames therefore emits
  1440 + 1920(N−1) at the frame calls and 480 at close = 1920N, the whole
  decode. A stop frame is never decoded (2016 is not a codec code): the
  stream is closed instead. Listening steps never run the codec.
- **The offline `eval/demo.py` passes no codec to the session**
  (`Session(..., codec=None)`); it decodes each turn whole at the end. So the
  per-frame streamed audio is not in demo's own run: D0 streams every turn
  through `Runtime.CodecStream` after the run (the same reference class) and
  checks that the concatenation equals `two_sided`'s whole decode.

### Backchannels

- `isolate_kv` true (champion): at a listening step the clip's next row is
  decoded on a second `CodecStream`, scaled by `bc_gain` 0.5 (the close flush
  too), while the LM keeps taking normal listening steps (u + silence). The
  end row (all 2016) closes the stream and becomes a Turn with no `r_end`.
  Those rows never enter the KV. `last_own` is set to each listening k that
  plays a row, so the refractory runs from the last played row.
- An answer that starts while an overlay plays keeps the played rows as the
  backchannel and abandons the stream (no close). Not hit by the test clips.
- Otherwise (`isolate_kv` false, or a head-less run with clips):
  `<|audio_start|>` and then the clip rows plus an end frame are forced into
  the KV through `Session.forced_frame` (no draw, no speech history).
- Clips cycle `bc_clips[played % 3]`: `voice_chat_mmhmm_22` (6 frames),
  `voice_chat_mmhmm_07` (8), `voice_chat_yeah_00` (6).

### What the test clips do (measured, champion, f32 CPU)

The four clips (`tools/gen_lfm3_duplex_clips.sh` → `testdata/lfm3-duplex/clips`)
and the three reference runs, all at seed 0, f32, `torch.set_num_threads(1)`:

| clip | audio | what it is |
| --- | --- | --- |
| `q1` | 10.48 s | "What's the capital of Australia?", 6 s of silence |
| `long-pauses` | 22.24 s | four sentences with 0.9–1.2 s pauses, 3 s at the end |
| `barge-in` | 17.92 s | a question, 4 s (the model answers), "Actually, wait", 1 s, a new question |
| `monologue` | 14.72 s | LibriSpeech 3 + a 0.5 s pause + LibriSpeech 4 (real speech; the only clip where the head fires) |

Champion (`--champion`), rows are the JSON's turns (`start_s`, `end_s`,
frames, `ended_by_itself`, `r_end`); `steps` = own frames + listening steps:

| clip | steps | listens read | text | frames (stops) | turns | backchannels |
| --- | --- | --- | --- | --- | --- | --- |
| `q1` | 130 | 66 | 17 | 63 (1) | 1: 4.96–9.92, 62 frames, ended at r 0.964 | 0 |
| `long-pauses` | 277 | 176 | 60 | 101 (3) | 4: 6.96–7.92 (12, r 0.888), 9.84–12.08 (28, r 0.810), 14.00–15.84 (23, r 0.691), 19.44–22.24 (35, open) | 0 |
| `barge-in` | 223 | 79 | 55 | 144 (1) | 2: 4.24–13.20 (112, r 0.980), 15.44–17.92 (31, open) | 0 |
| `monologue` | 183 | 181 | 6 | 2 (0) | 1: 14.56–14.72 (2, open) | 0 |

The ear head never crosses 0.51 on the TTS clips (max 0.40 during speech) and
crosses only at a speech/pause edge on real speech (0.574 at a 0.5 s pause),
where the conversation's RMS gate mutes it. So no backchannel opens on any
natural clip. `bc-lowline` (the same champion with the head's line set to
0.35 in memory, a test input only) fires once, on `monologue` at 5.52 s:
`p_bc` 0.385 > 0.35, not started, not resting, and plays the 6-frame
`voice_chat_mmhmm_22` clip from 5.60 to 6.08 s on the second codec stream at
gain 0.5. That is D4's overlay golden. `no-head` never sees
`p_audio_start > 0.5` (max 0.35) either; it differs from the champion only
through the text and the turns it opens.

`greedy` (audio top-k 1) diverges from the champion at the first frame but
keeps the same turn structure on `long-pauses`; `q1` becomes one open turn of
69 frames instead of 62 + a stop, `barge-in` stops at r 0.853 (champion
0.980). These are D3's end-to-end comparisons.

### The dump (D0)

```
tools/.venv/bin/python -I tools/hf_dump_lfm3_duplex.py \
    hostdata/lfm3-audio/hf hostdata/lfm3-duplex testdata/lfm3-duplex/clips testdata/lfm3-duplex \
    champion greedy no-head bc-lowline
```

writes `testdata/lfm3-duplex/{champion,greedy,no-head,bc-lowline}/{clip}.safetensors`
(7–13 MB each; the layout is the tool's docstring), each with demo.py's own
`<clip>.wav` and `<clip>.json`, plus `meta.json` and `merged.safetensors`.
The `no-adapter` variant (the same champion settings on the untouched base) is
recorded for q1 only; D1 uses it to show the loader's numbers are unchanged.
(rows of three `peft`-merged tensors: `q_proj` rows, `conv.in_proj` rows, the
depth decoder's layer-0 `k_proj` whole — they match `base + 2·B·A` to
3.7e-9). Checks passed on every run (16 of 16):

- the per-frame codec audio, streamed through the reference's own
  `CodecStream` per turn and placed at the turn's start frame (gain 0.5 for a
  backchannel), rebuilds demo.py's stereo mix to ≤ 8.9e-6 (f32 streaming vs
  the whole decode);
- the written WAV is that mix rounded to int16 (≤ 1/32767);
- the JSON's turn, backchannel and listening rows are the recorded ones, and
  every `p_start` / `p_audio_start` matches to 1e-6.

Other checks on the goldens: `r` recomputed from the stored first-pass logits
matches `frame.r` to 3e-12; the stored streamed mel equals the whole-clip mel
on its overlap to 2.4e-7; the row counts per LM call are exactly the plan's
chunking (1 call of 18 rows = prefix + first step, 2 rows per frame, 2 per
listening step and 3 after a stop, 1 per text slot).

### D1 seeds (from D0)

- The adapter is r 16, alpha 32 (scale 2.0), no DoRA/rsLoRA, weights f32, 163
  modules: 13 convolution LM layers × 5 targets (`in_proj`, `out_proj`,
  `w1`, `w2`, `w3`), 11 attention LM layers × 7 (`q`, `k`, `v`, `o`, `w1`,
  `w2`, `w3`), and all 3 depth-decoder layers × 7.
- Names differ across the three files. The HF checkpoint uses the legacy
  flattened names (`lfm.model.layers.N.self_attn.q_proj.weight`,
  `depthformer.model.layers.N…`, `codebook_embedding.weight`,
  `depth_embeddings.N…`); the adapter (PEFT) targets
  `model.language_model.layers.N…` and `model.depth_decoder.model.layers.N…`;
  the GGUF has `blk.N.{attn_q,attn_k,attn_v,attn_output,shortconv.in_proj,shortconv.out_proj,ffn_gate,ffn_down,ffn_up}`
  for the LM and `a.gen.code.blk.N.*` for the depth decoder. The LM's frame
  table `codebook_embedding.weight` is the mmproj's
  `a.gen.code.out_embd.weight`; the depth decoder's own tables are
  `a.gen.code.embd.weight`.
- `conv.in_proj` is `[3·2048, 2048]` (B, C, x); the GGUF row order is to be
  confirmed in D1 against the base weights.

### Deviations from the plan (the reference wins)

1. `last_own` is not updated by listening silence rows (§1 step 4).
2. `eval/demo.py` gives the session no codec, so streamed codec goldens come
   from `Runtime.CodecStream` run per turn, not from demo's run.
3. `<|audio_start|>` sampled inside a mixed text block is ordinary text; the
   "backchannel from a text slot" does not exist in this loop.
4. The text penalty is 1.12 only because `--champion` sets it; the shipped
   generation config has 1.0.
5. `positions > 32000 − 256` is `live.py`'s stop rule; the offline demo has
   no context check, and the runtime raises above 32000.
6. The overlay's `bc_gain` 0.5 also scales the close flush.
7. A backchannel the model samples itself (no head, no clips) reaches
   `on_step` at gain 1 in `converse`, but `eval/demo.py`'s `two_sided` mix
   scales every backchannel by `bc_gain`. The engine streams, so it follows
   `on_step`: only clip audio (forced or overlay) is at `bc_gain`
   (2026-12-03).

## 2. What the engine has and what is new

| Piece | Where | Status |
| --- | --- | --- |
| log-mel 128 bins, 16 kHz | `audio.rs` `LogMel::lfm3_audio`, `LogMelStream` | have (whole clip and streaming, D2) |
| Ear encoder (downsampler, 17 LFM2 blocks, window 32, projector) | `model/lfm3_audio.rs` `AudioEncoder`, `EarStream` | have (whole clip and streaming, D2); `StackState` carries the scratch |
| LM, LFM3 2B (conv / full / sliding) | `model/transformer.rs` | have; `forward_batch_embeds` and `forward_batch_with` take multi-row embeds |
| Depth decoder, MaskGIT, frame embedding | `lfm3_audio.rs` `DepthDecoder` | have; first-pass `r` read and 2016 suppression (D3) |
| Codec decoder, streaming | `lfm3_audio.rs` `CodecDecoder::stream/decode_next/finish` | have; **new: two streams at once (overlay)** |
| Speech ids (`<|audio_out|>`, `<|mixed_start|>`, …) | `lfm3_audio.rs` `SpeechIds` | have |
| Interleaved generate loop | `lfm3_audio.rs` `generate` | have (turn-based); duplex has its own `model/lfm3_duplex.rs` step loop (D3) |
| LoRA | `tools/merge_lfm3_duplex.py` | have: offline F32 merge into the GGUFs (D1); runtime LoRA later |
| Ear head | `model/lfm3_duplex.rs` `Head` | have (D4) |
| Duplex session, API, CLI, C ABI, AAR | none | **new** |

The local llama.cpp (`~/llama.cpp` at d02b4c0d6) has **no LFM3 or LFM3-Audio
support** in `convert_hf_to_gguf.py`. LiquidAI's GGUFs come from their own
build, so we cannot reconvert a merged HF checkpoint with it. That is why we
merge into the GGUFs directly (D1).

## 3. Correctness strategy

The external reference is the duplex repo's own Python (transformers ≥ 5.20.2,
peft ≥ 0.21.2, torch ≥ 2.8). It runs on the PC in **f32 on the CPU**
(`--device cpu`; the default is `mps`). Use `torch.set_num_threads(1)` as
demo.py does, or more threads if the dump script records it. The dump tool is
`tools/hf_dump_lfm3_duplex.py`, in the style of `tools/hf_dump_lfm3_audio.py`.
Its venv and `-I` run are described in its docstring.

Bit-exact end to end is impossible: the engine has its own RNG, kernels and
quantization. So every check is one of the following:

1. **Teacher-forced per step**: feed the reference's own decisions and codes
   into our loop and compare the numbers at every step: ear rows, LM hidden,
   `p_start`, `p_bc`, `r`, MaskGIT logits, codec samples. Report relative error.
2. **Decision agreement**: compare our decisions with the reference's,
   excluding steps where the reference value is within a margin (say 0.02) of
   its threshold, and report the margin cases separately.
3. **Greedy end to end**: a dump variant with audio top-k 1 (greedy). Codes
   and turn timing should then match the f32 engine exactly, or the first
   divergence should be explained.
4. **Quantized** (Q8_0 and Q4_K_M): decision agreement and turn-timing
   deltas on the eval clips. Expect drift, measure it, and do not gate on it.

No second implementation of our own serves as an oracle (repo rule). The LoRA
merge is checked against `peft`'s `merge_and_unload` (D1).

## 4. Phases

### D0. Fetch, read, dump goldens (no engine code)

- `hostdata/lfm3-duplex/fetch.sh`, pinned to the duplex repo's commit
  (`6e1cdbc` or whatever `main` is on the day; record the full sha). Fetch the
  adapter, earhead, clips, `duplex/` and `eval/`. Verify that the base
  `model.safetensors` sha256 matches the pinned revision's.
- Read every file in `duplex/`, plus `modeling_lfm3_audio.py`'s
  `get_audio_out_embeds`, `depth_decoder`, `_sample`, `maskgit_schedule` and
  `_placeholder_token_ids`, and the streaming mel in
  `feature_extraction_lfm3_audio.py`. Fill in every "D0 confirms" in §1 and
  write the answers into this file (a "D0 findings" section):
  - the exact prefix ids
  - the placeholder id list
  - the maskgit schedule
  - all the ear head's checkpoint values (`line`, `isolate_kv`, the gates).
    Load the `.pt` with `torch.load(..., weights_only=True)` in an isolated
    venv; it is a downloaded pickle.
  - how `_sample` applies top-k, temperature and the penalty, in which order
    and on what
  - the codec stream's `finalize` semantics
- Test inputs: 3 to 5 16 kHz clips of **two-sided conversation-like audio**
  (a question, then silence; a long user turn with pauses; an interruption
  while the model talks, so the user's audio must continue after a pause).
  Make them with `aether speak` (Qwen3-TTS) plus silence/ffmpeg concatenation,
  and check them into `testdata/lfm3-duplex/clips` if small, `hostdata/`
  otherwise.
- `tools/hf_dump_lfm3_duplex.py` writes `testdata/lfm3-duplex/*.safetensors`
  plus `meta.json`, with per clip:
  - the prefix ids; mel features (whole, and the streaming chunks); ear rows
    per token
  - per step: rows fed (kind and value), hidden at the read row, `p_start`,
    `p_audio_start`, `p_bc`, decision; per frame: `r`, MaskGIT order, codes,
    pass logits for the first N frames; text ids
  - the codec output per frame (streamed), plus demo.py's WAV and JSON
  - the merged weights of 2 or 3 sample tensors (for D1)
  - Variants: `champion` (sampled, seed 0), `greedy` (audio top-k 1), and
    `no-head` (the `audio_start` rule)
- **Check:** the dump script asserts that its own taps reproduce
  demo.py's WAV and JSON on the same run.
- **→ REVIEW A** (the D0 findings, the goldens, the clip set).

### D1. LoRA merge into GGUFs

- `tools/merge_lfm3_duplex.py` (Python, the `gguf` package from llama.cpp's
  `gguf-py`):
  - Read `LFM3-Audio-2B-BF16.gguf` and `mmproj-LFM3-Audio-2B-F16.gguf`.
  - Map each LoRA target (HF name) to its GGUF tensor. Write the map as a
    table in this file; `in_proj` is the conv layers' fused projection, so
    check its row order.
  - Merge in f32: `W' = W + (alpha/r) · B·A`.
  - Write `LFM3-Duplex-2B-F32.gguf` (or BF16) and `mmproj-LFM3-Duplex-F16.gguf`
    (or F32), keeping every other tensor and all metadata byte for byte.
    Write to `hostdata/lfm3-duplex/gguf/`.
- Quantize the LM with `aether quantize` to Q8_0 and Q4_K_M (an imatrix from
  duplex-style prompts is optional, for later). The mmproj: F16 first; Q8_0
  only if the engine's mmproj path already reads Q8_0 depth-decoder matrices
  (it does for LiquidAI's file).
- **Check:** every merged tensor against `peft` `merge_and_unload()` in f32
  (max abs error ≲ bf16 rounding of the base); and `transformers` logits on a
  fixed prompt vs our f32 engine on the merged GGUF. Also test the unmerged
  path: the same code with the adapter absent equals the base.
- Not now: runtime LoRA (`--lora` à la llama.cpp). Note it in "Later".

### D2. Streaming front end: mel + ear

- `LogMel` streaming: push samples, get the complete frames (`center=false`,
  so streaming equals whole-clip; the padding rule is right side, min 400,
  aligned to 160).
- `AudioEncoder` streaming (`EarStream`): push mel frames, get each ear row
  as soon as its 8 frames plus the downsampler's look-ahead have arrived.
  Carry the downsampler's left context and the `LfmStack` `StackState`
  (window 32). Derive the receptive field and write it down: it should
  explain the `1280·j + 1519` rule.
- **Check:** streamed rows == whole-clip rows (≤ 1e-6 relative) for chunk
  sizes 1, 160, 1280 and random; and == the reference's EarStream rows
  (≤ 1e-4, the same bound as the existing H2/H3 tests).

### D3. The step loop (f32, CPU, offline)

- New module `model/lfm3_duplex.rs` (the CPU parts generic over `SpeechLm`,
  as `generate` is). Contents:
  - `DuplexState`: mode (Listen / Interleaved{slots_left, speaking, text_done}
    / Overlay{clip, row}), k, positions, the `quiet` counter, `last_own`,
    pending rows, ear deque, samplers, codec stream(s), RNG.
  - `step(ear_row) -> StepOut { audio: Vec<f32>, text: Vec<u32>, event: Option<Event> }`
    implementing §1 exactly. Implement the comparisons exactly (`>` vs `>=`)
    and write the reason next to each.
  - Multi-row LM calls via `forward_batch_embeds`/`forward_batch_with` with
    the reference's chunking. Extend `SpeechLm` with a multi-row method and
    give the device backends a fallback that runs single steps.
  - `DepthDecoder::stop_score(hidden) -> f32` (the first pass, fully masked),
    and a `suppress` argument for MaskGIT. Reuse the first-pass logits for
    pass 1 if the reference's draw order allows it (check `_draw`; if pass 1
    of the draw is the same computation, run it only once, which saves 1 of 3
    depth passes per frame).
  - The silence pool and clips as small tables, loaded from a sidecar file
    (`duplex.json`: silence frames, clip codes, gains, thresholds, offset)
    next to the GGUF. Do not compile them in.
- **Check:** teacher-forced per step on every clip (hidden, `p_start`, `r`,
  logits, codes, samples); greedy end to end (identical codes and turn
  boundaries in f32, or a written explanation of the first divergence).
  Report a table: clip, steps, max relative error per quantity, decisions
  agreeing / margin cases.

### D4. The ear head

- Convert the `.pt` to safetensors in D0's tool (`earhead.safetensors`
  plus the `line` and gates in `duplex.json`; D4 took the weights over to
  `tools/make_lfm3_duplex_sidecar.py`, which already reads the `.pt` for the
  line). Rust: the PCA projection, 6
  small conv layers, and a running input of the last 61 rows. Its cost is
  tiny (about 61 × 90K MACs per step at most, less if made incremental).
- The overlay: a second `CodecStream`, gain 0.5, mixed into the output; the
  LM keeps listening; refractory 31 frames.
- **Check:** `p_bc` per listening step against the reference (≤ 1e-4),
  backchannel events identical in the teacher-forced run, and the overlay
  audio against the reference's.
- Add a test input where **an answer starts while an overlay plays** (the
  `bc-lowline` head plus a clip with a question right after the murmur): no
  current clip reaches that branch (the reference keeps the played rows as a
  backchannel and abandons the stream without a close).
- **→ REVIEW B** (D1–D4: the offline duplex engine on the PC, f32 and Q4_K_M
  numbers).

### D5. API, CLI, offline demo

- Rust: `DuplexSession::open(&Model, sidecar, &DuplexOptions)` (an
  LFM3-Audio model with its audio mmproj, plus the sidecar). The session is
  `push(&[f32] 16 kHz) -> Vec<DuplexEvent>` (`Audio(Vec<f32>)` at 24 kHz,
  `Text(u32)` — a token, since byte-level BPE has no per-token string —,
  `TurnStart { frame, backchannel }`, `TurnEnd { start, end, backchannel,
  by_itself, r }`, and `Listening` for the reference's per-step log), and
  `finish()`. `DuplexOptions` holds seed, start/stop bars, bc on/off/gain,
  text penalty, the speech samplers' top-k and offset (the reference's 1),
  each defaulting to the sidecar's (the champion's) except the two that are
  not a model default: `backchannels` (on) and `offset` (1). `settings()`
  reports the values used. Errors: `Unsupported` when the model lacks the
  parts, `InvalidInput` for a value the samplers cannot take (a penalty of
  0, a NaN bar) and for a conversation past its context.
- CLI: `aether duplex -m LM.gguf --mmproj MM.gguf --duplex duplex.json -f in.wav -o out.wav [--json out.json]`
  writes the same stereo WAV and JSON shape as `eval/demo.py`. (The WAV and
  the rows match; a *sampled* run's speech cannot be sample-identical,
  because the MaskGIT order is the RNG's: the identical comparison is the
  API's, with the reference's orders fed in.)
- `docs/duplex.md`: what it is, the license warning, the commands, how it
  is checked (the tables from D3 and D4), the limits (headphones only, no echo
  cancellation, English, research use).
- **Check:** the CLI's JSON turn list vs demo.py's on the eval clips (f32
  greedy: identical; champion: decision agreement table).

### D6. The real-time budget on the PC, then the phone

Every step must finish in under 80 ms, sustained, including at depth (KV
grows about 25 rows a second). Per step:

| Part | Listening | Speaking frame |
| --- | --- | --- |
| mel + ear row (17 blocks, 768 wide) | yes | yes |
| LM over 2 rows (3 at a turn's end) | yes | yes |
| `r` (depth pass 1) + 2 more passes + sampling | no | yes |
| codec, 1 frame (2 with an overlay) | no | yes |
| ear head | yes | (only to keep its window) |

Today's turn-based speech reply runs at 1.1–1.5× real time on the phone CPU
(Q4_K_M, battery). That is the LM step plus depth plus codec per frame, about
53–73 ms. Duplex adds a second LM row and the ear on every step, so it is
**tight**.

- `aether duplex --bench`: a per-part timing breakdown per step, p50/p95/max,
  at depths 0, 2000 and 6000 rows.
- Phone runs through `scripts/adb-run.sh` with the screen held on (cpu7
  drops to 1.02 GHz with the screen off). Record the SoC temperature before
  and after, and the cores used. Results go in
  `../Aether/results/lfm3-duplex/` with the conditions.
- Options if it does not fit, in order of least work: the prime cores for the
  LM and the performance cores for the ear/codec in parallel (the ear for
  step k+1 overlaps the depth/codec of step k); reuse pass 1 for `r` (D3);
  Q4_0 instead of Q4_K_M; the ear encoder on the GPU (`encoders_on_gpu`
  exists); skip the ear head when it is resting. Measure each; do not guess.
- **→ REVIEW C** (the budget table, PC and phone).

### D7. Live loop on the PC

- A real-time driver: the microphone and speaker through the PC's audio
  (the CLI, `--live`, behind a cargo feature so the core crate gains no
  dependency). A ring buffer in, a jitter buffer out, a fixed 80 ms tick, and
  late steps counted and logged (never silently dropped). Headphones only.
- Log per step (as live.py's `steps`) to a JSON for later analysis.
- **Check:** a 3-minute talk with no step later than 80 ms at p99 on the PC,
  and a subjective note on turn-taking. Record the WAV and JSON in
  `hostdata/`. (§4g: this PC cannot meet 80 ms in any configuration — the
  engine alone is 208-400 ms a step — so the check is measured as "the loop
  adds no time and matches the offline run exactly", and the talk moves to
  the phone's D8 run.)

### D8. C ABI and AAR

- `aether_duplex_open(model, mmproj, sidecar, opts_json, &d)`,
  `aether_duplex_push(d, samples, n, cb)` (events through a callback as
  JSON plus PCM), `aether_duplex_close`. Kotlin: `dev.aether.Duplex` with
  `AudioRecord` (16 kHz, `VOICE_COMMUNICATION` source) and `AudioTrack`
  (24 kHz) on their own threads, and the engine on a third.
- The AAR must **not** bundle any duplex file. The app loads the user's own
  files.
- **Check:** an instrumented test on the phone pushing a WAV through
  `Duplex`, giving the same turn list as the CLI on the phone.
  (§4h: the options became a size-prefixed struct, not `opts_json`; the
  host's C check and the phone's instrumented test both passed.)

### D9. Aether Chat app (separate repo, optional)

- A "Talk" screen in `../aether-chat`, push to talk off and duplex on, with
  headphones required. This is the app's plan, not this one. Hand over the
  `Duplex` API and stop here. (§4i: the handover is
  `docs/duplex-app.md`; no app code, the app's repo has its own plan in
  flight.)
- **→ REVIEW D**.

## 4a. D1 results (2026-11-30)

`tools/merge_lfm3_duplex.py` merges the adapter into both files in f32 and
writes, to `hostdata/lfm3-duplex/gguf/` (license: hostdata only):

| file | size | what |
| --- | --- | --- |
| `LFM3-Duplex-2B-F32.gguf` | 6.40 GB | 142 of 287 tensors F32 (every LoRA target), 145 untouched byte for byte |
| `mmproj-LFM3-Duplex-F32.gguf` | 0.64 GB | 21 of 319 tensors F32 (the depth decoder's targets), 298 untouched |
| `LFM3-Duplex-2B-Q8_0.gguf` | 1.85 GB | the F32 LM through `aether quantize` (6.7 s) |
| `LFM3-Duplex-2B-Q4_K_M.gguf` | 1.10 GB | the same, Q4_K_M (109 s) |
| `merge-report.json` | 58 KB | the per-tensor map, base residual and BF16 loss |

The rewrite copies the header and the metadata block byte for byte and keeps
the tensor infos in their order; only the 163 targets' dtype (F32) and, after
the first of them, every tensor's data offset change. The script reads both
files back and checks the KV block, every untouched tensor's data bytes, and
every merged tensor's values.

### The map (T = identity, all 163)

The adapter's PEFT names are `model.language_model.layers.N.<mod>` and
`model.depth_decoder.model.layers.N.<mod>`; the HF checkpoint stores the same
weights under the legacy names `lfm.model.layers.N.<mod>` and
`depthformer.model.layers.N.<mod>`.

| adapter module (both towers) | GGUF, LM (`blk.N.`) | GGUF, depth decoder (`a.gen.code.blk.N.`) | T |
| --- | --- | --- | --- |
| `self_attn.q_proj` | `attn_q` | `attn_q` | identity |
| `self_attn.k_proj` | `attn_k` | `attn_k` | identity |
| `self_attn.v_proj` | `attn_v` | `attn_v` | identity |
| `self_attn.o_proj` | `attn_output` | `attn_out` | identity |
| `feed_forward.w1` | `ffn_gate` | `ffn_gate` | identity |
| `feed_forward.w2` | `ffn_down` | `ffn_down` | identity |
| `feed_forward.w3` | `ffn_up` | `ffn_up` | identity |
| `conv.in_proj` | `shortconv.in_proj` (`[3·2048, 2048]`) | — | identity |
| `conv.out_proj` | `shortconv.out_proj` | — | identity |

No transpose, no B/C/x order change in `in_proj` (its three 2048-row blocks
are B, C, x in both files), and **no q/k RoPE permutation**: the script
tries each candidate and identity is the one that matches. It matches bit for
bit at all 163 targets — the BF16 LM exactly, and the F16 mmproj exactly after
rounding the checkpoint's bf16 value to F16 (max residual 0.0; the F16 file's
subnormal values are the only place it differs from bf16, by ≤ 3e-8). So the
same T (identity) applies to B·A. 142 targets are in the LM, 21 in the depth
decoder.

### Precision: BF16 would lose 1.8–8.1% of the LoRA's change

Per tensor, `‖bf16(W') − W'‖ / ‖Δ‖` over the 163 merged tensors (the table
`merge-report.json` holds every one):

| group | n | min | median | max |
| --- | --- | --- | --- | --- |
| depth decoder | 21 | 1.80% | 3.49% | 8.12% |
| LM attention | 44 | 1.79% | 3.32% | 7.01% |
| LM conv in_proj | 13 | 2.15% | 2.64% | 3.44% |
| LM conv out_proj | 13 | 3.33% | 3.95% | 4.79% |
| LM ffn | 72 | 2.25% | 3.13% | 5.86% |
| **all** | **163** | **1.79%** | **3.24%** | **8.12%** |

19 of 163 lose more than 5%. That is why the merged tensors are F32, not
rounded back to BF16/F16 (a bulk rounding would erase up to a twelfth of the
adapter's effect on the attention value projections, where Δ is smallest
against W).

### Oracle

- **peft's `merge_and_unload()`** in f32, all 163 tensors against the merged
  GGUFs: max relative 7.0e-8 (`a.gen.code.blk.1.ffn_down.weight`), median
  1.6e-8, max absolute 1.5e-8 — f32 matmul-order noise, no tensor off.
- The D0 dump's sample rows: q_proj row 0/1/1024 **1.9e-9**, in_proj rows
  **3.7e-9**, depth k_proj whole **7.5e-9**.
- **First duplex step, engine vs reference** (tests
  `lfm3_duplex_merged_first_step_matches_reference` and
  `lfm3_duplex_base_first_step_matches_reference`): the golden's own rows are
  fed call by call through the existing batched embed forward, all 146 calls
  of q1's champion run, and the reference's numbers compared. Merged F32 GGUFs
  against the champion golden: every read's hidden **7.1e-6** relative,
  `p_start` 0.006293 vs 0.006293 (**4.1e-8**), the first speaking frame (call
  67) hidden 1.5e-6, **r 4.280e-6 vs 4.280e-6 (2.7e-12)**, first-pass logits
  **1.1e-6**. Untouched GGUFs (BF16 LM + F16 mmproj) against the no-adapter
  reference on the same clip: 129 listening reads, hidden **5.2e-6**,
  `p_start` **8.6e-12**, and no speaking frame (the base never starts on a
  continuous stream, as its card says). So the loader speaks the merged model
  and the base exactly as transformers does.

The mmproj stays F32 for the touched tensors; Q8_0 for it waits for D3's
teacher-forced numbers.

The quantized LMs load and answer (`aether run`: Q8_0 "The capital of France
is Paris", Q4_K_M "… is France"), and the quantizer's byte-for-byte tests
against llama-quantize still pass.

Two small engine changes were needed for `aether quantize` to take the merged
file at all: it refused `blk.0.shortconv.conv.weight` (7 columns) and a BF16
matrix. llama-quantize leaves LFM2's `shortconv.conv.weight` (and an audio
mmproj's `a.conv1d.*`, `conv_dw`, `a.gen.wav.quant.*`) in its stored type and
reads BF16 input; `is_matrix` and `floats` in `format/quantize.rs` now do the
same. Neither changes a published file: the SmolLM2 goldens are still byte for
byte llama-quantize's.

## 4b. D2 results (2026-11-30)

### The reference's ear stream is its whole-clip encode

`Runtime.EarStream` against the encoder's batch forward on the four clips
(same `load_ear_parts`; the whole clip through `fe(...)` then
`ear(features, lengths)`): the streamed rows equal the whole-clip rows on
every complete token to **≤ 1.6e-6 absolute** (≤ 1.4e-6 relative), and the
whole clip emits **one extra token**, its last partial window padded (q1 131
against the stream's 130; the same on all four). So the plan's "streamed ==
whole-clip" holds for the tokens a stream can have; the tail token is the
clip's padding and a stream must not make it. The golden is the stream, and
its token count.

### The look-ahead, exactly

Three stride-2 3×3 convolutions: level 1 column i reads mel 2i−1..2i+1,
level 2 i reads level-1 2i−1..2i+1, level 3 k reads level-2 2k−1..2k+1. So
ear token k reads mel frames **8k−7 .. 8k+7** (15; zeros before 0), and the
last of them, frame 8k+7, ends at sample 160(8k+7)+399 = **1280k + 1519**.
Token k exists once sample 1280k+1519 has arrived: **1520 samples for token
0** (0..1519) and 1280 more for each later token.

One boundary subtlety: the reference's streaming buffer starts at frame 0 for
token 0 (its 8-frame plane, so the convs' hard zero padding sits at the
clip's start) and at frame 8k−8 for token k ≥ 1 (16 frames, token k in
column 1). Ours does both: token 0 on 8 frames, later tokens on 16, always
the last column. (A 16-frame window for token 0 would compute the lower
levels' padded columns from SiLU(bias) instead of the conv's hard zeros and
be wrong — that was measured, 1.2e-2.)

### What was built

- `LogMelStream` (`audio.rs`): arbitrary chunks in, complete frames out,
  never padding (duplex never finalizes). `LogMel::frames_into` is now the
  one mel implementation for a clip and a stream, with the FFT's windows,
  spectra and mel powers on the stack (`[C; 400]`, `[f64; 201]`), so a frame
  allocates nothing.
- `AudioEncoder::ear_stream()` / `EarStream::push` (`lfm3_audio.rs`): the
  downsampler over the 16-frame window (`stage_into` into fixed buffers), the
  stack over one row, the projector, and the reference's per-token chunk RMS
  (`[0, 1520)`, then `[1280j + 240, 1280j + 1520)`).
- `LfmStack` **already trimmed** its attention to `window − 1` keys and
  values per layer and its conv tails to `width − 1` rows, so the state was
  bounded. D2 added what a per-row stream needs: the run's scratch (rot, h,
  o, wide, up, ks, vs, att, gates) now lives in `StackState`; the conv tail
  shifts in place instead of `take`/`to_vec`; the attention weights use a
  128-entry stack array (the windows are 32 and 30); `run_quiet` skips the
  per-block name formatting. No number changed — the encoder, depth decoder,
  codec and ASR tests are the same.

### Check

`lfm3_duplex_ear_stream_matches_reference`: all four clips, in **both** the
champion and the bc-lowline goldens (their ear rows and RMS are identical),
pushed in chunks of 1, 160 (10 ms), 320 (20 ms), 1280 (80 ms), {160, 320}
and a fixed random sequence of 1–4000 samples:

| clip | tokens | rows (max rel) | chunk RMS |
| --- | --- | --- | --- |
| q1 | 130 | 1.0e-6 | 1.2e-7 |
| long-pauses | 277 | 1.9e-6 | 1.2e-7 |
| barge-in | 223 | 2.0e-6 | 1.2e-7 |
| monologue | 183 | 7.7e-7 | 1.2e-7 |

Every token appears exactly in the push that first brings sample
1280·j + 1519 — checked against the cumulative push counts for every
chunking, so no row is early or late.

`lfm3_duplex_ear_stream_equals_whole_clip`: the streamed 130/277/223/183
tokens against our own whole-clip `encode` (the engine, not the reference):
**≤ 9.5e-7** relative. The whole clip's extra padded tail is not compared.

`lfm3_duplex_ear_stream_state_is_bounded`: a 10-minute loop of `monologue`
(7350 tokens). The stream's own bytes are **5,417,344 at 20 s and at 10 min**
— flat; the carried state keeps ≤ 31 keys and values per attention layer
and ≤ 6 conv rows. Every repetition after the first repeats its rows to
**3.2e-5** (the f32 RoPE at positions ~180 apart; the same evaluation the
reference does). A fresh stream fed the last 12 s reproduces the looped
stream's last 30 rows to **8.4e-4** — again the position, not the state: at
position ~7000 a f32 rotation differs from one at ~0 by that much, while two
repetitions' rows (positions 183 apart) agree to 3.2e-5.

`lfm3_duplex_ear_stream_does_not_allocate`: after two warm passes, one full
clip costs **0 allocations** (a test-only global allocator counts them; run
the model tests single-threaded).

### Time (PC, informative; the budget is D6)

One ear token over the `long-pauses` clip, 8 threads: **13.8 ms** with the
F16 mmproj widened to f32, **11.5 ms** with the Q8_0 mmproj's stored types.
At an 80 ms step that is 17% and 14% of the budget before the LM, depth
decoder, codec and head. The downsampler's pointwise convolutions over the
whole 16-frame window (it needs only the last two columns per level) are the
obvious D6 lever.

## 4c. D3 results (2026-11-30)

`model/lfm3_duplex.rs` is the step loop: `Duplex` takes the ear row `u(k−o)`
for one 80 ms step and gives back the step's text tokens, 24 kHz samples, the
frame it decided, and turn events. It ports `duplex/sequence.py`'s slot
machine (text / mixed / speech, 6 text slots and 12 frames, `<|text_end|>`,
`<|im_end|>`), the `Session` of `duplex/runtime.py` (one LM call per pending
group: `[u, silence]`, `[a(k−1), u]`, `[text]`), and `duplex/conversation.py`'s
`converse`. The thresholds are the reference's and each comparison says why:

- `p_start > start_over` **strict** (`conversation.py`'s `p > start_over`;
  the card's `>=` is wrong);
- `p_audio_start > bc_over` **strict**, and when both readings pass the
  larger wins (`started, bc = p >= p_bc, p_bc > p` — so exactly one fires);
- `r >= end_over` **non-strict** (`decide.fires`);
- the start reading is a softmax over raw f32 logits with the two
  placeholders at −∞; text is greedy through the 1.12/32 penalty with the
  placeholders suppressed; speech is 1.0 / top-k 128 / 1.1 over 4096 listed
  frames, 2016 suppressed in every MaskGIT pass.

Supporting pieces: `SpeechLm::step_inputs` (one batched embed pass on the
CPU; the trait's default steps rows one by one, for the device backends),
`DepthDecoder::stop_logits`/`stop_score` and `frame(..., first, ...)` (the
fully masked first pass is reused as MaskGIT's pass 0, saving a depth pass),
`Sampler::pick_suppressed` (penalty, then suppression, then temperature and
top-k, the reference's `_sample` order), and `Duplex::finish` (the codec
flush at the end of the audio). The sidecar is
`hostdata/lfm3-duplex/gguf/duplex.json`, made by
`tools/make_lfm3_duplex_sidecar.py` from the reference's own thresholds, the
203 quiet frames, the three approved clips and the checkpoint's ear-head
values; nothing is compiled in.

### Teacher-forced numbers

The champion golden's own rows (its `row.kind`/`value`/`codes`, ear rows and
frame embeddings) replayed through `SpeechLm::step_inputs`, one call per
recorded group, against the reference: every read's hidden, every listening
read's `p_start`, every frame's `r` and first-pass logits:

| clip | LM calls | hidden (rel) | p_start (abs) | r (abs) | pass-0 logits (rel) |
| --- | --- | --- | --- | --- | --- |
| q1 | 146 | 7.3e-6 | 6.2e-6 | 1.8e-7 | 3.1e-6 |
| long-pauses | 337 | 1.2e-5 | 2.3e-5 | 5.7e-6 | 2.7e-6 |
| barge-in | 278 | 9.0e-6 | 8.6e-6 | 1.0e-5 | 2.6e-6 |
| monologue | 189 | 6.7e-6 | 3.2e-5 | 2.4e-11 | 1.3e-6 |

The drift grows with the context (absolute-position RoPE in f32, as in the
reference); all are far from the 0.4 and 0.5 bars.

### Greedy end to end

The reference's `greedy` dump is audio top-k 1, so every code is an argmax of
the penalized logits — *except* that MaskGIT's random order decides which
codebooks are revealed in pass 0 and so which logits passes 1 and 2 use.
Greedy codes are therefore **not** order-independent: with our own RNG the
first frame whose pass partition matters parts (q1 frame 63, codebooks 3 and
9: 705/697 and 1435/1387), and the run ends after 41 frames instead of 69.
That is the RNG's only reach.

Fed the reference's own orders (`frame.order` in the golden; a test-only
hook), the whole loop agrees exactly:

| clip | frames | text tokens | audio | audio (rel) | decisions within 1e-3 of a line |
| --- | --- | --- | --- | --- | --- |
| q1 | 69 | 17 | 5.52 s | 2.0e-6 | 0 (nearest p_start 3.0e-3, r 0.50) |
| long-pauses | 101 | 60 | 7.84 s | 3.6e-6 | 0 (1.4e-3, 0.23) |
| barge-in | 143 | 44 | 11.36 s | 4.1e-6 | 0 (1.9e-2, 0.22) |
| monologue | 2 | 6 | 0.16 s | 7.6e-6 | 0 (0.17, 0.50) |

Every frame's `k`, codes (stop frames included), end flag and `r` is the
reference's, the text token sequence is the reference's, the turn events
count and close where the reference's turns do, and the streamed codec
samples are the golden's to 4e-6.

Two small deviations, both noted in the code: a turn the model closes at a
text slot hands its 480-sample codec flush to that step (the reference's live
loop drops it; its demo, which we compare with, decodes whole turns), and
`finish()` flushes the last open turn at the end of the audio (the golden
streams and closes every turn).

## 4d. D4 results (2026-11-30) — the ear head and the overlay

`Head` in `model/lfm3_duplex.rs`: the 129-feature projection (standardise, 128
PCA components, the L2 norm; cached once per ear row — the reference
re-projects the 96 rows of the gate's window and the 61 of the net's tail at
every step) and the causal Conv1D (1×1 129 → 64, four
residual kernel-5 blocks at dilations 1, 2, 4, 8, 64 → 1), read over the last
61 rows, with the checkpoint's voiced gate (52 of the last 96 rows with
−PC0 > 12.5). The weights are
`hostdata/lfm3-duplex/gguf/earhead.safetensors`, written by
`make_lfm3_duplex_sidecar.py` from the `.pt` (weights_only) next to the line
and gates in `duplex.json`; the plan said D0's tool, but the sidecar maker is
where the `.pt` is read now.

The conversation's gates are ported in order: the quiet-reset counter (19
consecutive listening steps below 0.0025 chunk RMS clear the rows), the RMS
gate (max of the last 2 chunk RMS), `resting` (an overlay, or
`(k + 1) − last_own ≤ 31`, the reference reading `s.seq.k` after its
`put_silence` stepped it), then `bc = not started and not resting and
p_bc > line`.
The overlay is a second `CodecStream` at `bc_gain` 0.5: one clip row per
listening step (the LM keeps listening, the rows never enter the KV), the clip
cycled `played % 3`, `last_own` on every row, the end row closing the stream
into a backchannel turn; a start that fires while it plays keeps the played
rows as a turn and drops the stream without a flush.

### Checks

- **The head against the reference**, every reading the four champion
  goldens recorded (`listen.head_p`, the head's value before the conversation's
  RMS gate), rebuilt from the golden's own ear rows and deque lengths: max
  off by **0.0 / 4.8e-7 / 4.6e-7 / 8.0e-7** over 66/176/79/181 readings —
  **502 of the 503 listening steps** (q1's last listen is stepped but never
  read). 235 of the 502 readings are nonzero and exercise the net; q1's 66
  are all exactly 0.0 because its voiced gate never opens, which the test
  proves from the rows rather than accepting.
- **The head's cost** (PC, informative; the budget is D6): **0.71–0.75 ms per
  reading** — a row's 129 features 0.11–0.12 ms, the net over the last 61 rows
  0.60–0.63 ms; the gate's window, the deque push and the step's other work
  are outside the timer. The plan's "61 × 90K MACs" is what the checkpoint
  asks for: the four blocks are full `[64][64][5]` kernels, not depthwise
  (4 · 64 · 64 · 5 + 64 · 129 = 90K per row, 5.5M per step). The layout
  mattered: with the kernels stored as loaded (`[out][in][kernel]`) the net
  measured **3.0 ms** during D4, because the inner loop strides 320 floats
  per multiply; transposing the six kernels to `[kernel][in][out]` at load
  brings it to 0.6 ms, the reading unchanged (≤ 8.0e-7). That 3.0 ms number
  was taken before the transpose and no untransposed path is kept, so it is a
  record, not a bench one can re-run. The head allocates its own scratch per
  reading (seven small vectors, ~16 KB) and the step loop allocates too (D3);
  D6 is where the step's allocations get measured and, if they show, a shared
  scratch is passed in.
- **The whole listening chain** (not just the head): the f32 greedy run also
  compares every gated `p_bc`, every `started` and `backchannel` flag and the
  rows the head saw against the reference's own greedy logs (q1, greedy
  variant): **p_bc to 1.8e-6**, all flags and row counts equal. That covers
  the RMS gate, the quiet reset and the refractory rule end to end.
- **The overlay** (`monologue`, the head at line 0.35, a test input): the
  murmur fires at 5.52 s with `p_bc` 0.3846, plays `voice_chat_mmhmm_22` from
  5.60 to 6.08 s — 11,520 samples at gain 0.5 — and the backchannel turn is
  70..76. The samples are the reference's second codec stream to **2.2e-6**.
- **An answer starting while an overlay plays**: no natural clip reaches it.
  The head fires at pauses (where its RMS gate mutes it) or at low `p_bc`
  during speech, and the start reading rises 0.2–1.2 s after the question's
  end while the overlay lasts 0.48–0.64 s; every start window found in the
  goldens either follows the murmur or sits in a refractory period. A
  test-only reference variant, `bc-overlap` (q1, audio top-k 1, head line 0,
  its gates off, start bar 0.02), puts a murmur at the first listening step
  (`p_bc` 0.116)
  and the answer at the third (`p_start` 0.0486), inside the six-frame clip:
  our run reproduces every frame's `k`, codes and end flag and the text
  tokens, plays the two rows' 3,360 samples to **2.2e-6**, and keeps them as
  a backchannel turn 2..3 (the reference's replay then closes the stream with
  the 480 samples a live run never emits, and neither do we).
- **Q4_K_M** (REVIEW B): `lfm3_duplex_greedy_q4_k_m` runs the four greedy
  clips with the LM on `LFM3-Duplex-2B-Q4_K_M.gguf` — the mmproj, the codec
  and the ear head stay f32 — and the reference's own MaskGIT orders, so the
  sampler is not the variable:

  | clip | frames Q4 / f32 | first frame Q4 / f32 | same from the start | text same / total |
  | --- | --- | --- | --- | --- |
  | q1 | 61 / 69 | 62 / 62 | 3 frames, 17 tokens | 17 / 17 |
  | long-pauses | 112 / 101 | 86 / 87 | 0 frames, 3 tokens | 3 / 66 |
  | barge-in | 133 / 143 | 48 / 53 | 0 frames, 8 tokens | 8 / 44 |
  | monologue | 2 / 2 | 182 / 182 | 2 frames, 6 tokens | 6 / 6 |

  Quantization moves the decisions that sit near their bars: barge-in's
  start comes five steps early (48 vs 53), long-pauses' one step late (86 vs
  87), and one different code is carried forward by the answer's own
  embeddings, so only the clips whose early readings are far from their bars
  stay identical (q1's text 17/17, monologue's two frames). Every clip still
  answers; Q4_K_M is a different conversation, not a cheaper copy of the f32
  one. D5's default stays f32, and D6 measures what Q4_K_M buys.

### Notes

- The plan's `isolate_kv = false` path (a clip forced into the KV through
  `<|audio_start|>`) is not implemented: the shipped head has
  `isolate_kv = true`, and the headless goldens carry no clips. A sidecar
  that asks for it is now refused at load, as is a head with no clips (the
  reference raises for that one).
- A backchannel cancelled by a start keeps its played rows but, as the
  reference does, never flushes them (the last 480 samples are dropped). A
  backchannel still playing when the audio runs out is flushed by `finish()`,
  which is what the demo's own replay of its played rows does (its close).
- `Event::TurnEnd.by_itself` keeps its meaning (the model's own stop) for the
  overlay's turns, so it is `false` where demo.py's `ended_by_itself` is
  `True`: the demo derives that flag from `end is not None`. D5's JSON writer
  maps it the same way.

## 4e. D5 results (2026-11-30) — the API, the CLI, the docs

The engine now owns the mmproj's speech parts (`Arc<Lfm3Audio>`) and takes the
LM as an argument to `step`, so a session can hold both the conversation's
state and its engine in one struct; the LM is the session's own
`CpuSession`. The sidecar gained the reference's `prompt` (16 ids,
`LD.open_turn_ids`, dumped by `make_lfm3_duplex_sidecar.py`, which now sets
`LFM3_WEIGHTS` for the reference's chat template); the engine asserts it
equals the goldens' own prompt on every D3/D4 run.

``DuplexSession``: `open` (CPU, the model's audio mmproj and speech
generator, the sidecar and `earhead.safetensors` beside it), `push`
(any number of 16 kHz samples; the ear stream buffers its 80 ms), `finish`,
`settings`, `is_closed`, `sample_rate` 24 kHz, `input_rate` 16 kHz,
`detokenize` (the model's tokenizer, the speech markers dropped as
`skip_special_tokens=True` does). Events in each step's order: the listening
reading, the turns that open, the text, the audio, then the turns that close,
so a turn's samples sit between its start and its end.

``aether duplex``: `-m`, `--mmproj`, `--duplex`, `-f` (a 16 kHz WAV), `-o`
(stereo 24 kHz: the input on the left, the model on the right, each turn at
its start frame as `two_sided` mixes it), `--json` (the reference's rows),
and the thresholds, gain, text penalty, speech top-k, seed, context and core
flags. The input's left channel is resampled linearly (the reference's
`resample_poly` is a polyphase sinc; the left side is for listening).

### Checks

- **The API end to end** (`duplex_session_matches_the_reference`): q1 on the
  F32 model with the reference's own MaskGIT orders fed through the engine's
  test-only hook (the pass partition is torch's RNG, so this is the only way
  to compare the sampled path), the rest through the public surface: its
  turn opens on frame 62 and the audio closes it (no stop frame, as the
  reference's own log has it), its 17 text
  tokens are the reference's, its 5.52 s of audio is the reference's
  streamed audio to **2.0e-6**, and all 61 listening steps' `p_start`,
  `p_bc`, `started` and `backchannel` are the reference's log's (to
  **6.2e-6**). The reference's run ends with the audio, not with the turn,
  and so does ours.
- **The CLI's rows vs demo.py's** (`aether duplex` on the four clips, the
  champion's settings, F32, 8 cores):

  | clip | turns ours / ref | turn starts that agree | turn text |
  | --- | --- | --- | --- |
  | q1 | 1 / 1 | 4.96 s | identical |
  | long-pauses | 4 / 4 | 6.96, 19.44 (2 of 4) | the first sentence, then differs |
  | barge-in | 3 / 2 | 4.24 (the first) | differs |
  | monologue | 1 / 1 | 14.56 s | identical |

  The sampled speech is not the reference's: the CLI cannot be fed the
  reference's MaskGIT orders (their pass partition is torch's RNG), so where
  the sampled words differ the next turn starts elsewhere (long-pauses) or
  splits (barge-in). The CLI's listening rows are demo's shape and, with the
  same settings, its last row is the reference's (10.32 s on q1), because
  the session is told where the audio ends and does not read the last
  listening row (`converse` breaks before `start_readings`); the per-row
  values agree to 6.2e-6 where the conversation has not yet diverged.
- **The greedy CLI run cannot be sample-identical**: with `--speech-top-k 1`
  and the engine's own order, q1's reply stops earlier (40 frames) than the
  reference's 69 — D3's divergence at the 63rd frame, now visible in a turn.
  The exact comparison is the API's, with the orders fed in.
- **The JSON shape** is demo.py's: `turns` and `backchannels` with
  `start_s`, `end_s`, `speech_frames`, `ended_by_itself`, `r_end`, `text`;
  `listening` with `t`, `p_start`, `started`, `p_bc`, `backchannel` and
  `p_audio_start` with a head; the top-level settings (the two bars, gain,
  penalties, speech top-k, seed, offset, the frame count). It drops what
  the engine does not log (`adapter`, `bar`, `mode`, `bc_clips`, the head's
  path and sha, `input_sha256`, `torch`, `code_sha256`, `dtype`'s
  provenance), renames `text_repetition_penalty` to `text_penalty`, and adds
  `engine`.
- **Speed** (PC, 8 cores, informative; the budget is D6): the f32 model runs
  about **0.25–0.35x real time** on the four clips (34–83 s for 10–22 s of
  audio), the codec and the head included. Q4_K_M on this x86 PC is
  **slower**, 0.16x on q1 (65 s): the quantized kernels are written for
  NEON/smmla and the x86 build falls back to scalar paths for them, while
  its f32 matmuls are AVX2. The phone is where Q4_K_M is meant to pay, and
  D6 measures it there.

### Notes

- `Text(u32)`, not a string: the tokenizer is byte-level BPE, and a character
  can span tokens, so a turn's text is decoded whole (`detokenize`), as the
  reference does.
- `--bc off` sets the engine's `backchannels` flag (the readings are still
  logged); a sidecar with a head and no clips, or `isolate_kv = false`, is
  refused at load (D4).
- The CLI does not expose the reference's `bar`/`mode` or the text
  temperature (greedy at 0) — the champion's values are all it runs.
- A backchannel's samples leave the engine at `bc_gain` already (the
  reference's `on_step` contract, and the overlay's own decode), so the CLI's
  mix adds them as they are; `bc_gain` is still logged as a setting.
- A conversation past its context, a penalty of 0 or a non-finite bar is
  `InvalidInput` at the API (the sidecar's own values are checked at load);
  the session takes the model's idle engine (its KV cache and pool) and
  gives it back on drop, rather than allocating a second one.

## 4f. D6 results (2026-12-01) — the bench and the PC's budget

`aether duplex --bench [--depths 0,2000,6000] [--steps N] [--json out]` times
the parts of a step at KV depths, with `runs` samples each: the ear's row
(mel + encode), a whole listening step (the LM over its two rows and the ear
head), the ear head alone, the depth decoder's three passes plus sampling,
and one codec frame. Each depth gets a fresh engine filled to that depth by
untimed silence steps; `start_over` is put out of reach so every step is a
listening one. The head is timed on rows its gate opens (the first D6 run
timed the gate's early return, 0.00 ms, and was thrown away).

### The PC (informative; not the target)

i7-13620H, 16 threads, 23 GB, `powersave` governor, F32 GGUF, 100 runs per
part (the whole table is in `../Aether/results/lfm3-duplex/pc-2026-12-01.md`):

| depth | ear | listening step (LM + head) | head | r + 2 passes | codec |
| --- | --- | --- | --- | --- | --- |
| 0 | 17.8 | **208.1** | 0.63 | 53.7 | 9.4 |
| 2000 | 17.9 | **212.7** | 0.65 | 55.8 | 9.3 |
| 6000 | 18.6 | **227.5** | 0.58 | 53.4 | 8.9 |

p50 ms. Listening = ear + step (**227 ms**, 0.35x real time); speaking =
that + r/passes + codec (**290 ms**, 0.28x). Depth costs little (0 → 6000:
+9% on the LM step, flat on the depth passes): the LM's two rows are the
whole budget, and at batch 2 they read every weight, 9 GB of f32 at the PC's
effective ~45 GB/s. Threading does not change it (8 threads measured the
same 200 ms). Q4_K_M on this x86 PC is *slower* (0.16x end to end): its
kernels are written for NEON/smmla and the x86 path is scalar.

### The phone (iQOO 13, 8 threads, screen on)

`scripts/duplex-phone.sh` pushes the CLI, the model and the sidecar and runs
the same table, with the temperatures and clock caps recorded
(`../Aether/results/lfm3-duplex/phone-2026-12-01.md`).

**Q4_K_M** (1.10 GB), caps 2.65–3.07 GHz:

| depth | ear | LM 2 rows + head | r + 2 passes | codec | listening | speaking frame |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 19.0 | 76.8 | 21.5 | 4.3 | **96 ms** (0.83x) | **122 ms** (0.66x) |
| 2000 | 22.8 | 101.1 | 23.0 | 4.8 | **124 ms** (0.65x) | **152 ms** (0.53x) |
| 6000 | 27.7 | 149.1 | 30.0 | 6.4 | **177 ms** (0.45x) | **213 ms** (0.38x) |

End to end (`q1.wav`, 57 frames, 131 steps): 19.7 s for 10.48 s, **0.53x**.
The budget is missed at every depth. The depth decoder and the codec are on
the LM's pool now (64 → 21 ms, 19 → 4.3 ms); the prime cores alone are
worse (LM 156 ms against 77 on eight).

**Q4_0** (982 MB), caps 2.25/2.00 GHz:

| depth | ear | LM 2 rows + head | r + 2 passes | codec | listening | speaking frame |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 20.3 | 21.2 | 21.6 | 4.4 | **41 ms** (1.93x) | **68 ms** (1.19x) |
| 2000 | 22.3 | 27.5 | 24.0 | 4.9 | **50 ms** (1.61x) | **79 ms** (1.02x) |
| 6000 | 31.7 | 40.1 | 26.4 | 9.2 | **72 ms** (1.11x) | **107 ms** (0.74x) |

End to end: 8.98 s for 10.48 s, **1.17x**. The k-quant blocks are the cost:
Q4_0's two-row step is 21 ms against Q4_K_M's 77 (3.6x), though the file is
only 10% smaller.

**The budget**: with Q4_0 and everything on the CPU, listening fits 80 ms at
all three depths and a speaking frame fits up to about 2000 positions; at
6000 a speaking frame is 107 ms. Q4_K_M does not fit. Q4_0's audio is not
the f32 model's (it drifts further than D4's Q4_K_M numbers).

### The optimized configuration

The F32 mmproj was the other half of the cost: the ear, the depth decoder and
the codec all read its weights every step. `aether quantize mmproj-LFM3-
Duplex-F32.gguf mmproj-LFM3-Duplex-Q8_0.gguf Q8_0` (1.1 s, 638 → 304 MB)
and the f16 KV cache (`-ctk f16 -ctv f16`; the model's own choice, C1–C2)
give, on the same phone at 8 threads:

| depth | ear | LM 2 rows + head | r + 2 passes | codec | listening | speaking frame |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 11.4 | 22.1 | 9.7 | 2.2 | **33 ms** (2.4x) | **45 ms** (1.8x) |
| 2000 | 11.4 | 26.2 | 9.5 | 2.1 | **38 ms** (2.1x) | **49 ms** (1.6x) |
| 6000 (f16 KV) | 16.1 | 40.4 | 12.8 | 2.6 | **57 ms** (1.4x) | **72 ms** (1.1x) |

Depth 0 and 2000 were measured with the f32 KV; at 6000 f16 saves 13 ms of
the 70 (f32: 70/88). End to end on `q1.wav`: 1.2x on a hot phone (67 °C) to
1.8x cool — the same run, 8.6 s against 5.7 s. Every depth now fits 80 ms,
listening with margin and speaking at 6000 just under it.

What it costs in fidelity: the Q8_0 mmproj changes the audio (the ear, the
depth decoder and the codec are quantized); on `q1` the turn still starts at
4.64 s and the text is identical, but 60 frames against 63. f16 KV changed
nothing visible on the clip (same turn, 60 frames, same text). The F32
mmproj and KV stay the reference-faithful configuration (`aether duplex`
without `-ctk`); the Q8_0 mmproj is a deployment option with its drift
measured, not an exact one.

The ear (11–20 ms) is on the listening critical path: the unmeasured levers
are the ear encoder on the GPU and overlapping step k+1's ear with step k's
depth passes and codec (the latter would hide only 10–12 ms of speaking
steps now).

## 4g. D7 results (2026-12-02) — the live loop on the PC

`aether duplex --live` (behind the `live` cargo feature, cpal 0.18: the
library and a default CLI build gain no dependency) runs the conversation
from the microphone and the speaker at 16 kHz in, 24 kHz out, one 80 ms
step at a time. The microphone is the clock: a step starts when its ear
row's last sample (`1280·j + 1519`) has arrived, exactly as the reference's
`eval/live.py` waits for it (`source(start, end)`), so the model never runs
ahead of the talker and a slow step pushes the next one back. The first
step takes 1520 samples and every later one 1280, the reference's own
spans; a push therefore produces exactly one ear row (D3's rule), and the
step's `ms` is live.py's: the time since the previous step's end, the time
spent waiting for microphone audio excluded.

- **In**: a bounded ring (`--max-late`, 30 s). The device callback converts
  to 16 kHz mono and timestamps the chunk when it reaches the host; the
  engine blocks for a row's worth and reads the arrival of the row's last
  sample for `behind_ms`. When the model is behind, the ring drops from the
  **old** end (the newest audio is what a talker wants answered) and counts
  what it dropped; nothing is dropped silently.
- **Out**: a jitter buffer (`--buffer`, 160 ms of prefill, a 2 s bound)
  drained by the output callback; it is resampled to the device's rate at
  enqueue time when the device cannot take 24 kHz. A callback that finds
  the queue empty **after the prefill** and while a turn is open counts an
  underrun and its frames of silence; between turns silence is just
  silence, and a turn shorter than the prefill plays when it ends instead
  of waiting for audio that will not come.
- **Log**: the reference's `steps` and `timing` (`frame`, `speaking`, `ms`,
  `behind_ms`; the four keys and their median/95th/slowest/over 80 ms per
  class and per minute, as `live.py` writes them) plus the speaker's
  underruns, high water and drops and the microphone's drops; `--json`
  writes it and `-o` the stereo WAV. `ended` names the exit: `AUDIO_ENDED`,
  `TURN_CLOSED`, `SECONDS`, `STOPPED`, `CONTEXT` or `MIC_ERROR`.
- `--devices`, `--mic NAME` / `--speaker NAME`, `--seconds N` or Enter,
  `--silent`, and `--replay FILE` (a 16 kHz WAV played at real time through
  the same rings: the reproducible way to check the loop).

### The loop against the offline run

`--replay testdata/lfm3-duplex/clips/q1.wav` with the deployment files
(Q4_0 LM, Q8_0 mmproj, f16 KV, 8 threads, `-c 8192`), against the offline
CLI on the same files:

| | offline | live (replay) |
| --- | --- | --- |
| turns | 4.64–9.68 s, 63 frames, "The capital of Australia is Canberra. Anything else you'd like to know?" | the same, field for field |
| `ended_by_itself` | true | true |
| listening rows | 65 | 66 |
| frames | 131 | 131 |
| WAV | 251,520 stereo frames | **byte-identical** (md5 `f761be837cc1`) |

The 66th reading is the offline loop's last "heard, not read" row: a live
stream does not know where the audio ends, so it reads every row (the
reference's live loop does the same). `frames` is the session's next frame
(the reference's `seq.k`, now an accessor on `DuplexSession`), so both runs
report 131 and write 10.48 s; the WAVs and the 65 shared readings are
identical, and the stereo mix is byte for byte the same file.

A run stopped early (`--seconds`, Enter, a lost device) heard more than it
stepped through: the left channel keeps the unheard tail (the WAV is
`max(frames, heard)` long) while `frames` stays the conversation's length.

### The PC's timing

i7-13620H, 8 threads, Q4_0 + Q8_0 mmproj + f16 KV (D6's configuration):

| | p50 ms | p95 ms | slowest ms | over 80 ms |
| --- | --- | --- | --- | --- |
| listening step | 233.9 | 257.5 | 326.9 | 65 of 65 |
| speaking step | 322.7 | 386.1 | 1010.2 | 64 of 64 |
| behind the microphone | 13,556.6 | 28,949.1 | (at the end) | |

The step's own time is a D7 `--bench` on the deployment files (depth 0,
30 runs): ear 30.7 + LM two rows 206.9 = 237.6 ms against the live 233.9
listening, and + the depth passes 73.3 + codec 13.4 = 324.3 against 322.7
speaking — within 4 ms either way. So the loop adds no measurable time of
its own; the machine is the limit. The microphone is fed in real time
while the engine needs 2.9× listening and 4× speaking, so the delay behind
the microphone grows to ~29 s by the end (the queued audio peaked at ~7 s,
under the 30 s ring bound, so nothing was dropped) — the JSON says so in
`behind_ms` and `late_steps`, and with a speaker the callback counted 432
underruns (16.2 s of silence while a turn was open, 220 ms high water):
the PC cannot converse in real time, as D6's 0.16–0.28× and this replay's
0.26× already said.

These timings are the quiet-machine run of 2026-12-02, after the review
round below (which moved `behind_ms`'s sampling point to the end of the
step, as `live.py` does, and made the speaker count underruns only after
its prefill; the raw files are in `../Aether/results/lfm3-duplex/`).

A real-device run (the laptop's PipeWire default, `--seconds 12`) opens
both streams at 16 kHz mono and 24 kHz mono, records 12.10 s of room noise
(the WAV keeps everything heard past the 3.6 s it stepped through) and 44
steps at 233 ms median; no turn opened, as expected without speech.

### The check, restated

D7's check ("a 3-minute talk with no step later than 80 ms at p99 on the
PC") was written before D6 measured this PC at 208–227 ms a step in f32 and
0.16–0.24× in the quantized formats: the engine alone misses 80 ms here in
every configuration, and the LM's two rows are 261 ms with Q4_0 (x86 runs
the quantized kernels scalar). The check is therefore split: **the loop
adds no time and is exact** (above, measured), and **the 80 ms budget is
the phone's**, where D6 measured 33/38/57 ms listening and 45/49/72 ms
speaking with the same files; D8 puts this loop on the phone. The
subjective turn-taking note needs a talker with headphones, and this PC
answers 3–4× late, so it belongs with the phone run too.

The 3-minute talk itself was not run: a replay of it would take ~13 minutes
of wall time here and say what the table says (every step late, the delay
growing), while the turn-taking question needs ears. The ring's drop path
is covered only by the unit test (no recorded run reached the bound); the
phone's D8 run is the 3-minute one.

### Review fixes (two independent read-only reviews)

Sixteen and thirty-one findings, many shared; the ones that changed
behaviour:

- `--max-late` under 95 ms could never take the first 1520-sample row (the
  loop polled or ended empty): refused, and `Mic::new` clamps as a backstop.
- Enter was logged `AUDIO_ENDED` when it arrived outside `take`'s wait:
  `STOPPED` is set from the flag before teardown.
- `frames`/`seconds`/the WAV's length were one 80 ms frame short (the step
  count, not `seq.k`): `DuplexSession::frame()` now gives the reference's
  number, and a stopped run's WAV keeps the tail it heard.
- A transient ALSA xrun or a route change closed the microphone forever:
  only `DeviceNotAvailable`/`HostUnavailable`/`PermissionDenied`/
  `StreamInvalidated` do, and the run then ends `MIC_ERROR` (non-zero).
- `underrun_ms` was converted at 24 kHz on a device at another rate.
- A turn shorter than the prefill was never played (and the drain spun):
  closing a turn starts the buffer.
- An output stream that stalls grew the queue without bound: 2 s cap, the
  drops counted (there is no way to stop the engine on a dead speaker yet).
- The offline path loaded the model before validating `-f`/the WAV; the
  live-only flags now fail before the load, and a default build names the
  `live` feature for any of them.
- `--bench` plus live flags, `--replay` plus `--mic`, `--silent` plus
  `--speaker` are refused; `--seconds` is bounded (a day) and its huge
  values no longer panic; `--replay` pushes 20 ms pieces (live.py's
  chunks), not 80 ms, so its arrival times are not quantised.
- `timing` dropped the extra `timed` key (four keys, as `live.py`), the
  console's behind median is the same median as the JSON's, the microphone
  ring's `behind` is `mic.arrived`'s and is read after the step, and the
  real-time callback's error path distinguishes xruns from a lost device.

## 4h. D8 results (2026-12-02) — the C ABI and the AAR

The C ABI (`crates/aether-capi/src/lib.rs`, `include/aether.h`):
`aether_duplex_open` (model, mmproj, sidecar, a size-prefixed
`AetherDuplexOptions`, out), `aether_duplex_push` (16 kHz samples and a
callback that receives each event as a JSON object plus the PCM when it is
audio), `aether_duplex_finish`, `aether_duplex_frame` (the reference's
`seq.k`), `aether_duplex_done`, `aether_duplex_detokenize`,
`aether_duplex_close`. The options are a struct rather than the plan's
`opts_json`: the C ABI has no JSON parser, and the header is a better
schema for C; the callback's JSON is the plan's (listening, audio, text,
turn_start, turn_end; a 0 return stops the conversation). One call at a
time per handle, `catch_unwind` everywhere, the thread-local last error.

**The host's check**: `crates/aether-capi/examples/c/duplex.c`, compiled
against the header and `libaether.so`, pushes `q1.wav` in 1280-sample
blocks with the deployment files (Q4_0, Q8_0 mmproj, f16 KV, `0-7`) and
prints
`turn 4.64-9.68 s, 63 frames: The capital of Australia is Canberra.
Anything else you'd like to know?` and `frames 131, audio ended` — the
CLI's turn list exactly (the D7 replay result, through the C surface).

The AAR: `dev.aether.Duplex` (Kotlin) with the C ABI through
`aether_jni.c`, and the live loop: `AudioRecord` (16 kHz mono float,
`VOICE_COMMUNICATION`) fills a 64-block ring on its thread, the engine
calls `push` on a second as each block arrives, the audio goes to a
bounded queue drained by `AudioTrack` (24 kHz mono float) on a third;
`stop` finishes the conversation, drains the track and reports the ring's
drops and `AudioTrack.getUnderrunCount()`. `RECORD_AUDIO` is in the
library manifest (granted at run time); the keep rules cover the class and
its callback. `assembleRelease` gives a 1.75 MB AAR with the classes, the
manifest, the keep rules and the two `.so` files and **no duplex file**
(checked with `unzip -l`).

**The phone check passed.** `DuplexTest` pushes `q1.wav` through the
Kotlin `Duplex` and asserts the CLI's own turn list, the frame count and
the listening count: `OK (1 test)` in 8.8 s on 2026-12-02. The CLI's
oracle for the same files and options
(`phone-2026-12-02-q1-cli.json`): frames 131, one turn 4.64-9.44 s, 60
frames, "The capital of Australia is Canberra. Anything else you'd like to
know?", 68 listening readings; the live path reads one more (69) and
agrees on every turn field and on `frame()`.

Two things the run needed, both a property of this phone, not of the AAR:

- **The vendor freezer.** iQOO's `persist.vivo.support.freeze_fgapp=true`
  freezes even a foreground process: the instrumentation's cgroup had
  `cgroup.freeze=1` about 10 s after it started and its CPU time stopped
  (`cmd activity unfreeze` does not stick; `cached_apps_freezer=disabled`
  is ignored by the vendor's own freezer). A **visible activity** exempts
  the process (the chat app stays at 0), so the test APK declares
  `DuplexTestActivity` and the test starts it for the run: the same test
  then finished in 8.8 s instead of freezing mid-clip.
- **The wireless adb link** dropped within seconds at times; the test is
  launched detached with its result in `/data/local/tmp/duplex-result.txt`
  and read later. `scripts/duplex-android-test.sh` does the whole thing
  (reconnect through mDNS, the CLI's oracle if `q1-cli.json` is absent, the
  test APK when it is not registered, the detached launch, the result).

The host's C check (above) and the phone's Kotlin check now agree with the
CLI, so the AAR's `Duplex` is the engine's turn list on both surfaces.

`DuplexLiveTest` checks the other half of the Kotlin class: `start()`
opens `AudioRecord` (16 kHz, `VOICE_COMMUNICATION`) and `AudioTrack`
(24 kHz), the engine steps on the microphone's rows for 8 s, and `stop()`
closes both without a failed thread — `OK (1 test)` in 10.4 s
(`RECORD_AUDIO` granted with `pm grant dev.aether.test`, since the test
APK's manifest carries the library's permission but nothing grants it).
The turn-taking conversation itself is the app's screen (D9's handover).

**→ REVIEW D** after the phone's turn list matches.

## 4i. D9 results (2026-12-02) — the handover

D9 is the app's plan; the engine's part is the handover,
`docs/duplex-app.md`: what the Talk screen is (no push-to-talk, headphones
required), the four files and their non-commercial license (side-loaded,
never a fetch default or in the APK), the Kotlin `Duplex.open/listener/
start/stop/close` sketch with the event-to-UI mapping, the threading and
service shape (the app's `ReplyService` pattern for surviving the vendor
freezer), and the open decisions (the sidecar's bars, no barge-in, a
4096-token conversation ~2.7 minutes, thermals, no engine-side history).

No app code was added: `../aether-chat` has a large feature change in
flight (web search, an agent sandbox, math text) and its own plan; a Talk
screen there belongs to it, with the D8 AAR pinned. The app's `PLAN.md`
still lists audio as out, which is the app's call to revisit.

## 4j. Review fixes (2026-12-03)

A read-only review of D0–D9, then these fixes:

- **The AAR's live loop.** The JNI callback checks for a pending Java
  exception (a listener that threw) and returns 0, which stops the
  conversation, instead of making JNI calls with one pending. `stop()` waits
  for the engine thread without a timeout, so `close()` can no longer free
  the handle under it (`handle` is volatile; `stop()` from the listener is
  refused). The end markers drop the oldest block when a queue is full, so
  the speaker thread always ends. A failed `AudioRecord.read`
  (`ERROR_DEAD_OBJECT`, ...) ends the conversation and is thrown at `stop()`
  instead of spinning a core. `finish()` runs after a failure too, and a
  `Duplex` starts once.
- **The context.** The session ends cleanly once all but the last 256
  positions are used (`live.py`'s `CONTEXT_ROOM`): `is_full()`,
  `aether_duplex_done`, Kotlin's `done()`; `finish` then closes the turns.
  The CLI's live `ended` is `CONTEXT` for that, and `ERROR` for an engine
  failure. Test: `duplex_session_ends_at_its_context` (146 of 400 positions
  on q1).
- **C ABI.** `speech_top_k = 0` is the argmax, as the header says (it was
  refused).
- **The head-less clip path** (a sidecar with clips and no `earhead`) now
  forces the clip's rows and an end frame at the next own frames, as
  `Session.forced_frame` does: no LM read, no draw, no speech history, at
  `bc_gain`. It used to let the model sample and scaled the stop flush by
  `bc_gain` twice. Golden: the dump's new `bc-forced` variant (no head, the
  champion's clips, `bc_over` 0, audio top-k 1); its test is
  `lfm3_duplex_forced_clips_match_reference`. Dumped 2026-12-03 (the
  reference's own checks to 3.0e-7). With the line at 0 the model never
  answers: every listening step opens a clip, 15 / 32 / 26 / 21
  backchannels on q1 / long-pauses / barge-in / monologue (115 / 245 / 197 /
  161 forced frames). The engine matches every forced frame, every turn's
  start and end, and every turn's audio to 2.6e-6. The test sets the
  offline end (`set_last`), as the CLI does: monologue's last step is a
  listening step the reference hears and does not read.
- **Events.** Every `TurnStart` gets a `TurnEnd`: an overlay that opened as
  the audio ended is closed by `finish` (the CLI's log drops it, as the
  reference's does). An empty clip in the sidecar is refused.

The greedy, overlay, overlap and API tests still match the reference
(codes identical on the four clips, audio ≤ 7.6e-6).

Then the Talk screen's engine asks (DE1–DE5 of
`docs/aether-chat-duplex.md`: the end reason, the microphone's blocks, the
positions and context, the live timing, the route) and the 16 KB-aligned
libraries, and the branch merged into `main` (`5953f5b`, 2026-12-03).
**Open:** the phone run of `DuplexTest` and `DuplexLiveTest` with the DE
checks (no phone on adb that day), and REVIEW D with it.

## 4k. Long talks: speed at depth, then energy (2026-12-04, open)

Goal (seshu, 2026-12-04): Talk comfortable for long conversations on the
phone. Each step fast at any depth, then the least energy per 80 ms frame,
so the phone heats less and holds its clocks. After the CPU, the GPU, then
the DSP, judged on energy as much as on time.

**The floor.** A listening step reads all of the LM's weights: 826 MB of
blocks plus the 147 MB tied output head (`p_start` normalises over the
whole vocabulary). At the CPU's 60–70 GB/s that is 14–16 ms whatever the
kernels do, plus the audio encoder (about 10 ms; its weights are separate).
A 15 ms total step is not reachable at 4-bit weights on any unit; the
targets are a listening step close to 15 ms at every depth, and the encoder
off the CPU's critical path.

**Energy is the measure.** The step only has to finish inside 80 ms; heat
is average power. Every candidate is run paced (a tick every 80 ms, as a
conversation runs: `aether duplex --bench --paced S`, on battery) and
reported as mJ per frame above idle, beside its times.

| step | what | status |
|---|---|---|
| L1 | where the time goes against depth | done: attention 2% of the step at 0, 57% at 12000 (`../Aether/results/lfm3-duplex/phone-2026-12-04-attn.md`) |
| L2 | few-row chunked attention; head-size-128 inner loop | done (`duplex-attn`, f66df5b): listening step at 12000 72.9 → 43.2 ms |
| L3 | power in the bench: the paced run and the battery meter | paced run done: on battery and warm, 20–34% of ticks late at depth 2000–6000, all at 12000 with the caps at 0.96 GHz. Power **not measurable** from the shell on the iQOO 13 (sysfs denied; the battery service refreshes 1–3× a minute; the counter is too coarse over 60 s): next, ≥ 5 min windows on the counter or an app reading `BatteryManager` (`../Aether/results/lfm3-duplex/phone-2026-12-04-q8kv.md`) |
| L4 | Q8_0 KV cache (`plans/kv-cache.md` C5): 34 bytes per 32 elements against f16's 64 | written: store, loads, every kernel and the API; checked on the host and the phone (NEON Q8 tests pass). PPL/KL on the PC equal llama.cpp's unrotated q8_0; LFM3 1.7B +0.04 PPL against f32 (`plans/kv-cache.md` C5). Phone speed against f16 unresolved: heat sets the numbers (two f16 runs differ 2.4×); needs fixed clocks or one depth per cold run |
| L5 | Q8_0 scores with integer dot products (`sdot`), q rounded to Q8_0 as llama.cpp does | after L4's phone numbers |
| L6 | the pool's waiting (22% of the step's cycles at 12000), fewer threads at equal deadline | fewer threads measured (2026-12-05, on battery, masks 0x3f / 0x0f / 0xcc / 0xff): the caps fall in every run, 4 cores included; no mask holds 80 ms at 12000. Prime cores take the ear from 20 to 14–16 ms (main thread there); `0xcc` has the fewest late ticks at 2000. Pool waiting not started (`../Aether/results/lfm3-duplex/phone-2026-12-05-threads.md`) |
| L7 | the audio encoder on the GPU / DSP, overlapped with the CPU's step | not started |
| L8 | the LM step on the GPU, then the DSP, on energy per frame | DSP done first (`duplex-dsp`, f34de24): a step's rows in one HVX decode pass (`DspModel::rows_with`; HMX's prefill took 258 ms for 2 rows), the ear on the CPU beside it. Phone (charging): paced tick p50 34 / 41 / 49 ms at depth 2000 / 6000 / 12000, 0 / 2 / 0 of 750 late; `q1.wav` as the CPU (reply, turn, decisions; p_start within 0.012). `DuplexSession` and `aether duplex -dev dsp` run it. On battery, depth 6000, 5 min paced, two runs each: DSP 1 / 4 of 3750 ticks late, CPU 1153 / 1164; paced power 2.0–2.8 W on both, not separable with the battery service, and the CPU zones still reach 65 °C on the DSP route (`phone-2026-12-05-energy.md`). Then with the battery HAL meter (`service call batteryproperties`, 78573ba; `phone-2026-12-05-energy-hal.md`): paced 2.4–2.5 W and 193–204 mJ a frame on both routes, DSP 1 of 1500 late against the CPU's 618–635; same heat (63–65 °C). Split (`phone-2026-12-05-split.md`): the LM's step is 120–134 of the 134–141 mJ above idle, the ear 12–27; an open DSP session cost 0.3 W idle (the library held core and bus at the top corner, no sleep). Clock vote (`AETHER_DSP_POWER`, 74a5331; `phone-2026-12-05-dsp-power.md`): the nominal corner with sleep 152 mJ a frame against 197, paced 1.90 W against 2.47, idle as a CPU session, tick p50 55 ms (3 of 1500 late). Corners, timing only, charging (modes 4-6, e344b65; `phone-2026-12-05-dsp-corners.md`): depth 12000 tick p95 nominal 66 ms, nominal+ 68 (no faster: dropped), SVS+ 73, SVS 78 with 47 of 1500 late (dropped). On battery, two runs each (`phone-2026-12-05-dsp-battery.md`): SVS+ more energy and more late than nominal at both depths (dropped); nominal 148–167 mJ at 6000 (1–10 late), 214–221 mJ at 12000 with tick p95 79 ms and 55–62 of 1500 late (at the edge). Open: the top corner at 12000 on battery, then the session's vote by depth; the API's ear overlap, paced speaking ticks. GPU: `aether duplex --bench -dev gpu` (72bbc18). Listen step p50 at 2000 / 6000 / 12000 (`phone-2026-12-06-gpu-step.md`): two decode steps 107 / 142 / 147 ms; decode attention's shared memory sized for the model (9483513: 41.6 → 20.7 ms a row at 12000) and a few-row pass, each Q4_0 matrix read once (3297c6e) 48 / 70 / 90; the rows' attention together (98cb319) 52 / 64 / 78; the few-row products in int8 (ac2d015) **33 / 47 / 61**. Energy on battery against the DSP's nominal vote (`phone-2026-12-06-gpu-energy.md`): GPU 124–133 mJ a frame at 6000 against 144, 138 at 12000 against 207, paced 1.55–1.72 W against 1.80–2.58, cooler, fewer late ticks at 12000 (20 against 38). The GPU is the better route. f16 KV on the GPU (`Options::kv_f16`, 71ada90; `-ctk f16`): attention 28.1 → 24.7 ms (bound by its shared-memory reads, not bytes). Decode attention straight from the cache and tall few-row products 4 rows a thread (8acbc29): listen step 30 / 41 / 50 ms; final on battery 119 mJ a frame at 6000 and 143 at 12000 (98 above idle), 0 of 1500 late at both. `DuplexSession` and `aether duplex -dev gpu` run on the GPU (b50ed9c); `q1.wav`: the CPU's reply and start, length within the seeds' spread (`phone-2026-12-06-gpu-output.md`). The C ABI's and the AAR's duplex open on the GPU by default (`AETHER_DUPLEX_AUTO` / `Duplex.Device.AUTO`: the GPU where it opens, else the CPU); the GPU session opens on a 32 MB-stack thread (the Adreno compiler overflowed an app thread's 1 MB). Phone: `DuplexTest` (CPU: the branch CLI's turn list; AUTO → GPU: the CLI's start and text) and `DuplexLiveTest` on the GPU (97 steps, 1 late) pass (`phone-2026-12-06-aar-device.md`). Paced speaking ticks on the GPU route (d83ae0e times a tick's parts; `phone-2026-12-06-gpu-speaking.md`), from a cool phone: tick p50 74 / 85 / 102 ms at 2000 / 6000 / 12000, 195 / 553 / 745 of 750 late; a tick is the sum of its parts (6000: ear 11.7, LM step 52.6, depth decoder 15.7, codec 2.6), each slower than alone (the step by 8–11 ms, the depth decoder by 5–7) as the CPU heats to 57 °C in 2 minutes. Speaking does not fit past about 2000 positions; listening does. The ear overlap does not help a step (its row is the step's input). Next: the depth decoder on the GPU, and the codec a tick late beside the next step (`../Aether/results/lfm3-duplex/phone-2026-12-05-dsp.md`) |

## 4l. Speaking on the GPU route (2026-12-06; S1 done, S2 and S3 opt-in, spin-wait opt-in and promising)

**Why.** Paced speaking ticks on the GPU route miss 80 ms past about 2000
positions (L8: 74 / 85 / 102 ms p50 at 2000 / 6000 / 12000). A tick is ear +
LM step (GPU) + depth decoder + codec (CPU), in series, and each part is
slower than alone as the CPU heats. The depth decoder is 16–17 ms of a
paced tick (p95 32–42 ms), the largest CPU part.

**What a frame's depth decoder does now** (`DepthDecoder::logits`, three
times a frame: `stop_logits` for `r`, then MaskGIT's passes 2 and 3):
`proj_in` (the LM's hidden state to 12 slots of 1024, with bias), plus each
slot's code embedding or `mask_embd`, three bidirectional LFM3 blocks over
the 12 slots, then each codebook's head (`head_norm`, then logits against
its tied `[2017][1024]` table).

**Steps, each with its own check:**

- **S1. Exact trims on the CPU.** (a) `proj_in(h)` does not change within a
  frame: compute it once and add the embeddings to a copy for each pass.
  This removes 2 of 3 `proj_in` products. (b) Passes 2 and 3 use only the 4
  codebooks they reveal: compute only those heads (12 + 4 + 4 tables a
  frame instead of 36). Check: the codes and the stop score are identical
  to today's on the four reference clips (the greedy, overlay and overlap
  goldens), and `q1.wav` gives the same audio (md5). Bench: the paced
  depth decoder's p50 and p95.
- **S2. The codec a tick late.** The codec's frame is played, never fed
  back. Decode frame k beside step k+1's GPU work, on the CPU while the GPU
  computes. Costs 80 ms of playback delay. Check: the same samples (the
  file conversation's WAV md5); the paced tick without the codec.
- **S3. The depth decoder on the GPU.** The LFM2 blocks already have GPU
  shaders (`lfm3_audio_gpu.rs`: `vis_qk`, `vis_attention` without a window
  for bidirectional, `qx_gemm_q8` products). A pass is one submission for
  12 rows, reading back 12 × 2017 logits (pass 1) or 4 × 2017 (passes 2,
  3), with sampling on the CPU between passes. It takes the decoder's heat
  off the CPU and its contention with the LM step. Check against the CPU
  decoder's logits (the GPU-against-CPU bound, as the LM's), then the
  reference clips' codes. Bench: the paced speaking tick at 2000 / 6000 /
  12000, on battery from a cool phone, against `phone-2026-12-06-gpu-
  speaking.md`.

The ear stays where it is: its row is the step's input, so it cannot
overlap its own step.

**Status (2026-12-07).**

- S1 done (fd0c15d): exact (q1's WAV md5 and turns, the reference tests).
  Alone the depth decoder is 25% faster on the phone (8.7 → 6.6 ms at
  2000), but inside paced ticks it stays at 16–17 ms, twice its time
  alone, with 2 cores as with 8 (`--cores 6-7` was worse at every depth):
  the CPU's clocks fall while the GPU runs the step.
- S3 built, opt-in (`AETHER_DEPTH_GPU=1`; `DepthGpu` in
  `lfm3_audio_gpu.rs`, reached through `SpeechLm::depth_gpu` from the C
  ABI's and the bench's GPU sessions). As exact as the CPU's decoder on
  the Q8_0 file (logits within 2.06e-2 of transformers against the CPU's
  2.05e-2; 61 of 101 teacher-forced frames against 57). Not faster: on the
  phone a frame takes about 25 ms against the CPU's 7 alone. Per pass
  (`AETHER_DEPTH_PROFILE=1`): 1.5–1.6 ms of GPU per block, `gate_up`
  0.7–1.0 ms, 4 heads 1.1 ms, about 1.3 ms a submission. The Q8_0
  products run at 6–8 GB/s (`qx_gemv_q8`, 1–12 slots a dispatch; the
  encoder's `qx_gemm_q8` was about 17 ms a frame), where the LM's
  transposed Q4_0 few-row kernel reads about 30 GB/s.
- What S3 would need: a few-row kernel for Q8_0 on the transposed layout
  (as `q4_0_gemv_t_q8`), the three passes recorded once and resubmitted.
  At 30 GB/s a frame's 174 MB of weights is about 6 ms of GPU plus the
  submissions: about the CPU's time alone, with the CPU idle. Worth it
  only for the heat and the paced penalty; S2 first.
- S2 built (b98627e): GPU route only (`SpeechLm::overlaps`), off unless
  `AETHER_LATE_CODEC=1`; a turn's last frame is not held. Same audio (q1's
  WAV on the PC GPU and on the phone). Phone, rerun late-first
  (`results/lfm3-duplex/phone-2026-12-07-late-codec.md`): -1.3 to -1.8 ms
  of tick p50 at 2000 and 6000, -4 to -6 ms at 12000, p95 mixed, perhaps
  4-7% more energy a frame; no depth fits 80 ms because of it. Not worth
  its 80 ms of playback delay as a default: opt-in.
- **S3's kernel, 2026-12-08** (`duplex-depth-gpu`, 0b8a196; report in
  `results/lfm3-duplex/s3-q8-kernel/REPORT.md`). A transposed Q8_0 few-row
  kernel (`q8_0_gemv_t_q8`, `MatQT`'s layout) reads each weight once for all
  12 slots: gate_up 0.7-1.0 → 0.3 ms, 12 heads 3.2-3.5 → 1.4, a frame alone
  on the phone 19.6 ms against the CPU's 6.7 (best clean leg 18.2, from
  about 25). Below the gate's target of 10 but above its stop line of 15:
  stopped there. The int8 dot of 12 slots, not the read pattern, binds (at
  4 slots the same kernel reaches ~27 GB/s of traffic but reads the weights
  three times, 17-22 ms a frame); recording is 0.1 ms a pass, so
  pre-recording cannot close the gap. Still opt-in, not worth enabling.
- **S3b, 2026-12-08**. Three changes to the
  same kernel: (1) its slot loops run to the constant `NT`, so `acc` can
  stay in registers (a loop to the runtime count indexes it dynamically;
  no change on the PC's Intel GPU, the Adreno's compiler may differ);
  (2) each codebook's head dots only its own slot, the only row read back
  (12× less dot work in the heads; PC 1.72 → 0.78 ms in the 12-head pass,
  0.60 → 0.31 in the 4-head ones; same logits); (3) `AETHER_DEPTH_WGS`:
  a product with fewer workgroups than that is split along its pieces
  across workgroup rows, each staging only its own x, the partial sums
  added in order by `split_sum.comp`. The 1024-row products had 16
  workgroups: PC `attn_out` 0.37 → 0.14 ms, `down` 0.95 → 0.30. A frame
  alone at depth 2000 on the PC: 26.5 ms (WGS 0) → 18.0 (64) → 16.1 (128;
  256 and 512 the same). Checks: the numpy reference at 2, 3 and 8 splits
  with `ACCUM`; the depth test at WGS 0 / 64 / 128 (2.26e-2 at 64 against
  the test's 1.25 × CPU bound of 2.56e-2; 1.4e-2 of the CPU's logits).
  Default WGS 0. Phone (results `lfm3-duplex/s3b-split/`): a frame alone
  at 2000 17.8-19.5 ms (WGS 0) → 11.3-11.7 (64 / 128 / 256, equal within
  noise), against the CPU's 7.1-8.2. Gate 3 at WGS 128 (ABBA, 2000 / 6000
  / 12000) **fails on latency**: tick p50 81.3-81.6 against 76.8-77.6 at
  2000 (425-448 ticks over 80 ms against 260-286), 90.0-91.1 against
  84.1-84.3 at 6000, 102.9-109.9 against 94.7-95.3 at 12000. The decoder
  in a tick is 15.3-15.8 ms (CPU 13.9-14.5), and the CPU work after it
  slows: the codec 5.8-6.8 against 2.6-3.0 ms, the ear 2-6 ms (likely the
  cores' clocks dropping while they wait on the GPU; not measured). It
  does use 15-20 % less energy a frame from 6000 on (116-133 against
  150-158 mJ). The GPU decoder stays opt-in; a busy-wait or frequency
  hint during its wait is the one thing left worth a re-test.
- **Spin-wait, 2026-12-08** (`AETHER_GPU_SPIN=1`: every `Gpu::submit`
  polls its fence; results `lfm3-duplex/spin-wait/`). Phone, paced, ABBA
  with the CPU decoder: tick p50 73.2-74.1 against 80.8-85.8 at 2000
  (188-220 ticks over 80 ms against 409-528), 79.4-92.4 against 90.1-108.8
  at 6000 (noisy). The prime cores' mean clock 1.8-1.9 GHz against 1.4-1.5;
  the LM step 41 against 47 ms and the CPU decoder 13.9 against 17-19.
  Energy 12-20 % more a frame. With the GPU decoder (WGS 128) and spin, one
  leg each: 73.8 / p95 88.5 / 127 over at 2000, 77.7 / 92.7 / 245 at 6000,
  the best measured, at about the CPU decoder's energy without spin. Both
  opt-in; owed before a default: ABBA of GPU decoder + spin against CPU
  decoder + spin, and 12000.

## 5. Things that must match exactly (from the reference)

1. Chunking: one LM call per pending-row group (`[a(k−1), u(k−o)]`, or
   `[a(k−1), u(k−o), a(k)]` when listening).
2. `p_start > 0.4` strict; `p_bc > line` strict; `r >= 0.5` non-strict.
3. The start reading: softmax over raw logits with the placeholder ids at −∞;
   no penalty, no temperature.
4. `r`: f32 mean over 12 codebooks of softmax p(2016) over 2017 entries,
   from the fully masked first pass.
5. No random draws on a stop frame; 2016 suppressed in every pass otherwise.
6. Silence index = the listening-step counter from 0 per conversation.
7. Refractory 31 frames from the last own frame, compared as `s.seq.k −
   last_own > 31`, where `s.seq.k` is one past the listening row's step.
8. Repetition windows: speech 4096 (drawn frames only), text 32; never reset.
9. Ear token j reads samples through `1280·j + 1519`; offset 1.
10. The codec is streamed per frame and flushed on the stop frame. A stop
    frame is never decoded. A listening step runs no codec of its own, but it
    plays the next row of a KV-isolated overlay's second stream.

## 6. Open questions and risks

- **The real-time fit on the phone** (D6) is the main risk. If it does not fit
  at Q4_K_M with everything on the CPU, the fallback order is in D6.
- **Batch effects:** the reference notes batching changes `r` by up to
  1.7e-6 (CPU f32). Quantization changes it far more, so decisions near the
  bars will flip. Measure how often (D3, D5), and do not tune thresholds to
  hide it.
- **`isolate_kv`, `line` and the gates** are in the `.pt`, unread until D0.
- **The noisy-OR stop window and 2.0 s keep windows** on the card are training
  losses, not inference. Do not implement them.
- **The prefix string and `get_audio_out_embeds`** are unverified until D0.
- **Echo:** the reference assumes headphones. Speaker use needs AEC (Android's
  `AcousticEchoCanceler` on the `VOICE_COMMUNICATION` source might be enough).
  Later, measured, not now.
- **License:** keep everything duplex-specific out of public artifacts (§0).

## 7. Later (not in this plan)

Runtime LoRA (`--lora`); duplex on the GPU and DSP backends (the per-step LM
call is small, so the DSP's slower decode step is likely to lose); `aether
serve` over WebSocket; context rollover past 32K; speaker mode with AEC;
energy per minute of conversation.
