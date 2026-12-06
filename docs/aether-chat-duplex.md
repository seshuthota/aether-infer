# Plan: full-duplex voice in Aether Chat

Written 2026-12-03 against `aether-infer` `b1e56f2` (branch `lfm3-duplex`:
D0–D9 of `plans/lfm3-duplex.md` plus the review fixes) and `aether-chat`
`d0db9bb` (agent tools, web search and math in replies; engine pinned at
`f8ec824`).

This page plans how the duplex conversation the engine runs becomes a
**Talk** screen in `../aether-chat`. It takes over from the handover
(`docs/duplex-app.md`, the API sketch and the open calls), and it is written
the way the app's own `PLAN.md` is: phases that end with a check, review
gates where the work goes back to seshu, and the decisions with their
defaults. Engine work stays in this repo; app work stays in the app's repo,
which consumes the engine only through its AAR (the app's rule 2.1).

---

## 1. What the user gets

- A **Talk** entry in the app's drawer. It opens a screen with one button:
  Start. From then on the phone listens all the time; the model answers in
  speech when it decides you have finished, murmurs ("mm-hm") while you
  talk, stops when it decides it is done, and yields when you talk over it
  (the stop reading firing while your audio keeps flowing in). There is no
  push-to-talk and no "send".
- The model's words appear as captions under the conversation while it
  speaks. The user's own words are not transcribed (the engine does not
  transcribe; see 10).
- Headphones are required. Start is disabled until the phone reports a
  headphone output; unplugging them ends the talk.
- A talk lasts about 2.7 minutes at the default context (4096 positions);
  a bar shows the room left, and the end says why it ended. Start again
  for a new talk.
- Past talks are listed with their captions (and, if the user turns it on,
  their audio).
- The four files the model needs are **imported by the user**, never
  downloaded by the app: the duplex release is non-commercial (10).

## 2. Where things stand

**Engine (this repo).** Done and checked against the reference:

| Piece | State |
| --- | --- |
| `DuplexSession` (API), `aether_duplex_*` (C ABI) | D5, D8; review fixes `b1e56f2` |
| `dev.aether.Duplex` (Kotlin, in the AAR) | D8: `open`, `listener`, `push`/`finish` (file path), `start`/`stop` (microphone and speaker on three threads), `frame`, `done`, `detokenize`, `close` |
| Phone check | `DuplexTest` (q1 through the AAR equals the CLI's turn list), `DuplexLiveTest` (the live loop runs 8 s and stops) |
| Real-time budget | D6: Q4_0 LM + Q8_0 mmproj + f16 KV on 8 cores: listening 33–57 ms, speaking 45–72 ms of the 80 ms step; 1.2x (hot) to 1.8x (cool) end to end |
| Clean end at the context | `is_full`, `done()` (review fix 6) |

All of it is on the branch `lfm3-duplex`, **22 commits not on `main`**. The
AAR the app pins today (`f8ec824`) has no `Duplex` class.

**App.** Text chat (M0–M5 of its plan), one engine session at a time in
`EngineHost`, `ReplyService` (a `specialUse` foreground service) that keeps
a reply alive past the vendor freezer, Room at version 3, the GGUF header
reader, `ModelScanner` (`.gguf` files in `filesDir/models`, `filesDir` and
the external files directory, not recursive). `PLAN.md` lists audio as out
of scope. The agent tools, web search and math text landed at `d0db9bb`, so
the tree is clean apart from an unreferenced older pin
(`engine/maven/dev/aether/aether/0.1.0-accd54d/`, untracked).

## 3. Ground rules (carried over, and the new ones)

1. **The app is an outside consumer** (`PLAN.md` 2.1). Everything the Talk
   screen needs from the engine is asked for in section 5, built and tested
   here, then picked up as a new AAR. No engine code in the app.
2. **License.** The duplex weights, clips and ear head are
   `MAdel121/LFM3-Audio-2B-Full-Duplex`'s **non-commercial** research
   release. They are never in the APK, the AAR, the app's catalog, a
   download URL, or a fetch default. The user imports files they converted
   themselves, after reading and accepting the license on the import
   screen. The Talk entry says it is a research model.
3. **One model in memory.** A talk needs about 1.35 GB resident (4.2). The
   text session is unloaded before a talk opens, and no text model loads
   while a talk is open.
4. **Correctness is the engine's.** The app's tests check the wiring: that
   the app's `DuplexHost` gives the CLI's turn list for a file (the CLI is
   the engine's own oracle, itself checked against the reference), that
   events become the right turns, that files are identified correctly. The
   app never judges the model's choices (when it answers, what it says).
5. **Headphones or nothing** until echo cancellation exists (engine
   `plans/lfm3-duplex.md` 7). The model hears the speaker otherwise and
   answers itself.
6. **The live loop is the AAR's.** `Duplex.start()` owns `AudioRecord` and
   `AudioTrack`; the app does not open its own microphone during a talk.

## 4. The numbers that shape the design

### 4.1 The files (the tested build)

| Role | File | Bytes | SHA-256 |
| --- | --- | --- | --- |
| LM | `LFM3-Duplex-2B-Q4_0.gguf` | 982,029,792 | `2434eb9d51b7a7a7376ae8c91a176f87ef9c400688c56d5e43bcd1dd6a68da53` |
| mmproj (ear, depth decoder, codec) | `mmproj-LFM3-Duplex-Q8_0.gguf` | 303,811,840 | `7a28d1600ca81f21a8c414365d9e0c75efe066384088a265dc32a442b194530c` |
| sidecar | `duplex.json` | 25,943 | `afc8058901c1046f8a7e07fddeaedd3f2a70d6c0bfef550179184e4029c92f34` |
| ear head | `earhead.safetensors` | 1,428,604 | `58c242248438f95dd8562ec3ec2728aed595212c281f08f0c4817171c4565eb2` |

These are the files D6–D8 measured on the phone (`hostdata/lfm3-duplex/gguf`,
made by `tools/merge_lfm3_duplex.py`, `aether quantize` and
`tools/make_lfm3_duplex_sidecar.py`). The app ships this table as "the
tested build": a match says so; another conversion is allowed with a
warning, since its timing and drift were never measured. Other
quantizations are known to be slower: Q4_K_M runs at 0.53x real time on the
phone (D6) and must be refused or warned about loudly; the F32 mmproj
misses the budget once a talk passes about 2000 positions.

### 4.2 Memory

- LM 937 MiB and mmproj 290 MiB, memory-mapped.
- KV cache: 11 attention layers × 4 KV heads × 128 × 2 (K and V) = 11,264
  values per position: **22.5 KB per position in f16**, 92 MB at 4096, 185 MB
  at 8192 (twice that in f32).
- Total about **1.35 GB** at 4096 with f16, plus the step's scratch. Check
  `ActivityManager.MemoryInfo.availMem` before opening: refuse below 2 GB
  with a message.

### 4.3 Time

- One step is 80 ms. A step that runs late delays the model's speech
  (an underrun on the speaker) and the microphone's ring absorbs input
  (64 blocks, 5 s). At 6000 positions a speaking frame takes 72 ms on a cool
  phone: the budget holds with little margin, and a hot phone (D6: 1.2x end
  to end at 67 °C) is close to the edge.
- The context fills at about 25 rows a second: 4096 positions is about
  **2.7 minutes**, 8192 about 5.4. Past 6000 positions the speaking step
  approaches 80 ms, so 8192 is an option, not the default.
- **Screen off lowers the clock caps on this phone** (the engine's phone
  runs keep the screen awake for that reason). The Talk screen keeps the
  screen on while a talk runs; whether a talk survives the screen turning
  off is measured in T5, not assumed.
- Loading the files (`Duplex.open`) takes seconds and cannot be
  cancelled; it runs off the main thread with a progress state.

## 5. Engine work first (in `aether-infer`)

Each item is a small change here with its own test, like the app's E1–E6.

| # | Change | Shape | Why the app needs it |
| --- | --- | --- | --- |
| DE0 | Land the branch | REVIEW D of `plans/lfm3-duplex.md`, then merge `lfm3-duplex` into `main`. Commit the 16 KB page-size flags in `scripts/android-native.sh` (uncommitted today) first: `pin-engine.sh` builds from a commit, and Android 15+ devices may use 16 KB pages | The app pins reviewed `main` commits |
| DE1 | Why a talk ended | `Listener.onEnded(reason: EndReason, error: Throwable?)`, called once on the engine thread after `finish()`; `EndReason` = `CLOSED` (the model closed the turn), `CONTEXT` (full), `STOPPED` (`stop()`), `MIC_LOST` (the read failure of review fix 4), `FAILED` | Today the app can only poll `done()` and learn a failure at `stop()`. The screen must say why the talk ended, and the service must stop itself |
| DE2 | The microphone's audio | `Listener.onInput(samples: FloatArray)`: each 16 kHz block as the engine thread takes it, before `push` | A level meter, and recording the user's side of a talk (the AAR owns the `AudioRecord`, rule 3.6) |
| DE3 | Room left | `Duplex.positions` and `Duplex.contextLength` (C: `aether_duplex_positions`, `aether_duplex_context`), read at any time | The "time left" bar; today only `done()` says it is over |
| DE4 | Live timing | `Duplex.liveStats`: steps, late steps (> 80 ms of engine time), the longest step, microphone blocks dropped, speaker blocks dropped, speaker underruns | The "the phone is hot" notice, and the measurements of T5 |
| DE5 | Routing | `start(input: AudioDeviceInfo? = null, output: AudioDeviceInfo? = null)` passed to `setPreferredDevice`, and the output's `AudioAttributes` usage (default `USAGE_MEDIA`, as now) | Pin the talk to the headset the user chose; a Bluetooth headset otherwise picks its own route |

DE1–DE4 are Kotlin-only except DE3's two C calls; none changes the
engine's numbers, so the duplex goldens stay as they are. Each comes with a
JVM-free check on the phone in `DuplexLiveTest` (DE1: the reason after
`stop()`; DE2: blocks arrive at 16 kHz × 80 ms; DE3: positions grow by 2
or more per step; DE4: counts are sane after 8 s).

Then **pin**: `scripts/pin-engine.sh <main commit> "vulkan hexagon"` in the
app. The check: the AAR has `dev/aether/Duplex.class` and its keep rules,
and still **no duplex file** (`unzip -l`, as D8 checked).

## 6. The app's design

### 6.1 Pieces

```
core/duplex/DuplexFiles.kt     the four files: where they live, identify, verify, import, delete
core/duplex/DuplexHost.kt      the one owner of a dev.aether.Duplex; state machine; events → turns
core/duplex/TalkService.kt     foreground service, type microphone; wake lock; Stop action
core/duplex/AudioRoute.kt      headphone detection, unplug and focus loss
core/data/ (Room v4)           talks, talk_turns
ui/TalkScreen.kt, TalkViewModel.kt, TalkSetup.kt (import + license), TalkHistory.kt
```

`DuplexHost` lives in `AppContainer` next to `EngineHost`, so a talk
survives rotation and leaving the screen (with the service).

### 6.2 The files

- They live in **`filesDir/duplex/`**, a subfolder `ModelScanner` does not
  read (it is not recursive), so the LM and the mmproj never appear in the
  text-model picker. A developer option also reads
  `getExternalFilesDir(null)/duplex/` for `adb push`.
- **Import:** the system picker (`ACTION_OPEN_DOCUMENT`,
  `EXTRA_ALLOW_MULTIPLE`), copied in with progress and hashed while copying.
  Each file is identified by its **content**, not its name:
  - a GGUF whose `general.architecture` is `lfm3` and that has no `clip.*`
    keys: the LM (its `general.file_type` decides the Q4_0 / Q4_K_M
    message of 4.1);
  - a GGUF with `clip.has_gen_audio_encoder` true: the mmproj (one without
    it hears but cannot speak: refuse);
  - JSON with `prompt` and `silence`: the sidecar;
  - safetensors with `projection.components` and `blocks.0.conv.weight`:
    the ear head.
  The app's GGUF header reader already reads these keys; the sidecar check
  only needs to parse the JSON, since the engine validates it at `open`.
- **Verify:** the SHA-256 against 4.1. All four match: "tested build". A
  mismatch: "a different conversion; timing not measured", allowed. A
  missing piece: Talk shows the setup screen.
- **License gate:** before the first import, the screen shows what the
  release is and its non-commercial terms, with an "I understand" box; the
  acceptance is stored (DataStore) with its date. No accept, no import.
- **Delete:** a button on the setup screen; closes any talk first.

### 6.3 DuplexHost

```kotlin
class DuplexHost(private val engine: EngineHost, private val files: DuplexFiles) {
    val state: StateFlow<TalkState>   // NoFiles, Idle, Opening, Ready, Talking(live), Ended(reason, talk), Failed(msg)
    val live: StateFlow<LiveTalk>     // turns so far, the open turn's caption, mic level, positions/context, late steps

    suspend fun open(opts: TalkOptions)     // unload EngineHost first; memory check; Duplex.open on an IO thread
    fun start(route: AudioRoute)            // Duplex.start(); TalkService starts
    suspend fun stop()                      // Duplex.stop() off the main thread (it joins the engine thread)
    suspend fun close()                     // Duplex.close(); EngineHost may load again
}
```

- **Exclusive engine.** `EngineHost` gains `reserve(owner)` / `release()`:
  `reserve` unloads the text session and makes `load` fail with "Talk is
  using the engine" until `release`. The idle-unload timer and
  `onTrimMemory` leave a reserved engine alone (a talk is foreground
  work); `TRIM_MEMORY_RUNNING_CRITICAL` during a talk logs and keeps going.
- **One talk per `Duplex`.** The AAR's `Duplex` starts once (review fix);
  "Start again" closes it and opens a new one. Reopening costs the load
  time, so `Ready` is kept between talks only if the files did not change:
  the measured load time decides in T3 whether to reopen eagerly after a
  talk ends.
- **Events to turns** (on the engine thread, posted to the state flow):
  `onTurnStart` opens a turn; `onText` appends a token to the open turn and
  re-detokenizes its tokens for the caption (a turn has tens of tokens; the
  call is cheap, but throttle to one per 200 ms); `onTurnEnd` closes it and
  takes its final text; `onAudio` feeds only the output level meter (the
  AAR already plays it). A backchannel is a turn with no text, shown as a
  small "mm-hm" marker, not a bubble.
- **The listener never blocks.** It copies what it needs and posts;
  database writes happen on another dispatcher (the engine thread must
  return within the step).
- **Options** (`TalkOptions`): context 4096 (8192 offered with "about 5
  minutes, may stutter when hot"), f16 KV, cores `"0-7"` (D6 measured all
  eight; the text chat's `"2-7"` default does not apply), backchannels on,
  the sidecar's thresholds (no knobs on the first screen).

### 6.4 TalkService

- A foreground service with **`foregroundServiceType="microphone"`**,
  permissions `RECORD_AUDIO` and `FOREGROUND_SERVICE_MICROPHONE`. Android 14+
  starts a microphone service only while the app is visible and the
  permission is granted: start it from the Talk screen's Start, not later.
- A notification ("Talking with LFM3 Duplex", elapsed time, Stop) and a
  partial wake lock, released when the talk ends. It watches
  `DuplexHost.state` and stops itself on `Ended` / `Failed`, as
  `ReplyService` does.
- It is also what keeps the vendor freezer off the process (the D8 finding:
  iQOO's `freeze_fgapp` froze even a foreground test process without a
  visible activity; a foreground service exempts it, as `ReplyService`
  showed for text).

### 6.5 Audio route and interruptions

- `AudioManager.getDevices(GET_DEVICES_OUTPUTS)` and an
  `AudioDeviceCallback`: headphones are `TYPE_WIRED_HEADSET`,
  `TYPE_WIRED_HEADPHONES`, `TYPE_USB_HEADSET`, `TYPE_BLUETOOTH_A2DP`,
  `TYPE_BLE_HEADSET`. Start is enabled only with one present.
- **Unplugged mid-talk** (`ACTION_AUDIO_BECOMING_NOISY` or the callback):
  stop at once, reason "headphones removed" (the speaker would feed the
  model its own voice).
- **Audio focus:** request `AUDIOFOCUS_GAIN` for the talk; a loss (a phone
  call, another app) stops it, reason "interrupted". No ducking.
- **Bluetooth** is the risky route: an A2DP output with a
  `VOICE_COMMUNICATION` input may switch the headset to its SCO profile
  (low quality both ways) and adds 150–250 ms of output latency to every
  turn. Wired and USB are supported from T4; Bluetooth is enabled after T5
  measures it (DE5 pins the route).

### 6.6 The screen

- **Top:** the state in words and a ring: "Listening" (the ring follows
  the microphone level, DE2), "Speaking" (the output level), a small pulse
  for a murmur. Below it the time-left bar (DE3, as minutes and seconds
  estimated from the positions used per second so far).
- **Middle:** the model's turns as captions, newest at the bottom, the open
  one updating; murmurs as small markers. Times relative to the talk's
  start (`frame × 0.08 s`).
- **Bottom:** Start / Stop. Before Start: the headphone check and, the first
  time, the microphone permission prompt with a line on why.
- **End card:** why it ended (DE1: "you stopped", "the model ended the
  conversation", "the talk reached its length", "headphones removed",
  "interrupted by a call", "microphone lost", or the engine's error), the
  duration, and Start again.
- **Hot phone notice:** more than 5% late steps over the last 10 s (DE4):
  "The phone is warm; replies may stutter." Nothing automatic.
- **Developer option:** the raw readings (`onListening`: `p_start`, `p_bc`),
  as a small live plot, for tuning sessions only.
- `FLAG_KEEP_SCREEN_ON` while talking (4.3).

### 6.7 History (Room v4)

```
Talk(id, startedAt, endedAt, endReason, frames, contextLength, filesVerified, audioPath?)
TalkTurn(id, talkId, index, startFrame, endFrame?, backchannel, byItself, text)
```

- Migration 3 → 4 adds the two tables (`d0db9bb` is still at version 3);
  the app's migration tests cover it (`MigrationTestHelper`). If another
  change bumps the version first, take the next free number when T6 lands.
- **Recording is off by default.** When on, the talk is written as the CLI
  writes it (`docs/duplex.md`): a 24 kHz stereo WAV, the microphone on the
  left (DE2, resampled 16 → 24 kHz) and the model on the right, each turn's
  audio at its start frame. It is the user's voice: say so at the switch,
  keep files in `filesDir/talks/`, delete them with the talk.
- Talks are listed on the Talk screen (a History tab), not in Chats: a talk
  has no user text and cannot be continued.

## 7. Phases

Each step has a check. A phase ends at a review gate: push nothing; send
the commits back for review. Engine phases run in `aether-infer`, app
phases in `aether-chat`.

### T0. Engine: land and extend (aether-infer)

- [x] Commit the 16 KB page-size change in `scripts/android-native.sh`
      (`9411dae`). Check: `readelf -l` on both `.so` files shows 0x4000
      alignment on every LOAD segment.
- [x] Merge `lfm3-duplex` into `main` (`5953f5b`, 2026-12-03, local, not
      pushed). The merged tree is the branch's (it already held `main`'s
      Supra merges), so the duplex reference tests run on the branch hold
      for it. Checked on the merge: fmt; clippy on the host, on Android, and
      on Android with `vulkan hexagon`; the shared modules' tests (sampler
      8, quantize 13, `audio::` 20, `lfm3_audio` 19, all passing). Not run:
      `scripts/ci-local.sh --full`.
- [x] DE1–DE5 (5), in one commit: the C ABI's three calls checked on the
      host (`duplex.c` on q1: the D8 turn, `positions 294 of 8192`); the
      Kotlin compiled, its checks written into `DuplexLiveTest` and
      `DuplexTest`. **The phone run of those checks is still owed.**
- [x] `docs/duplex-app.md` and `docs/duplex.md` updated for DE1–DE5.
- [ ] **Open: the phone run** (2026-12-03, no phone on adb), for the
      evening's test session: `(cd android && ./gradlew
      :aether:assembleDebugAndroidTest)`, `scripts/duplex-android-test.sh
      --install` (`DuplexTest`: the D8 turn list plus DE3), and
      `DuplexLiveTest` with `RECORD_AUDIO` granted (DE1–DE4). The app's T1
      may start before it; a failure there is fixed on `main` and the app
      re-pins.
- **REVIEW T0** (folded into the evening's phone session).

### T1. App: the baseline (aether-chat)

- [x] The in-flight work (agent tools, web search, math text) landed at
      `d0db9bb`. Branch `talk` from it; delete the untracked
      `0.1.0-accd54d` pin folder (or commit it, if it is meant to stay).
- [ ] Pin the T0 engine (`scripts/pin-engine.sh <commit> "vulkan hexagon"`).
      Check: the text chat's instrumented tests pass on the new AAR
      (`scripts/phone-test.sh`); `ENGINE.md` names the commit.
- [ ] `PLAN.md`: audio moves from "Out" to a new milestone (M6: Talk) that
      points to this page; the license rule (3.2) goes into its ground
      rules.

### T2. App: the files

- [ ] `DuplexFiles`: the folder, identification (6.2), SHA-256 against
      4.1, delete. Check (JVM): identification on header-only fixtures cut
      from the four files (the GGUF headers checked against `gguf_dump
      --json`, as the app's 11.1 does), plus a text GGUF (refused as the LM:
      wrong architecture), an mmproj without the speech generator (refused),
      a truncated file, a non-GGUF.
- [ ] Setup screen: license text and acceptance, import with progress,
      the state of each file (missing / tested build / other build / bad).
- [ ] `ModelScanner` still finds no duplex file. Check (JVM): a
      `filesDir/duplex/` with the four files scans to nothing.
- [ ] Developer option: read `getExternalFilesDir/duplex/` for `adb push`.

### T3. App: DuplexHost and TalkService

- [ ] `EngineHost.reserve/release`, and the idle-unload and trim rules of
      6.3. Check (JVM): a load during a reservation fails with the message;
      the idle timer does not unload a reserved engine.
- [ ] `DuplexHost` with its state machine behind a small interface over
      `dev.aether.Duplex`, so the JVM tests use a fake. Check (JVM): the
      event-to-turn assembly (a reply with text, a murmur, a turn still open
      at the end, a murmur closing in the step a reply opens: the
      `bc-overlap` ordering), every `EndReason` reaching `Ended`, the
      caption throttle.
- [ ] Check (phone, instrumented): **`DuplexHostDeviceTest`** pushes
      `q1.wav` through `DuplexHost`'s file path (`push`/`finish`) with the
      4.1 files and asserts the CLI's turn list for the same files and
      options: frames 131, one turn 4.64–9.44 s, 60 frames, "The capital of
      Australia is Canberra. Anything else you'd like to know?"
      (`../Aether/results/lfm3-duplex/`, the D8 oracle `q1-cli.json`). That
      checks the app's wiring (options, file paths, the event assembly),
      not the model.
- [ ] `TalkService` (6.4) and the manifest entries. Check (phone):
      `TalkServiceDeviceTest` starts a talk with `RECORD_AUDIO` granted
      (`pm grant`), runs 8 s, stops; the service is gone, no thread of the
      AAR is alive, `liveStats` counts steps.
- [ ] Measure `Duplex.open` time and memory on the phone (cold and warm
      page cache); decide whether `Ready` is kept between talks.
- **REVIEW T3.**

### T4. App: the Talk screen

- [ ] Screen, view model, route checks (6.5, wired and USB), permission
      flow, end card, captions, level ring, time-left bar, keep-screen-on.
- [ ] Check (JVM, Compose screenshot tests as the app already has): each
      state (no files, ready without headphones, ready, listening,
      speaking, murmur, ended for each reason, failed).
- [ ] Check (by hand, phone, wired headphones): a three-question talk; a
      murmur while you speak at length; talking over the model (it should
      yield by its own reading, not ours); a silent minute; the end at the
      context's length.

### T5. App: life on a phone

- [ ] Interruptions: unplug mid-talk, an incoming call (focus loss),
      another app taking audio, permission revoked in settings while
      talking, the app swiped away (the service ends the talk cleanly).
- [ ] **Measure** (cool phone, then after 10 minutes of talks; temperature
      and clock caps recorded as the engine's phone scripts do): real-time
      factor, late steps, underruns, microphone drops, battery per minute.
      Compare with D6's 1.2–1.8x. Record in the app's `docs/` and the raw
      runs in `../Aether/results/lfm3-duplex/`.
- [ ] **Screen off:** run a talk with the screen locked (service on). If
      the clock caps break the budget (late steps > 5%), keep the screen on
      and say so in the notification; do not pretend otherwise.
- [ ] **Bluetooth:** a headset over A2DP; measure the turn latency and
      whether the input switches to SCO. Enable it only if it holds up,
      with DE5 pinning the route.
- [ ] 8192 context: a 5-minute talk; late steps past 6000 positions. Keep
      the option only if the hot-phone run stays under 5% late.
- **REVIEW T5.**

### T6. App: history

- [ ] Room v4 (6.7) with its migration test; the History tab; delete.
- [ ] Recording (off by default) through DE2; the WAV layout of the CLI's.
      Check (JVM): the two-sided writer places a turn at `start × 1920`
      samples, as the CLI's test does.

### T7. App: a build to keep

- [ ] R8 release build: the AAR's keep rules cover `Duplex`, its listener
      and the JNI callback (`onDuplexEvent`); a release talk works.
- [ ] `docs/manual-checks.md`: a Talk section (T4 and T5's hand checks).
- [ ] README: the Talk screen, the files to import, the license, the
      headphone rule.
- **REVIEW T7.**

## 8. Testing summary

| Where | What | Oracle |
| --- | --- | --- |
| JVM | file identification, SHA table, scanner exclusion | `gguf_dump --json` for the headers; the 4.1 table |
| JVM | event → turn assembly, end reasons, caption throttle, state machine | hand-written event sequences of the shapes the engine emits (the engine's own tests fix those shapes) |
| JVM | engine reservation | — |
| JVM | Room migration 3 → 4 | `MigrationTestHelper` |
| Phone | `DuplexHostDeviceTest`: q1 through the app | the engine CLI's turn list on the phone (D8) |
| Phone | `TalkServiceDeviceTest`: the live loop through the service | runs and ends cleanly |
| By hand | talks, interruptions, routes, heat, screen off | `docs/manual-checks.md` |

`scripts/phone-test.sh` takes the shared phone lock (`/tmp/aether-phone.lock`)
and prints the SoC temperature, as for the text tests. The duplex files for
the device tests are pushed once to the **test** app's directory, never the
main app's (a test install must not touch the user's imported files).

## 9. Risks

- **Heat.** The budget is met with margin on a cool phone and narrowly on
  a hot one; long sessions will stutter before they fail. The hot-phone
  notice (6.6) and T5's numbers are the answer, not a lower quality mode
  (there is none that fits: Q4_K_M is slower).
- **Screen off** may break the budget (4.3). The fallback is the screen on.
- **Bluetooth** routing and latency (6.5).
- **The vendor freezer** on other phones: the service is the known cure on
  this one; other vendors are untested.
- **Memory pressure** on phones with less RAM: the 2 GB check refuses
  rather than gets killed mid-talk.
- **Quantization drift.** The Q8_0 mmproj and Q4_0 LM change the model's
  audio and, near the bars, its decisions (D6: q1 gave 60 frames against
  63). The app runs the measured build; it does not tune thresholds.
- **The license** if the files ever reached a public build. Rule 3.2 and
  T2's import-only design keep them out; review T7 checks the APK.

## 10. Not in this plan

- Transcribing the user (Whisper is in the engine; running it beside the
  duplex model would need its own budget and memory measurement).
- Speaker mode with echo cancellation (`AcousticEchoCanceler` on the
  `VOICE_COMMUNICATION` source): the engine plan's "later".
- Choosing the device in the app: `Duplex.open` defaults to the GPU where it
  opens, else the CPU (`Duplex.Device`; engine plan L8), and the app keeps
  that default.
- Continuing a talk after it ends (the KV only grows; a rollover past the
  context is engine work not planned).
- Downloading the files from anywhere.
- Tuning the bars, or a "barge-in" of the app's own.

## 11. Decisions for seshu (defaults in bold, used until decided)

1. Entry point: **a Talk item in the drawer**, or a microphone button in
   the chat composer that switches to the Talk screen.
2. Without headphones: **Start disabled**, or allowed after a warning
   (the model will hear itself).
3. Context: **4096 (about 2.7 minutes)**, with 8192 as an option if T5
   keeps it.
4. Recording a talk's audio: **off by default**, per talk or a setting.
5. Talk history: **a tab on the Talk screen**, or mixed into Chats.
6. Backchannels: **on** (the reference's champion), with an off switch in
   the Talk settings.
7. Files that are not the tested build: **allowed with a warning**, or
   refused.
8. Whether T5's measurements go to `../Aether/results/` with the engine's,
   or only to the app's `docs/` (the app's `PLAN.md` decision 6 asks the
   same for text).
