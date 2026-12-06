# Handover: the Talk screen for Aether Chat

D9 of `plans/lfm3-duplex.md` is the app's work, not the engine's: this page
hands the `Duplex` API over with what a "Talk" screen needs. The plan for
building that screen, and the engine asks it needs first, is
[aether-chat-duplex.md](aether-chat-duplex.md). The app lives
in `../aether-chat`; it is text chat today, and its own plan decides when a
voice screen lands there. The engine side (D5-D8) is done and in the AAR of
the engine commit D8 landed on (`370c0bd` or later).

## What the screen is

- A **Talk** entry, separate from the text chat: **no push-to-talk**. One
  toggle starts a duplex conversation; the microphone listens continuously
  and the model answers, murmurs and stops by itself while it does.
- **Headphones only.** There is no echo cancellation: with the speaker, the
  model hears its own voice and answers itself. Say so on the screen until
  an output route reports headphones (`AudioManager`).
- The model's speech plays as it is made (the engine's `start()` does the
  playing); the turn's text appears under the conversation, decoded at its
  end. A backchannel ("mm-hm") is not a turn and has no text.
- A stop button ends the conversation and keeps it: the WAV isn't stored by
  the engine, so the screen must record what it shows if it wants history.

## The files

The app loads the user's own files; none of them may be in the APK/AAR, in
a fetch default, or in the model list's downloads:

| file | what |
| --- | --- |
| `LFM3-Duplex-2B-Q4_0.gguf` | the merged LM (982 MB); Q4_0 with the Q8_0 mmproj and the f16 KV cache is D6's real-time configuration |
| `mmproj-LFM3-Duplex-Q8_0.gguf` | the audio mmproj (ear, depth decoder, codec; 304 MB) |
| `duplex.json` | the reference's sidecar (prompt, thresholds, clips) |
| `earhead.safetensors` | the ear head's weights, next to the sidecar |

They are `MAdel121/LFM3-Audio-2B-Full-Duplex`'s **non-commercial** release
(the adapter, the ear head and the backchannel clips; see
`aether-infer/docs/duplex.md`). A picker entry that offers to download them
would be a license problem: side-load through the app's file import, with
the license shown and accepted, is the safe shape. The f32 mmproj and KV
are the reference-faithful configuration, not the real-time one.

## The API (Kotlin, `dev.aether.Duplex` in the AAR)

```kotlin
val duplex = Duplex.open(
    model = modelGguf.path,
    mmproj = mmprojGguf.path,
    sidecar = sidecarJson.path,
    cores = "0-7",          // the phone's 8 cores; "" is one unpinned thread
    context = 4096,         // about 2.7 minutes; more costs KV memory
    kvCache = Duplex.KvCache.F16,
    device = Duplex.Device.AUTO,  // the GPU where it opens, else the CPU (cores and kvCache are the CPU's)
)
duplex.listener = object : Duplex.Listener {
    override fun onListening(frame: Int, pStart: Float, pAudioStart: Float, pBc: Float, started: Boolean, backchannel: Boolean) {}
    override fun onText(token: Int) { /* collect the open turn's tokens */ }
    override fun onTurnStart(frame: Int, backchannel: Boolean) { /* a bubble */ }
    override fun onTurnEnd(start: Int, end: Int?, backchannel: Boolean, byItself: Boolean, r: Float) {
        /* the turn's text: duplex.detokenize(tokens) */
    }
    override fun onAudio(samples: FloatArray) { /* levels only; start() already plays it */ }
    override fun onInput(samples: FloatArray) { /* the microphone's 80 ms block: a level, a recording */ }
    override fun onEnded(reason: Duplex.EndReason, error: Throwable?) {
        /* CLOSED, CONTEXT, STOPPED, MIC_LOST or FAILED: the end card; stop the service */
    }
}
duplex.start(input = headsetMic, output = headset)   // both optional: setPreferredDevice
/* duplex.positions / duplex.contextLength: the time left; duplex.liveStats: late steps, drops */
/* ... */
duplex.stop()
duplex.close()
```

- `open` loads the model: a background thread (seconds, GBs of memory), a
  progress state in the UI, and a close when the screen goes away for good.
- `start()` needs `RECORD_AUDIO` granted at run time; it throws
  `IllegalStateException` if the phone has no 16 kHz input or 24 kHz
  output. Put the screen's conversation in a foreground service like
  `ReplyService` if it must survive the screen turning off (the vendor
  freezer stops background work otherwise).
- Events arrive on the engine thread; keep the listener non-blocking,
  detokenize at `onTurnEnd` (not per token), and drive Compose state by
  posting to the main thread.
- `stop()` rethrows a failure from one of its threads. `onEnded` says once
  why a started conversation ended (the model closed it, the context
  filled, `stop()`, the microphone failed, or a failure); the screen shows
  it, and calls `stop()`/`close()` from its own thread, not from the
  listener.
- `push`/`finish` are the file path (an instrumented test, a "read a clip"
  demo); `start`/`stop` are the microphone. Do not mix them on one handle.

## What is not settled (the app's calls)

- Turn-taking bars: use the sidecar's (the reference's champion) and expose
  nothing on the first screen. `onListening` has the readings if a debug
  panel is wanted.
- Barge-in: none. The model keeps speaking until its stop reading; the
  screen shouldn't add its own.
- The conversation's length: one session, `-c` 4096 by default; at about
  25 rows a second that is ~2.7 minutes. Then `done()` turns true and the
  live loop finishes the conversation cleanly (the tail plays, the open
  turn closes), so the screen needs a "start a new conversation" path: a
  `Duplex` starts once.
- Thermals and battery: a long talk throttles; D6 measured 33-57 ms
  listening and 45-72 ms speaking with the real-time configuration on a
  cool iQOO 13, and 1.2-1.8x end to end depending on temperature.
- History: the engine keeps no WAV or transcript. Either record/keep them
  in the app, or show the conversation only.
