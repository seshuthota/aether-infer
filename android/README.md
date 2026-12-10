# Aether on Android

Two Gradle modules:

- **`aether/`, the library (an AAR):** the Kotlin class `dev.aether.Aether`
  (open on the CPU, the GPU or the DSP, generate or chat (multi-turn) with a streaming callback,
  prompt lookup; with `openVision`, chat about pictures: `Aether.Message(role, text,
  listOf(Aether.Image.of(bitmap)))` with LFM3-VL, see `docs/vision.md`; with `openAudio`, LFM3-Audio:
  clips in messages (`audio = listOf(Aether.Audio(samples))`), `chatSpeech` for a reply in text
  and speech, `Transcriber.fromSession` and `Synthesizer.fromSession` on the same weights, see
  `docs/speech.md`; with `openExperts`, a mixture-of-experts model larger than
  the phone's memory, its experts read from flash through a cache of
  `expertCacheMb`, see "Mixture-of-experts models" below), `Utf8Stream` for
  pieces that end inside a character, the
  JNI shim, and `libaether.so`. An app depends on the module, or on the AAR
  it builds (`aether/build/outputs/aar/aether-release.aar`).
- **`app/`, a sample chat app on it:** pick a `.gguf` model, type a prompt,
  watch the reply stream in with prefill and decode speeds.

```
Kotlin (MainActivity)                          app/
  │  Aether.open(...).generate(...)
  ▼
dev.aether.Aether  (Aether.kt)                 aether/  (the AAR)
  │  external fun nativeGenerate(...)          JNI
  ▼
libaether_jni.so   src/main/cpp/aether_jni.c   byte[] ⇄ char*, callbacks
  │  aether_generate(...)                      C ABI, crates/aether-capi/include/aether.h
  ▼
libaether.so       the Rust engine (crates/aether-capi)
```

## Build and install

From the repository root (needs the NDK linker set in `.cargo/config.toml`
and `sdk.dir` in `android/local.properties`):

```
scripts/android-native.sh                    # engine + JNI shim → aether/src/main/jniLibs/
(cd android && ./gradlew :aether:assembleRelease)   # the AAR alone
(cd android && ./gradlew installDebug)       # build the APK, install over adb
```

`FEATURES=vulkan scripts/android-native.sh` builds without the DSP (no
Hexagon SDK needed).

## Put a model on the phone

The app lists `.gguf` files in its own folders. The simplest is shared
storage, which `adb` can write directly (start the app once first so the
folder exists):

```
adb push qwen2.5-0.5b-instruct-q4_0.gguf /sdcard/Android/data/dev.aether.chat/files/
adb push LFM3-1.7B-Q4_K_M.gguf /sdcard/Android/data/dev.aether.chat/files/   # ~1.1 GB
```

Reading through shared storage goes through Android's FUSE layer. To keep
the model in the app's internal storage instead (the debug build allows
`run-as`):

```
adb push model.gguf /data/local/tmp/model.gguf
adb shell "cat /data/local/tmp/model.gguf | run-as dev.aether.chat sh -c 'cat > files/model.gguf'"
```

## Settings on screen

- **cores**: CPU list the engine spreads over, one thread each. `2-7` was
  fastest for Qwen2.5-0.5B Q4_0 decode on the iQOO 13 (`results/phase-7.md`).
- **chat**: a conversation in the model's chat template (instruct models),
  through `Aether.chat`: each message is added to it and the whole
  conversation is sent, so the engine reuses the cache of the turns before
  ("reused" under the reply). The oldest turns are dropped when it no
  longer fits; **New** starts another. Unchecked, each prompt is plain text
  continued by `generate`.
- **CPU / GPU / DSP**: where the model runs. GPU decodes on the GPU
  (Vulkan) and runs the prompt on the CPU cores; DSP runs everything on the
  Hexagon DSP (a `--pure` Q4_0 model only; its code is written to the app's
  files directory and loaded from there). Changing it reloads the model.

Sampling is temperature 0.7, top-p 0.9; replies stop at 512 tokens or the
model's end token; **Stop** ends generation early.

## Mixture-of-experts models

MiniCPM5-15B-A2.5B (Q4_K_M, 9.1 GB) does not fit beside the rest of a
phone's memory, but each token uses only 16 of a layer's 160 experts.
`Aether.openExperts` keeps the rest of the model mapped and reads experts
from flash into a cache of `expertCacheMb` megabytes (at least ~1 GB; 2000
is a good start on a 16 GB phone). Reads go faster from an *expert pack*, the
same bytes laid out one read per expert, written once from the model:

```kotlin
Aether.packExperts(model, pack)                 // once; ~8.2 GB more flash, minutes
Aether.openExperts(model, "2-7", 2048, 2000, pack).use { s ->
    s.setThinking(false)
    s.chat(messages, 0.7f, 0.9f, 512, 1) { piece -> /* ... */; true }
    val st = s.expertCacheStats()               // hits, misses, bytesRead, waitMs, ...
}
```

A pack belongs to one model file: one written from another file (or a cut
one) is refused with an `AetherException`. Without a pack the experts are
read from the model file itself; the output is the same. On the iQOO 13 at
2 GB: ~12 tokens/s decode from the pack (~10 without), prompt ~60 tokens/s.
The instrumented test `MoeExpertsTest` checks both routes on the phone.
`openExperts(..., expertPredictor = path)` adds OpenBMB's trained expert
predictor (`MiniCPM5-15B-A2_5B-expert_prefetch_predictor.safetensors`, 35 MB,
from `openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF`) to choose what is read
ahead: same output, fewer reads and waits.
