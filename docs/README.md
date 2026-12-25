# Aether docs

- [Getting started](getting-started.md): build, fetch a model, run the CLI, call the library from Rust.
- [Moving from llama.cpp](llama-cpp-migration.md): the `aether run` / `bench` / `perplexity` / `quantize` / `imatrix` commands with llama.cpp's flags, side by side with llama.cpp's, and where the engines differ.
- [`aether serve`](serve.md): the OpenAI-compatible server (`llama-server`'s endpoints and flags), its slots and what it does not do yet.
- [Decision models](decision.md): typed answers (choice, score, yes/no) with calibrated probabilities from one forward pass: `aether decide`, `POST /v1/decide`, `Session::decide`, `aether_decide`.
- [Images in chat](vision.md): LFM3-VL: pictures in a conversation's user messages, `aether run --image`, `Session::chat`, `aether_chat_vision`, `image_url` in `aether serve`.
- [Tool calls](tools.md): functions the model may call (LFM3, Qwen2.5, Qwen3, Qwen3.5, Dory2, Llama 3.2, Gemma 4): `GenerateOptions::tools`, `aether_chat_json`, `tools` in `aether serve`.
- [Speech to text](speech.md): Whisper (tiny, base, small): `aether transcribe`, `Transcriber`, long audio with timestamps.
- [Text to speech](text-to-speech.md): Qwen3-TTS (nine voices, ten languages, streamed audio): `aether speak`, `Synthesizer`, `POST /v1/audio/speech`.
- [Full-duplex voice chat](duplex.md): LFM3-Audio-2B-Full-Duplex (listens, answers in speech, murmurs): `aether duplex`, `DuplexSession`, and the non-commercial license that keeps its weights out of releases.
  - [The Talk screen's handover](duplex-app.md) and [the plan to integrate it into Aether Chat](aether-chat-duplex.md).
- [Backends](backends.md): CPU, Adreno GPU (Vulkan), Hexagon DSP; what each needs and which phones they run on.
- [Architecture](architecture.md): how a request goes from `Model::load` to a kernel, and where each part lives.
- [C API](c-api.md): `libaether.so` and `aether.h`, for apps and bindings.
- [Benchmarks](benchmarks.md): the measured numbers, the method for rerunning the comparison with llama.cpp (`bench/compare.sh`), and where the raw data is.
- [Releasing](releasing.md): the checklist for a release: the phone checks, the tag, the draft release, `cargo publish`.

How the engine was built, concept by concept with the measurements, is the
learning site: <https://seshuthota.github.io/Aether/>.
