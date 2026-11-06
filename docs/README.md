# Aether docs

- [Getting started](getting-started.md): build, fetch a model, run the CLI, call the library from Rust.
- [Backends](backends.md): CPU, Adreno GPU (Vulkan), Hexagon DSP; what each needs and which phones they run on.
- [Architecture](architecture.md): how a request goes from `Model::load` to a kernel, and where each part lives.
- [C API](c-api.md): `libaether.so` and `aether.h`, for apps and bindings.
- [Benchmarks](benchmarks.md): the measured numbers, how they were taken, and where the raw data is.
- [Releasing](releasing.md): the checklist for a release: the phone checks, the tag, the draft release, `cargo publish`.

How the engine was built, concept by concept with the measurements, is the
learning site: <https://seshuthota.github.io/Aether/>.
