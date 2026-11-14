# Releasing

A release is a tag, a draft GitHub release built by
`.github/workflows/release.yml`, and `cargo publish` by hand. The GitHub workflows (CI and Release) are
disabled on the repository to save runner costs: enable Release
(`gh workflow enable Release`, and CI, which it calls) for the tag, or
build the release by hand. CI has no phone, so the phone checks come first and are run on the device.

## 1. Before the tag: the phone

On the phone (iQOO 13 over adb), each run cooled first and its conditions
recorded. The raw numbers go to the learning repository's `results/`.

- **The test suite:** `cargo test --release --target aarch64-linux-android`
  with `--features vulkan,hexagon`.
- **Every backend from the workspace build:** perplexity on the CPU
  (`aether --ppl`), the GPU (`vk_ppl`) and the DSP (`dsp_ppl`), equal to the
  last published numbers for the same model and chunks.
- **The app and the AAR on the phone:** `scripts/android-native.sh`, then
  `(cd android && ./gradlew installDebug)`; one reply on the CPU, the GPU
  and the DSP. Also the AAR the release workflow builds (`vulkan` only):
  CPU and GPU reply, DSP returns its "unsupported" error.
- **The release's numbers:** `scripts/backends-bench.sh` (and
  `scripts/plan-checks.sh OUT bench` for llama-bench on the same files) for
  the table in `CHANGELOG.md` and the README. Where llama.cpp is faster,
  the table says so.
- **The downloads run:** the `android-arm64` tarball's `aether` from
  `/data/local/tmp`, and in Termux if it is installed.

## 2. Before the tag: the PC and the text

- `cargo test` (the full suite with `--test-threads=1`), `cargo fmt --all
  --check`, `cargo clippy --workspace --all-targets -- -D warnings`, on the
  host and with `--target aarch64-linux-android`.
- `cargo publish --dry-run -p aether-infer`.
- The README's quick start in a clean container (no `testdata/`, no
  Android SDK, no Hexagon SDK), from a fresh clone.
- README and CHANGELOG claims against `results/`: every number has a run
  behind it, every "verified" a check.
- The license files (`LICENSE-MIT`, `LICENSE-APACHE`, `LICENSE-UNICODE`,
  also in `crates/aether/`), and no model files, SDK files or goldens in
  the tree or the package (`cargo package -p aether-infer --list`).
- `CHANGELOG.md`: the section `## <version> (<date>)`, with the measured
  table. Its body becomes the release notes.
- The version in the root `Cargo.toml` (`[workspace.package]`).

## 3. The tag

```
git tag -a v0.1.0 -m "Aether 0.1.0"
git push origin v0.1.0
```

`release.yml` checks that the tag names the workspace version and that
`CHANGELOG.md` has its section, runs CI and `cargo publish --dry-run`,
builds `aether-<version>-{android-arm64,linux-arm64,linux-x86_64}.tar.gz`
(CLI, `libaether.so`, `aether.h`, built with `vulkan`) and
`aether-<version>-android-arm64.aar`, and writes `SHA256SUMS` and a build
provenance attestation. It opens the release as a **draft**.

## 4. After the workflow

- Download the draft's files, `sha256sum -c SHA256SUMS`, run the
  `android-arm64` tarball on the phone and the `linux-x86_64` one in a
  clean container.
- Publish the draft on GitHub.
- `cargo publish -p aether-infer` (needs a crates.io token; once
  published, a version cannot be replaced, only yanked).
- Link the release from the learning repository's README and site.

## Not built by the workflow

- **`hexagon`:** needs the Hexagon SDK, and shipping a prebuilt
  `libaether_dsp.so` waits for a read of the SDK's redistribution terms.
  Users build it with their own SDK (`docs/backends.md`).
- **macOS:** not until the Apple Silicon build is checked on a Mac.
- **The CLI on crates.io:** `aether-cli` is `publish = false` for now.
