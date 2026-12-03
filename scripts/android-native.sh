#!/usr/bin/env bash
# Builds the engine as a shared library for the phone and the JNI shim that
# exposes it to Kotlin, into the Android library's
# android/aether/src/main/jniLibs/arm64-v8a/ (the AAR and the app take them from there).
# Uses the NDK clang named as the linker in .cargo/config.toml.
set -euo pipefail
cd "$(dirname "$0")/.."

cc=$(sed -n 's/^linker *= *"\(.*\)"/\1/p' .cargo/config.toml | head -1)
[ -x "$cc" ] || { echo "NDK clang not found (linker in .cargo/config.toml): $cc" >&2; exit 1; }
strip="$(dirname "$cc")/llvm-strip"
out=android/aether/src/main/jniLibs/arm64-v8a
mkdir -p "$out"

# With the GPU path (Vulkan; `aether_open_gpu`) and the DSP's (Hexagon;
# `aether_open_dsp`, needs the Hexagon SDK, see build.rs). FEATURES=vulkan
# builds without the DSP.
# Android 15+ devices may use 16 KB pages. NDK 27 still links 4 KB by
# default, so ask lld for 16 KB-aligned LOAD segments here as well as for
# the JNI shim below.
export RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,-z,common-page-size=16384"
cargo build --release --target aarch64-linux-android -p aether-capi --features "${FEATURES:-vulkan hexagon}"
lib=target/aarch64-linux-android/release
# The release profile keeps debug symbols for simpleperf; the APK doesn't need them.
"$strip" --strip-debug -o "$out/libaether.so" "$lib/libaether.so"
"$cc" -shared -fPIC -O2 -Wall -Wextra -Werror -Icrates/aether-capi/include -Wl,-z,max-page-size=16384 \
    android/aether/src/main/cpp/aether_jni.c -L"$out" -laether -o "$out/libaether_jni.so"
ls -l "$out"
