#!/usr/bin/env bash
# The checks .github/workflows/ci.yml ran on GitHub, run on this machine
# instead (GitHub's runners cost money; the workflows are disabled on the
# repository, 2026-11-14).
#
#   scripts/ci-local.sh                 fmt, clippy (host, library alone, Android), MSRV, the small tests
#   scripts/ci-local.sh --changed [BASE] the default, then the model tests of what this branch changed
#                                       against BASE (default: its merge base with origin/main); a shared
#                                       file (session, transformer, CPU kernels, Cargo.toml) runs --full
#   scripts/ci-local.sh --full          the same, the tests with every model in testdata/ (about an hour)
#   scripts/ci-local.sh --quick         fmt and clippy only (what the pre-push hook runs)
#   scripts/ci-local.sh --docker        also build the server's Docker image and run --help
#   scripts/ci-local.sh --install-hook  make `git push` run --quick first (skip once: git push --no-verify)
#
# By default the tests see testdata/ without its models (testdata/models
# except stories15M, testdata/gguf) and without hostdata/: the scope GitHub's
# CI had, minutes instead of an hour. A test whose model is missing prints
# SKIP; the goldens CI fetched on a fresh clone (stories15M, kernels, unicode)
# must be present, and a missing one fails. --full runs every model one test
# at a time (PC memory: CLAUDE.md); run it before merging a branch that
# changed shared code, and --changed for the rest. Both also run the GPU
# tests (model::gpu, kernels::vulkan) with the vulkan feature, which the
# workspace's default build leaves out; the DSP's tests need the phone and
# are not run here.
set -euo pipefail
cd "$(dirname "$0")/.."

quick=0 docker=0 full=0 changed=0 base=
for a in "$@"; do
    case "$a" in
        --quick) quick=1 ;;
        --full) full=1 ;;
        --changed) changed=1 ;;
        --docker) docker=1 ;;
        --install-hook)
            hooks=$(git rev-parse --git-common-dir)/hooks
            printf '#!/bin/sh\n# Installed by scripts/ci-local.sh --install-hook.\nexec "$(git rev-parse --show-toplevel)/scripts/ci-local.sh" --quick\n' > "$hooks/pre-push"
            chmod +x "$hooks/pre-push"
            echo "pre-push hook installed in $hooks"
            exit 0
            ;;
        -*) sed -n '2,25p' "$0"; exit 2 ;;
        *)
            if [ "$changed" = 1 ] && [ -z "$base" ]; then base=$a; else sed -n '2,25p' "$0"; exit 2; fi
            ;;
    esac
done

# --changed: the library's test filters (CPU and GPU) for the changed files,
# or full=1 when a file every model goes through changed.
cpu_filters=() gpu_filters=() packages=()
changed_files() {
    local b=${base:-$(git merge-base origin/main HEAD)}
    { git diff --name-only "$b"; git ls-files --others --exclude-standard; } | sort -u
}
map_changed() {
    local f m
    while read -r f; do
        case "$f" in
            docs/* | plans/* | *.md | android/* | tools/* | scripts/* | .github/* | Dockerfile | LICENSE* | graphify-out/*) ;;
            crates/aether/src/model/gpu.rs | crates/aether/src/model/gpu/* | crates/aether/src/kernels/vulkan.rs | crates/aether/shaders/*)
                gpu_filters+=(model::gpu kernels::vulkan) ;;
            crates/aether/src/model/dsp.rs | crates/aether/src/model/dsp/* | crates/aether/src/kernels/hexagon.rs | crates/aether/dsp/*)
                echo "note: $f is DSP code; its tests need the phone" ;;
            crates/aether/src/model/codec12hz.rs) cpu_filters+=(model::codec12hz model::qwen3tts) ;;
            crates/aether/src/model/hf.rs | crates/aether/src/model/whisper.rs | crates/aether/src/model/moonshine.rs | \
                crates/aether/src/model/qwen3tts.rs | crates/aether/src/model/lfm3_audio.rs | crates/aether/src/model/llama2c.rs | \
                crates/aether/src/model/vision.rs | crates/aether/src/model/vision_lfm3.rs)
                m=${f##*/}; cpu_filters+=("model::${m%.rs}") ;;
            crates/aether/src/tokenizer/*) cpu_filters+=(tokenizer::) ;;
            crates/aether/src/format/*) cpu_filters+=(format::) ;;
            crates/aether/src/audio.rs) cpu_filters+=(audio:: model::whisper model::moonshine model::lfm3_audio) ;;
            crates/aether/src/image.rs | crates/aether/src/decision.rs) m=${f##*/}; cpu_filters+=("${m%.rs}::" model::vision) ;;
            crates/aether/src/bench.rs | crates/aether/src/membench.rs | crates/aether/src/monitor.rs | crates/aether/src/sys/*)
                m=${f#crates/aether/src/}; m=${m%%/*}; cpu_filters+=("${m%.rs}::") ;;
            crates/aether-cli/*) packages+=(aether-cli) ;;
            crates/aether-capi/*) packages+=(aether-capi) ;;
            bench/*) packages+=(aether-bench) ;;
            # Everything else (session, api, eval, chat, weight, tensor,
            # quant, pool, the CPU kernels, the shared model code, Cargo.toml,
            # build.rs, a new file nothing maps yet): every model.
            *) echo "full: $f is shared code"; full=1 ;;
        esac
    done
}
if [ "$changed" = 1 ]; then
    map_changed < <(changed_files)
fi

step() { printf '\n== %s\n' "$*"; }
failed=()
run() {
    step "$*"
    "$@" || failed+=("$*")
}

run cargo fmt --all --check
run cargo clippy -p aether-infer --all-targets -- -D warnings
run cargo clippy --workspace --all-targets -- -D warnings
run cargo clippy -p aether-cli --all-targets --features live -- -D warnings
run cargo clippy --workspace --target aarch64-linux-android --all-targets -- -D warnings

if [ "$quick" = 0 ]; then
    # The workspace's rust-version (Cargo.toml).
    msrv=$(sed -n 's/^rust-version *= *"\(.*\)"/\1/p' Cargo.toml | head -1)
    if rustup toolchain list | grep -q "^$msrv"; then
        run cargo "+$msrv" check -p aether-infer --all-targets
        run cargo "+$msrv" check -p aether-infer --all-targets --target aarch64-linux-android
    else
        step "MSRV $msrv: skipped (rustup toolchain install $msrv --target aarch64-linux-android)"
    fi

    goldens=models/stories15M,stories15M,kernels,unicode
    if [ "$full" = 1 ]; then
        step "tests, every model"
        AETHER_REQUIRED_GOLDENS=$goldens cargo test --release --workspace -- --test-threads=1 || failed+=("cargo test --full")
        gpu_filters=(model::gpu kernels::vulkan)
    else
        # testdata/ by links, without the models: AETHER_TESTDATA points the
        # tests there, and also hides hostdata/ from them.
        small=target/ci-small-testdata
        rm -rf "$small"
        mkdir -p "$small/models"
        for d in testdata/*; do
            case "${d##*/}" in models | gguf) ;; *) ln -s "$PWD/$d" "$small/" ;; esac
        done
        ln -s "$PWD/testdata/models/stories15M" "$small/models/"
        step "tests, small models (--full for every model)"
        AETHER_TESTDATA="$PWD/$small" AETHER_REQUIRED_GOLDENS=models/stories15M,stories15M,kernels,unicode \
            cargo test --release --workspace || failed+=("cargo test")
        if [ "$changed" = 1 ]; then
            if [ ${#cpu_filters[@]} -gt 0 ]; then
                mapfile -t cpu_filters < <(printf '%s\n' "${cpu_filters[@]}" | sort -u)
                step "tests, every model, for the changes: ${cpu_filters[*]}"
                AETHER_REQUIRED_GOLDENS=$goldens cargo test --release -p aether-infer --lib -- --test-threads=1 "${cpu_filters[@]}" ||
                    failed+=("cargo test ${cpu_filters[*]}")
            fi
            if [ ${#packages[@]} -gt 0 ]; then
                mapfile -t packages < <(printf '%s\n' "${packages[@]}" | sort -u)
                for p in "${packages[@]}"; do
                    step "tests, every model, package $p"
                    AETHER_REQUIRED_GOLDENS=$goldens cargo test --release -p "$p" -- --test-threads=1 || failed+=("cargo test -p $p")
                done
            fi
            [ ${#cpu_filters[@]} -gt 0 ] || [ ${#packages[@]} -gt 0 ] || [ ${#gpu_filters[@]} -gt 0 ] ||
                step "no model tests for these changes (docs, plans, scripts)"
        fi
    fi
    # The GPU's tests: the workspace's default build has no vulkan feature.
    if [ ${#gpu_filters[@]} -gt 0 ]; then
        mapfile -t gpu_filters < <(printf '%s\n' "${gpu_filters[@]}" | sort -u)
        step "GPU tests (vulkan): ${gpu_filters[*]}"
        AETHER_REQUIRED_GOLDENS=$goldens cargo test --release -p aether-infer --features vulkan --lib -- --test-threads=1 "${gpu_filters[@]}" ||
            failed+=("cargo test --features vulkan ${gpu_filters[*]}")
    fi
fi

if [ "$docker" = 1 ]; then
    run docker build -t aether:ci .
    run docker run --rm aether:ci --help
fi

if [ ${#failed[@]} -gt 0 ]; then
    printf '\nFAILED:\n'
    printf '  %s\n' "${failed[@]}"
    exit 1
fi
printf '\nall checks passed\n'
