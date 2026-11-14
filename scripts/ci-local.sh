#!/usr/bin/env bash
# The checks .github/workflows/ci.yml ran on GitHub, run on this machine
# instead (GitHub's runners cost money; the workflows are disabled on the
# repository, 2026-11-14).
#
#   scripts/ci-local.sh                 fmt, clippy (host, library alone, Android), MSRV, the small tests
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
# at a time (PC memory: CLAUDE.md); run it before merging model work.
set -euo pipefail
cd "$(dirname "$0")/.."

quick=0 docker=0 full=0
for a in "$@"; do
    case "$a" in
        --quick) quick=1 ;;
        --full) full=1 ;;
        --docker) docker=1 ;;
        --install-hook)
            hooks=$(git rev-parse --git-common-dir)/hooks
            printf '#!/bin/sh\n# Installed by scripts/ci-local.sh --install-hook.\nexec "$(git rev-parse --show-toplevel)/scripts/ci-local.sh" --quick\n' > "$hooks/pre-push"
            chmod +x "$hooks/pre-push"
            echo "pre-push hook installed in $hooks"
            exit 0
            ;;
        *) sed -n '2,17p' "$0"; exit 2 ;;
    esac
done

step() { printf '\n== %s\n' "$*"; }
failed=()
run() {
    step "$*"
    "$@" || failed+=("$*")
}

run cargo fmt --all --check
run cargo clippy -p aether-infer --all-targets -- -D warnings
run cargo clippy --workspace --all-targets -- -D warnings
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

    if [ "$full" = 1 ]; then
        step "tests, every model"
        AETHER_REQUIRED_GOLDENS=models/stories15M,stories15M,kernels,unicode \
            cargo test --release --workspace -- --test-threads=1 || failed+=("cargo test --full")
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
