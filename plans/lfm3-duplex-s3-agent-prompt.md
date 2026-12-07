# Task: make the GPU depth decoder fast (plan 4l S3, LFM3-Duplex)

You are working in `/home/curious/Documents/hermes-projects/aether-infer` (Aether, a
from-scratch Rust inference engine for Snapdragon phones). Read `CLAUDE.md` first;
it overrides this file where they differ.

## Goal

In LFM3-Duplex, each 80 ms speaking tick is: ear, LM step (GPU), depth decoder
(CPU), codec (CPU), in series. Paced ticks on the phone miss 80 ms (p50 about
74 / 82 / 97 ms at 2000 / 6000 / 12000 positions). The depth decoder is about
13–17 ms of a paced tick, twice its 7 ms alone, because the CPU's clocks fall
while the GPU runs.

A GPU depth decoder already exists and is correct but slow: about 25 ms a frame
against the CPU's 7 alone. Make it fast enough that paced speaking ticks improve.

## Read before writing code

- `plans/lfm3-duplex.md`, section 4l (the whole section, with its status).
- `../Aether/results/lfm3-duplex/phone-2026-12-07-depth-gpu.md` (measured costs
  per block and per dispatch width) and its raw folder.
- `../Aether/results/lfm3-duplex/phone-2026-12-07-late-codec.md` (how a fair phone
  A/B is done here, and why an unfair one misleads).
- `crates/aether/src/model/lfm3_audio_gpu.rs`: `Few`, `FewKernels`, `DepthBlock`,
  `DepthGpu`, and the test `lfm3_audio_depth_gpu_matches_transformers`.
- `crates/aether/shaders/qx_gemv_q8.comp` (the slow product now used) and
  `crates/aether/shaders/q4_0_gemv_t_q8.comp` (the LM's fast few-row kernel on a
  transposed layout; read the shaders and layout code it refers to, e.g.
  `MatQ4_0T` and `q4_0_gemv_t.comp`).
- `crates/aether/src/session.rs`, `depth_gpu` (the `AETHER_DEPTH_GPU=1` switch).

## What is known

- The Q8_0 products run at 6–8 GB/s on the Adreno; the LM's transposed Q4_0
  kernel reads about 30 GB/s. A frame reads about 174 MB of weights, so about
  6 ms of GPU is the realistic target, plus submission overhead.
- Per pass now: 1.5–1.6 ms of GPU per block (`gate_up` 0.7–1.0 ms), 4 heads
  1.1 ms, first pass's 12 heads 3.2–3.5 ms, and about 1.3 ms of wall time per
  submission. A frame is three passes, with sampling on the CPU between them.
- The planned work: (1) a few-row Q8_0 kernel on a transposed layout, as
  `q4_0_gemv_t_q8` is for Q4_0; (2) the three passes recorded once and
  resubmitted. These are the plan's proposal, not proven: profile first
  (`AETHER_DEPTH_PROFILE=1`) and say so if the evidence points elsewhere.
- Do not retry the generic kernels: `qx_gemm_q8` and `qx_gemv_q8` at 1, 2, 3, 4,
  6 and 12 slots per dispatch are already measured. Fewer CPU cores was also
  tried and was worse.

## Gates (report at each; stop if one fails)

1. **Correct.** The kernel and the decoder stay within the current bound against
   transformers (GPU logits 2.06e-2 relative, CPU 2.05e-2), and later passes
   still reuse `proj_in` and write only the requested heads. External references
   only: never use our own second implementation as the oracle for correctness.
2. **Fast alone.** Depth decoder alone on the phone at depth 2000, p50:
   target ≤ 10 ms (CPU: about 7; GPU now: about 25). If it stays above 15 ms
   after the kernel and pre-recording, stop, write why, do not tune further.
3. **Faster in the tick.** Paced speaking ticks, `AETHER_DEPTH_GPU=1` against
   unset, at 2000 / 6000 / 12000: tick p50, p95, ticks over 80 ms of 750, paced
   LM step p50 (the GPU is now shared with it), power and mJ per frame. A win
   means fewer late ticks without clearly more energy.

Keep it opt-in. Do not change the default; report and let the user decide.

## Commands

    cargo fmt --check
    cargo clippy --workspace --all-targets -- -D warnings
    cargo clippy --workspace --target aarch64-linux-android --all-targets -- -D warnings
    cargo clippy -p aether-infer --all-targets --features vulkan -- -D warnings
    # PC (about an hour: run it in the background, with no time limit)
    cargo test --release -p aether-infer --lib --features vulkan -- lfm3_duplex lfm3_audio_depth --test-threads=1
    # phone binary
    cargo build --release --target aarch64-linux-android -p aether-cli --features vulkan

Phone: files are in `/data/local/tmp/aether/duplex/`. Push your binary under a new
name. The bench, per depth and per setting:

    ./BIN duplex --bench -m LFM3-Duplex-2B-Q4_0.gguf --mmproj mmproj-LFM3-Duplex-Q8_0.gguf \
      --duplex duplex.json --depths 2000 --steps 50 -dev gpu --paced 60 --paced-speaking \
      --json NAME.json > NAME.txt 2> NAME.phase

Check that the bench really used the GPU decoder (the profile output, or its error
message if it fell back). Use
`../Aether/results/lfm3-duplex/phone-2026-12-07-late-codec/rerun/lc2-phone.sh` as
the template for the phone script.

## Phone rules (results are void without them)

- Keep the screen awake: `settings put system screen_off_timeout 1800000` and
  `input keyevent KEYCODE_WAKEUP` every 15 s. Restore `30000` afterwards.
- On battery. Start each leg at CPU thermal zones ≤ 48 °C.
- Run a throwaway warm-up leg first so the CPU frequency caps settle, then compare
  in ABBA order (new, old, old, new). Log temperature, caps and battery per leg.
- Compare only legs that ran under the same caps. One phone: only one job at a time.

## Project rules

- Engine code is written from scratch: copy nothing from llama.cpp or any engine.
- Work on a new branch `duplex-depth-gpu` off `duplex-dsp`. Commit locally. Do not
  push, merge, open a PR, enable GitHub Actions, or run `scripts/ci-local.sh`.
- PC RAM is shared with Android Studio: renice long runs, full suites with
  `--test-threads=1`, never two Gemma jobs. No `pgrep -f` wait loops.
- If something needs the user (phone not connected, a decision), say so and stop.

## Deliverables (this is how the work gets reviewed)

Put everything in `../Aether/results/lfm3-duplex/s3-q8-kernel/` and keep
`REPORT.md` there up to date after every gate, even on failure:

    # S3: GPU depth decoder
    STATUS: in progress | passed gate N | stopped at gate N | blocked: <what>
    ## Result in three lines
    ## Branch and commits      (hashes, one line each)
    ## What changed            (files, kernel layout, design choices)
    ## Correctness             (test names, bounds, exact numbers, pass/fail)
    ## Phone, alone            (table; before and after)
    ## Phone, paced ticks      (table; every leg, with caps and temperatures)
    ## Not done / not verified (be explicit)
    ## Recommendation

Save raw bench output, phone scripts and temperature logs beside it (no binaries,
WAVs or perf.data), and commit the folder in the `../Aether` repo. State only what
you measured; mark anything inferred as inferred. Add a short dated status line
to section 4l of `plans/lfm3-duplex.md` on your branch.
