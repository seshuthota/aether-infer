# Benchmarks

The numbers below were measured on one phone, an iQOO 13 (Snapdragon 8
Elite, SM8750), with the model Qwen2.5-0.5B Q4_0, against llama.cpp
`d00685831` on the same phone. Each run starts with the SoC cooled below
40 °C, and the two rounds ran in opposite orders. tok/s, round 1 / round 2:

| | prefill | decode |
| --- | --- | --- |
| Aether, CPU (6 threads) | 973 / 852 (256 tok) | **192 / 194** |
| llama.cpp, CPU (6 threads) | 937 / 843 (256 tok) | 172 / 166 |
| Aether, Adreno GPU | 267 / 240 (345 tok) | **106.5 / 101.6** |
| Aether, CPU prompt + GPU decode | 876 / 804 (345 tok) | 109.9 / 106.0 |
| llama.cpp, Adreno GPU (OpenCL) | **1387 / 1216** (256 tok) | 58 / 49 |
| Aether, Hexagon DSP | **755** (241 tok, HMX) | **123** |
| llama.cpp, Hexagon NPU | 330 / 327 (256 tok) | 74.5 / 74.0 |

Where llama.cpp is faster, it is said: its Adreno prefill is ahead. The
f16 prompt pass measured later reaches 812 tok/s at 128 tokens, so the gap
is about 1.7× (`results/phase-l3.md`, step 11, in the journal repository).

## How runs are taken

- `--release` always (the release profile keeps debug symbols for
  `simpleperf`; fat LTO, one codegen unit).
- One phone, one run at a time: `scripts/adb-run.sh` serializes, and each
  script records the SoC temperature, the cores and the battery state
  (`monitor.rs`) next to its numbers.
- Short, repeated runs in alternating order rather than one long sweep;
  inputs and results wrapped in `black_box` (the compiler otherwise merges
  repeated pure calls).
- `bench/` holds the programs: `bench_suite` (prefill / decode per
  backend), the kernel and bandwidth micro-benchmarks, and the
  perplexity runs (`vk_ppl`, `dsp_ppl`). `scripts/` holds the session
  scripts that run them on the phone and against llama.cpp.

## Raw data

Every run's raw output and conditions live in the journal repository,
`results/phase-*.md` and `results/*/raw/`:
<https://github.com/seshuthota/Aether/tree/main/results>. Each release's
README table is a summary of those files.
