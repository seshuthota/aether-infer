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

## Gemma 4 E2B: the prompt on the GPU

Gemma 4 E2B Q4_0 and LFM3-1.7B QAD Q4_0 on the same phone,
`aether bench -dev gpu --cores 2-7 -p 512,2048 -n 128 -pg 2048,128 -r 3`,
3 alternated rounds cooled below 45 °C, the CPU clock caps at
2.00 / 2.25 GHz (battery 62–68 %), medians in tok/s (2026-11-21):

| | pp512 | pp2048 | tg128 | pp2048 + tg128 |
| --- | --- | --- | --- | --- |
| Gemma 4, Adreno GPU | 265.0 | 261.8 | 18.8 | 119.2 |
| Gemma 4, GPU prompt + CPU decode (`--cpu-decode`) | 252.7 | 252.6 | **35.2** | **164.3** |
| LFM3, Adreno GPU | 327.5 | 291.4 | 32.9 | 181.5 |
| LFM3, GPU prompt + CPU decode | 314.3 | 279.0 | **53.1** | **213.3** |

The queued submissions measured after this table (P4) raise Gemma 4's GPU
prompt at the same caps to 290.1 / 288.7 / 284.1 tok/s at 512 / 1024 /
2048, and at the 2.40 / 2.44 GHz caps a full battery allows to 326 / 307 at
512 / 2048; decode is unchanged. The `--cpu-decode` prompt runs the same
GPU pass, so it should gain as much, but that is not measured yet, nor is
the same-phone comparison with llama.cpp and LiteRT-LM
(`scripts/prompt-speed.sh`) for these steps. Raw numbers and conditions:
`results/prompt-speed/` in the journal repository.

## Rerunning the comparison

The method below is the one every published comparison follows, so a
stranger with the same device can rerun it and get the same picture.
`aether bench` takes llama-bench's flags and writes its columns, so the two
engines run the same command line (`docs/llama-cpp-migration.md`).

### Same everything, recorded

- **The same file** for both engines, its SHA-256 in the results, quantized
  with llama.cpp's tools (`tools/fetch_models.sh`), so the format is not
  ours to tune.
- **The same build care:** llama.cpp at a recorded commit, built with its
  recommended flags for the target (its `-DGGML_*` options listed); Aether
  at a tag or commit (`build_commit` in the JSON), `--release`.
- **The same cores and threads:** pinned for both, `-t 6 -C 0xfc` (cores
  2–7 on the Snapdragon 8 Elite) in both commands; the same backend class
  (CPU against CPU, Adreno against Adreno, Hexagon against Hexagon).
- **Conditions:** the SoC below 40 °C before each run, the battery level
  and whether it charges, airplane mode; on a desktop, the CPU governor and
  whether anything else runs.
- **The screen held on** for every run of both engines (`compare.sh`'s
  `WAKE_CMD`), and the clock caps recorded before and after each run
  (`STATE_CMD`). With the screen off the iQOO 13 lowers its CPU caps (on
  battery: cpu0 1.79 / cpu7 1.02 GHz, against 2.00 / 2.25 GHz with the
  screen on), and a 30 s timeout turns the screen off part-way through a
  run, so an unheld screen gives runs on two different clocks. Measured
  2026-11-07: Adreno decode, Qwen Q4_K_M tg128, 88 and 80 tok/s with the
  screen held on against 79 and 51 with it off.

### What is measured

| Measure | How | Why |
| --- | --- | --- |
| Prefill tok/s | `-p 64,256,512,2048` | Short and long prompts stress different code |
| Decode tok/s | `-n 128` at `-d 0,512,2048` | Decode slows as the KV cache grows; one depth hides it |
| Time to first token | `bench/ttft.py` (the `openai` package, streaming), against `llama-server` on the same GGUF | What a chat user feels |
| Peak memory | `/proc/<pid>/status` VmHWM (`aether run` prints it) | Phones have little RAM |
| Energy per token | Battery current × voltage over the run (`monitor.rs`) | The phone's real budget |
| Quality, same file | `perplexity` on wikitext-2 (fixed chunks), and KL against llama.cpp's f16 / bf16 logits (`--kl-divergence-base`) | Speed bought with wrong math does not count |

### Repeats and reporting

- At least 5 repetitions per test (`-r 5`), in two rounds with the engines
  in opposite order, cooling before each run. Report the median and the
  min–max, not the best run.
- A test where llama.cpp is faster is reported the same way and said in
  words (as above for the Adreno prefill).
- Every run writes JSON (`-o json`, both engines); the tables in the
  README, these docs and the release notes are made from the JSON by
  `bench/compare.py`, and the JSON goes to the journal repository's
  `results/` with the conditions.

### The scripts

`bench/compare.sh` does all of the above for one device: two rounds in
opposite order, a cool-down before every run (it waits until the hottest
thermal zone is below `COOL_C`), the conditions written next to the JSON,
then the table:

```bash
LLAMA_BENCH=~/llama.cpp/build/bin/llama-bench AETHER=target/release/aether ARGS="-p 64,256,512 -n 128 -d 0,512 -r 5 -t 6" bench/compare.sh results/compare-pc model-q4_0.gguf
```

On the phone, the commands are given as adb runs them, the models as paths
on the phone (push the binaries and the files first):

```bash
LLAMA_BENCH="adb shell LD_LIBRARY_PATH=/data/local/tmp/llama /data/local/tmp/llama/llama-bench" \
AETHER="adb shell /data/local/tmp/aether/aether" \
TEMP_CMD="adb shell 'cat /sys/class/thermal/thermal_zone*/temp'" \
ARGS="-p 64,256,512,2048 -n 128 -d 0,512,2048 -r 5 -t 6" LLAMA_ARGS="-C 0xfc" AETHER_ARGS="-C 0xfc" \
  bench/compare.sh results/compare-iqoo13 /data/local/tmp/qwen2.5-0.5b-q4_0.gguf
```

On the iQOO 13 the plain `thermal_zone*/temp` glob has a trap: the
`pmih010x_lite_tz` zone (the charger's sensor) sits near 50 °C while the
cores are at 30, so a cooldown waiting for the hottest zone never ends.
Name the CPU zones only, and mind `eval` re-parsing a `$(…)` in `TEMP_CMD`:

```bash
TEMP_CMD="adb shell 'for z in /sys/class/thermal/thermal_zone*; do read t < \$z/type; case \$t in *cpu*|cpuss*) read v < \$z/temp; echo \$v;; esac; done'"
```

For the GPU, add `-ngl 99` to both (llama.cpp's OpenCL build on the
Adreno, Aether's Vulkan); for the DSP, `-dev HTP0` to llama-bench and
`-dev dsp` to aether. `bench/compare.py` alone turns any set of JSON files
into the table:

```bash
bench/compare.py llama.cpp:r1-llama.json aether:r1-aether.json aether:r2-aether.json llama.cpp:r2-llama.json
```

It matches records on the model file's name, the backend class (CPU, GPU,
NPU), the thread count and the test, pools the samples of each engine's
rounds, and prints the median with the min–max and Aether's median over
llama.cpp's.

### The matrix

| | Measured | Next | Later |
| --- | --- | --- | --- |
| Devices | iQOO 13 (Snapdragon 8 Elite) | A second Snapdragon phone (8 Gen 2 or 3) | An x86 desktop (after AVX2 kernels), a Snapdragon X laptop |
| Models | Qwen2.5-0.5B Q4_0 | + Q4_K_M, SmolLM2-360M, LFM3-1.7B, Gemma 4 E2B | The new families of plan P7 |
| Backends | CPU, Adreno, Hexagon | Same | — |

The "Next" column has not been measured with this method yet (it needs
the phone). Contributed rows are welcome and are marked as such; the
conditions file `compare.sh` writes is what a row needs.

On x86, Aether runs its scalar kernels (no AVX2 yet), so a desktop
comparison today shows llama.cpp many times faster; that row waits for the
x86 kernels.

## How runs are taken

- `--release` always (the release profile keeps debug symbols for
  `simpleperf`; fat LTO, one codegen unit).
- One phone, one run at a time: `scripts/adb-run.sh` serializes, and each
  script records the SoC temperature, the cores and the battery state
  (`monitor.rs`) next to its numbers.
- Short, repeated runs in alternating order rather than one long sweep;
  inputs and results wrapped in `black_box` (the compiler otherwise merges
  repeated pure calls).
- `aether bench` and `aether perplexity` are the user-facing tools (CPU,
  GPU and DSP for speed; the CPU for perplexity). `bench/` holds the rest:
  `bench_suite` (prefill / decode per backend), the kernel and bandwidth
  micro-benchmarks, the GPU and DSP perplexity runs (`vk_ppl`, `dsp_ppl`)
  and the comparison scripts (`compare.sh`, `compare.py`,
  `migrate-check.sh`). `scripts/` holds the session
  scripts that run them on the phone and against llama.cpp.

## Raw data

Every run's raw output and conditions live in the journal repository,
`results/phase-*.md` and `results/*/raw/`:
<https://github.com/seshuthota/Aether/tree/main/results>. Each release's
README table is a summary of those files.
