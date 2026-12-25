# Moving from llama.cpp

Aether's subcommands take llama.cpp's flags, so most llama.cpp command lines
carry over by changing the program's name. This page lists the pairs, the
flags each subcommand takes, and where the two engines differ.

The models are the same files: any GGUF of a supported family (the README
lists them) loads in both. Quantize with either tool: for the same input,
`aether quantize` writes the same bytes as `llama-quantize`.

## The commands side by side

| llama.cpp | aether |
| --- | --- |
| `llama-completion -m M -p "Once upon a time" -n 128` | `aether run -m M -p "Once upon a time" -n 128` |
| `llama-cli -m M -no-cnv -p "…" -n 128 --temp 0` | `aether run -m M -p "…" -n 128 --temp 0` |
| `llama-simple -m M -n 32 "Hello"` | `aether run -m M -n 32 -p "Hello"` |
| `llama-cli -m M -cnv -p "Why is the sky blue?"` | `aether run -m M -cnv -p "Why is the sky blue?"` (one reply, see below) |
| `llama-cli -m M -sys "You are terse." -cnv -p "…"` | `aether run -m M -sys "You are terse." -cnv -p "…"` |
| `llama-cli -m M -ngl 99 -p "…"` | `aether run -m M -ngl 99 -p "…"` (Vulkan build) |
| `llama-cli -m M -t 6 -C 0xfc -p "…"` | `aether run -m M -t 6 -C 0xfc -p "…"` |
| `llama-speculative -m M -md D -p "…" --draft-max 4` | `aether run -m M -md D -p "…" --draft-max 4` |
| `llama-bench -m M` | `aether bench -m M` |
| `llama-bench -m M -p 64,256,512 -n 128 -d 0,512 -r 5 -o json` | `aether bench -m M -p 64,256,512 -n 128 -d 0,512 -r 5 -o json` |
| `llama-bench -m M -pg 512,128 -t 2,4,6` | `aether bench -m M -pg 512,128 -t 2,4,6` |
| `llama-bench -m M -ngl 0,99` | `aether bench -m M -ngl 0,99` (Vulkan build) |
| `llama-perplexity -m M -f wiki.test.raw` | `aether perplexity -m M -f wiki.test.raw` |
| `llama-perplexity -m M -f wiki.test.raw -c 512 --chunks 20` | `aether perplexity -m M -f wiki.test.raw -c 512 --chunks 20` |
| `llama-perplexity -m M -f T --kl-divergence-base B --kl-divergence` | `aether perplexity -m M -f T --kl-divergence-base B --kl-divergence` |
| `llama-quantize --pure in-f32.gguf out.gguf Q4_0` | `aether quantize --pure in-f32.gguf out.gguf Q4_0` |
| `llama-quantize --imatrix im.gguf in-f32.gguf out.gguf Q4_K_M` | `aether quantize --imatrix im.gguf in-f32.gguf out.gguf Q4_K_M` |
| `llama-imatrix -m in-f32.gguf -f calib.txt -o im.gguf` | `aether imatrix -m in-f32.gguf -f calib.txt -o im.gguf` |
| `llama-server -m M --port 8080` | `aether serve -m M --port 8080` |
| `llama-server -m M -np 4 -c 4096 --api-key K -a name` | `aether serve -m M -np 4 -c 4096 --api-key K -a name` (see below) |

`aether <command> --help` lists every flag a command takes. A flag Aether
does not know is an error that names it; a command never runs with part of
it silently dropped. A few flags that are common in copied commands and
change nothing here are accepted with a one-line warning: `--mlock`,
`--no-mmap`, `-fa` / `--flash-attn`, `-b` / `--batch-size`, `-ub` /
`--ubatch-size`, `--jinja`, `--log-disable`, `--no-warmup`, `--prio`,
`--poll`, `--delay`.

The bare form `aether MODEL -i PROMPT …` stays as it was: it follows
llama2.c's `run`, where `-t` is the temperature, `-p` top-p, `-c` the cores,
`-i` the prompt and `-n` the positions counting the prompt. Use the
subcommands for llama.cpp's meanings.

## Where the engines differ

### Backends and offload

llama.cpp offloads some layers with `-ngl N`; Aether runs a whole model on
one backend. So `-ngl 0` is the CPU and any positive `-ngl` (or `all`) the
GPU; `auto` (also spelled `-1`) is the GPU when the build has Vulkan, else
the CPU. `-dev` / `--device` takes `cpu`, `gpu` or `dsp`, and llama.cpp's
names `none`, `Vulkan0` and `HTP0` too; a list of different devices is an
error (no split). `--cpu-prompt` runs the prompt on the CPU and decodes on
the GPU, which is the fastest mix on the Adreno (`docs/backends.md`).

### The KV cache's format

`-ctk` / `-ctv` (`--cache-type-k` / `--cache-type-v`) take `f32`, `f16` or
`q8_0`, one format for both, on `run`, `serve`, `perplexity`, `bench` (a list
sweeps), `speak` and `duplex`; `q8_0` needs head sizes that are multiples of
32 (not stories15M's 48). llama.cpp's default is
f16; Aether's is f32: on the phone the f16 cache saves 32–70 MB at 4096
positions on Qwen2.5 0.5B and LFM3-1.7B but runs up to 20% slower in the
prompt at depth (`plans/kv-cache.md`, C4), so it is an opt-in for memory. The format applies to the CPU; the GPU keeps its
own cache and the DSP's is f16. On wikitext-2 the two engines' f16 caches
give perplexities within 0.016 of each other.

llama.cpp's default is to offload everything when it has a GPU backend;
Aether's default is the CPU, which is the faster backend for most models
on the phone it was measured on.

### Threads and cores

Aether pins each CPU thread to a core. `-t N` takes N threads; `-C` /
`--cpu-mask` (llama.cpp's hex mask, `0xfc` = cores 2–7) or Aether's
`--cores 2-7` say which cores, and with both, the first N of them. Without
a mask, the threads go to one core per physical core, the fastest first:
on the Snapdragon 8 Elite `-t 2` is the prime cores 6–7 and `-t 6` adds
0–3; on a desktop with SMT, one thread per physical core before any
sibling. The default `-t` is one thread per physical core.

### Generation (`run`)

- **No interactive mode yet.** `-cnv` puts the prompt (`-p` or `-f`) in the
  model family's chat template and prints one reply; `-i` /
  `--interactive` are errors. Multi-turn chat comes with the server work
  (plan step P4).
- **Plain completion is the default** (`-no-cnv`), as in
  `llama-completion`. Recent `llama-cli` starts a conversation by default
  when the model has a chat template; add `-cnv` for that.
- **Chat templates are the family's own**, written per family and checked
  against Hugging Face's `apply_chat_template`; the GGUF's Jinja template
  is not read (`--jinja` is accepted and ignored).
- **Sampling defaults are the model family's** when `--temp`, `--top-k`,
  `--top-p` are not given (temperature 1.0, top-p 0.9, top-k off; LFM3:
  0.1, 1.0, 50). llama.cpp's are 0.8, 0.95, 40 and min-p 0.05. For runs to
  compare, give them, or use `--temp 0` (greedy).
- **Min-p and the penalties** are llama.cpp's: `--min-p`,
  `--repeat-penalty`, `--frequency-penalty`, `--presence-penalty` and
  `--repeat-last-n` (default 64; 0 turns the penalties off, -1 is the whole
  context). The penalties are applied first, on the raw logits, and count
  the prompt's tokens as well as the reply's. The defaults differ: Aether's
  min-p is 0 (off), llama.cpp's 0.05, so add `--min-p 0.05` to match a
  llama.cpp run. Not yet with `--lookup` or `-md` (an error says so).
- **Reasoning:** `--reasoning-budget 0` turns LFM3's and Gemma 4's
  reasoning off; `-1` is the family's default. `--hide-reasoning` keeps the
  `<think>` span out of the output.
- **`-r` / `--reverse-prompt`** stops the reply once the output contains
  the text (the text is printed, as llama.cpp prints it).
- `-s -1` (llama.cpp's random seed) is a seed from the clock.
- `-n -1` runs until the context is full; `-c 0` is the model's own
  context length (llama.cpp's meaning).
- Aether's own: `--lookup K` (prompt-lookup decoding).

The timing line goes to stderr, as in llama.cpp, in Aether's own words
(prefill and decode tokens per second, peak memory).

### Speed (`bench`)

`aether bench` follows llama-bench's procedure: each test runs once
unrecorded, then `-r` times; `ppN` times N random tokens through the
prompt path, `tgN` N single-token decode steps, `-pg` both in a row, and
`-d D` fills D positions first (not timed). The output has llama-bench's
Markdown table and its `csv`, `json` and `jsonl` fields for what Aether
has: `build_commit`, `cpu_info`, `gpu_info`, `backends`, `model_filename`,
`model_type`, `model_size`, `model_n_params`, `n_batch`, `n_threads`,
`cpu_mask`, `n_gpu_layers`, `n_prompt`, `n_gen`, `n_depth`, `test_time`,
`avg_ns`, `stddev_ns`, `avg_ts`, `stddev_ts`, `samples_ns`, `samples_ts`.
The fields that describe llama.cpp-only options (`type_k`, `split_mode`,
`tensor_split`, `n_ubatch`, …) are left out. `-o sql` is not supported.

The backend column reads `CPU`, `Vulkan` or `Hexagon`; `n_gpu_layers` is
99 on the GPU and 0 elsewhere. `bench/compare.py` puts the two engines'
JSON in one table (`docs/benchmarks.md`).

### Perplexity

`aether perplexity` scores the text as `llama-perplexity` does: chunks of
`-c` tokens (default 512), each from position 0 with BOS where the family
adds one, the second half of each chunk scored. On the same file the two
estimates agree closely, not exactly (Qwen2.5-0.5B Q4_0, 8 chunks of 512 on
a PC: 18.5716 here, 18.5519 in llama.cpp `d02b4c0d6`): the arithmetic
differs in the last bits.

- `--kl-divergence-base FILE --kl-divergence` reads llama.cpp's base file
  and prints the perplexity, KL and same-top-token statistics in
  llama-perplexity's layout (the measures Aether computes: the two PPLs,
  their ratio, mean KLD, same top p). The text must tokenize to the file's
  tokens; this is checked.
- **Writing** a base file (`--kl-divergence-base` without
  `--kl-divergence`) is left to llama-perplexity for now: it is an error
  that says so.
- Aether's own `--kl-model PATH` compares against a second model run here
  (an f32 GGUF, or the Hugging Face directory).
- The command runs on the CPU. The GPU's and the DSP's perplexity runs are
  the bench programs `vk_ppl` and `dsp_ppl` (`docs/benchmarks.md`).

### Quantization

`aether quantize` makes Q8_0, Q4_0, Q5_0 and llama.cpp's Q4_K_M mix, with
or without an importance matrix. For the same input the file is the same,
byte for byte (checked against `llama-quantize` `d02b4c0d6` on SmolLM2-135M
and Qwen2.5-0.5B: `--pure Q4_0`, `Q8_0`, `Q4_K_M`, and `--pure Q4_0` with
an imatrix). Q4_0 and Q5_0 always come out `--pure` (every matrix in that
type; without `--pure`, llama.cpp puts a few tensors in Q6_K): the command
warns when `--pure` is missing. `--tensor-type NAME=TYPE` and
`--output-tensor-type TYPE` give single matrices another type (Q4_K, Q6_K,
Q8_0, Q4_0, Q5_0); NAME is plain text the matrix's name contains, not a
regular expression. The other llama.cpp types and options
(`--leave-output-tensor`, …) are not there yet.

`aether-quantize` and `aether-imatrix`, the older binaries with positional
arguments, do the same and stay for one release.

### Serving (`serve`)

`aether serve` answers `llama-server`'s OpenAI-compatible endpoints with
the same JSON (details and limits in [`aether serve`](serve.md)):

- **`-c` is each slot's context.** `-np 4 -c 4096` gives four KV caches of
  4096 positions, as `llama-server`'s unified cache lets four
  conversations each reach 4096; it costs four caches' memory up front.
- **Slots split the cores** on the CPU (`-t 8 -np 4`: two each); there is no
  batching across slots. `-np 1` (the default; `llama-server`'s is 4) gives
  one conversation every core. The GPU and the DSP serve one slot.
- **Sampling defaults** are the model family's, as in `aether run`; pass
  `--temp 0.8 --top-k 40 --top-p 0.95 --min-p 0.05` for `llama-server`'s.
- **Templates** are the family's own (`--jinja` and `--chat-template` are
  accepted and ignored); there are no tools, JSON mode, `logprobs` or
  `n` > 1 yet, and a request that asks for them gets a 400 that names the
  field.

## Checking a migration

`bench/migrate-check.sh` runs the pairs above on one GGUF and compares:

```bash
LLAMA=~/llama.cpp/build/bin AETHER=target/release/aether bench/migrate-check.sh model-q4_0.gguf model-f32.gguf wiki.test.raw
```

It prints the greedy texts (equal, or where they part), both perplexity
estimates, whether the quantized files are byte-equal (and fails if not),
and one speed table.

What it showed on a PC (x86, llama.cpp `d02b4c0d6`, 32 tokens, four
prompts): the quantized files byte-equal; the greedy text of SmolLM2-135M
Q4_0 equal on three prompts and parting after 142 characters on the
fourth; Qwen2.5-0.5B Q4_0 equal on two and parting after 56 and 88
characters on the other two.
Two engines whose arithmetic differs in the last bits take different
branches where two tokens are nearly tied, and greedy decoding follows a
branch to the end; the perplexity and KL numbers are the measure of
whether the arithmetic is right. On the phone, the checks of record are
the ones in `results/` (the journal repository).

## Not here yet

- The C API in `llama.h`'s shapes: P6; `docs/c-api.md` is today's.
- `-hf user/repo` (download from Hugging Face).
- More model families: P7. A GGUF of another family is an error at load.
