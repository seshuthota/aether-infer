# Dory2.0-4B

NVIDIA Nemotron-Labs Dory2.0-4B (`dory2`): a looped hybrid of Gated
DeltaProduct (GDP), attention without position encoding and squared-ReLU
MLPs. 52 one-sublayer layers, 14 input + 24 recurrent + 14 output; a token
runs the recurrent block 1 to 4 times. Code:
`crates/aether/src/model/transformer/dory2.rs`. CPU only.

## Sources

- The paper, "One Model to Loop Them All" (arXiv 2610.12582): §3 for the
  loop's formulas, appendix A.1 for the shapes and "position encoding: none".
- flash-linear-attention's `GatedDeltaProduct` and its naive reference
  (`gated_delta_product/naive.py`), the golden of `delta_product_matches_fla`.
- llama.cpp's converter for the file's names and metadata. Its model code
  was not read.

## What the sources leave open

Settled on the checkpoint itself, by the loss on real text on the phone
(256 tokens, one loop unless noted) and by weight statistics:

| Choice | Taken | Evidence |
| --- | --- | --- |
| output norm | gate (SiLU), then RMSNorm in 8 groups of 384, one per q/k head | loss of the first 32 tokens 3.21; 4 groups 3.26, 16 6.20, over all 3072 5.74, norm before gate 8.5 to 10.9 |
| β | sigmoid | 2 · sigmoid is worse in every 32-token block |
| updates in the state | householder first (`n h d`) for k, v and β | head first: β 3.85 against 3.21, k or v above 11 (before the norm fix) |
| q/k head to v heads | 12 consecutive v heads each | interleaved: above 11 (before the norm fix) |
| conv channels in the file | v, k, q | loss |
| φ(t) of the loop conditioning | 128 cosines then 128 sines, frequency 100^(1 − i/128) | the first matrix's row space holds 0.92 of the ten inputs training saw; 1 % off 0.88, other forms at most 0.32 |

One choice the loss does not settle: the decay applied once a token (taken,
as in the reference) and once an update differ by 0.01 in mean loss.

## Limits

- CPU only. The GPU and DSP paths refuse the lone MLP and the GDP layers.
- KV cache per loop only; `last_loop` (one cache for all loops) is refused.
- No lookup or draft model: a GDP state does not roll back. The model's own
  speculative mode (draft at one loop, verify at k) would need state
  snapshots.
- Q5_K matrices do not load (Q5_K_M files); Q4_K_M, Q6_K and Q8_0 do.

## Loops without a reload

What depends on the loop count is small: the modulation of each step, a few
MB for all four counts, made at load (0.2 s of 4.3 s). `Session::set_loops`
swaps the config and allocates that count's KV cache and states; the weights
stay. A session opened at 2 and set to 1 or 3 gives the bits of one loaded at
1 or 3, and its own again when set back (`dory2_switches_loops`, PC and phone).

## Tools

The template writes a tool key by key in tags, not as JSON; the calls are
Qwen3.5's. Checked on the template's own render of 15 conversations
(`tools/tool_chat_golden.py`). At 2 loops Q4_K_M calls `get_weather` with
Paris when asked for its weather.

## Speed

At 2 loops a token reads 3.4 GB of weights. `ffn_down` is 28 % of it, and
its input, a squared ReLU, is mostly zeros: 3 to 19 % of the values are not,
by layer, about 11 % on average. So `ffn_down` is stored by column
(`kernels/columns.rs`) and only the columns of nonzero values are read.

What it took (phone, 2 loops, real text, non-LTO build, interleaved with the
row layout, which `AETHER_DOWN_ROWS=1` brings back):

| Layout | Prompt | Decode |
| --- | --- | --- |
| rows, as before | 28.7 | 12.9 |
| columns, the file's bits and sub-block scales | about 17 % slower | about 2 % faster |
| columns, int8, one scale per row and 256 columns | **32.2** | **15.2** |

The sub-block scales cost more than the products: with two or three nonzero
columns in 16, applying them to every row is most of the work. The int8 form
rounds the file's values again: perplexity over 8 chunks 7.1518 against
7.1429. It takes 868 MB for the 23 matrices; peak memory, which counts the
file's own pages too, rose from 2.7 to 3.5 GB; giving back the file's pages of
each `ffn_down` once converted brings it to 2.9 GB (2.7 GB for the smaller file
below), at the same speed.

GDP's recurrence (`kernels/delta_product.rs`) reads the recalls of the three
keys and `q` from the state as the last token left it and corrects them with
the keys' dot products, so a token is one walk of the state (two at one token
a pass) instead of four, in NEON; the convolution, SiLU and output gate use
the polynomial `exp`. Batched `ffn_down` sums its tiles side by side before
writing them out (72 to 52 us a vector). Together, interleaved with the
version before (non-LTO, 2 loops, 40 to 37 C, clocks capped): prompt 33.5 to
**44.1**, decode 15.4 to **16.9** tok/s; perplexity over 8 chunks 7.1450
(7.1518 before).

Tried on `ffn_down` and dropped, us a vector at one token against 170: tiles
of 64 rows 186, of 256 rows 185, tiles of 64 with a steady prefetch 12
columns ahead 201.

Release build, `aether bench`, prompt 256 / decode 64: 73.9 / 26.8 tok/s at 1
loop, 51.5 / 18.2 at 2, 28.8 / 10.0 at 4 (63.2 / 21.4, 41.8 / 14.3 and 24.4 /
8.7 before the work on speed).

What is left of decode is reading weights. The usual Q4_K_M keeps 13 of the 23
GDP `attn_v` matrices, and the output matrix, in Q6_K. All of them in Q4_K,
from NVIDIA's BF16 with the GGUF repository's importance matrix (`aether
quantize --imatrix … --tensor-type attn_v=q4_k --output-tensor-type q4_k …
Q4_K_M`; six `ffn_down` in Q6_K as in the repository's file):

| File | Size | Decode, 2 loops | Perplexity, 20 chunks |
| --- | --- | --- | --- |
| Q8_0 | 4.39 GB | | 6.884 |
| Q4_K_M | 2.69 GB | 17.7 | 6.902 |
| `attn_v` and output in Q4_K, imatrix | 2.49 GB | **19.1** | 6.988 |
| the same without the imatrix | 2.49 GB | | 6.999 |

## Checks

- Unit: the Tekken pre-tokenizer against `tokenizers` (450 strings), the chat
  template against its own Jinja (16 cases, text and ids), the GDP step
  against flash-linear-attention, prefill against decode.
- `dory2_ppl` (ignored): perplexity as `llama-perplexity` measures it.

Against llama.cpp's implementation, without running it: the GGUF repository
publishes the importance matrix of each 500 chunks of its calibration text,
with the mean and mean square of every input of 307 matrices, made with a
llama.cpp fork from a Q8_0 file at 2 loops. Our means over the first 20 chunks
of the same text, from a Q8_0 file (1 − cosine, average over the layers),
beside what sampling 20 chunks for 500 gives, taken from two of its own parts:

| Input of | Ours against theirs | Expected of sampling |
| --- | --- | --- |
| `attn_q` (every mixer's input) | 0.014 | 0.016 |
| `ssm_out` | 0.028 | 0.033 |
| `ffn_up` | 0.020 | 0.020 |
| `ffn_down` | 0.041 | 0.048 |
| `attn_output` | 0.022 | 0.029 |

So the forward pass agrees with theirs as closely as this can tell. From the
Q4_K_M file `attn_output` is at 0.052: its quantization, not the code.

Perplexity of Q4_K_M at 2 loops, 512 tokens a chunk, 50 chunks of the GGUF
repository's `calib_holdout.txt`: 7.06 +/- 0.19. The repository gives 5.94 for
BF16 and does not name its text; with the check above, another text is the
likely reason.

## The prompt on the DSP

`Backend::DspWithCpuDecode` (`aether_open_loops_dsp`, or
`aether_open_dsp_cpu_decode` at the file's own loop count; the CLI's `--device
hexagon --cpu-decode`) runs every matrix product of a prompt chunk of 32
tokens or more on HMX (`dory2_dsp.rs`), one call a product through
`hmx_product`. The GDP recurrence, attention, norms and all of decode stay on
the CPU, so no state is handed over: it is a CPU session otherwise, and later
turns, `set_loops` and sessions beside each other work as they do there.

Why the DSP and not the GPU (`bench/examples/dory2_offload.rs`, the file's own
matrices, 256 tokens, products only, tok/s by the device's own time):

| Loops | Adreno, int8 | HMX, fp16 |
| --- | --- | --- |
| 1 | 189 | 557 |
| 2 | 129 | 378 |
| 4 | 79 | 231 |

A whole prompt of 490 tokens and 63 tokens after it, release build, Q4_K_M,
on battery at 33 to 35 C, tok/s:

| Loops | CPU prompt | DSP prompt | Decode after CPU | Decode after DSP |
| --- | --- | --- | --- | --- |
| 1 | | 301 | | 26.2 |
| 2 | 61.3, 53.0 | 213.0, 211.9 | 19.3, 18.3 | 19.1, 18.6 |
| 4 | | 117.0 | | 10.1 |

The greedy text is the CPU's; perplexity over 8 chunks 7.1426 against 7.1450.

### One copy of the weights

The first version gave the DSP its own copy, and the phone's available memory
fell by 5.6 GB. Now the CPU's run-time layouts live in shared memory
(`Store::Kept`) and the DSP expands them into HMX tiles itself; the fall is
2.8 GB, no more than the CPU's own session takes. Moving them there takes
0.6 s at load.

- **Q4_Kx4 / Q6_Kx4**: the unit is 32 rows x 256 inputs, a block from each of
  eight bands of four rows. An 8 x 8 transpose of 16-byte pieces gives vectors
  with one row a lane, then the arithmetic is that of our own layout. A worker
  brings its strip of all eight bands with one 2D DMA copy, so the workers need
  not wait for each other. As fast as our layout: 576 / 389 / 236 tok/s at 1 / 2
  / 4 loops against 567 / 386 / 235.
- **`Columns`** (`ffn_down`, int8): 4096 columns at a time, adding up into the
  output, with only those columns' activations in VTCM.
- The CPU decodes as fast from shared memory as from the heap (three runs
  each, mixed: 19.1, 15.5, 16.5 tok/s against 18.5, 14.6, 10.2 on a phone that
  was not quiet).
- Decode was slower after a DSP prompt with two copies (15 against 17 to 18
  tok/s) and is not with one; the cause was not looked into.

### The KV cache's memory

At 2 loops the f32 cache is 74 kB a token, 302 MB at a context of 4096. It was
all resident from load, because `AlignedBuf` asked for 64-byte alignment and
the standard library then writes the zeros itself. It now takes `calloc`'s
pages and aligns inside, so a chat pays for the tokens it has: resident memory
in mid-reply after 490 prompt tokens fell from 893 to 598 MB (shared weights
not counted), at the same speed and text. This holds for every model with an
f32 cache; the f16 and Q8_0 ones were allocated this way already.

A 256-token chunk at 2 loops takes 1.10 s: 0.65 s in DSP calls, 0.20 s in the
GDP recurrence on the CPU, 0.04 s in its convolution, the rest in attention,
norms, adapters' gates and copies. An MLP's squared ReLU goes from one shared
buffer to the other, which took two copies and 0.05 s out. The recurrence on
HVX is the one large lever left, for at most 15 to 20% of a prompt.

Speeds of builds without LTO mislead here: `group_128`'s closures are not
inlined in them and attention takes seven times as long.
