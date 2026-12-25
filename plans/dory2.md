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

## The prompt on the DSP (experiment, branch `dory2-dsp`)

`AETHER_DORY2_DSP=1` in a `hexagon` build runs every matrix product of a
prompt chunk of 32 tokens or more on HMX (`dory2_dsp.rs`), one call a product
through the existing `hmx_product`; the GDP recurrence, attention, norms and
all of decode stay on the CPU, so no state is handed over.

Why the DSP and not the GPU (`bench/examples/dory2_offload.rs`, the file's own
matrices, 256 tokens, products only, tok/s by the device's own time):

| Loops | Adreno, int8 | HMX, fp16 |
| --- | --- | --- |
| 1 | 189 | 557 |
| 2 | 129 | 378 |
| 4 | 79 | 231 |

A whole prompt of 490 tokens, release build, Q4_K_M, phone charging at 40 to
42 C with the clocks capped at 1.56 / 1.69 GHz:

| Loops | CPU | DSP products |
| --- | --- | --- |
| 1 | | 245 |
| 2 | 50.6, 46.8 | 151.6, 169.6 |
| 4 | | 100.6 |

Of 2.7 s at 2 loops: calls 1.35 (the DSP's own time 1.03), GDP on the CPU,
attention 0.33, copies 0.25. The greedy text of 40 tokens is the CPU's;
perplexity over 8 chunks 7.1490 against 7.1450.

Open:

- **Memory.** The DSP has its own copy of the matrices: the phone's available
  memory falls by 5.6 GB (RSS does not show shared buffers). One copy both
  read is the next step.
- **Decode after it** runs at 15 tok/s instead of 17 to 18, cause not looked
  into; the DSP's clock vote is the first suspect.
- Load takes 1.3 to 1.8 s more.
- No API: it needs `Backend::DspWithCpuDecode` to take Dory2.

Speeds of builds without LTO mislead here: `group_128`'s closures are not
inlined in them and attention takes seven times as long.

### One copy of the weights for both (designed, not started)

The CPU's run-time layouts stay as they are, but live in shared memory, and
the DSP learns to expand them into HMX tiles. Nothing changes for decode
except where the bytes are.

1. **Q4_Kx4 / Q6_Kx4** (592 / 840 bytes for 4 rows x 256 inputs). 32 rows are
   8 bands, contiguous together: `nb * 592` or `nb * 840` bytes a group, against
   768 / 1280 in the DSP's layout. The unit to expand is 32 rows x 256 inputs
   (one block of each band, 8 tiles): an 8 x 8 transpose of 16-byte pieces gives
   vectors with one row a lane, then `hmx_tiles.h`'s arithmetic as it is.
   - A worker's share of a chunk is no longer one contiguous run: let each
     worker DMA any contiguous part, and add a barrier of the workers alone
     before they expand (not thread 0, which drives HMX).
   - Rows are multiples of 32 in every Dory2 matrix, so stacking still works.
2. **`Columns`** (`ffn_down`, int8, 128-row tiles by column). A pair of columns
   is one tile vector for each of 4 groups. A whole 128-row tile expands to
   3 MB, over the 1.5 MB buffer: take 4096 columns at a time (512 KB raw, 1 MB
   expanded) and add the partial products into the output.
3. **Rust**: a `Store` variant that keeps a shared buffer alive;
   `Weight::Q4_Kx4` / `Q6_Kx4` and `Columns` built into it. `load_dsp` then runs
   after the repacking, not before.

Order: the Q4_Kx4 and Q6_Kx4 expansion first, checked by
`dsp_hmx_product_matches_reference` on repacked goldens and timed with
`dory2_offload` against the present layout, before the model uses it. Then
check that the CPU decodes as fast from shared memory as from the heap; if it
does not, the design falls.
