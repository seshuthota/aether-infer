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
- Tools are not rendered in chat.
- Q5_K matrices do not load (Q5_K_M files); Q4_K_M, Q6_K and Q8_0 do.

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
file's own pages too, rises from 2.7 to 3.5 GB.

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

What is left of decode is reading weights. The file keeps 13 of the 23 GDP
`attn_v` matrices, and the output matrix, in Q6_K. Requantized to Q4_K at load as an experiment (no importance matrix; not in the code):

| Q4_K instead of Q6_K | Decode | Perplexity, 8 chunks |
| --- | --- | --- |
| none | 17.5 | 7.1450 |
| `attn_v` | 17.8 | 7.1483 |
| `attn_v` and output | **18.9** | 7.1860 |

## Checks

- Unit: the Tekken pre-tokenizer against `tokenizers` (450 strings), the chat
  template against its own Jinja (16 cases, text and ids), the GDP step
  against flash-linear-attention, prefill against decode.
- `dory2_ppl` (ignored): perplexity as `llama-perplexity` measures it.

Perplexity of Q4_K_M at 2 loops, 512 tokens a chunk, 50 chunks of the GGUF
repository's `calib_holdout.txt`: 7.06 +/- 0.19. The repository gives 5.94 for
BF16 and does not name its text, so the two may not be comparable; a small
error of ours is not ruled out. An exact check needs llama.cpp's fork on the
same text, and has not been made.
