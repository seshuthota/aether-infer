# Gemma 4 E2B: faster decode with Google's MTP draft head

Status: **plan, nothing built** (2026-12-12, written against `main` 4b0b2d1). This is G9 of `plans/gemma4.md`.

| step | what | status |
| --- | --- | --- |
| M0 | Gate: what a 2/3/4/5/8-token pass costs on the phone's CPU | |
| M1 | Load the draft head; goldens from `transformers` | |
| M2 | The draft head's forward pass, matching the goldens | |
| M3 | Speculative loop with the head, greedy and sampled | |
| M4 | Phone speed, draft length | |
| M5 | The small output layer (centroids) | |
| M6 | Chat turns keep their KV cache; C ABI and Kotlin | |

## 1. Why

Gemma 4 E2B Q4_K_M decodes at 34.6 tok/s on the iQOO 13 (cores 2-7, 1.79/1.96 GHz caps;
`../Aether/results/minicpm5/phone-2026-12-10-gdense`). It reads about 1,476 MB of weights per token, so that is
~51 GB/s. The kernels have little left to give. Reading the weights once for several tokens is the way past it.

Google publishes a draft model for exactly this: `google/gemma-4-E2B-it-assistant` (Apache 2.0). It is 4 layers,
256 wide, and has no K/V of its own: it attends to Gemma's KV cache and takes Gemma's last hidden state as input.

### Measured on the PC (llama.cpp e5cd6e34b, CPU, 6 threads, Q4_K_M target, Q8_0 head, greedy, 160 tokens)

One run per prompt: a first look, not a benchmark.

| prompt | plain tok/s | 3 drafts tok/s | speedup | drafts accepted | tokens per pass |
| --- | --- | --- | --- | --- | --- |
| story | 15.95 | 22.49 | 1.41x | 95 / 189 | 2.48 |
| code | 16.62 | 22.05 | 1.33x | 88 / 212 | 2.24 |
| explain | 16.08 | 22.90 | 1.42x | 86 / 214 | 2.19 |
| math | 18.90 | 33.50 | 1.77x | 111 / 143 | 3.31 |

The command (`llama-server`, then `/v1/chat/completions` with `temperature` 0; `timings` has `draft_n` and
`draft_n_accepted`):

```
~/llama.cpp/build-gpu/bin/llama-server -m testdata/gguf/gemma-4-E2B-it-Q4_K_M.gguf -ngl 0 --no-mmproj -c 2048 -np 1 -t 6 \
  --port 18099 --jinja -md testdata/gguf/mtp-gemma-4-E2B-it-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 -ngld 0
```

**Target on the phone: at least 1.3x on ordinary prose, with greedy text unchanged up to near-ties.**

## 2. Files

| file | state |
| --- | --- |
| `testdata/gguf/mtp-gemma-4-E2B-it-Q8_0.gguf` | downloaded: 97,817,664 bytes, sha256 `9eba819938efccfd6044f8af84e3bbfddc639a2bcf32ebc36420e6a649191919`, from `unsloth/gemma-4-E2B-it-GGUF` (`mtp-gemma-4-E2B-it.gguf`) |
| `google/gemma-4-E2B-it-assistant` `model.safetensors` (158 MB, BF16) | to fetch, into `hostdata/`: the reference for M1, and the only source checked so far that has the centroid tensors (M5) |
| target: `gemma-4-E2B-it-Q4_K_M.gguf` and `-Q4_0.gguf` | on the PC (`testdata/gguf`) and the phone (`/data/local/tmp/aether/gemma4`) |

## 3. How the head works

Read from `transformers` (`models/gemma4_assistant/modeling_gemma4_assistant.py`, and
`SinglePositionMultiTokenCandidateGenerator` in `generation/candidate_generator.py`), llama.cpp
(`src/models/gemma4-assistant.cpp`) and the GGUF header. Use them to learn the behaviour; **do not copy their code**.

Names: `pos` is the number of positions in Gemma's cache; `next` is the certain token that follows them, not yet in the
cache; `h` is Gemma's hidden state **after the final norm** (1536 values) in the row whose logits gave `next`.

One draft step, from a token `t` and a state `h`:

1. `e` = Gemma's own embedding row of `t`, times sqrt(1536). It is the target's table, not the head's.
2. `x` = `nextn.pre_projection` x concat(`e`, `h`): 3072 -> 256. `e` comes first.
3. Four layers, each:
   - RMS norm, `attn_q`, reshape to 4 heads, `attn_q_norm` per head, RoPE at position `pos`.
   - Attention on **Gemma's** K/V, scale 1.0 (no 1/sqrt(d)). One K/V head.
   - `attn_output`, post-attention norm, add the residual.
   - `ffn_norm`, GELU (tanh) gated FFN 256 -> 2048 -> 256, post-FFN norm, add the residual.
   - Multiply by `layer_output_scale`.
4. `output_norm` gives `y`.
5. The draft token is argmax(`token_embd` (the head's own, 262144 x 256) x `y`). No soft cap.
6. The next step's `h` = `nextn.post_projection` x `y` (256 -> 1536), and its `t` = the token just drafted.

| head layers | kind | head size | reads the K/V of Gemma's layer | RoPE base |
| --- | --- | --- | --- | --- |
| 0, 1, 2 | sliding, window 512 | 256 | 13 (the last sliding layer with its own K/V) | 10,000 |
| 3 | full | 512 | 14 (the last full layer with its own K/V) | 1,000,000, with the file's `rope_freqs` |

Find layers 13 and 14 from the target's config; do not hard-code them.

### Easy to get wrong

- **The position does not advance.** Every draft step of a round uses the same position `pos`, and sees the same
  K/V rows. The head writes nothing to any cache.
- **Only rows `0 .. pos` (exclusive) are valid.** After a rejection, rows from `pos` on hold rejected drafts. Never read
  them. `transformers` slices its K/V one row longer than this, so it may see a stale row there; llama.cpp removes it.
  Make the goldens from a round straight after a prompt, where there is no such row.
- **The sliding window's edge.** Check against llama.cpp which is the oldest row a query at `pos` sees (the standard
  rule gives `pos - 511`), with a golden longer than 512 tokens.
- **Which `h` after a check pass.** If `i` drafts were accepted, it is row `i` of the pass (row 0 is `next`'s).
- **The ring.** Layer 13's cache is a ring of window + `PREFILL_CHUNK` rows; go through the slot arithmetic that
  shared-KV layers already use.

## 4. What exists in the engine

| what | where |
| --- | --- |
| The speculative loop: `generate_speculative(.., propose, ..)`; lookup and draft models plug in through `propose` | `crates/aether/src/session.rs:556` |
| `Drafter`: a separate, self-contained draft model with its own cache. The MTP head is **not** one | `session.rs:633` |
| `DraftLen`: adapts the draft length; tuned for prompt lookup | `session.rs:335` |
| `Sampler::pick_draft`: checks a draft greedily or by probability | `model/sampler.rs:308` |
| The check pass: `forward_batch_logits(&input, pos, 0)` | `model/transformer.rs:2186` |
| `hidden()`: the post-norm state after a single step, or a batch that only wanted its last row | `transformer.rs:1909` |
| Sliding and shared-KV attention | `step` (from `transformer.rs:1913`) and `batch_run` |
| Loading `LoadOptions::draft` (opens a normal CPU model, needs a supported arch) | `api.rs:495` |
| `LoadOptions::draft`, `GenerateOptions::draft_k`; CLI `-md`, `--draft-max` | `api.rs`, `aether-cli/src/run.rs` |

Gaps found while writing this:

- `hidden()` only covers the last row. After a check pass the normed rows are in `batch.x`, one per input token;
  they need an accessor. A one-token batch takes the other branch and leaves its row in `state.x`.
- **Speculative decoding starts every reply from position 0** (`api.rs`, "run their own loops from 0";
  `forget_from(0)`). A chat would re-read its whole history each turn. M6 fixes this; without it the head is of little
  use in a chat app.
- Speculative decoding drops `min_p` and the penalties (reported in `Stats::dropped`).
- The C ABI and Kotlin have prompt lookup but no way to pass a draft model.

## 5. Steps

### M0. Gate: the cost of a pass (phone, no engine change)

Write `bench/examples/cpu_few.rs`, the CPU counterpart of `vk_few.rs`: median time of `forward` and of
`forward_batch_logits` for 2, 3, 4, 5 and 8 tokens, all rows wanted, at position 256 and at 1024. Both target files,
cores 2-7. Alternate the sizes and run three rounds.

Let `C(n)` be the cost of an n-token pass over one `forward`, and `d` the cost of one draft step over one `forward`.
With `k` drafts and `L` tokens per pass:

    speedup = L / (C(k + 1) + k * d)

Before the head exists, estimate `d` from bytes: 82 MB a step with the full output layer (0.056 of Gemma's 1,476 MB),
about 12 MB with M5's. Use `L` = 2.3 for `k` = 3, the prose and code average above. For `k` = 1 and 2, rerun the PC
command with `--spec-draft-n-max 1` and `2`.

**Go on if some `k` predicts at least 1.3x.** With `L` = 2.3 that means `C(4) + 3d` at most 1.77. If it fails, profile
the pass first (`AETHER_POOL_PROFILE=1` only reports the plain decode loop, so use `profile::start` / `report` in the
example): passes of 2-5 rows are small for the batched kernels, and that may be fixable. Report to the user before
spending time on it.

### M1. Goldens and loading (PC)

- `tools/hf_dump_gemma4_mtp.py`, modelled on `tools/hf_dump_gemma4.py` (which already works around the target's size).
  Dump from `transformers`, for one short prompt (under 50 tokens) and one of about 600 tokens, right after the prompt:
  - inputs: the prompt ids, `next`, `h`, and the K/V of layers 13 and 14;
  - for 4 draft steps: the pre-projection output, every layer's output, `y`, the projected state;
  - the token from the **full** output layer (`y` x the embedding table) and the token from the centroid layer.
- The real `h` and K/V go into the golden, so M2 can test the head without running Gemma.
- `crates/aether/src/model/gemma_mtp.rs`: load architecture `gemma4-assistant`. Check against the target and return a
  clear error for: vocabulary, `embedding_length_out` = target width, head sizes, window, and a target that is not
  Gemma 4. The module stays `pub(crate)`.

Done when: the Q8_0 GGUF loads, a wrong pairing (for example LFM3 + this head) is refused, and both are tested.

### M2. The forward pass (PC, then phone)

- The head's step over borrowed target K/V, on the target's thread pool, with existing kernels. No allocation per step.
- It must work with all three cache formats (f32, f16, Q8_0).

Done when, against the `transformers` goldens:
- with the BF16 weights, every tap matches within a bound like `gemma4_matches_transformers` uses, on both prompts;
- all 4 drafted tokens match from the full output layer;
- with the Q8_0 GGUF, report the error and how many drafted tokens match.

### M3. The loop (PC)

- Give `generate_speculative` the head as a third source of drafts. `propose` needs `h`, so have the loop track which
  row gave `next` (the prompt's last row, a plain step, or row `i` of a pass).
- Report passes, drafted and accepted, as lookup does.

Done when:
- greedy text equals plain greedy text on the four prompts of section 1, 160 tokens. Any fork must be a near-tie: print
  both logits at the fork, as the existing lookup and draft tests do;
- acceptance at `k` = 3 is close to llama.cpp's in section 1. **Much lower acceptance with correct text means the
  head is wrong** (`h`, position or window): the text stays right whatever the head proposes, so text alone proves
  nothing about it;
- the cache is right after rejections: plain decoding continued from that state matches a fresh run;
- sampled output keeps its distribution (extend `draft_sampling_keeps_the_distribution` if the path changes).

### M4. Phone speed

- Plain against `k` = 1, 2, 3, 4, alternated, three rounds, on the four prompts. Both target files.
- Record tok/s, tokens per pass, the time in the head and in the check pass, peak RSS, and the end temperature.
- Pick the default `k`. Then try stopping a draft early when the head is unsure, and whether `DraftLen` helps or hurts
  here. Keep whichever is faster on prose, not only on math.

Done when: results and conditions are in `../Aether/results/gemma4-mtp/`, with the gate's prediction beside them.

### M5. The small output layer

The full output layer is 71 of the 82 MB a draft step reads. Three drafts read about 246 MB, 17 % of a Gemma token.
The original checkpoint avoids that:

- `masked_embedding.centroids` (2048 x 256) scores 2048 clusters; take the best 32;
- `masked_embedding.token_ordering` (262144 ids) lists each cluster's 128 tokens;
- only those 4096 rows are scored. About 12 MB a step, 37 MB for three drafts.

`transformers` uses this layer. The Unsloth GGUF does not contain it, and llama.cpp lists the tensors as optional and
computes the full layer. Check whether ggml-org's GGUF has them (`masked_embd_centroids`, `masked_embd_ordering`);
otherwise write a small tool in `tools/` that adds them to our GGUF under those names. Storing the table's rows in
cluster order makes each cluster one contiguous block.

Done when: its drafted tokens match M1's centroid goldens, and the phone shows whether it is faster end to end.
Keep the full layer as the fallback for a file without the tensors.

### M6. Use in an app

- **Keep the KV cache across turns** for the MTP path, so a reply starts from the cached history as plain `chat` does.
  Work on token ids, not re-encoded text. Test: turn 2 of a chat reuses turn 1 (`Stats::reused_tokens`) and its greedy
  text matches the plain run.
- `LoadOptions::draft` accepts the head by its architecture; existing draft models keep working.
- C ABI and Kotlin: a way to open a model with a draft file, and the draft length. **Show the user the proposed names
  before adding them**: it is public API.
- Docs: `docs/backends.md` (speculative decoding) and `docs/getting-started.md`.
- Refuse image or audio turns and non-CPU backends with a clear error, as draft models do now.

Do not edit `aether-chat`: the user wires the app.

## 6. Rules for this work

- Work in a branch and worktree (`gemma4-mtp`). Do not merge or push without the user.
- Engine code is written from scratch. Correctness comes from `transformers` and llama.cpp only, never from a second
  implementation of ours.
- PC: `--test-threads=1`, and never two Gemma jobs at once (that includes `llama-server`).
- Never run `scripts/ci-local.sh` unless the user asks. Run the targeted tests, `cargo fmt`, and clippy.
- Phone runs: keep the screen awake, log `mWakefulness`, clock caps and temperature per leg, and start each leg cool.
  Copy the structure of `../Aether/results/minicpm5/guided-dense-phone.sh`. Only compare legs at the same caps.
- Everything is opt-in: without a draft file, decoding stays exactly as it is.
- Update the table at the top after each step, with the numbers.

## 7. Stop and ask the user if

- M0 predicts under 1.3x for every `k`;
- M4 measures under 1.2x on prose;
- M6's API names are ready for review.

## 8. Not in this plan

- DFlash2 and DSpark draft models (`rasyosef/gemma-4-E2B-it-*`). They are bigger and come from one community author;
  DSpark's author reports it faster than MTP on an A100. Worth a look only if MTP works and acceptance is the limit.
- The head on the GPU or the DSP.
- Q4_K_M's F32 per-layer matrices as Q8_0 on the CPU (about 80 MB a token, roughly 5 %). A separate, small change that
  helps plain decoding too.
