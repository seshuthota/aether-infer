# Supra2.5-Pro-Instruct: a 65M Qwen3 for the phone

Branch `supra`. Model: [SupraLabs/Supra2.5-Pro-Instruct](https://huggingface.co/SupraLabs/Supra2.5-Pro-Instruct)
(revision `78901d9`, Apache 2.0), the instruction-tuned Supra2.5-Pro-Base.
Fetch: `tools/fetch_models.sh supra`. Results: `../Aether/results/supra/`.

| Step | What | Status |
| --- | --- | --- |
| S0 | The architecture against transformers (HF checkpoint, f32) | done |
| S1 | The tokenizer: the published GGUFs' mislabel, the fixed files | done |
| S2 | The GGUFs against llama.cpp (PPL, KL), the quantizations | done |
| S3 | Chat: the template against `apply_chat_template`, stopping | done |
| S4 | The phone: end to end (CLI, AAR) | done |
| S5 | The phone: speed against llama.cpp, cooled | done |
| S6 | One- and two-thread decode: half llama.cpp's | open |

## The model

`Qwen3ForCausalLM`, nothing new for the engine: 12 layers, a 640-wide
residual, 10 heads of 64 with 10 K/V heads (no grouping), an RMSNorm per
head on Q and K, SiLU GLU of 1600, tied embeddings, RoPE base 10^4, a
16384-token vocabulary, a **512-position context**, f32 weights (268 MB).
The config is transformers 5's: RoPE sits in `rope_parameters`
(`{"rope_theta": 10000.0, "rope_type": "default"}`), which `model/hf.rs` now
reads beside `rope_theta` / `rope_scaling`.

The card describes "basic chat, coding & math" and says the model was not
safety-aligned; its own sample answers are factually wrong. It is a
65M model: the point here is a very small, very fast chat model, not quality.

## S0: against transformers

`tools/hf_dump_qwen3.py hostdata/Supra2.5-Pro-Instruct testdata/supra2.5 512`
(the third argument shortens the long prompt to the 512-token context).
`model::hf::tests::supra25_matches_transformers`: every layer's residual
within 1.1e-5 (relative), the logits of 31 positions within 4.7e-6, the
512-token prompt's logits within 1.8e-6, 16 greedy tokens equal.

## S1: the tokenizer

The tokenizer.json splits with Qwen3.5's regex (`\p{M}` in words) and has
**no normalizer** (Qwen3.5's has NFC). From it, our tokenizer matches HF
tokenizers on all 456 corpus strings (`tools/gen_qwen35_tokenizer.py`).

The published GGUFs say `tokenizer.ggml.pre = default`. llama.cpp's
converter does not know this tokenizer's hash: today's refuses
(`NotImplementedError: BPE pre-tokenizer was not recognized`), and whatever
made the files wrote `default`. So llama.cpp tokenizes these files with its
default regex, and we (who read `default` as GPT-2's regex) with another;
neither is the model's. With GPT-2's regex 86 of the 456 strings differ
(runs of newlines, contractions, marks).

The regex is exactly llama.cpp's `qwen35`, but our `qwen35` adds the NFC
step Qwen3.5 has: relabelled only, 10 strings with combining marks differed.
The fix: `tools/supra_gguf.py` copies a GGUF with gguf-py's own
`gguf_new_metadata` copier, setting `tokenizer.ggml.pre = qwen35` (right for
llama.cpp) and adding the GGUF spec's `tokenizer.huggingface.json`, the
checkpoint's tokenizer.json (1.1 MB). `Tokenizer::from_gguf` now tokenizes
from that key when a file has it (checking its size against
`tokenizer.ggml.tokens`); llama.cpp ignores it. The fixed GGUF matches HF on
all 456 strings (`supra25_matches_hf_tokenizers_on_corpus`).

The published files still load, with GPT-2's split. They are not detected:
nothing in them says which tokenizer they hold.

## S2: the GGUFs against llama.cpp

wikitext-2 test, 40 chunks of 512, KL against llama.cpp's F16 logits on
the fixed F16 file; both engines tokenize the fixed files the same.

| File | Size | PPL ours | PPL llama.cpp | KLD ours | KLD llama.cpp | same top ours |
| --- | --- | --- | --- | --- | --- | --- |
| F16 | 135 MB | 26.207 | 26.208 | 0.000001 | (base) | 99.9 % |
| Q8_0 | 72 MB | 26.238 | 26.241 | 0.00161 | 0.00164 | 97.7 % |
| "Q4_K_M" (Q5_0 + Q8_0) | 54 MB | 26.285 | 26.268 | 0.0264 | 0.0264 | 89.9 % |
| Q4_0 + Q8_0 embeddings (llama-quantize default) | 43 MB | 28.711 | 28.689 | 0.126 | 0.126 | 79.1 % |
| Q4_0 pure | 38 MB | 30.020 | 30.017 | 0.156 | 0.156 | 76.5 % |

- 640 and 1600 are not multiples of 256, so no K-quant fits: llama.cpp's
  "Q4_K_M" falls back to Q5_0 for most matrices and Q8_0 for the rest. Our
  `aether quantize ... Q4_K_M` makes the same file byte for byte, and so does
  `Q4_0` (`--pure`).
- Q4_0 costs this model a lot (PPL +15 %, a quarter of the top tokens
  change). For a 65M model the whole Q8_0 is 72 MB; the Q5_0 mix is the
  smallest file worth running.
- The F16 file against transformers: logits within 1.1e-3, 16 greedy tokens
  equal (`supra25_f16_gguf_matches_transformers`). The Q8_0 leaves HF's
  greedy path at the second token: quantization, by the KL above.

## S3: chat

Plain ChatML, no system prompt, no thinking, no tools. The GGUF's
`tokenizer.ggml.eos_token_id` is `<|im_end|>` (2), so a turn stops there
(the HF generation config says `<|endoftext|>`, 0). Our rendering of 8
conversations matches `apply_chat_template` in text and ids
(`supra2.5/chat_multiturn.jsonl`, `multi_turn_matches_hf_apply_chat_template`).
On the PC (`aether run -cnv`, Q8_0): 287 tok/s decode, 117 MB peak RSS.

## S4: the phone, end to end

2026-11-27, iQOO 13 over wireless adb, **charging**, zone0 48-49 °C, clock
caps 2.00 / 2.25 GHz (hot: not benchmark conditions). `../Aether/results/supra/phone-e2e.md`.

- `aether run -cnv` (greedy, `--cores 2-7`) on each fixed file: all three
  answer the test question correctly, and the Q8_0 reply is the PC's word for word.
  One short run each (45 tokens): Q8_0 466 tok/s decode, the Q5_0 mix 518,
  Q4_0 630; prompt about 1400 tok/s on 16 tokens; peak RSS 88-121 MB.
- The AAR: `SupraChatTest` (a two-turn chat: the turn ends at `<|im_end|>`,
  the second reuses the first's cache) passes in 0.5 s, model load included.

## S5: the phone's speed

`../Aether/results/supra/phone-compare.md`: on battery, cooled below 40 °C
before each run, `bench/compare.sh`, 6 threads on cores 2-7, llama-bench
`d02b4c0d6`.

| File | decode d0 llama.cpp | decode d0 aether | decode d256 llama.cpp | decode d256 aether | pp256 llama.cpp | pp256 aether |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_0 | 984 | 970 | 426 | 681 | 3925 | 4216 |
| Q5_0 mix ("Q4_K_M") | 614 | 783 | 428 | 575 | 1059 | 3945 |
| Q8_0 | 633 | 661 | 354 | 493 | 4054 | 4142 |

About 1000 tok/s decode on Q4_0, even with llama.cpp at depth 0, 1.3-1.6×
ahead at depth 256; the Q5_0 mix's prompt is 3.7× llama.cpp's.

## S6: one- and two-thread decode (open)

The thread sweep: on 1 thread aether decodes Q4_0 at 224 tok/s and
llama.cpp at 478 (Q8_0: 273 against 444), on 2 at 401 against 805. At 6
both reach DRAM speed and meet. simpleperf (1 thread): `gemv4_q4_0x4` 63 %,
reading the layers at about 10.5 GB/s against llama.cpp's about 20 GB/s a
core; `quant_rows` 20 % (the tied Q8_0 classifier from the mapped table);
attention 9.5 %. A tiny model on few cores (an app sharing the CPU, or
saving power) is where this shows; bigger models hide it behind DRAM at 6
threads. Next: the per-core GEMV's read rate (prefetch, more rows in
flight), measured on Supra at 1-2 threads and on LFM3 / Qwen2.5 at 6 so
nothing regresses.
