# Plan: MiniCPM5-15B-A2.5B, a MoE with its experts streamed from flash

Written 2026-12-08 on `main` (5078f5c).

**Status 2026-12-09:** M0a, M1 (without M1c, M1d) and M2's code and host
checks done; the phone owes M0b, M2's measurements and M1d (the user ran
the work without the phone: "only keep the final testing with the
phone"). Results and the phone scripts: `../Aether/results/minicpm5/`.

| Step | State |
| --- | --- |
| M0a trace | done: shared LRU 48.5 / 59.6 / 68.9 / 81.4 / 89.6 % hits at 1 / 1.5 / 2 / 3 / 4 GB; next-layer router recall 75 % |
| M0b flash reads | phone: `flash-read-phone.sh` (all phone steps in one session: `push-and-run.sh`) |
| M1a loading | done: `minicpm5_moe` (`Config::moe`, `gate_elems`), its pre-tokenizer (digits in threes) equal to HF on 445 strings, the chat template (`ChatTemplate::MiniCpm5`) equal to `apply_chat_template` on 16 conversations |
| M1b forward | done: KL against llama.cpp 0.0140, same top 93.5 %, PPL 8.331 vs 8.342 (4 x 512); llama.cpp against itself with `-fa off` 0.0133 / 94.1 %: the model's own noise floor, so greedy token equality is not a usable check here |
| M1c transformers golden | not done: BF16 is 30 GB, past the PC's 23 GB of RAM, and the KL already sits at llama.cpp's own floor |
| M1d speed | phone (the PC has no x86 SIMD for quantized products): `m2-phone.sh`'s last legs, llama-bench (a static Android build that knows `minicpm5_moe`) against `aether bench`, which takes `--expert-cache MB` too |
| M2 cache | done on the host: bit-identical to resident at 16 / 40 / 400 slots; hit rates as the trace; read-ahead on by default, `AETHER_EXPERT_PREFETCH=0` off (fewer bytes, more stalls); API `LoadOptions::expert_cache`, `Model::expert_cache_stats`, CLI `--expert-cache MB`, C `aether_open_experts`, `aether_expert_cache_stats`. Phone: `m2-phone.sh` |
| M2 phone | done 2026-12-10: correct on the phone (KL 0.0134, cache = mapped bit for bit); decode 10.3 tok/s at 2 GB, 13.7 at 3 GB after the speed work (from 7.8 / 10.5: experts computed as they arrive, read-ahead dropped when unchosen and cut to the top 12, readers pinned off the products' cores); mapped, aether 20.2 tok/s vs llama.cpp 12.3. Flash-bound now (2.9 of 3.5 GB/s): `../Aether/results/minicpm5/README.md` |
| M2 speed, night 2026-12-10 | expert pack (`aether pack-experts`, `--expert-pack`, `LoadOptions::expert_pack`, `aether_pack_experts`): one 2 MB read a miss, +18-21 %; decode 12.3 tok/s at 2 GB, 16.0 at 3 GB (from 7.8 / 10.5), byte-identical; prompt 59.7 tok/s at 2 GB. KL through decode (`perplexity --decode`) 0.0142. Opt-in approximation `AETHER_EXPERT_SKIP=K` (lowest-weighted misses left out): K=4 +20 % at KL 0.0222; off by default, the user's call. Defaults confirmed: read-ahead top 12, 4 readers. Study: `../Aether/results/minicpm5/sim/strategy.py` |
| M2 skip + AAR, 2026-12-10 | skip refined (v8, opt-in, no rescaling): `AETHER_EXPERT_SKIP=2` +14 % at KL 0.0161, `AETHER_EXPERT_SKIP_SHARE=0.03` (misses under 3 % of the router weight) +20 % at 0.0190, 0.02 +5 % at 0.0145 (exact 0.0142); off by default. AAR: `Aether.openExperts` (expert pack optional), `packExperts`, `expertCacheStats()`; instrumented `MoeExpertsTest` (file and pack give the same answer, a wrong pack refused); `android/README.md` |
| M2 slot classes + predictor, 2026-12-10 evening | slots sized per layer class (1103 experts in 2 GB instead of 1028; phone v9: same output, +0.7-0.8 points of hits). PC-only studies (`../Aether/results/minicpm5/README.md`): router-rank eviction at best +1.7 points; verifying several tokens together does not cut flash reads; Q4_K down experts (xq4k) cost KL 0.021 for 6 % fewer bytes. OpenBMB's trained expert predictor (found through llama.cpp-omni's LES docs) loaded with `LoadOptions::expert_predictor` / `--expert-predictor`: same bits, traces -13 % reads at 2 GB, PC test -15 % misses. Owed on the phone: v10 (predictor top 12 / 16 against the router's guess; xq4k) |
| M2 phone v10 + where the time goes, 2026-12-10 night | phone (`../Aether/results/minicpm5/phone-2026-12-10-*`): trained predictor same output, -10 % reads, top 16 +5 % at 2 GB / +9 % at 3 GB, now the default with a predictor (12 without); xq4k +8-9 % at KLD 0.014 -> 0.018 (a separate file, not shipped). Pool profile (`AETHER_POOL_PROFILE=1`): at 2 GB a token is 79 ms, 33 of them the caller blocked on flash (the workers' "spinning" is that wait) and ~10 ms pool waste; 2 GB is flash-bound (~69 ms of reading a token), 3 GB loses 15 ms where reads miss the compute |
| Fix 1 pool waste, 2026-12-10 night | guided pieces (sized by bytes, shrinking to 16 KB at a job's end) default for all decode: wait for the last worker halved; LFM3-1.7B +3.5 %, Gemma 4 E2B +5 %, MiniCPM5 3 GB +1.9 %; NEON Q8_K quantizer (byte-identical to llama.cpp, `q8_k_edges_match_llama`) + reused buffers: serial 4.8 -> 3.8 ms; attention gate in the q/k/v job. Merging a batch's down into the next batch's job: 3 % slower (runs after the wait), reverted. Left: ~6 ms (request 0.5, read-ahead 0.36, SwiGLU 0.28, combine 0.2, attention steps ~2, tails 2) |
| Fix 3 rest, 2026-12-10 night | `AETHER_POOL_REST=1` parks the workers during flash waits: 7-14 % less CPU time, 2-4 C cooler, ~5 % slower; opt-in |
| Next | 3 GB overlap (15 ms of reads after the compute); fewer bytes at 2 GB (eviction by router rank +5 % in simulation, xq4k); compute itself (40 ms: the Q4_K / Q6_K dot products); GPU decode (M3) |

Not started before that. The first MoE in the
engine, chosen because it is built for exactly this (`plans/architectures-
and-audio.md` section 6 kept MoE for "when its trigger holds": a small MoE
with a clear lead, and a reason to page experts from flash). Session
save/restore (`plans/session-state.md`) is independent and waits.

## Why this model

`openbmb/MiniCPM5-15B-A2.5B` (released 2026-12-03, Apache-2.0): 15.0B
weights, about 2.5B active a token. Its card reports 52 tok/s on an
iPhone 18 Pro Max with no memory limit and 30 tok/s in about 3 GB, the
experts read from flash, helped by "native prefetch-routing training"
(a layer's experts predictable a step early: MFlashKV's lookahead, trained
into the model). Upstream llama.cpp runs it from b12847 (local `~/llama.cpp`
is b12902: no update needed), and OpenBMB publishes GGUFs.

On the iQOO 13 it does not fit in RAM (Q4_K_M 9.12 GB against about 6.1 GB
`MemAvailable` with the usual apps): it is the flash case, not a nicety.

## The architecture (config.json; transformers' `minicpm5_moe`)

| | |
| --- | --- |
| layers | 28: layer 0 dense (SwiGLU, 8192), layers 1-27 MoE |
| width / heads | 2048; 32 query heads, 2 KV heads, head size 128 (GQA 16:1) |
| attention | full on every layer, RoPE theta 5e6 (rotate-half, "NeoX"), no qk norm; **gated**: a separate `attn_gate` [4096, 2048] (in the GGUF; not packed into `q_proj` as the first reading of config.json had it), the attention output times `sigmoid(gate)` element by element before `o_proj` (`Config::gate_elems`; Qwen3.5's `q_gate` is per head) |
| MoE layer | 160 routed experts (SwiGLU, 512 wide) choose 16 a token, plus 1 shared expert (512) always on |
| router | DeepSeek-V3's: f32 `sigmoid(W x)`; choose the top 16 of `score + e_score_correction_bias` (one group, so no group step); weights = the chosen **unbiased** scores, normalized to sum 1, times 3.66 |
| norms | RMSNorm 1e-6, pre-attention and pre-MLP |
| vocab | 130560, untied output; EOS 1 and 130073; hybrid thinking chat template |
| context | 524288 (KV: 2 heads x 128 x K,V = 2 KiB a token a layer in f32, 56 KiB a token for 28 layers; 8192 tokens = 448 MiB f32, 224 f16) |

Sizes (calculated from the shapes): an expert is 3 x 2048 x 512 = 3.15M
weights, about 1.8 MB at Q4_K_M's mix; 27 x 160 of them are 13.6B
weights, about 8.2 GB. Everything else (attention, router, shared experts,
layer 0's MLP, embeddings, output) is about 1.4B weights, about 0.9 GB:
the resident core. A token reads 16 x 27 = 432 experts, about 0.8 GB.

What that implies on this phone (calculated, to be measured in M0):
everything in RAM reads about 1.5 GB a token (attention ~0.4, output ~0.2, experts ~0.8), about 13 tok/s at the
~20 GB/s decode bandwidth measured on the 9B Bonsai; every expert from
flash at 2 GB/s caps it at about 2.4 tok/s. The speed is set by the cache
hit rate: at 85-90 % hits, 80-120 MB of flash a token, about 6-10 tok/s.

## Downloads (PC: 57 GB free after the 2026-12-08 cleanup)

```
mkdir -p hostdata/minicpm5/gguf hostdata/minicpm5/hf
hf download openbmb/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local-dir hostdata/minicpm5/gguf     # 9.12 GB
hf download openbmb/MiniCPM5-15B-A2.5B config.json generation_config.json tokenizer.json tokenizer_config.json \
    special_tokens_map.json chat_template.jinja --local-dir hostdata/minicpm5/hf                                    # small
```

- **Q4_K_M** is the working file on the PC and the phone (the user's phone
  runs Q4 models), and llama.cpp reads the same file as the oracle.
- **BF16 safetensors** (30 GB, `openbmb/MiniCPM5-15B-A2.5B`): only for M1's
  transformers golden, which needs disk offload (the PC has 23 GB of RAM).
  Downloaded for that step, the goldens generated into `testdata/`, then
  deleted. Not needed before M1c.
- **Phone**: `adb push` the Q4_K_M to `/data/local/tmp/aether/` (102 GB
  free there) in M0b; wireless adb took about 30 MB/s, so about 5 minutes.
- Both stay out of git (`hostdata/` and `testdata/` are gitignored).

## Steps, each with its own check

### M0. Measure before building (gate)

- **M0a, routing trace (PC).** A small tool against llama.cpp's library
  (`tools/moe_trace/`, its eval callback) runs the Q4_K_M over a fixed set
  of chats (short and multi-turn, thinking on and off, some code, some
  prose; prompt and about 512 decoded tokens each) and logs, per token and
  layer, the 16 experts chosen, and each MoE layer's input after its norm.
  Offline (numpy, reading the router weights with `gguf-py`):
  - hit rates of an LRU expert cache, one cache shared across layers
    (MFlashKV's choice) and one per layer, at budgets of 1, 1.5, 2, 3 and
    4 GB of experts; cold, and warmed by the prompt's own routing;
  - how often layer l+1's router applied to layer l's hidden state picks
    layer l+1's real experts (the "prefetch routing" the card describes),
    so how much of a miss can be read a layer ahead;
  - flash MB a token, and from it a tok/s estimate with M0b's read speed.
- **M0b, flash reads at an expert's size (phone).** A bench example
  (`bench/examples/flash_read.rs`): `pread` with `O_DIRECT` into aligned
  buffers, reads of 64 KiB-2 MiB at random places in the model file, 1-32
  reads in flight (threads), MB/s and latency percentiles; the same through
  `mmap` page faults, which is what the engine does today. Power with the
  duplex bench's meter (`aether-cli/src/duplex/power.rs`). Screen awake,
  on battery, from a cool start.
- **Gate:** a credible 6 tok/s or more on the phone with about 3.5 GB
  resident or less (core + expert cache + KV). Below it: stop, write it
  up, keep the trace tool.

### M1. The model resident, on the PC (no flash yet)

- **M1a, loading.** The `minicpm5_moe` architecture from the GGUF's own
  metadata (llama.cpp's names), the 3-D expert tensors (`ffn_*_exps`: one
  expert's rows are one contiguous slice), the shared expert, the router's
  correction bias. Tokenizer and chat template (hybrid thinking) from the
  GGUF. Check: token ids equal HF `tokenizers` on the chat goldens' texts.
- **M1b, the forward pass on the CPU.** Router (in f32, as transformers
  forces it), the 16 chosen experts and the shared one per token (decode:
  16 small matvecs on the chosen slices; prompt: tokens grouped by expert,
  so each expert's slice is read once per chunk), q-gated attention reusing
  `q_gate`. Checks against llama.cpp on the same Q4_K_M: greedy tokens equal
  for 256 tokens on 5 prompts; PPL and KL on 20 x 512 wikitext-2 within the
  differences we accept for other models (`plans/kv-cache.md`'s table).
- **M1c, a transformers golden** (BF16 with disk offload, a few short
  prompts: the last token's logits, layer 0's and layer 1's outputs, the
  router's choices at layer 1): the architecture checked against its own
  reference, not only against another engine. Then the 30 GB is deleted.
- **M1d, speed on the PC** (resident): decode and prompt tok/s against
  `llama-bench` on the same file and threads.

### M2. The flash expert cache (CPU, then the phone)

- **Design.** The resident core stays in the mapped file as today. Experts
  move to an explicit cache: a budget (`LoadOptions::expert_cache`, bytes)
  of aligned slots, one expert (its gate, up and down slices) a slot, one
  LRU shared by all layers, filled with `pread(O_DIRECT)` by a few I/O
  threads, not by page faults: the page cache would count against the
  app's memory and Android evicts it on its own terms.
  - **Prefetch:** after layer l's attention, layer l+1's router runs on the
    current hidden state and its predicted misses are queued, so they read
    while layer l's experts compute; the real choice at l+1 waits only for
    what was mispredicted. (MFlashKV's "issue early, finish before use".)
  - **Prompt:** every expert is live in a long chunk, so the prompt goes
    layer by layer: read the experts the chunk needs at that layer (most of
    them), run the chunk, move on; the last chunk's choices warm the cache
    for decode (MFlashKV's prefill warm-up).
  - The expert slices of the GGUF are already expert-major; if their
    offsets are not 4 KiB-aligned for direct I/O, read the aligned span
    around them (at most 8 KiB extra a slice) rather than rewrite the file.
- **Check:** output **bit-identical** to M1's resident run at every budget
  (the cache moves bytes, never changes them); tests on the host with a
  tiny budget that forces constant eviction.
- **Phone measurements** (`../Aether/results/minicpm5/`): decode tok/s,
  hit rate, flash MB a token, energy a token, RSS, at budgets 1.5 / 2 / 3 /
  4 GB; prompt tok/s at 512 and 2048; time to first token from a cold file.
  Beside them: the same against a dense model of similar quality
  (Qwen3.5-2B / LFM3-1.7B) for tok/s and energy a token.

### M3. Later, if M2 holds

- Decode on the GPU with the expert cache in a Vulkan buffer (the router
  result read back each layer, or a GPU-side gather over resident slots).
- The API (`LoadOptions::expert_cache`, the C ABI, the AAR), docs, and a
  KV cache in f16 by default for this model at long contexts.
- Session save/restore for it (`plans/session-state.md`).

## Risks

- **The trace tool** depends on llama.cpp's eval-callback tensor names for
  MoE (`ffn_moe_topk-<layer>` and the norm output); if they are not
  exposed as needed, fall back to transformers on BF16 with disk offload
  for a shorter trace.
- **Hit rate is the whole game.** If M0a shows under ~80 % at 2 GB, the
  phone lands near 3-4 tok/s and the gate fails.
- **Prompt speed.** A 512-token chunk touches nearly all 4320 experts:
  about 8 GB from flash at 2 GB/s is 4 s a chunk, ~130 tok/s as a ceiling
  before compute; long prompts will be slow. Acceptable for chat, to be
  reported honestly.
- **Flash wear** is not an issue: the cache only reads.
