# Plan: Gemma 4 E2B Performance Unlocks (GPU, NPU, CPU)

Written against `main` at `7e4e682` (2026-12). Target device: **iQOO 13 (Snapdragon 8 Elite / SM8750)** — Oryon CPU (cores 0–5 @ 3.53 GHz, cores 6–7 @ 4.32 GHz; dotprod, i8mm, bf16, fp16), Adreno 830 GPU (Vulkan + `VK_KHR_shader_integer_dot_product`), Hexagon v79 NPU (HVX + HMX, 8 MB VTCM).

This plan is designed to be executed step-by-step by an implementing agent. **One commit per step**, each gated by external-reference correctness checks and same-session alternated A/B benchmarks on the phone.

---

## 0. Current Baseline & Targets (Gemma 4 E2B, SM8750)

Measured baseline on the phone (from `../Aether/results/phase-gemma4.md` and `plans/prompt-speed.md`):

| Backend | Q4_0 Prompt (128 / 512 / 2048) | Q4_0 Decode (d0 / d512) | Q4_K_M Prompt (512) | Q4_K_M Decode |
| --- | --- | --- | --- | --- |
| **CPU** (6t, cores 2–7) | 156 / 131 / 88 tok/s | **35.2–36.4** / **30.0** tok/s | 75.6 tok/s | **27.7** tok/s |
| **GPU** (Adreno 830) | 276 / **290–325** / **284–306** tok/s | 18.8–20.2 / 8.5 tok/s | ~40–50 (f32) | ~16–18 tok/s |
| **NPU** (Hexagon v79, 6t) | **193** / 131 / 105 tok/s | 24.5–25.2 / 21.8 tok/s | — | — |
| *Reference: LiteRT-LM GPU* | 184 / 216 / 380 (429 @ 1024) | 18–24 tok/s | — | — |

### Targets

| Track | Metric | Baseline | Target |
| --- | --- | --- | --- |
| **G (GPU)** | Q4_0 decode (d0 / d512) | 19.2 / 8.5 tok/s | **>= 32 / >= 26 tok/s** |
| **G (GPU)** | Q4_0 prompt (1024 / 2048) | 290–325 / 284–306 tok/s | **>= 420 / >= 390 tok/s** |
| **G (GPU)** | Q4_K_M prompt (512 / 2048) | f32 (~35–50 tok/s) | **>= 200 / >= 180 tok/s** |
| **D (NPU)** | Q4_0 prompt (128 / 2048) | 193 / 105 tok/s | **>= 350 / >= 300 tok/s** |
| **D (NPU)** | Q4_0 decode (d0 / d512) | 24.5 / 21.8 tok/s | **>= 32 / >= 28 tok/s** |
| **C (CPU)** | Q4_0 decode (d0 / d512) | 36.4 / 30.0 tok/s | **>= 40 / >= 35 tok/s** (55–70+ w/ MTP) |
| **C (CPU)** | Q4_K_M decode (d0) | 27.7 tok/s | **>= 32 tok/s** |

---

## 1. Rules & Guardrails (Mandatory for Every Step)

1. **Engine code from scratch.** Never copy code from llama.cpp or other engines.
2. **External-reference correctness only:**
   - New shaders / NEON / HVX kernels: add or extend numpy goldens in `tools/gen_kernels.py` and verify via `cargo test` (host + phone).
   - GPU model gate: `vk_gemma MODEL hostdata/gemma4/kl-base-bf16.bin 4 decode` and `batch`. Stop if KL rises by more than **0.01** over baseline (Q4_0: PPL ~43.6 / KL ~0.343; Q4_K_M: PPL ~138.1 / KL ~0.165). Also verify `gemma_window` is flat across pos 512.
   - DSP model gate: `dsp_gemma MODEL hostdata/gemma4/kl-base-bf16.bin 1 decode` / `batch` / `few` + `window`. Existing models (`vk_ppl` / `dsp_ppl` on Qwen2.5-0.5B Q4_0 and SmolLM2-135M Q4_K_M) must remain unchanged to the digit.
   - CPU model gate: `aether perplexity` on wikitext-2 (4 chunks for quick A/B, 20 chunks before merge) and `gemma4_matches_transformers` / `gemma4_loads`.
3. **PC memory limits (`CLAUDE.md`):** Run Gemma tests with `--test-threads=1`; never run two Gemma jobs in parallel on the PC.
4. **Measurement protocol:**
   - Cool phone below 45 °C before timed runs; screen awake; record temperature, battery, and CPU/GPU clock caps.
   - Alternate old/new builds in the same session (old, new, new, old).
   - **Revert if slower or flat within noise** (like P7 in `plans/prompt-speed.md`). Keep the measurement in `../Aether/results/gemma4-perf/`.
5. **Hygiene:** Run `cargo fmt`, `scripts/ci-local.sh --quick` (fmt + clippy on host & Android), and `graphify update .` after code changes. Keep `api.rs` as the only public surface (`pub(crate)` everywhere else).

---

## 2. Track G: GPU (Adreno 830 / Vulkan)

Primary files:
- `crates/aether/src/model/gpu/gemma.rs`
- `crates/aether/src/kernels/vulkan.rs`
- `crates/aether/shaders/q4_0_gemv_t*.comp`, `qx_gemv_q8.comp`, `q8_0_gemv_t_q8.comp`, `q4_0_gemm_q8.comp`, `qx_gemm_q8.comp`, `norm_add.comp`, `rmsnorm.comp`, `geglu.comp`, `quant_x.comp`, `attention_gqa.comp`, `attention_merge.comp`

Profiler tools already in repo:
- `bench/examples/vk_gemma_decode.rs` (decode stage timestamps)
- `bench/examples/profile_gemma_pp.rs` (prompt stage timestamps + CPU/submit rest)
- `bench/examples/vk_gemma.rs` (PPL / KL accuracy)

### G0. Baseline Profile (Decode & Prefill)
Before editing code, capture a clean baseline stage profile on the phone for Gemma 4 E2B Q4_0 and Q4_K_M:
- `vk_gemma_decode` at depth 0 and depth 512 (record total wall ms, sum of GPU stage ms, and the CPU/submit gap).
- `profile_gemma_pp` at 512 and 2048 tokens for both Q4_0 and Q4_K_M.
Save raw output to `../Aether/results/gemma4-perf/g0-baseline.txt`.

### G1. Move Decode `ple_inputs` off Single-Threaded CPU onto GPU `PleGpu`
**Why:** In `GemmaGpu::set_token()` (`crates/aether/src/model/gpu/gemma.rs:1213`), decode calls `ple_inputs(None, ...)` on **1 CPU thread** synchronously before `gpu.submit(&self.step)` starts. That runs a `[8960, 1536]` f32-widened BF16 GEMV (55 MB) on 1 core while the GPU sits idle (~2–4 ms/token). `self.ple` (`PleGpu`) *already* holds `per_layer_model_proj` in Q8_0 on the GPU for prefill.
**Changes:**
- In `GemmaGpu::set_token()` (`gemma.rs:1200`), when `ple` is true and `self.ple.is_some()`: only dequantize the single token's row of the 1.3 GB table into `self.ple.table` (8960 floats = 35 KB, < 20 µs).
- In `GemmaGpu::record_pass()` for `n == 1`, record the 1-token `ple_proj` GEMV (`q8_0_gemv_t_q8.comp` with `NT=1` or `qx_gemv_q8.comp`) + `ple_finish.comp` at the start of the command buffer (or right after `norm1` / in parallel with `norm1`).
- Note: `PleProj::Q8(MatQT)` is already in `MatQT::new_paired` layout; verify whether `q8_0_gemv_t_q8.comp` expects plain or paired Q8_0 order and match `quant_x` (`PAIRS` vs `PLAIN`) accordingly.
- **Gate:** `gemma4_ple_matches_the_cpu`, `vk_gemma` Q4_0 decode 4-chunk PPL/KL unchanged.
- **Measure:** `vk_gemma_decode` wall vs GPU time delta.

### G2. Int8 + 16-Byte Load Decode GEMV for `Mat::Q4_0T` (`n == 1`)
**Why:** In `GemmaGpu::record_pass()` (`gemma.rs:965–971`), `n == 1` dispatches `q4_0_gemv_t.comp` (4-byte scalar `uint` loads + f32 nibble unpacking + f32 `dot`). Meanwhile `q4_0_gemv_t4_q8.comp` (4 rows/thread = 16-byte `uvec4` loads + `OpSDot`) and `q4_0_gemv_t_q8.comp` (`OpSDot`) **already exist** and accept `NT = 1` as a specialization constant, but are only used in the `few` branch.
**Changes:**
- In `GemmaGpu::with()`, build `NT = 1` pipelines of `q4_0_gemv_t4_q8.comp` (for `rows >= GEMV4_ROWS`, i.e., `gate_up` 12288/24576) and `q4_0_gemv_t_q8.comp` (for smaller matrices: `qkv`, `wo`, `down`, `inp_gate`, `proj`).
- In `record_pass()` for `n == 1` when `self.i8` and `self.dec_i8`: quantize `x` once via `Gpu::record_quant_x(r, &qi.pairs, ...)` and dispatch `t4_q8` / `t_q8` on the existing `i8` bindings.
- Benchmark `GEMV4_ROWS` threshold (try 1536, 2048, 4096) and `KS` split values on Adreno 830 for Gemma 4's exact shapes (`1536×1536`, `2560×1536`, `12288×1536`, `24576×1536`, `1536×6144`, `1536×12288`).
- **Gate:** `vk_gemma` 4-chunk Q4_0 decode KL within 0.01 of baseline.
- **Measure:** `vk_gemma_decode` stage breakdown (`q/k/v`, `wo`, `gate/up`, `down`).

### G3. Fix Classifier (`262,144 × 1536` Q8_0) 50% Warp Waste
**Why:** The classifier is ~428 MB (~28% of Gemma 4 Q4_0 decode bytes). In `shaders/qx_gemv_q8.comp:114`, 32 lanes stride `b = lane; b < nb; b += 32`. For Gemma 4 (`dim = 1536`, `nb = 48`), iteration 0 uses 32 lanes and iteration 1 (`b = 32..47`) leaves **16 lanes idle** (33% warp waste).
**Changes:**
- Option A (zero extra memory): specialize `qx_gemv_q8.comp` with a `LANES` specialization constant (`16` when `nb % 32 != 0 && nb % 16 == 0`, else `32`), so `nb = 48` runs 3 full iterations with 100% active lanes (8 rows per 32-lane subgroup instead of 4, using `subgroupShuffleXor` over 16 lanes).
- Option B (compare on phone): if classifier is only read during decode (or last token of prefill), test `q8_0_gemv_t_q8.comp` (transposed `MatQT` layout, coalesced 64-thread workgroups) — same byte size as `MatQ`, no second copy if `all_logits` is false.
- **Gate:** `vk_gemv` / `qx_gemv_q8` numpy goldens + `vk_gemma` PPL/KL bit-close.
- **Measure:** Isolated classifier stage ms in `vk_gemma_decode`.

### G4. Fuse Elementwise Stages to Cut ~560 Decode Barriers/Token
**Why:** `GemmaGpu::record_pass()` dispatches 16 separate shaders + 16 full compute→compute barriers per layer (560/token).
**Changes (add new small shaders in `crates/aether/shaders/` + compile in `build.rs` + numpy goldens):**
1. **`norm_add_norm.comp`**: fuses `post_norm(tmp) + x -> x` AND `rmsnorm(x, next_gain) -> xb` (and optionally outputs `xq` quantized to Q8_0 in the same pass!).
   - Replaces `post-attn norm + add` + `norm2` (−35 dispatches, −35 barriers, −35 `x` round-trips).
   - Replaces `post-ple norm + add + scale` + next layer's `norm1` (−34 dispatches, −34 barriers, −34 `x` round-trips).
   - If Q8_0 quantization is fused into the end of `norm_add_norm.comp` (since `dim = 1536` = 48 blocks of 32 fits in one 256-thread workgroup!), it also eliminates 70 `quant_x` dispatches + 70 barriers!
2. **`geglu_quant.comp`**: fuses `geglu(gate, up)` + `quant_x` (for `down` and `ple_proj`) → eliminates 70 dispatches + 70 barriers.
3. **Total reduction:** ~560 barriers → **~350 barriers** (a ~37% cut in barrier/dispatch overhead).
- **Gate:** numpy goldens for `norm_add_norm` and `geglu_quant`; `vk_gemma` PPL/KL identical.
- **Measure:** `vk_gemma_decode` total ms and non-GEMV stage ms.

### G5. Decode KV Cache (`kv_f16`), Sliding Chunk Cap, and Fence Polling (`spin`)
**Why:** At depth 512, GPU decode collapses from 19.2 → 8.5 tok/s (`phase-gemma4.md`).
- `Options::kv_f16` defaults to `false` on `GemmaGpu` (2× KV cache bandwidth at depth 512+), and `download_cache()` refuses `kv_f16` (`gemma.rs:1463`).
- `chunks = c.seq_len.div_ceil(64)` dispatches 64 chunk workgroups per layer even on the 28 sliding-window layers (`window = 512` → at most 9 chunks ever live!).
- `GemmaGpu::spin` defaults to `false` (`gemma.rs:865`), even though `AETHER_GPU_SPIN=1` already measured −7 to −12 ms on paced ticks.
**Changes:**
- Support `kv_f16` in `download_cache()` (convert f16→f32 during the 2 ms CPU memcpy) and make `kv_f16: true` the default for `GemmaGpu` (verify KL delta on `vk_gemma` 4-chunk + `gemma_window`).
- For sliding-window layers (`a.window > 0`), dispatch `a.window.div_ceil(64) + 1` chunks in `attention_gqa` and `attention_merge` (pass `first_chunk` or compute `c0 = lo / 64` in the shader using `pos`), eliminating 55 dead workgroups × 28 layers = 1,540 dead workgroups/token.
- Benchmark `spin = true` by default for decode (`n == 1`) vs power draw; enable if decode improves cleanly without thermal regression.
- **Gate:** `lfm3_kv_f16_matches_f32`, `gemma4_gpu_prompt_cpu_decode`, `gemma_window`, `vk_gemma` @ depth 0 & 512.

### G6. Q4_K_M Int8 Prompt Path (`qx_gemm_q8.comp` in `GemmaGpu`)
**Why:** `GemmaGpu` leaves all `Q4_K` and `Q6_K` matrices on the slow f32 `qx_gemm.comp`, even though `shaders/qx_gemm_q8.comp` and `MatQT::new_paired` (`kernels/vulkan.rs:1639`) already exist and support `Q4_K` (12), `Q6_K` (14), `Q5_0` (6), and `Q8_0` (8).
**Changes:**
- Allow `GemmaGpu` to store `Q4_K` / `Q6_K` / `Q8_0` matrices in `MatQT::new_paired` (or a new `Mat::QT(MatQT)` variant) and bind `gpu.qx_gemm_q8_kernel(ty, false)` for prompt batches.
- Ensure decode also has a fast path on `MatQT` (either `qx_gemv_t_q8` sibling of `q4_0_gemv_t_q8.comp` for Q4_K/Q6_K/Q8_0, or measure memory overhead before deciding on one layout vs two). **Preferred:** one transposed layout `MatQT::new_paired` for both prompt (`qx_gemm_q8.comp`) and decode (`qx_gemv_t_q8.comp`), just like `MatQ4_0T`!
- **Gate:** `vk_gemma` Q4_K_M 4-chunk decode & batch PPL/KL within 0.01 of baseline (138.09 / 0.1651).
- **Measure:** `profile_gemma_pp` on Q4_K_M at 512 and 2048 tokens.

### G7. Tune `q4_0_gemm_q8.comp` Register Pressure & M-Tile + Coalesce Adreno Submits
**Why:** `q4_0_gemm_q8.comp` is **59% of 2048-token prompt time** (`plans/prompt-speed.md` P5). It holds `vec4 acc[8]` + `uvec4 lo[4], hi[4]` (~80+ GPRs/thread), limiting Adreno wave occupancy, and reads weights `ceil(N / 8)` times (32× per 256-token batch). Also, `forward_batch_with` submits 36 separate command buffers (1/layer) due to the PC Intel i915 watchdog.
**Changes:**
- In `q4_0_gemm_q8.comp`:
  1. Stream `h = 0..3` inside the `b` loop (or unpack 1 `h` at a time across `t = 0..8`) to drop weight register footprint from 32 → 8 uints. Measure occupancy/throughput A/B on `bench/examples/vk_gemm.rs` first!
  2. Test wider token tile (`NT = 16`, e.g., 2 rows × 16 tokens per thread, or 128 threads × 4×8 with 2×8 token split) to halve weight L2/DRAM traffic per 256-token batch. Keep only if `vk_gemm` + `profile_gemma_pp` beat the current shader.
- In `GemmaGpu::forward_batch_with()` (`gemma.rs:1386`): on non-Intel GPUs (`vendor_id != 0x8086`), coalesce layers into 1 command buffer (or chunks of 8–12 layers) instead of 36 submits.
- **Gate:** `vk_gemm` numpy goldens, `vk_gemma` batch PPL/KL unchanged.
- **Measure:** `profile_gemma_pp` at 512, 1024, 2048 tokens vs LiteRT-LM's 429 / 380 tok/s.

---

## 3. Track D: NPU (Hexagon v79 / HVX + HMX)

Primary files:
- `crates/aether/dsp/gemma.c`
- `crates/aether/dsp/hmx.c`
- `crates/aether/dsp/hmx_tiles.h`
- `crates/aether/dsp/q4_0_hvx.h`
- `crates/aether/dsp/qx_hvx.h`
- `crates/aether/dsp/aether_dsp.c`
- `crates/aether/dsp/gemma_attn.h`
- `crates/aether/dsp/gemma_hvx.h`
- `crates/aether/src/model/dsp.rs` & `crates/aether/src/model/dsp/gemma.rs`

Profiler tools already in repo:
- `bench/examples/dsp_gemma.rs` (stage profile, speed, PPL/KL, window)
- `bench/examples/dsp_ppl.rs` (depth sweep, prefill sweep, few-token sweep)
- `bench/examples/dsp_gemv.rs` & `dsp_gemm.rs` (isolated HVX/HMX micro-benchmarks)
- `hexagon-sim` tests in `crates/aether/src/kernels/hexagon.rs` (run on PC without phone!)

### D0. Baseline Profile (Prefill & Decode)
Capture a clean baseline on the phone:
- `dsp_gemma MODEL kl-base 1 batch` & `decode` stage profiles (wall time vs `last_us` DSP time to isolate CPU `ple_inputs` + FastRPC overhead).
- `dsp_ppl MODEL 1 512 6 1f 128` and depth sweep `0,512,2048`.
Save to `../Aether/results/gemma4-perf/d0-baseline.txt`.

### D1. Move Prefill (and Decode) `ple_inputs` off Single-Threaded CPU onto DSP
**Why:** In `DspModel::prefill_with()` (`src/model/dsp.rs:492, 524`), `put_row()` calls `ple_inputs(None, ...)` **128 times sequentially on 1 CPU core** before FastRPC even starts! In decode (`dsp.rs:463`), it runs 1× on 1 CPU core synchronously before FastRPC (~3–5 ms stall).
**Changes:**
- Upload `per_layer_model_proj` (`[8960, 1536]`, Q8_0: ~14.7 MB) and `proj_norm` (`[256]`, f32) into the DSP weights buffer (`src/model/dsp/gemma.rs`).
- Add a `G_PLE_TABLE` scratch slice in the state buffer (`[batch, n_layers * ple_dim]` f32 or f16 — 4.5 MB for batch 128 in f32, 2.25 MB in f16). CPU only copies the batch's dequantized table rows (128 × 35 KB = 4.5 MB, fast memcpy) instead of running 128 GEMVs!
- At the start of `gemma_thread()` in `dsp/gemma.c`:
  - Prefill (`PASS_HMX`): run `g_product` on HMX for `per_layer_model_proj * x`, then parallel `ple_finish_hvx` (scale `1/√dim`, RMSNorm per `ple_dim` slice, add `table * √ple_dim`, scale `1/√2`).
  - Decode (`n == 1`): run `g_product` on HVX for `per_layer_model_proj * x` (all 6 HVX threads, ~0.4 ms) + `ple_finish_hvx`.
- **Gate:** `hexagon-sim` unit test for `ple_finish_hvx` against numpy; `dsp_gemma` 1-chunk decode & batch PPL/KL unchanged.
- **Measure:** Wall time vs DSP time on `pp128` and `tg64`.

### D2. Eliminate ~280 HMX Lock/Unlock Pairs & Redundant Activation Packing (`dsp/hmx.c`, `dsp/gemma.c`)
**Why:** `hmx_rows()` (`dsp/hmx.c:105`) is called ~280 times per prompt batch (`q`, `k`, `v` are 3 separate runs; `gate`, `up` are 2 separate runs). Every call:
1. Calls `HAP_compute_res_hmx_lock` / `HAP_compute_res_hmx_unlock` (~280 pairs/batch).
2. Runs `activations()` **single-threaded on thread 0** (`hmx.c:112`), converting the *same* `G.xb` buffer 3× for Q/K/V and 2× for Gate/Up while threads 1–5 wait at the barrier.
**Changes:**
- Acquire `HAP_compute_res_hmx_lock(vtcm_ctx)` **once** on thread 0 at the start of `gemma_thread()` when `PASS_HMX` is set, and unlock once at the end (set `bias = mxmem2(sc)` once). Add a flag `hmx_locked` to `struct hmx_product` so `hmx_rows` skips per-call lock/unlock (leaving standalone `aether_dsp_hmx_gemm` / `hmx_product` unchanged).
- Split `activations()` out of `hmx_rows()`:
  - Parallelize `activations()` across all `T` threads (split `r` or `b` across `t = 0..T-1`), followed by 1 barrier.
  - In `g_product()`, call parallel `activations()` **once** before looping over `r[0..nr]` (`q, k, v` and `gate, up` reuse the VTCM activation tiles in `A_AT` without re-packing!).
- **Gate:** `dsp_gemma` 1-chunk `batch` PPL/KL bit-identical (same arithmetic, just no redundant packing/locking); existing Qwen `dsp_ppl` HMX unchanged.
- **Measure:** `dsp_gemma` stage profile (`S_QKV`, `S_GATE_UP`, `S_WO`, `S_DOWN`, `S_PLE_*`) and `pp128` tok/s.

### D3. HMX Prompt Attention (`S = Q·K^T`, `O = P·V`) for Long Contexts
**Why:** DSP prompt drops from 193 tok/s @ 128 → 105 tok/s @ 2048 because `attend_all()` (`dsp/gemma.c:478`) runs attention on **HVX** (`attend_stream` / `attend_one_ddr`), not HMX.
**Changes:**
- For `PASS_HMX` when `n >= 32` (and `n_kv_heads == 1` or per K/V head):
  - Tile `Q` (32 query rows × `hs`, e.g., 4 tokens × 8 heads = 32 rows, or 32 tokens × 1 head) into HMX activation tiles in `A_AT`, and tile `K` blocks of 64–128 positions into HMX weight tiles in `W_AT`.
  - Compute `S = Q · K^T` on HMX (32×32 fp16 tiles), apply causal + sliding window mask and online softmax in HVX (`vmath_hvx.h`), convert `P` to fp16 activation tiles, and compute `O = P · V` on HMX.
  - Keep `attend_all()` as fallback for `n < 32` or decode/few.
- **Gate:** `dsp_gemma ... window` (640 tokens across sliding window 512) and `dsp_gemma ... 1 batch` PPL/KL within 0.005 of HVX attention.
- **Measure:** `dsp_ppl` prefill at 128, 512, 1024, 2048 tokens.

### D4. 2-Group `pair_rows` for Q8_0 (Classifier = 22% of Decode!) & Q4_K/Q6_K (`dsp/qx_hvx.h`, `dsp/aether_dsp.c`)
**Why:** In `dsp/aether_dsp.c:464`, `qx_rows()` only uses 2-group `pair_rows` for `F_Q4_0`. Gemma 4's 262,144-row Q8_0 classifier (7.3 ms = **22% of decode**) falls through to `group_rows_n_q8_0(..., n=1)`, processing 1 group at a time with exposed `vrmpy` latency and 2× `x` loads.
**Changes:**
- Implement `pair_rows_q8_0` (2 groups of 32 rows interleaved, dual accumulator chains `a0`/`a1`, reading `xq`/`xd`/`xs` once per block) and `pair_rows_q4_k` in `dsp/qx_hvx.h`.
- Wire them into `qx_rows()` in `dsp/aether_dsp.c` for `n == 1` with the same double-buffered VTCM DMA pipeline as `q4_0_rows`.
- **Gate:** `hexagon-sim` golden tests (`sim_qx_rows_n_matches_reference`) + `dsp_gemma` decode PPL/KL bit-identical.
- **Measure:** `dsp_gemv` on `[262144, 1536]` Q8_0 and `S_CLS` stage in `dsp_gemma`.

### D5. Compact f16 Scales in DSP Weight Layouts (`dsp/q4_0_hvx.h`, `dsp/qx_hvx.h`, `src/kernels/hexagon.rs`)
**Why:** Storing f32 scale vectors inflates DRAM bandwidth on a bandwidth-bound decode unit: Q4_0 **+11%** (5 vs 4.5 vecs), Q8_0 **+6%** (9 vs 8.5 vecs), Q4_K **+33%** (6 vs 4.5 vecs), Q6_K **+52%** (10 vs 6.56 vecs).
**Changes:**
- Pack scales for a **pair of 32-row groups** (64 rows) into **1 HVX vector of 64 fp16 values** (128 bytes total = 64 bytes/group), unpacked in `pair_rows` via `Q6_Wqf32_vmpy_VhfVhf(scales_hf, one)` (1 cycle for both groups' f32 scale vectors!).
  - Q4_0 pair: `9` vectors instead of `10` (−10% DRAM bytes).
  - Q8_0 pair: `17` vectors instead of `18` (−5.6% DRAM bytes, −25 MB on classifier).
  - Q4_K pair: pack `d·scale` and `dmin·min` as 2 fp16 vectors per pair instead of 4 f32 vectors (`10` vecs instead of `12`, −17% DRAM bytes; or pack 6-bit scales directly for −25%).
- Update `repack_q4_0` / `repack_qx` in `src/kernels/hexagon.rs` and `hmx_tiles.h` to read the compact scale vector.
- **Gate:** `sim_qx_rows_n_matches_reference`, `sim_hmx_weight_tiles_match_gguf`, `dsp_ppl` on Qwen + SmolLM2, `dsp_gemma` Q4_0 & Q4_K_M PPL/KL (check fp16 scale rounding — Q4_0/Q8_0 scales are natively fp16 in GGUF so this is **exact**!).
- **Measure:** `dsp_gemma` Q4_0 and Q4_K_M decode tok/s + peak PSS.

### D6. Parallelize `n == 1` Norms / GELU / Quantize & Reduce Decode Barriers (`dsp/gemma.c`)
**Why:** For `n == 1`, `ROWS` in `dsp/gemma.c` executes `norm_add`, `norm_to`, `quantize_q8_0`, and `gelu_rows` on **1 of 6 threads** while 5 threads idle at `qurt_barrier_wait` (~15% of decode time across ~460 barriers).
**Changes:**
- Add a parallel 2-phase `norm_add_and_next_norm_q8` helper for `n == 1`:
  - Each thread `t` computes partial sum-of-squares over its slice of `dim / 32` vectors (48 / 6 = 8 vectors/thread), writes to `float ss[MAX_THREADS]` in `gstep`, 1 barrier, then each thread normalizes + adds + computes next-norm partial sum-of-squares, 1 barrier, then each thread writes `xb` and `quantize_q8_0` for its 8 blocks!
  - Even simpler first step: keep the tiny `sum_sq` (48 vectors = 1.5 KB in L1) redundant on every thread (costs < 1 µs, **zero barrier needed!**), and then each thread `t` only writes + quantizes its own `dim / 32 / T` blocks! That **eliminates the extra barrier AND parallelizes `quantize_q8_0` and `gelu_rows` across all 6 threads!**
- Also parallelize `gelu_rows` + `quantize_q8_0` for `ple_dim = 256` (8 blocks across threads).
- **Gate:** `dsp_gemma` decode PPL/KL bit-identical.
- **Measure:** `S_ADD_ATTN`, `S_ADD_FFN`, `S_PLE_GELU`, `S_ADD_PLE` in `dsp_gemma`.

---

## 4. Track C: CPU (Oryon / NEON + i8mm)

Primary files:
- `crates/aether/src/model/transformer.rs`
- `crates/aether/src/model/gguf.rs`
- `crates/aether/src/kernels/neon.rs` & `neon_quant.rs` & `mod.rs`
- `crates/aether/src/pool.rs`
- `crates/aether/src/weight.rs`

Profiler tools already in repo:
- `AETHER_POOL_PROFILE=1` (built into `pool.rs`!)
- `simpleperf` (`cpu-cycles:u`)
- `bench/examples/bench_suite.rs`

### C1. Eliminate 28 MB/Token Sliding-Window `memcpy` in CPU Decode (`model/transformer.rs:1972–1981`)
**Why:** On every decode token, for all 28 sliding-window layers, `Transformer::step()` copies up to `512 × 256` K and V rows from the ring buffer into `slide_k`/`slide_v` (**28 MB/token** in f32, 14 MB in f16) on 1 thread — and **re-copies layer 13's exact same cache 16 times** for layers 15–34!
**Changes:**
- **Step C1a (quick, zero kernel risk):** Track `last_slide_src: Option<usize>` per token in `step()`. When `window.is_some()` and `!own` and `last_slide_src == Some(src)`, skip the ring copy and reuse `slide_k`/`slide_v` directly (eliminates 16 of 28 copies immediately = −16 MB/token).
- **Step C1b (zero-copy ring attention):** When `pos < ring` (no wrap yet), attend directly over `key_cache[layer_off..]` with `0` copy! When wrapped (`pos >= ring`), attend over the two contiguous ring segments `[head..ring]` and `[0..head]` using the existing `attention_group_parts` + `attention_merge` (zero `memcpy` for all 28 layers!).
- **Gate:** `gemma4_matches_transformers`, `gemma_window`, `aether perplexity` bit-close at depth > 512.
- **Measure:** `bench_suite` Gemma 4 Q4_0 `tg64 @ d512` and `d2048` (expect biggest win at d512+).

### C2. Native ARMv8.6 `bfdot` BF16 GEMV for `per_layer_model_proj` (`model/gguf.rs`, `weight.rs`, `kernels/neon.rs`)
**Why:** `per_layer_model_proj` (`[8960, 1536]`) is BF16 (27.5 MB) in GGUF, currently widened to f32 (55 MB) at load (`gguf.rs:596`). SM8750 Oryon supports `bf16` (`vbfdotq_f32`).
**Changes:**
- Add `Weight::BF16(AlignedU16Buf)` (or keep raw BF16 bytes in `Weight`), loaded without widening on aarch64 when `std::arch::is_aarch64_feature_detected!("bf16")`.
- Write a 4-row NEON `gemv4_bf16` using `vbfdotq_f32` (converting the input vector `x` once to BF16 per call: 1536 floats = 3 KB in L1!). Halves memory traffic for `per_layer_model_proj` (55 → 27.5 MB/token) and saves 27.5 MB RSS.
- **Gate:** numpy golden for BF16 GEMV; `gemma4_matches_transformers` & Q4_0 PPL/KL unchanged.
- **Measure:** `AETHER_POOL_PROFILE=1` on `ple_inputs` call site + `bench_suite` Q4_0 `tg64`.

### C3. Quantize Q4_K_M's 70 F32 PLE Matrices (`inp_gate` / `proj`) to Q8_0 (or BF16) on CPU
**Why:** In `simpleperf` (`phase-gemma4.md`), f32 GEMV is **8.2%** of Q4_K_M decode cycles (vs 2.6% on Q4_0) because those 70 matrices stay F32 (110 MB) on CPU while GPU and DSP already convert them to Q8_0 (29 MB) under gate S4.
**Changes:**
- Check S4's accuracy gate: on CPU, BF16 (`bfdot` from C2) keeps 55 MB with zero quantization loss, while Q8_0 shrinks to 29 MB (KL moved +0.0068 in S4 when combined with activation rounding). Test both BF16 and Q8_0 on `aether perplexity` (20 chunks) and `bench_suite` Q4_K_M `tg64`; ship whichever passes the accuracy gate with the best speed.
- **Gate:** Q4_K_M 20-chunk PPL and KL within llama.cpp's error bar.
- **Measure:** `bench_suite` Gemma 4 Q4_K_M `tg64 @ d0, d512`.

### C4. Cut Thread-Pool Wait/Wake Overhead (~16–17% of Decode Cycles)
**Why:** `simpleperf` showed `pool` wait/wake is **16.3% (Q4_0)** and **16.9% (Q4_K_M)** of decode cycles.
**Changes:**
- Run `AETHER_POOL_PROFILE=1` on Gemma 4 E2B decode (Q4_0 and Q4_K_M) to rank the exact call sites by `wait + gap`.
- Likely top offenders & fixes:
  1. Small PLE matrices (`inp_gate` `[256, 1536]`, `proj` `[1536, 256]`): wake fewer threads (e.g., 2–3 prime/perf cores or a single combined job) when `rows * cols` is below a threshold, instead of paying a 6-thread barrier for ~200 KB of weights.
  2. Fuse `post_attn_norm + add + ffn_norm` and `post_ffn_norm + add` into the tail of `wo` / `down` (or parallelize the norm+quantize step inside the next GEMV's pool job) so the calling thread doesn't do serial work while workers spin.
- **Gate:** `gemma4_matches_transformers` + PPL bit-identical.
- **Measure:** `AETHER_POOL_PROFILE=1` wait/gap reduction + `bench_suite` `tg64`.

### C5. MTP Speculative Decode (`plans/gemma4-mtp.md`) on Top of `few-row-decode` (`7e4e682`)
**Why:** At ~36–40 tok/s Q4_0, CPU decode is near SM8750's LPDDR5X bandwidth ceiling (~55–60 GB/s). The `few-row-decode` kernels (`gemv4_q4_0x4_t`) just landed in `7e4e682` and evaluate 2–4 tokens at ~1.1–1.5× the cost of 1 token.
**Changes:** Follow `plans/gemma4-mtp.md` to wire Google's MTP draft head into `Transformer` and verify 2–4 draft tokens per pass through `forward_few`.

---

## 5. Recommended Execution Order

Execute in this order (highest impact per engineering hour, with independent verification at each step):

1. **G0 → G1 → G2 → G3 → G4 → G5** (GPU Decode: 19 → 32+ tok/s; fixes the worst gap in the engine)
2. **D0 → D1 → D2 → D3** (NPU Prefill: 193/105 → 350+/300+ tok/s; unblocks `plans/prompt-speed.md` P8)
3. **G6 → G7** (GPU Prefill: Q4_K_M 3–4× faster; Q4_0 325 → 400+ tok/s)
4. **D4 → D5 → D6** (NPU Decode: 24.5 → 32–36+ tok/s at lower power than CPU)
5. **C1 → C2 → C3 → C4 → C5** (CPU Decode: 36.4 → 40+ tok/s plain, 55–70+ tok/s with MTP)

---

## 6. Progress Tracker

| Step | Track | Status | Commit | Phone Result (old → new) | Accuracy Gate |
| --- | --- | --- | --- | --- | --- |
| G0 | GPU | done | — | baseline from `7e4e682`: Q4_0 decode 23.1 / 20.3 / 17.2 tok/s at depth 0 / 512 / 2048, Q4_K_M 19.3 / 18.2 / 16.1, Q4_K_M prompt 67 | — |
| G1 | GPU | kept | `525a198` | off (`ple-cpu`): decode -12 % / -5 % (Q4_0, depth 0 / 512), -5 % / -2 % (Q4_K_M) | PC and phone: KL within +0.01 |
| G2 | GPU | kept | `a148724` | off (`q4-f32`): Q4_0 decode -13 % / -4 % | PC and phone: KL within +0.01 |
| G3 | GPU | taken out (flat) | `a148724`, out in `f21104f` | `lanes32`: within ±3 % at 512 and 2048, no consistent side | — |
| G4 | GPU | kept | `dacef4b` | off (`no-fuse`): 3-7 % slower at 512, 1-2 % at 2048 | PC and phone: KL within +0.01 |
| G5 | GPU | f16 KV kept; window-only chunks taken out (flat); `spin` stays off | `7e15de7`, chunks out in `f21104f` | `kv-f32` ~1 % slower (and twice the cache); `all-chunks` flat; `spin` +8-13 % speed for ~30 % more charge per token | PC: Q4_0 decode KL 0.3366 (was 0.3379); window check passes at 512 on the phone |
| G6 | GPU | kept; the classifier's int8 layout (`cls-t`) taken out | `78694ad`, `cls-t` out in `beccb44` | Q4_K_M prompt 67 → 248 tok/s; off (`kquant-qx`) decode -15 % at depth 0; `cls-t` on: -31 % (Q4_0) | phone: Q4_K_M prompt KL 0.1655 → 0.1747 over 4 chunks (+0.0092) |
| G7 | GPU | taken out (slower / flat) | `ee6fbd1`, `8db6773`, reverted in `beccb44`, `c6ee32f` | prompt variants 67 / 100 against 312 tok/s; 8 layers a submit 313 against 319 (Q4_0, 512) | — |
| D0 | NPU | done | — | baseline from `7e4e682`: Q4_0 prompt 131, decode 25.6 / 24.1 / 22.8; Q4_K_M 122, 18.4 / 17.8 / 17.0 | — |
| D1 | NPU | kept | `408cf6e` | off (`ple-cpu`): prompt -22 % / -19 %, decode -10 % / -9 % (Q4_0 / Q4_K_M) | phone: KL within +0.01 |
| D2 | NPU | kept | `93dc8c9` | `no-stream` not timed on its own; with D4/D5 the rest of decode's gain (D1 + D6 explain ~18 of 29-55 %) | phone: KL within +0.01 |
| D3 | NPU | kept | `52410a8` | off (`hvx-attn`): prompt -34 % / -29 % | simulator 71 cases; phone KL within +0.01 |
| D4 | NPU | kept | `fe3e1a9` | not switchable; part of the decode gain | phone: KL within +0.01 |
| D5 | NPU | kept | `a68472c` | not switchable; part of the decode gain | phone: KL within +0.01 |
| D6 | NPU | kept | `a5e5bff` | off (`one-thread-rows`): decode -8 % / -6 % | phone: KL within +0.01 |
| C1 | CPU | kept | `2cfe72f` | together with C2-C4: Q4_0 decode 35.7 → 37.6 / 29.4 → 32.2 / 24.2 → 28.5; Q4_K_M 34.4 → 36.6 / 28.2 → 31.5 / 23.2 → 27.6 | Gemma 3 logits identical past the wrap |
| C2 | CPU | kept | `7119085` (with C3) | see C1 | phone: Q4_0 decode KL 0.3349 → 0.3370, Q4_K_M 0.1565 → 0.1485 |
| C3 | CPU | kept | `7119085` (with C2) | see C1 | as C2 |
| C4 | CPU | wide-head attention kept; row pieces taken out (flat) | `ff60abc`, pieces out in `f21104f` | `wide-heads` off: 8-10 % slower at 2048; `row-pieces` within 0.5 ms | numpy goldens; QEMU tests |
| C5 | CPU | measured with `gemma4-mtp` merged in (`gemma4-perf-mtp`) | — | Q4_0, 3 drafts: 1.14-1.68x by prompt; Q4_K_M 0.94-1.26x | see plans/gemma4-mtp.md |

Branch `gemma4-perf` (from `7e4e682`), not merged or pushed. Targets: CPU Q4_K_M decode ≥ 32 met (36.6); CPU Q4_0 ≥ 40 missed (37.6). Phone results and conditions: `../Aether/results/gemma4-perf/summary.md`.
