# Graph Report - kv-f16-cache  (2026-11-13)

## Corpus Check
- 246 files · ~410,219 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 52 file(s) not represented in the graph (top: .comp 28, (none) 13, .xml 2)

## Summary
- 4287 nodes · 11163 edges · 227 communities (191 shown, 36 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 761 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `5a37332e`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- aether-capi/src/lib.rs
- Transformer
- dsp/gemma.rs
- serve.rs
- src/chat.rs
- Config
- whisper.rs
- moonshine.rs
- aether_jni.c
- qwen3tts.rs
- kernels/mod.rs
- vision.rs
- golden
- Aether
- gpu.rs
- splat_f
- dsp.rs
- Gpu
- Path
- AlignedBuf
- sys
- Sampler
- uint32
- Weight
- aether_dsp.c
- codec12hz.rs
- gpu/gemma.rs
- quant.rs
- SynthesizerTest.kt
- Args
- gemma_hvx.h
- hexagon.rs
- neon_quant.rs
- numpy
- api.rs
- aether.h
- decision.rs
- SafeTensors
- aether-cli/src/bench.rs
- monitor.rs
- host_golden
- Recorder
- model.c
- .load
- aether/src/lib.rs
- Error
- vulkan.rs
- Gguf
- ThreadPool
- MainActivity.kt
- Synthesizer
- dsp_ppl.rs
- kquant_bench.rs
- instant
- .push
- GpuModel
- hf.rs
- 6. Steps
- Plan: releases, and swapping Aether in for llama.cpp
- neon.rs
- Transcriber
- mmla4
- .generate_lookup
- Plan: decision models (Intern-Decision on Qwen3.5), image input, then Llama 3.2
- bench_suite.rs
- run
- audio.rs
- attention_head
- qx_hvx.h
- model/llama2c.rs
- sysfs.rs
- serve_check.py
- BlockQ8_0
- nfc.rs
- GgmlType
- Dsp
- fetch_models.sh
- pool.rs
- Engine
- x86.rs
- write_gguf
- Tensor
- 0.1.0 (unreleased)
- format/quantize.rs
- Text
- membench.rs
- Plan: more text architectures, speech in (STT), speech out (TTS), and whether MoE now
- json
- eval.rs
- Session
- Mmap
- Shared
- affinity.rs
- json.rs
- 4. Steps
- spm_bpe.rs
- gemma.c
- 4. Steps
- random
- Json
- .value
- DspModel
- repacked_rows_dequantize_like_row_major
- bytelevel.rs
- Plan: the next six pieces of work
- kquant-phone.sh
- io
- sim_qx_rows_n_matches_reference
- session.rs
- bw_sweep.rs
- Format
- image.rs
- scalar.rs
- Tensors
- Tokenizer
- Gemma 4 on the DSP: the checks owed on the phone
- Gemma 4: everything still owed on the phone
- Handoff, 2026-11-07: where the library split and the llama.cpp migration stand
- 4. Steps
- 3. Steps
- gen_vision_goldens.py
- vision_lfm3.rs
- run.rs
- examples/chat.rs
- QuestionKind
- GpuNet
- msrv
- Plan: close Gemma 4 on every backend (CPU finish, GPU, DSP)
- f32_to_f16
- Rows
- Where the engines differ
- steps
- build
- hf_dump_qwen3tts.py
- super
- perplexity.rs
- plot_sweep.py
- compare.py
- aether/build.rs
- hmx_weight_tiles
- GpuSession
- with
- Aether
- gen_nfc_tests.py
- hf_dump_whisper.py
- CLAUDE.md
- images.rs
- Stats
- Rerunning the comparison
- Images in chat (LFM3-VL)
- release.yml
- lfm3-a0.sh
- Contributing
- wav.rs
- `aether serve`: an OpenAI-compatible server
- jobs
- test
- aar
- jobs
- gpu-pp-vs-llamacpp.sh
- lfm3-a7.sh
- prefill-ab.sh
- tts_quality.py
- compare.sh
- vk_bandwidth.rs
- .at
- .encode_plain
- Getting started
- Releasing
- release
- opt-ab.sh
- phase4-sweep.sh
- C API
- android
- Kind
- qwen_like_split
- Decision models
- flash-checks.sh
- phase7-bench.sh
- plan-checks.sh
- main
- Finish
- PreTokenizer
- Backends
- on
- version
- phase1-runs.sh
- logits.rs
- Fetch
- BlockQ5_0x4
- Info
- Architecture
- docker
- lint
- backends-bench.sh
- model-speed.sh
- main
- migrate-check.sh
- main
- main
- penalty_text_golden.sh
- c_enum
- hmx_tokens
- Plan
- adb-run.sh
- android-native.sh
- perfetto-trace.sh
- qemu-run.sh
- stories15m_goldens.sh
- aether-bench
- aether-capi
- aether-cli
- aether-infer

## God Nodes (most connected - your core abstractions)
1. `golden()` - 144 edges
2. `Weight` - 123 edges
3. `ThreadPool` - 96 edges
4. `Config` - 89 edges
5. `Gpu` - 88 edges
6. `max_errors()` - 83 edges
7. `AlignedBuf` - 70 edges
8. `Transformer` - 62 edges
9. `host_golden()` - 56 edges
10. `Aether` - 53 edges

## Surprising Connections (you probably didn't know these)
- `0. Update, later on 2026-11-07 (seshu's decisions taken)` --references--> `Aether`  [INFERRED]
  plans/HANDOFF-2026-11-07.md → android/aether/src/main/java/dev/aether/Aether.kt
- `3. Commits and branches` --references--> `Aether`  [INFERRED]
  plans/HANDOFF-2026-11-07.md → android/aether/src/main/java/dev/aether/Aether.kt
- `6. Open decisions for seshu` --references--> `Aether`  [INFERRED]
  plans/HANDOFF-2026-11-07.md → android/aether/src/main/java/dev/aether/Aether.kt
- `The split (`Aether/plans/open-source-library.md`)` --references--> `Aether`  [INFERRED]
  plans/HANDOFF-2026-11-07.md → android/aether/src/main/java/dev/aether/Aether.kt
- `Design` --references--> `Message`  [INFERRED]
  plans/next-six.md → android/aether/src/main/java/dev/aether/Aether.kt

## Import Cycles
- 2-file cycle: `crates/aether/src/model/dsp.rs -> crates/aether/src/model/dsp/gemma.rs -> crates/aether/src/model/dsp.rs`
- 2-file cycle: `crates/aether/src/api.rs -> crates/aether/src/decision.rs -> crates/aether/src/api.rs`
- 2-file cycle: `crates/aether/src/model/gpu.rs -> crates/aether/src/model/gpu/gemma.rs -> crates/aether/src/model/gpu.rs`
- 2-file cycle: `crates/aether/src/model/vision.rs -> crates/aether/src/model/vision_lfm3.rs -> crates/aether/src/model/vision.rs`
- 2-file cycle: `crates/aether/src/format/imatrix.rs -> crates/aether/src/model/transformer.rs -> crates/aether/src/format/imatrix.rs`
- 2-file cycle: `crates/aether/src/kernels/mod.rs -> crates/aether/src/kernels/scalar.rs -> crates/aether/src/kernels/mod.rs`

## Communities (227 total, 36 thin omitted)

### Community 0 - "aether-capi/src/lib.rs"
Cohesion: 0.08
Nodes (91): aether_chat(), aether_chat_prompt_len(), aether_chat_vision(), aether_chat_vision_prompt_len(), aether_close(), aether_decide(), aether_decide_images(), aether_detokenize() (+83 more)

### Community 1 - "Transformer"
Cohesion: 0.06
Nodes (42): CpuParts, activate(), add_bias(), ATTN_CHUNK, Batch, bias_rope(), Cache, F16 (+34 more)

### Community 2 - "dsp/gemma.rs"
Cohesion: 0.03
Nodes (69): ATT, ATT_STRIDE, BATCH, CAP, CLS, CLS_FMT, CONV, DIM (+61 more)

### Community 3 - "serve.rs"
Cohesion: 0.10
Nodes (39): ApiError, App, audio(), audio_places(), body(), common_headers(), completion(), decide() (+31 more)

### Community 4 - "src/chat.rs"
Cohesion: 0.07
Nodes (40): chatml(), chatml_messages(), ChatTemplate, ChatMl, Lfm3, Llama3, Qwen3, Qwen35 (+32 more)

### Community 5 - "Config"
Cohesion: 0.05
Nodes (28): Activation, GeluTanh, SwiGlu, Arch, ARCHES, Config, DeltaShape, EmbedScale (+20 more)

### Community 6 - "whisper.rs"
Cohesion: 0.09
Nodes (37): layer_norm(), add(), Attn, bad(), bias_gelu(), check_decoder(), check_encoder(), check_timestamps() (+29 more)

### Community 7 - "moonshine.rs"
Cohesion: 0.08
Nodes (30): add(), bad(), check_model(), check_prefixes(), conv(), DecAttn, DecLayer, DecMlp (+22 more)

### Community 8 - "aether_jni.c"
Cohesion: 0.19
Nodes (32): cstr(), free_messages(), Java_dev_aether_Aether_nativeChat(), Java_dev_aether_Aether_nativeChatPromptLen(), Java_dev_aether_Aether_nativeChatVision(), Java_dev_aether_Aether_nativeChatVisionPromptLen(), Java_dev_aether_Aether_nativeClose(), Java_dev_aether_Aether_nativeContext() (+24 more)

### Community 9 - "qwen3tts.rs"
Cohesion: 0.09
Nodes (29): argmax(), cases(), code_predictor_matches_qwen_tts(), CODEC_PREFIX, CodecIds, DIR, drift(), generation_matches_qwen_tts() (+21 more)

### Community 10 - "kernels/mod.rs"
Cohesion: 0.11
Nodes (42): file(), sim_gemma_attention_matches_numpy(), sim_gemma_elementwise_matches_numpy(), sim_lfm3_conv_matches_numpy(), sim_program(), arr(), attention_cases(), attention_group_matches_numpy() (+34 more)

### Community 11 - "vision.rs"
Cohesion: 0.09
Nodes (36): Geometry, Patches, patches(), bias_gelu(), add(), axial_rotation(), bad(), Block (+28 more)

### Community 12 - "golden"
Cohesion: 0.11
Nodes (44): gemma4_layout(), lfm3_layout(), plan(), refuses_other_models(), bad(), check_llama32_gguf(), check_logits(), check_qwen3_q8() (+36 more)

### Community 13 - "Aether"
Cohesion: 0.12
Nodes (7): Aether, Image, Message, OnText, Pixels, Stats, The layers

### Community 14 - "gpu.rs"
Cohesion: 0.07
Nodes (24): Batched, main(), Kernel, main(), Buffer, MatQ, MatQ4_0, MatQT (+16 more)

### Community 15 - "splat_f"
Cohesion: 0.12
Nodes (31): even_odd_to_halves(), f32_to_f16_bits(), f32_to_hf(), hf_even_odd(), hf_to_f32(), attend_ddr(), attn_block_head(), attn_exp() (+23 more)

### Community 16 - "dsp.rs"
Cohesion: 0.05
Nodes (44): ATT, ATTN_CY_OFF, ATTN_CY_PARTS, ATTN_CY_STRIDE, BATCH, CLS, CLS_FMT, DIM (+36 more)

### Community 17 - "Gpu"
Cohesion: 0.13
Nodes (5): Gpu, groups_for(), Kernel, Result, vkr()

### Community 18 - "Path"
Cohesion: 0.07
Nodes (24): main(), usage(), HELP, main(), named(), die(), fail(), help() (+16 more)

### Community 19 - "AlignedBuf"
Cohesion: 0.07
Nodes (17): ALIGN, AlignedBuf, AlignedBuf16, chunks_can_be_shared_across_threads(), empty_buffer_gives_empty_slice(), empty_buffer_is_aligned_and_drops_cleanly(), f16_buffer_is_aligned_zeroed_and_writable(), huge_length_is_rejected() (+9 more)

### Community 20 - "sys"
Cohesion: 0.08
Nodes (7): main(), main(), main(), main(), resid(), main(), resid()

### Community 21 - "Sampler"
Cohesion: 0.09
Nodes (13): bad_input_is_an_error(), check_logits(), draft_sampling_keeps_the_distribution(), Penalties, penalties_and_min_p_match_llama_cpp(), penalties_change_the_greedy_choice(), rng_range(), sample_cdf() (+5 more)

### Community 22 - "uint32"
Cohesion: 0.15
Nodes (29): aether_dsp_add(), aether_dsp_add_shared(), aether_dsp_close(), aether_dsp_hvx_units(), aether_dsp_open(), aether_dsp_ping(), aether_dsp_q4_0_gemv(), aether_dsp_read_bw() (+21 more)

### Community 23 - "Weight"
Cohesion: 0.08
Nodes (22): load_any(), AttentionWeights, LayerWeights, Mixer, Attention, Conv, DeltaNet, PleWeights (+14 more)

### Community 24 - "aether_dsp.c"
Cohesion: 0.09
Nodes (15): dma_copy(), dma_copy_2d(), dma_wait(), dma_wait_copy(), gemv_thread(), q4_0_rows(), qx_rows(), qx_rows_n() (+7 more)

### Community 25 - "codec12hz.rs"
Cohesion: 0.12
Nodes (18): bad(), Block, CHUNK, CHUNK_FRAMES, Codec, codec_matches_qwen_tts(), CodecStream, Conv (+10 more)

### Community 26 - "gpu/gemma.rs"
Cohesion: 0.11
Nodes (17): Attn, Conv, GemmaGpu, Layer, lfm3_long_prompt_matches_transformers(), lfm3_prompt_matches_decode(), mat(), Mixer (+9 more)

### Community 27 - "quant.rs"
Cohesion: 0.14
Nodes (34): BlockQ4_K, BlockQ4_Kx4, BlockQ5_K, BlockQ6_K, BlockQ6_Kx4, dequantize_q4_k(), dequantize_q4_kx4(), dequantize_q5_k() (+26 more)

### Community 28 - "SynthesizerTest.kt"
Cohesion: 0.09
Nodes (5): SynthesizerTest, TranscriberTest, VisionChatTest, Progress, Steps

### Community 29 - "Args"
Cohesion: 0.10
Nodes (13): Args, Cpu, cpu_order(), Device, escapes(), Kind, Cpu, Dsp (+5 more)

### Community 30 - "gemma_hvx.h"
Cohesion: 0.10
Nodes (29): gate_heads_hvx(), gelu_rows(), head_norm_rope(), norm_add(), rms_inv(), rmsnorm_hvx(), short_conv_range(), silu_rows() (+21 more)

### Community 31 - "hexagon.rs"
Cohesion: 0.07
Nodes (27): ADD, ADD_SHARED, Arg, CDSP_DOMAIN_ID, DSP_LIB, DSPRPC_CONTROL_UNSIGNED_MODULE, FASTRPC_MAP_FD, GEMMA_LOAD (+19 more)

### Community 32 - "neon_quant.rs"
Cohesion: 0.14
Nodes (31): dot4(), dot4_q4_0_q8_0(), dot4_q4_k_q8_k(), dot4_q4_k_q8_k_x4(), dot4_q5_0_q8_0(), dot4_q6_k_q8_k(), dot4_q6_k_q8_k_x4(), dot4_q8_0_q8_0() (+23 more)

### Community 33 - "numpy"
Cohesion: 0.11
Nodes (17): attention_causal_ref(), attention_window_ref(), f32(), gate_ref(), main(), rmsnorm_heads_ref(), rope_partial_ref(), rope_ref() (+9 more)

### Community 34 - "api.rs"
Cohesion: 0.07
Nodes (19): core_ranges(), find(), HYBRID_STEPS, Idle, LANGUAGE_CODES, Model, moonshine_small_transcriber_matches_the_reference(), moonshine_transcriber_matches_the_reference() (+11 more)

### Community 35 - "aether.h"
Cohesion: 0.07
Nodes (18): finish_name(), main(), turn(), fail(), main(), AetherAudioCallback, AetherImage, AetherMessage (+10 more)

### Community 36 - "decision.rs"
Cohesion: 0.11
Nodes (32): bad_requests_are_refused(), check_images(), check_model(), compile(), expand_images(), Expanded, f32_images_match_the_reference(), f32_matches_transformers() (+24 more)

### Community 37 - "SafeTensors"
Cohesion: 0.10
Nodes (16): bad(), bf16_to_f32(), bf16_widening_is_exact(), Dtype, BF16, F16, F32, f16_known_values() (+8 more)

### Community 38 - "aether-cli/src/bench.rs"
Cohesion: 0.12
Nodes (25): build_commit(), cpu_info(), csv(), fields(), HELP, iso_time(), json(), json_str() (+17 more)

### Community 39 - "monitor.rs"
Cohesion: 0.14
Nodes (13): constant_power_integrates_to_power_times_time(), counter_energy_uses_the_window_between_steps(), interesting_zones(), Monitor, read_sample(), Report, report(), Sample (+5 more)

### Community 40 - "host_golden"
Cohesion: 0.13
Nodes (20): bad(), bytes_of(), collected_imatrix_matches_llama_imatrix(), Collector, f32s(), files(), Imatrix, imatrix_conversion_matches_llama_quantize_pure() (+12 more)

### Community 41 - "Recorder"
Cohesion: 0.18
Nodes (8): attention_per_token_matches_reference(), Commands, gemma_shaders_match_numpy(), lfm3_shaders_match_numpy(), MatQ4_0T, prompt_attention_matches(), push_u32(), Recorder

### Community 42 - "model.c"
Cohesion: 0.20
Nodes (27): aether_dsp_math_test(), argmax(), attend_pass(), attend_stream_range(), attend_token(), cy_add(), decode_thread(), dma_block() (+19 more)

### Community 43 - ".load"
Cohesion: 0.20
Nodes (19): a_draft_model_loads_once_and_runs_twice(), bad_input_returns_an_error(), clear_forgets_the_cache(), collect(), dsp_reuse_across_threads(), eval_and_sample_give_the_greedy_golden(), eval_refuses_to_step_back_a_conv_model(), gpu_generation_and_reuse() (+11 more)

### Community 44 - "aether/src/lib.rs"
Cohesion: 0.09
Nodes (17): Backend, Cpu, Dsp, Gpu, GpuWithCpuPrompt, ErrorKind, Backend, InvalidInput (+9 more)

### Community 45 - "Error"
Cohesion: 0.17
Nodes (8): detokenize(), Error, GenerateOptions, image_key(), render(), render_chat(), sampler(), validate()

### Community 46 - "vulkan.rs"
Cohesion: 0.18
Nodes (21): check(), attention_chunked_matches_reference(), attention_flash_matches_reference(), copy_shader_copies(), desc_type(), int8_products_match_goldens(), spirv!, MAX_SETS (+13 more)

### Community 47 - "Gguf"
Cohesion: 0.15
Nodes (12): bad(), Gguf, Reader, reads_llama_cpp_files(), TensorInfo, Value, Arr, Bool (+4 more)

### Community 48 - "ThreadPool"
Cohesion: 0.16
Nodes (22): is_k_quant(), linear_batch_on(), linear_many_batch_on(), linear_many_on(), matmul_on(), needs_q8_k(), quant_rows(), quant_rows_mmla() (+14 more)

### Community 50 - "Synthesizer"
Cohesion: 0.11
Nodes (14): OnAudio, Synthesizer, Aether docs, How it is checked, Shipping the model: one quantized GGUF, Text to speech, The command, The library (+6 more)

### Community 51 - "dsp_ppl.rs"
Cohesion: 0.11
Nodes (14): AT, compare(), main(), N, split(), window(), conditions(), few_at() (+6 more)

### Community 52 - "kquant_bench.rs"
Cohesion: 0.15
Nodes (18): main(), add(), Case, cases(), cols(), main(), measure(), per_row_bytes() (+10 more)

### Community 53 - "instant"
Cohesion: 0.10
Nodes (6): argmax(), AT, compare(), main(), N, main()

### Community 54 - ".push"
Cohesion: 0.17
Nodes (10): clock(), HELP, main(), check_moonshine_transcriber(), TranscribeOptions, Transcriber, transcriber_matches_the_reference(), TranscribeStream (+2 more)

### Community 55 - "GpuModel"
Cohesion: 0.11
Nodes (14): Bound, Bl, F16, GpuModel, HPart, Logits, All, Few (+6 more)

### Community 56 - "hf.rs"
Cohesion: 0.16
Nodes (24): bad(), check_qwen3(), Collect, config_from_json(), llama32(), llama32_long_positions_match_transformers(), llama32_matches_transformers(), load() (+16 more)

### Community 57 - "6. Steps"
Cohesion: 0.07
Nodes (26): 1. Why this model, and what we compare against, 2. The architecture, 3. What the engine has today, and what changes, 4. Scope, 5. References (correctness from these only), 6. Steps, 7. Risks, 8. What the review will check (+18 more)

### Community 58 - "Plan: releases, and swapping Aether in for llama.cpp"
Cohesion: 0.07
Nodes (26): 1. What `open-source-library.md` already covers, 2. What stands between today and "swap in for llama.cpp", 3.1 GitHub Releases (first; with R5 or right after), 3.2 crates.io, 3.3 Install script, 3.4 Homebrew, 3.5 Later: PyPI, Termux, Docker, Maven Central, 3. Release venues (+18 more)

### Community 59 - "neon.rs"
Cohesion: 0.13
Nodes (23): gelu_tanh(), softcap(), swiglu(), dot_row(), exp_neg(), exp_shift(), f16_to_f32(), gelu_tanh() (+15 more)

### Community 60 - "Transcriber"
Cohesion: 0.11
Nodes (16): Transcriber, How it is checked, Speech to text, The command, The library, 3.1 Which models, 3.2 What is new, 3.3 F as done (2026-11-11, branch `whisper-stt`) (+8 more)

### Community 61 - "mmla4"
Cohesion: 0.19
Nodes (23): mmla4(), tile(), unpack_k4(), interleave4(), KBlock4, load_q8_0(), mmla4(), mmla4_k() (+15 more)

### Community 62 - ".generate_lookup"
Cohesion: 0.22
Nodes (9): draft_length_adapts(), draft_model_decoding_gives_llama2c_greedy_text(), Drafter, DraftLen, lfm3_draft_decoding_keeps_the_greedy_text(), Lookup, lookup_decoding_gives_llama2c_greedy_text(), lookup_draft() (+1 more)

### Community 63 - "Plan: decision models (Intern-Decision on Qwen3.5), image input, then Llama 3.2"
Cohesion: 0.08
Nodes (22): Aether on Android, Build and install, Put a model on the phone, Settings on screen, 0. What a decision model is, and which ones, 1.1 From transformers `qwen3_5` and Qwen3.5-0.8B's `config.json`, 1.2 Steps, 1. Part A — the Qwen3.5 architecture (text), on the CPU (+14 more)

### Community 64 - "bench_suite.rs"
Cohesion: 0.14
Nodes (13): Engine, Cpu, Dsp, Gpu, jstr(), main(), median(), peak_rss() (+5 more)

### Community 65 - "run"
Cohesion: 0.11
Nodes (14): Ask, Event, Done, Failed, Text, Job, Prompt, Chat (+6 more)

### Community 66 - "audio.rs"
Cohesion: 0.17
Nodes (12): C, features_match_the_processor(), Fft, fft_of_a_cosine_is_two_bins(), get(), hz_to_mel(), LogMel, long_features_match_the_processor() (+4 more)

### Community 67 - "attention_head"
Cohesion: 0.13
Nodes (20): attention_group(), attention_group_window(), attention_head(), attention_head_window(), f16_rows_match_f32_rows(), f16_to_f32(), f32_to_f16(), Row (+12 more)

### Community 68 - "qx_hvx.h"
Cohesion: 0.21
Nodes (15): block_acc(), block_dot(), group_rows_n(), pair_rows(), prefetch(), q4_0_rows_n_on(), bit4(), group_rows_n_q4_k() (+7 more)

### Community 69 - "model/llama2c.rs"
Cohesion: 0.19
Nodes (16): Activations, bad(), batched_prefill_matches_llama2c(), batched_prefill_run(), Collect, Cursor, greedy_matches_llama2c_at_every_layer(), load() (+8 more)

### Community 70 - "sysfs.rs"
Cohesion: 0.17
Nodes (14): Battery, AndroidService, Sysfs, cmd_battery_get(), command_output(), cpu_cur_freq_khz(), cpu_max_freq_khz(), cpu_scaling_max_freq_khz() (+6 more)

### Community 71 - "serve_check.py"
Cohesion: 0.14
Nodes (10): chat(), chat_stream(), check(), main(), post(), shape(), sse(), ask() (+2 more)

### Community 72 - "BlockQ8_0"
Cohesion: 0.17
Nodes (20): dot1(), dot_q4_0_q8_0(), dot_q4_0_q8_0_sdot(), dot_q5_0_q8_0(), dot_q5_0_q8_0_sdot(), dot_q8_0_q8_0(), dot_q8_0_q8_0_sdot(), has_dotprod() (+12 more)

### Community 73 - "nfc.rs"
Cohesion: 0.11
Nodes (20): ccc(), compose_pair(), decompose(), known_cases(), L_BASE, L_COUNT, matches_python_unicodedata(), N_COUNT (+12 more)

### Community 74 - "GgmlType"
Cohesion: 0.10
Nodes (13): GgmlType, BF16, F16, F32, Other, Q4_0, Q4_K, Q5_0 (+5 more)

### Community 75 - "Dsp"
Cohesion: 0.26
Nodes (4): Dsp, DspMatQ4_0, Result, words()

### Community 76 - "fetch_models.sh"
Cohesion: 0.23
Nodes (22): decision(), fetch(), gemma3(), gguf(), gguf_of(), hf_model(), imatrix(), imatrix_of() (+14 more)

### Community 77 - "pool.rs"
Cohesion: 0.17
Nodes (11): a_refused_pin_still_runs(), cores(), every_share_runs_once_per_job(), Job, Line, parked_workers_wake_up(), Shared, SPIN (+3 more)

### Community 78 - "Engine"
Cohesion: 0.15
Nodes (11): dsp(), Engine, Cpu, Dsp, Gpu, gpu(), ImageSpan, load_engine() (+3 more)

### Community 79 - "x86.rs"
Cohesion: 0.17
Nodes (17): matmul(), matmul_batch(), matmul_batch_on(), matmul_batch_rows_scalar(), threaded_matmuls_are_bit_identical(), matmul(), matmul_batch(), attention_head() (+9 more)

### Community 80 - "write_gguf"
Cohesion: 0.15
Nodes (15): bad(), bytes_of(), configs(), converted(), converter(), head_convert(), meta(), Pending (+7 more)

### Community 81 - "Tensor"
Cohesion: 0.14
Nodes (8): from_vec_rejects_wrong_length(), get_set_roundtrip_and_row_major_order(), index_of_2_3_1_is_79(), out_of_range_index_panics(), row_major_strides(), size_in_bytes(), strides_are_products_of_dims_to_the_right(), Tensor

### Community 82 - "0.1.0 (unreleased)"
Cohesion: 0.10
Nodes (20): Role, ASSISTANT, SYSTEM, USER, 0.1.0 (unreleased), Backends, Changelog, Decoding (+12 more)

### Community 83 - "format/quantize.rs"
Cohesion: 0.20
Nodes (16): bad(), bytes_of(), floats(), is_matrix(), order_key(), q4_k_m_types(), quantize(), quantize_with() (+8 more)

### Community 84 - "Text"
Cohesion: 0.13
Nodes (6): llama3_prompts_start_with_one_bos(), Session, Text, Hf, Llama2c, Spm

### Community 85 - "membench.rs"
Cohesion: 0.14
Nodes (15): add(), copy(), copy_scale_add(), Kernel, Add, .ALL, Copy, Read (+7 more)

### Community 86 - "Plan: more text architectures, speech in (STT), speech out (TTS), and whether MoE now"
Cohesion: 0.10
Nodes (20): 0. What the engine runs today, and the rule for adding a family, 1. Part D — the architecture table, then Llama 3.2 and Qwen3 (text) — S each, 2. Part E — Gemma 3 (270M, 1B, 4B text) — S, 4.1 Which models, 4.2 Steps, 4. Part G — text to speech (TTS) — L, 5. Part H — LFM3's audio and vision models — M each, 6. Part I — mixture of experts: not now (+12 more)

### Community 87 - "json"
Cohesion: 0.17
Nodes (8): build_prompt(), cpu_model(), main(), models(), one(), post(), summary(), main()

### Community 88 - "eval.rs"
Cohesion: 0.18
Nodes (8): argmax(), BaseFile, log_probs(), log_probs_normalise(), perplexity(), perplexity_vs_base(), Score, self_comparison_is_zero()

### Community 89 - "Session"
Cohesion: 0.13
Nodes (3): model_eog(), Session, Decision

### Community 90 - "Mmap"
Cohesion: 0.13
Nodes (7): Mmap, Mapped, Mapped<T>, Store, Mapped, Owned, Store<T>

### Community 91 - "Shared"
Cohesion: 0.15
Nodes (10): dsp_adds_arrays_with_hvx(), dsp_adds_shared_buffers(), dsp_answers_a_ping(), dsp(), dsp_hmx_gemm_matches_reference(), dsp_maps_gemma_sized_buffers(), dsp_q4_0_gemv_matches_reference(), dsp_reads_every_word() (+2 more)

### Community 92 - "affinity.rs"
Cohesion: 0.14
Nodes (8): main(), per_call(), current_cpu(), parse_cpu_list(), parses_singles_ranges_and_newline(), pin_current_thread(), pinning_moves_the_thread(), rejects_core_beyond_cpu_set()

### Community 93 - "json.rs"
Cohesion: 0.16
Nodes (8): integers_for_shapes_and_ids(), parses_model_files(), python_dumps(), python_float(), python_floats(), python_string(), scalars_and_nesting(), string_escapes_and_surrogates()

### Community 94 - "4. Steps"
Cohesion: 0.11
Nodes (17): 1. Why, 2. The math (for the notes), 3. Scope, 4. Steps, 5. What the review will check, 6. References, F0. Baseline at depth (measure first), F1. A reference for causal grouped-query attention, and a GPU test with today's shaders (+9 more)

### Community 95 - "spm_bpe.rs"
Cohesion: 0.18
Nodes (6): bad(), corpus_check(), gemma3_matches_hf_tokenizers_on_corpus(), gemma4_matches_hf_tokenizers_on_corpus(), merges_from_scores(), Tokenizer

### Community 96 - "gemma.c"
Cohesion: 0.34
Nodes (15): attend_all(), attend_one_ddr(), attend_stream(), attn_block(), g_argmax(), g_product(), g_runs(), g_stream() (+7 more)

### Community 97 - "4. Steps"
Cohesion: 0.12
Nodes (16): 1. Why this model, 2. The architecture, from `modeling_lfm3.py` and the GGUF header, 3. Scope, 4. Steps, 5. What the review will check, 6. References, A0. References and files (PC; adds nothing to the engine), A1. Config and weights for a mixed stack (+8 more)

### Community 98 - "random"
Cohesion: 0.21
Nodes (5): main(), main(), main(), main(), main()

### Community 99 - "Json"
Cohesion: 0.14
Nodes (11): finite_number(), options(), py_str(), Json, Arr, Bool, Int, Null (+3 more)

### Community 101 - "DspModel"
Cohesion: 0.22
Nodes (5): scale_inplace(), DspModel, few_matches_decode(), few_tokens_get_the_decode_logits(), q4km_hmx_prompt_matches_few_greedy()

### Community 102 - "repacked_rows_dequantize_like_row_major"
Cohesion: 0.20
Nodes (14): gemv4_q4_0x4(), gemv4_q8_0x4(), load_q4_0x4(), load_q8_0x4(), BlockQ4_0x4, BlockQ8_0x4, dequantize_q4_0(), dequantize_q4_0x4() (+6 more)

### Community 103 - "bytelevel.rs"
Cohesion: 0.21
Nodes (15): check_corpus(), gguf_tokenizer_matches_hf_tokenizers(), lfm2_matches_hf_tokenizers_on_corpus(), lfm3_gguf_tokenizer_matches_hf_tokenizers(), llama3_matches_hf_tokenizers_on_corpus(), LLAMA_BPE_REGEX, llama_bpe_regex_cases(), llama_bpe_split() (+7 more)

### Community 104 - "Plan: the next six pieces of work"
Cohesion: 0.12
Nodes (15): 0. Rules for every task, Goal, Plan: the next six pieces of work, Starting point, Status, Steps, Steps, Steps (+7 more)

### Community 105 - "kquant-phone.sh"
Cohesion: 0.33
Nodes (14): CARGO_TARGET_DIR, conditions(), has(), kbench(), ktest(), llama(), ppl(), profile() (+6 more)

### Community 106 - "io"
Cohesion: 0.19
Nodes (6): BOS, decode_inverts_encode(), encode_matches_llama2c_on_corpus(), EOS, Tokenizer, tokenizer()

### Community 107 - "sim_qx_rows_n_matches_reference"
Cohesion: 0.25
Nodes (11): DspFormat, Q4_0, Q4_K, Q5_0, Q6_K, Q8_0, q8_0_layout(), repack_q4_0() (+3 more)

### Community 108 - "session.rs"
Cohesion: 0.17
Nodes (8): dsp_lookup_keeps_the_greedy_text(), DspSession, .BATCH, generates_llama2c_text_and_stops_on_request(), gpu_argmax_matches_the_logits(), SpmFamily, Gemma3, Gemma4

### Community 109 - "bw_sweep.rs"
Cohesion: 0.30
Nodes (7): Args, Arrays, main(), measure(), parse_args(), print_conditions(), sizes()

### Community 110 - "Format"
Cohesion: 0.20
Nodes (6): Format, F32, Q4_0, Q4_K_M, Q5_0, Q8_0

### Community 111 - "image.rs"
Cohesion: 0.23
Nodes (11): Axis, axis(), bicubic(), finish(), Image, python_rounding(), resize(), resize_to_the_same_size_is_a_copy() (+3 more)

### Community 112 - "scalar.rs"
Cohesion: 0.22
Nodes (11): add_inplace(), attention_group_part(), attention_head(), rmsnorm(), rope_adjacent(), rope_adjacent_div(), rope_halves(), rope_halves_pairs() (+3 more)

### Community 113 - "Tensors"
Cohesion: 0.24
Nodes (6): rows(), bad(), Convert, Tensors, Gguf, Safetensors

### Community 114 - "Tokenizer"
Cohesion: 0.24
Nodes (4): bad(), bytes_to_unicode(), merge_ranks(), Tokenizer

### Community 115 - "Gemma 4 on the DSP: the checks owed on the phone"
Cohesion: 0.14
Nodes (13): 0. Setup, 1. Existing models unchanged (gate), 2. Decode accuracy, from DDR (C4), 3. Streamed attention, prompt pass and few-token pass (C2, C5, C6), 4. Past the window, and the existing DSP tests on Gemma, 5. Memory, 6. Speed against llama.cpp (C7), 7. Record (+5 more)

### Community 116 - "Gemma 4: everything still owed on the phone"
Cohesion: 0.14
Nodes (13): 0. Before starting, 10. The app (D), 1. Kernels on NEON (numpy goldens), 2. Gemma tests on the phone, 3. The whole suite, all backends, 4. C0: can the DSP map Gemma's weights?, 5. CPU accuracy, memory and greedy text, 6. The GPU on the phone (B6) (+5 more)

### Community 117 - "Handoff, 2026-11-07: where the library split and the llama.cpp migration stand"
Cohesion: 0.14
Nodes (13): 0. Update, later on 2026-11-07 (seshu's decisions taken), 1. The repositories and plans, 2. Status by step, 3. Commits and branches, 4. Phone checks done 2026-11-06 (details: `Aether/results/release/README.md`), 5. The benchmark matrix (P2), aether vs llama.cpp, 6. Open decisions for seshu, 7. Exact next steps to finish, in order (+5 more)

### Community 118 - "4. Steps"
Cohesion: 0.14
Nodes (13): 1. Why, 2. What llama.cpp does differently, 3. Scope, 4. Steps, 5. What the review will check, 6. References, K0. Baseline and a kernel benchmark, K1. Cheap fixes inside today's format (+5 more)

### Community 119 - "3. Steps"
Cohesion: 0.14
Nodes (13): 1. Why, 2. Scope, 3. Steps, 4.1 Progress (2026-11-13), 4. What the review will check, 5. References, C0. Baseline (phone), C1. Conversion kernels against numpy (+5 more)

### Community 120 - "gen_vision_goldens.py"
Cohesion: 0.22
Nodes (9): compile_row(), main(), options(), requests(), draw_images(), font(), load_inference(), main() (+1 more)

### Community 121 - "vision_lfm3.rs"
Cohesion: 0.23
Nodes (10): expand_image_tokens(), argmax(), EOS, gap(), get(), lfm3_vl_bf16_matches_transformers(), lfm3_vl_q8_0_answers_as_transformers(), QUESTION (+2 more)

### Community 122 - "run.rs"
Cohesion: 0.37
Nodes (11): check_sampling(), contains(), HELP, main(), neutral_values_are_off(), other_flags_are_left_alone(), out_of_range_values_are_caught_before_the_load(), parse() (+3 more)

### Community 123 - "examples/chat.rs"
Cohesion: 0.24
Nodes (6): cores(), main(), parse(), Print, main(), Print

### Community 124 - "QuestionKind"
Cohesion: 0.19
Nodes (9): Answer, Compiled, Field, Profile, QuestionKind, Choice, Noul, Score (+1 more)

### Community 125 - "GpuNet"
Cohesion: 0.19
Nodes (4): GpuNet, Gemma, Uniform, Options

### Community 126 - "msrv"
Cohesion: 0.22
Nodes (13): steps, steps, msrv, steps, name, runs-on, steps, timeout-minutes (+5 more)

### Community 127 - "Plan: close Gemma 4 on every backend (CPU finish, GPU, DSP)"
Cohesion: 0.15
Nodes (12): 0. Where Gemma 4 stands, and what "closed" means, 10. Branches and order of work, 2. Design decisions (shared by B and C), 3. How correctness is checked (external references only), 4. Part A: finish the CPU (needs the phone), 5. Part S: shared groundwork (PC), 6. Part B: the GPU (Vulkan), 7. Part C: the DSP (Hexagon) (+4 more)

### Community 128 - "f32_to_f16"
Cohesion: 0.26
Nodes (12): quantize_q8_0(), cases(), f16_rounding_is_round_to_nearest_even(), f32_to_f16(), load(), quantize_q4_0(), quantize_q4_0_row(), quantize_q5_0() (+4 more)

### Community 129 - "Rows"
Cohesion: 0.18
Nodes (9): by_rows(), Rows, BF16, F32, Q4_0, Q4_K, Q5_K, Q6_K (+1 more)

### Community 131 - "Where the engines differ"
Cohesion: 0.17
Nodes (12): Backends and offload, Checking a migration, Generation (`run`), Moving from llama.cpp, Not here yet, Perplexity, Quantization, Serving (`serve`) (+4 more)

### Community 132 - "steps"
Cohesion: 0.26
Nodes (12): steps, steps, GH_TOKEN, steps, steps, env, id, if (+4 more)

### Community 133 - "build"
Cohesion: 0.17
Nodes (12): name, needs, runs-on, strategy, timeout-minutes, name, os, target (+4 more)

### Community 134 - "hf_dump_qwen3tts.py"
Cohesion: 0.26
Nodes (7): codec_taps(), f32(), main(), on_codec_head(), on_cp_head(), on_cp_model(), on_talker_model()

### Community 135 - "super"
Cohesion: 0.29
Nodes (8): boundary(), find(), param(), parse(), Part, reads_curl_form_bodies(), cache_line_matches_aligned_buf(), dcache_line_bytes()

### Community 136 - "perplexity.rs"
Cohesion: 0.36
Nodes (7): finish(), HELP, main(), open(), plain(), progress(), vs_base_file()

### Community 137 - "plot_sweep.py"
Cohesion: 0.33
Nodes (3): load(), main(), size_label()

### Community 138 - "compare.py"
Cohesion: 0.29
Nodes (5): backend_class(), cell(), load(), main(), test_name()

### Community 139 - "aether/build.rs"
Cohesion: 0.33
Nodes (7): dsp(), glslc(), main(), run(), shaders(), git(), main()

### Community 140 - "hmx_weight_tiles"
Cohesion: 0.40
Nodes (6): hmx_weight_tiles(), pair_f32(), tile_pair(), to_f16_pairs(), load(), main()

### Community 142 - "with"
Cohesion: 0.20
Nodes (10): with, distribution, java-version, key, merge-multiple, name, path, pattern (+2 more)

### Community 143 - "Aether"
Cohesion: 0.20
Nodes (10): Aether, Backends, measured, Building, Examples, Install, License, Models, Quick start (+2 more)

### Community 144 - "gen_nfc_tests.py"
Cohesion: 0.31
Nodes (4): main(), category_ranges(), main(), nfc_tables()

### Community 145 - "hf_dump_whisper.py"
Cohesion: 0.27
Nodes (5): main(), read_wav(), main(), read_wav(), synthetic()

### Community 146 - "CLAUDE.md"
Cohesion: 0.22
Nodes (7): Commands, Correctness, Layout, PC memory, Project, Rules, Target phone

### Community 147 - "images.rs"
Cohesion: 0.42
Nodes (6): decode(), from_data_url(), open(), png_round_trip(), tests_png_data_url(), messages_read_as_openai_sends_them()

### Community 148 - "Stats"
Cohesion: 0.28
Nodes (6): Finish, EndOfGeneration, Length, Stopped, StopString, Stats

### Community 149 - "Rerunning the comparison"
Cohesion: 0.22
Nodes (9): Benchmarks, How runs are taken, Raw data, Repeats and reporting, Rerunning the comparison, Same everything, recorded, The matrix, The scripts (+1 more)

### Community 150 - "Images in chat (LFM3-VL)"
Cohesion: 0.22
Nodes (9): C and Kotlin, How an image becomes tokens, How it was checked, Images in chat (LFM3-VL), Limits, Rust, The CLI, The server (+1 more)

### Community 151 - "release.yml"
Cohesion: 0.22
Nodes (8): env, CARGO_TERM_COLOR, name, on, push, permissions, contents, tags

### Community 152 - "lfm3-a0.sh"
Cohesion: 0.42
Nodes (8): conditions(), llama_perplexity(), pc(), phone(), lfm3-a0.sh script, wait_caps(), wait_cool(), wake()

### Community 153 - "Contributing"
Cohesion: 0.25
Nodes (7): Benchmarks, Contributing, How to add a model, License, Running the tests, Style, The two rules

### Community 154 - "wav.rs"
Cohesion: 0.46
Nodes (7): formats_and_channels(), header(), jfk_matches_the_reference_samples(), read(), Wav, write(), written_files_read_back()

### Community 155 - "`aether serve`: an OpenAI-compatible server"
Cohesion: 0.25
Nodes (8): `aether serve`: an OpenAI-compatible server, Checked with Open WebUI v0.13.3 on 2026-11-13, Checking it against llama-server, Docker, Endpoints, Flags, Not here yet, Slots, cores and the KV cache

### Community 156 - "jobs"
Cohesion: 0.25
Nodes (7): concurrency, cancel-in-progress, group, env, CARGO_TERM_COLOR, jobs, name

### Community 157 - "test"
Cohesion: 0.25
Nodes (8): AETHER_REQUIRED_GOLDENS, test, env, name, name, runs-on, steps, timeout-minutes

### Community 158 - "aar"
Cohesion: 0.25
Nodes (8): env, name, needs, runs-on, timeout-minutes, env, VERSION, aar

### Community 159 - "jobs"
Cohesion: 0.25
Nodes (8): needs, uses, jobs, ci, publish-dry-run, name, needs, runs-on

### Community 160 - "gpu-pp-vs-llamacpp.sh"
Cohesion: 0.32
Nodes (3): cool(), run(), gpu-pp-vs-llamacpp.sh script

### Community 161 - "lfm3-a7.sh"
Cohesion: 0.57
Nodes (6): conditions(), ours(), lfm3-a7.sh script, theirs(), wait_cool(), wake()

### Community 162 - "prefill-ab.sh"
Cohesion: 0.43
Nodes (6): caps_seen(), conditions(), run(), prefill-ab.sh script, start_caps(), wait_cool()

### Community 163 - "tts_quality.py"
Cohesion: 0.50
Nodes (6): cases(), distance(), main(), norm(), ref(), score()

### Community 164 - "compare.sh"
Cohesion: 0.52
Nodes (6): cool(), hottest(), compare.sh script, state(), unwake(), wake()

### Community 166 - ".at"
Cohesion: 0.29
Nodes (4): Row<'a>, gpt2_regex_cases(), gpt2_split(), words()

### Community 167 - ".encode_plain"
Cohesion: 0.33
Nodes (4): qwen2_regex_cases(), qwen2_split(), qwen35_regex_cases(), qwen35_split()

### Community 168 - "Getting started"
Cohesion: 0.29
Nodes (7): A model, Build, From Rust, Getting started, Several conversations, one model, Tests, The CLI

### Community 169 - "Releasing"
Cohesion: 0.29
Nodes (6): 1. Before the tag: the phone, 2. Before the tag: the PC and the text, 3. The tag, 4. After the workflow, Not built by the workflow, Releasing

### Community 170 - "release"
Cohesion: 0.29
Nodes (7): release, attestations, id-token, name, needs, permissions, runs-on

### Community 171 - "opt-ab.sh"
Cohesion: 0.52
Nodes (5): conditions(), reconnect(), run(), opt-ab.sh script, wait_cool()

### Community 172 - "phase4-sweep.sh"
Cohesion: 0.71
Nodes (6): conditions(), irq_delta(), irq_totals(), run(), phase4-sweep.sh script, wait_cool()

### Community 173 - "C API"
Cohesion: 0.33
Nodes (6): on_audio(), C API, Calls, Chat, Examples, Rules

### Community 174 - "android"
Cohesion: 0.33
Nodes (5): name, runs-on, timeout-minutes, android, 1. Why the GPU and DSP refuse today: every assumption Gemma 4 breaks

### Community 175 - "Kind"
Cohesion: 0.40
Nodes (6): Kind, kind(), Head, Layer, Raw, Table

### Community 176 - "qwen_like_split"
Cohesion: 0.53
Nodes (6): in_ranges(), is_letter(), is_mark(), is_number(), is_other(), qwen_like_split()

### Community 177 - "Decision models"
Cohesion: 0.33
Nodes (6): A request, Decision models, How it works, How to call it, Images, The answer

### Community 178 - "flash-checks.sh"
Cohesion: 0.73
Nodes (5): base(), conditions(), run(), flash-checks.sh script, wait_cool()

### Community 179 - "phase7-bench.sh"
Cohesion: 0.73
Nodes (5): conditions(), ours(), phase7-bench.sh script, theirs(), wait_cool()

### Community 180 - "plan-checks.sh"
Cohesion: 0.73
Nodes (5): conditions(), ours(), plan-checks.sh script, theirs(), wait_cool()

### Community 181 - "main"
Cohesion: 0.40
Nodes (4): main(), mixer(), resid(), f()

### Community 182 - "Finish"
Cohesion: 0.40
Nodes (5): Finish, CANCELLED, END_OF_TURN, LENGTH, STOP

### Community 183 - "PreTokenizer"
Cohesion: 0.40
Nodes (5): PreTokenizer, Gpt2, LlamaBpe, Qwen2, Qwen35

### Community 184 - "Backends"
Cohesion: 0.40
Nodes (5): Backends, CPU, GPU (Vulkan), Hexagon DSP, Speculative decoding

### Community 185 - "on"
Cohesion: 0.40
Nodes (5): on, pull_request, push, workflow_call, branches

### Community 186 - "version"
Cohesion: 0.40
Nodes (5): version, version, name, outputs, runs-on

### Community 187 - "phase1-runs.sh"
Cohesion: 0.70
Nodes (4): conditions(), run(), phase1-runs.sh script, wait_cool()

### Community 190 - "Fetch"
Cohesion: 0.50
Nodes (4): Fetch, Dma, L2, None

### Community 191 - "BlockQ5_0x4"
Cohesion: 0.67
Nodes (4): gemv4_q5_0x4(), load_q5_0x4(), BlockQ5_0x4, repack_q5_0()

### Community 193 - "Architecture"
Cohesion: 0.50
Nodes (3): A decode step on the CPU, Architecture, Correctness

### Community 194 - "docker"
Cohesion: 0.50
Nodes (4): name, runs-on, timeout-minutes, docker

### Community 195 - "lint"
Cohesion: 0.50
Nodes (4): lint, name, runs-on, timeout-minutes

### Community 196 - "backends-bench.sh"
Cohesion: 0.83
Nodes (3): conditions(), backends-bench.sh script, wait_cool()

### Community 197 - "model-speed.sh"
Cohesion: 0.83
Nodes (3): run(), model-speed.sh script, wait_cool()

### Community 198 - "main"
Cohesion: 0.67
Nodes (3): main(), logits(), per_layer()

## Knowledge Gaps
- **133 isolated node(s):** `SYSTEM`, `USER`, `ASSISTANT`, `LENGTH`, `END_OF_TURN` (+128 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1141 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **36 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `scenes()` connect `Path` to `sys`?**
  _High betweenness centrality (0.142) - this node is a cross-community bridge._
- **Are the 77 inferred relationships involving `golden()` (e.g. with `c_abi_chat_vision()` and `c_abi_chat_without_template()`) actually correct?**
  _`golden()` has 77 INFERRED edges - model-reasoned connections that need verification._
- **What connects `SYSTEM`, `USER`, `ASSISTANT` to the rest of the system?**
  _133 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `aether-capi/src/lib.rs` be split into smaller, more focused modules?**
  _Cohesion score 0.07780507780507781 - nodes in this community are weakly interconnected._
- **Why does `Aether` connect `Aether` to `C API`, `MainActivity.kt`, `0.1.0 (unreleased)`, `Handoff, 2026-11-07: where the library split and the llama.cpp migration stand`, `Finish`, `SynthesizerTest.kt`, `Plan: decision models (Intern-Decision on Qwen3.5), image input, then Llama 3.2`?**
  _High betweenness centrality (0.113) - this node is a cross-community bridge._
- **Should `Transformer` be split into smaller, more focused modules?**
  _Cohesion score 0.05871725383920506 - nodes in this community are weakly interconnected._
- **Why does `golden()` connect `golden` to `aether-capi/src/lib.rs`, `f32_to_f16`, `src/chat.rs`, `whisper.rs`, `moonshine.rs`, `kernels/mod.rs`, `vision.rs`, `GpuSession`, `dsp.rs`, `Sampler`, `gpu/gemma.rs`, `quant.rs`, `api.rs`, `decision.rs`, `SafeTensors`, `host_golden`, `Recorder`, `.load`, `vulkan.rs`, `Gguf`, `.push`, `hf.rs`, `.generate_lookup`, `audio.rs`, `model/llama2c.rs`, `nfc.rs`, `format/quantize.rs`, `eval.rs`, `Shared`, `json.rs`, `spm_bpe.rs`, `DspModel`, `bytelevel.rs`, `io`, `sim_qx_rows_n_matches_reference`, `session.rs`, `vision_lfm3.rs`?**
  _High betweenness centrality (0.061) - this node is a cross-community bridge._