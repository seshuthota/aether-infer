# The API AetherChat needs: errors, prompt progress, options per call

AetherChat (the app built on the AAR, `../aether-chat`) reviewed the
library's Kotlin API, C header and JNI bridge (2026-11-28) and found gaps
that made it work around the engine. Branch `app-api`.

| Step | What | State |
| --- | --- | --- |
| A1 | Errors an app can act on: `AETHER_ERR_UNSUPPORTED`, `AETHER_ERR_CONTEXT`, `aether_last_error_code()`; `AetherException` with a kind; the GPU/DSP refuse a model with no path up front | done (`7040c08`) |
| A2 | `Finish.UNKNOWN` instead of mapping an unknown finish to `LENGTH` | done (`7040c08`) |
| A3 | Prompt progress and stop: `on_prompt(done, total)` between chunks of `PROMPT_CHUNK` (256) new tokens; a stop is `Finish::Stopped` / `AETHER_FINISH_CANCELLED`, not an error; the chunks read stay in the cache for the next call | done |
| A4 | Options per call: `AetherOptions` + `aether_chat_opts` / `aether_chat_json_opts`; Kotlin `ChatOptions` (data class, nullable = the family's), `chat(messages, options, onPrompt, onText)` and `chatJson` the same | done |
| A5 | With lookup, min-p and the penalties are dropped and reported (`Stats::dropped`, `AetherStatsV2.dropped`, `Aether.Stats.dropped`), not refused | done |
| A6 | The chunks' cost on the phone's prompt speed (`prompt_chunks`) | done: LFM3 2048 tokens -0.6 % (256), +0.5 % (512); Supra 500 tokens -5.7 % (~9 ms) |
| — | Each family's sampling defaults in the engine (today LFM3's only; the app hard-codes the rest) | next |
| — | Reasoning as its own stream; memory estimate before loading; KV cache to disk; `Aether.version`; reading a GGUF's facts without loading | later |

## Prompt chunks (A3)

- Where a backend continues a prompt as it would run it whole, the prompt
  is read in chunks: the CPU (256), the GPU and the DSP on their own (256
  rounded up to their batch). A first prompt that is handed from one
  device to another (`GpuWithCpuDecode`, `GpuWithCpuPrompt`,
  `DspWithCpuDecode`) runs whole: later chunks would land on the other
  device. Images and clips run in one step. Each step is reported (0
  before, then after each).
- Each chunk joins the session's history once it is in the cache. A stop
  leaves the history at the chunks read, so the next call reuses them
  (`reusable` compares it with the new prompt as with any earlier turn);
  nothing cut off partway is reused. Lookup and draft decoding start from
  0 each call and keep nothing.
- `total` counts new tokens only: a follow-up turn's progress starts at 0.

## Checks

- Host: `api::tests::prompt_progress_stops_and_resumes` (Supra2.5 Q4_0: the
  reports, the first greedy token of the chunked prompt equal to `eval`'s
  over the whole prompt, a stop after one chunk and the next call's reply
  equal to a fresh session's, a follow-up turn's total),
  `lookup_drops_min_p_and_penalties`, `aether-capi`'s `c_abi_chat_opts`
  (21/21 with the rest).
- Phone: `SupraChatTest` (`chatsTwoTurns`, `refusesWithKinds`,
  `promptProgressStopsAndResumes`) passes. `ToolChatTest` and
  `VisionChatTest` (LFM3, 1 GB) did not run: the phone, with about 0.5 GB
  free and 7.6 GB in swap, froze the test package
  (`ACTION_PACKAGE_FREEZE dev.aether.test`) seconds into loading, twice.
- Prompt speed (`../Aether/results/app-api/`): LFM3-1.7B Q4_K_M, 2048
  tokens, alternated whole/chunked: -0.6 % with 256-token chunks, +0.5 %
  with 512 (noise). Supra2.5 Q4_0, 500 tokens: -5.7 %, about 9 ms of a 160
  ms prompt (a second pass).
