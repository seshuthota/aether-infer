# Plan: tool calling

Asked for on 2026-11-26 (the "later" list of 2026-11-25: after Q4 and the
media on the devices, T5 and tool calling), started while the phone is
away (M4's phone checks are owed, `plans/multimodal-devices.md`).

An app that embeds the engine gives the model tools (functions with JSON
Schema parameters); the model answers with calls to them; the app runs
them and hands back the results; the model answers. Today `aether serve`
answers 400 for `tools` on purpose (`docs/serve.md`), and the API has no
way to pass them.

## What the models do

Every family renders tools, calls and results its own way, in its Jinja
`chat_template`; the engine renders templates by hand and checks them
against transformers' `apply_chat_template` (`chat.rs`), and tools follow
the same rule. The formats, read from the templates in `hostdata/`:

| Family | Tools in the prompt | A call | A result |
| --- | --- | --- | --- |
| LFM3 (1.7B, VL, Audio) | `<tools>` with one `tojson` line per function, appended to the system turn | `<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n...</function>\n</tool_call>`; strings raw, the rest `tojson` | a `tool` turn, `<tool_response>\n...\n</tool_response>`; consecutive results of one call id merged |
| Qwen3, Qwen2.5 | a `# Tools` preamble in the system turn, one `tojson` line per tool | `<tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>` | `<tool_response>` inside a `user` turn, consecutive results in one |
| Qwen3.5 | to read | `<tool_call>` | to read |
| Llama 3.2 | the tools as JSON in the first user turn (`tools_in_user_message`) | bare JSON `{"name": ..., "parameters": ...}` | an `ipython` turn |
| Gemma 4 | its own declarations | `<\|tool_call>call:NAME{...}` | to read |
| Gemma 3, SmolLM2 | none (refused) | | |

`tojson` is Python's `json.dumps(x, ensure_ascii=False)`: keys in order,
`", "` and `": "`, non-ASCII as is. `format::json::Json::to_python` already
writes the indented form for Decision; a compact form is added.

## Design

- **API** (`api.rs`, mirrored in the C ABI): `Tool` (a function: name,
  description, JSON Schema parameters, kept as the JSON the caller gave, in
  its key order, because the template prints it), `ToolCall { id, name,
  arguments }` (arguments a JSON object), `Role::Tool`, and on `Message`:
  `tool_calls` (an assistant's) and `tool_call_id` (a result's).
  `GenerateOptions::tools`. A reply that calls tools ends with
  `Finish::ToolCalls` and the calls in `Stats::tool_calls`; the streamed
  text stops before the call markup (it is never shown as text).
- **Rendering** per family in `chat.rs`, byte-for-byte against
  `apply_chat_template(messages, tools=...)` on a set of conversations:
  tools only; a call and its result; two calls in one turn; results for
  two calls; a call with no arguments; non-ASCII and nested arguments; a
  system message with tools; thinking on and off.
- **Parsing** per family: the call markup in the reply into `ToolCall`s,
  from the format the template itself writes (what the model was trained
  to produce). Streaming: text is held back from where a call's opening
  tag could begin. A malformed call stays text (the app sees what the
  model wrote). Checked on greedy replies of the real models on the PC
  against llama.cpp's server (`llama-server --jinja`, its `tool_calls`)
  for the same prompts, as numbers are checked elsewhere: llama.cpp is the
  reference, not a source.
- **serve**: `tools`, `tool_choice` `auto` (default) and `none`;
  `required` and a named function answer 400 (they need constrained
  decoding, a later step); `role: tool` messages and assistant
  `tool_calls` (their `arguments` string parsed); the reply's
  `message.tool_calls` (ids `call_<n>`), `finish_reason: "tool_calls"`;
  streamed as one `tool_calls` delta when the call is complete.

## Steps

| Step | What | Check |
| --- | --- | --- |
| T1 | API types; compact `tojson`; LFM3 rendering | goldens from `tools/tool_chat_golden.py` (transformers), byte-equal |
| T2 | LFM3 parsing; `chat` returns the calls; streaming holds back | unit tests on the template's own call text; greedy LFM3-1.7B Q4_K_M on the PC against llama-server's `tool_calls` |
| T3 | serve: request and reply, streaming | `tools/serve_tools_check.py`: T2's cases through both servers, plain and streamed |
| T4 | Qwen3 / Qwen2.5, then Qwen3.5 | as T1–T2 |
| T5 | Llama 3.2, Gemma 4 | as T1–T2 |
| T6 | C ABI (JSON in, JSON out), docs | C test; `docs/tools.md` |
| T7 | (later) `tool_choice: required` / named, by constrained decoding | |

## Progress

| Step | State |
| --- | --- |
| T1 | done (`a2466aa`): 11 rendering cases byte-equal to transformers |
| T2 | done: all 7 greedy replies (`tools/tool_reply_golden.py`) give llama-server's calls, arguments, text and finish (`lfm3_tool_calls_match_llama_server`, 213 s on the PC's 8 cores; with `cores: None` a text session is one thread, about 20 min) |
| T3 | done: the same 7 through `aether serve`, plain and streamed, equal to llama-server (`tools/serve_tools_check.py`, `bad 0`); reasoning stays in `content` (serve's existing behaviour, `docs/serve.md`), so the check compares the text after `</think>` |
| T4 | done: Qwen2.5 (its own `ChatTemplate::Qwen25`: ChatML, default system, Hermes tools), Qwen3 and Qwen3.5 render the 11 cases byte-equal to transformers; Qwen2.5/Qwen3 calls parse as Hermes JSON (`parse_hermes`), Qwen3.5's as LFM3's XML with Python literals (`parse_xml(.., true)`). End to end against llama-server: Qwen3-1.7B Q8_0 and Qwen3.5-2B Q8_0, all 7 replies (and Qwen3 through `aether serve`, plain and streamed). Where llama.cpp (Q8_0) and transformers (F32) part on a near choice in a text reply, the golden keeps both and the engine's must be one of them: Qwen3's "2 + 2" then " =" (ours, transformers 68.8%) or " equals" (llama.cpp); "answer from a result" went llama.cpp's way |
| T5 | next |
