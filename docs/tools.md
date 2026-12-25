# Tool calls

A chat can offer the model functions to call. The model's own chat template
puts them in the prompt, the model answers with a call in its own format,
and Aether takes the call out of the reply: the app gets the function name
and its arguments as JSON, runs the function, and sends the result back in
the next turn. The model then answers from the result (or calls again).

Aether does not run anything itself and does not force a call: the model
decides whether to call (OpenAI's `tool_choice: "auto"`).

## Which models

| Family | Tools in the prompt | The model's call |
| --- | --- | --- |
| LFM3 (1.7B; not LFM3-Audio) | `<tools>` in the system turn | `<tool_call>` with `<function=..>` / `<parameter=..>` |
| Qwen2.5, Qwen3 | `# Tools` in the system turn | `<tool_call>` with `{"name", "arguments"}` |
| Qwen3.5 | `# Tools` in the system turn | as LFM3's, values as Python writes them |
| Dory2.0-4B | `# Tools` in the system turn, a tag per key | as Qwen3.5's |
| Llama 3.2 | in the first user message | bare `{"name", "parameters"}` |
| Gemma 4 | declarations in the system turn | `<\|tool_call>call:NAME{..}` |

Gemma 3 and SmolLM2 have no tools in their templates: a chat with tools is
refused (`ErrorKind::Unsupported`; `AETHER_ERR_LOAD` in C; a 400 from
`aether serve`). `Model::has_tools` (C: `aether_has_tools`) says which.

Two templates have rules of their own, followed as they are:

- **Llama 3.2** takes one call per assistant message. A conversation with
  two is refused as invalid (the template itself refuses it). Its date line
  is the template's fixed `26 Jul 2024`. Use the 3B: the 1B often writes
  calls in a shape no parser reads (`{"type": "function", "function":
  "get_weather", ...}`), and such a reply comes back as text.
- **Gemma 4** keeps the calls and the results inside the model's turn; a
  tool given as a bare function object (no `{"type": "function",
  "function": ...}` around it) is rendered as if wrapped.

## Rust

```rust
use aether::{GenerateOptions, Message, Model, Tool, Finish};

let model = Model::load("Qwen3-1.7B-Q8_0.gguf", &Default::default())?;
let mut session = model.session()?;
let weather = Tool::from_json(r#"{"type": "function", "function": {"name": "get_weather",
    "description": "The current weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}"#)?;
let opts = GenerateOptions { tools: vec![weather], ..Default::default() };

let mut messages = vec![Message::user("What's the weather in Paris?")];
let mut text = Vec::new();
let stats = session.chat(&messages, &opts, |piece| { text.extend_from_slice(piece); true })?;
if stats.finish == Finish::ToolCalls {
    // Each call: its name and arguments (a JSON object, as text).
    let calls: Vec<_> = stats.tool_calls.iter().enumerate()
        .map(|(n, c)| aether::ToolCall::new(Some(format!("call_{n}")), c.name.clone(), &c.arguments()))
        .collect::<Result<_, _>>()?;
    messages.push(Message::assistant_with_tool_calls(String::from_utf8_lossy(&text), calls));
    messages.push(Message::tool(Some("call_0".into()), r#"{"temperature": 21, "sky": "clear"}"#));
    // The next chat answers from the result.
}
```

The text streamed to the callback never holds the call's markup: text the
model writes before a call is streamed, and from the call on it is held
back and parsed when the reply ends. Markup that does not parse as a call
is streamed as text at the end, and the reply finishes as it would without
tools. A call inside a reasoning span is text.

`Message::list_from_json` and `Tool::list_from_json` read OpenAI's
`messages` and `tools` arrays, and `Message::to_json` writes a message in
OpenAI's form; the C function below uses them.

## C

```c
const char *reply;
AetherStatsV2 st = { .size = sizeof st };
int rc = aether_chat_json(session,
    "[{\"role\": \"user\", \"content\": \"What's the weather in Paris?\"}]",
    "[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", ...}}]",
    0.0f, 1.0f, 300, 1, on_text, user, &st, &reply);
if (rc == AETHER_OK && st.finish == AETHER_FINISH_TOOL_CALLS) {
    /* reply: {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0",
       "type": "function", "function": {"name": "get_weather",
       "arguments": "{\"city\": \"Paris\"}"}}]}
       Append it to the messages, then {"role": "tool", "tool_call_id":
       "call_0", "content": "..."} with the result, and call again. */
}
```

`reply` is owned by the session until the next `aether_chat_json` or
`aether_close`. Messages are text only here (images and audio go through
`aether_chat_vision` and `aether_chat_audio`, which take no tools yet).

## Android

The AAR has the same call: `Aether.chatJson(messages, tools, temperature,
topP, maxTokens, seed, onText)` returns a `JsonReply` whose `message` is
the reply in OpenAI's form and whose `stats.finish` is `TOOL_CALLS` when
the model called; `hasTools()` says whether the model renders tools.

```kotlin
val r = session.chatJson(messagesJson, toolsJson, 0f, 1f, 300, 1) { piece -> show(piece); true }
if (r.stats.finish == Aether.Finish.TOOL_CALLS) {
    // r.message: {"role": "assistant", "content": "", "tool_calls": [...]}
}
```

## The server

`aether serve` takes `tools`, `tool_choice` (`auto` or `none`), assistant
messages with `tool_calls` and `tool` messages, and answers with
`message.tool_calls` and `"finish_reason": "tool_calls"`, plain or
streamed: [serve.md](serve.md#tool-calls).

## Limits

- No forced calls: `tool_choice` `required` or a named function needs
  constrained decoding (planned, `plans/tool-calling.md` T7).
- LFM3-Audio refuses tools. LFM3-VL renders tools beside images through
  LFM3's template (Rust and the server), but that is not checked against a
  reference; in C, `aether_chat_vision` takes no tools.
- A small model may call when it need not (Llama 3.2-3B calls the weather
  tool for "What is 2 + 2?", as it does in llama.cpp) or write arguments as
  strings (`"limit": "3"`); the arguments come back as the model wrote them.

## How it was checked

- **The prompt**: for each family, 12 conversations (tools only, a system
  message, a call and its result, two calls, results in two messages, odd
  argument values, nested parameter schemas, reasoning before a call, a
  deferred tool, a pre-wrapped result, ids missing, a call with no tools)
  rendered byte for byte as transformers' `apply_chat_template` renders
  them with the model's own template (`tools/tool_chat_golden.py`).
- **The replies**: greedy replies of real models on the PC against
  llama.cpp's `llama-server --jinja` on the same GGUF
  (`tools/tool_reply_golden.py`): the same calls, arguments, text and
  finish for one call, two calls, integer and boolean arguments, a call not
  needed, an answer from a result, and reasoning on. LFM3-1.7B Q4_K_M,
  Qwen3-1.7B Q8_0, Qwen3.5-2B Q8_0 and Gemma 4 E2B Q4_K_M on all 7;
  Llama 3.2-3B Q8_0 on the 6 the server could read. Where llama.cpp and
  transformers (F32) choose differently on a near tie in a text reply
  (Qwen3: "2 + 2 =" or "2 + 2 equals"), the engine's text is one of the two.
- **The server**: the same requests through `aether serve` and
  `llama-server`, plain and streamed (`tools/serve_tools_check.py`): LFM3,
  Qwen3 and Llama 3.2-3B.
- **C**: `c_abi_chat_json_tools`, LFM3's call and its answer from a result
  through `aether_chat_json`, as llama-server's.
- **Android**: `ToolChatTest` (instrumented, on the phone): the same two
  through `chatJson`, and bad JSON refused.
