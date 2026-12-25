//! Chat prompts. Instruction-tuned models are trained on conversations in a
//! fixed text format; a plain question without it gets plain continuation
//! instead of an answer.
//!
//! Qwen2.5 and SmolLM2-Instruct use **ChatML**: every turn is
//! `<|im_start|>{role}\n{text}<|im_end|>\n`, and the prompt ends with an
//! open assistant turn for the model to complete. `<|im_start|>` and
//! `<|im_end|>` are special tokens (one id each), which the tokenizer
//! matches before splitting the text. The model ends its answer by
//! producing `<|im_end|>`. The two differ in the system message they put
//! first when the conversation has none, which the GGUF's
//! `tokenizer.chat_template` names ([`ChatTemplate::detect`]).

use crate::audio::Audio;
use crate::format::json::Json;
use crate::image::Image;

/// The system message Qwen2.5's template uses when none is given.
pub const QWEN_DEFAULT_SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/// Which template a byte-level BPE model's conversations are rendered in
/// (Gemma 4 has its own tokenizer and template, [`gemma4_messages`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatTemplate {
    /// Plain ChatML ([`chatml_messages`]), with the system message the
    /// template puts first when the conversation has none.
    ChatMl { default_system: Option<String> },
    /// Qwen2.5's ChatML ([`qwen25_messages`]): its default system message,
    /// and tools, calls and results in Hermes' JSON form.
    Qwen25 { default_system: String },
    /// Qwen3's ChatML with a reasoning block ([`qwen3_messages`]).
    Qwen3,
    /// Qwen3.5's ChatML with a reasoning block ([`qwen35_messages`]).
    Qwen35,
    /// LFM3's ([`lfm3_messages`]).
    Lfm3,
    /// Llama 3's ([`llama3_messages`]).
    Llama3,
    /// MiniCPM5's ChatML with a reasoning block ([`minicpm5_messages`]).
    MiniCpm5,
    /// Dory2's ChatML with a reasoning block ([`dory2_messages`]).
    Dory2,
    /// A template the engine does not render: rendering it as ChatML would
    /// give the model text it was never trained on, so chat is refused
    /// instead.
    Unsupported,
}

impl ChatTemplate {
    /// The template a model's Jinja `tokenizer.chat_template` describes.
    /// Without one, plain ChatML with no default system message (the format
    /// every byte-level BPE chat model the engine loads uses). The Jinja is
    /// not run: the engine's renderers are checked against HF
    /// `apply_chat_template`, and this only picks one of them.
    pub fn detect(jinja: Option<&str>, lfm3: bool) -> ChatTemplate {
        if lfm3 {
            return ChatTemplate::Lfm3;
        }
        let Some(t) = jinja else { return ChatTemplate::ChatMl { default_system: None } };
        if t.contains("<|start_header_id|>") && t.contains("<|end_header_id|>") {
            return ChatTemplate::Llama3;
        }
        if !t.contains("<|im_start|>") {
            return ChatTemplate::Unsupported;
        }
        // MiniCPM5's: like Qwen3's, `enable_thinking` false writes an empty
        // reasoning block, but its generation prompt otherwise opens one
        // (`<think>\n`), where Qwen3's leaves that to the model.
        if t.contains("enable_thinking is false") && t.contains("{{- '<think>\\n' }}") {
            return ChatTemplate::MiniCpm5;
        }
        // Dory2's generation prompt, with the reasoning off.
        if t.contains("<|im_start|>assistant\\n<think></think>") {
            return ChatTemplate::Dory2;
        }
        // Qwen3 and Qwen3.5 differ in the reasoning block's default: Qwen3
        // writes it unless `enable_thinking` is false, Qwen3.5 only when it
        // is true.
        if t.contains("enable_thinking is false") {
            return ChatTemplate::Qwen3;
        }
        // Qwen3.5's generation prompt: an empty reasoning block unless
        // `enable_thinking` is set.
        if t.contains("enable_thinking is defined and enable_thinking is true") {
            return ChatTemplate::Qwen35;
        }
        // Qwen2.5's: ChatML with its tools block (`<tools>`, and calls as
        // JSON in `<tool_call>`).
        let system = default_system(t);
        if let Some(d) = &system
            && t.contains("<tools>")
            && t.contains("<tool_call>")
        {
            return ChatTemplate::Qwen25 { default_system: d.clone() };
        }
        ChatTemplate::ChatMl { default_system: system }
    }

    /// Whether the engine renders this template's tools, calls and results.
    pub fn has_tools(&self) -> bool {
        matches!(
            self,
            ChatTemplate::Lfm3 | ChatTemplate::Qwen25 { .. } | ChatTemplate::Qwen3 | ChatTemplate::Qwen35 | ChatTemplate::Llama3 | ChatTemplate::Dory2
        )
    }

    /// The texts a call starts with in a reply.
    pub(crate) fn call_open(&self) -> &'static [&'static str] {
        use crate::toolcall::{CALL_OPEN, LLAMA3_CALL_OPEN, LLAMA3_PYTHON_TAG};
        match self {
            ChatTemplate::Llama3 => &[LLAMA3_CALL_OPEN, LLAMA3_PYTHON_TAG],
            _ => &[CALL_OPEN],
        }
    }

    /// What the template refuses to render with tools (its
    /// `raise_exception`s): Llama 3's one call a message, and its tools
    /// with no message after the system one to put them in.
    pub fn check_tools(&self, messages: &[Message], tools: &[Tool]) -> Result<(), String> {
        if *self != ChatTemplate::Llama3 {
            return Ok(());
        }
        if messages.iter().any(|m| m.tool_calls.len() > 1) {
            return Err("Llama 3's template takes one tool call a message".into());
        }
        let system = messages.first().is_some_and(|m| m.role == Role::System);
        if !tools.is_empty() && messages.len() == usize::from(system) {
            return Err("Llama 3's template puts the tools in the first user message, and there is none".into());
        }
        Ok(())
    }

    /// The calls in the text a reply wrote from its first `<tool_call>` on,
    /// in this template's format; `None` if it is not that.
    pub(crate) fn parse_tool_calls(&self, text: &str, tools: &[Tool]) -> Option<Vec<ToolCall>> {
        match self {
            ChatTemplate::Lfm3 => crate::toolcall::parse_xml(text, tools, false),
            ChatTemplate::Qwen35 | ChatTemplate::Dory2 => crate::toolcall::parse_xml(text, tools, true),
            ChatTemplate::Qwen25 { .. } | ChatTemplate::Qwen3 => crate::toolcall::parse_hermes(text),
            ChatTemplate::Llama3 => crate::toolcall::parse_llama3(text),
            _ => None,
        }
    }

    /// Whether the template reasons unless told not to (LFM3, Qwen3,
    /// MiniCPM5 and Dory2 do; Qwen3.5's `enable_thinking` is off unless set).
    pub fn thinks_by_default(&self) -> bool {
        matches!(self, ChatTemplate::Lfm3 | ChatTemplate::Qwen3 | ChatTemplate::MiniCpm5 | ChatTemplate::Dory2)
    }

    /// The conversation in this template, ready for the assistant's next
    /// message; `None` for [`ChatTemplate::Unsupported`]. `tools` only for a
    /// template that [`ChatTemplate::has_tools`].
    pub fn render(&self, messages: &[Message], tools: &[Tool], thinking: bool) -> Option<String> {
        Some(match self {
            ChatTemplate::ChatMl { default_system } => chatml_messages(messages, default_system.as_deref()),
            ChatTemplate::Qwen25 { default_system } => qwen25_messages(messages, tools, default_system),
            ChatTemplate::Qwen3 => qwen3_messages(messages, tools, thinking),
            ChatTemplate::Qwen35 => qwen35_messages(messages, tools, thinking),
            ChatTemplate::Lfm3 => lfm3_messages(messages, tools, thinking),
            ChatTemplate::Llama3 => llama3_messages(messages, tools),
            ChatTemplate::MiniCpm5 => minicpm5_messages(messages, thinking),
            ChatTemplate::Dory2 => dory2_messages(messages, tools, thinking),
            ChatTemplate::Unsupported => return None,
        })
    }
}

/// The literal system message a ChatML template writes when the
/// conversation has none: the text of a `<|im_start|>system\n...<|im_end|>`
/// string constant in the Jinja (with a `\n` escape or a real newline after
/// `system`), skipping the ones built from the messages.
fn default_system(jinja: &str) -> Option<String> {
    const OPEN: &str = "<|im_start|>system";
    let mut rest = jinja;
    while let Some(p) = rest.find(OPEN) {
        rest = &rest[p + OPEN.len()..];
        let Some(body) = rest.strip_prefix("\\n").or_else(|| rest.strip_prefix('\n')) else { continue };
        let Some(end) = body.find("<|im_end|>") else { continue };
        let text = &body[..end];
        if !text.is_empty() && !text.contains(['\'', '"', '{', '}', '+']) {
            return Some(text.replace("\\n", "\n"));
        }
    }
    None
}

/// Who wrote a message of a conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    /// A tool's result ([`Message::tool`]), for the call its
    /// [`Message::tool_call_id`] names.
    Tool,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// One message of a conversation, as the OpenAI API's `messages` carry
/// them: its text, and the pictures it shows (decoded RGB; only a model
/// loaded with a vision encoder takes them, see [`crate::api::Session::chat`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// The images, in order; the template puts them before the text.
    pub images: Vec<Image>,
    /// The audio clips, in order (16 kHz mono for LFM3-Audio); the
    /// template puts them before the text, after any images.
    pub audio: Vec<Audio>,
    /// An assistant message's calls to tools, after its text.
    pub tool_calls: Vec<ToolCall>,
    /// A [`Role::Tool`] message: the id of the call it answers.
    pub tool_call_id: Option<String>,
}

/// A function the model may call: OpenAI's `{"type": "function",
/// "function": {...}}` or the function object itself (`name`,
/// `description`, `parameters` as a JSON Schema). Kept as given, keys in
/// order: the templates print it as it is.
#[derive(Debug, Clone, PartialEq)]
pub struct Tool {
    /// The function object.
    function: Json,
    /// The tool object around it, when given (`defer_loading` may be set
    /// there).
    outer: Option<Json>,
}

impl Tool {
    /// A tool from its JSON (an object with a string `name`, or one whose
    /// `function` is).
    pub fn from_json(text: &str) -> Result<Tool, crate::api::Error> {
        let bad = |m: &str| crate::api::Error::invalid(format!("a tool: {m}"));
        let v = Json::parse(text).map_err(|e| bad(&e.to_string()))?;
        let (function, outer) = match v.get("function") {
            Some(f) => (f.clone(), Some(v)),
            None => (v, None),
        };
        if function.as_object().is_none() || function.get("name").and_then(Json::as_str).is_none_or(str::is_empty) {
            return Err(bad("expected an object with a string \"name\" (or a \"function\" that is one)"));
        }
        Ok(Tool { function, outer })
    }

    pub fn name(&self) -> &str {
        self.function.get("name").and_then(Json::as_str).unwrap_or_default()
    }

    /// The function object as the caller gave it.
    pub fn function_json(&self) -> String {
        self.function.to_python_compact()
    }

    /// The tool as given (the outer object when there is one): what the
    /// Qwen templates print.
    fn as_given(&self) -> &Json {
        self.outer.as_ref().unwrap_or(&self.function)
    }

    /// The JSON Schema `type` of parameter `arg`, if the tool gives one.
    pub(crate) fn parameter_type(&self, arg: &str) -> Option<&str> {
        self.function.get("parameters")?.get("properties")?.get(arg)?.get("type")?.as_str()
    }

    /// LFM3's `defer_loading`: a tool the template leaves out of the list
    /// (the app hands it over later in a tool result).
    fn deferred(&self) -> bool {
        let on = |v: Option<&Json>| v.is_some_and(truthy);
        on(self.function.get("defer_loading")) || on(self.outer.as_ref().and_then(|o| o.get("defer_loading")))
    }
}

/// A call to a tool: its function's name and its arguments (a JSON object,
/// keys in order). `id` ties a [`Role::Tool`] result to it.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    arguments: Json,
}

impl ToolCall {
    /// `arguments`: a JSON object (`{}` for none).
    pub fn new(id: Option<String>, name: impl Into<String>, arguments: &str) -> Result<ToolCall, crate::api::Error> {
        let v = Json::parse(arguments).map_err(|e| crate::api::Error::invalid(format!("a tool call's arguments: {e}")))?;
        if v.as_object().is_none() {
            return Err(crate::api::Error::invalid("a tool call's arguments must be a JSON object"));
        }
        Ok(ToolCall { id, name: name.into(), arguments: v })
    }

    /// A parsed call (no id: the caller assigns one if it keeps them).
    pub(crate) fn from_parts(name: &str, arguments: Json) -> ToolCall {
        ToolCall { id: None, name: name.to_string(), arguments }
    }

    /// The arguments as JSON text (Python's `json.dumps` form).
    pub fn arguments(&self) -> String {
        self.arguments.to_python_compact()
    }
}

/// Jinja's truth of a value: false, null, 0, "" and empty containers are
/// false.
fn truthy(v: &Json) -> bool {
    match v {
        Json::Null => false,
        Json::Bool(b) => *b,
        Json::Num(n) => *n != 0.0,
        Json::Int(d) => d.trim_start_matches('-').chars().any(|c| c != '0'),
        Json::Str(s) => !s.is_empty(),
        Json::Arr(a) => !a.is_empty(),
        Json::Obj(o) => !o.is_empty(),
    }
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Message {
        Message { role, content: content.into(), images: Vec::new(), audio: Vec::new(), tool_calls: Vec::new(), tool_call_id: None }
    }
    /// A user message with pictures, which come before its text.
    pub fn user_with_images(content: impl Into<String>, images: Vec<Image>) -> Message {
        Message { images, ..Message::user(content) }
    }
    /// A user message with recordings, which come before its text.
    pub fn user_with_audio(content: impl Into<String>, audio: Vec<Audio>) -> Message {
        Message { audio, ..Message::user(content) }
    }
    pub fn system(content: impl Into<String>) -> Message {
        Message::new(Role::System, content)
    }
    pub fn user(content: impl Into<String>) -> Message {
        Message::new(Role::User, content)
    }
    pub fn assistant(content: impl Into<String>) -> Message {
        Message::new(Role::Assistant, content)
    }
    /// An assistant message that calls tools (after its text, if any).
    pub fn assistant_with_tool_calls(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Message {
        Message { tool_calls, ..Message::assistant(content) }
    }
    /// A tool's result, for the call `call_id` names (if the app keeps ids).
    pub fn tool(call_id: Option<String>, content: impl Into<String>) -> Message {
        Message { tool_call_id: call_id, ..Message::new(Role::Tool, content) }
    }
}

impl Message {
    /// A conversation from OpenAI's `messages` JSON array, text only: each
    /// `{"role", "content", "tool_calls", "tool_call_id"}`, the role
    /// `system` (or `developer`), `user`, `assistant` or `tool`, the content
    /// a string, null, or an array of `{"type": "text", "text"}` parts, the
    /// calls `{"id", "type": "function", "function": {"name", "arguments"}}`
    /// with the arguments a JSON string or an object. What the C ABI's
    /// `aether_chat_json` takes.
    pub fn list_from_json(text: &str) -> Result<Vec<Message>, crate::api::Error> {
        let bad = |m: String| crate::api::Error::invalid(m);
        let v = Json::parse(text).map_err(|e| bad(format!("messages: {e}")))?;
        let list = v.as_array().ok_or_else(|| bad("messages: expected a JSON array".into()))?;
        list.iter()
            .enumerate()
            .map(|(i, m)| {
                let role = match m.get("role").and_then(Json::as_str) {
                    Some("system" | "developer") => Role::System,
                    Some("user") => Role::User,
                    Some("assistant") => Role::Assistant,
                    Some("tool") => Role::Tool,
                    Some(r) => return Err(bad(format!("messages[{i}]: the role {r:?} is not one of system, user, assistant, tool"))),
                    None => return Err(bad(format!("messages[{i}] has no \"role\""))),
                };
                let content = match m.get("content") {
                    None | Some(Json::Null) => String::new(),
                    Some(Json::Str(s)) => s.clone(),
                    Some(Json::Arr(parts)) => {
                        let mut text = String::new();
                        for p in parts {
                            match (p.get("type").and_then(Json::as_str), p.get("text").and_then(Json::as_str)) {
                                (Some("text"), Some(t)) => text.push_str(t),
                                (t, _) => return Err(bad(format!("messages[{i}]: content parts of type {t:?}: only text parts here"))),
                            }
                        }
                        text
                    }
                    Some(_) => return Err(bad(format!("messages[{i}]: \"content\" must be a string or an array of text parts"))),
                };
                let tool_calls = match m.get("tool_calls") {
                    None | Some(Json::Null) => Vec::new(),
                    Some(Json::Arr(calls)) => calls
                        .iter()
                        .enumerate()
                        .map(|(k, c)| {
                            let at = |e: String| bad(format!("messages[{i}].tool_calls[{k}]: {e}"));
                            let f = c.get("function").ok_or_else(|| at("no \"function\"".into()))?;
                            let name = f.get("name").and_then(Json::as_str).ok_or_else(|| at("no function \"name\"".into()))?;
                            let args = match f.get("arguments") {
                                None | Some(Json::Null) => "{}".to_string(),
                                Some(Json::Str(s)) if s.trim().is_empty() => "{}".to_string(),
                                Some(Json::Str(s)) => s.clone(),
                                Some(v) => v.to_python_compact(),
                            };
                            let id = c.get("id").and_then(Json::as_str).map(str::to_string);
                            ToolCall::new(id, name, &args).map_err(|e| at(e.to_string()))
                        })
                        .collect::<Result<_, _>>()?,
                    Some(_) => return Err(bad(format!("messages[{i}]: \"tool_calls\" must be an array"))),
                };
                if !tool_calls.is_empty() && role != Role::Assistant {
                    return Err(bad(format!("messages[{i}]: only the assistant's messages make tool calls")));
                }
                let tool_call_id = m.get("tool_call_id").and_then(Json::as_str).map(str::to_string);
                Ok(Message { tool_calls, tool_call_id, ..Message::new(role, content) })
            })
            .collect()
    }

    /// The message as OpenAI's JSON: `{"role", "content", "tool_calls"}`
    /// (the calls with `"type": "function"` and their arguments as a JSON
    /// string, a call without an id given `call_<n>`, its index), ready to
    /// send back in the next request's `messages`.
    pub fn to_json(&self) -> String {
        let mut pairs = vec![("role".to_string(), Json::Str(self.role.name().into())), ("content".to_string(), Json::Str(self.content.clone()))];
        if !self.tool_calls.is_empty() {
            let calls = self
                .tool_calls
                .iter()
                .enumerate()
                .map(|(n, c)| {
                    let function = Json::Obj(vec![("name".into(), Json::Str(c.name.clone())), ("arguments".into(), Json::Str(c.arguments()))]);
                    let id = c.id.clone().unwrap_or_else(|| format!("call_{n}"));
                    Json::Obj(vec![("id".into(), Json::Str(id)), ("type".into(), Json::Str("function".into())), ("function".into(), function)])
                })
                .collect();
            pairs.push(("tool_calls".into(), Json::Arr(calls)));
        }
        if let Some(id) = &self.tool_call_id {
            pairs.push(("tool_call_id".into(), Json::Str(id.clone())));
        }
        Json::Obj(pairs).to_python_compact()
    }
}

impl Tool {
    /// The tools of OpenAI's `tools` JSON array (each as
    /// [`Tool::from_json`]); `null` or an empty text is none.
    pub fn list_from_json(text: &str) -> Result<Vec<Tool>, crate::api::Error> {
        if text.trim().is_empty() {
            return Ok(Vec::new());
        }
        let v = Json::parse(text).map_err(|e| crate::api::Error::invalid(format!("tools: {e}")))?;
        match v {
            Json::Null => Ok(Vec::new()),
            Json::Arr(items) => items
                .iter()
                .enumerate()
                .map(|(i, t)| Tool::from_json(&t.to_python_compact()).map_err(|e| crate::api::Error::invalid(format!("tools[{i}]: {e}"))))
                .collect(),
            _ => Err(crate::api::Error::invalid("tools: expected a JSON array")),
        }
    }
}

/// The conversation in ChatML (Qwen2.5's and SmolLM2's templates, text
/// only): every message is `<|im_start|>{role}\n{content}<|im_end|>\n`, the
/// template's default system message (if it has one) goes first when the
/// conversation does not start with one, and an open assistant turn ends
/// it.
pub fn chatml_messages(messages: &[Message], default_system: Option<&str>) -> String {
    let mut s = String::new();
    if let Some(d) = default_system
        && messages.first().is_none_or(|m| m.role != Role::System)
    {
        s.push_str(&format!("<|im_start|>system\n{d}<|im_end|>\n"));
    }
    for m in messages {
        s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role.name(), m.content));
    }
    s.push_str("<|im_start|>assistant\n");
    s
}

/// A one-question ChatML prompt, ready for the assistant's answer.
pub fn chatml(system: &str, user: &str) -> String {
    chatml_messages(&[Message::system(system), Message::user(user)], None)
}

/// Qwen3's template (text only; checked against HF `apply_chat_template`
/// with `enable_thinking` false and true): no default system message and no
/// trimming; the first message's system turn comes first, a later one as
/// its own turn. An assistant message keeps its reasoning as
/// `<think>\n{reasoning}\n</think>\n\n{answer}` when it comes after
/// the last user message and either ends the conversation or carries
/// reasoning; everywhere else only its answer is kept. The open assistant
/// turn is bare with thinking on (the model's default, and the block is its
/// first output), with an empty `<think>\n\n</think>\n\n` block with it
/// off. HF refuses a conversation without a user message; this renders it
/// as ChatML turns as they are.
pub fn qwen3_messages(messages: &[Message], tools: &[Tool], thinking: bool) -> String {
    let mut s = String::new();
    // With tools, the first system message goes in the tools' system turn.
    let mut skip_first = false;
    if !tools.is_empty() {
        s.push_str("<|im_start|>system\n");
        if let Some(first) = messages.first().filter(|m| m.role == Role::System) {
            s.push_str(&first.content);
            s.push_str("\n\n");
            skip_first = true;
        }
        s.push_str(&hermes_tools(tools));
        s.push_str("<|im_end|>\n");
    }
    let last_user = last_query(messages, |c| c);
    for (i, m) in messages.iter().enumerate() {
        let content = m.content.as_str();
        match m.role {
            Role::System if i == 0 && skip_first => {}
            Role::System | Role::User => s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role.name(), content)),
            Role::Tool => tool_response(&mut s, messages, i, content, i == 0),
            Role::Assistant => {
                // The reasoning spans the text before the first closing tag;
                // the answer is what follows the last one.
                let (reasoning, answer) = match content.split_once("</think>") {
                    Some((before, _)) => {
                        let reasoning = before.trim_end_matches('\n').rsplit_once("<think>").map_or("", |(_, r)| r).trim_start_matches('\n');
                        let answer = content.rsplit_once("</think>").map_or("", |(_, a)| a).trim_start_matches('\n');
                        (reasoning.trim_matches('\n'), answer)
                    }
                    None => ("", content),
                };
                s.push_str("<|im_start|>assistant\n");
                if last_user.is_some_and(|u| i > u) && (i + 1 == messages.len() || !reasoning.is_empty()) {
                    s.push_str(&format!("<think>\n{reasoning}\n</think>\n\n{}", answer.trim_start_matches('\n')));
                } else {
                    s.push_str(answer);
                }
                for (k, call) in m.tool_calls.iter().enumerate() {
                    if k > 0 || !answer.is_empty() {
                        s.push('\n');
                    }
                    s.push_str(&hermes_call(call));
                }
                s.push_str("<|im_end|>\n");
            }
        }
    }
    s.push_str("<|im_start|>assistant\n");
    // Thinking on writes nothing more: the model opens the block itself.
    if !thinking {
        s.push_str("<think>\n\n</think>\n\n");
    }
    s
}

/// MiniCPM5's template without tools (checked against HF
/// `apply_chat_template`, `tools/chat_multiturn_golden.py`): the BOS as text
/// first, then ChatML. Every assistant message keeps its reasoning (Qwen3
/// drops it before the last question): a reply with a reasoning block is
/// written `<think>\n{reasoning}\n</think>\n\n{answer}`, one without any
/// tag gets an empty block, and one with a stray tag is written as it is.
/// The generation prompt opens the reasoning block when thinking, and
/// writes it empty otherwise.
pub fn minicpm5_messages(messages: &[Message], thinking: bool) -> String {
    let mut s = String::from("<s>");
    for (i, m) in messages.iter().enumerate() {
        let content = m.content.as_str();
        match m.role {
            Role::System | Role::User => s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role.name(), content)),
            Role::Tool => tool_response(&mut s, messages, i, content, true),
            Role::Assistant => {
                // As the template: the reasoning is what lies between the
                // last `<think>` before the first `</think>` and that tag;
                // the answer, what follows the last `</think>`.
                let (reasoning, answer) = match content.split_once("</think>") {
                    Some((before, _)) => {
                        let reasoning =
                            before.trim_end_matches('\n').rsplit_once("<think>").map_or(before.trim_end_matches('\n'), |(_, r)| r).trim_start_matches('\n');
                        let answer = content.rsplit_once("</think>").map_or("", |(_, a)| a).trim_start_matches('\n');
                        (reasoning, answer)
                    }
                    None => ("", content),
                };
                s.push_str("<|im_start|>assistant\n");
                if !reasoning.is_empty() {
                    s.push_str(&format!("<think>\n{}\n</think>\n\n{}", reasoning.trim_matches('\n'), answer.trim_start_matches('\n')));
                } else if !answer.contains("<think>") && !answer.contains("</think>") {
                    s.push_str(&format!("<think>\n\n</think>\n\n{}", answer.trim_start_matches('\n')));
                } else {
                    s.push_str(answer);
                }
                s.push_str("<|im_end|>\n");
            }
        }
    }
    s.push_str("<|im_start|>assistant\n");
    s.push_str(if thinking { "<think>\n" } else { "<think>\n\n</think>\n\n" });
    s
}

/// Dory2's template (checked against its Jinja, `tools/gen_dory2_golden.py`
/// and `tools/tool_chat_golden.py`): ChatML that always opens with a system turn,
/// empty when the conversation has none. An assistant message is trimmed and
/// starts with a reasoning block, `<think></think>` if it has none; before
/// the last user message only the answer after the block is kept. The tools
/// follow the system text, each parameter in tags of its own
/// ([`dory2_tool`]); calls are written and read as Qwen3.5's.
pub fn dory2_messages(messages: &[Message], tools: &[Tool], thinking: bool) -> String {
    let system = messages.first().filter(|m| m.role == Role::System).map_or("", |m| m.content.as_str());
    let mut s = format!("<|im_start|>system\n{system}");
    if !tools.is_empty() {
        if !system.is_empty() {
            s.push_str("\n\n");
        }
        s.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        tools.iter().for_each(|t| dory2_tool(&mut s, &t.function));
        s.push_str("\n</tools>");
        s.push_str(QWEN35_CALL_FORMAT);
    }
    s.push_str("<|im_end|>\n");
    let first = usize::from(messages.first().is_some_and(|m| m.role == Role::System));
    let last_user = messages.iter().rposition(|m| m.role == Role::User);
    for (i, m) in messages.iter().enumerate().skip(first) {
        let content = m.content.as_str();
        match m.role {
            Role::System | Role::User => s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role.name(), content)),
            Role::Tool => {
                // Results in a row share a user turn, which one that starts
                // the conversation does not open.
                if i > first && messages[i - 1].role != Role::Tool {
                    s.push_str("<|im_start|>user\n");
                }
                s.push_str(&format!("<tool_response>\n{content}\n</tool_response>\n"));
                if messages.get(i + 1).is_none_or(|n| n.role != Role::Tool) {
                    s.push_str("<|im_end|>\n");
                }
            }
            Role::Assistant if !m.tool_calls.is_empty() => {
                let text = if last_user.is_some_and(|u| i < u) {
                    let answer = match content.rsplit_once("</think>") {
                        Some((_, after)) => after,
                        None => content.split("<think>").next().unwrap_or_default(),
                    };
                    format!("<think></think>{answer}")
                } else if content.contains("<think>") || content.contains("</think>") {
                    content.trim().to_string()
                } else {
                    format!("<think></think>{content}").trim().to_string()
                };
                s.push_str(&format!("<|im_start|>assistant\n{text}\n"));
                for call in &m.tool_calls {
                    s.push_str(&xml_call(call));
                    s.push('\n');
                }
                s.push_str("<|im_end|>\n");
            }
            Role::Assistant => {
                let (open, close) = (content.contains("<think>"), content.contains("</think>"));
                let text = if !open && !close {
                    format!("<think></think>{content}")
                } else if open && close && last_user.is_some_and(|u| i < u) {
                    format!("<think></think>{}", content.rsplit_once("</think>").map_or("", |(_, a)| a))
                } else {
                    content.to_string()
                };
                s.push_str(&format!("<|im_start|>assistant\n{}<|im_end|>\n", text.trim()));
            }
        }
    }
    s.push_str("<|im_start|>assistant\n");
    s.push_str(if thinking { "<think>\n" } else { "<think></think>" });
    s
}

/// One tool in Dory2's list: its name, description, parameters and whatever
/// else its JSON has, a tag each.
fn dory2_tool(s: &mut String, f: &Json) {
    let tag = |s: &mut String, name: &str, text: &str| s.push_str(&format!("\n<{name}>{text}</{name}>"));
    // The keys without a line of their own in the template.
    let others = |s: &mut String, v: &Json, handled: &[&str]| {
        for (k, v) in v.as_object().unwrap_or_default().iter().filter(|(k, _)| !handled.contains(&k.as_str())) {
            tag(s, k, &python_str(v));
        }
    };
    s.push_str("\n<function>");
    tag(s, "name", f.get("name").and_then(Json::as_str).unwrap_or_default());
    if let Some(d) = f.get("description") {
        tag(s, "description", python_str(d).trim());
    }
    s.push_str("\n<parameters>");
    let schema = f.get("parameters").unwrap_or(&Json::Null);
    for (name, p) in schema.get("properties").and_then(Json::as_object).unwrap_or_default() {
        s.push_str("\n<parameter>");
        tag(s, "name", name);
        if let Some(t) = p.get("type") {
            tag(s, "type", &python_repr(t, true));
        }
        if let Some(d) = p.get("description") {
            tag(s, "description", python_str(d).trim());
        }
        if let Some(e) = p.get("enum") {
            tag(s, "enum", &e.to_python_compact());
        }
        others(s, p, &["name", "type", "description", "enum"]);
        s.push_str("\n</parameter>");
    }
    others(s, schema, &["type", "properties", "required"]);
    if let Some(r) = schema.get("required") {
        tag(s, "required", &r.to_python_compact());
    }
    s.push_str("\n</parameters>");
    others(s, f, &["type", "name", "description", "parameters"]);
    s.push_str("\n</function>");
}

/// Python's `repr` of a value, or `str` of the outermost one: as
/// [`python_str`], but a list is `['string', 'null']`.
fn python_repr(v: &Json, outermost: bool) -> String {
    match v {
        Json::Arr(a) => format!("[{}]", a.iter().map(|v| python_repr(v, false)).collect::<Vec<_>>().join(", ")),
        Json::Str(s) if !outermost => format!("'{s}'"),
        v => python_str(v),
    }
}

/// A call as Qwen3.5 and Dory2 write it, each argument in a tag.
fn xml_call(call: &ToolCall) -> String {
    let mut s = format!("<tool_call>\n<function={}>\n", call.name);
    for (name, v) in call.arguments.as_object().unwrap_or_default() {
        s.push_str(&format!("<parameter={name}>\n{}\n</parameter>\n", python_str(v)));
    }
    s.push_str("</function>\n</tool_call>");
    s
}

/// Qwen2.5's template (checked against HF `apply_chat_template`): ChatML,
/// its default system message when the conversation starts without one;
/// with tools, the system turn carries them after the system text.
/// Calls and results are written as Qwen3's ([`hermes_call`]), an
/// assistant message with calls dropping an empty text.
pub fn qwen25_messages(messages: &[Message], tools: &[Tool], default_system: &str) -> String {
    let first_system = messages.first().filter(|m| m.role == Role::System);
    let system = first_system.map_or(default_system, |m| m.content.as_str());
    let mut s = String::from("<|im_start|>system\n");
    s.push_str(system);
    if !tools.is_empty() {
        s.push_str("\n\n");
        s.push_str(&hermes_tools(tools));
    }
    s.push_str("<|im_end|>\n");
    for (i, m) in messages.iter().enumerate() {
        match m.role {
            Role::System if i == 0 => {}
            Role::Tool => tool_response(&mut s, messages, i, &m.content, i == 0),
            Role::Assistant if !m.tool_calls.is_empty() => {
                s.push_str("<|im_start|>assistant");
                if !m.content.is_empty() {
                    s.push('\n');
                    s.push_str(&m.content);
                }
                for call in &m.tool_calls {
                    s.push('\n');
                    s.push_str(&hermes_call(call));
                }
                s.push_str("<|im_end|>\n");
            }
            _ => s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role.name(), m.content)),
        }
    }
    s.push_str("<|im_start|>assistant\n");
    s
}

/// The index of the last user message that is not a wrapped tool result
/// (`<tool_response>...</tool_response>`, after `view` of its text): the
/// Qwen templates' `last_query_index`.
fn last_query(messages: &[Message], view: impl Fn(&str) -> &str) -> Option<usize> {
    messages.iter().rposition(|m| {
        let c = view(&m.content);
        m.role == Role::User && !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>"))
    })
}

/// A tool result in the Qwen templates: consecutive results share one user
/// turn. `open_first`: whether a result that starts the conversation opens
/// the turn (Qwen2.5 and Qwen3; Qwen3.5 does not).
fn tool_response(s: &mut String, messages: &[Message], i: usize, content: &str, open_first: bool) {
    let after_other = i > 0 && messages[i - 1].role != Role::Tool;
    if after_other || (i == 0 && open_first) {
        s.push_str("<|im_start|>user");
    }
    s.push_str(&format!("\n<tool_response>\n{content}\n</tool_response>"));
    if messages.get(i + 1).is_none_or(|n| n.role != Role::Tool) {
        s.push_str("<|im_end|>\n");
    }
}

/// The tools block of Qwen2.5 and Qwen3 (Hermes' form): each tool as given,
/// `tojson`, then how to call one.
fn hermes_tools(tools: &[Tool]) -> String {
    let mut s = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
    );
    for t in tools {
        s.push('\n');
        s.push_str(&t.as_given().to_python_compact());
    }
    s.push_str(
        "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
         <tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
    );
    s
}

/// One call in Hermes' form: `<tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>`.
fn hermes_call(call: &ToolCall) -> String {
    format!("<tool_call>\n{{\"name\": \"{}\", \"arguments\": {}}}\n</tool_call>", call.name, call.arguments())
}

/// Qwen3.5's template (text only; checked against HF
/// `apply_chat_template`): no default system message; every content is
/// trimmed; an assistant message keeps its reasoning, as
/// `<think>\n{reasoning}\n</think>\n\n{answer}`, only after the last user
/// message (before it, only the answer after its last `</think>`); the
/// open assistant turn starts with `<think>\n` with thinking on, and with an
/// empty `<think>\n\n</think>\n\n` block with it off (the default). HF
/// refuses a system message after the first, or a conversation without a
/// user message; these render them as ChatML turns as they are.
pub fn qwen35_messages(messages: &[Message], tools: &[Tool], thinking: bool) -> String {
    let mut s = String::new();
    // With tools, the system turn is the tools block, then the first system
    // message's text (trimmed) if it has any.
    let mut skip_first = false;
    if !tools.is_empty() {
        s.push_str("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for t in tools {
            s.push('\n');
            s.push_str(&t.as_given().to_python_compact());
        }
        s.push_str("\n</tools>");
        s.push_str(QWEN35_CALL_FORMAT);
        if let Some(first) = messages.first().filter(|m| m.role == Role::System) {
            let c = first.content.trim();
            if !c.is_empty() {
                s.push_str("\n\n");
                s.push_str(c);
            }
            skip_first = true;
        }
        s.push_str("<|im_end|>\n");
    }
    let last_user = last_query(messages, str::trim);
    for (i, m) in messages.iter().enumerate() {
        let content = m.content.trim();
        match m.role {
            Role::System if i == 0 && skip_first => {}
            Role::Tool => tool_response(&mut s, messages, i, content, false),
            Role::Assistant => {
                s.push_str("<|im_start|>assistant\n");
                let (reasoning, answer) = match content.split_once("</think>") {
                    Some((before, _)) => {
                        let reasoning = before.trim_end_matches('\n');
                        let reasoning = reasoning.rsplit_once("<think>").map_or(reasoning, |(_, r)| r).trim_start_matches('\n');
                        let after = content.rsplit_once("</think>").map_or("", |(_, a)| a);
                        (reasoning.trim(), after.trim_start_matches('\n'))
                    }
                    None => ("", content),
                };
                if last_user.is_some_and(|u| i > u) {
                    s.push_str(&format!("<think>\n{reasoning}\n</think>\n\n"));
                }
                s.push_str(answer);
                for (k, call) in m.tool_calls.iter().enumerate() {
                    if k > 0 {
                        s.push('\n');
                    } else if !answer.trim().is_empty() {
                        s.push_str("\n\n");
                    }
                    s.push_str(&xml_call(call));
                }
                s.push_str("<|im_end|>\n");
            }
            Role::System | Role::User => s.push_str(&format!("<|im_start|>{}\n{content}<|im_end|>\n", m.role.name())),
        }
    }
    s.push_str("<|im_start|>assistant\n");
    s.push_str(if thinking { "<think>\n" } else { "<think>\n\n</think>\n\n" });
    s
}

/// What Qwen3.5's tools block says after the list.
const QWEN35_CALL_FORMAT: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n\
<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
- Required parameters MUST be specified\n\
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// Qwen3.5's argument value: an object or array as `tojson`, anything else
/// as Python's `str` (`True`, `None`, a string as it is).
fn python_str(v: &Json) -> String {
    match v {
        Json::Str(s) => s.clone(),
        Json::Bool(true) => "True".into(),
        Json::Bool(false) => "False".into(),
        Json::Null => "None".into(),
        v => v.to_python_compact(),
    }
}

/// One image in LFM3-VL's template, before the processor expands it.
pub const LFM3_IMAGE: &str = "<|vision_start|><|image|><|vision_end|>";

/// LFM3's template: a BOS, the first message as the system
/// turn if it is a non-empty system message, then ChatML turns. An
/// assistant message before the last user message loses its reasoning:
/// only what follows its last `</think>` is kept (trimmed), after an empty
/// `<think></think>`; one after it is kept whole (with an empty think block
/// in front if it has none). The open assistant turn starts with `<think>`
/// with thinking on (the model's default), with `<think></think>` with it
/// off.
pub fn lfm3_messages(messages: &[Message], tools: &[Tool], thinking: bool) -> String {
    let mut s = String::from("<|startoftext|>");
    let mut rest = messages;
    let mut system = String::new();
    if let Some((first, after)) = messages.split_first()
        && first.role == Role::System
    {
        system.push_str(&first.content);
        rest = after;
    }
    // The tools (but those loaded later), one `tojson` line each, after the
    // system message.
    let lines: Vec<String> = tools.iter().filter(|t| !t.deferred()).map(|t| lfm3_tool_json(&t.function)).collect();
    if !lines.is_empty() {
        if !system.is_empty() {
            system.push_str("\n\n");
        }
        system.push_str(&format!("<tools>\n{}\n</tools>", lines.join("\n")));
    }
    if !system.is_empty() {
        s.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
    }
    let last_user = rest.iter().rposition(|m| m.role == Role::User);
    // Results for one call in consecutive messages go in one turn.
    let mut pending: Vec<&str> = Vec::new();
    for (i, m) in rest.iter().enumerate() {
        let same_call =
            |n: &Message| n.role == Role::Tool && m.tool_call_id.as_deref().is_some_and(|id| !id.is_empty() && n.tool_call_id.as_deref() == Some(id));
        if m.role == Role::Tool && rest.get(i + 1).is_some_and(same_call) {
            if !m.content.is_empty() {
                pending.push(&m.content);
            }
            continue;
        }
        s.push_str(&format!("<|im_start|>{}\n", m.role.name()));
        match m.role {
            Role::Assistant => {
                let keep_thinking = last_user.is_none_or(|u| i > u);
                if keep_thinking {
                    if !m.content.contains("</think>") {
                        s.push_str("<think></think>");
                    }
                    s.push_str(&m.content);
                } else {
                    let answer = match m.content.rsplit_once("</think>") {
                        Some((_, after)) => after.trim(),
                        None => &m.content,
                    };
                    s.push_str("<think></think>");
                    s.push_str(answer);
                }
                for (k, call) in m.tool_calls.iter().enumerate() {
                    if k > 0 {
                        s.push_str("\n\n");
                    }
                    s.push_str(&format!("<tool_call>\n<function={}>\n", call.name));
                    for (name, v) in call.arguments.as_object().unwrap_or_default() {
                        s.push_str(&format!("<parameter={name}>\n{}\n</parameter>\n", lfm3_value(v)));
                    }
                    s.push_str("</function>\n</tool_call>");
                }
            }
            Role::Tool if !pending.is_empty() => {
                if !m.content.is_empty() {
                    pending.push(&m.content);
                }
                s.push_str(&format!("<tool_response>\n{}\n</tool_response>", pending.join("\n")));
                pending.clear();
            }
            Role::Tool if m.content.contains("<tool_response>") => s.push_str(&m.content),
            Role::Tool => s.push_str(&format!("<tool_response>\n{}\n</tool_response>", m.content)),
            Role::User | Role::System => {
                // LFM3-VL's template writes an image part as one placeholder;
                // the processor then repeats `<|image|>` once per image token.
                for _ in &m.images {
                    s.push_str(LFM3_IMAGE);
                }
                s.push_str(&m.content);
            }
        }
        s.push_str("<|im_end|>\n");
    }
    s.push_str("<|im_start|>assistant\n");
    s.push_str(if thinking { "<think>" } else { "<think></think>" });
    s
}

/// LFM3's `tool_to_json`: the function's keys but `defer_loading`, each
/// `tojson`.
fn lfm3_tool_json(f: &Json) -> String {
    let pairs: Vec<(String, Json)> = f.as_object().unwrap_or_default().iter().filter(|(k, _)| k != "defer_loading").cloned().collect();
    Json::Obj(pairs).to_python_compact()
}

/// LFM3's `render_value`: a string as it is, true / false / null, an
/// object or array as `tojson`, a number as Python prints it.
fn lfm3_value(v: &Json) -> String {
    match v {
        Json::Str(s) => s.clone(),
        v => v.to_python_compact(),
    }
}

/// One audio clip in LFM3-Audio's template, before the processor repeats
/// it once per encoder row.
pub const LFM3_AUDIO: &str = "<|audio|>";

/// LFM3-Audio's template (`chat_template.jinja` of LFM3-Audio-2B): a BOS,
/// the first message as the system turn if it is a non-empty system
/// message, then ChatML turns, each clip as one `<|audio|>` before the
/// message's text. Unlike LFM3's, it adds no empty think block anywhere: an
/// assistant message is written as it is, and the open assistant turn is
/// `<|im_start|>assistant\n` followed by `prefill` (`<|audio_start|>` for
/// speech, `<|mixed_start|>` for interleaved replies, empty for text).
pub fn lfm3_audio_messages(messages: &[Message], prefill: &str) -> String {
    let mut s = String::from("<|startoftext|>");
    let mut rest = messages;
    if let Some((first, after)) = messages.split_first()
        && first.role == Role::System
    {
        if !first.content.is_empty() {
            s.push_str(&format!("<|im_start|>system\n{}<|im_end|>\n", first.content));
        }
        rest = after;
    }
    for m in rest {
        s.push_str(&format!("<|im_start|>{}\n", m.role.name()));
        for _ in &m.images {
            s.push_str(LFM3_IMAGE);
        }
        for _ in &m.audio {
            s.push_str(LFM3_AUDIO);
        }
        s.push_str(&m.content);
        s.push_str("<|im_end|>\n");
    }
    s.push_str("<|im_start|>assistant\n");
    s.push_str(prefill);
    s
}

/// LFM3's ChatML for one question: a BOS first, an optional system turn,
/// then the user turn and an open assistant turn. With thinking on (the
/// model's default) the assistant turn starts with `<think>`; with it off it
/// starts with an empty `<think></think>` block.
pub fn lfm3(system: Option<&str>, user: &str, thinking: bool) -> String {
    lfm3_messages(&one_turn(system, user), &[], thinking)
}

/// The date Llama 3.2's template writes when no clock is given (its own
/// fallback, `date_string = "26 Jul 2024"`): the header is what the model
/// was trained with, and the engine has no clock of its own to read.
pub const LLAMA3_DATE: &str = "26 Jul 2024";

/// Llama 3's template (checked against HF `apply_chat_template` with
/// [`LLAMA3_DATE`]): the BOS, an always-present system turn (the
/// template's "Cutting Knowledge Date" header, then the conversation's
/// system message if its first message is one), then
/// `<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>` per
/// message with the content trimmed, and an open assistant turn.
///
/// With tools (`tools_in_user_message`, the template's default): the
/// system turn starts with `Environment: ipython`, and the first message
/// after the system one becomes a user turn that lists the tools (each as
/// given, `tojson(indent=4)`) before its text. An assistant message with a
/// call is the call alone, `{"name": .., "parameters": ..}` (its text is
/// dropped; one call a message, [`ChatTemplate::check_tools`]); a result is
/// an `ipython` turn holding its text as a JSON string.
pub fn llama3_messages(messages: &[Message], tools: &[Tool]) -> String {
    let mut s = String::from("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n");
    if !tools.is_empty() {
        s.push_str("Environment: ipython\n");
    }
    s.push_str("Cutting Knowledge Date: December 2023\nToday Date: ");
    s.push_str(LLAMA3_DATE);
    s.push_str("\n\n");
    let mut rest = messages;
    if let Some((first, after)) = messages.split_first()
        && first.role == Role::System
    {
        s.push_str(first.content.trim());
        rest = after;
    }
    s.push_str("<|eot_id|>");
    if !tools.is_empty()
        && let Some((first, after)) = rest.split_first()
    {
        s.push_str("<|start_header_id|>user<|end_header_id|>\n\n");
        s.push_str(
            "Given the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\n",
        );
        s.push_str("Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n");
        for t in tools {
            s.push_str(&t.as_given().to_python(4));
            s.push_str("\n\n");
        }
        s.push_str(first.content.trim());
        s.push_str("<|eot_id|>");
        rest = after;
    }
    for m in rest {
        if let Some(call) = m.tool_calls.first() {
            s.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n{\"name\": \"");
            s.push_str(&call.name);
            s.push_str("\", \"parameters\": ");
            s.push_str(&call.arguments());
            s.push_str("}<|eot_id|>");
        } else if m.role == Role::Tool {
            s.push_str("<|start_header_id|>ipython<|end_header_id|>\n\n");
            s.push_str(&Json::Str(m.content.clone()).to_python_compact());
            s.push_str("<|eot_id|>");
        } else {
            s.push_str(&format!("<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>", m.role.name(), m.content.trim()));
        }
    }
    s.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    s
}

/// Gemma 3's template (in the GGUF; checked against HF
/// `apply_chat_template`), text only: `<start_of_turn>{role}\n{content}<end_of_turn>\n`
/// per message with the assistant called `model`, and an open model turn.
/// A system message is not a turn of its own: its text (and an empty line
/// after it) starts the first user turn, untrimmed; every turn's content is
/// trimmed. The BOS is not part of the text: the tokenizer adds it. Gemma 3
/// does not think, so `thinking` changes nothing.
pub fn gemma3_messages(messages: &[Message], _thinking: bool) -> String {
    let mut s = String::new();
    let (prefix, rest) = match messages.first().filter(|m| m.role == Role::System) {
        Some(m) => (format!("{}\n\n", m.content), &messages[1..]),
        None => (String::new(), messages),
    };
    for (i, m) in rest.iter().enumerate() {
        let role = if m.role == Role::Assistant { "model" } else { m.role.name() };
        s.push_str(&format!("<start_of_turn>{role}\n"));
        if i == 0 {
            s.push_str(&prefix);
        }
        s.push_str(m.content.trim());
        s.push_str("<end_of_turn>\n");
    }
    s.push_str("<start_of_turn>model\n");
    s
}

/// Gemma 3's prompt for one question (see [`gemma3_messages`]).
pub fn gemma3(system: Option<&str>, user: &str, thinking: bool) -> String {
    gemma3_messages(&one_turn(system, user), thinking)
}

/// Gemma 4's template (in the GGUF; checked against HF
/// `apply_chat_template`): a system turn when thinking is on, tools are
/// given or the conversation starts with a system message (`<|think|>` at
/// its top switches thinking on; the tools' declarations after the system
/// text), then `<|turn>{role}\n{content}<turn|>\n` per message with the
/// assistant called `model`, and an open model turn. Contents are trimmed;
/// a model message loses its `<|channel>...<channel|>` reasoning spans, and
/// consecutive model messages run on in one turn. The BOS is not part of
/// the text: the tokenizer adds it.
///
/// Calls and results stay in the model's turn: its calls
/// (`<|tool_call>call:NAME{k:v}<tool_call|>`) come first, then the results
/// of the `tool` messages that follow it (`<|tool_response>response:NAME{value:..}<tool_response|>`,
/// NAME the call whose id the result names), then its text. After results
/// the turn is left open for the model to go on (with thinking on, in a
/// fresh reasoning span); after calls with no results yet, the prompt ends
/// with `<|tool_response>`.
pub fn gemma4_messages(messages: &[Message], tools: &[Tool], thinking: bool) -> String {
    #[derive(Clone, Copy, PartialEq)]
    enum Last {
        Other,
        Call,
        Response,
    }
    let mut s = String::new();
    let mut last = Last::Other;
    let mut rest = messages;
    let system = messages.first().filter(|m| m.role == Role::System);
    if thinking || !tools.is_empty() || system.is_some() {
        s.push_str("<|turn>system\n");
        if thinking {
            s.push_str("<|think|>\n");
        }
        if let Some(m) = system {
            s.push_str(m.content.trim());
            rest = &messages[1..];
        }
        for t in tools {
            s.push_str("<|tool>");
            s.push_str(&gemma4_declaration(&t.function));
            s.push_str("<tool|>");
        }
        s.push_str("<turn|>\n");
    }
    let mut prev_role = None;
    for (i, m) in rest.iter().enumerate() {
        if m.role == Role::Tool {
            continue;
        }
        last = Last::Other;
        let model = m.role == Role::Assistant;
        if !(model && prev_role == Some(Role::Assistant)) {
            s.push_str(&format!("<|turn>{}\n", if model { "model" } else { m.role.name() }));
        }
        for c in &m.tool_calls {
            s.push_str("<|tool_call>call:");
            s.push_str(&c.name);
            s.push('{');
            let args = c.arguments.as_object().unwrap_or_default();
            s.push_str(&sorted_keys(args).iter().map(|(k, v)| format!("{k}:{}", gemma4_arg(v, false))).collect::<Vec<_>>().join(","));
            s.push_str("}<tool_call|>");
            last = Last::Call;
        }
        let mut responded = false;
        if !m.tool_calls.is_empty() {
            for r in rest[i + 1..].iter().take_while(|r| r.role == Role::Tool) {
                // The last call with the result's id (both missing match).
                let name = m.tool_calls.iter().rfind(|c| c.id == r.tool_call_id).map_or("unknown", |c| c.name.as_str());
                s.push_str(&format!("<|tool_response>response:{name}{{value:{}}}<tool_response|>", gemma4_arg(&Json::Str(r.content.clone()), false)));
                responded = true;
                last = Last::Response;
            }
        }
        let content = if model { strip_thinking(&m.content) } else { m.content.trim().to_string() };
        s.push_str(&content);
        let next = rest[i + 1..].iter().find(|n| n.role != Role::Tool).map(|n| n.role);
        let continues = model && next == Some(Role::Assistant) && (m.tool_calls.is_empty() || responded);
        if last == Last::Call && !responded {
            s.push_str("<|tool_response>");
        } else if !continues && !(responded && content.trim().is_empty() && next.is_none()) {
            s.push_str("<turn|>\n");
        }
        prev_role = Some(m.role);
    }
    match last {
        Last::Other => s.push_str("<|turn>model\n"),
        Last::Response if thinking => s.push_str("<|channel>thought\n"),
        _ => {}
    }
    s
}

/// Gemma 4's string quote (a special token).
const GEMMA4_QUOTE: &str = "<|\"|>";

/// An object's pairs sorted as Jinja's `dictsort` sorts them (by key,
/// ignoring case; equal keys keep their order).
fn sorted_keys(pairs: &[(String, Json)]) -> Vec<&(String, Json)> {
    let mut v: Vec<_> = pairs.iter().collect();
    v.sort_by_key(|(k, _)| k.to_lowercase());
    v
}

/// A value as Jinja prints it (`{{ v }}`): a string as it is, the rest as
/// JSON.
fn jinja_str(v: Option<&Json>) -> String {
    match v {
        None => String::new(),
        Some(Json::Str(s)) => s.clone(),
        Some(v) => v.to_python_compact(),
    }
}

/// A schema `type` upper-cased (`| upper`), empty when missing.
fn upper_type(v: Option<&Json>) -> String {
    v.and_then(Json::as_str).unwrap_or_default().to_uppercase()
}

/// Gemma 4's `format_argument`: strings between quote tokens, objects with
/// sorted keys (quoted unless `escape_keys` is off), no spaces.
fn gemma4_arg(v: &Json, escape_keys: bool) -> String {
    let q = GEMMA4_QUOTE;
    match v {
        Json::Null => "null".into(),
        Json::Str(s) => format!("{q}{s}{q}"),
        Json::Bool(b) => b.to_string(),
        Json::Obj(pairs) => {
            let items: Vec<String> = sorted_keys(pairs)
                .iter()
                .map(|(k, v)| if escape_keys { format!("{q}{k}{q}:{}", gemma4_arg(v, true)) } else { format!("{k}:{}", gemma4_arg(v, false)) })
                .collect();
            format!("{{{}}}", items.join(","))
        }
        Json::Arr(items) => format!("[{}]", items.iter().map(|v| gemma4_arg(v, escape_keys)).collect::<Vec<_>>().join(",")),
        // Numbers as Python's `str` writes them (`tojson`'s form).
        v => v.to_python_compact(),
    }
}

/// `required:[..]`'s items, each between quote tokens.
fn gemma4_names(v: &Json) -> String {
    let q = GEMMA4_QUOTE;
    v.as_array().unwrap_or_default().iter().map(|n| format!("{q}{}{q}", jinja_str(Some(n)))).collect::<Vec<_>>().join(",")
}

/// Gemma 4's `format_function_declaration` of a function object.
fn gemma4_declaration(f: &Json) -> String {
    let q = GEMMA4_QUOTE;
    let mut s = format!("declaration:{}{{description:{q}{}{q}", jinja_str(f.get("name")), jinja_str(f.get("description")));
    if let Some(params) = f.get("parameters").filter(|p| truthy(p)) {
        s.push_str(",parameters:{");
        if let Some(props) = params.get("properties").filter(|p| truthy(p)) {
            s.push_str("properties:{");
            s.push_str(&gemma4_params(props, false));
            s.push_str("},");
        }
        if let Some(req) = params.get("required").filter(|r| truthy(r)) {
            s.push_str(&format!("required:[{}],", gemma4_names(req)));
        }
        if params.get("type").is_some_and(truthy) {
            s.push_str(&format!("type:{q}{}{q}}}", upper_type(params.get("type"))));
        }
    }
    if let Some(r) = f.get("response") {
        s.push_str(",response:{");
        if r.get("description").is_some_and(truthy) {
            s.push_str(&format!("description:{q}{}{q},", jinja_str(r.get("description"))));
        }
        if upper_type(r.get("type")) == "OBJECT" {
            s.push_str(&format!("type:{q}OBJECT{q}}}"));
        }
    }
    s.push('}');
    s.trim().to_string()
}

/// Gemma 4's `format_parameters`: each property as
/// `name:{description:..,enum:..|items:..,nullable:true,properties:..,required:..,type:..}`,
/// sorted by name; with `filter_keys`, the schema's own keywords are not
/// properties.
fn gemma4_params(props: &Json, filter_keys: bool) -> String {
    const STANDARD: [&str; 5] = ["description", "type", "properties", "required", "nullable"];
    let q = GEMMA4_QUOTE;
    let mut out = Vec::new();
    for (key, value) in sorted_keys(props.as_object().unwrap_or_default()) {
        if filter_keys && STANDARD.contains(&key.as_str()) {
            continue;
        }
        let mut parts = Vec::new();
        let ty = upper_type(value.get("type"));
        if value.get("description").is_some_and(truthy) {
            parts.push(format!("description:{q}{}{q}", jinja_str(value.get("description"))));
        }
        if ty == "STRING" {
            if let Some(e) = value.get("enum").filter(|e| truthy(e)) {
                parts.push(format!("enum:{}", gemma4_arg(e, true)));
            }
        } else if ty == "ARRAY"
            && let Some(items) = value.get("items").and_then(Json::as_object).filter(|o| !o.is_empty())
        {
            let mut inner = Vec::new();
            for (ik, iv) in sorted_keys(items) {
                if iv.is_null() {
                    continue;
                }
                inner.push(match ik.as_str() {
                    "properties" => format!("properties:{{{}}}", if iv.as_object().is_some() { gemma4_params(iv, false) } else { String::new() }),
                    "required" => format!("required:[{}]", gemma4_names(iv)),
                    "type" => match iv {
                        Json::Str(t) => format!("type:{}", gemma4_arg(&Json::Str(t.to_uppercase()), true)),
                        Json::Arr(ts) => {
                            format!("type:{}", gemma4_arg(&Json::Arr(ts.iter().map(|t| Json::Str(jinja_str(Some(t)).to_uppercase())).collect()), true))
                        }
                        other => format!("type:{}", gemma4_arg(other, true)),
                    },
                    _ => format!("{ik}:{}", gemma4_arg(iv, true)),
                });
            }
            parts.push(format!("items:{{{}}}", inner.join(",")));
        }
        if value.get("nullable").is_some_and(truthy) {
            parts.push("nullable:true".into());
        }
        if ty == "OBJECT" {
            match value.get("properties") {
                Some(p) if p.as_object().is_some() => parts.push(format!("properties:{{{}}}", gemma4_params(p, false))),
                _ if value.as_object().is_some() => parts.push(format!("properties:{{{}}}", gemma4_params(value, true))),
                _ => {}
            }
            if let Some(req) = value.get("required").filter(|r| truthy(r)) {
                parts.push(format!("required:[{}]", gemma4_names(req)));
            }
        }
        parts.push(format!("type:{q}{ty}{q}"));
        out.push(format!("{key}:{{{}}}", parts.join(",")));
    }
    out.join(",")
}

/// A model message without its `<|channel>...<channel|>` spans, trimmed.
fn strip_thinking(text: &str) -> String {
    let mut out = String::new();
    for part in text.split("<channel|>") {
        out.push_str(part.split_once("<|channel>").map_or(part, |(before, _)| before));
    }
    out.trim().to_string()
}

/// Gemma 4's prompt for one question (see [`gemma4_messages`]).
pub fn gemma4(system: Option<&str>, user: &str, thinking: bool) -> String {
    gemma4_messages(&one_turn(system, user), &[], thinking)
}

/// An optional system message (left out when empty) and a user message.
fn one_turn(system: Option<&str>, user: &str) -> Vec<Message> {
    system.filter(|s| !s.is_empty()).map(Message::system).into_iter().chain([Message::user(user)]).collect()
}

/// Hides a `<think>...</think>` span (Gemma 4: `<|channel>...<channel|>`)
/// from a streamed reply. Pieces may split the tags, so it keeps the last
/// few bytes until it knows whether they start a tag.
pub struct ThinkFilter {
    hide: bool,
    buf: Vec<u8>,
    hiding: bool,
    open: &'static [u8],
    close: &'static [u8],
}

impl ThinkFilter {
    pub fn new(hide: bool) -> ThinkFilter {
        ThinkFilter::tags(hide, b"<think>", b"</think>")
    }

    /// A filter for the span between `open` and `close`.
    pub fn tags(hide: bool, open: &'static [u8], close: &'static [u8]) -> ThinkFilter {
        ThinkFilter { hide, buf: Vec::new(), hiding: false, open, close }
    }

    pub fn feed(&mut self, bytes: &[u8]) -> Vec<u8> {
        if !self.hide {
            return bytes.to_vec();
        }
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        loop {
            if self.hiding {
                match find(&self.buf, self.close) {
                    Some(p) => {
                        self.buf.drain(..p + self.close.len());
                        self.hiding = false;
                    }
                    None => break,
                }
            } else {
                match find(&self.buf, self.open) {
                    Some(p) => {
                        out.extend_from_slice(&self.buf[..p]);
                        self.buf.drain(..p + self.open.len());
                        self.hiding = true;
                    }
                    None => {
                        let keep = (self.open.len() - 1).min(self.buf.len());
                        let emit = self.buf.len() - keep;
                        out.extend_from_slice(&self.buf[..emit]);
                        self.buf.drain(..emit);
                        break;
                    }
                }
            }
        }
        out
    }

    /// Feeds the prompt: what it lets through is the prompt's visible text
    /// (for an echo), held-back bytes included. The prompt is complete, so
    /// none of it can begin a tag the reply finishes; keeping its last bytes
    /// would put the template's tail (`stant\n` of `<|im_start|>assistant\n`)
    /// at the start of the reply. A span the prompt opens stays open.
    pub fn prompt(&mut self, bytes: &[u8]) -> Vec<u8> {
        let mut out = self.feed(bytes);
        if !self.hiding {
            out.append(&mut self.buf);
        }
        out
    }

    pub fn finish(&mut self) -> Vec<u8> {
        if !self.hide || self.hiding {
            self.buf.clear();
            return Vec::new();
        }
        std::mem::take(&mut self.buf)
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::testutil::golden;
    use crate::tokenizer::bytelevel::Tokenizer;

    /// A golden case's conversation and tools (tools/tool_chat_golden.py's
    /// form) as the engine's types.
    pub(crate) fn tool_case(c: &Json) -> (Vec<Message>, Vec<Tool>) {
        let text = |v: Option<&Json>| v.and_then(Json::as_str).unwrap_or_default().to_string();
        let messages = c
            .get("messages")
            .and_then(Json::as_array)
            .unwrap()
            .iter()
            .map(|m| {
                let role = match m.get("role").and_then(Json::as_str).unwrap() {
                    "system" => Role::System,
                    "user" => Role::User,
                    "assistant" => Role::Assistant,
                    _ => Role::Tool,
                };
                let calls = m.get("tool_calls").and_then(Json::as_array).unwrap_or_default();
                let calls = calls
                    .iter()
                    .map(|k| {
                        let id = k.get("id").and_then(Json::as_str).map(str::to_string);
                        ToolCall::new(id, text(k.get("name")), &k.get("arguments").unwrap().to_python_compact()).unwrap()
                    })
                    .collect();
                Message {
                    tool_calls: calls,
                    tool_call_id: m.get("tool_call_id").and_then(Json::as_str).map(str::to_string),
                    ..Message::new(role, text(m.get("content")))
                }
            })
            .collect();
        let tools = c.get("tools").and_then(Json::as_array).unwrap().iter().map(|t| Tool::from_json(&t.to_python_compact()).unwrap()).collect();
        (messages, tools)
    }

    /// T1, T4 and T5 (plans/tool-calling.md): tools, calls and results in
    /// LFM3, Qwen2.5, Qwen3, Qwen3.5, Dory2, Llama 3.2 and Gemma 4 against
    /// transformers' `apply_chat_template` with each model's own template,
    /// byte for byte (tools/tool_chat_golden.py: a call and its result, two
    /// calls, one call's results in two messages, odd argument values,
    /// nested parameter schemas, an earlier reasoning turn, a deferred tool,
    /// a pre-wrapped result, ids missing). Where the template refuses a case
    /// (Llama 3.2's one call a message), [`ChatTemplate::check_tools`] must
    /// refuse it; Gemma 4's bare function objects are compared with the
    /// template's render of them wrapped (the golden's `wrapped`).
    #[test]
    fn tools_match_transformers() {
        let qwen25 = ChatTemplate::Qwen25 { default_system: QWEN_DEFAULT_SYSTEM.into() };
        // `None`: Gemma 4 (its own tokenizer's template, not a `ChatTemplate`).
        let templates = [
            ("lfm3/tool_chat.json", Some(ChatTemplate::Lfm3)),
            ("qwen2.5-0.5b/tool_chat.json", Some(qwen25)),
            ("qwen3-0.6b/tool_chat.json", Some(ChatTemplate::Qwen3)),
            ("qwen35/tool_chat.json", Some(ChatTemplate::Qwen35)),
            ("llama3.2-1b/tool_chat.json", Some(ChatTemplate::Llama3)),
            ("dory2/tool_chat.json", Some(ChatTemplate::Dory2)),
            ("gemma4/tool_chat.json", None),
        ];
        for (gold, template) in templates {
            let Some(path) = golden(gold) else { continue };
            let cases = Json::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
            let cases = cases.as_array().unwrap();
            for c in cases {
                let (messages, tools) = tool_case(c);
                let name = c.get("name").and_then(Json::as_str).unwrap();
                let check = template.as_ref().map_or(Ok(()), |t| t.check_tools(&messages, &tools));
                if c.get("error").is_some() {
                    assert!(check.is_err(), "{gold}: {name}: the template refuses it, the engine does not");
                    continue;
                }
                assert_eq!(check, Ok(()), "{gold}: {name}");
                let thinking = c.get("thinking").and_then(Json::as_bool).unwrap();
                let want = c.get("text").and_then(Json::as_str).unwrap();
                let got = match &template {
                    Some(t) => t.render(&messages, &tools, thinking).unwrap(),
                    None => format!("<bos>{}", gemma4_messages(&messages, &tools, thinking)),
                };
                assert_eq!(got, want, "{gold}: {name}");
            }
            assert!(cases.len() >= 11);
        }
    }

    /// The four prompts HF `apply_chat_template` (transformers 5.20.2,
    /// `google/gemma-4-E2B-it`, `add_generation_prompt=True`) renders, less
    /// the `<bos>` the tokenizer adds.
    #[test]
    fn gemma4_template_matches_hf() {
        let (sys, q) = ("You are terse.", "What is 2+2?");
        assert_eq!(gemma4(None, q, false), "<|turn>user\nWhat is 2+2?<turn|>\n<|turn>model\n");
        assert_eq!(gemma4(Some(sys), q, false), "<|turn>system\nYou are terse.<turn|>\n<|turn>user\nWhat is 2+2?<turn|>\n<|turn>model\n");
        assert_eq!(gemma4(None, q, true), "<|turn>system\n<|think|>\n<turn|>\n<|turn>user\nWhat is 2+2?<turn|>\n<|turn>model\n");
        assert_eq!(gemma4(Some(sys), q, true), "<|turn>system\n<|think|>\nYou are terse.<turn|>\n<|turn>user\nWhat is 2+2?<turn|>\n<|turn>model\n");
    }

    /// Gemma 3's template: a system message folds into the first user turn,
    /// roles are user / model, and `thinking` changes nothing.
    #[test]
    fn gemma3_renders_full_conversations() {
        let q = "What is 2+2?";
        assert_eq!(gemma3(None, q, false), "<start_of_turn>user\nWhat is 2+2?<end_of_turn>\n<start_of_turn>model\n");
        assert_eq!(gemma3(Some("You are terse."), q, true), "<start_of_turn>user\nYou are terse.\n\nWhat is 2+2?<end_of_turn>\n<start_of_turn>model\n");
        let convo =
            [Message::system("Answer in one word."), Message::user("Colour of the sky?"), Message::assistant("Blue."), Message::user("  Of grass?  \n")];
        assert_eq!(
            gemma3_messages(&convo, false),
            "<start_of_turn>user\nAnswer in one word.\n\nColour of the sky?<end_of_turn>\n<start_of_turn>model\nBlue.<end_of_turn>\n\
             <start_of_turn>user\nOf grass?<end_of_turn>\n<start_of_turn>model\n"
        );
        // HF's template trims each turn's content but not the system text
        // it puts before the first one (transformers 5.22.1).
        assert_eq!(
            gemma3_messages(&[Message::system("  Be terse.  \n"), Message::user(" Hi ")], false),
            "<start_of_turn>user\n  Be terse.  \n\n\nHi<end_of_turn>\n<start_of_turn>model\n"
        );
    }

    /// Whole conversations render as HF `apply_chat_template(...,
    /// add_generation_prompt=True)` renders them (transformers 5.20.2, 5.22.1
    /// for SmolLM2-Instruct, Qwen3 and Qwen3.5; `tools/chat_multiturn_golden.py`),
    /// text and token ids: Qwen2.5's and SmolLM2's ChatML (each with its own
    /// default system message, read from the GGUF), Qwen3, Qwen3.5, LFM3,
    /// Gemma 4 and Llama 3, with thinking off and on for the four that
    /// think. The tokenizers and templates are the GGUFs' own.
    #[test]
    fn multi_turn_matches_hf_apply_chat_template() {
        use crate::format::json::Json;
        for (gguf, cases, min_cases) in [
            ("gguf/qwen2.5-0.5b-q4_0.gguf", "qwen2.5-0.5b/chat_multiturn.jsonl", 8),
            ("gguf/smollm2-360m-instruct-q8_0.gguf", "smollm2-360m-instruct/chat_multiturn.jsonl", 8),
            ("gguf/Qwen3-0.6B-Q8_0.gguf", "qwen3-0.6b/chat_multiturn.jsonl", 8),
            ("gguf/Intern-Decision-0.8B-q8_0.gguf", "qwen35/chat_multiturn.jsonl", 8),
            ("gguf/LFM3-1.7B-Q4_K_M.gguf", "lfm3/chat_multiturn.jsonl", 8),
            ("gguf/gemma-4-E2B-it-Q4_K_M.gguf", "gemma4/chat_multiturn.jsonl", 8),
            ("gguf/Llama-3.2-1B-Instruct-Q8_0.gguf", "llama3.2-1b/chat_multiturn.jsonl", 8),
            ("gguf/Supra2.5-65M-fixed.Q8_0.gguf", "supra2.5/chat_multiturn.jsonl", 8),
            ("../hostdata/minicpm5/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf", "minicpm5/chat_multiturn.jsonl", 8),
            ("dory2/Dory2.0-4B-Q4_K_M.gguf", "dory2/chat_multiturn.jsonl", 16),
            // Gemma 3's template refuses two assistant messages in a row.
            ("gguf/Gemma-3-270M-it-Q8_0.gguf", "gemma3/chat_multiturn.jsonl", 7),
        ] {
            let (Some(gguf), Some(cases)) = (crate::testutil::optional_golden(gguf), golden(cases)) else { continue };
            let text = crate::session::Text::from_gguf(&crate::format::gguf::Gguf::open(&gguf).unwrap()).unwrap();
            let lines = std::fs::read_to_string(&cases).unwrap();
            assert!(lines.lines().count() >= min_cases);
            for line in lines.lines() {
                let case = Json::parse(line).unwrap();
                let Some(msgs) = case.get("messages").and_then(Json::as_array) else { panic!("{line}") };
                let messages: Vec<Message> = msgs
                    .iter()
                    .map(|m| {
                        let role = match m.get("role").and_then(Json::as_str).unwrap() {
                            "system" => Role::System,
                            "user" => Role::User,
                            _ => Role::Assistant,
                        };
                        Message::new(role, m.get("content").and_then(Json::as_str).unwrap())
                    })
                    .collect();
                let thinking = case.get("thinking").and_then(Json::as_bool).unwrap_or(text.thinks_by_default());
                let want_text = case.get("text").and_then(Json::as_str).unwrap();
                let Some(ids) = case.get("ids").and_then(Json::as_array) else { panic!("{line}") };
                let want_ids: Vec<usize> = ids.iter().map(|i| i.as_usize().unwrap()).collect();
                let got = text.render_chat(&messages, &[], thinking).unwrap();
                // Gemma 4's BOS comes from the tokenizer, not the template.
                assert_eq!(got, want_text.strip_prefix("<bos>").unwrap_or(want_text), "{}: {line}", cases.display());
                assert_eq!(text.encode(&got), want_ids, "{}: {line}", cases.display());
            }
        }
    }

    /// The template each family's own `chat_template` names: the default
    /// system message out of the Jinja, Qwen3 and Qwen3.5 by which way their
    /// `enable_thinking` defaults, Llama 3 by its message headers, and
    /// anything else refused.
    #[test]
    fn detects_templates_from_jinja() {
        let qwen = "{%- else %}{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}{%- else %}\
                    {{- '<|im_start|>system\\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\\n' }}";
        assert_eq!(ChatTemplate::detect(Some(qwen), false), ChatTemplate::ChatMl { default_system: Some(QWEN_DEFAULT_SYSTEM.into()) });
        let qwen_tools = format!("{qwen}{{{{- '<tools>' }}}}{{{{- '<tool_call>' }}}}");
        assert_eq!(ChatTemplate::detect(Some(&qwen_tools), false), ChatTemplate::Qwen25 { default_system: QWEN_DEFAULT_SYSTEM.into() });
        let smol = "{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, \
                    trained by Hugging Face<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}";
        let want = "You are a helpful AI assistant named SmolLM, trained by Hugging Face";
        assert_eq!(ChatTemplate::detect(Some(smol), false), ChatTemplate::ChatMl { default_system: Some(want.into()) });
        let plain = "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n'}}";
        assert_eq!(ChatTemplate::detect(Some(plain), false), ChatTemplate::ChatMl { default_system: None });
        assert_eq!(ChatTemplate::detect(None, false), ChatTemplate::ChatMl { default_system: None });
        let qwen3 = "{{- '<|im_start|>assistant\\n' }}{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}";
        assert_eq!(ChatTemplate::detect(Some(qwen3), false), ChatTemplate::Qwen3);
        let qwen35 = "{{- '<|im_start|>assistant\\n' }}{%- if enable_thinking is defined and enable_thinking is true %}{{- '<think>\\n' }}";
        assert_eq!(ChatTemplate::detect(Some(qwen35), false), ChatTemplate::Qwen35);
        let llama3 = "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + message['content'] | trim + '<|eot_id|>' }}";
        assert_eq!(ChatTemplate::detect(Some(llama3), false), ChatTemplate::Llama3);
        assert_eq!(ChatTemplate::detect(Some(llama3), true), ChatTemplate::Lfm3);
        assert_eq!(ChatTemplate::Unsupported.render(&[Message::user("hi")], &[], false), None);
        assert!(!ChatTemplate::Qwen35.thinks_by_default() && ChatTemplate::Qwen3.thinks_by_default() && ChatTemplate::Lfm3.thinks_by_default());
    }

    /// Llama 3.2's template as HF `apply_chat_template(..., add_generation_
    /// prompt=True, date_string="26 Jul 2024")` renders it (the engine's date
    /// fallback); contents are trimmed.
    #[test]
    fn llama3_template_matches_hf() {
        let header =
            format!("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: {LLAMA3_DATE}\n\n");
        let open = "<|start_header_id|>assistant<|end_header_id|>\n\n";
        assert_eq!(
            llama3_messages(&[Message::user("Hello")], &[]),
            format!("{header}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|>{open}")
        );
        assert_eq!(
            llama3_messages(&[Message::system("You are terse."), Message::user("Hello")], &[]),
            format!("{header}You are terse.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|>{open}")
        );
        assert_eq!(
            llama3_messages(&[Message::user("Hello"), Message::assistant(" Hi there "), Message::user("More")], &[]),
            format!(
                "{header}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|>\
                 <|start_header_id|>assistant<|end_header_id|>\n\nHi there<|eot_id|>\
                 <|start_header_id|>user<|end_header_id|>\n\nMore<|eot_id|>{open}"
            )
        );
    }

    /// The templates of the GGUFs the engine ships checks for name the
    /// expected renderer (the multi-turn test then checks the rendering).
    #[test]
    fn gguf_templates_are_detected() {
        let cases = [
            ("gguf/qwen2.5-0.5b-q4_0.gguf", ChatTemplate::Qwen25 { default_system: QWEN_DEFAULT_SYSTEM.into() }),
            (
                "gguf/smollm2-360m-instruct-q8_0.gguf",
                ChatTemplate::ChatMl { default_system: Some("You are a helpful AI assistant named SmolLM, trained by Hugging Face".into()) },
            ),
            ("gguf/Intern-Decision-0.8B-q8_0.gguf", ChatTemplate::Qwen35),
            ("gguf/LFM3-1.7B-Q4_K_M.gguf", ChatTemplate::Lfm3),
            ("gguf/Llama-3.2-1B-Instruct-Q8_0.gguf", ChatTemplate::Llama3),
            ("../hostdata/minicpm5/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf", ChatTemplate::MiniCpm5),
            ("dory2/Dory2.0-4B-Q4_K_M.gguf", ChatTemplate::Dory2),
        ];
        for (gguf, want) in cases {
            let Some(gguf) = crate::testutil::optional_golden(gguf) else { continue };
            let text = crate::session::Text::from_gguf(&crate::format::gguf::Gguf::open(&gguf).unwrap()).unwrap();
            assert_eq!(text.chat_template(), Some(&want), "{}", gguf.display());
        }
    }

    #[test]
    fn think_filter_hides_split_spans() {
        let mut f = ThinkFilter::new(true);
        let mut out = Vec::new();
        for piece in [b"a<th".as_slice(), b"ink>b</thi", b"nk>c"] {
            out.extend(f.feed(piece));
        }
        out.extend(f.finish());
        assert_eq!(out, b"ac");
        assert_eq!(ThinkFilter::new(false).feed(b"x"), b"x");
        let mut g = ThinkFilter::tags(true, b"<|channel>", b"<channel|>");
        let mut out = Vec::new();
        for piece in [b"<|chan".as_slice(), b"nel>thought\nhm<chan", b"nel|>4"] {
            out.extend(g.feed(piece));
        }
        out.extend(g.finish());
        assert_eq!(out, b"4");
    }

    /// The prompt's tail is not held back into the reply; a span the prompt
    /// opens (LFM3's `<think>`) is still hidden.
    #[test]
    fn think_filter_keeps_the_prompt_out_of_the_reply() {
        let mut f = ThinkFilter::new(true);
        assert_eq!(f.prompt(b"<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"), b"<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
        let mut out = f.feed(b"Hello");
        out.extend(f.finish());
        assert_eq!(out, b"Hello");
        let mut f = ThinkFilter::new(true);
        f.prompt(b"<|im_start|>assistant\n<think>");
        let mut out = f.feed(b"hmm</think>Hi");
        out.extend(f.finish());
        assert_eq!(out, b"Hi");
        let mut g = ThinkFilter::tags(true, b"<|channel>", b"<channel|>");
        g.prompt(b"<|turn>user\nHi<turn|>\n<|turn>model\n");
        let mut out = g.feed(b"Hello");
        out.extend(g.finish());
        assert_eq!(out, b"Hello");
    }

    /// LFM3's template: BOS, optional system, and `<think>` (or an empty
    /// think block) on the assistant's generation prompt.
    #[test]
    fn lfm3_matches_transformers_chat_template() {
        let (Some(tok), Some(cases)) = (crate::testutil::golden("models/LFM3-1.7B/tokenizer.json"), crate::testutil::golden("lfm3/chat.txt")) else { return };
        let tok = Tokenizer::load(tok).unwrap();
        for line in std::fs::read_to_string(cases).unwrap().lines() {
            let (case, ids) = line.split_once('\t').unwrap();
            let case = crate::format::json::Json::parse(case).unwrap();
            let system = case.get("system").and_then(crate::format::json::Json::as_str);
            let user = case.get("user").and_then(crate::format::json::Json::as_str).unwrap();
            let think = case.get("think").and_then(crate::format::json::Json::as_bool).unwrap();
            let want: Vec<usize> = ids.split(' ').map(|x| x.parse().unwrap()).collect();
            assert_eq!(tok.encode(&lfm3(system, user, think)), want, "case {case:?}");
        }
    }

    /// Rendering + tokenizing gives exactly the ids of transformers'
    /// `apply_chat_template(..., add_generation_prompt=True)`.
    #[test]
    fn matches_transformers_chat_template() {
        let (Some(tok), Some(cases)) = (golden("models/Qwen2.5-0.5B-Instruct/tokenizer.json"), golden("qwen2.5-0.5b/chat.txt")) else { return };
        let tok = Tokenizer::load(tok).unwrap();
        for line in std::fs::read_to_string(cases).unwrap().lines() {
            let (msg, ids) = line.split_once('\t').unwrap();
            let msg = crate::format::json::Json::parse(msg).unwrap();
            let want: Vec<usize> = ids.split(' ').map(|x| x.parse().unwrap()).collect();
            assert_eq!(tok.encode(&chatml(QWEN_DEFAULT_SYSTEM, msg.as_str().unwrap())), want);
        }
    }
}
