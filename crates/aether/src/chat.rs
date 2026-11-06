//! Chat prompts. Instruction-tuned models are trained on conversations in a
//! fixed text format; a plain question without it gets plain continuation
//! instead of an answer.
//!
//! Qwen2.5 (and SmolLM2-Instruct) use **ChatML**: every turn is
//! `<|im_start|>{role}\n{text}<|im_end|>\n`, and the prompt ends with an
//! open assistant turn for the model to complete. `<|im_start|>` and
//! `<|im_end|>` are special tokens (one id each), which the tokenizer
//! matches before splitting the text. The model ends its answer by
//! producing `<|im_end|>`.

/// The system message Qwen2.5's template uses when none is given.
pub const QWEN_DEFAULT_SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/// Who wrote a message of a conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

/// One message of a conversation, as the OpenAI API's `messages` carry
/// them (text only).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Message {
        Message { role, content: content.into() }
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
}

/// The conversation in ChatML (Qwen2.5's template, text only): every
/// message is `<|im_start|>{role}\n{content}<|im_end|>\n`, Qwen's default
/// system message goes first when the conversation does not start with
/// one, and an open assistant turn ends it.
pub fn chatml_messages(messages: &[Message], default_system: &str) -> String {
    let mut s = String::new();
    if messages.first().is_none_or(|m| m.role != Role::System) {
        s.push_str(&format!("<|im_start|>system\n{default_system}<|im_end|>\n"));
    }
    for m in messages {
        s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role.name(), m.content));
    }
    s.push_str("<|im_start|>assistant\n");
    s
}

/// A one-question ChatML prompt, ready for the assistant's answer.
pub fn chatml(system: &str, user: &str) -> String {
    chatml_messages(&[Message::system(system), Message::user(user)], QWEN_DEFAULT_SYSTEM)
}

/// LFM3's template (text only): a BOS, the first message as the system
/// turn if it is a non-empty system message, then ChatML turns. An
/// assistant message before the last user message loses its reasoning:
/// only what follows its last `</think>` is kept (trimmed), after an empty
/// `<think></think>`; one after it is kept whole (with an empty think block
/// in front if it has none). The open assistant turn starts with `<think>`
/// with thinking on (the model's default), with `<think></think>` with it
/// off.
pub fn lfm3_messages(messages: &[Message], thinking: bool) -> String {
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
    let last_user = rest.iter().rposition(|m| m.role == Role::User);
    for (i, m) in rest.iter().enumerate() {
        s.push_str(&format!("<|im_start|>{}\n", m.role.name()));
        if m.role == Role::Assistant {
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
        } else {
            s.push_str(&m.content);
        }
        s.push_str("<|im_end|>\n");
    }
    s.push_str("<|im_start|>assistant\n");
    s.push_str(if thinking { "<think>" } else { "<think></think>" });
    s
}

/// LFM3's ChatML for one question: a BOS first, an optional system turn,
/// then the user turn and an open assistant turn. With thinking on (the
/// model's default) the assistant turn starts with `<think>`; with it off it
/// starts with an empty `<think></think>` block.
pub fn lfm3(system: Option<&str>, user: &str, thinking: bool) -> String {
    lfm3_messages(&one_turn(system, user), thinking)
}

/// Gemma 4's template (in the GGUF; checked against HF
/// `apply_chat_template`), text only: a system turn when thinking is on or
/// the conversation starts with a system message (`<|think|>` at its top
/// switches thinking on), then `<|turn>{role}\n{content}<turn|>\n` per
/// message with the assistant called `model`, and an open model turn.
/// Contents are trimmed; a model message loses its `<|channel>...<channel|>`
/// reasoning spans, and consecutive model messages run on in one turn. The
/// BOS is not part of the text: the tokenizer adds it.
pub fn gemma4_messages(messages: &[Message], thinking: bool) -> String {
    let mut s = String::new();
    let mut rest = messages;
    let system = messages.first().filter(|m| m.role == Role::System);
    if thinking || system.is_some() {
        s.push_str("<|turn>system\n");
        if thinking {
            s.push_str("<|think|>\n");
        }
        if let Some(m) = system {
            s.push_str(m.content.trim());
            rest = &messages[1..];
        }
        s.push_str("<turn|>\n");
    }
    for (i, m) in rest.iter().enumerate() {
        let model = m.role == Role::Assistant;
        let prev_model = i > 0 && rest[i - 1].role == Role::Assistant;
        if !(model && prev_model) {
            s.push_str(&format!("<|turn>{}\n", if model { "model" } else { m.role.name() }));
        }
        if model {
            s.push_str(&strip_thinking(&m.content));
        } else {
            s.push_str(m.content.trim());
        }
        let next_model = rest.get(i + 1).is_some_and(|n| n.role == Role::Assistant);
        if !(model && next_model) {
            s.push_str("<turn|>\n");
        }
    }
    s.push_str("<|turn>model\n");
    s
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
    gemma4_messages(&one_turn(system, user), thinking)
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
mod tests {
    use super::*;
    use crate::testutil::golden;
    use crate::tokenizer::bytelevel::Tokenizer;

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

    /// Whole conversations render as HF `apply_chat_template(...,
    /// add_generation_prompt=True)` renders them (transformers 5.20.2,
    /// `tools/chat_multiturn_golden.py`), text and token ids: Qwen2.5's
    /// ChatML, LFM3 and Gemma 4, with thinking off and on for the last two.
    /// The tokenizers are the GGUFs' own.
    #[test]
    fn multi_turn_matches_hf_apply_chat_template() {
        use crate::format::json::Json;
        for (gguf, cases) in [
            ("gguf/qwen2.5-0.5b-q4_0.gguf", "qwen2.5-0.5b/chat_multiturn.jsonl"),
            ("gguf/LFM3-1.7B-Q4_K_M.gguf", "lfm3/chat_multiturn.jsonl"),
            ("gguf/gemma-4-E2B-it-Q4_K_M.gguf", "gemma4/chat_multiturn.jsonl"),
        ] {
            let (Some(gguf), Some(cases)) = (crate::testutil::optional_golden(gguf), golden(cases)) else { continue };
            let text = crate::session::Text::from_gguf(&crate::format::gguf::Gguf::open(&gguf).unwrap()).unwrap();
            let lines = std::fs::read_to_string(&cases).unwrap();
            assert!(lines.lines().count() >= 8);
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
                let got = text.render_chat(&messages, thinking).unwrap();
                // Gemma 4's BOS comes from the tokenizer, not the template.
                assert_eq!(got, want_text.strip_prefix("<bos>").unwrap_or(want_text), "{}: {line}", cases.display());
                assert_eq!(text.encode(&got), want_ids, "{}: {line}", cases.display());
            }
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
