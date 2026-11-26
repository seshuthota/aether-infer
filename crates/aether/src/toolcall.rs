//! A reply's calls to tools (plans/tool-calling.md, T2): the markup a
//! model writes for a call is taken out of the text it streams, and parsed
//! when the reply ends.
//!
//! [`ToolCapture`] sits between the stop strings and the reasoning filter
//! on the model's own text. It passes text through until a call's opening
//! tag, holding back a tail that could still become one; from the tag on it
//! keeps everything. A call inside a reasoning span is text: the capture
//! follows the span's tags itself (the filter after it may hide them).
//!
//! The formats are each template's own (what the model was trained to
//! write): [`parse_xml`] reads LFM3's and Qwen3.5's, [`parse_hermes`]
//! Qwen2.5's and Qwen3's.

use crate::chat::{Tool, ToolCall};
use crate::format::json::Json;

/// The opening tag of a call in the templates the engine renders tools for.
pub(crate) const CALL_OPEN: &str = "<tool_call>";

pub(crate) struct ToolCapture {
    think: (Vec<u8>, Vec<u8>),
    in_think: bool,
    held: Vec<u8>,
    captured: Option<Vec<u8>>,
}

impl ToolCapture {
    /// `think`: the reasoning span's tags; `in_think`: whether the prompt
    /// left the span open (LFM3's `<think>` at the end of the template).
    pub(crate) fn new(think: (&[u8], &[u8]), in_think: bool) -> ToolCapture {
        ToolCapture { think: (think.0.to_vec(), think.1.to_vec()), in_think, held: Vec::new(), captured: None }
    }

    /// The bytes to pass on (all of `piece` but what is held or captured).
    pub(crate) fn feed(&mut self, piece: &[u8]) -> Vec<u8> {
        if let Some(c) = &mut self.captured {
            c.extend_from_slice(piece);
            return Vec::new();
        }
        self.held.extend_from_slice(piece);
        let mut out = Vec::new();
        loop {
            if self.in_think {
                let close = self.think.1.clone();
                match find(&self.held, &close) {
                    Some(at) => {
                        out.extend(self.held.drain(..at + close.len()));
                        self.in_think = false;
                    }
                    None => {
                        let keep = prefix_tail(&self.held, &close);
                        out.extend(self.held.drain(..self.held.len() - keep));
                        return out;
                    }
                }
            } else {
                let call = find(&self.held, CALL_OPEN.as_bytes());
                let open = if self.think.0.is_empty() { None } else { find(&self.held, &self.think.0) };
                match (call, open) {
                    (Some(c), o) if o.is_none_or(|o| c < o) => {
                        out.extend(self.held.drain(..c));
                        self.captured = Some(std::mem::take(&mut self.held));
                        return out;
                    }
                    (_, Some(o)) => {
                        out.extend(self.held.drain(..o + self.think.0.len()));
                        self.in_think = true;
                    }
                    _ => {
                        let keep = prefix_tail(&self.held, CALL_OPEN.as_bytes()).max(prefix_tail(&self.held, &self.think.0));
                        out.extend(self.held.drain(..self.held.len() - keep));
                        return out;
                    }
                }
            }
        }
    }

    /// At the end of the reply: what is still held (to pass on) and the
    /// captured calls' text, if a call began.
    pub(crate) fn finish(&mut self) -> (Vec<u8>, Option<Vec<u8>>) {
        (std::mem::take(&mut self.held), self.captured.take())
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// The longest tail of `held` that is a proper prefix of `tag`.
fn prefix_tail(held: &[u8], tag: &[u8]) -> usize {
    (1..tag.len().min(held.len() + 1)).rev().find(|&k| held.ends_with(&tag[..k])).unwrap_or(0)
}

/// LFM3's and Qwen3.5's calls, as their templates write them: one or more
///
/// ```text
/// <tool_call>
/// <function=NAME>
/// <parameter=ARG>
/// VALUE
/// </parameter>
/// </function>
/// </tool_call>
/// ```
///
/// separated by whitespace, nothing but whitespace after. A value is a
/// string as written when the tool's schema says `string` (or the text is
/// not JSON), else the JSON it reads as (LFM3's template writes
/// non-strings with `tojson`; Qwen3.5's writes scalars with Python's `str`,
/// so with `python` `True`, `False` and `None` read as JSON's). `None` if
/// the text is not that.
pub(crate) fn parse_xml(text: &str, tools: &[Tool], python: bool) -> Option<Vec<ToolCall>> {
    let mut rest = text.trim_start();
    let mut calls = Vec::new();
    while !rest.is_empty() {
        rest = rest.strip_prefix(CALL_OPEN)?.trim_start();
        rest = rest.strip_prefix("<function=")?;
        let (name, after) = rest.split_once('>')?;
        if name.is_empty() || name.contains(['<', '\n']) {
            return None;
        }
        rest = after;
        let tool = tools.iter().find(|t| t.name() == name);
        let mut args = Vec::new();
        loop {
            rest = rest.trim_start();
            if let Some(after) = rest.strip_prefix("</function>") {
                rest = after;
                break;
            }
            rest = rest.strip_prefix("<parameter=")?;
            let (arg, after) = rest.split_once('>')?;
            if arg.is_empty() || arg.contains(['<', '\n']) {
                return None;
            }
            let after = after.strip_prefix('\n').unwrap_or(after);
            let (value, after) = after.split_once("</parameter>")?;
            let value = value.strip_suffix('\n').unwrap_or(value);
            args.push((arg.to_string(), xml_value(value, tool.and_then(|t| t.parameter_type(arg)), python)));
            rest = after;
        }
        rest = rest.trim_start().strip_prefix("</tool_call>")?.trim_start();
        calls.push(ToolCall::from_parts(name, Json::Obj(args)));
    }
    (!calls.is_empty()).then_some(calls)
}

fn xml_value(text: &str, schema_type: Option<&str>, python: bool) -> Json {
    if schema_type == Some("string") {
        return Json::Str(text.to_string());
    }
    match text {
        "True" if python => Json::Bool(true),
        "False" if python => Json::Bool(false),
        "None" if python => Json::Null,
        _ => Json::parse(text).unwrap_or_else(|_| Json::Str(text.to_string())),
    }
}

/// Qwen2.5's and Qwen3's calls (Hermes' form): one or more
///
/// ```text
/// <tool_call>
/// {"name": NAME, "arguments": {...}}
/// </tool_call>
/// ```
///
/// separated by whitespace, nothing but whitespace after. `arguments` may
/// be missing (none), or a string holding the JSON object. `None` if the
/// text is not that.
pub(crate) fn parse_hermes(text: &str) -> Option<Vec<ToolCall>> {
    let mut rest = text.trim_start();
    let mut calls = Vec::new();
    while !rest.is_empty() {
        let (body, after) = rest.strip_prefix(CALL_OPEN)?.split_once("</tool_call>")?;
        let v = Json::parse(body.trim()).ok()?;
        let name = v.get("name").and_then(Json::as_str).filter(|n| !n.is_empty())?;
        let arguments = match v.get("arguments") {
            None => Json::Obj(Vec::new()),
            Some(Json::Str(a)) => Json::parse(a).ok()?,
            Some(a) => a.clone(),
        };
        arguments.as_object()?;
        calls.push(ToolCall::from_parts(name, arguments));
        rest = after.trim_start();
    }
    (!calls.is_empty()).then_some(calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(c: &mut ToolCapture, pieces: &[&str]) -> (String, Option<String>) {
        let mut out = Vec::new();
        for p in pieces {
            out.extend(c.feed(p.as_bytes()));
        }
        let (tail, captured) = c.finish();
        out.extend(tail);
        (String::from_utf8(out).unwrap(), captured.map(|c| String::from_utf8(c).unwrap()))
    }

    #[test]
    fn capture_splits_text_from_calls() {
        let think = (&b"<think>"[..], &b"</think>"[..]);
        // The tag split across pieces; text before it passes.
        let (out, cap) = run(&mut ToolCapture::new(think, false), &["Let me check.<tool", "_ca", "ll>\n<function=f>\n</function>\n</tool_call>"]);
        assert_eq!(out, "Let me check.");
        assert_eq!(cap.as_deref(), Some("<tool_call>\n<function=f>\n</function>\n</tool_call>"));
        // A near miss is text, released when it stops matching.
        let (out, cap) = run(&mut ToolCapture::new(think, false), &["a <tool", "_cab> b"]);
        assert_eq!((out.as_str(), cap), ("a <tool_cab> b", None));
        // A held prefix at the end is text.
        let (out, cap) = run(&mut ToolCapture::new(think, false), &["x <tool_c"]);
        assert_eq!((out.as_str(), cap), ("x <tool_c", None));
        // Inside reasoning (opened by the prompt, or by the reply) it is text.
        let (out, cap) = run(&mut ToolCapture::new(think, true), &["I could write <tool_call> here.</thi", "nk>Answer."]);
        assert_eq!((out.as_str(), cap), ("I could write <tool_call> here.</think>Answer.", None));
        let (out, cap) = run(&mut ToolCapture::new(think, false), &["<think>no <tool_call></think>ok<tool_call>x"]);
        assert_eq!(out, "<think>no <tool_call></think>ok");
        assert_eq!(cap.as_deref(), Some("<tool_call>x"));
    }

    fn weather() -> Tool {
        Tool::from_json(r#"{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "code": {"type": "string"}}}}}"#).unwrap()
    }

    /// The text LFM3's template renders for calls (tools/tool_chat_golden.py's
    /// "odd arguments" case) reads back to the same calls.
    #[test]
    fn lfm3_calls_parse_back() {
        let text = "<tool_call>\n<function=get_weather>\n<parameter=city>\nZürich\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=code>\n007\n</parameter>\n<parameter=nested>\n{\"a\": [1, 2.5, \"x\"], \"b\": {}}\n</parameter>\n<parameter=note>\ntwo\nlines \"quoted\"\n</parameter>\n<parameter=maybe>\nnull\n</parameter>\n</function>\n</tool_call>\n\n<tool_call>\n<function=get_time>\n</function>\n</tool_call>\n";
        let calls = parse_xml(text, &[weather()], false).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        // `code` is a string by its schema; unknown parameters read as JSON
        // where they are JSON.
        assert_eq!(
            calls[0].arguments(),
            r#"{"city": "Zürich", "days": 3, "code": "007", "nested": {"a": [1, 2.5, "x"], "b": {}}, "note": "two\nlines \"quoted\"", "maybe": null}"#
        );
        assert_eq!((calls[1].name.as_str(), calls[1].arguments()), ("get_time", "{}".to_string()));
        // Not a call: text after it, a missing close, a bad name.
        for bad in [
            "<tool_call>\n<function=f>\n</function>\n</tool_call>\nAnd then",
            "<tool_call>\n<function=f>\n<parameter=a>\n1\n</function>\n</tool_call>",
            "<tool_call>\n<function=f>\n</function>",
            "<tool_call>\n<function=>\n</function>\n</tool_call>",
            "<tool_call>{\"name\": \"f\"}</tool_call>",
        ] {
            assert_eq!(parse_xml(bad, &[], false), None, "{bad:?}");
        }
    }

    /// Qwen3.5's template writes scalars with Python's `str`.
    #[test]
    fn qwen35_calls_parse_back() {
        let text = "<tool_call>\n<function=get_weather>\n<parameter=city>\nNone\n</parameter>\n<parameter=exact>\nTrue\n</parameter>\n<parameter=maybe>\nNone\n</parameter>\n<parameter=tiny>\n1e-05\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_time>\n</function>\n</tool_call>";
        let calls = parse_xml(text, &[weather()], true).unwrap();
        assert_eq!(calls[0].arguments(), r#"{"city": "None", "exact": true, "maybe": null, "tiny": 1e-05}"#);
        assert_eq!(calls[1].name, "get_time");
        // LFM3 writes JSON's literals; Python's are text there.
        assert_eq!(parse_xml(text, &[], false).unwrap()[0].arguments(), r#"{"city": "None", "exact": "True", "maybe": "None", "tiny": 1e-05}"#);
    }

    /// Qwen2.5's and Qwen3's calls, as their templates write them
    /// (tools/tool_chat_golden.py's "two calls and two results").
    #[test]
    fn hermes_calls_parse_back() {
        let text = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\", \"unit\": \"celsius\"}}\n</tool_call>";
        let calls = parse_hermes(text).unwrap();
        assert_eq!((calls[0].name.as_str(), calls[0].arguments()), ("get_weather", r#"{"city": "Paris"}"#.to_string()));
        assert_eq!(calls[1].arguments(), r#"{"city": "Oslo", "unit": "celsius"}"#);
        // Arguments as a string, or none.
        let calls =
            parse_hermes("<tool_call>{\"name\": \"f\", \"arguments\": \"{\\\"a\\\": 1}\"}</tool_call><tool_call>{\"name\": \"g\"}</tool_call>").unwrap();
        assert_eq!((calls[0].arguments(), calls[1].arguments()), (r#"{"a": 1}"#.to_string(), "{}".to_string()));
        for bad in [
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>\nAnd then",
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}",
            "<tool_call>\n{\"arguments\": {}}\n</tool_call>",
            "<tool_call>\n{\"name\": \"f\", \"arguments\": [1]}\n</tool_call>",
            "<tool_call>\nnot json\n</tool_call>",
        ] {
            assert_eq!(parse_hermes(bad), None, "{bad:?}");
        }
    }
}
