//! A small JSON parser: enough for `config.json`, safetensors headers and
//! `tokenizer.json`.
//!
//! JSON has six kinds of value: `null`, `true`/`false`, numbers, strings,
//! arrays `[..]` and objects `{"key": value, ..}`. The parser is recursive
//! descent: one function per kind, each consuming its own text and calling
//! [`Parser::value`] for nested values. Objects keep their keys in file
//! order (a `Vec` of pairs) and look keys up linearly: the files here have
//! at most a few dozen keys per object, except the tokenizer vocabulary,
//! which the tokenizer turns into a hash map once.
//!
//! Strings are where the details are: escapes `\" \\ \/ \b \f \n \r \t`, and
//! `\uXXXX`, where characters outside the Basic Multilingual Plane (emoji)
//! arrive as two `\u` escapes, a "surrogate pair", that combine into one
//! character.

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    /// A number with a fraction or an exponent. f64 holds every integer up
    /// to 2^53 exactly, which covers token ids, shapes and byte offsets of
    /// files < 8 PB.
    Num(f64),
    /// A number written without a fraction or exponent, kept as its digits
    /// (`-0` becomes `0`): Python's `json` reads it as an exact int and
    /// writes it back as such, `3` and not `3.0` (see [`Json::to_python`]).
    Int(String),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Error {
    pub at: usize,
    pub msg: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "JSON error at byte {}: {}", self.at, self.msg)
    }
}

impl std::error::Error for Error {}

impl Json {
    pub fn parse(text: &str) -> Result<Json, Error> {
        let mut p = Parser { s: text.as_bytes(), at: 0 };
        let v = p.value()?;
        p.ws();
        if p.at != p.s.len() {
            return Err(p.err("trailing characters after the value"));
        }
        Ok(v)
    }

    /// The value under `key` if this is an object that has it.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        if let Json::Str(s) = self { Some(s) } else { None }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            Json::Int(digits) => digits.parse().ok(),
            _ => None,
        }
    }

    /// The number as a `usize`, if it is a non-negative integer.
    pub fn as_usize(&self) -> Option<usize> {
        let n = self.as_f64()?;
        (n >= 0.0 && n.fract() == 0.0 && n < 9.007e15).then_some(n as usize)
    }

    pub fn as_bool(&self) -> Option<bool> {
        if let Json::Bool(b) = self { Some(*b) } else { None }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        if let Json::Arr(a) = self { Some(a) } else { None }
    }

    pub fn as_object(&self) -> Option<&[(String, Json)]> {
        if let Json::Obj(o) = self { Some(o) } else { None }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    /// The text Python's `json.dumps(value, ensure_ascii=False, indent=n)`
    /// writes for this value (Decision prompts embed it, and one differing
    /// byte changes the prompt): keys in order, `": "` and `","` with a
    /// newline and `n` more spaces per level, `{}` / `[]` when empty, ints
    /// as written, floats as Python's `repr`, `Infinity` / `NaN`, and only
    /// `"`, `\\` and control characters escaped.
    pub fn to_python(&self, indent: usize) -> String {
        let mut out = String::new();
        self.python_into(&mut out, indent, 0);
        out
    }

    /// The text Python's `json.dumps(value, ensure_ascii=False)` writes
    /// (no indent): `", "` between items, `": "` after keys, otherwise as
    /// [`Json::to_python`]. What a chat template's `tojson` filter gives
    /// (transformers' `tojson` is `json.dumps` with those defaults).
    pub fn to_python_compact(&self) -> String {
        let mut out = String::new();
        self.compact_into(&mut out);
        out
    }

    fn compact_into(&self, out: &mut String) {
        match self {
            Json::Arr(items) => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    v.compact_into(out);
                }
                out.push(']');
            }
            Json::Obj(pairs) => {
                out.push('{');
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    python_string(out, k);
                    out.push_str(": ");
                    v.compact_into(out);
                }
                out.push('}');
            }
            // Scalars as the indented form writes them.
            v => v.python_into(out, 0, 0),
        }
    }

    fn python_into(&self, out: &mut String, indent: usize, level: usize) {
        let newline = |out: &mut String, level: usize| {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', indent * level));
        };
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Int(digits) => out.push_str(digits),
            Json::Num(n) => out.push_str(&python_float(*n)),
            Json::Str(s) => python_string(out, s),
            Json::Arr(items) if items.is_empty() => out.push_str("[]"),
            Json::Obj(pairs) if pairs.is_empty() => out.push_str("{}"),
            Json::Arr(items) => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    newline(out, level + 1);
                    v.python_into(out, indent, level + 1);
                }
                newline(out, level);
                out.push(']');
            }
            Json::Obj(pairs) => {
                out.push('{');
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    newline(out, level + 1);
                    python_string(out, k);
                    out.push_str(": ");
                    v.python_into(out, indent, level + 1);
                }
                newline(out, level);
                out.push('}');
            }
        }
    }
}

/// A JSON string as Python's `json` writes it with `ensure_ascii=False`.
pub fn python_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python's `repr` of a float (what `json.dumps` writes): the shortest
/// digits that read back to the same value, positional when the decimal
/// exponent is in -4..16 (with `.0` if there is no fraction), else
/// `d.ddde±XX` with at least two exponent digits.
pub fn python_float(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    // Rust's `{:e}` gives the same shortest round-trip digits: "1.2345e-7".
    let e = format!("{:e}", x.abs());
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let sign = if x.is_sign_negative() { "-" } else { "" };
    let n = digits.len() as i32;
    if (-4..16).contains(&exp) {
        if exp < 0 {
            format!("{sign}0.{}{digits}", "0".repeat((-exp - 1) as usize))
        } else if n <= exp + 1 {
            format!("{sign}{digits}{}.0", "0".repeat((exp + 1 - n) as usize))
        } else {
            format!("{sign}{}.{}", &digits[..(exp + 1) as usize], &digits[(exp + 1) as usize..])
        }
    } else {
        let frac = if n > 1 { format!(".{}", &digits[1..]) } else { String::new() };
        format!("{sign}{}{frac}e{}{:02}", &digits[..1], if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

struct Parser<'a> {
    s: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn err(&self, msg: &str) -> Error {
        Error { at: self.at, msg: msg.to_string() }
    }

    fn ws(&mut self) {
        while self.at < self.s.len() && matches!(self.s[self.at], b' ' | b'\t' | b'\n' | b'\r') {
            self.at += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.at).copied()
    }

    fn expect(&mut self, b: u8) -> Result<(), Error> {
        if self.peek() == Some(b) {
            self.at += 1;
            Ok(())
        } else {
            Err(self.err(&format!("expected '{}'", b as char)))
        }
    }

    fn literal(&mut self, word: &str, v: Json) -> Result<Json, Error> {
        if self.s[self.at..].starts_with(word.as_bytes()) {
            self.at += word.len();
            Ok(v)
        } else {
            Err(self.err(&format!("expected {word}")))
        }
    }

    fn value(&mut self) -> Result<Json, Error> {
        self.ws();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.literal("true", Json::Bool(true)),
            Some(b'f') => self.literal("false", Json::Bool(false)),
            Some(b'n') => self.literal("null", Json::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(_) => Err(self.err("unexpected character")),
            None => Err(self.err("unexpected end of input")),
        }
    }

    fn object(&mut self) -> Result<Json, Error> {
        self.expect(b'{')?;
        let mut pairs = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.at += 1;
            return Ok(Json::Obj(pairs));
        }
        loop {
            self.ws();
            let key = self.string()?;
            self.ws();
            self.expect(b':')?;
            pairs.push((key, self.value()?));
            self.ws();
            match self.peek() {
                Some(b',') => self.at += 1,
                Some(b'}') => {
                    self.at += 1;
                    return Ok(Json::Obj(pairs));
                }
                _ => return Err(self.err("expected ',' or '}'")),
            }
        }
    }

    fn array(&mut self) -> Result<Json, Error> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.at += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.value()?);
            self.ws();
            match self.peek() {
                Some(b',') => self.at += 1,
                Some(b']') => {
                    self.at += 1;
                    return Ok(Json::Arr(items));
                }
                _ => return Err(self.err("expected ',' or ']'")),
            }
        }
    }

    fn number(&mut self) -> Result<Json, Error> {
        let start = self.at;
        while self.at < self.s.len() && matches!(self.s[self.at], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
            self.at += 1;
        }
        // The input is &str, so this slice of ASCII bytes is valid UTF-8.
        let text = std::str::from_utf8(&self.s[start..self.at]).unwrap();
        let bad = || Error { at: start, msg: format!("bad number {text:?}") };
        let digits = text.strip_prefix('-').unwrap_or(text);
        // A leading zero (`01`, not JSON) still reads as before, as a float.
        if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) && (digits == "0" || !digits.starts_with('0')) {
            return Ok(Json::Int(if digits == "0" { digits.to_string() } else { text.to_string() }));
        }
        text.parse().map(Json::Num).map_err(|_| bad())
    }

    fn hex4(&mut self) -> Result<u32, Error> {
        let h = self.s.get(self.at..self.at + 4).ok_or_else(|| self.err("short \\u escape"))?;
        let v = std::str::from_utf8(h).ok().and_then(|h| u32::from_str_radix(h, 16).ok()).ok_or_else(|| self.err("bad \\u escape"))?;
        self.at += 4;
        Ok(v)
    }

    fn string(&mut self) -> Result<String, Error> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            // Copy the run of plain bytes up to the next quote or backslash
            // in one go (valid UTF-8, since the input is a &str).
            let run = self.at;
            while self.at < self.s.len() && !matches!(self.s[self.at], b'"' | b'\\') {
                self.at += 1;
            }
            out.push_str(std::str::from_utf8(&self.s[run..self.at]).unwrap());
            match self.peek() {
                Some(b'"') => {
                    self.at += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.at += 1;
                    let c = self.peek().ok_or_else(|| self.err("unfinished escape"))?;
                    self.at += 1;
                    match c {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            let code = if (0xD800..0xDC00).contains(&hi) {
                                // High surrogate: a low one must follow.
                                if !self.s[self.at..].starts_with(b"\\u") {
                                    return Err(self.err("lone high surrogate"));
                                }
                                self.at += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return Err(self.err("bad low surrogate"));
                                }
                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                            } else {
                                hi
                            };
                            out.push(char::from_u32(code).ok_or_else(|| self.err("invalid code point"))?);
                        }
                        _ => return Err(self.err("unknown escape")),
                    }
                }
                _ => return Err(self.err("unterminated string")),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Python 3's `repr(float)` / `json.dumps` of the same values.
    #[test]
    fn python_floats() {
        let cases = [
            (1e-5, "1e-05"),
            (1e-4, "0.0001"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (129.99, "129.99"),
            (-0.5, "-0.5"),
            (4.0, "4.0"),
            (-0.0, "-0.0"),
            (1.5e300, "1.5e+300"),
            (5e-324, "5e-324"),
            (0.1 + 0.2, "0.30000000000000004"),
            (123456.789, "123456.789"),
            (f64::INFINITY, "Infinity"),
            (f64::NAN, "NaN"),
        ];
        for (x, want) in cases {
            assert_eq!(python_float(x), want);
        }
    }

    /// `json.dumps(v, ensure_ascii=False, indent=2)` of
    /// `{"a": [1, {}, 2.0, -0], "b": "é\n\u0001\"", "c": None}`.
    #[test]
    fn python_dumps() {
        let v = Json::parse(r#"{"a": [1, {}, 2.0, -0], "b": "é\n\u0001\"", "c": null}"#).unwrap();
        assert_eq!(v.to_python(2), "{\n  \"a\": [\n    1,\n    {},\n    2.0,\n    0\n  ],\n  \"b\": \"é\\n\\u0001\\\"\",\n  \"c\": null\n}");
    }

    #[test]
    fn scalars_and_nesting() {
        let v = Json::parse(r#" {"a": [1, -2.5e3, true, false, null], "b": {"c": "d"}, "e": []} "#).unwrap();
        assert_eq!(v.get("a").unwrap().as_array().unwrap()[1].as_f64(), Some(-2500.0));
        assert_eq!(v.get("a").unwrap().as_array().unwrap()[2].as_bool(), Some(true));
        assert!(v.get("a").unwrap().as_array().unwrap()[4].is_null());
        assert_eq!(v.get("b").unwrap().get("c").unwrap().as_str(), Some("d"));
        assert_eq!(v.get("e").unwrap().as_array().unwrap().len(), 0);
        assert_eq!(v.get("missing"), None);
    }

    #[test]
    fn string_escapes_and_surrogates() {
        let v = Json::parse(r#""q\" b\\ s\/ \n\t é 中 😀""#).unwrap();
        assert_eq!(v.as_str(), Some("q\" b\\ s/ \n\t é 中 😀"));
        // Raw (unescaped) UTF-8 passes through untouched.
        assert_eq!(Json::parse("\"Ġthe Ċ ñ\"").unwrap().as_str(), Some("Ġthe Ċ ñ"));
    }

    #[test]
    fn integers_for_shapes_and_ids() {
        let v = Json::parse("[0, 49151, 268435456, 1.5, -1]").unwrap();
        let a = v.as_array().unwrap();
        assert_eq!(a[2].as_usize(), Some(268_435_456));
        assert_eq!(a[3].as_usize(), None);
        assert_eq!(a[4].as_usize(), None);
    }

    #[test]
    fn errors_point_at_the_problem() {
        for bad in ["{", "[1,]", r#"{"a" 1}"#, r#""\ud83d""#, "tru", "1 2", r#""\x""#] {
            assert!(Json::parse(bad).is_err(), "{bad} should not parse");
        }
    }

    /// The real files: SmolLM2's config.json and its 2 MB tokenizer.json.
    #[test]
    fn parses_model_files() {
        let Some(dir) = crate::testutil::golden("models/SmolLM2-135M") else { return };
        let config = Json::parse(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        assert_eq!(config.get("hidden_size").unwrap().as_usize(), Some(576));
        let tok = Json::parse(&std::fs::read_to_string(dir.join("tokenizer.json")).unwrap()).unwrap();
        let vocab = tok.get("model").unwrap().get("vocab").unwrap().as_object().unwrap();
        assert_eq!(vocab.len(), 49152);
    }
}
