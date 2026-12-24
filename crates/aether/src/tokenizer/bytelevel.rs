//! GPT-2-style byte-level BPE, loaded from a Hugging Face `tokenizer.json`
//! (SmolLM2; Qwen2 adds its own pre-tokenizer in Phase 7).
//!
//! Encoding a string takes four steps:
//!
//! 1. **Special tokens** (`<|im_start|>`, `<|endoftext|>`, …) are cut out
//!    first and become their ids directly; only the text between them is
//!    tokenized.
//! 2. **Pre-tokenization** splits the text into "words" that BPE never
//!    merges across. SmolLM2 declares two pre-tokenizers in sequence:
//!    `Digits` (every digit on its own) and `ByteLevel`'s GPT-2 regex
//!    `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
//!    — contractions, an optional space glued to the following letters /
//!    numbers / symbols, and whitespace runs. [`gpt2_split`] implements that
//!    regex by hand: at each position the first alternative that matches wins.
//! 3. **Byte-level mapping**: each word's UTF-8 bytes become 256 printable
//!    stand-in characters (space → `Ġ`, newline → `Ċ`, …), so every possible
//!    byte has a token and nothing is ever "unknown".
//! 4. **BPE**: start from one symbol per byte and repeatedly merge the
//!    adjacent pair with the best (lowest) rank in the merges list, leftmost
//!    first on ties, until no listed pair remains.
//!
//! Decoding concatenates the tokens' stand-in characters and maps them back
//! to bytes.

use super::unicode_tables::{LETTER, LOWER, MARK, UPPER};
use crate::format::json::Json;
use std::collections::HashMap;
use std::io;
use std::path::Path;

/// `\p{L}`: binary search in the generated letter ranges.
pub fn is_letter(c: char) -> bool {
    in_ranges(LETTER, c)
}

/// `\p{M}` (combining marks: Mn, Mc, Me).
fn is_mark(c: char) -> bool {
    in_ranges(MARK, c)
}

fn in_ranges(ranges: &[(u32, u32)], c: char) -> bool {
    let c = c as u32;
    ranges
        .binary_search_by(|&(lo, hi)| {
            if hi < c {
                std::cmp::Ordering::Less
            } else if lo > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// `\p{N}` (general categories Nd, Nl, No).
fn is_number(c: char) -> bool {
    c.is_numeric()
}

/// `[^\s\p{L}\p{N}]`
fn is_other(c: char) -> bool {
    !c.is_whitespace() && !is_letter(c) && !is_number(c)
}

/// The GPT-2 pre-tokenizer regex, as byte ranges into `s`.
pub fn gpt2_split(s: &str) -> Vec<(usize, usize)> {
    let cs: Vec<(usize, char)> = s.char_indices().collect();
    let end = s.len();
    let at = |i: usize| cs.get(i).map(|&(b, _)| b).unwrap_or(end);
    let ch = |i: usize| cs.get(i).map(|&(_, c)| c);
    let run = |mut i: usize, f: &dyn Fn(char) -> bool| {
        while ch(i).is_some_and(f) {
            i += 1;
        }
        i
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i].1;
        // 1. contractions: 's 't 'm 'd 're 've 'll (lowercase only)
        if c == '\'' {
            let (a, b) = (ch(i + 1), ch(i + 2));
            let len = match (a, b) {
                (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => 3,
                (Some('s' | 't' | 'm' | 'd'), _) => 2,
                _ => 0,
            };
            if len > 0 {
                out.push((at(i), at(i + len)));
                i += len;
                continue;
            }
        }
        // 2-4. ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`
        let start = if c == ' ' { i + 1 } else { i };
        let mut matched = false;
        for class in [is_letter as fn(char) -> bool, is_number, is_other] {
            if ch(start).is_some_and(class) {
                let j = run(start, &class);
                out.push((at(i), at(j)));
                i = j;
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }
        // 5. `\s+(?!\S)`: a whitespace run, minus its last character when a
        //    non-space follows (that character then prefixes the next word).
        // 6. `\s+`: otherwise the whole run.
        if c.is_whitespace() {
            let j = run(i, &|c: char| c.is_whitespace());
            let j = if j < cs.len() && j - i > 1 { j - 1 } else { j };
            out.push((at(i), at(j)));
            i = j;
            continue;
        }
        unreachable!("every character is a letter, number, other or whitespace");
    }
    out
}

/// Qwen2's pre-tokenizer regex, as byte ranges into `s`:
///
/// ```text
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)      contractions, any case
/// [^\r\n\p{L}\p{N}]?\p{L}+        letters, with at most one leading char that
///                                   is not a newline, letter or digit
/// \p{N}                             one digit
///  ?[^\s\p{L}\p{N}]+[\r\n]*        symbols (optional space before, newlines after)
/// \s*[\r\n]+                       whitespace up to and including its last newline
/// \s+(?!\S) | \s+                  other whitespace, as in GPT-2
/// ```
///
/// Differences from GPT-2: contractions ignore case; a letter run absorbs
/// one preceding punctuation or space character (`(hello` is one piece);
/// numbers are always single digits; newline runs are grouped.
pub fn qwen2_split(s: &str) -> Vec<(usize, usize)> {
    qwen_like_split(s, 1, false)
}

/// Qwen3.5's pre-tokenizer: Qwen2's regex with combining marks counted as
/// part of a word, `[\p{L}\p{M}]+` instead of `\p{L}+`, and kept out of
/// symbol runs, `[^\s\p{L}\p{M}\p{N}]` instead of `[^\s\p{L}\p{N}]`.
/// The optional leading character `[^\r\n\p{L}\p{N}]` still admits a
/// mark, but a mark there starts a word run anyway, so the span is the same.
pub fn qwen35_split(s: &str) -> Vec<(usize, usize)> {
    qwen_like_split(s, 1, true)
}

/// The `llama-bpe` pre-tokenizer: Llama 3's, and the same regex LFM3
/// declares (llama.cpp's `lfm2`). Qwen2's regex with `\p{N}{1,3}` instead
/// of `\p{N}` (digits in groups of up to three).
pub fn llama_bpe_split(s: &str) -> Vec<(usize, usize)> {
    qwen_like_split(s, 3, false)
}

/// MiniCPM5's pre-tokenizer: two splits in sequence (HF `Sequence` of
/// `Split`s, llama.cpp's `minicpm5`). First `\p{N}{1,3}` cuts the text into
/// digit groups of up to three and the pieces between them; then Qwen2's
/// regex with `\p{N}+` runs over each piece on its own. A piece between two
/// digit groups holds no digit, so only the letters, symbols and whitespace
/// rules apply to it, and they apply as if the text ended at the next digit:
/// `"a  1"` is `"a"`, `"  "`, `"1"` (the whitespace run ends its piece),
/// where the `llama-bpe` regex would give `"a"`, `" "`, `" "`, `"1"`.
pub fn minicpm5_split(s: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut piece = 0;
    let mut it = s.char_indices().peekable();
    let flush = |out: &mut Vec<(usize, usize)>, a: usize, b: usize| {
        if b > a {
            out.extend(qwen_like_split(&s[a..b], 1, false).into_iter().map(|(x, y)| (a + x, a + y)));
        }
    };
    while let Some((b, c)) = it.next() {
        if !is_number(c) {
            continue;
        }
        flush(&mut out, piece, b);
        // This digit and at most two more.
        let mut e = b + c.len_utf8();
        for _ in 0..2 {
            match it.peek() {
                Some(&(nb, nc)) if is_number(nc) => {
                    e = nb + nc.len_utf8();
                    it.next();
                }
                _ => break,
            }
        }
        out.push((b, e));
        piece = e;
    }
    flush(&mut out, piece, s.len());
    out
}

/// Dory2's pre-tokenizer (llama.cpp's `pixtral`, Mistral's Tekken): Qwen2's
/// regex without the contractions, a word ending where a lowercase letter
/// is followed by an uppercase one (`"camelCase"` is `"camel"`, `"Case"`),
/// combining marks counted as either case, and symbol runs that also take
/// the slashes after them.
///
/// With `U` = `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]` and `W` =
/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`, a word is `U*W+`, else `U+W*`, after one
/// optional character that is no letter, digit or line break. A run of `U`
/// that no lowercase letter follows gives characters back until the last of
/// them is in `W` too: `"中A"` is `"中"`, `"A"`.
pub fn tekken_split(s: &str) -> Vec<(usize, usize)> {
    let upper = |c: char| in_ranges(UPPER, c) || is_mark(c) || (is_letter(c) && !in_ranges(LOWER, c));
    let lower = |c: char| is_mark(c) || (is_letter(c) && !in_ranges(UPPER, c));
    let newline = |c: char| c == '\r' || c == '\n';
    let cs: Vec<(usize, char)> = s.char_indices().collect();
    let at = |i: usize| cs.get(i).map_or(s.len(), |&(b, _)| b);
    let run = |i: usize, f: &dyn Fn(char) -> bool| i + cs[i.min(cs.len())..].iter().take_while(|&&(_, c)| f(c)).count();
    // U*W+ from i: its end, if it matches.
    let cased = |i: usize| {
        let u = run(i, &upper);
        let w = run(u, &lower);
        if w > u { Some(w) } else { (i..u).rev().find(|&j| lower(cs[j].1)).map(|j| j + 1) }
    };
    // U+W* from i, tried after U*W+.
    let capitals = |i: usize| Some(run(i, &upper)).filter(|&u| u > i).map(|u| run(u, &lower));
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i].1;
        let lead = !newline(c) && !is_letter(c) && !is_number(c);
        // The optional character is taken first, then left (a mark is both).
        let word = |f: &dyn Fn(usize) -> Option<usize>| if lead { f(i + 1).or_else(|| f(i)) } else { f(i) };
        let sym = if is_other(c) { i } else { i + 1 };
        let e = if let Some(e) = word(&cased).or_else(|| word(&capitals)) {
            e
        } else if is_number(c) {
            i + 1
        } else if (is_other(c) || c == ' ') && cs.get(sym).is_some_and(|&(_, c)| is_other(c)) {
            run(run(sym, &is_other), &|c| newline(c) || c == '/')
        } else {
            let ws = run(i, &char::is_whitespace);
            match (i..ws).rev().find(|&j| newline(cs[j].1)) {
                Some(j) => j + 1,
                None if ws < cs.len() && ws - i > 1 => ws - 1,
                None => ws,
            }
        };
        out.push((at(i), at(e)));
        i = e;
    }
    out
}

/// `marks`: `\p{M}` belongs to words (Qwen3.5), not to symbols.
fn qwen_like_split(s: &str, max_digits: usize, marks: bool) -> Vec<(usize, usize)> {
    let is_letter = |c: char| is_letter(c) || (marks && is_mark(c));
    let is_other = |c: char| !c.is_whitespace() && !is_letter(c) && !is_number(c);
    let cs: Vec<(usize, char)> = s.char_indices().collect();
    let end = s.len();
    let at = |i: usize| cs.get(i).map(|&(b, _)| b).unwrap_or(end);
    let ch = |i: usize| cs.get(i).map(|&(_, c)| c);
    let run = |mut i: usize, f: &dyn Fn(char) -> bool| {
        while ch(i).is_some_and(f) {
            i += 1;
        }
        i
    };
    let newline = |c: char| c == '\r' || c == '\n';
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i].1;
        // 1. contractions, case-insensitive
        if c == '\'' {
            let low = |k: usize| ch(i + k).map(|c| c.to_ascii_lowercase());
            let len = match (low(1), low(2)) {
                (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => 3,
                (Some('s' | 't' | 'm' | 'd'), _) => 2,
                _ => 0,
            };
            if len > 0 {
                out.push((at(i), at(i + len)));
                i += len;
                continue;
            }
        }
        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        let lead = !newline(c) && !is_letter(c) && !is_number(c);
        let letters_from = if is_letter(c) {
            Some(i)
        } else if lead && ch(i + 1).is_some_and(is_letter) {
            Some(i + 1)
        } else {
            None
        };
        if let Some(j) = letters_from {
            let e = run(j, &is_letter);
            out.push((at(i), at(e)));
            i = e;
            continue;
        }
        // 3. \p{N}{1,max_digits}
        if is_number(c) {
            let mut e = i;
            while e < cs.len() && e - i < max_digits && is_number(cs[e].1) {
                e += 1;
            }
            out.push((at(i), at(e)));
            i = e;
            continue;
        }
        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        let sym_from = if is_other(c) {
            Some(i)
        } else if c == ' ' && ch(i + 1).is_some_and(is_other) {
            Some(i + 1)
        } else {
            None
        };
        if let Some(j) = sym_from {
            let e = run(run(j, &is_other), &newline);
            out.push((at(i), at(e)));
            i = e;
            continue;
        }
        // 5. \s*[\r\n]+: through the last newline of this whitespace run
        let ws_end = run(i, &|c: char| c.is_whitespace());
        if let Some(last_nl) = (i..ws_end).rev().find(|&k| newline(cs[k].1)) {
            out.push((at(i), at(last_nl + 1)));
            i = last_nl + 1;
            continue;
        }
        // 6-7. \s+(?!\S), \s+
        let e = if ws_end < cs.len() && ws_end - i > 1 { ws_end - 1 } else { ws_end };
        out.push((at(i), at(e)));
        i = e;
    }
    out
}

/// The exact regex Qwen2's tokenizer.json declares (recognised verbatim).
const QWEN2_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The exact regex Qwen3.5's tokenizer.json declares (recognised verbatim).
const QWEN35_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The exact regex Llama 3's and LFM3's tokenizer.json declare (recognised
/// verbatim; llama.cpp calls the pre-tokenizer `llama-bpe` and `lfm2`).
const LLAMA_BPE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The exact regex Dory2's tokenizer.json declares (recognised verbatim).
const TEKKEN_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// MiniCPM5's two split regexes, in this order (recognised verbatim).
const DIGITS3_REGEX: &str = r"\p{N}{1,3}";
const MINICPM5_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// How text is split into words before BPE.
#[derive(Debug, Clone, Copy, PartialEq)]
enum PreTokenizer {
    /// GPT-2 regex (SmolLM2), optionally with every digit split off first.
    Gpt2 { split_digits: bool },
    /// Qwen2 regex.
    Qwen2,
    /// Qwen3.5: Qwen2's regex with combining marks joined to letters.
    Qwen35,
    /// Llama 3 and LFM3 (`llama-bpe`): Qwen2's regex with digit runs of up
    /// to three.
    LlamaBpe,
    /// MiniCPM5: digit groups of up to three split off first, then Qwen2's
    /// regex over the rest ([`minicpm5_split`]).
    MiniCpm5,
    /// Dory2 (`pixtral`): words split at case changes ([`tekken_split`]).
    Tekken,
}

/// GPT-2's byte → stand-in character table: printable Latin-1 bytes map to
/// themselves, the other 68 (controls, space, …) to U+0100 onwards.
fn bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let printable = |b: u32| (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
    let mut extra = 0;
    for b in 0..256u32 {
        table[b as usize] = if printable(b) {
            char::from_u32(b).unwrap()
        } else {
            extra += 1;
            char::from_u32(255 + extra).unwrap()
        };
    }
    table
}

pub struct Tokenizer {
    id_to_token: Vec<String>,
    vocab: HashMap<String, usize>,
    /// (left id, right id) → (rank, merged id)
    merges: HashMap<(usize, usize), (usize, usize)>,
    /// Added tokens matched verbatim before pre-tokenization, longest first.
    added: Vec<(String, usize)>,
    pre: PreTokenizer,
    /// Apply Unicode NFC first (Qwen2).
    nfc: bool,
    /// A pre-token already in the vocabulary is one token, without merges
    /// (LFM3).
    ignore_merges: bool,
    /// The BOS the post-processor prepends to text (Llama 3's
    /// `<|begin_of_text|>`), if the tokenizer declares one.
    bos: Option<usize>,
    byte_char: [char; 256],
    char_byte: HashMap<char, u8>,
}

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Merge list (in priority order) → (left id, right id) → (rank, merged id).
fn merge_ranks(vocab: &HashMap<String, usize>, list: &[(String, String)]) -> io::Result<HashMap<(usize, usize), (usize, usize)>> {
    let id = |s: &str| vocab.get(s).copied().ok_or_else(|| bad(format!("merge uses unknown token {s:?}")));
    list.iter().enumerate().map(|(rank, (a, b))| Ok(((id(a)?, id(b)?), (rank, id(&format!("{a}{b}"))?)))).collect()
}

impl Tokenizer {
    pub fn load(path: impl AsRef<Path>) -> io::Result<Tokenizer> {
        Tokenizer::from_json_text(&std::fs::read_to_string(path.as_ref())?)
    }

    /// A tokenizer from the text of a Hugging Face `tokenizer.json`.
    pub fn from_json_text(text: &str) -> io::Result<Tokenizer> {
        let j = Json::parse(text).map_err(|e| bad(format!("tokenizer.json: {e}")))?;
        let model = j.get("model").ok_or_else(|| bad("no model".into()))?;
        if model.get("type").and_then(Json::as_str) != Some("BPE") {
            return Err(bad("only BPE tokenizers are supported".into()));
        }
        let vocab_obj = model.get("vocab").and_then(Json::as_object).ok_or_else(|| bad("no vocab".into()))?;
        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        let mut id_to_token = vec![String::new(); vocab_obj.len()];
        for (tok, id) in vocab_obj {
            let id = id.as_usize().ok_or_else(|| bad(format!("bad id for {tok:?}")))?;
            if id >= id_to_token.len() {
                id_to_token.resize(id + 1, String::new());
            }
            id_to_token[id] = tok.clone();
            vocab.insert(tok.clone(), id);
        }
        let mut added = Vec::new();
        for a in j.get("added_tokens").and_then(Json::as_array).unwrap_or(&[]) {
            let (Some(content), Some(id)) = (a.get("content").and_then(Json::as_str), a.get("id").and_then(Json::as_usize)) else {
                continue;
            };
            if id >= id_to_token.len() {
                id_to_token.resize(id + 1, String::new());
            }
            id_to_token[id] = content.to_string();
            added.push((content.to_string(), id));
        }
        added.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));

        // Merges are "a b" strings (older files) or ["a", "b"] pairs (newer).
        let mut merge_list = Vec::new();
        for m in model.get("merges").and_then(Json::as_array).unwrap_or(&[]) {
            merge_list.push(match m {
                Json::Str(s) => s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())).ok_or_else(|| bad(format!("bad merge {s:?}")))?,
                Json::Arr(p) if p.len() == 2 => (p[0].as_str().unwrap_or("").to_string(), p[1].as_str().unwrap_or("").to_string()),
                _ => return Err(bad("bad merge entry".into())),
            });
        }
        let merges = merge_ranks(&vocab, &merge_list)?;

        // Normalizer: none, or NFC.
        let nfc = match j.get("normalizer") {
            None | Some(Json::Null) => false,
            Some(n) if n.get("type").and_then(Json::as_str) == Some("NFC") => true,
            Some(n) => return Err(bad(format!("unsupported normalizer {:?}", n.get("type")))),
        };
        // Pre-tokenizers supported: [Digits(individual)] + ByteLevel(regex)
        // (SmolLM2), or Split(Qwen2 regex) + ByteLevel(no regex) (Qwen2).
        // Anything else is refused rather than silently tokenized wrongly.
        let pre_json = j.get("pre_tokenizer").ok_or_else(|| bad("no pre_tokenizer".into()))?;
        let steps: Vec<&Json> = match pre_json.get("type").and_then(Json::as_str) {
            Some("Sequence") => pre_json.get("pretokenizers").and_then(Json::as_array).unwrap_or(&[]).iter().collect(),
            _ => vec![pre_json],
        };
        let (mut split_digits, mut gpt2, mut qwen2, mut qwen35, mut llama_bpe) = (false, false, false, false, false);
        // MiniCPM5's pair of splits: the digit groups, then its regex.
        let (mut digits3, mut minicpm5) = (false, false);
        let mut tekken = false;
        for step in steps {
            let flag = |k: &str| step.get(k).and_then(Json::as_bool);
            match step.get("type").and_then(Json::as_str) {
                Some("Digits") if flag("individual_digits") == Some(true) => split_digits = true,
                Some("ByteLevel") if flag("add_prefix_space") != Some(true) => gpt2 |= flag("use_regex") != Some(false),
                Some("Split") if step.get("behavior").and_then(Json::as_str) == Some("Isolated") => {
                    match step.get("pattern").and_then(|p| p.get("Regex")).and_then(Json::as_str) {
                        Some(QWEN2_REGEX) => qwen2 = true,
                        Some(QWEN35_REGEX) => qwen35 = true,
                        Some(LLAMA_BPE_REGEX) => llama_bpe = true,
                        Some(TEKKEN_REGEX) => tekken = true,
                        Some(DIGITS3_REGEX) if !minicpm5 => digits3 = true,
                        Some(MINICPM5_REGEX) if digits3 => minicpm5 = true,
                        other => return Err(bad(format!("unsupported split regex {other:?}"))),
                    }
                }
                other => return Err(bad(format!("unsupported pre-tokenizer step {other:?}"))),
            }
        }
        let pre = match (gpt2, qwen2, qwen35, llama_bpe) {
            (false, false, false, false) if tekken && !split_digits && !digits3 => PreTokenizer::Tekken,
            _ if tekken => return Err(bad("unsupported combination of pre-tokenizers".into())),
            _ if digits3 && !minicpm5 => return Err(bad("a \\p{N}{1,3} split without MiniCPM5's regex after it is not supported".into())),
            (false, false, false, false) if minicpm5 && !split_digits => PreTokenizer::MiniCpm5,
            _ if minicpm5 => return Err(bad("unsupported combination of pre-tokenizers".into())),
            (true, false, false, false) => PreTokenizer::Gpt2 { split_digits },
            (false, true, false, false) if !split_digits => PreTokenizer::Qwen2,
            (false, false, true, false) if !split_digits => PreTokenizer::Qwen35,
            (false, false, false, true) if !split_digits => PreTokenizer::LlamaBpe,
            _ => return Err(bad("unsupported combination of pre-tokenizers".into())),
        };
        let ignore_merges = model.get("ignore_merges").and_then(Json::as_bool).unwrap_or(false);

        // A post-processor that prepends a special token to the text (Llama
        // 3's `<|begin_of_text|>`): recorded, not applied — `encode` stays
        // the bare BPE, and the session adds the BOS.
        let processor: Vec<&Json> = match j.get("post_processor") {
            Some(p) if p.get("type").and_then(Json::as_str) == Some("Sequence") => p.get("processors").and_then(Json::as_array).unwrap_or(&[]).iter().collect(),
            Some(p) => vec![p],
            None => Vec::new(),
        };
        let bos_name = processor.iter().filter(|p| p.get("type").and_then(Json::as_str) == Some("TemplateProcessing")).find_map(|p| {
            let single = p.get("single").and_then(Json::as_array)?;
            let name = single.first()?.get("SpecialToken")?.get("id").and_then(Json::as_str)?;
            single.get(1)?.get("Sequence").is_some().then_some(name)
        });
        let bos = bos_name.and_then(|name| id_to_token.iter().position(|t| t == name));
        Ok(Tokenizer::assemble(id_to_token, vocab, merges, added, pre, nfc, ignore_merges, bos))
    }

    /// A Qwen2 tokenizer saved in the older layout, without
    /// `tokenizer.json` (Qwen3-TTS): `vocab.json` (token → id),
    /// `merges.txt` (one `a b` merge per line after a `#version` header) and
    /// `tokenizer_config.json`'s `added_tokens_decoder` (matched verbatim).
    /// transformers builds the same fast tokenizer from them: the Qwen2
    /// pre-tokenizer after NFC.
    pub fn from_vocab_merges(dir: impl AsRef<Path>) -> io::Result<Tokenizer> {
        let dir = dir.as_ref();
        let read = |f: &str| std::fs::read_to_string(dir.join(f));
        Tokenizer::from_vocab_merges_text(&read("vocab.json")?, &read("merges.txt")?, &read("tokenizer_config.json")?)
    }

    /// [`Tokenizer::from_vocab_merges`] from the three files' contents
    /// (kept in a Qwen3-TTS GGUF's metadata).
    pub fn from_vocab_merges_text(vocab_json: &str, merges_text: &str, tokenizer_config: &str) -> io::Result<Tokenizer> {
        let j = Json::parse(vocab_json).map_err(|e| bad(format!("vocab.json: {e}")))?;
        let obj = j.as_object().ok_or_else(|| bad("vocab.json is not an object".into()))?;
        let mut vocab = HashMap::with_capacity(obj.len());
        let mut id_to_token = vec![String::new(); obj.len()];
        for (tok, id) in obj {
            let id = id.as_usize().ok_or_else(|| bad(format!("vocab.json: bad id for {tok:?}")))?;
            if id >= id_to_token.len() {
                id_to_token.resize(id + 1, String::new());
            }
            id_to_token[id] = tok.clone();
            vocab.insert(tok.clone(), id);
        }
        let merge_list: Vec<(String, String)> = merges_text
            .lines()
            .filter(|l| !l.starts_with("#version") && !l.is_empty())
            .map(|l| l.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())).ok_or_else(|| bad(format!("merges.txt: bad line {l:?}"))))
            .collect::<io::Result<_>>()?;
        let merges = merge_ranks(&vocab, &merge_list)?;
        let cfg = Json::parse(tokenizer_config).map_err(|e| bad(format!("tokenizer_config.json: {e}")))?;
        if cfg.get("tokenizer_class").and_then(Json::as_str) != Some("Qwen2Tokenizer") {
            return Err(bad("tokenizer_config.json: only Qwen2Tokenizer is supported without tokenizer.json".into()));
        }
        let mut added = Vec::new();
        for (id, a) in cfg.get("added_tokens_decoder").and_then(Json::as_object).unwrap_or(&[]) {
            let id: usize = id.parse().map_err(|_| bad(format!("tokenizer_config.json: bad id {id:?}")))?;
            let content = a.get("content").and_then(Json::as_str).ok_or_else(|| bad(format!("tokenizer_config.json: token {id} has no content")))?;
            if id >= id_to_token.len() {
                id_to_token.resize(id + 1, String::new());
            }
            id_to_token[id] = content.to_string();
            added.push((content.to_string(), id));
        }
        added.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        Ok(Tokenizer::assemble(id_to_token, vocab, merges, added, PreTokenizer::Qwen2, true, false, None))
    }

    /// The tokenizer embedded in a GGUF file (`tokenizer.ggml.*` keys), so a
    /// `.gguf` is self-contained as it is for llama.cpp. The pre-tokenizer
    /// comes from `tokenizer.ggml.pre`: `smollm` (digits split, GPT-2 regex),
    /// `qwen2` (Qwen2 regex, plus the NFC normalisation Hugging Face applies),
    /// `llama-bpe` / `llama3` / `lfm2` (digit runs of three, ignore merges),
    /// `gpt-2`.
    ///
    /// A file that also embeds the checkpoint's own tokenizer.json (the GGUF
    /// spec's `tokenizer.huggingface.json`, which llama.cpp ignores) is
    /// tokenized from that instead: the pre-tokenizer and the normalizer are
    /// then exactly the checkpoint's, where `tokenizer.ggml.pre` is only a
    /// name. Supra2.5's files need it (plans/supra.md): its regex is
    /// `qwen35`'s, but without the NFC step Qwen3.5's tokenizer has.
    pub fn from_gguf(g: &crate::format::gguf::Gguf) -> io::Result<Tokenizer> {
        use crate::format::gguf::Value;
        let arr = |k: &str| g.get(k).and_then(Value::as_array).ok_or_else(|| bad(format!("GGUF has no {k}")));
        if g.get("tokenizer.ggml.model").and_then(Value::as_str) != Some("gpt2") {
            return Err(bad("only GGUF tokenizers of type gpt2 (byte-level BPE) are supported".into()));
        }
        if let Some(json) = g.get("tokenizer.huggingface.json").and_then(Value::as_str) {
            let t = Tokenizer::from_json_text(json)?;
            let n = arr("tokenizer.ggml.tokens")?.len();
            if t.vocab_size() != n {
                return Err(bad(format!("tokenizer.huggingface.json has {} tokens, tokenizer.ggml.tokens {n}", t.vocab_size())));
            }
            return Ok(t);
        }
        let id_to_token: Vec<String> = arr("tokenizer.ggml.tokens")?.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
        let types: Vec<u64> = arr("tokenizer.ggml.token_type")?.iter().map(|v| v.as_u64().unwrap_or(1)).collect();
        let vocab: HashMap<String, usize> = id_to_token.iter().enumerate().map(|(i, t)| (t.clone(), i)).collect();
        // Control (3) and user-defined (4) tokens are matched verbatim.
        let mut added: Vec<(String, usize)> = types.iter().enumerate().filter(|&(_, &t)| t == 3 || t == 4).map(|(i, _)| (id_to_token[i].clone(), i)).collect();
        added.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        let merge_list: Vec<(String, String)> = arr("tokenizer.ggml.merges")?
            .iter()
            .map(|v| v.as_str().and_then(|s| s.split_once(' ')).map(|(a, b)| (a.to_string(), b.to_string())).ok_or_else(|| bad("bad merge".into())))
            .collect::<io::Result<_>>()?;
        let merges = merge_ranks(&vocab, &merge_list)?;
        let pre_name = g.get("tokenizer.ggml.pre").and_then(Value::as_str).unwrap_or("default");
        let (pre, nfc, ignore_merges) = match pre_name {
            "smollm" => (PreTokenizer::Gpt2 { split_digits: true }, false, false),
            "qwen2" => (PreTokenizer::Qwen2, true, false),
            "qwen35" => (PreTokenizer::Qwen35, true, false),
            "llama-bpe" | "llama3" | "lfm2" => (PreTokenizer::LlamaBpe, false, true),
            "minicpm5" => (PreTokenizer::MiniCpm5, false, false),
            "pixtral" => (PreTokenizer::Tekken, false, true),
            "gpt-2" | "default" => (PreTokenizer::Gpt2 { split_digits: false }, false, false),
            other => return Err(bad(format!("GGUF pre-tokenizer {other:?} is not supported"))),
        };
        // llama.cpp adds a BOS for `llama-bpe` unless the file says
        // otherwise; LFM3's own template writes its BOS, so it is not one.
        let add_bos = g.get("tokenizer.ggml.add_bos_token").and_then(Value::as_bool).unwrap_or(matches!(pre_name, "llama-bpe" | "llama3"));
        let bos = if add_bos { g.get("tokenizer.ggml.bos_token_id").and_then(Value::as_u64).map(|v| v as usize) } else { None };
        Ok(Tokenizer::assemble(id_to_token, vocab, merges, added, pre, nfc, ignore_merges, bos))
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        id_to_token: Vec<String>,
        vocab: HashMap<String, usize>,
        merges: HashMap<(usize, usize), (usize, usize)>,
        added: Vec<(String, usize)>,
        pre: PreTokenizer,
        nfc: bool,
        ignore_merges: bool,
        bos: Option<usize>,
    ) -> Tokenizer {
        let byte_char = bytes_to_unicode();
        let char_byte = byte_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Tokenizer { id_to_token, vocab, merges, added, pre, nfc, ignore_merges, bos, byte_char, char_byte }
    }

    /// The BOS the tokenizer's post-processor prepends to every text
    /// (Llama 3's `<|begin_of_text|>`), if it declares one.
    pub fn bos(&self) -> Option<usize> {
        self.bos
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// The id of a token string (e.g. a special token), if it exists.
    pub fn token_id(&self, token: &str) -> Option<usize> {
        self.added.iter().find(|(s, _)| s == token).map(|&(_, id)| id).or_else(|| self.vocab.get(token).copied())
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        let mut rest = text;
        loop {
            // Earliest added token in `rest` (the longest one at that position).
            let hit =
                self.added.iter().filter_map(|(s, id)| rest.find(s.as_str()).map(|p| (p, s.len(), *id))).min_by_key(|&(p, len, _)| (p, std::cmp::Reverse(len)));
            match hit {
                Some((p, len, id)) => {
                    self.encode_plain(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + len..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    return out;
                }
            }
        }
    }

    /// The raw bytes of one token (for streaming output: a multi-byte
    /// character may be split across tokens, so bytes, not text).
    pub fn token_bytes(&self, id: usize) -> Vec<u8> {
        if self.added.iter().any(|&(_, a)| a == id) {
            return self.id_to_token[id].as_bytes().to_vec();
        }
        self.id_to_token[id].chars().map(|c| self.char_byte.get(&c).copied().unwrap_or(b'?')).collect()
    }

    /// Steps 2–4 for text without special tokens.
    fn encode_plain(&self, text: &str, out: &mut Vec<usize>) {
        let normalized = if self.nfc { super::nfc::nfc(text) } else { std::borrow::Cow::Borrowed(text) };
        let text: &str = &normalized;
        if matches!(self.pre, PreTokenizer::Qwen2 | PreTokenizer::Qwen35 | PreTokenizer::LlamaBpe | PreTokenizer::MiniCpm5 | PreTokenizer::Tekken) {
            let spans = match self.pre {
                PreTokenizer::Qwen2 => qwen2_split(text),
                PreTokenizer::Qwen35 => qwen35_split(text),
                PreTokenizer::MiniCpm5 => minicpm5_split(text),
                PreTokenizer::Tekken => tekken_split(text),
                _ => llama_bpe_split(text),
            };
            for (a, b) in spans {
                self.bpe(&text[a..b], out);
            }
            return;
        }
        // Digits pre-tokenizer: each numeric character becomes its own piece.
        let mut pieces = Vec::new();
        if self.pre == (PreTokenizer::Gpt2 { split_digits: true }) {
            let mut start = 0;
            for (b, c) in text.char_indices() {
                if c.is_numeric() {
                    pieces.push(&text[start..b]);
                    pieces.push(&text[b..b + c.len_utf8()]);
                    start = b + c.len_utf8();
                }
            }
            pieces.push(&text[start..]);
        } else {
            pieces.push(text);
        }
        for piece in pieces.into_iter().filter(|p| !p.is_empty()) {
            for (a, b) in gpt2_split(piece) {
                self.bpe(&piece[a..b], out);
            }
        }
    }

    /// Byte-level mapping and merges for one pre-tokenized word.
    fn bpe(&self, word: &str, out: &mut Vec<usize>) {
        let mapped: String = word.bytes().map(|b| self.byte_char[b as usize]).collect();
        if self.ignore_merges
            && let Some(&id) = self.vocab.get(&mapped)
        {
            out.push(id);
            return;
        }
        let mut syms: Vec<usize> = mapped.chars().map(|c| self.vocab[&c.to_string()]).collect();
        loop {
            // The best-ranked adjacent pair, leftmost on ties.
            let best = syms.windows(2).enumerate().filter_map(|(i, w)| self.merges.get(&(w[0], w[1])).map(|&(rank, id)| (rank, i, id))).min();
            let Some((_, i, id)) = best else { break };
            syms[i] = id;
            syms.remove(i + 1);
        }
        out.extend(syms);
    }

    /// Text for `ids`: stand-in characters mapped back to bytes, then UTF-8
    /// (invalid sequences, e.g. half an emoji, become U+FFFD).
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let tok = &self.id_to_token[id];
            if self.added.iter().any(|&(_, a)| a == id) {
                bytes.extend_from_slice(tok.as_bytes());
                continue;
            }
            for c in tok.chars() {
                match self.char_byte.get(&c) {
                    Some(&b) => bytes.push(b),
                    None => bytes.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::golden;

    fn words(s: &str) -> Vec<&str> {
        gpt2_split(s).into_iter().map(|(a, b)| &s[a..b]).collect()
    }

    /// Hand-checked splits of the GPT-2 regex.
    #[test]
    fn gpt2_regex_cases() {
        assert_eq!(words("Hello world"), ["Hello", " world"]);
        assert_eq!(words("it's  ok!!"), ["it", "'s", " ", " ok", "!!"]);
        assert_eq!(words("a   b"), ["a", "  ", " b"]);
        assert_eq!(words("end   "), ["end", "   "]);
        assert_eq!(words("x\n\ny"), ["x", "\n", "\n", "y"]);
        assert_eq!(words("café 中文"), ["café", " 中文"]);
        assert_eq!(words("'x 'LL"), ["'", "x", " '", "LL"]);
    }

    /// Hand-checked splits of Qwen2's regex.
    #[test]
    fn qwen2_regex_cases() {
        let w = |s: &'static str| qwen2_split(s).into_iter().map(|(a, b)| &s[a..b]).collect::<Vec<_>>();
        assert_eq!(w("Hello world"), ["Hello", " world"]);
        assert_eq!(w("(hello) 123"), ["(hello", ")", " ", "1", "2", "3"]);
        assert_eq!(w("IT'S ok"), ["IT", "'S", " ok"]);
        assert_eq!(w("a\n\n  b"), ["a", "\n\n", " ", " b"]);
        assert_eq!(w("x  \n y"), ["x", "  \n", " y"]);
        assert_eq!(w("!!\n\nz"), ["!!\n\n", "z"]);
    }

    /// Hand-checked splits of the `llama-bpe` regex (Llama 3, LFM3): digit
    /// runs of up to three, and otherwise Qwen2's rules.
    #[test]
    fn llama_bpe_regex_cases() {
        let w = |s: &'static str| llama_bpe_split(s).into_iter().map(|(a, b)| &s[a..b]).collect::<Vec<_>>();
        assert_eq!(w("Hello world"), ["Hello", " world"]);
        assert_eq!(w("1234567"), ["123", "456", "7"]);
        assert_eq!(w("a1234b"), ["a", "123", "4", "b"]);
        assert_eq!(w("(hello) 12345"), ["(hello", ")", " ", "123", "45"]);
        assert_eq!(w("IT'S ok"), ["IT", "'S", " ok"]);
        assert_eq!(w("a\n\n  b"), ["a", "\n\n", " ", " b"]);
    }

    /// Hand-checked splits of MiniCPM5's two-step pre-tokenizer.
    #[test]
    fn minicpm5_regex_cases() {
        let w = |s: &'static str| minicpm5_split(s).into_iter().map(|(a, b)| &s[a..b]).collect::<Vec<_>>();
        assert_eq!(w("Hello world"), ["Hello", " world"]);
        assert_eq!(w("1234567"), ["123", "456", "7"]);
        assert_eq!(w("a  1"), ["a", "  ", "1"]);
        assert_eq!(w("x   23 y"), ["x", "   ", "23", " y"]);
        assert_eq!(w("(12)[345]"), ["(", "12", ")[", "345", "]"]);
        assert_eq!(w("IT'S ok"), ["IT", "'S", " ok"]);
        assert_eq!(w(""), Vec::<&str>::new());
    }

    /// Hand-checked splits of Dory2's regex.
    #[test]
    fn tekken_regex_cases() {
        let w = |s: &'static str| tekken_split(s).into_iter().map(|(a, b)| &s[a..b]).collect::<Vec<_>>();
        assert_eq!(w("Hello world"), ["Hello", " world"]);
        assert_eq!(w("camelCase HTTPServer"), ["camel", "Case", " HTTPServer"]);
        assert_eq!(w("it's 42"), ["it", "'s", " ", "4", "2"]);
        assert_eq!(w("https://a.b/c"), ["https", "://", "a", ".b", "/c"]);
        assert_eq!(w("中A"), ["中", "A"]);
        assert_eq!(w("a\n\n  b"), ["a", "\n\n", " ", " b"]);
        assert_eq!(w(""), Vec::<&str>::new());
    }

    /// Dory2's tokenizer against HF tokenizers
    /// (`tools/gen_dory2_tokenizer.py`), from the tokenizer.json and from
    /// the GGUF (`tokenizer.ggml.pre` `pixtral`).
    #[test]
    fn dory2_matches_hf_tokenizers_on_corpus() {
        check_corpus("dory2/tokenizer.json", "dory2");
        check_corpus("dory2/Dory2.0-4B-Q4_K_M.gguf", "dory2");
    }

    /// MiniCPM5's tokenizer (130k vocabulary, no normalizer, the digit split
    /// then its regex) against HF tokenizers, from the tokenizer.json and
    /// from the GGUF (`tokenizer.ggml.pre` `minicpm5`).
    #[test]
    fn minicpm5_matches_hf_tokenizers_on_corpus() {
        check_corpus("minicpm5/tokenizer.json", "minicpm5");
        if crate::testutil::host_golden("minicpm5/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf").is_some() {
            check_corpus("../hostdata/minicpm5/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf", "minicpm5");
        }
    }

    /// Qwen2.5's tokenizer (NFC + its own regex, 151k vocabulary) against
    /// HF tokenizers on the same corpus.
    #[test]
    fn qwen2_matches_hf_tokenizers_on_corpus() {
        check_corpus("models/Qwen2.5-0.5B-Instruct/tokenizer.json", "qwen2.5-0.5b");
    }

    /// Hand-checked splits of Qwen3.5's regex: marks stay in words.
    #[test]
    fn qwen35_regex_cases() {
        let w = |s: &'static str| qwen35_split(s).into_iter().map(|(a, b)| &s[a..b]).collect::<Vec<_>>();
        assert_eq!(w("Hello world"), ["Hello", " world"]);
        assert_eq!(w("हिन्दी में"), ["हिन्दी", " में"]);
        assert_eq!(w("!\u{301}?"), ["!\u{301}", "?"]);
        assert_eq!(w("1\u{301}"), ["1", "\u{301}"]);
        // Qwen2's regex treats the same marks as symbols.
        let q2 = |s: &'static str| qwen2_split(s).into_iter().map(|(a, b)| &s[a..b]).collect::<Vec<_>>();
        assert_eq!(q2("हिन्दी"), ["ह", "िन", "्द", "ी"]);
    }

    /// Qwen3.5's tokenizer (Intern-Decision-0.8B's copy: NFC, the regex
    /// with `\p{M}`, 248k vocabulary, `<decision>`) against HF tokenizers.
    #[test]
    fn qwen35_matches_hf_tokenizers_on_corpus() {
        check_corpus("models/Intern-Decision-0.8B/tokenizer.json", "qwen35");
    }

    /// The tokenizer in our llama.cpp conversion (`tokenizer.ggml.pre`
    /// `qwen35`) must behave the same as the tokenizer.json.
    #[test]
    fn qwen35_gguf_tokenizer_matches_hf_tokenizers() {
        check_corpus("gguf/Intern-Decision-0.8B-q8_0.gguf", "qwen35");
    }

    /// LFM3's tokenizer: no normalizer, `\p{N}{1,3}`, `ignore_merges`, 140
    /// added tokens, against HF tokenizers on 436 strings.
    #[test]
    fn lfm2_matches_hf_tokenizers_on_corpus() {
        check_corpus("models/LFM3-1.7B/tokenizer.json", "lfm3");
    }

    /// Llama 3.2's tokenizer (`llama-bpe`: digit runs of three,
    /// `ignore_merges`, 256 added tokens) against HF tokenizers on the
    /// corpus, and the one embedded in the Q8_0 GGUF (`tokenizer.ggml.pre`
    /// `llama-bpe`) must behave the same. The corpus is encoded without the
    /// BOS the post-processor prepends, as for llama2.c: the session's
    /// business.
    #[test]
    fn llama3_matches_hf_tokenizers_on_corpus() {
        check_corpus("models/Llama-3.2-1B-Instruct/tokenizer.json", "llama3.2-1b");
        check_corpus("gguf/Llama-3.2-1B-Instruct-Q8_0.gguf", "llama3.2-1b");
    }

    /// Qwen3's tokenizer is Qwen2's: the same byte-level BPE over 151 936
    /// tokens with Qwen2's pre-tokenizer regex and NFC, in the checkpoint's
    /// tokenizer.json and in the GGUF (`tokenizer.ggml.pre` `qwen2`).
    #[test]
    fn qwen3_matches_hf_tokenizers_on_corpus() {
        check_corpus("models/Qwen3-0.6B/tokenizer.json", "qwen3-0.6b");
        check_corpus("gguf/Qwen3-0.6B-Q8_0.gguf", "qwen3-0.6b");
    }

    /// Supra2.5's tokenizer (plans/supra.md): Qwen3.5's regex, no
    /// normalizer, 16384 tokens. The tokenizer.json, and our fixed GGUF that
    /// embeds it (`tools/supra_gguf.py`, `tokenizer.huggingface.json`),
    /// against HF tokenizers. The published GGUFs say `default` and split
    /// with GPT-2's regex here: 86 of the 456 strings differ, mostly runs
    /// of newlines and contractions.
    #[test]
    fn supra25_matches_hf_tokenizers_on_corpus() {
        check_corpus("models/Supra2.5-Pro-Instruct/tokenizer.json", "supra2.5");
        check_corpus("gguf/Supra2.5-65M-fixed.Q4_K_M.gguf", "supra2.5");
    }

    /// The tokenizer embedded in the official Q4_K_M GGUF must behave the
    /// same as the tokenizer.json it was converted from.
    #[test]
    fn lfm3_gguf_tokenizer_matches_hf_tokenizers() {
        check_corpus("gguf/LFM3-1.7B-Q4_K_M.gguf", "lfm3");
    }

    /// 433 strings (whitespace, Unicode scripts, emoji, code, chat markup
    /// with special tokens, random mixes) must encode to exactly the ids HF
    /// `tokenizers` produces, and decode to exactly its text.
    #[test]
    fn matches_hf_tokenizers_on_corpus() {
        check_corpus("models/SmolLM2-135M/tokenizer.json", "smollm2-135m");
    }

    /// The tokenizer embedded in llama.cpp's GGUF conversion of SmolLM2
    /// must behave exactly like HF's tokenizer.json.
    #[test]
    fn gguf_tokenizer_matches_hf_tokenizers() {
        check_corpus("gguf/smollm2-135m-q8_0.gguf", "smollm2-135m");
        check_corpus("gguf/qwen2.5-0.5b-q8_0.gguf", "qwen2.5-0.5b");
    }

    fn check_corpus(tokenizer: &str, dir: &str) {
        let load = |p: std::path::PathBuf| {
            if p.extension().is_some_and(|e| e == "gguf") {
                Tokenizer::from_gguf(&crate::format::gguf::Gguf::open(p).unwrap()).unwrap()
            } else {
                Tokenizer::load(p).unwrap()
            }
        };
        let (Some(t), Some(c), Some(e), Some(d)) =
            (golden(tokenizer).map(load), golden(&format!("{dir}/corpus.txt")), golden(&format!("{dir}/encoded.txt")), golden(&format!("{dir}/decoded.txt")))
        else {
            return;
        };
        let (corpus, enc, dec) = (std::fs::read_to_string(c).unwrap(), std::fs::read_to_string(e).unwrap(), std::fs::read_to_string(d).unwrap());
        let (strings, lines, decoded): (Vec<&str>, Vec<&str>, Vec<&str>) = (corpus.split('\x1e').collect(), enc.lines().collect(), dec.split('\x1e').collect());
        assert_eq!((strings.len(), lines.len()), (decoded.len(), decoded.len()));
        let mut bad = 0;
        for ((s, line), want_text) in strings.iter().zip(&lines).zip(&decoded) {
            let want: Vec<usize> = line.split(' ').filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect();
            let got = t.encode(s);
            if got != want {
                bad += 1;
                eprintln!("MISMATCH {s:?}\n  ours {got:?}\n  hf   {want:?}");
            }
            assert_eq!(t.decode(&want), *want_text, "decoding {want:?}");
        }
        assert_eq!(bad, 0, "{bad} of {} strings encode differently from HF", strings.len());
        println!("{tokenizer}: {} strings, encode and decode identical to HF tokenizers", strings.len());
    }
}
