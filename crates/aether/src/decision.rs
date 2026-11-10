//! Decision models: typed answers in one forward pass, no generated text.
//!
//! A request is a *state* (any JSON value: text, a record, a list) and up to
//! 16 named *questions*. A question is a `choice` among named options, a
//! `score` on ordered levels, or a `noul` (no / yes). The answer to each is a
//! probability for every option ("Jev-compatible" requests, after TypeSafe's
//! hosted Jev).
//!
//! The models here are Intern-Decision's (InternLM, Apache-2.0, fine-tunes
//! of Qwen3.5). The format follows the checkpoint's own `inference.py`
//! (revision 42457fa), checked against transformers on the same requests
//! (`tools/gen_decision_goldens.py`):
//!
//! 1. Each question's options get single-token symbols `A…Z a…z 0…9` in
//!    order (a `noul` is always `[no, yes]`; a `score` list is levels
//!    `0, 1, …`).
//! 2. The prompt is the chat template with a system message, a user turn
//!    holding the state (`json.dumps(indent=2)`) and the schema (one line
//!    per question and per option), and an **assistant turn already
//!    written**: a JSON object with one `"<decision>"` marker per question.
//! 3. One forward pass over the whole prompt. Question i's logits are read
//!    at the token just **before** its marker; later questions see the
//!    earlier markers, never earlier answers.
//! 4. A softmax over the question's own symbol logits, then temperature
//!    scaling (`p^(1/T)` renormalized, i.e. a softmax of logits / T) with the
//!    model's calibrated T. The decision is the most likely option (ties to
//!    the smaller option name); a `noul` reports `p(yes)`, a `score` the
//!    expected level.

use crate::format::gguf::{Gguf, Value};
use crate::format::json::{Json, python_float};
use crate::tokenizer::bytelevel;

/// The marker token the prompt's answer skeleton holds per question.
pub const MARKER: &str = "<decision>";

/// Option symbols, in order: 62, one token each.
const SYMBOLS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

/// The most questions one request may ask.
pub const MAX_QUESTIONS: usize = 16;
/// The most images one request takes (the reference's limit).
pub const MAX_IMAGES: usize = 8;
/// The vision tokens of Qwen3.5's template.
pub const VISION_START: &str = "<|vision_start|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VISION_END: &str = "<|vision_end|>";

const SYSTEM_PROMPT: &str = "You are a careful decision assistant. Use the state and decision schema in the user message to make the requested decisions. \
For every field, choose exactly one answer symbol (e.g. A, B, C, ...) from its listed options and return one valid JSON object mapping each field name \
to its chosen symbol. Use the field names and symbols exactly as given. Do not include explanations, Markdown, or extra text.";

const NOUL_YES: &str = "The answer is yes (affirmative, or align with the claim).";
const NOUL_NO: &str = "The answer is no (negative, or disagree with the claim).";

/// Intern-Decision's calibrated temperatures (`DEFAULT_TEMPERATURE` of each
/// size's `inference.py`), by the GGUF's `general.size_label`.
const INTERN_DECISION_T: &[(&str, f64)] = &[("0.8B", 2.747760550703), ("2B", 2.100509348278), ("4B", 1.99241824)];

/// The kind of a question.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuestionKind {
    /// One of several named options.
    Choice,
    /// One of several ordered, numbered levels; also gives the expected level.
    Score,
    /// No or yes; also gives p(yes).
    Noul,
}

impl QuestionKind {
    pub fn name(self) -> &'static str {
        match self {
            QuestionKind::Choice => "choice",
            QuestionKind::Score => "score",
            QuestionKind::Noul => "noul",
        }
    }
}

/// How a loaded model answers decision requests.
#[derive(Debug, Clone)]
pub struct Profile {
    /// What the readout calls the model, as the reference does:
    /// `Intern-Decision-0.8B`.
    pub name: String,
    /// Calibration temperature per kind: choice, score, noul.
    pub temperature: [f64; 3],
    /// The `<decision>` token.
    pub marker: usize,
    /// The image placeholder token, if the vocabulary has one.
    pub image_pad: Option<usize>,
    /// The token of each option symbol, in order.
    pub symbols: Vec<usize>,
}

impl Profile {
    /// The decision profile a GGUF describes, if it is a decision model this
    /// engine knows the prompt of: Intern-Decision (by `general.basename`,
    /// with a `<decision>` token). The temperatures come from
    /// `{arch}.decision.temperature.{choice,score,noul}` when the file has
    /// them, else from the checkpoint's `inference.py` by size.
    pub fn from_gguf(g: &Gguf, tok: &bytelevel::Tokenizer) -> Option<Profile> {
        let s = |k: &str| g.get(k).and_then(Value::as_str);
        if s("general.basename") != Some("Intern-Decision") {
            return None;
        }
        let marker = tok.token_id(MARKER)?;
        let symbols: Option<Vec<usize>> = SYMBOLS
            .chars()
            .map(|c| {
                let ids = tok.encode(c.encode_utf8(&mut [0; 4]));
                (ids.len() == 1).then(|| ids[0])
            })
            .collect();
        let size = s("general.size_label").unwrap_or("");
        let default = INTERN_DECISION_T.iter().find(|(l, _)| *l == size).map(|&(_, t)| t)?;
        let arch = s("general.architecture").unwrap_or("");
        let t = |kind: &str| g.get(&format!("{arch}.decision.temperature.{kind}")).and_then(Value::as_f64).unwrap_or(default);
        Some(Profile {
            name: format!("Intern-Decision-{size}"),
            temperature: [t("choice"), t("score"), t("noul")],
            marker,
            image_pad: tok.token_id(IMAGE_PAD),
            symbols: symbols?,
        })
    }

    fn temperature_of(&self, kind: QuestionKind) -> f64 {
        self.temperature[kind as usize]
    }
}

/// One question, ready to read: its options as (value, description).
#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    pub kind: QuestionKind,
    pub options: Vec<(String, String)>,
}

/// A request turned into a prompt.
#[derive(Debug, Clone)]
pub struct Compiled {
    /// The whole prompt, chat template included.
    pub prompt: String,
    pub fields: Vec<Field>,
}

/// Python's `str()` of a JSON scalar, as the option lines print it.
fn py_str(v: &Json) -> Result<String, String> {
    Ok(match v {
        Json::Str(s) => s.clone(),
        Json::Null => "None".into(),
        Json::Bool(true) => "True".into(),
        Json::Bool(false) => "False".into(),
        Json::Int(d) => d.clone(),
        Json::Num(n) => python_float(*n),
        Json::Arr(_) | Json::Obj(_) => return Err("an option's description must be text, a number, a boolean or null".into()),
    })
}

/// Python's `float(key)` succeeding with a finite value: a score object's
/// keys must be numbers (`"1"`, `"2.5"`, `" 3 "`).
fn finite_number(key: &str) -> bool {
    let k = key.trim().replace('_', "");
    !k.is_empty() && k.parse::<f64>().is_ok_and(f64::is_finite) && !k.eq_ignore_ascii_case("inf") && !k.eq_ignore_ascii_case("nan")
}

fn options(kind: QuestionKind, criteria: Option<&Json>) -> Result<Vec<(String, String)>, String> {
    match kind {
        QuestionKind::Choice => {
            let c = criteria.and_then(Json::as_object).ok_or("a choice's criteria must be an object of option: description")?;
            c.iter().map(|(k, v)| Ok((k.clone(), py_str(v)?))).collect()
        }
        QuestionKind::Score => match criteria {
            Some(Json::Arr(levels)) => levels.iter().enumerate().map(|(i, v)| Ok((i.to_string(), py_str(v)?))).collect(),
            Some(Json::Obj(pairs)) => {
                if let Some((k, _)) = pairs.iter().find(|(k, _)| !finite_number(k)) {
                    return Err(format!("a score's option keys must be finite numbers, not {k:?}"));
                }
                pairs.iter().map(|(k, v)| Ok((k.clone(), py_str(v)?))).collect()
            }
            _ => Err("a score's criteria must be a list of levels or an object of number: description".into()),
        },
        QuestionKind::Noul => {
            let empty = Vec::new();
            let d = criteria.and_then(Json::as_object).map_or(&empty[..], |o| o);
            let find = |names: &[&str], default: &str| -> Result<String, String> {
                match d.iter().find(|(k, _)| names.contains(&k.to_lowercase().as_str())) {
                    Some((_, v)) => py_str(v),
                    None => Ok(default.to_string()),
                }
            };
            Ok(vec![("no".into(), find(&["no", "false", "0"], NOUL_NO)?), ("yes".into(), find(&["yes", "true", "1"], NOUL_YES)?)])
        }
    }
}

/// Python's `str.strip()`: Unicode whitespace and the separators
/// U+001C..U+001F.
fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// Checks a request and builds its prompt. Errors name what is wrong.
/// Images (the Jev `images` list) are not supported yet.
pub fn compile(req: &Json, images: usize) -> Result<Compiled, String> {
    if !matches!(req, Json::Obj(_)) {
        return Err("a request is a JSON object with \"state\" and \"questions\"".into());
    }
    let state = req.get("state").ok_or("the request has no \"state\"")?;
    let named = match req.get("images") {
        None | Some(Json::Null) => 0,
        Some(Json::Arr(a)) if a.is_empty() => 0,
        Some(Json::Arr(a)) if a.len() <= MAX_IMAGES && a.iter().all(|i| i.as_str().is_some_and(|s| !s.is_empty())) => a.len(),
        Some(_) => return Err(format!("\"images\" must be a list of 1 to {MAX_IMAGES} image names (files, URLs)")),
    };
    if images > MAX_IMAGES {
        return Err(format!("{images} images: a request takes 1 to {MAX_IMAGES}"));
    }
    match (named, images) {
        (n, 0) if n > 0 => return Err(format!("the request names {n} images but their pixels were not given (the caller decodes them)")),
        (n, m) if n > 0 && n != m => return Err(format!("the request names {n} images but {m} were given")),
        _ => {}
    }
    let questions = req.get("questions").and_then(Json::as_object).ok_or("\"questions\" must be an object of name: question")?;
    if !(1..=MAX_QUESTIONS).contains(&questions.len()) {
        return Err(format!("ask 1 to {MAX_QUESTIONS} questions, not {}", questions.len()));
    }
    let mut fields: Vec<Field> = Vec::with_capacity(questions.len());
    let mut lines = Vec::new();
    for (name, q) in questions {
        if name.is_empty() {
            return Err("question names must not be empty".into());
        }
        if fields.iter().any(|f| &f.name == name) {
            return Err(format!("question {name:?} is asked twice"));
        }
        let kind = match q.get("type").and_then(Json::as_str) {
            Some("choice") => QuestionKind::Choice,
            Some("score") => QuestionKind::Score,
            Some("noul") => QuestionKind::Noul,
            _ => return Err(format!("question {name:?}: \"type\" must be \"choice\", \"score\" or \"noul\"")),
        };
        let opts = options(kind, q.get("criteria")).map_err(|e| format!("question {name:?}: {e}"))?;
        if !(1..=SYMBOLS.len()).contains(&opts.len()) {
            return Err(format!("question {name:?}: give 1 to {} options, not {}", SYMBOLS.len(), opts.len()));
        }
        let instructions = match q.get("instructions") {
            None => String::new(),
            Some(Json::Str(s)) => s.clone(),
            Some(_) => return Err(format!("question {name:?}: \"instructions\" must be text")),
        };
        lines.push(format!("{name}: {instructions}"));
        for (sym, (value, desc)) in SYMBOLS.chars().zip(&opts) {
            lines.push(format!("    {sym} = {value}: {desc}"));
        }
        fields.push(Field { name: name.clone(), kind, options: opts });
    }
    let user = format!(
        "Return one answer for every field using the supplied answer symbols.\n\n## State\n{}\n## Decision schema\n{}",
        state.to_python(2),
        lines.join("\n")
    );
    if user.contains(MARKER) {
        return Err(format!("the request contains the reserved marker {MARKER}"));
    }
    let skeleton = Json::Obj(fields.iter().map(|f| (f.name.clone(), Json::Str(MARKER.into()))).collect()).to_python(4);
    // The chat template trims every message (Jinja's `trim`).
    let (system, user, skeleton) = (py_strip(SYSTEM_PROMPT), py_strip(&user), py_strip(&skeleton));
    // Images come first in the user turn, each named as the reference's
    // template does with `add_vision_id`; the image's tokens replace its
    // one placeholder later.
    let pictures: String = (1..=images).map(|k| format!("Picture {k}: {VISION_START}{IMAGE_PAD}{VISION_END}")).collect();
    let user = format!("{pictures}{user}");
    let prompt = format!(
        "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{skeleton}<|im_end|>\n"
    );
    Ok(Compiled { prompt, fields })
}

/// A prompt's token ids with each image placeholder (`pad`) replaced by
/// its image's tokens, `gh × gw` merged patches in row order (`grids`, one
/// per placeholder), and every token's (t, h, w) position: text counts on
/// from 0; an image starting at `s` puts its token (r, c) at
/// `(s, s + r, s + c)`, and the text after it resumes at `s + max(gh, gw)`.
pub fn expand_images(ids: &[usize], pad: usize, grids: &[(usize, usize)]) -> Result<Expanded, String> {
    let slots = ids.iter().filter(|&&t| t == pad).count();
    if slots != grids.len() {
        return Err(format!("the prompt has {slots} image placeholders for {} images", grids.len()));
    }
    let total = ids.len() - slots + grids.iter().map(|&(h, w)| h * w).sum::<usize>();
    let (mut out, mut pos, mut firsts) = (Vec::with_capacity(total), Vec::with_capacity(total), Vec::with_capacity(grids.len()));
    let (mut cur, mut next) = (0, grids.iter());
    for &t in ids {
        if t != pad {
            out.push(t);
            pos.push([cur; 3]);
            cur += 1;
            continue;
        }
        let &(gh, gw) = next.next().expect("counted above");
        firsts.push(out.len());
        for r in 0..gh {
            for c in 0..gw {
                out.push(pad);
                pos.push([cur, cur + r, cur + c]);
            }
        }
        cur += gh.max(gw);
    }
    Ok(Expanded { ids: out, pos, firsts })
}

/// A prompt with its images' tokens in place ([`expand_images`]).
pub struct Expanded {
    pub ids: Vec<usize>,
    /// Each token's (t, h, w) position.
    pub pos: Vec<[usize; 3]>,
    /// Where each image's tokens start.
    pub firsts: Vec<usize>,
}

/// The positions to read: the token before each marker, which must be one
/// per field.
pub fn read_positions(ids: &[usize], marker: usize, fields: usize) -> Result<Vec<usize>, String> {
    let rows: Vec<usize> = ids.iter().enumerate().filter(|&(_, &t)| t == marker).map(|(i, _)| i).collect();
    if rows.len() != fields || rows.first() == Some(&0) {
        return Err(format!("the prompt has {} decision markers for {fields} questions", rows.len()));
    }
    Ok(rows.into_iter().map(|i| i - 1).collect())
}

/// One question's answer.
#[derive(Debug, Clone)]
pub struct Answer {
    pub field: String,
    pub kind: QuestionKind,
    /// Every option's value and calibrated probability, in the request's
    /// order.
    pub probabilities: Vec<(String, f64)>,
    /// The most likely option (ties go to the smaller value).
    pub decision: String,
    /// Its probability.
    pub confidence: f64,
    /// For a `noul`, p(yes).
    pub noul: Option<f64>,
    /// For a `score`, the expected level Σ level · p.
    pub score: Option<f64>,
    /// For a `score`, each level's description.
    pub legend: Vec<(String, String)>,
}

/// The answers to a request: one per question, in the request's order.
#[derive(Debug, Clone)]
pub struct Decision {
    pub answers: Vec<Answer>,
    /// The model that answered.
    pub model: String,
    /// Prompt tokens of the one forward pass.
    pub input_tokens: usize,
    /// The temperatures used, choice / score / noul.
    pub temperature: [f64; 3],
    /// Wall time of the pass and the readout.
    pub elapsed: std::time::Duration,
}

/// Reads the answers from the logits at the read positions (`rows`:
/// `[fields, vocab]`).
pub fn read(profile: &Profile, compiled: &Compiled, rows: &[f32], vocab: usize) -> Vec<Answer> {
    compiled
        .fields
        .iter()
        .enumerate()
        .map(|(r, f)| {
            let row = &rows[r * vocab..(r + 1) * vocab];
            let t = profile.temperature_of(f.kind);
            // softmax(logits / T) over this field's symbols, in f64: the
            // same as softmax then p^(1/T) renormalized.
            let z: Vec<f64> = profile.symbols[..f.options.len()].iter().map(|&s| row[s] as f64 / t).collect();
            let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = z.iter().map(|&x| (x - m).exp()).collect();
            let sum: f64 = e.iter().sum();
            let probabilities: Vec<(String, f64)> = f.options.iter().zip(&e).map(|((v, _), &p)| (v.clone(), p / sum)).collect();
            let (decision, confidence) = probabilities
                .iter()
                .min_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0)))
                .map(|(v, p)| (v.clone(), *p))
                .unwrap();
            let p_of = |name: &str| probabilities.iter().find(|(v, _)| v == name).map(|&(_, p)| p);
            Answer {
                field: f.name.clone(),
                kind: f.kind,
                noul: (f.kind == QuestionKind::Noul).then(|| p_of("yes").unwrap_or(0.0)),
                score: (f.kind == QuestionKind::Score).then(|| probabilities.iter().map(|(v, p)| v.trim().parse::<f64>().unwrap_or(0.0) * p).sum()),
                legend: if f.kind == QuestionKind::Score { f.options.clone() } else { Vec::new() },
                probabilities,
                decision,
                confidence,
            }
        })
        .collect()
}

impl Decision {
    /// The answers as JSON, in the shape of Intern-Decision's
    /// `DecisionEngine.predict` (and the Jev response): `answers` by field
    /// with `type`, `probabilities`, `confidence`, `decision` and `choice` /
    /// `noul` / `score` + `legend`; `usage`; `timing`; `calibration`.
    pub fn to_json(&self) -> String {
        use crate::format::json::{python_float, python_string};
        let num = |x: f64| if x.is_finite() { python_float(x) } else { "NaN".into() };
        let mut o = String::from("{\"answers\": {");
        for (i, a) in self.answers.iter().enumerate() {
            if i > 0 {
                o.push_str(", ");
            }
            python_string(&mut o, &a.field);
            o.push_str(": {\"type\": ");
            python_string(&mut o, a.kind.name());
            o.push_str(", \"probabilities\": {");
            for (j, (v, p)) in a.probabilities.iter().enumerate() {
                if j > 0 {
                    o.push_str(", ");
                }
                python_string(&mut o, v);
                o.push_str(": ");
                o.push_str(&num(*p));
            }
            o.push_str(&format!("}}, \"confidence\": {}", num(a.confidence)));
            match a.kind {
                QuestionKind::Choice => {
                    o.push_str(", \"choice\": ");
                    python_string(&mut o, &a.decision);
                }
                QuestionKind::Noul => o.push_str(&format!(", \"noul\": {}", num(a.noul.unwrap_or(0.0)))),
                QuestionKind::Score => {
                    o.push_str(&format!(", \"score\": {}, \"legend\": {{", num(a.score.unwrap_or(0.0))));
                    for (j, (v, d)) in a.legend.iter().enumerate() {
                        if j > 0 {
                            o.push_str(", ");
                        }
                        python_string(&mut o, v);
                        o.push_str(": ");
                        python_string(&mut o, d);
                    }
                    o.push('}');
                }
            }
            o.push_str(", \"source\": \"local\", \"decision\": ");
            python_string(&mut o, &a.decision);
            o.push('}');
        }
        let ms = (self.elapsed.as_secs_f64() * 1e5).round() / 100.0;
        let n = self.answers.len();
        o.push_str(&format!(
            "}}, \"usage\": {{\"input_tokens\": {}, \"output_tokens\": {n}, \"decision_count\": {n}}}, \"timing\": {{\"inference_ms\": {}}}",
            self.input_tokens,
            num(ms)
        ));
        // One temperature, as the reference writes it; per-kind ones (a GGUF
        // may set them apart) as an object.
        let [tc, ts, tn] = self.temperature;
        let t = if tc == ts && ts == tn { num(tc) } else { format!("{{\"choice\": {}, \"score\": {}, \"noul\": {}}}", num(tc), num(ts), num(tn)) };
        o.push_str(&format!(", \"calibration\": {{\"method\": \"temperature-scaling\", \"temperature\": {t}}}, \"model\": "));
        python_string(&mut o, &self.model);
        o.push_str(", \"backend\": \"aether\"}");
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Backend, LoadOptions, Model};
    use crate::testutil::{golden, host_golden};

    /// The goldens: one request per line, with the prompt, ids, read
    /// positions and per-field answers from transformers
    /// (`tools/gen_decision_goldens.py`).
    /// Every core of the host: without a core list the CPU backend runs on
    /// one thread, and the reference checks below take an hour that way.
    fn host_cpu() -> Backend {
        Backend::Cpu { cores: Some((0..std::thread::available_parallelism().map_or(1, |n| n.get())).collect()) }
    }

    fn goldens() -> Option<Vec<Json>> {
        let p = golden("decision/intern-decision-0.8b.jsonl")?;
        let text = std::fs::read_to_string(p).unwrap();
        Some(text.lines().filter(|l| !l.is_empty()).map(|l| Json::parse(l).unwrap()).collect())
    }

    #[test]
    fn prompts_match_the_chat_template() {
        let Some(g) = goldens() else { return };
        for (i, line) in g.iter().enumerate() {
            let c = compile(line.get("request").unwrap(), 0).unwrap_or_else(|e| panic!("request {i}: {e}"));
            assert_eq!(c.prompt, line.get("prompt").and_then(Json::as_str).unwrap(), "request {i}");
            let want: Vec<&str> = line.get("answers").and_then(Json::as_object).unwrap().iter().map(|(k, _)| k.as_str()).collect();
            let got: Vec<&str> = c.fields.iter().map(|f| f.name.as_str()).collect();
            assert_eq!(got, want, "request {i}");
        }
    }

    #[test]
    fn bad_requests_are_refused() {
        let bad = [
            ("[]", "JSON object"),
            (r#"{"questions": {"a": {"type": "noul"}}}"#, "no \"state\""),
            (r#"{"state": 1, "questions": {}}"#, "1 to 16"),
            (r#"{"state": 1, "questions": {"a": {"type": "maybe"}}}"#, "\"type\""),
            (r#"{"state": 1, "questions": {"a": {"type": "choice", "criteria": {}}}}"#, "1 to 62"),
            (r#"{"state": 1, "questions": {"a": {"type": "choice"}}}"#, "criteria"),
            (r#"{"state": 1, "questions": {"a": {"type": "score", "criteria": {"x": "?"}}}}"#, "finite numbers"),
            (r#"{"state": 1, "questions": {"a": {"type": "score", "criteria": {"inf": "?"}}}}"#, "finite numbers"),
            (r#"{"state": 1, "questions": {"a": {"type": "noul", "instructions": 3}}}"#, "instructions"),
            (r#"{"state": "<decision>", "questions": {"a": {"type": "noul"}}}"#, "reserved marker"),
            (r#"{"state": 1, "images": ["x.png"], "questions": {"a": {"type": "noul"}}}"#, "pixels were not given"),
            (r#"{"state": 1, "images": "x.png", "questions": {"a": {"type": "noul"}}}"#, "list of 1 to 8"),
            (r#"{"state": 1, "images": [""], "questions": {"a": {"type": "noul"}}}"#, "list of 1 to 8"),
            (r#"{"state": 1, "questions": {"a": {"type": "noul"}, "a": {"type": "noul"}}}"#, "twice"),
        ];
        for (req, msg) in bad {
            let e = compile(&Json::parse(req).unwrap(), 0).unwrap_err();
            assert!(e.contains(msg), "{req}: {e:?} should mention {msg:?}");
        }
        let ok = r#"{"state": 1, "images": [], "questions": {"a": {"type": "score", "criteria": {" 2 ": "x", "1e1": "y"}}}}"#;
        assert!(compile(&Json::parse(ok).unwrap(), 0).is_ok());
        let two = r#"{"state": 1, "images": ["a.png", "b.png"], "questions": {"a": {"type": "noul"}}}"#;
        assert!(compile(&Json::parse(two).unwrap(), 1).unwrap_err().contains("names 2 images but 1 were given"));
        assert!(compile(&Json::parse(ok).unwrap(), 9).unwrap_err().contains("1 to 8"));
        // Images given without names: the pictures lead the user turn.
        let p = compile(&Json::parse(ok).unwrap(), 2).unwrap().prompt;
        assert!(p.contains("<|im_start|>user\nPicture 1: <|vision_start|><|image_pad|><|vision_end|>Picture 2: <|vision_start|><|image_pad|><|vision_end|>Return one answer"), "{p}");
    }

    /// Runs every golden request through [`crate::api::Session::decide`] and
    /// returns (worst probability error, decisions that differ, of how many).
    /// A differing decision must be a near tie in the reference: its top
    /// two probabilities within `tie`.
    /// `a` has `b`'s shape: the same keys in the same order, a number where
    /// it has a number, the same strings (but `backend`, the engine's name,
    /// and `.choice` / `.decision`: an 8-bit run flips a choice whose
    /// reference margin is under `tie`, and the decision checks below allow
    /// exactly that).
    fn same_shape(a: &Json, b: &Json, at: &str) {
        match (a, b) {
            (Json::Obj(x), Json::Obj(y)) => {
                let (kx, ky): (Vec<&str>, Vec<&str>) = (x.iter().map(|p| p.0.as_str()).collect(), y.iter().map(|p| p.0.as_str()).collect());
                assert_eq!(kx, ky, "keys at {at}");
                for ((k, v), (_, w)) in x.iter().zip(y) {
                    same_shape(v, w, &format!("{at}.{k}"));
                }
            }
            (Json::Arr(x), Json::Arr(y)) => {
                assert_eq!(x.len(), y.len(), "length at {at}");
                x.iter().zip(y).for_each(|(v, w)| same_shape(v, w, at));
            }
            (Json::Num(_) | Json::Int(_), Json::Num(_) | Json::Int(_)) => {}
            (Json::Str(_), Json::Str(_)) if at == ".backend" || at.ends_with(".choice") || at.ends_with(".decision") => {}
            _ => assert_eq!(a, b, "value at {at}"),
        }
    }

    fn check_model(path: std::path::PathBuf, tol: f64, tie: f64) {
        let Some(g) = goldens() else { return };
        // The checkpoint's own `DecisionEngine.predict` on the same requests
        // (`tools/check_decision_engine.py`), for the response's shape.
        let predict: Option<Vec<Json>> = golden("decision/intern-decision-0.8b.predict.jsonl")
            .map(|p| std::fs::read_to_string(p).unwrap().lines().filter(|l| !l.is_empty()).map(|l| Json::parse(l).unwrap()).collect());
        let model = Model::load(&path, &LoadOptions { backend: host_cpu(), context: 4096, ..Default::default() }).unwrap();
        let mut s = model.session().unwrap();
        assert!(s.is_decision_model());
        let (mut worst, mut flips, mut fields) = (0f64, 0, 0);
        for (i, line) in g.iter().enumerate() {
            let ids: Vec<u32> = line.get("ids").and_then(Json::as_array).unwrap().iter().map(|x| x.as_f64().unwrap() as u32).collect();
            let prompt = line.get("prompt").and_then(Json::as_str).unwrap();
            assert_eq!(s.tokenize(prompt), ids, "request {i}: token ids");
            let req = line.get("request").unwrap().to_python(0);
            let d = s.decide(&req).unwrap_or_else(|e| panic!("request {i}: {e}"));
            assert_eq!(d.input_tokens, ids.len());
            if let Some(p) = &predict {
                same_shape(&Json::parse(&d.to_json()).unwrap(), &p[i], "");
            }
            let want = line.get("answers").and_then(Json::as_object).unwrap();
            assert_eq!(d.answers.len(), want.len());
            for (a, (name, w)) in d.answers.iter().zip(want) {
                assert_eq!(&a.field, name);
                let wp = w.get("probabilities").and_then(Json::as_object).unwrap();
                assert_eq!(a.probabilities.len(), wp.len());
                let mut sorted: Vec<f64> = Vec::new();
                let mut err = 0f64;
                for ((v, p), (wv, wpv)) in a.probabilities.iter().zip(wp) {
                    assert_eq!(v, wv);
                    let wpv = wpv.as_f64().unwrap();
                    err = err.max((p - wpv).abs());
                    sorted.push(wpv);
                }
                worst = worst.max(err);
                if err > tol / 4.0 {
                    eprintln!("request {i} {name}: probability error {err:.2e}: {:?} vs {:?}", a.probabilities, wp);
                }
                sorted.sort_by(|a, b| b.total_cmp(a));
                fields += 1;
                let wd = w.get("decision").and_then(Json::as_str).unwrap();
                if a.decision != wd {
                    flips += 1;
                    let margin = sorted[0] - sorted.get(1).copied().unwrap_or(0.0);
                    assert!(margin < tie, "request {i} {name}: {} vs {wd}, reference margin {margin:.2e}", a.decision);
                }
                // noul and score follow from the probabilities; check they
                // are read the reference's way (p(yes), Σ level · p).
                if let Some(n) = a.noul {
                    assert!((n - w.get("noul").and_then(Json::as_f64).unwrap()).abs() <= err + 1e-12, "request {i} {name}: noul");
                }
                if let Some(sc) = a.score {
                    let ws = w.get("score").and_then(Json::as_f64).unwrap();
                    let top = a.legend.iter().map(|(v, _)| v.trim().parse::<f64>().unwrap().abs()).fold(1.0, f64::max);
                    assert!((sc - ws).abs() <= err * top * a.probabilities.len() as f64 + 1e-9, "request {i} {name}: score {sc} vs {ws}");
                }
            }
        }
        eprintln!("{}: {} requests, {fields} fields, worst probability error {worst:.2e}, {flips} decisions differ", path.display(), g.len());
        assert!(worst <= tol, "worst probability error {worst:.2e} > {tol:.0e}");
    }

    fn image_goldens() -> Option<(Vec<Json>, crate::format::safetensors::SafeTensors)> {
        let lines = std::fs::read_to_string(golden("decision/intern-decision-0.8b-images.jsonl")?).unwrap();
        let st = crate::format::safetensors::SafeTensors::open(golden("decision/vision.safetensors")?).unwrap();
        Some((lines.lines().filter(|l| !l.is_empty()).map(|l| Json::parse(l).unwrap()).collect(), st))
    }

    fn nums(j: &Json) -> Vec<usize> {
        j.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as usize).collect()
    }

    /// The images a golden line names, from `vision.safetensors`.
    fn line_images(line: &Json, st: &crate::format::safetensors::SafeTensors) -> Vec<crate::image::Image> {
        nums(line.get("rgb").unwrap())
            .into_iter()
            .map(|i| {
                let v = st.get(&format!("img{i}.rgb")).unwrap();
                let mut px = vec![0f32; v.numel()];
                v.to_f32(&mut px);
                crate::image::Image::new(v.shape[1], v.shape[0], px.iter().map(|&x| x as u8).collect()).unwrap()
            })
            .collect()
    }

    /// C4: a request with images becomes the processor's token ids and
    /// `get_rope_index`'s (t, h, w) positions, given its patch grids.
    #[test]
    fn image_prompts_match_the_processor() {
        let (Some((g, _)), Some(m)) = (image_goldens(), golden("gguf/Intern-Decision-0.8B-q8_0.gguf")) else { return };
        let model = Model::load(&m, &LoadOptions { backend: host_cpu(), context: 4096, ..Default::default() }).unwrap();
        let pad = model.tokenize(IMAGE_PAD);
        assert_eq!(pad.len(), 1);
        for (i, line) in g.iter().enumerate() {
            let images = line.get("rgb").and_then(Json::as_array).unwrap().len();
            let c = compile(line.get("request").unwrap(), images).unwrap();
            let ids: Vec<usize> = model.tokenize(&c.prompt).iter().map(|&t| t as usize).collect();
            let grids: Vec<(usize, usize)> = line.get("grids").and_then(Json::as_array).unwrap().iter().map(|g| (nums(g)[1] / 2, nums(g)[2] / 2)).collect();
            let Expanded { ids, pos, .. } = expand_images(&ids, pad[0] as usize, &grids).unwrap();
            assert_eq!(ids, nums(line.get("ids").unwrap()), "request {i}: token ids");
            let want: Vec<Vec<usize>> = line.get("positions").and_then(Json::as_array).unwrap().iter().map(nums).collect();
            for (j, p) in pos.iter().enumerate() {
                assert_eq!(*p, [want[0][j], want[1][j], want[2][j]], "request {i}: position of token {j}");
            }
        }
    }

    /// C5: image decisions against the checkpoint's own
    /// `DecisionEngine.predict` (f32, CPU), with the same pixel cap.
    fn check_images(lm: std::path::PathBuf, mmproj: std::path::PathBuf, tol: f64, tie: f64) {
        let Some((g, st)) = image_goldens() else { return };
        let opts = LoadOptions { backend: host_cpu(), context: 4096, mmproj: Some(mmproj.clone()), ..Default::default() };
        let model = Model::load(&lm, &opts).unwrap();
        let mut s = model.session().unwrap();
        assert!(s.has_vision());
        let (mut worst, mut flips, mut fields) = (0f64, 0, 0);
        for (i, line) in g.iter().enumerate() {
            let images = line_images(line, &st);
            let req = line.get("request").unwrap().to_python(0);
            let d = s.decide_images(&req, &images).unwrap_or_else(|e| panic!("request {i}: {e}"));
            let want = line.get("predict").unwrap();
            same_shape(&Json::parse(&d.to_json()).unwrap(), want, "");
            assert_eq!(d.input_tokens, nums(line.get("ids").unwrap()).len(), "request {i}: tokens");
            for a in &d.answers {
                let w = want.get("answers").and_then(|x| x.get(&a.field)).unwrap();
                let wp = w.get("probabilities").and_then(Json::as_object).unwrap();
                let err = a.probabilities.iter().zip(wp).map(|((_, p), (_, q))| (p - q.as_f64().unwrap()).abs()).fold(0.0, f64::max);
                eprintln!("request {i} {}: {:?} vs {wp:?}", a.field, a.probabilities);
                worst = worst.max(err);
                fields += 1;
                let wd = w.get("decision").and_then(Json::as_str).unwrap();
                if a.decision != wd {
                    flips += 1;
                    let mut ps: Vec<f64> = wp.iter().map(|(_, q)| q.as_f64().unwrap()).collect();
                    ps.sort_by(|a, b| b.total_cmp(a));
                    assert!(ps[0] - ps.get(1).copied().unwrap_or(0.0) < tie, "request {i} {}: {} vs {wd}", a.field, a.decision);
                }
            }
        }
        eprintln!(
            "{} + {}: {} requests, {fields} fields, worst probability error {worst:.2e}, {flips} decisions differ",
            lm.display(),
            mmproj.display(),
            g.len()
        );
        assert!(worst <= tol, "worst probability error {worst:.2e} > {tol:.0e}");
    }

    /// F32 LM and encoder. Measured on the PC: worst probability error
    /// 1.5e-5 over 9 fields of 5 requests, every decision equal.
    #[test]
    fn f32_images_match_the_reference() {
        let (Some(lm), Some(mm)) = (host_golden("gguf/Intern-Decision-0.8B-f32.gguf"), host_golden("gguf/mmproj-Intern-Decision-0.8B-f32.gguf")) else {
            return;
        };
        check_images(lm, mm, 1e-4, 0.0);
    }

    /// The files users load: Q8_0 LM, F16 encoder. Measured: worst 1.35e-2,
    /// every decision equal (the text-only Q8_0 check allows 5e-2).
    #[test]
    fn q8_0_images_match_the_reference() {
        let (Some(lm), Some(mm)) = (golden("gguf/Intern-Decision-0.8B-q8_0.gguf"), golden("gguf/mmproj-Intern-Decision-0.8B-f16.gguf")) else { return };
        check_images(lm, mm, 5e-2, 2e-2);
    }

    /// The response has `DecisionEngine.predict`'s shape (request 0 alone:
    /// the long checks below run every request).
    #[test]
    fn response_has_the_reference_shape() {
        let (Some(g), Some(p), Some(m)) = (goldens(), golden("decision/intern-decision-0.8b.predict.jsonl"), golden("gguf/Intern-Decision-0.8B-q8_0.gguf"))
        else {
            return;
        };
        let want = Json::parse(std::fs::read_to_string(p).unwrap().lines().next().unwrap()).unwrap();
        let model = Model::load(&m, &LoadOptions { backend: host_cpu(), context: 4096, ..Default::default() }).unwrap();
        let d = model.session().unwrap().decide(&g[0].get("request").unwrap().to_python(0)).unwrap();
        same_shape(&Json::parse(&d.to_json()).unwrap(), &want, "");
    }

    /// F32: the same probabilities as transformers to 1e-4 (measured on the
    /// PC: 5.3e-6, every decision equal).
    #[test]
    fn f32_matches_transformers() {
        let Some(p) = host_golden("gguf/Intern-Decision-0.8B-f32.gguf") else { return };
        check_model(p, 1e-4, 0.0);
    }

    /// Q8_0: the same decisions but at near ties, probabilities within
    /// 0.05. Measured on the PC: worst 2.6e-2 over the 42 fields (about 0.3
    /// in raw logits), one flip at a 0.4995 / 0.5005 tie; the f32 model is
    /// within 5.3e-6 of transformers, so this is the Q8_0 weights' error (the
    /// Q8_0 path's PPL equals llama.cpp's to 0.007 %).
    #[test]
    fn q8_0_matches_transformers() {
        let Some(p) = golden("gguf/Intern-Decision-0.8B-q8_0.gguf") else { return };
        check_model(p, 5e-2, 2e-2);
    }
}
