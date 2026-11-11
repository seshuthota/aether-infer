//! SentencePiece-style BPE: Gemma 4's and Gemma 3's tokenizers
//! (`tokenizer.ggml.model = gemma4` / `llama` in GGUF, a `BPE` model with
//! `byte_fallback` in tokenizer.json).
//!
//! Gemma 4's files list the merges (`tokenizer.ggml.merges`); Gemma 3's
//! are SentencePiece's, so there is no list and the merges are read off the
//! scores instead: a pair merges when its concatenation is a vocabulary
//! entry, and the merge's rank is that entry's score (largest first), which
//! is SentencePiece's score-ordered BPE.
//!
//! Unlike GPT-2's byte-level BPE ([`super::bytelevel`]) the vocabulary holds
//! real UTF-8 text, with `▁` (U+2581) standing for a space:
//!
//! 1. special tokens (`<bos>`, `<|turn>`, …) are cut out first, verbatim;
//! 2. every space becomes `▁` (HF's normalizer; its pre-tokenizer then splits
//!    on spaces, of which none are left, so the whole text is one word);
//! 3. each character is a symbol; a character with no token becomes its
//!    UTF-8 bytes as `<0xXX>` tokens (byte fallback);
//! 4. adjacent symbols are merged, lowest merge rank first (leftmost on
//!    ties), until no pair has a merge.
//!
//! Decoding reverses it: `▁` → space, `<0xXX>` runs → bytes.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::io;

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

pub struct Tokenizer {
    id_to_token: Vec<String>,
    vocab: HashMap<String, usize>,
    /// (left id, right id) → (rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Special tokens matched verbatim before anything else, longest first.
    added: Vec<(String, usize)>,
    is_added: Vec<bool>,
    /// `byte_token[b]` is the id of `<0xBB>`.
    byte_token: [Option<usize>; 256],
    /// The byte a `<0xXX>` token stands for.
    token_byte: HashMap<usize, u8>,
}

impl Tokenizer {
    /// The tokenizer embedded in a GGUF file: tokens, their types (3
    /// control and 4 user-defined are special, 6 byte) and the merges.
    pub fn from_gguf(g: &crate::format::gguf::Gguf) -> io::Result<Tokenizer> {
        use crate::format::gguf::Value;
        let arr = |k: &str| g.get(k).and_then(Value::as_array).ok_or_else(|| bad(format!("GGUF has no {k}")));
        let model = g.get("tokenizer.ggml.model").and_then(Value::as_str);
        if !matches!(model, Some("gemma4" | "llama" | "spm")) {
            return Err(bad(format!("{model:?} is not a SentencePiece-style tokenizer")));
        }
        let id_to_token: Vec<String> = arr("tokenizer.ggml.tokens")?.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
        let types: Vec<u64> = arr("tokenizer.ggml.token_type")?.iter().map(|v| v.as_u64().unwrap_or(1)).collect();
        if types.len() != id_to_token.len() {
            return Err(bad("token types and tokens differ in length".into()));
        }
        let vocab: HashMap<String, usize> = id_to_token.iter().enumerate().map(|(i, t)| (t.clone(), i)).collect();
        let mut added: Vec<(String, usize)> = types.iter().enumerate().filter(|&(_, &t)| t == 3 || t == 4).map(|(i, _)| (id_to_token[i].clone(), i)).collect();
        added.sort_by_key(|(s, _)| Reverse(s.len()));
        let mut is_added = vec![false; id_to_token.len()];
        for &(_, id) in &added {
            is_added[id] = true;
        }
        let mut byte_token = [None; 256];
        let mut token_byte = HashMap::new();
        for (id, t) in id_to_token.iter().enumerate().filter(|&(i, _)| types[i] == 6) {
            let b = t
                .strip_prefix("<0x")
                .and_then(|h| h.strip_suffix('>'))
                .and_then(|h| u8::from_str_radix(h, 16).ok())
                .ok_or_else(|| bad(format!("byte token {t:?}")))?;
            byte_token[b as usize] = Some(id);
            token_byte.insert(id, b);
        }
        let merges = match g.get("tokenizer.ggml.merges") {
            Some(_) => {
                let id = |s: &str| vocab.get(s).map(|&i| i as u32).ok_or_else(|| bad(format!("merge uses unknown token {s:?}")));
                let mut merges = HashMap::new();
                for (rank, v) in arr("tokenizer.ggml.merges")?.iter().enumerate() {
                    let (a, b) = v.as_str().and_then(|s| s.split_once(' ')).ok_or_else(|| bad("bad merge".into()))?;
                    merges.insert((id(a)?, id(b)?), (rank as u32, id(&format!("{a}{b}"))?));
                }
                merges
            }
            // SentencePiece's files have no merge list: the scores are the
            // order (the entries are pieces, so a pair's concatenation is a
            // piece too when it merges).
            None => {
                let scores: Vec<f32> = arr("tokenizer.ggml.scores")?.iter().map(|v| v.as_f64().unwrap_or(f64::NEG_INFINITY) as f32).collect();
                if scores.len() != id_to_token.len() {
                    return Err(bad("token scores and tokens differ in length".into()));
                }
                merges_from_scores(&id_to_token, &vocab, &scores)
            }
        };
        Ok(Tokenizer { id_to_token, vocab, merges, added, is_added, byte_token, token_byte })
    }

    /// A Hugging Face `tokenizer.json` of the same kind (BPE, no
    /// pre-tokenizer, `▁` for spaces, byte fallback): Moonshine Streaming's.
    /// Its normalizer prepends `▁` to the text; [`Tokenizer::decode`] keeps
    /// that leading space, so a caller that wants the reference's
    /// `skip_special_tokens` text strips it.
    pub fn from_hf_json(path: &std::path::Path) -> io::Result<Tokenizer> {
        use crate::format::json::Json;
        let text = std::fs::read_to_string(path)?;
        let j = Json::parse(&text).map_err(|e| bad(format!("{}: {e}", path.display())))?;
        let model = j.get("model").ok_or_else(|| bad("tokenizer.json: no model".into()))?;
        let vocab_obj = model.get("vocab").and_then(Json::as_object).ok_or_else(|| bad("tokenizer.json: no model.vocab".into()))?;
        let mut added: Vec<(String, usize)> = j
            .get("added_tokens")
            .and_then(Json::as_array)
            .map(|a| {
                a.iter()
                    .filter(|t| t.get("special").and_then(Json::as_bool) == Some(true))
                    .filter_map(|t| Some((t.get("content").and_then(Json::as_str)?.to_string(), t.get("id").and_then(Json::as_usize)?)))
                    .collect()
            })
            .unwrap_or_default();
        let n = vocab_obj.iter().filter_map(|(_, v)| v.as_usize()).chain(added.iter().map(|&(_, i)| i)).max().unwrap_or(0) + 1;
        let mut id_to_token = vec![String::new(); n];
        let mut vocab = HashMap::new();
        for (t, id) in vocab_obj {
            let i = id.as_usize().ok_or_else(|| bad(format!("vocab entry {t:?} has no id")))?;
            if i >= n {
                return Err(bad(format!("vocab id {i} is not the largest")));
            }
            id_to_token[i] = t.clone();
            vocab.insert(t.clone(), i);
        }
        for (t, i) in &added {
            if id_to_token[*i].is_empty() {
                id_to_token[*i] = t.clone();
            }
        }
        let id = |s: &str| vocab.get(s).map(|&i| i as u32).ok_or_else(|| bad(format!("merge uses unknown token {s:?}")));
        let mut merges = HashMap::new();
        for (rank, v) in model.get("merges").and_then(Json::as_array).ok_or_else(|| bad("tokenizer.json: no model.merges".into()))?.iter().enumerate() {
            // `"a b"`, or `["a", "b"]` in newer tokenizer.json files.
            let (a, b) = match (v.as_str(), v.as_array()) {
                (Some(s), _) => s.split_once(' ').ok_or_else(|| bad(format!("bad merge {s:?}")))?,
                (_, Some([a, b])) => (
                    a.as_str().ok_or_else(|| bad("a merge part is not a string".into()))?,
                    b.as_str().ok_or_else(|| bad("a merge part is not a string".into()))?,
                ),
                _ => return Err(bad("a merge is neither \"a b\" nor [a, b]".into())),
            };
            merges.insert((id(a)?, id(b)?), (rank as u32, id(&format!("{a}{b}"))?));
        }
        added.sort_by_key(|(s, _)| Reverse(s.len()));
        let mut is_added = vec![false; n];
        for &(_, i) in &added {
            if i >= n {
                return Err(bad(format!("added token id {i} is outside the vocabulary")));
            }
            is_added[i] = true;
        }
        let mut byte_token = [None; 256];
        let mut token_byte = HashMap::new();
        for (i, t) in id_to_token.iter().enumerate() {
            if let Some(b) = t.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')).and_then(|h| u8::from_str_radix(h, 16).ok()) {
                byte_token[b as usize] = Some(i);
                token_byte.insert(i, b);
            }
        }
        Ok(Tokenizer { id_to_token, vocab, merges, added, is_added, byte_token, token_byte })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// The id of a token string (e.g. a special token), if it exists.
    pub fn token_id(&self, token: &str) -> Option<usize> {
        self.vocab.get(token).copied()
    }

    /// Token ids for `text` (no BOS: the caller adds it).
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        // Each special token's next occurrence, re-searched only from where
        // the text was consumed: Gemma 3's vocabulary holds a control token
        // for `\n`, and re-scanning the rest of a long text for every newline
        // would take quadratic time.
        let mut hits: Vec<Option<usize>> = self.added.iter().map(|(s, _)| text.find(s.as_str())).collect();
        let mut pos = 0;
        loop {
            // The earliest hit, the longest special where two tie.
            let mut best: Option<(usize, usize)> = None;
            for (i, &hit) in hits.iter().enumerate() {
                let Some(p) = hit else { continue };
                if best.is_none_or(|(q, j)| p < q || (p == q && self.added[i].0.len() > self.added[j].0.len())) {
                    best = Some((p, i));
                }
            }
            match best {
                Some((p, i)) => {
                    self.bpe(&text[pos..p], &mut out);
                    out.push(self.added[i].1);
                    pos = p + self.added[i].0.len();
                    for (j, hit) in hits.iter_mut().enumerate() {
                        if hit.is_some_and(|h| h < pos) {
                            *hit = text[pos..].find(self.added[j].0.as_str()).map(|q| q + pos);
                        }
                    }
                }
                None => {
                    self.bpe(&text[pos..], &mut out);
                    return out;
                }
            }
        }
    }

    /// Steps 2–4 for text without special tokens.
    fn bpe(&self, text: &str, out: &mut Vec<usize>) {
        if text.is_empty() {
            return;
        }
        let text = text.replace(' ', "\u{2581}");
        let mut syms: Vec<u32> = Vec::with_capacity(text.len());
        let mut buf = [0u8; 4];
        for c in text.chars() {
            match self.vocab.get(c.encode_utf8(&mut buf) as &str) {
                Some(&id) => syms.push(id as u32),
                None => syms.extend(c.encode_utf8(&mut buf).bytes().filter_map(|b| self.byte_token[b as usize]).map(|id| id as u32)),
            }
        }
        // A linked list of symbols and a heap of candidate merges by (rank,
        // position); entries made stale by an earlier merge are skipped.
        let n = syms.len();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut alive = vec![true; n];
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<Reverse<(u32, usize, u32, u32)>>, syms: &[u32], i: usize, j: usize| {
            if let Some(&(rank, _)) = self.merges.get(&(syms[i], syms[j])) {
                heap.push(Reverse((rank, i, syms[i], syms[j])));
            }
        };
        for i in 0..n.saturating_sub(1) {
            push(&mut heap, &syms, i, i + 1);
        }
        while let Some(Reverse((_, i, a, b))) = heap.pop() {
            let j = next[i];
            if !alive[i] || j >= n || syms[i] != a || syms[j] != b {
                continue;
            }
            syms[i] = self.merges[&(a, b)].1;
            alive[j] = false;
            next[i] = next[j];
            if next[j] < n {
                prev[next[j]] = i;
            }
            if prev[i] < n {
                push(&mut heap, &syms, prev[i], i);
            }
            if next[i] < n {
                push(&mut heap, &syms, i, next[i]);
            }
        }
        out.extend((0..n).filter(|&i| alive[i]).map(|i| syms[i] as usize));
    }

    /// The raw bytes of one token (for streaming output: a multi-byte
    /// character may be split across byte tokens, so bytes, not text).
    pub fn token_bytes(&self, id: usize) -> Vec<u8> {
        if let Some(&b) = self.token_byte.get(&id) {
            return vec![b];
        }
        let t = &self.id_to_token[id];
        if self.is_added[id] { t.as_bytes().to_vec() } else { t.replace('\u{2581}', " ").into_bytes() }
    }

    /// Text for `ids` (invalid UTF-8 from byte tokens becomes U+FFFD).
    pub fn decode(&self, ids: &[usize]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.token_bytes(id)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Merge ranks from SentencePiece's token scores: every vocabulary entry
/// that is two other entries joined contributes the pair, ranked by its
/// score (largest first; ties keep the lower id, which is the leftmost
/// merge by position anyway).
fn merges_from_scores(id_to_token: &[String], vocab: &HashMap<String, usize>, scores: &[f32]) -> HashMap<(u32, u32), (u32, u32)> {
    // (score, merged id, left, right); the id breaks score ties, and a
    // pair's concatenation is unique so a pair appears once.
    let mut pairs: Vec<(f32, usize, u32, u32)> = Vec::new();
    for (m, piece) in id_to_token.iter().enumerate() {
        if piece.len() < 2 {
            continue;
        }
        for (at, _) in piece.char_indices().skip(1) {
            let (a, b) = (&piece[..at], &piece[at..]);
            if let (Some(&x), Some(&y)) = (vocab.get(a), vocab.get(b)) {
                pairs.push((scores[m], m, x as u32, y as u32));
            }
        }
    }
    pairs.sort_by(|p, q| q.0.total_cmp(&p.0).then(p.1.cmp(&q.1)));
    let mut merges = HashMap::with_capacity(pairs.len());
    for (rank, &(_, m, a, b)) in pairs.iter().enumerate() {
        merges.insert((a, b), (rank as u32, m as u32));
    }
    merges
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::golden;

    /// 440 strings (the shared corpus, Gemma's chat markup, newline runs,
    /// byte fallback) must encode to exactly the ids HF `tokenizers` gives
    /// for `google/gemma-4-E2B-it`, and decode to exactly its text.
    #[test]
    fn gemma4_matches_hf_tokenizers_on_corpus() {
        corpus_check("gemma4", "gguf/gemma-4-E2B-it-Q4_0.gguf");
    }

    /// Gemma 3's tokenizer has no merge list in its GGUF: the merges come
    /// from the SentencePiece scores. The same 438 strings must encode and
    /// decode exactly as HF `tokenizers` does for `unsloth/gemma-3-270m-it`.
    #[test]
    fn gemma3_matches_hf_tokenizers_on_corpus() {
        corpus_check("gemma3", "gguf/Gemma-3-270M-it-Q8_0.gguf");
    }

    fn corpus_check(dir: &str, gguf: &str) {
        let (Some(m), Some(c), Some(e), Some(d)) =
            (golden(gguf), golden(&format!("{dir}/corpus.txt")), golden(&format!("{dir}/encoded.txt")), golden(&format!("{dir}/decoded.txt")))
        else {
            return;
        };
        let t = Tokenizer::from_gguf(&crate::format::gguf::Gguf::open(m).unwrap()).unwrap();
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
        println!("{dir}: {} strings, encode and decode identical to HF tokenizers", strings.len());
    }
}
