//! Qwen3-TTS (12 Hz, 0.6B; plans/architectures-and-audio.md, Part G):
//! text to 24 kHz speech in three networks.
//!
//! - The **talker**, a Qwen3 stack (28 layers, 1024 wide) whose every input
//!   row is a sum: a text row (the 151 936 × 2048 text table through
//!   `text_projection`, Linear + SiLU + Linear) plus a codec row (the
//!   3072-entry codec table: 2048 audio codes and control ids). Its head
//!   (`codec_head`) predicts the first of a frame's 16 codes.
//! - The **code predictor**, 5 more Qwen3 layers run afresh per frame on the
//!   talker's last hidden state and the first code, predicting codes 1–15
//!   one after another with a table and a head per code.
//! - The **codec decoder** turns the 16 codes of each 80 ms frame into 1920
//!   samples.
//!
//! The talker's "M-RoPE" gets the same position in all three sections for
//! speech, which is plain RoPE, so it runs as an ordinary
//! [`Transformer`] fed embedding rows ([`Transformer::forward_embed`]).
//!
//! The prompt (`qwen_tts`' `generate` for a preset speaker), with `text`
//! the ids of `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`
//! between its first 3 and its last 5:
//!
//! ```text
//! rows                text side                     codec side
//! 3                   <|im_start|> assistant \n     —
//! k − 1               tts_pad …, tts_bos (last)     the tags, the speaker
//!                                                    (k = tags + speaker + [pad, bos])
//! non-streaming:
//!   |text| + 1        text…, tts_eos                pad
//!   1                 tts_pad                       bos
//! streaming:
//!   1                 text[0]                       bos
//! ```
//!
//! where the tags are `think, think_bos, language, think_eos`, or
//! `nothink, think_bos, think_eos` when the language is left to the model.
//! Frame `f`'s input row is the sum of its 16 codes' embeddings plus the
//! text row `trailing[f]` (non-streaming: always `tts_pad`; streaming: the
//! rest of the text, then `tts_eos`, then `tts_pad`).

use super::config::Config;
use super::hf::{Names, config_from_json, load_weights_with};
use super::sampler::{Penalties, Sampler};
use super::transformer::{Observer, Transformer, q4_k_m_six};
use crate::aligned::AlignedBuf;
use crate::format::imatrix::Imatrix;
use crate::format::json::Json;
use crate::format::safetensors::SafeTensors;
use crate::kernels as k;
use crate::pool::ThreadPool;
use crate::weight::{Format, Rows, Weight};
use std::io;
use std::path::Path;

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

/// Codes per frame.
pub const GROUPS: usize = 16;

/// The codec vocabulary's control ids (`talker_config`).
#[derive(Debug, Clone)]
pub struct CodecIds {
    pub pad: usize,
    pub bos: usize,
    pub eos: usize,
    pub think: usize,
    pub nothink: usize,
    pub think_bos: usize,
    pub think_eos: usize,
    /// Language name (lower case) → id.
    pub languages: Vec<(String, usize)>,
    /// Speaker name (lower case) → id, and the dialect that replaces the
    /// language for `chinese` / `auto`, if any.
    pub speakers: Vec<(String, usize, Option<String>)>,
}

/// The text side's special tokens (top-level `config.json`).
#[derive(Debug, Clone, Copy)]
pub struct TextIds {
    pub tts_bos: usize,
    pub tts_eos: usize,
    pub tts_pad: usize,
}

/// How codes are chosen; the defaults are the reference's
/// (`generation_config.json`): top-k 50 at temperature 0.9 for both
/// models, a repetition penalty of 1.05 on the first codes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakOptions {
    /// The talker's first code: temperature (0 is greedy), top-k (0 off),
    /// top-p (0 or 1 off).
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// transformers' repetition penalty over every first code chosen so far.
    pub repetition_penalty: f32,
    /// The code predictor's codes 1–15.
    pub sub_temperature: f32,
    pub sub_top_k: usize,
    pub sub_top_p: f32,
    pub seed: u64,
    /// Frames at most (12.5 per second); the KV cache bounds it too.
    pub max_frames: usize,
}

impl Default for SpeakOptions {
    fn default() -> SpeakOptions {
        SpeakOptions {
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
            sub_temperature: 0.9,
            sub_top_k: 50,
            sub_top_p: 1.0,
            seed: 0,
            max_frames: 8192,
        }
    }
}

impl SpeakOptions {
    /// Greedy for both models, the reference's penalty kept (its
    /// `do_sample=False`).
    pub fn greedy() -> SpeakOptions {
        SpeakOptions { temperature: 0.0, sub_temperature: 0.0, ..SpeakOptions::default() }
    }
}

/// The first code may not be eos before this many frames (the reference's
/// `min_new_tokens`).
const MIN_FRAMES: usize = 2;

/// A prompt's talker input rows and the text rows the frames add.
pub struct Prompt {
    /// `[rows, dim]`, the prefill.
    pub rows: Vec<f32>,
    /// `[n, dim]`: frame `f` adds row `f`, or `tts_pad` past the end.
    pub trailing: Vec<f32>,
}

pub struct Qwen3Tts {
    /// The talker: the codec table is its token embedding, `codec_head`
    /// its classifier.
    pub talker: Transformer,
    /// `[151 936, 2048]`, bf16, read a row at a time from the mapping.
    text_embedding: Rows,
    text_dim: usize,
    fc1: Weight,
    fc1_b: AlignedBuf,
    fc2: Weight,
    fc2_b: AlignedBuf,
    /// The code predictor's input tables for codes 1–15, `[2048, dim]` each.
    cp_tables: Vec<Rows>,
    /// The code predictor: 5 Qwen3 layers over a frame's 16 positions (its
    /// token embedding is table 0, never read as such; it runs on rows).
    cp: Transformer,
    /// Its heads: head `j` reads position `j + 1` and predicts code `j + 1`.
    cp_heads: Vec<Weight>,
    pub codec: CodecIds,
    pub text: TextIds,
    /// `tts_pad`'s projected row (every frame of a non-streaming prompt).
    pad_row: Vec<f32>,
    pub dim: usize,
}

impl Qwen3Tts {
    /// Loads the talker from a checkpoint directory, its KV cache sized
    /// for `max_seq` positions (prompt rows plus frames).
    pub fn load(dir: impl AsRef<Path>, max_seq: usize) -> io::Result<Qwen3Tts> {
        Qwen3Tts::load_as(dir, max_seq, Format::F32)
    }

    /// [`Qwen3Tts::load`] with the talker's and the code predictor's
    /// matrices (layers, heads, the text projection) stored as `format`;
    /// the embedding tables, which are only looked up, stay as they are.
    pub fn load_as(dir: impl AsRef<Path>, max_seq: usize, format: Format) -> io::Result<Qwen3Tts> {
        Qwen3Tts::load_with(dir, max_seq, format, None)
    }

    /// [`Qwen3Tts::load_as`], the layers' matrices quantized with
    /// importance matrices (the talker's, the code predictor's), as
    /// `llama-quantize --imatrix` does.
    pub fn load_with(dir: impl AsRef<Path>, max_seq: usize, format: Format, imatrix: Option<&TtsImatrix>) -> io::Result<Qwen3Tts> {
        let dir = dir.as_ref();
        let text = std::fs::read_to_string(dir.join("config.json"))?;
        let j = Json::parse(&text).map_err(|e| bad(format!("config.json: {e}")))?;
        if j.get("model_type").and_then(Json::as_str) != Some("qwen3_tts") {
            return Err(bad("config.json: model_type is not qwen3_tts".into()));
        }
        if j.get("tokenizer_type").and_then(Json::as_str) != Some("qwen3_tts_tokenizer_12hz") {
            return Err(bad("config.json: only the 12 Hz speech tokenizer is supported".into()));
        }
        let tc = j.get("talker_config").ok_or_else(|| bad("config.json: no talker_config".into()))?;
        let num = |o: &Json, k: &str| o.get(k).and_then(Json::as_usize).ok_or_else(|| bad(format!("config.json: missing {k}")));
        if num(tc, "num_code_groups")? != GROUPS {
            return Err(bad(format!("config.json: {} code groups, expected {GROUPS}", num(tc, "num_code_groups")?)));
        }
        let config: Config = config_from_json(tc, "qwen3", max_seq)?;
        let st = [SafeTensors::open(dir.join("model.safetensors"))?];
        let names = Names {
            layers: "talker.model.layers",
            embed: "talker.model.codec_embedding.weight",
            norm: "talker.model.norm.weight",
            head: "talker.codec_head.weight",
        };
        let weights = load_weights_with(&st, &config, &names, &converter(format, config.n_layers, imatrix.map(|m| &m.talker)))?;
        let dim = config.dim;
        let text_dim = num(tc, "text_hidden_size")?;
        let tensor = |name: &str, shape: &[usize]| -> io::Result<AlignedBuf> {
            let v = st[0].get(name).ok_or_else(|| bad(format!("missing tensor {name}")))?;
            if v.shape != shape {
                return Err(bad(format!("{name}: shape {:?}, expected {shape:?}", v.shape)));
            }
            let mut buf = AlignedBuf::zeros(v.numel());
            v.to_f32(&mut buf);
            st[0].release(name);
            Ok(buf)
        };
        let text_vocab = num(tc, "text_vocab_size")?;
        let shape_of = |name: &str| st[0].info(name).map(|i| i.shape.clone());
        if shape_of("talker.model.text_embedding.weight") != Some(vec![text_vocab, text_dim]) {
            return Err(bad(format!("talker.model.text_embedding.weight: expected [{text_vocab}, {text_dim}]")));
        }
        let text_embedding = st[0].rows("talker.model.text_embedding.weight")?;
        let fc1 = head(tensor("talker.text_projection.linear_fc1.weight", &[text_dim, text_dim])?, text_dim, format);
        let fc1_b = tensor("talker.text_projection.linear_fc1.bias", &[text_dim])?;
        let fc2 = head(tensor("talker.text_projection.linear_fc2.weight", &[dim, text_dim])?, text_dim, format);
        let fc2_b = tensor("talker.text_projection.linear_fc2.bias", &[dim])?;
        if tc.get("hidden_act").and_then(Json::as_str) != Some("silu") {
            return Err(bad("config.json: text_projection's activation is not silu".into()));
        }
        let cp_vocab = tc.get("code_predictor_config").map(|c| num(c, "vocab_size")).transpose()?.unwrap_or(0);
        let cp_tables = (0..GROUPS - 1)
            .map(|i| {
                let name = format!("talker.code_predictor.model.codec_embedding.{i}.weight");
                if shape_of(&name) != Some(vec![cp_vocab, dim]) {
                    return Err(bad(format!("{name}: expected [{cp_vocab}, {dim}]")));
                }
                st[0].rows(&name)
            })
            .collect::<io::Result<Vec<_>>>()?;

        let cpc = tc.get("code_predictor_config").ok_or_else(|| bad("config.json: no code_predictor_config".into()))?;
        // 2 prefill rows and 14 single steps: 16 positions per frame.
        let cp_config = config_from_json(cpc, "qwen3", GROUPS)?;
        if cp_config.dim != dim {
            // The reference projects the talker's rows down when the widths
            // differ (`small_to_mtp_projection`); the 0.6B has equal widths.
            return Err(bad(format!("code predictor width {} differs from the talker's {dim}", cp_config.dim)));
        }
        let cp_names = Names {
            layers: "talker.code_predictor.model.layers",
            embed: "talker.code_predictor.model.codec_embedding.0.weight",
            norm: "talker.code_predictor.model.norm.weight",
            head: "talker.code_predictor.no_single_head",
        };
        let cp_weights = load_weights_with(&st, &cp_config, &cp_names, &converter(format, cp_config.n_layers, imatrix.map(|m| &m.code_predictor)))?;
        let cp_heads = (0..GROUPS - 1)
            .map(|i| tensor(&format!("talker.code_predictor.lm_head.{i}.weight"), &[cp_vocab, dim]).map(|w| head(w, dim, format)))
            .collect::<io::Result<Vec<_>>>()?;

        let id = |k: &str| num(tc, k);
        let map = |k: &str| -> io::Result<Vec<(String, usize)>> {
            let o = tc.get(k).and_then(Json::as_object).ok_or_else(|| bad(format!("config.json: no {k}")))?;
            o.iter().map(|(n, v)| v.as_usize().map(|v| (n.to_lowercase(), v)).ok_or_else(|| bad(format!("config.json: {k}.{n}")))).collect()
        };
        let dialects = tc.get("spk_is_dialect").and_then(Json::as_object).unwrap_or(&[]);
        let speakers = map("spk_id")?
            .into_iter()
            .map(|(n, v)| {
                let d = dialects.iter().find(|(m, _)| m.to_lowercase() == n).and_then(|(_, d)| d.as_str()).map(str::to_lowercase);
                (n, v, d)
            })
            .collect();
        let codec = CodecIds {
            pad: id("codec_pad_id")?,
            bos: id("codec_bos_id")?,
            eos: id("codec_eos_token_id")?,
            think: id("codec_think_id")?,
            nothink: id("codec_nothink_id")?,
            think_bos: id("codec_think_bos_id")?,
            think_eos: id("codec_think_eos_id")?,
            languages: map("codec_language_id")?,
            speakers,
        };
        let text = TextIds { tts_bos: num(&j, "tts_bos_token_id")?, tts_eos: num(&j, "tts_eos_token_id")?, tts_pad: num(&j, "tts_pad_token_id")? };
        let mut tts = Qwen3Tts {
            talker: Transformer::new(config, weights),
            text_embedding,
            text_dim,
            fc1,
            fc1_b,
            fc2,
            fc2_b,
            cp_tables,
            cp: Transformer::new(cp_config, cp_weights),
            cp_heads,
            codec,
            text,
            pad_row: Vec::new(),
            dim,
        };
        tts.pad_row = tts.text_row(tts.text.tts_pad);
        Ok(tts)
    }

    /// The preset voices, sorted.
    pub fn voices(&self) -> Vec<String> {
        let mut v: Vec<String> = self.codec.speakers.iter().map(|(n, ..)| n.clone()).collect();
        v.sort();
        v
    }

    /// The languages a prompt may name (besides `auto`), sorted; the
    /// dialects are reached through their speakers, as in the reference.
    pub fn languages(&self) -> Vec<String> {
        let mut v: Vec<String> = self.codec.languages.iter().map(|(n, _)| n.clone()).filter(|n| !n.contains("dialect")).collect();
        v.sort();
        v
    }

    /// A text token's talker row: its 2048-wide embedding through
    /// `text_projection`.
    pub fn text_row(&self, id: usize) -> Vec<f32> {
        let pool = self.talker.pool();
        let mut e = vec![0f32; self.text_dim];
        self.text_embedding.row_f32(id, &mut e);
        let mut h = vec![0f32; self.text_dim];
        k::linear_on(pool, &mut h, &e, &self.fc1);
        k::add_inplace(&mut h, &self.fc1_b);
        k::silu_inplace(&mut h);
        let mut out = vec![0f32; self.dim];
        k::linear_on(pool, &mut out, &h, &self.fc2);
        k::add_inplace(&mut out, &self.fc2_b);
        out
    }

    /// A codec id's talker row (the codec table's).
    pub fn codec_row(&self, id: usize) -> Vec<f32> {
        let mut out = vec![0f32; self.dim];
        self.talker.weights.token_embedding.row_f32(id, &mut out);
        out
    }

    /// The codec tags for `speaker` and `language` (`"auto"` lets the model
    /// choose; names are case-insensitive): what follows the role rows.
    pub fn codec_tags(&self, speaker: Option<&str>, language: &str) -> io::Result<Vec<usize>> {
        let c = &self.codec;
        let lang = language.to_lowercase();
        let mut lang_id = if lang == "auto" {
            None
        } else {
            Some(c.languages.iter().find(|(n, _)| *n == lang).map(|&(_, v)| v).ok_or_else(|| invalid(format!("unknown language {language:?}")))?)
        };
        let spk = match speaker {
            None => None,
            Some(s) => {
                let s = s.to_lowercase();
                Some(c.speakers.iter().find(|(n, ..)| *n == s).ok_or_else(|| invalid(format!("unknown speaker {s:?}")))?)
            }
        };
        // A dialect speaker speaks its dialect when the language is Chinese
        // or left to the model.
        if let Some((_, _, Some(d))) = spk
            && (lang == "chinese" || lang == "auto")
        {
            lang_id = Some(c.languages.iter().find(|(n, _)| n == d).map(|&(_, v)| v).ok_or_else(|| bad(format!("dialect {d:?} has no language id")))?);
        }
        let mut tags = match lang_id {
            Some(l) => vec![c.think, c.think_bos, l, c.think_eos],
            None => vec![c.nothink, c.think_bos, c.think_eos],
        };
        if let Some(&(_, id, _)) = spk {
            tags.push(id);
        }
        tags.extend([c.pad, c.bos]);
        Ok(tags)
    }

    /// The talker's prompt for the text ids `ids` (the chat-wrapped text,
    /// see the module docs), a preset `speaker` and `language`; `streaming`
    /// feeds the text one token per frame instead of all in the prompt.
    pub fn prompt(&self, ids: &[usize], speaker: Option<&str>, language: &str, streaming: bool) -> io::Result<Prompt> {
        if ids.len() < 9 {
            return Err(invalid(format!("{} ids: the wrapped text needs at least one token", ids.len())));
        }
        let text = &ids[3..ids.len() - 5];
        let tags = self.codec_tags(speaker, language)?;
        let d = self.dim;
        let mut rows = Vec::with_capacity((3 + tags.len() + text.len() + 2) * d);
        for &id in &ids[..3] {
            rows.extend(self.text_row(id));
        }
        let bos_row = self.text_row(self.text.tts_bos);
        for (j, &tag) in tags[..tags.len() - 1].iter().enumerate() {
            let mut r = if j + 2 == tags.len() { bos_row.clone() } else { self.pad_row.clone() };
            k::add_inplace(&mut r, &self.codec_row(tag));
            rows.extend(r);
        }
        let eos_row = self.text_row(self.text.tts_eos);
        let mut trailing = Vec::new();
        if streaming {
            let mut r = self.text_row(text[0]);
            k::add_inplace(&mut r, &self.codec_row(self.codec.bos));
            rows.extend(r);
            for &id in &text[1..] {
                trailing.extend(self.text_row(id));
            }
            trailing.extend(&eos_row);
        } else {
            let pad = self.codec_row(self.codec.pad);
            for r in text.iter().map(|&id| self.text_row(id)).chain([eos_row]) {
                let mut r = r;
                k::add_inplace(&mut r, &pad);
                rows.extend(r);
            }
            let mut r = self.pad_row.clone();
            k::add_inplace(&mut r, &self.codec_row(self.codec.bos));
            rows.extend(r);
        }
        Ok(Prompt { rows, trailing })
    }

    /// Frame `f`'s talker input: the sum of its 16 codes' embeddings (code
    /// 0 from the codec table, code `i` from the code predictor's table
    /// `i − 1`) plus the prompt's text row for that frame.
    pub fn frame_row(&self, codes: &[usize], f: usize, p: &Prompt, out: &mut [f32]) {
        assert_eq!(codes.len(), GROUPS);
        let d = self.dim;
        self.talker.weights.token_embedding.row_f32(codes[0], out);
        let mut r = vec![0f32; d];
        for (t, &c) in self.cp_tables.iter().zip(&codes[1..]) {
            t.row_f32(c, &mut r);
            k::add_inplace(out, &r);
        }
        let text = if (f + 1) * d <= p.trailing.len() { &p.trailing[f * d..(f + 1) * d] } else { &self.pad_row[..] };
        k::add_inplace(out, text);
    }

    /// Codes 1–15 of a frame whose first code is `codes[0]`, after the
    /// talker step that chose it ([`Transformer::hidden`] is the code
    /// predictor's first row). `pick(j, logits)` chooses code `j` (1–15)
    /// from its 2048 logits: argmax for greedy decoding.
    pub fn predict_codes(&mut self, codes: &mut [usize], pick: &mut dyn FnMut(usize, &[f32]) -> usize) {
        self.predict_codes_traced(codes, &mut |j, logits| pick(j, logits), &mut |_, _| {});
    }

    /// [`Qwen3Tts::predict_codes`], showing `tap` each input row (position
    /// 0: the talker's hidden state, 1: code 0's embedding, …).
    pub fn predict_codes_traced(&mut self, codes: &mut [usize], pick: &mut dyn FnMut(usize, &[f32]) -> usize, tap: &mut dyn FnMut(usize, &[f32])) {
        self.predict_codes_observed(codes, pick, tap, &mut super::NoTrace);
    }

    /// [`Qwen3Tts::predict_codes_traced`], the predictor's passes reported
    /// to `obs`.
    fn predict_codes_observed<O: Observer>(
        &mut self,
        codes: &mut [usize],
        pick: &mut dyn FnMut(usize, &[f32]) -> usize,
        tap: &mut dyn FnMut(usize, &[f32]),
        obs: &mut O,
    ) {
        assert_eq!(codes.len(), GROUPS);
        // The predictor borrows the talker's threads for the frame.
        self.talker.swap_pool(&mut self.cp);
        let d = self.dim;
        let mut row = self.talker.hidden().to_vec();
        let mut logits = vec![0f32; self.cp.config.vocab_size];
        tap(0, &row);
        self.cp.forward_embed_traced(&row, 0, obs, false);
        self.talker.weights.token_embedding.row_f32(codes[0], &mut row[..d]);
        for j in 1..GROUPS {
            tap(j, &row);
            self.cp.forward_embed_traced(&row, j, obs, false);
            k::linear_on(self.cp.pool(), &mut logits, self.cp.hidden(), &self.cp_heads[j - 1]);
            codes[j] = pick(j, &logits);
            if j + 1 < GROUPS {
                self.cp_tables[j - 1].row_f32(codes[j], &mut row);
            }
        }
        self.talker.swap_pool(&mut self.cp);
    }

    /// Generates the codes for `prompt`, frame by frame, until the talker
    /// chooses eos (or `opts.max_frames`, or the KV cache, runs out).
    /// `on_frame(codes, pool)` sees each frame's 16 codes as it is made,
    /// with the talker's threads to decode them on, and may stop the
    /// generation by returning false. Returns the codes, `[frames, 16]`,
    /// eos excluded.
    pub fn generate(
        &mut self,
        prompt: &Prompt,
        opts: &SpeakOptions,
        on_frame: &mut dyn FnMut(&[usize], Option<&ThreadPool>) -> bool,
    ) -> Result<Vec<usize>, crate::api::Error> {
        self.generate_observed(prompt, opts, on_frame, &mut super::NoTrace, &mut super::NoTrace)
    }

    /// [`Qwen3Tts::generate`], the talker's passes reported to `talker` and
    /// the code predictor's to `cp` (to collect importance matrices).
    pub fn generate_observed<T: Observer, C: Observer>(
        &mut self,
        prompt: &Prompt,
        opts: &SpeakOptions,
        on_frame: &mut dyn FnMut(&[usize], Option<&ThreadPool>) -> bool,
        talker: &mut T,
        cp: &mut C,
    ) -> Result<Vec<usize>, crate::api::Error> {
        let mut talk = Sampler::new(opts.temperature, opts.top_p, opts.top_k, opts.seed)?;
        // transformers' penalty: once per distinct code among all chosen.
        talk.set_penalties(Penalties { last_n: usize::MAX, repeat: opts.repetition_penalty, frequency: 0.0, presence: 0.0 })?;
        let mut sub = Sampler::new(opts.sub_temperature, opts.sub_top_p, opts.sub_top_k, opts.seed.wrapping_add(0x9E37_79B9_7F4A_7C15))?;
        let d = self.dim;
        let prefill = prompt.rows.len() / d;
        let room = self.talker.config.seq_len.saturating_sub(prefill);
        if room == 0 {
            return Err(crate::api::Error::invalid(format!("the prompt's {prefill} rows fill the {}-position context", self.talker.config.seq_len)));
        }
        let max = opts.max_frames.min(room);
        let audio = self.cp.config.vocab_size;
        let eos = self.codec.eos;
        let mut logits = self.talker.forward_batch_embeds_traced(&prompt.rows, 0, talker).to_vec();
        let mut out = Vec::new();
        let mut codes = [0usize; GROUPS];
        let mut row = vec![0f32; d];
        for f in 0..max {
            // The reference's processors: no control id but eos, and no eos
            // in the first frames.
            for (id, l) in logits.iter_mut().enumerate().skip(audio) {
                if id != eos || f < MIN_FRAMES {
                    *l = f32::NEG_INFINITY;
                }
            }
            codes[0] = talk.pick(&mut logits);
            if codes[0] == eos {
                break;
            }
            talk.accept(codes[0]);
            self.predict_codes_observed(
                &mut codes,
                &mut |_, l| {
                    let mut l = l.to_vec();
                    sub.pick(&mut l)
                },
                &mut |_, _| {},
                cp,
            );
            out.extend_from_slice(&codes);
            if !on_frame(&codes, self.talker.pool()) {
                break;
            }
            if f + 1 == max {
                break;
            }
            self.frame_row(&codes, f, prompt, &mut row);
            logits.copy_from_slice(self.talker.forward_embed_traced(&row, prefill + f, talker, true));
        }
        Ok(out)
    }

    pub fn set_pool(&mut self, pool: ThreadPool) {
        self.talker.set_pool(pool);
    }
}

/// An output head (the talker's codec head, the code predictor's 15
/// heads) or a text-projection matrix of `cols` columns for layers in
/// `format`: wider than the layers, as llama.cpp keeps a model's
/// classifier: Q8_0 under Q4_0 / Q5_0, Q6_K under Q4_K_M. Measured (G6):
/// with 4-bit heads the talker's greedy first code is the reference's 84%
/// of the time, with Q8_0 heads 90%.
fn head_convert(w: Weight, cols: usize, format: Format) -> Weight {
    match format {
        Format::Q4_K_M => w.convert_k(cols, true, None),
        Format::Q4_0 | Format::Q5_0 => w.convert(cols, Format::Q8_0),
        f => w.convert(cols, f),
    }
}

/// [`head_convert`], repacked where the `smmla` kernels run (as
/// [`Transformer::new`] does the layers').
fn head(w: AlignedBuf, cols: usize, format: Format) -> Weight {
    let w = head_convert(Weight::from(w), cols, format);
    if k::repack_weights() { w.repack(cols) } else { w }
}

/// How each matrix of a stack of `n` layers is stored, as
/// [`load_weights_with`] reads it: the layers' as `format` (Q4_K_M: llama.cpp's
/// mix), the classifier as [`head_convert`], the token embedding (a lookup
/// table here) kept as it is.
fn converter(format: Format, n: usize, imatrix: Option<&Imatrix>) -> impl Fn(Weight, usize, &str) -> Weight {
    let six = (format == Format::Q4_K_M).then(|| q4_k_m_six(n, &(0..n).collect::<Vec<_>>(), false));
    move |w, cols, name| {
        let qw = imatrix.and_then(|im| im.get(name)).filter(|qw| qw.len() == cols);
        match name {
            _ if format == Format::F32 => w,
            "token_embd.weight" => w,
            "output.weight" => head_convert(w, cols, format),
            _ => match &six {
                Some(six) => w.convert_k(cols, six.contains(name), qw),
                None => w.convert_weighted(cols, format, qw),
            },
        }
    }
}

/// Importance matrices for Qwen3-TTS: the talker's and the code
/// predictor's, each by llama.cpp tensor name (`blk.3.ffn_down.weight`),
/// collected from the f32 model's own speech (`Synthesizer::collect_imatrix`).
pub struct TtsImatrix {
    pub talker: Imatrix,
    pub code_predictor: Imatrix,
}

impl TtsImatrix {
    const TALKER: &str = "talker.";
    const CODE_PREDICTOR: &str = "code_predictor.";

    /// Reads both from one imatrix GGUF (llama.cpp's format, the entry
    /// names prefixed `talker.` and `code_predictor.`), as
    /// [`TtsImatrix::write`] saves it.
    pub fn open(path: impl AsRef<Path>) -> io::Result<TtsImatrix> {
        let all = Imatrix::open(path)?;
        let m = TtsImatrix { talker: all.part(Self::TALKER), code_predictor: all.part(Self::CODE_PREDICTOR) };
        if m.talker.is_empty() || m.code_predictor.is_empty() {
            return Err(bad("not a Qwen3-TTS importance matrix (no talker.* or code_predictor.* entries)".into()));
        }
        Ok(m)
    }

    pub fn write(&self, path: impl AsRef<Path>, datasets: Vec<String>) -> io::Result<()> {
        Imatrix::join(&[(Self::TALKER, &self.talker), (Self::CODE_PREDICTOR, &self.code_predictor)], datasets).write(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::transformer::Observer;
    use crate::testutil::{host_golden, max_errors};

    const DIR: &str = "Qwen3-TTS-12Hz-0.6B-CustomVoice";

    fn get(st: &SafeTensors, name: &str) -> Vec<f32> {
        let v = st.get(name).unwrap_or_else(|| panic!("reference has no {name}"));
        let mut out = vec![0f32; v.numel()];
        v.to_f32(&mut out);
        out
    }

    fn pool() -> ThreadPool {
        ThreadPool::new(&(0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect::<Vec<_>>()).unwrap()
    }

    /// The reference's cases: (speaker, language, streaming).
    fn cases(dir: &Path) -> Vec<(String, String, bool)> {
        let j = Json::parse(&std::fs::read_to_string(dir.join("cases.json")).unwrap()).unwrap();
        j.as_array()
            .unwrap()
            .iter()
            .map(|c| {
                let s = |k: &str| c.get(k).and_then(Json::as_str).unwrap().to_string();
                (s("speaker"), s("language"), matches!(c.get("non_streaming_mode"), Some(Json::Bool(false))))
            })
            .collect()
    }

    /// Records each layer's output (`layer_out`) per position.
    struct Layers(Vec<(usize, usize, Vec<f32>)>);
    impl Observer for Layers {
        fn tap(&mut self, name: &str, layer: Option<usize>, pos: usize, data: &[f32]) {
            if name == "layer_out" {
                self.0.push((layer.unwrap(), pos, data.to_vec()));
            }
        }
    }

    /// G1: the prompt rows, the talker's layer outputs and its logits,
    /// teacher-forced on the reference's codes, for every case.
    #[test]
    fn talker_matches_qwen_tts() {
        let Some(dir) = host_golden(DIR) else { return };
        let Some(refp) = host_golden(&format!("{DIR}/ref.safetensors")) else { return };
        let mut m = Qwen3Tts::load(&dir, 512).unwrap();
        m.set_pool(pool());
        let st = SafeTensors::open(refp).unwrap();
        let d = m.dim;
        let vocab = m.talker.config.vocab_size;
        for (i, (speaker, language, streaming)) in cases(&dir).into_iter().enumerate() {
            let p = format!("c{i}");
            let ids: Vec<usize> = get(&st, &format!("{p}.ids")).iter().map(|&v| v as usize).collect();
            let prefill = get(&st, &format!("{p}.prefill"))[0] as usize;
            let embeds = get(&st, &format!("{p}.embeds"));
            let logits = get(&st, &format!("{p}.logits"));
            let codes: Vec<usize> = get(&st, &format!("{p}.codes")).iter().map(|&v| v as usize).collect();
            let frames = codes.len() / GROUPS;
            let layers: Vec<Vec<f32>> = (0..m.talker.config.n_layers - 1).map(|l| get(&st, &format!("{p}.layer{l}"))).collect();
            let tapped = layers[0].len() / d;

            let pr = m.prompt(&ids, Some(&speaker), &language, streaming).unwrap();
            assert_eq!(pr.rows.len(), prefill * d, "case {i}: prompt rows");
            let (_, rel) = max_errors(&pr.rows, &embeds[..prefill * d]);
            assert!(rel < 1e-5, "case {i}: prompt rows, relative error {rel:.2e}");

            let mut obs = Layers(Vec::new());
            let got = m.talker.forward_batch_embeds_traced(&pr.rows, 0, &mut obs).to_vec();
            let mut worst = (0f32, 0f32);
            let (_, rel) = max_errors(&got, &logits[..vocab]);
            worst.1 = worst.1.max(rel);
            assert!(rel < 1e-3, "case {i}: prefill logits, relative error {rel:.2e}");
            let mut row = vec![0f32; d];
            for f in 0..frames {
                m.frame_row(&codes[f * GROUPS..(f + 1) * GROUPS], f, &pr, &mut row);
                let at = (prefill + f) * d;
                let (_, rel) = max_errors(&row, &embeds[at..at + d]);
                assert!(rel < 1e-5, "case {i} frame {f}: input row, relative error {rel:.2e}");
                let got = m.talker.forward_embed_traced(&row, prefill + f, &mut obs, true).to_vec();
                let (_, rel) = max_errors(&got, &logits[(f + 1) * vocab..(f + 2) * vocab]);
                worst.1 = worst.1.max(rel);
                assert!(rel < 1e-3, "case {i} frame {f}: logits, relative error {rel:.2e}");
            }
            for (l, pos, ours) in &obs.0 {
                if *pos < tapped && *l < layers.len() {
                    let (_, rel) = max_errors(ours, &layers[*l][pos * d..(pos + 1) * d]);
                    worst.0 = worst.0.max(rel);
                    assert!(rel < 1e-3, "case {i} layer {l} pos {pos}: relative error {rel:.2e}");
                }
            }
            eprintln!("qwen3-tts case {i}: {prefill} prompt rows, {frames} frames, layers {:.2e}, logits {:.2e}", worst.0, worst.1);
        }
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter().enumerate().fold(0, |b, (i, &x)| if x > v[b] { i } else { b })
    }

    /// G2: the code predictor's inputs and its 15 logit rows per frame,
    /// teacher-forced on the reference's codes, and its greedy codes equal
    /// to the reference's (the talker teacher-forced too).
    #[test]
    fn code_predictor_matches_qwen_tts() {
        let Some(dir) = host_golden(DIR) else { return };
        let Some(refp) = host_golden(&format!("{DIR}/ref.safetensors")) else { return };
        let mut m = Qwen3Tts::load(&dir, 512).unwrap();
        m.set_pool(pool());
        let st = SafeTensors::open(refp).unwrap();
        let d = m.dim;
        for (i, (speaker, language, streaming)) in cases(&dir).into_iter().enumerate() {
            let p = format!("c{i}");
            let ids: Vec<usize> = get(&st, &format!("{p}.ids")).iter().map(|&v| v as usize).collect();
            let codes: Vec<usize> = get(&st, &format!("{p}.codes")).iter().map(|&v| v as usize).collect();
            let cp_in = get(&st, &format!("{p}.cp_in"));
            let cp_logits = get(&st, &format!("{p}.cp_logits"));
            let vocab = m.cp.config.vocab_size;
            let frames = codes.len() / GROUPS;
            let pr = m.prompt(&ids, Some(&speaker), &language, streaming).unwrap();
            m.talker.forward_batch_embeds(&pr.rows, 0);
            let prefill = pr.rows.len() / d;
            let (mut worst_in, mut worst_logit) = (0f32, 0f32);
            let mut row = vec![0f32; d];
            for f in 0..frames {
                let want = &codes[f * GROUPS..(f + 1) * GROUPS];
                // Teacher-forced: each code the reference chose is fed on.
                let mut got = want.to_vec();
                let mut ins = Vec::new();
                m.predict_codes_traced(
                    &mut got,
                    &mut |j, logits| {
                        let at = (f * (GROUPS - 1) + j - 1) * vocab;
                        let (_, rel) = max_errors(logits, &cp_logits[at..at + vocab]);
                        worst_logit = worst_logit.max(rel);
                        assert!(rel < 1e-3, "case {i} frame {f} code {j}: logits, relative error {rel:.2e}");
                        assert_eq!(argmax(logits), want[j], "case {i} frame {f} code {j}: greedy");
                        want[j]
                    },
                    &mut |j, r| {
                        if j < 2 {
                            ins.push(r.to_vec());
                        }
                    },
                );
                for (j, r) in ins.iter().enumerate() {
                    let at = (f * 2 + j) * d;
                    let (_, rel) = max_errors(r, &cp_in[at..at + d]);
                    worst_in = worst_in.max(rel);
                    assert!(rel < 1e-4, "case {i} frame {f}: predictor input {j}, relative error {rel:.2e}");
                }
                m.frame_row(want, f, &pr, &mut row);
                m.talker.forward_embed(&row, prefill + f);
            }
            eprintln!("qwen3-tts case {i}: code predictor inputs {worst_in:.2e}, logits {worst_logit:.2e}, {frames} × 15 greedy codes equal");
        }
    }

    /// G4: greedy generation from the text alone reproduces the
    /// reference's codes and waveform (the penalty, the suppressed ids and
    /// the minimum length included); audio streamed in chunks as frames
    /// arrive stays close to the whole-clip decode; a sampled run is the
    /// same for the same seed.
    #[test]
    fn generation_matches_qwen_tts() {
        let Some(dir) = host_golden(DIR) else { return };
        let Some(refp) = host_golden(&format!("{DIR}/ref.safetensors")) else { return };
        let mut m = Qwen3Tts::load(&dir, 512).unwrap();
        m.set_pool(pool());
        let codec = super::super::codec12hz::Codec::load(dir.join("speech_tokenizer")).unwrap();
        let st = SafeTensors::open(refp).unwrap();
        for (i, (speaker, language, streaming)) in cases(&dir).into_iter().enumerate() {
            let p = format!("c{i}");
            let ids: Vec<usize> = get(&st, &format!("{p}.ids")).iter().map(|&v| v as usize).collect();
            let want: Vec<usize> = get(&st, &format!("{p}.codes")).iter().map(|&v| v as usize).collect();
            let pr = m.prompt(&ids, Some(&speaker), &language, streaming).unwrap();
            let start = std::time::Instant::now();
            let mut first = None;
            let codes = m
                .generate(&pr, &SpeakOptions::greedy(), &mut |_, _| {
                    first.get_or_insert(start.elapsed());
                    true
                })
                .unwrap();
            let gen_ms = start.elapsed().as_secs_f64() * 1e3;
            assert_eq!(codes.len(), want.len(), "case {i}: frames");
            assert_eq!(codes, want, "case {i}: greedy codes");
            let t = std::time::Instant::now();
            let wav = codec.decode(m.talker.pool(), &codes);
            let dec_ms = t.elapsed().as_secs_f64() * 1e3;
            let (abs, _) = max_errors(&wav, &get(&st, &format!("{p}.wav")));
            assert!(abs < 1e-4, "case {i}: waveform max error {abs:.2e}");

            // Streamed: 1 frame (80 ms) first, then 4, then 8 at a time.
            let frames = codes.len() / GROUPS;
            let mut cs = codec.stream();
            let mut streamed = Vec::new();
            let mut at = 0;
            while at < frames {
                let to = (at + [1, 4, 8][at.min(2)]).min(frames);
                streamed.extend(codec.decode_next(m.talker.pool(), &mut cs, &codes[at * GROUPS..to * GROUPS]));
                at = to;
            }
            assert_eq!(streamed.len(), wav.len());
            let sig: f64 = wav.iter().map(|&v| (v as f64).powi(2)).sum();
            let err: f64 = streamed.iter().zip(&wav).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
            let snr = 10.0 * (sig / err.max(1e-30)).log10();
            let (sabs, _) = max_errors(&streamed, &wav);
            eprintln!(
                "qwen3-tts case {i}: {frames} greedy frames equal to the reference; first frame {:.0} ms, all {gen_ms:.0} ms, decode {dec_ms:.0} ms ({:.2} s audio); streamed audio max {sabs:.2e}, SNR {snr:.1} dB",
                first.unwrap().as_secs_f64() * 1e3,
                wav.len() as f64 / 24000.0
            );
            assert!(sabs < 1e-4 && snr > 90.0, "case {i}: streamed audio max {sabs:.2e}, SNR {snr:.1} dB against the whole-clip decode");
        }

        // Sampling: the same seed, the same codes; it stops on eos.
        let ids: Vec<usize> = get(&st, "c0.ids").iter().map(|&v| v as usize).collect();
        let pr = m.prompt(&ids, Some("ryan"), "english", false).unwrap();
        let opts = SpeakOptions { seed: 7, max_frames: 200, ..SpeakOptions::default() };
        let a = m.generate(&pr, &opts, &mut |_, _| true).unwrap();
        let b = m.generate(&pr, &opts, &mut |_, _| true).unwrap();
        assert_eq!(a, b, "same seed, same codes");
        assert!(a.len() / GROUPS < 200 && a.len() / GROUPS > 10, "{} sampled frames", a.len() / GROUPS);
        let c = m.generate(&pr, &SpeakOptions { seed: 8, ..opts }, &mut |_, _| true).unwrap();
        assert_ne!(a, c, "another seed, other codes");
        // A callback can stop it.
        let mut n = 0;
        let d = m.generate(&pr, &opts, &mut |_, _| {
            n += 1;
            n < 3
        });
        assert_eq!(d.unwrap().len(), 3 * GROUPS);
    }

    /// G6: Q8_0 talker and code predictor against the f32 reference.
    #[test]
    fn q8_0_drift_against_qwen_tts() {
        drift(Format::Q8_0, None, 90, 90);
    }

    /// G6: Q4_0 layers (Q8_0 heads) against the f32 reference. The code
    /// predictor's greedy codes leave the reference's far more often than
    /// at Q8_0 (43%, not 91%); the speech stays intelligible
    /// (docs/text-to-speech.md).
    #[test]
    fn q4_0_drift_against_qwen_tts() {
        drift(Format::Q4_0, None, 85, 38);
    }

    /// G6: Q5_0 layers (Q8_0 heads) against the f32 reference.
    #[test]
    fn q5_0_drift_against_qwen_tts() {
        drift(Format::Q5_0, None, 85, 50);
    }

    /// G6: llama.cpp's Q4_K_M mix (Q6_K heads) against the f32 reference.
    #[test]
    fn q4_k_m_drift_against_qwen_tts() {
        drift(Format::Q4_K_M, None, 80, 50);
    }

    /// G6: Q4_0 and Q4_K_M quantized with the importance matrix collected
    /// from the f32 model's speech on tools/tts_calibration.txt (`aether
    /// imatrix -m DIR -f tools/tts_calibration.txt -o DIR/imatrix.gguf`).
    #[test]
    fn q4_imatrix_drift_against_qwen_tts() {
        let Some(p) = host_golden(&format!("{DIR}/imatrix.gguf")) else { return };
        let im = TtsImatrix::open(p).unwrap();
        drift(Format::Q4_0, Some(&im), 85, 38);
        drift(Format::Q4_K_M, Some(&im), 80, 50);
    }

    /// `format`'s talker and code predictor against the f32 reference,
    /// teacher-forced on the reference's codes: the talker's logits, and
    /// how often greedy picks the reference's code (at least `talker_pct`
    /// percent of the first codes, `cp_pct` of the predictor's); then free-running greedy, the frames before
    /// the first different code.
    fn drift(format: Format, imatrix: Option<&TtsImatrix>, talker_pct: usize, cp_pct: usize) {
        let Some(dir) = host_golden(DIR) else { return };
        let Some(refp) = host_golden(&format!("{DIR}/ref.safetensors")) else { return };
        let mut m = Qwen3Tts::load_with(&dir, 512, format, imatrix).unwrap();
        m.set_pool(pool());
        let st = SafeTensors::open(refp).unwrap();
        let d = m.dim;
        let tv = m.talker.config.vocab_size;
        let (mut agree, mut total, mut cp_agree, mut cp_total) = (0, 0, 0, 0);
        let (mut t_cp, mut t_talk) = (0f64, 0f64);
        for (i, (speaker, language, streaming)) in cases(&dir).into_iter().enumerate() {
            let p = format!("c{i}");
            let ids: Vec<usize> = get(&st, &format!("{p}.ids")).iter().map(|&v| v as usize).collect();
            let codes: Vec<usize> = get(&st, &format!("{p}.codes")).iter().map(|&v| v as usize).collect();
            let logits = get(&st, &format!("{p}.logits"));
            let frames = codes.len() / GROUPS;
            let pr = m.prompt(&ids, Some(&speaker), &language, streaming).unwrap();
            let prefill = pr.rows.len() / d;
            let mut got = m.talker.forward_batch_embeds(&pr.rows, 0).to_vec();
            let mut worst = 0f32;
            let mut row = vec![0f32; d];
            for f in 0..=frames {
                let (_, rel) = max_errors(&got, &logits[f * tv..(f + 1) * tv]);
                worst = worst.max(rel);
                if f == frames {
                    break;
                }
                let want = &codes[f * GROUPS..(f + 1) * GROUPS];
                total += 1;
                agree += usize::from(argmax(&got[..2048]) == want[0]);
                let mut c = want.to_vec();
                let t0 = std::time::Instant::now();
                m.predict_codes_traced(
                    &mut c,
                    &mut |j, l| {
                        cp_total += 1;
                        cp_agree += usize::from(argmax(l) == want[j]);
                        want[j]
                    },
                    &mut |_, _| {},
                );
                t_cp += t0.elapsed().as_secs_f64();
                m.frame_row(want, f, &pr, &mut row);
                let t0 = std::time::Instant::now();
                got = m.talker.forward_embed_traced(&row, prefill + f, &mut crate::model::NoTrace, true).to_vec();
                t_talk += t0.elapsed().as_secs_f64();
            }
            let start = std::time::Instant::now();
            let free = m.generate(&pr, &SpeakOptions::greedy(), &mut |_, _| true).unwrap();
            let ms = start.elapsed().as_secs_f64() * 1e3 / (free.len() / GROUPS) as f64;
            let same = free.chunks(GROUPS).zip(codes.chunks(GROUPS)).take_while(|(a, b)| a == b).count();
            eprintln!(
                "qwen3-tts {format:?} case {i}: talker logits worst relative {worst:.2e}; free-running greedy: {same} of {frames} frames equal, {} frames made, {ms:.0} ms/frame",
                free.len() / GROUPS
            );
        }
        eprintln!(
            "qwen3-tts {format:?}: teacher-forced per frame: talker {:.1} ms, predictor {:.1} ms",
            t_talk * 1e3 / total as f64,
            t_cp * 1e3 / total as f64
        );
        eprintln!(
            "qwen3-tts {format:?} (imatrix {}): teacher-forced greedy agrees on {agree}/{total} first codes and {cp_agree}/{cp_total} predictor codes",
            imatrix.is_some()
        );
        assert!(agree * 100 >= total * talker_pct && cp_agree * 100 >= cp_total * cp_pct);
    }

    /// The tokenizer (vocab.json + merges.txt) against the reference's
    /// processor on wrapped texts.
    #[test]
    fn tokenizer_matches_qwen_tts() {
        let Some(dir) = host_golden(DIR) else { return };
        let Some(tp) = host_golden(&format!("{DIR}/tokens.json")) else { return };
        let tok = crate::tokenizer::bytelevel::Tokenizer::from_vocab_merges(&dir).unwrap();
        let j = Json::parse(&std::fs::read_to_string(tp).unwrap()).unwrap();
        for c in j.as_array().unwrap() {
            let text = c.get("text").and_then(Json::as_str).unwrap();
            let want: Vec<usize> = c.get("ids").and_then(Json::as_array).unwrap().iter().map(|v| v.as_usize().unwrap()).collect();
            assert_eq!(tok.encode(text), want, "{text:?}");
        }
    }

    #[test]
    fn unknown_speaker_and_language_are_refused() {
        let Some(dir) = host_golden(DIR) else { return };
        let m = Qwen3Tts::load(&dir, 64).unwrap();
        assert_eq!(m.codec_tags(Some("nobody"), "english").unwrap_err().kind(), io::ErrorKind::InvalidInput);
        assert_eq!(m.codec_tags(Some("ryan"), "klingon").unwrap_err().kind(), io::ErrorKind::InvalidInput);
        // Dylan's dialect replaces auto; with English it does not.
        let beijing = m.codec.languages.iter().find(|(n, _)| n == "beijing_dialect").unwrap().1;
        assert!(m.codec_tags(Some("dylan"), "auto").unwrap().contains(&beijing));
        assert!(!m.codec_tags(Some("dylan"), "english").unwrap().contains(&beijing));
    }
}
