//! Whisper (OpenAI's speech recognizer), from a Hugging Face checkpoint
//! directory (`config.json`, `generation_config.json`, `model.safetensors`,
//! `tokenizer.json`): plans/architectures-and-audio.md, Part F.
//!
//! An encoder-decoder:
//!
//! - **Encoder.** The log-mel features of one 30-second window
//!   ([`crate::audio::LogMel`], `[3000][mels]`) go through two
//!   convolutions over time (kernel 3, padding 1; the second with stride 2,
//!   so 1500 positions), each followed by exact GELU, plus a position table;
//!   then pre-norm blocks (LayerNorm, bidirectional attention, LayerNorm, an
//!   MLP with exact GELU) and a final LayerNorm. A convolution is a matrix
//!   product over the input's sliding windows: torch's `[out, in, 3]` weight
//!   is already the `[out, in · 3]` matrix, the column of input channel `c`
//!   and tap `k` being `3c + k`.
//! - **Decoder.** Token embedding plus a learned position table (448), then
//!   pre-norm blocks of causal self-attention (cached K/V), cross-attention
//!   over the encoder's output (its K/V computed once per window) and an
//!   MLP; a final LayerNorm, and the logits through the token embedding
//!   (tied).
//!
//! In every attention the key projection has no bias; the query, value and
//! output projections have one. Scores are scaled by 1/√(head size).
//!
//! Decoding ([`Whisper::transcribe_window`]) is greedy under the rules
//! transformers' `generate` applies without timestamps: the prompt
//! `<|startoftranscript|>`, language, task, `<|notimestamps|>`; the
//! `suppress_tokens` list at every step and `begin_suppress_tokens` at the
//! first; up to 448 tokens in all; the language, when not given, is the
//! language token most likely after `<|startoftranscript|>` alone.

use std::io;
use std::path::Path;

use super::vision::{gelu_erf, layer_norm};
use crate::aligned::AlignedBuf;
use crate::audio::LogMel;
use crate::format::json::Json;
use crate::format::safetensors::SafeTensors;
use crate::kernels as k;
use crate::pool::{ThreadPool, par_chunks_mut};
use crate::weight::Weight;

#[cfg(feature = "vulkan")]
#[path = "whisper_gpu.rs"]
pub(crate) mod gpu;

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

type Norm = (AlignedBuf, AlignedBuf);

struct Attn {
    q: Weight,
    q_b: AlignedBuf,
    k: Weight,
    v: Weight,
    v_b: AlignedBuf,
    o: Weight,
    o_b: AlignedBuf,
}

struct Mlp {
    up: Weight,
    up_b: AlignedBuf,
    down: Weight,
    down_b: AlignedBuf,
}

struct EncoderLayer {
    ln1: Norm,
    attn: Attn,
    ln2: Norm,
    mlp: Mlp,
}

struct DecoderLayer {
    ln1: Norm,
    attn: Attn,
    ln_cross: Norm,
    cross: Attn,
    ln2: Norm,
    mlp: Mlp,
}

/// What a transcription is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    Transcribe,
    /// Into English.
    Translate,
}

/// The special tokens and the generation rules, from `generation_config.json`.
pub struct Tokens {
    pub sot: usize,
    pub eot: usize,
    pub transcribe: usize,
    pub translate: usize,
    pub no_timestamps: usize,
    /// `(code, token)`: `("en", 50259)`, …
    pub languages: Vec<(String, usize)>,
    pub suppress: Vec<usize>,
    pub begin_suppress: Vec<usize>,
    /// Most tokens of a window's sequence, prompt included.
    pub max_length: usize,
    /// The first timestamp of a window is at most this many steps (of
    /// 0.02 s) in (`max_initial_timestamp_index`: 1 s).
    pub max_initial_timestamp: Option<usize>,
}

impl Tokens {
    /// `<|0.00|>`: the first timestamp token; every token from it up is a
    /// timestamp, `<|0.00|> + i` standing for `0.02 · i` seconds.
    pub fn timestamp_begin(&self) -> usize {
        self.no_timestamps + 1
    }
}

impl Tokens {
    pub fn language(&self, code: &str) -> Option<usize> {
        self.languages.iter().find(|(c, _)| c == code).map(|&(_, t)| t)
    }

    pub fn language_code(&self, token: usize) -> Option<&str> {
        self.languages.iter().find(|&&(_, t)| t == token).map(|(c, _)| c.as_str())
    }
}

pub struct Whisper {
    pub dim: usize,
    pub heads: usize,
    pub mels: usize,
    pub vocab: usize,
    /// Encoder positions (1500) and decoder positions (448).
    pub audio_ctx: usize,
    pub text_ctx: usize,
    pub tokens: Tokens,
    pub mel: LogMel,
    eps: f32,
    conv1: Weight,
    conv1_b: AlignedBuf,
    conv2: Weight,
    conv2_b: AlignedBuf,
    enc_pos: AlignedBuf,
    encoder: Vec<EncoderLayer>,
    enc_ln: Norm,
    embed: Weight,
    dec_pos: AlignedBuf,
    decoder: Vec<DecoderLayer>,
    dec_ln: Norm,
}

/// The decoder's state over one window: the cross-attention K/V of the
/// encoder's output and the self-attention cache.
pub struct DecoderState {
    cross_k: Vec<Vec<f32>>,
    cross_v: Vec<Vec<f32>>,
    self_k: Vec<Vec<f32>>,
    self_v: Vec<Vec<f32>>,
    /// Tokens seen so far.
    pub pos: usize,
}

impl Whisper {
    /// Loads a checkpoint directory.
    pub fn load(dir: impl AsRef<Path>) -> io::Result<Whisper> {
        let dir = dir.as_ref();
        let read = |f: &str| -> io::Result<Json> {
            let text = std::fs::read_to_string(dir.join(f))?;
            Json::parse(&text).map_err(|e| bad(format!("{f}: {e}")))
        };
        let c = read("config.json")?;
        if c.get("model_type").and_then(Json::as_str) != Some("whisper") {
            return Err(bad("config.json: model_type is not \"whisper\"".into()));
        }
        let num = |k: &str| c.get(k).and_then(Json::as_usize).ok_or_else(|| bad(format!("config.json: missing {k}")));
        let (dim, heads, mels, vocab) = (num("d_model")?, num("encoder_attention_heads")?, num("num_mel_bins")?, num("vocab_size")?);
        let (enc_layers, dec_layers, enc_ffn, dec_ffn) = (num("encoder_layers")?, num("decoder_layers")?, num("encoder_ffn_dim")?, num("decoder_ffn_dim")?);
        let (audio_ctx, text_ctx) = (num("max_source_positions")?, num("max_target_positions")?);
        if num("decoder_attention_heads")? != heads || !dim.is_multiple_of(heads) {
            return Err(bad(format!("{heads} heads over {dim}: the encoder and decoder must have the same head count, dividing d_model")));
        }
        if c.get("scale_embedding").and_then(Json::as_bool) == Some(true) {
            return Err(bad("scale_embedding is not supported (no Whisper checkpoint sets it)".into()));
        }
        if c.get("activation_function").and_then(Json::as_str).is_some_and(|a| a != "gelu") {
            return Err(bad("only the exact GELU activation is supported".into()));
        }

        let g = read("generation_config.json")?;
        let gnum = |k: &str| g.get(k).and_then(Json::as_usize).ok_or_else(|| bad(format!("generation_config.json: missing {k}")));
        let list =
            |j: &Json, k: &str| -> Vec<usize> { j.get(k).and_then(Json::as_array).map_or(Vec::new(), |a| a.iter().filter_map(Json::as_usize).collect()) };
        let task = g.get("task_to_id");
        let task_id = |t: &str| task.and_then(|o| o.get(t)).and_then(Json::as_usize).ok_or_else(|| bad(format!("generation_config.json: no task {t}")));
        let languages: Vec<(String, usize)> = g
            .get("lang_to_id")
            .and_then(Json::as_object)
            .map(|o| o.iter().filter_map(|(name, id)| Some((name.trim_start_matches("<|").trim_end_matches("|>").to_string(), id.as_usize()?))).collect())
            .unwrap_or_default();
        if languages.is_empty() {
            return Err(bad("generation_config.json: no lang_to_id (an English-only checkpoint is not supported yet)".into()));
        }
        let tokens = Tokens {
            sot: gnum("decoder_start_token_id")?,
            eot: gnum("eos_token_id")?,
            transcribe: task_id("transcribe")?,
            translate: task_id("translate")?,
            no_timestamps: gnum("no_timestamps_token_id")?,
            languages,
            suppress: list(&g, "suppress_tokens"),
            begin_suppress: list(&g, "begin_suppress_tokens"),
            max_length: g.get("max_length").and_then(Json::as_usize).unwrap_or(text_ctx).min(text_ctx),
            max_initial_timestamp: g.get("max_initial_timestamp_index").and_then(Json::as_usize),
        };

        let st = SafeTensors::open(dir.join("model.safetensors"))?;
        let tensor = |name: &str, shape: &[usize]| -> io::Result<AlignedBuf> {
            let v = st.get(name).ok_or_else(|| bad(format!("missing tensor {name}")))?;
            if v.shape != shape {
                return Err(bad(format!("{name}: shape {:?}, expected {shape:?}", v.shape)));
            }
            let mut buf = AlignedBuf::zeros(v.numel());
            v.to_f32(&mut buf);
            Ok(buf)
        };
        let mat = |name: &str, shape: &[usize]| tensor(name, shape).map(Weight::from);
        let norm = |p: &str| -> io::Result<Norm> { Ok((tensor(&format!("{p}.weight"), &[dim])?, tensor(&format!("{p}.bias"), &[dim])?)) };
        let attn = |p: &str| -> io::Result<Attn> {
            Ok(Attn {
                q: mat(&format!("{p}.q_proj.weight"), &[dim, dim])?,
                q_b: tensor(&format!("{p}.q_proj.bias"), &[dim])?,
                k: mat(&format!("{p}.k_proj.weight"), &[dim, dim])?,
                v: mat(&format!("{p}.v_proj.weight"), &[dim, dim])?,
                v_b: tensor(&format!("{p}.v_proj.bias"), &[dim])?,
                o: mat(&format!("{p}.out_proj.weight"), &[dim, dim])?,
                o_b: tensor(&format!("{p}.out_proj.bias"), &[dim])?,
            })
        };
        let mlp = |p: &str, ffn: usize| -> io::Result<Mlp> {
            Ok(Mlp {
                up: mat(&format!("{p}.fc1.weight"), &[ffn, dim])?,
                up_b: tensor(&format!("{p}.fc1.bias"), &[ffn])?,
                down: mat(&format!("{p}.fc2.weight"), &[dim, ffn])?,
                down_b: tensor(&format!("{p}.fc2.bias"), &[dim])?,
            })
        };
        let encoder = (0..enc_layers)
            .map(|l| {
                let p = format!("model.encoder.layers.{l}");
                Ok(EncoderLayer {
                    ln1: norm(&format!("{p}.self_attn_layer_norm"))?,
                    attn: attn(&format!("{p}.self_attn"))?,
                    ln2: norm(&format!("{p}.final_layer_norm"))?,
                    mlp: mlp(&p, enc_ffn)?,
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let decoder = (0..dec_layers)
            .map(|l| {
                let p = format!("model.decoder.layers.{l}");
                Ok(DecoderLayer {
                    ln1: norm(&format!("{p}.self_attn_layer_norm"))?,
                    attn: attn(&format!("{p}.self_attn"))?,
                    ln_cross: norm(&format!("{p}.encoder_attn_layer_norm"))?,
                    cross: attn(&format!("{p}.encoder_attn"))?,
                    ln2: norm(&format!("{p}.final_layer_norm"))?,
                    mlp: mlp(&p, dec_ffn)?,
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        Ok(Whisper {
            dim,
            heads,
            mels,
            vocab,
            audio_ctx,
            text_ctx,
            tokens,
            mel: LogMel::whisper(mels),
            eps: 1e-5,
            conv1: mat("model.encoder.conv1.weight", &[dim, mels, 3])?,
            conv1_b: tensor("model.encoder.conv1.bias", &[dim])?,
            conv2: mat("model.encoder.conv2.weight", &[dim, dim, 3])?,
            conv2_b: tensor("model.encoder.conv2.bias", &[dim])?,
            enc_pos: tensor("model.encoder.embed_positions.weight", &[audio_ctx, dim])?,
            encoder,
            enc_ln: norm("model.encoder.layer_norm")?,
            embed: mat("model.decoder.embed_tokens.weight", &[vocab, dim])?,
            dec_pos: tensor("model.decoder.embed_positions.weight", &[text_ctx, dim])?,
            decoder,
            dec_ln: norm("model.decoder.layer_norm")?,
        })
    }

    fn head_size(&self) -> usize {
        self.dim / self.heads
    }

    /// The encoder's output for one window's features (`[frames][mels]`,
    /// frames = 2 · `audio_ctx`): `[audio_ctx][dim]`.
    pub fn encode(&self, features: &[f32], pool: Option<&ThreadPool>) -> Vec<f32> {
        self.encode_traced(features, pool, &mut |_, _| {})
    }

    /// [`Whisper::encode`], showing `tap` the first block's input (`embed`),
    /// each block's output (`enc{l}`) and the output after the final norm
    /// (`enc_out`).
    pub fn encode_traced(&self, features: &[f32], pool: Option<&ThreadPool>, tap: &mut dyn FnMut(&str, &[f32])) -> Vec<f32> {
        let mut x = self.embed(features, pool);
        tap("embed", &x);
        let (dim, n) = (self.dim, self.audio_ctx);

        let hs = self.head_size();
        let mut h = vec![0f32; n * dim];
        let (mut q, mut kk, mut v, mut att) = (vec![0f32; n * dim], vec![0f32; n * dim], vec![0f32; n * dim], vec![0f32; n * dim]);
        let ffn = self.encoder.first().map_or(0, |l| l.mlp.up_b.len());
        let mut up = vec![0f32; n * ffn];
        for (l, b) in self.encoder.iter().enumerate() {
            par_chunks_mut(pool, &mut h, dim, &|i, o| layer_norm(o, &x[i * dim..(i + 1) * dim], &b.ln1, self.eps));
            k::linear_many_batch_on(pool, &mut [&mut q, &mut kk, &mut v], &h, &[&b.attn.q, &b.attn.k, &b.attn.v], n);
            par_chunks_mut(pool, &mut q, dim, &|_, row| add(row, &b.attn.q_b));
            par_chunks_mut(pool, &mut v, dim, &|_, row| add(row, &b.attn.v_b));
            full_attention(pool, &mut att, &q, &kk, &v, n, self.heads, hs);
            k::linear_batch_on(pool, &mut h, &att, &b.attn.o, n);
            par_chunks_mut(pool, &mut x, dim, &|i, row| residual(row, &h[i * dim..(i + 1) * dim], &b.attn.o_b));
            par_chunks_mut(pool, &mut h, dim, &|i, o| layer_norm(o, &x[i * dim..(i + 1) * dim], &b.ln2, self.eps));
            k::linear_batch_on(pool, &mut up, &h, &b.mlp.up, n);
            par_chunks_mut(pool, &mut up, ffn, &|_, row| bias_gelu(row, &b.mlp.up_b));
            k::linear_batch_on(pool, &mut h, &up, &b.mlp.down, n);
            par_chunks_mut(pool, &mut x, dim, &|i, row| residual(row, &h[i * dim..(i + 1) * dim], &b.mlp.down_b));
            tap(&format!("enc{l}"), &x);
        }
        par_chunks_mut(pool, &mut h, dim, &|i, o| layer_norm(o, &x[i * dim..(i + 1) * dim], &self.enc_ln, self.eps));
        tap("enc_out", &h);
        h
    }

    /// The convolution stem over one window's features (`[frames][mels]`):
    /// the first block's input, `[audio_ctx][dim]`.
    pub(crate) fn embed(&self, features: &[f32], pool: Option<&ThreadPool>) -> Vec<f32> {
        let (dim, mels, n) = (self.dim, self.mels, self.audio_ctx);
        let frames = 2 * n;
        assert_eq!(features.len(), frames * mels, "features of {frames} frames × {mels} bins");
        // conv1 (stride 1) over the features, as a product of its windows.
        let mut cols = vec![0f32; frames * mels * 3];
        par_chunks_mut(pool, &mut cols, mels * 3, &|t, row| window(row, features, mels, frames, t as isize - 1));
        let mut h1 = vec![0f32; frames * dim];
        k::linear_batch_on(pool, &mut h1, &cols, &self.conv1, frames);
        par_chunks_mut(pool, &mut h1, dim, &|_, row| bias_gelu(row, &self.conv1_b));
        // conv2 (stride 2): output t reads inputs 2t − 1 ..= 2t + 1.
        let mut cols = vec![0f32; n * dim * 3];
        par_chunks_mut(pool, &mut cols, dim * 3, &|t, row| window(row, &h1, dim, frames, 2 * t as isize - 1));
        drop(h1);
        let mut x = vec![0f32; n * dim];
        k::linear_batch_on(pool, &mut x, &cols, &self.conv2, n);
        drop(cols);
        par_chunks_mut(pool, &mut x, dim, &|t, row| {
            bias_gelu(row, &self.conv2_b);
            row.iter_mut().zip(&self.enc_pos[t * dim..(t + 1) * dim]).for_each(|(v, &p)| *v += p);
        });
        x
    }

    /// A decoder over one window's encoder output: the cross-attention K/V
    /// of every layer, computed once, and an empty self-attention cache.
    pub fn decoder(&self, encoded: &[f32], pool: Option<&ThreadPool>) -> DecoderState {
        let (dim, n) = (self.dim, self.audio_ctx);
        assert_eq!(encoded.len(), n * dim);
        let mut cross_k = Vec::with_capacity(self.decoder.len());
        let mut cross_v = Vec::with_capacity(self.decoder.len());
        for b in &self.decoder {
            let (mut kk, mut v) = (vec![0f32; n * dim], vec![0f32; n * dim]);
            k::linear_many_batch_on(pool, &mut [&mut kk, &mut v], encoded, &[&b.cross.k, &b.cross.v], n);
            par_chunks_mut(pool, &mut v, dim, &|_, row| add(row, &b.cross.v_b));
            cross_k.push(kk);
            cross_v.push(v);
        }
        let cache = || (0..self.decoder.len()).map(|_| vec![0f32; self.text_ctx * dim]).collect();
        DecoderState { cross_k, cross_v, self_k: cache(), self_v: cache(), pos: 0 }
    }

    /// One token through the decoder at the state's next position: its
    /// logits over the vocabulary.
    pub fn step(&self, s: &mut DecoderState, token: usize, pool: Option<&ThreadPool>) -> Vec<f32> {
        self.step_traced(s, token, pool, &mut |_, _| {})
    }

    /// [`Whisper::step`], showing `tap` each block's output (`dec{l}`) and
    /// the output after the final norm (`dec_out`).
    pub fn step_traced(&self, s: &mut DecoderState, token: usize, pool: Option<&ThreadPool>, tap: &mut dyn FnMut(&str, &[f32])) -> Vec<f32> {
        let (dim, hs, pos) = (self.dim, self.head_size(), s.pos);
        assert!(pos < self.text_ctx, "the decoder holds {} tokens", self.text_ctx);
        assert!(token < self.vocab, "token {token} of a {}-token vocabulary", self.vocab);
        let mut x = vec![0f32; dim];
        self.embed.row_f32(token, &mut x);
        add(&mut x, &self.dec_pos[pos * dim..(pos + 1) * dim]);
        let (mut h, mut q, mut att, mut o) = (vec![0f32; dim], vec![0f32; dim], vec![0f32; dim], vec![0f32; dim]);
        let mut scores = vec![0f32; self.audio_ctx.max(self.text_ctx)];
        for (l, b) in self.decoder.iter().enumerate() {
            // Causal self-attention over the cache.
            layer_norm(&mut h, &x, &b.ln1, self.eps);
            {
                let (kc, vc) = (&mut s.self_k[l][pos * dim..(pos + 1) * dim], &mut s.self_v[l][pos * dim..(pos + 1) * dim]);
                k::linear_many_on(pool, &mut [&mut q, kc, vc], &h, &[&b.attn.q, &b.attn.k, &b.attn.v]);
                add(&mut q, &b.attn.q_b);
                add(vc, &b.attn.v_b);
            }
            let (kc, vc) = (&s.self_k[l], &s.self_v[l]);
            for hd in 0..self.heads {
                let keys = |j: usize| &kc[j * dim + hd * hs..][..hs];
                let values = |j: usize| &vc[j * dim + hd * hs..][..hs];
                k::attention_head(&mut att[hd * hs..(hd + 1) * hs], &q[hd * hs..(hd + 1) * hs], keys, values, pos, &mut scores);
            }
            k::linear_on(pool, &mut o, &att, &b.attn.o);
            residual(&mut x, &o, &b.attn.o_b);
            // Cross-attention over the window.
            layer_norm(&mut h, &x, &b.ln_cross, self.eps);
            k::linear_on(pool, &mut q, &h, &b.cross.q);
            add(&mut q, &b.cross.q_b);
            let (kc, vc) = (&s.cross_k[l], &s.cross_v[l]);
            for hd in 0..self.heads {
                let keys = |j: usize| &kc[j * dim + hd * hs..][..hs];
                let values = |j: usize| &vc[j * dim + hd * hs..][..hs];
                k::attention_head(&mut att[hd * hs..(hd + 1) * hs], &q[hd * hs..(hd + 1) * hs], keys, values, self.audio_ctx - 1, &mut scores);
            }
            k::linear_on(pool, &mut o, &att, &b.cross.o);
            residual(&mut x, &o, &b.cross.o_b);
            // MLP.
            layer_norm(&mut h, &x, &b.ln2, self.eps);
            let mut up = vec![0f32; b.mlp.up_b.len()];
            k::linear_on(pool, &mut up, &h, &b.mlp.up);
            bias_gelu(&mut up, &b.mlp.up_b);
            k::linear_on(pool, &mut o, &up, &b.mlp.down);
            residual(&mut x, &o, &b.mlp.down_b);
            tap(&format!("dec{l}"), &x);
        }
        layer_norm(&mut h, &x, &self.dec_ln, self.eps);
        tap("dec_out", &h);
        s.pos += 1;
        let mut logits = vec![0f32; self.vocab];
        k::linear_on(pool, &mut logits, &h, &self.embed);
        logits
    }

    /// The language token most likely after `<|startoftranscript|>` alone.
    pub fn detect_language(&self, encoded: &[f32], pool: Option<&ThreadPool>) -> usize {
        let mut s = self.decoder(encoded, pool);
        let logits = self.step(&mut s, self.tokens.sot, pool);
        self.language_of(&logits)
    }

    fn language_of(&self, logits: &[f32]) -> usize {
        self.tokens.languages.iter().map(|&(_, t)| t).max_by(|&a, &b| logits[a].total_cmp(&logits[b]).then(b.cmp(&a))).expect("languages")
    }

    /// One window, greedy, without timestamps: the whole sequence (prompt,
    /// text tokens, and `<|endoftext|>` unless the length limit came first)
    /// and the language token used. `language`: a token from
    /// [`Tokens::language`], or `None` to detect it.
    pub fn transcribe_window(&self, features: &[f32], language: Option<usize>, task: Task, pool: Option<&ThreadPool>) -> (Vec<usize>, usize) {
        let encoded = self.encode(features, pool);
        let (lang, s, logits, prompt) = self.prepare(&encoded, language, task, false, pool);
        let mut s = s;
        let (generated, ended) = self.generate_from(&mut s, logits, &prompt, false, pool);
        let mut ids = self.prompt(lang, task, false);
        ids.extend(generated);
        if ended {
            ids.push(self.tokens.eot);
        }
        (ids, lang)
    }

    /// The decoder state and the prompt still to run for a window: the
    /// language (given or detected) and, when detection consumed
    /// `<|startoftranscript|>`, its logits, so the second decoder state and
    /// cross-attention K/V are not built twice.
    #[allow(clippy::type_complexity)]
    fn prepare(
        &self,
        encoded: &[f32],
        language: Option<usize>,
        task: Task,
        timestamps: bool,
        pool: Option<&ThreadPool>,
    ) -> (usize, DecoderState, Option<Vec<f32>>, Vec<usize>) {
        let mut s = self.decoder(encoded, pool);
        match language {
            Some(lang) => (lang, s, None, self.prompt(lang, task, timestamps)),
            None => {
                let logits = self.step(&mut s, self.tokens.sot, pool);
                let lang = self.language_of(&logits);
                let prompt = self.prompt(lang, task, timestamps);
                (lang, s, Some(logits), prompt[1..].to_vec())
            }
        }
    }

    /// The decoder prompt: start of transcript, language, task, and
    /// `<|notimestamps|>` unless timestamps are wanted.
    pub fn prompt(&self, language: usize, task: Task, timestamps: bool) -> Vec<usize> {
        let t = &self.tokens;
        let task = match task {
            Task::Transcribe => t.transcribe,
            Task::Translate => t.translate,
        };
        let mut p = vec![t.sot, language, task];
        if !timestamps {
            p.push(t.no_timestamps);
        }
        p
    }

    /// Greedy decoding of one window after `prompt`, under the generation
    /// rules in the reference's order (`begin_suppress_tokens` at the first
    /// step, `suppress_tokens`, then with `timestamps` the timestamp rules):
    /// the generated tokens without `<|endoftext|>`, and whether it came
    /// (rather than the length limit).
    pub fn generate(&self, encoded: &[f32], prompt: &[usize], timestamps: bool, pool: Option<&ThreadPool>) -> (Vec<usize>, bool) {
        let mut s = self.decoder(encoded, pool);
        self.generate_from(&mut s, None, prompt, timestamps, pool)
    }

    /// [`Whisper::generate`] from a state that may already hold some of the
    /// prompt: `logits` are the logits of the last token stepped, and
    /// `prompt` the tokens that follow it.
    fn generate_from(
        &self,
        s: &mut DecoderState,
        mut logits: Option<Vec<f32>>,
        prompt: &[usize],
        timestamps: bool,
        pool: Option<&ThreadPool>,
    ) -> (Vec<usize>, bool) {
        let t = &self.tokens;
        for &id in prompt {
            logits = Some(self.step(s, id, pool));
        }
        let mut logits = logits.expect("the prompt or its logits");
        let mut out: Vec<usize> = Vec::new();
        while s.pos < t.max_length {
            if out.is_empty() {
                for &id in &t.begin_suppress {
                    logits[id] = f32::NEG_INFINITY;
                }
            }
            for &id in &t.suppress {
                logits[id] = f32::NEG_INFINITY;
            }
            if timestamps {
                self.timestamp_rules(&mut logits, &out);
            }
            let next = k::argmax(&logits);
            if next == t.eot {
                return (out, true);
            }
            out.push(next);
            if s.pos + 1 == t.max_length {
                break;
            }
            logits = self.step(s, next, pool);
        }
        (out, false)
    }

    /// transformers' `WhisperTimeStampLogitsProcessor` on the logits after
    /// the tokens generated so far (`seq`, the prompt excluded):
    ///
    /// - `<|notimestamps|>` never;
    /// - timestamps come in pairs: after two timestamps (or one at the
    ///   start) text must follow; after text and one timestamp, a timestamp
    ///   or the end;
    /// - timestamps do not go back: below the last one never, and not equal
    ///   to it unless it closes a pair;
    /// - the first token is a timestamp, at most `max_initial_timestamp` in;
    /// - when the timestamps together are likelier than the likeliest text
    ///   token, a timestamp.
    fn timestamp_rules(&self, logits: &mut [f32], seq: &[usize]) {
        let t = &self.tokens;
        let (begin, eot) = (t.timestamp_begin(), t.eot);
        let ninf = f32::NEG_INFINITY;
        logits[t.no_timestamps] = ninf;
        let is_ts = |id: usize| id >= begin;
        let last = seq.last().is_some_and(|&id| is_ts(id));
        let penultimate = seq.len() < 2 || is_ts(seq[seq.len() - 2]);
        if last {
            if penultimate {
                logits[begin..].fill(ninf);
            } else {
                logits[..eot].fill(ninf);
            }
        }
        let floor = match seq.iter().rev().find(|&&id| is_ts(id)) {
            Some(&ts) if last && !penultimate => ts,
            Some(&ts) => ts + 1,
            None => begin,
        };
        let floor = floor.min(logits.len());
        logits[begin..floor].fill(ninf);
        if seq.is_empty() {
            logits[..begin].fill(ninf);
            if let Some(m) = t.max_initial_timestamp {
                let first_banned = (begin + m + 1).min(logits.len());
                logits[first_banned..].fill(ninf);
            }
        }
        // log_softmax shifts every logit alike, so comparing the log of the
        // timestamps' summed mass with the best text logit needs no
        // normalization: logsumexp(ts) > max(text).
        let text_max = logits[..begin].iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
        let ts_max = logits[begin..].iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
        if ts_max > f64::NEG_INFINITY {
            let ts_lse = ts_max + logits[begin..].iter().map(|&v| (v as f64 - ts_max).exp()).sum::<f64>().ln();
            if ts_lse > text_max {
                logits[..begin].fill(ninf);
            }
        }
    }

    /// A window's generated tokens as segments, as transformers'
    /// `_retrieve_segment` splits them, and how many feature frames the
    /// window consumed (where the next one starts). `seek` is the window's
    /// first frame; `frames` the frames it covered (at most a window's).
    pub fn segments(&self, tokens: &[usize], seek: usize, frames: usize) -> (Vec<Segment>, usize) {
        let begin = self.tokens.timestamp_begin();
        // 0.02 s a timestamp step, two feature frames (0.01 s each) a step.
        let offset = seek as f64 * 0.01;
        let time = |id: usize| offset + (id - begin) as f64 * 0.02;
        let is_ts: Vec<bool> = tokens.iter().map(|&id| id >= begin).collect();
        let single_ending = is_ts.len() >= 2 && !is_ts[is_ts.len() - 2] && is_ts[is_ts.len() - 1];
        let mut cuts: Vec<usize> = (0..is_ts.len().saturating_sub(1)).filter(|&i| is_ts[i] && is_ts[i + 1]).map(|i| i + 1).collect();
        if cuts.is_empty() {
            // No pair of timestamps: one segment, to the last timestamp if
            // there is one past zero, else to the window's end.
            let end = match tokens.iter().rev().find(|&&id| id >= begin) {
                Some(&id) if id != begin => time(id),
                _ => offset + (frames / 2) as f64 * 0.02,
            };
            return (vec![Segment { start: offset, end, tokens: tokens.to_vec() }], frames);
        }
        if single_ending {
            cuts.push(tokens.len());
        } else {
            *cuts.last_mut().unwrap() += 1;
        }
        let mut segments = Vec::with_capacity(cuts.len());
        let mut from = 0;
        for (i, &to) in cuts.iter().enumerate() {
            let piece = &tokens[from..to];
            let end_at = if i + 1 < cuts.len() || single_ending { piece.len() - 1 } else { piece.len() - 2 };
            segments.push(Segment { start: time(piece[0]), end: time(piece[end_at]), tokens: piece.to_vec() });
            from = to;
        }
        let consumed = if single_ending { frames } else { (tokens[from - 2] - begin) * 2 };
        (segments, consumed)
    }

    /// A clip of any length, greedy, with timestamps: transformers'
    /// sequential long-form decoding (`generate` with `return_timestamps`)
    /// with its defaults — no temperature fallback, no conditioning on the
    /// previous window's text. A clip of at most 30 s is one window. The
    /// language, when not given, is detected on the first window.
    pub fn transcribe(&self, samples: &[f32], language: Option<usize>, task: Task, pool: Option<&ThreadPool>) -> Transcript {
        let encode = &mut |f: &[f32]| Ok::<_, std::convert::Infallible>(self.encode(f, pool));
        let Ok(t) = self.transcribe_with(samples, language, task, pool, encode);
        t
    }

    /// [`Whisper::transcribe`] with each window's features encoded by
    /// `encode` (the GPU's encoder; its error ends the transcription).
    pub(crate) fn transcribe_with<E>(
        &self,
        samples: &[f32],
        language: Option<usize>,
        task: Task,
        pool: Option<&ThreadPool>,
        encode: &mut Encode<'_, E>,
    ) -> Result<Transcript, E> {
        let features = self.mel.features_long(samples, pool);
        let total = features.len() / self.mels;
        let mut language = language;
        let mut segments = Vec::new();
        let mut seek = 0;
        while seek < total {
            let frames = (total - seek).min(self.mel.frames());
            let encoded = encode(&self.mel.window(&features, seek))?;
            let (lang, mut s, logits, prompt) = self.prepare(&encoded, language, task, true, pool);
            language = Some(lang);
            let (tokens, _) = self.generate_from(&mut s, logits, &prompt, true, pool);
            let (mut segs, consumed) = self.segments(&tokens, seek, frames);
            segments.append(&mut segs);
            // A window that ends on a timestamp at 0 would not advance; the
            // reference has the same rule and would loop, so this is a
            // guard, not a behaviour it shows.
            seek += consumed.max(1);
        }
        Ok(Transcript { language: language.unwrap_or(self.tokens.languages[0].1), segments })
    }
}

/// A stretch of a transcript, as the reference's `segments` give it: its
/// times in seconds from the clip's start and its tokens (timestamps
/// included).
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub tokens: Vec<usize>,
}

/// An encoder of one window's features, for [`Whisper::transcribe_with`].
pub(crate) type Encode<'a, E> = dyn FnMut(&[f32]) -> Result<Vec<f32>, E> + 'a;

/// What [`Whisper::transcribe`] gives.
#[derive(Clone, Debug, PartialEq)]
pub struct Transcript {
    /// The language token used (given or detected).
    pub language: usize,
    pub segments: Vec<Segment>,
}

impl Transcript {
    /// Every segment's text tokens (timestamps and other special tokens
    /// left out), in order: decode them for the text.
    pub fn text_tokens(&self, eot: usize) -> Vec<usize> {
        self.segments.iter().flat_map(|s| s.tokens.iter().copied().filter(|&id| id < eot)).collect()
    }
}

/// Bidirectional attention of `n` positions as matrix products over blocks
/// of query rows, threaded over (head, block): `S = Q·Kᵀ / √hs` for the
/// block (`[block][n]`), a softmax per row, then `O = S·V` (`[block][hs]`).
/// `q`, `k`, `v` and `out` are `[n][heads · hs]`.
///
/// The three heads' matrices are copied once to per-head contiguous
/// `[n][hs]` (and V transposed to `[hs][n]`), so every product is the plain
/// batched one. A thread's scores are `block · n` floats (under 1 MB for
/// Whisper's 1500), not the whole `n²` a head.
#[allow(clippy::too_many_arguments)]
fn full_attention(pool: Option<&ThreadPool>, out: &mut [f32], q: &[f32], kk: &[f32], v: &[f32], n: usize, heads: usize, hs: usize) {
    let dim = heads * hs;
    let scale = 1.0 / (hs as f32).sqrt();
    let mut qh = vec![0f32; heads * n * hs];
    let mut kh = vec![0f32; heads * n * hs];
    let mut vt = vec![0f32; heads * hs * n];
    par_chunks_mut(pool, &mut qh, n * hs, &|h, dst| {
        for i in 0..n {
            dst[i * hs..][..hs].iter_mut().zip(&q[i * dim + h * hs..][..hs]).for_each(|(o, &x)| *o = x * scale);
        }
    });
    par_chunks_mut(pool, &mut kh, n * hs, &|h, dst| {
        for i in 0..n {
            dst[i * hs..][..hs].copy_from_slice(&kk[i * dim + h * hs..][..hs]);
        }
    });
    par_chunks_mut(pool, &mut vt, hs * n, &|h, dst| {
        for d in 0..hs {
            for j in 0..n {
                dst[d * n + j] = v[j * dim + h * hs + d];
            }
        }
    });

    let block = 128.min(n);
    let blocks = n.div_ceil(block);
    let tasks = heads * blocks;
    let o = crate::pool::SharedOut(out.as_mut_ptr());
    let run = |share: usize, threads: usize| {
        let mut scores = vec![0f32; block * n];
        let mut oh = vec![0f32; block * hs];
        let mut task = share;
        while task < tasks {
            let h = task / blocks;
            let start = (task % blocks) * block;
            let rows = block.min(n - start);
            let sc = &mut scores[..rows * n];
            k::matmul_batch(sc, &qh[h * n * hs + start * hs..h * n * hs + (start + rows) * hs], &kh[h * n * hs..(h + 1) * n * hs], rows);
            for r in 0..rows {
                k::softmax(&mut sc[r * n..(r + 1) * n]);
            }
            let oh = &mut oh[..rows * hs];
            k::matmul_batch(oh, sc, &vt[h * hs * n..(h + 1) * hs * n], rows);
            // SAFETY: each (head, block) task writes its own rows of `out`,
            // at its own head's columns; no other task touches them.
            unsafe {
                for r in 0..rows {
                    std::ptr::copy_nonoverlapping(oh[r * hs..].as_ptr(), o.ptr().add((start + r) * dim + h * hs), hs);
                }
            }
            task += threads;
        }
    };
    match pool.filter(|p| p.threads() > 1) {
        Some(p) => p.run(&run),
        None => run(0, 1),
    }
}

/// Row `t` of a kernel-3 convolution's input windows: for each channel `c`,
/// the taps at positions `first`, `first + 1`, `first + 2` of `x`
/// (`[len][channels]`), zero outside it.
fn window(row: &mut [f32], x: &[f32], channels: usize, len: usize, first: isize) {
    for kk in 0..3 {
        let p = first + kk as isize;
        let src = (p >= 0 && (p as usize) < len).then(|| &x[p as usize * channels..(p as usize + 1) * channels]);
        for c in 0..channels {
            row[c * 3 + kk] = src.map_or(0.0, |s| s[c]);
        }
    }
}

fn add(x: &mut [f32], b: &[f32]) {
    x.iter_mut().zip(b).for_each(|(v, &b)| *v += b);
}

fn bias_gelu(x: &mut [f32], b: &[f32]) {
    x.iter_mut().zip(b).for_each(|(v, &b)| *v = gelu_erf(*v + b));
}

/// `x += y + b`.
fn residual(x: &mut [f32], y: &[f32], b: &[f32]) {
    for ((v, &y), &b) in x.iter_mut().zip(y).zip(b) {
        *v += y + b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{golden, host_golden, max_errors};

    /// A model's checkpoint directory: tiny and base in `testdata/`, small in
    /// `hostdata/` (its f32 checkpoint is host-only, so its reduced dump is
    /// too and the phone skips it; the fetch step copies the tokenizer and
    /// config there as well).
    pub(crate) fn model_dir(model: &str) -> Option<std::path::PathBuf> {
        if model == "small" { host_golden("whisper-small") } else { golden(&format!("models/whisper-{model}")) }
    }

    /// A model's reference dump, beside its checkpoint.
    pub(crate) fn reference(model: &str, file: &str) -> Option<std::path::PathBuf> {
        if model == "small" { host_golden(&format!("whisper-small/{file}")) } else { golden(&format!("whisper-{model}/{file}")) }
    }

    pub(crate) fn get(st: &SafeTensors, name: &str) -> Option<(Vec<usize>, Vec<f32>)> {
        let v = st.get(name)?;
        let mut out = vec![0.0; v.numel()];
        v.to_f32(&mut out);
        Some((v.shape.to_vec(), out))
    }

    pub(crate) fn pool() -> ThreadPool {
        ThreadPool::new(&(0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect::<Vec<_>>()).unwrap()
    }

    /// The reference's features, `[mels][frames]`, as the encoder's input
    /// `[frames][mels]`.
    pub(crate) fn features(st: &SafeTensors, i: usize) -> Option<Vec<f32>> {
        let (shape, f) = get(st, &format!("clip{i}.features"))?;
        let (mels, frames) = (shape[0], shape[1]);
        let mut out = vec![0f32; f.len()];
        for m in 0..mels {
            for t in 0..frames {
                out[t * mels + m] = f[m * frames + t];
            }
        }
        Some(out)
    }

    /// F2: every encoder block against transformers, on the reference's own
    /// features (so the front end's error is not in it), every clip.
    fn check_encoder(model: &str, bound: f32) {
        let (Some(dir), Some(refp)) = (model_dir(model), reference(model, "ref.safetensors")) else { return };
        let w = Whisper::load(dir).unwrap();
        let st = SafeTensors::open(refp).unwrap();
        let pool = pool();
        let last = w.encoder.len() - 1;
        for i in 0.. {
            let Some(f) = features(&st, i) else { break };
            let mut worst: Vec<(String, f32)> = Vec::new();
            w.encode_traced(&f, Some(&pool), &mut |name, x| {
                // transformers records the last block after the final norm.
                let want = if name == format!("enc{last}") { None } else { get(&st, &format!("clip{i}.{name}")) };
                if let Some((_, want)) = want {
                    let (_, rel) = max_errors(x, &want);
                    worst.push((name.to_string(), rel));
                }
            });
            let line: Vec<String> = worst.iter().map(|(n, r)| format!("{n} {r:.2e}")).collect();
            eprintln!("whisper-{model} clip {i}: {}", line.join(", "));
            for (name, rel) in &worst {
                assert!(*rel < bound, "whisper-{model} clip {i} {name}: relative error {rel:.2e}");
            }
            assert!(worst.iter().any(|(n, _)| n == "enc_out"));
        }
    }

    #[test]
    fn whisper_tiny_encoder_matches_transformers() {
        check_encoder("tiny", 1e-3);
    }

    #[test]
    fn whisper_base_encoder_matches_transformers() {
        check_encoder("base", 1e-3);
    }

    /// Small: its checkpoint and reduced dump are host-only
    /// (`hostdata/whisper-small/`, tools/hf_dump_whisper.py's `reduced`
    /// mode), so this skips wherever they are absent.
    #[test]
    fn whisper_small_encoder_matches_transformers() {
        check_encoder("small", 1e-3);
    }

    /// F3: the decoder teacher-forced on the reference's greedy tokens:
    /// every block and the logits at every position; then greedy decoding
    /// from the features under the generation rules gives the same tokens,
    /// and with no language given the same language.
    fn check_decoder(model: &str, bound: f32) {
        let (Some(dir), Some(refp)) = (model_dir(model), reference(model, "ref.safetensors")) else { return };
        let w = Whisper::load(dir).unwrap();
        let st = SafeTensors::open(refp).unwrap();
        let pool = pool();
        let last = w.decoder.len() - 1;
        let mut speech = 0;
        for i in 0.. {
            let Some(f) = features(&st, i) else { break };
            let Some((_, ids)) = get(&st, &format!("clip{i}.ids")) else { continue };
            let ids: Vec<usize> = ids.iter().map(|&x| x as usize).collect();
            let (_, enc) = get(&st, &format!("clip{i}.enc_out")).unwrap();
            let (_, want_logits) = get(&st, &format!("clip{i}.logits")).unwrap();
            let mut s = w.decoder(&enc, Some(&pool));
            let (mut worst_layer, mut worst_logit, mut layer_taps) = (0f32, 0f32, 0);
            for (pos, &id) in ids[..ids.len() - 1].iter().enumerate() {
                let mut taps: Vec<(String, Vec<f32>)> = Vec::new();
                let logits = w.step_traced(&mut s, id, Some(&pool), &mut |name, x| taps.push((name.to_string(), x.to_vec())));
                for (name, x) in &taps {
                    let key = if *name == format!("dec{last}") {
                        continue;
                    } else if name == "dec_out" {
                        format!("dec{last}")
                    } else {
                        name.clone()
                    };
                    // A reduced dump (small) keeps only the encoder's output,
                    // the logits and the tokens.
                    let Some((_, all)) = get(&st, &format!("clip{i}.{key}")) else { continue };
                    let (_, rel) = max_errors(x, &all[pos * w.dim..(pos + 1) * w.dim]);
                    assert!(rel < bound, "whisper-{model} clip {i} pos {pos} {name}: relative error {rel:.2e}");
                    worst_layer = worst_layer.max(rel);
                    layer_taps += 1;
                }
                let (_, rel) = max_errors(&logits, &want_logits[pos * w.vocab..(pos + 1) * w.vocab]);
                assert!(rel < bound, "whisper-{model} clip {i} pos {pos}: logits relative error {rel:.2e}");
                worst_logit = worst_logit.max(rel);
            }
            let en = w.tokens.language("en").unwrap();
            let (greedy, _) = w.transcribe_window(&f, Some(en), Task::Transcribe, Some(&pool));
            assert_eq!(greedy, ids, "whisper-{model} clip {i}: greedy tokens");
            let (_, want_lang) = get(&st, &format!("clip{i}.lang")).unwrap();
            let lang = w.detect_language(&enc, Some(&pool));
            assert_eq!(lang, want_lang[0] as usize, "whisper-{model} clip {i}: detected language");
            let layers = if layer_taps > 0 { format!("layers {worst_layer:.2e}, ") } else { "no layer taps, ".into() };
            eprintln!("whisper-{model} clip {i}: {} tokens, {layers}logits {worst_logit:.2e}, language {}", ids.len(), w.tokens.language_code(lang).unwrap());
            speech += 1;
        }
        assert!(speech >= 5, "{speech} speech clips in the reference");
    }

    /// F3's text: each reference sequence's text tokens (those below
    /// `<|endoftext|>`; the rest are special) decode to the text transformers
    /// decoded (`skip_special_tokens`), through the byte-level tokenizer.
    #[test]
    fn whisper_transcripts_decode_as_hf() {
        for model in ["tiny", "base", "small"] {
            let (Some(dir), Some(t)) = (model_dir(model), reference(model, "transcripts.json")) else { continue };
            let tok = crate::tokenizer::bytelevel::Tokenizer::load(dir.join("tokenizer.json")).unwrap();
            let w = Whisper::load(&dir).unwrap();
            let j = Json::parse(&std::fs::read_to_string(t).unwrap()).unwrap();
            let mut n = 0;
            for clip in j.as_array().unwrap() {
                let Some(ids) = clip.get("ids").and_then(Json::as_array) else { continue };
                let ids: Vec<usize> = ids.iter().filter_map(Json::as_usize).filter(|&id| id < w.tokens.eot).collect();
                assert_eq!(tok.decode(&ids), clip.get("text").and_then(Json::as_str).unwrap(), "whisper-{model} {:?}", clip.get("name"));
                n += 1;
            }
            assert!(n >= 5);
        }
    }

    /// F4: each speech clip decoded with timestamps (one window) gives the
    /// reference's sequence token for token; the ~85 s clip, decoded window
    /// by window, gives its segments (tokens, start and end) and its text,
    /// with English given and with the language detected.
    fn check_timestamps(model: &str) {
        let Some(dir) = model_dir(model) else { return };
        let (Some(refp), Some(tj), Some(lj)) = (reference(model, "ref.safetensors"), reference(model, "transcripts.json"), reference(model, "long.json"))
        else {
            return;
        };
        let w = Whisper::load(&dir).unwrap();
        let tok = crate::tokenizer::bytelevel::Tokenizer::load(dir.join("tokenizer.json")).unwrap();
        let st = SafeTensors::open(refp).unwrap();
        let pool = pool();
        let en = w.tokens.language("en").unwrap();
        let clips = Json::parse(&std::fs::read_to_string(tj).unwrap()).unwrap();
        let mut n = 0;
        for (i, clip) in clips.as_array().unwrap().iter().enumerate() {
            let Some(want) = clip.get("timestamp_ids").and_then(Json::as_array) else { continue };
            let want: Vec<usize> = want.iter().filter_map(Json::as_usize).collect();
            let encoded = w.encode(&features(&st, i).unwrap(), Some(&pool));
            let prompt = w.prompt(en, Task::Transcribe, true);
            // With timestamps the reference returns the generated tokens
            // alone: no prompt, no `<|endoftext|>`.
            let (generated, ended) = w.generate(&encoded, &prompt, true, Some(&pool));
            assert!(ended, "whisper-{model} clip {i}: no <|endoftext|>");
            assert_eq!(generated, want, "whisper-{model} clip {i}: timestamped tokens");
            n += 1;
        }
        assert!(n >= 5);

        let long = Json::parse(&std::fs::read_to_string(lj).unwrap()).unwrap();
        let (_, samples) = get(&st, "long.samples").unwrap();
        for (key, language) in [("en", Some(en)), ("auto", None)] {
            let want = long.get(key).unwrap();
            let t = w.transcribe(&samples, language, Task::Transcribe, Some(&pool));
            let segs = want.get("segments").and_then(Json::as_array).unwrap();
            assert_eq!(t.segments.len(), segs.len(), "whisper-{model} long ({key}): segments");
            for (j, (ours, want)) in t.segments.iter().zip(segs).enumerate() {
                let tokens: Vec<usize> = want.get("tokens").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_usize).collect();
                assert_eq!(ours.tokens, tokens, "whisper-{model} long ({key}) segment {j}: tokens");
                let (start, end) = (want.get("start").and_then(Json::as_f64).unwrap(), want.get("end").and_then(Json::as_f64).unwrap());
                assert!(
                    (ours.start - start).abs() < 1e-6 && (ours.end - end).abs() < 1e-6,
                    "whisper-{model} long ({key}) segment {j}: {ours:?} vs {start}..{end}"
                );
            }
            let text = tok.decode(&t.text_tokens(w.tokens.eot));
            assert_eq!(text, want.get("text").and_then(Json::as_str).unwrap(), "whisper-{model} long ({key}): text");
            eprintln!(
                "whisper-{model} long ({key}): {} segments, {} s, language {}",
                t.segments.len(),
                t.segments.last().unwrap().end,
                w.tokens.language_code(t.language).unwrap()
            );
        }
    }

    #[test]
    fn whisper_tiny_timestamps_match_transformers() {
        check_timestamps("tiny");
    }

    #[test]
    fn whisper_base_timestamps_match_transformers() {
        check_timestamps("base");
    }

    #[test]
    fn whisper_small_timestamps_match_transformers() {
        check_timestamps("small");
    }

    #[test]
    fn whisper_tiny_decoder_matches_transformers() {
        check_decoder("tiny", 1e-3);
    }

    #[test]
    fn whisper_base_decoder_matches_transformers() {
        check_decoder("base", 1e-3);
    }

    #[test]
    fn whisper_small_decoder_matches_transformers() {
        check_decoder("small", 1e-3);
    }
}
