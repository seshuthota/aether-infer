//! The decoder-only transformer forward pass, one token at a time.
//!
//! For each layer the residual stream `x` (one vector of `dim` floats) goes
//! through:
//!
//! ```text
//! xb = rmsnorm(x)                          attention block
//! q, k, v = Wq·xb, Wk·xb, Wv·xb
//! rotate q, k by position (RoPE); store k, v in the KV cache
//! each head: softmax(q·K / sqrt(hs)) · V   over positions 0..=pos
//! x += Wo · (heads concatenated)
//! xb = rmsnorm(x)                          MLP block
//! x += Wdown · (silu(Wgate·xb) * (Wup·xb))
//! ```
//!
//! then `logits = Wcls · rmsnorm(x)`. The KV cache keeps every earlier
//! token's k and v, so a new token costs one pass over the weights plus a
//! read of the cache, instead of recomputing the whole prefix.

use super::config::{Activation, Config, DeltaShape, LayerKind, RopeLayout};
use super::kvcache::{KvBuf, KvCache, KvRows, with_kv};
use super::moe::{ExpertStore, Experts, route};
use crate::aligned::AlignedBuf;
use crate::format::imatrix::Imatrix;
use crate::kernels as k;
use crate::pool::{SharedOut, ThreadPool, par_chunks_mut};
use crate::weight::{Format, Weight};
use std::io;
use std::sync::Arc;

pub mod dory2;
#[cfg(feature = "hexagon")]
pub mod dory2_dsp;

/// Attention weights of one layer. Matrices are row-major `[out, in]`, in
/// any storage format; norm gains and biases are always f32.
pub struct AttentionWeights {
    pub wq: Weight,
    /// `None` in layers that read another layer's cache (Gemma 4's shared
    /// KV), which compute no K/V.
    pub wk: Option<Weight>,
    pub wv: Option<Weight>,
    pub wo: Weight,
    /// Biases added after the q / k / v projections (Qwen2 has them;
    /// Llama-style models do not).
    pub bq: Option<AlignedBuf>,
    pub bk: Option<AlignedBuf>,
    pub bv: Option<AlignedBuf>,
    /// Per-head RMSNorm gains before RoPE (LFM3).
    pub q_norm: Option<AlignedBuf>,
    pub k_norm: Option<AlignedBuf>,
    /// One sigmoid gate per query head, from the normed layer input; or
    /// one per attention output element when `config.gate_elems`
    /// (MiniCPM5).
    pub gate: Option<Weight>,
}

impl AttentionWeights {
    /// K and V, for layers that compute their own.
    pub fn kv(&self) -> Option<(&Weight, &Weight)> {
        self.wk.as_ref().zip(self.wv.as_ref())
    }
}

/// The gated short convolution of one layer.
pub struct ConvWeights {
    /// `[3·dim, dim]`: B, C and x, in that order.
    pub in_proj: Weight,
    /// `[dim, width]`: row `ch` holds the width taps of channel `ch`.
    pub conv: Weight,
    /// `[dim, dim]`.
    pub out_proj: Weight,
}

/// One Gated DeltaNet layer (Qwen3.5's linear attention), in llama.cpp's
/// tensor terms. `d = config.delta`.
pub struct DeltaNetWeights {
    /// `[conv_dim, dim]`: q, k and v of every head, in that order.
    pub qkv: Weight,
    /// `[value_dim, dim]`: the output gate z (HF `in_proj_z`).
    pub z: Weight,
    /// `[heads, dim]`: the decay input a (HF `in_proj_a`).
    pub a: Weight,
    /// `[heads, dim]`: the write strength β before its sigmoid (`in_proj_b`).
    pub b: Weight,
    /// `[conv_dim, width]`, f32: the depthwise causal conv over q/k/v.
    pub conv: Weight,
    /// `[heads]`: added to a before the softplus.
    pub dt_bias: AlignedBuf,
    /// `[heads]`: −exp(A_log), the decay rate per head.
    pub neg_a: AlignedBuf,
    /// `[v_dim]`: the gated RMSNorm's gain, shared by the heads.
    pub norm: AlignedBuf,
    /// `[dim, value_dim]`.
    pub out: Weight,
}

pub enum Mixer {
    Attention(AttentionWeights),
    Conv(ConvWeights),
    DeltaNet(DeltaNetWeights),
}

/// One layer's weights.
pub struct LayerWeights {
    pub attn_norm: AlignedBuf,
    pub mixer: Mixer,
    /// RMSNorm on the mixer output before the residual add (LFM3).
    pub post_attn_norm: Option<AlignedBuf>,
    pub ffn_norm: AlignedBuf,
    /// RMSNorm on the FFN output before the residual add (LFM3).
    pub post_ffn_norm: Option<AlignedBuf>,
    /// W1 in llama2.c: the branch that goes through SiLU.
    pub w_gate: Weight,
    /// W2: projects the MLP back to `dim`.
    pub w_down: Weight,
    /// W3: the branch multiplied by the gate.
    pub w_up: Weight,
    /// Gemma 4's per-layer embedding block, after the FFN.
    pub ple: Option<PleWeights>,
    /// The layer's output is multiplied by this (Gemma 4's
    /// `layer_output_scale`).
    pub out_scale: Option<f32>,
    /// The router of a mixture-of-experts layer (`config.is_moe`), whose
    /// routed experts are in [`Weights::experts`]; the `w_*` matrices are
    /// then its shared expert.
    pub moe: Option<Router>,
}

/// Gemma 4's per-layer embedding block of one layer: `x += post_norm(proj ·
/// (gelu(inp_gate · x) ⊙ ple[layer]))`.
pub struct PleWeights {
    /// `[ple_dim, dim]`.
    pub inp_gate: Weight,
    /// `[dim, ple_dim]`.
    pub proj: Weight,
    pub post_norm: AlignedBuf,
}

/// Gemma 4's per-layer embedding inputs, computed once per token: the
/// token's row of `table` (`[vocab, n_layers · ple_dim]`) plus a projection
/// of the scaled embedding, normed per layer.
pub struct PleTable {
    pub table: crate::weight::Rows,
    /// `[n_layers · ple_dim, dim]`.
    pub proj: Weight,
    /// `[ple_dim]`, shared by every layer's slice.
    pub proj_norm: AlignedBuf,
}

impl LayerWeights {
    pub fn attention(&self) -> Option<&AttentionWeights> {
        match &self.mixer {
            Mixer::Attention(a) => Some(a),
            _ => None,
        }
    }

    pub fn conv(&self) -> Option<&ConvWeights> {
        match &self.mixer {
            Mixer::Conv(c) => Some(c),
            _ => None,
        }
    }

    /// Every matrix of this layer, with its llama.cpp tensor name (without
    /// the `blk.N.` prefix), in a stable order.
    pub fn matrices(&self) -> Vec<(&'static str, &Weight)> {
        let mut v = vec![("ffn_gate", &self.w_gate), ("ffn_down", &self.w_down), ("ffn_up", &self.w_up)];
        match &self.mixer {
            Mixer::Attention(a) => {
                v.push(("attn_q", &a.wq));
                v.extend(a.wk.iter().map(|w| ("attn_k", w)));
                v.extend(a.wv.iter().map(|w| ("attn_v", w)));
                v.push(("attn_output", &a.wo));
                if let Some(g) = &a.gate {
                    v.push(("attn_gate", g));
                }
            }
            Mixer::Conv(c) => v.extend([("shortconv.in_proj", &c.in_proj), ("shortconv.conv", &c.conv), ("shortconv.out_proj", &c.out_proj)]),
            Mixer::DeltaNet(d) => {
                v.extend([("attn_qkv", &d.qkv), ("attn_gate", &d.z), ("ssm_alpha", &d.a), ("ssm_beta", &d.b), ("ssm_conv1d", &d.conv), ("ssm_out", &d.out)])
            }
        }
        if let Some(p) = &self.ple {
            v.extend([("inp_gate", &p.inp_gate), ("proj", &p.proj)]);
        }
        if let Some(r) = &self.moe {
            v.push(("ffn_gate_inp", &r.w));
        }
        v
    }
}

/// A mixture-of-experts layer's router (`ffn_gate_inp`, `[experts, dim]`,
/// f32: transformers runs it in f32) and its selection bias
/// (`exp_probs_b`, DeepSeek-V3's `e_score_correction_bias`).
pub struct Router {
    pub w: Weight,
    pub bias: Option<AlignedBuf>,
    /// A trained predictor of this layer's experts
    /// ([`Transformer::load_expert_predictor`]), `[experts, 2·dim]`: row `e`
    /// is `W_pred[e]` then `W_prev[e]`, applied to the previous layer's
    /// normed FFN input of this token then this layer's of the token
    /// before. Only chooses what an expert cache reads ahead.
    pub pred: Option<Weight>,
}

pub struct Weights {
    /// `[vocab, dim]`: row `t` is token `t`'s embedding.
    pub token_embedding: Weight,
    pub layers: Vec<LayerWeights>,
    pub final_norm: AlignedBuf,
    /// `[vocab, dim]`, or `None` when tied to `token_embedding`.
    pub classifier: Option<Weight>,
    /// Gemma 4's per-layer embeddings.
    pub ple: Option<PleTable>,
    /// The routed experts of a mixture-of-experts model.
    pub experts: Option<ExpertStore>,
    /// A looped model's layers (Dory2), which then has no `layers`.
    pub looped: Option<dory2::Looped>,
}

/// The matrices llama.cpp's Q4_K_M keeps in Q6_K, by llama.cpp tensor
/// name, for `n` layers of which `with_v` have an attn_v
/// (`llama_tensor_get_type`'s `use_more_bits`: attn_v counted over the
/// layers that have one, ffn_down over all of them), and the classifier
/// (the embedding when `tied`).
pub fn q4_k_m_six(n: usize, with_v: &[usize], tied: bool) -> std::collections::HashSet<String> {
    let more_bits = |i: usize, n: usize| i < n / 8 || i >= 7 * n / 8 || (i as isize - (n / 8) as isize).rem_euclid(3) == 2;
    let mut six = std::collections::HashSet::new();
    six.insert(if tied { "token_embd.weight" } else { "output.weight" }.to_string());
    for (k, &i) in with_v.iter().enumerate() {
        if more_bits(k, with_v.len()) {
            six.insert(format!("blk.{i}.attn_v.weight"));
        }
    }
    for i in (0..n).filter(|&i| more_bits(i, n)) {
        six.insert(format!("blk.{i}.ffn_down.weight"));
    }
    six
}

impl Weights {
    /// The per-layer blocks' F32 matrices (Q4_K_M's `inp_gate` / `proj`) in
    /// Q8_0, as the GPU loads them: its shaders read no F32 matrix, and Q8_0
    /// takes 29 MB where F32 takes 110. Quantized with the Q8_0 quantizer
    /// that matches llama.cpp's byte for byte; any other format is kept.
    /// `aether --ple-q8` runs the CPU path the same way, for the gate on
    /// accuracy (plans/gemma4-close.md, S4).
    pub fn ple_to_q8_0(&mut self, c: &Config) {
        for l in &mut self.layers {
            if let Some(p) = &mut l.ple {
                for (w, cols) in [(&mut p.inp_gate, c.dim), (&mut p.proj, c.ple_dim)] {
                    if let Weight::F32(_) = w {
                        let f = std::mem::replace(w, Weight::Q8_0(crate::weight::Store::Owned(Vec::new())));
                        *w = f.convert(cols, Format::Q8_0);
                    }
                }
            }
        }
    }

    /// The per-layer table's projection (`[n_layers · ple_dim, cols]`, F32
    /// in a Q4_K_M file; the loader widens BF16 to F32) in Q8_0, as the
    /// GPU's prompt product reads it: no shader takes an F32 matrix. A file
    /// already re-quantized to another format keeps it, and the projection
    /// then runs through the f32 `qx_gemm`. Separate from
    /// [`Weights::ple_to_q8_0`], which the CPU's `--ple-q8` gate and the DSP
    /// also run, because this conversion is the GPU path's alone.
    pub fn ple_table_to_q8_0(&mut self, cols: usize) {
        let Some(p) = &mut self.ple else { return };
        if let Weight::F32(_) = p.proj {
            let f = std::mem::replace(&mut p.proj, Weight::Q8_0(crate::weight::Store::Owned(Vec::new())));
            p.proj = f.convert(cols, Format::Q8_0);
        }
    }

    /// Converts every matrix (not the norms) to `format`, as llama.cpp's
    /// `llama-quantize --pure` does: the embedding/classifier included.
    /// With an importance matrix, each matrix it has an entry for is
    /// quantized with that entry (`--pure --imatrix`); llama-imatrix records
    /// none for the embedding, which is then quantized without one. An
    /// entry of the wrong length is an error, as in `llama-quantize`.
    ///
    /// [`Format::Q4_K_M`] is llama.cpp's mix rather than one format (as
    /// `llama-quantize` without `--pure`, [`crate::format::quantize::q4_k_m_types`]):
    /// Q4_K, except Q6_K for the classifier (the embedding when tied) and
    /// for attn_v and ffn_down in the first and last eighth of the layers
    /// and every third one between; rows that are not a multiple of 256
    /// fall back to Q5_0 / Q8_0.
    pub fn convert(self, c: &Config, format: Format, imatrix: Option<&Imatrix>) -> io::Result<Weights> {
        let six = if format == Format::Q4_K_M { Some(self.q4_k_m_six()?) } else { None };
        let wrong = std::cell::RefCell::new(None);
        let w = self.map_matrices(c, |w, cols, name| {
            let qw = imatrix.and_then(|im| im.get(name)).filter(|qw| {
                let ok = qw.len() == cols;
                if !ok && name != "token_embd.weight" {
                    wrong.borrow_mut().get_or_insert(format!("imatrix entry for {name} has {} values, the matrix {cols} columns", qw.len()));
                }
                ok
            });
            match &six {
                Some(six) => w.convert_k(cols, six.contains(name), qw),
                None => w.convert_weighted(cols, format, qw),
            }
        });
        match wrong.into_inner() {
            Some(msg) => Err(io::Error::new(io::ErrorKind::InvalidData, msg)),
            None => Ok(w),
        }
    }

    /// The matrices Q4_K_M keeps in Q6_K ([`q4_k_m_six`]).
    fn q4_k_m_six(&self) -> io::Result<std::collections::HashSet<String>> {
        if self.layers.iter().any(|l| matches!(l.mixer, Mixer::DeltaNet(_))) {
            // llama.cpp gives the fused attn_qkv Q5_K, which is not made here.
            return Err(io::Error::new(io::ErrorKind::Unsupported, "Q4_K_M of a model with fused attn_qkv (DeltaNet) is not supported"));
        }
        let with_v: Vec<usize> = (0..self.layers.len()).filter(|&i| self.layers[i].attention().is_some_and(|a| a.wv.is_some())).collect();
        Ok(q4_k_m_six(self.layers.len(), &with_v, self.classifier.is_none()))
    }

    /// Repacks every quantized matrix for the kernels that need it (see
    /// [`Weight::repack`]). An untied embedding table is only row-looked-up,
    /// never multiplied, so it stays in the mapped file: repacking it would
    /// turn its whole table into anonymous memory for one row per token.
    pub fn repack(self, c: &Config) -> Weights {
        let tied = self.classifier.is_none();
        self.map_matrices(c, move |w, cols, name| if name == "token_embd.weight" && !tied { w } else { w.repack(cols) })
    }

    /// Applies `f(matrix, columns, llama.cpp tensor name)` to every matrix,
    /// not the norms.
    fn map_matrices(self, c: &Config, f: impl Fn(Weight, usize, &str) -> Weight) -> Weights {
        let dim = c.dim;
        Weights {
            token_embedding: f(self.token_embedding, dim, "token_embd.weight"),
            layers: self
                .layers
                .into_iter()
                .enumerate()
                .map(|(i, l)| {
                    let g = |w, cols, name: &str| f(w, cols, &format!("blk.{i}.{name}.weight"));
                    let mixer = match l.mixer {
                        Mixer::Attention(a) => Mixer::Attention(AttentionWeights {
                            wq: g(a.wq, dim, "attn_q"),
                            wk: a.wk.map(|w| g(w, dim, "attn_k")),
                            wv: a.wv.map(|w| g(w, dim, "attn_v")),
                            wo: g(a.wo, c.q_dim(i), "attn_output"),
                            bq: a.bq,
                            bk: a.bk,
                            bv: a.bv,
                            q_norm: a.q_norm,
                            k_norm: a.k_norm,
                            gate: a.gate.map(|w| g(w, dim, "attn_gate")),
                        }),
                        // The depthwise kernel is small and stays f32.
                        Mixer::Conv(cw) => Mixer::Conv(ConvWeights {
                            in_proj: g(cw.in_proj, dim, "shortconv.in_proj"),
                            conv: cw.conv,
                            out_proj: g(cw.out_proj, dim, "shortconv.out_proj"),
                        }),
                        // The conv taps and the per-head vectors stay f32.
                        Mixer::DeltaNet(d) => Mixer::DeltaNet(DeltaNetWeights {
                            qkv: g(d.qkv, dim, "attn_qkv"),
                            z: g(d.z, dim, "attn_gate"),
                            a: g(d.a, dim, "ssm_alpha"),
                            b: g(d.b, dim, "ssm_beta"),
                            conv: d.conv,
                            dt_bias: d.dt_bias,
                            neg_a: d.neg_a,
                            norm: d.norm,
                            out: g(d.out, c.delta.value_dim(), "ssm_out"),
                        }),
                    };
                    LayerWeights {
                        attn_norm: l.attn_norm,
                        mixer,
                        post_attn_norm: l.post_attn_norm,
                        ffn_norm: l.ffn_norm,
                        post_ffn_norm: l.post_ffn_norm,
                        w_gate: g(l.w_gate, dim, "ffn_gate"),
                        w_down: g(l.w_down, c.hidden_of(i), "ffn_down"),
                        w_up: g(l.w_up, dim, "ffn_up"),
                        ple: l.ple.map(|p| PleWeights { inp_gate: g(p.inp_gate, dim, "inp_gate"), proj: g(p.proj, c.ple_dim, "proj"), post_norm: p.post_norm }),
                        out_scale: l.out_scale,
                        // The router stays f32, and the routed experts as
                        // the file has them (see `model::moe`).
                        moe: l.moe,
                    }
                })
                .collect(),
            final_norm: self.final_norm,
            classifier: self.classifier.map(|w| f(w, dim, "output.weight")),
            // The table is only looked up, never converted or repacked.
            ple: self.ple.map(|p| PleTable { table: p.table, proj: f(p.proj, dim, "per_layer_model_proj.weight"), proj_norm: p.proj_norm }),
            experts: self.experts,
            looped: self.looped.map(|l| l.map_matrices(c, &f)),
        }
    }

    /// Bytes of all matrices and norms: what one decode step streams.
    pub fn bytes(&self) -> usize {
        let norms = |l: &LayerWeights| {
            let a = l.attn_norm.len() + l.ffn_norm.len() + l.post_attn_norm.as_ref().map_or(0, |n| n.len()) + l.post_ffn_norm.as_ref().map_or(0, |n| n.len());
            let qk = l.attention().map_or(0, |a| a.q_norm.as_ref().map_or(0, |n| n.len()) + a.k_norm.as_ref().map_or(0, |n| n.len()));
            (a + qk) * 4
        };
        let mats = |l: &LayerWeights| l.matrices().iter().map(|(_, w)| w.bytes()).sum::<usize>();
        self.token_embedding.bytes()
            + self.layers.iter().map(|l| norms(l) + mats(l)).sum::<usize>()
            + self.final_norm.len() * 4
            + self.classifier.as_ref().map_or(0, Weight::bytes)
            + self.ple.as_ref().map_or(0, |p| p.proj.bytes())
            + self.looped.as_ref().map_or(0, dory2::Looped::bytes)
    }

    /// The storage format of the first matrix, for the CLI's load line.
    pub fn format_name(&self) -> &'static str {
        if let Some(l) = &self.looped {
            return l.format_name();
        }
        self.layers.iter().flat_map(|l| l.matrices()).next().map_or_else(|| self.token_embedding.format_name(), |(_, w)| w.format_name())
    }
}

/// Where a layer's cache holds each position: a sliding layer's is a ring
/// of `cap` rows, position p at row `p % cap` (a full layer's never wraps).
/// Attention reads it in place; the kernels take a row per position, so
/// the wrap costs them nothing.
#[derive(Clone, Copy)]
struct Ring {
    cap: usize,
    /// The position at row 0 of the lap that holds the newest one.
    lap: usize,
}

impl Ring {
    /// For reading the last `cap` positions up to `last`.
    fn new(cap: usize, last: usize) -> Ring {
        Ring { cap, lap: last - last % cap }
    }

    #[inline(always)]
    fn row(&self, p: usize) -> usize {
        if p >= self.lap { p - self.lap } else { p + self.cap - self.lap }
    }
}

/// All query heads of one token (decode): `out[h] = attention(q[h], cache,
/// pos)`. Past [`ATTN_CHUNK`] positions it is computed in chunks
/// ([`attention_chunked`]) for the head sizes with a kernel of their own
/// (48, 64, 128) in a full layer, and for the wide heads (256 and up:
/// Gemma) in any layer; otherwise whole ([`attention_whole`]).
#[allow(clippy::too_many_arguments)]
fn attention<S: KvRows>(
    pool: Option<&ThreadPool>,
    c: &Config,
    layer: usize,
    out: &mut [f32],
    q: &[f32],
    kc: S,
    vc: S,
    scores: &mut [f32],
    pos: usize,
    ring: Ring,
) {
    #[cfg(target_arch = "aarch64")]
    {
        let hs = c.head_dim_of(layer);
        let chunked = if hs >= 256 { !k::decode_off("wide-heads") } else { c.window(layer).is_none() && (hs == 64 || hs == 48 || hs == 128) };
        if chunked && pos + 1 > ATTN_CHUNK {
            return attention_chunked(pool, c, layer, out, q, kc, vc, pos, ring);
        }
    }
    attention_whole(pool, c, layer, out, q, kc, vc, scores, pos, ring)
}

/// [`attention`] with every head over the whole context in one piece (no
/// chunks): the same result, bit for bit, as prefill's grouped attention,
/// so prefill on one thread (which goes token by token) uses this. Heads
/// are independent (each writes its own slice of `out` and its own row of
/// `scores`), so with a pool they run in parallel, one thread per head at a
/// time.
#[allow(clippy::too_many_arguments)]
fn attention_whole<S: KvRows>(
    pool: Option<&ThreadPool>,
    c: &Config,
    layer: usize,
    out: &mut [f32],
    q: &[f32],
    kc: S,
    vc: S,
    scores: &mut [f32],
    pos: usize,
    ring: Ring,
) {
    let (hs, kv_dim, group, seq) = (c.head_dim_of(layer), c.kv_dim_of(layer), c.kv_group(), c.seq_len);
    let window = c.window(layer).unwrap_or(usize::MAX);
    let head = |h: usize, out_h: &mut [f32], scores_h: &mut [f32]| {
        let kv_off = (h / group) * hs; // which K/V head this query head reads
        let keys = |t: usize| kc.row(ring.row(t) * kv_dim + kv_off, hs);
        let values = |t: usize| vc.row(ring.row(t) * kv_dim + kv_off, hs);
        k::attention_head_window(out_h, &q[h * hs..(h + 1) * hs], keys, values, pos, window, scores_h);
    };
    match pool.filter(|p| p.threads() > 1) {
        None => {
            for (h, (o, sc)) in out.chunks_exact_mut(hs).zip(scores.chunks_exact_mut(seq)).enumerate() {
                head(h, o, sc);
            }
        }
        Some(p) => {
            assert!(out.len() >= c.n_heads * hs && scores.len() >= c.n_heads * seq);
            let (o, sc) = (SharedOut(out.as_mut_ptr()), SharedOut(scores.as_mut_ptr()));
            p.for_blocks(c.n_heads, 1, &|r| {
                for h in r {
                    // SAFETY: head h is handed to exactly one thread, and its
                    // output slice and score row are disjoint from every other
                    // head's (both lengths checked above).
                    let (oh, sh) =
                        unsafe { (std::slice::from_raw_parts_mut(o.ptr().add(h * hs), hs), std::slice::from_raw_parts_mut(sc.ptr().add(h * seq), seq)) };
                    head(h, oh, sh);
                }
            });
        }
    }
}

/// Positions per part of [`attention_chunked`].
#[cfg(target_arch = "aarch64")]
const ATTN_CHUNK: usize = 64;

/// [`attention`] past [`ATTN_CHUNK`] positions (flash-decoding): the work
/// items are (K/V head, chunk of 64 positions), so the threads share
/// `n_kv_heads · chunks` equal items instead of `n_heads` whole heads (14 on
/// 6 threads left some idle), and each item runs all the query heads of its
/// K/V head over its chunk ([`k::neon::attention_group_part`]: each key and
/// value row is loaded once for all of them). The parts of each head are
/// then merged in context order ([`k::neon::merge_parts`]); the chunks
/// depend only on `pos` (in a sliding layer they start at the window's
/// first position), so the result does not depend on the threads.
///
/// With few K/V heads the chunks alone are too few to share evenly (Gemma
/// has one K/V head: 8 items at 512 positions, on 6 threads), so an item of
/// wide heads takes only some of its K/V head's queries. A head's part does
/// not depend on the others in its item, so this changes no result either.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn attention_chunked<S: KvRows>(pool: Option<&ThreadPool>, c: &Config, layer: usize, out: &mut [f32], q: &[f32], kc: S, vc: S, pos: usize, ring: Ring) {
    let (hs, kv_dim) = (c.head_dim_of(layer), c.kv_dim_of(layer));
    let first = (pos + 1).saturating_sub(c.window(layer).unwrap_or(usize::MAX));
    let n = pos + 1 - first;
    let nc = n.div_ceil(ATTN_CHUNK);
    // Query groups: each K/V head's queries, halved until there are four
    // items a thread (wide heads only; the others' kernels want the group).
    let (mut g, mut per_kv) = (c.kv_group(), 1);
    let threads = pool.map_or(1, |p| p.threads());
    while hs >= 256 && threads > 1 && g.is_multiple_of(2) && c.n_kv_heads * per_kv * nc < 4 * threads {
        (g, per_kv) = (g / 2, per_kv * 2);
    }
    let gh = g * hs;
    let groups = c.n_kv_heads * per_kv;
    let items = groups * nc;
    // Per item: g·hs of unnormalised output, then 2g of (max, sum).
    let per = gh + 2 * g;
    // The parts buffer is the calling thread's, kept between calls: decode
    // runs this for every layer of every token.
    thread_local!(static PARTS: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) });
    PARTS.with_borrow_mut(|parts| {
        parts.clear();
        parts.resize(items * per, 0.0);
        let item = |i: usize, part: &mut [f32]| {
            let (grp, ch) = (i / nc, i % nc);
            let (t0, len) = (first + ch * ATTN_CHUNK, ATTN_CHUNK.min(n - ch * ATTN_CHUNK));
            let off = grp / per_kv * hs;
            let keys = |t: usize| kc.row(ring.row(t0 + t) * kv_dim + off, hs);
            let values = |t: usize| vc.row(ring.row(t0 + t) * kv_dim + off, hs);
            let mut scores = [0.0f32; 8 * ATTN_CHUNK];
            let mut big;
            let scores: &mut [f32] = if g * ATTN_CHUNK <= scores.len() {
                &mut scores[..]
            } else {
                big = vec![0.0f32; g * ATTN_CHUNK];
                &mut big[..]
            };
            k::neon::attention_group_part(part, &q[grp * gh..(grp + 1) * gh], hs, keys, values, len, scores);
        };
        par_chunks_mut(pool, parts, per, &item);
        let parts = &parts[..];
        for grp in 0..groups {
            for h in 0..g {
                let o = (grp * g + h) * hs;
                k::neon::merge_parts_with(&mut out[o..o + hs], nc, |ch| {
                    let p = &parts[(grp * nc + ch) * per..(grp * nc + ch + 1) * per];
                    (&p[h * hs..(h + 1) * hs], p[gh + 2 * h], p[gh + 2 * h + 1])
                });
            }
        }
    });
}

/// Rows up to which [`attention_batch`] takes [`attention_rows_chunked`]
/// (a duplex step is 2 or 3; a speculative check up to `MAX_DRAFT + 1`).
#[cfg(target_arch = "aarch64")]
const ATTN_FEW_ROWS: usize = 8;

/// [`attention_chunked`] for a few rows at positions `start..start + t` (a
/// duplex step, a speculative check). [`attention_batch`] hands each
/// (row, K/V head) to one thread over the whole context: at two rows and
/// four K/V heads that is 8 long items, and both rows read every key and
/// value. Here the items are (K/V head, chunk of [`ATTN_CHUNK`]) over the
/// chunks every row sees whole, each computing all `t · g` query heads of
/// its K/V head ([`k::neon::attention_group_part`] loads each key and value
/// row once for all of them); each row's last, partial chunks are items of
/// their own. Every row is then merged in context order exactly as
/// [`attention_chunked`] merges its one row, from the same chunks, and a
/// head's part does not depend on the others in its item: each row equals
/// the decode step at its position, bit for bit.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn attention_rows_chunked<S: KvRows>(pool: Option<&ThreadPool>, c: &Config, layer: usize, out: &mut [f32], q: &[f32], kc: S, vc: S, start: usize, t: usize) {
    let (hs, kv_dim, g, nh, nkv) = (c.head_dim_of(layer), c.kv_dim_of(layer), c.kv_group(), c.n_heads, c.n_kv_heads);
    let qd = nh * hs;
    assert!(t >= 1 && q.len() >= t * qd && out.len() >= t * qd);
    // Chunks every row sees whole: the first row sees start + 1 positions.
    let full = (start + 1) / ATTN_CHUNK;
    // Row i sees n_i = start + i + 1 positions in chunks 0..ceil(n_i / 64);
    // its chunks from `full` on are its own (tail) items.
    let n_of = |i: usize| start + i + 1;
    let tails = |i: usize| n_of(i).div_ceil(ATTN_CHUNK) - full;
    let tail_base: Vec<usize> = (0..t).scan(0, |acc, i| Some(std::mem::replace(acc, *acc + tails(i)))).collect();
    let n_tail: usize = (0..t).map(tails).sum();
    let (shared_items, items) = (nkv * full, nkv * (full + n_tail));
    // A slot holds the widest item: t·g heads of hs, then 2 floats a head.
    let tg = t * g;
    let per = tg * hs + 2 * tg;
    thread_local!(static BUFS: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) });
    BUFS.with_borrow_mut(|(parts, qs)| {
        // Each K/V head's queries for all rows, one after another (row-major
        // over (row, head in group)), as the shared items read them.
        qs.clear();
        qs.resize(nkv * tg * hs, 0.0);
        for kvh in 0..nkv {
            for i in 0..t {
                let src = &q[i * qd + kvh * g * hs..i * qd + (kvh + 1) * g * hs];
                qs[(kvh * tg + i * g) * hs..(kvh * tg + (i + 1) * g) * hs].copy_from_slice(src);
            }
        }
        parts.clear();
        parts.resize(items * per, 0.0);
        let qs = &qs[..];
        let item = |j: usize, slot: &mut [f32]| {
            // Shared items first: (kvh, chunk) for chunk < full, all t·g heads.
            // Then tail items: (row, kvh, k-th tail chunk), the row's g heads.
            let (kvh, t0, len, qh) = if j < shared_items {
                let (kvh, ch) = (j / full, j % full);
                (kvh, ch * ATTN_CHUNK, ATTN_CHUNK, &qs[kvh * tg * hs..(kvh + 1) * tg * hs])
            } else {
                let r = j - shared_items;
                let (kvh, r) = (r / n_tail, r % n_tail);
                let i = tail_base.iter().rposition(|&b| b <= r).expect("a tail item belongs to a row");
                let ch = full + (r - tail_base[i]);
                let t0 = ch * ATTN_CHUNK;
                let len = ATTN_CHUNK.min(n_of(i) - t0);
                (kvh, t0, len, &q[i * qd + kvh * g * hs..i * qd + (kvh + 1) * g * hs])
            };
            let heads = qh.len() / hs;
            let off = kvh * hs;
            let keys = |p: usize| kc.row((t0 + p) * kv_dim + off, hs);
            let values = |p: usize| vc.row((t0 + p) * kv_dim + off, hs);
            let mut scores = [0.0f32; 16 * ATTN_CHUNK];
            let mut big;
            let scores: &mut [f32] = if heads * ATTN_CHUNK <= scores.len() {
                &mut scores[..]
            } else {
                big = vec![0.0f32; heads * ATTN_CHUNK];
                &mut big[..]
            };
            k::neon::attention_group_part(&mut slot[..heads * hs + 2 * heads], qh, hs, keys, values, len, scores);
        };
        par_chunks_mut(pool, parts, per, &item);
        let parts = &parts[..];
        for i in 0..t {
            let nc = full + tails(i);
            for kvh in 0..nkv {
                for h in 0..g {
                    let o = i * qd + (kvh * g + h) * hs;
                    k::neon::merge_parts_with(&mut out[o..o + hs], nc, |ch| {
                        if ch < full {
                            // Shared item (kvh, ch): this row's head is i·g + h of t·g.
                            let p = &parts[(kvh * full + ch) * per..(kvh * full + ch + 1) * per];
                            let x = i * g + h;
                            (&p[x * hs..(x + 1) * hs], p[tg * hs + 2 * x], p[tg * hs + 2 * x + 1])
                        } else {
                            // Tail item (i, kvh, ch - full): head h of g.
                            let j = shared_items + kvh * n_tail + tail_base[i] + (ch - full);
                            let p = &parts[j * per..(j + 1) * per];
                            (&p[h * hs..(h + 1) * hs], p[g * hs + 2 * h], p[g * hs + 2 * h + 1])
                        }
                    });
                }
            }
        }
    });
}

/// [`attention`] for `t` tokens at positions `start..start + t` (prefill):
/// every (token, K/V head) pair is independent, so with a pool all `t ·
/// n_kv_heads` of them are handed out in one call, rather than one call
/// per token with only a few items to share (which leaves threads waiting
/// at the end of each of those calls). An item is all the query heads that
/// read one K/V head ([`k::attention_group`]), so each cached key and value
/// is loaded once per token rather than once per query head. Items go out
/// longest first (the last token sees the most positions), so the cheap
/// ones fill in at the end. Each block of items has its own scores buffer;
/// every head's result is computed exactly as in [`attention`].
#[allow(clippy::too_many_arguments)]
fn attention_batch<S: KvRows>(
    pool: Option<&ThreadPool>,
    c: &Config,
    layer: usize,
    out: &mut [f32],
    q: &[f32],
    kc: S,
    vc: S,
    scores: &mut [f32],
    start: usize,
    t: usize,
    ring: Ring,
) {
    #[cfg(target_arch = "aarch64")]
    {
        // A few rows deep in a full layer, or in a sliding one whose whole
        // context is still inside the window: chunked, as decode is there.
        // Past the window the rows see different starts, and the general
        // path below handles them.
        let whole = c.window(layer).is_none_or(|w| start + t <= w);
        if whole && t <= ATTN_FEW_ROWS && start + 1 > ATTN_CHUNK {
            return attention_rows_chunked(pool, c, layer, out, q, kc, vc, start, t);
        }
    }
    let window = c.window(layer).unwrap_or(usize::MAX);
    let Some(p) = pool.filter(|p| p.threads() > 1 && t > 1) else {
        for i in 0..t {
            let dim = c.q_dim(layer);
            attention_whole(pool, c, layer, &mut out[i * dim..(i + 1) * dim], &q[i * dim..(i + 1) * dim], kc, vc, scores, start + i, ring);
        }
        return;
    };
    let (hs, kv_dim, group, nh) = (c.head_dim_of(layer), c.kv_dim_of(layer), c.kv_group(), c.n_heads);
    let nkv = nh / group;
    assert!(out.len() >= t * nh * hs && q.len() >= t * nh * hs);
    let o = SharedOut(out.as_mut_ptr());
    let items = t * nkv;
    p.for_blocks(items, crate::pool::block_size(items, p.threads(), 1), &|r| {
        let mut sc = vec![0.0; group * window.min(start + t)];
        for j in r {
            // Item j: token t-1-j/nkv (longest first), K/V head j%nkv and
            // the `group` query heads that read it (consecutive in q).
            let (i, kvh) = (t - 1 - j / nkv, j % nkv);
            let kv_off = kvh * hs;
            let keys = |p: usize| kc.row(ring.row(p) * kv_dim + kv_off, hs);
            let values = |p: usize| vc.row(ring.row(p) * kv_dim + kv_off, hs);
            let h0 = (i * nh + kvh * group) * hs;
            let qg = &q[h0..h0 + group * hs];
            // SAFETY: item (i, kvh) is handed to exactly one thread, and its
            // slice of `out` is disjoint from every other item's (length
            // checked above).
            let og = unsafe { std::slice::from_raw_parts_mut(o.ptr().add(h0), group * hs) };
            k::attention_group_window(og, qg, hs, keys, values, start + i, window, &mut sc);
        }
    });
}

/// One token through a gated short convolution: `in_proj` → split B, C, x →
/// `u = B ⊙ x` → causal depthwise conv with the 6 saved rows → `C ⊙ y` →
/// `out_proj`. Writes the mixer output to `s.xb2`.
fn conv_token(pool: Option<&ThreadPool>, c: &Config, s: &mut State, l: usize, cw: &ConvWeights, width: usize, pos: usize) {
    let dim = c.dim;
    assert!((1..=7).contains(&width));
    k::linear_on(pool, &mut s.conv[..3 * dim], &s.xb, &cw.in_proj);
    let (b, rest) = s.conv[..3 * dim].split_at_mut(dim);
    let (cc, x) = rest.split_at_mut(dim);
    for i in 0..dim {
        s.xb[i] = b[i] * x[i];
    }
    let w = match &cw.conv {
        Weight::F32(f) => &f[..],
        _ => panic!("the short-conv kernel must be f32"),
    };
    let state = &mut s.conv_state[s.conv_off[l]..s.conv_off[l] + 6 * dim];
    k::short_conv_step(&s.xb[..dim], w, state, dim, width, &mut s.q[..dim]);
    let base = s.conv_off[l] * (MAX_DRAFT + 1);
    let slot = base + (pos % (MAX_DRAFT + 1)) * 6 * dim;
    s.conv_snap[slot..slot + 6 * dim].copy_from_slice(state);
    for ch in 0..dim {
        s.xb2[ch] = cc[ch] * s.q[ch];
    }
    k::linear_on(pool, &mut s.xb, &s.xb2, &cw.out_proj);
    s.xb2.copy_from_slice(&s.xb);
}

/// [`conv_token`] for `t` tokens; the conv state is advanced token by token.
#[allow(clippy::too_many_arguments)]
fn conv_batch(pool: Option<&ThreadPool>, c: &Config, s: &mut State, b: &mut Batch, l: usize, cw: &ConvWeights, width: usize, start: usize, t: usize) {
    let dim = c.dim;
    assert!((1..=7).contains(&width));
    k::linear_batch_on(pool, &mut b.conv[..t * 3 * dim], &b.xb[..t * dim], &cw.in_proj, t);
    let w = match &cw.conv {
        Weight::F32(f) => &f[..],
        _ => panic!("the short-conv kernel must be f32"),
    };
    let state = &mut s.conv_state[s.conv_off[l]..s.conv_off[l] + 6 * dim];
    for i in 0..t {
        let bcx = &b.conv[i * 3 * dim..(i + 1) * 3 * dim];
        let (bb, rest) = bcx.split_at(dim);
        let (_cc, xx) = rest.split_at(dim);
        for ch in 0..dim {
            b.hb2[i * dim + ch] = bb[ch] * xx[ch];
        }
    }
    if t <= MAX_DRAFT {
        let off = s.conv_off[l];
        let base = off * (MAX_DRAFT + 1);
        for i in 0..t {
            let state = &mut s.conv_state[off..off + 6 * dim];
            k::short_conv_step(&b.hb2[i * dim..(i + 1) * dim], w, state, dim, width, &mut b.q[i * dim..(i + 1) * dim]);
            let slot = base + ((start + i) % (MAX_DRAFT + 1)) * 6 * dim;
            s.conv_snap[slot..slot + 6 * dim].copy_from_slice(state);
        }
    } else {
        k::short_conv_rows(&b.hb2[..t * dim], w, state, dim, width, &mut b.q[..t * dim], t);
    }
    for i in 0..t {
        let bcx = &b.conv[i * 3 * dim..(i + 1) * 3 * dim];
        let (_, rest) = bcx.split_at(dim);
        let (cc, _) = rest.split_at(dim);
        for ch in 0..dim {
            b.xb2[i * dim + ch] = cc[ch] * b.q[i * dim + ch];
        }
    }
    k::linear_batch_on(pool, &mut b.xb[..t * dim], &b.xb2[..t * dim], &cw.out_proj, t);
    b.xb2[..t * dim].copy_from_slice(&b.xb[..t * dim]);
}

/// The decay and write strength of one token's heads, in place: `a` becomes
/// `g = −exp(A_log) · softplus(a + dt_bias)` (the state is multiplied by
/// `e^g`) and `b` becomes `β = sigmoid(b)`. Softplus as torch's: `x` itself
/// above 20.
fn delta_gates(dw: &DeltaNetWeights, a: &mut [f32], b: &mut [f32]) {
    for h in 0..a.len() {
        let x = a[h] + dw.dt_bias[h];
        let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
        a[h] = dw.neg_a[h] * sp;
        b[h] = 1.0 / (1.0 + (-b[h]).exp());
    }
}

/// One head of one token through the gated delta rule: q and k of this
/// head are copied out of the conv output, L2-normalized (q also scaled by
/// 1/√k_dim), and the head's state is advanced; `out` gets `Sᵀq`.
#[allow(clippy::too_many_arguments)]
fn delta_head(c: &Config, h: usize, qkv: &[f32], g: f32, beta: f32, state: &mut [f32], out: &mut [f32]) {
    let d = c.delta;
    let (kd, vd, nh) = (d.k_dim, d.v_dim, d.heads);
    let kh = h % nh;
    let mut q = [0f32; 256];
    let mut kk = [0f32; 256];
    let (q, kk) = (&mut q[..kd], &mut kk[..kd]);
    q.copy_from_slice(&qkv[kh * kd..(kh + 1) * kd]);
    kk.copy_from_slice(&qkv[nh * kd + kh * kd..nh * kd + (kh + 1) * kd]);
    let v = &qkv[2 * nh * kd + h * vd..2 * nh * kd + (h + 1) * vd];
    k::l2norm_inplace(q, 1e-6);
    k::l2norm_inplace(kk, 1e-6);
    k::scale_inplace(q, 1.0 / (kd as f32).sqrt());
    k::delta_rule_step(state, q, kk, v, g.exp(), beta, out);
}

/// A DeltaNet output's v heads are tiled (`k head` fastest, then the repeat);
/// a folded `ssm_out` whose metadata says `gdn_v_grouped` was folded with the
/// grouped order (`repeat` fastest), so permute before its transform.
fn permute_gdn_v(src: &[f32], dst: &mut [f32], d: DeltaShape) {
    let rep = d.v_heads / d.heads;
    for v in 0..d.v_heads {
        let (k, r) = (v % d.heads, v / d.heads);
        let to = (k * rep + r) * d.v_dim;
        dst[to..to + d.v_dim].copy_from_slice(&src[v * d.v_dim..(v + 1) * d.v_dim]);
    }
}

/// The gated RMSNorm of one token's DeltaNet output, per head:
/// `rmsnorm(o_h) · w · silu(z_h)`.
fn delta_norm(c: &Config, dw: &DeltaNetWeights, o: &mut [f32], z: &[f32]) {
    let vd = c.delta.v_dim;
    for (oh, zh) in o.chunks_exact_mut(vd).zip(z.chunks_exact(vd)) {
        k::rmsnorm_inplace(oh, &dw.norm, c.norm_eps);
        for (v, &g) in oh.iter_mut().zip(zh) {
            *v *= g / (1.0 + (-g).exp());
        }
    }
}

/// One token through a Gated DeltaNet layer (Qwen3.5's linear attention):
/// q/k/v, z, a, b from the normed input; a causal conv of `width` taps and
/// SiLU over q/k/v; per head the gated delta rule on a fixed `[k_dim,
/// v_dim]` state; the gated RMSNorm; `out`. Writes the mixer output to
/// `s.xb2`.
#[allow(clippy::too_many_arguments)]
fn delta_token<O: Observer>(pool: Option<&ThreadPool>, c: &Config, s: &mut State, l: usize, dw: &DeltaNetWeights, width: usize, pos: usize, obs: &mut O) {
    let d = c.delta;
    let (cd, vdim, nh) = (d.conv_dim(), d.value_dim(), d.v_heads);
    if let Some(h) = &c.hadamard {
        // qkv and z are folded; the F32 alpha/beta read the primal input.
        h.transform_into(&s.xb[..c.dim], &mut s.xh[..c.dim]);
        k::linear_many_on(pool, &mut [&mut s.dqkv[..cd], &mut s.dz[..vdim]], &s.xh[..c.dim], &[&dw.qkv, &dw.z]);
        k::linear_many_on(pool, &mut [&mut s.da[..nh], &mut s.db[..nh]], &s.xb[..c.dim], &[&dw.a, &dw.b]);
    } else {
        let outs: &mut [&mut [f32]] = &mut [&mut s.dqkv[..cd], &mut s.dz[..vdim], &mut s.da[..nh], &mut s.db[..nh]];
        k::linear_many_on(pool, outs, &s.xb[..c.dim], &[&dw.qkv, &dw.z, &dw.a, &dw.b]);
    }
    let w = match &dw.conv {
        Weight::F32(f) => &f[..],
        _ => panic!("the DeltaNet conv kernel must be f32"),
    };
    let (co, so) = (s.dconv_off[l], s.delta_off[l]);
    k::causal_conv_step(&s.dqkv[..cd], w, &mut s.delta_conv[co..co + (width - 1) * cd], cd, width, &mut s.dmix[..cd]);
    k::silu_inplace(&mut s.dmix[..cd]);
    delta_gates(dw, &mut s.da[..nh], &mut s.db[..nh]);
    obs.tap("delta_qkv", Some(l), pos, &s.dmix[..cd]);
    obs.tap("delta_g", Some(l), pos, &s.da[..nh]);
    obs.tap("delta_beta", Some(l), pos, &s.db[..nh]);
    let state = &mut s.delta_state[so..so + d.state_len()];
    for (h, st) in state.chunks_exact_mut(d.k_dim * d.v_dim).enumerate() {
        delta_head(c, h, &s.dmix[..cd], s.da[h], s.db[h], st, &mut s.dout[h * d.v_dim..(h + 1) * d.v_dim]);
    }
    obs.tap("delta_core", Some(l), pos, &s.dout[..vdim]);
    delta_norm(c, dw, &mut s.dout[..vdim], &s.dz[..vdim]);
    if let Some(h) = &c.hadamard {
        if h.gdn_v_grouped && d.v_heads != d.heads {
            permute_gdn_v(&s.dout[..vdim], &mut s.xh[..vdim], d);
            h.transform(&mut s.xh[..vdim]);
        } else {
            h.transform_into(&s.dout[..vdim], &mut s.xh[..vdim]);
        }
        k::linear_on(pool, &mut s.xb2, &s.xh[..vdim], &dw.out);
    } else {
        k::linear_on(pool, &mut s.xb2, &s.dout[..vdim], &dw.out);
    }
}

/// [`delta_token`] for `t` tokens: the projections batched, the conv and
/// the recurrence token by token (the recurrence on all heads in parallel:
/// each head's state is its own), the norm and `out` batched.
#[allow(clippy::too_many_arguments)]
fn delta_batch<O: Observer>(
    pool: Option<&ThreadPool>,
    c: &Config,
    s: &mut State,
    b: &mut Batch,
    l: usize,
    dw: &DeltaNetWeights,
    width: usize,
    start: usize,
    t: usize,
    obs: &mut O,
) {
    let d = c.delta;
    let (cd, vdim, nh, dim) = (d.conv_dim(), d.value_dim(), d.v_heads, c.dim);
    if let Some(h) = &c.hadamard {
        for i in 0..t {
            h.transform_into(&b.xb[i * dim..(i + 1) * dim], &mut b.xh[i * dim..(i + 1) * dim]);
        }
        k::linear_many_batch_on(pool, &mut [&mut b.dqkv[..t * cd], &mut b.dz[..t * vdim]], &b.xh[..t * dim], &[&dw.qkv, &dw.z], t);
        k::linear_many_batch_on(pool, &mut [&mut b.da[..t * nh], &mut b.db[..t * nh]], &b.xb[..t * dim], &[&dw.a, &dw.b], t);
    } else {
        let outs: &mut [&mut [f32]] = &mut [&mut b.dqkv[..t * cd], &mut b.dz[..t * vdim], &mut b.da[..t * nh], &mut b.db[..t * nh]];
        k::linear_many_batch_on(pool, outs, &b.xb[..t * dim], &[&dw.qkv, &dw.z, &dw.a, &dw.b], t);
    }
    let w = match &dw.conv {
        Weight::F32(f) => &f[..],
        _ => panic!("the DeltaNet conv kernel must be f32"),
    };
    let (co, so) = (s.dconv_off[l], s.delta_off[l]);
    let cstate = &mut s.delta_conv[co..co + (width - 1) * cd];
    for i in 0..t {
        k::causal_conv_step(&b.dqkv[i * cd..(i + 1) * cd], w, cstate, cd, width, &mut b.dmix[i * cd..(i + 1) * cd]);
    }
    par_chunks_mut(pool, &mut b.dmix[..t * cd], cd, &|_, r| k::silu_inplace(r));
    for i in 0..t {
        let (a, bb) = (&mut b.da[i * nh..(i + 1) * nh], &mut b.db[i * nh..(i + 1) * nh]);
        delta_gates(dw, a, bb);
        obs.tap("delta_qkv", Some(l), start + i, &b.dmix[i * cd..(i + 1) * cd]);
        obs.tap("delta_g", Some(l), start + i, a);
        obs.tap("delta_beta", Some(l), start + i, bb);
    }
    let (mix, ga, be) = (&b.dmix, &b.da, &b.db);
    let o = SharedOut(b.dout.as_mut_ptr());
    let vd = d.v_dim;
    assert!(b.dout.len() >= t * vdim);
    par_chunks_mut(pool, &mut s.delta_state[so..so + d.state_len()], d.k_dim * vd, &|h, st| {
        for i in 0..t {
            // SAFETY: head h writes only its own v_dim slice of each token's
            // output row, and every head is handed to exactly one thread
            // (length checked above).
            let out = unsafe { std::slice::from_raw_parts_mut(o.ptr().add(i * vdim + h * vd), vd) };
            delta_head(c, h, &mix[i * cd..(i + 1) * cd], ga[i * nh + h], be[i * nh + h], st, out);
        }
    });
    for i in 0..t {
        obs.tap("delta_core", Some(l), start + i, &b.dout[i * vdim..(i + 1) * vdim]);
    }
    let z = &b.dz;
    par_chunks_mut(pool, &mut b.dout[..t * vdim], vdim, &|i, r| delta_norm(c, dw, r, &z[i * vdim..(i + 1) * vdim]));
    if let Some(h) = &c.hadamard {
        for i in 0..t {
            let (src, dst) = (&b.dout[i * vdim..(i + 1) * vdim], &mut b.xh[i * vdim..(i + 1) * vdim]);
            if h.gdn_v_grouped && d.v_heads != d.heads {
                permute_gdn_v(src, dst, d);
                h.transform(dst);
            } else {
                h.transform_into(src, dst);
            }
        }
        k::linear_batch_on(pool, &mut b.xb2[..t * dim], &b.xh[..t * vdim], &dw.out, t);
    } else {
        k::linear_batch_on(pool, &mut b.xb2[..t * dim], &b.dout[..t * vdim], &dw.out, t);
    }
}

/// Splits `t` tokens' q-and-gate rows (`wq`'s output when `config.q_gate`:
/// per head `[q_h, gate_h]`) into compact q rows at the front of `qg` and
/// the gates into `gate`, both `[t, n_heads · hs]`. In place, in order:
/// every write lands at or before what is still to be read.
fn split_q_gate(qg: &mut [f32], gate: &mut [f32], t: usize, nh: usize, hs: usize) {
    let qd = nh * hs;
    for i in 0..t {
        for h in 0..nh {
            let src = i * 2 * qd + 2 * h * hs;
            gate[i * qd + h * hs..i * qd + (h + 1) * hs].copy_from_slice(&qg[src + hs..src + 2 * hs]);
            qg.copy_within(src..src + hs, i * qd + h * hs);
        }
    }
}

/// One token's Q or K row: `+= bias` (if any), then this layer's RoPE at
/// `pos`.
fn bias_rope(c: &Config, layer: usize, v: &mut [f32], bias: Option<&AlignedBuf>, pos: usize) {
    add_bias(v, bias);
    let (rope, hs) = (c.rope(layer), c.head_dim_of(layer));
    match rope.layout {
        RopeLayout::AdjacentPairs => k::rope_adjacent_div(v, pos, hs, rope.theta, &rope.freqs),
        RopeLayout::Halves => k::rope_halves_pairs_div(v, pos, hs, rope.theta, rope.pairs, &rope.freqs),
        RopeLayout::HalvesPrefix => {
            let rd = 2 * rope.pairs;
            for head in v.chunks_exact_mut(hs) {
                k::rope_halves(&mut head[..rd], pos, rd, rope.theta);
            }
        }
    }
}

/// A prompt's image tokens for a batched pass ([`Transformer::forward_batch_rows_mm`]).
pub struct Multimodal<'a> {
    /// Each token's (t, h, w) position: `(p, p, p)` for text, the image's
    /// start plus the patch row and column for an image token. Empty: plain
    /// RoPE at each token's own position (inputs given as embeddings only,
    /// [`Transformer::forward_batch_embeds`]).
    pub pos: &'a [[usize; 3]],
    /// Runs of tokens whose embeddings are given: the first token and the
    /// rows, `[n, dim]`.
    pub embeds: &'a [(usize, &'a [f32])],
}

impl Multimodal<'_> {
    fn embedding(&self, token: usize, dim: usize) -> Option<&[f32]> {
        self.embeds.iter().find_map(|&(first, e)| {
            let n = e.len() / dim;
            (first..first + n).contains(&token).then(|| &e[(token - first) * dim..(token - first + 1) * dim])
        })
    }
}

/// Token `i`'s RoPE: plain at position `i`, or at its (t, h, w) position
/// with multimodal sections when the pass has image positions.
fn rope_at(c: &Config, layer: usize, v: &mut [f32], i: usize, mm: Option<&Multimodal>) {
    match mm {
        Some(m) if !m.pos.is_empty() => rope_mm(c, layer, v, m.pos[i]),
        _ => bias_rope(c, layer, v, None, i),
    }
}

/// Multimodal RoPE (Qwen3.5): the halves-prefix rotation with pair `j`
/// turning by the time, height or width position its interleaved section
/// gives it ([`Config::mrope`]). With `t = h = w` this is [`bias_rope`].
fn rope_mm(c: &Config, layer: usize, v: &mut [f32], p: [usize; 3]) {
    let (rope, hs) = (c.rope(layer), c.head_dim_of(layer));
    assert!(matches!(rope.layout, RopeLayout::HalvesPrefix), "multimodal RoPE is the halves-prefix layout");
    let (half, rd) = (rope.pairs, 2 * rope.pairs);
    let [_, sh, sw] = c.mrope;
    let rot: Vec<(f32, f32)> = (0..half)
        .map(|j| {
            let axis = if j % 3 == 1 && j < 3 * sh {
                1
            } else if j % 3 == 2 && j < 3 * sw {
                2
            } else {
                0
            };
            let freq = 1.0 / rope.theta.powf((2 * j) as f32 / rd as f32) / rope.div(j);
            let a = p[axis] as f32 * freq;
            (a.sin(), a.cos())
        })
        .collect();
    for head in v.chunks_exact_mut(hs) {
        for (j, &(sin, cos)) in rot.iter().enumerate() {
            let (a, b) = (head[j], head[j + half]);
            head[j] = a * cos - b * sin;
            head[j + half] = a * sin + b * cos;
        }
    }
}

/// `x += bias` when the layer has one.
fn add_bias(x: &mut [f32], bias: Option<&AlignedBuf>) {
    if let Some(b) = bias {
        k::add_inplace(x, b);
    }
}

/// The MLP's `gate = act(gate) · up`.
fn activate(c: &Config, gate: &mut [f32], up: &[f32]) {
    match c.activation {
        Activation::SwiGlu => k::swiglu(gate, up),
        Activation::GeluTanh => k::gelu_tanh(gate, up),
    }
}

/// One token's mixture-of-experts FFN (plans/minicpm5-moe.md): `s.xb`
/// holds the normed input and gets the output, the routed experts' outputs
/// weighted by the router, summed in its order, plus the shared expert's.
/// With an expert cache the next MoE layer's likely experts are read while
/// this layer computes ([`read_ahead`]).
fn moe_token(pool: Option<&ThreadPool>, c: &Config, w: &Weights, s: &mut State, l: usize, lw: &LayerWeights, r: &Router) {
    let m = c.moe.expect("a router comes with a MoE config");
    let dim = c.dim;
    let store = w.experts.as_ref().expect("a MoE model has its experts");
    k::linear_on(pool, &mut s.moe_logits, &s.xb[..dim], &r.w);
    let sp_ = crate::pool::profile::span("route");
    route(&m, &mut s.moe_logits, r.bias.as_deref(), &mut s.moe_ids, &mut s.moe_w);
    drop(sp_);
    // Opt-in approximation: the lowest-weighted experts that missed are
    // left out (moved past `n`).
    let mut n = m.used;
    let sp = super::moe::skip_policy();
    if sp.most > 0 && store.streaming() {
        let total: f32 = s.moe_w[..m.used].iter().sum();
        let mut by_weight: Vec<usize> = (0..m.used).collect();
        by_weight.sort_by(|&a, &b| s.moe_w[a].total_cmp(&s.moe_w[b]).then(a.cmp(&b)));
        let drop: Vec<usize> =
            by_weight.into_iter().take(sp.most).filter(|&i| sp.share.is_none_or(|t| s.moe_w[i] < t * total) && !store.cached(l, s.moe_ids[i])).collect();
        if !drop.is_empty() {
            let keep: Vec<usize> = (0..m.used).filter(|i| !drop.contains(i)).collect();
            let (ids, w): (Vec<usize>, Vec<f32>) = keep.iter().map(|&i| (s.moe_ids[i], s.moe_w[i])).unzip();
            n = keep.len();
            s.moe_ids[..n].copy_from_slice(&ids);
            s.moe_w[..n].copy_from_slice(&w);
            if sp.renorm {
                let kept: f32 = w.iter().sum();
                for v in &mut s.moe_w[..n] {
                    *v *= total / kept;
                }
            }
            store.note_skipped(drop.len());
        }
    }
    let sp_ = crate::pool::profile::span("request");
    let mut ex = store.request(l, &s.moe_ids[..n]);
    drop(sp_);
    read_ahead(pool, c, w, s, l);
    // The next token's prediction of this layer reads this input.
    if r.pred.is_some() {
        s.moe_prev[l * dim..(l + 1) * dim].copy_from_slice(&s.xb[..dim]);
    }
    // The shared expert and every routed one already in memory first, then
    // the rest as they arrive: the reads hide behind the products. Each
    // expert's output has its own place, so the order does not change it.
    // Each batch's down projections run before the next wait: run after it
    // (in the next batch's job), they would add to the time waited for.
    let n = ex.len();
    let mut done = vec![false; n];
    let mut first = true;
    loop {
        let sp_ = crate::pool::profile::span("ready scan");
        let ready: Vec<usize> = (0..n).filter(|&i| !done[i] && ex.ready(i)).collect();
        drop(sp_);
        if first || !ready.is_empty() {
            let sp_ = crate::pool::profile::span("views");
            for &i in &ready {
                ex.wait(i);
                done[i] = true;
            }
            drop(sp_);
            moe_experts(pool, c, s, l, lw, &ex, &[], false, &ready, first);
            moe_experts(pool, c, s, l, lw, &ex, &ready, first, &[], false);
            first = false;
        }
        let pending: Vec<usize> = (0..n).filter(|&i| !done[i]).collect();
        if pending.is_empty() {
            break;
        }
        // Nothing for the workers until an expert arrives.
        if let Some(p) = pool
            && crate::pool::rest_enabled()
        {
            p.rest();
        }
        if crate::pool::profile::on() {
            let t = crate::pool::profile::now();
            ex.wait_any(&pending);
            crate::pool::profile::blocked(crate::pool::profile::now() - t);
        } else {
            ex.wait_any(&pending);
        }
    }
    let sp_ = crate::pool::profile::span("release+combine");
    drop(ex);
    let out = &mut s.xb[..dim];
    out.fill(0.0);
    for (i, &wt) in s.moe_w[..n].iter().enumerate() {
        for (o, &v) in out.iter_mut().zip(&s.moe_out[(i + 1) * dim..(i + 2) * dim]) {
            *o += wt * v;
        }
    }
    k::add_inplace(out, &s.moe_out[..dim]);
    drop(sp_);
}

/// With an expert cache, reads ahead layer `l + 1`'s likely experts while
/// layer `l`'s FFN computes (`s.xb` holds its normed input): from the
/// trained predictor if one is loaded ([`Router::pred`]), else from layer
/// `l + 1`'s router, under its own norm, on this layer's state after
/// attention (what its input will be but for this FFN's output).
fn read_ahead(pool: Option<&ThreadPool>, c: &Config, w: &Weights, s: &mut State, l: usize) {
    let (Some(m), Some(store)) = (c.moe, w.experts.as_ref()) else { return };
    let Some(nr) = w.layers.get(l + 1).and_then(|n| n.moe.as_ref()) else { return };
    if !store.streaming() || !super::moe::prefetch_enabled() {
        return;
    }
    let dim = c.dim;
    match &nr.pred {
        Some(p) => {
            s.moe_pin[..dim].copy_from_slice(&s.xb[..dim]);
            s.moe_pin[dim..].copy_from_slice(&s.moe_prev[(l + 1) * dim..(l + 2) * dim]);
            k::linear_on(pool, &mut s.moe_pl, &s.moe_pin, p);
        }
        None => {
            k::rmsnorm(&mut s.moe_xp, &s.x, &w.layers[l + 1].ffn_norm, c.norm_eps);
            k::linear_on(pool, &mut s.moe_pl, &s.moe_xp, &nr.w);
        }
    }
    let _sp = crate::pool::profile::span("read-ahead route+prefetch");
    route(&m, &mut s.moe_pl, nr.bias.as_deref(), &mut s.moe_pred, &mut s.moe_pred_w);
    // The predicted ids are best first: read ahead a prefix of them.
    let n = match super::moe::prefetch_margin() {
        Some(t) => {
            let sel = |e: usize| s.moe_pl[e] + nr.bias.as_ref().map_or(0.0, |b| b[e]);
            let last = sel(s.moe_pred[m.used - 1]);
            s.moe_pred.iter().take_while(|&&e| sel(e) >= last + t).count()
        }
        None => super::moe::prefetch_count(m.used, nr.pred.is_some()),
    };
    store.prefetch(l + 1, &s.moe_pred[..n]);
}

/// Products of [`moe_token`], as one job for the pool: the down
/// projections of the experts `down` (indices into `ex`, whose gate and up
/// were computed and activated before) and, if `shared_down`, the shared
/// expert's, into `s.moe_out` (the shared expert's first, routed expert
/// `i`'s at `i + 1`); and beside them the gate and up of the experts `up`
/// (all in memory) and, if `shared_up`, the shared expert's, which are then
/// activated. [`moe_token`] runs a batch's gate and up, then its down, each
/// before the next wait: the down of one batch beside the gate and up of the
/// next would save a job, but run after the wait for that batch (measured:
/// 3 % slower at 2 GB, plans/minicpm5-moe.md).
#[allow(clippy::too_many_arguments)]
fn moe_experts(
    pool: Option<&ThreadPool>,
    c: &Config,
    s: &mut State,
    l: usize,
    lw: &LayerWeights,
    ex: &Experts,
    down: &[usize],
    shared_down: bool,
    up: &[usize],
    shared_up: bool,
) {
    let (dim, hidden, ff) = (c.dim, c.hidden_of(l), c.moe.map_or(0, |m| m.ff));
    {
        let n = down.len() + usize::from(shared_down) + 2 * (up.len() + usize::from(shared_up));
        let mut outs: Vec<&mut [f32]> = Vec::with_capacity(n);
        let mut xs: Vec<&[f32]> = Vec::with_capacity(n);
        let mut ws: Vec<&Weight> = Vec::with_capacity(n);
        let mut os: Vec<Option<&mut [f32]>> = s.moe_out.chunks_exact_mut(dim).map(Some).collect();
        let mut hs: Vec<Option<&mut [f32]>> = s.moe_h.chunks_exact_mut(ff).map(Some).collect();
        let x = &s.xb[..dim];
        let (hb, hb2) = (&mut s.hb[..hidden], &mut s.hb2[..hidden]);
        // The shared expert's down follows its gate and up, a step later.
        assert!(!(shared_down && shared_up), "the shared expert's down after its gate and up");
        if shared_down {
            outs.push(os[0].take().expect("once"));
            xs.push(hb);
            ws.push(&lw.w_down);
        } else if shared_up {
            outs.extend([hb, hb2]);
            xs.extend([x, x]);
            ws.extend([&lw.w_gate, &lw.w_up]);
        }
        for &i in down {
            outs.push(os[i + 1].take().expect("each expert once"));
            xs.push(&*hs[2 * i].take().expect("each expert once"));
            ws.push(&ex.get(i)[2]);
        }
        for &i in up {
            let [g, u, _] = ex.get(i);
            outs.push(hs[2 * i].take().expect("each expert once"));
            outs.push(hs[2 * i + 1].take().expect("each expert once"));
            xs.extend([x, x]);
            ws.extend([g, u]);
        }
        if !outs.is_empty() {
            k::linear_each_on(pool, &mut outs, &xs, &ws);
        }
    }
    let _sp = crate::pool::profile::span("activate");
    if shared_up {
        activate(c, &mut s.hb[..hidden], &s.hb2[..hidden]);
    }
    for &i in up {
        let (g, u) = s.moe_h[2 * i * ff..(2 * i + 2) * ff].split_at_mut(ff);
        activate(c, g, u);
    }
}

/// A prompt's mixture-of-experts FFN: `b.xb` (`[t, dim]`, normed) in and
/// out. The shared expert runs as a dense FFN over all tokens; the routed
/// experts one at a time over the tokens that chose each (each expert's
/// matrices read once for the prompt), their outputs weighted and summed
/// per token in expert order. With an expert cache the experts come in
/// groups, the next group read while one computes.
#[allow(clippy::too_many_arguments)]
fn moe_batch(pool: Option<&ThreadPool>, c: &Config, w: &Weights, b: &mut Batch, l: usize, lw: &LayerWeights, r: &Router, t: usize) {
    let m = c.moe.expect("a router comes with a MoE config");
    let (dim, hidden, ff, u, ne) = (c.dim, c.hidden_of(l), m.ff, m.used, m.experts);
    let store = w.experts.as_ref().expect("a MoE model has its experts");
    // The shared expert, into xb2 (free once attention is added in).
    k::linear_many_batch_on(pool, &mut [&mut b.hb[..t * hidden], &mut b.hb2[..t * hidden]], &b.xb[..t * dim], &[&lw.w_gate, &lw.w_up], t);
    let hb2 = &b.hb2;
    par_chunks_mut(pool, &mut b.hb[..t * hidden], hidden, &|i, g| activate(c, g, &hb2[i * hidden..(i + 1) * hidden]));
    k::linear_batch_on(pool, &mut b.xb2[..t * dim], &b.hb[..t * hidden], &lw.w_down, t);
    // The routing of every token, then the tokens of each expert.
    k::linear_batch_on(pool, &mut b.moe_logits[..t * ne], &b.xb[..t * dim], &r.w, t);
    for i in 0..t {
        route(&m, &mut b.moe_logits[i * ne..(i + 1) * ne], r.bias.as_deref(), &mut b.moe_ids[i * u..(i + 1) * u], &mut b.moe_w[i * u..(i + 1) * u]);
    }
    let mut by: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
    for i in 0..t {
        for j in 0..u {
            by[b.moe_ids[i * u + j]].push((i, b.moe_w[i * u + j]));
        }
    }
    let used: Vec<usize> = (0..ne).filter(|&e| !by[e].is_empty()).collect();
    b.moe_acc[..t * dim].fill(0.0);
    // Two groups are pinned at a time (one computing, the next reading).
    let group = if store.streaming() { (store.layer_slots(l) / 2).clamp(1, used.len().max(1)) } else { used.len().max(1) };
    let groups: Vec<&[usize]> = used.chunks(group).collect();
    let mut next = groups.first().map(|g| store.request(l, g));
    for gi in 0..groups.len() {
        let mut cur = next.take().expect("requested a step ahead");
        next = groups.get(gi + 1).map(|g| store.request(l, g));
        for (j, &e) in groups[gi].iter().enumerate() {
            cur.wait(j);
            let [gw, uw, dw] = cur.get(j);
            let toks = &by[e];
            let n = toks.len();
            for (row, &(i, _)) in toks.iter().enumerate() {
                b.moe_x[row * dim..(row + 1) * dim].copy_from_slice(&b.xb[i * dim..(i + 1) * dim]);
            }
            k::linear_many_batch_on(pool, &mut [&mut b.moe_g[..n * ff], &mut b.moe_u[..n * ff]], &b.moe_x[..n * dim], &[gw, uw], n);
            let mu = &b.moe_u;
            par_chunks_mut(pool, &mut b.moe_g[..n * ff], ff, &|row, g| activate(c, g, &mu[row * ff..(row + 1) * ff]));
            k::linear_batch_on(pool, &mut b.moe_d[..n * dim], &b.moe_g[..n * ff], dw, n);
            for (row, &(i, wt)) in toks.iter().enumerate() {
                for (a, &v) in b.moe_acc[i * dim..(i + 1) * dim].iter_mut().zip(&b.moe_d[row * dim..(row + 1) * dim]) {
                    *a += wt * v;
                }
            }
        }
    }
    let (acc, xb2) = (&b.moe_acc, &b.xb2);
    par_chunks_mut(pool, &mut b.xb[..t * dim], dim, &|i, o| {
        o.copy_from_slice(&acc[i * dim..(i + 1) * dim]);
        k::add_inplace(o, &xb2[i * dim..(i + 1) * dim]);
    });
}

/// Gemma 4's per-layer inputs of one token, `[n_layers, ple_dim]`, from
/// the scaled embedding `e` (llama.cpp's `project_per_layer_inputs`):
/// `(norm(proj · e / √dim) + table[token] · √ple_dim) / √2`, the norm per
/// layer's slice with the shared gain.
pub(crate) fn ple_inputs(pool: Option<&ThreadPool>, c: &Config, p: &PleTable, token: usize, e: &[f32], out: &mut [f32]) {
    k::linear_on(pool, out, e, &p.proj);
    ple_finish(c, p, token, out);
}

/// [`ple_inputs`] after the projection `out = proj · e`.
fn ple_finish(c: &Config, p: &PleTable, token: usize, out: &mut [f32]) {
    k::scale_inplace(out, 1.0 / (c.dim as f32).sqrt());
    for slice in out.chunks_exact_mut(c.ple_dim) {
        k::rmsnorm_inplace(slice, &p.proj_norm, c.norm_eps);
    }
    let mut row = vec![0.0f32; out.len()];
    p.table.row_f32(token, &mut row);
    let s = (c.ple_dim as f32).sqrt();
    for (o, &r) in out.iter_mut().zip(&row) {
        *o = (*o + r * s) * std::f32::consts::FRAC_1_SQRT_2;
    }
}

/// Receives intermediate activations as the forward pass produces them.
/// Tests use it to compare every layer boundary against a reference dump;
/// [`NoTrace`] compiles to nothing.
pub trait Observer {
    /// `layer` is `None` outside the layer stack (embedding, final norm,
    /// logits).
    fn tap(&mut self, name: &str, layer: Option<usize>, pos: usize, data: &[f32]);
}

/// One step's input: a token, or its embedding row given directly.
enum Input<'a> {
    Token(usize),
    Embed(&'a [f32]),
}

/// The observer that ignores everything.
pub struct NoTrace;

impl Observer for NoTrace {
    #[inline(always)]
    fn tap(&mut self, _: &str, _: Option<usize>, _: usize, _: &[f32]) {}
}

/// The deepest speculative draft the conv-state snapshots cover.
pub(crate) const MAX_DRAFT: usize = 32;

/// Prefill is cut into chunks this large for hybrid models, so the sliding
/// ring only has to keep `window + chunk` positions.
const PREFILL_CHUNK: usize = 256;

/// Buffers reused by every forward call, allocated once.
struct State {
    x: AlignedBuf,      // residual stream [dim]
    xb: AlignedBuf,     // normed input [dim] / attention output [q_dim]
    xh: AlignedBuf,     // Hadamard-folded input [dim] / one projection input
    xb2: AlignedBuf,    // projection output [dim]
    hb: AlignedBuf,     // MLP gate [hidden]
    hb2: AlignedBuf,    // MLP up [hidden]
    conv: AlignedBuf,   // conv B,C,x [3·dim]
    q: AlignedBuf,      // [q_dim]
    att: AlignedBuf,    // attention scores, one row per head [n_heads, seq_len]
    gate: AlignedBuf,   // one attention gate per head [n_heads]
    logits: AlignedBuf, // [vocab]
    /// Keys of every attention layer, concatenated: layer `l` starts at
    /// float `cache_off[l]` and has `cache_rows[l]` positions of
    /// `kv_dim_of(l)` floats (none for a layer reading another's cache).
    key_cache: KvBuf,
    value_cache: KvBuf,
    cache_off: Vec<usize>,
    cache_rows: Vec<usize>,
    /// The last 6 `u` rows of every conv layer, concatenated.
    conv_state: AlignedBuf,
    conv_off: Vec<usize>,
    /// The last `MAX_DRAFT + 1` states of every conv layer, for rollback.
    conv_snap: AlignedBuf,
    /// One token's key and value in f32, before they are stored.
    k_row: AlignedBuf,
    v_row: AlignedBuf,
    /// Gemma 4: this token's per-layer embedding inputs `[n_layers,
    /// ple_dim]`, and one layer's gate `[ple_dim]`.
    ple_in: AlignedBuf,
    ple_g: AlignedBuf,
    /// Gated DeltaNet: every such layer's `[heads, k_dim, v_dim]` state and
    /// its conv's last `width − 1` q/k/v rows, concatenated, with each
    /// layer's offsets; and one token's scratch.
    delta_state: AlignedBuf,
    delta_off: Vec<usize>,
    delta_conv: AlignedBuf,
    dconv_off: Vec<usize>,
    dqkv: AlignedBuf, // [conv_dim]
    dmix: AlignedBuf, // [conv_dim] after the conv and SiLU
    dz: AlignedBuf,   // [value_dim]
    da: AlignedBuf,   // [heads]
    db: AlignedBuf,   // [heads]
    dout: AlignedBuf, // [value_dim]
    /// Mixture of experts: one token's router output `[experts]`, chosen
    /// experts and their weights `[used]`, the gate and up outputs of each
    /// `[used, 2, ff]`, the down outputs `[used + 1, dim]` (the shared
    /// expert's first); and the next layer's predicted experts, from its
    /// router on `moe_xp` `[dim]` into `moe_pl` `[experts]`.
    moe_logits: AlignedBuf,
    moe_ids: Vec<usize>,
    moe_w: Vec<f32>,
    moe_h: AlignedBuf,
    moe_out: AlignedBuf,
    moe_xp: AlignedBuf,
    moe_pl: AlignedBuf,
    moe_pred: Vec<usize>,
    moe_pred_w: Vec<f32>,
    /// For a trained expert predictor: each layer's normed FFN input of the
    /// last token `[layers, dim]`, and the predictor's input `[2·dim]`.
    moe_prev: AlignedBuf,
    moe_pin: AlignedBuf,
}

/// The mixture of experts' sizes for the buffers: (experts, used, ff), all
/// 0 for a dense model.
fn moe_dims(c: &Config) -> (usize, usize, usize) {
    c.moe.map_or((0, 0, 0), |m| (m.experts, m.used, m.ff))
}

/// Buffers for [`Transformer::forward_batch`]: the single-token buffers,
/// one row per token. Grown on demand to the largest batch seen.
struct Batch {
    cap: usize,
    /// Logits of several positions, `[k, vocab]` (perplexity evaluation).
    logits: Vec<f32>,
    x: AlignedBuf,      // [cap, dim]
    xb: AlignedBuf,     // [cap, dim] / [cap, q_dim]
    xh: AlignedBuf,     // [cap, dim], Hadamard-folded
    xb2: AlignedBuf,    // [cap, dim]
    q: AlignedBuf,      // [cap, q_dim]
    gate: AlignedBuf,   // [cap, n_heads]
    hb: AlignedBuf,     // [cap, hidden]
    hb2: AlignedBuf,    // [cap, hidden]
    conv: AlignedBuf,   // [cap, 3·dim]
    ple_in: AlignedBuf, // [cap, n_layers · ple_dim]
    ple_g: AlignedBuf,  // [cap, ple_dim]
    dqkv: AlignedBuf,   // [cap, conv_dim]
    dmix: AlignedBuf,   // [cap, conv_dim]
    dz: AlignedBuf,     // [cap, value_dim]
    da: AlignedBuf,     // [cap, heads]
    db: AlignedBuf,     // [cap, heads]
    dout: AlignedBuf,   // [cap, value_dim]
    k: AlignedBuf,      // [cap, kv_dim] keys before they are stored
    v: AlignedBuf,      // [cap, kv_dim]
    /// Mixture of experts: the router's outputs `[cap, experts]`, each
    /// token's chosen experts and weights `[cap, used]`; one expert's
    /// tokens gathered `[cap, dim]`, its gate, up `[cap, ff]` and down
    /// `[cap, dim]` outputs; and the routed sum `[cap, dim]`.
    moe_logits: AlignedBuf,
    moe_ids: Vec<usize>,
    moe_w: Vec<f32>,
    moe_x: AlignedBuf,
    moe_g: AlignedBuf,
    moe_u: AlignedBuf,
    moe_d: AlignedBuf,
    moe_acc: AlignedBuf,
    /// A looped model's seams and adapters.
    lp: dory2::LoopBatch,
}

/// Which logits a batched pass returns.
#[derive(Clone, Copy)]
enum Rows<'a> {
    /// Every token's from this index on (the last only: index t − 1).
    From(usize),
    /// The tokens at these ascending indices.
    Select(&'a [usize]),
}

/// Floats of the q buffer per token: `wq`'s rows (twice q_dim with
/// Qwen3.5's interleaved gate).
fn q_rows(c: &Config) -> usize {
    c.max_q_dim() * if c.q_gate { 2 } else { 1 }
}

/// Floats of the gate buffer per token: one per head (LFM3) or one per
/// attention output element (Qwen3.5, MiniCPM5).
fn gate_len(c: &Config) -> usize {
    if c.q_gate || c.gate_elems { c.max_q_dim() } else { c.n_heads }
}

/// Rows of a layer's `attn_gate`: [`gate_len`].
fn gate_rows(c: &Config, layer: usize) -> usize {
    if c.gate_elems { c.q_dim(layer) } else { c.n_heads }
}

/// Copies `min(n, cap)` K/V rows (position `n - rows` first, contiguous in
/// `src`) into a ring of `cap` rows of `kv` floats, at slot `pos % cap`; the
/// run wraps at most once. The layer starts at element `off` of `dst`,
/// which stores in its own format.
fn put_ring(dst: &mut KvBuf, off: usize, cap: usize, kv: usize, n: usize, src: &[f32]) {
    let rows = n.min(cap);
    let (mut done, mut p) = (0, n - rows);
    while done < rows {
        let slot = p % cap;
        let take = (cap - slot).min(rows - done);
        let (d, s) = (slot * kv, done * kv);
        dst.store(off + d, &src[s..s + take * kv]);
        done += take;
        p += take;
    }
}

impl Batch {
    fn new(c: &Config, w: &Weights, cap: usize) -> Batch {
        let z = |n: usize| AlignedBuf::zeros(cap * n);
        Batch {
            cap,
            logits: Vec::new(),
            x: z(c.dim),
            xb: z(c.dim.max(c.max_q_dim())),
            xh: z(c.dim.max(c.delta.value_dim())),
            xb2: z(c.dim),
            q: z(q_rows(c)),
            gate: z(gate_len(c)),
            hb: z(c.max_hidden()),
            hb2: z(c.max_hidden()),
            conv: z(3 * c.dim),
            ple_in: z(c.n_layers * c.ple_dim),
            ple_g: z(c.ple_dim),
            dqkv: z(c.delta.conv_dim()),
            dmix: z(c.delta.conv_dim()),
            dz: z(c.delta.value_dim()),
            da: z(c.delta.v_heads),
            db: z(c.delta.v_heads * c.delta.householder),
            dout: z(c.delta.value_dim()),
            k: z(c.max_kv_dim()),
            v: z(c.max_kv_dim()),
            moe_logits: z(moe_dims(c).0),
            moe_ids: vec![0; cap * moe_dims(c).1],
            moe_w: vec![0.0; cap * moe_dims(c).1],
            moe_x: z(if c.moe.is_some() { c.dim } else { 0 }),
            moe_g: z(moe_dims(c).2),
            moe_u: z(moe_dims(c).2),
            moe_d: z(if c.moe.is_some() { c.dim } else { 0 }),
            moe_acc: z(if c.moe.is_some() { c.dim } else { 0 }),
            lp: dory2::LoopBatch::new(w, c, cap),
        }
    }
}

pub struct Transformer {
    pub config: Config,
    /// Shared by every [`Transformer::share`] of this model: the weights are
    /// read-only during a pass, so many KV caches can run on one copy.
    pub weights: Arc<Weights>,
    state: State,
    batch: Batch,
    /// Threads for the matrix products; `None` runs them on the caller.
    pool: Option<ThreadPool>,
}

impl Transformer {
    /// On CPUs where the repacked `smmla` kernels run (see
    /// [`k::repack_weights`]), quantized matrices are repacked here, once.
    pub fn new(config: Config, weights: Weights) -> Transformer {
        let mut weights = weights;
        if let Some(l) = &mut weights.looped {
            l.down_by_column(&config);
        }
        let weights = if k::repack_weights() { weights.repack(&config) } else { weights };
        Transformer::on(config, Arc::new(weights))
    }

    /// Runs the matrix products of a looped model's prompts on the DSP from
    /// now on (`dory2_dsp`). Before the weights are shared.
    #[cfg(feature = "hexagon")]
    pub fn prompt_on_dsp(&mut self, dir: &std::path::Path, threads: u32) -> std::result::Result<(), String> {
        let weights = Arc::get_mut(&mut self.weights).ok_or("the weights are shared already")?;
        weights.looped.as_mut().ok_or("not a looped model")?.load_dsp(&self.config, dir, threads)
    }

    /// Whether [`Transformer::prompt_on_dsp`] was done to these weights.
    pub fn has_dsp_prompt(&self) -> bool {
        self.weights.looped.as_ref().is_some_and(|l| l.has_dsp())
    }

    /// Another model over the same weights, with a KV cache and scratch of
    /// its own and no thread pool: one more conversation for the memory of
    /// its cache alone.
    pub fn share(&self) -> Transformer {
        Transformer::on_kv(self.config.clone(), Arc::clone(&self.weights), self.kv_type())
    }

    /// The model's state (KV cache, conv state, scratch) around `weights`,
    /// which are already in their run-time layout.
    pub fn on(config: Config, weights: Arc<Weights>) -> Transformer {
        Transformer::on_kv(config, weights, KvCache::F32)
    }

    /// [`Transformer::on`] with a KV cache of `kv` elements.
    pub fn on_kv(config: Config, weights: Arc<Weights>, kv: KvCache) -> Transformer {
        if let Some(why) = kv.refuses(&config) {
            panic!("{why}");
        }
        let c = &config;
        let mut cache_off = Vec::with_capacity(c.n_layers);
        let mut cache_rows = Vec::with_capacity(c.n_layers);
        let mut total = 0;
        for l in 0..c.n_layers {
            cache_off.push(total);
            let rows = if c.is_attention(l) && c.owns_kv(l) {
                match c.window(l) {
                    Some(w) => (w + PREFILL_CHUNK).min(c.seq_len),
                    None => c.seq_len,
                }
            } else {
                0
            };
            cache_rows.push(rows);
            total += rows * c.kv_dim_of(l);
        }
        let mut conv_off = Vec::with_capacity(c.n_layers);
        let mut conv_total = 0;
        let (mut delta_off, mut dconv_off) = (Vec::with_capacity(c.n_layers), Vec::with_capacity(c.n_layers));
        let (mut delta_total, mut dconv_total) = (0, 0);
        for l in 0..c.n_layers {
            conv_off.push(conv_total);
            delta_off.push(delta_total);
            dconv_off.push(dconv_total);
            match c.kind(l) {
                LayerKind::Conv { .. } => conv_total += 6 * c.dim,
                LayerKind::DeltaNet { width } => {
                    delta_total += c.delta.state_len();
                    dconv_total += (width - 1) * c.delta.conv_dim();
                }
                LayerKind::Attention { .. } | LayerKind::Mlp => {}
            }
        }
        let state = State {
            x: AlignedBuf::zeros(c.dim),
            xb: AlignedBuf::zeros(c.dim.max(c.max_q_dim())),
            xh: AlignedBuf::zeros(c.dim.max(c.delta.value_dim())),
            xb2: AlignedBuf::zeros(c.dim),
            hb: AlignedBuf::zeros(c.max_hidden()),
            hb2: AlignedBuf::zeros(c.max_hidden()),
            conv: AlignedBuf::zeros(3 * c.dim),
            q: AlignedBuf::zeros(q_rows(c)),
            att: AlignedBuf::zeros(c.n_heads * c.seq_len),
            gate: AlignedBuf::zeros(gate_len(c)),
            logits: AlignedBuf::zeros(c.vocab_size),
            key_cache: KvBuf::zeros(kv, total),
            value_cache: KvBuf::zeros(kv, total),
            cache_off,
            cache_rows,
            conv_state: AlignedBuf::zeros(conv_total),
            conv_off,
            conv_snap: AlignedBuf::zeros(conv_total * (MAX_DRAFT + 1)),
            k_row: AlignedBuf::zeros(c.max_kv_dim()),
            v_row: AlignedBuf::zeros(c.max_kv_dim()),
            ple_in: AlignedBuf::zeros(c.n_layers * c.ple_dim),
            ple_g: AlignedBuf::zeros(c.ple_dim),
            delta_state: AlignedBuf::zeros(delta_total),
            delta_off,
            delta_conv: AlignedBuf::zeros(dconv_total),
            dconv_off,
            dqkv: AlignedBuf::zeros(c.delta.conv_dim()),
            dmix: AlignedBuf::zeros(c.delta.conv_dim()),
            dz: AlignedBuf::zeros(c.delta.value_dim()),
            da: AlignedBuf::zeros(c.delta.v_heads),
            db: AlignedBuf::zeros(c.delta.v_heads),
            dout: AlignedBuf::zeros(c.delta.value_dim()),
            moe_logits: AlignedBuf::zeros(moe_dims(c).0),
            moe_ids: vec![0; moe_dims(c).1],
            moe_w: vec![0.0; moe_dims(c).1],
            moe_h: AlignedBuf::zeros(2 * moe_dims(c).1 * moe_dims(c).2),
            moe_out: AlignedBuf::zeros(if c.moe.is_some() { (moe_dims(c).1 + 1) * c.dim } else { 0 }),
            moe_xp: AlignedBuf::zeros(if c.moe.is_some() { c.dim } else { 0 }),
            moe_pl: AlignedBuf::zeros(moe_dims(c).0),
            moe_pred: vec![0; moe_dims(c).1],
            moe_pred_w: vec![0.0; moe_dims(c).1],
            moe_prev: AlignedBuf::zeros(if c.moe.is_some() { c.n_layers * c.dim } else { 0 }),
            moe_pin: AlignedBuf::zeros(if c.moe.is_some() { 2 * c.dim } else { 0 }),
        };
        let batch = Batch::new(&config, &weights, 0);
        Transformer { config, weights, state, batch, pool: None }
    }

    /// Reads a mixture-of-experts model's routed experts from the file, or
    /// from its expert `pack` ([`super::moe::ExpertStore::write_pack`]),
    /// through a cache of `budget` bytes (plans/minicpm5-moe.md) instead of
    /// keeping them mapped, filled by `io_threads` threads. Outputs are the
    /// same bits as with the experts resident. Fails for a model without
    /// experts, a budget below one token's experts, a pack of another file,
    /// or weights shared with another model.
    pub fn stream_experts(&mut self, budget: usize, io_threads: usize, pack: Option<&std::path::Path>) -> io::Result<()> {
        let used = self.config.moe.map(|m| m.used).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "the model has no experts to stream"))?;
        let w = Arc::get_mut(&mut self.weights).ok_or_else(|| io::Error::other("the weights are shared; stream the experts before sharing them"))?;
        let io_cores = super::moe::io_cores(self.pool.as_ref().map_or(&[], |p| p.cores()));
        w.experts.as_mut().expect("a MoE config comes with experts").stream(budget, io_threads, used, &io_cores, pack)
    }

    /// Loads a trained predictor of each MoE layer's experts (OpenBMB's
    /// `expert_prefetch_predictor.safetensors` for MiniCPM5, as llama.cpp-omni's
    /// `docs/les/les-gguf-format.md` defines it): `blk.{l}.ffn_gate_inp_pred.weight`
    /// and, optionally, `blk.{l}.ffn_gate_inp_pred_prev.weight`, `[experts, dim]`
    /// each, for every MoE layer. Layer `l`'s read-ahead then ranks experts by
    /// `sigmoid(W_pred · ffn_norm[l-1](t) + W_prev · ffn_norm[l](t-1)) + bias`
    /// instead of by its router on the previous layer's state. It changes only
    /// what the expert cache reads ahead, never the output. Kept as Q8_0
    /// (19 MB for MiniCPM5).
    pub fn load_expert_predictor(&mut self, path: &std::path::Path) -> io::Result<()> {
        let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, format!("{}: {m}", path.display()));
        let (ne, dim) = match self.config.moe {
            Some(m) => (m.experts, self.config.dim),
            None => return Err(io::Error::new(io::ErrorKind::InvalidInput, "the model has no experts to predict")),
        };
        let st = crate::format::safetensors::SafeTensors::open(path).map_err(|e| bad(e.to_string()))?;
        let w = Arc::get_mut(&mut self.weights).ok_or_else(|| io::Error::other("the weights are shared; load the predictor before sharing them"))?;
        let mut preds = Vec::new();
        let mut row = vec![0.0f32; ne * dim];
        for (l, lw) in w.layers.iter().enumerate() {
            if lw.moe.is_none() {
                continue;
            }
            let mut cat = AlignedBuf::zeros(ne * 2 * dim);
            for (k, name) in [(0, format!("blk.{l}.ffn_gate_inp_pred.weight")), (1, format!("blk.{l}.ffn_gate_inp_pred_prev.weight"))] {
                let Some(v) = st.get(&name) else {
                    if k == 0 {
                        return Err(bad(format!("no {name}: not an expert predictor of this model")));
                    }
                    continue;
                };
                if v.shape != [ne, dim] {
                    return Err(bad(format!("{name} is {:?}, not [{ne}, {dim}]", v.shape)));
                }
                v.to_f32(&mut row);
                for e in 0..ne {
                    cat[e * 2 * dim + k * dim..e * 2 * dim + (k + 1) * dim].copy_from_slice(&row[e * dim..(e + 1) * dim]);
                }
            }
            preds.push((l, Weight::from(cat).convert(2 * dim, crate::weight::Format::Q8_0)));
        }
        for (l, p) in preds {
            w.layers[l].moe.as_mut().expect("a MoE layer").pred = Some(p);
        }
        Ok(())
    }

    /// Makes the KV cache's elements `kv`, emptying it: call it before the
    /// first pass (a model from [`Transformer::new`] starts with f32).
    /// Panics if [`KvCache::refuses`] it.
    pub fn set_kv_type(&mut self, kv: KvCache) {
        if let Some(why) = kv.refuses(&self.config) {
            panic!("{why}");
        }
        if kv == self.kv_type() {
            return;
        }
        let s = &mut self.state;
        let n = s.key_cache.len();
        // Free the old cache before allocating the new one.
        (s.key_cache, s.value_cache) = (KvBuf::zeros(kv, 0), KvBuf::zeros(kv, 0));
        (s.key_cache, s.value_cache) = (KvBuf::zeros(kv, n), KvBuf::zeros(kv, n));
    }

    /// The loops per token of a looped model (Dory2), `None` for others.
    pub fn loops(&self) -> Option<usize> {
        self.weights.looped.as_ref().map(|l| l.loops(&self.config))
    }

    /// Runs a looped model with `loops` loops per token from now on, with an
    /// emptied KV cache of the size they need; the weights stay as they are.
    /// `false`, changing nothing, if the model does not take that many (or
    /// has no loops).
    pub fn set_loops(&mut self, loops: usize) -> bool {
        let Some(config) = self.weights.looped.as_ref().and_then(|l| l.with_loops(&self.config, loops)) else { return false };
        let kv = self.kv_type();
        // Free the old cache before allocating the new one.
        (self.state.key_cache, self.state.value_cache) = (KvBuf::zeros(kv, 0), KvBuf::zeros(kv, 0));
        let pool = self.pool.take();
        *self = Transformer::on_kv(config, Arc::clone(&self.weights), kv);
        self.pool = pool;
        true
    }

    /// The threads the matrix products run on, if any (the vision encoder
    /// borrows them).
    pub fn pool(&self) -> Option<&ThreadPool> {
        self.pool.as_ref()
    }

    /// Splits every matrix product across `pool`'s threads from now on.
    /// Results are bit-identical to single-threaded runs (each output row is
    /// still one thread's sum in the same order).
    pub fn set_pool(&mut self, pool: ThreadPool) {
        self.pool = Some(pool);
    }

    /// Exchanges thread pools with `other` (a draft model borrows the
    /// target's threads for a few steps instead of spinning its own).
    pub fn swap_pool(&mut self, other: &mut Transformer) {
        std::mem::swap(&mut self.pool, &mut other.pool);
    }

    /// Restores every conv layer to the state after position `pos` (the
    /// snapshots of the last [`MAX_DRAFT`] + 1 tokens). Speculative decoding
    /// calls this after rejecting drafts; the KV entries of rejected drafts
    /// are simply overwritten later.
    pub fn restore_conv(&mut self, pos: usize) {
        let c = &self.config;
        // A DeltaNet state is 1 MB per layer: no snapshots are kept, and the
        // API refuses what would need them (speculative decoding, rewinding).
        assert!(!c.has_delta(), "a Gated DeltaNet state cannot be rolled back");
        let s = &mut self.state;
        for l in 0..c.n_layers {
            if !matches!(c.kind(l), LayerKind::Conv { .. }) {
                continue;
            }
            let off = s.conv_off[l];
            let slot = off * (MAX_DRAFT + 1) + (pos % (MAX_DRAFT + 1)) * 6 * c.dim;
            s.conv_state[off..off + 6 * c.dim].copy_from_slice(&s.conv_snap[slot..slot + 6 * c.dim]);
        }
    }

    /// A debug view of the conv state (tests and speculative rollback).
    pub fn conv_state(&self) -> &[f32] {
        &self.state.conv_state
    }

    /// The KV cache, keys and values, each `[layer, pos, kv_dim]` (with
    /// `seq_len` positions per layer), e.g. to hand a prefilled prompt to
    /// the GPU decode path.
    /// Panics on an f16 cache (the GPU hand-off makes its CPU model with
    /// the default f32 cache).
    pub fn kv_cache(&self) -> (&[f32], &[f32]) {
        match (&self.state.key_cache, &self.state.value_cache) {
            (KvBuf::F32(k), KvBuf::F32(v)) => (k, v),
            _ => panic!("kv_cache: the cache is not f32"),
        }
    }

    /// The element format of the KV cache.
    pub fn kv_type(&self) -> KvCache {
        self.state.key_cache.kind()
    }

    /// The KV cache's size in bytes (keys and values, sliding rings
    /// included; not the staging copies).
    pub fn kv_bytes(&self) -> usize {
        2 * self.kv_type().bytes(self.state.key_cache.len())
    }

    /// Where `layer`'s rows live in the KV cache: `(first float, rows,
    /// kv_dim)`, or `None` for a layer that reads another's cache. `rows` is
    /// the ring's size for a sliding layer, `seq_len` for a full one.
    pub fn cache_place(&self, layer: usize) -> Option<(usize, usize, usize)> {
        let rows = self.state.cache_rows[layer];
        (rows > 0).then_some((self.state.cache_off[layer], rows, self.config.kv_dim_of(layer)))
    }

    /// Copies K and V of positions `n - rows .. n` (a device cache's rows:
    /// position `p` at `p * kv_dim`) into `layer`'s cache, at the ring slot
    /// `p % rows`. `rows` is `min(n, cache_place(layer).1)`, so a full layer
    /// is a contiguous copy and a sliding ring wraps at most once.
    pub fn put_kv_range(&mut self, layer: usize, n: usize, keys: &[f32], values: &[f32]) {
        let Some((off, cap, kv)) = self.cache_place(layer) else { return };
        let rows = n.min(cap);
        assert!(keys.len() >= rows * kv && values.len() >= rows * kv, "put_kv_range: {rows} rows of {kv}");
        for (dst, src) in [(&mut self.state.key_cache, keys), (&mut self.state.value_cache, values)] {
            put_ring(dst, off, cap, kv, n, &src[..rows * kv]);
        }
    }

    /// Copies one conv layer's six `u` rows (oldest first) into its CPU
    /// state. A non-conv layer is a no-op.
    pub fn put_conv_state(&mut self, layer: usize, state: &[f32]) {
        if !matches!(self.config.kind(layer), LayerKind::Conv { .. }) {
            return;
        }
        let n = 6 * self.config.dim;
        assert_eq!(state.len(), n, "a conv state is 6 rows of {}", self.config.dim);
        let off = self.state.conv_off[layer];
        self.state.conv_state[off..off + n].copy_from_slice(state);
    }

    /// Runs `token` at position `pos` and returns the logits for the next
    /// token. Positions must be fed in order 0, 1, 2, … (each call reads the
    /// cache entries of all earlier positions).
    pub fn forward(&mut self, token: usize, pos: usize) -> &[f32] {
        self.forward_traced(token, pos, &mut NoTrace)
    }

    /// [`Transformer::forward`] that reports every intermediate to `obs`.
    pub fn forward_traced<O: Observer>(&mut self, token: usize, pos: usize, obs: &mut O) -> &[f32] {
        self.step(Input::Token(token), pos, obs, true)
    }

    /// Runs one input given as its embedding row (`[dim]`, used as it is:
    /// no embedding scale) at position `pos`, and returns the logits. A
    /// model whose inputs are sums of several tables (Qwen3-TTS's talker)
    /// feeds them this way.
    pub fn forward_embed(&mut self, x: &[f32], pos: usize) -> &[f32] {
        self.step(Input::Embed(x), pos, &mut NoTrace, true)
    }

    /// [`Transformer::forward_embed`] reporting to `obs`; with `logits`
    /// false the classifier is skipped and the result is empty (the caller
    /// reads [`Transformer::hidden`] and applies heads of its own).
    pub fn forward_embed_traced<O: Observer>(&mut self, x: &[f32], pos: usize, obs: &mut O, logits: bool) -> &[f32] {
        self.step(Input::Embed(x), pos, obs, logits)
    }

    /// The last position's hidden state after the final norm (what the
    /// classifier reads), after a single step or a batch whose logits were
    /// only wanted for its last row.
    pub fn hidden(&self) -> &[f32] {
        &self.state.x
    }

    fn step<O: Observer>(&mut self, input: Input, pos: usize, obs: &mut O, logits: bool) -> &[f32] {
        // A looped model has one path for a token and for a prompt.
        if self.weights.looped.is_some() {
            let want = if logits { Rows::From(0) } else { Rows::Select(&[]) };
            return match input {
                Input::Token(token) => self.batch_run(&[token], pos, want, None, obs),
                Input::Embed(x) => self.batch_run(&[0], pos, want, Some(&Multimodal { pos: &[], embeds: &[(pos, x)] }), obs),
            };
        }
        let c = &self.config;
        let w = &self.weights;
        let s = &mut self.state;
        let pool = self.pool.as_ref();
        let dim = c.dim;
        assert!(pos < c.seq_len, "position {pos} beyond seq_len {}", c.seq_len);

        if pos == 0 {
            s.conv_state.fill(0.0);
            s.delta_state.fill(0.0);
            s.delta_conv.fill(0.0);
        }
        match input {
            Input::Token(token) => {
                assert!(token < c.vocab_size, "token {token} beyond vocab {}", c.vocab_size);
                w.token_embedding.row_f32(token, &mut s.x);
                if let Some(h) = &c.hadamard
                    && h.embed_inverse
                {
                    h.inverse(&mut s.x);
                }
                if c.embed_scale != 1.0 {
                    k::scale_inplace(&mut s.x, c.embed_scale);
                }
                obs.tap("embed", None, pos, &s.x);
                if let Some(p) = &w.ple {
                    ple_inputs(pool, c, p, token, &s.x, &mut s.ple_in);
                    obs.tap("ple", None, pos, &s.ple_in);
                }
            }
            Input::Embed(x) => {
                assert_eq!(x.len(), dim, "an embedding row is [dim]");
                assert!(w.ple.is_none(), "per-layer embeddings need the token");
                s.x.copy_from_slice(x);
                obs.tap("embed", None, pos, &s.x);
            }
        }

        for (l, lw) in w.layers.iter().enumerate() {
            let (hs, qd, kv_dim) = (c.head_dim_of(l), c.q_dim(l), c.kv_dim_of(l));
            k::rmsnorm(&mut s.xb[..dim], &s.x, &lw.attn_norm, c.norm_eps);
            obs.tap("attn_norm", Some(l), pos, &s.xb[..dim]);

            match &lw.mixer {
                Mixer::Attention(a) => {
                    if let Some(h) = &c.hadamard {
                        h.transform(&mut s.xb[..dim]);
                    }
                    // A layer that shares KV reads its source's cache, which
                    // already holds this position (the source runs first).
                    let (src, own) = (c.kv_source_of(l), c.owns_kv(l));
                    let layer_off = s.cache_off[src];
                    let ring = Ring::new(s.cache_rows[src], pos);
                    let at = layer_off + ring.row(pos) * kv_dim;
                    // This token's key and value are made in f32 (`k_row`,
                    // `v_row`), then stored in the cache's format, which
                    // attention then reads; a layer sharing KV reads its
                    // source's rows back (for the taps).
                    let (kb, vb) = (&mut s.key_cache, &mut s.value_cache);
                    let (k, v) = (&mut s.k_row[..kv_dim], &mut s.v_row[..kv_dim]);
                    let qr = if c.q_gate { 2 * qd } else { qd };
                    let q = &mut s.q[..qr];
                    // The output gate (MiniCPM5) reads the same input: in
                    // the same job as q, k and v.
                    let gate = &mut s.gate[..gate_rows(c, l)];
                    match (&a.wk, &a.wv, &a.gate) {
                        (Some(wk), Some(wv), Some(g)) if own => {
                            let qkvg: &mut [&mut [f32]] = &mut [&mut *q, &mut *k, &mut *v, gate];
                            k::linear_many_on(pool, qkvg, &s.xb[..dim], &[&a.wq, wk, wv, g]);
                        }
                        (Some(wk), Some(wv), None) if own => {
                            let qkv: &mut [&mut [f32]] = &mut [&mut *q, &mut *k, &mut *v];
                            k::linear_many_on(pool, qkv, &s.xb[..dim], &[&a.wq, wk, wv]);
                        }
                        (_, _, g) => {
                            if let Some(g) = g {
                                k::linear_on(pool, gate, &s.xb[..dim], g);
                            }
                            k::linear_on(pool, q, &s.xb[..dim], &a.wq);
                        }
                    }
                    if c.q_gate {
                        split_q_gate(q, &mut s.gate[..qd], 1, c.n_heads, hs);
                    }
                    let q = &mut s.q[..qd];
                    add_bias(q, a.bq.as_ref());
                    if let Some(n) = &a.q_norm {
                        k::rmsnorm_heads(q, n, hs, c.norm_eps);
                    }
                    bias_rope(c, l, q, None, pos);
                    if own {
                        add_bias(k, a.bk.as_ref());
                        add_bias(v, a.bv.as_ref());
                        if let Some(n) = &a.k_norm {
                            k::rmsnorm_heads(k, n, hs, c.norm_eps);
                        }
                        if c.v_norm {
                            k::rmsnorm_heads_plain(v, hs, c.norm_eps);
                        }
                        bias_rope(c, l, k, None, pos);
                        kb.store(at, k);
                        vb.store(at, v);
                    } else {
                        for i in 0..kv_dim {
                            (k[i], v[i]) = (kb.at(at + i), vb.at(at + i));
                        }
                    }
                    obs.tap("q", Some(l), pos, q);
                    obs.tap("k", Some(l), pos, k);
                    obs.tap("v", Some(l), pos, v);
                    // The kernels scale scores by 1/√hs; another scale is
                    // folded into q.
                    if let Some(sc) = c.attn_scale {
                        k::scale_inplace(q, sc * (hs as f32).sqrt());
                    }

                    with_kv!(kb.view(layer_off), vb.view(layer_off), |kc, vc| attention(pool, c, l, &mut s.xb[..qd], q, kc, vc, &mut s.att, pos, ring));
                    obs.tap("attn", Some(l), pos, &s.xb[..qd]);
                    if a.gate.is_some() {
                        if c.gate_elems {
                            k::gate_elems(&mut s.xb[..qd], &s.gate[..qd]);
                        } else {
                            k::gate_heads(&mut s.xb[..qd], &s.gate[..c.n_heads], hs);
                        }
                    }
                    if c.q_gate {
                        k::gate_elems(&mut s.xb[..qd], &s.gate[..qd]);
                    }

                    if let Some(h) = &c.hadamard {
                        h.transform(&mut s.xb[..qd]);
                    }
                    k::linear_on(pool, &mut s.xb2, &s.xb[..qd], &a.wo);
                }
                Mixer::Conv(cw) => {
                    let width = match c.kind(l) {
                        LayerKind::Conv { width } => width,
                        _ => unreachable!(),
                    };
                    conv_token(pool, c, s, l, cw, *width, pos);
                }
                Mixer::DeltaNet(dw) => {
                    let LayerKind::DeltaNet { width } = c.kind(l) else { unreachable!() };
                    delta_token(pool, c, s, l, dw, *width, pos, obs);
                }
            }
            if let Some(n) = &lw.post_attn_norm {
                k::rmsnorm_inplace(&mut s.xb2, n, c.norm_eps);
            }
            obs.tap("attn_out", Some(l), pos, &s.xb2);
            k::add_inplace(&mut s.x, &s.xb2);
            obs.tap("resid_attn", Some(l), pos, &s.x);

            // --- MLP ---
            let hidden = c.hidden_of(l);
            k::rmsnorm(&mut s.xb[..dim], &s.x, &lw.ffn_norm, c.norm_eps);
            obs.tap("ffn_norm", Some(l), pos, &s.xb[..dim]);
            if let Some(h) = &c.hadamard {
                h.transform(&mut s.xb[..dim]);
            }
            if let Some(r) = &lw.moe {
                moe_token(pool, c, w, s, l, lw, r);
            } else {
                // Only a trained predictor reads ahead from a dense layer.
                if w.layers.get(l + 1).and_then(|n| n.moe.as_ref()).is_some_and(|n| n.pred.is_some()) {
                    read_ahead(pool, c, w, s, l);
                }
                k::linear_many_on(pool, &mut [&mut s.hb[..hidden], &mut s.hb2[..hidden]], &s.xb[..dim], &[&lw.w_gate, &lw.w_up]);
                activate(c, &mut s.hb[..hidden], &s.hb2[..hidden]);
                obs.tap("swiglu", Some(l), pos, &s.hb[..hidden]);
                if let Some(h) = &c.hadamard {
                    h.transform(&mut s.hb[..hidden]);
                }
                k::linear_on(pool, &mut s.xb[..dim], &s.hb[..hidden], &lw.w_down);
            }
            if let Some(n) = &lw.post_ffn_norm {
                k::rmsnorm_inplace(&mut s.xb[..dim], n, c.norm_eps);
            }
            obs.tap("ffn_out", Some(l), pos, &s.xb[..dim]);
            k::add_inplace(&mut s.x, &s.xb[..dim]);
            obs.tap("resid_ffn", Some(l), pos, &s.x);

            // --- per-layer embedding (Gemma 4) ---
            if let Some(p) = &lw.ple {
                let pd = c.ple_dim;
                k::linear_on(pool, &mut s.ple_g, &s.x, &p.inp_gate);
                k::gelu_tanh(&mut s.ple_g, &s.ple_in[l * pd..(l + 1) * pd]);
                k::linear_on(pool, &mut s.xb[..dim], &s.ple_g, &p.proj);
                k::rmsnorm_inplace(&mut s.xb[..dim], &p.post_norm, c.norm_eps);
                obs.tap("ple_out", Some(l), pos, &s.xb[..dim]);
                k::add_inplace(&mut s.x, &s.xb[..dim]);
            }
            if let Some(sc) = lw.out_scale {
                k::scale_inplace(&mut s.x, sc);
            }
            obs.tap("layer_out", Some(l), pos, &s.x);
        }

        k::rmsnorm_inplace(&mut s.x, &w.final_norm, c.norm_eps);
        obs.tap("final_norm", None, pos, &s.x);
        if !logits {
            return &[];
        }
        let cls = w.classifier.as_ref().unwrap_or(&w.token_embedding);
        if let Some(h) = &c.hadamard {
            h.transform_into(&s.x, &mut s.xh[..dim]);
            k::linear_on(pool, &mut s.logits, &s.xh[..dim], cls);
        } else {
            k::linear_on(pool, &mut s.logits, &s.x, cls);
        }
        if let Some(cap) = c.logit_softcap {
            k::softcap(&mut s.logits, cap);
        }
        obs.tap("logits", None, pos, &s.logits);
        &s.logits
    }

    /// Runs `tokens` at positions `start .. start + tokens.len()` in one pass
    /// (prefill) and returns the logits after the last one. Equivalent to
    /// calling [`Transformer::forward`] once per token, but every weight
    /// matrix is multiplied by all the tokens at once (GEMM), so each weight
    /// is fetched once per batch instead of once per token.
    pub fn forward_batch(&mut self, tokens: &[usize], start: usize) -> &[f32] {
        self.forward_batch_traced(tokens, start, &mut NoTrace)
    }

    /// [`Transformer::forward_batch`] reporting every intermediate to `obs`,
    /// one call per token, with the same names and positions as
    /// [`Transformer::forward_traced`].
    pub fn forward_batch_traced<O: Observer>(&mut self, tokens: &[usize], start: usize, obs: &mut O) -> &[f32] {
        let t = tokens.len();
        if t <= PREFILL_CHUNK || !(self.config.has_recurrent() || self.config.has_window()) {
            return self.batch_impl(tokens, start, t - 1, obs);
        }
        let mut last = Vec::new();
        for a in (0..t).step_by(PREFILL_CHUNK) {
            let b = (a + PREFILL_CHUNK).min(t);
            last = self.batch_impl(&tokens[a..b], start + a, b - a - 1, obs).to_vec();
        }
        self.state.logits[..last.len()].copy_from_slice(&last);
        &self.state.logits[..last.len()]
    }

    /// Runs `tokens` at positions `start ..` and returns the logits of every
    /// token from index `from` on, `[tokens.len() - from, vocab]` row-major
    /// (row `r` predicts the token after `tokens[from + r]`). Used to score
    /// text: perplexity needs a prediction at every position.
    pub fn forward_batch_logits(&mut self, tokens: &[usize], start: usize, from: usize) -> &[f32] {
        self.forward_batch_logits_traced(tokens, start, from, &mut NoTrace)
    }

    /// [`Transformer::forward_batch_logits`] reporting every intermediate to
    /// `obs`, as [`Transformer::forward_batch_traced`] does.
    pub fn forward_batch_logits_traced<O: Observer>(&mut self, tokens: &[usize], start: usize, from: usize, obs: &mut O) -> &[f32] {
        assert!(from < tokens.len());
        let t = tokens.len();
        if t <= PREFILL_CHUNK || !(self.config.has_recurrent() || self.config.has_window()) {
            return self.batch_impl(tokens, start, from, obs);
        }
        let vocab = self.config.vocab_size;
        let mut out = Vec::with_capacity((t - from) * vocab);
        for a in (0..t).step_by(PREFILL_CHUNK) {
            let b = (a + PREFILL_CHUNK).min(t);
            let local_from = if b <= from { b - a - 1 } else { from.saturating_sub(a) };
            let rows = self.batch_impl(&tokens[a..b], start + a, local_from, obs).to_vec();
            if b > from {
                let first = from.max(a);
                let skip = first - a - local_from;
                let count = b - first;
                out.extend_from_slice(&rows[skip * vocab..(skip + count) * vocab]);
            }
        }
        self.batch.logits = out;
        &self.batch.logits
    }

    /// Runs `tokens` at positions `start ..` and returns the logits of the
    /// tokens at the indices `rows` (ascending, into `tokens`),
    /// `[rows.len(), vocab]`: the classifier runs on those rows only. A
    /// decision model reads a handful of positions out of a long prompt.
    pub fn forward_batch_rows(&mut self, tokens: &[usize], start: usize, rows: &[usize]) -> &[f32] {
        self.rows_impl(tokens, start, rows, None)
    }

    /// [`Transformer::forward_batch_rows`] from position 0 for a prompt
    /// with images: the tokens in `mm.embeds` take the given embeddings
    /// instead of their own, and every token rotates by its (t, h, w)
    /// position in `mm.pos` (the cache still holds token `i` in row `i`).
    pub fn forward_batch_rows_mm(&mut self, tokens: &[usize], rows: &[usize], mm: &Multimodal) -> &[f32] {
        assert_eq!(mm.pos.len(), tokens.len(), "one position per token");
        assert!(self.config.mrope != [0; 3], "this model has no multimodal RoPE");
        for &(first, e) in mm.embeds {
            assert!(e.len() % self.config.dim == 0 && first + e.len() / self.config.dim <= tokens.len(), "embeddings beyond the tokens");
        }
        self.rows_impl(tokens, 0, rows, Some(mm))
    }

    /// Runs the rows of `x` (`[n, dim]`, used as they are) at positions
    /// `start .. start + n` in one pass and returns the logits after the
    /// last one: [`Transformer::forward_embed`] for a whole prompt.
    pub fn forward_batch_embeds(&mut self, x: &[f32], start: usize) -> &[f32] {
        self.forward_batch_embeds_traced(x, start, &mut NoTrace)
    }

    /// [`Transformer::forward_batch_embeds`] reporting to `obs`.
    pub fn forward_batch_embeds_traced<O: Observer>(&mut self, x: &[f32], start: usize, obs: &mut O) -> &[f32] {
        let dim = self.config.dim;
        assert!(!x.is_empty() && x.len().is_multiple_of(dim), "embedding rows are [n, dim]");
        assert!(self.weights.ple.is_none(), "per-layer embeddings need the tokens");
        let c = &self.config;
        assert!(!(c.has_recurrent() || c.has_window()), "embedding prefill of a windowed or recurrent model is not chunked yet");
        let t = x.len() / dim;
        let tokens = vec![0; t];
        let embeds = [(start, x)];
        let mm = Multimodal { pos: &[], embeds: &embeds };
        self.batch_run(&tokens, start, Rows::From(t - 1), Some(&mm), obs)
    }

    /// [`Transformer::forward_batch`] where some tokens take given
    /// embeddings instead of their own (an LFM3-VL prompt's image tokens):
    /// `embeds` are runs of `(first position, rows [n, dim])`, positions
    /// absolute, every token at its plain 1D position. Chunked like
    /// `forward_batch` for a windowed or recurrent model.
    pub fn forward_batch_with(&mut self, tokens: &[usize], start: usize, embeds: &[(usize, &[f32])]) -> &[f32] {
        let dim = self.config.dim;
        for &(first, e) in embeds {
            assert!(e.len() % dim == 0 && first >= start && first + e.len() / dim <= start + tokens.len(), "embeddings beyond the tokens");
        }
        assert!(self.weights.ple.is_none(), "per-layer embeddings need the tokens");
        let mm = Multimodal { pos: &[], embeds };
        let t = tokens.len();
        let chunk = if self.config.has_recurrent() || self.config.has_window() { PREFILL_CHUNK } else { t.max(1) };
        let mut last = Vec::new();
        for a in (0..t).step_by(chunk) {
            let b = (a + chunk).min(t);
            last = self.batch_run(&tokens[a..b], start + a, Rows::From(b - a - 1), Some(&mm), &mut NoTrace).to_vec();
        }
        self.state.logits[..last.len()].copy_from_slice(&last);
        &self.state.logits[..last.len()]
    }

    fn rows_impl(&mut self, tokens: &[usize], start: usize, rows: &[usize], mm: Option<&Multimodal>) -> &[f32] {
        assert!(rows.windows(2).all(|w| w[0] < w[1]) && rows.last().is_none_or(|&r| r < tokens.len()), "rows must ascend within the tokens");
        let t = tokens.len();
        let chunk = if self.config.has_recurrent() || self.config.has_window() { PREFILL_CHUNK } else { t.max(1) };
        let vocab = self.config.vocab_size;
        let mut out = Vec::with_capacity(rows.len() * vocab);
        for a in (0..t).step_by(chunk) {
            let b = (a + chunk).min(t);
            let local: Vec<usize> = rows.iter().filter(|&&r| (a..b).contains(&r)).map(|&r| r - a).collect();
            let got = self.batch_run(&tokens[a..b], start + a, Rows::Select(&local), mm, &mut NoTrace);
            out.extend_from_slice(got);
        }
        self.batch.logits = out;
        &self.batch.logits
    }

    fn batch_impl<O: Observer>(&mut self, tokens: &[usize], start: usize, logits_from: usize, obs: &mut O) -> &[f32] {
        self.batch_run(tokens, start, Rows::From(logits_from), None, obs)
    }

    fn batch_run<O: Observer>(&mut self, tokens: &[usize], start: usize, want: Rows, mm: Option<&Multimodal>, obs: &mut O) -> &[f32] {
        let t = tokens.len();
        assert!(t > 0, "empty batch");
        assert!(start + t <= self.config.seq_len, "positions {start}..{} beyond seq_len {}", start + t, self.config.seq_len);
        if self.batch.cap < t {
            self.batch = Batch::new(&self.config, &self.weights, t);
        }
        let c = &self.config;
        let w = &self.weights;
        let (s, b, pool) = (&mut self.state, &mut self.batch, self.pool.as_ref());
        if start == 0 {
            s.conv_state.fill(0.0);
            s.delta_state.fill(0.0);
            s.delta_conv.fill(0.0);
        }
        let dim = c.dim;

        for (i, &tok) in tokens.iter().enumerate() {
            assert!(tok < c.vocab_size, "token {tok} beyond vocab {}", c.vocab_size);
            let x = &mut b.x[i * dim..(i + 1) * dim];
            if let Some(e) = mm.and_then(|m| m.embedding(start + i, dim)) {
                x.copy_from_slice(e);
                obs.tap("embed", None, start + i, x);
                continue;
            }
            w.token_embedding.row_f32(tok, x);
            if let Some(h) = &c.hadamard
                && h.embed_inverse
            {
                h.inverse(x);
            }
            if c.embed_scale != 1.0 {
                k::scale_inplace(x, c.embed_scale);
            }
            obs.tap("embed", None, start + i, x);
        }
        if let Some(p) = &w.ple {
            let n = c.n_layers * c.ple_dim;
            let x = &b.x;
            k::linear_batch_on(pool, &mut b.ple_in[..t * n], &x[..t * dim], &p.proj, t);
            par_chunks_mut(pool, &mut b.ple_in[..t * n], n, &|i, o| ple_finish(c, p, tokens[i], o));
            for i in 0..t {
                obs.tap("ple", None, start + i, &b.ple_in[i * n..(i + 1) * n]);
            }
        }

        for (l, lw) in w.layers.iter().enumerate() {
            let (hs, qd, kv_dim, hidden) = (c.head_dim_of(l), c.q_dim(l), c.kv_dim_of(l), c.hidden_of(l));
            // --- attention ---
            // Per-token steps between the matmuls go across the pool too
            // (`par_chunks_mut`); alone on the calling thread they left the
            // workers waiting for a third of prefill.
            let x = &b.x;
            par_chunks_mut(pool, &mut b.xb[..t * dim], dim, &|i, o| k::rmsnorm(o, &x[i * dim..(i + 1) * dim], &lw.attn_norm, c.norm_eps));
            for i in 0..t {
                obs.tap("attn_norm", Some(l), start + i, &b.xb[i * dim..(i + 1) * dim]);
            }
            match &lw.mixer {
                Mixer::Attention(a) => {
                    if let Some(h) = &c.hadamard {
                        for i in 0..t {
                            h.transform(&mut b.xb[i * dim..(i + 1) * dim]);
                        }
                    }
                    // A layer that shares KV reads its source's cache, which
                    // already holds these positions (the source runs first).
                    let (src, own) = (c.kv_source_of(l), c.owns_kv(l));
                    let layer_off = s.cache_off[src];
                    // The rows of these tokens may wrap in a sliding layer's
                    // ring: the first `t0` go from `start`'s slot on, the
                    // rest to its beginning.
                    let cap = s.cache_rows[src];
                    let ring = Ring::new(cap, start + t - 1);
                    let first = start % cap;
                    let t0 = t.min(cap - first);
                    // As in the decode step: keys and values made in f32 in
                    // `b.k` / `b.v`, then stored in the cache's format.
                    let (kb, vb) = (&mut s.key_cache, &mut s.value_cache);
                    let at = layer_off + first * kv_dim;
                    let (k, v) = (&mut b.k[..t * kv_dim], &mut b.v[..t * kv_dim]);
                    let qr = if c.q_gate { 2 * qd } else { qd };
                    let q = &mut b.q[..t * qr];
                    match (&a.wk, &a.wv) {
                        (Some(wk), Some(wv)) if own => {
                            let qkv: &mut [&mut [f32]] = &mut [&mut *q, &mut *k, &mut *v];
                            k::linear_many_batch_on(pool, qkv, &b.xb[..t * dim], &[&a.wq, wk, wv], t);
                        }
                        _ => k::linear_batch_on(pool, q, &b.xb[..t * dim], &a.wq, t),
                    }
                    if c.q_gate {
                        split_q_gate(q, &mut b.gate[..t * qd], t, c.n_heads, hs);
                    }
                    let q = &mut b.q[..t * qd];
                    par_chunks_mut(pool, q, qd, &|_, q| add_bias(q, a.bq.as_ref()));
                    if let Some(n) = &a.q_norm {
                        par_chunks_mut(pool, q, qd, &|_, q| k::rmsnorm_heads(q, n, hs, c.norm_eps));
                    }
                    par_chunks_mut(pool, q, qd, &|i, q| rope_at(c, l, q, start + i, mm));
                    if own {
                        par_chunks_mut(pool, k, kv_dim, &|_, kr| add_bias(kr, a.bk.as_ref()));
                        par_chunks_mut(pool, v, kv_dim, &|_, vv| add_bias(vv, a.bv.as_ref()));
                        if let Some(n) = &a.k_norm {
                            par_chunks_mut(pool, k, kv_dim, &|_, kr| k::rmsnorm_heads(kr, n, hs, c.norm_eps));
                        }
                        if c.v_norm {
                            par_chunks_mut(pool, v, kv_dim, &|_, vv| k::rmsnorm_heads_plain(vv, hs, c.norm_eps));
                        }
                        par_chunks_mut(pool, k, kv_dim, &|i, kr| rope_at(c, l, kr, start + i, mm));
                        for (b, rows) in [(&mut *kb, &*k), (&mut *vb, &*v)] {
                            b.store(at, &rows[..t0 * kv_dim]);
                            b.store(layer_off, &rows[t0 * kv_dim..]);
                        }
                    } else {
                        for i in 0..t * kv_dim {
                            let from = if i < t0 * kv_dim { at + i } else { layer_off + i - t0 * kv_dim };
                            (k[i], v[i]) = (kb.at(from), vb.at(from));
                        }
                    }
                    if let Some(g) = &a.gate {
                        k::linear_batch_on(pool, &mut b.gate[..t * gate_rows(c, l)], &b.xb[..t * dim], g, t);
                    }
                    for i in 0..t {
                        let pos = start + i;
                        obs.tap("q", Some(l), pos, &q[i * qd..(i + 1) * qd]);
                        obs.tap("k", Some(l), pos, &k[i * kv_dim..(i + 1) * kv_dim]);
                        obs.tap("v", Some(l), pos, &v[i * kv_dim..(i + 1) * kv_dim]);
                    }
                    // The kernels scale scores by 1/√hs; another scale is
                    // folded into q.
                    if let Some(sc) = c.attn_scale {
                        k::scale_inplace(q, sc * (hs as f32).sqrt());
                    }

                    let sp = crate::pool::profile::span("attention");
                    with_kv!(kb.view(layer_off), vb.view(layer_off), |kc, vc| attention_batch(
                        pool,
                        c,
                        l,
                        &mut b.xb[..t * qd],
                        q,
                        kc,
                        vc,
                        &mut s.att,
                        start,
                        t,
                        ring
                    ));
                    drop(sp);
                    for i in 0..t {
                        obs.tap("attn", Some(l), start + i, &b.xb[i * qd..(i + 1) * qd]);
                        if a.gate.is_some() {
                            if c.gate_elems {
                                k::gate_elems(&mut b.xb[i * qd..(i + 1) * qd], &b.gate[i * qd..(i + 1) * qd]);
                            } else {
                                k::gate_heads(&mut b.xb[i * qd..(i + 1) * qd], &b.gate[i * c.n_heads..(i + 1) * c.n_heads], hs);
                            }
                        }
                        if c.q_gate {
                            k::gate_elems(&mut b.xb[i * qd..(i + 1) * qd], &b.gate[i * qd..(i + 1) * qd]);
                        }
                    }
                    if let Some(h) = &c.hadamard {
                        for i in 0..t {
                            h.transform(&mut b.xb[i * qd..(i + 1) * qd]);
                        }
                    }
                    k::linear_batch_on(pool, &mut b.xb2[..t * dim], &b.xb[..t * qd], &a.wo, t);
                }
                Mixer::Conv(cw) => {
                    let width = match c.kind(l) {
                        LayerKind::Conv { width } => width,
                        _ => unreachable!(),
                    };
                    conv_batch(pool, c, s, b, l, cw, *width, start, t);
                }
                Mixer::DeltaNet(dw) => {
                    let LayerKind::DeltaNet { width } = c.kind(l) else { unreachable!() };
                    delta_batch(pool, c, s, b, l, dw, *width, start, t, obs);
                }
            }
            if let Some(n) = &lw.post_attn_norm {
                par_chunks_mut(pool, &mut b.xb2[..t * dim], dim, &|_, o| k::rmsnorm_inplace(o, n, c.norm_eps));
            }
            for i in 0..t {
                obs.tap("attn_out", Some(l), start + i, &b.xb2[i * dim..(i + 1) * dim]);
            }
            let xb2 = &b.xb2;
            par_chunks_mut(pool, &mut b.x[..t * dim], dim, &|i, x| k::add_inplace(x, &xb2[i * dim..(i + 1) * dim]));
            for i in 0..t {
                obs.tap("resid_attn", Some(l), start + i, &b.x[i * dim..(i + 1) * dim]);
            }

            // --- MLP ---
            let x = &b.x;
            par_chunks_mut(pool, &mut b.xb[..t * dim], dim, &|i, o| k::rmsnorm(o, &x[i * dim..(i + 1) * dim], &lw.ffn_norm, c.norm_eps));
            for i in 0..t {
                obs.tap("ffn_norm", Some(l), start + i, &b.xb[i * dim..(i + 1) * dim]);
            }
            if let Some(h) = &c.hadamard {
                for i in 0..t {
                    h.transform(&mut b.xb[i * dim..(i + 1) * dim]);
                }
            }
            if let Some(r) = &lw.moe {
                if r.pred.is_some() {
                    s.moe_prev[l * dim..(l + 1) * dim].copy_from_slice(&b.xb[(t - 1) * dim..t * dim]);
                }
                moe_batch(pool, c, w, b, l, lw, r, t);
            } else {
                k::linear_many_batch_on(pool, &mut [&mut b.hb[..t * hidden], &mut b.hb2[..t * hidden]], &b.xb[..t * dim], &[&lw.w_gate, &lw.w_up], t);
                let hb2 = &b.hb2;
                par_chunks_mut(pool, &mut b.hb[..t * hidden], hidden, &|i, g| activate(c, g, &hb2[i * hidden..(i + 1) * hidden]));
                for i in 0..t {
                    obs.tap("swiglu", Some(l), start + i, &b.hb[i * hidden..(i + 1) * hidden]);
                }
                if let Some(h) = &c.hadamard {
                    for i in 0..t {
                        h.transform(&mut b.hb[i * hidden..(i + 1) * hidden]);
                    }
                }
                k::linear_batch_on(pool, &mut b.xb[..t * dim], &b.hb[..t * hidden], &lw.w_down, t);
            }
            if let Some(n) = &lw.post_ffn_norm {
                par_chunks_mut(pool, &mut b.xb[..t * dim], dim, &|_, o| k::rmsnorm_inplace(o, n, c.norm_eps));
            }
            for i in 0..t {
                obs.tap("ffn_out", Some(l), start + i, &b.xb[i * dim..(i + 1) * dim]);
            }
            let xb = &b.xb;
            par_chunks_mut(pool, &mut b.x[..t * dim], dim, &|i, x| k::add_inplace(x, &xb[i * dim..(i + 1) * dim]));
            for i in 0..t {
                obs.tap("resid_ffn", Some(l), start + i, &b.x[i * dim..(i + 1) * dim]);
            }

            // --- per-layer embedding (Gemma 4) ---
            if let Some(p) = &lw.ple {
                let (pd, n) = (c.ple_dim, c.n_layers * c.ple_dim);
                k::linear_batch_on(pool, &mut b.ple_g[..t * pd], &b.x[..t * dim], &p.inp_gate, t);
                let ple_in = &b.ple_in;
                par_chunks_mut(pool, &mut b.ple_g[..t * pd], pd, &|i, g| k::gelu_tanh(g, &ple_in[i * n + l * pd..i * n + (l + 1) * pd]));
                k::linear_batch_on(pool, &mut b.xb[..t * dim], &b.ple_g[..t * pd], &p.proj, t);
                par_chunks_mut(pool, &mut b.xb[..t * dim], dim, &|_, o| k::rmsnorm_inplace(o, &p.post_norm, c.norm_eps));
                for i in 0..t {
                    obs.tap("ple_out", Some(l), start + i, &b.xb[i * dim..(i + 1) * dim]);
                }
                let xb = &b.xb;
                par_chunks_mut(pool, &mut b.x[..t * dim], dim, &|i, x| k::add_inplace(x, &xb[i * dim..(i + 1) * dim]));
            }
            if let Some(sc) = lw.out_scale {
                par_chunks_mut(pool, &mut b.x[..t * dim], dim, &|_, x| k::scale_inplace(x, sc));
            }
            for i in 0..t {
                obs.tap("layer_out", Some(l), start + i, &b.x[i * dim..(i + 1) * dim]);
            }
        }

        if let Some(m) = &w.looped {
            dory2::run(pool, c, m, s, b, start, t, obs);
        }
        let cls = w.classifier.as_ref().unwrap_or(&w.token_embedding);
        let logits_from = match want {
            Rows::From(f) => f,
            Rows::Select(sel) => {
                // The selected rows, normed and gathered in front of `xb`,
                // then one batched classifier product over them.
                let n = sel.len();
                b.logits.resize(n * c.vocab_size, 0.0);
                if n == 0 {
                    return &b.logits;
                }
                for (j, &i) in sel.iter().enumerate() {
                    let (x, xb) = (&b.x[i * dim..(i + 1) * dim], &mut b.xb[j * dim..(j + 1) * dim]);
                    k::rmsnorm(xb, x, &w.final_norm, c.norm_eps);
                }
                let x = &b.xb[..n * dim];
                if let Some(h) = &c.hadamard {
                    for j in 0..n {
                        h.transform_into(&x[j * dim..(j + 1) * dim], &mut b.xh[j * dim..(j + 1) * dim]);
                    }
                    k::linear_batch_on(pool, &mut b.logits, &b.xh[..n * dim], cls, n);
                } else {
                    k::linear_batch_on(pool, &mut b.logits, x, cls, n);
                }
                if let Some(cap) = c.logit_softcap {
                    let v = c.vocab_size;
                    par_chunks_mut(pool, &mut b.logits, v, &|_, r| k::softcap(r, cap));
                }
                return &b.logits;
            }
        };
        if logits_from + 1 == t {
            // Only the last token's logits are needed to continue generating.
            let last = &b.x[(t - 1) * dim..t * dim];
            s.x.copy_from_slice(last);
            k::rmsnorm_inplace(&mut s.x, &w.final_norm, c.norm_eps);
            obs.tap("final_norm", None, start + t - 1, &s.x);
            if let Some(h) = &c.hadamard {
                h.transform_into(&s.x, &mut s.xh[..dim]);
                k::linear_on(pool, &mut s.logits, &s.xh[..dim], cls);
            } else {
                k::linear_on(pool, &mut s.logits, &s.x, cls);
            }
            if let Some(cap) = c.logit_softcap {
                k::softcap(&mut s.logits, cap);
            }
            obs.tap("logits", None, start + t - 1, &s.logits);
            return &s.logits;
        }
        // Several positions: normalise those rows in place and run the
        // classifier over all of them as one batched product.
        let rows = t - logits_from;
        for i in logits_from..t {
            k::rmsnorm_inplace(&mut b.x[i * dim..(i + 1) * dim], &w.final_norm, c.norm_eps);
        }
        b.logits.resize(rows * c.vocab_size, 0.0);
        if let Some(h) = &c.hadamard {
            for i in 0..rows {
                h.transform_into(&b.x[(logits_from + i) * dim..(logits_from + i + 1) * dim], &mut b.xh[i * dim..(i + 1) * dim]);
            }
            k::linear_batch_on(pool, &mut b.logits, &b.xh[..rows * dim], cls, rows);
        } else {
            k::linear_batch_on(pool, &mut b.logits, &b.x[logits_from * dim..t * dim], cls, rows);
        }
        if let Some(cap) = c.logit_softcap {
            let v = c.vocab_size;
            par_chunks_mut(pool, &mut b.logits, v, &|_, r| k::softcap(r, cap));
        }
        &b.logits
    }
}

#[cfg(test)]
mod tests {
    use super::put_ring;
    use crate::model::kvcache::{KvBuf, KvCache};

    /// The handover's one arithmetic hazard: a sliding layer's ring wraps,
    /// and the rows must land at `pos % rows` while the untaken slots stay
    /// as they were. The full layer is the same function with `cap >= n`.
    #[test]
    fn device_cache_lands_in_the_ring() {
        let floats = |b: &KvBuf| (0..b.len()).map(|i| b.at(i)).collect::<Vec<f32>>();
        let filled = |n: usize, v: f32| {
            let mut b = KvBuf::zeros(KvCache::F32, n);
            b.store(0, &vec![v; n]);
            b
        };
        let (cap, kv, n) = (16, 2, 8);
        let src: Vec<f32> = (0..n * kv).map(|i| i as f32).collect();
        let mut dst = KvBuf::zeros(KvCache::F32, cap * kv);
        put_ring(&mut dst, 0, cap, kv, n, &src);
        assert_eq!(&floats(&dst)[..n * kv], &src[..], "a full layer is contiguous");

        // 2048 positions into a 768-slot ring (Gemma 4's sliding case), in
        // miniature: 8 into 3. Position p goes to slot p % 3.
        let (cap, kv, n) = (3, 1, 8);
        let src: Vec<f32> = (0..n * kv).map(|i| i as f32).collect();
        let mut dst = filled(cap * kv, -1.0);
        put_ring(&mut dst, 0, cap, kv, n, &src);
        for p in n - cap..n {
            assert_eq!(dst.at((p % cap) * kv), src[(p - (n - cap)) * kv], "position {p}");
        }

        // Fewer tokens than slots: 0..n, the rest untouched; at an offset
        // (a later layer) and in f16 (small integers are exact).
        for kind in [KvCache::F32, KvCache::F16] {
            let mut dst = KvBuf::zeros(kind, 6);
            dst.store(0, &[-1.0; 6]);
            put_ring(&mut dst, 2, 4, 1, 2, &[7.0, 8.0]);
            assert_eq!(floats(&dst), vec![-1.0, -1.0, 7.0, 8.0, -1.0, -1.0], "{}", kind.name());
        }
    }

    /// One attention layer of `nh` heads of `hs` on `nkv` K/V heads.
    #[cfg(target_arch = "aarch64")]
    fn one_attention_layer(nh: usize, nkv: usize, hs: usize) -> super::super::config::Config {
        use super::super::config::{Activation, Config, RopeLayout};
        let mut c = Config {
            dim: nh * hs,
            hidden_dim: 4 * nh * hs,
            n_layers: 1,
            n_heads: nh,
            n_kv_heads: nkv,
            head_dim: hs,
            vocab_size: 1,
            seq_len: 1024,
            rope_theta: 10000.0,
            rope_layout: RopeLayout::AdjacentPairs,
            norm_eps: 1e-5,
            layers: Vec::new(),
            qk_norm: false,
            output_gate: false,
            q_gate: false,
            gate_elems: false,
            moe: None,
            mrope: [0; 3],
            delta: Default::default(),
            sandwich_norm: false,
            head_dims: Vec::new(),
            hidden_dims: Vec::new(),
            kv_source: Vec::new(),
            attn_scale: None,
            embed_scale: 1.0,
            logit_softcap: None,
            hadamard: None,
            v_norm: false,
            activation: Activation::SwiGlu,
            ple_dim: 0,
        };
        c.all_attention(10000.0, RopeLayout::AdjacentPairs, Vec::new());
        c
    }

    /// Decode's chunked attention in a sliding layer of wide heads, read
    /// from a ring that has wrapped, against numpy (the
    /// `window_attention_256_*` cases): eight heads on one K/V head, so the
    /// items split the queries too, with and without a pool.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn chunked_window_matches_numpy() {
        use super::super::config::LayerKind;
        use super::{Ring, attention_chunked};
        use crate::model::kvcache::with_kv;
        use crate::pool::ThreadPool;
        use crate::testutil::{golden, max_errors, read_npy};
        let Some(root) = golden("kernels") else { return };
        let pool = ThreadPool::new(&[0, 1, 2, 3]).unwrap();
        let (hs, nh, mut cases) = (256usize, 8usize, 0);
        for pos in [510usize, 511, 512, 599] {
            let dir = root.join(format!("window_attention_{hs}_n600_p{pos}_w512"));
            let arr = |name: &str| read_npy(&dir.join(format!("{name}.npy"))).1;
            let (q, k, v, want) = (arr("q"), arr("k"), arr("v"), arr("out"));
            let mut c = one_attention_layer(nh, 1, hs);
            match &mut c.layers[0] {
                LayerKind::Attention { window, .. } => *window = Some(512),
                _ => unreachable!(),
            }
            // Head h's query is scaled by 1 for even h and 0 for odd: numpy's
            // answer, and the plain mean of the window's values.
            let qs: Vec<f32> = (0..nh).flat_map(|h| q.iter().map(move |x| if h % 2 == 0 { *x } else { 0.0 })).collect();
            let first = (pos + 1).saturating_sub(512);
            let mean: Vec<f32> = (0..hs).map(|j| ((first..=pos).map(|t| f64::from(v[t * hs + j])).sum::<f64>() / (pos + 1 - first) as f64) as f32).collect();
            let cap = 520;
            let (mut kb, mut vb) = (KvBuf::zeros(KvCache::F32, cap * hs), KvBuf::zeros(KvCache::F32, cap * hs));
            for t in 0..=pos {
                kb.store(t % cap * hs, &k[t * hs..(t + 1) * hs]);
                vb.store(t % cap * hs, &v[t * hs..(t + 1) * hs]);
            }
            for pool in [None, Some(&pool)] {
                let mut out = vec![f32::NAN; nh * hs];
                with_kv!(kb.view(0), vb.view(0), |kc, vc| attention_chunked(pool, &c, 0, &mut out, &qs, kc, vc, pos, Ring::new(cap, pos)));
                for (h, o) in out.chunks_exact(hs).enumerate() {
                    let (_, rel) = max_errors(o, if h % 2 == 0 { &want } else { &mean });
                    assert!(rel < 1e-5, "pos {pos} head {h} pool {}: rel {rel:.2e}", pool.is_some());
                }
                cases += 1;
            }
        }
        println!("chunked window attention: {cases} cases match numpy");
    }

    /// The few-row path ([`super::attention_rows_chunked`], a duplex step's
    /// two rows) against decode's chunked attention ([`super::attention_chunked`],
    /// itself checked against numpy through its parts): every row, every
    /// head, bit for bit. Starts on and around chunk edges (64: the first row
    /// has one whole chunk; 127: its last chunk is whole, so it has no tail),
    /// 1 to 4 rows, both cache formats, head sizes 128 (LFM3), 64, and
    /// Gemma 4's 256 and 512, with and without a pool.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn few_rows_equal_decode_bit_for_bit() {
        use super::{Ring, attention_chunked, attention_rows_chunked};
        use crate::model::kvcache::with_kv;
        use crate::pool::ThreadPool;
        let pool = ThreadPool::new(&[0, 1, 2, 3]).unwrap();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        let mut cases = 0;
        for hs in [128usize, 64, 256, 512] {
            let (nh, nkv) = (16usize, 4usize);
            let c = one_attention_layer(nh, nkv, hs);
            let (kv_dim, qd, n) = (nkv * hs, nh * hs, 700usize);
            // Keys scaled up so the softmax is peaked and the chunk maxima differ.
            let keys: Vec<f32> = (0..n * kv_dim).map(|_| 4.0 * rnd()).collect();
            let values: Vec<f32> = (0..n * kv_dim).map(|_| rnd()).collect();
            for kv in [KvCache::F32, KvCache::F16, KvCache::Q8_0] {
                let (mut kb, mut vb) = (KvBuf::zeros(kv, n * kv_dim), KvBuf::zeros(kv, n * kv_dim));
                kb.store(0, &keys);
                vb.store(0, &values);
                for start in [64usize, 65, 126, 127, 128, 191, 255, 256, 640] {
                    for t in 1..=4 {
                        let q: Vec<f32> = (0..t * qd).map(|_| rnd()).collect();
                        for pool in [None, Some(&pool)] {
                            let mut got = vec![f32::NAN; t * qd];
                            let mut want = vec![f32::NAN; t * qd];
                            with_kv!(kb.view(0), vb.view(0), |kc, vc| {
                                attention_rows_chunked(pool, &c, 0, &mut got, &q, kc, vc, start, t);
                                for i in 0..t {
                                    let r = i * qd..(i + 1) * qd;
                                    attention_chunked(pool, &c, 0, &mut want[r.clone()], &q[r], kc, vc, start + i, Ring::new(n, start + i));
                                }
                            });
                            for (j, (g, w)) in got.iter().zip(&want).enumerate() {
                                assert!(
                                    g.to_bits() == w.to_bits(),
                                    "hs {hs} {kv:?} start {start} t {t} pool {}: row {} element {}: {g} against decode's {w}",
                                    pool.is_some(),
                                    j / qd,
                                    j % qd
                                );
                            }
                            cases += 1;
                        }
                    }
                }
            }
        }
        println!("few rows: {cases} cases equal decode bit for bit");
    }
}
