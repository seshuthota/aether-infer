//! A DFlash2 drafter (plans/lfm3-dflash2.md): a few attention layers that
//! draft a whole block of tokens in one pass, conditioned on the target's
//! hidden states at a few of its layers. Written from the authors' model
//! definition (github.com/z-lab/dflash) and their description
//! (inco.ai/blog/dflash2).
//!
//! The file is a GGUF of architecture `dflash`. It has no embeddings and no
//! output layer: both are the target's.
//!
//! A pass takes the last certain token (the anchor, whose own hidden states
//! are not known yet) and `block - 1` mask tokens. Every layer attends from
//! the block to the context (keys and values made from the target's hidden
//! states, cached) and to the whole block, without a causal mask. Around
//! each attention and FFN sits a two-tap convolution over the block whose
//! coefficients depend on the input. The selector then walks the block: at
//! each position it takes, of the output layer's best `top_k` tokens, the
//! one that scores best after the token chosen before it.

use super::config::Config;
use super::gguf::{floats, matrix, vector};
use super::transformer::{Observer, Transformer};
use crate::aligned::AlignedBuf;
use crate::format::gguf::{Gguf, Value};
use crate::kernels as k;
use crate::pool::{ThreadPool, par_chunks_mut};
use crate::weight::Weight;
use std::io;
use std::path::Path;

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Taps of the block convolution (the only size released; checked at load).
const TAPS: usize = 2;

/// The convolution around one sublayer: `out[i][c] = Σ_t (base[t][c] +
/// dynamic[i][t][c / group]) · x[i - t][c]`, before the sublayer and, with
/// coefficients of their own from the same projection, after it.
pub(super) struct Conv {
    /// `[before / after, tap, dim]`.
    pub(super) base: AlignedBuf,
    /// `[before / after, tap, dim / group]` rows by dim.
    pub(super) proj: Weight,
}

pub(super) struct Layer {
    pub(super) attn_norm: AlignedBuf,
    pub(super) attn_conv: Conv,
    pub(super) wq: Weight,
    pub(super) wk: Weight,
    pub(super) wv: Weight,
    pub(super) wo: Weight,
    pub(super) q_norm: AlignedBuf,
    pub(super) k_norm: AlignedBuf,
    pub(super) ffn_norm: AlignedBuf,
    pub(super) ffn_conv: Conv,
    pub(super) w_gate: Weight,
    pub(super) w_up: Weight,
    pub(super) w_down: Weight,
}

pub struct DflashConfig {
    pub n_layers: usize,
    pub dim: usize,
    pub ffn: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub theta: f32,
    pub eps: f32,
    /// Tokens a pass runs: the anchor and `block - 1` drafts.
    pub block: usize,
    /// Channels that share a dynamic coefficient.
    pub group: usize,
    pub rank: usize,
    pub top_k: usize,
    pub mask_token: usize,
    /// The target layers (from 0) whose outputs are the context features.
    pub target_layers: Vec<usize>,
}

pub struct Dflash {
    pub config: DflashConfig,
    pub(super) fc: Weight,
    pub(super) ctx_norm: AlignedBuf,
    pub(super) out_norm: AlignedBuf,
    pub(super) layers: Vec<Layer>,
    pub(super) sel_hidden: Weight,
    pub(super) sel_pred: Weight,
    pub(super) sel_succ: Weight,
}

/// Collects the features of a traced target pass: for every token, the
/// outputs of the drafter's target layers one after another.
pub struct Features {
    layers: Vec<usize>,
    dim: usize,
    start: usize,
    pub rows: Vec<f32>,
}

impl Features {
    pub fn new(c: &DflashConfig) -> Features {
        Features::of(&c.target_layers, c.dim)
    }

    /// The outputs of `layers`, each `dim` wide.
    pub fn of(layers: &[usize], dim: usize) -> Features {
        Features { layers: layers.to_vec(), dim, start: 0, rows: Vec::new() }
    }

    /// Ready for a pass of `n` tokens from position `start`.
    pub fn reset(&mut self, start: usize, n: usize) {
        self.start = start;
        self.rows.clear();
        self.rows.resize(n * self.width(), 0.0);
    }

    /// Floats per token.
    pub fn width(&self) -> usize {
        self.layers.len() * self.dim
    }
}

impl Observer for Features {
    fn tap(&mut self, name: &str, layer: Option<usize>, pos: usize, data: &[f32]) {
        if name != "resid_ffn" {
            return;
        }
        if let Some(i) = self.layers.iter().position(|&l| Some(l) == layer) {
            let at = (pos - self.start) * self.width() + i * self.dim;
            self.rows[at..at + self.dim].copy_from_slice(data);
        }
    }
}

/// The context's keys and values, and one pass's scratch.
pub struct DflashState {
    /// Per layer `[seq, kv_dim]`; rows `.. len` are filled.
    keys: Vec<AlignedBuf>,
    values: Vec<AlignedBuf>,
    len: usize,
    x: AlignedBuf,
    xb: AlignedBuf,
    xc: AlignedBuf,
    dynamic: AlignedBuf,
    q: AlignedBuf,
    k: AlignedBuf,
    v: AlignedBuf,
    up: AlignedBuf,
    gate: AlignedBuf,
    logits: Vec<f32>,
}

impl DflashState {
    pub fn new(c: &DflashConfig, seq: usize) -> DflashState {
        let (b, kv, qd) = (c.block, c.n_kv_heads * c.head_dim, c.n_heads * c.head_dim);
        let bufs = |n: usize| (0..c.n_layers).map(|_| AlignedBuf::zeros(n)).collect();
        DflashState {
            keys: bufs(seq * kv),
            values: bufs(seq * kv),
            len: 0,
            x: AlignedBuf::zeros(b * c.dim),
            xb: AlignedBuf::zeros(b * c.dim.max(qd)),
            xc: AlignedBuf::zeros(b * c.dim),
            dynamic: AlignedBuf::zeros(b * 2 * TAPS * (c.dim / c.group)),
            q: AlignedBuf::zeros(b * qd),
            k: AlignedBuf::zeros(b * kv),
            v: AlignedBuf::zeros(b * kv),
            up: AlignedBuf::zeros(b * c.ffn),
            gate: AlignedBuf::zeros(b * c.ffn),
            logits: Vec::new(),
        }
    }

    /// Positions whose features the drafter has.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Forgets the context from position `len` on.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }
}

/// Side 0 (before the sublayer) or 1 (after it) of a block convolution.
/// The taps do not reach before the block.
fn convolve(pool: Option<&ThreadPool>, out: &mut [f32], x: &[f32], conv: &Conv, dynamic: &[f32], side: usize, dim: usize, group: usize) {
    let groups = dim / group;
    let per = 2 * TAPS * groups;
    par_chunks_mut(pool, out, dim, &|i, o| {
        o.fill(0.0);
        for tap in 0..TAPS.min(i + 1) {
            let x = &x[(i - tap) * dim..][..dim];
            let base = &conv.base[(side * TAPS + tap) * dim..][..dim];
            let dy = &dynamic[i * per + (side * TAPS + tap) * groups..][..groups];
            for (g, &d) in dy.iter().enumerate() {
                let r = g * group..(g + 1) * group;
                for ((o, &x), &b) in o[r.clone()].iter_mut().zip(&x[r.clone()]).zip(&base[r]) {
                    *o += (b + d) * x;
                }
            }
        }
    });
}

/// The indices of the `n` largest values, best first; a NaN counts as the
/// smallest.
fn top(values: &[f32], n: usize) -> Vec<usize> {
    let value = |i: usize| if values[i].is_nan() { f32::NEG_INFINITY } else { values[i] };
    let mut best: Vec<usize> = Vec::with_capacity(n + 1);
    for i in 0..values.len() {
        let v = value(i);
        if best.len() == n && v <= value(best[n - 1]) {
            continue;
        }
        let at = best.partition_point(|&j| value(j) >= v);
        best.insert(at, i);
        best.truncate(n);
    }
    best
}

/// Receives a pass's intermediates by name when a test traces it.
pub(crate) type Trace<'a> = Option<&'a mut dyn FnMut(&str, &[f32])>;

fn tap(trace: &mut Trace<'_>, name: &str, v: &[f32]) {
    if let Some(f) = trace.as_deref_mut() {
        f(name, v);
    }
}

impl Dflash {
    /// Opens a DFlash2 drafter GGUF and checks it against `target`.
    pub fn load(path: impl AsRef<Path>, target: &Config) -> io::Result<Dflash> {
        let path = path.as_ref();
        let g = Gguf::open(path)?;
        let arch = g.get("general.architecture").and_then(Value::as_str).ok_or_else(|| bad("no general.architecture".into()))?;
        if arch != "dflash" {
            return Err(bad(format!("{path:?} has architecture {arch:?}, not a DFlash drafter (dflash)")));
        }
        let key = |k: &str| g.get(&format!("dflash.{k}"));
        let num = |k: &str| key(k).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| bad(format!("missing dflash.{k}")));
        let real = |k: &str| key(k).and_then(Value::as_f64).map(|v| v as f32).ok_or_else(|| bad(format!("missing dflash.{k}")));
        // Without the selector's keys it is a first-generation DFlash (or
        // another head on the same backbone).
        if key("selector_rank").is_none() || key("conv_kernel_size").is_none() {
            return Err(bad(format!("{path:?} is a DFlash drafter without DFlash2's convolution and selector")));
        }
        // The file counts hidden states: entry l is the output of layer l - 1.
        let target_layers: Vec<usize> = key("target_layers")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("missing dflash.target_layers".into()))?
            .iter()
            .map(|v| v.as_u64().filter(|&l| l >= 1 && l as usize <= target.n_layers).map(|l| l as usize - 1))
            .collect::<Option<_>>()
            .ok_or_else(|| bad(format!("dflash.target_layers outside the target's {} layers", target.n_layers)))?;
        // The DSP hands the layers' outputs over in the model's order.
        if !target_layers.is_sorted_by(|a, b| a < b) {
            return Err(bad(format!("dflash.target_layers {target_layers:?} do not ascend")));
        }
        let mask_token = g
            .get("tokenizer.ggml.mask_token_id")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .filter(|&t| t < target.vocab_size)
            .ok_or_else(|| bad("no mask token of the target's vocabulary".into()))?;
        let c = DflashConfig {
            n_layers: num("block_count")?,
            dim: num("embedding_length")?,
            ffn: num("feed_forward_length")?,
            n_heads: num("attention.head_count")?,
            n_kv_heads: num("attention.head_count_kv")?,
            head_dim: num("attention.key_length")?,
            theta: real("rope.freq_base")?,
            eps: real("attention.layer_norm_rms_epsilon")?,
            block: num("block_size")?,
            group: num("conv_group_size")?,
            rank: num("selector_rank")?,
            top_k: num("selector_top_k")?,
            mask_token,
            target_layers,
        };
        if c.dim != target.dim {
            return Err(bad(format!("the drafter is {} wide, the target {}", c.dim, target.dim)));
        }
        if num("conv_kernel_size")? != TAPS {
            return Err(bad(format!("a convolution of {} taps, expected {TAPS}", num("conv_kernel_size")?)));
        }
        let sizes = [c.n_layers, c.n_heads, c.n_kv_heads, c.head_dim, c.group, c.rank, c.target_layers.len()];
        if sizes.contains(&0)
            || c.block < 2
            || !c.dim.is_multiple_of(c.group)
            || !c.n_heads.is_multiple_of(c.n_kv_heads)
            || !(1..=target.vocab_size).contains(&c.top_k)
        {
            return Err(bad(format!("{path:?}: sizes that do not fit together")));
        }
        let (qd, kv, groups) = (c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim, c.dim / c.group);
        let vec = |n: &str, len: usize| vector(&g, n, len)?.ok_or_else(|| bad(format!("missing {n}")));
        let layers = (0..c.n_layers)
            .map(|l| {
                let p = |n: &str| format!("blk.{l}.{n}");
                let conv = |n: &str| -> io::Result<Conv> {
                    Ok(Conv {
                        base: floats(&g, &p(&format!("{n}_conv_base")), 2 * TAPS * c.dim)?,
                        proj: matrix(&g, &p(&format!("{n}_conv_proj.weight")), 2 * TAPS * groups, c.dim)?,
                    })
                };
                Ok(Layer {
                    attn_norm: vec(&p("attn_norm.weight"), c.dim)?,
                    attn_conv: conv("attn")?,
                    wq: matrix(&g, &p("attn_q.weight"), qd, c.dim)?,
                    wk: matrix(&g, &p("attn_k.weight"), kv, c.dim)?,
                    wv: matrix(&g, &p("attn_v.weight"), kv, c.dim)?,
                    wo: matrix(&g, &p("attn_output.weight"), c.dim, qd)?,
                    q_norm: vec(&p("attn_q_norm.weight"), c.head_dim)?,
                    k_norm: vec(&p("attn_k_norm.weight"), c.head_dim)?,
                    ffn_norm: vec(&p("ffn_norm.weight"), c.dim)?,
                    ffn_conv: conv("ffn")?,
                    w_gate: matrix(&g, &p("ffn_gate.weight"), c.ffn, c.dim)?,
                    w_up: matrix(&g, &p("ffn_up.weight"), c.ffn, c.dim)?,
                    w_down: matrix(&g, &p("ffn_down.weight"), c.dim, c.ffn)?,
                })
            })
            .collect::<io::Result<_>>()?;
        Ok(Dflash {
            fc: matrix(&g, "fc.weight", c.dim, c.target_layers.len() * c.dim)?,
            ctx_norm: vec("enc.output_norm.weight", c.dim)?,
            out_norm: vec("output_norm.weight", c.dim)?,
            layers,
            sel_hidden: matrix(&g, "selector_hidden.weight", c.rank, c.dim)?,
            sel_pred: matrix(&g, "selector_predecessor.weight", target.vocab_size, c.rank)?,
            sel_succ: matrix(&g, "selector_successor.weight", target.vocab_size, c.rank)?,
            config: c,
        })
    }

    /// Adds the context of positions `st.len() ..`: the target's features
    /// (`[n, target layers · dim]`, [`Features`]) through the projection
    /// into every layer's keys and values.
    pub fn push(&self, pool: Option<&ThreadPool>, st: &mut DflashState, feats: &[f32]) {
        let c = &self.config;
        let (dim, hs, kv) = (c.dim, c.head_dim, c.n_kv_heads * c.head_dim);
        let width = c.target_layers.len() * dim;
        assert!(feats.len().is_multiple_of(width), "{} features, not rows of {width}", feats.len());
        let n = feats.len() / width;
        if n == 0 {
            return;
        }
        let start = st.len;
        assert!((start + n) * kv <= st.keys[0].len(), "the drafter's context is full");
        let mut raw = AlignedBuf::zeros(n * dim);
        let mut ctx = AlignedBuf::zeros(n * dim);
        k::linear_batch_on(pool, &mut raw, feats, &self.fc, n);
        par_chunks_mut(pool, &mut ctx, dim, &|i, o| k::rmsnorm(o, &raw[i * dim..(i + 1) * dim], &self.ctx_norm, c.eps));
        for (l, lw) in self.layers.iter().enumerate() {
            let at = start * kv..(start + n) * kv;
            let (keys, values) = (&mut st.keys[l][at.clone()], &mut st.values[l][at]);
            k::linear_many_batch_on(pool, &mut [&mut *keys, values], &ctx, &[&lw.wk, &lw.wv], n);
            par_chunks_mut(pool, keys, kv, &|i, r| {
                k::rmsnorm_heads(r, &lw.k_norm, hs, c.eps);
                k::rope_halves(r, start + i, hs, c.theta);
            });
        }
        st.len += n;
    }

    /// Up to `want` tokens to follow `anchor`, the token at position
    /// `st.len()` (certain, not yet through the target); fewer near the end
    /// of the context, where the anchor and its drafts must still fit.
    pub fn draft(&self, target: &Transformer, st: &mut DflashState, anchor: usize, want: usize) -> Vec<usize> {
        self.draft_traced(target, st, anchor, want, None)
    }

    pub(crate) fn draft_traced(&self, target: &Transformer, st: &mut DflashState, anchor: usize, want: usize, trace: Trace<'_>) -> Vec<usize> {
        self.walk(&self.lattice(target, st, anchor, want, trace), anchor)
    }

    /// The selector's walk over a block: at each position the candidate
    /// that scores best after the one before it.
    pub fn walk(&self, lat: &Lattice, anchor: usize) -> Vec<usize> {
        let mut last = anchor;
        let step = |i: usize| {
            let s = self.scores(lat, i, last);
            last = lat.cands[i][k::argmax(&s)];
            last
        };
        (0..lat.cands.len()).map(step).collect()
    }

    /// The block after `anchor` for [`Dflash::tree`], as [`Dflash::draft`]
    /// runs it.
    pub fn block(&self, target: &Transformer, st: &mut DflashState, anchor: usize, want: usize) -> Lattice {
        self.lattice(target, st, anchor, want, None)
    }

    fn lattice(&self, target: &Transformer, st: &mut DflashState, anchor: usize, want: usize, mut trace: Trace<'_>) -> Lattice {
        let c = &self.config;
        let seq = st.keys[0].len() / (c.n_kv_heads * c.head_dim);
        let want = want.min(c.block - 1).min(seq.saturating_sub(st.len + 1));
        if want == 0 {
            return Lattice { cands: Vec::new(), logits: Vec::new(), gates: Vec::new() };
        }
        let (dim, hs, b) = (c.dim, c.head_dim, c.block);
        let (qd, kv, per_kv) = (c.n_heads * hs, c.n_kv_heads * hs, c.n_heads / c.n_kv_heads);
        let (tw, pool, start) = (&target.weights, target.pool(), st.len);
        let DflashState { keys, values, x, xb, xc, dynamic, q, k: bk, v: bv, up, gate, logits, .. } = st;
        // The whole block always runs: a position attends to the masks
        // after it, as in training.
        for (i, row) in x.chunks_exact_mut(dim).enumerate() {
            tw.token_embedding.row_f32(if i == 0 { anchor } else { c.mask_token }, row);
        }
        for (l, lw) in self.layers.iter().enumerate() {
            par_chunks_mut(pool, &mut xb[..b * dim], dim, &|i, o| k::rmsnorm(o, &x[i * dim..(i + 1) * dim], &lw.attn_norm, c.eps));
            k::linear_batch_on(pool, dynamic, &xb[..b * dim], &lw.attn_conv.proj, b);
            convolve(pool, xc, &xb[..b * dim], &lw.attn_conv, dynamic, 0, dim, c.group);
            k::linear_many_batch_on(pool, &mut [&mut *q, &mut *bk, &mut *bv], xc, &[&lw.wq, &lw.wk, &lw.wv], b);
            par_chunks_mut(pool, q, qd, &|i, r| {
                k::rmsnorm_heads(r, &lw.q_norm, hs, c.eps);
                k::rope_halves(r, start + i, hs, c.theta);
            });
            par_chunks_mut(pool, bk, kv, &|i, r| {
                k::rmsnorm_heads(r, &lw.k_norm, hs, c.eps);
                k::rope_halves(r, start + i, hs, c.theta);
            });
            let (ck, cv) = (&keys[l], &values[l]);
            let (q, bk, bv) = (&*q, &*bk, &*bv);
            par_chunks_mut(pool, &mut xb[..b * qd], per_kv * hs, &|j, o| {
                let (i, h) = (j / c.n_kv_heads, j % c.n_kv_heads);
                let row = |ctx: &'_ [f32], own: &'_ [f32], p: usize| -> *const [f32] {
                    let (buf, p) = if p < start { (ctx, p) } else { (own, p - start) };
                    &buf[p * kv + h * hs..][..hs]
                };
                // SAFETY: `row` returns slices of buffers borrowed for the
                // whole call.
                let (kr, vr) = (|p: usize| unsafe { &*row(ck, bk, p) }, |p: usize| unsafe { &*row(cv, bv, p) });
                let mut scores = vec![0.0; per_kv * (start + b)];
                k::attention_group(o, &q[i * qd + h * per_kv * hs..][..per_kv * hs], hs, kr, vr, start + b - 1, &mut scores);
            });
            k::linear_batch_on(pool, xc, &xb[..b * qd], &lw.wo, b);
            convolve(pool, &mut xb[..b * dim], xc, &lw.attn_conv, dynamic, 1, dim, c.group);
            k::add_inplace(x, &xb[..b * dim]);

            par_chunks_mut(pool, &mut xb[..b * dim], dim, &|i, o| k::rmsnorm(o, &x[i * dim..(i + 1) * dim], &lw.ffn_norm, c.eps));
            k::linear_batch_on(pool, dynamic, &xb[..b * dim], &lw.ffn_conv.proj, b);
            convolve(pool, xc, &xb[..b * dim], &lw.ffn_conv, dynamic, 0, dim, c.group);
            k::linear_many_batch_on(pool, &mut [&mut *gate, &mut *up], xc, &[&lw.w_gate, &lw.w_up], b);
            par_chunks_mut(pool, gate, c.ffn, &|i, g| k::swiglu(g, &up[i * c.ffn..(i + 1) * c.ffn]));
            k::linear_batch_on(pool, xc, gate, &lw.w_down, b);
            convolve(pool, &mut xb[..b * dim], xc, &lw.ffn_conv, dynamic, 1, dim, c.group);
            k::add_inplace(x, &xb[..b * dim]);
            tap(&mut trace, &format!("L{l}"), x);
        }
        // The drafts are rows 1 ..; the anchor's own row predicts nothing.
        let hidden = &mut xb[..want * dim];
        par_chunks_mut(pool, hidden, dim, &|i, o| k::rmsnorm(o, &x[(i + 1) * dim..(i + 2) * dim], &self.out_norm, c.eps));
        tap(&mut trace, "hidden", hidden);
        let vocab = target.config.vocab_size;
        logits.resize(want * vocab, 0.0);
        k::linear_batch_on(pool, logits, hidden, tw.classifier.as_ref().unwrap_or(&tw.token_embedding), want);
        let mut gates = vec![0.0; want * c.rank];
        k::linear_batch_on(pool, &mut gates, hidden, &self.sel_hidden, want);
        let mut best = vec![Vec::new(); want];
        par_chunks_mut(pool, &mut best, 1, &|i, o| o[0] = top(&logits[i * vocab..(i + 1) * vocab], c.top_k));

        let at = best.iter().enumerate().map(|(i, b)| b.iter().map(|&t| logits[i * vocab + t]).collect()).collect();
        Lattice { cands: best, logits: at, gates }
    }

    /// The selector's scores of draft position `i`'s candidates after the
    /// token `prev`: their logits plus the pair's low-rank term.
    fn scores(&self, lat: &Lattice, i: usize, prev: usize) -> Vec<f32> {
        let rank = self.config.rank;
        let (mut pred, mut succ) = (vec![0.0; rank], vec![0.0; rank]);
        self.sel_pred.row_f32(prev, &mut pred);
        for (p, g) in pred.iter_mut().zip(&lat.gates[i * rank..(i + 1) * rank]) {
            *p *= g;
        }
        let score = |(&t, &l): (&usize, &f32)| {
            self.sel_succ.row_f32(t, &mut succ);
            l + pred.iter().zip(&succ).map(|(a, b)| a * b).sum::<f32>()
        };
        lat.cands[i].iter().zip(&lat.logits[i]).map(score).collect()
    }

    /// The best `n` continuations of `anchor` as a tree, most probable
    /// path first: a node's probability is its parent's times the softmax
    /// of the selector's scores over its position's candidates. Every
    /// prefix of the result is the best smaller tree.
    pub fn tree(&self, lat: &Lattice, anchor: usize, n: usize) -> Vec<Node> {
        let mut nodes: Vec<Node> = Vec::with_capacity(n);
        // Not yet taken: (log-probability, node).
        let mut open: Vec<(f32, Node)> = Vec::new();
        let expand = |open: &mut Vec<(f32, Node)>, parent: Option<usize>, prev: usize, depth: usize, lp: f32| {
            if depth == lat.cands.len() {
                return;
            }
            let s = self.scores(lat, depth, prev);
            let most = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let z = most + s.iter().map(|v| (v - most).exp()).sum::<f32>().ln();
            open.extend(lat.cands[depth].iter().zip(&s).map(|(&token, v)| (lp + v - z, Node { token, parent, depth })));
        };
        expand(&mut open, None, anchor, 0, 0.0);
        while nodes.len() < n && !open.is_empty() {
            let at = (1..open.len()).fold(0, |b, i| if open[i].0 > open[b].0 { i } else { b });
            let (lp, node) = open.swap_remove(at);
            nodes.push(node);
            expand(&mut open, Some(nodes.len() - 1), node.token, node.depth + 1, lp);
        }
        nodes
    }
}

/// One drafted block before the selector: every position's best tokens.
pub struct Lattice {
    /// Per draft position its candidates, the largest logit first.
    pub cands: Vec<Vec<usize>>,
    pub(super) logits: Vec<Vec<f32>>,
    /// The selector's gates, `[positions, rank]`.
    pub(super) gates: Vec<f32>,
}

/// A token of a draft tree ([`Dflash::tree`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Node {
    pub token: usize,
    /// Its parent's index in the tree; the anchor's children have none.
    pub parent: Option<usize>,
    /// 0 for the anchor's children.
    pub depth: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::safetensors::SafeTensors;
    use crate::testutil::max_errors;

    #[test]
    fn top_keeps_the_best_in_order() {
        assert_eq!(top(&[1.0, 5.0, 3.0, 5.0, -1.0, 4.0], 4), [1, 3, 5, 2]);
        assert_eq!(top(&[2.0, 1.0], 2), [0, 1]);
        assert_eq!(top(&[1.0, f32::NAN, 3.0, 2.0], 2), [2, 3]);
        assert_eq!(top(&[f32::NAN, 1.0], 2), [1, 0]);
    }

    fn host(rel: &str) -> Option<std::path::PathBuf> {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../hostdata").join(rel);
        p.exists().then_some(p)
    }

    fn values(st: &SafeTensors, name: &str) -> Vec<f32> {
        crate::model::gguf::tests::ref_tensor(st, name).1
    }

    /// The drafter on the target features the authors' PyTorch model was
    /// given (tools/hf_dump_lfm3_dflash.py): every layer's output, the
    /// final hidden states and the chosen path, for three prompts.
    #[test]
    fn dflash_matches_the_authors_model() {
        let (Some(tp), Some(dp), Some(rp)) = (host("gguf/LFM3-1.7B-BF16.gguf"), host("lfm3/LFM3-1.7B-DFlash2-BF16.gguf"), host("lfm3/dflash-ref.safetensors"))
        else {
            return;
        };
        let (c, w, _) = crate::model::gguf::load(tp, 256).unwrap();
        let target = Transformer::new(c, w);
        let d = Dflash::load(dp, &target.config).unwrap();
        let st = SafeTensors::open(rp).unwrap();
        for name in ["math", "code", "story"] {
            let get = |k: &str| values(&st, &format!("{name}.{k}"));
            let n = get("n_prompt")[0] as usize;
            let ids: Vec<usize> = get("ids").iter().map(|&x| x as usize).collect();
            let mut s = DflashState::new(&d.config, 256);
            // In two parts, as a generation adds them.
            let feats = get("feats");
            let cut = 5 * feats.len() / n;
            d.push(target.pool(), &mut s, &feats[..cut]);
            d.push(target.pool(), &mut s, &feats[cut..]);
            assert_eq!(s.len(), n);
            let mut check = |k: &str, got: &[f32]| {
                let (_, rel) = max_errors(got, &get(k));
                println!("{name} {k}: rel {rel:.2e}");
                assert!(rel < 1e-3, "{name} {k}: relative error {rel:.2e}");
            };
            let path = d.draft_traced(&target, &mut s, ids[n], usize::MAX, Some(&mut check));
            let want: Vec<usize> = get("path").iter().map(|&x| x as usize).collect();
            assert_eq!(path, want, "{name}: the drafted tokens");
        }
    }

    /// Greedy generation with drafts: the authors' tokens and the number
    /// accepted in every pass.
    #[test]
    fn dflash_accepts_what_the_authors_model_does() {
        let (Some(tp), Some(dp), Some(rp)) = (host("gguf/LFM3-1.7B-BF16.gguf"), host("lfm3/LFM3-1.7B-DFlash2-BF16.gguf"), host("lfm3/dflash-ref.safetensors"))
        else {
            return;
        };
        let (c, w, _) = crate::model::gguf::load(tp, 256).unwrap();
        let mut target = Transformer::new(c, w);
        let vocab = target.config.vocab_size;
        let d = Dflash::load(dp, &target.config).unwrap();
        let st = SafeTensors::open(rp).unwrap();
        for name in ["math", "code", "story"] {
            let get = |k: &str| values(&st, &format!("{name}.{k}")).iter().map(|&x| x as usize).collect::<Vec<_>>();
            let (want, accepted, n) = (get("ids"), get("accepted"), get("n_prompt")[0]);
            let mut s = DflashState::new(&d.config, 256);
            let mut f = Features::new(&d.config);
            let mut ids = want[..n].to_vec();
            f.reset(0, n);
            let first = k::argmax(target.forward_batch_traced(&ids, 0, &mut f));
            d.push(target.pool(), &mut s, &f.rows);
            ids.push(first);
            let mut got = Vec::new();
            for _ in 0..accepted.len() {
                let start = ids.len() - 1;
                let path = d.draft(&target, &mut s, ids[start], usize::MAX);
                let input: Vec<usize> = std::iter::once(ids[start]).chain(path.iter().copied()).collect();
                f.reset(start, input.len());
                let rows = target.forward_batch_logits_traced(&input, start, 0, &mut f);
                let after: Vec<usize> = rows.chunks_exact(vocab).map(k::argmax).collect();
                let ok = path.iter().zip(&after).take_while(|(a, b)| a == b).count();
                target.restore_conv(start + ok);
                d.push(target.pool(), &mut s, &f.rows[..(ok + 1) * f.width()]);
                ids.extend_from_slice(&path[..ok]);
                ids.push(after[ok]);
                got.push(ok);
            }
            println!("{name}: accepted {got:?}, the reference {accepted:?}");
            assert_eq!(ids, want, "{name}: the generated tokens");
            assert_eq!(got, accepted, "{name}: accepted per pass");
        }
    }
}
