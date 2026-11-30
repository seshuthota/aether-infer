//! A stack of LFM blocks over a sequence of given rows (no token embedding,
//! no KV cache of the LM's kind): the three small networks of LFM3-Audio.
//!
//! - the audio encoder: LFM2 blocks, causal attention over a window of 32;
//! - the depth decoder: LFM3 blocks (attention only), bidirectional over a
//!   frame's 12 codebook slots;
//! - the LiquidCodec decoder: LFM3 blocks with a sandwich norm, causal
//!   attention over a window of 30.
//!
//! A block is pre-norm (RMSNorm `w · x`): an operator, then a SwiGLU MLP
//! (`w2(silu(w1 x) · w3 x)`), with a residual around each. With the
//! sandwich norm, each branch's output is RMS-normed again before its
//! residual. The operator is one of:
//!
//! - attention: GQA, RMSNorm on each query and key head, RoPE on the head's
//!   halves (`rotate_half`), LFM3's zero-tail partial rotation (the first
//!   `rope_pairs` pairs turn with `θ^(-2j/head_dim)`, the rest do not), and,
//!   in LFM3, a sigmoid gate per head from the block's normed input;
//! - the gated short convolution: `in_proj` gives `B, C, x`; `B · x` goes
//!   through a causal depthwise convolution of `width` taps; `out_proj(C ·
//!   conv)`.
//!
//! Then an optional final RMSNorm (`embedding_norm`). A causal stack can run
//! in pieces through a [`StackState`]: the convolutions' last inputs and the
//! attention's keys and values inside the window are carried over, so the
//! pieces give the rows the whole sequence gives.

use crate::aligned::AlignedBuf;
use crate::kernels as k;
use crate::model::vision::rotate_halves;
use crate::pool::{ThreadPool, par_chunks_mut};
use crate::weight::Weight;

/// Which keys a query sees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Mask {
    /// Its own position and the `window − 1` before it (`usize::MAX`: all
    /// earlier positions).
    Causal { window: usize },
    /// Every position of the sequence (one call; no state).
    Bidirectional,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    pub dim: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub eps: f32,
    pub sandwich: bool,
    pub theta: f32,
    /// Pairs that rotate (`head_dim / 2` for a full rotation).
    pub rope_pairs: usize,
    pub mask: Mask,
}

pub(crate) enum Operator {
    Attention {
        q: Weight,
        k: Weight,
        v: Weight,
        out: Weight,
        q_norm: AlignedBuf,
        k_norm: AlignedBuf,
        /// LFM3's per-head output gate (`gate_proj`, `[heads, dim]`).
        gate: Option<Weight>,
    },
    Conv {
        in_proj: Weight,
        /// `[dim, width]`, the oldest tap first.
        kernel: AlignedBuf,
        width: usize,
        out: Weight,
    },
}

pub(crate) struct Block {
    pub op: Operator,
    pub op_norm: AlignedBuf,
    pub ffn_norm: AlignedBuf,
    /// The sandwich norms (`post_operator_norm`, `post_ffn_norm`).
    pub post: Option<(AlignedBuf, AlignedBuf)>,
    pub w1: Weight,
    pub w3: Weight,
    pub w2: Weight,
}

/// The observer a stack run may carry, or none for a stream.
type Tap<'a> = Option<&'a mut dyn FnMut(&str, &[f32])>;

pub(crate) struct LfmStack {
    pub shape: Shape,
    pub blocks: Vec<Block>,
    pub final_norm: Option<AlignedBuf>,
    /// `(sin, cos)` per rotating pair: the inverse frequencies.
    inv_freq: Vec<f32>,
}

/// What a causal stack carries between pieces of one sequence.
pub(crate) struct StackState {
    /// The next row's position.
    pub pos: usize,
    /// Per block: the convolution's last `width − 1` inputs (`B · x`), or
    /// the attention's keys and values of the last `window − 1` positions.
    layers: Vec<LayerState>,
    /// The run's scratch, kept across pieces so a stream adds none per row.
    scratch: Scratch,
}

/// A stack run's working vectors; [`StackState`] keeps them for the next run.
#[derive(Default)]
struct Scratch {
    /// `(sin, cos)` per row and rotating pair.
    rot: Vec<(f32, f32)>,
    h: Vec<f32>,
    o: Vec<f32>,
    wide: Vec<f32>,
    up: Vec<f32>,
    ks: Vec<f32>,
    vs: Vec<f32>,
    att: Vec<f32>,
    gates: Vec<f32>,
}

enum LayerState {
    Conv(Vec<f32>),
    Attention { keys: Vec<f32>, values: Vec<f32> },
}

impl StackState {
    /// The state's carried bytes: the convolution tails, the attention
    /// windows and the run's scratch. D2's memory test reads it.
    #[allow(dead_code)] // the duplex loop (D3) is the first caller outside the tests
    pub(crate) fn bytes(&self) -> usize {
        let layers: usize = self
            .layers
            .iter()
            .map(|l| match l {
                LayerState::Conv(v) => v.capacity() * 4,
                LayerState::Attention { keys, values } => (keys.capacity() + values.capacity()) * 4,
            })
            .sum();
        let s = &self.scratch;
        let cap = |v: &Vec<f32>| v.capacity() * 4;
        layers
            + self.scratch.rot.capacity() * std::mem::size_of::<(f32, f32)>()
            + cap(&s.h)
            + cap(&s.o)
            + cap(&s.wide)
            + cap(&s.up)
            + cap(&s.ks)
            + cap(&s.vs)
            + cap(&s.att)
            + cap(&s.gates)
    }
}

impl LfmStack {
    pub(crate) fn new(shape: Shape, blocks: Vec<Block>, final_norm: Option<AlignedBuf>) -> LfmStack {
        let inv_freq = (0..shape.rope_pairs).map(|j| 1.0 / shape.theta.powf((2 * j) as f32 / shape.head_dim as f32)).collect();
        LfmStack { shape, blocks, final_norm, inv_freq }
    }

    /// A fresh state for a causal stack, at position 0.
    pub(crate) fn state(&self) -> StackState {
        let dim = self.shape.dim;
        let layers = self
            .blocks
            .iter()
            .map(|b| match &b.op {
                Operator::Conv { width, .. } => LayerState::Conv(vec![0.0; (width - 1) * dim]),
                Operator::Attention { .. } => LayerState::Attention { keys: Vec::new(), values: Vec::new() },
            })
            .collect();
        StackState { pos: 0, layers, scratch: Scratch::default() }
    }

    /// The `C` / `A` letter of each block (conv or attention).
    #[cfg(test)]
    pub(crate) fn kinds(&self) -> String {
        self.blocks.iter().map(|b| if matches!(b.op, Operator::Conv { .. }) { 'C' } else { 'A' }).collect()
    }

    /// The stack over `x` (`[n, dim]`) in place. A causal stack continues
    /// `state` (a fresh one when `None`); a bidirectional one takes none.
    /// `tap` sees each block's output (`blk{l}`) and, if there is one, the
    /// final norm's (`out`).
    pub(crate) fn run(&self, x: &mut [f32], state: Option<&mut StackState>, pool: Option<&ThreadPool>, tap: &mut dyn FnMut(&str, &[f32])) {
        self.run_impl(x, state, pool, Some(tap));
    }

    /// [`LfmStack::run`] continuing `state` with no observer: what a stream
    /// does per row, without the per-block name or any allocation.
    #[allow(dead_code)] // the duplex loop (D3) is the first caller outside the tests
    pub(crate) fn run_quiet(&self, x: &mut [f32], state: &mut StackState, pool: Option<&ThreadPool>) {
        self.run_impl(x, Some(state), pool, None);
    }

    fn run_impl(&self, x: &mut [f32], state: Option<&mut StackState>, pool: Option<&ThreadPool>, mut tap: Tap<'_>) {
        let s = &self.shape;
        let dim = s.dim;
        assert!(x.len().is_multiple_of(dim));
        let n = x.len() / dim;
        if n == 0 {
            return;
        }
        let mut fresh;
        let state = match (s.mask, state) {
            (Mask::Bidirectional, Some(_)) => panic!("a bidirectional stack runs on whole sequences"),
            (_, Some(st)) => st,
            _ => {
                fresh = self.state();
                &mut fresh
            }
        };
        let StackState { pos, layers, scratch } = state;
        let pos0 = *pos;
        let (hs, qd, kvd) = (s.head_dim, s.heads * s.head_dim, s.kv_heads * s.head_dim);
        let group = s.heads / s.kv_heads;
        // `(sin, cos)` per row and rotating pair.
        let pairs = s.rope_pairs;
        scratch.rot.resize(n * pairs, (0.0, 0.0));
        for i in 0..n {
            for (j, &f) in self.inv_freq.iter().enumerate() {
                scratch.rot[i * pairs + j] = ((pos0 + i) as f32 * f).sin_cos();
            }
        }
        scratch.h.resize(n * dim, 0.0);
        scratch.o.resize(n * dim, 0.0);
        scratch.wide.resize(n * (3 * dim).max(qd).max(s.ffn), 0.0);
        scratch.up.resize(n * s.ffn, 0.0);
        let (rot, h, o, wide, up) = (&scratch.rot, &mut scratch.h, &mut scratch.o, &mut scratch.wide, &mut scratch.up);
        for (l, (b, ls)) in self.blocks.iter().zip(layers.iter_mut()).enumerate() {
            par_chunks_mut(pool, h, dim, &|i, out| k::rmsnorm(out, &x[i * dim..(i + 1) * dim], &b.op_norm, s.eps));
            match (&b.op, ls) {
                (Operator::Attention { q, k: kw, v, out, q_norm, k_norm, gate }, LayerState::Attention { keys, values }) => {
                    let qs = &mut wide[..n * qd];
                    scratch.ks.resize(n * kvd, 0.0);
                    scratch.vs.resize(n * kvd, 0.0);
                    let (ks, vs) = (&mut scratch.ks, &mut scratch.vs);
                    k::linear_batch_on(pool, qs, h, q, n);
                    k::linear_batch_on(pool, ks, h, kw, n);
                    k::linear_batch_on(pool, vs, h, v, n);
                    let rot = &rot;
                    let norm_rotate = |buf: &mut [f32], width: usize, w: &AlignedBuf| {
                        par_chunks_mut(pool, buf, width, &|i, row| {
                            for head in row.chunks_exact_mut(hs) {
                                k::rmsnorm_inplace(head, w, s.eps);
                                rotate_halves(head, &rot[i * pairs..(i + 1) * pairs]);
                            }
                        })
                    };
                    norm_rotate(qs, qd, q_norm);
                    norm_rotate(ks, kvd, k_norm);
                    // The keys and values seen: the carried ones, then these.
                    let kept = keys.len() / kvd;
                    keys.extend_from_slice(ks);
                    values.extend_from_slice(vs);
                    let first = pos0 - kept; // the position of keys[0]
                    let (all_k, all_v, qs) = (&*keys, &*values, &*qs);
                    scratch.att.resize(n * qd, 0.0);
                    let att = &mut scratch.att;
                    par_chunks_mut(pool, att, qd, &|i, row| {
                        let p = pos0 + i;
                        let (lo, hi) = match s.mask {
                            Mask::Causal { window } => ((p + 1).saturating_sub(window).max(first), p + 1),
                            Mask::Bidirectional => (first, pos0 + n),
                        };
                        // The attention weights: the window's, on the stack
                        // (32 here, 30 in the codec); a larger one falls back.
                        let mut small = [0f32; 128];
                        let mut big;
                        let scores: &mut [f32] = if hi - lo <= small.len() {
                            &mut small[..hi - lo]
                        } else {
                            big = vec![0f32; hi - lo];
                            &mut big
                        };
                        for hd in 0..s.heads {
                            let kv = hd / group;
                            let key = |t: usize| &all_k[(lo - first + t) * kvd + kv * hs..][..hs];
                            let val = |t: usize| &all_v[(lo - first + t) * kvd + kv * hs..][..hs];
                            k::attention_head(&mut row[hd * hs..(hd + 1) * hs], &qs[i * qd + hd * hs..][..hs], key, val, hi - lo - 1, scores);
                        }
                    });
                    if let Some(g) = gate {
                        scratch.gates.resize(n * s.heads, 0.0);
                        let gates = &mut scratch.gates;
                        k::linear_batch_on(pool, gates, h, g, n);
                        par_chunks_mut(pool, att, qd, &|i, row| k::gate_heads(row, &gates[i * s.heads..(i + 1) * s.heads], hs));
                    }
                    k::linear_batch_on(pool, o, att, out, n);
                    // Keep what the next piece's queries can still see.
                    if let Mask::Causal { window } = s.mask {
                        let keep = window.saturating_sub(1).min(keys.len() / kvd);
                        let drop = keys.len() / kvd - keep;
                        keys.drain(..drop * kvd);
                        values.drain(..drop * kvd);
                    }
                }
                (Operator::Conv { in_proj, kernel, width, out }, LayerState::Conv(past)) => {
                    let bcx = &mut wide[..n * 3 * dim];
                    k::linear_batch_on(pool, bcx, h, in_proj, n);
                    // u = B · x, into h; the gate C stays in bcx.
                    for (i, row) in bcx.chunks_exact(3 * dim).enumerate() {
                        let (bb, rest) = row.split_at(dim);
                        let xs = &rest[dim..];
                        h[i * dim..(i + 1) * dim].iter_mut().zip(bb.iter().zip(xs)).for_each(|(u, (&b, &x))| *u = b * x);
                    }
                    let w = *width;
                    let (bcx, hh, past_r) = (&*bcx, &*h, &*past);
                    // Channel by channel over time: row i's tap j reads the
                    // input j − (w − 1) rows back, from `past` before row 0.
                    par_chunks_mut(pool, o, dim, &|i, row| {
                        for (ch, v) in row.iter_mut().enumerate() {
                            let mut acc = 0.0;
                            for j in 0..w {
                                let back = w - 1 - j;
                                let u = if back <= i { hh[(i - back) * dim + ch] } else { past_r[(w - 1 - (back - i)) * dim + ch] };
                                acc += kernel[ch * w + j] * u;
                            }
                            *v = acc * bcx[i * 3 * dim + dim + ch];
                        }
                    });
                    // The last w − 1 inputs, oldest first, shifted in place.
                    let keep = (w - 1) * dim;
                    if n * dim >= keep {
                        past.copy_from_slice(&h[n * dim - keep..]);
                    } else {
                        past.copy_within(n * dim.., 0);
                        past[keep - n * dim..].copy_from_slice(h);
                    }
                    h.copy_from_slice(o);
                    k::linear_batch_on(pool, o, h, out, n);
                }
                _ => unreachable!("the state's layers follow the blocks"),
            }
            if let Some((post_op, _)) = &b.post {
                par_chunks_mut(pool, o, dim, &|_, row| k::rmsnorm_inplace(row, post_op, s.eps));
            }
            k::add_inplace(x, o);
            par_chunks_mut(pool, h, dim, &|i, out| k::rmsnorm(out, &x[i * dim..(i + 1) * dim], &b.ffn_norm, s.eps));
            let gate = &mut wide[..n * s.ffn];
            k::linear_batch_on(pool, gate, h, &b.w1, n);
            k::linear_batch_on(pool, up, h, &b.w3, n);
            let up_r = &up;
            par_chunks_mut(pool, gate, s.ffn, &|i, g| k::swiglu(g, &up_r[i * s.ffn..(i + 1) * s.ffn]));
            k::linear_batch_on(pool, o, gate, &b.w2, n);
            if let Some((_, post_ffn)) = &b.post {
                par_chunks_mut(pool, o, dim, &|_, row| k::rmsnorm_inplace(row, post_ffn, s.eps));
            }
            k::add_inplace(x, o);
            if let Some(t) = &mut tap {
                t(&format!("blk{l}"), x);
            }
        }
        *pos = pos0 + n;
        if let Some(w) = &self.final_norm {
            par_chunks_mut(pool, x, dim, &|_, row| k::rmsnorm_inplace(row, w, s.eps));
            if let Some(t) = &mut tap {
                t("out", x);
            }
        }
    }
}
