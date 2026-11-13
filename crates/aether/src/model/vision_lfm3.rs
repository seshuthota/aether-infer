//! LFM3-VL's vision encoder blocks (`lfm3_vl_vision`, `clip.vision.projector_type`
//! `lfm3vl`), after the shared patch embedding of [`super::vision`]:
//!
//! 1. RMSNorm of each patch embedding (`v.embedding_norm`);
//! 2. `depth` pre-norm blocks (RMSNorm, `w · x`), each an operator then a
//!    SwiGLU MLP (`w2(silu(w1 x) · w3 x)`, `ffn_gate` = w1, `ffn_up` = w3),
//!    with a residual around each. The operator is one of:
//!    - attention (the layers with `attn_q`): bidirectional GQA over the
//!      image's patches, RMSNorm on each query and key head, then the
//!      axial 2D rotary embedding of the Qwen3-VL encoder (θ 1e6);
//!    - a gated depthwise convolution: `in_proj` gives `B, C, x`; `u = B ·
//!      x` is convolved 3 × 3 per channel over the patch grid (zero padded,
//!      the grid in raster order: the patches are stored in merge-block
//!      order, so the neighbours are found by grid position), and
//!      `out_proj(C · conv(u))` is the operator's output.
//!
//! The merger after the blocks is [`super::vision`]'s.

use std::io;

use super::gguf::{floats, matrix, vector};
use super::vision::{axial_rotation, bad, rotate_halves};
use crate::aligned::AlignedBuf;
use crate::format::gguf::Gguf;
use crate::image::Patches;
use crate::kernels as k;
use crate::pool::{ThreadPool, par_chunks_mut};
use crate::weight::Weight;

/// The axial RoPE base (`vision_config.rope_parameters.rope_theta`); the
/// mmproj GGUF does not carry it.
const THETA: f32 = 1e6;

enum Operator {
    Attention {
        q: Weight,
        k: Weight,
        v: Weight,
        out: Weight,
        q_norm: AlignedBuf,
        k_norm: AlignedBuf,
    },
    /// `spatial` is `[dim, 3, 3]`: channel, kernel row, kernel column.
    Conv {
        in_proj: Weight,
        spatial: AlignedBuf,
        out: Weight,
    },
}

struct Block {
    ln1: AlignedBuf,
    ln2: AlignedBuf,
    op: Operator,
    gate: Weight,
    up: Weight,
    down: Weight,
}

pub(crate) struct Lfm3Tower {
    dim: usize,
    heads: usize,
    kv_heads: usize,
    ffn: usize,
    eps: f32,
    embed_norm: AlignedBuf,
    blocks: Vec<Block>,
}

impl Lfm3Tower {
    pub(crate) fn load(g: &Gguf, dim: usize, heads: usize, kv_heads: usize, depth: usize, ffn: usize, eps: f32) -> io::Result<Lfm3Tower> {
        if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(bad(format!("{heads} query heads over {kv_heads} key-value heads")));
        }
        let hs = dim / heads;
        let req = |name: &str, n: usize| vector(g, name, n)?.ok_or_else(|| bad(format!("missing tensor {name}")));
        let blocks = (0..depth)
            .map(|l| {
                let p = |n: &str| format!("v.blk.{l}.{n}");
                let op = if g.tensor(&p("attn_q.weight")).is_some() {
                    Operator::Attention {
                        q: matrix(g, &p("attn_q.weight"), dim, dim)?,
                        k: matrix(g, &p("attn_k.weight"), kv_heads * hs, dim)?,
                        v: matrix(g, &p("attn_v.weight"), kv_heads * hs, dim)?,
                        out: matrix(g, &p("attn_out.weight"), dim, dim)?,
                        q_norm: req(&p("attn_q_norm.weight"), hs)?,
                        k_norm: req(&p("attn_k_norm.weight"), hs)?,
                    }
                } else if g.tensor(&p("conv2d_in_proj.weight")).is_some() {
                    Operator::Conv {
                        in_proj: matrix(g, &p("conv2d_in_proj.weight"), 3 * dim, dim)?,
                        spatial: floats(g, &p("conv2d_spatial.weight"), dim * 9)?,
                        out: matrix(g, &p("conv2d_out_proj.weight"), dim, dim)?,
                    }
                } else {
                    return Err(bad(format!("v.blk.{l}: neither attention (attn_q) nor convolution (conv2d_in_proj)")));
                };
                Ok(Block {
                    ln1: req(&p("ln1.weight"), dim)?,
                    ln2: req(&p("ln2.weight"), dim)?,
                    op,
                    gate: matrix(g, &p("ffn_gate.weight"), ffn, dim)?,
                    up: matrix(g, &p("ffn_up.weight"), ffn, dim)?,
                    down: matrix(g, &p("ffn_down.weight"), dim, ffn)?,
                })
            })
            .collect::<io::Result<Vec<Block>>>()?;
        Ok(Lfm3Tower { dim, heads, kv_heads, ffn, eps, embed_norm: req("v.embedding_norm.weight", dim)?, blocks })
    }

    /// `C` or `A` per block, as `layer_types` lists them.
    #[cfg(test)]
    pub(crate) fn layer_kinds(&self) -> String {
        self.blocks.iter().map(|b| if matches!(b.op, Operator::Conv { .. }) { 'C' } else { 'A' }).collect()
    }

    /// The blocks over `x` (`[patches, dim]`, the patch embeddings), in
    /// place; `tap` sees the normed embeddings (`embed`) and each block's
    /// output (`blk{l}`).
    pub(crate) fn run(&self, x: &mut [f32], p: &Patches, pool: Option<&ThreadPool>, tap: &mut dyn FnMut(&str, &[f32])) {
        let (dim, n) = (self.dim, p.pos.len());
        let hs = dim / self.heads;
        let kvd = self.kv_heads * hs;
        let group = self.heads / self.kv_heads;
        par_chunks_mut(pool, x, dim, &|_, row| k::rmsnorm_inplace(row, &self.embed_norm, self.eps));
        tap("embed", x);
        let rot = axial_rotation(&p.pos, hs, THETA);
        // Each patch's index by grid position (raster order).
        let (gh, gw) = (p.grid_h, p.grid_w);
        let mut at = vec![usize::MAX; gh * gw];
        for (i, &(r, c)) in p.pos.iter().enumerate() {
            at[r * gw + c] = i;
        }
        let mut h = vec![0f32; n * dim];
        let mut o = vec![0f32; n * dim];
        let mut gate = vec![0f32; n * self.ffn];
        let mut up = vec![0f32; n * self.ffn];
        for (l, b) in self.blocks.iter().enumerate() {
            par_chunks_mut(pool, &mut h, dim, &|i, out| k::rmsnorm(out, &x[i * dim..(i + 1) * dim], &b.ln1, self.eps));
            match &b.op {
                Operator::Attention { q, k: kw, v, out, q_norm, k_norm } => {
                    let (mut qs, mut ks, mut vs) = (vec![0f32; n * dim], vec![0f32; n * kvd], vec![0f32; n * kvd]);
                    k::linear_batch_on(pool, &mut qs, &h, q, n);
                    k::linear_batch_on(pool, &mut ks, &h, kw, n);
                    k::linear_batch_on(pool, &mut vs, &h, v, n);
                    let rot = &rot;
                    let norm_rotate = |buf: &mut [f32], width: usize, w: &AlignedBuf| {
                        par_chunks_mut(pool, buf, width, &|i, row| {
                            let r = &rot[i * hs / 2..(i + 1) * hs / 2];
                            for head in row.chunks_exact_mut(hs) {
                                k::rmsnorm_inplace(head, w, self.eps);
                                rotate_halves(head, r);
                            }
                        })
                    };
                    norm_rotate(&mut qs, dim, q_norm);
                    norm_rotate(&mut ks, kvd, k_norm);
                    let (qs, ks, vs) = (&qs, &ks, &vs);
                    par_chunks_mut(pool, &mut h, dim, &|i, att| {
                        let mut scores = vec![0f32; n];
                        for hd in 0..self.heads {
                            let kv = hd / group;
                            let query = &qs[i * dim + hd * hs..][..hs];
                            let keys = |j: usize| &ks[j * kvd + kv * hs..][..hs];
                            let values = |j: usize| &vs[j * kvd + kv * hs..][..hs];
                            k::attention_head(&mut att[hd * hs..(hd + 1) * hs], query, keys, values, n - 1, &mut scores);
                        }
                    });
                    k::linear_batch_on(pool, &mut o, &h, out, n);
                }
                Operator::Conv { in_proj, spatial, out } => {
                    let mut bcx = vec![0f32; n * 3 * dim];
                    k::linear_batch_on(pool, &mut bcx, &h, in_proj, n);
                    // u = B · x, kept in the B third of each row.
                    par_chunks_mut(pool, &mut bcx, 3 * dim, &|_, row| {
                        let (bc, xs) = row.split_at_mut(2 * dim);
                        bc[..dim].iter_mut().zip(xs.iter()).for_each(|(b, &x)| *b *= x);
                    });
                    let (bcx, at) = (&bcx, &at);
                    par_chunks_mut(pool, &mut h, dim, &|i, y| {
                        let (r, c) = p.pos[i];
                        y.fill(0.0);
                        for kr in 0..3 {
                            let rr = r + kr;
                            if rr == 0 || rr > gh {
                                continue;
                            }
                            for kc in 0..3 {
                                let cc = c + kc;
                                if cc == 0 || cc > gw {
                                    continue;
                                }
                                let j = at[(rr - 1) * gw + cc - 1];
                                let u = &bcx[j * 3 * dim..][..dim];
                                for (ch, (v, &ui)) in y.iter_mut().zip(u).enumerate() {
                                    *v += spatial[ch * 9 + kr * 3 + kc] * ui;
                                }
                            }
                        }
                        // The gate C.
                        y.iter_mut().zip(&bcx[i * 3 * dim + dim..][..dim]).for_each(|(v, &g)| *v *= g);
                    });
                    k::linear_batch_on(pool, &mut o, &h, out, n);
                }
            }
            k::add_inplace(x, &o);
            par_chunks_mut(pool, &mut h, dim, &|i, out| k::rmsnorm(out, &x[i * dim..(i + 1) * dim], &b.ln2, self.eps));
            k::linear_batch_on(pool, &mut gate, &h, &b.gate, n);
            k::linear_batch_on(pool, &mut up, &h, &b.up, n);
            let up = &up;
            par_chunks_mut(pool, &mut gate, self.ffn, &|i, g| k::swiglu(g, &up[i * self.ffn..(i + 1) * self.ffn]));
            k::linear_batch_on(pool, &mut o, &gate, &b.down, n);
            k::add_inplace(x, &o);
            tap(&format!("blk{l}"), x);
        }
    }
}
