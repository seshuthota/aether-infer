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

/// A device's matrix product for [`Lfm3Tower::run_with`]: `(out, x, w,
/// n)`, out = x wᵀ for `n` rows.
pub(crate) type Product<'a> = dyn FnMut(&mut [f32], &[f32], &Weight, usize) -> Result<(), String> + 'a;
/// A device's bidirectional attention for [`Lfm3Tower::run_with`]:
/// `attend(att, q, k, v, n)` writes each query head's output into `att`
/// (`[n, dim]`) from the normed, rotated `q` (`[n, dim]`), `k` and `v`
/// (`[n, kv_heads · head_size]`), softmax(q kᵀ / √head_size) v per head.
pub(crate) type Attend<'a> = dyn FnMut(&mut [f32], &[f32], &[f32], &[f32], usize) -> Result<(), String> + 'a;

#[cfg(feature = "vulkan")]
#[path = "vision_lfm3_gpu.rs"]
pub(crate) mod gpu;

#[cfg(feature = "hexagon")]
#[path = "vision_lfm3_dsp.rs"]
pub(crate) mod dsp;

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
        let mut scratch = vec![0f32; self.scratch_len(p.pos.len())];
        self.run_with(
            x,
            p,
            pool,
            tap,
            &mut scratch,
            &mut |out, x, w, n| {
                k::linear_batch_on(pool, out, x, w, n);
                Ok(())
            },
            None,
        )
        .expect("the CPU's products do not fail")
    }

    #[cfg(feature = "hexagon")]
    pub(crate) fn heads(&self) -> usize {
        self.heads
    }

    #[cfg(feature = "hexagon")]
    pub(crate) fn kv_heads(&self) -> usize {
        self.kv_heads
    }

    #[cfg(feature = "hexagon")]
    pub(crate) fn head_size(&self) -> usize {
        self.dim / self.heads
    }

    /// The floats of [`Lfm3Tower::run_with`]'s scratch for `n` patches.
    pub(crate) fn scratch_len(&self, n: usize) -> usize {
        let (dim, kvd) = (self.dim, self.kv_heads * (self.dim / self.heads));
        // h, o, gate, up; then attention's q, k, v or the conv's B, C, x.
        n * (2 * dim + 2 * self.ffn + (dim + 2 * kvd).max(3 * dim))
    }

    /// The matrices of the blocks with their rows and columns, for a
    /// device that holds its own copy.
    #[cfg(feature = "hexagon")]
    pub(crate) fn matrices(&self) -> Vec<(&Weight, usize, usize)> {
        let (dim, kvd, ffn) = (self.dim, self.kv_heads * (self.dim / self.heads), self.ffn);
        let mut m = Vec::new();
        for b in &self.blocks {
            match &b.op {
                Operator::Attention { q, k, v, out, .. } => m.extend([(q, dim, dim), (k, kvd, dim), (v, kvd, dim), (out, dim, dim)]),
                Operator::Conv { in_proj, out, .. } => m.extend([(in_proj, 3 * dim, dim), (out, dim, dim)]),
            }
            m.extend([(&b.gate, ffn, dim), (&b.up, ffn, dim), (&b.down, dim, ffn)]);
        }
        m
    }

    /// [`Lfm3Tower::run`] with its activations in `scratch` (at least
    /// [`Lfm3Tower::scratch_len`] floats; each buffer in it starts a
    /// multiple of 32 floats in) and its matrix products by `product(out,
    /// x, w, n)`, out = x wᵀ for n rows: a device's products on memory it
    /// shares with the CPU. With `attend`, the attention blocks' attention
    /// is the device's too (else the CPU's).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_with(
        &self,
        x: &mut [f32],
        p: &Patches,
        pool: Option<&ThreadPool>,
        tap: &mut dyn FnMut(&str, &[f32]),
        scratch: &mut [f32],
        product: &mut Product<'_>,
        mut attend: Option<&mut Attend<'_>>,
    ) -> Result<(), String> {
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
        let (h, rest) = scratch.split_at_mut(n * dim);
        let (o, rest) = rest.split_at_mut(n * dim);
        let (gate, rest) = rest.split_at_mut(n * self.ffn);
        let (up, rest) = rest.split_at_mut(n * self.ffn);
        let rest = &mut rest[..n * (dim + 2 * kvd).max(3 * dim)];
        for (l, b) in self.blocks.iter().enumerate() {
            par_chunks_mut(pool, h, dim, &|i, out| k::rmsnorm(out, &x[i * dim..(i + 1) * dim], &b.ln1, self.eps));
            match &b.op {
                Operator::Attention { q, k: kw, v, out, q_norm, k_norm } => {
                    let (qs, kv) = rest.split_at_mut(n * dim);
                    let (ks, vs) = kv.split_at_mut(n * kvd);
                    let vs = &mut vs[..n * kvd];
                    product(qs, h, q, n)?;
                    product(ks, h, kw, n)?;
                    product(vs, h, v, n)?;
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
                    norm_rotate(qs, dim, q_norm);
                    norm_rotate(ks, kvd, k_norm);
                    let (qs, ks, vs) = (&*qs, &*ks, &*vs);
                    if let Some(attend) = attend.as_deref_mut() {
                        attend(h, qs, ks, vs, n)?;
                    } else {
                        par_chunks_mut(pool, h, dim, &|i, att| {
                            let mut scores = vec![0f32; n];
                            for hd in 0..self.heads {
                                let kv = hd / group;
                                let query = &qs[i * dim + hd * hs..][..hs];
                                let keys = |j: usize| &ks[j * kvd + kv * hs..][..hs];
                                let values = |j: usize| &vs[j * kvd + kv * hs..][..hs];
                                k::attention_head(&mut att[hd * hs..(hd + 1) * hs], query, keys, values, n - 1, &mut scores);
                            }
                        });
                    }
                    product(o, h, out, n)?;
                }
                Operator::Conv { in_proj, spatial, out } => {
                    let bcx = &mut rest[..n * 3 * dim];
                    product(bcx, h, in_proj, n)?;
                    // u = B · x, kept in the B third of each row.
                    par_chunks_mut(pool, bcx, 3 * dim, &|_, row| {
                        let (bc, xs) = row.split_at_mut(2 * dim);
                        bc[..dim].iter_mut().zip(xs.iter()).for_each(|(b, &x)| *b *= x);
                    });
                    let (bcx, at) = (&*bcx, &at);
                    par_chunks_mut(pool, h, dim, &|i, y| {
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
                    product(o, h, out, n)?;
                }
            }
            k::add_inplace(x, o);
            par_chunks_mut(pool, h, dim, &|i, out| k::rmsnorm(out, &x[i * dim..(i + 1) * dim], &b.ln2, self.eps));
            product(gate, h, &b.gate, n)?;
            product(up, h, &b.up, n)?;
            let up = &*up;
            par_chunks_mut(pool, gate, self.ffn, &|i, g| k::swiglu(g, &up[i * self.ffn..(i + 1) * self.ffn]));
            product(o, gate, &b.down, n)?;
            k::add_inplace(x, o);
            tap(&format!("blk{l}"), x);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::chat::{Message, lfm3_messages};
    use crate::format::safetensors::SafeTensors;
    use crate::image::{Image, patches};
    use crate::model::vision::{Vision, expand_image_tokens};
    use crate::testutil::{golden, host_golden};
    use crate::weight::Format;

    const QUESTION: &str = "Describe the image in one sentence.";
    /// `eos_token_id`, which HF's `min_new_tokens=32` masks for the dump's 32 steps.
    const EOS: usize = 124900;

    fn get(st: &SafeTensors, name: &str) -> Vec<f32> {
        let v = st.get(name).unwrap_or_else(|| panic!("reference has no {name}"));
        let mut out = vec![0.0; v.numel()];
        v.to_f32(&mut out);
        out
    }

    fn argmax(x: &[f32]) -> usize {
        x.iter().enumerate().fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) }).0
    }

    /// The top two logits' gap.
    fn gap(x: &[f32]) -> f32 {
        let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &v in x {
            if v > a {
                (a, b) = (v, a);
            } else if v > b {
                b = v;
            }
        }
        a - b
    }

    /// V4: the chat template with an image, the expanded prompt, the image
    /// rows in LFM3's prefill, then 32 greedy steps (the end token masked,
    /// as the dump's `min_new_tokens`). Returns, per image, the first step
    /// where our greedy differs from HF's (None: all 32 equal) and our
    /// top-two gap there.
    fn run(lm: std::path::PathBuf, mmproj: std::path::PathBuf, logit_tol: Option<f32>) -> Vec<Option<(usize, f32)>> {
        let st = SafeTensors::open(golden("lfm3-vl/ref.safetensors").unwrap()).unwrap();
        let cores: Vec<usize> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect();
        let mut s = crate::session::Session::open(&lm, None, 512, Format::F32, Some(&cores)).unwrap();
        let v = Vision::load(&mmproj, 256).unwrap();
        let image = s.text.token_id("<|image|>").unwrap();
        let mut out = Vec::new();
        for i in 0..4 {
            let rgb = st.get(&format!("img{i}.rgb")).unwrap();
            let (h, w) = (rgb.shape[0], rgb.shape[1]);
            let img = Image::new(w, h, get(&st, &format!("img{i}.rgb")).iter().map(|&x| x as u8).collect()).unwrap();
            let p = patches(&img, &v.geometry).unwrap();
            let rendered = lfm3_messages(&[Message::user_with_images(QUESTION, vec![img])], &[], false);
            let (ids, firsts) = expand_image_tokens(&s.text.encode(&rendered), image, &[v.tokens(&p)]).unwrap();
            let want: Vec<usize> = get(&st, &format!("img{i}.ids")).iter().map(|&x| x as usize).collect();
            assert_eq!(ids, want, "image {i}: prompt ids");
            let rows = v.encode(&p, s.model.pool());
            let mut logits = s.model.forward_batch_with(&ids, 0, &[(firsts[0], &rows)]).to_vec();
            let hf = get(&st, &format!("img{i}.logits"));
            let scale = hf.iter().fold(0f32, |m, x| m.max(x.abs()));
            let err = logits.iter().zip(&hf).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
            let greedy: Vec<usize> = get(&st, &format!("img{i}.greedy")).iter().map(|&x| x as usize).collect();
            let mut diverged = None;
            let mut mine = Vec::new();
            for (step, &theirs) in greedy.iter().enumerate() {
                logits[EOS] = f32::NEG_INFINITY;
                let t = argmax(&logits);
                if t != theirs && diverged.is_none() {
                    diverged = Some((step, gap(&logits)));
                }
                mine.push(t);
                if step + 1 < greedy.len() {
                    logits = s.model.forward(t, ids.len() + step).to_vec();
                }
            }
            let text = |t: &[usize]| String::from_utf8_lossy(&t.iter().flat_map(|&x| s.text.piece(0, x)).collect::<Vec<u8>>()).into_owned();
            eprintln!(
                "{} + {}: image {i}: last logits {err:.2e} of the largest; greedy {diverged:?}\n  ours {:?}\n  HF   {:?}",
                lm.file_name().unwrap().display(),
                mmproj.file_name().unwrap().display(),
                text(&mine),
                text(&greedy)
            );
            if let Some(tol) = logit_tol {
                assert!(err < tol, "image {i}: last-position logits off by {err:.2e} of the largest");
            }
            out.push(diverged);
        }
        out
    }

    /// V4 with the checkpoint's own numbers: the bf16 LM (converted from
    /// HF, widened to f32 at load) and the f32 mmproj.
    #[test]
    fn lfm3_vl_bf16_matches_transformers() {
        let (Some(lm), Some(mm)) = (host_golden("lfm3-vl/gguf/LFM3-VL-2B-bf16.gguf"), host_golden("lfm3-vl/gguf/mmproj-LFM3-VL-2B-f32.gguf")) else {
            return;
        };
        let d = run(lm, mm, Some(1e-4));
        assert!(d.iter().all(Option::is_none), "greedy differs from HF: {d:?}");
    }

    /// V4 with what an app ships: the Q8_0 LM and the F16 mmproj. The
    /// answer is HF's on at least 3 of the 4 images, and a divergence is
    /// at a near-tie.
    #[test]
    fn lfm3_vl_q8_0_answers_as_transformers() {
        let (Some(lm), Some(mm)) = (host_golden("lfm3-vl/gguf/LFM3-VL-2B-Q8_0.gguf"), host_golden("lfm3-vl/gguf/mmproj-LFM3-VL-2B-F16.gguf")) else {
            return;
        };
        let d = run(lm, mm, None);
        assert!(d.iter().filter(|x| x.is_none()).count() >= 3, "greedy differs from HF on more than one image: {d:?}");
        for (step, g) in d.iter().flatten() {
            assert!(*g < 0.5, "a divergence at step {step} with a top-two gap of {g}");
        }
    }
}
