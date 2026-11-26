//! Vision encoders from llama.cpp's `mmproj` GGUF split: Qwen3.5's (the
//! Qwen3-VL ViT, `clip.projector_type` `qwen3vl_merger`) and LFM3-VL's
//! (`lfm3vl`, the blocks in [`super::vision_lfm3`]).
//!
//! An image's patches ([`crate::image::patches`], merge-block order) go
//! through:
//!
//! 1. the patch embedding: a linear map of each 3 × 16 × 16 patch. The
//!    checkpoints' is a map of two frames; an image repeats its one frame,
//!    so the two temporal kernels (`v.patch_embd.weight`, `.weight.1`) are
//!    summed once at load;
//! 2. the encoder's blocks. Qwen3-VL: a bias plus a learned position table
//!    (48 × 48), resampled bilinearly (align corners) to the image's patch
//!    grid, then `depth` pre-norm blocks: LayerNorm, attention over all the
//!    image's patches (no mask) with a 2D rotary embedding (a head's first
//!    quarter of pairs turns with the patch row, the second with its
//!    column), LayerNorm, an MLP with tanh-GELU. LFM3-VL: see
//!    [`super::vision_lfm3`];
//! 3. the merger (both): LayerNorm per patch, each 2 × 2 block of patches
//!    concatenated, then fc1, exact (erf) GELU, fc2 to the LM's width.
//!
//! The output is one LM embedding per merged block, in the same order.

use std::io;
use std::path::Path;

use super::gguf::{floats, matrix, vector};
use super::vision_lfm3::Lfm3Tower;
use crate::aligned::AlignedBuf;
use crate::format::gguf::{Gguf, Value};
use crate::image::{Geometry, Patches};
use crate::kernels as k;
use crate::pool::{ThreadPool, par_chunks_mut};
use crate::weight::Weight;

/// The checkpoint processor's minimum pixel count (`preprocessor_config.json`
/// `size.shortest_edge`): smaller images are scaled up to it. Qwen3.5's
/// mmproj GGUF does not carry it (LFM3-VL's does, as the same number).
pub const MIN_PIXELS: usize = 65536;

/// LFM3-VL's projector LayerNorm epsilon (`projector_layer_norm_eps` in
/// `config.json`); the mmproj GGUF does not carry it.
const LFM3_MERGER_EPS: f32 = 1e-6;

/// Which kind of vision model an mmproj holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Qwen3.5 (`qwen3vl_merger`): the LM takes multimodal RoPE positions.
    Qwen3Vl,
    /// LFM3-VL (`lfm3vl`): image rows at plain 1D positions in an LFM3 LM.
    Lfm3Vl,
}

struct Block {
    ln1: (AlignedBuf, AlignedBuf),
    qkv: Weight,
    qkv_b: AlignedBuf,
    out: Weight,
    out_b: AlignedBuf,
    ln2: (AlignedBuf, AlignedBuf),
    up: Weight,
    up_b: AlignedBuf,
    down: Weight,
    down_b: AlignedBuf,
}

/// The Qwen3-VL ViT's blocks.
pub(crate) struct QwenTower {
    heads: usize,
    ffn: usize,
    eps: f32,
    /// The learned position table is `side × side`.
    side: usize,
    theta: f32,
    patch_b: AlignedBuf,
    pos: AlignedBuf,
    blocks: Vec<Block>,
}

pub(crate) enum Tower {
    Qwen(QwenTower),
    Lfm3(Lfm3Tower),
}

pub struct Vision {
    pub geometry: Geometry,
    /// The LM width of one merged token.
    pub out_dim: usize,
    pub kind: Kind,
    pub(crate) dim: usize,
    pub(crate) patch: Weight,
    pub(crate) tower: Tower,
    /// The merger's LayerNorm and its epsilon.
    pub(crate) merge_ln: (AlignedBuf, AlignedBuf),
    pub(crate) merge_eps: f32,
    pub(crate) fc1: Weight,
    pub(crate) fc1_b: AlignedBuf,
    pub(crate) fc2: Weight,
    pub(crate) fc2_b: AlignedBuf,
}

pub(crate) fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

impl Vision {
    /// Loads an mmproj GGUF; images are capped at `max_tokens` LM tokens
    /// (the processor's own cap, 16 M pixels, is far too large for a phone).
    pub fn load(path: impl AsRef<Path>, max_tokens: usize) -> io::Result<Vision> {
        let g = Gguf::open(path.as_ref())?;
        let s = |k: &str| g.get(k).and_then(Value::as_str);
        if s("general.architecture") != Some("clip") || !matches!(g.get("clip.has_vision_encoder"), Some(Value::Bool(true))) {
            return Err(bad("not a vision encoder (an mmproj GGUF with clip.has_vision_encoder)".into()));
        }
        // The key is `clip.projector_type` in Qwen3.5's mmproj and
        // `clip.vision.projector_type` in LFM3-VL's.
        let kind = match s("clip.projector_type").or_else(|| s("clip.vision.projector_type")) {
            Some("qwen3vl_merger") => Kind::Qwen3Vl,
            Some("lfm3vl") => Kind::Lfm3Vl,
            other => return Err(bad(format!("projector {other:?} is not supported (qwen3vl_merger: Qwen3.5; lfm3vl: LFM3-VL)"))),
        };
        let num =
            |k: &str| g.get(&format!("clip.vision.{k}")).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| bad(format!("missing clip.vision.{k}")));
        let (dim, heads, depth, ffn, patch, merge, out_dim) = (
            num("embedding_length")?,
            num("attention.head_count")?,
            num("block_count")?,
            num("feed_forward_length")?,
            num("patch_size")?,
            num("spatial_merge_size")?,
            num("projection_dim")?,
        );
        if g.get("clip.vision.is_deepstack_layers").and_then(Value::as_array).is_some_and(|a| a.iter().any(|v| matches!(v, Value::Bool(true)))) {
            return Err(bad("deepstack layers (Qwen3-VL) are not supported".into()));
        }
        let eps = g.get("clip.vision.attention.layer_norm_epsilon").and_then(Value::as_f64).unwrap_or(1e-6) as f32;
        let three = |k: &str| -> io::Result<[f32; 3]> {
            let a = g.get(&format!("clip.vision.{k}")).and_then(Value::as_array).ok_or_else(|| bad(format!("missing clip.vision.{k}")))?;
            let v: Vec<f32> = a.iter().filter_map(Value::as_f64).map(|x| x as f32).collect();
            v.try_into().map_err(|_| bad(format!("clip.vision.{k}: expected 3 values")))
        };
        let (mean, std) = (three("image_mean")?, three("image_std")?);
        if dim % heads != 0 || (dim / heads) % 4 != 0 {
            return Err(bad(format!("{heads} heads of a {dim}-wide encoder")));
        }
        let req = |name: &str, n: usize| vector(&g, name, n)?.ok_or_else(|| bad(format!("missing tensor {name}")));
        let pp = 3 * patch * patch;
        let mut kernel = floats(&g, "v.patch_embd.weight", dim * pp)?;
        if g.tensor("v.patch_embd.weight.1").is_some() {
            let second = floats(&g, "v.patch_embd.weight.1", dim * pp)?;
            kernel.iter_mut().zip(second.iter()).for_each(|(a, b)| *a += b);
        }
        let (tower, merge_ln, merge_eps, min_pixels) = match kind {
            Kind::Qwen3Vl => {
                let pos_t = g.tensor("v.position_embd.weight").ok_or_else(|| bad("missing tensor v.position_embd.weight".into()))?;
                let rows = pos_t.numel() / dim;
                let side = (rows as f64).sqrt() as usize;
                if side * side != rows {
                    return Err(bad(format!("a position table of {rows} rows is not square")));
                }
                let blocks = (0..depth)
                    .map(|l| {
                        let p = |n: &str| format!("v.blk.{l}.{n}");
                        Ok(Block {
                            ln1: (req(&p("ln1.weight"), dim)?, req(&p("ln1.bias"), dim)?),
                            qkv: matrix(&g, &p("attn_qkv.weight"), 3 * dim, dim)?,
                            qkv_b: req(&p("attn_qkv.bias"), 3 * dim)?,
                            out: matrix(&g, &p("attn_out.weight"), dim, dim)?,
                            out_b: req(&p("attn_out.bias"), dim)?,
                            ln2: (req(&p("ln2.weight"), dim)?, req(&p("ln2.bias"), dim)?),
                            up: matrix(&g, &p("ffn_up.weight"), ffn, dim)?,
                            up_b: req(&p("ffn_up.bias"), ffn)?,
                            down: matrix(&g, &p("ffn_down.weight"), dim, ffn)?,
                            down_b: req(&p("ffn_down.bias"), dim)?,
                        })
                    })
                    .collect::<io::Result<Vec<Block>>>()?;
                let tower = QwenTower {
                    heads,
                    ffn,
                    eps,
                    side,
                    theta: 10000.0,
                    patch_b: req("v.patch_embd.bias", dim)?,
                    pos: floats(&g, "v.position_embd.weight", rows * dim)?,
                    blocks,
                };
                (Tower::Qwen(tower), (req("v.post_ln.weight", dim)?, req("v.post_ln.bias", dim)?), eps, MIN_PIXELS)
            }
            Kind::Lfm3Vl => {
                let kv_heads = num("attention.head_count_kv")?;
                let tower = Lfm3Tower::load(&g, dim, heads, kv_heads, depth, ffn, eps)?;
                let min = g.get("clip.vision.image_min_pixels").and_then(Value::as_u64).map_or(MIN_PIXELS, |v| v as usize);
                (Tower::Lfm3(tower), (req("mm.input_norm.weight", dim)?, req("mm.input_norm.bias", dim)?), LFM3_MERGER_EPS, min)
            }
        };
        let merged = dim * merge * merge;
        let unit = patch * merge;
        Ok(Vision {
            geometry: Geometry { patch, merge, min_pixels, max_pixels: max_tokens.max(1) * unit * unit, mean, std },
            out_dim,
            kind,
            dim,
            patch: Weight::from(kernel),
            tower,
            merge_ln,
            merge_eps,
            fc1: matrix(&g, "mm.0.weight", merged, merged)?,
            fc1_b: req("mm.0.bias", merged)?,
            fc2: matrix(&g, "mm.2.weight", out_dim, merged)?,
            fc2_b: req("mm.2.bias", out_dim)?,
        })
    }

    /// The LM tokens `img` becomes, without resizing it.
    pub fn tokens_for(&self, img: &crate::image::Image) -> Result<usize, String> {
        let g = &self.geometry;
        let f = g.patch * g.merge;
        let (h, w) = crate::image::smart_resize(img.height, img.width, f, g.min_pixels, g.max_pixels)?;
        Ok((h / f) * (w / f))
    }

    /// The LM tokens an image of `patches` becomes.
    pub fn tokens(&self, p: &Patches) -> usize {
        p.pos.len() / (self.geometry.merge * self.geometry.merge)
    }

    /// One image's LM embeddings, `[tokens, out_dim]`.
    pub fn encode(&self, p: &Patches, pool: Option<&ThreadPool>) -> Vec<f32> {
        self.encode_traced(p, pool, &mut |_, _| {})
    }

    /// [`Vision::encode`], showing `tap` the first block's input (`embed`)
    /// and each block's output (`blk{l}`).
    pub fn encode_traced(&self, p: &Patches, pool: Option<&ThreadPool>, tap: &mut dyn FnMut(&str, &[f32])) -> Vec<f32> {
        self.encode_with(p, pool, tap, None).expect("the CPU's tower does not fail")
    }

    /// [`Vision::encode_traced`] with the blocks run by `tower(x, tap)`
    /// instead of on the CPU (a device's), when given.
    pub(crate) fn encode_with(
        &self,
        p: &Patches,
        pool: Option<&ThreadPool>,
        tap: &mut dyn FnMut(&str, &[f32]),
        tower: Option<&mut DeviceTower<'_>>,
    ) -> Result<Vec<f32>, String> {
        let (dim, n) = (self.dim, p.pos.len());
        let mut x = vec![0f32; n * dim];
        k::linear_batch_on(pool, &mut x, &p.data, &self.patch, n);
        match (&self.tower, tower) {
            (_, Some(run)) => run(&mut x, tap)?,
            (Tower::Qwen(t), None) => t.run(&mut x, dim, p, pool, tap),
            (Tower::Lfm3(t), None) => t.run(&mut x, p, pool, tap),
        }
        // The merger: each run of merge² patches is one LM token.
        let mut h = vec![0f32; n * dim];
        par_chunks_mut(pool, &mut h, dim, &|i, o| layer_norm(o, &x[i * dim..(i + 1) * dim], &self.merge_ln, self.merge_eps));
        let m = n / (self.geometry.merge * self.geometry.merge);
        let wide = dim * self.geometry.merge * self.geometry.merge;
        let mut mid = vec![0f32; m * wide];
        k::linear_batch_on(pool, &mut mid, &h, &self.fc1, m);
        par_chunks_mut(pool, &mut mid, wide, &|_, row| {
            add(row, &self.fc1_b);
            row.iter_mut().for_each(|v| *v = gelu_erf(*v));
        });
        let mut out = vec![0f32; m * self.out_dim];
        k::linear_batch_on(pool, &mut out, &mid, &self.fc2, m);
        par_chunks_mut(pool, &mut out, self.out_dim, &|_, row| add(row, &self.fc2_b));
        Ok(out)
    }
}

/// A device's run of the encoder's blocks for [`Vision::encode_with`]:
/// `(x, tap)`, the patch embeddings in place, as the CPU's tower.
pub(crate) type DeviceTower<'a> = dyn FnMut(&mut [f32], &mut dyn FnMut(&str, &[f32])) -> Result<(), String> + 'a;

impl QwenTower {
    fn run(&self, x: &mut [f32], dim: usize, p: &Patches, pool: Option<&ThreadPool>, tap: &mut dyn FnMut(&str, &[f32])) {
        let n = p.pos.len();
        let hs = dim / self.heads;
        // The patch bias plus the resampled position table.
        par_chunks_mut(pool, x, dim, &|i, row| {
            add(row, &self.patch_b);
            self.add_position(row, dim, p.pos[i], p.grid_h, p.grid_w);
        });
        tap("embed", x);
        // The rotary angles of each patch: pairs 0..hs/4 turn with the row,
        // hs/4..hs/2 with the column (`hs/4` frequencies each).
        let rot = axial_rotation(&p.pos, hs, self.theta);
        let quarter = hs / 4;
        let mut h = vec![0f32; n * dim];
        let mut qkv = vec![0f32; n * 3 * dim];
        let mut att = vec![0f32; n * dim];
        let mut up = vec![0f32; n * self.ffn];
        for (l, b) in self.blocks.iter().enumerate() {
            par_chunks_mut(pool, &mut h, dim, &|i, o| layer_norm(o, &x[i * dim..(i + 1) * dim], &b.ln1, self.eps));
            k::linear_batch_on(pool, &mut qkv, &h, &b.qkv, n);
            par_chunks_mut(pool, &mut qkv, 3 * dim, &|i, row| {
                add(row, &b.qkv_b);
                let rot = &rot[i * 2 * quarter..(i + 1) * 2 * quarter];
                for head in row[..2 * dim].chunks_exact_mut(hs) {
                    rotate_halves(head, rot);
                }
            });
            let qkv = &qkv;
            par_chunks_mut(pool, &mut att, dim, &|i, o| {
                let mut scores = vec![0f32; n];
                for hd in 0..self.heads {
                    let q = &qkv[i * 3 * dim + hd * hs..][..hs];
                    let keys = |j: usize| &qkv[j * 3 * dim + dim + hd * hs..][..hs];
                    let values = |j: usize| &qkv[j * 3 * dim + 2 * dim + hd * hs..][..hs];
                    k::attention_head(&mut o[hd * hs..(hd + 1) * hs], q, keys, values, n - 1, &mut scores);
                }
            });
            k::linear_batch_on(pool, &mut h, &att, &b.out, n);
            par_chunks_mut(pool, x, dim, &|i, row| {
                for ((v, &a), &bias) in row.iter_mut().zip(&h[i * dim..(i + 1) * dim]).zip(b.out_b.iter()) {
                    *v += a + bias;
                }
            });
            par_chunks_mut(pool, &mut h, dim, &|i, o| layer_norm(o, &x[i * dim..(i + 1) * dim], &b.ln2, self.eps));
            k::linear_batch_on(pool, &mut up, &h, &b.up, n);
            par_chunks_mut(pool, &mut up, self.ffn, &|_, row| {
                add(row, &b.up_b);
                row.iter_mut().for_each(|v| *v = gelu_tanh(*v));
            });
            k::linear_batch_on(pool, &mut h, &up, &b.down, n);
            par_chunks_mut(pool, x, dim, &|i, row| {
                for ((v, &a), &bias) in row.iter_mut().zip(&h[i * dim..(i + 1) * dim]).zip(b.down_b.iter()) {
                    *v += a + bias;
                }
            });
            tap(&format!("blk{l}"), x);
        }
    }

    /// `row += ` the position table resampled to a `gh × gw` grid at patch
    /// `(r, c)`: bilinear, the grid's corners on the table's corners.
    fn add_position(&self, row: &mut [f32], dim: usize, (r, c): (usize, usize), gh: usize, gw: usize) {
        let side = self.side;
        let taps = |i: usize, size: usize| {
            let src = i as f32 * (side - 1) as f32 / (size.max(2) - 1) as f32;
            let lo = src.floor();
            let d = src - lo;
            let lo = lo as usize;
            [(lo.min(side - 1), 1.0 - d), ((lo + 1).min(side - 1), d)]
        };
        for (hr, wh) in taps(r, gh) {
            for (wc, ww) in taps(c, gw) {
                let w = wh * ww;
                let t = &self.pos[(hr * side + wc) * dim..][..dim];
                row.iter_mut().zip(t).for_each(|(v, &p)| *v += w * p);
            }
        }
    }
}

/// Each patch's 2D rotation, `hs / 2` (sin, cos) pairs a patch: pair `j <
/// hs/4` turns by the patch row times `θ^(-2j / (hs/2))`, pair `hs/4 + j`
/// by the column times the same frequency.
pub(crate) fn axial_rotation(pos: &[(usize, usize)], hs: usize, theta: f32) -> Vec<(f32, f32)> {
    let quarter = hs / 4;
    let inv: Vec<f32> = (0..quarter).map(|j| 1.0 / theta.powf((2 * j) as f32 / (hs / 2) as f32)).collect();
    pos.iter()
        .flat_map(|&(r, c)| {
            let inv = &inv;
            (0..2 * quarter).map(move |j| {
                let a = if j < quarter { r as f32 * inv[j] } else { c as f32 * inv[j - quarter] };
                (a.sin(), a.cos())
            })
        })
        .collect()
}

/// Rotates one head by `rot` in the rotate-half layout: pair `j` is
/// `(head[j], head[j + hs/2])`.
pub(crate) fn rotate_halves(head: &mut [f32], rot: &[(f32, f32)]) {
    let half = head.len() / 2;
    for (j, &(sin, cos)) in rot.iter().enumerate() {
        let (a, z) = (head[j], head[j + half]);
        head[j] = a * cos - z * sin;
        head[j + half] = a * sin + z * cos;
    }
}

/// LFM3-VL's prompt: each `image` token of `ids` (one per image, in
/// order) repeated `counts[k]` times, the image's LM tokens. Returns the
/// expanded ids and the position of each image's first token.
pub fn expand_image_tokens(ids: &[usize], image: usize, counts: &[usize]) -> Result<(Vec<usize>, Vec<usize>), String> {
    let found = ids.iter().filter(|&&t| t == image).count();
    if found != counts.len() {
        return Err(format!("the prompt has {found} image placeholders for {} images", counts.len()));
    }
    let mut out = Vec::with_capacity(ids.len() + counts.iter().sum::<usize>());
    let mut firsts = Vec::with_capacity(counts.len());
    let mut k = 0;
    for &t in ids {
        if t == image {
            firsts.push(out.len());
            out.extend(std::iter::repeat_n(image, counts[k]));
            k += 1;
        } else {
            out.push(t);
        }
    }
    Ok((out, firsts))
}

pub(crate) fn add(x: &mut [f32], b: &[f32]) {
    x.iter_mut().zip(b).for_each(|(v, &b)| *v += b);
}

/// LayerNorm: `(x − mean) / √(var + eps) · w + b`, the variance biased.
pub(crate) fn layer_norm(out: &mut [f32], x: &[f32], (w, b): &(AlignedBuf, AlignedBuf), eps: f32) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / n;
    let (mean, inv) = (mean as f32, (1.0 / (var + eps as f64).sqrt()) as f32);
    for (((o, &v), &w), &b) in out.iter_mut().zip(x).zip(w.iter()).zip(b.iter()) {
        *o = (v - mean) * inv * w + b;
    }
}

/// GELU, tanh approximation (`gelu_pytorch_tanh`).
fn gelu_tanh(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // √(2/π)
    0.5 * x * (1.0 + (C * (x + 0.044715 * x * x * x)).tanh())
}

/// GELU, exact: `x · Φ(x) = ½ x (1 + erf(x / √2))` (`nn.GELU()`).
pub(crate) fn gelu_erf(x: f32) -> f32 {
    let x = x as f64;
    (0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))) as f32
}

/// The error function, from `erfc`'s Chebyshev fit (Numerical Recipes'
/// `erfcc`, fractional error below 1.2e-7 everywhere): enough for f32.
fn erf(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.26551223
        + t * (1.00002368
            + t * (0.37409196
                + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))));
    let erfc = t * poly.exp();
    if x >= 0.0 { 1.0 - erfc } else { erfc - 1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::safetensors::SafeTensors;
    use crate::image::{Image, patches};
    use crate::testutil::{golden, host_golden};

    fn get(st: &SafeTensors, name: &str) -> Vec<f32> {
        let v = st.get(name).unwrap_or_else(|| panic!("reference has no {name}"));
        let mut out = vec![0.0; v.numel()];
        v.to_f32(&mut out);
        out
    }

    /// Largest |a − b| relative to the reference's largest magnitude.
    fn rel_err(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
    }

    fn images(st: &SafeTensors) -> Vec<Image> {
        (0..)
            .map_while(|i| {
                let v = st.get(&format!("img{i}.rgb"))?;
                let (h, w) = (v.shape[0], v.shape[1]);
                let rgb = get(st, &format!("img{i}.rgb")).iter().map(|&x| x as u8).collect();
                Some(Image::new(w, h, rgb).unwrap())
            })
            .collect()
    }

    /// C1: the patches equal the processor's `pixel_values` (its first
    /// temporal copy): sizes, resampled pixels and order.
    #[test]
    fn patches_match_the_processor() {
        let Some(p) = golden("decision/vision.safetensors") else { return };
        let st = SafeTensors::open(p).unwrap();
        let g = Geometry { patch: 16, merge: 2, min_pixels: MIN_PIXELS, max_pixels: 256 * 32 * 32, mean: [0.5; 3], std: [0.5; 3] };
        for (i, img) in images(&st).iter().enumerate() {
            let ours = patches(img, &g).unwrap();
            let grid = get(&st, &format!("img{i}.grid"));
            assert_eq!([ours.grid_h, ours.grid_w], [grid[1] as usize, grid[2] as usize], "image {i}: grid");
            let want = get(&st, &format!("img{i}.pixels"));
            assert_eq!(ours.data.len(), want.len());
            // Back to 8 bits: every resampled pixel exactly.
            let byte = |v: f32| ((v * 0.5 + 0.5) * 255.0).round() as i32;
            let off = ours.data.iter().zip(&want).filter(|(a, b)| byte(**a) != byte(**b)).count();
            assert_eq!(off, 0, "image {i}: {off} of {} values differ", want.len());
            let worst = ours.data.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(worst < 1e-6, "image {i}: normalized values differ by {worst:.2e}");
        }
    }

    /// LFM3-VL V1: `Lfm3VlImageProcessor` is the same pipeline with its
    /// own bounds; its `pixel_values` hold each patch's frame twice
    /// (`[c, t, y, x]`), and ours once (`[c, y, x]`).
    #[test]
    fn lfm3_vl_patches_match_the_processor() {
        let Some(p) = golden("lfm3-vl/ref.safetensors") else { return };
        let st = SafeTensors::open(p).unwrap();
        let g = Geometry { patch: 16, merge: 2, min_pixels: MIN_PIXELS, max_pixels: 256 * 32 * 32, mean: [0.5; 3], std: [0.5; 3] };
        let imgs = images(&st);
        assert_eq!(imgs.len(), 4);
        for (i, img) in imgs.iter().enumerate() {
            let ours = patches(img, &g).unwrap();
            let grid = get(&st, &format!("img{i}.grid"));
            assert_eq!(vec![1, ours.grid_h, ours.grid_w], grid.iter().map(|&v| v as usize).collect::<Vec<_>>(), "image {i}: grid");
            let want = get(&st, &format!("img{i}.pixels"));
            let n = ours.grid_h * ours.grid_w;
            assert_eq!(want.len(), n * 2 * 768, "image {i}: two frames per patch");
            let mut worst = 0f32;
            for (q, (mine, theirs)) in ours.data.chunks_exact(768).zip(want.chunks_exact(1536)).enumerate() {
                for c in 0..3 {
                    for t in 0..2 {
                        let a = &mine[c * 256..(c + 1) * 256];
                        let b = &theirs[(c * 2 + t) * 256..(c * 2 + t + 1) * 256];
                        let e = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
                        assert!(e < 1e-5, "image {i} patch {q} channel {c} frame {t}: off by {e:.2e}");
                        worst = worst.max(e);
                    }
                }
            }
            eprintln!("lfm3-vl image {i}: {}×{} grid, worst {worst:.2e}", ours.grid_h, ours.grid_w);
        }
    }

    /// LFM3-VL V2: the mmproj loads as LFM3-VL with the processor's pixel
    /// bounds; a projector we do not know, or a file missing tensors, is
    /// refused naming what is wrong.
    #[test]
    fn lfm3_vl_mmproj_loads_and_refuses() {
        let Some(path) = host_golden("lfm3-vl/gguf/mmproj-LFM3-VL-2B-F16.gguf") else { return };
        let v = Vision::load(&path, 256).unwrap();
        assert_eq!(v.kind, Kind::Lfm3Vl);
        assert_eq!((v.out_dim, v.dim, v.geometry.patch, v.geometry.merge), (2048, 1024, 16, 2));
        assert_eq!((v.geometry.min_pixels, v.geometry.max_pixels), (65536, 256 * 32 * 32));
        let Tower::Lfm3(t) = &v.tower else { panic!("not the LFM3-VL tower") };
        assert_eq!(t.layer_kinds(), "CCACACACACACAC", "layer_types of config.json");
        assert_eq!(v.merge_eps, 1e-6);

        let g = Gguf::open(&path).unwrap();
        let dir = std::env::temp_dir().join(format!("aether-vision-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, kind: &str| {
            let mut w = crate::format::gguf::Writer::with_metadata_of(&g);
            w.set_str("clip.vision.projector_type", kind);
            let p = dir.join(name);
            w.write(&mut std::fs::File::create(&p).unwrap(), |_| unreachable!()).unwrap();
            p
        };
        let e = Vision::load(write("other.gguf", "resampler"), 256).err().unwrap().to_string();
        assert!(e.contains("\"resampler\"") && e.contains("lfm3vl"), "{e}");
        let e = Vision::load(write("empty.gguf", "lfm3vl"), 256).err().unwrap().to_string();
        assert!(e.contains("missing tensor v.patch_embd.weight"), "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// LFM3-VL V3: every block and the projector rows against transformers.
    fn check_lfm3_encoder(path: std::path::PathBuf, tol: f32) {
        let Some(p) = golden("lfm3-vl/ref.safetensors") else { return };
        let st = SafeTensors::open(p).unwrap();
        let v = Vision::load(&path, 256).unwrap();
        let cores: Vec<usize> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect();
        let pool = ThreadPool::new(&cores).unwrap();
        for (i, img) in images(&st).iter().enumerate() {
            let p = patches(img, &v.geometry).unwrap();
            let mut taps: Vec<(String, f32)> = Vec::new();
            let out = v.encode_traced(&p, Some(&pool), &mut |name, x| {
                let key = if name == "embed" { format!("img{i}.patch") } else { format!("img{i}.{name}") };
                taps.push((name.to_string(), rel_err(x, &get(&st, &key))));
            });
            let proj = rel_err(&out, &get(&st, &format!("img{i}.proj")));
            let worst = taps.iter().fold(0f32, |m, (_, e)| m.max(*e));
            eprintln!("{}: image {i} ({} tokens): worst tap {worst:.2e}, projector {proj:.2e}; {taps:?}", path.display(), v.tokens(&p));
            assert_eq!(taps.len(), 15, "the embedding and 14 blocks");
            for (name, e) in &taps {
                assert!(*e < tol, "image {i} {name}: relative error {e:.2e}");
            }
            assert!(proj < tol, "image {i}: projector relative error {proj:.2e}");
        }
    }

    #[test]
    fn lfm3_vl_f32_encoder_matches_transformers() {
        let Some(p) = host_golden("lfm3-vl/gguf/mmproj-LFM3-VL-2B-f32.gguf") else { return };
        check_lfm3_encoder(p, 1e-4);
    }

    #[test]
    fn lfm3_vl_f16_encoder_matches_transformers() {
        let Some(p) = host_golden("lfm3-vl/gguf/mmproj-LFM3-VL-2B-F16.gguf") else { return };
        check_lfm3_encoder(p, 1e-2);
    }

    fn check_encoder(path: std::path::PathBuf, tol: f32) {
        let Some(p) = golden("decision/vision.safetensors") else { return };
        let st = SafeTensors::open(p).unwrap();
        let v = Vision::load(&path, 256).unwrap();
        let cores: Vec<usize> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect();
        let pool = ThreadPool::new(&cores).unwrap();
        for (i, img) in images(&st).iter().enumerate() {
            let p = patches(img, &v.geometry).unwrap();
            let mut taps: Vec<(String, f32)> = Vec::new();
            let out = v.encode_traced(&p, Some(&pool), &mut |name, x| {
                if let Some(want) = st.get(&format!("img{i}.{name}")).map(|_| get(&st, &format!("img{i}.{name}"))) {
                    taps.push((name.to_string(), rel_err(x, &want)));
                }
            });
            let merged = rel_err(&out, &get(&st, &format!("img{i}.merged")));
            eprintln!("{}: image {i} ({} tokens): {taps:?}, merged {merged:.2e}", path.display(), v.tokens(&p));
            for (name, e) in &taps {
                assert!(*e < tol, "image {i} {name}: relative error {e:.2e}");
            }
            assert!(merged < tol, "image {i}: merged relative error {merged:.2e}");
        }
    }

    /// C3: the F32 encoder against transformers, every tap, relative to
    /// the tap's largest value. Measured on the PC: the embedding 1.7e-6,
    /// block outputs up to 6e-5 by block 11, the merged tokens up to
    /// 1.2e-4 (f32 sums in another order, grown over 12 blocks; LayerNorm
    /// statistics in f64 change nothing). A wrong rotation pairing or
    /// position resampling shows at 1e-2 and more.
    #[test]
    fn f32_encoder_matches_transformers() {
        let Some(p) = host_golden("gguf/mmproj-Intern-Decision-0.8B-f32.gguf") else { return };
        check_encoder(p, 5e-4);
    }

    /// C3: the F16 mmproj, the one users load. The checkpoint is bf16, so
    /// F16 holds it all but the tiniest values: the same errors as F32
    /// (measured: merged up to 2.1e-4).
    #[test]
    fn f16_encoder_matches_transformers() {
        let Some(p) = golden("gguf/mmproj-Intern-Decision-0.8B-f16.gguf") else { return };
        check_encoder(p, 5e-4);
    }

    #[test]
    fn erf_matches_known_values() {
        for (x, want) in
            [(0.0, 0.0), (0.5, 0.520_499_877_813_046_5), (1.0, 0.842_700_792_949_714_9), (2.0, 0.995_322_265_018_952_7), (-1.0, -0.842_700_792_949_714_9)]
        {
            assert!((erf(x) - want).abs() < 2e-7, "erf({x})");
        }
    }
}
