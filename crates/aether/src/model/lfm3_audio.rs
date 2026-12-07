//! LFM3-Audio's networks around the LM, from its mmproj GGUF
//! (`clip.audio.projector_type` `lfm3a`, `clip.gen.audio.projector_type`
//! `lfm3a_gen`):
//!
//! - the audio encoder ([`AudioEncoder`]): log-mel features (128 bins, 100
//!   frames a second) → a downsampler of three stride-2 3 × 3 convolutions
//!   over the (mel, time) plane (`a.conv1d.{0,2,3,5,6}`, `a.pre_encode.out`;
//!   8× in both: 128 mels × 8 frames become one 768-wide row) → 17 LFM2
//!   blocks with causal attention over a window of 32 (`a.blk.*`,
//!   `a.post_ln`) → the projector to the LM's width (`mm.a.mlp.*`:
//!   LayerNorm, linear, exact GELU, linear). One row per 80 ms;
//!   the rows replace the prompt's `<|audio|>` placeholders.

use std::io;
#[cfg(test)]
use std::path::Path;

use super::gguf::{floats, matrix, vector};
use super::lfm_stack::{Block, LfmStack, Mask, Operator, Shape};
use super::vision::{bad, gelu_erf, layer_norm};
use crate::aligned::AlignedBuf;
use crate::format::gguf::Gguf;
use crate::kernels as k;
use crate::pool::{ThreadPool, par_chunks_mut};
use crate::weight::Weight;

#[cfg(feature = "vulkan")]
#[path = "lfm3_audio_gpu.rs"]
pub(crate) mod gpu;

/// The downsampler's channels.
const CONV: usize = 256;
/// RoPE base of the encoder's attention (`encoder.lfm.rope_parameters`); the
/// mmproj does not carry it.
const ENCODER_THETA: f32 = 1e6;
/// The projector's LayerNorm (`nn.LayerNorm` default).
const PROJ_EPS: f32 = 1e-5;

/// A 3 × 3 stride-2 convolution, padding 1: `[out][in_per_group][3][3]`.
struct Conv3 {
    w: AlignedBuf,
    b: AlignedBuf,
    /// Depthwise (one input channel per output) or from a single channel.
    depthwise: bool,
}

/// A linear map with a bias.
pub(crate) struct Linear {
    pub w: Weight,
    pub b: AlignedBuf,
    pub out: usize,
}

impl Linear {
    fn load(g: &Gguf, name: &str, out: usize, inp: usize) -> io::Result<Linear> {
        let w = match g.tensor(&format!("{name}.weight")) {
            // 1 × 1 convolutions are stored with their kernel dims.
            Some(t) if t.dims.len() == 4 => Weight::from(floats(g, &format!("{name}.weight"), out * inp)?),
            _ => matrix(g, &format!("{name}.weight"), out, inp)?,
        };
        Ok(Linear { w, b: floats(g, &format!("{name}.bias"), out)?, out })
    }

    /// `y = W x + b` for `n` rows.
    fn run(&self, pool: Option<&ThreadPool>, y: &mut [f32], x: &[f32], n: usize) {
        k::linear_batch_on(pool, y, x, &self.w, n);
        let b = &self.b;
        par_chunks_mut(pool, y, self.out, &|_, row| row.iter_mut().zip(b.iter()).for_each(|(v, &c)| *v += c));
    }
}

fn silu(x: &mut [f32]) {
    k::silu_inplace(x);
}

pub(crate) struct AudioEncoder {
    pub mels: usize,
    conv_in: Conv3,
    conv_mid: Conv3,
    lin_mid: Linear,
    conv_end: Conv3,
    lin_end: Linear,
    lin_out: Linear,
    pub stack: LfmStack,
    pub(crate) proj_norm: (AlignedBuf, AlignedBuf),
    pub(crate) proj1: Linear,
    pub(crate) proj2: Linear,
    /// The LM's width.
    pub lm_dim: usize,
}

fn u32_key(g: &Gguf, key: &str) -> io::Result<usize> {
    g.get(key).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| bad(format!("missing key {key}")))
}

/// The LFM blocks under `prefix` (`{prefix}.blk.{l}`): a block attends if it
/// has `attn_q`, else it is a short convolution (`conv_dw`).
pub(crate) fn load_blocks(g: &Gguf, prefix: &str, n: usize, s: &Shape, gated: bool) -> io::Result<Vec<Block>> {
    let (dim, hs) = (s.dim, s.head_dim);
    let req = |name: &str, n: usize| vector(g, name, n)?.ok_or_else(|| bad(format!("missing tensor {name}")));
    (0..n)
        .map(|l| {
            let p = |x: &str| format!("{prefix}.blk.{l}.{x}");
            let op = if g.tensor(&p("attn_q.weight")).is_some() {
                Operator::Attention {
                    q: matrix(g, &p("attn_q.weight"), s.heads * hs, dim)?,
                    k: matrix(g, &p("attn_k.weight"), s.kv_heads * hs, dim)?,
                    v: matrix(g, &p("attn_v.weight"), s.kv_heads * hs, dim)?,
                    out: matrix(g, &p("attn_out.weight"), dim, s.heads * hs)?,
                    q_norm: req(&p("attn_q_norm.weight"), hs)?,
                    k_norm: req(&p("attn_k_norm.weight"), hs)?,
                    gate: if gated { Some(matrix(g, &p("attn_gate.weight"), s.heads, dim)?) } else { None },
                }
            } else {
                let t = g.tensor(&p("conv_dw.weight")).ok_or_else(|| bad(format!("{}: neither attn_q nor conv_dw", p(""))))?;
                let width = t.dims[0];
                if !(1..=8).contains(&width) || t.dims[1] != dim {
                    return Err(bad(format!("{}: dims {:?}", p("conv_dw.weight"), t.dims)));
                }
                Operator::Conv {
                    in_proj: matrix(g, &p("conv_pw1.weight"), 3 * dim, dim)?,
                    kernel: floats(g, &p("conv_dw.weight"), dim * width)?,
                    width,
                    out: matrix(g, &p("conv_pw2.weight"), dim, dim)?,
                }
            };
            let post = if s.sandwich { Some((req(&p("attn_post_norm.weight"), dim)?, req(&p("ffn_post_norm.weight"), dim)?)) } else { None };
            Ok(Block {
                op,
                op_norm: req(&p("ln1.weight"), dim)?,
                ffn_norm: req(&p("ln2.weight"), dim)?,
                post,
                w1: matrix(g, &p("ffn_gate.weight"), s.ffn, dim)?,
                w3: matrix(g, &p("ffn_up.weight"), s.ffn, dim)?,
                w2: matrix(g, &p("ffn_down.weight"), dim, s.ffn)?,
            })
        })
        .collect()
}

impl AudioEncoder {
    pub(crate) fn load(g: &Gguf) -> io::Result<AudioEncoder> {
        let ty = g.get("clip.audio.projector_type").and_then(|v| v.as_str()).unwrap_or("");
        if ty != "lfm3a" {
            return Err(bad(format!("clip.audio.projector_type {ty:?}: not an LFM3-Audio mmproj (lfm3a)")));
        }
        let dim = u32_key(g, "clip.audio.embedding_length")?;
        let heads = u32_key(g, "clip.audio.attention.head_count")?;
        let kv_heads = u32_key(g, "clip.audio.attention.head_count_kv")?;
        let mels = u32_key(g, "clip.audio.num_mel_bins")?;
        let lm_dim = u32_key(g, "clip.audio.projection_dim")?;
        if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) || !dim.is_multiple_of(heads) || !mels.is_multiple_of(8) {
            return Err(bad(format!("{dim} wide, {heads} heads over {kv_heads}, {mels} mels")));
        }
        let shape = Shape {
            dim,
            heads,
            kv_heads,
            head_dim: dim / heads,
            ffn: u32_key(g, "clip.audio.feed_forward_length")?,
            eps: g.get("clip.audio.attention.layer_norm_epsilon").and_then(|v| v.as_f64()).unwrap_or(1e-5) as f32,
            sandwich: false,
            theta: ENCODER_THETA,
            rope_pairs: dim / heads / 2,
            mask: Mask::Causal { window: u32_key(g, "clip.audio.window_size")? },
        };
        let blocks = load_blocks(g, "a", u32_key(g, "clip.audio.block_count")?, &shape, false)?;
        let post_ln = vector(g, "a.post_ln.weight", dim)?.ok_or_else(|| bad("missing tensor a.post_ln.weight".into()))?;
        let conv = |i: usize, depthwise: bool| -> io::Result<Conv3> {
            Ok(Conv3 { w: floats(g, &format!("a.conv1d.{i}.weight"), CONV * 9)?, b: floats(g, &format!("a.conv1d.{i}.bias"), CONV)?, depthwise })
        };
        let req = |name: &str, n: usize| vector(g, name, n)?.ok_or_else(|| bad(format!("missing tensor {name}")));
        Ok(AudioEncoder {
            mels,
            conv_in: conv(0, false)?,
            conv_mid: conv(2, true)?,
            lin_mid: Linear::load(g, "a.conv1d.3", CONV, CONV)?,
            conv_end: conv(5, true)?,
            lin_end: Linear::load(g, "a.conv1d.6", CONV, CONV)?,
            lin_out: Linear::load(g, "a.pre_encode.out", dim, mels / 8 * CONV)?,
            stack: LfmStack::new(shape, blocks, Some(post_ln)),
            proj_norm: (req("mm.a.mlp.0.weight", dim)?, req("mm.a.mlp.0.bias", dim)?),
            proj1: Linear::load(g, "mm.a.mlp.1", lm_dim, dim)?,
            proj2: Linear::load(g, "mm.a.mlp.3", lm_dim, lm_dim)?,
            lm_dim,
        })
    }

    #[cfg(test)]
    pub(crate) fn open(path: &Path) -> io::Result<AudioEncoder> {
        AudioEncoder::load(&Gguf::open(path)?)
    }

    /// Rows per clip of `frames` feature frames: one per 8, the last partial.
    pub(crate) fn tokens(frames: usize) -> usize {
        frames.div_ceil(8)
    }

    /// One stride-2 3 × 3 convolution over `x` (`[h][w][c_in]`, channels
    /// last), then (if `point`) a 1 × 1 one, then SiLU: `[h'][w'][256]`.
    fn stage(&self, pool: Option<&ThreadPool>, x: &[f32], h: usize, w: usize, conv: &Conv3, point: Option<&Linear>) -> (Vec<f32>, usize, usize) {
        let (ho, wo) = (h.div_ceil(2), w.div_ceil(2));
        let mut y = vec![0f32; ho * wo * CONV];
        let mut tmp = vec![0f32; ho * wo * CONV];
        self.stage_into(pool, x, h, w, conv, point, &mut y, &mut tmp);
        (y, ho, wo)
    }

    /// [`AudioEncoder::stage`] into caller buffers: `y` holds the output
    /// (`h.div_ceil(2) · w.div_ceil(2) · 256`), `tmp` the same size.
    fn stage_into(
        &self,
        pool: Option<&ThreadPool>,
        x: &[f32],
        h: usize,
        w: usize,
        conv: &Conv3,
        point: Option<&Linear>,
        y: &mut [f32],
        tmp: &mut [f32],
    ) -> (usize, usize) {
        let (ho, wo) = (h.div_ceil(2), w.div_ceil(2));
        let cin = if conv.depthwise { CONV } else { 1 };
        par_chunks_mut(pool, &mut y[..ho * wo * CONV], wo * CONV, &|r, row| {
            for (c0, out) in row.chunks_exact_mut(CONV).enumerate() {
                out.copy_from_slice(&conv.b);
                for ky in 0..3 {
                    let yy = 2 * r + ky;
                    if yy == 0 || yy > h {
                        continue;
                    }
                    for kx in 0..3 {
                        let xx = 2 * c0 + kx;
                        if xx == 0 || xx > w {
                            continue;
                        }
                        let src = &x[((yy - 1) * w + xx - 1) * cin..][..cin];
                        for (ch, o) in out.iter_mut().enumerate() {
                            let v = if conv.depthwise { src[ch] } else { src[0] };
                            *o += conv.w[ch * 9 + ky * 3 + kx] * v;
                        }
                    }
                }
            }
        });
        match point {
            Some(p) => {
                p.run(pool, &mut tmp[..ho * wo * CONV], &y[..ho * wo * CONV], ho * wo);
                par_chunks_mut(pool, &mut tmp[..ho * wo * CONV], CONV, &|_, row| silu(row));
                y[..ho * wo * CONV].copy_from_slice(&tmp[..ho * wo * CONV]);
            }
            None => par_chunks_mut(pool, &mut y[..ho * wo * CONV], CONV, &|_, row| silu(row)),
        }
        (ho, wo)
    }

    /// The encoder over one clip's features (`[frames][mels]`, from
    /// `LogMel::features_clip`): `[tokens][lm_dim]` rows. `tap` sees the
    /// downsampler's rows (`down`), each block (`blk{l}`), the final norm
    /// (`out`) and the projector's rows (`proj`).
    pub(crate) fn encode(&self, features: &[f32], pool: Option<&ThreadPool>, tap: &mut dyn FnMut(&str, &[f32])) -> Vec<f32> {
        let mut rows = self.downsample(features, pool);
        tap("down", &rows);
        self.stack.run(&mut rows, None, pool, tap);
        self.project(&rows, pool, tap)
    }

    /// The downsampler over one clip's features: the stack's input rows
    /// (`[tokens][dim]`).
    pub(crate) fn downsample(&self, features: &[f32], pool: Option<&ThreadPool>) -> Vec<f32> {
        let mels = self.mels;
        let frames = features.len() / mels;
        // The (mel, time) plane with one channel: [mel][frame].
        let mut plane = vec![0f32; mels * frames];
        for (t, row) in features.chunks_exact(mels).enumerate() {
            for (m, &v) in row.iter().enumerate() {
                plane[m * frames + t] = v;
            }
        }
        let (x, h, w) = self.stage(pool, &plane, mels, frames, &self.conv_in, None);
        let (x, h, w) = self.stage(pool, &x, h, w, &self.conv_mid, Some(&self.lin_mid));
        let (x, h, w) = self.stage(pool, &x, h, w, &self.conv_end, Some(&self.lin_end));
        // Per token: channel-major over the remaining mel rows (c · h + m).
        let mut flat = vec![0f32; w * h * CONV];
        par_chunks_mut(pool, &mut flat, h * CONV, &|t, row| {
            for m in 0..h {
                for c in 0..CONV {
                    row[c * h + m] = x[(m * w + t) * CONV + c];
                }
            }
        });
        let dim = self.stack.shape.dim;
        let mut rows = vec![0f32; w * dim];
        self.lin_out.run(pool, &mut rows, &flat, w);
        rows
    }

    /// The projector over the encoder's rows.
    fn project(&self, rows: &[f32], pool: Option<&ThreadPool>, tap: &mut dyn FnMut(&str, &[f32])) -> Vec<f32> {
        let dim = self.stack.shape.dim;
        let n = rows.len() / dim;
        let mut normed = vec![0f32; rows.len()];
        par_chunks_mut(pool, &mut normed, dim, &|i, o| layer_norm(o, &rows[i * dim..(i + 1) * dim], &self.proj_norm, PROJ_EPS));
        let mut mid = vec![0f32; n * self.lm_dim];
        self.proj1.run(pool, &mut mid, &normed, n);
        par_chunks_mut(pool, &mut mid, self.lm_dim, &|_, row| row.iter_mut().for_each(|v| *v = gelu_erf(*v)));
        let mut out = vec![0f32; n * self.lm_dim];
        self.proj2.run(pool, &mut out, &mid, n);
        tap("proj", &out);
        out
    }
}

/// A running ear over 16 kHz samples (`plans/lfm3-duplex.md` D2): one
/// projected row per 80 ms, emitted as soon as the samples the reference's
/// `EarStream` reads for it have arrived (through `1280·j + 1519`), with the
/// reference's per-token chunk RMS.
///
/// Bounded and allocation-free once warm: the mel tail (under `n_fft + hop`
/// samples), the downsampler's last 16 mel frames (`8j − 8 .. 8j + 7`; zeros
/// before the stream's first sample), the stack's `window − 1` keys and
/// values per attention layer (the state trims itself), and fixed scratch.
#[allow(dead_code)] // the duplex loop (D3) is the first caller outside the tests
pub(crate) struct EarStream {
    /// 16 kHz samples from `start`.
    buf: Vec<f32>,
    start: usize,
    /// The next mel frame.
    frame: usize,
    /// The last 16 mel frames: frame `f` at `f % 16`.
    ring: Vec<f32>,
    /// The next ear token.
    next: usize,
    state: super::lfm_stack::StackState,
    feats: Vec<f32>,
    plane: Vec<f32>,
    y1: Vec<f32>,
    y2: Vec<f32>,
    y3: Vec<f32>,
    tmp: Vec<f32>,
    flat: Vec<f32>,
    row: Vec<f32>,
    normed: Vec<f32>,
    mid: Vec<f32>,
    out: Vec<f32>,
}

impl AudioEncoder {
    /// A fresh ear at sample 0 (the front end itself is [`crate::audio::LogMel::lfm3_audio`]).
    #[allow(dead_code)] // the duplex loop (D3) is the first caller outside the tests
    pub(crate) fn ear_stream(&self) -> EarStream {
        let (mels, dim, lm) = (self.mels, self.stack.shape.dim, self.lm_dim);
        let (h1, h2, h3) = (mels / 2, mels / 4, mels / 8);
        EarStream {
            buf: Vec::with_capacity(4096),
            start: 0,
            frame: 0,
            ring: vec![0f32; 16 * mels],
            next: 0,
            state: self.stack.state(),
            feats: Vec::with_capacity(32 * mels),
            plane: vec![0f32; mels * 16],
            y1: vec![0f32; h1 * 8 * CONV],
            y2: vec![0f32; h2 * 4 * CONV],
            y3: vec![0f32; h3 * 2 * CONV],
            tmp: vec![0f32; h1 * 8 * CONV],
            flat: vec![0f32; h3 * CONV],
            row: vec![0f32; dim],
            normed: vec![0f32; dim],
            mid: vec![0f32; lm],
            out: vec![0f32; lm],
        }
    }
}

#[allow(dead_code)] // the duplex loop (D3) is the first caller outside the tests
impl EarStream {
    /// The samples the stream has read through (the reference's
    /// `EarStream.samples`), and the token count emitted.
    pub(crate) fn position(&self) -> (usize, usize) {
        let read = if self.next == 0 { 0 } else { 1280 * (self.next - 1) + 1520 };
        (self.next, read)
    }

    /// The stream's own allocated bytes (buffers and carried state): flat in
    /// steady state, the D2 memory check.
    pub(crate) fn state_bytes(&self) -> usize {
        let cap = |v: &Vec<f32>| v.capacity() * 4;
        cap(&self.buf)
            + cap(&self.ring)
            + cap(&self.feats)
            + cap(&self.plane)
            + cap(&self.y1)
            + cap(&self.y2)
            + cap(&self.y3)
            + cap(&self.tmp)
            + cap(&self.flat)
            + cap(&self.row)
            + cap(&self.normed)
            + cap(&self.mid)
            + cap(&self.out)
            + self.state.bytes()
    }

    /// Push arbitrary 16 kHz samples; each ear token that becomes complete
    /// goes to `on_row(token, row, chunk_rms)` in order. Token `j` is
    /// emitted by the push that brings sample `1280·j + 1519`, never before.
    pub(crate) fn push(
        &mut self,
        mel: &crate::audio::LogMel,
        enc: &AudioEncoder,
        samples: &[f32],
        pool: Option<&ThreadPool>,
        on_row: &mut dyn FnMut(usize, &[f32], f32),
    ) {
        let (mels, hop, n_fft) = (enc.mels, mel.hop, mel.n_fft);
        self.buf.extend_from_slice(samples);
        loop {
            let first = self.frame * hop;
            if self.buf.len() + self.start < first + n_fft {
                break;
            }
            let count = mel.stream_frames(self.buf.len() + self.start - first);
            if count == 0 {
                break;
            }
            self.feats.resize(count * mels, 0.0);
            mel.frames_into(&self.buf[first - self.start..], count, &mut self.feats, pool);
            for i in 0..count {
                let f = self.frame + i;
                let slot = (f % 16) * mels;
                self.ring[slot..slot + mels].copy_from_slice(&self.feats[i * mels..(i + 1) * mels]);
                // Token j's last mel frame is 8j + 7: the ring then holds 8j-8 .. 8j+7.
                if self.next * 8 + 7 == f {
                    self.token(enc, pool, on_row);
                }
            }
            self.frame += count;
        }
        // Keep the next token's RMS history or the next frame's window, whichever is older.
        let next_rms = if self.next == 0 { 0 } else { 1280 * self.next + 240 };
        let keep = next_rms.min(self.frame * hop);
        if keep > self.start {
            self.buf.drain(..keep - self.start);
            self.start = keep;
        }
    }

    /// One ear token from the ring's 16 frames and the buffer's RMS window.
    fn token(&mut self, enc: &AudioEncoder, pool: Option<&ThreadPool>, on_row: &mut dyn FnMut(usize, &[f32], f32)) {
        let j = self.next;
        let mels = enc.mels;
        // The reference's buffer: from frame 0 for token 0 (the padded 8-frame
        // plane), then the 16 frames 8j − 8 .. 8j + 7; the token is the last
        // column, so the conv's edge padding is the buffer's, not the clip's.
        let first = if j == 0 { 0 } else { 8 * j - 8 };
        let width = 8 * j + 8 - first;
        for t in 0..width {
            let slot = ((first + t) % 16) * mels;
            for m in 0..mels {
                self.plane[m * width + t] = self.ring[slot + m];
            }
        }
        let (h1, w1) = enc.stage_into(pool, &self.plane, mels, width, &enc.conv_in, None, &mut self.y1, &mut self.tmp);
        let (h2, w2) = enc.stage_into(pool, &self.y1, h1, w1, &enc.conv_mid, Some(&enc.lin_mid), &mut self.y2, &mut self.tmp);
        let (h3, w3) = enc.stage_into(pool, &self.y2, h2, w2, &enc.conv_end, Some(&enc.lin_end), &mut self.y3, &mut self.tmp);
        debug_assert_eq!(h3, mels / 8);
        // The last output column: the batch's flat layout is c · h + m per token.
        for c in 0..CONV {
            for m in 0..h3 {
                self.flat[c * h3 + m] = self.y3[(m * w3 + w3 - 1) * CONV + c];
            }
        }
        enc.lin_out.run(pool, &mut self.row, &self.flat, 1);
        enc.stack.run_quiet(&mut self.row, &mut self.state, pool);
        layer_norm(&mut self.normed, &self.row, &enc.proj_norm, PROJ_EPS);
        enc.proj1.run(pool, &mut self.mid, &self.normed, 1);
        self.mid.iter_mut().for_each(|v| *v = gelu_erf(*v));
        enc.proj2.run(pool, &mut self.out, &self.mid, 1);
        // The reference's chunk RMS: `[0, 1520)` for token 0, then `[1280j + 240, 1280j + 1520)`.
        let (a, b) = if j == 0 { (0, 1520) } else { (1280 * j + 240, 1280 * j + 1520) };
        let from = a - self.start;
        let window = &self.buf[from..b - self.start];
        let rms = (window.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / window.len() as f64).sqrt() as f32;
        on_row(j, &self.out, rms);
        self.next += 1;
    }
}

/// RoPE base of the depth decoder and the codec decoder (both 1e6, full
/// rotation); the mmproj does not carry them.
const GEN_THETA: f32 = 1e6;
/// MaskGIT passes per frame (`maskgit_steps`).
const MASKGIT_STEPS: usize = 3;

/// Codebooks revealed per pass: equal parts, the remainder in the last
/// (`maskgit_schedule`'s default).
pub(crate) fn schedule(codebooks: usize, steps: usize) -> Vec<usize> {
    let mut s = vec![codebooks / steps; steps];
    s[steps - 1] += codebooks - codebooks / steps * steps;
    s
}

/// The repetition penalty of HF's `RepetitionPenaltyLogitsProcessor` over
/// the codes in `history` (each code once): a positive logit divided by
/// `penalty`, a negative one multiplied.
#[cfg(test)]
pub(crate) fn penalize(logits: &mut [f32], history: impl Iterator<Item = usize>, penalty: f32) {
    if penalty == 1.0 {
        return;
    }
    let mut seen = vec![false; logits.len()];
    for t in history {
        if !std::mem::replace(&mut seen[t], true) {
            let v = &mut logits[t];
            *v = if *v < 0.0 { *v * penalty } else { *v / penalty };
        }
    }
}

/// The depth decoder (`a.gen.code.*`): one speech frame's 12 codes from the
/// LM's hidden state before it.
///
/// - `proj_in` (`depth_linear`, with bias) turns the hidden state into one
///   1024-wide slot per codebook;
/// - each slot adds its codebook's embedding of the known code, or the
///   learned `mask_embd` if the code is still hidden;
/// - three bidirectional LFM3 attention blocks over the 12 slots, then the
///   final norm;
/// - per codebook: RMSNorm (`head_norm`), then logits against that
///   codebook's own embedding table (tied, `embd`, `[12][2017][1024]`).
///
/// It also holds the LM-side table (`out_embd`, `[12 · 2017][lm_dim]`): a
/// frame enters the LM as the sum of its codes' rows.
pub(crate) struct DepthDecoder {
    pub codebooks: usize,
    /// Codes per codebook, the end-of-audio code (`codebook_size − 1`)
    /// included.
    pub codebook_size: usize,
    dim: usize,
    lm_dim: usize,
    proj_in: Linear,
    mask: AlignedBuf,
    /// Per codebook, `[codebook_size, dim]`.
    embd: Vec<Weight>,
    head_norm: AlignedBuf,
    pub stack: LfmStack,
    feed: crate::weight::Rows,
}

impl DepthDecoder {
    pub(crate) fn load(g: &Gguf) -> io::Result<DepthDecoder> {
        let ty = g.get("clip.gen.audio.projector_type").and_then(|v| v.as_str()).unwrap_or("");
        if ty != "lfm3a_gen" {
            return Err(bad(format!("clip.gen.audio.projector_type {ty:?}: no LFM3-Audio speech generator (lfm3a_gen)")));
        }
        let dim = u32_key(g, "clip.gen.audio.embedding_length")?;
        let heads = u32_key(g, "clip.gen.audio.attention.head_count")?;
        let lm_dim = u32_key(g, "clip.gen.audio.projection_dim")?;
        let t = g.tensor("a.gen.code.embd.weight").ok_or_else(|| bad("missing tensor a.gen.code.embd.weight".into()))?;
        let (codebook_size, codebooks) = match t.dims[..] {
            [d, n, c] if d == dim => (n, c),
            _ => return Err(bad(format!("a.gen.code.embd.weight: dims {:?}", t.dims))),
        };
        let q = g.tensor("a.gen.code.blk.0.attn_q.weight").ok_or_else(|| bad("missing tensor a.gen.code.blk.0.attn_q.weight".into()))?;
        let head_dim = q.dims[1] / heads;
        let shape = Shape {
            dim,
            heads,
            kv_heads: u32_key(g, "clip.gen.audio.attention.head_count_kv")?,
            head_dim,
            ffn: u32_key(g, "clip.gen.audio.feed_forward_length")?,
            eps: g.get("clip.gen.audio.attention.layer_norm_epsilon").and_then(|v| v.as_f64()).unwrap_or(1e-5) as f32,
            sandwich: false,
            theta: GEN_THETA,
            rope_pairs: head_dim / 2,
            mask: Mask::Bidirectional,
        };
        let blocks = load_blocks(g, "a.gen.code", u32_key(g, "clip.gen.audio.block_count")?, &shape, true)?;
        // One table per codebook: Q8_0 (the Q8_0 mmproj's) read in place,
        // a float type widened to f32.
        let per = codebook_size * dim;
        let embd = if t.ty == crate::format::gguf::GgmlType::Q8_0 && dim.is_multiple_of(32) {
            let blocks = per / 32;
            let size = std::mem::size_of::<crate::quant::BlockQ8_0>();
            (0..codebooks)
                .map(|c| Ok(Weight::Q8_0(crate::weight::Store::Mapped(crate::weight::Mapped::new(g.map.clone(), t.offset + c * blocks * size, blocks)?))))
                .collect::<io::Result<Vec<_>>>()?
        } else {
            let all = floats(g, "a.gen.code.embd.weight", codebooks * per)?;
            all.chunks_exact(per)
                .map(|c| {
                    let mut b = AlignedBuf::zeros(c.len());
                    b.copy_from_slice(c);
                    Weight::from(b)
                })
                .collect()
        };
        let req = |name: &str, n: usize| vector(g, name, n)?.ok_or_else(|| bad(format!("missing tensor {name}")));
        Ok(DepthDecoder {
            codebooks,
            codebook_size,
            dim,
            lm_dim,
            proj_in: Linear::load(g, "a.gen.code.proj_in", codebooks * dim, lm_dim)?,
            mask: floats(g, "a.gen.code.mask_embd", dim)?,
            embd,
            head_norm: floats(g, "a.gen.code.head_norm.weight", codebooks * dim)?,
            stack: LfmStack::new(shape, blocks, Some(req("a.gen.code.output_norm.weight", dim)?)),
            feed: super::gguf::rows(g, "a.gen.code.out_embd.weight", codebooks * codebook_size, lm_dim)?,
        })
    }

    /// The end-of-audio code: a frame with it in any codebook ends the
    /// speech.
    pub(crate) fn eos_code(&self) -> usize {
        self.codebook_size - 1
    }

    /// The LM's hidden width (the frame embeddings' width).
    #[allow(dead_code)] // D5's API is the first caller outside the tests
    pub(crate) fn width(&self) -> usize {
        self.lm_dim
    }

    /// `proj_in(h)`: the 12 slots of `dim` every pass of a frame starts
    /// from. It depends on `h` alone, so a frame computes it once
    /// ([`DepthDecoder::stop_logits`], [`DepthDecoder::frame`]).
    pub(crate) fn project(&self, h: &[f32], pool: Option<&ThreadPool>) -> Vec<f32> {
        let mut slots = vec![0f32; self.codebooks * self.dim];
        self.proj_in.run(pool, &mut slots, h, 1);
        slots
    }

    /// The logits of every codebook (`[codebooks][codebook_size]`) for the
    /// hidden state `h`, with `codes[c]` known where `!masked[c]`.
    #[cfg(test)]
    pub(crate) fn logits(&self, h: &[f32], codes: &[usize], masked: &[bool], pool: Option<&ThreadPool>) -> Vec<f32> {
        let heads: Vec<usize> = (0..self.codebooks).collect();
        self.logits_of(&self.project(h, pool), codes, masked, &heads, pool)
    }

    /// One pass from the projected slots ([`DepthDecoder::project`]): the
    /// logits of the codebooks in `heads` only, at their places in a
    /// `[codebooks][codebook_size]` buffer (the other rows are zero).
    pub(crate) fn logits_of(&self, projected: &[f32], codes: &[usize], masked: &[bool], heads: &[usize], pool: Option<&ThreadPool>) -> Vec<f32> {
        let (dim, nc, cs) = (self.dim, self.codebooks, self.codebook_size);
        let mut slots = projected.to_vec();
        let mut row = vec![0f32; dim];
        for (c, slot) in slots.chunks_exact_mut(dim).enumerate() {
            let add: &[f32] = if masked[c] {
                &self.mask
            } else {
                self.embd[c].row_f32(codes[c], &mut row);
                &row
            };
            slot.iter_mut().zip(add).for_each(|(s, &a)| *s += a);
        }
        self.stack.run(&mut slots, None, pool, &mut |_, _| {});
        let mut some = vec![0f32; heads.len() * cs];
        par_chunks_mut(pool, &mut some, cs, &|i, out| {
            let c = heads[i];
            let mut normed = vec![0f32; dim];
            k::rmsnorm(&mut normed, &slots[c * dim..(c + 1) * dim], &self.head_norm[c * dim..(c + 1) * dim], self.stack.shape.eps);
            k::linear_on(None, out, &normed, &self.embd[c]);
        });
        let mut logits = vec![0f32; nc * cs];
        for (i, &c) in heads.iter().enumerate() {
            logits[c * cs..(c + 1) * cs].copy_from_slice(&some[i * cs..(i + 1) * cs]);
        }
        logits
    }

    /// The first decoding pass's raw logits (`[12][2017]`) from the
    /// projected slots: every codebook masked, the state the stop score `r`
    /// is read from (`decide.first_pass`). MaskGIT's first pass is this same
    /// computation, so [`DepthDecoder::frame`] takes them back instead of
    /// repeating it.
    pub(crate) fn stop_logits(&self, projected: &[f32], pool: Option<&ThreadPool>) -> Vec<f32> {
        let codes = vec![0usize; self.codebooks];
        let masked = vec![true; self.codebooks];
        let heads: Vec<usize> = (0..self.codebooks).collect();
        self.logits_of(projected, &codes, &masked, &heads, pool)
    }

    /// The stop score: the mean over the codebooks of `softmax(logits)[2016]`
    /// in f32, from [`DepthDecoder::stop_logits`] (`decide.read`).
    #[allow(dead_code)] // D5's API is the first caller outside the tests
    pub(crate) fn stop_score(&self, logits: &[f32]) -> f32 {
        let cs = self.codebook_size;
        let mut r = 0f32;
        for c in 0..self.codebooks {
            let row = &logits[c * cs..(c + 1) * cs];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|&l| (l - mx).exp()).sum();
            r += (row[self.eos_code()] - mx).exp() / sum;
        }
        r / self.codebooks as f32
    }

    /// MaskGIT over one frame: the codebooks revealed in `order` over
    /// `MASKGIT_STEPS` passes (4, 4, 4 for 12), each pass running the
    /// decoder with the codebooks not yet revealed masked. `pick` chooses a
    /// codebook's code from its logits (it may change them: penalties,
    /// temperature). `projected` is [`DepthDecoder::project`] of the
    /// frame's hidden state. `first`, when given, is the already-computed
    /// first pass ([`DepthDecoder::stop_logits`]) and saves that pass. A
    /// pass computes only the heads of the codebooks it reveals.
    pub(crate) fn frame(
        &self,
        projected: &[f32],
        order: &[usize],
        first: Option<&mut [f32]>,
        pick: &mut dyn FnMut(usize, &mut [f32]) -> usize,
        pool: Option<&ThreadPool>,
    ) -> Vec<usize> {
        let mut pass = |codes: &[usize], masked: &[bool], heads: &[usize]| Ok(self.logits_of(projected, codes, masked, heads, pool));
        self.frame_by(order, first, &mut pass, pick).expect("the CPU's passes do not fail")
    }

    /// [`DepthDecoder::frame`] with the passes from `pass(codes, masked, heads)`: the logits
    /// (`[codebooks][codebook_size]`) of the codebooks in `heads`, the CPU's or a device's.
    pub(crate) fn frame_by(
        &self,
        order: &[usize],
        mut first: Option<&mut [f32]>,
        pass: &mut DepthPass<'_>,
        pick: &mut dyn FnMut(usize, &mut [f32]) -> usize,
    ) -> Result<Vec<usize>, String> {
        let (nc, cs) = (self.codebooks, self.codebook_size);
        assert_eq!(order.len(), nc);
        let mut codes = vec![0usize; nc];
        let mut masked = vec![true; nc];
        let mut start = 0;
        for (i, size) in schedule(nc, MASKGIT_STEPS).into_iter().enumerate() {
            let mut computed;
            let reveal = &order[start..start + size];
            let logits: &mut [f32] = match i {
                0 if first.is_some() => first.take().expect("the first pass"),
                _ => {
                    computed = pass(&codes, &masked, reveal)?;
                    &mut computed
                }
            };
            for &c in reveal {
                codes[c] = pick(c, &mut logits[c * cs..(c + 1) * cs]);
            }
            for &c in reveal {
                masked[c] = false;
            }
            start += size;
        }
        Ok(codes)
    }

    /// The LM's input row for one frame: the sum of its codes' rows.
    pub(crate) fn frame_embedding(&self, codes: &[usize], out: &mut [f32]) {
        let mut row = vec![0f32; self.lm_dim];
        out.fill(0.0);
        for (c, &code) in codes.iter().enumerate() {
            self.feed.row_f32(c * self.codebook_size + code, &mut row);
            out.iter_mut().zip(&row).for_each(|(o, &r)| *o += r);
        }
    }
}

/// One depth decoder pass for [`DepthDecoder::frame_by`]: `(codes, masked, heads)` to the logits
/// (`[codebooks][codebook_size]`) of the codebooks in `heads`.
pub(crate) type DepthPass<'a> = dyn FnMut(&[usize], &[bool], &[usize]) -> Result<Vec<f32>, String> + 'a;

/// The LiquidCodec decoder (`a.gen.wav.*`), 12 codes per 80 ms frame to
/// 24 kHz samples:
///
/// 1. FSQ: each code is 4 levels (`quant.first.codebook`, `[2016][4]`),
///    the 12 × 4 values through `quant.first.out_proj` (48 → 256) and
///    `tfm.in_proj` (256 → 512);
/// 2. each frame repeated 6 times (nearest upsampling to 75 rows a second);
/// 3. 8 LFM3 blocks with the sandwich norm, short convolutions of 7 taps
///    and attention (layers 2, 4, 6) over a causal window of 30 rows, then
///    `tfm.output_norm`;
/// 4. `tfm.out_proj` (512 → 1282): 641 log-magnitudes and 641 angles per
///    row, an STFT frame;
/// 5. the inverse STFT: 1280-point inverse real FFTs, a periodic Hann
///    window, overlap-add every 320 samples, divided by the summed squared
///    window; 480 samples trimmed at each end, so a frame gives 1920.
pub(crate) struct CodecDecoder {
    levels: AlignedBuf,
    /// Codes per codebook without the end-of-audio code.
    pub codes: usize,
    pub codebooks: usize,
    quant_out: Linear,
    in_proj: Linear,
    pub stack: LfmStack,
    out_proj: Linear,
    upsample: usize,
    n_fft: usize,
    hop: usize,
    hann: Vec<f64>,
    fft: crate::audio::Fft,
}

impl CodecDecoder {
    pub(crate) fn load(g: &Gguf, codebooks: usize) -> io::Result<CodecDecoder> {
        let t = g.tensor("a.gen.wav.quant.first.codebook.weight").ok_or_else(|| bad("missing tensor a.gen.wav.quant.first.codebook.weight".into()))?;
        let (per, codes) = match t.dims[..] {
            [p, n] => (p, n),
            _ => return Err(bad(format!("a.gen.wav.quant.first.codebook.weight: dims {:?}", t.dims))),
        };
        let levels = floats(g, "a.gen.wav.quant.first.codebook.weight", per * codes)?;
        let dim = g.tensor("a.gen.wav.tfm.in_proj.weight").map(|t| t.dims[1]).ok_or_else(|| bad("missing tensor a.gen.wav.tfm.in_proj.weight".into()))?;
        let qdim = g.tensor("a.gen.wav.quant.first.out_proj.weight").map(|t| t.dims[1]).unwrap_or(0);
        let spec = g.tensor("a.gen.wav.tfm.out_proj.weight").map(|t| t.dims[1]).unwrap_or(0);
        let n_fft = (spec / 2 - 1) * 2;
        // The codec's own hyperparameters (`audio_tokenizer/config.json`):
        // the mmproj names its tensors but carries none of these.
        let (heads, kv_heads, head_dim, ffn, window, layers) = (8, 2, 64, 2304, 30, 8);
        let shape =
            Shape { dim, heads, kv_heads, head_dim, ffn, eps: 1e-5, sandwich: true, theta: GEN_THETA, rope_pairs: head_dim / 2, mask: Mask::Causal { window } };
        let blocks = load_blocks(g, "a.gen.wav.tfm", layers, &shape, true)?;
        let req = |name: &str, n: usize| vector(g, name, n)?.ok_or_else(|| bad(format!("missing tensor {name}")));
        Ok(CodecDecoder {
            levels,
            codes,
            codebooks,
            quant_out: Linear::load(g, "a.gen.wav.quant.first.out_proj", qdim, codebooks * per)?,
            in_proj: Linear::load(g, "a.gen.wav.tfm.in_proj", dim, qdim)?,
            stack: LfmStack::new(shape, blocks, Some(req("a.gen.wav.tfm.output_norm.weight", dim)?)),
            out_proj: Linear::load(g, "a.gen.wav.tfm.out_proj", spec, dim)?,
            upsample: 6,
            n_fft,
            hop: n_fft / 4,
            hann: (0..n_fft).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n_fft as f64).cos()).collect(),
            fft: crate::audio::Fft::new(n_fft),
        })
    }

    /// Samples per frame (1920).
    #[cfg(test)]
    pub(crate) fn frame_samples(&self) -> usize {
        self.upsample * self.hop
    }

    /// Steps 1–4 for `frames` (`[n][codebooks]`, no end-of-audio code):
    /// the spectra, `[6 n][n_fft + 2]` (log-magnitudes then angles), with
    /// the stack continuing `state`.
    pub(crate) fn spectra(
        &self,
        frames: &[usize],
        state: Option<&mut super::lfm_stack::StackState>,
        pool: Option<&ThreadPool>,
        tap: &mut dyn FnMut(&str, &[f32]),
    ) -> Vec<f32> {
        let nc = self.codebooks;
        let n = frames.len() / nc;
        let per = self.levels.len() / self.codes;
        let mut lv = vec![0f32; n * nc * per];
        for (i, &c) in frames.iter().enumerate() {
            lv[i * per..(i + 1) * per].copy_from_slice(&self.levels[c * per..(c + 1) * per]);
        }
        let mut q = vec![0f32; n * self.quant_out.out];
        self.quant_out.run(pool, &mut q, &lv, n);
        tap("fsq", &q);
        let dim = self.stack.shape.dim;
        let mut e = vec![0f32; n * dim];
        self.in_proj.run(pool, &mut e, &q, n);
        tap("emb", &e);
        let mut x: Vec<f32> = e.chunks_exact(dim).flat_map(|r| std::iter::repeat_n(r, self.upsample).flatten().copied()).collect();
        self.stack.run(&mut x, state, pool, tap);
        let rows = n * self.upsample;
        let mut spec = vec![0f32; rows * self.out_proj.out];
        self.out_proj.run(pool, &mut spec, &x, rows);
        tap("spec", &spec);
        spec
    }

    /// One windowed inverse FFT per spectrum row: `[rows][n_fft]`.
    pub(crate) fn frames_of(&self, spec: &[f32], pool: Option<&ThreadPool>) -> Vec<f32> {
        let (nf, bins) = (self.n_fft, self.n_fft / 2 + 1);
        let rows = spec.len() / (2 * bins);
        let mut out = vec![0f32; rows * nf];
        par_chunks_mut(pool, &mut out, nf, &|r, o| {
            let s = &spec[r * 2 * bins..(r + 1) * 2 * bins];
            let (logmag, angle) = s.split_at(bins);
            // The full spectrum, Hermitian; the imaginary parts at DC and
            // Nyquist are dropped (irfft's convention). The inverse as
            // conj(FFT(conj(Y))) / n.
            let mut y = vec![(0.0f64, 0.0f64); nf];
            for kk in 0..bins {
                let m = (logmag[kk] as f64).exp();
                let (sn, cs) = (angle[kk] as f64).sin_cos();
                let (re, im) = if kk == 0 || kk == bins - 1 { (m * cs, 0.0) } else { (m * cs, m * sn) };
                y[kk] = (re, -im);
                if kk > 0 && kk < bins - 1 {
                    y[nf - kk] = (re, im);
                }
            }
            let mut z = vec![(0.0, 0.0); nf];
            self.fft.run(&y, &mut z);
            for (i, (oo, &(re, _))) in o.iter_mut().zip(&z).enumerate() {
                *oo = (re / nf as f64 * self.hann[i]) as f32;
            }
        });
        out
    }

    /// A streaming decode: [`CodecDecoder::decode_next`] piece by piece,
    /// then [`CodecDecoder::finish`], gives what [`CodecDecoder::decode`]
    /// gives for all the frames at once.
    pub(crate) fn stream(&self) -> CodecStream {
        CodecStream { state: self.stack.state(), audio: Vec::new(), env: Vec::new(), start: 0, rows: 0 }
    }

    /// The samples `frames` (`[n][codebooks]`) complete: the stack carries
    /// its state, and the overlap-add keeps the window tails the next rows
    /// add to. The output runs `(n_fft − hop) / 2` samples behind the
    /// frames until [`CodecDecoder::finish`].
    pub(crate) fn decode_next(&self, s: &mut CodecStream, frames: &[usize], pool: Option<&ThreadPool>) -> Vec<f32> {
        if frames.is_empty() {
            return Vec::new();
        }
        let spec = self.spectra(frames, Some(&mut s.state), pool, &mut |_, _| {});
        let win = self.frames_of(&spec, pool);
        let (nf, hop) = (self.n_fft, self.hop);
        // `audio[i]` is position `start + i`; row r starts at r · hop.
        for w in win.chunks_exact(nf) {
            let at = s.rows * hop - s.start;
            if s.audio.len() < at + nf {
                s.audio.resize(at + nf, 0.0);
                s.env.resize(at + nf, 0.0);
            }
            for i in 0..nf {
                s.audio[at + i] += w[i] as f64;
                s.env[at + i] += self.hann[i] * self.hann[i];
            }
            s.rows += 1;
        }
        // No later row reaches below rows · hop.
        self.emit(s, s.rows * hop)
    }

    /// The rest of a stream: up to the last row's end, less the trim.
    pub(crate) fn finish(&self, s: &mut CodecStream) -> Vec<f32> {
        if s.rows == 0 {
            return Vec::new();
        }
        let end = (s.rows - 1) * self.hop + self.n_fft - (self.n_fft - self.hop) / 2;
        self.emit(s, end)
    }

    /// Positions `start .. end` normalized, the first `trim` never.
    fn emit(&self, s: &mut CodecStream, end: usize) -> Vec<f32> {
        let trim = (self.n_fft - self.hop) / 2;
        let from = s.start.max(trim);
        let out = (from..end).map(|p| (s.audio[p - s.start] / s.env[p - s.start]) as f32).collect();
        let done = end - s.start;
        s.audio.drain(..done);
        s.env.drain(..done);
        s.start = end;
        out
    }

    /// The whole decode of `frames` (`[n][codebooks]`): `1920 n` samples.
    #[cfg(test)]
    pub(crate) fn decode(&self, frames: &[usize], pool: Option<&ThreadPool>, tap: &mut dyn FnMut(&str, &[f32])) -> Vec<f32> {
        let spec = self.spectra(frames, None, pool, tap);
        let win = self.frames_of(&spec, pool);
        let (nf, hop) = (self.n_fft, self.hop);
        let rows = win.len() / nf;
        if rows == 0 {
            return Vec::new();
        }
        let len = (rows - 1) * hop + nf;
        let (mut audio, mut env) = (vec![0f64; len], vec![0f64; len]);
        for (r, w) in win.chunks_exact(nf).enumerate() {
            for i in 0..nf {
                audio[r * hop + i] += w[i] as f64;
                env[r * hop + i] += self.hann[i] * self.hann[i];
            }
        }
        let trim = (nf - hop) / 2;
        (trim..len - trim).map(|i| (audio[i] / env[i]) as f32).collect()
    }
}

/// A streaming decode's carry ([`CodecDecoder::stream`]).
pub(crate) struct CodecStream {
    state: super::lfm_stack::StackState,
    /// The overlap-add and the summed squared window from position `start`.
    audio: Vec<f64>,
    env: Vec<f64>,
    start: usize,
    /// Spectrum rows added.
    rows: usize,
}

/// Everything an LFM3-Audio mmproj holds, loaded with the model
/// ([`crate::api::LoadOptions::mmproj`]): the front end and encoder for
/// audio in; the depth decoder and the codec for speech out (an mmproj
/// without them, `clip.has_gen_audio_encoder` false, hears but does not
/// speak).
pub(crate) struct Lfm3Audio {
    pub mel: crate::audio::LogMel,
    pub encoder: AudioEncoder,
    pub speech: Option<(DepthDecoder, CodecDecoder)>,
}

impl Lfm3Audio {
    /// Whether `g` is an audio mmproj (`clip.has_audio_encoder`).
    pub(crate) fn is_audio(g: &Gguf) -> bool {
        g.get("clip.has_audio_encoder").and_then(|v| v.as_bool()).unwrap_or(false)
    }

    pub(crate) fn load(g: &Gguf) -> io::Result<Lfm3Audio> {
        let encoder = AudioEncoder::load(g)?;
        if encoder.mels != 128 {
            return Err(bad(format!("{} mel bins: LFM3-Audio's front end has 128", encoder.mels)));
        }
        let speech = if g.get("clip.has_gen_audio_encoder").and_then(|v| v.as_bool()).unwrap_or(false) {
            let depth = DepthDecoder::load(g)?;
            let codec = CodecDecoder::load(g, depth.codebooks)?;
            if codec.codes + 1 != depth.codebook_size {
                return Err(bad(format!("the codec has {} codes, the depth decoder {} (with end of audio)", codec.codes, depth.codebook_size)));
            }
            Some((depth, codec))
        } else {
            None
        };
        Ok(Lfm3Audio { mel: crate::audio::LogMel::lfm3_audio(), encoder, speech })
    }

    /// One 16 kHz clip's rows for the LM (`[tokens][lm_dim]`).
    pub(crate) fn encode(&self, samples: &[f32], pool: Option<&ThreadPool>) -> Vec<f32> {
        let feats = self.mel.features_clip(samples, pool);
        self.encoder.encode(&feats, pool, &mut |_, _| {})
    }

    /// LM tokens a clip of `samples` becomes.
    pub(crate) fn tokens(&self, samples: usize) -> usize {
        AudioEncoder::tokens(self.mel.clip_frames(samples))
    }
}

/// What a reply is being written as.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Mode {
    Text,
    /// Speech frames until an end-of-audio frame (after `<|audio_start|>`).
    Audio,
    /// Blocks of text tokens and speech frames (after `<|mixed_start|>`).
    Interleaved,
}

/// The special ids generation reads (LFM3-Audio's `config.json`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpeechIds {
    pub audio: usize,
    pub audio_out: usize,
    pub audio_start: usize,
    pub mixed_start: usize,
    pub text_end: usize,
    pub eos: usize,
}

impl SpeechIds {
    pub(crate) fn find(id: &dyn Fn(&str) -> Option<usize>) -> Result<SpeechIds, String> {
        let get = |t: &str| id(t).ok_or_else(|| format!("the vocabulary has no {t}"));
        Ok(SpeechIds {
            audio: get("<|audio|>")?,
            audio_out: get("<|audio_out|>")?,
            audio_start: get("<|audio_start|>")?,
            mixed_start: get("<|mixed_start|>")?,
            text_end: get("<|text_end|>")?,
            eos: get("<|im_end|>")?,
        })
    }
}

/// One generated slot.
pub(crate) enum Slot<'a> {
    Text(usize),
    /// A speech frame's codes (never the end-of-audio frame).
    Frame(&'a [usize]),
}

/// Text tokens and speech frames per interleaved block
/// (`interleaved_n_text`, `interleaved_n_audio`).
pub(crate) const INTERLEAVED_TEXT: usize = 6;
pub(crate) const INTERLEAVED_AUDIO: usize = 12;

/// One row of a duplex step: a text token, an ear row, a frame's embedding.
#[allow(dead_code)] // D5's API is the first caller outside the tests
#[derive(Clone, Copy)]
pub(crate) enum Input<'a> {
    Token(usize),
    Embed(&'a [f32]),
}

/// The LM a speech reply runs on: the CPU's [`super::Transformer`], or a
/// device's (`api.rs`). Each step leaves the hidden state after the final
/// norm in [`SpeechLm::hidden`], for the depth decoder.
pub(crate) trait SpeechLm {
    /// A decode step of `token` at `pos`: the logits.
    fn step(&mut self, token: usize, pos: usize) -> Result<&[f32], String>;
    /// A decode step of a given input row (a frame's codebook rows).
    fn step_embed(&mut self, row: &[f32], pos: usize) -> Result<&[f32], String>;
    fn hidden(&self) -> &[f32];
    /// Threads for the depth decoder and the codec.
    fn pool(&self) -> Option<&ThreadPool>;

    /// The depth decoder on this LM's GPU, when it runs on one and the decoder fits
    /// ([`gpu::DepthGpu`]); `None` runs it on [`SpeechLm::pool`].
    #[cfg(feature = "vulkan")]
    fn depth_gpu(&mut self, _dd: &DepthDecoder) -> Option<(&crate::kernels::vulkan::Gpu, &mut gpu::DepthGpu)> {
        None
    }

    /// One pass over `inputs` at positions `pos ..` (the duplex step's
    /// chunking: one call per pending group); the logits after the last row,
    /// whose hidden [`SpeechLm::hidden`] returns. The CPU runs them as one
    /// batched pass; a device backend may step them one by one, which is the
    /// same arithmetic for a causal model.
    #[allow(dead_code)] // D5's API is the first caller outside the tests
    fn step_inputs(&mut self, inputs: &[Input<'_>], pos: usize) -> Result<&[f32], String> {
        let last = inputs.len() - 1;
        for (i, input) in inputs.iter().enumerate().take(last) {
            match input {
                Input::Token(t) => {
                    self.step(*t, pos + i)?;
                }
                Input::Embed(row) => {
                    self.step_embed(row, pos + i)?;
                }
            }
        }
        match inputs[last] {
            Input::Token(t) => self.step(t, pos + last),
            Input::Embed(row) => self.step_embed(row, pos + last),
        }
    }

    /// Whether [`SpeechLm::step_inputs_beside`] runs its CPU work while the
    /// step computes (the step is off the CPU), rather than before it.
    fn overlaps(&self) -> bool {
        false
    }

    /// [`SpeechLm::step_inputs`] with `beside(pool)` run on [`SpeechLm::pool`]'s
    /// threads: while the step computes where [`SpeechLm::overlaps`],
    /// otherwise before it.
    fn step_inputs_beside(&mut self, inputs: &[Input<'_>], pos: usize, beside: &mut (dyn FnMut(Option<&ThreadPool>) + Send)) -> Result<&[f32], String> {
        beside(self.pool());
        self.step_inputs(inputs, pos)
    }
}

/// [`SpeechLm::step_inputs_beside`] for an LM whose step runs off the CPU
/// (a GPU's): `step` on a thread of its own while `beside(pool)` runs on
/// this one (the pool's share 0 is the calling thread).
#[cfg(feature = "vulkan")]
pub(crate) fn step_beside<'s>(
    pool: Option<&ThreadPool>,
    beside: &mut (dyn FnMut(Option<&ThreadPool>) + Send),
    step: impl FnOnce() -> Result<&'s [f32], String> + Send,
) -> Result<&'s [f32], String> {
    std::thread::scope(|sc| {
        let h = sc.spawn(step);
        beside(pool);
        h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))
    })
}

impl SpeechLm for super::Transformer {
    fn step(&mut self, token: usize, pos: usize) -> Result<&[f32], String> {
        Ok(self.forward(token, pos))
    }

    fn step_embed(&mut self, row: &[f32], pos: usize) -> Result<&[f32], String> {
        Ok(self.forward_embed(row, pos))
    }

    fn hidden(&self) -> &[f32] {
        super::Transformer::hidden(self)
    }

    fn pool(&self) -> Option<&ThreadPool> {
        super::Transformer::pool(self)
    }

    /// The duplex step's chunks as one batched embed pass
    /// ([`Transformer::forward_batch_with`]).
    #[allow(dead_code)] // D5's API is the first caller outside the tests
    fn step_inputs(&mut self, inputs: &[Input<'_>], pos: usize) -> Result<&[f32], String> {
        let mut tokens = vec![0usize; inputs.len()];
        let mut embeds: Vec<(usize, &[f32])> = Vec::new();
        for (i, input) in inputs.iter().enumerate() {
            match input {
                Input::Token(t) => tokens[i] = *t,
                Input::Embed(row) => embeds.push((pos + i, row)),
            }
        }
        Ok(self.forward_batch_with(&tokens, pos, &embeds))
    }
}

/// The reply after a prompt whose last logits are `logits` (the LM's hidden
/// state for them in `lm.hidden()`), next position `pos`. The mode machine
/// of the reference's `generate` for one row:
///
/// - text: a token from `text` (`suppress` set to −∞ first). `<|im_end|>`
///   ends the reply; `<|text_end|>` ends it too, except inside an
///   interleaved reply, where it closes the text and the rest is speech;
///   `<|audio_start|>` switches to speech, `<|mixed_start|>` to interleaved;
/// - speech: a frame from the depth decoder by MaskGIT, the codebooks in
///   `order()`'s order, each code from `audio[c]` (its penalty window counts
///   that codebook's earlier frames). A frame with the end-of-audio code
///   anywhere ends the speech (fed back as all end-of-audio codes) and
///   returns to text;
/// - interleaved: 6 text slots, then 12 speech frames, and so on, until the
///   text is closed.
///
/// Each slot is fed back (a token's embedding, a frame's summed codebook
/// rows) unless it is the last. `on` sees each slot (with the LM's threads,
/// for a codec to decode on) and returns false to stop. At most `max_slots`
/// slots; returns the next position, or the LM's error.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate(
    lm: &mut dyn SpeechLm,
    depth: &DepthDecoder,
    ids: &SpeechIds,
    mut logits: Vec<f32>,
    mut pos: usize,
    mut mode: Mode,
    max_slots: usize,
    suppress: &[usize],
    text: &mut crate::model::sampler::Sampler,
    audio: &mut [crate::model::sampler::Sampler],
    order: &mut dyn FnMut() -> Vec<usize>,
    on: &mut dyn FnMut(Slot, Option<&ThreadPool>) -> bool,
) -> Result<usize, String> {
    let eos_code = depth.eos_code();
    let mut hidden = lm.hidden().to_vec();
    let (mut slots_left, mut speaking, mut text_done) = (INTERLEAVED_TEXT, false, false);
    let mut row = vec![0f32; hidden.len()];
    for step in 0..max_slots {
        let interleaving = mode == Mode::Interleaved;
        let mut finished = false;
        enum Next {
            Token(usize),
            Frame,
        }
        let next = if mode == Mode::Audio || (interleaving && speaking) {
            let pool = lm.pool();
            // `pick` applies the codebook's penalties itself.
            let mut pick = |c: usize, l: &mut [f32]| audio[c].pick(l);
            let mut codes = depth.frame(&depth.project(&hidden, pool), &order(), None, &mut pick, pool);
            if codes.contains(&eos_code) {
                codes.fill(eos_code);
                mode = Mode::Text;
            } else {
                for (s, &c) in audio.iter_mut().zip(&codes) {
                    s.accept(c);
                }
                finished = !on(Slot::Frame(&codes), pool);
            }
            depth.frame_embedding(&codes, &mut row);
            Next::Frame
        } else {
            for &t in suppress {
                logits[t] = f32::NEG_INFINITY;
            }
            let t = text.pick(&mut logits);
            text.accept(t);
            finished = !on(Slot::Text(t), lm.pool());
            if t == ids.text_end {
                if interleaving {
                    (text_done, speaking) = (true, true);
                } else {
                    finished = true;
                }
            } else if t == ids.eos {
                finished = true;
            } else if interleaving {
            } else if t == ids.audio_start {
                mode = Mode::Audio;
            } else if t == ids.mixed_start {
                mode = Mode::Interleaved;
                (slots_left, speaking, text_done) = (INTERLEAVED_TEXT, false, false);
            }
            Next::Token(t)
        };
        if interleaving && !text_done {
            slots_left -= 1;
            if slots_left == 0 {
                speaking = !speaking;
                slots_left = if speaking { INTERLEAVED_AUDIO } else { INTERLEAVED_TEXT };
            }
        }
        if finished || step + 1 == max_slots {
            break;
        }
        logits = match next {
            Next::Token(t) => lm.step(t, pos)?.to_vec(),
            Next::Frame => lm.step_embed(&row, pos)?.to_vec(),
        };
        hidden.copy_from_slice(lm.hidden());
        pos += 1;
    }
    Ok(pos)
}

/// A random order of `n` codebooks (Fisher–Yates on xorshift64*).
pub(crate) fn random_order(n: usize, rng: &mut u64) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        *rng ^= *rng >> 12;
        *rng ^= *rng << 25;
        *rng ^= *rng >> 27;
        let r = rng.wrapping_mul(0x2545_F491_4F6C_DD1D);
        v.swap(i, (r >> 32) as usize % (i + 1));
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::LogMel;
    use crate::format::safetensors::SafeTensors;
    use crate::testutil::{golden, host_golden};

    fn get(st: &SafeTensors, name: &str) -> Vec<f32> {
        let v = st.get(name).unwrap_or_else(|| panic!("reference has no {name}"));
        let mut out = vec![0.0; v.numel()];
        v.to_f32(&mut out);
        out
    }

    fn pool() -> ThreadPool {
        ThreadPool::new(&(0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect::<Vec<_>>()).unwrap()
    }

    /// Largest difference relative to the reference's largest magnitude.
    fn rel(ours: &[f32], want: &[f32]) -> f32 {
        assert_eq!(ours.len(), want.len());
        let scale = want.iter().fold(0f32, |m, x| m.max(x.abs()));
        ours.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale
    }

    /// H2 / H3: the downsampler, every encoder block, the final norm and the
    /// projector against the reference on the four ASR clips (features from
    /// our own front end, which H1 checks).
    fn check(mmproj: &str, tol_layers: f32, tol_last: f32) {
        let (Some(p), Some(mm)) = (golden("lfm3-audio/asr.safetensors"), host_golden(mmproj)) else { return };
        let st = SafeTensors::open(p).unwrap();
        let enc = AudioEncoder::open(&mm).unwrap();
        assert_eq!(enc.stack.kinds(), "CCACCACCACCACCAAA");
        let (mel, pool) = (LogMel::lfm3_audio(), pool());
        for i in 0..4 {
            let samples = get(&st, &format!("clip{i}.samples"));
            let feats = mel.features_clip(&samples, Some(&pool));
            let mut worst = Vec::new();
            let rows = enc.encode(&feats, Some(&pool), &mut |name, x| {
                let key = match name {
                    "out" => "enc_out".to_string(),
                    n if n.starts_with("blk") => format!("enc{}", &n[3..]),
                    n => n.to_string(),
                };
                worst.push((key.clone(), rel(x, &get(&st, &format!("clip{i}.{key}")))));
            });
            assert_eq!(rows.len() / 2048, AudioEncoder::tokens(feats.len() / 128));
            eprintln!("{mmproj} clip {i}: {:?}", worst.iter().map(|(k, e)| format!("{k} {e:.1e}")).collect::<Vec<_>>());
            for (k, e) in &worst {
                let tol = if k == "proj" || k == "enc_out" { tol_last } else { tol_layers };
                assert!(*e < tol, "clip {i}: {k} off by {e:.2e} of the largest");
            }
        }
    }

    /// The F16 mmproj holds the checkpoint's own values: the checkpoint is
    /// BF16, and BF16 values in F16's range convert exactly. So it is held
    /// to the f32 tolerance (measured: within 1e-5).
    const F16: &str = "lfm3-audio/gguf/mmproj-LFM3-Audio-2B-F16.gguf";

    #[test]
    fn lfm3_audio_encoder_matches_transformers() {
        check(F16, 1e-4, 1e-4);
    }

    /// What a phone app would ship: the Q8_0 mmproj.
    #[test]
    fn lfm3_audio_encoder_q8_0_matches_transformers() {
        check("lfm3-audio/gguf/mmproj-LFM3-Audio-2B-Q8_0.gguf", 5e-2, 5e-2);
    }

    fn ints(st: &SafeTensors, name: &str) -> Vec<usize> {
        get(st, name).iter().map(|&x| x as usize).collect()
    }

    /// H6: the depth decoder's logits per pass against the reference, with
    /// the reference's hidden states, known codes and masks fed in; then
    /// greedy MaskGIT with the reference's orders and the repetition
    /// penalty (1.1 over all earlier frames) gives the reference's codes.
    fn check_depth(mmproj: &str, tol: f32, min_equal: f32) {
        let (Some(p), Some(mm)) = (golden("lfm3-audio/tts.safetensors"), host_golden(mmproj)) else { return };
        let st = SafeTensors::open(p).unwrap();
        let dd = DepthDecoder::load(&Gguf::open(&mm).unwrap()).unwrap();
        assert_eq!((dd.codebooks, dd.codebook_size, dd.stack.kinds().as_str()), (12, 2017, "AAA"));
        let pool = pool();
        let (nc, cs) = (12, 2017);
        let mut worst = 0f32;
        for i in 0..3 {
            let hidden = get(&st, &format!("tts{i}.hidden"));
            let frames = hidden.len() / 2048;
            for q in 0..3 {
                let want = get(&st, &format!("tts{i}.pass{q}"));
                let known = ints(&st, &format!("tts{i}.known{q}"));
                let masked: Vec<bool> = get(&st, &format!("tts{i}.masked{q}")).iter().map(|&x| x != 0.0).collect();
                for f in 0..want.len() / (nc * cs) {
                    let ours = dd.logits(&hidden[f * 2048..(f + 1) * 2048], &known[f * nc..(f + 1) * nc], &masked[f * nc..(f + 1) * nc], Some(&pool));
                    let e = rel(&ours, &want[f * nc * cs..(f + 1) * nc * cs]);
                    worst = worst.max(e);
                    assert!(e < tol, "prompt {i} frame {f} pass {q}: logits off by {e:.2e}");
                }
            }
            let order = ints(&st, &format!("tts{i}.order"));
            let codes = ints(&st, &format!("tts{i}.codes"));
            let mut ours: Vec<usize> = Vec::new();
            let mut equal = 0;
            for f in 0..frames {
                let hist = ours.clone();
                let mut pick = |c: usize, l: &mut [f32]| {
                    penalize(l, hist.chunks_exact(nc).map(|fr| fr[c]), 1.1);
                    k::argmax(l)
                };
                // Teacher forced: the reference's frames are the history.
                let got = dd.frame(&dd.project(&hidden[f * 2048..(f + 1) * 2048], Some(&pool)), &order[f * nc..(f + 1) * nc], None, &mut pick, Some(&pool));
                let want = &codes[f * nc..(f + 1) * nc];
                // The reference stores an end-of-audio frame as all 2016.
                equal += usize::from(if want.contains(&2016) { got.contains(&2016) } else { got == want });
                ours.extend_from_slice(&codes[f * nc..(f + 1) * nc]);
            }
            eprintln!("{mmproj} prompt {i}: {equal} of {frames} frames equal; per-pass logits within {worst:.1e}");
            assert!(equal as f32 >= min_equal * frames as f32, "prompt {i}: {equal} of {frames} frames");
        }
    }

    #[test]
    fn lfm3_audio_depth_matches_transformers() {
        check_depth(F16, 1e-4, 1.0);
    }

    /// H7: the codec on the reference's codes, stage by stage, and the
    /// waveform's SNR.
    fn check_codec(mmproj: &str, tol: f32, min_snr: f64) {
        let (Some(p), Some(mm)) = (golden("lfm3-audio/tts.safetensors"), host_golden(mmproj)) else { return };
        let st = SafeTensors::open(p).unwrap();
        let codec = CodecDecoder::load(&Gguf::open(&mm).unwrap(), 12).unwrap();
        assert_eq!((codec.stack.kinds().as_str(), codec.frame_samples()), ("CCACACAC", 1920));
        let pool = pool();
        for i in 0..3 {
            let mut codes = ints(&st, &format!("tts{i}.codes"));
            if codes[codes.len() - 12..].contains(&2016) {
                codes.truncate(codes.len() - 12);
            }
            let mut errs = Vec::new();
            let wave = codec.decode(&codes, Some(&pool), &mut |name, x| {
                let key = match name {
                    "out" => "dec_lfm",
                    n if n.starts_with("blk") => return,
                    n => n,
                };
                errs.push((key.to_string(), rel(x, &get(&st, &format!("tts{i}.{key}")))));
            });
            let want = get(&st, &format!("tts{i}.wave"));
            assert_eq!(wave.len(), want.len());
            let sig: f64 = want.iter().map(|&x| (x as f64).powi(2)).sum();
            let noise: f64 = wave.iter().zip(&want).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum();
            let snr = 10.0 * (sig / noise).log10();
            // H7: the stream (1 frame, then 4 at a time) gives the same
            // samples as the whole decode.
            let mut s = codec.stream();
            let mut streamed = Vec::new();
            let mut frames = codes.chunks(12);
            for take in std::iter::once(1).chain(std::iter::repeat(4)) {
                let piece: Vec<usize> = frames.by_ref().take(take).flatten().copied().collect();
                if piece.is_empty() {
                    break;
                }
                streamed.extend(codec.decode_next(&mut s, &piece, Some(&pool)));
            }
            streamed.extend(codec.finish(&mut s));
            assert_eq!(streamed.len(), wave.len());
            let worst = streamed.iter().zip(&wave).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(worst <= 1e-6, "prompt {i}: the stream differs from the whole decode by {worst:.2e}");
            eprintln!("{mmproj} prompt {i}: {errs:?}, waveform SNR {snr:.1} dB, stream off by {worst:.1e}");
            for (k, e) in &errs {
                assert!(*e < tol, "prompt {i}: {k} off by {e:.2e}");
            }
            assert!(snr > min_snr, "prompt {i}: SNR {snr:.1} dB");
        }
    }

    /// The languages of the four ASR clips, as the dump's prompts name them.
    const LANGS: [&str; 4] = ["English", "English", "Chinese", "French"];
    /// Ids `generate` never samples in a text-only ASR reply: the speech
    /// placeholders (`<|audio|>`, `<|audio_out|>`), `<|mixed_start|>` and
    /// `<|audio_start|>`.
    const SUPPRESS: [usize; 4] = [125031, 125032, 125015, 125012];
    /// Ends of a text reply: `<|im_end|>` (eos) and `<|text_end|>`.
    const STOP: [usize; 2] = [124900, 125014];

    /// H4: the ASR prompt (template, `<|audio|>` expansion) equals the
    /// reference's ids, the prompt's last logits are within `logit_tol` of
    /// the largest, and greedy decoding gives the reference's text. Returns
    /// per clip whether the text was equal.
    fn check_asr(lm: &str, mmproj: &str, logit_tol: Option<f32>) -> Option<Vec<bool>> {
        use crate::chat::{Message, lfm3_audio_messages};
        use crate::model::vision::expand_image_tokens;
        use crate::weight::Format;
        let (Some(p), Some(lm), Some(mm)) = (golden("lfm3-audio/asr.safetensors"), host_golden(lm), host_golden(mmproj)) else { return None };
        let st = SafeTensors::open(p).unwrap();
        let cores: Vec<usize> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect();
        let mut s = crate::session::Session::open(&lm, None, 1024, Format::F32, Some(&cores)).unwrap();
        let enc = AudioEncoder::open(&mm).unwrap();
        let audio_id = s.text.token_id("<|audio|>").unwrap();
        let mel = LogMel::lfm3_audio();
        let mut same = Vec::new();
        for (i, lang) in LANGS.iter().enumerate() {
            let samples = get(&st, &format!("clip{i}.samples"));
            let clip = crate::audio::Audio::new(16000, samples.clone()).unwrap();
            let msgs = [Message::system(format!("Perform ASR in {lang}.")), Message::user_with_audio("", vec![clip])];
            let feats = mel.features_clip(&samples, s.model.pool());
            let rows = enc.encode(&feats, s.model.pool(), &mut |_, _| {});
            let (ids, firsts) = expand_image_tokens(&s.text.encode(&lfm3_audio_messages(&msgs, "")), audio_id, &[rows.len() / enc.lm_dim]).unwrap();
            assert_eq!(ids, ints(&st, &format!("clip{i}.ids")), "clip {i}: prompt ids");
            let mut logits = s.model.forward_batch_with(&ids, 0, &[(firsts[0], &rows)]).to_vec();
            let err = rel(&logits, &get(&st, &format!("clip{i}.logits")));
            let want = ints(&st, &format!("clip{i}.greedy"));
            let mut ours = Vec::new();
            for step in 0..want.len() + 4 {
                for &t in &SUPPRESS {
                    logits[t] = f32::NEG_INFINITY;
                }
                let t = k::argmax(&logits);
                ours.push(t);
                if STOP.contains(&t) {
                    break;
                }
                logits = s.model.forward(t, ids.len() + step).to_vec();
            }
            let text = |t: &[usize]| {
                String::from_utf8_lossy(&t.iter().filter(|t| !STOP.contains(t)).flat_map(|&x| s.text.piece(0, x)).collect::<Vec<u8>>()).into_owned()
            };
            eprintln!("{lm:?} clip {i}: last logits {err:.1e}\n  ours {:?}\n  HF   {:?}", text(&ours), text(&want), lm = lm.file_name().unwrap());
            if let Some(tol) = logit_tol {
                assert!(err < tol, "clip {i}: last logits off by {err:.2e}");
            }
            same.push(ours == want);
        }
        Some(same)
    }

    /// H4 with the checkpoint's own numbers: the LM converted to BF16 (exact
    /// for a BF16 checkpoint) and the f32 mmproj.
    #[test]
    fn lfm3_audio_asr_bf16_matches_transformers() {
        let Some(same) = check_asr("lfm3-audio/gguf/LFM3-Audio-2B-BF16.gguf", F16, Some(1e-4)) else { return };
        assert!(same.iter().all(|&s| s), "greedy text differs from HF: {same:?}");
    }

    /// H4 with what an app ships: the quantized LMs with the Q8_0 mmproj.
    /// The transcripts are printed; at least 3 of the 4 equal the
    /// reference's.
    #[test]
    fn lfm3_audio_asr_quantized_answers_as_transformers() {
        for lm in ["lfm3-audio/gguf/LFM3-Audio-2B-Q8_0.gguf", "lfm3-audio/gguf/LFM3-Audio-2B-Q4_K_M.gguf"] {
            let Some(same) = check_asr(lm, "lfm3-audio/gguf/mmproj-LFM3-Audio-2B-Q8_0.gguf", None) else { return };
            assert!(same.iter().filter(|&&s| s).count() >= 3, "{lm}: {same:?}");
        }
    }

    /// The dump's TTS prompts and its interleaved questions
    /// (tools/hf_dump_lfm3_audio.py).
    const TTS: [(&str, &str, &str); 3] = [
        ("American English", "female", "The quick brown fox jumps over the lazy dog."),
        ("American English", "male", "Please call me back after three o'clock."),
        ("Chinese", "female", "今天天气很好。"),
    ];
    const MIXED: [&str; 2] = ["What is the capital of France?", "Tell me one fact about the moon."];

    /// H8: greedy speech and interleaved replies (text greedy, speech codes
    /// greedy with the repetition penalty 1.1 over 4096 frames, the
    /// reference's MaskGIT orders) against the reference. Returns, per
    /// reply, the number of leading slots equal and the total.
    fn check_generate(lm: &str, mmproj: &str) -> Option<Vec<(usize, usize)>> {
        use crate::chat::{Message, lfm3_audio_messages};
        use crate::model::sampler::{Penalties, Sampler};
        use crate::weight::Format;
        let (Some(tp), Some(mp), Some(lm), Some(mm)) =
            (golden("lfm3-audio/tts.safetensors"), golden("lfm3-audio/mixed.safetensors"), host_golden(lm), host_golden(mmproj))
        else {
            return None;
        };
        let (tts, mixed) = (SafeTensors::open(tp).unwrap(), SafeTensors::open(mp).unwrap());
        let cores: Vec<usize> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect();
        let mut s = crate::session::Session::open(&lm, None, 1024, Format::F32, Some(&cores)).unwrap();
        let depth = DepthDecoder::load(&Gguf::open(&mm).unwrap()).unwrap();
        let ids = SpeechIds::find(&|t| s.text.token_id(t)).unwrap();
        let mut out = Vec::new();
        let cases: Vec<(String, Vec<Message>, &str, Mode)> = TTS
            .iter()
            .enumerate()
            .map(|(i, (lang, g, text))| {
                (
                    format!("tts{i}"),
                    vec![Message::system(format!("Perform TTS in {lang} using a {g} voice.")), Message::user(*text)],
                    "<|audio_start|>",
                    Mode::Audio,
                )
            })
            .chain(MIXED.iter().enumerate().map(|(i, q)| {
                (
                    format!("mixed{i}"),
                    vec![Message::system("Respond with interleaved text and audio."), Message::user(*q)],
                    "<|mixed_start|>",
                    Mode::Interleaved,
                )
            }))
            .collect();
        for (name, msgs, prefill, mode) in cases {
            let st = if name.starts_with("tts") { &tts } else { &mixed };
            let prompt = s.text.encode(&lfm3_audio_messages(&msgs, prefill));
            assert_eq!(prompt, ints(st, &format!("{name}.ids")), "{name}: prompt ids");
            let logits = s.model.forward_batch(&prompt, 0).to_vec();
            let orders = ints(st, &format!("{name}.order"));
            let mut next = orders.chunks_exact(12).map(|c| c.to_vec());
            let mut text = Sampler::unchecked(0.0, 0.0, 0, 1);
            let mut audio: Vec<Sampler> = (0..12)
                .map(|c| {
                    let mut a = Sampler::unchecked(0.0, 0.0, 0, c);
                    a.set_penalties(Penalties { last_n: 4096, repeat: 1.1, ..Penalties::default() }).unwrap();
                    a
                })
                .collect();
            // The reference's slots: tokens, and 125032 per frame.
            let want_codes = ints(st, &format!("{name}.codes"));
            let want: Vec<usize> = if name.starts_with("tts") {
                want_codes.chunks_exact(12).filter(|f| !f.contains(&2016)).map(|_| ids.audio_out).collect()
            } else {
                // The dump keeps the end-of-audio frame's placeholder
                // (`return_audio_eos`); `generate` does not report that frame.
                let mut frames = want_codes.chunks_exact(12);
                ints(st, &format!("{name}.sequence")).into_iter().filter(|&t| t != ids.audio_out || !frames.next().unwrap().contains(&2016)).collect()
            };
            let want_frames: Vec<&[usize]> = want_codes.chunks_exact(12).filter(|f| !f.contains(&2016)).collect();
            let (mut slots, mut frames) = (Vec::new(), Vec::new());
            let max = want.len() + 8;
            generate(
                &mut s.model,
                &depth,
                &ids,
                logits,
                prompt.len(),
                mode,
                max,
                &[ids.audio, ids.audio_out],
                &mut text,
                &mut audio,
                &mut || next.next().unwrap_or_else(|| (0..12).collect()),
                &mut |slot, _| {
                    match slot {
                        Slot::Text(t) => slots.push(t),
                        Slot::Frame(c) => {
                            slots.push(ids.audio_out);
                            frames.push(c.to_vec());
                        }
                    }
                    name.starts_with("mixed") || slots.len() < want.len() + 8
                },
            )
            .unwrap();
            // Leading slots equal, a frame counting only if its codes are.
            let (mut lead, mut f) = (0, 0);
            for (a, b) in slots.iter().zip(&want) {
                if a != b || (*a == ids.audio_out && frames.get(f).map(Vec::as_slice) != want_frames.get(f).copied()) {
                    break;
                }
                f += usize::from(*a == ids.audio_out);
                lead += 1;
            }
            eprintln!("{name}: {lead} of {} slots equal ({f} of {} frames); ours {} slots", want.len(), want_frames.len(), slots.len());
            out.push((lead, want.len()));
        }
        Some(out)
    }

    /// H8 with the checkpoint's numbers: greedy speech equal to the
    /// reference for the three TTS prompts and the two interleaved ones.
    #[test]
    fn lfm3_audio_generate_bf16_matches_transformers() {
        let Some(r) = check_generate("lfm3-audio/gguf/LFM3-Audio-2B-BF16.gguf", F16) else { return };
        assert!(r.iter().all(|(a, b)| a == b), "slots equal / total: {r:?}");
    }

    #[test]
    fn lfm3_audio_codec_matches_transformers() {
        check_codec(F16, 1e-4, 100.0);
    }

    /// The D1 teacher-forced errors: the worst hidden over the replayed calls,
    /// the first start reading, and the first speaking frame's `(r, pass logits)`.
    struct Forced {
        hidden: f32,
        p_start: f32,
        frame: Option<(f32, f32)>,
    }

    /// plans/lfm3-duplex.md D1: the reference's first duplex step, teacher-forced
    /// into the LM. The golden's own rows (the 16 prefix ids, the ear rows, the
    /// silence and text rows, the frame embeddings) are fed call by call with the
    /// existing batched embed forward; every read's hidden is compared, then the
    /// first start reading (`p_start`) and the first speaking frame's `r` and
    /// first-pass logits. Returns the four errors: hidden (relative), p_start
    /// (absolute), r (absolute) and pass-0 logits (relative).
    fn check_duplex_forced(lm: &str, mmproj: &str, gold: &str) -> Option<Forced> {
        use crate::weight::Format;
        let (Some(lm), Some(mm), Some(gold)) = (host_golden(lm), host_golden(mmproj), golden(gold)) else { return None };
        let st = SafeTensors::open(&gold).unwrap();
        let cores: Vec<usize> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect();
        let mut s = crate::session::Session::open(&lm, None, 4096, Format::F32, Some(&cores)).unwrap();
        let depth = DepthDecoder::load(&Gguf::open(&mm).unwrap()).unwrap();
        let dim = depth.lm_dim;
        let ints_of = |name: &str| ints(&st, name);
        let (prompt, ear) = (ints_of("prompt"), get(&st, "ear.rows"));
        let (row_off, row_kind, row_val, row_codes) = (ints_of("row.offset"), ints_of("row.kind"), ints_of("row.value"), ints_of("row.codes"));
        let (call_kind, call_hidden) = (ints_of("call.kind"), get(&st, "call.hidden"));
        let (frame_k, frame_r, frame_hidden) = (ints_of("frame.k"), get(&st, "frame.r"), get(&st, "frame.hidden"));
        let (pass0_frame, pass0) = (ints_of("pass0.frame"), get(&st, "pass0.logits"));
        let p_start_ref = get(&st, "listen.p_start");
        let audio = s.text.token_id("<|audio|>").unwrap();
        let audio_out = s.text.token_id("<|audio_out|>").unwrap();
        let mixed_start = s.text.token_id("<|mixed_start|>").unwrap();
        let vocab = s.model.config.vocab_size;
        let mut pos = 0;
        let mut worst_hidden = 0f32;
        let mut first_logits = Vec::new();
        let mut first_frame = None;
        for i in 0..call_kind.len() {
            let (a, b) = (row_off[i], row_off[i + 1]);
            let mut tokens = vec![0usize; b - a];
            let mut embeds: Vec<(usize, Vec<f32>)> = Vec::new();
            let mut run: Option<(usize, Vec<f32>)> = None;
            for r in a..b {
                let at = pos + r - a;
                if row_kind[r] == 1 || row_kind[r] == 2 {
                    let row = if row_kind[r] == 1 {
                        let j = row_val[r];
                        ear[j * dim..(j + 1) * dim].to_vec()
                    } else {
                        let mut v = vec![0f32; dim];
                        depth.frame_embedding(&row_codes[r * 12..(r + 1) * 12], &mut v);
                        v
                    };
                    match &mut run {
                        Some((_, v)) => v.extend_from_slice(&row),
                        None => run = Some((at, row)),
                    }
                } else {
                    if let Some((first, v)) = run.take() {
                        embeds.push((first, v));
                    }
                    tokens[r - a] = if row_kind[r] == 0 { prompt[at] } else { row_val[r] };
                }
            }
            if let Some((first, v)) = run.take() {
                embeds.push((first, v));
            }
            let refs: Vec<(usize, &[f32])> = embeds.iter().map(|(f, v)| (*f, v.as_slice())).collect();
            let logits = s.model.forward_batch_with(&tokens, pos, &refs).to_vec();
            if i == 0 {
                first_logits = logits.clone();
                assert_eq!(first_logits.len(), vocab);
            }
            let hidden = s.model.hidden().to_vec();
            worst_hidden = worst_hidden.max(rel(&hidden, &call_hidden[i * dim..(i + 1) * dim]));
            pos += b - a;
            if call_kind[i] == 2 {
                first_frame = Some(i);
                break;
            }
        }
        let mut probs = first_logits;
        probs[audio] = f32::NEG_INFINITY;
        probs[audio_out] = f32::NEG_INFINITY;
        let max = probs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = probs.iter().map(|&l| ((l - max) as f64).exp()).sum();
        let p_start = (((probs[mixed_start] - max) as f64).exp() / sum) as f32;
        let start = first_frame;
        let mut frame = None;
        if let Some(call) = start {
            let h = s.model.hidden().to_vec();
            let masked = vec![true; depth.codebooks];
            let codes = vec![0usize; depth.codebooks];
            let pass = depth.logits(&h, &codes, &masked, Some(&pool()));
            let mut r = 0f64;
            for c in 0..depth.codebooks {
                let row = &pass[c * depth.codebook_size..(c + 1) * depth.codebook_size];
                let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let den: f64 = row.iter().map(|&l| ((l - mx) as f64).exp()).sum();
                r += ((row[2016] - mx) as f64).exp() / den;
            }
            let r = (r / depth.codebooks as f64) as f32;
            let hrel = rel(&h, &frame_hidden[0..dim]);
            assert_eq!(frame_k[0], pass0_frame[0]);
            let lrel = rel(&pass[..12 * depth.codebook_size], &pass0[..12 * depth.codebook_size]);
            eprintln!(
                "{gold:?} call {call}: frame hidden {hrel:.1e}, r {:.1e} (ours {r:.3e}, ref {:.3e}), pass0 {lrel:.1e}",
                (r - frame_r[0]).abs(),
                frame_r[0]
            );
            frame = Some(((r - frame_r[0]).abs(), lrel));
        }
        eprintln!(
            "{gold:?}: {pos} rows, hidden {worst_hidden:.1e}, p_start {:.1e} (ours {p_start:.6}, ref {:.6}), frame {start:?}",
            (p_start - p_start_ref[0]).abs(),
            p_start_ref[0]
        );
        Some(Forced { hidden: worst_hidden, p_start: (p_start - p_start_ref[0]).abs(), frame })
    }

    /// D1: the merged GGUFs against the champion's first duplex step.
    #[test]
    fn lfm3_duplex_merged_first_step_matches_reference() {
        let Some(f) = check_duplex_forced(
            "lfm3-duplex/gguf/LFM3-Duplex-2B-F32.gguf",
            "lfm3-duplex/gguf/mmproj-LFM3-Duplex-F32.gguf",
            "lfm3-duplex/champion/q1.safetensors",
        ) else {
            return;
        };
        let (r, l) = f.frame.expect("the champion answers the clip, so it has a speaking frame");
        assert!(f.hidden < 1e-3 && f.p_start < 1e-3 && r < 1e-4 && l < 1e-3, "hidden {:.2e}, p_start {:.2e}, r {r:.2e}, logits {l:.2e}", f.hidden, f.p_start);
    }

    // ---------------------------------------------------------------- D2

    /// A 16 kHz mono 16-bit PCM WAV (the duplex clips' format).
    fn wav(path: &std::path::Path) -> Vec<f32> {
        crate::testutil::wav16(path)
    }

    /// Stream `x` in `chunks` (cycled) through a fresh ear; returns the rows
    /// (token-major), each token's chunk RMS, the pushed sample count at which
    /// each row appeared, and the cumulative push counts.
    fn stream_ear(enc: &AudioEncoder, x: &[f32], chunks: &[usize], pool: Option<&ThreadPool>) -> (Vec<f32>, Vec<f32>, Vec<usize>, Vec<usize>) {
        let mel = LogMel::lfm3_audio();
        let mut ear = enc.ear_stream();
        let (mut rows, mut rms, mut at, mut cums) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut pushed = 0usize;
        let mut c = 0usize;
        while pushed < x.len() {
            let n = chunks[c % chunks.len()].min(x.len() - pushed);
            c += 1;
            ear.push(&mel, enc, &x[pushed..pushed + n], pool, &mut |j, row, r| {
                assert_eq!(j, rms.len(), "tokens in order");
                rows.extend_from_slice(row);
                rms.push(r);
                at.push(pushed + n);
            });
            pushed += n;
            cums.push(pushed);
        }
        (rows, rms, at, cums)
    }

    /// D2: the streaming ear against the reference's `EarStream` rows and chunk
    /// RMS on all four clips, in both the champion and the bc-lowline goldens:
    /// arbitrary chunk sizes (1, 10 ms, 20 ms, 80 ms, a mixed one, random
    /// 1–4000) give identical rows, and token `j` appears exactly in the push
    /// that brings sample `1280·j + 1519`.
    #[test]
    fn lfm3_duplex_ear_stream_matches_reference() {
        let Some(mm) = host_golden("lfm3-audio/gguf/mmproj-LFM3-Audio-2B-F16.gguf") else { return };
        let enc = AudioEncoder::open(&mm).unwrap();
        let pool = pool();
        let mut rnd = vec![0usize; 97];
        let mut seed = 0x1234_5678_9abc_def1u64;
        for r in &mut rnd {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            *r = 1 + (seed >> 33) as usize % 4000;
        }
        let patterns: Vec<&[usize]> = vec![&[1], &[160], &[320], &[1280], &[160, 320], &rnd];
        for clip in ["q1", "long-pauses", "barge-in", "monologue"] {
            let Some(p) = golden(&format!("lfm3-duplex/clips/{clip}.wav")) else { return };
            let x = wav(&p);
            let mut gold = Vec::new();
            for v in ["champion", "bc-lowline"] {
                let Some(g) = golden(&format!("lfm3-duplex/{v}/{clip}.safetensors")) else { return };
                let st = SafeTensors::open(&g).unwrap();
                gold.push((v, get(&st, "ear.rows"), get(&st, "ear.rms")));
            }
            assert_eq!(gold[0].1, gold[1].1, "{clip}: champion and bc-lowline ear rows differ");
            assert_eq!(gold[0].2, gold[1].2, "{clip}: champion and bc-lowline chunk RMS differ");
            let n = gold[0].1.len() / 2048;
            assert_eq!(gold[0].2.len(), n);
            let (mut worst, mut wr) = (0f32, 0f32);
            for chunks in &patterns {
                let (rows, rms, at, cums) = stream_ear(&enc, &x, chunks, Some(&pool));
                assert_eq!(rows.len(), n * 2048, "{clip} {chunks:?}: {} tokens, the reference has {n}", rows.len() / 2048);
                worst = worst.max(rel(&rows, &gold[0].1));
                wr = wr.max(rms.iter().zip(&gold[0].2).fold(0f32, |m, (a, b)| m.max((a - b).abs() / b.abs().max(1e-6))));
                for j in 0..n {
                    let ready = 1280 * j + 1520;
                    let exact = *cums.iter().find(|&&c| c >= ready).unwrap();
                    assert_eq!(at[j], exact, "{clip} {chunks:?}: token {j} appeared at {} samples, not {exact}", at[j]);
                }
            }
            eprintln!("{clip}: {n} tokens, rows {worst:.1e}, rms {wr:.1e}");
            assert!(worst < 1e-5, "{clip}: streamed rows off by {worst:.2e}");
            assert!(wr < 1e-5, "{clip}: chunk RMS off by {wr:.2e}");
        }
    }

    /// D2: the streamed rows equal the whole-clip encode on every complete
    /// token (the whole clip pads its last, partial window; the stream waits
    /// for the samples).
    #[test]
    fn lfm3_duplex_ear_stream_equals_whole_clip() {
        let Some(mm) = host_golden("lfm3-audio/gguf/mmproj-LFM3-Audio-2B-F16.gguf") else { return };
        let enc = AudioEncoder::open(&mm).unwrap();
        let pool = pool();
        let mel = LogMel::lfm3_audio();
        for clip in ["q1", "long-pauses", "barge-in", "monologue"] {
            let Some(p) = golden(&format!("lfm3-duplex/clips/{clip}.wav")) else { return };
            let x = wav(&p);
            let (rows, ..) = stream_ear(&enc, &x, &[1280], Some(&pool));
            let whole = enc.encode(&mel.features_clip(&x, Some(&pool)), Some(&pool), &mut |_, _| {});
            let n = rows.len() / 2048;
            assert!(whole.len() > n * 2048, "{clip}: the whole clip emits its tail token");
            let worst = rel(&rows, &whole[..n * 2048]);
            eprintln!("{clip}: {n} streamed tokens == whole clip, {worst:.1e}");
            assert!(worst < 1e-6, "{clip}: streamed rows off the whole clip by {worst:.2e}");
        }
    }

    /// D2: ten minutes of a looped clip. The stream's state stays the same
    /// size, every repetition after the first repeats its rows, and a fresh
    /// stream fed the last 6 s reproduces the tail once its own 32-token
    /// window is full.
    #[test]
    fn lfm3_duplex_ear_stream_state_is_bounded() {
        let Some(mm) = host_golden("lfm3-audio/gguf/mmproj-LFM3-Audio-2B-F16.gguf") else { return };
        let enc = AudioEncoder::open(&mm).unwrap();
        let pool = pool();
        let mel = LogMel::lfm3_audio();
        let Some(p) = golden("lfm3-duplex/clips/monologue.wav") else { return };
        let x = wav(&p);
        // a whole number of tokens, so every repetition starts on the token grid
        let x = &x[..x.len() / 1280 * 1280];
        let reps = (600 * 16000) / x.len() + 1;
        let mut ear = enc.ear_stream();
        let (mut second, mut last) = (Vec::new(), Vec::new());
        let mut bytes = Vec::new();
        for r in 0..reps {
            let mut rows = Vec::new();
            ear.push(&mel, &enc, x, Some(&pool), &mut |_, row, _| rows.extend_from_slice(row));
            bytes.push(ear.state_bytes());
            if r == 1 {
                second = rows.clone();
            }
            if r + 1 == reps {
                last = rows;
            }
        }
        let at_end = *bytes.last().unwrap();
        assert_eq!(bytes[2], at_end, "state {} bytes at 20 s, {} at 10 min", bytes[2], at_end);
        let loop_rel = rel(&second, &last);
        let window = 192000.min(x.len());
        let (fresh, ..) = stream_ear(&enc, &x[x.len() - window..], &[160], Some(&pool));
        let (n, m) = (last.len() / 2048, fresh.len() / 2048);
        let k = 30.min(m);
        let tail = rel(&last[(n - k) * 2048..], &fresh[(m - k) * 2048..]);
        for skip in [32usize, 64] {
            let j = m - k - skip;
            eprintln!("  fresh from token {j}: {:.1e}", rel(&last[(n - k - skip) * 2048..(n - skip) * 2048], &fresh[(m - k - skip) * 2048..(m - skip) * 2048]));
        }
        eprintln!("10 min: state {at_end} bytes flat; loop rows {loop_rel:.1e}; fresh-window tail {tail:.1e}");
        assert!(loop_rel < 1e-4, "a looped repetition differs: {loop_rel:.2e}");
        assert!(tail < 1e-3, "a fresh window's tail differs: {tail:.2e}");
    }

    /// D2: no allocation per pushed chunk once the buffers are warm. Run with
    /// one test thread: the counter is global.
    #[test]
    fn lfm3_duplex_ear_stream_does_not_allocate() {
        use crate::test_alloc::{COUNT, ON};
        use std::sync::atomic::Ordering;
        let Some(mm) = host_golden("lfm3-audio/gguf/mmproj-LFM3-Audio-2B-F16.gguf") else { return };
        let enc = AudioEncoder::open(&mm).unwrap();
        let mel = LogMel::lfm3_audio();
        let Some(p) = golden("lfm3-duplex/clips/q1.wav") else { return };
        let x = wav(&p);
        let mut ear = enc.ear_stream();
        // two passes warm the buffers (the second grows the sample buffer by the
        // tail the first leaves, which the trim keeps)
        for _ in 0..2 {
            ear.push(&mel, &enc, &x, None, &mut |_, _, _| {});
        }
        let mut rows = vec![0f32; 2048 * 256];
        let mut n = 0usize;
        COUNT.store(0, Ordering::SeqCst);
        ON.store(true, Ordering::SeqCst);
        ear.push(&mel, &enc, &x, None, &mut |_, row, _| {
            rows[n * 2048..(n + 1) * 2048].copy_from_slice(row);
            n += 1;
        });
        ON.store(false, Ordering::SeqCst);
        let count = COUNT.load(Ordering::SeqCst);
        eprintln!("{count} allocations for {n} tokens");
        assert_eq!(count, 0, "{count} allocations for {n} tokens");
    }

    /// D2, informative: per-token time on the PC, for the f32 maths on the
    /// F16 mmproj and with the mmproj's stored types (Q8_0). The budget is D6.
    #[test]
    fn lfm3_duplex_ear_stream_time() {
        let Some(p) = golden("lfm3-duplex/clips/long-pauses.wav") else { return };
        let x = wav(&p);
        let mel = LogMel::lfm3_audio();
        let pool = pool();
        for (name, path) in
            [("F16 mmproj (f32)", "lfm3-audio/gguf/mmproj-LFM3-Audio-2B-F16.gguf"), ("Q8_0 mmproj (stored)", "lfm3-audio/gguf/mmproj-LFM3-Audio-2B-Q8_0.gguf")]
        {
            let Some(mm) = host_golden(path) else { return };
            let enc = AudioEncoder::open(&mm).unwrap();
            let mut ear = enc.ear_stream();
            ear.push(&mel, &enc, &x, Some(&pool), &mut |_, _, _| {});
            let t = std::time::Instant::now();
            let mut tokens = 0usize;
            for _ in 0..3 {
                ear.push(&mel, &enc, &x, Some(&pool), &mut |_, _, _| tokens += 1);
            }
            let per = t.elapsed().as_secs_f64() / tokens as f64;
            eprintln!("{name}: {:.2} ms per token ({:.1}x real time)", per * 1e3, per / 0.08);
        }
    }

    /// D1: the untouched GGUFs against the reference with no adapter — the loader
    /// changed no number.
    #[test]
    fn lfm3_duplex_base_first_step_matches_reference() {
        let Some(f) = check_duplex_forced(
            "lfm3-audio/gguf/LFM3-Audio-2B-BF16.gguf",
            "lfm3-audio/gguf/mmproj-LFM3-Audio-2B-F16.gguf",
            "lfm3-duplex/no-adapter/q1.safetensors",
        ) else {
            return;
        };
        // the base never starts speaking on a continuous stream (the README)
        assert!(f.frame.is_none(), "the untouched model answered the clip");
        assert!(f.hidden < 1e-3 && f.p_start < 1e-3, "hidden {:.2e}, p_start {:.2e}", f.hidden, f.p_start);
    }
}
