//! Qwen3-TTS's 12 Hz speech tokenizer, decoder side
//! (plans/architectures-and-audio.md, G3): 16 codes per 80 ms frame to
//! 24 kHz audio, 1920 samples a frame. Weights are `speech_tokenizer/`'s,
//! f32. Stages (`qwen_tts`' `Qwen3TTSTokenizerV2Decoder`):
//!
//! ```text
//! codes [T, 16]
//!  → split RVQ: code 0 through rvq_first, codes 1–15 through rvq_rest
//!    (codebook = embedding_sum / max(cluster_usage, 1e-5), 2048 × 256;
//!    rows summed, then a 1×1 conv 256 → 512 each; the two added)    [T, 512]
//!  → causal conv k3 512 → 1024                                       [T, 1024]
//!  → transformer: Linear 1024 → 512, 8 layers (RMSNorm, 16 × 64 heads,
//!    RoPE θ 1e4, a causal window of 72, layer scales on both residuals,
//!    SwiGLU 1024), RMSNorm, Linear 512 → 1024                        [T, 1024]
//!  → 2 × (causal transposed conv k2 s2, ConvNeXt block)              [4T, 1024]
//!  → causal conv k7 1024 → 1536
//!  → 4 blocks, rates 8, 5, 4, 3: SnakeBeta, causal transposed conv
//!    (kernel 2·rate, stride rate) halving the channels, then residual
//!    units with dilations 1, 3, 9 (SnakeBeta, conv k7, SnakeBeta, conv k1)
//!  → SnakeBeta, causal conv k7 96 → 1, clamp to [−1, 1]             [1920T]
//! ```
//!
//! "Causal": a conv pads `(k − 1) · dilation` zeros on the left; a
//! transposed conv drops its last `k − stride` outputs. Activations are
//! time-major (`[T][C]`), so every conv is one matrix product over its taps
//! stacked as `[k · Cout, Cin]` ([`k::linear_batch_on`]), then a shifted
//! sum. Clips longer than 300 frames are decoded as the reference does: in
//! chunks of 300 with 25 frames of left context, each chunk on its own
//! (the transformer's positions restart at the chunk's first frame).

use super::moonshine::window_attention;
use super::tensors::Tensors;
use super::vision::gelu_erf;
use crate::aligned::AlignedBuf;
use crate::format::gguf::Gguf;
use crate::format::json::Json;
use crate::format::safetensors::SafeTensors;
use crate::kernels as k;
use crate::pool::{ThreadPool, par_chunks_mut};
use crate::weight::Weight;
use std::io;
use std::path::Path;

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Output rows a conv computes per matrix product: bounds the tap scratch
/// (`rows · k · Cout` floats).
const CHUNK: usize = 4096;

/// A causal 1-D convolution (stride 1) or transposed convolution, its taps
/// stacked for one matrix product.
struct Conv {
    /// `[k · cout, cin]`: row `j · cout + o` is tap `j` of output channel `o`.
    w: Weight,
    b: Vec<f32>,
    k: usize,
    cin: usize,
    cout: usize,
    dilation: usize,
}

impl Conv {
    /// `Conv1d` weight `[cout, cin, k]`.
    fn from_conv1d(w: &[f32], b: Vec<f32>, cout: usize, cin: usize, k: usize, dilation: usize) -> Conv {
        let mut s = AlignedBuf::zeros(k * cout * cin);
        for o in 0..cout {
            for i in 0..cin {
                for j in 0..k {
                    s[(j * cout + o) * cin + i] = w[(o * cin + i) * k + j];
                }
            }
        }
        Conv { w: Weight::from(s), b, k, cin, cout, dilation }
    }

    /// `ConvTranspose1d` weight `[cin, cout, k]`.
    fn transposed(w: &[f32], b: Vec<f32>, cin: usize, cout: usize, k: usize) -> Conv {
        let mut s = AlignedBuf::zeros(k * cout * cin);
        for i in 0..cin {
            for o in 0..cout {
                for j in 0..k {
                    s[(j * cout + o) * cin + i] = w[(i * cout + o) * k + j];
                }
            }
        }
        Conv { w: Weight::from(s), b, k, cin, cout, dilation: 1 }
    }

    /// The causal convolution of `x` (`[t, cin]`), `[t, cout]`:
    /// `out[n] = b + Σ_j W_j · x[n − (k − 1 − j) · dilation]`.
    fn run(&self, pool: Option<&ThreadPool>, x: &[f32], t: usize) -> Vec<f32> {
        let (kk, cout, span) = (self.k, self.cout, (self.k - 1) * self.dilation);
        assert_eq!(x.len(), t * self.cin);
        let mut out = vec![0f32; t * cout];
        for row in out.chunks_exact_mut(cout) {
            row.copy_from_slice(&self.b);
        }
        let mut z = Vec::new();
        for c0 in (0..t).step_by(CHUNK) {
            let c1 = (c0 + CHUNK).min(t);
            let in0 = c0.saturating_sub(span);
            let rows = c1 - in0;
            z.resize(rows * kk * cout, 0.0);
            k::linear_batch_on(pool, &mut z, &x[in0 * self.cin..c1 * self.cin], &self.w, rows);
            let z = &z;
            par_chunks_mut(pool, &mut out[c0 * cout..c1 * cout], cout, &|r, o| {
                let n = c0 + r;
                for j in 0..kk {
                    let back = (kk - 1 - j) * self.dilation;
                    if n >= back {
                        let src = n - back - in0;
                        k::add_inplace(o, &z[(src * kk + j) * cout..][..cout]);
                    }
                }
            });
        }
        out
    }

    /// The causal transposed convolution with stride `s` (`k == 2s` here)
    /// of `x` (`[t, cin]`), `[t · s, cout]`: input `n` adds tap `j` into
    /// output `n · s + j`, and the outputs past `t · s` are dropped.
    fn run_transposed(&self, pool: Option<&ThreadPool>, x: &[f32], t: usize, s: usize) -> Vec<f32> {
        let (kk, cout) = (self.k, self.cout);
        assert!(kk.is_multiple_of(s) && kk >= s);
        let mut out = vec![0f32; t * s * cout];
        for row in out.chunks_exact_mut(cout) {
            row.copy_from_slice(&self.b);
        }
        let back = kk / s - 1; // earlier inputs reaching an output
        let mut z = Vec::new();
        let per = (CHUNK / s).max(1);
        for c0 in (0..t).step_by(per) {
            let c1 = (c0 + per).min(t);
            let in0 = c0.saturating_sub(back);
            let rows = c1 - in0;
            z.resize(rows * kk * cout, 0.0);
            k::linear_batch_on(pool, &mut z, &x[in0 * self.cin..c1 * self.cin], &self.w, rows);
            let z = &z;
            // Output m = n·s + r gets tap r + q·s of input n − q.
            par_chunks_mut(pool, &mut out[c0 * s * cout..c1 * s * cout], cout, &|r, o| {
                let m = c0 * s + r;
                let (n, rem) = (m / s, m % s);
                for q in 0..=back {
                    if n >= q && n - q >= in0 {
                        let j = rem + q * s;
                        k::add_inplace(o, &z[((n - q - in0) * kk + j) * cout..][..cout]);
                    }
                }
            });
        }
        out
    }
}

/// SnakeBeta: `x + sin²(eᵅ·x) / (eᵝ + 1e-9)` per channel.
struct Snake {
    alpha: Vec<f32>,
    inv_beta: Vec<f32>,
}

impl Snake {
    fn new(alpha: &[f32], beta: &[f32]) -> Snake {
        Snake { alpha: alpha.iter().map(|a| a.exp()).collect(), inv_beta: beta.iter().map(|b| 1.0 / (b.exp() + 1e-9)).collect() }
    }

    fn run(&self, pool: Option<&ThreadPool>, x: &mut [f32]) {
        let c = self.alpha.len();
        par_chunks_mut(pool, x, c, &|_, row| {
            for ((v, &a), &ib) in row.iter_mut().zip(&self.alpha).zip(&self.inv_beta) {
                let s = (*v * a).sin();
                *v += ib * s * s;
            }
        });
    }
}

struct ConvNeXt {
    dw: Vec<f32>, // [dim, 7]
    dw_b: Vec<f32>,
    norm: (AlignedBuf, AlignedBuf),
    pw1: Weight,
    pw1_b: Vec<f32>,
    pw2: Weight,
    pw2_b: Vec<f32>,
    gamma: Vec<f32>,
}

struct Residual {
    act1: Snake,
    conv1: Conv,
    act2: Snake,
    conv2: Conv,
}

struct Block {
    snake: Snake,
    up: Conv,
    rate: usize,
    units: Vec<Residual>,
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: Weight,
    wk: Weight,
    wv: Weight,
    wo: Weight,
    attn_scale: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Weight,
    up: Weight,
    down: Weight,
    mlp_scale: Vec<f32>,
}

pub struct Codec {
    /// `embedding_sum / max(cluster_usage, ε)`: code group `g`'s codebook,
    /// `[2048, 256]`.
    codebooks: Vec<Vec<f32>>,
    first_out: Weight,
    rest_out: Weight,
    cb_dim: usize,
    pre_conv: Conv,
    in_proj: Weight,
    in_proj_b: Vec<f32>,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    out_proj: Weight,
    out_proj_b: Vec<f32>,
    heads: usize,
    head_dim: usize,
    window: usize,
    theta: f32,
    eps: f32,
    upsample: Vec<(Conv, usize, ConvNeXt)>,
    dec_in: Conv,
    blocks: Vec<Block>,
    out_snake: Snake,
    out_conv: Conv,
    latent: usize,
    inter: usize,
    /// Samples per frame (1920).
    pub upsample_rate: usize,
    pub sample_rate: usize,
}

/// Frames the reference decodes at once, and the left context each later
/// chunk re-decodes (`chunked_decode`).
pub const CHUNK_FRAMES: usize = 300;
pub const LEFT_CONTEXT: usize = 25;

impl Codec {
    /// Loads the decoder from a `speech_tokenizer/` directory.
    pub fn load(dir: impl AsRef<Path>) -> io::Result<Codec> {
        let dir = dir.as_ref();
        let j = Json::parse(&std::fs::read_to_string(dir.join("config.json"))?).map_err(|e| bad(format!("config.json: {e}")))?;
        let st = [SafeTensors::open(dir.join("model.safetensors"))?];
        Codec::build(&j, &Tensors::Safetensors { st: &st, conv: &|w, _, _| w })
    }

    /// Loads the decoder from a Qwen3-TTS GGUF
    /// ([`super::qwen3tts::write_gguf`]): its config in the metadata, its
    /// tensors under `codec.`.
    pub fn load_gguf(g: &Gguf) -> io::Result<Codec> {
        let key = super::qwen3tts::META_CODEC_CONFIG;
        let j = Json::parse(super::qwen3tts::meta(g, key)?).map_err(|e| bad(format!("{key}: {e}")))?;
        Codec::build(&j, &Tensors::Gguf { g, prefix: super::qwen3tts::CODEC_PREFIX })
    }

    /// The decoder from its config.json `j` and its tensors (`decoder.…`).
    fn build(j: &Json, src: &Tensors) -> io::Result<Codec> {
        if j.get("model_type").and_then(Json::as_str) != Some("qwen3_tts_tokenizer_12hz") {
            return Err(bad("config.json: model_type is not qwen3_tts_tokenizer_12hz".into()));
        }
        let dc = j.get("decoder_config").ok_or_else(|| bad("config.json: no decoder_config".into()))?;
        let num = |o: &Json, k: &str| o.get(k).and_then(Json::as_usize).ok_or_else(|| bad(format!("config.json: missing {k}")));
        let list = |k: &str| -> io::Result<Vec<usize>> {
            dc.get(k)
                .and_then(Json::as_array)
                .ok_or_else(|| bad(format!("config.json: no {k}")))?
                .iter()
                .map(|v| v.as_usize().ok_or_else(|| bad(format!("config.json: {k}"))))
                .collect()
        };
        let (n_q, cb_size, cb_dim, latent) = (num(dc, "num_quantizers")?, num(dc, "codebook_size")?, num(dc, "codebook_dim")?, num(dc, "latent_dim")?);
        let (hidden, heads, head_dim, inter) = (num(dc, "hidden_size")?, num(dc, "num_attention_heads")?, num(dc, "head_dim")?, num(dc, "intermediate_size")?);
        if num(dc, "num_key_value_heads")? != heads || num(dc, "num_semantic_quantizers")? != 1 {
            return Err(bad("config.json: grouped attention or several semantic quantizers are not supported".into()));
        }
        let dec_dim = num(dc, "decoder_dim")?;
        let rates = list("upsample_rates")?;
        let ratios = list("upsampling_ratios")?;
        let float = |k: &str, d: f64| dc.get(k).and_then(Json::as_f64).unwrap_or(d) as f32;

        let get = |name: &str, shape: &[usize]| -> io::Result<Vec<f32>> { Ok(src.floats(&format!("decoder.{name}"), shape)?.to_vec()) };
        let mat = |name: &str, shape: &[usize]| -> io::Result<Weight> {
            let v = get(name, shape)?;
            let mut b = AlignedBuf::zeros(v.len());
            b.copy_from_slice(&v);
            Ok(Weight::from(b))
        };
        let buf = |name: &str, n: usize| -> io::Result<AlignedBuf> {
            let v = get(name, &[n])?;
            let mut b = AlignedBuf::zeros(n);
            b.copy_from_slice(&v);
            Ok(b)
        };
        let conv = |name: &str, cout: usize, cin: usize, k: usize, dil: usize| -> io::Result<Conv> {
            Ok(Conv::from_conv1d(&get(&format!("{name}.weight"), &[cout, cin, k])?, get(&format!("{name}.bias"), &[cout])?, cout, cin, k, dil))
        };
        let snake = |name: &str, c: usize| -> io::Result<Snake> { Ok(Snake::new(&get(&format!("{name}.alpha"), &[c])?, &get(&format!("{name}.beta"), &[c])?)) };

        let half = cb_dim / 2;
        let mut codebooks = Vec::with_capacity(n_q);
        for g in 0..n_q {
            let (part, l) = if g == 0 { ("rvq_first", 0) } else { ("rvq_rest", g - 1) };
            let sum = get(&format!("quantizer.{part}.vq.layers.{l}._codebook.embedding_sum"), &[cb_size, half])?;
            let usage = get(&format!("quantizer.{part}.vq.layers.{l}._codebook.cluster_usage"), &[cb_size])?;
            let mut cb = sum;
            for (row, &u) in cb.chunks_exact_mut(half).zip(&usage) {
                let u = u.max(1e-5);
                row.iter_mut().for_each(|v| *v /= u);
            }
            codebooks.push(cb);
        }
        let first_out = mat("quantizer.rvq_first.output_proj.weight", &[cb_dim, half, 1])?;
        let rest_out = mat("quantizer.rvq_rest.output_proj.weight", &[cb_dim, half, 1])?;
        let qd = heads * head_dim;
        let layers = (0..num(dc, "num_hidden_layers")?)
            .map(|l| {
                let p = format!("pre_transformer.layers.{l}");
                Ok(Layer {
                    attn_norm: get(&format!("{p}.input_layernorm.weight"), &[hidden])?,
                    wq: mat(&format!("{p}.self_attn.q_proj.weight"), &[qd, hidden])?,
                    wk: mat(&format!("{p}.self_attn.k_proj.weight"), &[qd, hidden])?,
                    wv: mat(&format!("{p}.self_attn.v_proj.weight"), &[qd, hidden])?,
                    wo: mat(&format!("{p}.self_attn.o_proj.weight"), &[hidden, qd])?,
                    attn_scale: get(&format!("{p}.self_attn_layer_scale.scale"), &[hidden])?,
                    ffn_norm: get(&format!("{p}.post_attention_layernorm.weight"), &[hidden])?,
                    gate: mat(&format!("{p}.mlp.gate_proj.weight"), &[inter, hidden])?,
                    up: mat(&format!("{p}.mlp.up_proj.weight"), &[inter, hidden])?,
                    down: mat(&format!("{p}.mlp.down_proj.weight"), &[hidden, inter])?,
                    mlp_scale: get(&format!("{p}.mlp_layer_scale.scale"), &[hidden])?,
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let upsample = ratios
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let p = format!("upsample.{i}");
                let up = Conv::transposed(
                    &get(&format!("{p}.0.conv.weight"), &[latent, latent, r])?,
                    get(&format!("{p}.0.conv.bias"), &[latent])?,
                    latent,
                    latent,
                    r,
                );
                let n = ConvNeXt {
                    dw: get(&format!("{p}.1.dwconv.conv.weight"), &[latent, 1, 7])?,
                    dw_b: get(&format!("{p}.1.dwconv.conv.bias"), &[latent])?,
                    norm: (buf(&format!("{p}.1.norm.weight"), latent)?, buf(&format!("{p}.1.norm.bias"), latent)?),
                    pw1: mat(&format!("{p}.1.pwconv1.weight"), &[4 * latent, latent])?,
                    pw1_b: get(&format!("{p}.1.pwconv1.bias"), &[4 * latent])?,
                    pw2: mat(&format!("{p}.1.pwconv2.weight"), &[latent, 4 * latent])?,
                    pw2_b: get(&format!("{p}.1.pwconv2.bias"), &[latent])?,
                    gamma: get(&format!("{p}.1.gamma"), &[latent])?,
                };
                Ok((up, r, n))
            })
            .collect::<io::Result<Vec<_>>>()?;
        let blocks = rates
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let (cin, cout) = (dec_dim >> i, dec_dim >> (i + 1));
                let p = format!("decoder.{}.block", i + 1);
                let up =
                    Conv::transposed(&get(&format!("{p}.1.conv.weight"), &[cin, cout, 2 * r])?, get(&format!("{p}.1.conv.bias"), &[cout])?, cin, cout, 2 * r);
                let units = [1, 3, 9]
                    .iter()
                    .enumerate()
                    .map(|(u, &d)| {
                        let q = format!("{p}.{}", u + 2);
                        Ok(Residual {
                            act1: snake(&format!("{q}.act1"), cout)?,
                            conv1: conv(&format!("{q}.conv1.conv"), cout, cout, 7, d)?,
                            act2: snake(&format!("{q}.act2"), cout)?,
                            conv2: conv(&format!("{q}.conv2.conv"), cout, cout, 1, 1)?,
                        })
                    })
                    .collect::<io::Result<Vec<_>>>()?;
                Ok(Block { snake: snake(&format!("{p}.0"), cin)?, up, rate: r, units })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let out_dim = dec_dim >> rates.len();
        let n_dec = rates.len() + 1;
        Ok(Codec {
            codebooks,
            first_out,
            rest_out,
            cb_dim,
            pre_conv: conv("pre_conv.conv", latent, cb_dim, 3, 1)?,
            in_proj: mat("pre_transformer.input_proj.weight", &[hidden, latent])?,
            in_proj_b: get("pre_transformer.input_proj.bias", &[hidden])?,
            layers,
            norm: get("pre_transformer.norm.weight", &[hidden])?,
            out_proj: mat("pre_transformer.output_proj.weight", &[latent, hidden])?,
            out_proj_b: get("pre_transformer.output_proj.bias", &[latent])?,
            heads,
            head_dim,
            window: num(dc, "sliding_window")?,
            theta: float("rope_theta", 10000.0),
            eps: float("rms_norm_eps", 1e-5),
            upsample,
            dec_in: conv("decoder.0.conv", dec_dim, latent, 7, 1)?,
            blocks,
            out_snake: snake(&format!("decoder.{n_dec}"), out_dim)?,
            out_conv: conv(&format!("decoder.{}.conv", n_dec + 1), 1, out_dim, 7, 1)?,
            latent,
            inter,
            upsample_rate: num(j, "decode_upsample_rate")?,
            sample_rate: num(j, "output_sample_rate")?,
        })
    }

    /// The waveform of `codes` (`[frames, 16]`, row-major), as the
    /// reference's `decode` does it: chunks of [`CHUNK_FRAMES`] with
    /// [`LEFT_CONTEXT`] frames of context.
    pub fn decode(&self, pool: Option<&ThreadPool>, codes: &[usize]) -> Vec<f32> {
        let g = self.codebooks.len();
        let frames = codes.len() / g;
        let mut wav = Vec::with_capacity(frames * self.upsample_rate);
        let mut start = 0;
        while start < frames {
            let end = (start + CHUNK_FRAMES).min(frames);
            let ctx = if start > LEFT_CONTEXT { LEFT_CONTEXT } else { start };
            let w = self.decode_chunk(pool, &codes[(start - ctx) * g..end * g], &mut |_, _| {});
            wav.extend_from_slice(&w[ctx * self.upsample_rate..]);
            start = end;
        }
        wav
    }

    /// A streaming decoder's state: frames are fed as they are generated
    /// ([`Codec::decode_next`]) and the samples come out exactly as a
    /// whole-clip decode's (for clips the reference decodes in one chunk,
    /// up to [`CHUNK_FRAMES`]): every stage is causal, so each conv keeps
    /// its last `(k − 1) · dilation` input rows and the transformer its last
    /// `window − 1` keys and values, with positions running on.
    pub fn stream(&self) -> CodecStream {
        CodecStream::default()
    }

    /// The samples of the next frames `codes` (`[frames, 16]`) of `st`'s
    /// clip, 1920 per frame.
    pub fn decode_next(&self, pool: Option<&ThreadPool>, st: &mut CodecStream, codes: &[usize]) -> Vec<f32> {
        self.run(pool, codes, Some(st), &mut |_, _| {})
    }

    /// One chunk, decoded on its own (no context from earlier frames),
    /// showing `tap` each stage, time-major: `q`, `pre_conv`, `pre_tf`,
    /// `up{i}`, `dec{i}` (the decoder's input conv, each block, the final
    /// conv before the clamp).
    pub fn decode_chunk(&self, pool: Option<&ThreadPool>, codes: &[usize], tap: &mut dyn FnMut(&str, &[f32])) -> Vec<f32> {
        self.run(pool, codes, None, tap)
    }

    fn run(&self, pool: Option<&ThreadPool>, codes: &[usize], st: Option<&mut CodecStream>, tap: &mut dyn FnMut(&str, &[f32])) -> Vec<f32> {
        let g = self.codebooks.len();
        assert!(!codes.is_empty() && codes.len().is_multiple_of(g), "codes are [frames, {g}]");
        let t = codes.len() / g;
        let half = self.cb_dim / 2;
        let first_pos = st.as_ref().map_or(0, |s| s.frames);
        let mut h = Hist { st, slot: 0 };
        // Split RVQ: the summed rows of each part, then its projection.
        let mut first = vec![0f32; t * half];
        let mut rest = vec![0f32; t * half];
        for (f, frame) in codes.chunks_exact(g).enumerate() {
            for (q, &c) in frame.iter().enumerate() {
                let row = &self.codebooks[q][c * half..(c + 1) * half];
                let dst = if q == 0 { &mut first } else { &mut rest };
                k::add_inplace(&mut dst[f * half..(f + 1) * half], row);
            }
        }
        let mut q = vec![0f32; t * self.cb_dim];
        k::linear_batch_on(pool, &mut q, &first, &self.first_out, t);
        let mut r = vec![0f32; t * self.cb_dim];
        k::linear_batch_on(pool, &mut r, &rest, &self.rest_out, t);
        k::add_inplace(&mut q, &r);
        tap("q", &q);
        let x = h.conv(pool, &self.pre_conv, &q, t);
        tap("pre_conv", &x);
        let x = self.transformer(pool, &x, t, first_pos, &mut h);
        tap("pre_tf", &x);
        let (mut x, mut n) = (x, t);
        for (i, (up, s, nx)) in self.upsample.iter().enumerate() {
            x = h.transposed(pool, up, &x, n, *s);
            n *= s;
            self.convnext(pool, nx, &mut x, n, &mut h);
            tap(&format!("up{i}"), &x);
        }
        x = h.conv(pool, &self.dec_in, &x, n);
        tap("dec0", &x);
        for (i, b) in self.blocks.iter().enumerate() {
            b.snake.run(pool, &mut x);
            x = h.transposed(pool, &b.up, &x, n, b.rate);
            n *= b.rate;
            for u in &b.units {
                let mut y = x.clone();
                u.act1.run(pool, &mut y);
                let mut y = h.conv(pool, &u.conv1, &y, n);
                u.act2.run(pool, &mut y);
                let y = h.conv(pool, &u.conv2, &y, n);
                k::add_inplace(&mut x, &y);
            }
            tap(&format!("dec{}", i + 1), &x);
        }
        self.out_snake.run(pool, &mut x);
        let mut wav = h.conv(pool, &self.out_conv, &x, n);
        tap(&format!("dec{}", self.blocks.len() + 1), &wav);
        wav.iter_mut().for_each(|v| *v = v.clamp(-1.0, 1.0));
        if let Some(s) = h.st {
            s.frames += t;
        }
        wav
    }

    /// The pre-transformer over `x` (`[t, latent]`) at positions
    /// `pos0 ..`, attending to the stream's cached keys and values too.
    fn transformer(&self, pool: Option<&ThreadPool>, x: &[f32], t: usize, pos0: usize, hist: &mut Hist) -> Vec<f32> {
        let (d, hd, heads) = (self.in_proj_b.len(), self.head_dim, self.heads);
        let qd = heads * hd;
        let mut h = vec![0f32; t * d];
        k::linear_batch_on(pool, &mut h, x, &self.in_proj, t);
        par_chunks_mut(pool, &mut h, d, &|_, r| k::add_inplace(r, &self.in_proj_b));
        let (mut xb, mut q, mut kk, mut v) = (vec![0f32; t * d], vec![0f32; t * qd], vec![0f32; t * qd], vec![0f32; t * qd]);
        let inter = self.inter;
        let (mut g, mut u) = (vec![0f32; t * inter], vec![0f32; t * inter]);
        let keep = self.window - 1;
        for (li, l) in self.layers.iter().enumerate() {
            let hh = &h;
            par_chunks_mut(pool, &mut xb, d, &|i, o| k::rmsnorm(o, &hh[i * d..(i + 1) * d], &l.attn_norm, self.eps));
            k::linear_batch_on(pool, &mut q, &xb, &l.wq, t);
            k::linear_batch_on(pool, &mut kk, &xb, &l.wk, t);
            k::linear_batch_on(pool, &mut v, &xb, &l.wv, t);
            for buf in [&mut q, &mut kk] {
                par_chunks_mut(pool, buf, qd, &|i, row| {
                    for head in row.chunks_exact_mut(hd) {
                        k::rope_halves(head, pos0 + i, hd, self.theta);
                    }
                });
            }
            // The cached rows go in front; their queries are not needed, but
            // the window indexing is simplest over the joint rows.
            let (ck, cv) = hist.kv(li, &kk, &v, qd, keep);
            let c = ck.len() / qd - t;
            let n = c + t;
            let mut qa = vec![0f32; n * qd];
            qa[c * qd..].copy_from_slice(&q);
            let mut att = vec![0f32; n * qd];
            window_attention(pool, &mut att, &qa, &ck, &cv, n, heads, hd, (self.window, 1), &vec![true; n]);
            k::linear_batch_on(pool, &mut xb, &att[c * qd..], &l.wo, t);
            let xbr = &xb;
            par_chunks_mut(pool, &mut h, d, &|i, r| {
                for ((r, &a), &s) in r.iter_mut().zip(&xbr[i * d..(i + 1) * d]).zip(&l.attn_scale) {
                    *r += s * a;
                }
            });
            let hh = &h;
            par_chunks_mut(pool, &mut xb, d, &|i, o| k::rmsnorm(o, &hh[i * d..(i + 1) * d], &l.ffn_norm, self.eps));
            k::linear_batch_on(pool, &mut g, &xb, &l.gate, t);
            k::linear_batch_on(pool, &mut u, &xb, &l.up, t);
            let ur = &u;
            par_chunks_mut(pool, &mut g, inter, &|i, r| k::swiglu(r, &ur[i * inter..(i + 1) * inter]));
            k::linear_batch_on(pool, &mut xb, &g, &l.down, t);
            let xbr = &xb;
            par_chunks_mut(pool, &mut h, d, &|i, r| {
                for ((r, &a), &s) in r.iter_mut().zip(&xbr[i * d..(i + 1) * d]).zip(&l.mlp_scale) {
                    *r += s * a;
                }
            });
        }
        let hh = &h;
        par_chunks_mut(pool, &mut xb, d, &|i, o| k::rmsnorm(o, &hh[i * d..(i + 1) * d], &self.norm, self.eps));
        let mut out = vec![0f32; t * self.latent];
        k::linear_batch_on(pool, &mut out, &xb, &self.out_proj, t);
        par_chunks_mut(pool, &mut out, self.latent, &|_, r| k::add_inplace(r, &self.out_proj_b));
        out
    }

    /// A ConvNeXt block in place on `x` (`[t, latent]`): causal depthwise
    /// conv k7, LayerNorm, Linear ×4, GELU, Linear, gamma, residual.
    fn convnext(&self, pool: Option<&ThreadPool>, b: &ConvNeXt, x: &mut [f32], t: usize, hist: &mut Hist) {
        let c = self.latent;
        let (xin, e) = hist.feed(x, c, 6);
        let xr: &[f32] = match &xin {
            Some(v) => v,
            None => x,
        };
        let mut h = vec![0f32; t * c];
        par_chunks_mut(pool, &mut h, c, &|n, o| {
            o.copy_from_slice(&b.dw_b);
            let n = n + e;
            for j in 0..7 {
                let back = 6 - j;
                if n >= back {
                    let src = &xr[(n - back) * c..(n - back + 1) * c];
                    for (ch, (o, &s)) in o.iter_mut().zip(src).enumerate() {
                        *o += b.dw[ch * 7 + j] * s;
                    }
                }
            }
        });
        let mut nrm = vec![0f32; t * c];
        let hr = &h;
        par_chunks_mut(pool, &mut nrm, c, &|n, o| super::vision::layer_norm(o, &hr[n * c..(n + 1) * c], &b.norm, 1e-6));
        let mut wide = vec![0f32; t * 4 * c];
        k::linear_batch_on(pool, &mut wide, &nrm, &b.pw1, t);
        par_chunks_mut(pool, &mut wide, 4 * c, &|_, r| {
            for (v, &bb) in r.iter_mut().zip(&b.pw1_b) {
                *v = gelu_erf(*v + bb);
            }
        });
        k::linear_batch_on(pool, &mut h, &wide, &b.pw2, t);
        let hr = &h;
        par_chunks_mut(pool, x, c, &|n, r| {
            for (((r, &v), &bb), &gm) in r.iter_mut().zip(&hr[n * c..(n + 1) * c]).zip(&b.pw2_b).zip(&b.gamma) {
                *r += gm * (v + bb);
            }
        });
    }
}

/// See [`Codec::stream`].
#[derive(Default)]
pub struct CodecStream {
    /// Frames decoded so far (the transformer's next position).
    frames: usize,
    /// Each causal stage's last input rows, in the order the stages run
    /// (zeros before the first frame: the convs' own left padding).
    hist: Vec<Vec<f32>>,
    /// Each transformer layer's last `window − 1` keys and values (rotated).
    kv: Vec<(Vec<f32>, Vec<f32>)>,
}

impl CodecStream {
    pub fn frames(&self) -> usize {
        self.frames
    }
}

/// The stages' view of a stream's history during one decode (none for a
/// whole-chunk decode).
struct Hist<'a> {
    st: Option<&'a mut CodecStream>,
    slot: usize,
}

impl Hist<'_> {
    /// `x` (`[t, c]`) with this stage's `rows` previous input rows in
    /// front, and how many were added; the history becomes the last `rows`
    /// of them. `None` (nothing added) without a stream.
    fn feed(&mut self, x: &[f32], c: usize, rows: usize) -> (Option<Vec<f32>>, usize) {
        let Some(st) = self.st.as_deref_mut() else { return (None, 0) };
        if rows == 0 {
            return (None, 0);
        }
        let slot = self.slot;
        self.slot += 1;
        if st.hist.len() == slot {
            st.hist.push(vec![0f32; rows * c]);
        }
        let h = &mut st.hist[slot];
        let mut joint = Vec::with_capacity(h.len() + x.len());
        joint.extend_from_slice(h);
        joint.extend_from_slice(x);
        h.copy_from_slice(&joint[joint.len() - rows * c..]);
        (Some(joint), rows)
    }

    fn conv(&mut self, pool: Option<&ThreadPool>, conv: &Conv, x: &[f32], t: usize) -> Vec<f32> {
        match self.feed(x, conv.cin, (conv.k - 1) * conv.dilation) {
            (Some(j), e) => conv.run(pool, &j, t + e)[e * conv.cout..].to_vec(),
            (None, _) => conv.run(pool, x, t),
        }
    }

    fn transposed(&mut self, pool: Option<&ThreadPool>, conv: &Conv, x: &[f32], t: usize, s: usize) -> Vec<f32> {
        match self.feed(x, conv.cin, conv.k / s - 1) {
            (Some(j), e) => conv.run_transposed(pool, &j, t + e, s)[e * s * conv.cout..].to_vec(),
            (None, _) => conv.run_transposed(pool, x, t, s),
        }
    }

    /// Layer `l`'s keys and values: the cached ones, then `k`/`v` (`[t,
    /// width]`); the cache keeps the last `keep` rows.
    fn kv(&mut self, l: usize, k: &[f32], v: &[f32], width: usize, keep: usize) -> (Vec<f32>, Vec<f32>) {
        let Some(st) = self.st.as_deref_mut() else { return (k.to_vec(), v.to_vec()) };
        if st.kv.len() == l {
            st.kv.push((Vec::new(), Vec::new()));
        }
        let (ck, cv) = &mut st.kv[l];
        let mut jk = std::mem::take(ck);
        jk.extend_from_slice(k);
        let mut jv = std::mem::take(cv);
        jv.extend_from_slice(v);
        let from = jk.len().saturating_sub(keep * width);
        *ck = jk[from..].to_vec();
        *cv = jv[from..].to_vec();
        (jk, jv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{host_golden, max_errors};

    const DIR: &str = "Qwen3-TTS-12Hz-0.6B-CustomVoice";

    fn get(st: &SafeTensors, name: &str) -> (Vec<usize>, Vec<f32>) {
        let v = st.get(name).unwrap_or_else(|| panic!("reference has no {name}"));
        let mut out = vec![0f32; v.numel()];
        v.to_f32(&mut out);
        (v.shape.to_vec(), out)
    }

    /// `[c, t]` (the reference's channel-major taps) to `[t, c]`.
    fn transpose(x: &[f32], c: usize) -> Vec<f32> {
        let t = x.len() / c;
        let mut out = vec![0f32; x.len()];
        for i in 0..c {
            for n in 0..t {
                out[n * c + i] = x[i * t + n];
            }
        }
        out
    }

    /// Signal-to-noise ratio of `ours` against `reference`, in dB.
    fn snr(ours: &[f32], reference: &[f32]) -> f64 {
        let s: f64 = reference.iter().map(|&v| (v as f64).powi(2)).sum();
        let n: f64 = ours.iter().zip(reference).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
        10.0 * (s / n.max(1e-30)).log10()
    }

    /// G3: every stage of the codec decoder and the waveform, for the
    /// reference's codes of each case.
    #[test]
    fn codec_matches_qwen_tts() {
        let Some(dir) = host_golden(&format!("{DIR}/speech_tokenizer")) else { return };
        let Some(refp) = host_golden(&format!("{DIR}/ref.safetensors")) else { return };
        let codec = Codec::load(&dir).unwrap();
        let pool = ThreadPool::new(&(0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect::<Vec<_>>()).unwrap();
        let st = SafeTensors::open(refp).unwrap();
        for i in 0.. {
            let p = format!("c{i}");
            if st.get(&format!("{p}.codes")).is_none() {
                assert!(i > 0);
                break;
            }
            let codes: Vec<usize> = get(&st, &format!("{p}.codes")).1.iter().map(|&v| v as usize).collect();
            let mut worst: Vec<(String, f32)> = Vec::new();
            let mut check = |name: &str, ours: &[f32]| {
                let (shape, want) = get(&st, &format!("{p}.{name}"));
                // pre_tf is time-major already; the conv stages are [c, t].
                let want = if name == "pre_tf" { want } else { transpose(&want, shape[0]) };
                let (_, rel) = max_errors(ours, &want);
                assert!(rel < 1e-4, "case {i} {name}: relative error {rel:.2e}");
                worst.push((name.to_string(), rel));
            };
            let start = std::time::Instant::now();
            let wav = codec.decode_chunk(Some(&pool), &codes, &mut check);
            let ms = start.elapsed().as_secs_f64() * 1e3;
            let (_, want) = get(&st, &format!("{p}.wav"));
            assert_eq!(wav.len(), want.len(), "case {i}: samples");
            let (abs, _) = max_errors(&wav, &want);
            let db = snr(&wav, &want);
            assert!(abs < 1e-4 && db > 80.0, "case {i}: waveform max error {abs:.2e}, SNR {db:.1} dB");
            assert_eq!(codec.decode(Some(&pool), &codes), wav, "case {i}: one chunk");
            let stages: Vec<String> = worst.iter().map(|(n, r)| format!("{n} {r:.1e}")).collect();
            eprintln!("codec case {i}: {} frames in {ms:.0} ms; {}; wav max {abs:.2e}, SNR {db:.1} dB", codes.len() / 16, stages.join(", "));
        }
    }
}
