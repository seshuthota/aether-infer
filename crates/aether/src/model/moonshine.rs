//! Moonshine Streaming (plans/architectures-and-audio.md, F6), from a Hugging
//! Face checkpoint directory: `config.json`, `model.safetensors`,
//! `tokenizer.json`.
//!
//! It is not a log-mel model. The frontend takes raw samples, cuts them into
//! `frame_ms` frames (80 samples at 16 kHz), normalizes each frame (mean and
//! RMS), compresses it with `asinh(k · x)` (`k` learned, `log_k` in the
//! file), projects the 80 samples to the encoder's width (no bias) and
//! applies SiLU, then runs two causal stride-2 convolutions (kernel 5) with
//! SiLU between them, giving one encoder frame per 20 ms. A trailing partial
//! frame is computed but masked out, as transformers' processor does.
//!
//! The encoder is *ergodic*: no positional embeddings; each layer's attention
//! is a window `(left, right)` in encoder frames (`dist = q − kv`,
//! `0 ≤ dist < left`, `−right < dist < 0`; so `right = 4` looks three frames
//! ahead). LayerNorm has no bias; its scale is `gamma + 1`.
//!
//! An adapter adds a learned position embedding to the encoder's output (and
//! projects it to the decoder's width when they differ), and the decoder is a
//! standard causal transformer: RoPE on the first `partial_rotary_factor` of
//! each head's dimensions (adjacent pairs), self-attention with a KV cache,
//! cross-attention over the adapter's frames, and a gated SiLU MLP
//! (`fc1` gives up and gate halves; `silu(gate) * up`, then `fc2`). The
//! logits come from `proj_out`, not the token embedding (untied).

use std::io;
use std::path::Path;

use super::vision::gelu_erf;
use crate::aligned::AlignedBuf;
use crate::format::json::Json;
use crate::format::safetensors::SafeTensors;
use crate::kernels as k;
use crate::pool::{ThreadPool, par_chunks_mut};
use crate::weight::Weight;

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

struct EncAttn {
    q: Weight,
    k: Weight,
    v: Weight,
    o: Weight,
}

struct EncMlp {
    fc1: Weight,
    fc1_b: AlignedBuf,
    fc2: Weight,
    fc2_b: AlignedBuf,
}

struct EncLayer {
    ln1: AlignedBuf,
    attn: EncAttn,
    ln2: AlignedBuf,
    mlp: EncMlp,
}

struct DecAttn {
    q: Weight,
    k: Weight,
    v: Weight,
    o: Weight,
}

struct DecMlp {
    fc1: Weight,
    fc1_b: AlignedBuf,
    fc2: Weight,
    fc2_b: AlignedBuf,
}

struct DecLayer {
    ln1: AlignedBuf,
    attn: DecAttn,
    ln_cross: AlignedBuf,
    cross: DecAttn,
    ln2: AlignedBuf,
    mlp: DecMlp,
}

pub struct Moonshine {
    /// Decoder width and the encoder's.
    pub dim: usize,
    pub enc_dim: usize,
    pub enc_heads: usize,
    pub enc_hd: usize,
    pub heads: usize,
    pub hd: usize,
    /// RoPE's first `rot` elements of each decoder head.
    pub rot: usize,
    pub rot_theta: f32,
    pub vocab: usize,
    pub bos: usize,
    pub eos: usize,
    /// Encoder frames per layer's attention, `(left, right)`.
    windows: Vec<(usize, usize)>,
    frame_len: usize,
    pub sample_rate: usize,
    eps: f32,
    log_k: f32,
    linear: Weight,
    conv1: Weight,
    conv1_b: AlignedBuf,
    conv2: Weight,
    conv2_b: AlignedBuf,
    encoder: Vec<EncLayer>,
    enc_norm: AlignedBuf,
    pos_emb: Weight,
    embed: Weight,
    proj: Option<Weight>,
    decoder: Vec<DecLayer>,
    dec_norm: AlignedBuf,
    proj_out: Weight,
    max_pos: usize,
}

/// A decoder over one clip: the cross-attention keys/values of every layer
/// and the self-attention cache (grown token by token, not sized to
/// `max_position_embeddings`).
pub struct DecoderState {
    cross_k: Vec<Vec<f32>>,
    cross_v: Vec<Vec<f32>>,
    self_k: Vec<Vec<f32>>,
    self_v: Vec<Vec<f32>>,
    pos: usize,
    frames: usize,
    /// The leading frames cross-attention sees: the encoder's padding mask
    /// (the frames whose input was only padding are left out).
    valid: usize,
}

impl Moonshine {
    pub fn load(dir: impl AsRef<Path>) -> io::Result<Moonshine> {
        let dir = dir.as_ref();
        let read = |f: &str| -> io::Result<Json> {
            let text = std::fs::read_to_string(dir.join(f))?;
            Json::parse(&text).map_err(|e| bad(format!("{f}: {e}")))
        };
        let c = read("config.json")?;
        if c.get("model_type").and_then(Json::as_str) != Some("moonshine_streaming") {
            return Err(bad("config.json: model_type is not \"moonshine_streaming\"".into()));
        }
        let num = |j: &Json, k: &str| j.get(k).and_then(Json::as_usize).ok_or_else(|| bad(format!("config.json: missing {k}")));
        let enc = c.get("encoder_config").ok_or_else(|| bad("config.json: no encoder_config".into()))?;
        let (enc_dim, enc_heads, enc_layers, enc_ffn) =
            (num(enc, "hidden_size")?, num(enc, "num_attention_heads")?, num(enc, "num_hidden_layers")?, num(enc, "intermediate_size")?);
        let enc_hd = num(enc, "head_dim")?;
        let (dim, heads, layers, ffn, vocab) =
            (num(&c, "hidden_size")?, num(&c, "num_attention_heads")?, num(&c, "num_hidden_layers")?, num(&c, "intermediate_size")?, num(&c, "vocab_size")?);
        let hd = num(&c, "head_dim")?;
        let max_pos = num(&c, "max_position_embeddings")?;
        let (bos, eos) = (num(&c, "bos_token_id")?, num(&c, "eos_token_id")?);
        let frame_ms = enc.get("frame_ms").and_then(Json::as_f64).ok_or_else(|| bad("config.json: no frame_ms".into()))?;
        let sample_rate = num(enc, "sample_rate")?;
        let frame_len = (sample_rate as f64 * frame_ms / 1000.0).round() as usize;
        if enc.get("hidden_act").and_then(Json::as_str) != Some("gelu") || c.get("hidden_act").and_then(Json::as_str) != Some("silu") {
            return Err(bad("only GELU (encoder) and SiLU (decoder) are supported".into()));
        }
        let windows: Vec<(usize, usize)> = enc
            .get("sliding_windows")
            .and_then(Json::as_array)
            .ok_or_else(|| bad("config.json: no sliding_windows".into()))?
            .iter()
            .map(|w| {
                let a = w.as_array().ok_or_else(|| bad("sliding window is not an array".into()))?;
                Ok((a.first().and_then(Json::as_usize).unwrap_or(16), a.get(1).and_then(Json::as_usize).unwrap_or(0)))
            })
            .collect::<io::Result<_>>()?;
        if windows.len() != enc_layers {
            return Err(bad(format!("{} sliding windows for {enc_layers} encoder layers", windows.len())));
        }
        let rope = c.get("rope_parameters").ok_or_else(|| bad("config.json: no rope_parameters".into()))?;
        let rot_theta = rope.get("rope_theta").and_then(Json::as_f64).unwrap_or(10000.0) as f32;
        let partial = rope.get("partial_rotary_factor").and_then(Json::as_f64).unwrap_or(1.0);
        let rot = (hd as f64 * partial).round() as usize;
        if !rot.is_multiple_of(2) || rot > hd {
            return Err(bad(format!("partial rotary factor {partial} of head size {hd}")));
        }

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
        let vec = |name: &str, n: usize| tensor(name, &[n]);
        let enc_norm = |p: &str| vec(&format!("{p}.gamma"), enc_dim);
        let dec_norm = |p: &str| vec(&format!("{p}.weight"), dim);
        let enc_attn = |p: &str| -> io::Result<EncAttn> {
            Ok(EncAttn {
                q: mat(&format!("{p}.q_proj.weight"), &[enc_heads * enc_hd, enc_dim])?,
                k: mat(&format!("{p}.k_proj.weight"), &[enc_heads * enc_hd, enc_dim])?,
                v: mat(&format!("{p}.v_proj.weight"), &[enc_heads * enc_hd, enc_dim])?,
                o: mat(&format!("{p}.o_proj.weight"), &[enc_dim, enc_heads * enc_hd])?,
            })
        };
        let dec_attn = |p: &str| -> io::Result<DecAttn> {
            Ok(DecAttn {
                q: mat(&format!("{p}.q_proj.weight"), &[heads * hd, dim])?,
                k: mat(&format!("{p}.k_proj.weight"), &[heads * hd, dim])?,
                v: mat(&format!("{p}.v_proj.weight"), &[heads * hd, dim])?,
                o: mat(&format!("{p}.o_proj.weight"), &[dim, heads * hd])?,
            })
        };
        let encoder = (0..enc_layers)
            .map(|l| {
                let p = format!("model.encoder.layers.{l}");
                Ok(EncLayer {
                    ln1: enc_norm(&format!("{p}.input_layernorm"))?,
                    attn: enc_attn(&format!("{p}.self_attn"))?,
                    ln2: enc_norm(&format!("{p}.post_attention_layernorm"))?,
                    mlp: EncMlp {
                        fc1: mat(&format!("{p}.mlp.fc1.weight"), &[enc_ffn, enc_dim])?,
                        fc1_b: vec(&format!("{p}.mlp.fc1.bias"), enc_ffn)?,
                        fc2: mat(&format!("{p}.mlp.fc2.weight"), &[enc_dim, enc_ffn])?,
                        fc2_b: vec(&format!("{p}.mlp.fc2.bias"), enc_dim)?,
                    },
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let decoder = (0..layers)
            .map(|l| {
                let p = format!("model.decoder.layers.{l}");
                Ok(DecLayer {
                    ln1: dec_norm(&format!("{p}.input_layernorm"))?,
                    attn: dec_attn(&format!("{p}.self_attn"))?,
                    ln_cross: dec_norm(&format!("{p}.post_attention_layernorm"))?,
                    cross: dec_attn(&format!("{p}.encoder_attn"))?,
                    ln2: dec_norm(&format!("{p}.final_layernorm"))?,
                    mlp: DecMlp {
                        fc1: mat(&format!("{p}.mlp.fc1.weight"), &[2 * ffn, dim])?,
                        fc1_b: vec(&format!("{p}.mlp.fc1.bias"), 2 * ffn)?,
                        fc2: mat(&format!("{p}.mlp.fc2.weight"), &[dim, ffn])?,
                        fc2_b: vec(&format!("{p}.mlp.fc2.bias"), dim)?,
                    },
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let log_k = st.get("model.encoder.embedder.comp.log_k").ok_or_else(|| bad("missing tensor model.encoder.embedder.comp.log_k".into()))?;
        let mut log_k_buf = AlignedBuf::zeros(log_k.numel());
        log_k.to_f32(&mut log_k_buf);
        let proj = st.get("model.decoder.proj.weight").map(|_| mat("model.decoder.proj.weight", &[dim, enc_dim])).transpose()?;

        Ok(Moonshine {
            dim,
            enc_dim,
            enc_heads,
            enc_hd,
            heads,
            hd,
            rot,
            rot_theta,
            vocab,
            bos,
            eos,
            windows,
            frame_len,
            sample_rate,
            eps: 1e-5,
            log_k: log_k_buf[0],
            linear: mat("model.encoder.embedder.linear.weight", &[enc_dim, frame_len])?,
            conv1: mat("model.encoder.embedder.conv1.weight", &[2 * enc_dim, enc_dim, 5])?,
            conv1_b: vec("model.encoder.embedder.conv1.bias", 2 * enc_dim)?,
            conv2: mat("model.encoder.embedder.conv2.weight", &[enc_dim, 2 * enc_dim, 5])?,
            conv2_b: vec("model.encoder.embedder.conv2.bias", enc_dim)?,
            encoder,
            enc_norm: enc_norm("model.encoder.final_norm")?,
            pos_emb: mat("model.decoder.pos_emb.weight", &[max_pos, enc_dim])?,
            embed: mat("model.decoder.embed_tokens.weight", &[vocab, dim])?,
            proj,
            decoder,
            dec_norm: dec_norm("model.decoder.norm")?,
            proj_out: mat("proj_out.weight", &[vocab, dim])?,
            max_pos,
        })
    }

    /// The frontend and the encoder: `(adapter, valid)` where `adapter` is
    /// `[frames][dim]`, what the decoder cross-attends to, and `valid` the
    /// number of leading frames not masked as padding.
    pub fn encode(&self, samples: &[f32], pool: Option<&ThreadPool>) -> (Vec<f32>, usize) {
        self.encode_from(samples, 0, pool, &mut |_, _| {})
    }

    /// [`Moonshine::encode`], showing `tap` the frontend's output (`embed`),
    /// each encoder layer (`enc{l}`), the encoder's final norm (`enc_out`)
    /// and the adapter's output (`adapter`).
    pub fn encode_traced(&self, samples: &[f32], pool: Option<&ThreadPool>, tap: &mut dyn FnMut(&str, &[f32])) -> (Vec<f32>, usize) {
        self.encode_from(samples, 0, pool, tap)
    }

    /// [`Moonshine::encode`] for a slice that starts at encoder frame
    /// `first_pos` of the clip: the adapter's learned positions are the
    /// global ones, so the slice can be the receptive field of a streaming
    /// window rather than the whole prefix.
    pub fn encode_from(&self, samples: &[f32], first_pos: usize, pool: Option<&ThreadPool>, tap: &mut dyn FnMut(&str, &[f32])) -> (Vec<f32>, usize) {
        assert!(samples.len() <= self.max_samples(), "{} samples: the adapter's positions hold {}", samples.len(), self.max_samples());
        let nframes = self.encoder_frames(samples.len());
        assert!(first_pos + nframes <= self.max_pos, "frames {first_pos}..{}: the adapter's positions hold {}", first_pos + nframes, self.max_pos);
        let (enc_dim, fl) = (self.enc_dim, self.frame_len);
        let frames = samples.len().div_ceil(fl);
        let nfull = samples.len() / fl;
        let mut z = vec![0f32; frames * fl];
        z[..samples.len()].copy_from_slice(samples);
        // Per-frame CMVN and asinh compression, then the 80 -> width
        // projection and SiLU.
        let mut x = vec![0f32; frames * enc_dim];
        let mut pre = vec![0f32; frames * fl];
        par_chunks_mut(pool, &mut pre, fl, &|t, row| {
            let f = &z[t * fl..(t + 1) * fl];
            let mean = f.iter().map(|&v| v as f64).sum::<f64>() / fl as f64;
            let var = f.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / fl as f64;
            let scale = 1.0 / (var + 1e-6).sqrt();
            let k = self.log_k.exp();
            for (o, &v) in row.iter_mut().zip(f) {
                *o = (((v as f64 - mean) * scale) as f32 * k).asinh();
            }
        });
        k::linear_batch_on(pool, &mut x, &pre, &self.linear, frames);
        par_chunks_mut(pool, &mut x, enc_dim, &|t, row| {
            let valid = t < nfull;
            for v in row.iter_mut() {
                *v = if valid { silu(*v) } else { 0.0 };
            }
        });
        let mut valid = vec![false; frames];
        valid[..nfull].iter_mut().for_each(|v| *v = true);
        // Two causal convs (kernel 5, stride 2), each masking the outputs
        // whose whole input window was padding.
        let (n1, h1, m1) = conv(pool, &x, frames, &valid, &self.conv1, &self.conv1_b, enc_dim, true);
        let (n, h, m2) = conv(pool, &h1, n1, &m1, &self.conv2, &self.conv2_b, 2 * enc_dim, false);
        tap("embed", &h);
        // The encoder's attention width is heads · head_dim, which need not
        // equal its hidden width (small: 8 × 64 = 512 over 620).
        let qdim = self.enc_heads * self.enc_hd;
        let mut q = vec![0f32; n * qdim];
        let mut kk = vec![0f32; n * qdim];
        let mut v = vec![0f32; n * qdim];
        let mut att = vec![0f32; n * qdim];
        let mut up = vec![0f32; n * self.encoder.first().map_or(0, |l| l.mlp.fc1_b.len())];
        let mut buf = vec![0f32; n * enc_dim];
        let mut x = h;
        for (l, b) in self.encoder.iter().enumerate() {
            par_chunks_mut(pool, &mut buf, enc_dim, &|i, o| ln_unit(o, &x[i * enc_dim..(i + 1) * enc_dim], &b.ln1, self.eps));
            k::linear_many_batch_on(pool, &mut [&mut q, &mut kk, &mut v], &buf, &[&b.attn.q, &b.attn.k, &b.attn.v], n);
            window_attention(pool, &mut att, &q, &kk, &v, n, self.enc_heads, self.enc_hd, self.windows[l], &m2);
            k::linear_batch_on(pool, &mut buf, &att, &b.attn.o, n);
            par_chunks_mut(pool, &mut x, enc_dim, &|i, row| add(row, &buf[i * enc_dim..(i + 1) * enc_dim]));
            par_chunks_mut(pool, &mut buf, enc_dim, &|i, o| ln_unit(o, &x[i * enc_dim..(i + 1) * enc_dim], &b.ln2, self.eps));
            k::linear_batch_on(pool, &mut up, &buf, &b.mlp.fc1, n);
            par_chunks_mut(pool, &mut up, b.mlp.fc1_b.len(), &|_, row| bias_gelu(row, &b.mlp.fc1_b));
            k::linear_batch_on(pool, &mut buf, &up, &b.mlp.fc2, n);
            par_chunks_mut(pool, &mut x, enc_dim, &|i, row| residual(row, &buf[i * enc_dim..(i + 1) * enc_dim], &b.mlp.fc2_b));
            // transformers records the last block after the final norm.
            if l + 1 < self.encoder.len() {
                tap(&format!("enc{l}"), &x);
            }
        }
        par_chunks_mut(pool, &mut buf, enc_dim, &|i, o| ln_unit(o, &x[i * enc_dim..(i + 1) * enc_dim], &self.enc_norm, self.eps));
        tap(&format!("enc{}", self.encoder.len() - 1), &buf);
        tap("enc_out", &buf);
        // Adapter: learned positions, then a projection if the widths differ.
        let mut pos = vec![0f32; n * enc_dim];
        par_chunks_mut(pool, &mut pos, enc_dim, &|i, row| self.pos_emb.row_f32(first_pos + i, row));
        let mut a = vec![0f32; n * enc_dim];
        par_chunks_mut(pool, &mut a, enc_dim, &|i, row| {
            row.copy_from_slice(&buf[i * enc_dim..(i + 1) * enc_dim]);
            add(row, &pos[i * enc_dim..(i + 1) * enc_dim]);
        });
        let mut adapter = vec![0f32; n * self.dim];
        if let Some(p) = &self.proj {
            k::linear_batch_on(pool, &mut adapter, &a, p, n);
        } else {
            adapter.copy_from_slice(&a);
        }
        tap("adapter", &adapter);
        // The masks are a prefix: the valid frames are the leading ones.
        let valid = m2.iter().take_while(|&&v| v).count();
        (adapter, valid)
    }

    /// The longest clip the adapter's learned positions cover: one encoder
    /// frame per four frontend frames.
    pub fn max_samples(&self) -> usize {
        self.max_pos * 4 * self.frame_len
    }

    /// The shortest clip with one unmasked frame.
    pub fn min_samples(&self) -> usize {
        self.frame_len
    }

    /// A decoder over one clip's adapter output (`valid` leading frames
    /// unmasked, as [`Moonshine::encode`] returns them): cross-attention K/V
    /// per layer, an empty self-attention cache.
    pub fn decoder(&self, adapter: &[f32], valid: usize, pool: Option<&ThreadPool>) -> DecoderState {
        let (dim, frames) = (self.dim, adapter.len() / self.dim);
        assert!(valid > 0 && valid <= frames, "{valid} valid frames of {frames}");
        let mut cross_k = Vec::with_capacity(self.decoder.len());
        let mut cross_v = Vec::with_capacity(self.decoder.len());
        for b in &self.decoder {
            let (mut kk, mut v) = (vec![0f32; frames * dim], vec![0f32; frames * dim]);
            k::linear_many_batch_on(pool, &mut [&mut kk, &mut v], adapter, &[&b.cross.k, &b.cross.v], frames);
            cross_k.push(kk);
            cross_v.push(v);
        }
        let cache = || (0..self.decoder.len()).map(|_| Vec::new()).collect();
        DecoderState { cross_k, cross_v, self_k: cache(), self_v: cache(), pos: 0, frames, valid }
    }

    /// One token through the decoder: its logits over the vocabulary.
    pub fn step(&self, s: &mut DecoderState, token: usize, pool: Option<&ThreadPool>) -> Vec<f32> {
        self.step_traced(s, token, pool, &mut |_, _| {})
    }

    /// [`Moonshine::step`], showing `tap` each block's output (`dec{l}`) and
    /// the final norm's (`dec_out`).
    pub fn step_traced(&self, s: &mut DecoderState, token: usize, pool: Option<&ThreadPool>, tap: &mut dyn FnMut(&str, &[f32])) -> Vec<f32> {
        let (dim, hd, pos) = (self.dim, self.hd, s.pos);
        assert!(pos < self.max_pos, "the decoder holds {} tokens", self.max_pos);
        let mut x = vec![0f32; dim];
        self.embed.row_f32(token, &mut x);
        let (mut h, mut q, mut att, mut o) = (vec![0f32; dim], vec![0f32; dim], vec![0f32; dim], vec![0f32; dim]);
        let mut up = vec![0f32; self.decoder.first().map_or(0, |l| l.mlp.fc1_b.len())];
        let mut scores = vec![0f32; s.frames.max(pos + 1)];
        for (l, b) in self.decoder.iter().enumerate() {
            // Causal self-attention with RoPE over the cache.
            ln_weight(&mut h, &x, &b.ln1, self.eps);
            s.self_k[l].resize((pos + 1) * dim, 0.0);
            s.self_v[l].resize((pos + 1) * dim, 0.0);
            {
                let (kc, vc) = (&mut s.self_k[l][pos * dim..(pos + 1) * dim], &mut s.self_v[l][pos * dim..(pos + 1) * dim]);
                k::linear_many_on(pool, &mut [&mut q, kc, vc], &h, &[&b.attn.q, &b.attn.k, &b.attn.v]);
            }
            rope_partial(&mut q, pos, self.heads, hd, self.rot, self.rot_theta);
            rope_partial(&mut s.self_k[l][pos * dim..(pos + 1) * dim], pos, self.heads, hd, self.rot, self.rot_theta);
            let (kc, vc) = (&s.self_k[l], &s.self_v[l]);
            for hd_i in 0..self.heads {
                let keys = |j: usize| &kc[j * dim + hd_i * hd..][..hd];
                let values = |j: usize| &vc[j * dim + hd_i * hd..][..hd];
                k::attention_head(&mut att[hd_i * hd..(hd_i + 1) * hd], &q[hd_i * hd..(hd_i + 1) * hd], keys, values, pos, &mut scores);
            }
            k::linear_on(pool, &mut o, &att, &b.attn.o);
            residual(&mut x, &o, &[]);
            // Cross-attention over the clip's unmasked frames.
            ln_weight(&mut h, &x, &b.ln_cross, self.eps);
            k::linear_on(pool, &mut q, &h, &b.cross.q);
            let (kc, vc) = (&s.cross_k[l], &s.cross_v[l]);
            for hd_i in 0..self.heads {
                let keys = |j: usize| &kc[j * dim + hd_i * hd..][..hd];
                let values = |j: usize| &vc[j * dim + hd_i * hd..][..hd];
                k::attention_head(&mut att[hd_i * hd..(hd_i + 1) * hd], &q[hd_i * hd..(hd_i + 1) * hd], keys, values, s.valid - 1, &mut scores);
            }
            k::linear_on(pool, &mut o, &att, &b.cross.o);
            residual(&mut x, &o, &[]);
            // Gated SiLU MLP: fc1 gives [up, gate]; out = fc2(silu(gate) * up).
            ln_weight(&mut h, &x, &b.ln2, self.eps);
            k::linear_on(pool, &mut up, &h, &b.mlp.fc1);
            let ffn = up.len() / 2;
            for i in 0..ffn {
                up[i] = silu(up[ffn + i] + b.mlp.fc1_b[ffn + i]) * (up[i] + b.mlp.fc1_b[i]);
            }
            let mut down = vec![0f32; dim];
            k::linear_on(pool, &mut down, &up[..ffn], &b.mlp.fc2);
            residual(&mut x, &down, &b.mlp.fc2_b);
            // transformers records the last block after the final norm.
            if l + 1 < self.decoder.len() {
                tap(&format!("dec{l}"), &x);
            }
        }
        ln_weight(&mut h, &x, &self.dec_norm, self.eps);
        tap(&format!("dec{}", self.decoder.len() - 1), &h);
        tap("dec_out", &h);
        s.pos += 1;
        let mut logits = vec![0f32; self.vocab];
        k::linear_on(pool, &mut logits, &h, &self.proj_out);
        logits
    }

    /// Greedy decoding of up to `max_new` tokens after the start token.
    pub fn transcribe(&self, samples: &[f32], max_new: usize, pool: Option<&ThreadPool>) -> Vec<usize> {
        let (adapter, valid) = self.encode(samples, pool);
        self.transcribe_adapter(&adapter, valid, max_new, pool)
    }

    /// [`Moonshine::transcribe`] from an adapter that is already encoded
    /// (the streaming window keeps one).
    pub fn transcribe_adapter(&self, adapter: &[f32], valid: usize, max_new: usize, pool: Option<&ThreadPool>) -> Vec<usize> {
        let mut s = self.decoder(adapter, valid, pool);
        let mut ids = vec![self.bos];
        let mut logits = self.step(&mut s, self.bos, pool);
        while ids.len() <= max_new {
            let next = k::argmax(&logits);
            ids.push(next);
            if next == self.eos {
                break;
            }
            logits = self.step(&mut s, next, pool);
        }
        ids
    }

    /// Encoder frames for `samples`: one per four 80-sample frontend frames.
    pub fn encoder_frames(&self, samples: usize) -> usize {
        samples.div_ceil(4 * self.frame_len)
    }

    /// The encoder frames a window needs on each side: the layers' left
    /// windows add up, as do their right windows; the conv stem adds a few
    /// frames on the left. A frame further than `left` from a window's start
    /// and `right` from its end is computed exactly as in the whole prefix.
    fn window_context(&self) -> (usize, usize) {
        let left = self.windows.iter().map(|&(l, _)| l.saturating_sub(1)).sum::<usize>() + 8;
        let right = self.windows.iter().map(|&(_, r)| r.saturating_sub(1)).sum::<usize>();
        (left, right)
    }

    /// The default token limit for a clip, from the model card:
    /// `int(samples · 6.5 / sample_rate)`.
    pub fn max_new_tokens(&self, samples: usize) -> usize {
        ((samples as f64 * 6.5 / self.sample_rate as f64) as usize).max(1)
    }
}

/// Streaming state: audio pushed in chunks, the adapter of the prefix so far.
///
/// Each push re-encodes only a window: the new audio plus the receptive field
/// on its left and right (about 2 s for these models), and keeps the adapter
/// rows before it. The window's left margin is dropped (it lacks the audio
/// before the window), so every kept row is the whole prefix's row. The
/// decoder still runs on the whole adapter after each push, because its
/// cross-attention for earlier tokens changes when new frames arrive; that is
/// what the reference's prefix transcript does.
#[derive(Default)]
pub struct Stream {
    samples: Vec<f32>,
    adapter: Vec<f32>,
    frames: usize,
    valid: usize,
}

impl Stream {
    pub fn new() -> Stream {
        Stream::default()
    }

    /// Adds a chunk and returns the greedy tokens for everything pushed so
    /// far (`max_new` caps the generated tokens, start token included).
    pub fn push(&mut self, chunk: &[f32], model: &Moonshine, max_new: usize, pool: Option<&ThreadPool>) -> Vec<usize> {
        self.samples.extend_from_slice(chunk);
        self.advance(model, pool);
        if self.valid == 0 {
            return Vec::new();
        }
        model.transcribe_adapter(&self.adapter, self.valid, max_new, pool)
    }

    fn advance(&mut self, model: &Moonshine, pool: Option<&ThreadPool>) {
        let total = model.encoder_frames(self.samples.len());
        if total == 0 {
            return;
        }
        let (left, right) = model.window_context();
        // Frames from `need_from` on change when audio is added (their right
        // window was truncated or touched a padding frame); the window starts
        // `left` frames earlier so the kept rows have their full left context.
        // The previous prefix's *valid* frames are the stable ones: a frame
        // whose window reached a partial frame changes when that frame fills.
        // Two more frames: the conv masks keep a frame whose window includes
        // a trailing partial input frame, but its value changes when that
        // frame fills, so it is not final yet.
        let need_from = self.valid.saturating_sub(right + 2);
        let start = need_from.saturating_sub(left);
        let start_sample = start * 4 * model.frame_len;
        let (win, win_valid) = model.encode_from(&self.samples[start_sample..], start, pool, &mut |_, _| {});
        let dim = model.dim;
        let win_frames = win.len() / dim;
        assert_eq!(start + win_frames, total, "window frames");
        let discard = if start == 0 { 0 } else { left.min(win_frames) };
        let from = start + discard;
        self.adapter.resize(total * dim, 0.0);
        self.adapter[from * dim..].copy_from_slice(&win[discard * dim..]);
        self.frames = total;
        self.valid = start + win_valid;
    }

    /// Everything pushed so far.
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// The adapter of the prefix, `[frames][dim]`.
    pub fn adapter(&self) -> &[f32] {
        &self.adapter
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn valid(&self) -> usize {
        self.valid
    }

    /// Drops the audio, for a new utterance.
    pub fn reset(&mut self) {
        self.samples.clear();
        self.adapter.clear();
        self.frames = 0;
        self.valid = 0;
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(v, &y)| *v += y);
}

fn residual(x: &mut [f32], y: &[f32], b: &[f32]) {
    if b.is_empty() {
        x.iter_mut().zip(y).for_each(|(v, &y)| *v += y);
    } else {
        for ((v, &y), &b) in x.iter_mut().zip(y).zip(b) {
            *v += y + b;
        }
    }
}

fn bias_gelu(x: &mut [f32], b: &[f32]) {
    x.iter_mut().zip(b).for_each(|(v, &b)| *v = gelu_erf(*v + b));
}

/// LayerNorm without a bias, scaled by `gamma + 1` (the encoder's norm).
fn ln_unit(out: &mut [f32], x: &[f32], gamma: &[f32], eps: f32) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / n;
    let (mean, inv) = (mean as f32, (1.0 / (var + eps as f64).sqrt()) as f32);
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(gamma) {
        *o = (v - mean) * inv * (g + 1.0);
    }
}

/// LayerNorm with a learned scale and no bias (the decoder's norms).
fn ln_weight(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / n;
    let (mean, inv) = (mean as f32, (1.0 / (var + eps as f64).sqrt()) as f32);
    for ((o, &v), &w) in out.iter_mut().zip(x).zip(w) {
        *o = (v - mean) * inv * w;
    }
}

/// The decoder's self-attention RoPE: the first `rot` elements of each head,
/// adjacent pairs, at `pos`.
fn rope_partial(x: &mut [f32], pos: usize, heads: usize, hd: usize, rot: usize, theta: f32) {
    for h in 0..heads {
        k::rope_adjacent(&mut x[h * hd..h * hd + rot], pos, rot, theta);
    }
}

/// Row `t` of a kernel-5 causal convolution's input windows: channel `c`
/// and tap `k` at input position `first + k`, zero outside.
fn window5(row: &mut [f32], x: &[f32], channels: usize, len: usize, first: isize) {
    for tap in 0..5 {
        let p = first + tap as isize;
        let src = (p >= 0 && (p as usize) < len).then(|| &x[p as usize * channels..(p as usize + 1) * channels]);
        for c in 0..channels {
            row[c * 5 + tap] = src.map_or(0.0, |s| s[c]);
        }
    }
}

/// One causal k5/stride-2 convolution with bias (and SiLU when `act`):
/// returns the output length, the output and its mask (an output is masked,
/// and zero, where every input frame in its window was padding).
#[allow(clippy::too_many_arguments)]
fn conv(
    pool: Option<&ThreadPool>,
    x: &[f32],
    frames: usize,
    valid: &[bool],
    w: &Weight,
    b: &[f32],
    channels: usize,
    act: bool,
) -> (usize, Vec<f32>, Vec<bool>) {
    let out_frames = (frames.saturating_sub(1)) / 2 + 1;
    let mut cols = vec![0f32; out_frames * channels * 5];
    par_chunks_mut(pool, &mut cols, channels * 5, &|t, row| window5(row, x, channels, frames, 2 * t as isize - 4));
    let out_dim = b.len();
    let mut out = vec![0f32; out_frames * out_dim];
    k::linear_batch_on(pool, &mut out, &cols, w, out_frames);
    let mut mask = vec![false; out_frames];
    for (t, m) in mask.iter_mut().enumerate() {
        let lo = (2 * t as isize - 4).max(0) as usize;
        let hi = ((2 * t as isize) as usize).min(frames - 1);
        *m = valid.get(lo..=hi).is_some_and(|s| s.iter().any(|&v| v));
    }
    par_chunks_mut(pool, &mut out, out_dim, &|t, row| {
        if !mask[t] {
            row.fill(0.0);
            return;
        }
        for (v, &b) in row.iter_mut().zip(b) {
            *v += b;
            if act {
                *v = silu(*v);
            }
        }
    });
    (out_frames, out, mask)
}

/// The encoder's per-layer sliding-window attention. Query `q` sees the
/// valid keys with `q − kv` in `0..left` or `−(right−1)..0`; a key list per
/// query is handed to the engine's attention kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn window_attention(
    pool: Option<&ThreadPool>,
    out: &mut [f32],
    q: &[f32],
    kk: &[f32],
    v: &[f32],
    n: usize,
    heads: usize,
    hd: usize,
    (left, right): (usize, usize),
    valid: &[bool],
) {
    let dim = heads * hd;
    let maxwin = (left + right).max(1);
    par_chunks_mut(pool, out, dim, &|qi, row| {
        let lo = qi.saturating_sub(left.saturating_sub(1));
        let hi = (qi + right.saturating_sub(1)).min(n - 1);
        let mut idx = Vec::with_capacity(maxwin);
        for j in lo..=hi {
            if valid[j] {
                idx.push(j);
            }
        }
        if idx.is_empty() {
            row.fill(0.0);
            return;
        }
        let mut scores = vec![0f32; idx.len()];
        for h in 0..heads {
            let keys = |t: usize| &kk[idx[t] * dim + h * hd..][..hd];
            let values = |t: usize| &v[idx[t] * dim + h * hd..][..hd];
            k::attention_head(&mut row[h * hd..(h + 1) * hd], &q[qi * dim + h * hd..][..hd], keys, values, idx.len() - 1, &mut scores);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{golden, host_golden, max_errors};

    fn get(st: &SafeTensors, name: &str) -> Option<(Vec<usize>, Vec<f32>)> {
        let v = st.get(name)?;
        let mut out = vec![0.0; v.numel()];
        v.to_f32(&mut out);
        Some((v.shape.to_vec(), out))
    }

    fn pool() -> ThreadPool {
        ThreadPool::new(&(0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect::<Vec<_>>()).unwrap()
    }

    /// The checkpoint and its reduced dump: tiny in `testdata/`, small
    /// host-only (the phone skips it).
    fn model_dir(name: &str) -> Option<std::path::PathBuf> {
        if name == "tiny" { golden("models/moonshine-streaming-tiny") } else { host_golden("moonshine-streaming-small") }
    }

    fn reference(name: &str, file: &str) -> Option<std::path::PathBuf> {
        if name == "tiny" { golden(&format!("moonshine-streaming-tiny/{file}")) } else { host_golden(&format!("moonshine-streaming-small/{file}")) }
    }

    fn model(name: &str) -> Option<(Moonshine, SafeTensors, std::path::PathBuf)> {
        let dir = model_dir(name)?;
        let refp = reference(name, "ref.safetensors")?;
        Some((Moonshine::load(&dir).unwrap(), SafeTensors::open(refp).unwrap(), dir))
    }

    fn check_model(name: &str) {
        let Some((m, st, _)) = model(name) else { return };
        let pool = pool();
        let mut speech = 0;
        for i in 0.. {
            let Some((_, samples)) = get(&st, &format!("clip{i}.samples")) else { break };
            let mut taps = Vec::new();
            let (_, valid) = m.encode_traced(&samples, Some(&pool), &mut |name, x| taps.push((name.to_string(), x.to_vec())));
            let mut worst_enc = 0f32;
            for (name, x) in &taps {
                let (_, want) = get(&st, &format!("clip{i}.{name}")).unwrap();
                let (_, rel) = max_errors(x, &want);
                assert!(rel < 1e-3, "clip {i} {name}: relative error {rel:.2e}");
                worst_enc = worst_enc.max(rel);
            }
            let adapter = taps.iter().find(|(n, _)| n == "adapter").unwrap().1.clone();
            let (_, ids) = get(&st, &format!("clip{i}.ids")).unwrap();
            let ids: Vec<usize> = ids.iter().map(|&x| x as usize).collect();
            let (_, want_logits) = get(&st, &format!("clip{i}.logits")).unwrap();
            let mut s = m.decoder(&adapter, valid, Some(&pool));
            let mut worst_logit = 0f32;
            for (pos, &id) in ids[..ids.len() - 1].iter().enumerate() {
                let mut dtaps = Vec::new();
                let logits = m.step_traced(&mut s, id, Some(&pool), &mut |name, x| dtaps.push((name.to_string(), x.to_vec())));
                for (name, x) in &dtaps {
                    // transformers records the last block after the final
                    // norm, and keeps no separate `dec_out`.
                    let key = if name == "dec_out" { format!("dec{}", m.decoder.len() - 1) } else { name.clone() };
                    let (_, want) = get(&st, &format!("clip{i}.{key}")).unwrap();
                    let (_, rel) = max_errors(x, &want[pos * m.dim..(pos + 1) * m.dim]);
                    assert!(rel < 1e-3, "clip {i} pos {pos} {name}: relative error {rel:.2e}");
                }
                let (_, rel) = max_errors(&logits, &want_logits[pos * m.vocab..(pos + 1) * m.vocab]);
                assert!(rel < 1e-3, "clip {i} pos {pos}: logits relative error {rel:.2e}");
                worst_logit = worst_logit.max(rel);
            }
            let got = m.transcribe(&samples, 64, Some(&pool));
            assert_eq!(got, ids, "clip {i}: greedy tokens");
            eprintln!("moonshine-{name} clip {i}: {} tokens, encoder {worst_enc:.2e}, logits {worst_logit:.2e}", ids.len());
            speech += 1;
        }
        assert!(speech > 0);
    }

    #[test]
    fn moonshine_tiny_matches_transformers() {
        check_model("tiny");
    }

    #[test]
    fn moonshine_small_matches_transformers() {
        check_model("small");
    }

    /// The 1/2/4/8 s prefixes, and the same through [`Stream`] in one-second
    /// pushes: each prefix is the model run on exactly that much audio.
    fn check_prefixes(name: &str) {
        let Some((m, st, _)) = model(name) else { return };
        let Some(tj) = reference(name, "transcripts.json") else { return };
        let j = Json::parse(&std::fs::read_to_string(tj).unwrap()).unwrap();
        let pool = pool();
        let mut n = 0;
        for (i, clip) in j.as_array().unwrap().iter().enumerate() {
            let (_, samples) = get(&st, &format!("clip{i}.samples")).unwrap();
            let Some(prefixes) = clip.get("prefixes").and_then(Json::as_array) else { continue };
            let mut stream = Stream::new();
            let mut at = 0;
            for p in prefixes {
                let secs = p.get("seconds").and_then(Json::as_usize).unwrap();
                let want: Vec<usize> = p.get("ids").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_usize).collect();
                let got = m.transcribe(&samples[..secs * m.sample_rate], 64, Some(&pool));
                assert_eq!(got, want, "clip {i} prefix {secs}s");
                while at < secs {
                    let to = (at + 1) * m.sample_rate;
                    let got = stream.push(&samples[at * m.sample_rate..to], &m, 64, Some(&pool));
                    if at + 1 == secs {
                        assert_eq!(got, want, "clip {i} stream at {secs}s");
                    }
                    at += 1;
                }
                // The windowed encoder keeps exactly the full prefix's
                // adapter (up to the kernels' rounding).
                let (full, full_valid) = m.encode(&samples[..secs * m.sample_rate], Some(&pool));
                assert_eq!((stream.frames(), stream.valid()), (full.len() / m.dim, full_valid), "clip {i} stream {secs}s shape");
                let (_, rel) = max_errors(stream.adapter(), &full);
                assert!(rel < 1e-6, "clip {i} stream {secs}s adapter: relative error {rel:.2e}");
                n += 1;
            }
            // A length that is not a whole number of frames, pushed in
            // chunks that are not either: the partial frame is masked.
            if let Some(odd) = clip.get("odd") {
                let len = odd.get("samples").and_then(Json::as_usize).unwrap();
                let want: Vec<usize> = odd.get("ids").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_usize).collect();
                assert_ne!(len % m.frame_len, 0);
                assert_eq!(m.transcribe(&samples[..len], 64, Some(&pool)), want, "clip {i} odd length");
                let mut stream = Stream::new();
                let mut got = Vec::new();
                for c in samples[..len].chunks(4099) {
                    got = stream.push(c, &m, 64, Some(&pool));
                }
                assert_eq!(got, want, "clip {i} odd length, streamed");
                let (full, _) = m.encode(&samples[..len], Some(&pool));
                let (_, rel) = max_errors(stream.adapter(), &full);
                assert!(rel < 1e-6, "clip {i} odd length adapter: relative error {rel:.2e}");
                n += 1;
            }
        }
        assert!(n > 0);
    }

    /// More than 4096 frontend frames but fewer than the adapter's 4096
    /// encoder frames: the bound is on encoder frames, not frontend ones.
    #[test]
    fn moonshine_accepts_a_clip_over_20_seconds() {
        let Some((m, _, _)) = model("tiny") else { return };
        let samples = vec![0f32; 25 * 16000];
        let (adapter, valid) = m.encode(&samples, None);
        assert_eq!(adapter.len() / m.dim, m.encoder_frames(samples.len()));
        assert!(valid > 0);
    }

    #[test]
    fn moonshine_tiny_prefixes_match_transformers() {
        check_prefixes("tiny");
    }

    #[test]
    fn moonshine_small_prefixes_match_transformers() {
        check_prefixes("small");
    }
}
