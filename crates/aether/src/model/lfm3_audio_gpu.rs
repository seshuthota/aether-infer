//! LFM3-Audio's audio encoder on the GPU (plans/multimodal-devices.md, M2):
//! [`AudioEncoder`]'s 17 LFM2 blocks, its final norm and the projector, with
//! every matrix product in int8 (`quant_x` + `qx_gemm_q8`, as
//! [`crate::model::vision_lfm3::gpu`]) and the rest in small shaders:
//!
//! - `vis_qk.comp`: RMSNorm of each query and key head, then RoPE in the
//!   rotate-half layout (here a 1D table over the rows' positions);
//! - `vis_attention.comp` with a window: causal attention over the last 32
//!   rows;
//! - `causal_conv.comp`: the conv operator's `C · conv(B · x)`, causal over
//!   time, zero before the clip;
//! - `rmsnorm`, `layernorm` and `bias_act` (bias, GELU erf): the final norm
//!   and the projector.
//!
//! The downsampler (three small 3 × 3 convolutions and `pre_encode.out`)
//! runs on the CPU and its rows go up once. Each block is one submission.
//! The buffers hold `cap` rows; a longer clip makes them again (the
//! matrices stay).

use super::{AudioEncoder, PROJ_EPS};
use crate::kernels::vulkan::{Bound, Buffer, Gpu, Kernel, Recorder, groups_for};
use crate::model::lfm_stack::{Mask, Operator};
use crate::model::vision_lfm3::gpu::{Product, push};
use crate::pool::ThreadPool;

type Result<T> = std::result::Result<T, String>;

/// Rows the buffers are first made for: 60 s of audio (one row per 80 ms).
const FIRST_CAP: usize = 750;

enum OpGpu {
    Attention { qkv: Product, qk: Bound, att: Bound, out: Product },
    Conv { in_proj: Product, conv: Bound, out: Product },
}

struct BlockGpu {
    norm1: Bound,
    norm2: Bound,
    op: OpGpu,
    gate_up: Product,
    down: Product,
}

/// What depends on the row capacity: the activations and every binding.
struct Rows {
    cap: usize,
    x: Buffer,
    h: Buffer,
    rot: Buffer,
    out: Buffer,
    blocks: Vec<BlockGpu>,
    q_h: Bound,
    q_att: Bound,
    q_glu: Bound,
    q_mid: Bound,
    final_norm: Bound,
    proj_norm: Bound,
    proj1: Product,
    proj1_bias: Bound,
    proj2: Product,
    proj2_bias: Bound,
    _bufs: Vec<Buffer>,
    _kernels: Vec<Kernel>,
}

/// The kernels and the small weights, made once.
struct Shared {
    rms: Kernel,
    quant: Kernel,
    quant_glu: Kernel,
    qk: Kernel,
    att: Kernel,
    conv: Kernel,
    ln: Kernel,
    bias: Kernel,
    gelu: Kernel,
    /// Per block: ln1, ln2, then q_norm, k_norm or the conv kernel.
    small: Vec<Vec<Buffer>>,
    post_ln: Buffer,
    proj_ln: [Buffer; 2],
    proj_b: [Buffer; 2],
}

/// LFM3-Audio's encoder (after the downsampler) on the GPU.
pub(crate) struct AudioGpu {
    dim: usize,
    heads: usize,
    kv_heads: usize,
    hs: usize,
    ffn: usize,
    eps: f32,
    window: usize,
    lm_dim: usize,
    inv_freq: Vec<f32>,
    shared: Shared,
    rows: Option<Rows>,
}

impl AudioGpu {
    /// Checks that `enc` fits the shaders and makes the kernels; the
    /// matrices go up with the first clip. Needs int8 dot products.
    pub(crate) fn new(gpu: &Gpu, enc: &AudioEncoder) -> Result<AudioGpu> {
        if !gpu.info.int_dot {
            return Err("the GPU audio encoder needs int8 dot products (VK_KHR_shader_integer_dot_product)".into());
        }
        let s = &enc.stack.shape;
        let Mask::Causal { window } = s.mask else { return Err("the audio encoder's attention is causal".into()) };
        let hs = s.head_dim;
        let blocks_fit = enc.stack.blocks.iter().all(|b| match &b.op {
            Operator::Attention { gate, .. } => gate.is_none(),
            Operator::Conv { .. } => true,
        });
        if !hs.is_multiple_of(32)
            || hs > 128
            || s.rope_pairs != hs / 2
            || !s.dim.is_multiple_of(32)
            || !s.ffn.is_multiple_of(32)
            || !enc.lm_dim.is_multiple_of(32)
            || s.sandwich
            || !blocks_fit
            || window == 0
        {
            return Err(format!("head size {hs}, width {}, FFN {}: not a shape the GPU audio encoder takes", s.dim, s.ffn));
        }
        let f32buf = |data: &[f32]| -> Result<Buffer> {
            let mut b = gpu.buffer(data.len().max(1) * 4)?;
            b.as_mut_slice::<f32>()[..data.len()].copy_from_slice(data);
            Ok(b)
        };
        let small = enc
            .stack
            .blocks
            .iter()
            .map(|b| -> Result<Vec<Buffer>> {
                let mut v = vec![f32buf(&b.op_norm)?, f32buf(&b.ffn_norm)?];
                match &b.op {
                    Operator::Attention { q_norm, k_norm, .. } => v.extend([f32buf(q_norm)?, f32buf(k_norm)?]),
                    Operator::Conv { kernel, .. } => v.push(f32buf(kernel)?),
                }
                Ok(v)
            })
            .collect::<Result<Vec<_>>>()?;
        let post_ln = f32buf(enc.stack.final_norm.as_ref().ok_or("the audio encoder has a final norm")?)?;
        let shared = Shared {
            rms: Kernel::new(gpu, crate::spirv!("rmsnorm"), 3, 12)?,
            quant: gpu.quant_xp_kernel(false)?,
            quant_glu: gpu.quant_xp_kernel(true)?,
            qk: Kernel::new(gpu, crate::spirv!("vis_qk"), 4, 16)?,
            att: Kernel::with_spec(gpu, crate::spirv!("vis_attention"), 2, 32, &[hs as u32])?,
            conv: Kernel::new(gpu, crate::spirv!("causal_conv"), 3, 12)?,
            ln: Kernel::new(gpu, crate::spirv!("layernorm"), 4, 8)?,
            bias: Kernel::with_spec(gpu, crate::spirv!("bias_act"), 2, 8, &[0])?,
            gelu: Kernel::with_spec(gpu, crate::spirv!("bias_act"), 2, 8, &[1])?,
            small,
            post_ln,
            proj_ln: [f32buf(&enc.proj_norm.0)?, f32buf(&enc.proj_norm.1)?],
            proj_b: [f32buf(&enc.proj1.b)?, f32buf(&enc.proj2.b)?],
        };
        Ok(AudioGpu {
            dim: s.dim,
            heads: s.heads,
            kv_heads: s.kv_heads,
            hs,
            ffn: s.ffn,
            eps: s.eps,
            window,
            lm_dim: enc.lm_dim,
            inv_freq: (0..s.rope_pairs).map(|j| 1.0 / s.theta.powf((2 * j) as f32 / hs as f32)).collect(),
            shared,
            rows: None,
        })
    }

    /// The buffers and bindings for `cap` rows, with `enc`'s matrices.
    fn make_rows(&self, gpu: &Gpu, enc: &AudioEncoder, cap: usize) -> Result<Rows> {
        let (dim, ffn, lm) = (self.dim, self.ffn, self.lm_dim);
        let kvd = self.kv_heads * self.hs;
        let wide = (dim + 2 * kvd).max(3 * dim).max(2 * ffn);
        let zeros = |floats: usize| -> Result<Buffer> {
            let mut b = gpu.buffer(floats.max(1) * 4)?;
            b.as_mut_slice::<f32>().fill(0.0);
            Ok(b)
        };
        let x = zeros(cap * dim)?;
        let h = zeros(cap * dim)?;
        let att = zeros(cap * dim)?;
        let big = zeros(cap * wide)?;
        let mid = zeros(cap * lm)?;
        let out = zeros(cap * lm)?;
        let xq = zeros(Gpu::f16t_pad(cap) * dim.max(ffn).max(lm).div_ceil(32) * 12)?;
        let rot = zeros(cap * self.hs)?;
        let sh = &self.shared;
        let mut kernels = Vec::new();
        let blocks = enc
            .stack
            .blocks
            .iter()
            .zip(&sh.small)
            .enumerate()
            .map(|(l, (b, small))| -> Result<BlockGpu> {
                let what = |s: &str| format!("a.blk.{l}.{s}");
                let norm1 = sh.rms.bind(gpu, &[&x, &small[0], &h])?;
                let norm2 = sh.rms.bind(gpu, &[&x, &small[1], &h])?;
                let op = match &b.op {
                    Operator::Attention { q, k, v, out: o, .. } => OpGpu::Attention {
                        qkv: Product::new(gpu, &[(q, dim), (k, kvd), (v, kvd)], &xq, &big, false, &mut kernels, &what("attn_qkv"))?,
                        qk: sh.qk.bind(gpu, &[&big, &small[2], &small[3], &rot])?,
                        att: sh.att.bind(gpu, &[&big, &att])?,
                        out: Product::new(gpu, &[(o, dim)], &xq, &x, true, &mut kernels, &what("attn_out"))?,
                    },
                    Operator::Conv { in_proj, out: o, .. } => OpGpu::Conv {
                        in_proj: Product::new(gpu, &[(in_proj, 3 * dim)], &xq, &big, false, &mut kernels, &what("conv_in"))?,
                        conv: sh.conv.bind(gpu, &[&big, &att, &small[2]])?,
                        out: Product::new(gpu, &[(o, dim)], &xq, &x, true, &mut kernels, &what("conv_out"))?,
                    },
                };
                let gate_up = Product::new(gpu, &[(&b.w1, ffn), (&b.w3, ffn)], &xq, &big, false, &mut kernels, &what("ffn_gate_up"))?;
                let down = Product::new(gpu, &[(&b.w2, dim)], &xq, &x, true, &mut kernels, &what("ffn_down"))?;
                Ok(BlockGpu { norm1, norm2, op, gate_up, down })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Rows {
            cap,
            final_norm: sh.rms.bind(gpu, &[&x, &sh.post_ln, &h])?,
            proj_norm: sh.ln.bind(gpu, &[&h, &sh.proj_ln[0], &sh.proj_ln[1], &att])?,
            proj1: Product::new(gpu, &[(&enc.proj1.w, lm)], &xq, &mid, false, &mut kernels, "mm.a.mlp.1")?,
            proj1_bias: sh.gelu.bind(gpu, &[&mid, &sh.proj_b[0]])?,
            proj2: Product::new(gpu, &[(&enc.proj2.w, lm)], &xq, &out, false, &mut kernels, "mm.a.mlp.3")?,
            proj2_bias: sh.bias.bind(gpu, &[&out, &sh.proj_b[1]])?,
            q_h: sh.quant.bind(gpu, &[&h, &xq])?,
            q_att: sh.quant.bind(gpu, &[&att, &xq])?,
            q_glu: sh.quant_glu.bind(gpu, &[&big, &xq])?,
            q_mid: sh.quant.bind(gpu, &[&mid, &xq])?,
            x,
            h,
            rot,
            out,
            blocks,
            _bufs: vec![att, big, mid, xq],
            _kernels: kernels,
        })
    }

    /// [`AudioEncoder::encode`] of one clip's features (the LM rows,
    /// `[tokens, lm_dim]`): the downsampler on the CPU (`pool`), the rest on
    /// the GPU.
    pub(crate) fn encode(&mut self, gpu: &Gpu, enc: &AudioEncoder, features: &[f32], pool: Option<&ThreadPool>) -> Result<Vec<f32>> {
        self.encode_traced(gpu, enc, features, pool, &mut |_, _| {})
    }

    /// [`AudioGpu::encode`], showing `tap` what [`AudioEncoder::encode`]'s
    /// tap sees: `down`, `blk{l}`, `out` and `proj`.
    pub(crate) fn encode_traced(
        &mut self,
        gpu: &Gpu,
        enc: &AudioEncoder,
        features: &[f32],
        pool: Option<&ThreadPool>,
        tap: &mut dyn FnMut(&str, &[f32]),
    ) -> Result<Vec<f32>> {
        let down = enc.downsample(features, pool);
        let (dim, hs, lm) = (self.dim, self.hs, self.lm_dim);
        let n = down.len() / dim;
        if n == 0 {
            return Ok(Vec::new());
        }
        tap("down", &down);
        if self.rows.as_ref().is_none_or(|r| r.cap < n) {
            // Drop the old bindings before making the new ones.
            self.rows = None;
            let cap = n.max(FIRST_CAP).next_multiple_of(128);
            self.rows = Some(self.make_rows(gpu, enc, cap)?);
        }
        let r = self.rows.as_mut().expect("made above");
        r.x.as_mut_slice::<f32>()[..n * dim].copy_from_slice(&down);
        {
            let rot = r.rot.as_mut_slice::<f32>();
            let pairs = hs / 2;
            for t in 0..n {
                for (j, &f) in self.inv_freq.iter().enumerate() {
                    let (s, c) = (t as f32 * f).sin_cos();
                    rot[2 * (t * pairs + j)] = s;
                    rot[2 * (t * pairs + j) + 1] = c;
                }
            }
        }
        let (nt, nb, fb) = (n as u32, (dim / 32) as u32, (self.ffn / 32) as u32);
        let eps = self.eps.to_bits();
        let (qd, kvd) = (self.heads * hs, self.kv_heads * hs);
        let quant = |rec: &mut Recorder, b: &Bound, nb: u32, tokens: usize| {
            rec.dispatch(b, &push(&[nb, tokens as u32]), groups_for(tokens * nb as usize, 64));
            rec.barrier();
        };
        for (l, b) in r.blocks.iter().enumerate() {
            let c = gpu.record(|rec| {
                rec.dispatch(&b.norm1, &push(&[dim as u32, eps, 0]), [nt, 1, 1]);
                rec.barrier();
                quant(rec, &r.q_h, nb, n);
                match &b.op {
                    OpGpu::Attention { qkv, qk, att, out } => {
                        qkv.record(rec, n);
                        rec.barrier();
                        let stride = (qd + 2 * kvd) as u32;
                        rec.dispatch(qk, &push(&[hs as u32, self.heads as u32, stride, eps]), [nt, (self.heads + self.kv_heads) as u32, 1]);
                        rec.barrier();
                        rec.dispatch(
                            att,
                            &push(&[nt, self.heads as u32, self.kv_heads as u32, stride, qd as u32, (qd + kvd) as u32, qd as u32, self.window as u32]),
                            [n.div_ceil(16) as u32, self.heads as u32, 1],
                        );
                        rec.barrier();
                        quant(rec, &r.q_att, (qd / 32) as u32, n);
                        out.record(rec, n);
                    }
                    OpGpu::Conv { in_proj, conv, out } => {
                        in_proj.record(rec, n);
                        rec.barrier();
                        let width = match &enc.stack.blocks[l].op {
                            Operator::Conv { width, .. } => *width,
                            Operator::Attention { .. } => unreachable!("a conv block"),
                        };
                        rec.dispatch(conv, &push(&[nt, dim as u32, width as u32]), groups_for(n * dim, 256));
                        rec.barrier();
                        quant(rec, &r.q_att, nb, n);
                        out.record(rec, n);
                    }
                }
                rec.barrier();
                rec.dispatch(&b.norm2, &push(&[dim as u32, eps, 0]), [nt, 1, 1]);
                rec.barrier();
                quant(rec, &r.q_h, nb, n);
                b.gate_up.record(rec, n);
                rec.barrier();
                quant(rec, &r.q_glu, fb, n);
                b.down.record(rec, n);
                rec.barrier();
            })?;
            gpu.submit(&c, false)?;
            tap(&format!("blk{l}"), &r.x.as_slice::<f32>()[..n * dim]);
        }
        let c = gpu.record(|rec| {
            rec.dispatch(&r.final_norm, &push(&[dim as u32, eps, 0]), [nt, 1, 1]);
            rec.barrier();
            rec.dispatch(&r.proj_norm, &push(&[dim as u32, PROJ_EPS.to_bits()]), [nt, 1, 1]);
            rec.barrier();
            quant(rec, &r.q_att, nb, n);
            r.proj1.record(rec, n);
            rec.barrier();
            rec.dispatch(&r.proj1_bias, &push(&[(n * lm) as u32, lm as u32]), groups_for(n * lm, 256));
            rec.barrier();
            quant(rec, &r.q_mid, (lm / 32) as u32, n);
            r.proj2.record(rec, n);
            rec.barrier();
            rec.dispatch(&r.proj2_bias, &push(&[(n * lm) as u32, lm as u32]), groups_for(n * lm, 256));
        })?;
        gpu.submit(&c, false)?;
        tap("out", &r.h.as_slice::<f32>()[..n * dim]);
        let rows = r.out.as_slice::<f32>()[..n * lm].to_vec();
        tap("proj", &rows);
        Ok(rows)
    }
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

    /// Largest difference relative to the reference's largest magnitude.
    fn rel(ours: &[f32], want: &[f32]) -> f32 {
        assert_eq!(ours.len(), want.len());
        let scale = want.iter().fold(0f32, |m, x| m.max(x.abs()));
        ours.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale
    }

    /// M2: the GPU encoder (Q8_0 mmproj, 8-bit activations) against
    /// transformers on the four ASR clips, every block, the final norm and
    /// the projector, beside the CPU encoder on the same file.
    #[test]
    fn lfm3_audio_encoder_gpu_matches_transformers() {
        let (Some(p), Some(mm)) = (golden("lfm3-audio/asr.safetensors"), host_golden("lfm3-audio/gguf/mmproj-LFM3-Audio-2B-Q8_0.gguf")) else { return };
        let Ok(gpu) = Gpu::new() else { return };
        let st = SafeTensors::open(p).unwrap();
        let enc = AudioEncoder::open(&mm).unwrap();
        let mut ag = AudioGpu::new(&gpu, &enc).unwrap();
        let pool = ThreadPool::new(&(0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect::<Vec<_>>()).unwrap();
        let mel = LogMel::lfm3_audio();
        let key = |i: usize, name: &str| match name {
            "out" => format!("clip{i}.enc_out"),
            n if n.starts_with("blk") => format!("clip{i}.enc{}", &n[3..]),
            n => format!("clip{i}.{n}"),
        };
        for i in 0..4 {
            let samples = get(&st, &format!("clip{i}.samples"));
            let feats = mel.features_clip(&samples, Some(&pool));
            let t0 = std::time::Instant::now();
            let mut cpu_taps = Vec::new();
            let cpu = enc.encode(&feats, Some(&pool), &mut |name, x| cpu_taps.push((name.to_string(), rel(x, &get(&st, &key(i, name))))));
            let t1 = std::time::Instant::now();
            let mut taps = Vec::new();
            let ours =
                ag.encode_traced(&gpu, &enc, &feats, Some(&pool), &mut |name, x| taps.push((name.to_string(), rel(x, &get(&st, &key(i, name)))))).unwrap();
            let t2 = std::time::Instant::now();
            let _ = std::hint::black_box(enc.downsample(&feats, Some(&pool)));
            let down_ms = t2.elapsed().as_secs_f64() * 1e3;
            let want = get(&st, &format!("clip{i}.proj"));
            let (gpu_proj, cpu_proj) = (rel(&ours, &want), rel(&cpu, &want));
            let worst = |t: &[(String, f32)]| t.iter().fold(0f32, |m, (_, e)| m.max(*e));
            println!(
                "clip {i}: {} rows; against transformers: GPU worst {:.2e}, projector {gpu_proj:.2e}; CPU worst {:.2e}, projector {cpu_proj:.2e}; CPU {:.0} ms, GPU {:.0} ms (of which the CPU's downsampler {down_ms:.0} ms)",
                ours.len() / enc.lm_dim,
                worst(&taps),
                worst(&cpu_taps),
                (t1 - t0).as_secs_f64() * 1e3,
                (t2 - t1).as_secs_f64() * 1e3
            );
            if i == 0 {
                println!("  GPU: {}", taps.iter().map(|(n, e)| format!("{n} {e:.1e}")).collect::<Vec<_>>().join(", "));
                println!("  CPU: {}", cpu_taps.iter().map(|(n, e)| format!("{n} {e:.1e}")).collect::<Vec<_>>().join(", "));
            }
            assert_eq!(taps.len(), cpu_taps.len(), "the same taps");
            assert_eq!(ours.len(), cpu.len());
            assert!(gpu_proj < 2.0 * cpu_proj.max(1e-2), "clip {i}: GPU projector {gpu_proj:.2e} against the CPU's {cpu_proj:.2e}");
        }
    }
}
