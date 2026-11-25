//! Whisper's encoder on the GPU (plans/multimodal-devices.md, M2): the
//! transformer blocks and the final LayerNorm over one 30 s window (1500
//! rows), with every matrix product in int8 (`quant_x` + `qx_gemm_q8`, as
//! [`crate::model::vision_lfm3::gpu`]). The checkpoint's f32 matrices go up
//! as Q8_0. The rest:
//!
//! - `layernorm.comp` before each half of a block and at the end;
//! - `bias_act.comp`: the q / v biases (one bias row over the stacked q, k,
//!   v, zero for k), the residual biases (on x, after the products' ACCUM),
//!   and the MLP's bias with GELU erf;
//! - `vis_attention.comp`, bidirectional, no rotation.
//!
//! The convolution stem ([`Whisper::embed`], about 3 % of the work) runs on
//! the CPU and its rows go up once. Each block is one submission.

use super::{EncoderLayer, Whisper};
use crate::Format;
use crate::aligned::AlignedBuf;
use crate::kernels::vulkan::{Bound, Buffer, Gpu, Kernel, Recorder, groups_for};
use crate::model::vision_lfm3::gpu::{Product, QxKernels, push};
use crate::pool::ThreadPool;
use crate::weight::Weight;

type Result<T> = std::result::Result<T, String>;

/// `w` as the GPU takes it: an f32 matrix (rows of `cols`) as Q8_0; `None`
/// for one already quantized (used as it is, or refused by `MatQT`).
fn gpu_weight(w: &Weight, cols: usize) -> Option<Weight> {
    let Weight::F32(f) = w else { return None };
    let mut b = AlignedBuf::zeros(f.len());
    b.as_mut_slice().copy_from_slice(f);
    Some(Weight::from(b).convert(cols, Format::Q8_0))
}

struct BlockGpu {
    norm1: Bound,
    qkv: Product,
    qkv_bias: Bound,
    att: Bound,
    out: Product,
    out_bias: Bound,
    norm2: Bound,
    up: Product,
    up_bias: Bound,
    down: Product,
    down_bias: Bound,
}

/// Whisper's encoder blocks on the GPU.
pub(crate) struct WhisperGpu {
    dim: usize,
    heads: usize,
    ffn: usize,
    n: usize,
    eps: f32,
    x: Buffer,
    h: Buffer,
    blocks: Vec<BlockGpu>,
    q_h: Bound,
    q_att: Bound,
    q_up: Bound,
    final_norm: Bound,
    _bufs: Vec<Buffer>,
    _kernels: Vec<Kernel>,
    _qx: QxKernels,
}

impl WhisperGpu {
    /// Uploads `w`'s encoder blocks (f32 matrices as Q8_0). Needs int8 dot
    /// products.
    pub(crate) fn new(gpu: &Gpu, w: &Whisper) -> Result<WhisperGpu> {
        if !gpu.info.int_dot {
            return Err("the GPU Whisper encoder needs int8 dot products (VK_KHR_shader_integer_dot_product)".into());
        }
        let (dim, n) = (w.dim, w.audio_ctx);
        let hs = w.head_size();
        let ffn = w.encoder.first().map_or(0, |l| l.mlp.up_b.len());
        if hs != 64 || !dim.is_multiple_of(32) || !ffn.is_multiple_of(32) {
            return Err(format!("head size {hs}, width {dim}, FFN {ffn}: the shaders take heads of 64 and whole 32-value pieces"));
        }
        let f32buf = |data: &[f32]| -> Result<Buffer> {
            let mut b = gpu.buffer(data.len().max(1) * 4)?;
            b.as_mut_slice::<f32>()[..data.len()].copy_from_slice(data);
            Ok(b)
        };
        let zeros = |floats: usize| -> Result<Buffer> {
            let mut b = gpu.buffer(floats.max(1) * 4)?;
            b.as_mut_slice::<f32>().fill(0.0);
            Ok(b)
        };
        let x = zeros(n * dim)?;
        let h = zeros(n * dim)?;
        let att = zeros(n * dim)?;
        let big = zeros(n * (3 * dim).max(ffn))?;
        let xq = zeros(Gpu::f16t_pad(n) * dim.max(ffn).div_ceil(32) * 12)?;
        let ln_k = Kernel::new(gpu, crate::spirv!("layernorm"), 4, 8)?;
        let quant = gpu.quant_xp_kernel(false)?;
        let att_k = Kernel::with_spec(gpu, crate::spirv!("vis_attention"), 2, 32, &[hs as u32])?;
        let bias_k = Kernel::with_spec(gpu, crate::spirv!("bias_act"), 2, 8, &[0])?;
        let gelu_k = Kernel::with_spec(gpu, crate::spirv!("bias_act"), 2, 8, &[1])?;
        let mut kernels = Vec::new();
        let mut qx = QxKernels::default();
        let mut small = Vec::new();
        let blocks = w
            .encoder
            .iter()
            .enumerate()
            .map(|(l, b): (usize, &EncoderLayer)| -> Result<BlockGpu> {
                let what = |s: &str| format!("encoder.layers.{l}.{s}");
                let a = &b.attn;
                let up = |m: &Weight, cols: usize| gpu_weight(m, cols);
                let (q, k, v, o, fc1, fc2) = (up(&a.q, dim), up(&a.k, dim), up(&a.v, dim), up(&a.o, dim), up(&b.mlp.up, dim), up(&b.mlp.down, ffn));
                let (q, k, v) = (q.as_ref().unwrap_or(&a.q), k.as_ref().unwrap_or(&a.k), v.as_ref().unwrap_or(&a.v));
                let (o, fc1, fc2) = (o.as_ref().unwrap_or(&a.o), fc1.as_ref().unwrap_or(&b.mlp.up), fc2.as_ref().unwrap_or(&b.mlp.down));
                let mut qkv_b = vec![0f32; 3 * dim];
                qkv_b[..dim].copy_from_slice(&a.q_b);
                qkv_b[2 * dim..].copy_from_slice(&a.v_b);
                let bufs = [
                    f32buf(&b.ln1.0)?,
                    f32buf(&b.ln1.1)?,
                    f32buf(&b.ln2.0)?,
                    f32buf(&b.ln2.1)?,
                    f32buf(&qkv_b)?,
                    f32buf(&a.o_b)?,
                    f32buf(&b.mlp.up_b)?,
                    f32buf(&b.mlp.down_b)?,
                ];
                let block = BlockGpu {
                    norm1: ln_k.bind(gpu, &[&x, &bufs[0], &bufs[1], &h])?,
                    qkv: Product::new(gpu, &[(q, dim), (k, dim), (v, dim)], &xq, &big, false, &mut qx, &what("self_attn.qkv"))?,
                    qkv_bias: bias_k.bind(gpu, &[&big, &bufs[4]])?,
                    att: att_k.bind(gpu, &[&big, &att])?,
                    out: Product::new(gpu, &[(o, dim)], &xq, &x, true, &mut qx, &what("self_attn.out_proj"))?,
                    out_bias: bias_k.bind(gpu, &[&x, &bufs[5]])?,
                    norm2: ln_k.bind(gpu, &[&x, &bufs[2], &bufs[3], &h])?,
                    up: Product::new(gpu, &[(fc1, ffn)], &xq, &big, false, &mut qx, &what("fc1"))?,
                    up_bias: gelu_k.bind(gpu, &[&big, &bufs[6]])?,
                    down: Product::new(gpu, &[(fc2, dim)], &xq, &x, true, &mut qx, &what("fc2"))?,
                    down_bias: bias_k.bind(gpu, &[&x, &bufs[7]])?,
                };
                small.extend(bufs);
                Ok(block)
            })
            .collect::<Result<Vec<_>>>()?;
        let (lw, lb) = (f32buf(&w.enc_ln.0)?, f32buf(&w.enc_ln.1)?);
        let final_norm = ln_k.bind(gpu, &[&x, &lw, &lb, &h])?;
        let q_h = quant.bind(gpu, &[&h, &xq])?;
        let q_att = quant.bind(gpu, &[&att, &xq])?;
        let q_up = quant.bind(gpu, &[&big, &xq])?;
        kernels.extend([ln_k, quant, att_k, bias_k, gelu_k]);
        small.extend([att, big, xq, lw, lb]);
        Ok(WhisperGpu { dim, heads: w.heads, ffn, n, eps: w.eps, x, h, blocks, q_h, q_att, q_up, final_norm, _bufs: small, _kernels: kernels, _qx: qx })
    }

    /// [`Whisper::encode`] of one window's features (`[audio_ctx][dim]`):
    /// the stem on the CPU (`pool`), the blocks on the GPU.
    pub(crate) fn encode(&mut self, gpu: &Gpu, w: &Whisper, features: &[f32], pool: Option<&ThreadPool>) -> Result<Vec<f32>> {
        self.encode_traced(gpu, w, features, pool, &mut |_, _| {})
    }

    /// [`WhisperGpu::encode`], showing `tap` what [`Whisper::encode_traced`]'s
    /// tap sees: `embed`, `enc{l}` and `enc_out`.
    pub(crate) fn encode_traced(
        &mut self,
        gpu: &Gpu,
        w: &Whisper,
        features: &[f32],
        pool: Option<&ThreadPool>,
        tap: &mut dyn FnMut(&str, &[f32]),
    ) -> Result<Vec<f32>> {
        let x = w.embed(features, pool);
        tap("embed", &x);
        let (dim, n, ffn) = (self.dim, self.n, self.ffn);
        self.x.as_mut_slice::<f32>()[..n * dim].copy_from_slice(&x);
        let (nt, nb) = (n as u32, (dim / 32) as u32);
        let eps = self.eps.to_bits();
        let quant = |r: &mut Recorder, b: &Bound, nb: u32| {
            r.dispatch(b, &push(&[nb, nt]), groups_for(n * nb as usize, 64));
            r.barrier();
        };
        let bias = |r: &mut Recorder, b: &Bound, width: usize| {
            r.dispatch(b, &push(&[(n * width) as u32, width as u32]), groups_for(n * width, 256));
            r.barrier();
        };
        for (l, b) in self.blocks.iter().enumerate() {
            let c = gpu.record(|r| {
                r.dispatch(&b.norm1, &push(&[dim as u32, eps]), [nt, 1, 1]);
                r.barrier();
                quant(r, &self.q_h, nb);
                b.qkv.record(r, n);
                r.barrier();
                bias(r, &b.qkv_bias, 3 * dim);
                let stride = (3 * dim) as u32;
                r.dispatch(
                    &b.att,
                    &push(&[nt, self.heads as u32, self.heads as u32, stride, dim as u32, (2 * dim) as u32, dim as u32, 0]),
                    [n.div_ceil(16) as u32, self.heads as u32, 1],
                );
                r.barrier();
                quant(r, &self.q_att, nb);
                b.out.record(r, n);
                r.barrier();
                bias(r, &b.out_bias, dim);
                r.dispatch(&b.norm2, &push(&[dim as u32, eps]), [nt, 1, 1]);
                r.barrier();
                quant(r, &self.q_h, nb);
                b.up.record(r, n);
                r.barrier();
                bias(r, &b.up_bias, ffn);
                quant(r, &self.q_up, (ffn / 32) as u32);
                b.down.record(r, n);
                r.barrier();
                bias(r, &b.down_bias, dim);
            })?;
            gpu.submit(&c, false)?;
            tap(&format!("enc{l}"), &self.x.as_slice::<f32>()[..n * dim]);
        }
        let c = gpu.record(|r| r.dispatch(&self.final_norm, &push(&[dim as u32, eps]), [nt, 1, 1]))?;
        gpu.submit(&c, false)?;
        let out = self.h.as_slice::<f32>()[..n * dim].to_vec();
        tap("enc_out", &out);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::super::Task;
    use super::super::tests::{features, get, model_dir, pool, reference};
    use super::*;
    use crate::format::safetensors::SafeTensors;
    use crate::model::vision_lfm3::gpu::tests::rms_rel;
    use crate::testutil::max_errors;

    /// M2: the GPU encoder (Q8_0 matrices, 8-bit activations) on every
    /// reference clip: the encoder's output against transformers', beside
    /// the CPU's (f32), and the greedy transcript decoded (on the CPU) from
    /// the GPU's output against the reference's tokens.
    fn check(model: &str) {
        let (Some(dir), Some(refp)) = (model_dir(model), reference(model, "ref.safetensors")) else { return };
        let Ok(gpu) = Gpu::new() else { return };
        let w = Whisper::load(dir).unwrap();
        let mut wg = WhisperGpu::new(&gpu, &w).unwrap();
        let st = SafeTensors::open(refp).unwrap();
        let pool = pool();
        let en = w.tokens.language("en").unwrap();
        let (mut same, mut speech, mut worst_rms) = (0, 0, 0f32);
        for i in 0.. {
            let Some(f) = features(&st, i) else { break };
            let t0 = std::time::Instant::now();
            let cpu = w.encode(&f, Some(&pool));
            let t1 = std::time::Instant::now();
            let mut taps = Vec::new();
            let ours = wg
                .encode_traced(&gpu, &w, &f, Some(&pool), &mut |name, x| {
                    if let Some((_, want)) = get(&st, &format!("clip{i}.{name}")) {
                        taps.push(format!("{name} {:.1e}", max_errors(x, &want).1));
                    }
                })
                .unwrap();
            if i == 0 {
                println!("  GPU: {}", taps.join(", "));
            }
            let t2 = std::time::Instant::now();
            let (_, want) = get(&st, &format!("clip{i}.enc_out")).unwrap();
            let (gpu_err, cpu_err) = (max_errors(&ours, &want).1, max_errors(&cpu, &want).1);
            let gpu_rms = rms_rel(&ours, &want);
            worst_rms = worst_rms.max(gpu_rms);
            let mut line = format!(
                "whisper-{model} clip {i}: encoder output against transformers: GPU {gpu_err:.2e} (RMS {gpu_rms:.2e}), CPU {cpu_err:.2e}; CPU {:.0} ms, GPU {:.0} ms",
                (t1 - t0).as_secs_f64() * 1e3,
                (t2 - t1).as_secs_f64() * 1e3
            );
            if let Some((_, ids)) = get(&st, &format!("clip{i}.ids")) {
                let ids: Vec<usize> = ids.iter().map(|&x| x as usize).collect();
                let prompt = w.prompt(en, Task::Transcribe, false);
                let (mut greedy, ended) = w.generate(&ours, &prompt, false, Some(&pool));
                greedy.splice(0..0, prompt);
                if ended {
                    greedy.push(w.tokens.eot);
                }
                speech += 1;
                let agree = greedy.iter().zip(&ids).take_while(|(a, b)| a == b).count();
                if greedy == ids {
                    same += 1;
                }
                line += &format!("; greedy tokens: {agree} of {} as the reference's", ids.len());
            }
            println!("{line}");
        }
        println!("whisper-{model}: {same} of {speech} transcripts as the reference's; encoder RMS error up to {worst_rms:.2e}");
        assert!(speech > 0 && same * 5 >= speech * 4, "whisper-{model}: {same} of {speech} transcripts the same");
        assert!(worst_rms < 0.1, "whisper-{model}: encoder RMS error {worst_rms:.2e}");
    }

    #[test]
    fn whisper_tiny_encoder_gpu_matches_transformers() {
        check("tiny");
    }

    #[test]
    fn whisper_base_encoder_gpu_matches_transformers() {
        check("base");
    }

    #[test]
    fn whisper_small_encoder_gpu_matches_transformers() {
        check("small");
    }
}
