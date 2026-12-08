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

use super::{AudioEncoder, DepthDecoder, PROJ_EPS};
use crate::kernels::vulkan::{Bound, Buffer, Gpu, Kernel, MatQT, Recorder, groups_for};
use crate::model::lfm_stack::{Mask, Operator};
use crate::model::vision_lfm3::gpu::{Product, QxKernels, push};
use crate::pool::ThreadPool;
use crate::weight::Weight;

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
    _qx: QxKernels,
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
        let mut qx = QxKernels::default();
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
                        qkv: Product::new(gpu, &[(q, dim), (k, kvd), (v, kvd)], &xq, &big, false, &mut qx, &what("attn_qkv"))?,
                        qk: sh.qk.bind(gpu, &[&big, &small[2], &small[3], &rot])?,
                        att: sh.att.bind(gpu, &[&big, &att])?,
                        out: Product::new(gpu, &[(o, dim)], &xq, &x, true, &mut qx, &what("attn_out"))?,
                    },
                    Operator::Conv { in_proj, out: o, .. } => OpGpu::Conv {
                        in_proj: Product::new(gpu, &[(in_proj, 3 * dim)], &xq, &big, false, &mut qx, &what("conv_in"))?,
                        conv: sh.conv.bind(gpu, &[&big, &att, &small[2]])?,
                        out: Product::new(gpu, &[(o, dim)], &xq, &x, true, &mut qx, &what("conv_out"))?,
                    },
                };
                let gate_up = Product::new(gpu, &[(&b.w1, ffn), (&b.w3, ffn)], &xq, &big, false, &mut qx, &what("ffn_gate_up"))?;
                let down = Product::new(gpu, &[(&b.w2, dim)], &xq, &x, true, &mut qx, &what("ffn_down"))?;
                Ok(BlockGpu { norm1, norm2, op, gate_up, down })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Rows {
            cap,
            final_norm: sh.rms.bind(gpu, &[&x, &sh.post_ln, &h])?,
            proj_norm: sh.ln.bind(gpu, &[&h, &sh.proj_ln[0], &sh.proj_ln[1], &att])?,
            proj1: Product::new(gpu, &[(&enc.proj1.w, lm)], &xq, &mid, false, &mut qx, "mm.a.mlp.1")?,
            proj1_bias: sh.gelu.bind(gpu, &[&mid, &sh.proj_b[0]])?,
            proj2: Product::new(gpu, &[(&enc.proj2.w, lm)], &xq, &out, false, &mut qx, "mm.a.mlp.3")?,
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
            _qx: qx,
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

/// One of the depth decoder's few-row int8 products: its Q8_0 matrix in [`MatQT`]'s transposed layout and the
/// kernel bound to each group of slots, the quantized input and its output. The encoder's [`Product`]
/// (`qx_gemm_q8`) takes 256 rows × 8 tokens a workgroup, which leaves the GPU nearly idle on 12 slots; the
/// transposed few-row kernel (`q8_0_gemv_t_q8`) reads each weight word once for the group's slots, [`depth_group`]
/// slots per dispatch.
struct Few {
    m: MatQT,
    /// Per group of slots: its first slot and the kernel bound to its views of the input and output.
    groups: Vec<(usize, Bound)>,
    /// The output row length (floats).
    ostride: usize,
    /// The rows a workgroup takes.
    wg: u32,
    /// The split of each row's pieces across workgroup rows, when the product has few rows ([`depth_kg`]).
    split: Option<Split>,
}

/// A [`Few`] product split along its pieces across `kg` workgroup rows: the partial sums go to `part`, and
/// `sum` (`split_sum.comp`) adds them into the product's output.
struct Split {
    kg: u32,
    _part: Buffer,
    sum: Bound,
}

/// What a [`Few`] pipeline is made for.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FewKey {
    accum: bool,
    /// Slots a dispatch.
    nt: usize,
    /// Splits a workgroup.
    ks: u32,
    /// Pieces of x staged together.
    bc: u32,
    /// Rows a workgroup.
    wg: u32,
}

/// The `q8_0_gemv_t_q8` pipelines for [`Few`], one per [`FewKey`], and `split_sum`'s (without and with
/// `ACCUM`).
#[derive(Default)]
struct FewKernels(Vec<(FewKey, Kernel)>, [Option<Kernel>; 2]);

/// Slots per `q8_0_gemv_t_q8` dispatch (`AETHER_DEPTH_NT`, 1 to 12; all 12 by default: one dispatch a product).
fn depth_group() -> usize {
    std::env::var("AETHER_DEPTH_NT").ok().and_then(|v| v.parse().ok()).filter(|n| (1..=12).contains(n)).unwrap_or(12)
}

/// Pieces of x a workgroup stages together (`AETHER_DEPTH_BC`, 1 to 32; 4 by default, the phone's best: the staged x
/// is the workgroup's shared memory, and 32 pieces (18 KB at 12 slots) starved it of resident workgroups).
fn depth_bc() -> u32 {
    std::env::var("AETHER_DEPTH_BC").ok().and_then(|v| v.parse().ok()).filter(|n| (1..=32).contains(n)).unwrap_or(4)
}

/// Rows a workgroup takes (`AETHER_DEPTH_ROWS`, 16 to 256; 64 by default).
fn depth_rows() -> u32 {
    std::env::var("AETHER_DEPTH_ROWS").ok().and_then(|v| v.parse::<u32>().ok()).filter(|n| (16..=256).contains(n) && n.is_power_of_two()).unwrap_or(64)
}

/// The split a [`Few`] product takes (`AETHER_DEPTH_KS`, 1 to 8; 1 by default): more threads a row group never measured
/// faster than one at 12 slots (each split re-stages the group's x and adds a partial sum), and the split is capped so
/// the workgroup's staged x and partial sums stay within 30 KB and 1024 threads.
fn depth_ks(nt: usize, bc: u32, wg: u32) -> u32 {
    let want = std::env::var("AETHER_DEPTH_KS").ok().and_then(|v| v.parse().ok()).filter(|k| (1..=8).contains(k)).unwrap_or(1);
    let by_shared = ((30720 - 48 * bc as usize * nt) / (4 * wg as usize * nt)).max(1) as u32;
    want.min(by_shared).min(1024 / wg)
}

/// How many workgroup rows a [`Few`] product of `groups` workgroups and `nb` pieces a row is split across
/// (`AETHER_DEPTH_WGS`: the workgroups a product should fill, 0 by default: no split). The 1024-row
/// products (`attn_out`, `down`) are 16 workgroups of 64 rows, too few to fill the GPU; a split across
/// workgroups stages only its own pieces of x and adds a `split_sum` pass.
fn depth_kg(groups: usize, nb: usize) -> u32 {
    let want = std::env::var("AETHER_DEPTH_WGS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
    if want <= groups {
        return 1;
    }
    want.div_ceil(groups).min(8).min(nb) as u32
}

impl Few {
    /// The product of the joined `ws` for the `slots` rows of `xq` into the same rows of `out`, whose rows are
    /// `ostride` floats (0: the matrix's rows). [`Few::record`] counts slots from `slots.start`.
    #[allow(clippy::too_many_arguments)]
    fn new(
        gpu: &Gpu,
        ws: &[(&Weight, usize)],
        xq: &Buffer,
        out: &Buffer,
        ostride: usize,
        accum: bool,
        slots: std::ops::Range<usize>,
        ks: &mut FewKernels,
        what: &str,
    ) -> Result<Few> {
        let joined;
        let w = match ws {
            [(w, _)] => *w,
            _ => {
                joined = crate::model::gpu::concat(ws).ok_or_else(|| format!("{what}: matrices of different formats"))?;
                &joined
            }
        };
        if !matches!(w, Weight::Q8_0(_)) {
            return Err(format!("{what}: the GPU depth decoder reads a Q8_0 mmproj, {} here", w.format_name()));
        }
        let rows = ws.iter().map(|w| w.1).sum();
        let m = MatQT::new(gpu, w, rows).map_err(|e| format!("{what}: {e}"))?;
        let (first, slots) = (slots.start, slots.len());
        let nt = depth_group().min(slots);
        let bc = depth_bc();
        let wg = depth_rows();
        let ksv = depth_ks(nt, bc, wg);
        let key = FewKey { accum, nt, ks: ksv, bc, wg };
        let i = match ks.0.iter().position(|(k, _)| *k == key) {
            Some(i) => i,
            None => {
                ks.0.push((key, gpu.q8_0_gemv_t_q8_kernel(accum, ksv, nt as u32, bc, wg)?));
                ks.0.len() - 1
            }
        };
        let ostride = if ostride == 0 { rows } else { ostride };
        let align = gpu.info.storage_offset_align as usize;
        // A split product is one dispatch for all its slots, its partial sums at the start of `part`.
        let kg = if nt == slots { depth_kg(rows.div_ceil(wg as usize), m.nb) } else { 1 };
        if kg > 1 {
            let (xo, oo) = (first * m.nb * 48, first * ostride * 4);
            if !(xo.is_multiple_of(align) && oo.is_multiple_of(align)) {
                return Err(format!("{what}: slot {first}'s views are not aligned to {align} bytes"));
            }
            let part = gpu.buffer(kg as usize * slots * rows * 4)?;
            let g = ks.0[i].1.bind_at(gpu, &[(&m.q, 0), (&m.s, 0), (xq, xo), (&part, 0)])?;
            let sk = &mut ks.1[accum as usize];
            if sk.is_none() {
                *sk = Some(Kernel::with_spec(gpu, crate::spirv!("split_sum"), 2, 16, &[accum.into()])?);
            }
            let sum = sk.as_ref().expect("made above").bind_at(gpu, &[(&part, 0), (out, oo)])?;
            return Ok(Few { groups: vec![(0, g)], m, ostride, wg, split: Some(Split { kg, _part: part, sum }) });
        }
        let groups = (0..slots)
            .step_by(nt)
            .map(|t0| {
                let (xo, oo) = ((first + t0) * m.nb * 48, (first + t0) * ostride * 4);
                if !(xo.is_multiple_of(align) && oo.is_multiple_of(align)) {
                    return Err(format!("{what}: slot {t0}'s views are not aligned to {align} bytes"));
                }
                ks.0[i].1.bind_at(gpu, &[(&m.q, 0), (&m.s, 0), (xq, xo), (out, oo)])
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Few { groups: (0..slots).step_by(nt).zip(groups).collect(), m, ostride, wg, split: None })
    }

    fn record(&self, r: &mut Recorder, n: usize) {
        if let Some(sp) = &self.split {
            let rows = self.m.rows as u32;
            r.dispatch(&self.groups[0].1, &push(&[rows, self.m.nb as u32, n as u32, 0]), [rows.div_ceil(self.wg), sp.kg, 1]);
            r.barrier();
            r.dispatch(&sp.sum, &push(&[rows, n as u32, self.ostride as u32, sp.kg]), groups_for(n * self.m.rows, 256));
            return;
        }
        let nt = self.groups.get(1).map_or(n, |g| g.0);
        for (t0, b) in &self.groups {
            if *t0 < n {
                r.dispatch(
                    b,
                    &push(&[self.m.rows as u32, self.m.nb as u32, nt.min(n - t0) as u32, self.ostride as u32]),
                    [self.m.rows.div_ceil(self.wg as usize) as u32, 1, 1],
                );
            }
        }
    }
}

/// One of the depth decoder's gated attention blocks on the GPU.
struct DepthBlock {
    norm1: Bound,
    norm2: Bound,
    qkv: Few,
    qk: Bound,
    att: Bound,
    gate: Bound,
    out: Few,
    gate_up: Few,
    down: Few,
}

/// LFM3-Audio's depth decoder ([`DepthDecoder`]) on the GPU (plans/lfm3-duplex.md, 4l S3): one pass is one
/// submission over the 12 slots: `proj_in` (a frame's first pass only, kept for its other passes), the slots'
/// code embeddings or `mask_embd` (added on the GPU from a host-written buffer), the 3 bidirectional gated
/// attention blocks in few-row int8 products ([`Few`]), the output norm, each codebook's `head_norm`, and the
/// logits of only the codebooks the pass reveals. Sampling stays on the CPU between passes.
pub(crate) struct DepthGpu {
    nc: usize,
    cs: usize,
    dim: usize,
    lm_dim: usize,
    heads: usize,
    kv_heads: usize,
    hs: usize,
    ffn: usize,
    eps: f32,
    blocks: Vec<DepthBlock>,
    q_in: Bound,
    proj: Few,
    proj_bias: Bound,
    copy: Bound,
    add_rows: Bound,
    q_h: Bound,
    q_att: Bound,
    q_glu: Bound,
    final_norm: Bound,
    head_norm: Bound,
    heads_out: Vec<(Few, Buffer)>,
    input: Buffer,
    add: Buffer,
    _bufs: Vec<Buffer>,
    _kernels: Vec<Kernel>,
    _few: FewKernels,
}

impl DepthGpu {
    /// Checks that `dd` fits the shaders and puts its matrices up. Needs int8 dot products.
    pub(crate) fn new(gpu: &Gpu, dd: &DepthDecoder) -> Result<DepthGpu> {
        if !gpu.info.int_dot {
            return Err("the GPU depth decoder needs int8 dot products (VK_KHR_shader_integer_dot_product)".into());
        }
        let s = &dd.stack.shape;
        let (nc, cs, dim, lm_dim, hs, ffn) = (dd.codebooks, dd.codebook_size, dd.dim, dd.lm_dim, s.head_dim, s.ffn);
        let gated = dd.stack.blocks.iter().all(|b| matches!(&b.op, Operator::Attention { gate: Some(_), .. }));
        if s.mask != Mask::Bidirectional
            || !gated
            || !hs.is_multiple_of(32)
            || hs > 128
            || s.rope_pairs != hs / 2
            || !dim.is_multiple_of(32)
            || !ffn.is_multiple_of(32)
            || !lm_dim.is_multiple_of(32)
            || s.sandwich
            || nc > 256
        {
            return Err(format!("head size {hs}, width {dim}, FFN {ffn}: not a shape the GPU depth decoder takes"));
        }
        let (qd, kvd) = (s.heads * hs, s.kv_heads * hs);
        let stride = qd + 2 * kvd + s.heads;
        let f32buf = |data: &[f32]| -> Result<Buffer> {
            let mut b = gpu.buffer(data.len().max(1) * 4)?;
            b.as_mut_slice::<f32>()[..data.len()].copy_from_slice(data);
            Ok(b)
        };
        let zeros = |floats: usize| f32buf(&vec![0f32; floats]);
        let rms = Kernel::new(gpu, crate::spirv!("rmsnorm"), 3, 12)?;
        let rms_rows = Kernel::with_spec(gpu, crate::spirv!("rmsnorm"), 3, 12, &[1])?;
        let quant = gpu.quant_x_kernel(false)?;
        let quant_glu = gpu.quant_x_kernel(true)?;
        let qk = Kernel::new(gpu, crate::spirv!("vis_qk"), 4, 16)?;
        let att_k = Kernel::with_spec(gpu, crate::spirv!("vis_attention"), 2, 32, &[hs as u32])?;
        let gate_k = Kernel::new(gpu, crate::spirv!("gate_heads"), 2, 16)?;
        let bias = Kernel::with_spec(gpu, crate::spirv!("bias_act"), 2, 8, &[0])?;
        let copy = Kernel::new(gpu, crate::spirv!("copy"), 2, 4)?;
        let input = zeros(lm_dim)?;
        let projected = zeros(nc * dim)?;
        let add = zeros(nc * dim)?;
        let x = zeros(nc * dim)?;
        let h = zeros(nc * dim)?;
        let att = zeros(nc * qd.max(dim))?;
        let big = zeros(nc * stride.max(2 * ffn))?;
        let xq = zeros(nc * dim.max(ffn).max(lm_dim).max(qd).div_ceil(32) * 12)?;
        // (sin, cos) per slot and rotating pair: the slots are positions 0 .. nc.
        let mut rot = zeros(nc * hs)?;
        {
            let r = rot.as_mut_slice::<f32>();
            for t in 0..nc {
                for j in 0..hs / 2 {
                    let f = 1.0 / s.theta.powf((2 * j) as f32 / hs as f32);
                    let (sn, c) = (t as f32 * f).sin_cos();
                    r[2 * (t * hs / 2 + j)] = sn;
                    r[2 * (t * hs / 2 + j) + 1] = c;
                }
            }
        }
        let mut qx = FewKernels::default();
        let mut small = Vec::new();
        let mut blocks = Vec::new();
        for (l, b) in dd.stack.blocks.iter().enumerate() {
            let Operator::Attention { q, k, v, out, q_norm, k_norm, gate: Some(g) } = &b.op else { unreachable!("checked above") };
            let what = |s: &str| format!("a.gen.code.blk.{l}.{s}");
            let (n1, n2, qn, kn) = (f32buf(&b.op_norm)?, f32buf(&b.ffn_norm)?, f32buf(q_norm)?, f32buf(k_norm)?);
            blocks.push(DepthBlock {
                norm1: rms.bind(gpu, &[&x, &n1, &h])?,
                norm2: rms.bind(gpu, &[&x, &n2, &h])?,
                qkv: Few::new(gpu, &[(q, qd), (k, kvd), (v, kvd), (g, s.heads)], &xq, &big, 0, false, 0..nc, &mut qx, &what("attn_qkv_gate"))?,
                qk: qk.bind(gpu, &[&big, &qn, &kn, &rot])?,
                att: att_k.bind(gpu, &[&big, &att])?,
                gate: gate_k.bind(gpu, &[&att, &big])?,
                out: Few::new(gpu, &[(out, dim)], &xq, &x, 0, true, 0..nc, &mut qx, &what("attn_out"))?,
                gate_up: Few::new(gpu, &[(&b.w1, ffn), (&b.w3, ffn)], &xq, &big, 0, false, 0..nc, &mut qx, &what("ffn_gate_up"))?,
                down: Few::new(gpu, &[(&b.w2, dim)], &xq, &x, 0, true, 0..nc, &mut qx, &what("ffn_down"))?,
            });
            small.extend([n1, n2, qn, kn]);
        }
        let out_norm = f32buf(dd.stack.final_norm.as_ref().ok_or("the depth decoder has an output norm")?)?;
        let head_w = f32buf(&dd.head_norm)?;
        let proj_b = f32buf(&dd.proj_in.b)?;
        // The heads' rows padded to 64 bytes, so that each group of slots has an aligned view of its output.
        let hstride = cs.next_multiple_of(16);
        let heads_out = dd
            .embd
            .iter()
            .enumerate()
            .map(|(c, w)| -> Result<(Few, Buffer)> {
                let o = zeros(nc * hstride)?;
                // Codebook c's logits are read only for slot c: dot that slot alone.
                Ok((Few::new(gpu, &[(w, cs)], &xq, &o, hstride, false, c..c + 1, &mut qx, &format!("a.gen.code.embd[{c}]"))?, o))
            })
            .collect::<Result<Vec<_>>>()?;
        let d = DepthGpu {
            nc,
            cs,
            dim,
            lm_dim,
            heads: s.heads,
            kv_heads: s.kv_heads,
            hs,
            ffn,
            eps: s.eps,
            q_in: quant.bind(gpu, &[&input, &xq])?,
            proj: Few::new(gpu, &[(&dd.proj_in.w, nc * dim)], &xq, &projected, 0, false, 0..1, &mut qx, "a.gen.code.proj_in")?,
            proj_bias: bias.bind(gpu, &[&projected, &proj_b])?,
            copy: copy.bind(gpu, &[&projected, &x])?,
            add_rows: bias.bind(gpu, &[&x, &add])?,
            q_h: quant.bind(gpu, &[&h, &xq])?,
            q_att: quant.bind(gpu, &[&att, &xq])?,
            q_glu: quant_glu.bind(gpu, &[&big, &xq])?,
            final_norm: rms.bind(gpu, &[&x, &out_norm, &h])?,
            head_norm: rms_rows.bind(gpu, &[&h, &head_w, &att])?,
            blocks,
            heads_out,
            input,
            add,
            _bufs: vec![projected, x, h, att, big, xq, rot, out_norm, head_w, proj_b].into_iter().chain(small).collect(),
            _kernels: vec![rms, rms_rows, quant, quant_glu, qk, att_k, gate_k, bias, copy],
            _few: qx,
        };
        Ok(d)
    }

    /// One decoding pass: with `h` (the LM's hidden state, a frame's first pass), `proj_in(h)` first, kept for
    /// the frame's later passes. `codes[c]` is known where `!masked[c]`. Writes the logits of the codebooks in
    /// `heads` at their places in `logits` (`[codebooks][codebook_size]`); the other rows are left as they are.
    pub(crate) fn pass(
        &mut self,
        gpu: &Gpu,
        dd: &DepthDecoder,
        h: Option<&[f32]>,
        codes: &[usize],
        masked: &[bool],
        heads: &[usize],
        logits: &mut [f32],
    ) -> Result<()> {
        let (nc, cs, dim, hs) = (self.nc, self.cs, self.dim, self.hs);
        let profile = std::env::var_os("AETHER_DEPTH_PROFILE").is_some();
        let t0 = std::time::Instant::now();
        if let Some(h) = h {
            self.input.as_mut_slice::<f32>()[..self.lm_dim].copy_from_slice(h);
        }
        {
            let add = self.add.as_mut_slice::<f32>();
            for (c, slot) in add[..nc * dim].chunks_exact_mut(dim).enumerate() {
                if masked[c] {
                    slot.copy_from_slice(&dd.mask);
                } else {
                    dd.embd[c].row_f32(codes[c], slot);
                }
            }
        }
        let (n, nt, nb, fb) = (nc, nc as u32, (dim / 32) as u32, (self.ffn / 32) as u32);
        let eps = self.eps.to_bits();
        let (qd, kvd) = (self.heads * hs, self.kv_heads * hs);
        let stride = (qd + 2 * kvd + self.heads) as u32;
        let all = (nc * dim) as u32;
        let quant = |rec: &mut Recorder, b: &Bound, nb: u32, tokens: usize| {
            rec.dispatch(b, &push(&[nb, tokens as u32]), groups_for(tokens * nb as usize, 64));
            rec.barrier();
        };
        let t1 = std::time::Instant::now();
        let c = gpu.record_with_stamps(profile, |rec| {
            if h.is_some() {
                quant(rec, &self.q_in, (self.lm_dim / 32) as u32, 1);
                self.proj.record(rec, 1);
                rec.barrier();
                rec.dispatch(&self.proj_bias, &push(&[all, all]), groups_for(nc * dim, 256));
                rec.barrier();
            }
            rec.stamp();
            rec.dispatch(&self.copy, &push(&[all / 4]), groups_for(nc * dim / 4, 256));
            rec.barrier();
            rec.dispatch(&self.add_rows, &push(&[all, all]), groups_for(nc * dim, 256));
            rec.barrier();
            for b in &self.blocks {
                rec.dispatch(&b.norm1, &push(&[dim as u32, eps, 0]), [nt, 1, 1]);
                rec.barrier();
                if profile {
                    rec.stamp();
                }
                quant(rec, &self.q_h, nb, n);
                b.qkv.record(rec, n);
                rec.barrier();
                if profile {
                    rec.stamp();
                }
                rec.dispatch(&b.qk, &push(&[hs as u32, self.heads as u32, stride, eps]), [nt, (self.heads + self.kv_heads) as u32, 1]);
                rec.barrier();
                if profile {
                    rec.stamp();
                }
                rec.dispatch(
                    &b.att,
                    &push(&[nt, self.heads as u32, self.kv_heads as u32, stride, qd as u32, (qd + kvd) as u32, qd as u32, 0]),
                    [n.div_ceil(16) as u32, self.heads as u32, 1],
                );
                rec.barrier();
                if profile {
                    rec.stamp();
                }
                rec.dispatch(&b.gate, &push(&[hs as u32, stride, (qd + 2 * kvd) as u32, qd as u32]), [self.heads as u32, nt, 1]);
                rec.barrier();
                if profile {
                    rec.stamp();
                }
                quant(rec, &self.q_att, (qd / 32) as u32, n);
                b.out.record(rec, n);
                rec.barrier();
                if profile {
                    rec.stamp();
                }
                rec.dispatch(&b.norm2, &push(&[dim as u32, eps, 0]), [nt, 1, 1]);
                rec.barrier();
                if profile {
                    rec.stamp();
                }
                quant(rec, &self.q_h, nb, n);
                b.gate_up.record(rec, n);
                rec.barrier();
                if profile {
                    rec.stamp();
                }
                quant(rec, &self.q_glu, fb, n);
                b.down.record(rec, n);
                rec.barrier();
                if profile {
                    rec.stamp();
                }
                rec.stamp();
            }
            rec.dispatch(&self.final_norm, &push(&[dim as u32, eps, 0]), [nt, 1, 1]);
            rec.barrier();
            rec.dispatch(&self.head_norm, &push(&[dim as u32, eps, 0]), [nt, 1, 1]);
            rec.barrier();
            quant(rec, &self.q_att, nb, n);
            for &c in heads {
                self.heads_out[c].0.record(rec, 1);
            }
            rec.stamp();
        })?;
        let t2 = std::time::Instant::now();
        gpu.submit(&c, false)?;
        let t3 = std::time::Instant::now();
        for &c in heads {
            // Slot c's row of codebook c's logits.
            let hs = self.heads_out[c].0.ostride;
            logits[c * cs..(c + 1) * cs].copy_from_slice(&self.heads_out[c].1.as_slice::<f32>()[c * hs..c * hs + cs]);
        }
        if profile {
            let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
            let st = gpu.stamps(&c)?;
            let gpu_ms: Vec<String> = st.windows(2).map(|w| format!("{:.2}", (w[1] - w[0]) * 1e3)).collect();
            eprintln!(
                "depth pass ({} heads{}): prep {:.2} record {:.2} submit+wait {:.2} read {:.2} ms; GPU [proj, blocks.., heads] {}",
                heads.len(),
                if h.is_some() { ", proj_in" } else { "" },
                ms(t0, t1),
                ms(t1, t2),
                ms(t2, t3),
                ms(t3, std::time::Instant::now()),
                gpu_ms.join(" ")
            );
        }
        Ok(())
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

    fn ints(st: &SafeTensors, name: &str) -> Vec<usize> {
        get(st, name).iter().map(|&x| x as usize).collect()
    }

    /// 4l S3: the GPU depth decoder (Q8_0 mmproj, 8-bit activations) against transformers on the three TTS
    /// prompts, every pass's logits, beside the CPU's decoder on the same file; then MaskGIT teacher forced
    /// (greedy with the reference's penalty), the frames equal to the reference's.
    #[test]
    fn lfm3_audio_depth_gpu_matches_transformers() {
        let (Some(p), Some(mm)) = (golden("lfm3-audio/tts.safetensors"), host_golden("lfm3-audio/gguf/mmproj-LFM3-Audio-2B-Q8_0.gguf")) else { return };
        let Ok(gpu) = Gpu::new() else { return };
        let st = SafeTensors::open(p).unwrap();
        let dd = DepthDecoder::load(&crate::format::gguf::Gguf::open(&mm).unwrap()).unwrap();
        let mut dg = DepthGpu::new(&gpu, &dd).unwrap();
        let pool = ThreadPool::new(&(0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect::<Vec<_>>()).unwrap();
        let (nc, cs) = (dd.codebooks, dd.codebook_size);
        let all: Vec<usize> = (0..nc).collect();
        let (mut worst_gpu, mut worst_cpu, mut worst_between) = (0f32, 0f32, 0f32);
        for i in 0..3 {
            let hidden = get(&st, &format!("tts{i}.hidden"));
            let frames = hidden.len() / 2048;
            for q in 0..3 {
                let want = get(&st, &format!("tts{i}.pass{q}"));
                let known = ints(&st, &format!("tts{i}.known{q}"));
                let masked: Vec<bool> = get(&st, &format!("tts{i}.masked{q}")).iter().map(|&x| x != 0.0).collect();
                for f in 0..want.len() / (nc * cs) {
                    let h = &hidden[f * 2048..(f + 1) * 2048];
                    let (kn, mk) = (&known[f * nc..(f + 1) * nc], &masked[f * nc..(f + 1) * nc]);
                    let w = &want[f * nc * cs..(f + 1) * nc * cs];
                    let mut ours = vec![0f32; nc * cs];
                    dg.pass(&gpu, &dd, Some(h), kn, mk, &all, &mut ours).unwrap();
                    let cpu = dd.logits(h, kn, mk, Some(&pool));
                    worst_gpu = worst_gpu.max(rel(&ours, w));
                    worst_cpu = worst_cpu.max(rel(&cpu, w));
                    worst_between = worst_between.max(rel(&ours, &cpu));
                    // A later pass reuses the frame's proj_in and computes only the heads it asks for.
                    let some = [all[1], all[7]];
                    let mut again = vec![0f32; nc * cs];
                    dg.pass(&gpu, &dd, None, kn, mk, &some, &mut again).unwrap();
                    for c in 0..nc {
                        let (a, b) = (&again[c * cs..(c + 1) * cs], &ours[c * cs..(c + 1) * cs]);
                        if some.contains(&c) {
                            assert_eq!(a, b, "prompt {i} frame {f} pass {q}: codebook {c} differs on the later pass");
                        } else {
                            assert!(a.iter().all(|&x| x == 0.0), "codebook {c} written though not asked for");
                        }
                    }
                }
            }
            let order = ints(&st, &format!("tts{i}.order"));
            let codes = ints(&st, &format!("tts{i}.codes"));
            let mut history: Vec<usize> = Vec::new();
            let (mut equal, mut equal_cpu) = (0, 0);
            for f in 0..frames {
                let hist = history.clone();
                let mut pick_cpu = |c: usize, l: &mut [f32]| {
                    crate::model::lfm3_audio::penalize(l, hist.chunks_exact(nc).map(|fr| fr[c]), 1.1);
                    crate::kernels::argmax(l)
                };
                let cpu = dd.frame(&dd.project(&hidden[f * 2048..(f + 1) * 2048], Some(&pool)), &order[f * nc..(f + 1) * nc], None, &mut pick_cpu, Some(&pool));
                let mut pick = |c: usize, l: &mut [f32]| {
                    crate::model::lfm3_audio::penalize(l, hist.chunks_exact(nc).map(|fr| fr[c]), 1.1);
                    crate::kernels::argmax(l)
                };
                let h = &hidden[f * 2048..(f + 1) * 2048];
                let mut first = true;
                let mut pass = |codes: &[usize], masked: &[bool], heads: &[usize]| {
                    let mut l = vec![0f32; nc * cs];
                    dg.pass(&gpu, &dd, if first { Some(h) } else { None }, codes, masked, heads, &mut l)?;
                    first = false;
                    Ok(l)
                };
                let got = dd.frame_by(&order[f * nc..(f + 1) * nc], None, &mut pass, &mut pick).unwrap();
                let want = &codes[f * nc..(f + 1) * nc];
                let same = |got: &[usize]| usize::from(if want.contains(&2016) { got.contains(&2016) } else { got == want });
                equal += same(&got);
                equal_cpu += same(&cpu);
                history.extend_from_slice(want);
            }
            println!("depth GPU prompt {i}: {equal} of {frames} frames equal (the CPU's on this file: {equal_cpu})");
            // The Q8_0 file's own frames are a little over half the reference's (the CPU's 22, 20, 15 of 41, 37,
            // 23); the GPU's agree as often, within a frame or two.
            assert!(equal + 2 >= equal_cpu, "prompt {i}: {equal} of {frames} frames, the CPU's {equal_cpu}");
        }
        println!("depth GPU: logits within {worst_gpu:.2e} of transformers (CPU {worst_cpu:.2e}), {worst_between:.2e} of the CPU's");
        // First run (PC, Intel GPU): 1.98e-2 against the CPU's 2.05e-2, 1.48e-2 between them.
        assert!(worst_gpu < 1.25 * worst_cpu, "GPU {worst_gpu:.2e} against the CPU's {worst_cpu:.2e}");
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
