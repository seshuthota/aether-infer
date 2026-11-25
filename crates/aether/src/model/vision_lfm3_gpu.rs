//! LFM3-VL's vision encoder on the GPU (plans/multimodal-devices.md, M2):
//! [`super::Lfm3Tower`]'s blocks and [`Vision`]'s merger, with every
//! matrix product in int8 (`quant_x` + `qx_gemm_q8`, the LM prompt's path)
//! and the rest in five small shaders:
//!
//! - `vis_qk.comp`: RMSNorm of each query and key head, then the axial 2D
//!   rotary embedding (the table from [`axial_rotation`], per image);
//! - `vis_attention.comp`: bidirectional grouped-query attention over the
//!   image's patches (online softmax, keys and values through shared
//!   memory);
//! - `vis_conv.comp`: the conv operator's `C · conv3×3(B · x)` over the
//!   patch grid;
//! - `layernorm.comp` and `bias_act.comp` (bias, GELU erf): the merger.
//!
//! The patch embedding (an f16 matrix, about 0.5 % of the work) and its
//! RMSNorm run on the CPU; the rows go up once. Each block is one
//! submission (the PC's Intel GPU stops long ones: `GemmaGpu`'s notes).
//! The residual adds are the `out` and `down` products' ACCUM.

use super::{Block, Lfm3Tower, Operator, THETA};
use crate::image::Patches;
use crate::kernels as k;
use crate::kernels::vulkan::{Bound, Buffer, Gpu, Kernel, MatQT, Recorder, groups_for};
use crate::model::gpu::concat;
use crate::model::vision::{Tower, Vision, axial_rotation};
use crate::pool::{ThreadPool, par_chunks_mut};
use crate::weight::Weight;

type Result<T> = std::result::Result<T, String>;

pub(crate) fn push(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// One int8 product: its matrix (`qx_gemm_q8`'s layout) and the kernel
/// bound to it, the quantized input and its output.
pub(crate) struct Product {
    m: MatQT,
    b: Bound,
}

/// The `qx_gemm_q8` pipelines, one per (matrix type, accumulate), bound to
/// every product that needs them: one pipeline per product took 47 ms each
/// to make on the Adreno (2.7 s of LFM3-VL's encoder's 3.4 s setup).
#[derive(Default)]
pub(crate) struct QxKernels(Vec<((u32, bool), Kernel)>);

impl QxKernels {
    fn get(&mut self, gpu: &Gpu, ty: u32, accum: bool) -> Result<&Kernel> {
        let i = match self.0.iter().position(|(k, _)| *k == (ty, accum)) {
            Some(i) => i,
            None => {
                self.0.push(((ty, accum), gpu.qx_gemm_q8_kernel(ty, accum)?));
                self.0.len() - 1
            }
        };
        Ok(&self.0[i].1)
    }
}

impl Product {
    pub(crate) fn new(gpu: &Gpu, ws: &[(&Weight, usize)], xq: &Buffer, out: &Buffer, accum: bool, kernels: &mut QxKernels, what: &str) -> Result<Product> {
        let joined;
        let w = match ws {
            [(w, _)] => *w,
            _ => {
                joined = concat(ws).ok_or_else(|| format!("{what}: matrices of different formats"))?;
                &joined
            }
        };
        let rows = ws.iter().map(|w| w.1).sum();
        let m = MatQT::new_paired(gpu, w, rows).map_err(|e| format!("{what}: {e}"))?;
        let b = kernels.get(gpu, m.ty, accum)?.bind(gpu, &[&m.q, &m.s, xq, out])?;
        Ok(Product { m, b })
    }

    pub(crate) fn record(&self, r: &mut Recorder, n: usize) {
        r.dispatch(&self.b, &push(&[self.m.rows as u32, self.m.nb as u32, n as u32, 0, 0]), [self.m.rows.div_ceil(256) as u32, n.div_ceil(8) as u32, 1]);
    }
}

enum OpGpu {
    Attention { qkv: Product, qk: Bound, att: Bound, out: Product, _norms: [Buffer; 2] },
    Conv { in_proj: Product, conv: Bound, out: Product, _w: Buffer },
}

struct BlockGpu {
    norm1: Bound,
    norm2: Bound,
    op: OpGpu,
    gate_up: Product,
    down: Product,
    _ln: [Buffer; 2],
}

/// LFM3-VL's encoder on the GPU, for images of up to `n_max` patches.
pub(crate) struct VisionGpu {
    dim: usize,
    heads: usize,
    kv_heads: usize,
    ffn: usize,
    eps: f32,
    merge: usize,
    out_dim: usize,
    n_max: usize,
    x: Buffer,
    rot: Buffer,
    at: Buffer,
    pos: Buffer,
    out: Buffer,
    blocks: Vec<BlockGpu>,
    /// The tower's input quantization (h, att) and the GLU one (gate · up).
    q_h: Bound,
    q_att: Bound,
    q_glu: Bound,
    q_mid: Bound,
    merge_norm: Bound,
    fc1: Product,
    fc1_bias: Bound,
    fc2: Product,
    fc2_bias: Bound,
    _bufs: Vec<Buffer>,
    _kernels: Vec<Kernel>,
    _qx: QxKernels,
}

impl VisionGpu {
    /// Uploads `v`'s tower (LFM3-VL's) and merger, for images of up to
    /// `v.geometry`'s pixel budget. Needs int8 dot products.
    pub(crate) fn new(gpu: &Gpu, v: &Vision) -> Result<VisionGpu> {
        let Tower::Lfm3(t) = &v.tower else { return Err("the GPU vision encoder is LFM3-VL's".into()) };
        if !gpu.info.int_dot {
            return Err("the GPU vision encoder needs int8 dot products (VK_KHR_shader_integer_dot_product)".into());
        }
        let Lfm3Tower { dim, heads, kv_heads, ffn, eps, .. } = *t;
        let hs = dim / heads;
        if hs != 64 || !dim.is_multiple_of(32) || !ffn.is_multiple_of(32) {
            return Err(format!("head size {hs}, width {dim}, FFN {ffn}: the shaders take heads of 64 and whole 32-value pieces"));
        }
        let g = &v.geometry;
        let merge = g.merge;
        let n_max = g.max_pixels / (g.patch * g.patch);
        let m_max = n_max / (merge * merge);
        let kvd = kv_heads * hs;
        let wide = (dim + 2 * kvd).max(3 * dim).max(2 * ffn).max(4 * dim * merge * merge / 4);
        let mut kernels = Vec::new();
        let mut qx = QxKernels::default();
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
        let x = zeros(n_max * dim)?;
        let h = zeros(n_max * dim)?;
        let att = zeros(n_max * dim)?;
        let big = zeros(n_max * wide)?;
        let mid = zeros(m_max * dim * merge * merge)?;
        let out = zeros(m_max * v.out_dim)?;
        let width_max = (dim * merge * merge).max(ffn).max(dim);
        let xq = zeros(Gpu::f16t_pad(n_max) * width_max.div_ceil(32) * 12)?;
        let rot = zeros(n_max * hs)?;
        let at = zeros(n_max)?;
        let pos = zeros(2 * n_max)?;

        let rms = Kernel::new(gpu, crate::spirv!("rmsnorm"), 3, 12)?;
        let quant = gpu.quant_xp_kernel(false)?;
        let quant_glu = gpu.quant_xp_kernel(true)?;
        let qk_k = Kernel::new(gpu, crate::spirv!("vis_qk"), 4, 16)?;
        let att_k = Kernel::with_spec(gpu, crate::spirv!("vis_attention"), 2, 32, &[hs as u32])?;
        let conv_k = Kernel::new(gpu, crate::spirv!("vis_conv"), 5, 16)?;
        let ln_k = Kernel::new(gpu, crate::spirv!("layernorm"), 4, 8)?;
        let bias_k = Kernel::with_spec(gpu, crate::spirv!("bias_act"), 2, 8, &[0])?;
        let gelu_k = Kernel::with_spec(gpu, crate::spirv!("bias_act"), 2, 8, &[1])?;

        let blocks = t
            .blocks
            .iter()
            .enumerate()
            .map(|(l, b): (usize, &Block)| -> Result<BlockGpu> {
                let what = |s: &str| format!("v.blk.{l}.{s}");
                let ln = [f32buf(&b.ln1)?, f32buf(&b.ln2)?];
                let norm1 = rms.bind(gpu, &[&x, &ln[0], &h])?;
                let norm2 = rms.bind(gpu, &[&x, &ln[1], &h])?;
                let op = match &b.op {
                    Operator::Attention { q, k: kw, v: vw, out: o, q_norm, k_norm } => {
                        let qkv = Product::new(gpu, &[(q, dim), (kw, kvd), (vw, kvd)], &xq, &big, false, &mut qx, &what("attn_qkv"))?;
                        let norms = [f32buf(q_norm)?, f32buf(k_norm)?];
                        let qk = qk_k.bind(gpu, &[&big, &norms[0], &norms[1], &rot])?;
                        let attb = att_k.bind(gpu, &[&big, &att])?;
                        let out = Product::new(gpu, &[(o, dim)], &xq, &x, true, &mut qx, &what("attn_out"))?;
                        OpGpu::Attention { qkv, qk, att: attb, out, _norms: norms }
                    }
                    Operator::Conv { in_proj, spatial, out: o } => {
                        let in_proj = Product::new(gpu, &[(in_proj, 3 * dim)], &xq, &big, false, &mut qx, &what("conv_in"))?;
                        let w = f32buf(spatial)?;
                        let conv = conv_k.bind(gpu, &[&big, &att, &w, &at, &pos])?;
                        let out = Product::new(gpu, &[(o, dim)], &xq, &x, true, &mut qx, &what("conv_out"))?;
                        OpGpu::Conv { in_proj, conv, out, _w: w }
                    }
                };
                let gate_up = Product::new(gpu, &[(&b.gate, ffn), (&b.up, ffn)], &xq, &big, false, &mut qx, &what("ffn_gate_up"))?;
                let down = Product::new(gpu, &[(&b.down, dim)], &xq, &x, true, &mut qx, &what("ffn_down"))?;
                Ok(BlockGpu { norm1, norm2, op, gate_up, down, _ln: ln })
            })
            .collect::<Result<Vec<_>>>()?;

        let (lw, lb) = (f32buf(&v.merge_ln.0)?, f32buf(&v.merge_ln.1)?);
        let merge_norm = ln_k.bind(gpu, &[&x, &lw, &lb, &h])?;
        let wide_m = dim * merge * merge;
        let fc1 = Product::new(gpu, &[(&v.fc1, wide_m)], &xq, &mid, false, &mut qx, "mm.0")?;
        let (b1, b2) = (f32buf(&v.fc1_b)?, f32buf(&v.fc2_b)?);
        let fc1_bias = gelu_k.bind(gpu, &[&mid, &b1])?;
        let fc2 = Product::new(gpu, &[(&v.fc2, v.out_dim)], &xq, &out, false, &mut qx, "mm.2")?;
        let fc2_bias = bias_k.bind(gpu, &[&out, &b2])?;
        let q_h = quant.bind(gpu, &[&h, &xq])?;
        let q_att = quant.bind(gpu, &[&att, &xq])?;
        let q_glu = quant_glu.bind(gpu, &[&big, &xq])?;
        let q_mid = quant.bind(gpu, &[&mid, &xq])?;
        kernels.extend([rms, quant, quant_glu, qk_k, att_k, conv_k, ln_k, bias_k, gelu_k]);
        Ok(VisionGpu {
            dim,
            heads,
            kv_heads,
            ffn,
            eps,
            merge,
            out_dim: v.out_dim,
            n_max,
            x,
            rot,
            at,
            pos,
            out,
            blocks,
            q_h,
            q_att,
            q_glu,
            q_mid,
            merge_norm,
            fc1,
            fc1_bias,
            fc2,
            fc2_bias,
            _bufs: vec![h, att, big, mid, xq, lw, lb, b1, b2],
            _kernels: kernels,
            _qx: qx,
        })
    }

    /// [`Vision::encode`] of `p` (the LM rows, `[tokens, out_dim]`): the
    /// patch embedding on the CPU (`pool`), the rest on the GPU.
    pub(crate) fn encode(&mut self, gpu: &Gpu, v: &Vision, p: &Patches, pool: Option<&ThreadPool>) -> Result<Vec<f32>> {
        self.encode_traced(gpu, v, p, pool, &mut |_, _| {})
    }

    /// [`VisionGpu::encode`], showing `tap` the patch embeddings after the
    /// norm (`embed`) and each block's output (`blk{l}`), as
    /// [`Vision::encode_traced`] does.
    pub(crate) fn encode_traced(
        &mut self,
        gpu: &Gpu,
        v: &Vision,
        p: &Patches,
        pool: Option<&ThreadPool>,
        tap: &mut dyn FnMut(&str, &[f32]),
    ) -> Result<Vec<f32>> {
        let Tower::Lfm3(t) = &v.tower else { unreachable!("built for LFM3-VL") };
        let (dim, n) = (self.dim, p.pos.len());
        if n == 0 || n > self.n_max || !n.is_multiple_of(self.merge * self.merge) {
            return Err(format!("{n} patches: this encoder takes up to {} in whole merge blocks", self.n_max));
        }
        let hs = dim / self.heads;
        let t_embed = std::time::Instant::now();
        {
            let x = &mut self.x.as_mut_slice::<f32>()[..n * dim];
            k::linear_batch_on(pool, x, &p.data, &v.patch, n);
            par_chunks_mut(pool, x, dim, &|_, row| k::rmsnorm_inplace(row, &t.embed_norm, self.eps));
        }
        tap("embed", &self.x.as_slice::<f32>()[..n * dim]);
        if std::env::var_os("AETHER_GPU_PROFILE").is_some() {
            eprintln!("vision patch embedding on the CPU: {:.0} ms", t_embed.elapsed().as_secs_f64() * 1e3);
        }
        let rot = axial_rotation(&p.pos, hs, THETA);
        let r = self.rot.as_mut_slice::<f32>();
        for (i, (s, c)) in rot.iter().enumerate() {
            r[2 * i] = *s;
            r[2 * i + 1] = *c;
        }
        let (gh, gw) = (p.grid_h, p.grid_w);
        {
            let at = self.at.as_mut_slice::<u32>();
            for (i, &(row, col)) in p.pos.iter().enumerate() {
                at[row * gw + col] = i as u32;
            }
            let ps = self.pos.as_mut_slice::<u32>();
            for (i, &(row, col)) in p.pos.iter().enumerate() {
                ps[2 * i] = row as u32;
                ps[2 * i + 1] = col as u32;
            }
        }
        let (nt, nb, fb) = (n as u32, (dim / 32) as u32, (self.ffn / 32) as u32);
        let eps = self.eps.to_bits();
        let kvd = self.kv_heads * hs;
        let me: &VisionGpu = self;
        let quant = |r: &mut Recorder, b: &Bound, nb: u32, tokens: usize| {
            r.dispatch(b, &push(&[nb, tokens as u32]), groups_for(tokens * nb as usize, 64));
        };
        // With AETHER_GPU_PROFILE set, each stage is a submission of its
        // own and its time (submit to finish) is summed per kind.
        let profile = std::env::var_os("AETHER_GPU_PROFILE").is_some();
        let mut times: Vec<(&'static str, f64)> = Vec::new();
        type Stage<'s> = (&'static str, Box<dyn Fn(&mut Recorder) + 's>);
        let mut run = |stages: Vec<Stage>| -> Result<()> {
            if profile {
                for (name, f) in &stages {
                    let c = gpu.record(|r| f(r))?;
                    let t = std::time::Instant::now();
                    gpu.submit(&c, false)?;
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    match times.iter_mut().find(|(k, _)| k == name) {
                        Some((_, v)) => *v += ms,
                        None => times.push((name, ms)),
                    }
                }
                return Ok(());
            }
            let c = gpu.record(|r| {
                for (_, f) in &stages {
                    f(r);
                    r.barrier();
                }
            })?;
            gpu.submit(&c, false)
        };
        for (l, b) in me.blocks.iter().enumerate() {
            let mut st: Vec<Stage> = vec![
                ("norm", Box::new(move |r: &mut Recorder| r.dispatch(&b.norm1, &push(&[dim as u32, eps, 0]), [nt, 1, 1]))),
                ("quant", Box::new(|r: &mut Recorder| quant(r, &me.q_h, nb, n))),
            ];
            match &b.op {
                OpGpu::Attention { qkv, qk, att, out, .. } => {
                    let stride = (dim + 2 * kvd) as u32;
                    st.push(("qkv", Box::new(move |r: &mut Recorder| qkv.record(r, n))));
                    st.push((
                        "qk norm+rope",
                        Box::new(move |r: &mut Recorder| {
                            r.dispatch(qk, &push(&[hs as u32, me.heads as u32, stride, eps]), [nt, (me.heads + me.kv_heads) as u32, 1])
                        }),
                    ));
                    st.push((
                        "attention",
                        Box::new(move |r: &mut Recorder| {
                            r.dispatch(
                                att,
                                &push(&[nt, me.heads as u32, me.kv_heads as u32, stride, dim as u32, (dim + kvd) as u32, dim as u32, 0]),
                                [n.div_ceil(16) as u32, me.heads as u32, 1],
                            )
                        }),
                    ));
                    st.push(("quant", Box::new(|r: &mut Recorder| quant(r, &me.q_att, nb, n))));
                    st.push(("attn out", Box::new(move |r: &mut Recorder| out.record(r, n))));
                }
                OpGpu::Conv { in_proj, conv, out, .. } => {
                    st.push(("conv in", Box::new(move |r: &mut Recorder| in_proj.record(r, n))));
                    st.push((
                        "conv 3x3",
                        Box::new(move |r: &mut Recorder| r.dispatch(conv, &push(&[nt, dim as u32, gh as u32, gw as u32]), groups_for(n * dim, 256))),
                    ));
                    st.push(("quant", Box::new(|r: &mut Recorder| quant(r, &me.q_att, nb, n))));
                    st.push(("conv out", Box::new(move |r: &mut Recorder| out.record(r, n))));
                }
            }
            st.push(("norm", Box::new(move |r: &mut Recorder| r.dispatch(&b.norm2, &push(&[dim as u32, eps, 0]), [nt, 1, 1]))));
            st.push(("quant", Box::new(|r: &mut Recorder| quant(r, &me.q_h, nb, n))));
            st.push(("gate_up", Box::new(move |r: &mut Recorder| b.gate_up.record(r, n))));
            st.push(("quant", Box::new(|r: &mut Recorder| quant(r, &me.q_glu, fb, n))));
            st.push(("down", Box::new(move |r: &mut Recorder| b.down.record(r, n))));
            run(st)?;
            tap(&format!("blk{l}"), &me.x.as_slice::<f32>()[..n * dim]);
        }
        if profile {
            let total: f64 = times.iter().map(|t| t.1).sum();
            eprintln!(
                "vision encoder on the GPU, {n} patches, blocks {total:.0} ms: {}",
                times.iter().map(|(k, v)| format!("{k} {v:.0}")).collect::<Vec<_>>().join(", ")
            );
        }
        // The merger: each run of merge² patches is one row of the LN'd x.
        let m = n / (self.merge * self.merge);
        let wide = dim * self.merge * self.merge;
        let c = gpu.record(|r| {
            r.dispatch(&self.merge_norm, &push(&[dim as u32, v.merge_eps.to_bits()]), [nt, 1, 1]);
            r.barrier();
            quant(r, &self.q_h, (wide / 32) as u32, m);
            r.barrier();
            self.fc1.record(r, m);
            r.barrier();
            r.dispatch(&self.fc1_bias, &push(&[(m * wide) as u32, wide as u32]), groups_for(m * wide, 256));
            r.barrier();
            quant(r, &self.q_mid, (wide / 32) as u32, m);
            r.barrier();
            self.fc2.record(r, m);
            r.barrier();
            r.dispatch(&self.fc2_bias, &push(&[(m * self.out_dim) as u32, self.out_dim as u32]), groups_for(m * self.out_dim, 256));
        })?;
        gpu.submit(&c, false)?;
        Ok(self.out.as_slice::<f32>()[..m * self.out_dim].to_vec())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::format::safetensors::SafeTensors;
    use crate::image::{Image, patches};
    use crate::testutil::{golden, host_golden, max_errors};

    fn get(st: &SafeTensors, name: &str) -> Vec<f32> {
        let t = st.get(name).unwrap_or_else(|| panic!("reference has no {name}"));
        let mut out = vec![0f32; t.numel()];
        t.to_f32(&mut out);
        out
    }

    /// RMS of `ours − want` over the RMS of `want`: steadier than the
    /// largest error, which the 8-bit drift makes depend on the order of
    /// each sum (f32 keys and values in the attention moved image 1's from
    /// 8.4e-2 to 1.4e-1).
    pub(crate) fn rms_rel(ours: &[f32], want: &[f32]) -> f32 {
        assert_eq!(ours.len(), want.len());
        let e: f64 = ours.iter().zip(want).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
        let w: f64 = want.iter().map(|&b| (b as f64).powi(2)).sum();
        (e / w).sqrt() as f32
    }

    /// M2: the GPU encoder (Q8_0 mmproj, 8-bit activations) against
    /// transformers' f32 rows on the four reference images, every block and
    /// the projector, beside the CPU encoder on the same file (whose
    /// products also quantize the activations to 8 bits). Held to the CPU's
    /// RMS error on the projector.
    #[test]
    fn lfm3_vl_vision_gpu_matches_transformers() {
        let (Some(mm), Some(refp)) = (host_golden("lfm3-vl/gguf/mmproj-LFM3-VL-2B-Q8_0.gguf"), golden("lfm3-vl/ref.safetensors")) else { return };
        let Ok(gpu) = Gpu::new() else { return };
        let v = Vision::load(&mm, 256).unwrap();
        let mut vg = VisionGpu::new(&gpu, &v).unwrap();
        let st = SafeTensors::open(refp).unwrap();
        let cores: Vec<usize> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect();
        let pool = ThreadPool::new(&cores).unwrap();
        for i in 0..4 {
            let t = st.get(&format!("img{i}.rgb")).unwrap();
            let img = Image::new(t.shape[1], t.shape[0], get(&st, &format!("img{i}.rgb")).iter().map(|&x| x as u8).collect()).unwrap();
            let p = patches(&img, &v.geometry).unwrap();
            let key = |name: &str| if name == "embed" { format!("img{i}.patch") } else { format!("img{i}.{name}") };
            let mut cpu_worst = 0f32;
            let t0 = std::time::Instant::now();
            let cpu = v.encode_traced(&p, Some(&pool), &mut |name, x| cpu_worst = cpu_worst.max(max_errors(x, &get(&st, &key(name))).1));
            let t1 = std::time::Instant::now();
            let mut taps = Vec::new();
            let ours =
                vg.encode_traced(&gpu, &v, &p, Some(&pool), &mut |name, x| taps.push((name.to_string(), max_errors(x, &get(&st, &key(name))).1))).unwrap();
            let t2 = std::time::Instant::now();
            let want = get(&st, &format!("img{i}.proj"));
            let (gpu_proj, cpu_proj) = (max_errors(&ours, &want).1, max_errors(&cpu, &want).1);
            let (gpu_rms, cpu_rms) = (rms_rel(&ours, &want), rms_rel(&cpu, &want));
            let worst = taps.iter().fold(0f32, |m, (_, e)| m.max(*e));
            println!(
                "image {i}: {} patches; against transformers: GPU worst block {worst:.2e}, projector {gpu_proj:.2e} (RMS {gpu_rms:.2e}); CPU worst block {cpu_worst:.2e}, projector {cpu_proj:.2e} (RMS {cpu_rms:.2e}); CPU {:.0} ms, GPU {:.0} ms",
                p.pos.len(),
                (t1 - t0).as_secs_f64() * 1e3,
                (t2 - t1).as_secs_f64() * 1e3
            );
            if i == 0 {
                println!("  GPU blocks: {}", taps.iter().map(|(n, e)| format!("{n} {e:.1e}")).collect::<Vec<_>>().join(", "));
            }
            assert_eq!(taps.len(), 15, "the embedding and 14 blocks");
            assert!(gpu_rms < 1.5 * cpu_rms.max(1e-2), "image {i}: GPU projector RMS error {gpu_rms:.2e} against the CPU's {cpu_rms:.2e}");
        }
    }
}
