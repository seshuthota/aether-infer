//! Gemma 4 on the GPU (`plans/gemma4-close.md` part B): the transformer of
//! [`crate::model::Transformer::forward_traced`] for models with per-layer
//! shapes, shared KV and per-layer embeddings, as Vulkan compute shaders.
//!
//! It is a separate path from [`super::GpuModel`] so that the tuned,
//! uniform-model path stays as it is (its fusions assume one head size, one
//! FFN width, SwiGLU and no extra norms). The same matrix layouts and
//! product shaders run here, unfused:
//!
//! - Q4_0 matrices in the tuned path's `MatQ4_0T` (4 rows' words of a
//!   32-value piece interleaved), any other format in the same kind of
//!   layout, [`MatQT`] (either way one copy of the weights for the prompt
//!   and decode), or in `qx_gemv`'s [`super::MatQ`] without int8;
//! - decode: `q4_0_gemv_t_q8` (and `q4_0_gemv_t4_q8` for tall matrices)
//!   for the `MatQ4_0T` matrices, whose lanes run along the row dimension,
//!   where that layout is contiguous, with x in 8 bits (matrices with few
//!   rows split each row's blocks over 2–8 threads,
//!   `Gpu::q4_0_gemv_t_split`); `q4_0_gemv_t`, the same with x in f32,
//!   without int8 dot products or with `Options::q4_decode_f32`;
//!   the other formats' layer matrices `qx_gemv_t_q8`, the same on
//!   `MatQT`'s layout; the classifier `qx_gemv_q8`; x is quantized to 8 bits
//!   once per product (`quant_x`). Without int8 dot products (and with
//!   `Options::decode_f32`) `qx_gemv`;
//! - a prompt's products: Q4_0 matrices through `q4_0_gemm_q8` (int8 dot
//!   products, x quantized by `quant_x` with `PAIRS`), the other formats
//!   through `qx_gemm_q8`; `Options::f32_gemm` keeps every product in f32
//!   (`qx_gemm`) for the A/B. (A row-major sibling of the GEMM was measured at 1.6-6.5x
//!   slower on the Adreno for these shapes and is not kept.)
//! - attention: a prompt in one pass through `attention_flash_gemma.comp`
//!   (online softmax, f16 K/V in shared memory, 256 threads over pairs of
//!   (token, query head): 16 values a thread, and all `n_heads / n_kv`
//!   query heads of a K/V head share the staged positions), so its batch
//!   is 256 at any depth; decode through `attention_gqa.comp` +
//!   `attention_merge.comp` (one workgroup per K/V head and 64-position
//!   chunk for its whole query group; `attention.comp`, one per query
//!   head, where the shape does not fit or with `Options::attn_per_head`).
//!   The sliding window is a start position on a full-length cache
//!   (no ring), and layers 15–34 read the cache of their source layer;
//! - between the int8 products, the norms, adds and gates in one pass each
//!   with the quantization of the next product's x (`norm_add_quant.comp`,
//!   `geglu_quant.comp`), for both passes, where every layer matrix takes
//!   8-bit activations;
//! - otherwise Gemma's own steps through `qkv_norm.comp`, `geglu.comp`,
//!   `norm_add.comp` and `softcap.comp`.
//!
//! The CPU does per token what it can do cheaply and the GPU cannot hold:
//! the embedding row (× √dim), written into the shared buffers with the
//! RoPE tables, as the uniform path writes its embedding. The per-layer
//! inputs are the GPU's, for a prompt's batch and decode's token alike: the
//! table's projection as one Q8_0 product, then the per-layer norm, table
//! row add and 1/√2 (`ple_finish.comp`), with the 1.3 GB table's rows
//! dequantized on the CPU. (`Options::ple_cpu`, and the f32 paths, keep
//! decode's on the CPU, [`crate::model::transformer::ple_inputs`].)
//!
//! The classifier (Q8_0, shared with the token embedding) is on
//! `qx_gemv`'s layout: one copy for the prompt's f32 product and decode's
//! int8 GEMV (a `MatQ4_0T`-style int8 copy would add ~445 MB).
//!
//! Not here yet: the f16 products (they need the transpose layout too),
//! the few-token pass (lookup), the hybrid CPU prefill.

use super::{AMAX_GROUPS, Mat, gemv_r, parts, per_stage, push};
use crate::kernels::vulkan::{AttnGemmBinds, AttnGemmShape, Bound, Buffer, Commands, Gpu, Kernel, MatQT, Recorder, Result, groups_for};
use crate::model::Config;
use crate::model::transformer::Weights;
use crate::weight::Weight;
use std::ops::Range;

/// What a layer does between the residual stream and the MLP.
enum Mixer {
    Attn(Attn),
    Conv(Conv),
}

/// An attention layer's matrices, cache position and bound kernels.
struct Attn {
    /// q (and k, v when the layer owns its cache) stacked, one part per
    /// format with the byte offset of its rows in `qkv`; the gate's rows
    /// (LFM3) follow v.
    qkv: Vec<(Mat, usize)>,
    wo: Mat,
    /// Row length of q/k/v (and the gate's rows) in `qkv`.
    qkv_dim: usize,
    hs: usize,
    /// Float offset of the cache this layer reads (its own or its source's).
    cache_off: usize,
    own: bool,
    window: usize,
    /// This layer's rotation table: first pair in a token's tables, pairs.
    rot_off: usize,
    pairs: usize,
    qkv_v: Vec<Bound>,
    qkv_m: Vec<Bound>,
    /// The int8 products' bindings, per part; `None` where the matrix is not
    /// Q4_0 (or int8 is off).
    qkv_i8: Vec<Option<Bound>>,
    post: Bound,
    /// Decode attention: `attention_gqa.comp` when `attn_kv` (dispatched
    /// per K/V head), else `attention.comp` (per query head).
    attn: Bound,
    attn_kv: bool,
    merge: Bound,
    /// The prompt's attention in one pass (`attention_flash_gemma.comp`).
    flash: Bound,
    wo_v: Bound,
    wo_m: Bound,
    wo_i8: Option<Bound>,
    /// The output gate's kernel and its float offset in a token's `qkv` row.
    gate: Option<(Bound, usize)>,
}

/// A gated short-convolution layer (LFM3): in_proj, the taps and the state,
/// out_proj.
struct Conv {
    inp: Mat,
    out: Mat,
    _taps: Buffer,
    /// Float offset of this layer's 6 × dim state rows.
    state_off: usize,
    width: usize,
    in_v: Bound,
    in_m: Bound,
    in_i8: Option<Bound>,
    out_v: Bound,
    out_m: Bound,
    out_i8: Option<Bound>,
    conv: Bound,
}

/// One layer's common buffers and bound kernels.
struct Layer {
    mixer: Mixer,
    gate_up: Vec<(Mat, usize)>,
    down: Mat,
    hidden: usize,
    out_scale: f32,
    norm1: Bound,
    add_attn: Bound,
    norm2: Bound,
    gate_up_v: Vec<Bound>,
    gate_up_m: Vec<Bound>,
    gate_up_i8: Vec<Option<Bound>>,
    glu: Bound,
    down_v: Bound,
    down_m: Bound,
    down_i8: Option<Bound>,
    add_ffn: Bound,
    /// The per-layer block's matrices (Gemma 4; absent without PLE).
    inp_gate: Option<Mat>,
    proj: Option<Mat>,
    /// The per-layer block's bindings (Gemma 4; absent without PLE).
    has_ple: bool,
    pg_v: Option<Bound>,
    pg_m: Option<Bound>,
    pg_i8: Option<Bound>,
    ple_glu: Option<Bound>,
    proj_v: Option<Bound>,
    proj_m: Option<Bound>,
    proj_i8: Option<Bound>,
    add_ple: Option<Bound>,
    /// The fused steps ([`GemmaGpu::fuse`]).
    fused: Option<Fused>,
}

/// A layer's element-wise steps in one pass each with the quantization of
/// what the next int8 product reads: `norm_add_quant.comp` for the norm, the
/// add and the next norm, `geglu_quant.comp` for the gates.
struct Fused {
    /// The post-attention norm and add, then the FFN's norm.
    attn: Bound,
    /// gelu(gate) · up.
    glu: Bound,
    /// The post-FFN norm and add; then the per-layer gate's input (x), or
    /// without PLE the next layer's norm (absent in the last layer).
    ffn: Option<Bound>,
    /// gelu(per-layer gate) · the per-layer input.
    ple_glu: Option<Bound>,
    /// The per-layer norm, add and scale, then the next layer's norm
    /// (absent in the last layer).
    ple: Option<Bound>,
}

/// Gemma 4's per-layer inputs on the GPU: the table's projection as one
/// product over the batch (or decode's one token), then the per-layer norm,
/// table add and 1/√2 (`ple_finish.comp`).
struct PleGpu {
    /// `[n_layers · ple_dim, dim]` (Q8_0 for the shipping files; a
    /// re-quantized file keeps its format). With int8 products, in
    /// `qx_gemm_q8`'s layout (`MatQT::new_paired`, x quantized by `qx_x`),
    /// else `qx_gemv`'s for the f32 `qx_gemm`. One copy either way: decode's
    /// `qx_gemv_t_q8` reads the same layout.
    proj: PleProj,
    /// `proj · x` over the batch, into the projection's output.
    gemm: Bound,
    /// Decode's one-token `proj · x` (`qx_gemv_t_q8`), on `gemm`'s buffers; none where the projection is in f32 or
    /// with `Options::ple_cpu` / `decode_f32`, and the CPU computes decode's
    /// per-layer inputs ([`crate::model::transformer::ple_inputs`]).
    gemv: Option<Kernel>,
    finish: Bound,
    /// The batch's dequantized table rows (CPU-written), `[batch_row]`.
    table: Buffer,
    /// The projection's output, `[batch_row]`.
    _out: Buffer,
    /// `n_layers · ple_dim`: a token's row of both buffers and the
    /// projection's rows.
    row: usize,
}

/// A product input's quantization to 8 bits (`quant_x.comp`): `pairs`,
/// in the nibble-pair order, for the prompt's int8 GEMM (into `xq`);
/// `plain`, for decode's `qx_gemv_q8` (into `xqd`), when decode's products
/// of the matrices on `qx_gemv`'s layout are int8.
struct QIn {
    pairs: Bound,
    plain: Option<Bound>,
}

enum PleProj {
    F32(Mat),
    Q8(MatQT),
}

/// Layers a submit of the prompt pass where the driver has no watchdog for
/// long ones (the Adreno): fewer submits, with enough of them that the CPU
/// still records ahead of the GPU.
pub const LAYERS_PER_SUBMIT: usize = 8;

/// The most rows [`GemmaGpu::forward_few_with`] takes in one pass.
pub const FEW_ROWS: usize = 4;

/// The few-row int8 product takes a thread 4 rows from this many rows up
/// (LFM3-Duplex on the Adreno 830, two rows, three alternating runs: in_proj's
/// 6144 2.3–2.7 → 1.9–2.0 ms, gate/up's 15360 8.9–10.7 → 8.0–8.7; the
/// 2048-row matrices slower, down 4.8 → 8.4).
const GEMV4_ROWS: usize = 4096;

pub struct GemmaGpu {
    pub config: Config,
    /// Tokens per [`GemmaGpu::forward_batch`].
    pub batch: usize,
    weights: Weights,
    x: Buffer,
    /// The normed rows the products read; after a decode step, row 0 is the
    /// final norm's output ([`GemmaGpu::hidden`]).
    xb: Buffer,
    ple_in: Buffer,
    /// The prompt's per-layer inputs on the GPU; absent without PLE.
    ple: Option<PleGpu>,
    /// The prompt's activations quantized to 8 bits (`quant_x.comp`, with
    /// `PAIRS`), for the int8 products; one product's input at a time. Kept
    /// alive for the bindings, which hold handles only.
    _xq: Buffer,
    qx_xb: QIn,
    qx_att: QIn,
    qx_hg: QIn,
    qx_x: QIn,
    qx_pg2: QIn,
    /// Decode's products of the matrices on `qx_gemv`'s layout (every
    /// format but `MatQ4_0T`, the classifier included) with x quantized to
    /// 8 bits and int8 dot products (`qx_gemv_q8.comp`), where the GPU has
    /// them and unless `Options::decode_f32`, as `GpuModel` decodes.
    dec_i8: bool,
    /// Those products with 32 lanes a row whatever its length
    /// (`Options::gemv_lanes32`), else [`Gpu::qx_gemv_q8_lanes`].
    gemv_lanes32: bool,
    /// Decode's `MatQ4_0T` products in int8 too (`q4_0_gemv_t_q8`, from
    /// [`GemmaGpu::gemv4_rows`] rows up `q4_0_gemv_t4_q8`), on the prompt's
    /// quantized x; else `q4_0_gemv_t` in f32.
    q4_dec_i8: bool,
    gemv4_rows: usize,
    /// The prompt's products through `q4_0_gemm_q8.comp` (int8, x in 8
    /// bits) where the matrices are Q4_0 and the GPU has int8 dot products;
    /// `Options::f32_gemm` keeps `qx_gemm.comp` on its own layout instead.
    i8: bool,
    /// LFM3's conv states, six `u` rows a conv layer at each layer's
    /// `state_off`; empty for Gemma 4.
    conv_state: Buffer,
    /// The KV cache, keys and values, every attention layer that owns one
    /// at `cache_off` (shared layers read their source's); kept here so
    /// [`GemmaGpu::download_cache`] can read it after the prompt.
    kc: Buffer,
    vc: Buffer,
    /// `kc` and `vc` hold f16 ([`super::Options::kv_f16`]).
    kv_f16: bool,
    /// The prompt's attention as plain products (the default for one K/V
    /// head with fp16; `Options::attn_flash` keeps the one-pass shader),
    /// with its five buffers (`Gpu::attn_gemm_sizes`).
    attn_gemm: Option<(AttnGemmBinds, [Buffer; 5])>,
    logits: Buffer,
    logits_all: Option<Buffer>,
    params: Buffer,
    best: Buffer,
    step: Commands,
    /// [`GemmaGpu::forward_few_with`]'s passes, recorded at first use, by
    /// the number of rows (index n − 2).
    few_steps: Vec<Option<(Commands, Vec<&'static str>)>>,
    /// The few-row products, `q4_0_gemv_t` for (split, rows).
    few_ks: Vec<((u32, u32), Kernel)>,
    /// The few-row pass's grouped-query attention, by rows (index n − 2),
    /// where the decode attention is `attention_gqa`.
    few_attn: Vec<Kernel>,
    /// Whether the few-row pass runs this model: every layer's matrix in
    /// [`Mat::Q4_0T`]'s layout, no per-layer embeddings.
    pub few_ok: bool,
    /// The few-row products in int8, `q4_0_gemv_t_q8` for (split, rows),
    /// where the GPU has int8 dot products (else `few_ks`, in f32).
    few_ks8: Vec<((u32, u32), Kernel)>,
    /// The same with a thread 4 rows (`q4_0_gemv_t4_q8`), for matrices of
    /// at least [`GEMV4_ROWS`] rows.
    few_ks8_4: Vec<((u32, u32), Kernel)>,
    /// The element-wise steps between the int8 products run fused
    /// ([`Fused`]): every layer matrix takes the same 8-bit x (`MatQ4_0T` or
    /// `MatQT`) in both passes, and not with `Options::no_fuse`.
    fuse: bool,
    /// Tokens a thread in the Q4_0 prompt product (8, or 16 with
    /// `Options::gemm_tile16`).
    gemm_nt: usize,
    /// Layers a submit in the prompt pass.
    submit_layers: usize,
    /// `Options::all_chunks`.
    all_chunks: bool,
    stages: Vec<&'static str>,
    profile: bool,
    pub batch_profile: Vec<(&'static str, f64)>,
    pub spin: bool,
    layers: Vec<Layer>,
    cls: Mat,
    fnorm: Bound,
    cls_v: Bound,
    cls_m: Option<Bound>,
    cap: Bound,
    cap_all: Option<Bound>,
    amax: Bound,
    /// Pairs of RoPE tables per token: every distinct (head size, θ, scaling)
    /// once.
    rot_stride: usize,
    /// The distinct tables: (head size, θ, first pair).
    rot_kinds: Vec<(usize, f32, usize, Vec<f32>)>,
    _keep: Vec<Buffer>,
    _kernels: Vec<Kernel>,
}

/// Every matrix: Q4_0 in `MatQ4_0T` when `t` (one copy for the prompt's
/// int8 GEMM and the decode GEMV written for it); the other formats (and
/// Q4_0 without `t`) in the same kind of layout, `MatQT`, when `qt`; else in
/// `qx_gemv`'s (the f32 prompt).
fn mat(gpu: &Gpu, ws: &[(&Weight, usize)], what: &str, t: bool, qt: bool) -> Result<Mat> {
    match ws[0].0 {
        Weight::Q4_0(_) if t => Mat::new_t(gpu, ws, what),
        _ if qt => Mat::new_qt(gpu, ws, what),
        _ => Mat::new_qx(gpu, ws, what),
    }
}

impl GemmaGpu {
    pub fn with(gpu: &Gpu, config: Config, mut weights: Weights, opt: super::Options) -> Result<GemmaGpu> {
        // No shader reads an F32 matrix: Q4_K_M's per-layer ones go to Q8_0.
        weights.ple_to_q8_0(&config);
        // The per-layer table's projection is this path's own prompt product
        // (the CPU keeps it F32 unless `--ple-q8`): Q8_0 too.
        weights.ple_table_to_q8_0(config.dim);
        let c = &config;
        let dim = c.dim;
        // PLE is Gemma 4's; LFM3 has none (`ple_dim == 0`).
        let (nl, pd) = (c.n_layers, c.ple_dim);
        let has_ple = pd > 0;
        if has_ple && weights.ple.is_none() {
            return Err("the GPU's per-layer path needs the per-layer embedding table when `ple_dim` is set".into());
        }
        let max_hs = (0..nl).map(|l| c.head_dim_of(l)).max().unwrap();
        let max_q = c.max_q_dim();
        let max_hid = c.max_hidden();
        // LFM3's gate rows follow k and v in the qkv row.
        let gate_rows = |l: usize| if weights.layers[l].attention().and_then(|a| a.gate.as_ref()).is_some() { c.n_heads } else { 0 };
        let max_qkv =
            (0..nl).filter(|&l| c.is_attention(l)).map(|l| c.q_dim(l) + if c.owns_kv(l) { 2 * c.kv_dim_of(l) } else { 0 } + gate_rows(l)).max().unwrap();
        // A conv layer's in_proj writes 3 · dim rows per token.
        let max_work = max_qkv.max(if c.has_conv() { 3 * dim } else { 0 });
        // Prompt batch: flash attention keeps no partial results, so it is
        // 256 whatever the depth (capped by the cache), as the tuned path's
        // BATCH. Decode still writes `parts` (one token's chunks).
        let batch = 256.min(c.seq_len);
        let chunks_all = c.seq_len.div_ceil(64);
        let parts_per_token = c.n_heads * chunks_all * (max_hs + 2);
        let _ = opt.repeat;
        // The int8 prompt products (and the transposed Q4_0 layout one copy
        // of which serves them and the decode GEMV); Options::f32_gemm
        // keeps the f32 shaders on qx_gemv's layout.
        let i8 = gpu.info.int_dot && !opt.f32_gemm;
        let dec_i8 = gpu.info.int_dot && !opt.decode_f32;
        // (`few_f32`'s pass runs on the decode products' sets, with x in f32.)
        let q4_dec_i8 = i8 && dec_i8 && !opt.few_f32 && !opt.q4_decode_f32;
        // The other formats on the int8 prompt GEMM's layout, for both passes.
        let qt = i8 && dec_i8 && !opt.kquant_qx;
        let gemv4_rows = if opt.gemv4_rows > 0 { opt.gemv4_rows } else { GEMV4_ROWS };

        let f32buf = |v: &[f32]| -> Result<Buffer> {
            let mut b = gpu.buffer(v.len().max(1) * 4)?;
            b.as_mut_slice::<f32>()[..v.len()].copy_from_slice(v);
            Ok(b)
        };
        let zeros = |n: usize| f32buf(&vec![0.0; n]);
        let mut kernels_extra: Vec<Kernel> = Vec::new();

        // Activations: one row per token of a batch; decode uses row 0.
        let x = zeros(batch * dim)?;
        let xb = zeros(batch * dim)?;
        let att = zeros(batch * max_q)?;
        let tmp = zeros(batch * dim)?;
        let qkv = zeros(batch * max_work)?;
        let hb12 = zeros(batch * 2 * max_hid)?;
        let hg = zeros(batch * max_hid)?;
        let (pg, pg2) = (zeros(batch * pd)?, zeros(batch * pd)?);
        let ple_in = zeros(batch * nl * pd)?;
        // The prompt's int8 products: x quantized to 8 bits into one buffer
        // (48 bytes a 32-value piece), with the tuned path's nibble-pair
        // order, into the `MatQ4_0T` product.
        let max_width = dim.max(max_hid).max(max_q).max(pd);
        // Rows padded to a multiple of 8: the int8 GEMM reads a token
        // group's eight rows even when the last batch is not a multiple of
        // 8.
        let xq = zeros(Gpu::f16t_pad(batch) * max_width.div_ceil(32) * 12)?;
        // Decode's one token in 8 bits, in `qx_gemv_q8`'s order.
        let xqd = zeros(max_width.div_ceil(32) * 12)?;

        // Gemma 4's per-layer inputs for a prompt: one Q8_0 product of the
        // batch's embeddings, then the per-layer norm and table add. The
        // table stays on the CPU (1.3 GB); its rows for a batch are
        // dequantized into `table` before the product runs.
        let mut ple_kernels = Vec::new();
        let (ple, gain) = match weights.ple.as_ref() {
            Some(p) if has_ple => {
                let row = nl * pd;
                let (out, table) = (zeros(batch * row)?, zeros(batch * row)?);
                let gain = f32buf(&p.proj_norm)?;
                // int8 (x quantized by `qx_x`) where the products are; the
                // f32 `qx_gemm` otherwise (and with `Options::f32_gemm`).
                let (proj, gemm_k, gemm) = match i8.then(|| MatQT::new_paired(gpu, &p.proj, row)) {
                    Some(m) => {
                        let m = m.map_err(|e| format!("per-layer proj: {e}"))?;
                        let k = gpu.qx_gemm_q8_kernel(m.ty, false)?;
                        let b = k.bind(gpu, &[&m.q, &m.s, &xq, &out])?;
                        (PleProj::Q8(m), k, b)
                    }
                    None => {
                        let m = mat(gpu, &[(&p.proj, row)], "per-layer proj", false, false)?;
                        let k = gpu.qx_gemm_kernel(m.ty(), false, false)?;
                        let [q, d] = m.bufs();
                        let b = k.bind(gpu, &[q, d, &x, &out])?;
                        (PleProj::F32(m), k, b)
                    }
                };
                let gemv = match &proj {
                    PleProj::Q8(m) if dec_i8 && !opt.ple_cpu => {
                        let split = Gpu::qx_gemv_t_split(row);
                        Some(gpu.qx_gemv_t_q8_kernel(m.ty, split)?)
                    }
                    _ => None,
                };
                let finish_k = gpu.ple_finish_kernel()?;
                let finish = finish_k.bind(gpu, &[&out, &table, &gain, &ple_in])?;
                ple_kernels.extend([gemm_k, finish_k]);
                (Some(PleGpu { proj, gemm, gemv, finish, table, _out: out, row }), Some(gain))
            }
            _ => (None, None),
        };

        let quant_k = gpu.quant_xp_kernel(false)?;
        let quant_d = if dec_i8 { Some(gpu.quant_x_kernel(false)?) } else { None };
        let qin = |b: &Buffer| -> Result<QIn> {
            Ok(QIn { pairs: quant_k.bind(gpu, &[b, &xq])?, plain: quant_d.as_ref().map(|k| k.bind(gpu, &[b, &xqd])).transpose()? })
        };
        let (qx_xb, qx_att, qx_hg, qx_x, qx_pg2) = (qin(&xb)?, qin(&att)?, qin(&hg)?, qin(&x)?, qin(&pg2)?);
        let gemm_nt = if opt.gemm_tile16 { 16 } else { 8 };
        let gemm_i8 = match i8 {
            true if opt.gemm_stream || opt.gemm_tile16 => Some(gpu.q4_0_gemm_q8_t_kernel(opt.gemm_stream, gemm_nt as u32)?),
            true => Some(gpu.q4_0_gemm_q8_kernel(false)?),
            false => None,
        };
        let i8b = |m: &Mat, out: (&Buffer, usize), stride: usize| -> Result<Option<Bound>> {
            match (m, &gemm_i8) {
                // `q4_0_gemm_q8` has no output stride; `mat_parts` keeps a
                // mixed stack on qx_gemv's layout, so a MatQ4_0T part is
                // always the whole row.
                (Mat::Q4_0T(_), Some(k)) => {
                    debug_assert_eq!(m.rows(), stride, "a MatQ4_0T part is never one column of a wider row");
                    let [q, d] = m.bufs();
                    Ok(Some(k.bind_at(gpu, &[(q, 0), (d, 0), (&xq, 0), out])?))
                }
                _ => Ok(None),
            }
        };
        let cached = |n: usize| {
            use ash::vk::MemoryPropertyFlags as M;
            match gpu.buffer_with(n * 4, M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED) {
                Ok(b) => Ok(b),
                Err(_) => zeros(n),
            }
        };
        let logits = cached(c.vocab_size)?;
        let logits_all = if opt.all_logits { Some(cached(batch * c.vocab_size)?) } else { None };

        // The cache: full length for every attention layer that owns one
        // (sliding layers too: the window is a start position, not a ring).
        // Conv layers have none.
        let mut cache_off = vec![0usize; nl];
        let mut total = 0;
        for l in 0..nl {
            if c.is_attention(l) && c.owns_kv(l) {
                cache_off[l] = total;
                total += c.seq_len * c.kv_dim_of(l);
            }
        }
        for l in 0..nl {
            if c.is_attention(l) {
                cache_off[l] = cache_off[c.kv_source_of(l)];
            }
        }
        // f16 or f32 (`kv_f16`; zeroed as f32 words: zeros either way).
        let kv16 = opt.kv_f16.unwrap_or(gpu.info.fp16);
        let kv_words = if kv16 { total.div_ceil(2) } else { total };
        let (kc, vc) = (zeros(kv_words)?, zeros(kv_words)?);

        // The conv state: six rows per channel per conv layer.
        let mut conv_off = vec![0usize; nl];
        let mut conv_total = 0;
        for l in 0..nl {
            if !c.is_attention(l) {
                conv_off[l] = conv_total;
                conv_total += 6 * dim;
            }
        }
        let conv_state = zeros(conv_total)?;
        let parts_buf = zeros(FEW_ROWS * parts_per_token)?;

        // RoPE tables per token: one per distinct (head size, θ, scaling).
        let mut rot_kinds: Vec<(usize, f32, usize, Vec<f32>)> = Vec::new();
        let mut rot_stride = 0;
        for l in 0..nl {
            if !c.is_attention(l) {
                continue;
            }
            let (hs, theta) = (c.head_dim_of(l), c.rope(l).theta);
            let freqs = &c.rope(l).freqs;
            match rot_kinds.iter().find(|&&(h, t, _, _)| h == hs && t == theta) {
                Some((_, _, _, f)) if f != freqs => {
                    return Err(format!("layers with head size {hs} and θ {theta} differ in RoPE scaling; the GPU has one table per (head size, θ)"));
                }
                Some(_) => {}
                None => {
                    rot_kinds.push((hs, theta, rot_stride, freqs.clone()));
                    rot_stride += hs / 2;
                }
            }
        }
        let params = zeros(4 + batch * 2 * rot_stride)?;

        let rms = Kernel::new(gpu, crate::spirv!("rmsnorm"), 3, 12)?;
        if kv16 && !gpu.info.fp16 {
            return Err("an f16 KV cache needs 16-bit storage buffers and fp16 arithmetic".into());
        }
        let post = Kernel::new(gpu, if kv16 { crate::spirv!("qkv_norm_kv16") } else { crate::spirv!("qkv_norm") }, 6, 48)?;
        let attn = Kernel::new(gpu, if kv16 { crate::spirv!("attention_kv16") } else { crate::spirv!("attention") }, 5, 28)?;
        // The grouped-query decode attention, for the layers whose head
        // size it takes (Gemma 4: 256 and 512; LFM3: 64).
        let gqa_fits = |hs: usize| !opt.attn_per_head && Gpu::attention_gqa_fits(c.n_heads, c.n_kv_heads, hs);
        let gqa_hs = (0..c.n_layers).filter(|&l| c.is_attention(l) && gqa_fits(c.head_dim_of(l))).map(|l| c.head_dim_of(l)).max();
        let attn_gqa = match gqa_hs {
            Some(hs) => Some(gpu.attention_gqa_n_kernel((c.n_heads / c.n_kv_heads) as u32, hs as u32, 1, kv16)?),
            None => None,
        };
        let merge = Kernel::new(gpu, crate::spirv!("attention_merge"), 3, 12)?;
        let flash = gpu.attention_flash_gemma_kv_kernel(opt.flash_sub, kv16)?;
        let geglu = Kernel::new(gpu, crate::spirv!("geglu"), 3, 16)?;
        let silu = u32::from(c.activation == crate::model::config::Activation::SwiGlu);
        let glu = Kernel::with_spec(gpu, crate::spirv!("geglu"), 3, 16, &[silu])?;
        let conv = Kernel::new(gpu, crate::spirv!("short_conv"), 5, 16)?;
        let gate = Kernel::new(gpu, crate::spirv!("gate_heads"), 2, 16)?;
        let norm_add = Kernel::new(gpu, crate::spirv!("norm_add"), 3, 12)?;
        let softcap = Kernel::new(gpu, crate::spirv!("softcap"), 1, 8)?;
        let argmax = Kernel::new(gpu, crate::spirv!("argmax"), 3, 8)?;

        let mut gemv_ks: Vec<((u32, u32, bool), Kernel)> = Vec::new();
        let mut gemv8_ks: Vec<((u32, u32), Kernel)> = Vec::new();
        let mut gemvt_ks: Vec<((bool, u32), Kernel)> = Vec::new();
        // Keyed by the format and its `Gpu::qx_gemv_t_split`.
        type TKey = (u32, (u32, u32));
        let mut gemvqt_ks: Vec<(TKey, Kernel)> = Vec::new();
        let mut gemv = |m: &Mat, x_in: &Buffer, out: (&Buffer, usize)| -> Result<Bound> {
            if let Mat::QT(q) = m {
                let key = (q.ty, Gpu::qx_gemv_t_split(q.rows));
                let i = match gemvqt_ks.iter().position(|(k, _)| *k == key) {
                    Some(i) => i,
                    None => {
                        gemvqt_ks.push((key, gpu.qx_gemv_t_q8_kernel(key.0, key.1)?));
                        gemvqt_ks.len() - 1
                    }
                };
                return gemvqt_ks[i].1.bind_at(gpu, &[(&q.q, 0), (&q.s, 0), (&xq, 0), out]);
            }
            // For a MatQ4_0T, the second word is the split along the blocks.
            let t = matches!(m, Mat::Q4_0T(_));
            // Int8 decode: x is `xqd`, whichever buffer it was quantized from.
            if dec_i8 && !t {
                let key = (m.ty(), if opt.gemv_lanes32 { 32 } else { Gpu::qx_gemv_q8_lanes(m.nb()) });
                let i = match gemv8_ks.iter().position(|(k, _)| *k == key) {
                    Some(i) => i,
                    None => {
                        gemv8_ks.push((key, gpu.qx_gemv_q8_lanes_kernel(key.0, false, 1, key.1)?));
                        gemv8_ks.len() - 1
                    }
                };
                let [q, d] = m.bufs();
                return gemv8_ks[i].1.bind_at(gpu, &[(q, 0), (d, 0), (&xqd, 0), out]);
            }
            if q4_dec_i8 && t {
                // A thread 4 rows for the tall matrices (16-byte loads), else
                // one row (enough threads), as the few-row pass.
                let g4 = m.rows() >= gemv4_rows;
                let key = (g4, Gpu::q4_0_gemv_t_split(if g4 { m.rows() / 4 } else { m.rows() }));
                let i = match gemvt_ks.iter().position(|(k, _)| *k == key) {
                    Some(i) => i,
                    None => {
                        gemvt_ks.push((key, if g4 { gpu.q4_0_gemv_t4_q8_kernel(key.1, 1)? } else { gpu.q4_0_gemv_t_q8_kernel(key.1, 1)? }));
                        gemvt_ks.len() - 1
                    }
                };
                let [q, d] = m.bufs();
                return gemvt_ks[i].1.bind_at(gpu, &[(q, 0), (d, 0), (&xq, 0), out]);
            }
            let split = if opt.gemv_unsplit { 1 } else { Gpu::q4_0_gemv_t_split(m.rows()) };
            let key = (m.ty(), if t { split } else { gemv_r(m.rows()) }, t);
            let i = match gemv_ks.iter().position(|(k, _)| *k == key) {
                Some(i) => i,
                None => {
                    let k = if key.2 { gpu.q4_0_gemv_t_kernel(key.1)? } else { gpu.qx_gemv_kernel(key.0, key.1, false, false, false)? };
                    gemv_ks.push((key, k));
                    gemv_ks.len() - 1
                }
            };
            let [q, d] = m.bufs();
            if key.2 {
                gemv_ks[i].1.bind_at(gpu, &[(q, 0), (d, 0), (x_in, 0), out])
            } else {
                gemv_ks[i].1.bind_at(gpu, &[(q, 0), (d, 0), (x_in, 0), out, (x_in, 0)])
            }
        };
        let mut gemm_ks: Vec<(u32, Kernel)> = Vec::new();
        let mut gemmqt_ks: Vec<(u32, Kernel)> = Vec::new();
        let mut gemm = |m: &Mat, x_in: &Buffer, out: (&Buffer, usize)| -> Result<Bound> {
            if let Mat::QT(q) = m {
                let i = match gemmqt_ks.iter().position(|(k, _)| *k == q.ty) {
                    Some(i) => i,
                    None => {
                        gemmqt_ks.push((q.ty, gpu.qx_gemm_q8_kernel(q.ty, false)?));
                        gemmqt_ks.len() - 1
                    }
                };
                return gemmqt_ks[i].1.bind_at(gpu, &[(&q.q, 0), (&q.s, 0), (&xq, 0), out]);
            }
            let i = match gemm_ks.iter().position(|(k, _)| *k == m.ty()) {
                Some(i) => i,
                None => {
                    gemm_ks.push((m.ty(), gpu.qx_gemm_kernel(m.ty(), false, false)?));
                    gemm_ks.len() - 1
                }
            };
            let [q, d] = m.bufs();
            gemm_ks[i].1.bind_at(gpu, &[(q, 0), (d, 0), (x_in, 0), out])
        };

        // A stack whose members differ in format is split by `parts`; its
        // Q4_0 part must then not take `MatQ4_0T` (q4_0_gemm_q8 has no
        // output stride, and qx_gemm cannot read that layout), so a mixed
        // stack takes the multi-format shaders' layouts throughout.
        let mat_parts = |ws: &[(&Weight, usize)], what: &str| -> Result<Vec<(Mat, usize)>> {
            let uniform = ws.iter().all(|(w, _)| w.format_name() == ws[0].0.format_name());
            parts(gpu, ws, what, |ws| mat(gpu, ws, what, i8 && uniform, qt))
        };

        let mut layers = Vec::new();
        let mut keep_norms = Vec::new();
        // Ahead of the layers: a layer's last fused step reads the next one's.
        let attn_norms: Vec<Buffer> = weights.layers.iter().map(|lw| f32buf(&lw.attn_norm)).collect::<Result<_>>()?;
        let fuse_ks = if q4_dec_i8 && !opt.no_fuse {
            Some((
                gpu.norm_add_quant_kernel(dim, true)?,
                gpu.norm_add_quant_kernel(dim, false)?,
                gpu.geglu_quant_kernel(silu != 0)?,
                gpu.geglu_quant_kernel(false)?,
            ))
        } else {
            None
        };
        // Whether a matrix reads the shared 8-bit x in both passes.
        let pairs_i8 = |m: &Mat| matches!(m, Mat::Q4_0T(_) | Mat::QT(_));
        for (l, lw) in weights.layers.iter().enumerate() {
            let what = |s: &str| format!("layer {l} {s}");
            let hid = c.hidden_of(l);
            let p = if has_ple { Some(lw.ple.as_ref().ok_or_else(|| what("has no per-layer block"))?) } else { None };
            let need = |n: &Option<crate::aligned::AlignedBuf>, s: &str| n.as_ref().ok_or_else(|| what(s)).and_then(|b| f32buf(b));
            let (attn_norm, ffn_norm) = (&attn_norms[l], f32buf(&lw.ffn_norm)?);
            let post_attn = need(&lw.post_attn_norm, "has no post-attention norm")?;
            let post_ffn = need(&lw.post_ffn_norm, "has no post-FFN norm")?;
            let post_ple = match p {
                Some(p) => Some(f32buf(&p.post_norm)?),
                None => None,
            };
            let gate_up = mat_parts(&[(&lw.w_gate, hid), (&lw.w_up, hid)], &what("w_gate/w_up"))?;
            let down = mat(gpu, &[(&lw.w_down, dim)], &what("w_down"), i8, qt)?;
            let inp_gate = match p {
                Some(p) => Some(mat(gpu, &[(&p.inp_gate, pd)], &what("inp_gate"), i8, qt)?),
                None => None,
            };
            let proj = match p {
                Some(p) => Some(mat(gpu, &[(&p.proj, dim)], &what("proj"), i8, qt)?),
                None => None,
            };
            let gate_up_v = gate_up.iter().map(|(m, at)| gemv(m, &xb, (&hb12, *at))).collect::<Result<_>>()?;
            let gate_up_m = gate_up.iter().map(|(m, at)| gemm(m, &xb, (&hb12, *at))).collect::<Result<_>>()?;
            let gate_up_i8 = gate_up.iter().map(|(m, at)| i8b(m, (&hb12, *at), 2 * hid)).collect::<Result<_>>()?;
            let glu_b = glu.bind_at(gpu, &[(&hb12, 0), (&hb12, 4 * hid), (&hg, 0)])?;
            let down_v = gemv(&down, &hg, (&tmp, 0))?;
            let down_m = gemm(&down, &hg, (&tmp, 0))?;
            let down_i8 = i8b(&down, (&tmp, 0), dim)?;

            let mixer = match c.kind(l) {
                crate::model::config::LayerKind::Attention { .. } => {
                    let a = lw.attention().ok_or_else(|| what("is not attention"))?;
                    // The prompt's one-pass attention covers head sizes in
                    // 16-value parts, up to 512, with a workgroup per K/V
                    // head group (256 threads / (hs/16) pairs, its
                    // n_heads/n_kv query heads).
                    let (hs_l, g) = (c.head_dim_of(l), c.n_heads / c.n_kv_heads);
                    // The workgroup is `parts = hs/16` lanes a pair, `256/parts`
                    // pairs, `g` heads a pair: all three divisions must be
                    // exact, `parts` a power of two (the XOR reduction), and
                    // the pair inside one subgroup.
                    let lanes = (hs_l / 16) as u32;
                    if !hs_l.is_multiple_of(16)
                        || hs_l > 512
                        || !lanes.is_power_of_two()
                        || 256 % lanes != 0
                        || g == 0
                        || !(256 / lanes as usize).is_multiple_of(g)
                        || lanes > gpu.info.subgroup_size
                        || !gpu.info.subgroup_size.is_multiple_of(lanes)
                    {
                        return Err(what(&format!(
                            "head size {hs_l} with {g} query heads a K/V head is not covered by the flash shader ({} lanes a pair, subgroup {} lanes)",
                            lanes, gpu.info.subgroup_size
                        )));
                    }
                    let (hs, qd, kvd, own) = (c.head_dim_of(l), c.q_dim(l), c.kv_dim_of(l), c.owns_kv(l));
                    let mut ws = vec![(&a.wq, qd)];
                    if own {
                        let (wk, wv) = a.kv().ok_or_else(|| what("owns its cache but has no K/V"))?;
                        ws.extend([(wk, kvd), (wv, kvd)]);
                    }
                    let gr = gate_rows(l);
                    if gr > 0 {
                        ws.push((a.gate.as_ref().unwrap(), gr));
                    }
                    let qkv_parts = mat_parts(&ws, &what("wq/wk/wv"))?;
                    let rope = c.rope(l);
                    let rot_off = rot_kinds.iter().find(|&&(h, t, _, ref f)| h == hs && t == rope.theta && f == &rope.freqs).unwrap().2;
                    let q_norm = need(&a.q_norm, "has no q norm")?;
                    // A layer sharing K/V has no k norm (and qkv_norm does not read it).
                    let k_norm = match &a.k_norm {
                        Some(n) => f32buf(n)?,
                        None => zeros(1)?,
                    };
                    let wo = mat(gpu, &[(&a.wo, dim)], &what("wo"), i8, qt)?;
                    let qkv_dim = qd + if own { 2 * kvd } else { 0 } + gr;
                    let gate_b = match &a.gate {
                        Some(_) => Some((gate.bind(gpu, &[&att, &qkv])?, qd + if own { 2 * kvd } else { 0 })),
                        None => None,
                    };
                    let attn_layer = Attn {
                        qkv_v: qkv_parts.iter().map(|(m, at)| gemv(m, &xb, (&qkv, *at))).collect::<Result<_>>()?,
                        qkv_m: qkv_parts.iter().map(|(m, at)| gemm(m, &xb, (&qkv, *at))).collect::<Result<_>>()?,
                        qkv_i8: qkv_parts.iter().map(|(m, at)| i8b(m, (&qkv, *at), qkv_dim)).collect::<Result<_>>()?,
                        post: post.bind(gpu, &[&qkv, &q_norm, &k_norm, &kc, &vc, &params])?,
                        attn: match attn_gqa.as_ref().filter(|_| gqa_fits(hs)) {
                            Some(k) => k.bind(gpu, &[&qkv, &kc, &vc, &parts_buf, &params])?,
                            None => attn.bind(gpu, &[&qkv, &kc, &vc, &parts_buf, &params])?,
                        },
                        attn_kv: attn_gqa.is_some() && gqa_fits(hs),
                        merge: merge.bind(gpu, &[&parts_buf, &att, &params])?,
                        flash: flash.bind(gpu, &[&qkv, &kc, &vc, &att, &params])?,
                        wo_v: gemv(&wo, &att, (&tmp, 0))?,
                        wo_m: gemm(&wo, &att, (&tmp, 0))?,
                        wo_i8: i8b(&wo, (&tmp, 0), dim)?,
                        qkv: qkv_parts,
                        wo,
                        qkv_dim,
                        hs,
                        cache_off: cache_off[l],
                        own,
                        window: c.window(l).unwrap_or(0),
                        rot_off,
                        pairs: rope.pairs,
                        gate: gate_b,
                    };
                    keep_norms.extend([q_norm, k_norm]);
                    Mixer::Attn(attn_layer)
                }
                crate::model::config::LayerKind::DeltaNet { .. } => return Err(format!("layer {l} is Gated DeltaNet, which is CPU-only")),
                crate::model::config::LayerKind::Conv { width } => {
                    let cw = lw.conv().ok_or_else(|| what("is not conv"))?;
                    let inp = mat(gpu, &[(&cw.in_proj, 3 * dim)], &what("shortconv.in_proj"), i8, qt)?;
                    let out = mat(gpu, &[(&cw.out_proj, dim)], &what("shortconv.out_proj"), i8, qt)?;
                    let taps = match &cw.conv {
                        Weight::F32(f) => f32buf(&f[..dim * width])?,
                        other => return Err(what(&format!("shortconv.conv is {}", other.format_name()))),
                    };
                    let in_v = gemv(&inp, &xb, (&qkv, 0))?;
                    let in_m = gemm(&inp, &xb, (&qkv, 0))?;
                    let in_i8 = i8b(&inp, (&qkv, 0), 3 * dim)?;
                    let conv_b = conv.bind(gpu, &[&qkv, &taps, &conv_state, &att, &params])?;
                    let out_v = gemv(&out, &att, (&tmp, 0))?;
                    let out_m = gemm(&out, &att, (&tmp, 0))?;
                    let out_i8 = i8b(&out, (&tmp, 0), dim)?;
                    Mixer::Conv(Conv { inp, out, _taps: taps, state_off: conv_off[l], width: *width, in_v, in_m, in_i8, out_v, out_m, out_i8, conv: conv_b })
                }
            };
            let mixer_i8 = match &mixer {
                Mixer::Attn(a) => a.qkv.iter().all(|(m, _)| pairs_i8(m)) && pairs_i8(&a.wo),
                Mixer::Conv(cv) => pairs_i8(&cv.inp) && pairs_i8(&cv.out),
            };
            let all_i8 =
                mixer_i8 && gate_up.iter().all(|(m, _)| pairs_i8(m)) && [Some(&down), inp_gate.as_ref(), proj.as_ref()].into_iter().flatten().all(pairs_i8);
            let fused = match &fuse_ks {
                Some((nq, xq_only, glu_q, gelu_q)) if all_i8 => {
                    let next = attn_norms.get(l + 1);
                    Some(Fused {
                        attn: nq.bind(gpu, &[&x, &tmp, &post_attn, &ffn_norm, &xq])?,
                        glu: glu_q.bind_at(gpu, &[(&hb12, 0), (&hb12, 4 * hid), (&xq, 0)])?,
                        ffn: match (p, next) {
                            (Some(_), _) => Some(xq_only.bind(gpu, &[&x, &tmp, &post_ffn, &post_ffn, &xq])?),
                            (None, Some(g)) => Some(nq.bind(gpu, &[&x, &tmp, &post_ffn, g, &xq])?),
                            _ => None,
                        },
                        ple_glu: match p {
                            Some(_) => Some(gelu_q.bind_at(gpu, &[(&pg, 0), (&ple_in, 4 * l * pd), (&xq, 0)])?),
                            None => None,
                        },
                        ple: match (&post_ple, next) {
                            (Some(w), Some(g)) => Some(nq.bind(gpu, &[&x, &tmp, w, g, &xq])?),
                            _ => None,
                        },
                    })
                }
                _ => None,
            };
            let ly = Layer {
                fused,
                mixer,
                gate_up,
                down,
                hidden: hid,
                out_scale: lw.out_scale.unwrap_or(1.0),
                norm1: rms.bind(gpu, &[&x, attn_norm, &xb])?,
                add_attn: norm_add.bind(gpu, &[&x, &tmp, &post_attn])?,
                norm2: rms.bind(gpu, &[&x, &ffn_norm, &xb])?,
                gate_up_v,
                gate_up_m,
                gate_up_i8,
                glu: glu_b,
                down_v,
                down_m,
                down_i8,
                add_ffn: norm_add.bind(gpu, &[&x, &tmp, &post_ffn])?,
                has_ple: p.is_some(),
                pg_v: match &inp_gate {
                    Some(m) => Some(gemv(m, &x, (&pg, 0))?),
                    None => None,
                },
                pg_m: match &inp_gate {
                    Some(m) => Some(gemm(m, &x, (&pg, 0))?),
                    None => None,
                },
                pg_i8: match &inp_gate {
                    Some(m) => i8b(m, (&pg, 0), pd)?,
                    None => None,
                },
                ple_glu: match p {
                    Some(_) => Some(
                        geglu.bind_at(gpu, &[(&pg, 0), (&ple_in, 4 * l * pd), (&pg2, 0)]).map_err(|e| format!("{}: {e}", what("per-layer input offset")))?,
                    ),
                    None => None,
                },
                proj_v: match &proj {
                    Some(m) => Some(gemv(m, &pg2, (&tmp, 0))?),
                    None => None,
                },
                proj_m: match &proj {
                    Some(m) => Some(gemm(m, &pg2, (&tmp, 0))?),
                    None => None,
                },
                proj_i8: match &proj {
                    Some(m) => i8b(m, (&tmp, 0), dim)?,
                    None => None,
                },
                add_ple: match &post_ple {
                    Some(w) => Some(norm_add.bind(gpu, &[&x, &tmp, w])?),
                    None => None,
                },
                inp_gate,
                proj,
            };
            keep_norms.extend([ffn_norm, post_attn, post_ffn]);
            if let Some(b) = post_ple {
                keep_norms.push(b);
            }
            layers.push(ly);
        }
        keep_norms.extend(attn_norms);
        let fuse = layers.iter().all(|ly| ly.fused.is_some());
        let cls = mat(gpu, &[(weights.classifier.as_ref().unwrap_or(&weights.token_embedding), c.vocab_size)], "classifier", false, i8 && dec_i8 && opt.cls_t)?;
        let final_norm = f32buf(&weights.final_norm)?;
        let fnorm = rms.bind(gpu, &[&x, &final_norm, &xb])?;
        let cls_v = gemv(&cls, &xb, (&logits, 0))?;
        let cls_m = match &logits_all {
            Some(la) => Some(gemm(&cls, &xb, (la, 0))?),
            None => None,
        };
        let cap = softcap.bind(gpu, &[&logits])?;
        let cap_all = match &logits_all {
            Some(la) => Some(softcap.bind(gpu, &[la])?),
            None => None,
        };
        let (amax_parts, best) = (zeros(2 * AMAX_GROUPS)?, cached(1)?);
        let amax = argmax.bind(gpu, &[&logits, &amax_parts, &best])?;

        // The prototype's buffers: one K/V head (every Gemma 4 layer's),
        // the batch's query rows by the longest head, every position.
        let attn_gemm = if !opt.attn_flash && c.n_kv_heads == 1 && gpu.info.fp16 {
            let ks = gpu.attn_gemm_kernels(kv16)?;
            let sizes = Gpu::attn_gemm_sizes(batch, c.n_heads, max_hs, c.seq_len);
            let bufs: [Buffer; 5] = [gpu.buffer(sizes[0])?, gpu.buffer(sizes[1])?, gpu.buffer(sizes[2])?, gpu.buffer(sizes[3])?, gpu.buffer(sizes[4])?];
            let binds = gpu.bind_attn_gemm(&ks, &qkv, &kc, &vc, &bufs, &att)?;
            kernels_extra.extend(ks);
            Some((binds, bufs))
        } else {
            None
        };
        let mut keep = vec![att, tmp, qkv, hb12, hg, pg, pg2, parts_buf, final_norm, amax_parts, xqd];
        keep.extend(keep_norms);
        keep.extend(gain);
        let mut kernels = vec![rms, post, attn, merge, flash, geglu, glu, conv, gate, norm_add, softcap, argmax, quant_k];
        kernels.extend(gemv_ks.into_iter().map(|(_, k)| k));
        kernels.extend(gemm_ks.into_iter().map(|(_, k)| k));
        kernels.extend(gemm_i8);
        kernels.extend(ple_kernels);
        kernels.extend(kernels_extra);
        kernels.extend(attn_gqa);
        kernels.extend(quant_d);
        kernels.extend(gemv8_ks.into_iter().map(|(_, k)| k));
        kernels.extend(gemvt_ks.into_iter().map(|(_, k)| k));
        kernels.extend(gemvqt_ks.into_iter().map(|(_, k)| k));
        kernels.extend(gemmqt_ks.into_iter().map(|(_, k)| k));
        if let Some((a, b, c, d)) = fuse_ks {
            kernels.extend([a, b, c, d]);
        }
        // The few-row pass: every layer's matrix on the transposed Q4_0
        // layout, so one shader reads each once for all rows.
        let t = |m: &Mat| matches!(m, Mat::Q4_0T(_));
        let few_ok = !has_ple
            && layers.iter().all(|ly: &Layer| {
                let mixer = match &ly.mixer {
                    Mixer::Attn(a) => a.qkv.iter().all(|(m, _)| t(m)) && t(&a.wo),
                    Mixer::Conv(cv) => t(&cv.inp) && t(&cv.out),
                };
                mixer && ly.gate_up.iter().all(|(m, _)| t(m)) && t(&ly.down)
            });
        let mut few_ks = Vec::new();
        let mut few_ks8 = Vec::new();
        let mut few_ks8_4 = Vec::new();
        let mut few_attn = Vec::new();
        if let (true, Some(hs)) = (few_ok, gqa_hs) {
            let g = (c.n_heads / c.n_kv_heads) as u32;
            if (2..=FEW_ROWS as u32).all(|nt| nt * g * hs as u32 <= 4096 && nt * g <= 64) {
                for nt in 2..=FEW_ROWS as u32 {
                    few_attn.push(gpu.attention_gqa_n_kernel(g, hs as u32, nt, kv16)?);
                }
            }
        }
        if few_ok {
            for ks in [1, 2, 4, 8] {
                for nt in 2..=FEW_ROWS as u32 {
                    few_ks.push(((ks, nt), gpu.q4_0_gemv_t_n_kernel(ks, nt)?));
                    if i8 && !opt.few_f32 {
                        few_ks8.push(((ks, nt), gpu.q4_0_gemv_t_q8_kernel(ks, nt)?));
                        few_ks8_4.push(((ks, nt), gpu.q4_0_gemv_t4_q8_kernel(ks, nt)?));
                    }
                }
            }
        }
        let mut m = GemmaGpu {
            config,
            batch,
            weights,
            x,
            xb,
            ple_in,
            ple,
            _xq: xq,
            qx_xb,
            qx_att,
            qx_hg,
            qx_x,
            qx_pg2,
            dec_i8,
            gemv_lanes32: opt.gemv_lanes32,
            q4_dec_i8,
            gemv4_rows,
            i8,
            conv_state,
            kc,
            vc,
            kv_f16: kv16,
            attn_gemm,
            logits,
            logits_all,
            params,
            best,
            step: gpu.record(|_| {})?,
            few_steps: (2..=FEW_ROWS).map(|_| None).collect(),
            few_ks,
            few_attn,
            few_ok,
            few_ks8,
            few_ks8_4,
            fuse,
            gemm_nt,
            submit_layers: match opt.submit_layers {
                0 if gpu.info.vendor_id == 0x8086 => 1,
                0 => LAYERS_PER_SUBMIT,
                n => n,
            },
            all_chunks: opt.all_chunks,
            stages: Vec::new(),
            profile: opt.profile,
            batch_profile: Vec::new(),
            spin: false,
            layers,
            cls,
            fnorm,
            cls_v,
            cls_m,
            cap,
            cap_all,
            amax,
            rot_stride,
            rot_kinds,
            _keep: keep,
            _kernels: kernels,
        };
        let mut stages = Vec::new();
        let step = if opt.profile {
            gpu.record_timed(|r| m.record_pass(r, 1, 0, false, 0..nl, true, false, &mut stages))?
        } else {
            gpu.record(|r| m.record_pass(r, 1, 0, false, 0..nl, true, false, &mut stages))?
        };
        if !opt.profile {
            stages.clear();
        }
        m.step = step;
        m.stages = stages;
        Ok(m)
    }

    /// Records one forward pass over `n` tokens, the first at position
    /// `pos0` (n = 1: the decode step, recorded once for every position: its
    /// attention covers every chunk the cache can hold). `all`: every
    /// token's logits into `logits_all`, else the last token's into
    /// `logits` and their argmax. Only the layers in `layers`; the final
    /// norm and the classifier when `head`.
    ///
    /// `few`: `n` (2 to [`FEW_ROWS`]) rows as a decode step does them, the
    /// pass recorded once for every position: each matrix read once for all
    /// rows (`q4_0_gemv_t` with NT = n), the decode attention per row.
    #[allow(clippy::too_many_arguments)]
    fn record_pass(&self, r: &mut Recorder, n: usize, pos0: usize, all: bool, layers: Range<usize>, head: bool, few: bool, stages: &mut Vec<&'static str>) {
        let c = &self.config;
        let (dim, pd) = (c.dim, c.ple_dim);
        let max_q = c.max_q_dim();
        let eps = c.norm_eps;
        let nt = n as u32;
        let chunks = if n == 1 || few { c.seq_len.div_ceil(64) } else { (pos0 + n).div_ceil(64) } as u32;
        // A product: GEMV for one token, GEMM for several (`stride`: the
        // length of a token's output row when the matrix is one part of it).
        // With int8, the input is quantized once (`q`, bound to that input)
        // and the Q4_0 parts (`MatQ4_0T`) go through `q4_0_gemm_q8`; the
        // rest keep the f32 GEMM.
        // `ready`: a fused step already left x in 8 bits in `xq`.
        let product = |r: &mut Recorder, qi: &QIn, ready: bool, v: &[Bound], g: &[Bound], i8: &[Option<Bound>], ms: &[&Mat], stride: usize| {
            let q = &qi.pairs;
            // Every matrix Q4_0 on the transposed layout with its int8 set,
            // and q4_0_gemv_t_q8 made for `nt` rows.
            let q4_i8 =
                |nt: u32| ms.iter().all(|m| matches!(m, Mat::Q4_0T(_))) && i8.iter().all(Option::is_some) && self.few_ks8.iter().any(|(k, _)| k.1 == nt);
            if few && q4_i8(nt) {
                // In int8: x quantized once for the products that read it,
                // then each Q4_0 matrix read once for the n rows, on the int8
                // GEMM's bound sets.
                Gpu::record_quant_x(r, q, 32 * ms[0].nb(), n);
                r.barrier();
                for (k, m) in i8.iter().flatten().zip(ms) {
                    // Tall matrices a thread 4 rows (16-byte loads), the rest
                    // a thread a row (enough workgroups).
                    let g4 = m.rows() >= GEMV4_ROWS;
                    let key = (Gpu::q4_0_gemv_t_split(if g4 { m.rows() / 4 } else { m.rows() }), nt);
                    let ks = if g4 { &self.few_ks8_4 } else { &self.few_ks8 };
                    let fk = &ks.iter().find(|(k, _)| *k == key).expect("made for every split and row count").1;
                    let groups = m.rows().div_ceil(if g4 { 256 } else { 64 }) as u32;
                    r.dispatch_as(k, fk, &push(&[m.rows() as u32, m.nb() as u32, stride as u32, 0]), [groups, 1, 1]);
                }
                return;
            }
            if few {
                // Each Q4_0 matrix read once for the n rows, on the decode
                // product's bound buffers (row t's output at t · stride).
                for (k, m) in v.iter().zip(ms) {
                    debug_assert!(matches!(m, Mat::Q4_0T(_)), "few_ok admits Q4_0 matrices only");
                    let key = (Gpu::q4_0_gemv_t_split(m.rows()), nt);
                    let fk = &self.few_ks.iter().find(|(k, _)| *k == key).expect("made for every split and row count").1;
                    r.dispatch_as(k, fk, &push(&[m.rows() as u32, m.nb() as u32, stride as u32]), [m.rows().div_ceil(64) as u32, 1, 1]);
                }
                return;
            }
            if n == 1 {
                // Int8 decode: x into 8 bits once for the matrices on
                // qx_gemv's layout (`plain`), once for the transposed ones
                // (`pairs`).
                let q4t8 = |m: &Mat| self.q4_dec_i8 && matches!(m, Mat::Q4_0T(_));
                let dec8 = |m: &Mat| self.dec_i8 && matches!(m, Mat::Qx(_));
                let plain = qi.plain.as_ref().filter(|_| ms.iter().any(|m| dec8(m)));
                if let Some(qd) = plain {
                    Gpu::record_quant_x(r, qd, 32 * ms[0].nb(), 1);
                }
                let pairs = !ready && ms.iter().any(|m| q4t8(m) || matches!(m, Mat::QT(_)));
                if pairs {
                    Gpu::record_quant_x(r, q, 32 * ms[0].nb(), 1);
                }
                if pairs || plain.is_some() {
                    r.barrier();
                }
                for (k, m) in v.iter().zip(ms) {
                    // A MatQ4_0T GEMV is 64 threads (64 rows, or 256 where a
                    // thread takes 4) a workgroup; qx_gemv's is
                    // 4 · rows_per_32 rows.
                    match m {
                        Mat::QT(m) => self.gemvt(r, k, m),
                        _ if q4t8(m) => {
                            let per = if m.rows() >= self.gemv4_rows { 256 } else { 64 };
                            r.dispatch(k, &push(&[m.rows() as u32, m.nb() as u32, 0, 0]), [m.rows().div_ceil(per) as u32, 1, 1])
                        }
                        Mat::Q4_0T(_) => r.dispatch(k, &push(&[m.rows() as u32, m.nb() as u32, eps.to_bits()]), [m.rows().div_ceil(64) as u32, 1, 1]),
                        _ if dec8(m) => self.gemv8(r, k, m),
                        _ => r.dispatch(k, &push(&[m.rows() as u32, m.nb() as u32, eps.to_bits()]), groups_for(m.rows(), 4 * gemv_r(m.rows()) as usize)),
                    }
                }
                return;
            }
            let any_i8 = self.i8 && (i8.iter().any(Option::is_some) || ms.iter().any(|m| matches!(m, Mat::QT(_))));
            if any_i8 && !ready {
                Gpu::record_quant_x(r, q, 32 * ms[0].nb(), n);
                r.barrier();
            }
            for (i, (k, m)) in g.iter().zip(ms).enumerate() {
                if let Mat::QT(m) = m {
                    Gpu::record_qx_gemm_h(r, k, m, n, stride);
                    continue;
                }
                match i8.get(i).copied().flatten().filter(|_| any_i8) {
                    Some(ki) => {
                        // The shader's fourth word (`npad`) is unused.
                        r.dispatch(&ki, &push(&[m.rows() as u32, m.nb() as u32, nt, 0]), Gpu::gemm_q8_groups(m.rows(), n, self.gemm_nt))
                    }
                    None => {
                        r.dispatch(k, &push(&[m.rows() as u32, m.nb() as u32, nt, stride as u32]), [m.rows().div_ceil(64) as u32, n.div_ceil(64) as u32, 1])
                    }
                }
            }
        };
        let fpush = |u: &[u32], f: &[f32]| -> Vec<u8> {
            let mut p = push(u);
            for v in f {
                p.extend(v.to_le_bytes());
            }
            p
        };
        let norm =
            |r: &mut Recorder, b: &Bound| r.dispatch(b, &fpush(&[dim as u32], &[eps]).into_iter().chain(0u32.to_le_bytes()).collect::<Vec<u8>>(), [nt, 1, 1]);
        let add = |r: &mut Recorder, b: &Bound, scale: f32| r.dispatch(b, &fpush(&[dim as u32], &[eps, scale]), [nt, 1, 1]);
        fn mats(p: &[(Mat, usize)]) -> Vec<&Mat> {
            p.iter().map(|(m, _)| m).collect()
        }
        if n == 1 && !few && layers.start == 0 && self.ple_decodes() {
            self.record_ple(r, 1, stages);
        }
        let mut end = |r: &mut Recorder, name: &'static str| {
            r.barrier();
            r.stamp();
            stages.push(name);
        };
        // Fused, a layer's last step leaves the next one's normed input in
        // `xq` (so a range of layers must follow the one before it); only the
        // first layer's norm stands alone.
        let fuse = self.fuse && !few;
        for (l, ly) in layers.clone().zip(&self.layers[layers.clone()]) {
            let fused = ly.fused.as_ref().filter(|_| fuse);
            let ready = fused.is_some() && l > 0;
            if !ready {
                norm(r, &ly.norm1);
                end(r, "rmsnorm");
            }
            match &ly.mixer {
                Mixer::Attn(a) => {
                    product(r, &self.qx_xb, ready, &a.qkv_v, &a.qkv_m, &a.qkv_i8, &mats(&a.qkv), a.qkv_dim);
                    end(r, "q/k/v");
                    let qscale = c.attn_scale.map_or(1.0, |s| s * (a.hs as f32).sqrt());
                    let heads = c.n_heads + if a.own { 2 * c.n_kv_heads } else { 0 };
                    r.dispatch(
                        &a.post,
                        &fpush(
                            &[
                                a.hs as u32,
                                c.n_heads as u32,
                                c.n_kv_heads as u32,
                                a.qkv_dim as u32,
                                a.cache_off as u32,
                                a.rot_off as u32,
                                self.rot_stride as u32,
                                a.pairs as u32,
                                a.own.into(),
                                c.v_norm.into(),
                            ],
                            &[qscale, eps],
                        ),
                        [nt, heads as u32, 1],
                    );
                    end(r, "q/k/v norm + RoPE + cache");
                    if n == 1 || few {
                        let p = push(&[c.n_heads as u32, c.n_kv_heads as u32, a.hs as u32, chunks, a.cache_off as u32, a.qkv_dim as u32, a.window as u32]);
                        // A sliding layer's window touches only a few of them.
                        let live = if self.all_chunks { chunks } else { Gpu::window_chunks(a.window, n, chunks as usize) as u32 };
                        match self.few_attn.get(n.wrapping_sub(2)) {
                            // The rows together: each chunk read once.
                            Some(k) if few && a.attn_kv => r.dispatch_as(&a.attn, k, &p, [c.n_kv_heads as u32, live, 1]),
                            _ => r.dispatch(&a.attn, &p, [if a.attn_kv { c.n_kv_heads } else { c.n_heads } as u32, live, nt]),
                        }
                        end(r, "attention");
                        r.dispatch(&a.merge, &push(&[a.hs as u32, chunks, a.window as u32]), [c.n_heads as u32, nt, 1]);
                        end(r, "attention merge");
                    } else {
                        // The batch's attention in one pass. q already has
                        // qscale (attn_scale · √hs) folded in by q/k/v norm,
                        // so the shader divides q·k by √hs, as attention.comp
                        // does; attn_scale is not applied twice.
                        let scale = 1.0 / (a.hs as f32).sqrt();
                        if let Some((ag, _)) = &self.attn_gemm {
                            let shape = AttnGemmShape {
                                hs: a.hs,
                                g: c.n_heads,
                                qstride: a.qkv_dim,
                                kv_dim: a.hs,
                                cache_off: a.cache_off,
                                pos: pos0,
                                ntok: n,
                                window: a.window,
                                scale,
                            };
                            Gpu::record_attn_gemm(r, ag, &shape, &mut end);
                        } else {
                            let mut p = push(&[c.n_heads as u32, c.n_kv_heads as u32, a.hs as u32, a.cache_off as u32, a.qkv_dim as u32, nt, a.window as u32]);
                            p.extend(scale.to_le_bytes());
                            let tq = Gpu::flash_tq(a.hs, c.n_heads / c.n_kv_heads);
                            debug_assert!(tq > 0, "the guard admits no zero-token workgroup");
                            r.dispatch(&a.flash, &p, [c.n_kv_heads as u32, (n as u32).div_ceil(tq as u32), 1]);
                            end(r, "attention");
                        }
                    }
                    if let Some((gb, goff)) = &a.gate {
                        r.dispatch(gb, &push(&[a.hs as u32, a.qkv_dim as u32, *goff as u32, max_q as u32]), [c.n_heads as u32, nt, 1]);
                        end(r, "output gate");
                    }
                    product(
                        r,
                        &self.qx_att,
                        false,
                        std::slice::from_ref(&a.wo_v),
                        std::slice::from_ref(&a.wo_m),
                        std::slice::from_ref(&a.wo_i8),
                        &[&a.wo],
                        dim,
                    );
                    end(r, "wo");
                }
                Mixer::Conv(cv) => {
                    product(
                        r,
                        &self.qx_xb,
                        ready,
                        std::slice::from_ref(&cv.in_v),
                        std::slice::from_ref(&cv.in_m),
                        std::slice::from_ref(&cv.in_i8),
                        &[&cv.inp],
                        3 * dim,
                    );
                    end(r, "in_proj");
                    r.dispatch(&cv.conv, &push(&[dim as u32, cv.width as u32, nt, cv.state_off as u32]), [dim.div_ceil(256) as u32, 1, 1]);
                    end(r, "short conv");
                    product(
                        r,
                        &self.qx_att,
                        false,
                        std::slice::from_ref(&cv.out_v),
                        std::slice::from_ref(&cv.out_m),
                        std::slice::from_ref(&cv.out_i8),
                        &[&cv.out],
                        dim,
                    );
                    end(r, "out_proj");
                }
            }
            if let Some(f) = fused {
                add(r, &f.attn, 1.0);
                end(r, "post-attention norm + add + norm");
            } else {
                add(r, &ly.add_attn, 1.0);
                end(r, "post-attention norm + add");
                norm(r, &ly.norm2);
                end(r, "rmsnorm");
            }
            product(r, &self.qx_xb, fused.is_some(), &ly.gate_up_v, &ly.gate_up_m, &ly.gate_up_i8, &mats(&ly.gate_up), 2 * ly.hidden);
            end(r, "gate/up");
            let h = ly.hidden as u32;
            match fused {
                Some(f) => r.dispatch(&f.glu, &push(&[h, 2 * h, 2 * h, nt]), groups_for(n * ly.hidden / 32, 64)),
                None => r.dispatch(&ly.glu, &push(&[h, 2 * h, 2 * h, h]), [h.div_ceil(256), nt, 1]),
            }
            end(r, if c.activation == crate::model::config::Activation::SwiGlu { "silu" } else { "gelu" });
            product(
                r,
                &self.qx_hg,
                fused.is_some(),
                std::slice::from_ref(&ly.down_v),
                std::slice::from_ref(&ly.down_m),
                std::slice::from_ref(&ly.down_i8),
                &[&ly.down],
                dim,
            );
            end(r, "down");
            add(r, fused.and_then(|f| f.ffn.as_ref()).unwrap_or(&ly.add_ffn), 1.0);
            end(r, "post-FFN norm + add");
            if ly.has_ple {
                product(
                    r,
                    &self.qx_x,
                    fused.is_some(),
                    std::slice::from_ref(ly.pg_v.as_ref().unwrap()),
                    std::slice::from_ref(ly.pg_m.as_ref().unwrap()),
                    std::slice::from_ref(&ly.pg_i8),
                    &[ly.inp_gate.as_ref().unwrap()],
                    pd,
                );
                end(r, "per-layer gate");
                let p = pd as u32;
                let row = (c.n_layers * pd) as u32;
                match fused.and_then(|f| f.ple_glu.as_ref()) {
                    Some(b) => r.dispatch(b, &push(&[p, p, row, nt]), groups_for(n * pd / 32, 64)),
                    None => r.dispatch(ly.ple_glu.as_ref().unwrap(), &push(&[p, p, row, p]), [p.div_ceil(256), nt, 1]),
                }
                end(r, "per-layer gelu");
                product(
                    r,
                    &self.qx_pg2,
                    fused.is_some(),
                    std::slice::from_ref(ly.proj_v.as_ref().unwrap()),
                    std::slice::from_ref(ly.proj_m.as_ref().unwrap()),
                    std::slice::from_ref(&ly.proj_i8),
                    &[ly.proj.as_ref().unwrap()],
                    dim,
                );
                end(r, "per-layer proj");
                add(r, fused.and_then(|f| f.ple.as_ref()).or(ly.add_ple.as_ref()).unwrap(), ly.out_scale);
                end(r, "per-layer norm + add + scale");
            } else {
                debug_assert_eq!(ly.out_scale, 1.0, "a layer scale without a per-layer block");
            }
        }
        if !head {
            return;
        }
        let v = c.vocab_size as u32;
        let cap = c.logit_softcap;
        match (&self.cls_m, all) {
            (Some(cm), true) => {
                norm(r, &self.fnorm);
                end(r, "rmsnorm");
                if let Mat::QT(m) = &self.cls {
                    Gpu::record_quant_x(r, &self.qx_xb.pairs, 32 * m.nb, n);
                    r.barrier();
                    Gpu::record_qx_gemm_h(r, cm, m, n, 0);
                } else {
                    r.dispatch(
                        cm,
                        &push(&[self.cls.rows() as u32, self.cls.nb() as u32, nt, self.cls.rows() as u32]),
                        [self.cls.rows().div_ceil(64) as u32, n.div_ceil(64) as u32, 1],
                    );
                }
                end(r, "classifier");
                if let (Some(cap), Some(b)) = (cap, &self.cap_all) {
                    r.dispatch(b, &fpush(&[nt * v], &[cap]), groups_for(n * c.vocab_size, 256));
                    end(r, "soft-cap");
                }
            }
            _ => {
                // The last token's row of x, normalized into row 0.
                r.dispatch(&self.fnorm, &fpush(&[dim as u32], &[eps]).into_iter().chain((nt - 1).to_le_bytes()).collect::<Vec<u8>>(), [1, 1, 1]);
                end(r, "rmsnorm");
                let m = &self.cls;
                match (m, &self.qx_xb.plain) {
                    (Mat::QT(m), _) => {
                        Gpu::record_quant_x(r, &self.qx_xb.pairs, 32 * m.nb, 1);
                        r.barrier();
                        self.gemvt(r, &self.cls_v, m);
                    }
                    (_, Some(qd)) => {
                        Gpu::record_quant_x(r, qd, 32 * m.nb(), 1);
                        r.barrier();
                        self.gemv8(r, &self.cls_v, m);
                    }
                    _ => r.dispatch(&self.cls_v, &push(&[m.rows() as u32, m.nb() as u32, eps.to_bits()]), groups_for(m.rows(), 4 * gemv_r(m.rows()) as usize)),
                }
                end(r, "classifier");
                if let Some(cap) = cap {
                    r.dispatch(&self.cap, &fpush(&[v], &[cap]), groups_for(c.vocab_size, 256));
                    end(r, "soft-cap");
                }
                r.dispatch(&self.amax, &push(&[v, 0]), [AMAX_GROUPS as u32, 1, 1]);
                r.barrier();
                r.dispatch(&self.amax, &push(&[AMAX_GROUPS as u32, 1]), [1, 1, 1]);
                end(r, "argmax");
            }
        }
    }

    /// Dispatches `qx_gemv_q8` of `m` on one quantized token: 4 rows per
    /// `lanes` lanes, 128 lanes a workgroup.
    fn gemv8(&self, r: &mut Recorder, k: &Bound, m: &Mat) {
        let lanes = if self.gemv_lanes32 { 32 } else { Gpu::qx_gemv_q8_lanes(m.nb()) };
        r.dispatch(k, &push(&[m.rows() as u32, m.nb() as u32, 1, 0]), groups_for(m.rows(), 512 / lanes as usize));
    }

    /// Dispatches `qx_gemv_t_q8` of `m` on one quantized token.
    fn gemvt(&self, r: &mut Recorder, k: &Bound, m: &MatQT) {
        let (p, groups) = Gpu::qx_gemv_t_dispatch(m.rows, m.nb, Gpu::qx_gemv_t_split(m.rows).0);
        r.dispatch(k, &p, groups);
    }

    /// Writes token `token`'s scaled embedding into row `row` of x and its
    /// position's RoPE tables into `params`; with `ple` (decode), also what
    /// its per-layer inputs need: the table row where the recorded step
    /// computes them ([`GemmaGpu::record_ple`]), else the inputs themselves,
    /// computed here into row `row` of `ple_in`.
    fn set_token(&mut self, row: usize, token: usize, pos: usize, ple: bool) {
        let c = &self.config;
        assert!(pos < c.seq_len && token < c.vocab_size);
        let dim = c.dim;
        let mut e = vec![0f32; dim];
        self.weights.token_embedding.row_f32(token, &mut e);
        if c.embed_scale != 1.0 {
            crate::kernels::scale_inplace(&mut e, c.embed_scale);
        }
        self.x.as_mut_slice::<f32>()[row * dim..(row + 1) * dim].copy_from_slice(&e);
        let n = c.n_layers * c.ple_dim;
        if ple && self.ple_decodes() {
            self.set_ple_row(row, token);
        } else if ple && n > 0 {
            let p = self.weights.ple.as_ref().expect("a model with `ple_dim` has the per-layer table");
            crate::model::transformer::ple_inputs(None, c, p, token, &e, &mut self.ple_in.as_mut_slice::<f32>()[row * n..(row + 1) * n]);
        }
        let params = self.params.as_mut_slice::<u32>();
        for (hs, theta, off, freqs) in &self.rot_kinds {
            let base = 4 + 2 * (row * self.rot_stride + off);
            for (i, (sin, cos)) in crate::kernels::scalar::rotations_div(pos, *hs, *theta, freqs).into_iter().enumerate() {
                params[base + 2 * i] = sin.to_bits();
                params[base + 2 * i + 1] = cos.to_bits();
            }
        }
    }

    /// Runs `token` at position `pos` and returns the logits for the next
    /// token. Positions must be fed in order.
    pub fn forward(&mut self, gpu: &Gpu, token: usize, pos: usize) -> Result<&[f32]> {
        self.set_token(0, token, pos, true);
        self.params.as_mut_slice::<u32>()[0] = pos as u32;
        gpu.submit(&self.step, self.spin)?;
        Ok(&self.logits.as_slice::<f32>()[..self.config.vocab_size])
    }

    /// [`GemmaGpu::forward`] of a given input row (`[dim]`, used as it is:
    /// LFM3-Audio's speech frames). Not with per-layer embeddings.
    pub fn forward_embed(&mut self, gpu: &Gpu, row: &[f32], pos: usize) -> Result<&[f32]> {
        let dim = self.config.dim;
        if self.ple.is_some() || self.config.ple_dim > 0 {
            return Err("a given input row with per-layer embeddings (Gemma 4) is not supported".into());
        }
        assert_eq!(row.len(), dim);
        self.set_token(0, 0, pos, false);
        self.x.as_mut_slice::<f32>()[..dim].copy_from_slice(row);
        self.params.as_mut_slice::<u32>()[0] = pos as u32;
        gpu.submit(&self.step, self.spin)?;
        Ok(&self.logits.as_slice::<f32>()[..self.config.vocab_size])
    }

    /// Runs 2 to [`FEW_ROWS`] rows at positions `pos ..` as one decode-like
    /// pass ([`GemmaGpu::record_pass`]'s `few`): each matrix read once for
    /// all of them. `tokens` give the rows' embeddings except where `embeds`
    /// (`(position, row)`) give a row as it is. Returns the last row's
    /// logits; [`GemmaGpu::hidden`] is the last row's. Needs
    /// [`GemmaGpu::few_ok`].
    pub fn forward_few_with(&mut self, gpu: &Gpu, tokens: &[usize], pos: usize, embeds: &[(usize, &[f32])]) -> Result<&[f32]> {
        let n = tokens.len();
        if !self.few_ok {
            return Err("the few-row pass needs every matrix in Q4_0 (and no per-layer embeddings)".into());
        }
        assert!((2..=FEW_ROWS).contains(&n) && pos + n <= self.config.seq_len, "{n} rows at {pos}");
        for (i, &t) in tokens.iter().enumerate() {
            self.set_token(i, t, pos + i, false);
        }
        let dim = self.config.dim;
        for &(at, e) in embeds {
            assert!(e.len() == dim && at >= pos && at < pos + n, "a row outside the pass");
            self.x.as_mut_slice::<f32>()[(at - pos) * dim..(at - pos + 1) * dim].copy_from_slice(e);
        }
        self.params.as_mut_slice::<u32>()[0] = pos as u32;
        if self.few_steps[n - 2].is_none() {
            let nl = self.layers.len();
            let mut stages = Vec::new();
            let rec = |r: &mut Recorder| self.record_pass(r, n, 0, false, 0..nl, true, true, &mut stages);
            let cmds = if self.profile { gpu.record_timed(rec)? } else { gpu.record(rec)? };
            self.few_steps[n - 2] = Some((cmds, stages));
        }
        let (cmds, stages) = self.few_steps[n - 2].as_ref().unwrap();
        gpu.submit(cmds, self.spin)?;
        if self.profile {
            // Into `batch_profile`, as a prompt pass's.
            self.batch_profile = per_stage(stages, &gpu.stamps(cmds)?);
        }
        Ok(&self.logits.as_slice::<f32>()[..self.config.vocab_size])
    }

    /// The last decode step's hidden state after the final norm (what the
    /// classifier read), as [`crate::model::Transformer::hidden`].
    pub fn hidden(&self) -> &[f32] {
        &self.xb.as_slice::<f32>()[..self.config.dim]
    }

    /// Debug: [`GemmaGpu::forward`]'s CPU part alone (the decode profile times it).
    #[doc(hidden)]
    pub fn debug_token(&mut self, token: usize, pos: usize) {
        self.set_token(0, token, pos, true);
        self.params.as_mut_slice::<u32>()[0] = pos as u32;
    }

    /// The most likely next token after the last pass that wrote only the
    /// last token's logits.
    pub fn greedy(&self) -> usize {
        self.best.as_slice::<u32>()[0] as usize
    }

    /// Whether the decode step computes its per-layer inputs on the GPU.
    fn ple_decodes(&self) -> bool {
        self.ple.as_ref().is_some_and(|p| p.gemv.is_some())
    }

    /// Writes token `token`'s row of the per-layer table, dequantized, as row
    /// `row` of the batch's: the CPU's share of the per-layer inputs (the
    /// table is 1.3 GB and stays in the file's mapping).
    fn set_ple_row(&mut self, row: usize, token: usize) {
        if let (Some(g), Some(t)) = (self.ple.as_mut(), self.weights.ple.as_ref()) {
            let n = g.row;
            t.table.row_f32(token, &mut g.table.as_mut_slice::<f32>()[row * n..(row + 1) * n]);
        }
    }

    /// Records the two stages that turn the table rows of `n` tokens
    /// ([`GemmaGpu::set_ple_row`]) into `ple_in`: `proj · x`, then
    /// `ple_finish.comp`.
    fn record_ple(&self, r: &mut Recorder, n: usize, stages: &mut Vec<&'static str>) {
        let Some(ple) = &self.ple else { return };
        let row = ple.row;
        match &ple.proj {
            PleProj::Q8(m) => {
                Gpu::record_quant_x(r, &self.qx_x.pairs, 32 * m.nb, n);
                r.barrier();
                match &ple.gemv {
                    Some(k) if n == 1 => {
                        let (p, groups) = Gpu::qx_gemv_t_dispatch(m.rows, m.nb, Gpu::qx_gemv_t_split(m.rows).0);
                        r.dispatch_as(&ple.gemm, k, &p, groups);
                    }
                    _ => Gpu::record_qx_gemm_h(r, &ple.gemm, m, n, 0),
                }
            }
            PleProj::F32(m) => {
                r.dispatch(&ple.gemm, &push(&[row as u32, m.nb() as u32, n as u32, 0]), [row.div_ceil(64) as u32, n.div_ceil(64) as u32, 1]);
            }
        }
        r.barrier();
        r.stamp();
        stages.push("per-layer inputs' proj");
        let pd = self.config.ple_dim;
        let mut p = push(&[pd as u32]);
        p.extend(self.config.norm_eps.to_le_bytes());
        p.extend((1.0 / (self.config.dim as f32).sqrt()).to_le_bytes());
        p.extend((pd as f32).sqrt().to_le_bytes());
        r.dispatch(&ple.finish, &p, [(n * self.config.n_layers) as u32, 1, 1]);
        r.barrier();
        r.stamp();
        stages.push("per-layer inputs");
    }

    /// Runs `tokens` (at most [`GemmaGpu::batch`]) at positions `pos ..` in
    /// one pass and returns the last token's logits, or with
    /// `Options::all_logits` every token's.
    pub fn forward_batch(&mut self, gpu: &Gpu, tokens: &[usize], pos: usize) -> Result<&[f32]> {
        self.forward_batch_with(gpu, tokens, pos, &[])
    }

    /// [`GemmaGpu::forward_batch`] where the tokens in `embeds` take the
    /// given rows instead of their own embeddings (an image's or a clip's
    /// encoder rows; `(first position, rows [n, dim])`, used as they are, as
    /// the CPU's `Transformer::forward_batch_with`). Positions are the
    /// sequence's, within `pos .. pos + tokens.len()`.
    pub fn forward_batch_with(&mut self, gpu: &Gpu, tokens: &[usize], pos: usize, embeds: &[(usize, &[f32])]) -> Result<&[f32]> {
        let n = tokens.len();
        assert!(n > 0 && n <= self.batch && pos + n <= self.config.seq_len, "{n} tokens at {pos}: batch {}, seq_len {}", self.batch, self.config.seq_len);
        if !embeds.is_empty() && self.ple.is_some() {
            return Err("per-layer embeddings (Gemma 4) need the tokens; given rows are not supported".into());
        }
        for (i, &t) in tokens.iter().enumerate() {
            self.set_token(i, t, pos + i, false);
        }
        let dim = self.config.dim;
        for &(first, e) in embeds {
            assert!(e.len().is_multiple_of(dim) && first >= pos && first + e.len() / dim <= pos + n, "embeddings beyond the tokens");
            self.x.as_mut_slice::<f32>()[(first - pos) * dim..(first - pos) * dim + e.len()].copy_from_slice(e);
        }
        self.params.as_mut_slice::<u32>()[0] = pos as u32;
        let all = self.logits_all.is_some();
        let nl = self.layers.len();
        let mut profile: Vec<(&'static str, f64)> = Vec::new();
        // One submission per `submit_layers` layers: one on the PC's Intel
        // GPU (a whole pass in one is what its watchdog stopped part-way). The CPU records the next
        // buffer while the GPU runs the ones queued; before submitting it
        // waits until fewer than `depth` are in flight. On the PC's Intel
        // GPU (i915) a submission that waits behind slow layers (Q4_K_M's
        // f32 prompt, seconds a layer) hits the kernel's "Fence expiration
        // time out" and runs before the one it depends on: PPL 392–8235
        // against 51 four deep (not a barrier problem: an all-commands
        // barrier at both ends of every buffer read the same), so it takes
        // one in flight. The Adreno has no such timeout, and four deep is
        // ~9 % faster there (Gemma 4 Q4_0 pp512/1024/2048: 325/316/306
        // against 295/287/281 tok/s, 2026-11-21).
        let depth = if gpu.info.vendor_id == 0x8086 { 1 } else { 4 };
        let mut queued: Vec<(Commands, Vec<&'static str>)> = Vec::new();
        let mut waited = 0usize;
        let mut push = |cmds: Commands, stages: Vec<&'static str>| -> Result<()> {
            while queued.len() - waited >= depth {
                gpu.wait(&queued[waited].0)?;
                waited += 1;
            }
            gpu.submit_async(&cmds)?;
            queued.push((cmds, stages));
            Ok(())
        };
        if self.ple.is_some() {
            for (i, &tok) in tokens.iter().enumerate() {
                self.set_ple_row(i, tok);
            }
            let mut stages = Vec::new();
            let rec = |r: &mut Recorder| self.record_ple(r, n, &mut stages);
            let cmds = if self.profile { gpu.record_timed(rec)? } else { gpu.record(rec)? };
            push(cmds, stages)?;
        }
        // The layers' submissions, then one for the classifier: a whole
        // prompt pass in one command buffer outlasts the driver's watchdog
        // (on the PC's Intel GPU, i915 stopped it partway through layer 25
        // without an error: "Fence expiration time out" in the kernel log,
        // and the later rows of that product kept the previous layer's
        // values).
        let step = self.submit_layers;
        for l in (0..nl).step_by(step).chain([nl]) {
            let mut stages = Vec::new();
            let rec = |r: &mut Recorder| self.record_pass(r, n, pos, all, l..(l + step).min(nl), l == nl, false, &mut stages);
            let cmds = if self.profile { gpu.record_timed(rec)? } else { gpu.record(rec)? };
            push(cmds, stages)?;
        }
        while waited < queued.len() {
            gpu.wait(&queued[waited].0)?;
            waited += 1;
        }
        if self.profile {
            for (cmds, stages) in &queued {
                for (name, t) in per_stage(stages, &gpu.stamps(cmds)?) {
                    match profile.iter_mut().find(|(n, _)| *n == name) {
                        Some(e) => e.1 += t,
                        None => profile.push((name, t)),
                    }
                }
            }
            self.batch_profile = profile;
        }
        let v = self.config.vocab_size;
        Ok(match &self.logits_all {
            Some(l) => &l.as_slice::<f32>()[..n * v],
            None => &self.logits.as_slice::<f32>()[..v],
        })
    }

    /// Whether a prompt's attention runs as plain products (else the
    /// one-pass shader).
    pub fn attn_products(&self) -> bool {
        self.attn_gemm.is_some()
    }

    /// Copies the prompt's KV cache (positions `0..n`) and LFM3's conv
    /// states into `cpu`, through the CPU cache's rings: after this the CPU
    /// decodes from position `n`. `n` must be the number of positions the
    /// last [`GemmaGpu::forward_batch`] chunks fed.
    pub fn download_cache(&self, cpu: &mut crate::model::transformer::Transformer, n: usize) -> Result<()> {
        let c = &self.config;
        assert!(n <= c.seq_len, "{n} positions, seq_len {}", c.seq_len);
        // Rows of an f16 cache go over in f32.
        let mut wide = (Vec::new(), Vec::new());
        for (l, ly) in self.layers.iter().enumerate() {
            match &ly.mixer {
                Mixer::Attn(a) if c.owns_kv(l) => {
                    let Some((_, rows, kv)) = cpu.cache_place(l) else {
                        return Err(format!("layer {l}: the CPU's KV cache has no rows"));
                    };
                    // The CPU keeps `min(n, rows)` positions (a sliding
                    // ring); the GPU keeps all n. Feed the tail, which is
                    // the part the window can still read.
                    let rows = rows.min(n);
                    let src = a.cache_off + (n - rows) * c.kv_dim_of(l);
                    let at = src..src + rows * kv;
                    if self.kv_f16 {
                        for (w, b) in [(&mut wide.0, &self.kc), (&mut wide.1, &self.vc)] {
                            w.resize(rows * kv, 0.0);
                            crate::kernels::kv::f16_to_f32_row(w, &b.as_slice::<u16>()[at.clone()]);
                        }
                        cpu.put_kv_range(l, n, &wide.0, &wide.1);
                    } else {
                        cpu.put_kv_range(l, n, &self.kc.as_slice::<f32>()[at.clone()], &self.vc.as_slice::<f32>()[at]);
                    }
                }
                Mixer::Conv(cv) => {
                    let dim = c.dim;
                    cpu.put_conv_state(l, &self.conv_state.as_slice::<f32>()[cv.state_off..cv.state_off + 6 * dim]);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Drops the file pages of every matrix this model uploaded to the GPU
    /// (the layers' matrices and the classifier, a mapped file's pages
    /// only): after the upload the GPU reads its own buffers, and the CPU
    /// reads only the embedding's and the per-layer table's rows, which page
    /// back in as they are looked up. (P6's memory measurement.)
    pub fn release_uploaded(&self) {
        let w = &self.weights;
        for lw in &w.layers {
            for m in [&lw.w_gate, &lw.w_up, &lw.w_down] {
                m.release();
            }
            if let Some(a) = lw.attention() {
                for m in [Some(&a.wq), a.wk.as_ref(), a.wv.as_ref(), Some(&a.wo), a.gate.as_ref()].into_iter().flatten() {
                    m.release();
                }
            }
            if let Some(cv) = lw.conv() {
                cv.in_proj.release();
                cv.out_proj.release();
            }
            if let Some(p) = &lw.ple {
                p.inp_gate.release();
                p.proj.release();
            }
        }
        w.classifier.as_ref().unwrap_or(&w.token_embedding).release();
    }

    /// GPU seconds of the last [`GemmaGpu::forward`] per kind of stage;
    /// empty unless made with `profile`.
    pub fn profile(&self, gpu: &Gpu) -> Result<Vec<(&'static str, f64)>> {
        Ok(per_stage(&self.stages, &gpu.stamps(&self.step)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The GPU's whole KV cache as f32 values, whichever way it is stored.
    fn kv_as_f32(m: &GemmaGpu) -> (Vec<f32>, Vec<f32>) {
        let get = |b: &Buffer| match m.kv_f16 {
            true => b.as_slice::<u16>().iter().map(|&h| crate::format::safetensors::f16_to_f32(h)).collect(),
            false => b.as_slice::<f32>().to_vec(),
        };
        (get(&m.kc), get(&m.vc))
    }

    /// LFM3's three official files build the per-layer layout: 13 conv
    /// layers with in_proj/out_proj/taps and state, 11 attention layers
    /// with q/k/v, a 16-row gate and a full-length cache; the prompt batch
    /// is 256 (the one-pass attention keeps no partial results).
    #[test]
    fn lfm3_layout() {
        let Ok(gpu) = Gpu::new() else { return };
        for file in ["gguf/LFM3-1.7B-Q4_K_M.gguf", "gguf/LFM3-1.7B-Q8_0.gguf", "gguf/LFM3-1.7B-QAD-Q4_0.gguf"] {
            let Some(path) = crate::testutil::golden(file) else { continue };
            let (c, w, _) = crate::model::gguf::load(&path, 4096).unwrap();
            let m = GemmaGpu::with(&gpu, c.clone(), w, crate::model::gpu::Options::default()).unwrap_or_else(|e| panic!("{file}: {e}"));
            assert_eq!(m.batch, 256, "{file}");
            let (mut conv, mut attn) = (0, 0);
            for (l, ly) in m.layers.iter().enumerate() {
                match &ly.mixer {
                    Mixer::Conv(cv) => {
                        conv += 1;
                        assert_eq!(cv.width, 7);
                        assert_eq!(cv.state_off, (conv - 1) * 6 * c.dim, "{file}: layer {l}");
                        assert!(cv.inp.rows() == 3 * c.dim && cv.out.rows() == c.dim, "{file}: layer {l}");
                    }
                    Mixer::Attn(a) => {
                        attn += 1;
                        assert_eq!(a.qkv_dim, c.q_dim(l) + 2 * c.kv_dim_of(l) + c.n_heads, "{file}: layer {l}");
                        assert!(a.gate.is_some(), "{file}: layer {l} gate");
                        assert_eq!(a.qkv.iter().map(|(m, _)| m.rows()).sum::<usize>(), a.qkv_dim, "{file}: layer {l} qkv");
                    }
                }
            }
            assert_eq!((conv, attn), (13, 11), "{file}");
            assert_eq!(m.conv_state.size, 13 * 6 * c.dim * 4, "{file}: conv state");
            assert_eq!(m.rot_kinds.len(), 2, "{file}: two RoPE tables");
            assert_eq!(m.rot_stride, 128, "{file}");
        }
    }

    /// LFM3 Q8_0 on a 320-token HF prompt: the selected logits past the
    /// sliding window agree with `transformers` (f32). The bound is the
    /// Q8_0 weights' error, not the BF16 CPU test's 1e-3.
    #[test]
    fn lfm3_long_prompt_matches_transformers() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some(path) = crate::testutil::golden("gguf/LFM3-1.7B-Q8_0.gguf") else { return };
        let Some(refp) = crate::testutil::host_golden("lfm3/ref.safetensors") else { return };
        let (c, w, _) = crate::model::gguf::load(&path, 320).unwrap();
        let mut m = GemmaGpu::with(&gpu, c.clone(), w, crate::model::gpu::Options { all_logits: true, ..Default::default() }).unwrap();
        let st = crate::format::safetensors::SafeTensors::open(refp).unwrap();
        let arr = |n: &str| {
            let v = st.get(n).unwrap();
            let mut out = vec![0.0; v.numel()];
            v.to_f32(&mut out);
            out
        };
        let ids: Vec<usize> = arr("long_ids").into_iter().map(|x| x as usize).collect();
        let positions: Vec<usize> = arr("long_positions").into_iter().map(|x| x as usize).collect();
        let want = arr("long_logits");
        let v = c.vocab_size;
        let mut got = vec![0.0f32; ids.len() * v];
        let b = m.batch;
        for (i, part) in ids.chunks(b).enumerate() {
            let rows = m.forward_batch(&gpu, part, i * b).unwrap();
            got[i * b * v..][..part.len() * v].copy_from_slice(&rows[..part.len() * v]);
        }
        for (r, &pos) in positions.iter().enumerate() {
            let (_, rel) = crate::testutil::max_errors(&got[pos * v..(pos + 1) * v], &want[r * v..(r + 1) * v]);
            assert!(rel < 2e-1, "position {pos}: rel {rel:.2e}");
        }
    }

    /// LFM3 Q4_0's prompt pass against the CPU engine over the same file:
    /// the conv layers' int8 products and the transposed layout agree with
    /// the f32 path, position by position (the file has no Q4_K matrix, so
    /// its 13 conv layers are the int8 path). Bound: Q4_0's 8-bit
    /// activations and the CPU's f32 kernels agree to 4.3e-2 of the
    /// largest logit; a conv product from the wrong layout is off by 0.93.
    #[test]
    fn lfm3_q4_0_prompt_matches_the_cpu() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some(path) = crate::testutil::golden("gguf/LFM3-1.7B-QAD-Q4_0.gguf") else { return };
        let ctx = 64;
        let ids: Vec<usize> = (0..16).map(|i| 100 + (i * 37) % 5000).collect();
        let (c, w, _) = crate::model::gguf::load(&path, ctx).unwrap();
        let mut m = GemmaGpu::with(&gpu, c.clone(), w, crate::model::gpu::Options { all_logits: true, ..Default::default() }).unwrap();
        let (c2, w2, _) = crate::model::gguf::load(&path, ctx).unwrap();
        let w2 = w2.convert(&c2, crate::weight::Format::F32, None).unwrap();
        let mut cpu = crate::model::transformer::Transformer::new(c2, w2);
        let want = cpu.forward_batch_logits(&ids, 0, 0).to_vec();
        let got = m.forward_batch(&gpu, &ids, 0).unwrap().to_vec();
        let v = c.vocab_size;
        for p in 0..ids.len() {
            let (_, rel) = crate::testutil::max_errors(&got[p * v..(p + 1) * v], &want[p * v..(p + 1) * v]);
            assert!(rel < 5e-2, "position {p}: rel {rel:.2e}");
        }
    }

    /// LFM3's prompt pass and decode step agree: the same 29 tokens through
    /// `forward_batch` (qx_gemm, the batch conv) and one at a time
    /// (qx_gemv, the same conv step), position by position.
    #[test]
    fn lfm3_prompt_matches_decode() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some(path) = crate::testutil::golden("gguf/LFM3-1.7B-Q4_K_M.gguf") else { return };
        let (c, w, _) = crate::model::gguf::load(&path, 64).unwrap();
        // Decode in f32 (`decode_f32`), the reference the prompt pass is
        // held to; int8 decode has its own bound (`lfm3_int8_decode_matches_f32`).
        let opt = crate::model::gpu::Options { all_logits: true, decode_f32: true, ..Default::default() };
        let mut m = GemmaGpu::with(&gpu, c.clone(), w, opt).unwrap();
        let ids: Vec<usize> = (0..29).map(|i| 100 + (i * 37) % 5000).collect();
        let batch = m.forward_batch(&gpu, &ids, 0).unwrap().to_vec();
        let v = c.vocab_size;
        for (p, &t) in ids.iter().enumerate() {
            let one = m.forward(&gpu, t, p).unwrap().to_vec();
            let (_, rel) = crate::testutil::max_errors(&one, &batch[p * v..(p + 1) * v]);
            assert!(rel < 2e-3, "pos {p}: rel {rel:.2e}");
        }
    }

    /// LFM3's few-row pass (each Q4_0 matrix read once for 2 to 4 rows, the
    /// duplex step's) against the same rows one decode step at a time: the
    /// last row's logits and hidden state per group (across the attention's
    /// 64-position chunks), then a decode step after them (the conv states
    /// and the cache the pass left). Returns the worst relative error.
    fn lfm3_few_rows_against_decode(few_f32: bool) -> Option<f32> {
        let gpu = Gpu::new().ok()?;
        if !few_f32 && !gpu.info.int_dot {
            return None;
        }
        let path = crate::testutil::golden("gguf/LFM3-1.7B-QAD-Q4_0.gguf")?;
        let open = |few_f32: bool| {
            let (c, w, _) = crate::model::gguf::load(&path, 256).unwrap();
            GemmaGpu::with(&gpu, c, w, crate::model::gpu::Options { few_f32, ..Default::default() }).unwrap()
        };
        let (mut one, mut few) = (open(true), open(few_f32));
        if !few.few_ok {
            println!("this file's matrices are not all Q4_0: no few-row pass");
            return None;
        }
        let dim = one.config.dim;
        let row: Vec<f32> = (0..dim).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        // (tokens, the index of a given row among them or none)
        let groups: [(&[usize], Option<usize>); 4] = [(&[100, 2000, 37], None), (&[5, 900], Some(0)), (&[4000, 12, 77, 300], Some(3)), (&[64, 65], None)];
        // 61 decode steps first, so the groups straddle the attention's
        // 64-position chunks (61-63 | 64, 65-66 | ...).
        let mut pos = 61;
        for p in 0..pos {
            let t = 100 + (p * 37) % 5000;
            one.forward(&gpu, t, p).unwrap();
            few.forward(&gpu, t, p).unwrap();
        }
        let mut worst = 0f32;
        for (g, &(ids, embed)) in groups.iter().enumerate() {
            let mut want = Vec::new();
            for (i, &t) in ids.iter().enumerate() {
                want = if embed == Some(i) { one.forward_embed(&gpu, &row, pos + i) } else { one.forward(&gpu, t, pos + i) }.unwrap().to_vec();
            }
            let embeds: Vec<(usize, &[f32])> = embed.map(|i| (pos + i, row.as_slice())).into_iter().collect();
            let got = few.forward_few_with(&gpu, ids, pos, &embeds).unwrap().to_vec();
            let (_, rel) = crate::testutil::max_errors(&got, &want);
            let (_, hrel) = crate::testutil::max_errors(few.hidden(), one.hidden());
            println!("group {g}: logits rel {rel:.2e}, hidden rel {hrel:.2e}");
            worst = worst.max(rel).max(hrel);
            pos += ids.len();
        }
        let want = one.forward(&gpu, 1234, pos).unwrap().to_vec();
        let got = few.forward(&gpu, 1234, pos).unwrap().to_vec();
        let (_, rel) = crate::testutil::max_errors(&got, &want);
        println!("the decode step after: rel {rel:.2e}");
        Some(worst.max(rel))
    }

    /// LFM3 with its KV cache in f16 (`Options::kv_f16`) against f32,
    /// everything else the same: a 70-token prompt pass (flash attention),
    /// decode steps, then few-row passes. The stored cache is held exactly:
    /// every f16 within half an f16 step of the f32 cache's value. The
    /// logits are held to the GPU's Q4_0 prompt against the CPU's bound
    /// (5e-2, `lfm3_q4_0_prompt_matches_the_cpu`): the products run without
    /// int8 here, and the cache's rounding moves them 1.4e-3 on the PC's
    /// Intel GPU but 1.5e-2 on the Adreno 830 (2026-12-06), where even the
    /// prompt pass, whose flash attention takes an f32 cache through f16
    /// too, differs: the conversions round differently there.
    #[test]
    fn lfm3_kv_f16_matches_f32() {
        let Ok(gpu) = Gpu::new() else { return };
        if !gpu.info.fp16 {
            return;
        }
        let Some(path) = crate::testutil::golden("gguf/LFM3-1.7B-QAD-Q4_0.gguf") else { return };
        let open = |kv_f16: bool| {
            let (c, w, _) = crate::model::gguf::load(&path, 256).unwrap();
            // The products without int8: its rounding of x amplifies the
            // cache's difference (1.3–1.6e-2 seen on the Adreno and Intel).
            let opt = crate::model::gpu::Options { kv_f16: Some(kv_f16), few_f32: true, decode_f32: true, f16_gemm: true, ..Default::default() };
            GemmaGpu::with(&gpu, c, w, opt).unwrap()
        };
        let (mut a, mut b) = (open(false), open(true));
        let ids: Vec<usize> = (0..70).map(|i| 100 + (i * 37) % 5000).collect();
        let mut worst = 0f32;
        let mut check = |what: &str, x: &[f32], y: &[f32]| {
            let (_, rel) = crate::testutil::max_errors(y, x);
            println!("{what}: rel {rel:.2e}");
            worst = worst.max(rel);
        };
        let (x, y) = (a.forward_batch(&gpu, &ids, 0).unwrap().to_vec(), b.forward_batch(&gpu, &ids, 0).unwrap().to_vec());
        // The caches themselves: every stored f16 within half an f16 step
        // of the f32 value (2^-11 relative, or 2^-24 near zero).
        {
            let (k32, v32) = (a.kc.as_slice::<f32>(), a.vc.as_slice::<f32>());
            let (k16, v16) = (b.kc.as_slice::<u16>(), b.vc.as_slice::<u16>());
            let la = a.layers.iter().position(|l| matches!(l.mixer, Mixer::Attn(_))).unwrap();
            let Mixer::Attn(at) = &a.layers[la].mixer else { unreachable!() };
            let n = ids.len() * a.config.kv_dim_of(la);
            let mut bad = 0;
            let mut worst_e = 0f32;
            for (x32, x16) in [(k32, k16), (v32, v16)] {
                for i in at.cache_off..at.cache_off + n {
                    let (f, h) = (x32[i], crate::format::safetensors::f16_to_f32(x16[i]));
                    let e = (f - h).abs() / f.abs().max(6.1e-5);
                    worst_e = worst_e.max(e);
                    bad += usize::from(e > 2f32.powi(-11) * 1.01);
                }
            }
            println!("cache layer {la}: worst rel {worst_e:.2e}, {bad} of {} beyond half an f16 step", 2 * n);
            assert_eq!(bad, 0, "f16 cache elements beyond half a step of the f32 cache");
        }
        check("prompt", &x, &y);
        let mut pos = ids.len();
        for t in [7, 70, 700] {
            let (x, y) = (a.forward(&gpu, t, pos).unwrap().to_vec(), b.forward(&gpu, t, pos).unwrap().to_vec());
            check("decode", &x, &y);
            pos += 1;
        }
        if a.few_ok {
            for ids in [&[1usize, 2][..], &[3, 4, 5, 6]] {
                let (x, y) = (a.forward_few_with(&gpu, ids, pos, &[]).unwrap().to_vec(), b.forward_few_with(&gpu, ids, pos, &[]).unwrap().to_vec());
                check("few rows", &x, &y);
                pos += ids.len();
            }
        }
        assert!(worst < 5e-2, "worst rel {worst:.2e}");
    }

    /// The f32 few-row pass: the decode step's products in the same order
    /// per row, so the bound is f32 rounding.
    #[test]
    fn lfm3_few_rows_match_decode() {
        if let Some(worst) = lfm3_few_rows_against_decode(true) {
            assert!(worst < 1e-4, "worst rel {worst:.2e}");
        }
    }

    /// The int8 few-row pass (the default where the GPU has int8 dot
    /// products) against the f32 decode step: the 8-bit activations are
    /// the bound, as `lfm3_int8_decode_matches_f32`'s.
    #[test]
    fn lfm3_int8_few_rows_match_decode() {
        if let Some(worst) = lfm3_few_rows_against_decode(false) {
            println!("LFM3 int8 few-row pass against f32 decode: worst rel {worst:.2e}");
            assert!(worst < 8e-2, "worst rel {worst:.2e}");
        }
    }

    /// LFM3's decode step with x in 8 bits and int8 dot products (the
    /// default where the GPU has them) against the same step in f32
    /// (`Options::decode_f32`), position by position over 29 tokens. The
    /// 8-bit activations are the bound, as for the int8 prompt products:
    /// 0.8 % of max |logit| at position 0, 1.4–5.3 % after (Intel GPU,
    /// 2026-11-25), not growing with the position. Over 8 chunks of the KL base they move PPL 18.3443 → 18.4232 and KL
    /// 0.092680 → 0.098334 (plans/next-six.md T5 P3).
    #[test]
    fn lfm3_int8_decode_matches_f32() {
        let Ok(gpu) = Gpu::new() else { return };
        if !gpu.info.int_dot {
            return;
        }
        let Some(path) = crate::testutil::golden("gguf/LFM3-1.7B-Q4_K_M.gguf") else { return };
        let ids: Vec<usize> = (0..29).map(|i| 100 + (i * 37) % 5000).collect();
        let run = |decode_f32: bool| {
            let (c, w, _) = crate::model::gguf::load(&path, 64).unwrap();
            let mut m = GemmaGpu::with(&gpu, c, w, crate::model::gpu::Options { decode_f32, ..Default::default() }).unwrap();
            ids.iter().enumerate().map(|(p, &t)| m.forward(&gpu, t, p).unwrap().to_vec()).collect::<Vec<_>>()
        };
        let (f32s, i8s) = (run(true), run(false));
        let mut worst = 0f32;
        for (p, (a, b)) in f32s.iter().zip(&i8s).enumerate() {
            let (_, rel) = crate::testutil::max_errors(b, a);
            worst = worst.max(rel);
            assert!(rel < 8e-2, "pos {p}: rel {rel:.2e}");
        }
        println!("LFM3 int8 decode against f32: worst rel {worst:.2e}");
    }

    /// Gemma 4's per-layer inputs on the GPU (one Q8_0 product over the
    /// batch, then `ple_finish.comp`) equal the CPU's `ple_inputs` from the
    /// same Q8_0 projection, token by token: the prompt's PLE moved off the
    /// CPU without changing what it computes (P3).
    #[test]
    fn gemma4_ple_matches_the_cpu() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some(path) = crate::testutil::golden("gguf/gemma-4-E2B-it-Q4_0.gguf") else { return };
        let (c, w, _) = crate::model::gguf::load(&path, 32).unwrap();
        let mut m = GemmaGpu::with(&gpu, c.clone(), w, crate::model::gpu::Options::default()).unwrap();
        let ids: Vec<usize> = (0..7).map(|i| 100 + (i * 37) % 5000).collect();
        m.forward_batch(&gpu, &ids, 0).unwrap();
        let (nl, pd) = (c.n_layers, c.ple_dim);
        let got = m.ple_in.as_slice::<f32>()[..ids.len() * nl * pd].to_vec();
        let table = m.weights.ple.as_ref().unwrap();
        let mut want_rows = Vec::new();
        for (row, &tok) in ids.iter().enumerate() {
            let mut e = vec![0.0f32; c.dim];
            m.weights.token_embedding.row_f32(tok, &mut e);
            crate::kernels::scale_inplace(&mut e, c.embed_scale);
            let mut want = vec![0.0f32; nl * pd];
            crate::model::transformer::ple_inputs(None, &c, table, tok, &e, &mut want);
            let (_, rel) = crate::testutil::max_errors(&got[row * nl * pd..(row + 1) * nl * pd], &want);
            assert!(rel < 1e-4, "token {tok}: rel {rel:.2e}");
            want_rows.push(want);
        }
        // Decode's one token, in the recorded step (`qx_gemv_t_q8`).
        if m.ple_decodes() {
            for (pos, (&tok, want)) in ids.iter().zip(&want_rows).enumerate() {
                m.forward(&gpu, tok, pos).unwrap();
                let (_, rel) = crate::testutil::max_errors(&m.ple_in.as_slice::<f32>()[..nl * pd], want);
                assert!(rel < 1e-4, "decode, token {tok}: rel {rel:.2e}");
            }
        }
    }

    /// Gemma 4's prompt pass and decode step agree on the same tokens: the
    /// batch path (one-pass attention, GPU per-layer inputs, shared K/V and
    /// the window) against one token at a time (per-token attention, CPU
    /// per-layer inputs). The int8 products' 8-bit activations are the
    /// bound; with `f32_gemm` only the per-layer inputs' product order
    /// differs (3.4e-4 measured).
    #[test]
    fn gemma4_prompt_matches_decode() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some(path) = crate::testutil::golden("gguf/gemma-4-E2B-it-Q4_0.gguf") else { return };
        let ids: Vec<usize> = (0..6).map(|i| 100 + (i * 37) % 5000).collect();
        // The attention as plain products (the default: f16 q and P
        // besides the f16 K/V of the one-pass shader; measured 5-7e-4
        // against the one-pass shader's 2-4e-4 with f32 products) and
        // through the one-pass shader, against the same f32 decode.
        for (f32_gemm, attn_flash, bound) in [(false, false, 5e-2f32), (true, false, 1e-3f32), (true, true, 1e-3f32)] {
            let (c, w, _) = crate::model::gguf::load(&path, 64).unwrap();
            let opt = crate::model::gpu::Options { all_logits: true, f32_gemm, attn_flash, decode_f32: true, ..Default::default() };
            let mut m = GemmaGpu::with(&gpu, c.clone(), w, opt).unwrap();
            let batch = m.forward_batch(&gpu, &ids, 0).unwrap().to_vec();
            let v = c.vocab_size;
            for (p, &t) in ids.iter().enumerate() {
                let one = m.forward(&gpu, t, p).unwrap().to_vec();
                let (_, rel) = crate::testutil::max_errors(&one, &batch[p * v..(p + 1) * v]);
                assert!(rel < bound, "f32_gemm {f32_gemm}, attn_flash {attn_flash}, pos {p}: rel {rel:.2e}");
            }
        }
    }
    /// The near-tie fork rule (`session.rs`): when the two runs pick
    /// different tokens, the other one's logit must be within 2e-2 of the
    /// maximum, in the same vector.
    fn assert_near_tie(name: &str, step: usize, a: usize, b: usize, logits: &[f32]) {
        if a == b {
            return;
        }
        let scale = logits.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-6);
        let gap = (logits[a] - logits[b]).abs() / scale;
        assert!(gap < 2e-2, "{name} step {step}: tokens {a} vs {b}, gap {gap:.2e}");
    }

    /// P6's proof: a GPU prompt's KV cache, downloaded into a CPU copy,
    /// makes the CPU decode the same tokens as a CPU prompt of the same
    /// file (up to the near-tie rule), and its logits stay within the GPU
    /// prompt's own rounding at every step. The same token is fed to both
    /// decoders so a fork cannot hide a wrong cache row; the GPU's K/V came
    /// from int8 activations, so the logits are not bit-equal, only close.
    #[test]
    fn gemma4_gpu_prompt_cpu_decode() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some(path) = crate::testutil::golden("gguf/gemma-4-E2B-it-Q4_0.gguf") else { return };
        let ids: Vec<usize> = (0..30).map(|i| 100 + (i * 37) % 5000).collect();
        let n = ids.len();
        let (c, w, _) = crate::model::gguf::load(&path, 128).unwrap();
        let mut reference = crate::model::transformer::Transformer::new(c.clone(), w);
        let mut cpu_logits = reference.forward_batch(&ids, 0).to_vec();
        let (c, w, _) = crate::model::gguf::load(&path, 128).unwrap();
        let mut m = GemmaGpu::with(&gpu, c, w, crate::model::gpu::Options::default()).unwrap();
        let mut gpu_logits = m.forward_batch(&gpu, &ids, 0).unwrap().to_vec();
        let (c, w, _) = crate::model::gguf::load(&path, 128).unwrap();
        let mut cpu = crate::model::transformer::Transformer::new(c, w);
        m.download_cache(&mut cpu, n).unwrap();
        // The handover itself: every copied row must equal the GPU cache's,
        // at the CPU ring slot it is read from. This is exact (the copy has
        // no arithmetic), so a wrong layer, offset or head order cannot
        // hide behind the models' different arithmetic.
        let (ck, cv) = cpu.kv_cache();
        let (gk, gv) = kv_as_f32(&m);
        let mut worst_cache = 0.0f32;
        for l in 0..m.config.n_layers {
            let Some((off, rows, kv)) = cpu.cache_place(l) else { continue };
            let Mixer::Attn(a) = &m.layers[l].mixer else { unreachable!() };
            let rows = rows.min(n);
            for p in n - rows..n {
                let (cat, gat) = (off + (p % rows) * kv, a.cache_off + p * kv);
                for i in 0..kv {
                    worst_cache = worst_cache.max((ck[cat + i] - gk[gat + i]).abs());
                    worst_cache = worst_cache.max((cv[cat + i] - gv[gat + i]).abs());
                }
            }
        }
        let mut worst = 0.0f32;
        for k in 0..16 {
            let (a, b) = (crate::kernels::argmax(&gpu_logits), crate::kernels::argmax(&cpu_logits));
            assert_near_tie("gemma4", k, a, b, &cpu_logits);
            let (_, rel) = crate::testutil::max_errors(&gpu_logits, &cpu_logits);
            worst = worst.max(rel);
            gpu_logits = cpu.forward(b, n + k).to_vec();
            cpu_logits = reference.forward(b, n + k).to_vec();
        }
        println!("Gemma 4 GPU prompt -> CPU decode: cache exact to {worst_cache:.2e}, logits {worst:.2e} of max over 16 tokens");
        assert!(worst_cache < 1e-6, "the handed-over KV rows are not the GPU's: {worst_cache:.2e}");
        // Not a model equality: the GPU prompt's 8-bit activations against
        // the CPU's Q4_0, accumulated over 16 steps (measured 1.10e-1; the
        // same rows through a wrong layer or offset would be >= 0.5). The
        // exact cache check above is the handover's proof; this bounds the
        // decode's drift so a wrong cache cannot pass as rounding.
        assert!(worst < 1.5e-1, "the handed-over cache's logits drift: {worst:.2e}");
    }

    /// The same for LFM3, whose 13 short-convolution states are the part the
    /// CPU's ring does not see; a wrong conv handover changes the next
    /// token's logits by far more than the prompt's rounding.
    #[test]
    fn lfm3_gpu_prompt_cpu_decode() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some(path) = crate::testutil::golden("gguf/LFM3-1.7B-QAD-Q4_0.gguf") else { return };
        let ids: Vec<usize> = (0..20).map(|i| 100 + (i * 37) % 5000).collect();
        let n = ids.len();
        let (c, w, _) = crate::model::gguf::load(&path, 128).unwrap();
        let mut reference = crate::model::transformer::Transformer::new(c.clone(), w);
        let mut cpu_logits = reference.forward_batch(&ids, 0).to_vec();
        let (c, w, _) = crate::model::gguf::load(&path, 128).unwrap();
        let mut m = GemmaGpu::with(&gpu, c, w, crate::model::gpu::Options::default()).unwrap();
        let mut gpu_logits = m.forward_batch(&gpu, &ids, 0).unwrap().to_vec();
        let (c, w, _) = crate::model::gguf::load(&path, 128).unwrap();
        let mut cpu = crate::model::transformer::Transformer::new(c, w);
        m.download_cache(&mut cpu, n).unwrap();
        // The handover itself: every KV row and conv state must equal the
        // GPU's, exactly, at the CPU slot it is read from (the copy has no
        // arithmetic; a wrong ring slot or conv row would show here).
        let (ck, cv) = cpu.kv_cache();
        let (gk, gv) = kv_as_f32(&m);
        let mut worst_cache = 0.0f32;
        for l in 0..m.config.n_layers {
            let Some((off, rows, kv)) = cpu.cache_place(l) else { continue };
            let Mixer::Attn(a) = &m.layers[l].mixer else { unreachable!() };
            let rows = rows.min(n);
            for p in n - rows..n {
                let (cat, gat) = (off + (p % rows) * kv, a.cache_off + p * kv);
                for i in 0..kv {
                    worst_cache = worst_cache.max((ck[cat + i] - gk[gat + i]).abs());
                    worst_cache = worst_cache.max((cv[cat + i] - gv[gat + i]).abs());
                }
            }
        }
        let gc = cpu.conv_state();
        let gcs = m.conv_state.as_slice::<f32>();
        let mut at = 0;
        for l in 0..m.config.n_layers {
            let Mixer::Conv(cv) = &m.layers[l].mixer else { continue };
            let n = 6 * m.config.dim;
            for i in 0..n {
                worst_cache = worst_cache.max((gc[at + i] - gcs[cv.state_off + i]).abs());
            }
            at += n;
        }
        let mut worst = 0.0f32;
        for k in 0..16 {
            let (a, b) = (crate::kernels::argmax(&gpu_logits), crate::kernels::argmax(&cpu_logits));
            assert_near_tie("lfm3", k, a, b, &cpu_logits);
            let (_, rel) = crate::testutil::max_errors(&gpu_logits, &cpu_logits);
            worst = worst.max(rel);
            gpu_logits = cpu.forward(b, n + k).to_vec();
            cpu_logits = reference.forward(b, n + k).to_vec();
        }
        println!("LFM3 GPU prompt -> CPU decode: cache exact to {worst_cache:.2e}, logits {worst:.2e} of max over 16 tokens");
        assert!(worst_cache < 1e-6, "the handed-over cache is not the GPU's: {worst_cache:.2e}");
        // As Gemma 4's: the GPU prompt's rounding, accumulated (measured
        // 3.95e-2); a wrong cache row would be >= 0.5.
        assert!(worst < 1.5e-1, "the handed-over cache's logits drift: {worst:.2e}");
    }

    /// The ring wrap on a real model: a 900-token prompt in a 1024-position
    /// context, so the sliding layers' 768-row rings (window 512 + the
    /// prefill chunk) wrap 132 rows to their start, and the GPU prompt takes
    /// four 256-token chunks before the download. No CPU prompt or decode:
    /// the copy is compared with the GPU's own buffer, which is exact.
    #[test]
    fn gemma4_download_cache_wraps() {
        let Ok(gpu) = Gpu::new() else { return };
        let Some(path) = crate::testutil::golden("gguf/gemma-4-E2B-it-Q4_0.gguf") else { return };
        let (n, ctx) = (900usize, 1024usize);
        let ids: Vec<usize> = (0..n).map(|i| 100 + (i * 37) % 5000).collect();
        let (c, w, _) = crate::model::gguf::load(&path, ctx).unwrap();
        let mut m = GemmaGpu::with(&gpu, c, w, crate::model::gpu::Options::default()).unwrap();
        for (i, part) in ids.chunks(m.batch).enumerate() {
            m.forward_batch(&gpu, part, i * m.batch).unwrap();
        }
        let (c, w, _) = crate::model::gguf::load(&path, ctx).unwrap();
        let mut cpu = crate::model::transformer::Transformer::new(c, w);
        m.download_cache(&mut cpu, n).unwrap();
        let (ck, cv) = cpu.kv_cache();
        let (gk, gv) = kv_as_f32(&m);
        let mut copied = 0usize;
        for l in 0..m.config.n_layers {
            let Some((off, rows, kv)) = cpu.cache_place(l) else { continue };
            let want = if m.config.window(l).is_some() { 768 } else { ctx };
            assert_eq!(rows, want, "layer {l}");
            let Mixer::Attn(a) = &m.layers[l].mixer else { unreachable!() };
            let rows = rows.min(n);
            for p in n - rows..n {
                let (cat, gat) = (off + (p % rows) * kv, a.cache_off + p * kv);
                for i in 0..kv {
                    assert_eq!(ck[cat + i], gk[gat + i], "layer {l} pos {p}");
                    assert_eq!(cv[cat + i], gv[gat + i], "layer {l} pos {p}");
                }
                copied += 1;
            }
        }
        assert!(copied > 0);
        println!("Gemma 4 {n} tokens, {ctx} context: {copied} ring rows exact (the 768-row rings wrap)");
    }
}
