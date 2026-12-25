//! The engine's op functions. Model code calls these and never touches
//! memory layouts or SIMD itself; faster versions (NEON, threads, quantized)
//! replace the bodies here without changing the callers.
//!
//! On AArch64 the hot ops dispatch to `neon`; elsewhere (the x86 host that
//! runs `cargo test` without a phone) they fall back to `scalar`.

pub mod columns;
pub mod delta_product;
#[cfg(feature = "hexagon")]
pub mod hexagon;
pub mod kv;
#[cfg(target_arch = "aarch64")]
pub mod neon;
#[cfg(target_arch = "aarch64")]
pub mod neon_quant;
pub mod scalar;
#[cfg(feature = "vulkan")]
pub mod vulkan;
#[cfg(target_arch = "x86_64")]
pub mod x86;

pub use kv::{F16Row, KvRow, Q8Row};

use crate::pool::{SharedOut, ThreadPool};
use crate::quant::{BlockQ8_0, BlockQ8_K, QK, QK_K};
use crate::weight::Weight;
pub use scalar::{add_inplace, argmax, rope_adjacent, rope_adjacent_div, rope_halves, rope_halves_pairs, rope_halves_pairs_div, softmax};

/// `out = weight · x / √(mean(x²) + eps)` (see [`scalar::rmsnorm`]); the
/// sum of squares in four NEON accumulators on aarch64 (one float chain is
/// the slowest part of the scalar loop).
#[inline]
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        assert!(out.len() == x.len() && weight.len() == x.len());
        let scale = neon::rms_scale(x, eps);
        for ((o, &v), &w) in out.iter_mut().zip(x).zip(weight) {
            *o = w * (scale * v);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::rmsnorm(out, x, weight, eps);
}

/// [`rmsnorm`] in place.
#[inline]
pub fn rmsnorm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        assert_eq!(weight.len(), x.len());
        let scale = neon::rms_scale(x, eps);
        for (v, &w) in x.iter_mut().zip(weight) {
            *v = w * (scale * *v);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::rmsnorm_inplace(x, weight, eps);
}

/// RMSNorm each head of `x` with the same gain (LFM3's QK-norm).
pub fn rmsnorm_heads(x: &mut [f32], weight: &[f32], head_size: usize, eps: f32) {
    assert_eq!(weight.len(), head_size);
    for head in x.chunks_exact_mut(head_size) {
        rmsnorm_inplace(head, weight, eps);
    }
}

/// RMSNorm each head of `x` without a gain (Gemma 4's V norm).
pub fn rmsnorm_heads_plain(x: &mut [f32], head_size: usize, eps: f32) {
    for head in x.chunks_exact_mut(head_size) {
        let ss = head.iter().map(|v| v * v).sum::<f32>() / head_size as f32 + eps;
        let scale = 1.0 / ss.sqrt();
        for v in head {
            *v *= scale;
        }
    }
}

/// `gate_i = gelu(gate_i) * up_i`, GELU's tanh approximation
/// (`gelu_pytorch_tanh`, ggml's `ggml_gelu`):
/// `0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³)))`; NEON with a polynomial
/// `exp` on aarch64.
#[inline]
pub fn gelu_tanh(gate: &mut [f32], up: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    neon::gelu_tanh(gate, up);
    #[cfg(not(target_arch = "aarch64"))]
    scalar::gelu_tanh(gate, up);
}

/// `x *= s`.
pub fn scale_inplace(x: &mut [f32], s: f32) {
    for v in x {
        *v *= s;
    }
}

/// `x = cap · tanh(x / cap)` (Gemma's final logit soft-cap); NEON with a
/// polynomial `exp` on aarch64.
#[inline]
pub fn softcap(x: &mut [f32], cap: f32) {
    #[cfg(target_arch = "aarch64")]
    neon::softcap(x, cap);
    #[cfg(not(target_arch = "aarch64"))]
    scalar::softcap(x, cap);
}

/// Multiply head `h` of `x` by `sigmoid(gates[h])` (LFM3's output gate).
pub fn gate_heads(x: &mut [f32], gates: &[f32], head_size: usize) {
    for (head, &g) in x.chunks_exact_mut(head_size).zip(gates) {
        let s = 1.0 / (1.0 + (-g).exp());
        for v in head {
            *v *= s;
        }
    }
}

/// SwiGLU in place, `gate_i = silu(gate_i) * up_i` (see [`scalar::swiglu`]);
/// NEON with a polynomial `exp` on aarch64.
#[inline]
pub fn swiglu(gate: &mut [f32], up: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    neon::swiglu(gate, up);
    #[cfg(not(target_arch = "aarch64"))]
    scalar::swiglu(gate, up);
}

/// `out = W · x`, `W` row-major `[out.len(), x.len()]`.
#[inline]
pub fn matmul(out: &mut [f32], x: &[f32], w: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    neon::gemv(out, x, w);
    #[cfg(target_arch = "x86_64")]
    if x86::has_avx2() {
        return x86::gemv(out, x, w);
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::matmul(out, x, w);
}

/// Batched `out[t] = W · x[t]` for `t` tokens (prefill). `x` is `[t, n]`,
/// `out` is `[t, d]`, `W` is `[d, n]`.
#[inline]
pub fn matmul_batch(out: &mut [f32], x: &[f32], w: &[f32], t: usize) {
    #[cfg(target_arch = "aarch64")]
    neon::gemm(out, x, w, t);
    #[cfg(target_arch = "x86_64")]
    if x86::has_avx2() {
        return x86::gemm(out, x, w, t);
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::matmul_batch(out, x, w, t);
}

/// Attention of one query head over positions `0..=pos` (see
/// [`scalar::attention_head`] for the contract).
#[inline]
pub fn attention_head<R: KvRow>(out: &mut [f32], q: &[f32], keys: impl Fn(usize) -> R, values: impl Fn(usize) -> R, pos: usize, scores: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    neon::attention_head(out, q, keys, values, pos, scores);
    #[cfg(target_arch = "x86_64")]
    if x86::has_avx2() {
        return x86::attention_head(out, q, keys, values, pos, scores);
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::attention_head(out, q, keys, values, pos, scores);
}

/// [`attention_head`] for consecutive query heads that share one K/V head:
/// `q` and `out` hold them one after another (hs floats each), `scores`
/// needs one row of `pos + 1` per head. Same results as calling
/// [`attention_head`] once per head.
#[inline]
pub fn attention_group<R: KvRow>(
    out: &mut [f32],
    q: &[f32],
    hs: usize,
    keys: impl Fn(usize) -> R,
    values: impl Fn(usize) -> R,
    pos: usize,
    scores: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    neon::attention_group(out, q, hs, keys, values, pos, scores);
    #[cfg(not(target_arch = "aarch64"))]
    for (oh, qh) in out.chunks_exact_mut(hs).zip(q.chunks_exact(hs)) {
        attention_head(oh, qh, &keys, &values, pos, scores);
    }
}

/// [`attention_group`] over only the last `window` positions ending at
/// `pos` (a sliding-window layer). `scores` needs `min(window, pos + 1)`
/// entries. A full layer passes `usize::MAX`.
pub fn attention_group_window<R: KvRow>(
    out: &mut [f32],
    q: &[f32],
    hs: usize,
    keys: impl Fn(usize) -> R,
    values: impl Fn(usize) -> R,
    pos: usize,
    window: usize,
    scores: &mut [f32],
) {
    let start = (pos + 1).saturating_sub(window);
    let n = pos + 1 - start;
    attention_group(out, q, hs, |t| keys(start + t), |t| values(start + t), n - 1, scores);
}

/// [`attention_head`] with a sliding window.
#[allow(clippy::too_many_arguments)]
pub fn attention_head_window<R: KvRow>(
    out: &mut [f32],
    q: &[f32],
    keys: impl Fn(usize) -> R,
    values: impl Fn(usize) -> R,
    pos: usize,
    window: usize,
    scores: &mut [f32],
) {
    attention_group_window(out, q, q.len(), keys, values, pos, window, scores);
}

/// One depthwise causal short-conv step: `out[ch] = Σ_{k < width-1}
/// state[k][ch] · weight[ch][k] + u[ch] · weight[ch][width-1]`, then the
/// state shifts one row and `u` becomes its last row.
pub fn short_conv_step(u: &[f32], weight: &[f32], state: &mut [f32], dim: usize, width: usize, out: &mut [f32]) {
    assert_eq!((u.len(), out.len(), weight.len()), (dim, dim, dim * width));
    assert!((1..=7).contains(&width));
    assert_eq!(state.len(), 6 * dim);
    for ch in 0..dim {
        let mut acc = 0.0;
        for k in 0..width - 1 {
            acc += state[k * dim + ch] * weight[ch * width + k];
        }
        acc += u[ch] * weight[ch * width + width - 1];
        out[ch] = acc;
    }
    state.copy_within(dim..6 * dim, 0);
    state[5 * dim..].copy_from_slice(u);
}

/// [`short_conv_step`] with a state of exactly `width − 1` rows (Qwen3.5's
/// Gated DeltaNet conv over q/k/v: width 4, 3 saved rows).
pub fn causal_conv_step(u: &[f32], weight: &[f32], state: &mut [f32], dim: usize, width: usize, out: &mut [f32]) {
    assert_eq!((u.len(), out.len(), weight.len(), state.len()), (dim, dim, dim * width, (width - 1) * dim));
    for ch in 0..dim {
        let mut acc = 0.0;
        for k in 0..width - 1 {
            acc += state[k * dim + ch] * weight[ch * width + k];
        }
        acc += u[ch] * weight[ch * width + width - 1];
        out[ch] = acc;
    }
    if width > 1 {
        state.copy_within(dim.., 0);
        state[(width - 2) * dim..].copy_from_slice(u);
    }
}

/// `x = silu(x) = x · sigmoid(x)` in place.
pub fn silu_inplace(x: &mut [f32]) {
    for v in x {
        *v /= 1.0 + (-*v).exp();
    }
}

/// `x = x / sqrt(Σ x² + eps)` (the L2 norm of FLA and transformers'
/// Gated DeltaNet, eps 1e-6 inside the root).
pub fn l2norm_inplace(x: &mut [f32], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let s = 1.0 / (ss + eps).sqrt();
    for v in x {
        *v *= s;
    }
}

/// Multiply each element of `x` by `sigmoid(gates[i])` (Qwen3.5's attention
/// output gate, one per element).
pub fn gate_elems(x: &mut [f32], gates: &[f32]) {
    assert_eq!(x.len(), gates.len());
    for (v, &g) in x.iter_mut().zip(gates) {
        *v /= 1.0 + (-g).exp();
    }
}

/// One token of the gated delta rule for one head. `state` is `[k_dim,
/// v_dim]` row-major (row i: key element i), `q` and `k` already
/// L2-normalized and `q` scaled by 1/√k_dim:
///
/// ```text
/// S ← decay · S
/// δ = β · (v − Sᵀk)           (Sᵀk: what S recalls for k)
/// S ← S + k δᵀ
/// out = Sᵀq
/// ```
pub fn delta_rule_step(state: &mut [f32], q: &[f32], k: &[f32], v: &[f32], decay: f32, beta: f32, out: &mut [f32]) {
    let (kd, vd) = (k.len(), v.len());
    assert_eq!((state.len(), q.len(), out.len()), (kd * vd, kd, vd));
    assert!(vd <= 256, "v heads wider than 256");
    let mut delta = [0f32; 256];
    let delta = &mut delta[..vd];
    for (row, &ki) in state.chunks_exact_mut(vd).zip(k) {
        for (s, d) in row.iter_mut().zip(delta.iter_mut()) {
            *s *= decay;
            *d += *s * ki;
        }
    }
    for (d, &vj) in delta.iter_mut().zip(v) {
        *d = (vj - *d) * beta;
    }
    out.fill(0.0);
    for ((row, &ki), &qi) in state.chunks_exact_mut(vd).zip(k).zip(q) {
        for ((s, &d), o) in row.iter_mut().zip(delta.iter()).zip(out.iter_mut()) {
            *s += ki * d;
            *o += *s * qi;
        }
    }
}

/// `x = max(x, 0)²` in place (squared ReLU).
pub fn relu2_inplace(x: &mut [f32]) {
    for v in x {
        let r = v.max(0.0);
        *v = r * r;
    }
}

/// A causal depthwise conv of four taps over channels stored side by side,
/// then SiLU: `out = silu(Σ_i u_i · w_i)`, tap 0 the oldest token's.
pub fn conv4_silu(out: &mut [f32], u: [&[f32]; 4], w: [&[f32]; 4]) {
    assert!(u.iter().chain(&w).all(|s| s.len() == out.len()));
    #[cfg(target_arch = "aarch64")]
    neon::conv4_silu(out, u, w);
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (i, o) in out.iter_mut().enumerate() {
            *o = u[0][i] * w[0][i] + u[1][i] * w[1][i] + u[2][i] * w[2][i] + u[3][i] * w[3][i];
        }
        silu_inplace(out);
    }
}

/// [`short_conv_step`] for `t` consecutive tokens.
pub fn short_conv_rows(u: &[f32], weight: &[f32], state: &mut [f32], dim: usize, width: usize, out: &mut [f32], t: usize) {
    assert_eq!((u.len(), out.len()), (t * dim, t * dim));
    for i in 0..t {
        short_conv_step(&u[i * dim..(i + 1) * dim], weight, state, dim, width, &mut out[i * dim..(i + 1) * dim]);
    }
}

/// Output rows per block when splitting across threads: whole 4-row tiles,
/// and 16 floats = one 64-byte line, so threads never write the same line.
const ROW_BLOCK: usize = 16;

/// Rows per pass up to which the few-row path runs instead of `smmla`: each
/// group of four weight rows is read once and used for all tokens (the
/// non-`smmla` row loop keeps it in L1 across them), with decode's
/// activation format and arithmetic per row. Set by F3's measurement.
const T_FEW: usize = 8;

/// `T_FEW`, or a lower limit for an A/B run: `AETHER_FEW=0` sends every pass
/// to the `smmla` path, `AETHER_FEW=2` only 2-token passes to the few-row one.
/// Read once; a measurement aid, like `AETHER_DECODE_GUIDED`.
fn few_cap() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("AETHER_FEW").ok().and_then(|v| v.parse().ok()).unwrap_or(T_FEW).min(T_FEW))
}

/// [`few_cap`] for `w`: Q4_0x4/Q5_0x4 stop at 3, where the `smmla` path is
/// faster (F3: at t = 4, 50.9 ms against 61.9 on Q4_0 at one rung); the
/// K-quants and Q8_0x4 stay with few rows to 8 (Q4_K_M 77.8 against 188.9).
fn few_limit(w: &Weight) -> usize {
    let n = few_cap();
    match w {
        Weight::Q4_0x4(_) | Weight::Q5_0x4(_) => n.min(3),
        // The formats F1's kernels cover (the four-row layouts and their
        // plain sources).
        Weight::Q4_0(_) | Weight::Q5_0(_) | Weight::Q8_0(_) | Weight::Q8_0x4(_) | Weight::Q4_K(_) | Weight::Q6_K(_) | Weight::Q4_Kx4(_) | Weight::Q6_Kx4(_) => {
            n
        }
        // Q1_0/Q2_0/IQ1_S keep their own path (their batched tests check it).
        _ => 0,
    }
}

/// The smallest [`few_limit`] of a shared-input group: a mixed group takes
/// the stricter one, so it never runs a format past its measured limit.
fn few_limit_many(ws: &[&Weight]) -> usize {
    ws.iter().map(|w| few_limit(w)).min().unwrap_or(T_FEW)
}

/// Runs `body` with `T` bound to the few-row count (`2..=T_FEW`), so the
/// per-format kernels are monomorphized for one token count each.
#[cfg(target_arch = "aarch64")]
macro_rules! with_t {
    ($t:expr, $body:block) => {
        match $t {
            2 => {
                const T: usize = 2;
                $body
            }
            3 => {
                const T: usize = 3;
                $body
            }
            4 => {
                const T: usize = 4;
                $body
            }
            5 => {
                const T: usize = 5;
                $body
            }
            6 => {
                const T: usize = 6;
                $body
            }
            7 => {
                const T: usize = 7;
                $body
            }
            8 => {
                const T: usize = 8;
                $body
            }
            _ => unreachable!("few rows: t in 2..=T_FEW"),
        }
    };
}

/// [`matmul`] split by output rows across `pool` (or on this thread when
/// `pool` is `None` or has one thread). Each row's sum is computed exactly
/// as in the single-threaded kernel, so the result is bit-identical.
#[track_caller]
pub fn matmul_on(pool: Option<&ThreadPool>, out: &mut [f32], x: &[f32], w: &[f32]) {
    let _site = crate::pool::profile::scope();
    let Some(pool) = pool.filter(|p| p.threads() > 1) else { return matmul(out, x, w) };
    let n = x.len();
    assert_eq!(w.len(), out.len() * n, "W must be out.len() x x.len()");
    let o = SharedOut(out.as_mut_ptr());
    let block = crate::pool::block_size(out.len(), pool.threads(), ROW_BLOCK);
    pool.for_blocks(out.len(), block, &|r| {
        // SAFETY: `for_blocks` hands each block of rows to exactly one thread.
        let mine = unsafe { std::slice::from_raw_parts_mut(o.ptr().add(r.start), r.len()) };
        matmul(mine, x, &w[r.start * n..r.end * n]);
    });
}

/// [`matmul_batch`] split by output rows (all tokens per thread) across
/// `pool`. Bit-identical to the single-threaded call.
pub fn matmul_batch_on(pool: Option<&ThreadPool>, out: &mut [f32], x: &[f32], w: &[f32], t: usize) {
    let Some(pool) = pool.filter(|p| p.threads() > 1) else { return matmul_batch(out, x, w, t) };
    let (n, d) = (x.len() / t.max(1), out.len() / t.max(1));
    assert_eq!((x.len(), out.len(), w.len()), (t * n, t * d, d * n), "shapes");
    let o = SharedOut(out.as_mut_ptr());
    pool.for_blocks(d, crate::pool::block_size(d, pool.threads(), ROW_BLOCK), &|r| {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: shapes checked above; each block of rows goes to one thread.
        unsafe {
            neon::gemm_rows(o.ptr(), d, r, x, w, t)
        };
        #[cfg(target_arch = "x86_64")]
        {
            if x86::has_avx2() {
                // SAFETY: shapes checked above; each block of rows goes to one
                // thread, and row blocks are whole tiles (ROW_BLOCK is 16).
                unsafe { x86::gemm_rows(o.ptr(), d, r, x, w, t) };
            } else {
                matmul_batch_rows_scalar(o, d, r, x, w, t);
            }
        }
        #[cfg(all(not(target_arch = "aarch64"), not(target_arch = "x86_64")))]
        matmul_batch_rows_scalar(o, d, r, x, w, t);
    });
}

/// [`matmul_on`] / [`matmul_batch_on`] for a bf16 matrix: the f32 kernels'
/// results on the widened matrix, bit for bit.
fn bf16_on(pool: Option<&ThreadPool>, out: &mut [f32], x: &[f32], w: &[u16], t: usize) {
    let (n, d) = (x.len() / t.max(1), out.len() / t.max(1));
    assert_eq!((x.len(), out.len(), w.len()), (t * n, t * d, d * n), "shapes");
    let o = SharedOut(out.as_mut_ptr());
    let rows = |r: std::ops::Range<usize>| {
        #[cfg(target_arch = "aarch64")]
        if t == 1 {
            // SAFETY: each block of rows goes to exactly one thread.
            let mine = unsafe { std::slice::from_raw_parts_mut(o.ptr().add(r.start), r.len()) };
            return neon::gemv_bf16(mine, x, &w[r.start * n..r.end * n]);
        }
        // Four rows at a time (a tile of the f32 kernels) widened into a
        // buffer that stays in L1 while every token uses it.
        let (mut wide, mut tile) = (crate::aligned::AlignedBuf::zeros(4 * n), vec![0.0f32; 4 * t]);
        for i in r.clone().step_by(4) {
            let k = 4.min(r.end - i);
            let (wide, tile) = (&mut wide[..k * n], &mut tile[..k * t]);
            crate::weight::widen_bf16(wide, &w[i * n..(i + k) * n]);
            if t == 1 {
                matmul(tile, x, wide)
            } else {
                matmul_batch(tile, x, wide, t)
            }
            for (tt, v) in tile.chunks_exact(k).enumerate() {
                // SAFETY: rows i..i + k of token tt are this call's alone.
                unsafe { std::slice::from_raw_parts_mut(o.ptr().add(tt * d + i), k) }.copy_from_slice(v);
            }
        }
    };
    match pool.filter(|p| p.threads() > 1) {
        Some(p) => p.for_blocks(d, crate::pool::block_size(d, p.threads(), ROW_BLOCK), &rows),
        None => rows(0..d),
    }
}

/// One row block of [`matmul_batch_on`] on the scalar kernel: every token,
/// each row summed exactly as [`scalar::matmul`] sums it.
#[cfg(not(target_arch = "aarch64"))]
fn matmul_batch_rows_scalar(o: SharedOut, d: usize, r: std::ops::Range<usize>, x: &[f32], w: &[f32], t: usize) {
    let n = x.len() / t.max(1);
    for tt in 0..t {
        // SAFETY: the caller hands each block of rows to exactly one thread.
        let mine = unsafe { std::slice::from_raw_parts_mut(o.ptr().add(tt * d + r.start), r.len()) };
        scalar::matmul(mine, &x[tt * n..(tt + 1) * n], &w[r.start * n..r.end * n]);
    }
}

/// Quantizes `t` activation vectors (`x` is `[t, n]`, n a multiple of 32)
/// to Q8_0 for the integer dot-product kernels, one token per piece across
/// `pool` (the tests' form of [`quantize_activations_into`]).
#[cfg(all(test, target_arch = "aarch64"))]
fn quantize_activations(pool: Option<&ThreadPool>, x: &[f32], t: usize) -> Vec<BlockQ8_0> {
    let mut q = Vec::new();
    quantize_activations_into(pool, x, t, &mut q);
    q
}

/// Whether decode runs without one of its work splits, for A/B runs:
/// `AETHER_DECODE_OFF=wide-heads` (wide heads' attention one whole head a
/// thread, not in chunks). Read once. The results differ by rounding at
/// most.
#[cfg(target_arch = "aarch64")]
pub(crate) fn decode_off(what: &str) -> bool {
    static OFF: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    OFF.get_or_init(|| std::env::var("AETHER_DECODE_OFF").unwrap_or_default()).split(',').any(|w| w == what)
}

/// Quantizes `t` activation vectors (`x` is `[t, n]`, n a multiple of 32)
/// to Q8_0 for the integer dot-product kernels, into `q` (its memory
/// reused), one token at a time across `pool`.
fn quantize_activations_into(pool: Option<&ThreadPool>, x: &[f32], t: usize, q: &mut Vec<BlockQ8_0>) {
    let n = x.len() / t;
    q.clear();
    q.resize(x.len() / QK, BlockQ8_0 { d: 0, qs: [0; QK] });
    crate::pool::par_chunks_mut(pool, q, n / QK, &|i, q| {
        let x = &x[i * n..(i + 1) * n];
        #[cfg(target_arch = "aarch64")]
        neon_quant::quantize_q8_0(x, q);
        #[cfg(not(target_arch = "aarch64"))]
        crate::quant::quantize_q8_0(x, q);
    });
}

/// Σ of each Q8_0 block's 32 int8 values, once per activation vector: the
/// transposed Q1_0 decode needs the same sums for every group of four rows,
/// so they are computed here rather than in each group.
fn q8_0_sums(x: &[BlockQ8_0]) -> Vec<i32> {
    x.iter().map(|b| b.qs.iter().map(|&q| i32::from(q)).sum()).collect()
}

/// True for the formats whose dot products take Q8_K activations: all
/// K-quants, row-major or repacked.
fn needs_q8_k(w: &Weight) -> bool {
    matches!(w, Weight::Q4_K(_) | Weight::Q6_K(_) | Weight::Q4_Kx4(_) | Weight::Q6_Kx4(_))
}

/// Whether the 1-bit and ternary decode takes Q8_K activations (the
/// default) or Q8_0 (`AETHER_ONEBIT_ACT=q8_0`, kept for A/B runs and KL
/// comparisons; plans/one-bit.md, B8). With Q8_K a weight block's integer
/// sum is scaled once instead of once per 32 values. Read once.
fn onebit_q8_k_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AETHER_ONEBIT_ACT").map_or(true, |v| v != "q8_0"))
}

/// True for the matrices whose non-`smmla` products take Q8_K activations:
/// the K-quants, and Q1_0 / Q2_0 rows of whole 256-value blocks while
/// [`onebit_q8_k_enabled`].
fn wants_q8_k(w: &Weight, n: usize) -> bool {
    needs_q8_k(w) || (matches!(w, Weight::Q1_0(_) | Weight::Q1_0t(_) | Weight::Q2_0(_) | Weight::Q2_0t(_)) && n.is_multiple_of(QK_K) && onebit_q8_k_enabled())
}

/// Quantizes `t` activation vectors to Q8_K (256 values per block), one
/// token at a time across `pool`. K-quant matrices use these: one f32 scale
/// per super-block lets their sub-block scales stay in int32.
fn quantize_q8_k_activations(pool: Option<&ThreadPool>, x: &[f32], t: usize, q: &mut Vec<BlockQ8_K>) {
    let n = x.len() / t;
    assert!(n.is_multiple_of(QK_K), "a K-quant activation is whole super-blocks");
    q.clear();
    q.resize(x.len() / QK_K, BlockQ8_K { d: 0.0, qs: [0; QK_K], bsums: [0; QK_K / 16] });
    crate::pool::par_chunks_mut(pool, q, n / QK_K, &|i, q| {
        crate::quant::quantize_q8_k(&x[i * n..(i + 1) * n], q);
    });
}

/// A product's quantized activations: Q8_0 blocks (`xq`) with their scales
/// as f32 (`xd`), Q8_K blocks (`xk`) for K-quant matrices, and the Q8_0
/// blocks broadcast for the decode GEMV (`xb`). Each is empty when the
/// product does not use it.
#[derive(Default)]
struct Acts {
    xq: Vec<BlockQ8_0>,
    xd: Vec<f32>,
    xk: Vec<BlockQ8_K>,
    xb: Vec<i8>,
}

impl Acts {
    /// Quantizes `x` (`t` tokens) as the product needs: Q8_0 (and its f32
    /// scales) if `q8_0`, Q8_K if `q8_k`, the decode broadcast if `q8_0`
    /// and [`decode_broadcast`] says one of `ws` reads it.
    fn fill(&mut self, pool: Option<&ThreadPool>, x: &[f32], t: usize, q8_0: bool, q8_k: bool, ws: &[&Weight]) {
        self.xq.clear();
        self.xd.clear();
        self.xk.clear();
        self.xb.clear();
        if q8_0 {
            quantize_activations_into(pool, x, t, &mut self.xq);
            // The activation's scales as f32, converted once rather than per row.
            self.xd.extend(self.xq.iter().map(|b| crate::quant::f16_to_f32(b.d)));
            decode_broadcast(ws, &self.xq, t, &mut self.xb);
        }
        if q8_k {
            quantize_q8_k_activations(pool, x, t, &mut self.xk);
        }
    }
}

/// Runs `f` on activation buffers: for one token (decode, every product of
/// every layer) the calling thread's own, kept between calls so decode
/// allocates nothing; for a prompt new ones, so no prompt-sized buffers
/// stay behind.
fn with_acts<R>(t: usize, f: impl FnOnce(&mut Acts) -> R) -> R {
    thread_local!(static DECODE: std::cell::RefCell<Acts> = std::cell::RefCell::new(Acts::default()));
    if t == 1 { DECODE.with_borrow_mut(f) } else { f(&mut Acts::default()) }
}

/// One row's dot product with one quantized activation (any CPU).
#[inline]
fn dot1(w: &Weight, i: usize, nb: usize, x: &[BlockQ8_0], xk: Option<&[BlockQ8_K]>) -> f32 {
    let k = || xk.expect("a K-quant row needs Q8_K activations");
    match w {
        // A 1-bit or ternary row given Q8_K (see `wants_q8_k`).
        Weight::Q1_0(b) if xk.is_some() && onebit_q8_k_enabled() => crate::quant::scalar::dot_q1_0_q8_k(&b[i * nb / 4..(i + 1) * nb / 4], k()),
        Weight::Q1_0t(b) if xk.is_some() && onebit_q8_k_enabled() => crate::quant::scalar::dot_q1_0t_q8_k(&b[i * nb / 4..(i + 1) * nb / 4], k()),
        Weight::Q2_0(b) if xk.is_some() && onebit_q8_k_enabled() => crate::quant::scalar::dot_q2_0_q8_k(&b[i * nb / 2..(i + 1) * nb / 2], k()),
        Weight::Q2_0t(b) if xk.is_some() && onebit_q8_k_enabled() => crate::quant::scalar::dot_q2_0t_q8_k(&b[i * nb / 2..(i + 1) * nb / 2], k()),
        Weight::Q2_0t(b) => crate::quant::scalar::dot_q2_0t_q8_0(&b[i * nb / 2..(i + 1) * nb / 2], x),
        #[cfg(target_arch = "aarch64")]
        Weight::Q8_0(b) => neon_quant::dot_q8_0_q8_0(&b[i * nb..(i + 1) * nb], x),
        #[cfg(target_arch = "aarch64")]
        Weight::Q4_0(b) => neon_quant::dot_q4_0_q8_0(&b[i * nb..(i + 1) * nb], x),
        #[cfg(target_arch = "aarch64")]
        Weight::Q5_0(b) => neon_quant::dot_q5_0_q8_0(&b[i * nb..(i + 1) * nb], x),
        #[cfg(target_arch = "aarch64")]
        Weight::Q1_0(b) => neon_quant::dot_q1_0_q8_0(&b[i * nb / 4..(i + 1) * nb / 4], x),
        Weight::Q1_0t(b) => crate::quant::scalar::dot_q1_0t_q8_0(&b[i * nb / 4..(i + 1) * nb / 4], x),
        Weight::IQ1_S(b) => crate::quant::scalar::dot_iq1_s_q8_0(&b[i * nb / 8..(i + 1) * nb / 8], x),
        #[cfg(target_arch = "aarch64")]
        Weight::Q2_0(b) => neon_quant::dot_q2_0_q8_0(&b[i * nb / 2..(i + 1) * nb / 2], x),
        #[cfg(not(target_arch = "aarch64"))]
        Weight::Q2_0(b) => crate::quant::scalar::dot_q2_0_q8_0(&b[i * nb / 2..(i + 1) * nb / 2], x),
        #[cfg(target_arch = "aarch64")]
        Weight::Q4_K(b) => neon_quant::dot_q4_k_q8_k(&b[i * nb / 8..(i + 1) * nb / 8], k()),
        #[cfg(target_arch = "aarch64")]
        Weight::Q6_K(b) => neon_quant::dot_q6_k_q8_k(&b[i * nb / 8..(i + 1) * nb / 8], k()),
        #[cfg(not(target_arch = "aarch64"))]
        Weight::Q8_0(b) => crate::quant::scalar::dot_q8_0_q8_0(&b[i * nb..(i + 1) * nb], x),
        #[cfg(not(target_arch = "aarch64"))]
        Weight::Q4_0(b) => crate::quant::scalar::dot_q4_0_q8_0(&b[i * nb..(i + 1) * nb], x),
        #[cfg(not(target_arch = "aarch64"))]
        Weight::Q5_0(b) => crate::quant::scalar::dot_q5_0_q8_0(&b[i * nb..(i + 1) * nb], x),
        #[cfg(not(target_arch = "aarch64"))]
        Weight::Q4_K(b) => crate::quant::scalar::dot_q4_k_q8_k(&b[i * nb / 8..(i + 1) * nb / 8], k()),
        #[cfg(not(target_arch = "aarch64"))]
        Weight::Q6_K(b) => crate::quant::scalar::dot_q6_k_q8_k(&b[i * nb / 8..(i + 1) * nb / 8], k()),
        #[cfg(not(target_arch = "aarch64"))]
        Weight::Q1_0(b) => crate::quant::scalar::dot_q1_0_q8_0(&b[i * nb / 4..(i + 1) * nb / 4], x),
        Weight::F32(_) | Weight::BF16(_) => unreachable!(),
        Weight::Q8_0x4(_) | Weight::Q4_0x4(_) | Weight::Q5_0x4(_) | Weight::Q4_Kx4(_) | Weight::Q6_Kx4(_) => unreachable!("repacked rows go four at a time"),
    }
}

/// True when the 4-row integer kernels can run (AArch64 with `sdot`).
fn has_dot4() -> bool {
    #[cfg(target_arch = "aarch64")]
    return neon_quant::has_dotprod();
    #[cfg(not(target_arch = "aarch64"))]
    return false;
}

/// Rows `i..i+4` · one quantized activation. Only called when
/// [`has_dot4`] is true; for repacked weights `i` is a multiple of 4 (rows
/// are handed out in blocks of [`ROW_BLOCK`]).
#[inline]
#[allow(unused_variables)]
#[allow(clippy::too_many_arguments)]
fn dot4(w: &Weight, i: usize, nb: usize, x: &[BlockQ8_0], xd: &[f32], xk: Option<&[BlockQ8_K]>, xsum: Option<&[i32]>) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        let rows = |k: usize| (i + k) * nb..(i + k + 1) * nb;
        let k = || xk.expect("a K-quant row needs Q8_K activations");
        // SAFETY: callers check has_dot4 (dotprod present); every row slice
        // has nb blocks.
        unsafe {
            match w {
                Weight::Q8_0(b) => neon_quant::dot4_q8_0_q8_0([0, 1, 2, 3].map(|k| &b[rows(k)]), x, xd),
                Weight::Q4_0(b) => neon_quant::dot4_q4_0_q8_0([0, 1, 2, 3].map(|k| &b[rows(k)]), x, xd),
                Weight::Q5_0(b) => neon_quant::dot4_q5_0_q8_0([0, 1, 2, 3].map(|k| &b[rows(k)]), x, xd),
                // The file layout is repacked wherever `smmla` runs; without
                // it, a Q8_K activation takes the one-row reference.
                Weight::Q1_0(b) if xk.is_some() && onebit_q8_k_enabled() => {
                    [0, 1, 2, 3].map(|r| crate::quant::scalar::dot_q1_0_q8_k(&b[(i + r) * nb / 4..(i + r + 1) * nb / 4], k()))
                }
                Weight::Q1_0(b) => neon_quant::dot4_q1_0_q8_0([0, 1, 2, 3].map(|k| &b[(i + k) * nb / 4..(i + k + 1) * nb / 4]), x, xd),
                Weight::Q1_0t(b) => {
                    let rows = [0, 1, 2, 3].map(|k| &b[(i + k) * nb / 4..(i + k + 1) * nb / 4]);
                    if let Some(xk) = xk.filter(|_| onebit_q8_k_enabled()) {
                        return neon_quant::dot4_q1_0t_q8_k(rows, xk);
                    }
                    match xsum {
                        Some(s) => neon_quant::dot4_q1_0t_q8_0_sums(rows, x, xd, s),
                        None => neon_quant::dot4_q1_0t_q8_0(rows, x, xd),
                    }
                }
                Weight::Q2_0(b) => {
                    let rows = [0, 1, 2, 3].map(|k| &b[(i + k) * nb / 2..(i + k + 1) * nb / 2]);
                    if let Some(xk) = xk.filter(|_| onebit_q8_k_enabled()) {
                        return neon_quant::dot4_q2_0_q8_k(rows, xk);
                    }
                    neon_quant::dot4_q2_0_q8_0(rows, x, xd, xsum.expect("Q2_0 decode needs the activation sums"))
                }
                Weight::Q2_0t(b) => {
                    let rows = [0, 1, 2, 3].map(|k| &b[(i + k) * nb / 2..(i + k + 1) * nb / 2]);
                    if let Some(xk) = xk.filter(|_| onebit_q8_k_enabled()) {
                        return neon_quant::dot4_q2_0_q8_k(rows, xk);
                    }
                    neon_quant::dot4_q2_0_q8_0(rows, x, xd, xsum.expect("Q2_0 decode needs the activation sums"))
                }
                // No four-row IQ1_S kernel yet; `quant_rows` keeps it on the
                // one-row scalar path.
                Weight::IQ1_S(b) => [0, 1, 2, 3].map(|k| crate::quant::scalar::dot_iq1_s_q8_0(&b[(i + k) * nb / 8..(i + k + 1) * nb / 8], x)),
                Weight::Q4_K(b) => neon_quant::dot4_q4_k_q8_k([0, 1, 2, 3].map(|k| &b[(i + k) * nb / 8..(i + k + 1) * nb / 8]), k()),
                Weight::Q6_K(b) => neon_quant::dot4_q6_k_q8_k([0, 1, 2, 3].map(|k| &b[(i + k) * nb / 8..(i + k + 1) * nb / 8]), k()),
                Weight::Q8_0x4(b) => neon_quant::gemv4_q8_0x4(&b[group(i, nb)], x, xd),
                Weight::Q4_0x4(b) => neon_quant::gemv4_q4_0x4(&b[group(i, nb)], x, xd),
                Weight::Q5_0x4(b) => neon_quant::gemv4_q5_0x4(&b[group(i, nb)], x, xd),
                Weight::Q4_Kx4(b) => neon_quant::dot4_q4_k_q8_k_x4(&b[group(i, nb / 8)], k()),
                Weight::Q6_Kx4(b) => neon_quant::dot4_q6_k_q8_k_x4(&b[group(i, nb / 8)], k()),
                Weight::F32(_) | Weight::BF16(_) => unreachable!(),
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    unreachable!("dot4 needs the AArch64 sdot kernels")
}

/// True when the `smmla` kernels can run (i8mm present).
#[cfg(target_arch = "aarch64")]
fn has_mmla() -> bool {
    neon_quant::has_i8mm()
}

/// Whether models should repack their quantized matrices four rows at a
/// time (see [`Weight::repack`]): yes where the `smmla` kernels run, which
/// then need no interleaving in their loops (decode uses the matching
/// `sdot` GEMV).
pub fn repack_weights() -> bool {
    #[cfg(target_arch = "aarch64")]
    return has_mmla() && has_dot4();
    #[cfg(not(target_arch = "aarch64"))]
    return false;
}

/// The blocks of the repacked group holding rows `i..i+4` (`i` a multiple
/// of 4), rows of `nb` blocks.
#[cfg(target_arch = "aarch64")]
fn group(i: usize, nb: usize) -> std::ops::Range<usize> {
    assert!(i.is_multiple_of(4), "repacked rows start at a multiple of 4");
    i / 4 * nb..(i / 4 + 1) * nb
}

/// Rows `rows` · the tokens of pairs `ps` (see [`neon_quant::mmla4`]). Only
/// called when [`has_mmla`] is true.
#[cfg(target_arch = "aarch64")]
#[inline]
fn mmla4<const P: usize>(w: &Weight, rows: [usize; 4], ps: [usize; P], xp: &[neon_quant::PairQ8], nb: usize) -> neon_quant::Tiles<P> {
    let x = ps.map(|p| &xp[p * nb..(p + 1) * nb]);
    // SAFETY: callers check has_mmla (i8mm present); every row and pair
    // slice has nb blocks.
    unsafe {
        match w {
            Weight::Q8_0(b) => neon_quant::mmla4_q8_0(rows.map(|i| &b[i * nb..(i + 1) * nb]), x),
            Weight::Q4_0(b) => neon_quant::mmla4_q4_0(rows.map(|i| &b[i * nb..(i + 1) * nb]), x),
            Weight::Q5_0(b) => neon_quant::mmla4_q5_0(rows.map(|i| &b[i * nb..(i + 1) * nb]), x),
            Weight::Q4_K(_) | Weight::Q6_K(_) | Weight::Q4_Kx4(_) | Weight::Q6_Kx4(_) => unreachable!("K-quants are unpacked first (see unpack_k4)"),
            Weight::Q8_0x4(b) => neon_quant::mmla4_q8_0x4(&b[group4(rows, nb)], x),
            Weight::Q4_0x4(b) => neon_quant::mmla4_q4_0x4(&b[group4(rows, nb)], x),
            Weight::Q5_0x4(b) => neon_quant::mmla4_q5_0x4(&b[group4(rows, nb)], x),
            Weight::Q1_0(b) => neon_quant::mmla4_q1_0(rows.map(|i| &b[i * nb / 4..(i + 1) * nb / 4]), x),
            Weight::Q1_0t(b) => neon_quant::mmla4_q1_0t(rows.map(|i| &b[i * nb / 4..(i + 1) * nb / 4]), x),
            Weight::Q2_0(b) => neon_quant::mmla4_q2_0(rows.map(|i| &b[i * nb / 2..(i + 1) * nb / 2]), x),
            Weight::Q2_0t(b) => neon_quant::mmla4_q2_0(rows.map(|i| &b[i * nb / 2..(i + 1) * nb / 2]), x),
            Weight::IQ1_S(_) => unreachable!("IQ1_S has no smmla kernel; linear_* keep it off this path"),
            Weight::F32(_) | Weight::BF16(_) => unreachable!(),
        }
    }
}

/// Whether `w` is a K-quant: [`quant_rows_mmla`] unpacks those four rows
/// at a time ([`unpack_k4`]) instead of calling [`mmla4`].
#[cfg(target_arch = "aarch64")]
fn is_k_quant(w: &Weight) -> bool {
    needs_q8_k(w)
}

/// Rows `rows` of a K-quant matrix (rows of `nb` 32-value blocks), unpacked
/// for [`neon_quant::mmla4_k`]: once per matmul for each group of four
/// rows, then used for every token.
#[cfg(target_arch = "aarch64")]
fn unpack_k4(w: &Weight, rows: [usize; 4], nb: usize) -> Vec<neon_quant::KBlock4> {
    use crate::quant::{BlockQ4_K, BlockQ6_K, QK_K, f16_to_f32, q4_k_scales_mins};
    use std::arch::aarch64::{int8x16_t, vget_high_s8, vget_low_s8, vst1_s8};
    // One super-block of row r into its 8 blocks: `sub(j)` gives block j's
    // values and its two half scales and bias.
    #[inline(always)]
    fn fill(o: &mut [neon_quant::KBlock4], r: usize, sub: impl Fn(usize) -> ([int8x16_t; 2], (f32, f32, f32))) {
        for (j, o) in o.iter_mut().enumerate() {
            let v;
            (v, (o.sa[r], o.sb[r], o.bias[r])) = sub(j);
            // Chunk c (8 values) of row r goes to bytes 32c + 8r.
            // SAFETY: 3 · 32 + 8r + 8 <= 128 bytes of qs (r < 4).
            unsafe {
                let q = o.qs.as_mut_ptr();
                vst1_s8(q.add(8 * r), vget_low_s8(v[0]));
                vst1_s8(q.add(32 + 8 * r), vget_high_s8(v[0]));
                vst1_s8(q.add(64 + 8 * r), vget_low_s8(v[1]));
                vst1_s8(q.add(96 + 8 * r), vget_high_s8(v[1]));
            }
        }
    }
    let nk = nb / (QK_K / QK);
    let mut out = vec![neon_quant::KBlock4 { qs: [0; 4 * QK], sa: [0.0; 4], sb: [0.0; 4], bias: [0.0; 4] }; nb];
    for (r, &row) in rows.iter().enumerate() {
        for (k, o) in out.as_chunks_mut::<{ QK_K / QK }>().0.iter_mut().enumerate() {
            match w {
                Weight::Q4_K(b) => {
                    let blk = &b[row * nk + k];
                    let (d, dmin) = (f16_to_f32(blk.d), f16_to_f32(blk.dmin));
                    let (sc, m) = q4_k_scales_mins(&blk.scales);
                    fill(o, r, |j| (neon_quant::q4_k_sub(blk, j), (d * sc[j] as f32, d * sc[j] as f32, -(dmin * m[j] as f32))));
                }
                Weight::Q6_K(b) => {
                    let blk = &b[row * nk + k];
                    let d = f16_to_f32(blk.d);
                    fill(o, r, |j| (neon_quant::q6_k_sub(blk, j), (d * blk.scales[2 * j] as f32, d * blk.scales[2 * j + 1] as f32, 0.0)));
                }
                Weight::Q4_Kx4(b) => {
                    let g = &b[rows[0] / 4 * nk + k];
                    let mut blk = BlockQ4_K { d: g.d[r], dmin: g.dmin[r], scales: [0; 12], qs: [0; 128] };
                    for c in 0..4 {
                        for v in 0..8 {
                            let at = 4 * v;
                            blk.qs[32 * c + at..32 * c + at + 4].copy_from_slice(&g.qs[128 * c + 16 * v + 4 * r..][..4]);
                        }
                    }
                    let (d, dmin) = (f16_to_f32(g.d[r]), f16_to_f32(g.dmin[r]));
                    fill(o, r, |j| {
                        (neon_quant::q4_k_sub(&blk, j), (d * g.scales[j * 4 + r] as f32, d * g.scales[j * 4 + r] as f32, -(dmin * g.mins[j * 4 + r] as f32)))
                    });
                }
                Weight::Q6_Kx4(b) => {
                    let g = &b[rows[0] / 4 * nk + k];
                    let mut blk = BlockQ6_K { ql: [0; 128], qh: [0; 64], scales: [0; 16], d: g.d[r] };
                    for n in 0..2 {
                        for v in 0..16 {
                            blk.ql[64 * n + 4 * v..64 * n + 4 * v + 4].copy_from_slice(&g.ql[n * 256 + 16 * v + 4 * r..][..4]);
                        }
                        for v in 0..8 {
                            blk.qh[32 * n + 4 * v..32 * n + 4 * v + 4].copy_from_slice(&g.qh[n * 128 + 16 * v + 4 * r..][..4]);
                        }
                    }
                    for s in 0..16 {
                        blk.scales[s] = g.scales[s * 4 + r];
                    }
                    let d = f16_to_f32(g.d[r]);
                    fill(o, r, |j| (neon_quant::q6_k_sub(&blk, j), (d * blk.scales[2 * j] as f32, d * blk.scales[2 * j + 1] as f32, 0.0)));
                }
                _ => unreachable!("unpack_k4 is for K-quants"),
            }
        }
    }
    out
}

/// [`group`] for four row indices, which must be one whole group.
#[cfg(target_arch = "aarch64")]
fn group4(rows: [usize; 4], nb: usize) -> std::ops::Range<usize> {
    assert!(rows == [0, 1, 2, 3].map(|k| rows[0] + k), "repacked rows go four at a time");
    group(rows[0], nb)
}

/// [`quant_rows`] with `smmla`: rows four at a time, and for each group of
/// four rows (which then stays in L1) all tokens 2·NP at a time and the
/// last 1–3 pairs in one narrower tile, from activations interleaved into
/// token pairs once per matmul (`xp`). Rows past the end are replaced by the
/// last one (an odd last token's pair holds it twice); each output's value
/// does not depend on its tile partners, so every element comes out the
/// same however the rows are split across threads.
///
/// # Safety
/// As for [`quant_rows`], with `xp` the pairs of all `t` tokens.
#[cfg(target_arch = "aarch64")]
unsafe fn quant_rows_mmla(out: SharedOut, d: usize, r: std::ops::Range<usize>, w: &Weight, xp: &[neon_quant::PairQ8], t: usize) {
    let pairs = t.div_ceil(2);
    let nb = xp.len() / pairs;
    let prof = crate::pool::profile::on();
    let mut unpacked = 0u64;
    for i in r.clone().step_by(4) {
        let rows = [0, 1, 2, 3].map(|k| (i + k).min(r.end - 1));
        let kb = if is_k_quant(w) {
            let t0 = prof.then(crate::pool::profile::now);
            let kb = unpack_k4(w, rows, nb);
            if let Some(t0) = t0 {
                unpacked += crate::pool::profile::now() - t0;
            }
            Some(kb)
        } else {
            None
        };
        let kb = kb.as_deref();
        // Full tiles of NP pairs, then one tile as wide as what is left.
        let mut p = 0;
        // SAFETY (all four): forwarded from the caller.
        unsafe {
            while p + neon_quant::NP <= pairs {
                tile::<{ neon_quant::NP }>(out, d, w, kb, rows, p, xp, nb, t);
                p += neon_quant::NP;
            }
            match pairs - p {
                1 => tile::<1>(out, d, w, kb, rows, p, xp, nb, t),
                2 => tile::<2>(out, d, w, kb, rows, p, xp, nb, t),
                3 => tile::<3>(out, d, w, kb, rows, p, xp, nb, t),
                _ => {}
            }
        }
    }
    crate::pool::profile::record("unpack_k4", unpacked);
}

/// One tile of [`quant_rows_mmla`]: rows `rows` × token pairs `p..p + P`
/// (`kb`: the rows unpacked, for K-quants), written to `out`.
///
/// # Safety
/// As for [`quant_rows_mmla`]; `p + P <= pairs`.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn tile<const P: usize>(
    out: SharedOut,
    d: usize,
    w: &Weight,
    kb: Option<&[neon_quant::KBlock4]>,
    rows: [usize; 4],
    p: usize,
    xp: &[neon_quant::PairQ8],
    nb: usize,
    t: usize,
) {
    let ps: [usize; P] = std::array::from_fn(|k| p + k);
    let v = match kb {
        // SAFETY: callers check has_mmla; every pair slice has nb entries,
        // as kb does.
        Some(kb) => unsafe { neon_quant::mmla4_k(kb, ps.map(|p| &xp[p * nb..(p + 1) * nb])) },
        None => mmla4(w, rows, ps, xp, nb),
    };
    for (rp, tp, v) in v.iter().enumerate().flat_map(|(rp, row)| row.iter().enumerate().map(move |(tp, v)| (rp, tp, v))) {
        for (k, v) in v.iter().enumerate() {
            let (row, tok) = (rows[2 * rp + k / 2], (2 * ps[tp] + k % 2).min(t - 1));
            // SAFETY: element (tok, row) lies in the caller's rows; a
            // duplicate row or token writes the same value again.
            unsafe { *out.ptr().add(tok * d + row) = *v };
        }
    }
}

/// `out[i] = row_i(W) · x` for quantized W, rows `r` of all `t` tokens,
/// with the activations already quantized (`xq` is `[t, nb]` blocks, `xd`
/// their scales as f32). Rows go four at a time where possible (each
/// activation block loaded once for four rows); each group of weight rows
/// stays in L1 across tokens. With i8mm and more than one token,
/// [`linear_batch_on`] runs the `smmla` version instead.
///
/// # Safety
/// `out` must be valid for `t·d` floats and no other thread may write
/// rows `r` of it during the call.
unsafe fn quant_rows(
    out: SharedOut,
    d: usize,
    r: std::ops::Range<usize>,
    w: &Weight,
    n: usize,
    xq: &[BlockQ8_0],
    xd: &[f32],
    xk: Option<&[BlockQ8_K]>,
    xsum: Option<&[i32]>,
    xb: &[i8],
    t: usize,
) {
    let nb = n / QK;
    let nbk = n / QK_K;
    // Only the AArch64 decode kernels read the broadcast.
    #[cfg(not(target_arch = "aarch64"))]
    let _ = xb;
    // A few rows: one weight group feeds every token before the next group
    // is read, with decode's arithmetic per token (see `T_FEW`).
    #[cfg(target_arch = "aarch64")]
    if (2..=few_limit(w)).contains(&t) && has_dot4() && r.start.is_multiple_of(4) && r.end.is_multiple_of(4) {
        let groups = r.start / 4..r.end / 4;
        match w {
            Weight::Q4_0x4(b) if !xb.is_empty() => {
                for gr in groups {
                    let g = &b[gr * nb..(gr + 1) * nb];
                    with_t!(t, {
                        let v = unsafe { neon_quant::gemv4_q4_0x4_t::<T>(g, nb, xb, xd) };
                        for tt in 0..T {
                            for k in 0..4 {
                                // SAFETY: element (tt, 4·gr + k) is in this call's rows.
                                unsafe { *out.ptr().add(tt * d + 4 * gr + k) = v[tt][k] };
                            }
                        }
                    });
                }
                return;
            }
            Weight::Q5_0x4(b) if !xb.is_empty() => {
                for gr in groups {
                    let g = &b[gr * nb..(gr + 1) * nb];
                    with_t!(t, {
                        let v = unsafe { neon_quant::gemv4_q5_0x4_t::<T>(g, nb, xb, xd) };
                        for tt in 0..T {
                            for k in 0..4 {
                                // SAFETY: element (tt, 4·gr + k) is in this call's rows.
                                unsafe { *out.ptr().add(tt * d + 4 * gr + k) = v[tt][k] };
                            }
                        }
                    });
                }
                return;
            }
            Weight::Q8_0x4(b) => {
                for gr in groups {
                    let g = &b[gr * nb..(gr + 1) * nb];
                    with_t!(t, {
                        let v = unsafe { neon_quant::gemv4_q8_0x4_t::<T>(g, nb, xq, xd) };
                        for tt in 0..T {
                            for k in 0..4 {
                                // SAFETY: element (tt, 4·gr + k) is in this call's rows.
                                unsafe { *out.ptr().add(tt * d + 4 * gr + k) = v[tt][k] };
                            }
                        }
                    });
                }
                return;
            }
            Weight::Q4_Kx4(b) => {
                if let Some(xk) = xk.filter(|xk| xk.len() >= t * nbk) {
                    let wide = t >= 4 && neon_quant::has_i8mm();
                    for gr in groups {
                        let g = &b[gr * nbk..(gr + 1) * nbk];
                        with_t!(t, {
                            let xs: [&[BlockQ8_K]; T] = std::array::from_fn(|tt| &xk[tt * nbk..(tt + 1) * nbk]);
                            let v =
                                if wide { unsafe { neon_quant::mmla4_q4_k_x4_t::<T>(g, xs) } } else { unsafe { neon_quant::dot4_q4_k_q8_k_x4_t::<T>(g, xs) } };
                            for tt in 0..T {
                                for k in 0..4 {
                                    // SAFETY: element (tt, 4·gr + k) is in this call's rows.
                                    unsafe { *out.ptr().add(tt * d + 4 * gr + k) = v[tt][k] };
                                }
                            }
                        });
                    }
                    return;
                }
            }
            Weight::Q6_Kx4(b) => {
                if let Some(xk) = xk.filter(|xk| xk.len() >= t * nbk) {
                    for gr in groups {
                        let g = &b[gr * nbk..(gr + 1) * nbk];
                        with_t!(t, {
                            let xs: [&[BlockQ8_K]; T] = std::array::from_fn(|tt| &xk[tt * nbk..(tt + 1) * nbk]);
                            let v = unsafe { neon_quant::dot4_q6_k_q8_k_x4_t::<T>(g, xs) };
                            for tt in 0..T {
                                for k in 0..4 {
                                    // SAFETY: element (tt, 4·gr + k) is in this call's rows.
                                    unsafe { *out.ptr().add(tt * d + 4 * gr + k) = v[tt][k] };
                                }
                            }
                        });
                    }
                    return;
                }
            }
            _ => {}
        }
    }
    // Decode over the four-row repacked formats: the whole range in one
    // kernel call (`gemv_rows_*`), the same arithmetic as `dot4` per group.
    #[cfg(target_arch = "aarch64")]
    if t == 1 && has_dot4() && r.start.is_multiple_of(4) && r.end.is_multiple_of(4) && matches!(w, Weight::Q4_0x4(_) | Weight::Q8_0x4(_) | Weight::Q5_0x4(_)) {
        let (g, x, s) = (r.start / 4 * nb..r.end / 4 * nb, &xq[..nb], &xd[..nb]);
        // SAFETY: the caller owns rows `r` of `out`; dotprod is present;
        // groups `g` hold rows `r`, `nb` blocks each.
        unsafe {
            let o = std::slice::from_raw_parts_mut(out.ptr().add(r.start), r.len());
            match w {
                Weight::Q4_0x4(b) => neon_quant::gemv_rows_q4_0x4(&b[g], nb, &xb[..64 * nb], s, o),
                Weight::Q8_0x4(b) => neon_quant::gemv_rows_q8_0x4(&b[g], nb, x, s, o),
                Weight::Q5_0x4(b) => neon_quant::gemv_rows_q5_0x4(&b[g], nb, &xb[..64 * nb], s, o),
                _ => unreachable!(),
            }
        }
        return;
    }
    // IQ1_S has no four-row kernel yet: its rows take the scalar path.
    let fast = has_dot4() && !matches!(w, Weight::IQ1_S(_));
    let mut i = r.start;
    while i < r.end {
        let step = if fast && i + 4 <= r.end { 4 } else { 1 };
        for tt in 0..t {
            // A K-quant-only matmul has no Q8_0 activation; its kernels read
            // `xk` and never touch these slices.
            let (x, s) = if xq.is_empty() { (&[][..], &[][..]) } else { (&xq[tt * nb..(tt + 1) * nb], &xd[tt * nb..(tt + 1) * nb]) };
            let k = xk.map(|v| &v[tt * nbk..(tt + 1) * nbk]);
            if step == 4 {
                let xs = xsum.map(|v| &v[tt * nb..(tt + 1) * nb]);
                let v = dot4(w, i, nb, x, s, k, xs);
                // SAFETY: elements (tt, i..i+4) lie in this call's rows.
                (0..4).for_each(|k| unsafe { *out.ptr().add(tt * d + i + k) = v[k] });
            } else {
                // SAFETY: element (tt, i) lies in this call's rows.
                unsafe { *out.ptr().add(tt * d + i) = dot1(w, i, nb, x, k) };
            }
        }
        i += step;
    }
}

/// The smallest decode block worth splitting a product into, in bytes of
/// weights. Supra2.5 at 6 threads on the iQOO 13 (Q4_0 / Q8_0 tok/s):
/// 16-row blocks 1060 / 691, 32 KB 1119 / 710, 64 KB 1179 / 734, 128 KB
/// 1102-1191 / 724 (plans/supra.md, S6).
const DECODE_BLOCK_BYTES: usize = 64 * 1024;

/// Rows per block of a product of `len` rows and `bytes` of weights split
/// across `threads`. Prefill (`t > 1`): [`crate::pool::block_size`]'s eight
/// blocks a thread. Decode: as many blocks a thread (1 to 8) as keep each
/// block at least [`DECODE_BLOCK_BYTES`], aligned to the four-row groups. A
/// short block restarts the hardware prefetcher (Supra2.5's 640-wide
/// matrices in 16-row blocks are about 6 KB); many blocks balance cores of
/// different speed on big matrices (LFM3-1.7B lost 12 % at 6 threads with
/// one block a thread).
fn rows_block(len: usize, bytes: usize, threads: usize, t: usize) -> usize {
    let k = (bytes / (threads * DECODE_BLOCK_BYTES)).clamp(1, 8);
    if t > 1 || k == 8 { crate::pool::block_size(len, threads, ROW_BLOCK) } else { len.div_ceil(threads * k).div_ceil(4).max(1) * 4 }
}

/// Decode's activation broadcast for the Q4_0 / Q5_0 four-row kernels
/// ([`neon_quant::broadcast_q8_0`]), made once per product on the calling
/// thread; empty when no matrix uses it.
fn decode_broadcast(ws: &[&Weight], xq: &[BlockQ8_0], t: usize, out: &mut Vec<i8>) {
    out.clear();
    #[cfg(target_arch = "aarch64")]
    if (t == 1 || t <= few_limit_many(ws)) && has_dot4() && ws.iter().any(|w| matches!(w, Weight::Q4_0x4(_) | Weight::Q5_0x4(_))) {
        neon_quant::broadcast_q8_0_into(xq, out);
    }
    let _ = (ws, xq, t);
}

/// Whether decode splits its products into shrinking pieces ([`pieces`]):
/// yes unless `AETHER_DECODE_GUIDED=0` (then the even blocks of
/// [`rows_block`]). iQOO 13, cores 2-7, tg128 at the same caps, three
/// alternated rounds: LFM3-1.7B Q4_K_M 47.3 -> 49.0 tok/s, Gemma 4 E2B
/// Q4_K_M 32.9 -> 34.6, MiniCPM5 from a 3 GB expert cache 15.8 -> 16.1;
/// the caller's wait for the last worker halved (plans/minicpm5-moe.md,
/// fix 1).
fn guided() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AETHER_DECODE_GUIDED").map_or(true, |v| v != "0"))
}

/// The smallest guided piece, in bytes of weights: `AETHER_DECODE_TAIL_KB`,
/// default 16.
fn tail_bytes() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("AETHER_DECODE_TAIL_KB").ok().and_then(|v| v.parse().ok()).unwrap_or(16) * 1024)
}

/// A product's work for [`ThreadPool::for_blocks`] (handed out in order):
/// `(matrix, rows)` pieces, each within one matrix of `mats` (`(rows,
/// bytes)` each), starting on a multiple of four rows. Even blocks of
/// [`rows_block`] rows, or for decode with [`guided`] pieces sized by bytes
/// that shrink as the work runs out (each about the remaining work over
/// twice the threads, at most a quarter of the threads' even share, at
/// least [`tail_bytes`]): the first ones long enough for the hardware
/// prefetcher, the last ones short, so the threads finish together instead
/// of all waiting for the one that took the last big block.
fn pieces(mats: &[(usize, usize)], threads: usize, t: usize) -> Vec<(usize, std::ops::Range<usize>)> {
    pieces_with(mats, threads, t, guided().then(tail_bytes))
}

/// [`pieces`], guided with that smallest piece if `tail` is given.
fn pieces_with(mats: &[(usize, usize)], threads: usize, t: usize, tail: Option<usize>) -> Vec<(usize, std::ops::Range<usize>)> {
    let total: usize = mats.iter().map(|m| m.0).sum();
    let bytes: usize = mats.iter().map(|m| m.1).sum();
    let Some(tail) = tail.filter(|_| t == 1) else {
        let block = rows_block(total, bytes, threads, t);
        return mats.iter().enumerate().flat_map(|(k, &(d, _))| (0..d).step_by(block).map(move |s| (k, s..(s + block).min(d)))).collect();
    };
    let most = (bytes / (4 * threads)).max(DECODE_BLOCK_BYTES);
    let mut left = bytes;
    let mut v = Vec::new();
    for (k, &(d, b)) in mats.iter().enumerate() {
        let row = b.div_ceil(d.max(1)).max(1);
        let mut s = 0;
        while s < d {
            let want = (left / (2 * threads)).clamp(tail, most);
            let rows = (want / row / 4 * 4).max(4).min(d - s);
            v.push((k, s..s + rows));
            s += rows;
            left = left.saturating_sub(rows * row);
        }
    }
    v
}

/// `out[t] = W · x[t]` for `t` tokens and any storage format of W, split by
/// rows across `pool`. Quantized formats quantize the activations to Q8_0
/// once, then use integer dot products (llama.cpp's approach).
#[track_caller]
pub fn linear_batch_on(pool: Option<&ThreadPool>, out: &mut [f32], x: &[f32], w: &Weight, t: usize) {
    let _site = crate::pool::profile::scope();
    let (n, d) = (x.len() / t.max(1), out.len() / t.max(1));
    if let Weight::BF16(b) = w {
        return bf16_on(pool, out, x, b, t);
    }
    let Weight::F32(f) = w else {
        assert_eq!((x.len(), out.len()), (t * n, t * d), "shapes");
        #[cfg(target_arch = "aarch64")]
        let mmla = t > 1 && t > few_limit(w) && has_mmla() && !matches!(w, Weight::IQ1_S(_));
        #[cfg(not(target_arch = "aarch64"))]
        let mmla = false;
        // A K-quant-only product needs Q8_K, not Q8_0; the `smmla` prefill
        // path is the exception (it still uses Q8_0 activation pairs).
        let need_q8_0 = mmla || !wants_q8_k(w, n);
        let need_q8_k = !mmla && wants_q8_k(w, n);
        return with_acts(t, |a| {
            let one = [w];
            let sp = crate::pool::profile::span("acts: quantize");
            a.fill(pool, x, t, need_q8_0, need_q8_k, if mmla { &[] } else { &one });
            drop(sp);
            let (xq, xd) = (&a.xq, &a.xd);
            let xsum = (need_q8_0 && !mmla && matches!(w, Weight::Q1_0t(_) | Weight::Q2_0(_) | Weight::Q2_0t(_))).then(|| q8_0_sums(xq));
            let o = SharedOut(out.as_mut_ptr());
            #[cfg(target_arch = "aarch64")]
            if mmla {
                let sp = crate::pool::profile::span("acts: interleave");
                let xp = neon_quant::interleave_pairs(pool, xq, xd, t);
                drop(sp);
                match pool.filter(|p| p.threads() > 1) {
                    // SAFETY: each thread writes only its own rows of `out`.
                    Some(p) => p.for_blocks(d, crate::pool::block_size(d, p.threads(), ROW_BLOCK), &|r| unsafe { quant_rows_mmla(o, d, r, w, &xp, t) }),
                    // SAFETY: single thread, all rows.
                    None => unsafe { quant_rows_mmla(o, d, 0..d, w, &xp, t) },
                }
                return;
            }
            let xk = need_q8_k.then_some(&a.xk[..]);
            let xb = &a.xb;
            match pool.filter(|p| p.threads() > 1) {
                // SAFETY: each thread writes only its own rows of `out`.
                Some(p) => {
                    // A few rows split like decode (few, long pieces), not
                    // like a prefill (eight blocks a thread).
                    let ps = pieces(&[(d, w.bytes())], p.threads(), if t == 1 || t <= few_limit(w) { 1 } else { t });
                    p.for_blocks(ps.len(), 1, &|r| {
                        for (_, rows) in ps[r].iter().cloned() {
                            unsafe { quant_rows(o, d, rows, w, n, xq, xd, xk, xsum.as_deref(), xb, t) }
                        }
                    })
                }
                // SAFETY: single thread, all rows.
                None => unsafe { quant_rows(o, d, 0..d, w, n, xq, xd, xk, xsum.as_deref(), xb, t) },
            }
        });
    };
    if t == 1 { matmul_on(pool, out, x, f) } else { matmul_batch_on(pool, out, x, f, t) }
}

/// `outs[k] = ws[k] · x` for `t` tokens and several matrices that read the
/// same `x` (q, k, v; gate, up), as one job for the pool: `x` is quantized
/// (and, for `smmla`, interleaved) once and the threads take blocks of rows
/// from all the matrices, so the small ones (k and v have a few hundred
/// rows) cost no hand-off of their own and leave no thread idle at their
/// end. Each row is computed exactly as [`linear_batch_on`] computes it.
#[track_caller]
pub fn linear_many_batch_on(pool: Option<&ThreadPool>, outs: &mut [&mut [f32]], x: &[f32], ws: &[&Weight], t: usize) {
    let _site = crate::pool::profile::scope();
    assert_eq!(outs.len(), ws.len(), "one output per matrix");
    let p = pool.filter(|p| p.threads() > 1);
    if p.is_none() || ws.iter().any(|w| matches!(w, Weight::F32(_) | Weight::BF16(_))) {
        for (o, w) in outs.iter_mut().zip(ws) {
            linear_batch_on(pool, o, x, w, t);
        }
        return;
    }
    let p = p.unwrap();
    let n = x.len() / t;
    #[cfg(target_arch = "aarch64")]
    let mmla = t > 1 && t > few_limit_many(ws) && has_mmla() && !ws.iter().any(|w| matches!(w, Weight::IQ1_S(_)));
    #[cfg(not(target_arch = "aarch64"))]
    let mmla = false;
    // Q8_0 is needed only for a non-K-quant matrix or the `smmla` prefill
    // path; an all-K decode group quantizes Q8_K alone.
    let need_q8_0 = mmla || ws.iter().any(|w| !wants_q8_k(w, n));
    let need_q8_k = !mmla && ws.iter().any(|w| wants_q8_k(w, n));
    with_acts(t, |a| {
        let sp = crate::pool::profile::span("acts: quantize");
        a.fill(pool, x, t, need_q8_0, need_q8_k, if mmla { &[] } else { ws });
        drop(sp);
        let (xq, xd) = (&a.xq[..], &a.xd[..]);
        let xsum = (!mmla && ws.iter().any(|w| matches!(w, Weight::Q1_0t(_) | Weight::Q2_0(_) | Weight::Q2_0t(_)) && !wants_q8_k(w, n))).then(|| q8_0_sums(xq));
        #[cfg(target_arch = "aarch64")]
        let xp = mmla.then(|| {
            let sp = crate::pool::profile::span("acts: interleave");
            let xp = neon_quant::interleave_pairs(pool, xq, xd, t);
            drop(sp);
            xp
        });
        let xk = need_q8_k.then_some(&a.xk[..]);
        let xb = &a.xb[..];
        let mats: Vec<(usize, usize)> = outs.iter().zip(ws).map(|(o, w)| (o.len() / t, w.bytes())).collect();
        let pieces = pieces(&mats, p.threads(), if t == 1 || t <= few_limit_many(ws) { 1 } else { t });
        let os: Vec<(SharedOut, usize)> = outs.iter_mut().map(|o| (SharedOut(o.as_mut_ptr()), o.len() / t)).collect();
        p.for_blocks(pieces.len(), 1, &|r| {
            for (k, rows) in pieces[r].iter().cloned() {
                let (o, d) = os[k];
                #[cfg(target_arch = "aarch64")]
                if let Some(xp) = &xp {
                    // SAFETY: each piece's rows belong to one output and every
                    // piece is handed to exactly one thread; has_mmla checked.
                    unsafe { quant_rows_mmla(o, d, rows, ws[k], xp, t) };
                    continue;
                }
                // SAFETY: as above.
                unsafe { quant_rows(o, d, rows, ws[k], n, xq, xd, xk, xsum.as_deref(), xb, t) }
            }
        });
    });
}

/// [`linear_many_batch_on`] for one token (decode).
#[track_caller]
pub fn linear_many_on(pool: Option<&ThreadPool>, outs: &mut [&mut [f32]], x: &[f32], ws: &[&Weight]) {
    linear_many_batch_on(pool, outs, x, ws, 1)
}

/// `out = W · x` for any storage format of W.
#[track_caller]
pub fn linear_on(pool: Option<&ThreadPool>, out: &mut [f32], x: &[f32], w: &Weight) {
    linear_batch_on(pool, out, x, w, 1)
}

/// One input of [`linear_each_on`]: its quantized activations, their Q8_0
/// sums (1-bit and ternary rows), and whether its matrices read Q8_K.
type EachInput = (Acts, Option<Vec<i32>>, bool);

/// `outs[k] = ws[k] · xs[k]` for one token: several matrices, each with an
/// input of its own (the chosen experts' down projections in a
/// mixture-of-experts layer), as one job for the pool, as
/// [`linear_many_batch_on`] does for one shared input. Each row is computed
/// exactly as [`linear_on`] computes it.
#[track_caller]
pub fn linear_each_on(pool: Option<&ThreadPool>, outs: &mut [&mut [f32]], xs: &[&[f32]], ws: &[&Weight]) {
    let _site = crate::pool::profile::scope();
    assert!(outs.len() == ws.len() && xs.len() == ws.len(), "one input and one output per matrix");
    let Some(p) = pool.filter(|p| p.threads() > 1 && !ws.iter().any(|w| matches!(w, Weight::F32(_) | Weight::BF16(_)))) else {
        for ((o, x), w) in outs.iter_mut().zip(xs).zip(ws) {
            linear_on(pool, o, x, w);
        }
        return;
    };
    // Each input quantized as `linear_on` would quantize it (one token: no
    // `smmla`), on the calling thread: they are short. An input given to
    // several matrices (the same slice) that want the same quantization is
    // quantized once.
    // The calling thread's buffers, kept between calls (decode runs this
    // twice a batch of experts, every layer): no allocation per input.
    thread_local!(static EACH: std::cell::RefCell<Vec<EachInput>> = const { std::cell::RefCell::new(Vec::new()) });
    EACH.with_borrow_mut(|acts| {
        let sp_ = crate::pool::profile::span("each: quantize inputs");
        let mut used = 0;
        let mut of: Vec<usize> = Vec::with_capacity(xs.len());
        for (k, (x, w)) in xs.iter().zip(ws).enumerate() {
            let q8_k = wants_q8_k(w, x.len());
            let sums = !q8_k && matches!(w, Weight::Q1_0t(_) | Weight::Q2_0(_) | Weight::Q2_0t(_));
            let broadcast = !q8_k && matches!(w, Weight::Q4_0x4(_) | Weight::Q5_0x4(_));
            let same = (0..k).find(|&j| {
                std::ptr::eq(xs[j], *x)
                    && wants_q8_k(ws[j], x.len()) == q8_k
                    && (q8_k
                        || (sums, broadcast)
                            == (matches!(ws[j], Weight::Q1_0t(_) | Weight::Q2_0(_) | Weight::Q2_0t(_)), matches!(ws[j], Weight::Q4_0x4(_) | Weight::Q5_0x4(_))))
            });
            match same {
                Some(j) => of.push(of[j]),
                None => {
                    if acts.len() == used {
                        acts.push((Acts::default(), None, false));
                    }
                    let (a, xsum, k8) = &mut acts[used];
                    a.fill(None, x, 1, !q8_k, q8_k, &[w]);
                    *xsum = sums.then(|| q8_0_sums(&a.xq));
                    *k8 = q8_k;
                    of.push(used);
                    used += 1;
                }
            }
        }
        let mats: Vec<(usize, usize)> = outs.iter().zip(ws).map(|(o, w)| (o.len(), w.bytes())).collect();
        let pieces = pieces(&mats, p.threads(), 1);
        drop(sp_);
        let acts = &acts[..used];
        let os: Vec<(SharedOut, usize)> = outs.iter_mut().map(|o| (SharedOut(o.as_mut_ptr()), o.len())).collect();
        p.for_blocks(pieces.len(), 1, &|r| {
            for (k, rows) in pieces[r].iter().cloned() {
                let (o, d) = os[k];
                let (a, xsum, q8_k) = &acts[of[k]];
                let xk = q8_k.then_some(&a.xk[..]);
                // SAFETY: each piece's rows belong to one output and every piece
                // is handed to exactly one thread.
                unsafe { quant_rows(o, d, rows, ws[k], xs[k].len(), &a.xq, &a.xd, xk, xsum.as_deref(), &a.xb, 1) }
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{golden, max_errors, read_npy, testdata};
    use std::path::Path;

    /// Every `testdata/kernels/<prefix>*` case directory.
    fn cases(prefix: &str) -> Vec<std::path::PathBuf> {
        let Some(root) = golden("kernels") else { return Vec::new() };
        let mut v: Vec<_> =
            std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()).filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with(prefix)).collect();
        v.sort();
        v
    }

    /// The reference a Q1_0 / Q2_0 product of `t` tokens is checked against:
    /// Q8_K activations (`out_k`, `tools/gen_onebit_q8k.py`) where
    /// [`wants_q8_k`] picks them and the `smmla` prefill does not run, else
    /// Q8_0 (`out`).
    fn onebit_want(dir: &Path, n: usize, t: usize) -> Vec<f32> {
        #[cfg(target_arch = "aarch64")]
        let mmla = t > 1 && has_mmla();
        #[cfg(not(target_arch = "aarch64"))]
        let mmla = {
            let _ = t;
            false
        };
        arr(dir, if n.is_multiple_of(QK_K) && onebit_q8_k_enabled() && !mmla { "out_k" } else { "out" })
    }

    fn arr(dir: &Path, name: &str) -> Vec<f32> {
        read_npy(&dir.join(format!("{name}.npy"))).1
    }

    /// The one-head `attention_<n>x<hs>` cases (not the GPU prompt's
    /// `attention_causal_*` ones, which share the prefix).
    fn attention_cases() -> Vec<std::path::PathBuf> {
        cases("attention_").into_iter().filter(|p| !p.file_name().unwrap().to_str().unwrap().starts_with("attention_causal_")).collect()
    }

    /// Runs `f` on every matmul case and checks it against numpy (float64
    /// reference). Error grows with the row length n (n rounded additions),
    /// so the bound is relative to the output's scale and to sqrt(n).
    fn check_matmul(label: &str, f: impl Fn(&mut [f32], &[f32], &[f32])) {
        let mut worst: f32 = 0.0;
        let cs = cases("matmul_");
        for dir in &cs {
            let (w, x, want) = (arr(dir, "w"), arr(dir, "x"), arr(dir, "out"));
            let mut out = vec![f32::NAN; want.len()];
            f(&mut out, &x, &w);
            let (_, rel) = max_errors(&out, &want);
            let bound = 1e-6 * (x.len() as f32).sqrt().max(4.0);
            assert!(rel <= bound, "{label} {}: rel {rel:.2e} > {bound:.2e}", dir.display());
            worst = worst.max(rel);
        }
        println!("{label}: {} cases vs numpy, worst relative error {worst:.2e}", cs.len());
    }

    /// Against its definition in f64, with a length that leaves a tail.
    #[test]
    fn conv4_silu_is_its_formula() {
        let n = 23;
        let row = |a: f64| -> Vec<f32> { (0..n).map(|i| ((i as f64 * a).sin() * 6.0) as f32).collect() };
        let (u, w) = ([0.7, 1.3, 2.1, 2.9].map(row), [0.3, 1.1, 1.9, 2.3].map(row));
        let mut out = vec![0f32; n];
        conv4_silu(&mut out, [0, 1, 2, 3].map(|i| &u[i][..]), [0, 1, 2, 3].map(|i| &w[i][..]));
        for (i, &o) in out.iter().enumerate() {
            let v: f64 = (0..4).map(|t| f64::from(u[t][i]) * f64::from(w[t][i])).sum();
            let want = v / (1.0 + (-v).exp());
            assert!((f64::from(o) - want).abs() <= 1e-5 * (1.0 + v.abs()), "{i}: {o} against {want}");
        }
    }

    #[test]
    fn matmul_matches_numpy() {
        check_matmul("matmul (dispatched)", matmul);
        check_matmul("scalar::matmul", scalar::matmul);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_gemv_steps_match_numpy() {
        check_matmul("neon::gemv_one_acc", neon::gemv_one_acc);
        check_matmul("neon::gemv_row_4acc", neon::gemv_row_4acc);
        check_matmul("neon::gemv", neon::gemv);
    }

    /// GEMM cases: x [t, n], w [d, n], out [t, d] = x · wᵀ.
    #[test]
    fn matmul_batch_matches_numpy() {
        let cs = cases("gemm_");
        let mut worst: f32 = 0.0;
        for dir in &cs {
            let (w, (xs, x), want) = (arr(dir, "w"), read_npy(&dir.join("x.npy")), arr(dir, "out"));
            let mut out = vec![f32::NAN; want.len()];
            matmul_batch(&mut out, &x, &w, xs[0]);
            let (_, rel) = max_errors(&out, &want);
            let bound = 1e-6 * (xs[1] as f32).sqrt().max(4.0);
            assert!(rel <= bound, "{}: rel {rel:.2e} > {bound:.2e}", dir.display());
            worst = worst.max(rel);
        }
        println!("matmul_batch: {} cases vs numpy, worst relative error {worst:.2e}", cs.len());
    }

    /// Products with a bf16 matrix ([`Weight::BF16`], as [`Weight::repack`]
    /// makes it) against numpy, on one thread and three, for one token and
    /// several; and the same bits as the f32 matrix gives, which is what
    /// lets a model's matrices change format without a new reference run.
    #[test]
    fn bf16_products_match_numpy() {
        let cs = cases("bf16_");
        if cs.is_empty() {
            return;
        }
        std::thread::spawn(move || {
            let online = crate::sys::affinity::online_cpus().unwrap();
            let pool = ThreadPool::new(&online[..3.min(online.len())]).unwrap();
            for dir in &cs {
                let (w, (xs, x), want) = (arr(dir, "w"), read_npy(&dir.join("x.npy")), arr(dir, "out"));
                let f32s = || {
                    let mut b = crate::aligned::AlignedBuf::zeros(w.len());
                    b.copy_from_slice(&w);
                    Weight::from(b)
                };
                let (f, b) = (f32s(), f32s().repack(xs[1]));
                assert!(matches!(b, Weight::BF16(_)) && b.bytes() * 2 == f.bytes());
                for p in [None, Some(&pool)] {
                    let (mut got, mut as_f32) = (vec![f32::NAN; want.len()], vec![0.0; want.len()]);
                    linear_batch_on(p, &mut got, &x, &b, xs[0]);
                    linear_batch_on(p, &mut as_f32, &x, &f, xs[0]);
                    let (_, rel) = max_errors(&got, &want);
                    assert!(rel <= 1e-6 * (xs[1] as f32).sqrt().max(4.0), "{}: rel {rel:.2e}", dir.display());
                    assert_eq!(got, as_f32, "{}", dir.display());
                }
            }
            assert!(cs.len() >= 10);
        })
        .join()
        .unwrap();
    }

    /// Row-split threading must not change a single bit: each output row is
    /// still one thread's sum in the same order. Checked on the golden
    /// shapes, 1 to 8 threads.
    #[test]
    fn threaded_matmuls_are_bit_identical() {
        std::thread::spawn(|| {
            let online = crate::sys::affinity::online_cpus().unwrap();
            for threads in [2, 3, 8] {
                let pool = ThreadPool::new(&online[..threads.min(online.len())]).unwrap();
                for dir in cases("matmul_").iter().chain(&cases("gemm_")) {
                    let (w, (xs, x)) = (arr(dir, "w"), read_npy(&dir.join("x.npy")));
                    let t = if xs.len() == 2 { xs[0] } else { 1 };
                    let d = w.len() / (x.len() / t);
                    let (mut one, mut many) = (vec![0.0; t * d], vec![1.0; t * d]);
                    matmul_batch(&mut one, &x, &w, t);
                    matmul_batch_on(Some(&pool), &mut many, &x, &w, t);
                    assert_eq!(one, many, "{} with {threads} threads", dir.display());
                    if t == 1 {
                        let mut gemv = vec![2.0; d];
                        matmul_on(Some(&pool), &mut gemv, &x, &w);
                        let mut single = vec![0.0; d];
                        matmul(&mut single, &x, &w);
                        assert_eq!(single, gemv, "{} with {threads} threads", dir.display());
                    }
                }
            }
        })
        .join()
        .unwrap();
    }

    /// The model's quantized path (`linear_on`: activation quantized to
    /// Q8_0, 4-row integer kernels plus single-row tails, threaded) against
    /// the "b" reference built from llama.cpp's quantizers. Row counts 1, 3,
    /// 5, 17 and 130 exercise the tails.
    #[test]
    fn quantized_linear_matches_reference() {
        let Some(root) = golden("quant") else { return };
        std::thread::spawn(move || {
            let online = crate::sys::affinity::online_cpus().unwrap();
            let pool = ThreadPool::new(&online[..3.min(online.len())]).unwrap();
            for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
                let ((ws, w), x) = (read_npy(&dir.join("w.npy")), arr(&dir, "x"));
                for (format, name) in [(crate::weight::Format::Q8_0, "q8_0"), (crate::weight::Format::Q4_0, "q4_0"), (crate::weight::Format::Q5_0, "q5_0")] {
                    let mut buf = crate::aligned::AlignedBuf::zeros(w.len());
                    buf.copy_from_slice(&w);
                    let copy = buf.clone_buf();
                    let q = Weight::from(buf).convert(ws[1], format);
                    let want = arr(&dir, &format!("out_{name}_b"));
                    // Row-major, and repacked four rows at a time where the
                    // CPU uses that layout.
                    let repacked = repack_weights().then(|| Weight::from(copy).convert(ws[1], format).repack(ws[1]));
                    for q in std::iter::once(&q).chain(repacked.as_ref()) {
                        for p in [None, Some(&pool)] {
                            let mut out = vec![f32::NAN; ws[0]];
                            linear_on(p, &mut out, &x, q);
                            let (_, rel) = max_errors(&out, &want);
                            assert!(rel < 1e-6 * (ws[1] as f32).sqrt().max(4.0), "{} {name} {:?}: rel {rel:.2e}", dir.display(), q.layout());
                        }
                    }
                }
            }
        })
        .join()
        .unwrap();
    }

    /// Guided pieces cover every row of every matrix once, start on a
    /// multiple of four rows, and do not grow: the last ones are the
    /// shortest.
    #[test]
    fn guided_pieces_cover_everything_once() {
        // MiniCPM5 decode: two experts' down (Q6_K, 2048 rows of 768) then
        // gate and up (Q4_K, 768 rows of 2048), and an odd small matrix.
        let mats = [(2048, 2048 * 630), (2048, 2048 * 630), (768, 768 * 1152), (13, 13 * 1152), (768, 768 * 1152)];
        for tail in [16 * 1024, 4 * 1024] {
            let ps = pieces_with(&mats, 6, 1, Some(tail));
            let mut seen: Vec<Vec<u8>> = mats.iter().map(|m| vec![0; m.0]).collect();
            for (k, r) in &ps {
                assert_eq!(r.start % 4, 0, "{k} {r:?}");
                r.clone().for_each(|i| seen[*k][i] += 1);
            }
            assert!(seen.iter().all(|s| s.iter().all(|&c| c == 1)), "every row once");
            let bytes = |(k, r): &(usize, std::ops::Range<usize>)| r.len() * mats[*k].1 / mats[*k].0;
            // Shrinking: the first piece is the largest, the last ones are
            // near the smallest (a matrix's remainder may be shorter still).
            let (first, end) = (bytes(&ps[0]), bytes(ps.last().unwrap()));
            assert!(ps.iter().all(|p| bytes(p) <= first), "{ps:?}");
            assert!(end <= tail + 4 * 1152 && first > 4 * end, "first {first}, last {end}");
        }
        // Prefill keeps the even blocks.
        assert_eq!(pieces_with(&mats, 6, 2, Some(16 * 1024)), pieces_with(&mats, 6, 2, None));
    }

    /// Several matrices, each with its own input, in one job for the pool
    /// (a MoE layer's experts' down projections): the same bits as
    /// `linear_on` on each, which the test above checks against numpy. Also
    /// with one input slice given to several matrices of different formats
    /// (the experts' gate and up beside the downs), quantized once where
    /// they want the same quantization.
    #[test]
    fn linear_each_matches_linear_on() {
        let Some(root) = golden("quant") else { return };
        std::thread::spawn(move || {
            let online = crate::sys::affinity::online_cpus().unwrap();
            let pool = ThreadPool::new(&online[..3.min(online.len())]).unwrap();
            let (mut ws, mut xs) = (Vec::new(), Vec::new());
            for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
                let ((shape, w), x) = (read_npy(&dir.join("w.npy")), arr(&dir, "x"));
                for format in [crate::weight::Format::Q8_0, crate::weight::Format::Q4_0, crate::weight::Format::Q5_0] {
                    let mut buf = crate::aligned::AlignedBuf::zeros(w.len());
                    buf.copy_from_slice(&w);
                    ws.push((shape[0], Weight::from(buf).convert(shape[1], format)));
                    xs.push(x.clone());
                }
            }
            for p in [None, Some(&pool)] {
                let mut want: Vec<Vec<f32>> = ws.iter().map(|(rows, _)| vec![f32::NAN; *rows]).collect();
                for ((o, x), (_, w)) in want.iter_mut().zip(&xs).zip(&ws) {
                    linear_on(p, o, x, w);
                }
                let mut got: Vec<Vec<f32>> = ws.iter().map(|(rows, _)| vec![f32::NAN; *rows]).collect();
                let mut outs: Vec<&mut [f32]> = got.iter_mut().map(|o| o.as_mut_slice()).collect();
                let xr: Vec<&[f32]> = xs.iter().map(|x| x.as_slice()).collect();
                let wr: Vec<&Weight> = ws.iter().map(|(_, w)| w).collect();
                linear_each_on(p, &mut outs, &xr, &wr);
                for (g, w) in got.iter().zip(&want) {
                    assert!(g.iter().zip(w).all(|(a, b)| a.to_bits() == b.to_bits()), "pool {}", p.is_some());
                }
                // Each case's three formats from the first one's slice.
                let mut got: Vec<Vec<f32>> = ws.iter().map(|(rows, _)| vec![f32::NAN; *rows]).collect();
                let mut outs: Vec<&mut [f32]> = got.iter_mut().map(|o| o.as_mut_slice()).collect();
                let xr: Vec<&[f32]> = (0..xs.len()).map(|i| xs[i - i % 3].as_slice()).collect();
                linear_each_on(p, &mut outs, &xr, &wr);
                for (g, w) in got.iter().zip(&want) {
                    assert!(g.iter().zip(w).all(|(a, b)| a.to_bits() == b.to_bits()), "shared inputs, pool {}", p.is_some());
                }
            }
        })
        .join()
        .unwrap();
    }

    /// The batched quantized path (prefill: `t` tokens, each activation
    /// quantized to Q8_0 on its own) against the same "b" reference.
    /// Odd row and token counts exercise every tile's tails; 1 to 3
    /// threads must give the same bits as one.
    #[test]
    fn quantized_linear_batch_matches_reference() {
        let Some(root) = golden("quant_batch") else { return };
        std::thread::spawn(move || {
            let online = crate::sys::affinity::online_cpus().unwrap();
            let pool = ThreadPool::new(&online[..3.min(online.len())]).unwrap();
            for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
                let ((ws, w), (xs, x)) = (read_npy(&dir.join("w.npy")), read_npy(&dir.join("x.npy")));
                let t = xs[0];
                for (format, name) in [(crate::weight::Format::Q8_0, "q8_0"), (crate::weight::Format::Q4_0, "q4_0"), (crate::weight::Format::Q5_0, "q5_0")] {
                    let mut buf = crate::aligned::AlignedBuf::zeros(w.len());
                    buf.copy_from_slice(&w);
                    let copy = buf.clone_buf();
                    let q = Weight::from(buf).convert(ws[1], format);
                    let want = arr(&dir, &format!("out_{name}_b"));
                    let mut one = vec![f32::NAN; t * ws[0]];
                    linear_batch_on(None, &mut one, &x, &q, t);
                    let (_, rel) = max_errors(&one, &want);
                    assert!(rel < 1e-6 * (ws[1] as f32).sqrt().max(4.0), "{} {name}: rel {rel:.2e}", dir.display());
                    let mut many = vec![f32::NAN; t * ws[0]];
                    linear_batch_on(Some(&pool), &mut many, &x, &q, t);
                    assert_eq!(one, many, "{} {name}: threads changed the result", dir.display());
                    // Several matrices on one input are each the one-matrix product.
                    let mut o = [vec![f32::NAN; t * ws[0]], vec![f32::NAN; t * ws[0]], vec![f32::NAN; t * ws[0]]];
                    {
                        let mut outs: Vec<&mut [f32]> = o.iter_mut().map(|v| v.as_mut_slice()).collect();
                        linear_many_batch_on(Some(&pool), &mut outs, &x, &[&q, &q, &q], t);
                    }
                    for (j, got) in o.iter().enumerate() {
                        assert_eq!(got, &one, "{} {name}: matrix {j} of a many differs", dir.display());
                    }
                    // Repacked four rows at a time (where the CPU uses it):
                    // the same `smmla` sums, so the same bits.
                    if repack_weights() {
                        let r = Weight::from(copy).convert(ws[1], format).repack(ws[1]);
                        for p in [None, Some(&pool)] {
                            let mut out = vec![f32::NAN; t * ws[0]];
                            linear_batch_on(p, &mut out, &x, &r, t);
                            let (_, rel) = max_errors(&out, &want);
                            assert!(rel < 1e-6 * (ws[1] as f32).sqrt().max(4.0), "{} {name} {:?}: rel {rel:.2e}", dir.display(), r.layout());
                            // The few-row path has its own arithmetic per layout (decode's);
                            // above T_FEW both layouts still run the same `smmla` path.
                            if t > T_FEW {
                                assert_eq!(one, out, "{} {name} {:?}: repacking changed the result", dir.display(), r.layout());
                            }
                        }
                        // A few rows match the external reference, and inside
                        // the few-row limit each token is exactly decode's.
                        let (d, n) = (ws[0], ws[1]);
                        for k in 2..=t.min(T_FEW) {
                            let mut got = vec![f32::NAN; k * d];
                            linear_batch_on(Some(&pool), &mut got, &x[..k * n], &r, k);
                            let (_, rel) = max_errors(&got, &want[..k * d]);
                            assert!(rel < 1e-6 * (n as f32).sqrt().max(4.0), "{} {name} t={k}: rel {rel:.2e}", dir.display());
                            if k <= few_limit(&r) {
                                for tt in 0..k {
                                    let mut dec = vec![f32::NAN; d];
                                    linear_on(Some(&pool), &mut dec, &x[tt * n..(tt + 1) * n], &r);
                                    assert_eq!(&got[tt * d..(tt + 1) * d], &dec[..], "{} {name} t={k} token {tt}: few rows differ from decode", dir.display());
                                }
                            }
                        }
                    }
                }
            }
        })
        .join()
        .unwrap();
    }

    /// K-quant matrices (random blocks, decoded by gguf) through the
    /// model's path: one token at a time (Q8_K, `sdot`) and all `t` at once
    /// (Q8_0 with `smmla` on rows unpacked per group, where i8mm exists;
    /// Q8_K otherwise), on one and three threads. The decode reference is
    /// always the float64 "k" one; the batched reference is "b" only on the
    /// `smmla` path.
    #[test]
    fn k_quant_linear_matches_reference() {
        use crate::quant::blocks_from_bytes;
        use crate::weight::Store;
        let Some(root) = golden("quant_k") else { return };
        std::thread::spawn(move || {
            let online = crate::sys::affinity::online_cpus().unwrap();
            let pool = ThreadPool::new(&online[..3.min(online.len())]).unwrap();
            for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
                let (xs, x) = read_npy(&dir.join("x.npy"));
                let (t, n) = (xs[0], xs[1]);
                #[cfg(target_arch = "aarch64")]
                let prefill_q8_0 = t > T_FEW && has_mmla();
                #[cfg(not(target_arch = "aarch64"))]
                let prefill_q8_0 = false;
                let bytes = |name: &str| std::fs::read(dir.join(format!("w_{name}.bin"))).unwrap();
                for (name, w) in [
                    ("q4_k", Weight::Q4_K(Store::Owned(blocks_from_bytes(&bytes("q4_k"))))),
                    ("q6_k", Weight::Q6_K(Store::Owned(blocks_from_bytes(&bytes("q6_k"))))),
                ] {
                    let want = arr(&dir, &format!("out_{name}_{}", if prefill_q8_0 { "b" } else { "k" }));
                    let want_one = arr(&dir, &format!("out_{name}_k"));
                    let d = want.len() / t;
                    let bound = 1e-6 * (n as f32).sqrt();
                    let mut first = None;
                    for p in [None, Some(&pool)] {
                        let mut all = vec![f32::NAN; t * d];
                        linear_batch_on(p, &mut all, &x, &w, t);
                        let (_, rel) = max_errors(&all, &want);
                        assert!(rel < bound, "{} {name} batch: rel {rel:.2e}", dir.display());
                        // Threads split rows; every output is computed the
                        // same way whichever thread has it.
                        assert!(first.get_or_insert_with(|| all.clone()) == &all, "{} {name}: threads changed the result", dir.display());
                        for tt in 0..t {
                            let mut one = vec![f32::NAN; d];
                            linear_on(p, &mut one, &x[tt * n..(tt + 1) * n], &w);
                            let (_, rel) = max_errors(&one, &want_one[tt * d..(tt + 1) * d]);
                            assert!(rel < bound, "{} {name} token {tt}: rel {rel:.2e}", dir.display());
                            if t <= T_FEW {
                                assert_eq!(one, all[tt * d..(tt + 1) * d], "{} {name} t={t} token {tt}: few rows differ from decode", dir.display());
                            }
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    if d.is_multiple_of(4) {
                        let r = match &w {
                            Weight::Q4_K(b) => Weight::Q4_Kx4(crate::weight::Store::Owned(crate::quant::repack_q4_k(b, d))),
                            Weight::Q6_K(b) => Weight::Q6_Kx4(crate::weight::Store::Owned(crate::quant::repack_q6_k(b, d))),
                            _ => unreachable!(),
                        };
                        for p in [None, Some(&pool)] {
                            let mut all = vec![f32::NAN; t * d];
                            linear_batch_on(p, &mut all, &x, &r, t);
                            let (_, rel) = max_errors(&all, &want);
                            assert!(rel < bound, "{} {name} x4 batch: rel {rel:.2e}", dir.display());
                            for tt in 0..t {
                                let mut one = vec![f32::NAN; d];
                                linear_on(p, &mut one, &x[tt * n..(tt + 1) * n], &r);
                                let (_, rel) = max_errors(&one, &want_one[tt * d..(tt + 1) * d]);
                                assert!(rel < bound, "{} {name} x4 token {tt}: rel {rel:.2e}", dir.display());
                            }
                        }
                    }
                }
            }
        })
        .join()
        .unwrap();
    }

    /// Q1_0 (1 bit a weight) against gguf-py (`tools/gen_q1_0.py`): the
    /// row lookup equals gguf-py's dequantization exactly, and the product
    /// with Q8_0 activations (one token and batched, one thread and three)
    /// equals dequant(Q8_0(x)) @ dequant(W)ᵀ in float64 up to f32 rounding.
    #[test]
    fn q1_0_matches_gguf_py() {
        use crate::quant::{BlockQ1_0, blocks_from_bytes, repack_q1_0};
        use crate::weight::Store;
        let Some(root) = golden("quant_q1_0") else { return };
        std::thread::spawn(move || {
            let online = crate::sys::affinity::online_cpus().unwrap();
            let pool = ThreadPool::new(&online[..3.min(online.len())]).unwrap();
            let mut cases = 0;
            for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
                let (xs, x) = read_npy(&dir.join("x.npy"));
                let (t, n) = (xs[0], xs[1]);
                let (ds, deq) = read_npy(&dir.join("deq_q1_0.npy"));
                let d = ds[0];
                let bytes = std::fs::read(dir.join("w_q1_0.bin")).unwrap();
                let w = Weight::Q1_0(Store::Owned(blocks_from_bytes(&bytes)));
                let wt = Weight::Q1_0t(repack_q1_0(&blocks_from_bytes::<BlockQ1_0>(&bytes)));
                for (layout, w) in [("row-major", &w), ("transposed", &wt)] {
                    for r in 0..d {
                        let mut row = vec![f32::NAN; n];
                        w.row_f32(r, &mut row);
                        assert!(row == deq[r * n..(r + 1) * n], "{} {layout} row {r}: dequantization differs", dir.display());
                    }
                    let (want, want1) = (onebit_want(&dir, n, t), onebit_want(&dir, n, 1));
                    let bound = 1e-6 * (n as f32).sqrt();
                    for p in [None, Some(&pool)] {
                        let mut all = vec![f32::NAN; t * d];
                        linear_batch_on(p, &mut all, &x, w, t);
                        let (_, rel) = max_errors(&all, &want);
                        assert!(rel < bound, "{} {layout} batch: rel {rel:.2e}", dir.display());
                        for tt in 0..t {
                            let mut one = vec![f32::NAN; d];
                            linear_on(p, &mut one, &x[tt * n..(tt + 1) * n], w);
                            let (_, rel) = max_errors(&one, &want1[tt * d..(tt + 1) * d]);
                            assert!(rel < bound, "{} {layout} token {tt}: rel {rel:.2e}", dir.display());
                        }
                    }
                }
                cases += 1;
            }
            assert!(cases >= 5, "only {cases} Q1_0 cases");
        })
        .join()
        .unwrap();
    }

    /// Q2_0 (2 bits a weight) against gguf-py (`tools/gen_q2_0.py`): the
    /// row lookup equals gguf-py's dequantization exactly, and the product
    /// (one token and batched, one thread and three) equals
    /// dequant(X) @ dequant(W)ᵀ in float64 up to f32 rounding, X being Q8_0
    /// or Q8_K as [`onebit_want`] says; both for the file layout and the
    /// regrouped [`Weight::Q2_0t`]. The first block of every case carries
    /// codes 0, 1, 2 and 3, so `+2d` is covered on every kernel path.
    #[test]
    fn q2_0_matches_gguf_py() {
        use crate::quant::{BlockQ2_0, blocks_from_bytes, repack_q2_0};
        use crate::weight::Store;
        let Some(root) = golden("quant_q2_0") else { return };
        std::thread::spawn(move || {
            let online = crate::sys::affinity::online_cpus().unwrap();
            let pool = ThreadPool::new(&online[..3.min(online.len())]).unwrap();
            let mut cases = 0;
            for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
                let (xs, x) = read_npy(&dir.join("x.npy"));
                let (t, n) = (xs[0], xs[1]);
                let (ds, deq) = read_npy(&dir.join("deq_q2_0.npy"));
                let d = ds[0];
                let bytes = std::fs::read(dir.join("w_q2_0.bin")).unwrap();
                let w = Weight::Q2_0(Store::Owned(blocks_from_bytes::<BlockQ2_0>(&bytes)));
                let wt = Weight::Q2_0t(repack_q2_0(&blocks_from_bytes::<BlockQ2_0>(&bytes)));
                for (layout, w) in [("file", &w), ("regrouped", &wt)] {
                    for r in 0..d {
                        let mut row = vec![f32::NAN; n];
                        w.row_f32(r, &mut row);
                        assert!(row == deq[r * n..(r + 1) * n], "{} {layout} row {r}: dequantization differs", dir.display());
                    }
                    let (want, want1) = (onebit_want(&dir, n, t), onebit_want(&dir, n, 1));
                    let bound = 1e-6 * (n as f32).sqrt();
                    for p in [None, Some(&pool)] {
                        let mut all = vec![f32::NAN; t * d];
                        linear_batch_on(p, &mut all, &x, w, t);
                        let (_, rel) = max_errors(&all, &want);
                        assert!(rel < bound, "{} {layout} batch: rel {rel:.2e}", dir.display());
                        for tt in 0..t {
                            let mut one = vec![f32::NAN; d];
                            linear_on(p, &mut one, &x[tt * n..(tt + 1) * n], w);
                            let (_, rel) = max_errors(&one, &want1[tt * d..(tt + 1) * d]);
                            assert!(rel < bound, "{} {layout} token {tt}: rel {rel:.2e}", dir.display());
                        }
                    }
                }
                cases += 1;
            }
            assert!(cases >= 6, "only {cases} Q2_0 cases");
        })
        .join()
        .unwrap();
    }

    /// IQ1_S (1.5625 bits a weight) against gguf-py (`tools/gen_iq1_s.py`):
    /// the row lookup equals gguf-py's dequantization exactly, and the
    /// product with Q8_0 activations (one token and batched, one thread and
    /// three) equals dequant(Q8_0(x)) @ dequant(W)ᵀ in float64 up to f32
    /// rounding. gguf-py has no IQ1_S quantizer, so the blocks are built to
    /// the format and gguf-py's decoder is the reference.
    #[test]
    fn iq1_s_matches_gguf_py() {
        use crate::quant::{BlockIq1S, blocks_from_bytes};
        use crate::weight::Store;
        let Some(root) = golden("quant_iq1_s") else { return };
        std::thread::spawn(move || {
            let online = crate::sys::affinity::online_cpus().unwrap();
            let pool = ThreadPool::new(&online[..3.min(online.len())]).unwrap();
            let mut cases = 0;
            for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
                let (xs, x) = read_npy(&dir.join("x.npy"));
                let (t, n) = (xs[0], xs[1]);
                let (ds, deq) = read_npy(&dir.join("deq_iq1_s.npy"));
                let d = ds[0];
                let bytes = std::fs::read(dir.join("w_iq1_s.bin")).unwrap();
                let w = Weight::IQ1_S(Store::Owned(blocks_from_bytes::<BlockIq1S>(&bytes)));
                for r in 0..d {
                    let mut row = vec![f32::NAN; n];
                    w.row_f32(r, &mut row);
                    assert!(row == deq[r * n..(r + 1) * n], "{} row {r}: dequantization differs", dir.display());
                }
                let want = arr(&dir, "out");
                let bound = 1e-6 * (n as f32).sqrt();
                for p in [None, Some(&pool)] {
                    let mut all = vec![f32::NAN; t * d];
                    linear_batch_on(p, &mut all, &x, &w, t);
                    let (_, rel) = max_errors(&all, &want);
                    assert!(rel < bound, "{} batch: rel {rel:.2e}", dir.display());
                    for tt in 0..t {
                        let mut one = vec![f32::NAN; d];
                        linear_on(p, &mut one, &x[tt * n..(tt + 1) * n], &w);
                        let (_, rel) = max_errors(&one, &want[tt * d..(tt + 1) * d]);
                        assert!(rel < bound, "{} token {tt}: rel {rel:.2e}", dir.display());
                    }
                }
                cases += 1;
            }
            assert!(cases >= 6, "only {cases} IQ1_S cases");
        })
        .join()
        .unwrap();
    }

    /// The transposed Q1_0 layout against the file layout: same integer
    /// sums, and the same result up to f32 rounding (the identity only
    /// moves `+1` terms into an activation sum, also in int32).
    #[cfg(all(target_arch = "aarch64", feature = "internals"))]
    #[test]
    fn q1_0_transposed_matches_row_major() {
        use crate::quant::{QK, QK1, blocks_from_bytes, f16_to_f32, repack_q1_0};
        use neon_quant::{dot4_q1_0_q8_0, dot4_q1_0t_q8_0, interleave_pairs, mmla4_q1_0, mmla4_q1_0t};
        if !neon_quant::has_dotprod() || !neon_quant::has_i8mm() {
            return;
        }
        let Some(root) = golden("quant_q1_0") else { return };
        for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
            let (xs, x) = read_npy(&dir.join("x.npy"));
            let (t, n) = (xs[0], xs[1]);
            let (ds, _) = read_npy(&dir.join("deq_q1_0.npy"));
            let d = ds[0];
            let w = blocks_from_bytes::<crate::quant::BlockQ1_0>(&std::fs::read(dir.join("w_q1_0.bin")).unwrap());
            let wt = repack_q1_0(&w);
            // SAFETY: i8mm and dotprod are present (checked above).
            unsafe {
                let (nb, nq) = (n / QK, n / QK1);
                let xq = quantize_activations(None, &x, t);
                let xd: Vec<f32> = xq.iter().map(|b| f16_to_f32(b.d)).collect();
                let rows = |i: usize| [0, 1, 2, 3].map(|k| &w[((i + k).min(d - 1)) * nq..((i + k).min(d - 1) + 1) * nq]);
                let rows_t = |i: usize| [0, 1, 2, 3].map(|k| &wt[((i + k).min(d - 1)) * nq..((i + k).min(d - 1) + 1) * nq]);
                // The integer sums are identical; only the float order of
                // the `+1` terms differs, so compare with rounding.
                let close = |a: f32, b: f32| (a - b).abs() <= 1e-5 * a.abs().max(1.0);
                for i in (0..d / 4 * 4).step_by(4) {
                    let (a, b) = (dot4_q1_0_q8_0(rows(i), &xq[..nb], &xd[..nb]), dot4_q1_0t_q8_0(rows_t(i), &xq[..nb], &xd[..nb]));
                    let rel = a.iter().zip(b).map(|(&x, y)| (x - y).abs() / x.abs().max(1.0)).fold(0.0f32, f32::max);
                    assert!(a.iter().zip(b).all(|(&x, y)| close(x, y)), "{} rows {i}..: transposed dot4 differs (rel {rel:e})", dir.display());
                }
                let xp = interleave_pairs(None, &xq, &xd, t);
                let pair = |p: usize| &xp[p * nb..(p + 1) * nb];
                let a = mmla4_q1_0::<1>(rows(0), [pair(0)]);
                let b = mmla4_q1_0t::<1>(rows_t(0), [pair(0)]);
                assert!(
                    a.iter().flatten().flatten().zip(b.iter().flatten().flatten()).all(|(&x, &y)| close(x, y)),
                    "{}: transposed mmla differs",
                    dir.display()
                );
                if t >= 8 {
                    let ps = [0, 1, 2, 3].map(pair);
                    let a = mmla4_q1_0::<4>(rows(0), ps);
                    let b = mmla4_q1_0t::<4>(rows_t(0), ps);
                    assert!(
                        a.iter().flatten().flatten().zip(b.iter().flatten().flatten()).all(|(&x, &y)| close(x, y)),
                        "{}: transposed mmla/4 differs",
                        dir.display()
                    );
                }
            }
        }
    }

    /// The Q1_0 A/B expansion: the `SIGNS`-table variant computes exactly
    /// the register variant's sums in all three kernels.
    #[cfg(all(target_arch = "aarch64", feature = "internals"))]
    #[test]
    fn q1_0_table_expansion_matches_registers() {
        use crate::quant::{QK, blocks_from_bytes, f16_to_f32};
        use neon_quant::{dot_q1_0_q8_0, dot_q1_0_q8_0_table, dot4_q1_0_q8_0, dot4_q1_0_q8_0_table, interleave_pairs, mmla4_q1_0, mmla4_q1_0_table};
        if !neon_quant::has_dotprod() || !neon_quant::has_i8mm() {
            return;
        }
        let Some(root) = golden("quant_q1_0") else { return };
        for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
            let (xs, x) = read_npy(&dir.join("x.npy"));
            let (t, n) = (xs[0], xs[1]);
            let (ds, _) = read_npy(&dir.join("deq_q1_0.npy"));
            let d = ds[0];
            let w = blocks_from_bytes::<crate::quant::BlockQ1_0>(&std::fs::read(dir.join("w_q1_0.bin")).unwrap());
            // SAFETY: i8mm and dotprod are present (checked above).
            unsafe {
                let (nb, nq) = (n / QK, n / crate::quant::QK1);
                let xq = quantize_activations(None, &x, t);
                let xd: Vec<f32> = xq.iter().map(|b| f16_to_f32(b.d)).collect();
                let rows = |i: usize| [0, 1, 2, 3].map(|k| &w[((i + k).min(d - 1)) * nq..((i + k).min(d - 1) + 1) * nq]);
                let full = d / 4 * 4;
                for i in (0..full).step_by(4) {
                    let (a, b) = (dot4_q1_0_q8_0(rows(i), &xq[..nb], &xd[..nb]), dot4_q1_0_q8_0_table(rows(i), &xq[..nb], &xd[..nb]));
                    assert!(a == b, "{} rows {i}..: dot4 A/B differ", dir.display());
                }
                for r in full..d {
                    let row = &w[r * nq..(r + 1) * nq];
                    let (a, b) = (dot_q1_0_q8_0(row, &xq[..nb]), dot_q1_0_q8_0_table(row, &xq[..nb]));
                    assert_eq!(a, b, "{} row {r}: dot1 A/B differ", dir.display());
                }
                let xp = interleave_pairs(None, &xq, &xd, t);
                let pair = |p: usize| &xp[p * nb..(p + 1) * nb];
                assert!(mmla4_q1_0::<1>(rows(0), [pair(0)]) == mmla4_q1_0_table::<1>(rows(0), [pair(0)]), "{}: mmla A/B differ", dir.display());
                if t >= 8 {
                    let ps = [0, 1, 2, 3].map(pair);
                    assert!(mmla4_q1_0::<4>(rows(0), ps) == mmla4_q1_0_table::<4>(rows(0), ps), "{}: mmla/4 A/B differ", dir.display());
                }
            }
        }
    }

    #[test]
    fn rmsnorm_softmax_swiglu_match_numpy() {
        for dir in cases("rmsnorm_") {
            let (x, wt, want) = (arr(&dir, "x"), arr(&dir, "weight"), arr(&dir, "out"));
            let mut out = vec![0.0; x.len()];
            rmsnorm(&mut out, &x, &wt, 1e-5);
            let (_, rel) = max_errors(&out, &want);
            assert!(rel < 1e-6, "{}: rel {rel:.2e}", dir.display());
            let mut inplace = x.clone();
            rmsnorm_inplace(&mut inplace, &wt, 1e-5);
            assert_eq!(inplace, out);
        }
        for dir in cases("softmax_") {
            let (mut x, want) = (arr(&dir, "x"), arr(&dir, "out"));
            let n = x.len() as f32;
            softmax(&mut x);
            // The normalising sum adds n rounded terms: bound grows with sqrt(n).
            let (_, rel) = max_errors(&x, &want);
            assert!(rel < 2e-6 * n.sqrt().max(4.0), "{}: rel {rel:.2e}", dir.display());
        }
        for dir in cases("swiglu_") {
            let (mut g, u, want) = (arr(&dir, "gate"), arr(&dir, "up"), arr(&dir, "out"));
            swiglu(&mut g, &u);
            let (_, rel) = max_errors(&g, &want);
            assert!(rel < 1e-6, "{}: rel {rel:.2e}", dir.display());
        }
    }

    /// One head over n positions (`attention_<n>x<hs>` cases), scalar and
    /// dispatched. The output is a weighted average of values, so its error
    /// is that of the scores (dot products of length hs) plus the softmax
    /// sum over n terms.
    #[test]
    fn attention_matches_numpy() {
        let cs = attention_cases();
        let mut worst: f32 = 0.0;
        for dir in &cs {
            let (q, k, v, want) = (arr(dir, "q"), arr(dir, "k"), arr(dir, "v"), arr(dir, "out"));
            let hs = q.len();
            let n = k.len() / hs;
            let bound = 2e-6 * ((hs as f32).sqrt() + (n as f32).sqrt()).max(4.0);
            type Head = for<'a> fn(&mut [f32], &[f32], &dyn Fn(usize) -> &'a [f32], &dyn Fn(usize) -> &'a [f32], usize, &mut [f32]);
            let fs: [(&str, Head); 2] =
                [("dispatched", |o, q, k, v, p, s| attention_head(o, q, k, v, p, s)), ("scalar", |o, q, k, v, p, s| scalar::attention_head(o, q, k, v, p, s))];
            for (label, f) in fs {
                let (mut out, mut scores) = (vec![f32::NAN; hs], vec![f32::NAN; n + 3]);
                f(&mut out, &q, &|t| &k[t * hs..(t + 1) * hs], &|t| &v[t * hs..(t + 1) * hs], n - 1, &mut scores);
                let (_, rel) = max_errors(&out, &want);
                assert!(rel <= bound, "{label} {}: rel {rel:.2e} > {bound:.2e}", dir.display());
                worst = worst.max(rel);
            }
        }
        println!("attention: {} cases vs numpy, worst relative error {worst:.2e}", cs.len());
    }

    /// Flash-decoding on the same cases (head sizes 64 and 48): the context
    /// cut into parts of 1, 7 and 64 positions, each part computed with
    /// unnormalised weights for two query heads (q and −0.5·q) and the parts
    /// merged, against numpy's answer for q.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn attention_parts_merge_to_numpy() {
        let mut checked = 0;
        for dir in &attention_cases() {
            let (q, k, v, want) = (arr(dir, "q"), arr(dir, "k"), arr(dir, "v"), arr(dir, "out"));
            let hs = q.len();
            if hs != 64 && hs != 48 && hs != 256 && hs != 512 {
                continue;
            }
            let n = k.len() / hs;
            let bound = 2e-6 * ((hs as f32).sqrt() + (n as f32).sqrt()).max(4.0);
            let qg: Vec<f32> = [1.0f32, -0.5].iter().flat_map(|&a| q.iter().map(move |x| x * a)).collect();
            for chunk in [1, 7, 64] {
                let parts: Vec<Vec<f32>> = (0..n)
                    .step_by(chunk)
                    .map(|t0| {
                        let len = chunk.min(n - t0);
                        let (mut part, mut scores) = (vec![f32::NAN; 2 * hs + 4], vec![f32::NAN; 2 * len]);
                        let (keys, values) = (|t: usize| &k[(t0 + t) * hs..(t0 + t + 1) * hs], |t: usize| &v[(t0 + t) * hs..(t0 + t + 1) * hs]);
                        neon::attention_group_part(&mut part, &qg, hs, keys, values, len, &mut scores);
                        part
                    })
                    .collect();
                let ps: Vec<(&[f32], f32, f32)> = parts.iter().map(|p| (&p[..hs], p[2 * hs], p[2 * hs + 1])).collect();
                let mut out = vec![f32::NAN; hs];
                neon::merge_parts(&mut out, &ps);
                let (_, rel) = max_errors(&out, &want);
                assert!(rel <= bound, "{} chunk {chunk}: rel {rel:.2e} > {bound:.2e}", dir.display());
                checked += 1;
            }
        }
        println!("attention parts: {checked} (case, chunk) pairs vs numpy");
    }

    /// The grouped kernel on the same cases: three heads with the query
    /// scaled by 1, -0.5 and 2 (numpy's answer is for the first; the others
    /// are checked to equal the per-head kernel bit for bit, which is the
    /// grouped kernel's contract). Two heads in a row must not share
    /// scores.
    #[test]
    fn attention_group_matches_numpy() {
        for dir in &attention_cases() {
            let (q, k, v, want) = (arr(dir, "q"), arr(dir, "k"), arr(dir, "v"), arr(dir, "out"));
            let hs = q.len();
            let n = k.len() / hs;
            let bound = 2e-6 * ((hs as f32).sqrt() + (n as f32).sqrt()).max(4.0);
            let qg: Vec<f32> = [1.0f32, -0.5, 2.0].iter().flat_map(|&a| q.iter().map(move |x| x * a)).collect();
            let (keys, values) = (|t: usize| &k[t * hs..(t + 1) * hs], |t: usize| &v[t * hs..(t + 1) * hs]);
            let (mut out, mut scores) = (vec![f32::NAN; 3 * hs], vec![f32::NAN; 3 * n + 5]);
            attention_group(&mut out, &qg, hs, keys, values, n - 1, &mut scores);
            let (_, rel) = max_errors(&out[..hs], &want);
            assert!(rel <= bound, "{}: rel {rel:.2e} > {bound:.2e}", dir.display());
            for h in 0..3 {
                let (mut one, mut s1) = (vec![f32::NAN; hs], vec![f32::NAN; n]);
                attention_head(&mut one, &qg[h * hs..(h + 1) * hs], keys, values, n - 1, &mut s1);
                assert!(one.iter().zip(&out[h * hs..]).all(|(a, b)| a.to_bits() == b.to_bits()), "{} head {h}", dir.display());
            }
        }
    }

    /// The f16 KV cache (plans/kv-cache.md, C2): every attention case with
    /// its keys and values stored as f16 ([`kv::f32_to_f16`]) and read
    /// through [`F16Row`], against numpy's answer for k and v rounded to
    /// float16 (`out_f16kv`), within the f32 tests' bounds: one head
    /// (dispatched and scalar), three grouped heads, and on aarch64 the
    /// flash-decoding parts; and the sliding-window cases. Each result also
    /// equals, bit for bit, the f32 kernel run on the rounded rows widened
    /// back, since widening is exact and the order of operations is the
    /// same.
    #[test]
    fn attention_f16_kv_matches_numpy() {
        let half = |x: &[f32]| {
            let mut h = vec![0u16; x.len()];
            kv::f32_to_f16(&mut h, x);
            let mut w = vec![0.0f32; x.len()];
            kv::f16_to_f32_row(&mut w, &h);
            (h, w)
        };
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let mut worst: f32 = 0.0;
        let cs = attention_cases();
        for dir in &cs {
            let (q, k, v) = (arr(dir, "q"), arr(dir, "k"), arr(dir, "v"));
            let Some(want) = dir.join("out_f16kv.npy").exists().then(|| arr(dir, "out_f16kv")) else {
                return eprintln!("skipping: {} has no out_f16kv; rerun tools/gen_kernels.py", dir.display());
            };
            let hs = q.len();
            let n = k.len() / hs;
            let bound = 2e-6 * ((hs as f32).sqrt() + (n as f32).sqrt()).max(4.0);
            let ((kh, kw), (vh, vw)) = (half(&k), half(&v));
            let (keys, values) = (|t: usize| F16Row(&kh[t * hs..(t + 1) * hs]), |t: usize| F16Row(&vh[t * hs..(t + 1) * hs]));
            let (wkeys, wvalues) = (|t: usize| &kw[t * hs..(t + 1) * hs], |t: usize| &vw[t * hs..(t + 1) * hs]);
            for scalar in [false, true] {
                let (mut out, mut wide, mut scores) = (vec![f32::NAN; hs], vec![f32::NAN; hs], vec![f32::NAN; n + 3]);
                if scalar {
                    scalar::attention_head(&mut out, &q, keys, values, n - 1, &mut scores);
                    scalar::attention_head(&mut wide, &q, wkeys, wvalues, n - 1, &mut scores);
                } else {
                    attention_head(&mut out, &q, keys, values, n - 1, &mut scores);
                    attention_head(&mut wide, &q, wkeys, wvalues, n - 1, &mut scores);
                }
                let (_, rel) = max_errors(&out, &want);
                assert!(rel <= bound, "scalar {scalar} {}: rel {rel:.2e} > {bound:.2e}", dir.display());
                assert!(same(&out, &wide), "scalar {scalar} {}: f16 rows differ from the widened f32 rows", dir.display());
                worst = worst.max(rel);
            }
            let qg: Vec<f32> = [1.0f32, -0.5, 2.0].iter().flat_map(|&a| q.iter().map(move |x| x * a)).collect();
            let (mut out, mut wide, mut scores) = (vec![f32::NAN; 3 * hs], vec![f32::NAN; 3 * hs], vec![f32::NAN; 3 * n + 5]);
            attention_group(&mut out, &qg, hs, keys, values, n - 1, &mut scores);
            attention_group(&mut wide, &qg, hs, wkeys, wvalues, n - 1, &mut scores);
            let (_, rel) = max_errors(&out[..hs], &want);
            assert!(rel <= bound, "group {}: rel {rel:.2e} > {bound:.2e}", dir.display());
            assert!(same(&out, &wide), "group {}: f16 rows differ from the widened f32 rows", dir.display());
            #[cfg(target_arch = "aarch64")]
            if hs == 64 || hs == 48 || hs == 128 {
                for chunk in [7, 64] {
                    let parts: Vec<Vec<f32>> = (0..n)
                        .step_by(chunk)
                        .map(|t0| {
                            let len = chunk.min(n - t0);
                            let (mut part, mut scores) = (vec![f32::NAN; hs + 2], vec![f32::NAN; len]);
                            neon::attention_group_part(&mut part, &q, hs, |t| keys(t0 + t), |t| values(t0 + t), len, &mut scores);
                            part
                        })
                        .collect();
                    let ps: Vec<(&[f32], f32, f32)> = parts.iter().map(|p| (&p[..hs], p[hs], p[hs + 1])).collect();
                    let mut out = vec![f32::NAN; hs];
                    neon::merge_parts(&mut out, &ps);
                    let (_, rel) = max_errors(&out, &want);
                    assert!(rel <= bound, "parts {} chunk {chunk}: rel {rel:.2e} > {bound:.2e}", dir.display());
                }
            }
        }
        let ws = cases("window_attention_");
        for dir in &ws {
            let (q, k, v, window, want) = (arr(dir, "q"), arr(dir, "k"), arr(dir, "v"), arr(dir, "window"), arr(dir, "out_f16kv"));
            let hs = q.len();
            let n = k.len() / hs;
            let name = dir.file_name().unwrap().to_str().unwrap().to_string();
            let pos: usize = name.rsplit("_p").next().unwrap().split('_').next().unwrap().parse().unwrap();
            let ((kh, _), (vh, _)) = (half(&k), half(&v));
            let (mut out, mut scores) = (vec![f32::NAN; hs], vec![f32::NAN; n + 3]);
            attention_head_window(
                &mut out,
                &q,
                |t| F16Row(&kh[t * hs..(t + 1) * hs]),
                |t| F16Row(&vh[t * hs..(t + 1) * hs]),
                pos,
                window[0] as usize,
                &mut scores,
            );
            let (_, rel) = max_errors(&out, &want);
            assert!(rel < 1e-5, "{}: rel {rel:.2e}", dir.display());
        }
        println!("attention with an f16 cache: {} + {} window cases vs numpy, worst relative error {worst:.2e}", cs.len(), ws.len());
    }

    /// The angle `pos * freq` is rounded to f32 before sin/cos (as llama2.c
    /// does), and an f32 near `pos` is only accurate to about pos·ε, so the
    /// bound grows with the position: ~6e-5 at 255, ~1e-3 at 4000.
    #[test]
    fn rope_matches_numpy() {
        for dir in cases("rope_") {
            let (mut x, want) = (arr(&dir, "x"), arr(&dir, "out"));
            let name = dir.file_name().unwrap().to_str().unwrap().to_string();
            let halves = name.starts_with("rope_halves_");
            let shape = name.trim_start_matches("rope_halves_").trim_start_matches("rope_");
            let hs: usize = shape.split(['x', '_']).nth(1).unwrap().parse().unwrap();
            let pos: usize = name.rsplit("_p").next().unwrap().parse().unwrap();
            if halves {
                rope_halves(&mut x, pos, hs, 10000.0);
            } else {
                rope_adjacent(&mut x, pos, hs, 10000.0);
            }
            let (_, rel) = max_errors(&x, &want);
            let bound = 2e-6 + 2.0 * pos as f32 * f32::EPSILON;
            assert!(rel < bound, "{name}: rel {rel:.2e}");
        }
    }

    #[test]
    fn short_conv_matches_numpy() {
        for dir in cases("shortconv_") {
            let (u, w, st, want, end) = (arr(&dir, "u"), arr(&dir, "weight"), arr(&dir, "state"), arr(&dir, "out"), arr(&dir, "state_out"));
            let dim = st.len() / 6;
            let width = w.len() / dim;
            let t = u.len() / dim;
            let mut state = st.clone();
            let mut out = vec![f32::NAN; u.len()];
            short_conv_rows(&u, &w, &mut state, dim, width, &mut out, t);
            let (_, rel) = max_errors(&out, &want);
            assert!(rel < 1e-5, "{}: out rel {rel:.2e}", dir.display());
            assert_eq!(state, end, "{}: final state", dir.display());
        }
    }

    #[test]
    fn rmsnorm_heads_matches_numpy() {
        for dir in cases("headnorm_") {
            let (mut x, weight, want) = (arr(&dir, "x"), arr(&dir, "weight"), arr(&dir, "out"));
            let hs = weight.len();
            rmsnorm_heads(&mut x, &weight, hs, 1e-5);
            let (_, rel) = max_errors(&x, &want);
            assert!(rel < 1e-5, "{}: rel {rel:.2e}", dir.display());
        }
    }

    /// Gemma 4's GELU (tanh form) × up, its gainless V norm and its logit
    /// soft-cap, against numpy in float64.
    #[test]
    fn gemma_elementwise_matches_numpy() {
        let mut n = 0;
        for dir in cases("gelu_") {
            let (mut g, u, want) = (arr(&dir, "gate"), arr(&dir, "up"), arr(&dir, "out"));
            gelu_tanh(&mut g, &u);
            let (_, rel) = max_errors(&g, &want);
            assert!(rel < 1e-6, "{}: rel {rel:.2e}", dir.display());
            n += 1;
        }
        for dir in cases("softcap_") {
            let (mut x, want) = (arr(&dir, "x"), arr(&dir, "out"));
            softcap(&mut x, 30.0);
            let (_, rel) = max_errors(&x, &want);
            assert!(rel < 1e-6, "{}: rel {rel:.2e}", dir.display());
            n += 1;
        }
        for dir in cases("plainnorm_") {
            let (mut x, want) = (arr(&dir, "x"), arr(&dir, "out"));
            let name = dir.file_name().unwrap().to_str().unwrap().to_string();
            let hs: usize = name.rsplit('x').next().unwrap().parse().unwrap();
            rmsnorm_heads_plain(&mut x, hs, 1e-6);
            let (_, rel) = max_errors(&x, &want);
            assert!(rel < 1e-5, "{}: rel {rel:.2e}", dir.display());
            n += 1;
        }
        // Without testdata/kernels the test skips like the others; with it,
        // goldens older than gen_kernels.py's Gemma cases are a failure.
        if testdata().join("kernels").exists() {
            assert!(n > 0, "no gelu_, softcap_ or plainnorm_ cases: regenerate with tools/gen_kernels.py");
        }
    }

    #[test]
    fn gate_matches_numpy() {
        for dir in cases("gate_") {
            let (mut x, gates, want) = (arr(&dir, "x"), arr(&dir, "gates"), arr(&dir, "out"));
            let heads = gates.len();
            let hs = x.len() / heads;
            gate_heads(&mut x, &gates, hs);
            let (_, rel) = max_errors(&x, &want);
            assert!(rel < 1e-6, "{}: rel {rel:.2e}", dir.display());
        }
    }

    #[test]
    fn rope_partial_matches_numpy() {
        for dir in cases("partial_rope_") {
            let (mut x, want) = (arr(&dir, "x"), arr(&dir, "out"));
            let name = dir.file_name().unwrap().to_str().unwrap().to_string();
            let body = name.trim_start_matches("partial_rope_");
            let (shape, rest) = body.split_once("_p").unwrap();
            let (pos, pairs) = rest.split_once("_r").unwrap();
            let hs: usize = shape.split('x').nth(1).unwrap().parse().unwrap();
            let pos: usize = pos.parse().unwrap();
            let pairs: usize = pairs.parse().unwrap();
            rope_halves_pairs(&mut x, pos, hs, 1e6, pairs);
            let (_, rel) = max_errors(&x, &want);
            let bound = 2e-6 + 2.0 * pos as f32 * f32::EPSILON;
            assert!(rel < bound, "{name}: rel {rel:.2e}");
        }
    }

    /// The Q8_0 cache's rows (llama.cpp's `-ctk q8_0`, stored by
    /// [`crate::quant::quantize_q8_0`], itself byte-identical to llama.cpp)
    /// through every attention kernel: each result equals, bit for bit, the
    /// f32 kernel (checked against numpy above) run on the rows dequantized,
    /// since a Q8_0 load is exactly `q · d`. One head (dispatched and
    /// scalar), three grouped heads, and on aarch64 the flash-decoding
    /// parts. The distance from numpy's f32 answer is printed: that is the
    /// cache's rounding, not the kernels'.
    #[test]
    fn attention_q8_kv_equals_dequantized_rows() {
        use crate::quant::{BlockQ8_0, QK, dequantize_q8_0, quantize_q8_0};
        let q8 = |x: &[f32]| {
            let mut b = vec![BlockQ8_0 { d: 0, qs: [0; QK] }; x.len() / QK];
            quantize_q8_0(x, &mut b);
            let mut w = vec![0.0f32; x.len()];
            dequantize_q8_0(&b, &mut w);
            (b, w)
        };
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let (mut checked, mut worst) = (0, 0f32);
        for dir in &attention_cases() {
            let (q, k, v, want) = (arr(dir, "q"), arr(dir, "k"), arr(dir, "v"), arr(dir, "out"));
            let hs = q.len();
            if !hs.is_multiple_of(QK) {
                continue;
            }
            let n = k.len() / hs;
            let ((kb, kw), (vb, vw)) = (q8(&k), q8(&v));
            let nb = hs / QK;
            let (keys, values) = (|t: usize| Q8Row(&kb[t * nb..(t + 1) * nb]), |t: usize| Q8Row(&vb[t * nb..(t + 1) * nb]));
            let (wkeys, wvalues) = (|t: usize| &kw[t * hs..(t + 1) * hs], |t: usize| &vw[t * hs..(t + 1) * hs]);
            for scalar in [false, true] {
                let (mut out, mut wide, mut scores) = (vec![f32::NAN; hs], vec![f32::NAN; hs], vec![f32::NAN; n + 3]);
                if scalar {
                    scalar::attention_head(&mut out, &q, keys, values, n - 1, &mut scores);
                    scalar::attention_head(&mut wide, &q, wkeys, wvalues, n - 1, &mut scores);
                } else {
                    attention_head(&mut out, &q, keys, values, n - 1, &mut scores);
                    attention_head(&mut wide, &q, wkeys, wvalues, n - 1, &mut scores);
                }
                assert!(same(&out, &wide), "scalar {scalar} {}: q8_0 rows differ from the dequantized rows", dir.display());
                worst = worst.max(max_errors(&out, &want).1);
            }
            let qg: Vec<f32> = [1.0f32, -0.5, 2.0].iter().flat_map(|&a| q.iter().map(move |x| x * a)).collect();
            let (mut out, mut wide, mut scores) = (vec![f32::NAN; 3 * hs], vec![f32::NAN; 3 * hs], vec![f32::NAN; 3 * n + 5]);
            attention_group(&mut out, &qg, hs, keys, values, n - 1, &mut scores);
            attention_group(&mut wide, &qg, hs, wkeys, wvalues, n - 1, &mut scores);
            assert!(same(&out, &wide), "group {}: q8_0 rows differ from the dequantized rows", dir.display());
            #[cfg(target_arch = "aarch64")]
            if hs == 64 || hs == 128 {
                for chunk in [7, 64] {
                    for t0 in (0..n).step_by(chunk) {
                        let len = chunk.min(n - t0);
                        let (mut part, mut wpart, mut scores) = (vec![f32::NAN; 3 * hs + 6], vec![f32::NAN; 3 * hs + 6], vec![f32::NAN; 3 * len]);
                        neon::attention_group_part(&mut part, &qg, hs, |t| keys(t0 + t), |t| values(t0 + t), len, &mut scores);
                        neon::attention_group_part(&mut wpart, &qg, hs, |t| wkeys(t0 + t), |t| wvalues(t0 + t), len, &mut scores);
                        assert!(same(&part, &wpart), "parts {} chunk {chunk} at {t0}: q8_0 rows differ", dir.display());
                    }
                }
            }
            checked += 1;
        }
        assert!(checked >= 4, "only {checked} attention cases with head sizes that are multiples of 32");
        println!("q8_0 KV: {checked} attention cases equal the dequantized rows bit for bit; worst relative distance from numpy's f32 answer {worst:.2e}");
    }

    #[test]
    fn attention_window_matches_numpy() {
        for dir in cases("window_attention_") {
            let (q, k, v, window, want) = (arr(&dir, "q"), arr(&dir, "k"), arr(&dir, "v"), arr(&dir, "window"), arr(&dir, "out"));
            let hs = q.len();
            let n = k.len() / hs;
            let name = dir.file_name().unwrap().to_str().unwrap().to_string();
            let pos: usize = name.rsplit("_p").next().unwrap().split('_').next().unwrap().parse().unwrap();
            let window = window[0] as usize;
            let (mut out, mut scores) = (vec![f32::NAN; hs], vec![f32::NAN; n + 3]);
            attention_head_window(&mut out, &q, |t| &k[t * hs..(t + 1) * hs], |t| &v[t * hs..(t + 1) * hs], pos, window, &mut scores);
            let (_, rel) = max_errors(&out, &want);
            assert!(rel < 1e-5, "{}: rel {rel:.2e}", dir.display());
        }
    }
}
