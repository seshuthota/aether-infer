//! x86-64 AVX2 + FMA f32 kernels: the host's GEMV and GEMM.
//!
//! The engine's target is AArch64 (`neon`); the x86 host runs the tests, the
//! references and the Whisper encoder timings. There the scalar fallback
//! re-reads a whole weight matrix once per token, so a 1500-position prompt is
//! 1500 matrix-vector products instead of one matrix-matrix product.
//!
//! [`gemv`] is the decode product (one vector), [`gemm`] the batched one.
//! Both are checked against the same numpy goldens as `neon`'s, through the
//! dispatched `kernels::matmul` / `kernels::matmul_batch`
//! (`kernels::tests`). AVX2 and FMA are detected once at run time; a CPU
//! without them keeps the scalar kernels.

use std::sync::OnceLock;

use std::arch::x86_64::*;

use super::Row;

/// Whether this CPU has AVX2 and FMA (checked once).
pub fn has_avx2() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
}

/// Whether this CPU can convert f16 to f32 in registers (F16C). Every CPU
/// with AVX2 has it in practice, but the check keeps the kernels honest.
pub fn has_f16c() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| is_x86_feature_detected!("f16c"))
}

/// Eight half-precision values at `src` widened to f32.
#[inline]
#[target_feature(enable = "f16c")]
unsafe fn load8_f16(src: *const u16) -> __m256 {
    // SAFETY: the caller guarantees the CPU has F16C and `src` holds eight
    // readable halves.
    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(src.cast::<__m128i>())) }
}

/// `dst[i] = f16_to_f32(src[i])`, eight at a time.
///
/// # Safety
/// The CPU must have F16C (`has_f16c`).
#[target_feature(enable = "f16c")]
pub unsafe fn f16_to_f32(dst: &mut [f32], src: &[u16]) {
    let n = src.len();
    let n8 = n / 8 * 8;
    let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
    // SAFETY: the caller guarantees F16C; i + 8 <= n8 <= n for both buffers.
    unsafe {
        for i in (0..n8).step_by(8) {
            _mm256_storeu_ps(dp.add(i), load8_f16(sp.add(i)));
        }
        for i in n8..n {
            *dp.add(i) = crate::quant::f16_to_f32(*sp.add(i));
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    _mm_cvtss_f32(s)
}

/// `out = W · x`, `W` row-major `[out.len(), x.len()]`. Four rows at a time,
/// two vector accumulators each, so four loads of `x` feed sixteen FMAs.
pub fn gemv(out: &mut [f32], x: &[f32], w: &[f32]) {
    assert_eq!(w.len(), out.len() * x.len(), "W must be out.len() x x.len()");
    // SAFETY: shapes checked; `has_avx2` is the dispatch condition.
    unsafe { gemv_avx2(out, x, w) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn gemv_avx2(out: &mut [f32], x: &[f32], w: &[f32]) {
    let (n, d) = (x.len(), out.len());
    let n8 = n / 8 * 8;
    let d4 = d / 4 * 4;
    let (xp, wp) = (x.as_ptr(), w.as_ptr());
    for i in (0..d4).step_by(4) {
        // SAFETY: rows i..i+4 exist (i + 4 <= d4 <= d) and each has n floats;
        // every vector load reads 8 floats at j + 8 <= n8 <= n.
        unsafe {
            let r = [0, 1, 2, 3].map(|k| wp.add((i + k) * n));
            let mut lo = [_mm256_setzero_ps(); 4];
            let mut hi = [_mm256_setzero_ps(); 4];
            let mut j = 0;
            while j + 16 <= n8 {
                let x0 = _mm256_loadu_ps(xp.add(j));
                let x1 = _mm256_loadu_ps(xp.add(j + 8));
                for k in 0..4 {
                    lo[k] = _mm256_fmadd_ps(_mm256_loadu_ps(r[k].add(j)), x0, lo[k]);
                    hi[k] = _mm256_fmadd_ps(_mm256_loadu_ps(r[k].add(j + 8)), x1, hi[k]);
                }
                j += 16;
            }
            if j < n8 {
                let x0 = _mm256_loadu_ps(xp.add(j));
                for k in 0..4 {
                    lo[k] = _mm256_fmadd_ps(_mm256_loadu_ps(r[k].add(j)), x0, lo[k]);
                }
            }
            for k in 0..4 {
                let mut s = hsum(_mm256_add_ps(lo[k], hi[k]));
                for j in n8..n {
                    s += *r[k].add(j) * *xp.add(j);
                }
                out[i + k] = s;
            }
        }
    }
    for (i, o) in out.iter_mut().enumerate().skip(d4) {
        // SAFETY: row i has n floats and x has n floats.
        unsafe {
            let r = wp.add(i * n);
            let mut s = 0f32;
            for j in 0..n {
                s += *r.add(j) * *xp.add(j);
            }
            *o = s;
        }
    }
}

/// `dst[i] = f32_to_f16(src[i])`, eight at a time, rounding to nearest even.
///
/// # Safety
/// The CPU must have F16C (`has_f16c`).
#[target_feature(enable = "f16c")]
pub unsafe fn f32_to_f16(dst: &mut [u16], src: &[f32]) {
    let n = src.len();
    let n8 = n / 8 * 8;
    let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
    // SAFETY: the caller guarantees F16C; i + 8 <= n8 <= n for both buffers.
    unsafe {
        for i in (0..n8).step_by(8) {
            let h = _mm256_cvtps_ph(_mm256_loadu_ps(sp.add(i)), 0); // round to nearest even, MXCSR
            _mm_storeu_si128(dp.add(i).cast::<__m128i>(), h);
        }
        for i in n8..n {
            *dp.add(i) = crate::quant::f32_to_f16(*sp.add(i));
        }
    }
}

/// [`crate::kernels::scalar::attention_head`] with AVX2 dots and value sums:
/// the same scores, softmax and weighted sum, eight floats at a time. f16
/// rows are widened with F16C.
pub fn attention_head<'a, R: Into<Row<'a>> + Copy>(
    out: &mut [f32],
    q: &[f32],
    keys: impl Fn(usize) -> R,
    values: impl Fn(usize) -> R,
    pos: usize,
    scores: &mut [f32],
) {
    // SAFETY: the dispatch condition includes AVX2, FMA and F16C.
    unsafe { attention_head_avx2(out, q, keys, values, pos, scores) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn attention_head_avx2<'a, R: Into<Row<'a>> + Copy>(
    out: &mut [f32],
    q: &[f32],
    keys: impl Fn(usize) -> R,
    values: impl Fn(usize) -> R,
    pos: usize,
    scores: &mut [f32],
) {
    let hs = q.len();
    let scores = &mut scores[..=pos];
    let norm = (hs as f32).sqrt();
    let n8 = hs / 8 * 8;
    let qp = q.as_ptr();
    for (t, s) in scores.iter_mut().enumerate() {
        let k = keys(t).into();
        assert_eq!(k.len(), hs);
        // SAFETY: q and this key head both hold hs floats; every vector load
        // reads 8 values at j + 8 <= n8 <= hs.
        unsafe {
            let mut acc = _mm256_setzero_ps();
            match k {
                Row::F32(k) => {
                    let kp = k.as_ptr();
                    for j in (0..n8).step_by(8) {
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(j)), _mm256_loadu_ps(kp.add(j)), acc);
                    }
                    let mut dot = hsum(acc);
                    for j in n8..hs {
                        dot += *qp.add(j) * *kp.add(j);
                    }
                    *s = dot / norm;
                }
                Row::F16(k) => {
                    let kp = k.as_ptr();
                    for j in (0..n8).step_by(8) {
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(j)), load8_f16(kp.add(j)), acc);
                    }
                    let mut dot = hsum(acc);
                    for j in n8..hs {
                        dot += *qp.add(j) * crate::quant::f16_to_f32(*kp.add(j));
                    }
                    *s = dot / norm;
                }
            }
        }
    }
    super::scalar::softmax(scores);
    out.fill(0.0);
    let op = out.as_mut_ptr();
    for (t, &a) in scores.iter().enumerate() {
        let v = values(t).into();
        assert_eq!(v.len(), hs);
        let a8 = _mm256_set1_ps(a);
        // SAFETY: out and this value head both hold hs floats; every vector
        // access is at j + 8 <= n8 <= hs.
        unsafe {
            match v {
                Row::F32(v) => {
                    let vp = v.as_ptr();
                    for j in (0..n8).step_by(8) {
                        let o = _mm256_loadu_ps(op.add(j));
                        _mm256_storeu_ps(op.add(j), _mm256_fmadd_ps(a8, _mm256_loadu_ps(vp.add(j)), o));
                    }
                    for j in n8..hs {
                        *op.add(j) += a * *vp.add(j);
                    }
                }
                Row::F16(v) => {
                    let vp = v.as_ptr();
                    for j in (0..n8).step_by(8) {
                        let o = _mm256_loadu_ps(op.add(j));
                        _mm256_storeu_ps(op.add(j), _mm256_fmadd_ps(a8, load8_f16(vp.add(j)), o));
                    }
                    for j in n8..hs {
                        *op.add(j) += a * crate::quant::f16_to_f32(*vp.add(j));
                    }
                }
            }
        }
    }
}

/// `out[t] = W · x[t]` for `t` tokens: `x` is `[t, n]`, `out` `[t, d]`, `W`
/// `[d, n]`, all row-major.
///
/// The tile is 4 weight rows × 2 tokens (8 vector accumulators, 4 weight
/// vectors and 2 activation vectors: 14 of the 16 YMM registers). A block of
/// four weight rows stays in L1 while every token pair sweeps it, so each
/// weight is fetched from memory once per call rather than once per token.
pub fn gemm(out: &mut [f32], x: &[f32], w: &[f32], t: usize) {
    let n = x.len() / t.max(1);
    assert_eq!(x.len(), t * n, "x must be t x n");
    let d = out.len() / t.max(1);
    assert_eq!(out.len(), t * d, "out must be t x d");
    assert_eq!(w.len(), d * n, "W must be d x n");
    // SAFETY: `out` holds t·d floats and nothing else can access it.
    unsafe { gemm_rows(out.as_mut_ptr(), d, 0..d, x, w, t) }
}

/// [`gemm`] restricted to output rows `rows` (all tokens), the same contract
/// as [`crate::kernels::neon::gemm_rows`]: threads given disjoint row ranges
/// can run it on the same `out` at once. `rows.start` must be a multiple of
/// four so a row's tile (and its sum) does not depend on the split.
///
/// # Safety
/// `out` must be valid for `t·d` floats, `x` must be `t × n` and `w` `d × n`
/// with `rows.end <= d`, and no other thread may access the elements this
/// call writes while it runs.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_rows(out: *mut f32, d: usize, rows: std::ops::Range<usize>, x: &[f32], w: &[f32], t: usize) {
    let n = x.len() / t.max(1);
    assert!(rows.end <= d && w.len() == d * n);
    assert!(rows.start.is_multiple_of(4), "row blocks are whole tiles");
    let (r0, k) = (rows.start, rows.len());
    let (k4, t2, n8) = (k / 4 * 4, t / 2 * 2, n / 8 * 8);
    let (wp, xp) = (w.as_ptr(), x.as_ptr());
    for i in (r0..r0 + k4).step_by(4) {
        // SAFETY: rows i..i+4 < rows.end <= d and tokens tt..tt+2 <= t exist;
        // every vector load reads 8 floats at j + 8 <= n8 <= n; the writes
        // are inside out's t·d floats, in this call's rows.
        unsafe {
            let wr = [0, 1, 2, 3].map(|k| wp.add((i + k) * n));
            let mut tt = 0;
            while tt < t2 {
                let (x0, x1) = (xp.add(tt * n), xp.add((tt + 1) * n));
                let mut a0 = [_mm256_setzero_ps(); 4];
                let mut a1 = [_mm256_setzero_ps(); 4];
                let mut j = 0;
                while j < n8 {
                    let v0 = _mm256_loadu_ps(x0.add(j));
                    let v1 = _mm256_loadu_ps(x1.add(j));
                    for r in 0..4 {
                        let wv = _mm256_loadu_ps(wr[r].add(j));
                        a0[r] = _mm256_fmadd_ps(wv, v0, a0[r]);
                        a1[r] = _mm256_fmadd_ps(wv, v1, a1[r]);
                    }
                    j += 8;
                }
                for r in 0..4 {
                    let (mut s0, mut s1) = (hsum(a0[r]), hsum(a1[r]));
                    for j in n8..n {
                        let wv = *wr[r].add(j);
                        s0 += wv * *x0.add(j);
                        s1 += wv * *x1.add(j);
                    }
                    *out.add(tt * d + i + r) = s0;
                    *out.add((tt + 1) * d + i + r) = s1;
                }
                tt += 2;
            }
            if tt < t {
                for r in 0..4 {
                    let mut s = 0f32;
                    for j in 0..n {
                        s += *wr[r].add(j) * *xp.add(tt * n + j);
                    }
                    *out.add(tt * d + i + r) = s;
                }
            }
        }
    }
    // Rows outside whole tiles: one dot product per (row, token).
    for r in r0 + k4..rows.end {
        // SAFETY: row r and every token row hold n floats; the writes are in
        // this call's rows.
        unsafe {
            let wr = wp.add(r * n);
            for tt in 0..t {
                let xt = xp.add(tt * n);
                let mut s = 0f32;
                for j in 0..n {
                    s += *wr.add(j) * *xt.add(j);
                }
                *out.add(tt * d + r) = s;
            }
        }
    }
}
