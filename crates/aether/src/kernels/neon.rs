//! ARM NEON (AArch64 Advanced SIMD) f32 kernels.
//!
//! A NEON register holds 4 f32 lanes (`float32x4_t`). `vld1q_f32` loads 4
//! consecutive floats, `vfmaq_f32(acc, a, b)` computes `acc + a*b` on all 4
//! lanes in one fused instruction (one rounding instead of two), and
//! `vaddvq_f32` adds the 4 lanes of a register together.
//!
//! The matrix-vector product is decode's main cost. It is written here in
//! three steps, each benchmarked by `examples/gemv_bench.rs`; the engine uses
//! the last:
//!
//! 1. [`gemv_one_acc`]: 4 lanes, but every FMA of a row adds into the same
//!    register, so each must wait for the previous one (FMA latency, ~4
//!    cycles). Four times the scalar loop's work per step, same chain.
//! 2. [`gemv_row_4acc`]: four independent accumulators per row, so four FMAs
//!    are in flight. Combined only at the end of the row.
//! 3. [`gemv`]: four rows at once with two accumulators each (8 chains). Each
//!    loaded `x` vector feeds four rows, so loads per FMA drop from 2 to 1.25,
//!    and there is enough independent work to keep memory busy.
//!
//! Summing in a different order than the scalar loop (and with FMA's single
//! rounding) gives slightly different bits; results are checked against
//! numpy with a tolerance, and stories15M against llama2.c by tolerance and
//! by identical greedy tokens.
//!
//! Every function here requires `x.len() == n` and `w.len() == out.len() * n`
//! (checked) and handles any `n`, including sizes that are not multiples of
//! 4 or 8: those tails are where SIMD bugs live.

use std::arch::aarch64::*;

use super::kv::KvRow;

fn check(out: &[f32], x: &[f32], w: &[f32]) -> usize {
    assert_eq!(w.len(), out.len() * x.len(), "W must be out.len() x x.len()");
    x.len()
}

/// Step 1: one 4-lane accumulator per row.
pub fn gemv_one_acc(out: &mut [f32], x: &[f32], w: &[f32]) {
    let n = check(out, x, w);
    let n4 = n / 4 * 4;
    for (o, row) in out.iter_mut().zip(w.chunks_exact(n)) {
        // SAFETY: every load reads 4 floats starting at j < n4 <= n, inside
        // `row` and `x` (both length n).
        unsafe {
            let mut acc = vdupq_n_f32(0.0);
            for j in (0..n4).step_by(4) {
                acc = vfmaq_f32(acc, vld1q_f32(row.as_ptr().add(j)), vld1q_f32(x.as_ptr().add(j)));
            }
            let mut s = vaddvq_f32(acc);
            for j in n4..n {
                s += row[j] * x[j];
            }
            *o = s;
        }
    }
}

/// Dot product of one row with `x`: four accumulators over 16-float steps,
/// then one accumulator over the remaining 4-float steps, then scalar.
///
/// # Safety
/// `row` and `x` must both point to `n` readable floats.
#[inline(always)]
unsafe fn dot_row(row: *const f32, x: *const f32, n: usize) -> f32 {
    unsafe {
        let mut a = [vdupq_n_f32(0.0); 4];
        let n16 = n / 16 * 16;
        for j in (0..n16).step_by(16) {
            for (k, acc) in a.iter_mut().enumerate() {
                *acc = vfmaq_f32(*acc, vld1q_f32(row.add(j + 4 * k)), vld1q_f32(x.add(j + 4 * k)));
            }
        }
        let n4 = n / 4 * 4;
        for j in (n16..n4).step_by(4) {
            a[0] = vfmaq_f32(a[0], vld1q_f32(row.add(j)), vld1q_f32(x.add(j)));
        }
        let mut s = vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
        for j in n4..n {
            s += *row.add(j) * *x.add(j);
        }
        s
    }
}

/// [`dot_row`] with the row read through [`KvRow`] (a cached key, f32 or
/// f16): the same accumulators and order, so an f32 row gives the same
/// bits.
///
/// # Safety
/// `row` must hold `n` elements and `x` `n` floats.
#[inline(always)]
unsafe fn dot_kv<R: KvRow>(row: R, x: *const f32, n: usize) -> f32 {
    unsafe {
        let mut a = [vdupq_n_f32(0.0); 4];
        let n16 = n / 16 * 16;
        for j in (0..n16).step_by(16) {
            for (k, acc) in a.iter_mut().enumerate() {
                *acc = vfmaq_f32(*acc, row.load4(j + 4 * k), vld1q_f32(x.add(j + 4 * k)));
            }
        }
        let n4 = n / 4 * 4;
        for j in (n16..n4).step_by(4) {
            a[0] = vfmaq_f32(a[0], row.load4(j), vld1q_f32(x.add(j)));
        }
        let mut s = vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
        for j in n4..n {
            s += row.at(j) * *x.add(j);
        }
        s
    }
}

/// Step 2: four independent accumulators per row.
pub fn gemv_row_4acc(out: &mut [f32], x: &[f32], w: &[f32]) {
    let n = check(out, x, w);
    for (o, row) in out.iter_mut().zip(w.chunks_exact(n)) {
        // SAFETY: `row` and `x` both hold n floats.
        *o = unsafe { dot_row(row.as_ptr(), x.as_ptr(), n) };
    }
}

/// Step 3 (the engine's GEMV): four rows at a time, two accumulators per row.
pub fn gemv(out: &mut [f32], x: &[f32], w: &[f32]) {
    let n = check(out, x, w);
    let d = out.len();
    let d4 = d / 4 * 4;
    let (n8, n4) = (n / 8 * 8, n / 4 * 4);
    let xp = x.as_ptr();
    for i in (0..d4).step_by(4) {
        // SAFETY: rows i..i+4 exist (i + 4 <= d4 <= d), so each row pointer
        // has n floats; every vector load reads 4 floats at j + 4 <= n.
        unsafe {
            let r = [0, 1, 2, 3].map(|k| w.as_ptr().add((i + k) * n));
            let mut lo = [vdupq_n_f32(0.0); 4];
            let mut hi = [vdupq_n_f32(0.0); 4];
            for j in (0..n8).step_by(8) {
                let (x0, x1) = (vld1q_f32(xp.add(j)), vld1q_f32(xp.add(j + 4)));
                for k in 0..4 {
                    lo[k] = vfmaq_f32(lo[k], vld1q_f32(r[k].add(j)), x0);
                    hi[k] = vfmaq_f32(hi[k], vld1q_f32(r[k].add(j + 4)), x1);
                }
            }
            if n4 > n8 {
                let x0 = vld1q_f32(xp.add(n8));
                for k in 0..4 {
                    lo[k] = vfmaq_f32(lo[k], vld1q_f32(r[k].add(n8)), x0);
                }
            }
            for k in 0..4 {
                let mut s = vaddvq_f32(vaddq_f32(lo[k], hi[k]));
                for j in n4..n {
                    s += *r[k].add(j) * *xp.add(j);
                }
                out[i + k] = s;
            }
        }
    }
    for (i, o) in out.iter_mut().enumerate().skip(d4) {
        // SAFETY: row i holds n floats, x holds n floats.
        *o = unsafe { dot_row(w.as_ptr().add(i * n), xp, n) };
    }
}

/// [`gemv`] for a bf16 matrix: each load widens eight weights to f32 (a
/// zip with zeros), then the same sums in the same order. The plan's
/// `bfdot` would round x to bf16 as well, and where reading W is the cost
/// its higher rate buys nothing.
pub fn gemv_bf16(out: &mut [f32], x: &[f32], w: &[u16]) {
    let (n, d) = (x.len(), out.len());
    assert_eq!(w.len(), d * n, "W must be out.len() x x.len()");
    let d4 = d / 4 * 4;
    let (n8, n4) = (n / 8 * 8, n / 4 * 4);
    let xp = x.as_ptr();
    let wide = |b: u16| f32::from_bits((b as u32) << 16);
    for i in (0..d4).step_by(4) {
        // SAFETY: as in `gemv`: rows i..i+4 exist and hold n values each;
        // the eight-value loads start at j + 8 <= n8, the four-value one at
        // n8 + 4 <= n4.
        unsafe {
            let z = vdupq_n_u16(0);
            let r = [0, 1, 2, 3].map(|k| w.as_ptr().add((i + k) * n));
            let mut lo = [vdupq_n_f32(0.0); 4];
            let mut hi = [vdupq_n_f32(0.0); 4];
            for j in (0..n8).step_by(8) {
                let (x0, x1) = (vld1q_f32(xp.add(j)), vld1q_f32(xp.add(j + 4)));
                for k in 0..4 {
                    let b = vld1q_u16(r[k].add(j));
                    lo[k] = vfmaq_f32(lo[k], vreinterpretq_f32_u16(vzip1q_u16(z, b)), x0);
                    hi[k] = vfmaq_f32(hi[k], vreinterpretq_f32_u16(vzip2q_u16(z, b)), x1);
                }
            }
            if n4 > n8 {
                let x0 = vld1q_f32(xp.add(n8));
                for k in 0..4 {
                    let b = vcombine_u16(vld1_u16(r[k].add(n8)), vdup_n_u16(0));
                    lo[k] = vfmaq_f32(lo[k], vreinterpretq_f32_u16(vzip1q_u16(z, b)), x0);
                }
            }
            for k in 0..4 {
                let mut s = vaddvq_f32(vaddq_f32(lo[k], hi[k]));
                for j in n4..n {
                    s += wide(*r[k].add(j)) * *xp.add(j);
                }
                out[i + k] = s;
            }
        }
    }
    if d4 < d {
        let mut row = vec![0.0; n];
        for (i, o) in out.iter_mut().enumerate().skip(d4) {
            crate::weight::widen_bf16(&mut row, &w[i * n..(i + 1) * n]);
            // SAFETY: both hold n floats.
            *o = unsafe { dot_row(row.as_ptr(), xp, n) };
        }
    }
}

/// Batched product for prefill (GEMM): `out[t] = W · x[t]` for `t` tokens.
/// `x` is `[t, n]`, `out` is `[t, d]`, `W` is `[d, n]`, all row-major.
///
/// Decode multiplies W by one vector, so every weight is used once per load
/// (bandwidth-bound). With T vectors each weight can be reused T times, so
/// the work becomes compute-bound if the kernel reuses loads well. The core
/// is a 4-row × 4-token tile: per 4-float step it loads 4 weight vectors and
/// 4 token vectors (8 loads) and does 16 FMAs, one per (row, token) pair,
/// each into its own accumulator (16 registers). Rows and tokens outside
/// whole tiles fall back to the GEMV paths.
///
/// Loop order: for each block of 4 weight rows (4·n floats, a few KB to
/// ~80 KB, small enough to stay in L1/L2), sweep all token blocks, so each
/// weight row is fetched from memory once per call rather than once per
/// token.
pub fn gemm(out: &mut [f32], x: &[f32], w: &[f32], t: usize) {
    let n = x.len() / t.max(1);
    assert_eq!(x.len(), t * n, "x must be t x n");
    let d = out.len() / t.max(1);
    assert_eq!(out.len(), t * d, "out must be t x d");
    assert_eq!(w.len(), d * n, "W must be d x n");
    // SAFETY: `out` holds t·d floats and nothing else can access it.
    unsafe { gemm_rows(out.as_mut_ptr(), d, 0..d, x, w, t) }
}

/// [`gemm`] restricted to output rows `rows` (all tokens): writes
/// `out[tt·d + i]` for `i` in `rows`. Threads given disjoint row ranges
/// can run it on the same `out` at once.
///
/// # Safety
/// `out` must be valid for `t·d` floats, `x` must be `t × n` and `w`
/// `d × n` with `rows.end <= d`, and no other thread may access the
/// elements this call writes while it runs.
pub unsafe fn gemm_rows(out: *mut f32, d: usize, rows: std::ops::Range<usize>, x: &[f32], w: &[f32], t: usize) {
    let n = x.len() / t.max(1);
    assert!(rows.end <= d && w.len() == d * n);
    let (r0, k) = (rows.start, rows.len());
    let (k4, t4, n4) = (k / 4 * 4, t / 4 * 4, n / 4 * 4);
    let (wp, xp) = (w.as_ptr(), x.as_ptr());

    for i in (r0..r0 + k4).step_by(4) {
        for tt in (0..t4).step_by(4) {
            // SAFETY: rows i..i+4 < rows.end <= d and tokens tt..tt+4 <= t
            // exist; every vector load reads 4 floats at j + 4 <= n4 <= n;
            // the writes are inside out's t·d floats, in this call's rows.
            unsafe {
                let wr = [0, 1, 2, 3].map(|k| wp.add((i + k) * n));
                let xr = [0, 1, 2, 3].map(|k| xp.add((tt + k) * n));
                let mut acc = [[vdupq_n_f32(0.0); 4]; 4]; // acc[row][token]
                for j in (0..n4).step_by(4) {
                    let wv = wr.map(|p| vld1q_f32(p.add(j)));
                    let xv = xr.map(|p| vld1q_f32(p.add(j)));
                    for r in 0..4 {
                        for c in 0..4 {
                            acc[r][c] = vfmaq_f32(acc[r][c], wv[r], xv[c]);
                        }
                    }
                }
                for r in 0..4 {
                    for c in 0..4 {
                        let mut s = vaddvq_f32(acc[r][c]);
                        for j in n4..n {
                            s += *wr[r].add(j) * *xr[c].add(j);
                        }
                        *out.add((tt + c) * d + i + r) = s;
                    }
                }
            }
        }
    }
    // Tokens outside whole tiles: one GEMV each over the tiled rows (their
    // outputs are contiguous within that token's row of `out`).
    for tt in t4..t {
        // SAFETY: the k4 floats from out[tt·d + r0] are this call's rows.
        let o = unsafe { std::slice::from_raw_parts_mut(out.add(tt * d + r0), k4) };
        gemv(o, &x[tt * n..(tt + 1) * n], &w[r0 * n..(r0 + k4) * n]);
    }
    // Rows outside whole tiles: one dot product per (row, token).
    for i in r0 + k4..rows.end {
        for tt in 0..t {
            // SAFETY: row i and token tt each hold n floats; the write is in
            // this call's rows.
            unsafe { *out.add(tt * d + i) = dot_row(wp.add(i * n), xp.add(tt * n), n) };
        }
    }
}

/// Attention of one query head over positions `0..=pos`; same contract as
/// [`super::scalar::attention_head`]. It is [`attention_group`] with one
/// head, so the two give the same bits.
#[inline(never)] // keep a separate symbol so profiles attribute time per kernel
pub fn attention_head<R: KvRow>(out: &mut [f32], q: &[f32], keys: impl Fn(usize) -> R, values: impl Fn(usize) -> R, pos: usize, scores: &mut [f32]) {
    attention_group(out, q, q.len(), keys, values, pos, scores)
}

/// Positions per block in [`group_fixed`]: 32 keys of 64 floats are 8 KB,
/// so a block stays in L1 while every head of the group uses it.
const POS_BLOCK: usize = 32;

/// [`attention_group`] for head size `4·V`, with the vectors of one head
/// in registers: the query while its scores are computed (four positions at
/// a time, two accumulators each, the four sums reduced together by two
/// pairwise adds), and the output while the values are summed (each
/// multiply-add then loads only the value). Positions go in blocks of
/// [`POS_BLOCK`], heads inside a block.
///
/// # Safety
/// `q` and `out` must hold g·4V floats, `scores` g·(pos + 1), and every
/// `keys(t)` / `values(t)` 4V floats (checked by the caller).
#[inline(always)]
unsafe fn group_fixed<R: KvRow, const V: usize>(
    out: &mut [f32],
    q: &[f32],
    keys: &impl Fn(usize) -> R,
    values: &impl Fn(usize) -> R,
    n: usize,
    scores: &mut [f32],
    ms: Option<&mut [f32]>,
) {
    let (hs, g) = (4 * V, q.len() / (4 * V));
    let scale = 1.0 / (hs as f32).sqrt();
    // SAFETY (whole body): every pointer below indexes q / out (g·hs
    // floats), a key or value row (hs floats) or scores (g·n floats) within
    // the bounds the caller guarantees.
    unsafe {
        let load = |p: *const f32| -> [float32x4_t; V] { std::array::from_fn(|j| vld1q_f32(p.add(4 * j))) };
        // Prefetch (`KvRow::prefetch`): the first block's keys now; in each
        // block the next block's keys, and this block's values for the
        // weighted sum after the softmax, so both arrive while scores are
        // computed.
        (0..POS_BLOCK.min(n)).for_each(|t| keys(t).prefetch());
        for tb in (0..n).step_by(POS_BLOCK) {
            let te = (tb + POS_BLOCK).min(n);
            (te..(te + POS_BLOCK).min(n)).for_each(|t| keys(t).prefetch());
            (tb..te).for_each(|t| values(t).prefetch());
            for h in 0..g {
                let qv = load(q.as_ptr().add(h * hs));
                let sh = scores.as_mut_ptr().add(h * n);
                let mut t = tb;
                while t + 4 <= te {
                    let mut acc = [[vdupq_n_f32(0.0); 2]; 4];
                    for (p, a) in acc.iter_mut().enumerate() {
                        let k = keys(t + p);
                        for j in 0..V {
                            a[j % 2] = vfmaq_f32(a[j % 2], k.load4(4 * j), qv[j]);
                        }
                    }
                    let s = acc.map(|a| vaddq_f32(a[0], a[1]));
                    let r = vpaddq_f32(vpaddq_f32(s[0], s[1]), vpaddq_f32(s[2], s[3]));
                    vst1q_f32(sh.add(t), vmulq_n_f32(r, scale));
                    t += 4;
                }
                for t in t..te {
                    let k = keys(t);
                    let mut a = [vdupq_n_f32(0.0); 2];
                    for j in 0..V {
                        a[j % 2] = vfmaq_f32(a[j % 2], k.load4(4 * j), qv[j]);
                    }
                    *sh.add(t) = vaddvq_f32(vaddq_f32(a[0], a[1])) * scale;
                }
            }
        }
        match ms {
            None => scores[..g * n].chunks_exact_mut(n).for_each(softmax),
            // A part: weights e^(s − max) left unnormalised; each head's max
            // and their sum go to ms for the merge.
            Some(ms) => {
                for (s, m) in scores[..g * n].chunks_exact_mut(n).zip(ms.as_chunks_mut::<2>().0) {
                    (m[0], m[1]) = exp_shift(s);
                }
            }
        }
        for tb in (0..n).step_by(POS_BLOCK) {
            let te = (tb + POS_BLOCK).min(n);
            for h in 0..g {
                let op = out.as_mut_ptr().add(h * hs);
                let mut o = if tb == 0 { [vdupq_n_f32(0.0); V] } else { load(op) };
                for t in tb..te {
                    let (a, v) = (*scores.get_unchecked(h * n + t), values(t));
                    for (j, oj) in o.iter_mut().enumerate() {
                        *oj = vfmaq_n_f32(*oj, v.load4(4 * j), a);
                    }
                }
                for (j, oj) in o.iter().enumerate() {
                    vst1q_f32(op.add(4 * j), *oj);
                }
            }
        }
    }
}

/// [`group_fixed`] for head size 128 (LFM3), the same arithmetic in the
/// same order for every output element, so the two give the same bits. At
/// 128 floats a head's query or output is 32 vectors, every NEON register,
/// and holding it as `group_fixed` does made the compiler spill inside the
/// inner loops. Here the query is read from L1 as it is used, and heads go
/// in pairs: the scores of 2 heads at 4 positions are 16 accumulators, and
/// each key vector (widened once, if f16) serves both heads. The weighted
/// sum goes over 4 vectors of the output at a time for 4 heads (16
/// accumulators), each value vector loaded once for the 4.
///
/// # Safety
/// As [`group_fixed`] with V = 32.
#[inline(always)]
unsafe fn group_128<R: KvRow>(
    out: &mut [f32],
    q: &[f32],
    keys: &impl Fn(usize) -> R,
    values: &impl Fn(usize) -> R,
    n: usize,
    scores: &mut [f32],
    ms: Option<&mut [f32]>,
) {
    const HS: usize = 128;
    const V: usize = 32;
    let g = q.len() / HS;
    let scale = 1.0 / (HS as f32).sqrt();
    // SAFETY (whole body): every pointer below indexes q / out (g·128
    // floats), a key or value row (128 floats) or scores (g·n floats)
    // within the bounds the caller guarantees.
    unsafe {
        let (qp, sp) = (q.as_ptr(), scores.as_mut_ptr());
        // Scores of heads h0..h0 + H at positions t..t + 4: per head and
        // position two accumulators over j even / odd, as in group_fixed.
        let four = |h0: usize, t: usize, sh: [*mut f32; 2], hn: usize| {
            let k = [0, 1, 2, 3].map(|p| keys(t + p));
            let mut acc = [[[vdupq_n_f32(0.0); 2]; 4]; 2];
            for j in 0..V {
                let kv = k.map(|k| k.load4(4 * j));
                for h in 0..hn {
                    let qj = vld1q_f32(qp.add((h0 + h) * HS + 4 * j));
                    for p in 0..4 {
                        acc[h][p][j % 2] = vfmaq_f32(acc[h][p][j % 2], kv[p], qj);
                    }
                }
            }
            for h in 0..hn {
                let s = acc[h].map(|a| vaddq_f32(a[0], a[1]));
                let r = vpaddq_f32(vpaddq_f32(s[0], s[1]), vpaddq_f32(s[2], s[3]));
                vst1q_f32(sh[h].add(t), vmulq_n_f32(r, scale));
            }
        };
        let one = |h: usize, t: usize| {
            let k = keys(t);
            let mut a = [vdupq_n_f32(0.0); 2];
            for j in 0..V {
                a[j % 2] = vfmaq_f32(a[j % 2], k.load4(4 * j), vld1q_f32(qp.add(h * HS + 4 * j)));
            }
            *sp.add(h * n + t) = vaddvq_f32(vaddq_f32(a[0], a[1])) * scale;
        };
        (0..POS_BLOCK.min(n)).for_each(|t| keys(t).prefetch());
        for tb in (0..n).step_by(POS_BLOCK) {
            let te = (tb + POS_BLOCK).min(n);
            (te..(te + POS_BLOCK).min(n)).for_each(|t| keys(t).prefetch());
            (tb..te).for_each(|t| values(t).prefetch());
            for h0 in (0..g).step_by(2) {
                let hn = (g - h0).min(2);
                let sh = [sp.add(h0 * n), sp.add((h0 + hn - 1) * n)];
                let mut t = tb;
                while t + 4 <= te {
                    four(h0, t, sh, hn);
                    t += 4;
                }
                for t in t..te {
                    (h0..h0 + hn).for_each(|h| one(h, t));
                }
            }
        }
        match ms {
            None => scores[..g * n].chunks_exact_mut(n).for_each(softmax),
            Some(ms) => {
                for (s, m) in scores[..g * n].chunks_exact_mut(n).zip(ms.as_chunks_mut::<2>().0) {
                    (m[0], m[1]) = exp_shift(s);
                }
            }
        }
        let sp = scores.as_ptr();
        let op = out.as_mut_ptr();
        for tb in (0..n).step_by(POS_BLOCK) {
            let te = (tb + POS_BLOCK).min(n);
            for h0 in (0..g).step_by(4) {
                let hn = (g - h0).min(4);
                for j0 in (0..V).step_by(4) {
                    let at = |h: usize, j: usize| op.add((h0 + h) * HS + 4 * (j0 + j));
                    let mut o = [[vdupq_n_f32(0.0); 4]; 4];
                    if tb > 0 {
                        for (h, oh) in o.iter_mut().enumerate().take(hn) {
                            for (j, oj) in oh.iter_mut().enumerate() {
                                *oj = vld1q_f32(at(h, j));
                            }
                        }
                    }
                    for t in tb..te {
                        let v = values(t);
                        let vv = [0, 1, 2, 3].map(|j| v.load4(4 * (j0 + j)));
                        for (h, oh) in o.iter_mut().enumerate().take(hn) {
                            let a = *sp.add((h0 + h) * n + t);
                            for (oj, &vj) in oh.iter_mut().zip(&vv) {
                                *oj = vfmaq_n_f32(*oj, vj, a);
                            }
                        }
                    }
                    for (h, oh) in o.iter().enumerate().take(hn) {
                        for (j, oj) in oh.iter().enumerate() {
                            vst1q_f32(at(h, j), *oj);
                        }
                    }
                }
            }
        }
    }
}

/// `row`, after checking it holds `hs` floats.
#[inline(always)]
fn checked<R: KvRow>(row: R, hs: usize) -> R {
    assert_eq!(row.len(), hs);
    row
}

/// [`attention_head`] for the `g` query heads that read the same keys and
/// values (grouped-query attention: Qwen2.5-0.5B has 7 per K/V head). `q`
/// and `out` hold the g heads one after another (g·hs floats), `scores`
/// at least g·(pos + 1). Each key and value row is loaded once and used by
/// all g heads while it sits in L1, instead of being read again from L2
/// for every head. Head sizes 64 and 48 take [`group_fixed`], 128
/// [`group_128`]; others a general loop of [`dot_row`]s. A head's result
/// does not depend on the other heads of its group, so it matches
/// [`attention_head`] bit for bit.
#[inline(never)] // keep a separate symbol so profiles attribute time per kernel
pub fn attention_group<R: KvRow>(
    out: &mut [f32],
    q: &[f32],
    hs: usize,
    keys: impl Fn(usize) -> R,
    values: impl Fn(usize) -> R,
    pos: usize,
    scores: &mut [f32],
) {
    let g = q.len() / hs;
    assert!(g * hs == q.len() && out.len() == q.len());
    let n = pos + 1;
    assert!(scores.len() >= g * n);
    if hs == 64 || hs == 48 || hs == 128 {
        let (k, v) = (|t: usize| checked(keys(t), hs), |t: usize| checked(values(t), hs));
        // SAFETY: lengths checked above and in `checked`.
        unsafe {
            if hs == 64 {
                group_fixed::<R, 16>(out, q, &k, &v, n, scores, None)
            } else if hs == 48 {
                group_fixed::<R, 12>(out, q, &k, &v, n, scores, None)
            } else {
                group_128::<R>(out, q, &k, &v, n, scores, None)
            }
        }
        return;
    }
    let scores = &mut scores[..g * n];
    let scale = 1.0 / (hs as f32).sqrt();
    for t in 0..n {
        let k = keys(t);
        assert_eq!(k.len(), hs);
        for h in 0..g {
            // SAFETY: k holds hs floats (checked) and q holds g·hs, so head
            // h's query q[h·hs..(h+1)·hs] is in bounds.
            scores[h * n + t] = unsafe { dot_kv(k, q.as_ptr().add(h * hs), hs) } * scale;
        }
    }
    for s in scores.chunks_exact_mut(n) {
        softmax(s);
    }
    out.fill(0.0);
    let hs4 = hs / 4 * 4;
    for t in 0..n {
        let v = values(t);
        assert_eq!(v.len(), hs);
        for (h, oh) in out.chunks_exact_mut(hs).enumerate() {
            let a = scores[h * n + t];
            let op = oh.as_mut_ptr();
            // SAFETY: oh and v hold hs floats (checked); vector accesses
            // stay below hs4 <= hs.
            unsafe {
                let av = vdupq_n_f32(a);
                for j in (0..hs4).step_by(4) {
                    vst1q_f32(op.add(j), vfmaq_f32(vld1q_f32(op.add(j)), av, v.load4(j)));
                }
            }
            for j in hs4..hs {
                oh[j] += a * v.at(j);
            }
        }
    }
}

/// One part of [`attention_group`] (flash-decoding): the `n` positions
/// `keys(0..n)` / `values(0..n)` (a chunk of the context), with the weights
/// left unnormalised: `part` gets Σ e^(s − m)·v per head (g·hs floats),
/// then each head's (m, Σ e^(s − m)) (2g floats), m the head's largest score
/// in the chunk. Parts are merged by [`merge_parts`]. Head sizes 64, 48
/// and 128 only.
pub fn attention_group_part<R: KvRow>(
    part: &mut [f32],
    q: &[f32],
    hs: usize,
    keys: impl Fn(usize) -> R,
    values: impl Fn(usize) -> R,
    n: usize,
    scores: &mut [f32],
) {
    let g = q.len() / hs;
    assert!(g * hs == q.len() && part.len() == q.len() + 2 * g && scores.len() >= g * n);
    let (acc, ms) = part.split_at_mut(q.len());
    if hs != 64 && hs != 48 && hs != 128 {
        // The general head size (Gemma 4's 256 and 512): the same scores,
        // shifted exponentials and mergeable part as the fast paths.
        let scale = 1.0 / (hs as f32).sqrt();
        let scores = &mut scores[..g * n];
        for t in 0..n {
            let k = keys(t);
            assert_eq!(k.len(), hs);
            for h in 0..g {
                // SAFETY: k holds hs floats and q holds g·hs.
                scores[h * n + t] = unsafe { dot_kv(k, q.as_ptr().add(h * hs), hs) } * scale;
            }
        }
        let hs4 = hs / 4 * 4;
        acc.fill(0.0);
        for h in 0..g {
            let s = &mut scores[h * n..(h + 1) * n];
            let (m, sum) = exp_shift(s);
            ms[2 * h] = m;
            ms[2 * h + 1] = sum;
            let oh = &mut acc[h * hs..(h + 1) * hs];
            for t in 0..n {
                let v = values(t);
                assert_eq!(v.len(), hs);
                let a = s[t];
                let op = oh.as_mut_ptr();
                // SAFETY: oh and v hold hs floats; hs4 <= hs.
                unsafe {
                    let av = vdupq_n_f32(a);
                    for j in (0..hs4).step_by(4) {
                        vst1q_f32(op.add(j), vfmaq_f32(vld1q_f32(op.add(j)), av, v.load4(j)));
                    }
                }
                for j in hs4..hs {
                    oh[j] += a * v.at(j);
                }
            }
        }
        return;
    }
    let (k, v) = (|t: usize| checked(keys(t), hs), |t: usize| checked(values(t), hs));
    // SAFETY: lengths checked above and in `checked`.
    unsafe {
        if hs == 64 {
            group_fixed::<R, 16>(acc, q, &k, &v, n, scores, Some(ms))
        } else if hs == 48 {
            group_fixed::<R, 12>(acc, q, &k, &v, n, scores, Some(ms))
        } else {
            group_128::<R>(acc, q, &k, &v, n, scores, Some(ms))
        }
    }
}

/// Merges parts of one head ([`attention_group_part`], in context order):
/// with M the largest of their maxima, `out = Σ e^(m_i − M)·acc_i /
/// Σ e^(m_i − M)·s_i`, which is the softmax-weighted sum over all of them.
pub fn merge_parts(out: &mut [f32], parts: &[(&[f32], f32, f32)]) {
    merge_parts_with(out, parts.len(), |i| parts[i]);
}

/// [`merge_parts`] with part `i` given by `part(i)`, so a caller merges
/// straight from its buffer of parts with no list to allocate (decode does
/// this for every head of every layer). Each weight e^(m_i − M) is
/// computed where it is used, the same value both times, so the result is
/// [`merge_parts`]'s bit for bit.
#[inline(always)]
pub fn merge_parts_with<'a>(out: &mut [f32], n: usize, part: impl Fn(usize) -> (&'a [f32], f32, f32)) {
    let big = (0..n).map(|i| part(i).1).fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = (0..n)
        .map(|i| {
            let (_, m, s) = part(i);
            s * (m - big).exp()
        })
        .sum();
    out.fill(0.0);
    for i in 0..n {
        let (a, m, _) = part(i);
        let w = (m - big).exp();
        for (o, &a) in out.iter_mut().zip(a) {
            *o += w * a;
        }
    }
    let inv = 1.0 / sum;
    out.iter_mut().for_each(|o| *o *= inv);
}

/// [`softmax`] without the division: `x` becomes e^(x − max); returns
/// (max, Σ e^(x − max)).
fn exp_shift(x: &mut [f32]) -> (f32, f32) {
    let n4 = x.len() / 4 * 4;
    // SAFETY: vector accesses stay below n4 <= x.len().
    unsafe {
        let p = x.as_mut_ptr();
        let mut m = vdupq_n_f32(f32::NEG_INFINITY);
        for i in (0..n4).step_by(4) {
            m = vmaxq_f32(m, vld1q_f32(p.add(i)));
        }
        let max = x[n4..].iter().copied().fold(vmaxvq_f32(m), f32::max);
        let (mv, mut sum) = (vdupq_n_f32(max), vdupq_n_f32(0.0));
        for i in (0..n4).step_by(4) {
            let e = exp_neg(vsubq_f32(vld1q_f32(p.add(i)), mv));
            vst1q_f32(p.add(i), e);
            sum = vaddq_f32(sum, e);
        }
        let mut t = [f32::NEG_INFINITY; 4];
        t[..x.len() - n4].copy_from_slice(&x[n4..]);
        let e = exp_neg(vsubq_f32(vld1q_f32(t.as_ptr()), mv));
        vst1q_f32(t.as_mut_ptr(), e);
        let k = x.len() - n4;
        x[n4..].copy_from_slice(&t[..k]);
        (max, vaddvq_f32(vaddq_f32(sum, e)))
    }
}

/// `e^x` on four lanes, for `x <= 0`. Writes `x = n·ln2 + r` with
/// `|r| <= ln2/2`, takes `e^r` from a degree-5 polynomial (the coefficients
/// of ARM's optimized-routines `v_expf`) and multiplies by `2^n`, built
/// directly in the exponent bits. Max relative error 1.9e-7 on [-87, 0]
/// (numpy, against float64 `exp`; numpy's own float32 `exp`: 2.0e-7).
/// Below -87, where `e^x` leaves f32's normal range, the result is 0.
#[inline(always)]
fn exp_neg(x: float32x4_t) -> float32x4_t {
    let c = f32::from_bits;
    let (inv_ln2, ln2_hi, ln2_lo) = (c(0x3fb8_aa3b), c(0x3f31_7200), c(0x35bf_be8e));
    let (c0, c1, c2, c3, c4) = (c(0x3c07_2010), c(0x3d2b_9f17), c(0x3e2a_af33), c(0x3eff_fedb), c(0x3f7f_fff6));
    // SAFETY: register-only NEON ops.
    unsafe {
        let n = vrndnq_f32(vmulq_n_f32(x, inv_ln2));
        let r = vfmaq_n_f32(vfmaq_n_f32(x, n, -ln2_hi), n, -ln2_lo);
        // 2^n: n + 127 in the exponent field (n >= -126 for x >= -87).
        let scale = vreinterpretq_f32_s32(vaddq_s32(vshlq_n_s32::<23>(vcvtq_s32_f32(n)), vdupq_n_s32(0x3f80_0000)));
        // e^r - 1 = c4·r + c3·r² + c2·r³ + c1·r⁴ + c0·r⁵, as two halves.
        let r2 = vmulq_f32(r, r);
        let hi = vfmaq_f32(vfmaq_n_f32(vdupq_n_f32(c3), r, c2), vfmaq_n_f32(vdupq_n_f32(c1), r, c0), r2);
        let poly = vfmaq_f32(vmulq_n_f32(r, c4), hi, r2);
        let y = vfmaq_f32(scale, poly, scale);
        vbslq_f32(vcltq_f32(x, vdupq_n_f32(-87.0)), vdupq_n_f32(0.0), y)
    }
}

/// SwiGLU in place, four lanes at a time (see [`super::scalar::swiglu`]).
/// `sigmoid(v)` uses only `e^(−|v|)`, which [`exp_neg`] covers: it is
/// `1 / (1 + e)` for `v >= 0` and `e / (1 + e)` for `v < 0`. The last 0–3
/// values go through the scalar version.
#[inline(never)] // keep a separate symbol so profiles attribute time per kernel
pub fn swiglu(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    let n4 = gate.len() / 4 * 4;
    // SAFETY: vector accesses stay below n4 <= both lengths.
    unsafe {
        let (g, u) = (gate.as_mut_ptr(), up.as_ptr());
        let one = vdupq_n_f32(1.0);
        for i in (0..n4).step_by(4) {
            let v = vld1q_f32(g.add(i));
            let e = exp_neg(vnegq_f32(vabsq_f32(v)));
            let num = vbslq_f32(vcgeq_f32(v, vdupq_n_f32(0.0)), one, e);
            let sig = vdivq_f32(num, vaddq_f32(one, e));
            vst1q_f32(g.add(i), vmulq_f32(vmulq_f32(v, sig), vld1q_f32(u.add(i))));
        }
    }
    super::scalar::swiglu(&mut gate[n4..], &up[n4..]);
}

/// [`super::conv4_silu`], `sigmoid` as in [`swiglu`]. The last 0–3 channels
/// go through a padded vector.
#[inline(never)] // keep a separate symbol so profiles attribute time per kernel
pub fn conv4_silu(out: &mut [f32], u: [&[f32]; 4], w: [&[f32]; 4]) {
    assert!(u.iter().chain(&w).all(|s| s.len() == out.len()));
    let silu = |v: float32x4_t| {
        // SAFETY: register-only NEON ops.
        unsafe {
            let one = vdupq_n_f32(1.0);
            let e = exp_neg(vnegq_f32(vabsq_f32(v)));
            let num = vbslq_f32(vcgeq_f32(v, vdupq_n_f32(0.0)), one, e);
            vmulq_f32(v, vdivq_f32(num, vaddq_f32(one, e)))
        }
    };
    let n4 = out.len() / 4 * 4;
    for i in (0..n4).step_by(4) {
        // SAFETY: i + 4 <= n4, at most the length of every slice.
        unsafe {
            let at = |s: &[f32]| vld1q_f32(s.as_ptr().add(i));
            let mut v = vmulq_f32(at(u[0]), at(w[0]));
            v = vfmaq_f32(v, at(u[1]), at(w[1]));
            v = vfmaq_f32(v, at(u[2]), at(w[2]));
            v = vfmaq_f32(v, at(u[3]), at(w[3]));
            vst1q_f32(out.as_mut_ptr().add(i), silu(v));
        }
    }
    if n4 < out.len() {
        let mut v = [0f32; 4];
        for (i, v) in (n4..out.len()).zip(&mut v) {
            *v = (0..4).map(|j| u[j][i] * w[j][i]).sum();
        }
        // SAFETY: four floats each way.
        unsafe { vst1q_f32(v.as_mut_ptr(), silu(vld1q_f32(v.as_ptr()))) };
        let n = out.len() - n4;
        out[n4..].copy_from_slice(&v[..n]);
    }
}

/// RMSNorm's factor, `1 / √(mean(x²) + eps)` (see [`super::rmsnorm`]),
/// with the squares summed in four accumulators of four lanes.
#[inline(never)] // keep a separate symbol so profiles attribute time per kernel
pub fn rms_scale(x: &[f32], eps: f32) -> f32 {
    let n16 = x.len() / 16 * 16;
    // SAFETY: vector accesses stay below n16 <= x.len().
    let mut ss = unsafe {
        let p = x.as_ptr();
        let mut s = [vdupq_n_f32(0.0); 4];
        for i in (0..n16).step_by(16) {
            for (j, s) in s.iter_mut().enumerate() {
                let v = vld1q_f32(p.add(i + 4 * j));
                *s = vfmaq_f32(*s, v, v);
            }
        }
        vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])))
    };
    for &v in &x[n16..] {
        ss += v * v;
    }
    1.0 / (ss / x.len() as f32 + eps).sqrt()
}

/// GELU (tanh approximation) times `up`, four lanes at a time (see
/// [`super::gelu_tanh`]). `0.5 (1 + tanh(z)) = sigmoid(2z)`, so this is
/// `x · sigmoid(2z) · u` with `sigmoid` as in [`swiglu`]. The last 0–3
/// values go through the scalar version.
#[inline(never)] // keep a separate symbol so profiles attribute time per kernel
pub fn gelu_tanh(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    let n4 = gate.len() / 4 * 4;
    const C2: f32 = 2.0 * 0.797_884_6; // 2 √(2/π)
    // SAFETY: vector accesses stay below n4 <= both lengths.
    unsafe {
        let (g, u) = (gate.as_mut_ptr(), up.as_ptr());
        let one = vdupq_n_f32(1.0);
        for i in (0..n4).step_by(4) {
            let x = vld1q_f32(g.add(i));
            let z = vmulq_n_f32(vmulq_f32(x, vfmaq_n_f32(one, vmulq_f32(x, x), 0.044715)), C2);
            let e = exp_neg(vnegq_f32(vabsq_f32(z)));
            let num = vbslq_f32(vcgeq_f32(z, vdupq_n_f32(0.0)), one, e);
            let sig = vdivq_f32(num, vaddq_f32(one, e));
            vst1q_f32(g.add(i), vmulq_f32(vmulq_f32(x, sig), vld1q_f32(u.add(i))));
        }
    }
    super::scalar::gelu_tanh(&mut gate[n4..], &up[n4..]);
}

/// `x = cap · tanh(x / cap)` in place, four lanes at a time (see
/// [`super::softcap`]): `tanh(v) = sign(v) (1 − e) / (1 + e)` with
/// `e = e^(−2|v|)` from [`exp_neg`]. The last 0–3 values go through the
/// scalar version.
#[inline(never)]
pub fn softcap(x: &mut [f32], cap: f32) {
    let n4 = x.len() / 4 * 4;
    // SAFETY: vector accesses stay below n4 <= x.len().
    unsafe {
        let p = x.as_mut_ptr();
        let one = vdupq_n_f32(1.0);
        for i in (0..n4).step_by(4) {
            let v = vld1q_f32(p.add(i));
            let e = exp_neg(vmulq_n_f32(vabsq_f32(v), -2.0 / cap));
            let t = vdivq_f32(vsubq_f32(one, e), vaddq_f32(one, e));
            // sign(v) · t: copy v's sign bit onto t (t >= 0).
            let signed = vbslq_f32(vdupq_n_u32(0x8000_0000), v, t);
            vst1q_f32(p.add(i), vmulq_n_f32(signed, cap));
        }
    }
    super::scalar::softcap(&mut x[n4..], cap);
}

/// Softmax in place, four lanes at a time: max, then `e^(x - max)` with
/// [`exp_neg`] and their sum, then a division by the sum. The last 0-3
/// values go through the same vector code, padded with -inf (whose `e^x` is
/// 0, so the sum is unchanged).
pub fn softmax(x: &mut [f32]) {
    let n4 = x.len() / 4 * 4;
    let tail = |x: &[f32]| {
        let mut t = [f32::NEG_INFINITY; 4];
        t[..x.len() - n4].copy_from_slice(&x[n4..]);
        t
    };
    // SAFETY: vector accesses stay below n4 <= x.len(); the tail goes
    // through a local 4-float array.
    unsafe {
        let p = x.as_mut_ptr();
        let mut m = vld1q_f32(tail(x).as_ptr());
        for i in (0..n4).step_by(4) {
            m = vmaxq_f32(m, vld1q_f32(p.add(i)));
        }
        let max = vdupq_n_f32(vmaxvq_f32(m));
        let mut sum = vdupq_n_f32(0.0);
        for i in (0..n4).step_by(4) {
            let e = exp_neg(vsubq_f32(vld1q_f32(p.add(i)), max));
            vst1q_f32(p.add(i), e);
            sum = vaddq_f32(sum, e);
        }
        let mut t = tail(x);
        let e = exp_neg(vsubq_f32(vld1q_f32(t.as_ptr()), max));
        sum = vaddq_f32(sum, e);
        let sum = vdupq_n_f32(vaddvq_f32(sum));
        for i in (0..n4).step_by(4) {
            vst1q_f32(p.add(i), vdivq_f32(vld1q_f32(p.add(i)), sum));
        }
        vst1q_f32(t.as_mut_ptr(), vdivq_f32(e, sum));
        let k = x.len() - n4;
        x[n4..].copy_from_slice(&t[..k]);
    }
}
