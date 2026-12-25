//! The recurrence of a Gated DeltaProduct layer (Dory2): three gated
//! delta-rule updates a token, then one read. For one head, with `S` of
//! `[k_dim, v_dim]`:
//!
//! ```text
//! S ← decay · S
//! for j in 0..3:  S ← S + k_j d_jᵀ,   d_j = β_j (v_j − Sᵀk_j)
//! out = Sᵀq
//! ```
//!
//! Update `j` changes what the state recalls for a later key only by
//! `(k_j · k) d_j`, so all four recalls are read from the state as the last
//! token left it, `r = Sᵀk`, and corrected with the dot products of the keys:
//!
//! ```text
//! d_0 = β_0 (v_0 − decay r_0)
//! d_1 = β_1 (v_1 − decay r_1 − (k_0·k_1) d_0)
//! d_2 = β_2 (v_2 − decay r_2 − (k_0·k_2) d_0 − (k_1·k_2) d_1)
//! out = decay r_q + Σ_j (k_j·q) d_j
//! ```
//!
//! The three updates are then one walk of the state, which also reads the
//! next token's recalls: one walk a token and one more a pass, not four.

/// Updates a token.
pub const UPDATES: usize = 3;

/// Columns of the state a walk covers: few enough to stay in registers.
const W: usize = 8;

/// One token's input to one head. The keys and `q` are already on the unit
/// sphere (`q` scaled as the model does).
pub struct Token<'a> {
    pub q: &'a [f32],
    pub k: [&'a [f32]; UPDATES],
    pub v: [&'a [f32]; UPDATES],
    pub beta: [f32; UPDATES],
    pub decay: f32,
    /// [`dots`] of `q` and `k`.
    pub dots: [f32; 6],
}

/// `k_0·k_1, k_0·k_2, k_1·k_2, k_0·q, k_1·q, k_2·q`: the same for all the
/// heads that share the keys.
pub fn dots(q: &[f32], k: [&[f32]; UPDATES]) -> [f32; 6] {
    [(k[0], k[1]), (k[0], k[2]), (k[1], k[2]), (k[0], q), (k[1], q), (k[2], q)].map(|(a, b)| dot(a, b))
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = [0f32; 4];
    for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for l in 0..4 {
            sum[l] += a[l] * b[l];
        }
    }
    sum.iter().sum()
}

/// Runs `t` tokens through one head's state, `[k_dim, v_dim]` row-major:
/// `token(i)` is token `i`'s input, and `out(i, at, x)` takes its output's
/// values from `at`.
pub fn delta_product<'a>(state: &mut [f32], v_dim: usize, t: usize, token: impl Fn(usize) -> Token<'a>, mut out: impl FnMut(usize, usize, &[f32; W])) {
    assert!(v_dim.is_multiple_of(W) && state.len().is_multiple_of(v_dim * 4));
    let k_dim = state.len() / v_dim;
    for at in (0..if t == 0 { 0 } else { v_dim }).step_by(W) {
        let mut x = token(0);
        let mut d = [[0f32; W]; UPDATES];
        let mut r = walk::<false, true>(state, v_dim, at, &x, &d, &x);
        for i in 0..t {
            assert!(x.v.iter().all(|v| v.len() == v_dim) && x.q.len() == k_dim);
            let [k01, k02, k12, q0, q1, q2] = x.dots;
            let mut o = [0f32; W];
            for l in 0..W {
                let e = |j: usize| x.v[j][at + l] - x.decay * r[j][l];
                let d0 = x.beta[0] * e(0);
                let d1 = x.beta[1] * (e(1) - k01 * d0);
                let d2 = x.beta[2] * (e(2) - k02 * d0 - k12 * d1);
                o[l] = x.decay * r[UPDATES][l] + q0 * d0 + q1 * d1 + q2 * d2;
                (d[0][l], d[1][l], d[2][l]) = (d0, d1, d2);
            }
            out(i, at, &o);
            if i + 1 < t {
                let next = token(i + 1);
                r = walk::<true, true>(state, v_dim, at, &x, &d, &next);
                x = next;
            } else {
                walk::<true, false>(state, v_dim, at, &x, &d, &x);
            }
        }
    }
}

/// One walk over `W` columns of the state from `at`: applies `x`'s decay and
/// its updates `d` (`WRITE`), and returns what the state then recalls for
/// `next`'s three keys and `q` (`READ`).
#[inline(never)] // keep a separate symbol so profiles attribute time per kernel
fn walk<const WRITE: bool, const READ: bool>(
    state: &mut [f32],
    v_dim: usize,
    at: usize,
    x: &Token,
    d: &[[f32; W]; UPDATES],
    next: &Token,
) -> [[f32; W]; UPDATES + 1] {
    let n = state.len() / v_dim;
    let k = x.k;
    let to = [next.k[0], next.k[1], next.k[2], next.q];
    assert!(at + W <= v_dim && n.is_multiple_of(4) && k.iter().chain(&to).all(|k| k.len() == n));
    let mut r = [[0f32; W]; UPDATES + 1];
    #[cfg(target_arch = "aarch64")]
    // SAFETY: row i < n of the state holds the `W` columns from `at`, the
    // keys and `q` have n values (checked above), and i goes by whole fours.
    unsafe {
        use std::arch::aarch64::*;
        let load = |v: &[f32; W]| [vld1q_f32(v.as_ptr()), vld1q_f32(v.as_ptr().add(4))];
        let (d0, d1, d2) = (load(&d[0]), load(&d[1]), load(&d[2]));
        let zero = [vdupq_n_f32(0.0); 2];
        let (mut r0, mut r1, mut r2, mut r3) = (zero, zero, zero, zero);
        let p = state.as_mut_ptr().add(at);
        for i in (0..n).step_by(4) {
            let (k0, k1, k2) = (vld1q_f32(k[0].as_ptr().add(i)), vld1q_f32(k[1].as_ptr().add(i)), vld1q_f32(k[2].as_ptr().add(i)));
            let (n0, n1) = (vld1q_f32(to[0].as_ptr().add(i)), vld1q_f32(to[1].as_ptr().add(i)));
            let (n2, n3) = (vld1q_f32(to[2].as_ptr().add(i)), vld1q_f32(to[3].as_ptr().add(i)));
            macro_rules! half {
                ($row:literal, $h:literal) => {
                    let p = p.add((i + $row) * v_dim + $h * 4);
                    let mut s = vld1q_f32(p);
                    if WRITE {
                        s = vmulq_n_f32(s, x.decay);
                        s = vfmaq_laneq_f32::<$row>(s, d0[$h], k0);
                        s = vfmaq_laneq_f32::<$row>(s, d1[$h], k1);
                        s = vfmaq_laneq_f32::<$row>(s, d2[$h], k2);
                        vst1q_f32(p, s);
                    }
                    if READ {
                        r0[$h] = vfmaq_laneq_f32::<$row>(r0[$h], s, n0);
                        r1[$h] = vfmaq_laneq_f32::<$row>(r1[$h], s, n1);
                        r2[$h] = vfmaq_laneq_f32::<$row>(r2[$h], s, n2);
                        r3[$h] = vfmaq_laneq_f32::<$row>(r3[$h], s, n3);
                    }
                };
            }
            half!(0, 0);
            half!(0, 1);
            half!(1, 0);
            half!(1, 1);
            half!(2, 0);
            half!(2, 1);
            half!(3, 0);
            half!(3, 1);
        }
        for (r, v) in r.iter_mut().zip([r0, r1, r2, r3]) {
            vst1q_f32(r.as_mut_ptr(), v[0]);
            vst1q_f32(r.as_mut_ptr().add(4), v[1]);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (i, row) in state.chunks_exact_mut(v_dim).enumerate() {
        for (l, s) in row[at..at + W].iter_mut().enumerate() {
            if WRITE {
                *s = *s * x.decay + k[0][i] * d[0][l] + k[1][i] * d[1][l] + k[2][i] * d[2][l];
            }
            if READ {
                r.iter_mut().zip(&to).for_each(|(r, n)| r[l] += *s * n[i]);
            }
        }
    }
    r
}
