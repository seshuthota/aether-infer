//! A matrix stored by column, for products with a mostly-zero vector:
//! `y = W x` reads only the columns whose `x` is not zero.
//!
//! Squared-ReLU MLPs make such vectors: about one value in nine of Dory2's
//! is not zero (plans/dory2.md), and its `ffn_down` matrices are over a
//! quarter of the bytes a token reads.
//!
//! The weights are int8 with one f32 scale per row and run of 256 columns,
//! rounded from the file's values: finer than the 4 and 6 bits those came
//! from, and without their sub-block scales, whose application to every row
//! costs more than the products of the two or three nonzero columns of a
//! sub-block. The rows are cut into tiles of 128, the unit of work of a
//! thread; in a tile a column is two whole cache lines.

use std::any::Any;
use std::sync::Arc;

use crate::pool::{SharedOut, ThreadPool, par_chunks_mut};
use crate::weight::{Kept, Store};

const TILE: usize = 128;
const RUN: usize = 256;
/// Vectors multiplied together.
const BLOCK: usize = 256;

/// A cache line, so that columns start on one.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([i8; 64]);

const LINES: usize = TILE / 64;

pub struct Columns {
    rows: usize,
    cols: usize,
    /// `[tile][col][TILE / 64]`.
    data: Store<Line>,
    /// `[tile][cols / 256][TILE]`: each row's scale.
    scales: Store<f32>,
}

/// The nonzero entries of one vector, in 7 bits per run of 256 columns.
#[derive(Default, Clone)]
pub struct Active {
    /// The column inside its run, and its value, `1..=127`.
    entries: Vec<(u8, i8)>,
    /// Each run's end in `entries`, and its value of one step.
    runs: Vec<(usize, f32)>,
}

impl Active {
    /// Takes the squared ReLU of `x`, `max(x, 0)²`.
    fn set(&mut self, x: &[f32]) {
        self.entries.clear();
        self.runs.clear();
        for run in x.chunks_exact(RUN) {
            let mut max = [0f32; 16];
            for sub in run.as_chunks::<16>().0 {
                for l in 0..16 {
                    max[l] = if sub[l] > max[l] { sub[l] } else { max[l] };
                }
            }
            let max = max.iter().fold(0f32, |a, &v| a.max(v));
            let max = max * max;
            if max > 0.0 {
                let inv = 127.0 / max;
                for (b, sub) in run.as_chunks::<16>().0.iter().enumerate() {
                    let mut q = [0i32; 16];
                    let mut any = 0;
                    for l in 0..16 {
                        let v = if sub[l] > 0.0 { sub[l] } else { 0.0 };
                        q[l] = (v * v * inv + 0.5) as i32;
                        any |= q[l];
                    }
                    if any == 0 {
                        continue;
                    }
                    for (j, &q) in q.iter().enumerate() {
                        if q > 0 {
                            self.entries.push(((b * 16 + j) as u8, q.min(127) as i8));
                        }
                    }
                }
            }
            self.runs.push((self.entries.len(), max / 127.0));
        }
    }

    fn run(&self, i: usize) -> (&[(u8, i8)], f32) {
        let start = if i == 0 { 0 } else { self.runs[i - 1].0 };
        (&self.entries[start..self.runs[i].0], self.runs[i].1)
    }
}

impl Columns {
    /// Whether a matrix of this shape can be stored so.
    pub fn fits(rows: usize, cols: usize) -> bool {
        rows > 0 && cols > 0 && rows.is_multiple_of(TILE) && cols.is_multiple_of(RUN)
    }

    /// From the rows of the matrix: `row(r, out)` writes row `r`.
    /// Runs at load, before there is a pool: on a few threads of its own.
    pub fn new(rows: usize, cols: usize, row: &(dyn Fn(usize, &mut [f32]) + Sync)) -> Columns {
        assert!(Columns::fits(rows, cols));
        let (runs, tiles) = (cols / RUN, rows / TILE);
        let mut data = vec![Line([0; 64]); tiles * cols * LINES];
        let mut scales = vec![0f32; tiles * runs * TILE];
        let fill = |t: usize, tile: &mut [Line], scales: &mut [f32]| {
            let mut w = vec![0f32; cols];
            for r in 0..TILE {
                row(t * TILE + r, &mut w);
                for (i, w) in w.chunks_exact(RUN).enumerate() {
                    let max = w.iter().fold(0f32, |a, v| a.max(v.abs()));
                    let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
                    scales[i * TILE + r] = max / 127.0;
                    for (j, v) in w.iter().enumerate() {
                        tile[(i * RUN + j) * LINES + r / 64].0[r % 64] = (v * inv).round() as i8;
                    }
                }
            }
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(6));
        let per = tiles.div_ceil(threads);
        std::thread::scope(|s| {
            for (i, (data, scales)) in data.chunks_mut(per * cols * LINES).zip(scales.chunks_mut(per * runs * TILE)).enumerate() {
                let fill = &fill;
                s.spawn(move || {
                    for (t, (d, s)) in data.chunks_exact_mut(cols * LINES).zip(scales.chunks_exact_mut(runs * TILE)).enumerate() {
                        fill(i * per + t, d, s);
                    }
                });
            }
        });
        Columns { rows, cols, data: Store::Owned(data), scales: Store::Owned(scales) }
    }

    pub fn bytes(&self) -> usize {
        self.data.len() * 64 + self.scales.len() * 4
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Writes the columns and behind them the scales, [`Columns::bytes`] in
    /// all: what the DSP's product reads.
    pub fn write(&self, out: &mut [u8]) {
        let n = self.data.len() * 64;
        // SAFETY: both are plain bytes without padding.
        let (data, scales) = unsafe {
            (
                std::slice::from_raw_parts(self.data.as_ptr().cast::<u8>(), n),
                std::slice::from_raw_parts(self.scales.as_ptr().cast::<u8>(), self.scales.len() * 4),
            )
        };
        out[..n].copy_from_slice(data);
        out[n..self.bytes()].copy_from_slice(scales);
    }

    /// Reads from `at` from now on, and frees its own copy.
    ///
    /// # Safety
    /// `at` has what [`Columns::write`] wrote, 64-byte aligned, and stays so
    /// while `owner` lives.
    pub unsafe fn keep(&mut self, owner: Arc<dyn Any + Send + Sync>, at: *const u8) {
        let (n, m) = (self.data.len(), self.scales.len());
        // SAFETY: the caller's word; the scales are behind n lines.
        unsafe {
            self.data = Store::Kept(Kept::new(owner.clone(), at.cast(), n));
            self.scales = Store::Kept(Kept::new(owner, at.add(n * 64).cast(), m));
        }
    }

    /// `y = W max(x, 0)²` for the `t` vectors of `x`. `active` is scratch,
    /// one per vector.
    pub fn mul_relu2(&self, pool: Option<&ThreadPool>, y: &mut [f32], x: &[f32], t: usize, active: &mut [Active]) {
        assert_eq!((x.len(), y.len()), (t * self.cols, t * self.rows));
        let (cols, rows) = (self.cols, self.rows);
        par_chunks_mut(pool, &mut active[..t], 1, &|i, a| a[0].set(&x[i * cols..(i + 1) * cols]));
        let active = &active[..t];
        let out = SharedOut(y.as_mut_ptr());
        let tile = |tile: usize| {
            let part = |i: usize| {
                // SAFETY: this tile's rows of vector i lie inside `y` (length
                // checked above), and each tile is one thread's.
                unsafe { std::slice::from_raw_parts_mut(out.ptr().add(i * rows + tile * TILE), TILE) }
            };
            if t == 1 {
                let y = part(0);
                y.fill(0.0);
                for run in 0..cols / RUN {
                    if run + 1 < cols / RUN {
                        self.prefetch(tile, run + 1, active[0].run(run + 1).0);
                    }
                    self.run(tile, run, active[0].run(run), y);
                }
                return;
            }
            // All vectors over one run of columns, while it is in cache,
            // summed side by side: in `y` they are `rows` apart.
            let mut sum = vec![0f32; t.min(BLOCK) * TILE];
            for (b, active) in active.chunks(BLOCK).enumerate() {
                let sum = &mut sum[..active.len() * TILE];
                sum.fill(0.0);
                for run in 0..cols / RUN {
                    for (a, y) in active.iter().zip(sum.chunks_exact_mut(TILE)) {
                        self.run(tile, run, a.run(run), y);
                    }
                }
                sum.chunks_exact(TILE).enumerate().for_each(|(i, y)| part(b * BLOCK + i).copy_from_slice(y));
            }
        };
        let tiles = rows / TILE;
        match pool.filter(|p| p.threads() > 1) {
            Some(p) => p.for_blocks(tiles, 1, &|r| r.for_each(tile)),
            None => (0..tiles).for_each(tile),
        }
    }

    /// The columns of one tile's run.
    fn columns(&self, tile: usize, run: usize) -> &[Line] {
        let at = (tile * self.cols + run * RUN) * LINES;
        &self.data[at..at + RUN * LINES]
    }

    /// Adds the product of one tile's run of 256 columns.
    fn run(&self, tile: usize, run: usize, (entries, step): (&[(u8, i8)], f32), y: &mut [f32]) {
        if entries.is_empty() {
            return;
        }
        let data = self.columns(tile, run);
        let at = (tile * (self.cols / RUN) + run) * TILE;
        let scales = &self.scales[at..at + TILE];
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: the CPU has dotprod.
            unsafe { neon::run(data, entries, step, scales, y) };
            return;
        }
        let mut sum = [0i32; TILE];
        for &(j, x) in entries {
            let c = data[usize::from(j) * LINES..][..LINES].iter().flat_map(|l| &l.0);
            sum.iter_mut().zip(c).for_each(|(s, &w)| *s += i32::from(w) * i32::from(x));
        }
        y.iter_mut().zip(&sum).zip(scales).for_each(|((y, &s), d)| *y += s as f32 * (d * step));
    }

    /// Asks for the columns a run will read.
    fn prefetch(&self, tile: usize, run: usize, entries: &[(u8, i8)]) {
        #[cfg(target_arch = "aarch64")]
        {
            let data = self.columns(tile, run);
            for &(j, _) in entries {
                for l in &data[usize::from(j) * LINES..][..LINES] {
                    // SAFETY: a prefetch does not access memory.
                    unsafe { std::arch::asm!("prfm pldl1keep, [{}]", in(reg) l, options(nostack, preserves_flags)) };
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        let _ = (tile, run, entries);
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{LINES, Line, RUN, TILE};
    use std::arch::aarch64::*;

    /// Four columns at a time, 64 rows (a line of each column) at a time.
    #[target_feature(enable = "dotprod")]
    pub fn run(data: &[Line], entries: &[(u8, i8)], step: f32, scales: &[f32], y: &mut [f32]) {
        assert!(data.len() >= RUN * LINES && scales.len() == TILE && y.len() == TILE);
        static ZERO: Line = Line([0; 64]);
        for l in 0..LINES {
            let mut acc = [vdupq_n_s32(0); 16];
            // Plain loops: a closure in here is a call per 16 bytes, since it
            // does not take on this function's target feature.
            for four in entries.chunks(4) {
                let (mut c, mut x) = ([ZERO.0.as_ptr(); 4], 0u32);
                for (i, &(j, v)) in four.iter().enumerate() {
                    c[i] = data[usize::from(j) * LINES + l].0.as_ptr();
                    x |= (v as u32) << (8 * i); // v is 1..=127
                }
                let x = vreinterpretq_s8_u32(vdupq_n_u32(x));
                for q in 0..4 {
                    // SAFETY: 16 of the 64 bytes of each line.
                    let (a, b, c, d) =
                        unsafe { (vld1q_s8(c[0].add(q * 16)), vld1q_s8(c[1].add(q * 16)), vld1q_s8(c[2].add(q * 16)), vld1q_s8(c[3].add(q * 16))) };
                    // Rows of four: a0 b0 c0 d0, a1 b1 c1 d1, ...
                    let (ac, bd) = (vzipq_s8(a, c), vzipq_s8(b, d));
                    let (lo, hi) = (vzipq_s8(ac.0, bd.0), vzipq_s8(ac.1, bd.1));
                    acc[q * 4] = vdotq_s32(acc[q * 4], lo.0, x);
                    acc[q * 4 + 1] = vdotq_s32(acc[q * 4 + 1], lo.1, x);
                    acc[q * 4 + 2] = vdotq_s32(acc[q * 4 + 2], hi.0, x);
                    acc[q * 4 + 3] = vdotq_s32(acc[q * 4 + 3], hi.1, x);
                }
            }
            for i in 0..16 {
                let r = l * 64 + i * 4;
                // SAFETY: r + 4 <= TILE, the length of both.
                unsafe {
                    let p = y.as_mut_ptr().add(r);
                    let d = vmulq_n_f32(vld1q_f32(scales.as_ptr().add(r)), step);
                    vst1q_f32(p, vfmaq_f32(vld1q_f32(p), vcvtq_f32_s32(acc[i]), d));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The product is that of the rounded matrix and vector, but for f32's
    /// own rounding, and both are within half a step of the given ones.
    #[test]
    fn by_column_is_the_dense_product() {
        let (rows, cols, t) = (384, 768, 3);
        let mut seed = 1u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 - 0.5
        };
        let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
        // Vector 0 has 1/8 positive, 1 all, 2 none.
        let x: Vec<f32> = (0..t * cols)
            .map(|i| {
                if i < cols {
                    (rnd() - 0.375) * 40.0
                } else if i < 2 * cols {
                    rnd() + 0.5
                } else {
                    -rnd().abs()
                }
            })
            .collect();
        let pool = ThreadPool::new(&[0, 1]).unwrap();
        let m = Columns::new(rows, cols, &|r, o| o.copy_from_slice(&w[r * cols..(r + 1) * cols]));
        let mut near = vec![0f32; rows * cols];
        for (i, v) in near.iter_mut().enumerate() {
            let (r, c) = (i / cols, i % cols);
            let s = m.scales[(r / TILE * (cols / RUN) + c / RUN) * TILE + r % TILE];
            *v = f32::from(m.columns(r / TILE, c / RUN)[c % RUN * LINES + r % TILE / 64].0[r % 64]) * s;
            assert!((*v - w[i]).abs() <= 0.501 * s);
        }
        let mut y = vec![9f32; t * rows];
        let mut active = vec![Active::default(); t];
        m.mul_relu2(Some(&pool), &mut y, &x, t, &mut active);
        let x: Vec<f32> = x.iter().map(|v| v.max(0.0) * v.max(0.0)).collect();
        for (i, (x, a)) in x.chunks_exact(cols).zip(&active).enumerate() {
            let mut rounded = vec![0f32; cols];
            for run in 0..cols / RUN {
                let (entries, step) = a.run(run);
                entries.iter().for_each(|&(j, q)| rounded[run * RUN + usize::from(j)] = f32::from(q) * step);
                let r = run * RUN..(run + 1) * RUN;
                assert!(x[r.clone()].iter().zip(&rounded[r]).all(|(a, b)| (a - b).abs() <= 0.501 * step));
            }
            let size = x.iter().map(|v| v * v).sum::<f32>().sqrt();
            for (r, d) in near.chunks_exact(cols).enumerate() {
                let want: f32 = d.iter().zip(&rounded).map(|(a, b)| a * b).sum();
                let got = y[i * rows + r];
                assert!((got - want).abs() <= 1e-5 * size, "vector {i} row {r}: {got} against {want}");
            }
        }
    }
}
