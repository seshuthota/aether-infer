//! Dory2's prompt products on the DSP's matrix unit (HMX), everything else
//! on the CPU (plans/dory2.md). The matrices are copied into memory both
//! see, in the DSP's layout; each product copies its activations in and its
//! result out, and is one call. Matrices that read the same activations are
//! stacked into one product where their formats agree.
//!
//! An experiment: `AETHER_DORY2_DSP=1` turns it on (2 also prints where a
//! pass's time went).

use super::dory2::{Body, Down, Looped};
use super::*;
use crate::kernels::hexagon::{Dsp, DspFormat, Result, Shared, repack_qx};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

const THREADS: u32 = 6;
/// The fewest tokens worth a pass on the DSP.
pub(super) const MIN_TOKENS: usize = 32;

/// Which output, its first row in the stack, its width.
type Part = (usize, usize, usize);

/// One product of a slot: rows of one format, some of them each output's.
pub(super) struct Stack {
    w: Shared,
    fmt: DspFormat,
    rows: usize,
    parts: Vec<Part>,
}

/// The products over one input.
pub(super) type Slot = Vec<Stack>;

/// A layer's: the mixer's inputs' products (or the MLP's first), its output
/// product (the MLP's second), the adapter's two.
#[derive(Default)]
pub(super) struct LayerSlots {
    pub input: Slot,
    pub output: Slot,
    pub low: Slot,
    pub high: Slot,
}

struct Io {
    x: Shared,
    out: Shared,
}

pub struct Products {
    pub(super) layers: Vec<LayerSlots>,
    pub(super) update: Slot,
    io: Mutex<Io>,
    /// Nanoseconds in calls, in the DSP's own time, and in copies.
    pub(super) spent: [AtomicU64; 3],
    dsp: Dsp,
}

// SAFETY: the shared buffers are plain memory; the weights are only read
// after `new`, and `io` is behind its mutex.
unsafe impl Send for Products {}
// SAFETY: as above.
unsafe impl Sync for Products {}

/// Whether the experiment is on, and whether it prints.
pub(super) fn wanted() -> Option<bool> {
    std::env::var("AETHER_DORY2_DSP").ok().filter(|v| v != "0").map(|v| v == "2")
}

impl Products {
    pub(super) fn new(m: &Looped, c: &Config, rank: usize) -> Result<Products> {
        let dir = std::env::current_exe().map_err(|e| e.to_string())?.parent().ok_or("no directory")?.to_path_buf();
        let dsp = Dsp::open(&dir)?;
        let slot = |weights: &[&Weight], cols: usize| -> Result<Slot> {
            let nb = cols / 32;
            let mut groups: Vec<(DspFormat, Vec<Part>, usize)> = Vec::new();
            let rows_of = |w: &Weight| match w {
                Weight::Q4_0(b) => b.len() / nb,
                Weight::Q5_0(b) => b.len() / nb,
                Weight::Q8_0(b) => b.len() / nb,
                Weight::Q4_K(b) => 8 * b.len() / nb,
                Weight::Q6_K(b) => 8 * b.len() / nb,
                _ => 0,
            };
            for (i, w) in weights.iter().enumerate() {
                let fmt = DspFormat::of(w).ok_or_else(|| format!("{} has no DSP product", w.format_name()))?;
                let rows = rows_of(w);
                match groups.iter_mut().find(|g| g.0 == fmt && g.2.is_multiple_of(32)) {
                    Some(g) => {
                        g.1.push((i, g.2, rows));
                        g.2 += rows;
                    }
                    None => groups.push((fmt, vec![(i, 0, rows)], rows)),
                }
            }
            groups
                .into_iter()
                .map(|(fmt, parts, rows)| {
                    let mut w = dsp.shared(fmt.bytes(rows, nb))?;
                    for &(i, at, n) in &parts {
                        repack_qx(weights[i], n, &mut w.as_mut_slice::<u8>()[fmt.bytes(at, nb)..]);
                        weights[i].release();
                    }
                    dsp.sync(&w, w.len())?;
                    Ok(Stack { w, fmt, rows, parts })
                })
                .collect()
        };
        let layers = m
            .layers
            .iter()
            .map(|l| {
                let (input, output) = match &l.body {
                    Body::Attention(a) => {
                        let (k, v) = a.kv().ok_or("no K and V")?;
                        (slot(&[&a.wq, k, v], c.dim)?, slot(&[&a.wo], c.n_heads * c.head_dim)?)
                    }
                    Body::Gdp(p) => (slot(&[&p.q, &p.k, &p.v, &p.z, &p.a, &p.b], c.dim)?, slot(&[&p.out], c.delta.value_dim())?),
                    Body::Mlp { up, down: Down::Rows(d) } => (slot(&[up], c.dim)?, slot(&[d], c.hidden_dim)?),
                    Body::Mlp { .. } => return Err("the MLP is stored by column already".into()),
                };
                let (low, high) = match &l.adapter {
                    Some((b, a)) => (slot(&[b], c.dim)?, slot(&[a], rank)?),
                    None => Default::default(),
                };
                Ok(LayerSlots { input, output, low, high })
            })
            .collect::<Result<Vec<_>>>()?;
        let update = slot(&[m.update()], c.dim)?;
        let widest = layers.iter().flat_map(|l| [&l.input, &l.output, &l.low, &l.high]).flatten().map(|s| s.rows).max().unwrap_or(0);
        let cols = c.dim.max(c.hidden_dim).max(c.delta.value_dim());
        let io = Io { x: dsp.shared(4 * PREFILL_CHUNK * cols)?, out: dsp.shared(4 * PREFILL_CHUNK * widest.next_multiple_of(32))? };
        Ok(Products { layers, update, io: Mutex::new(io), spent: Default::default(), dsp })
    }

    /// `outs[i][t] = W_i · x[t]` for `t` rows of `x`, for the matrices of
    /// `slot`.
    pub(super) fn run(&self, pool: Option<&ThreadPool>, slot: &Slot, outs: &mut [&mut [f32]], x: &[f32], t: usize) {
        let mut io = self.io.lock().unwrap_or_else(|e| e.into_inner());
        let cols = x.len() / t;
        let add = |i: usize, ns: u128| self.spent[i].fetch_add(ns as u64, Relaxed);
        let t0 = Instant::now();
        par_chunks_mut(pool, &mut io.x.as_mut_slice::<f32>()[..t * cols], cols, &|i, o| o.copy_from_slice(&x[i * cols..(i + 1) * cols]));
        add(2, t0.elapsed().as_nanos());
        for s in slot {
            let stride = s.rows.next_multiple_of(32);
            let t0 = Instant::now();
            let us = self
                .dsp
                .hmx_product(&s.w, 0, s.fmt, s.rows, cols / 32, &io.x, 0, &io.out, 0, t, THREADS)
                .unwrap_or_else(|e| panic!("a product on the DSP: {e}"));
            add(0, t0.elapsed().as_nanos());
            add(1, us as u128 * 1000);
            let t0 = Instant::now();
            let all = io.out.as_slice::<f32>();
            for &(i, at, n) in &s.parts {
                par_chunks_mut(pool, &mut outs[i][..t * n], n, &|j, o| o.copy_from_slice(&all[j * stride + at..j * stride + at + n]));
            }
            add(2, t0.elapsed().as_nanos());
        }
    }
}
