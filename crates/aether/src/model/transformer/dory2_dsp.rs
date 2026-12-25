//! Dory2's prompt products on the DSP's matrix unit (HMX), everything else
//! on the CPU (plans/dory2.md). The matrices move into memory both see, in
//! the CPU's layout, which the DSP reads too: there is one copy of them.
//! Each product copies its activations in and its result out, and is one
//! call. Matrices that read the same activations are stacked into one
//! product where their formats agree.
//!
//! An experiment: `AETHER_DORY2_DSP=1` turns it on (2 also prints where a
//! pass's time went).

use super::dory2::{Body, Down, Looped};
use super::*;
use crate::kernels::hexagon::{Dsp, DspFormat, Result, Shared};
use crate::weight::{Kept, Store};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

const THREADS: u32 = 6;
/// The fewest tokens worth a pass on the DSP.
pub(super) const MIN_TOKENS: usize = 32;

/// Which output, its first row in the stack, its width.
type Part = (usize, usize, usize);

/// Weights in shared memory: written once, then only read.
struct Loaded(Shared);

// SAFETY: plain memory that no one writes after it is wrapped.
unsafe impl Send for Loaded {}
// SAFETY: as above.
unsafe impl Sync for Loaded {}

/// One product of a slot: rows of one format, some of them each output's.
pub(super) struct Stack {
    w: Arc<Loaded>,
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

/// Copies the blocks of `w` into `buf` at byte `at` and frees them; returns
/// how many.
fn move_in(w: &mut Weight, buf: &mut Shared, at: usize) -> usize {
    fn copy<T: Copy>(b: &[T], buf: &mut Shared, at: usize) -> usize {
        let n = std::mem::size_of_val(b);
        // SAFETY: the blocks are plain bytes without padding.
        buf.as_mut_slice::<u8>()[at..at + n].copy_from_slice(unsafe { std::slice::from_raw_parts(b.as_ptr().cast(), n) });
        b.len()
    }
    match w {
        Weight::Q4_Kx4(b) => {
            let n = copy(b, buf, at);
            *b = Store::Owned(Vec::new());
            n
        }
        Weight::Q6_Kx4(b) => {
            let n = copy(b, buf, at);
            *b = Store::Owned(Vec::new());
            n
        }
        _ => unreachable!("checked by DspFormat::in_place"),
    }
}

fn view<T: Send + Sync + 'static>(w: &Arc<Loaded>, at: usize, len: usize) -> Store<T> {
    let bytes = &w.0.as_slice::<u8>()[at..at + len * size_of::<T>()];
    // SAFETY: in bounds, two-byte aligned blocks at even offsets; `Loaded`
    // is not written again and `w` keeps it.
    Store::Kept(unsafe { Kept::new(w.clone(), bytes.as_ptr().cast(), len) })
}

impl Products {
    /// The matrices of `m`, repacked for the CPU already, move into shared
    /// memory. On an error some may have moved; the CPU reads them there.
    pub(super) fn new(m: &mut Looped, c: &Config, rank: usize) -> Result<Products> {
        let dir = std::env::current_exe().map_err(|e| e.to_string())?.parent().ok_or("no directory")?.to_path_buf();
        let dsp = Dsp::open(&dir)?;
        let slot = |mut weights: Vec<&mut Weight>, cols: usize| -> Result<Slot> {
            let nb = cols / 32;
            let mut groups: Vec<(DspFormat, Vec<Part>, usize)> = Vec::new();
            for (i, w) in weights.iter().enumerate() {
                let fmt = DspFormat::in_place(w).ok_or_else(|| format!("{} has no DSP product", w.format_name()))?;
                let rows = w.bytes() / fmt.bytes(32, nb) * 32;
                if rows * fmt.bytes(32, nb) != w.bytes() * 32 {
                    return Err("rows that are not a multiple of 32".into());
                }
                match groups.iter_mut().find(|g| g.0 == fmt) {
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
                    let mut buf = dsp.shared(fmt.bytes(rows, nb))?;
                    let lens: Vec<usize> = parts.iter().map(|&(i, at, _)| move_in(weights[i], &mut buf, fmt.bytes(at, nb))).collect();
                    let w = Arc::new(Loaded(buf));
                    for (&(i, at, _), len) in parts.iter().zip(lens) {
                        let at = fmt.bytes(at, nb);
                        match &mut *weights[i] {
                            Weight::Q4_Kx4(b) => *b = view(&w, at, len),
                            Weight::Q6_Kx4(b) => *b = view(&w, at, len),
                            _ => unreachable!(),
                        }
                    }
                    dsp.sync(&w.0, w.0.len())?;
                    Ok(Stack { w, fmt, rows, parts })
                })
                .collect()
        };
        let layers = m
            .layers
            .iter_mut()
            .map(|l| {
                let (input, output) = match &mut l.body {
                    Body::Attention(a) => {
                        let (Some(k), Some(v)) = (&mut a.wk, &mut a.wv) else { return Err("no K and V".into()) };
                        (slot(vec![&mut a.wq, k, v], c.dim)?, slot(vec![&mut a.wo], c.n_heads * c.head_dim)?)
                    }
                    Body::Gdp(p) => {
                        let input = vec![&mut p.q, &mut p.k, &mut p.v, &mut p.z, &mut p.a, &mut p.b];
                        (slot(input, c.dim)?, slot(vec![&mut p.out], c.delta.value_dim())?)
                    }
                    Body::Mlp { up, down: Down::Rows(d) } => (slot(vec![up], c.dim)?, slot(vec![d], c.hidden_dim)?),
                    Body::Mlp { up, down: Down::Columns(d) } => {
                        let (rows, fmt) = (d.rows(), DspFormat::Columns);
                        let mut buf = dsp.shared(d.bytes())?;
                        d.write(buf.as_mut_slice());
                        let w = Arc::new(Loaded(buf));
                        // SAFETY: just written, page-aligned, never written again.
                        unsafe { d.keep(w.clone(), w.0.as_slice::<u8>().as_ptr()) };
                        dsp.sync(&w.0, w.0.len())?;
                        (slot(vec![up], c.dim)?, vec![Stack { w, fmt, rows, parts: vec![(0, 0, rows)] }])
                    }
                };
                let (low, high) = match &mut l.adapter {
                    Some((b, a)) => (slot(vec![b], c.dim)?, slot(vec![a], rank)?),
                    None => Default::default(),
                };
                Ok(LayerSlots { input, output, low, high })
            })
            .collect::<Result<Vec<_>>>()?;
        let update = slot(vec![&mut m.update], c.dim)?;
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
                .hmx_product(&s.w.0, 0, s.fmt, s.rows, cols / 32, &io.x, 0, &io.out, 0, t, THREADS)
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
