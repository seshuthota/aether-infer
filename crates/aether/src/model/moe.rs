//! Mixture-of-experts FFN layers (plans/minicpm5-moe.md): the router, and
//! where the routed experts' matrices come from.
//!
//! A MoE layer sends each token's FFN input to a few of its many routed
//! experts (MiniCPM5: 16 of 160, each a SwiGLU 512 wide) and to its shared
//! expert, which is the layer's ordinary dense FFN; the outputs are summed,
//! the routed ones weighted by the router ([`route`]). The forward pass is
//! in `transformer.rs`; this module holds the routing arithmetic and the
//! [`ExpertStore`].
//!
//! **Where experts live.** A GGUF stores each layer's routed experts as
//! three 3-D tensors (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`),
//! expert-major: expert `e`'s rows of each are one contiguous slice. The
//! store hands out each chosen expert's three slices as [`Weight`] views
//! over bytes in one of two places:
//!
//! - **the mapped file** (resident, the default): the views point into the
//!   model's memory map, as every other matrix does; the kernel pages them
//!   in when they are touched (and may drop them under memory pressure);
//! - **an expert cache** ([`ExpertStore::stream`]): a fixed budget of
//!   anonymous memory cut into slots of one expert each (sized per layer
//!   class: [`SlotClass`]), filled from the
//!   file by I/O threads with `pread` (`O_DIRECT`, so the page cache, which
//!   Android trims on its own terms and counts against the app, is not
//!   involved), the least recently used unpinned slot evicted for a miss.
//!   Only the slices a token needs are read: 15B weights run in a few GB.
//!
//! A cache can also read from an **expert pack** ([`ExpertStore::write_pack`],
//! `aether pack-experts`): a file next to the model with each expert's three
//! matrices side by side, so a miss is one read of about 2 MB instead of
//! three of 0.6-0.9 MB (flash serves large reads faster). The pack holds the
//! same bytes, only placed differently.
//!
//! All of them give the kernels the same bytes in the same format (the
//! experts' bytes are never changed), so a model's output does not depend on
//! where its experts came from, bit for bit, whatever the cache's budget.

use super::config::MoeShape;
use crate::format::gguf::GgmlType;
use crate::format::mmap::Mmap;
use crate::weight::{Mapped, Store, Weight};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, Write};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// The sum of the chosen experts' weights is clamped to at least this
/// before they are normalized (the smallest normal f16, as llama.cpp's
/// `build_moe_ffn` clamps it).
const MIN_WEIGHT_SUM: f32 = 1.0 / 16384.0; // 2⁻¹⁴

/// One token's routing: `logits` (`[experts]`, the router's output) become
/// the sigmoid scores in place; `chosen` gets the `chosen.len()` experts of
/// largest score + `bias` (descending; equal values in index order) and
/// `weights` their unbiased scores, normalized and scaled as `m` says
/// ([`MoeShape`]).
pub fn route(m: &MoeShape, logits: &mut [f32], bias: Option<&[f32]>, chosen: &mut [usize], weights: &mut [f32]) {
    let n = logits.len();
    for v in logits.iter_mut() {
        *v = 1.0 / (1.0 + (-*v).exp());
    }
    let sel = |i: usize| logits[i] + bias.map_or(0.0, |b| b[i]);
    // Partial selection: the k best so far, kept sorted (k is 16 of 160).
    let k = chosen.len();
    let mut len = 0;
    for i in 0..n {
        let v = sel(i);
        // Position among the kept ones: after every one that is larger or
        // equal (an equal earlier index stays first).
        let mut at = len;
        while at > 0 && sel(chosen[at - 1]) < v {
            at -= 1;
        }
        if at < k {
            let end = len.min(k - 1);
            chosen.copy_within(at..end, at + 1);
            chosen[at] = i;
            len = (len + 1).min(k);
        }
    }
    assert_eq!(len, k, "{n} experts, {k} chosen");
    for (w, &e) in weights.iter_mut().zip(chosen.iter()) {
        *w = logits[e];
    }
    if m.norm {
        let sum: f32 = weights.iter().sum::<f32>().max(MIN_WEIGHT_SUM);
        for w in weights.iter_mut() {
            *w /= sum;
        }
    }
    if m.scale != 0.0 && m.scale != 1.0 {
        for w in weights.iter_mut() {
            *w *= m.scale;
        }
    }
}

/// One of a layer's three expert tensors: where it starts in the file, its
/// element type, and one expert's matrix shape and size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertTensor {
    pub ty: GgmlType,
    /// Absolute byte offset of expert 0 in the file.
    pub offset: usize,
    pub rows: usize,
    pub cols: usize,
    /// Bytes of one expert's matrix (the step from one expert to the next).
    pub bytes: usize,
}

impl ExpertTensor {
    /// Expert `e`'s byte offset in the file.
    fn at(&self, e: usize) -> usize {
        self.offset + e * self.bytes
    }
}

/// A layer's routed experts: gate `[ff, dim]`, up `[ff, dim]` and down
/// `[dim, ff]` of each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerExperts {
    pub parts: [ExpertTensor; 3],
}

impl LayerExperts {
    /// Bytes of one expert (its three matrices).
    pub fn expert_bytes(&self) -> usize {
        self.parts.iter().map(|p| p.bytes).sum()
    }
}

/// A [`Weight`] over the `t.rows × t.cols` matrix at byte `off` of `map`,
/// used in place.
fn view(map: &Arc<Mmap>, off: usize, t: &ExpertTensor) -> io::Result<Weight> {
    let n = t.rows * t.cols;
    let m = Arc::clone(map);
    Ok(match t.ty {
        GgmlType::Q4_K => Weight::Q4_K(Store::Mapped(Mapped::new(m, off, n / 256)?)),
        GgmlType::Q6_K => Weight::Q6_K(Store::Mapped(Mapped::new(m, off, n / 256)?)),
        GgmlType::Q8_0 => Weight::Q8_0(Store::Mapped(Mapped::new(m, off, n / 32)?)),
        GgmlType::Q4_0 => Weight::Q4_0(Store::Mapped(Mapped::new(m, off, n / 32)?)),
        GgmlType::Q5_0 => Weight::Q5_0(Store::Mapped(Mapped::new(m, off, n / 32)?)),
        other => return Err(bad(format!("expert matrices in {other:?} are not supported (Q4_K, Q6_K, Q8_0, Q4_0, Q5_0)"))),
    })
}

/// An expert pack's first bytes, then its format version.
const PACK_MAGIC: &[u8; 8] = b"AETHXPK1";

/// Where an expert pack puts each layer's experts: one record an expert,
/// its gate, up and down each at a 4 KiB boundary of the record, records
/// whole 4 KiB blocks, after a header of whole blocks.
#[derive(Debug, Clone)]
struct PackLayout {
    /// The header: what the pack was made from (every expert tensor's
    /// offset, type and shape in the model file, and that file's size);
    /// a pack is used only with a model that gives the same header.
    header: Vec<u8>,
    /// Per layer: the file offset of expert 0's record (0 for a dense layer).
    base: Vec<usize>,
    /// Per layer: bytes of one record.
    record: Vec<usize>,
    /// Per layer: where gate, up and down start in a record.
    part: Vec<[usize; 3]>,
}

impl PackLayout {
    fn new(layers: &[Option<LayerExperts>], experts: usize, source_len: u64) -> PackLayout {
        let mut h = PACK_MAGIC.to_vec();
        h.extend(1u32.to_le_bytes());
        h.extend((experts as u32).to_le_bytes());
        h.extend((layers.len() as u32).to_le_bytes());
        h.extend(source_len.to_le_bytes());
        for le in layers {
            h.push(u8::from(le.is_some()));
            for t in le.iter().flat_map(|l| l.parts.iter()) {
                h.extend(t.ty.id().to_le_bytes());
                for v in [t.offset, t.rows, t.cols, t.bytes] {
                    h.extend((v as u64).to_le_bytes());
                }
            }
        }
        h.resize(h.len().next_multiple_of(ALIGN), 0);
        let (mut base, mut record, mut part) = (Vec::new(), Vec::new(), Vec::new());
        let mut at = h.len();
        for le in layers {
            let mut p = [0; 3];
            let mut r = 0;
            if let Some(le) = le {
                for (k, t) in le.parts.iter().enumerate() {
                    p[k] = r;
                    r += t.bytes.next_multiple_of(ALIGN);
                }
            }
            base.push(if le.is_some() { at } else { 0 });
            record.push(r);
            part.push(p);
            at += r * experts;
        }
        PackLayout { header: h, base, record, part }
    }

    /// The pack file's size.
    fn len(&self, experts: usize) -> usize {
        self.header.len() + self.record.iter().map(|r| r * experts).sum::<usize>()
    }
}

/// An expert pack opened for a cache.
struct Pack {
    layout: PackLayout,
    direct: Option<File>,
    plain: File,
}

/// What the expert cache did since it was made or last reset.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Experts a token needed that were in the cache (or already on their
    /// way in, from a prefetch).
    pub hits: u64,
    /// Experts a token needed that had to be read then.
    pub misses: u64,
    /// Experts read ahead for the next layer ([`ExpertStore::prefetch`]).
    pub prefetched: u64,
    /// Bytes read from the file.
    pub bytes_read: u64,
    /// Read-ahead guesses dropped before their read started: the layer
    /// asked for other experts (not counted in `prefetched`).
    pub cancelled: u64,
    /// Nanoseconds the computing thread waited for experts to arrive.
    pub wait_ns: u64,
    /// Chosen experts left unused because they missed ([`skip_policy`]).
    pub skipped: u64,
}

/// The routed experts of every MoE layer of a model, and where their bytes
/// come from (see the module documentation).
pub struct ExpertStore {
    path: PathBuf,
    map: Arc<Mmap>,
    /// Per layer; `None` for a dense layer.
    layers: Vec<Option<LayerExperts>>,
    experts: usize,
    cache: Option<ExpertCache>,
}

/// Threads reading experts into a cache: `AETHER_EXPERT_IO`, default 4
/// (flash serves several reads in flight faster than one).
pub fn io_threads() -> usize {
    std::env::var("AETHER_EXPERT_IO").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(4)
}

/// The cores the reading threads run on: `AETHER_EXPERT_IO_CORES` (a list,
/// `0-1`), else every online core the products do not use (`compute`), so
/// a finished read does not wake a thread on a core in the middle of a
/// product. Empty (unpinned) when the products use them all.
pub fn io_cores(compute: &[usize]) -> Vec<usize> {
    if let Ok(v) = std::env::var("AETHER_EXPERT_IO_CORES") {
        return crate::sys::affinity::parse_cpu_list(&v).unwrap_or_default();
    }
    crate::sys::affinity::online_cpus().unwrap_or_default().into_iter().filter(|c| !compute.contains(c)).collect()
}

/// How many of the next layer's predicted experts (the best scored first)
/// a cache reads ahead: `AETHER_EXPERT_PREFETCH_N`, else from the next
/// layer's router (`trained` false) three quarters (12 of MiniCPM5's 16; on
/// the phone as fast as all 16 or faster, with 14-18 % fewer bytes read: the
/// last guesses are the likeliest wrong), and from OpenBMB's trained
/// predictor all of them (its last guesses are right often enough: 2 GB
/// 12.2 -> 12.5 tok/s, 3 GB 15.9 -> 16.5 against its top 12, the same bytes
/// as without a predictor; results/minicpm5/phone-2026-12-10-pred).
pub fn prefetch_count(used: usize, trained: bool) -> usize {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let default = if trained { used } else { used * 3 / 4 };
    N.get_or_init(|| std::env::var("AETHER_EXPERT_PREFETCH_N").ok().and_then(|v| v.parse().ok())).map_or(default, |n| n.min(used))
}

/// Read-ahead by confidence instead of a count: `AETHER_EXPERT_PREFETCH_MARGIN`
/// (a score difference, e.g. 0.02) reads the predicted experts whose score +
/// bias is at least that above the last predicted one's (the 16th of
/// MiniCPM5's). In the routing traces such a margin of 0 is chosen 41 % of the
/// time, +0.02 56 %, +0.1 85 %, +0.2 98 %. Unset: [`prefetch_count`].
pub fn prefetch_margin() -> Option<f32> {
    static T: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("AETHER_EXPERT_PREFETCH_MARGIN").ok().and_then(|v| v.parse().ok()))
}

/// Approximate, opt-in (changes the output): `AETHER_EXPERT_SKIP=K` lets a
/// token's K lowest-weighted experts of a layer go unused when they are not
/// in memory or on their way (a miss is then not read); the others keep
/// their weights, or with `AETHER_EXPERT_SKIP_RENORM=1` are scaled up to the
/// full weight. `AETHER_EXPERT_SKIP_SHARE=S` (e.g. 0.03) skips only those
/// whose share of the token's router weight is below S (K then defaults to
/// all of them). Default: every chosen expert is used.
pub fn skip_policy() -> SkipPolicy {
    static S: std::sync::OnceLock<SkipPolicy> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let var = |k: &str| std::env::var(k).ok();
        let share = var("AETHER_EXPERT_SKIP_SHARE").and_then(|v| v.parse().ok());
        let most = var("AETHER_EXPERT_SKIP").and_then(|v| v.parse().ok()).unwrap_or(if share.is_some() { usize::MAX } else { 0 });
        SkipPolicy { most, share, renorm: var("AETHER_EXPERT_SKIP_RENORM").is_some_and(|v| v == "1") }
    })
}

/// [`skip_policy`]: of a token's `most` lowest-weighted experts, those that
/// missed and (if `share`) hold less than that share of its router weight
/// are left out; `renorm` scales the others up to the full weight.
#[derive(Debug, Clone, Copy)]
pub struct SkipPolicy {
    pub most: usize,
    pub share: Option<f32>,
    pub renorm: bool,
}

/// Whether a cache reads the next layer's predicted experts ahead:
/// `AETHER_EXPERT_PREFETCH=0` turns it off (default on). A wrong guess
/// costs a read and evicts an expert, so a small cache can lose by it.
pub fn prefetch_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AETHER_EXPERT_PREFETCH").map_or(true, |v| v != "0"))
}

impl ExpertStore {
    /// The experts of a model file (`path`, mapped as `map`), resident.
    /// Checks that every expert's views fit the file and their types.
    pub fn new(path: &Path, map: Arc<Mmap>, layers: Vec<Option<LayerExperts>>, experts: usize) -> io::Result<ExpertStore> {
        for le in layers.iter().flatten() {
            for t in &le.parts {
                if t.ty.bytes(t.rows * t.cols) != Some(t.bytes) {
                    return Err(bad(format!("an expert of {:?} [{}, {}] is not {} bytes", t.ty, t.rows, t.cols, t.bytes)));
                }
                for e in [0, experts - 1] {
                    view(&map, t.at(e), t)?;
                }
            }
        }
        Ok(ExpertStore { path: path.to_path_buf(), map, layers, experts, cache: None })
    }

    /// `layer`'s experts, if it is a MoE layer.
    pub fn layer(&self, layer: usize) -> Option<&LayerExperts> {
        self.layers.get(layer).and_then(Option::as_ref)
    }

    /// Bytes of all routed experts.
    pub fn total_bytes(&self) -> usize {
        self.layers.iter().flatten().map(|l| l.expert_bytes() * self.experts).sum()
    }

    /// Writes an expert pack of these experts to `out` (see the module
    /// documentation): about the routed experts' size (8.2 GB for MiniCPM5
    /// Q4_K_M). Written to `out` with a `.partial` extension and renamed when
    /// complete.
    pub fn write_pack(&self, out: &Path) -> io::Result<()> {
        let lay = PackLayout::new(&self.layers, self.experts, self.map.len() as u64);
        let tmp = out.with_extension("partial");
        let mut f = io::BufWriter::with_capacity(8 << 20, File::create(&tmp)?);
        f.write_all(&lay.header)?;
        let zeros = [0u8; ALIGN];
        let bytes = self.map.as_bytes();
        for le in self.layers.iter().flatten() {
            for e in 0..self.experts {
                for t in &le.parts {
                    let at = t.at(e);
                    f.write_all(&bytes[at..at + t.bytes])?;
                    f.write_all(&zeros[..t.bytes.next_multiple_of(ALIGN) - t.bytes])?;
                }
            }
        }
        f.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        std::fs::rename(&tmp, out)
    }

    /// Reads the experts through a cache of `budget` bytes from now on,
    /// filled by `io_threads` threads (pinned to `io_cores` unless empty,
    /// [`io_cores`]), from the model file or from the expert pack `pack`
    /// ([`ExpertStore::write_pack`]; [`io::ErrorKind::InvalidData`] if it was
    /// made from another file). The budget is rounded
    /// down to whole slots; it must hold at least `min_slots` experts (two
    /// tokens' worth for one layer, so the next layer's can be read ahead
    /// while a layer computes). Any earlier cache is dropped.
    pub fn stream(&mut self, budget: usize, io_threads: usize, min_slots: usize, io_cores: &[usize], pack: Option<&Path>) -> io::Result<()> {
        self.cache = None;
        let pack = match pack {
            None => None,
            Some(p) => {
                let layout = PackLayout::new(&self.layers, self.experts, self.map.len() as u64);
                let plain = File::open(p)?;
                let mut head = vec![0; layout.header.len()];
                plain.read_exact_at(&mut head, 0)?;
                let len = plain.metadata()?.len() as usize;
                if head != layout.header || len != layout.len(self.experts) {
                    return Err(bad(format!("{} is not an expert pack of {}", p.display(), self.path.display())));
                }
                let direct = open_direct(p);
                Some(Pack { layout, direct, plain })
            }
        };
        let cache = ExpertCache::new(&self.path, &self.layers, self.experts, budget, io_threads.max(1), io_cores, pack)?;
        let fewest = cache.inner.classes.iter().map(|c| c.len).min().unwrap_or(0);
        if fewest < min_slots {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "an expert cache of {} MB holds {fewest} experts for some layers; this model needs at least {min_slots} a layer ({} MB)",
                    budget >> 20,
                    min_budget(&cache.inner.classes, min_slots).div_ceil(1 << 20)
                ),
            ));
        }
        self.cache = Some(cache);
        Ok(())
    }

    /// Whether experts come through a cache ([`ExpertStore::stream`]).
    pub fn streaming(&self) -> bool {
        self.cache.is_some()
    }

    /// Slots of the cache (0 when resident).
    pub fn slots(&self) -> usize {
        self.cache.as_ref().map_or(0, |c| c.inner.slots)
    }

    /// Slots `layer`'s experts can use (its class's; 0 when resident).
    pub fn layer_slots(&self, layer: usize) -> usize {
        self.cache.as_ref().map_or(0, |c| c.inner.classes[c.inner.layer_class[layer]].len)
    }

    /// The cache's bytes (0 when resident).
    pub fn cache_bytes(&self) -> usize {
        self.cache.as_ref().map_or(0, |c| c.inner.classes.iter().map(|k| k.len * k.bytes).sum())
    }

    /// The smallest budget that gives every MoE layer `per_layer` slots,
    /// from the model file or (`pack`) from an expert pack.
    pub fn min_budget(&self, per_layer: usize, pack: bool) -> usize {
        let layout = pack.then(|| PackLayout::new(&self.layers, self.experts, self.map.len() as u64));
        min_budget(&slot_classes(&self.layers, layout.as_ref(), slot_classes_enabled()).0, per_layer)
    }

    /// What the cache did since it was made or last reset (`None` when
    /// resident).
    pub fn stats(&self) -> Option<CacheStats> {
        self.cache.as_ref().map(|c| c.inner.stats())
    }

    /// Zeroes [`ExpertStore::stats`].
    pub fn reset_stats(&self) {
        if let Some(c) = &self.cache {
            c.inner.reset_stats();
        }
    }

    /// The experts `ids` of `layer` for one use. With a cache, those not in
    /// it are queued for reading (before anything a later call queues) and
    /// all of them are pinned until the returned value is dropped; wait for
    /// them with [`Experts::wait`] before reading.
    pub fn request(&self, layer: usize, ids: &[usize]) -> Experts<'_> {
        let le = self.layer(layer).unwrap_or_else(|| panic!("layer {layer} has no experts"));
        let slots = match &self.cache {
            Some(c) => c.inner.request(layer * self.experts, ids),
            None => Vec::new(),
        };
        Experts { store: self, layer, le: *le, ids: ids.to_vec(), slots, mats: (0..ids.len()).map(|_| None).collect() }
    }

    /// Whether expert `e` of `layer` is in memory or on its way (always
    /// when resident).
    pub fn cached(&self, layer: usize, e: usize) -> bool {
        self.cache.as_ref().is_none_or(|c| c.inner.state.lock().unwrap().key_slot[layer * self.experts + e] != NONE)
    }

    /// Counts `n` chosen experts left unused ([`skip_policy`]).
    pub fn note_skipped(&self, n: usize) {
        if let Some(c) = &self.cache {
            c.inner.skipped.fetch_add(n as u64, Ordering::Relaxed);
        }
    }

    /// Starts reading `ids` of `layer` if the cache has room for them
    /// without evicting a pinned or loading expert: the next layer's
    /// predicted experts, read while this layer computes. Nothing when
    /// resident.
    pub fn prefetch(&self, layer: usize, ids: &[usize]) {
        if let Some(c) = &self.cache
            && self.layer(layer).is_some()
        {
            c.inner.prefetch(layer * self.experts, ids);
        }
    }
}

/// The experts of one [`ExpertStore::request`]: pinned in the cache until
/// dropped.
pub struct Experts<'a> {
    store: &'a ExpertStore,
    layer: usize,
    le: LayerExperts,
    ids: Vec<usize>,
    /// The cache slot of each, or empty when resident.
    slots: Vec<usize>,
    mats: Vec<Option<[Weight; 3]>>,
}

impl Experts<'_> {
    /// Whether expert `i` can be read now without waiting.
    pub fn ready(&self, i: usize) -> bool {
        self.mats[i].is_some() || self.store.cache.as_ref().is_none_or(|c| c.inner.is_ready(self.slots[i]))
    }

    /// Waits until at least one of `pending` (indices into the requested
    /// ids) is in memory; nothing if `pending` is empty or one already is.
    pub fn wait_any(&self, pending: &[usize]) {
        if let Some(c) = &self.store.cache
            && !pending.is_empty()
        {
            let slots: Vec<usize> = pending.iter().map(|&i| self.slots[i]).collect();
            c.inner.wait_any(&slots);
        }
    }

    /// Waits until expert `i` (an index into the requested ids) is in
    /// memory and makes its matrices.
    pub fn wait(&mut self, i: usize) {
        if self.mats[i].is_some() {
            return;
        }
        let e = self.ids[i];
        let mats = match &self.store.cache {
            None => self.le.parts.map(|t| view(&self.store.map, t.at(e), &t).expect("checked at load")),
            Some(c) => {
                let slot = self.slots[i];
                c.inner.wait_any(&[slot]);
                let base = c.inner.slot_off(slot);
                let region = c.inner.class_of(slot).region;
                let mut k = 0;
                self.le.parts.map(|t| {
                    let off = match &c.inner.pack {
                        Some(p) => base + p.layout.part[self.layer][k],
                        None => base + region[k] + t.at(e) % ALIGN,
                    };
                    k += 1;
                    view(&c.inner.arena, off, &t).expect("the cache's slots fit every expert")
                })
            }
        };
        self.mats[i] = Some(mats);
    }

    /// [`Experts::wait`] for all of them.
    pub fn wait_all(&mut self) {
        for i in 0..self.ids.len() {
            self.wait(i);
        }
    }

    /// Expert `i`'s gate, up and down matrices; [`Experts::wait`] first.
    pub fn get(&self, i: usize) -> &[Weight; 3] {
        self.mats[i].as_ref().expect("wait for an expert before reading it")
    }

    /// How many experts were requested.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

impl Drop for Experts<'_> {
    fn drop(&mut self) {
        // The views go before the pins: nothing reads a slot once it can
        // be evicted.
        self.mats.clear();
        if let Some(c) = &self.store.cache {
            c.inner.unpin(&self.slots);
        }
    }
}

/// `path` opened for direct I/O, unless `AETHER_EXPERT_DIRECT=0` or the
/// file system refuses it.
fn open_direct(path: &Path) -> Option<File> {
    let want = std::env::var("AETHER_EXPERT_DIRECT").map_or(true, |v| v != "0");
    if want { std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path).ok() } else { None }
}

/// Direct I/O's alignment of file offsets, lengths and buffers.
const ALIGN: usize = 4096;

const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Status {
    Free,
    Loading,
    Ready,
}

/// Slots of one size: the cache cuts its budget into one run of slots per
/// class, and a layer's experts go only to its class's slots (each class
/// its own LRU), so a layer of smaller experts does not take slots sized
/// for the largest (MiniCPM5 Q4_K_M: 13 layers of 2.04 MB experts, their
/// down matrix in Q6_K, and 14 of 1.77 MB).
#[derive(Debug, Clone, PartialEq, Eq)]
struct SlotClass {
    /// Bytes of a slot, and where each matrix's region starts in it (from
    /// the model file; from a pack a slot holds one record whole).
    bytes: usize,
    region: [usize; 3],
    /// MoE layers of this class.
    layers: usize,
    /// The class's slots: `start..start + len`, at byte `off` of the arena.
    start: usize,
    len: usize,
    off: usize,
}

/// Whether slots are sized per class of layer (default) or all for the
/// largest expert, as before: `AETHER_EXPERT_SLOT_CLASSES=0`.
fn slot_classes_enabled() -> bool {
    std::env::var("AETHER_EXPERT_SLOT_CLASSES").map_or(true, |v| v != "0")
}

/// The slot classes of `layers` (slots not yet counted) and each layer's
/// class (0 for a dense layer). From the model file, a slot has a region
/// per matrix: the matrix plus room to read from the 4 KiB boundary before
/// it to the one after; from a pack, a slot is one record. With `classes`
/// off, one class sized for the largest of each.
fn slot_classes(layers: &[Option<LayerExperts>], pack: Option<&PackLayout>, classes: bool) -> (Vec<SlotClass>, Vec<usize>) {
    let widest = |k: usize| layers.iter().flatten().map(|l| l.parts[k].bytes).max().unwrap_or(0);
    let shape = |l: usize, le: &LayerExperts| -> (usize, [usize; 3]) {
        if let Some(p) = pack {
            let largest = p.record.iter().copied().max().unwrap_or(0);
            return (if classes { p.record[l] } else { largest }, [0; 3]);
        }
        let mut region = [0; 3];
        let mut at = 0;
        for (k, r) in region.iter_mut().enumerate() {
            *r = at;
            let bytes = if classes { le.parts[k].bytes } else { widest(k) };
            at += (bytes + 2 * ALIGN).next_multiple_of(ALIGN);
        }
        (at, region)
    };
    let mut out: Vec<SlotClass> = Vec::new();
    let mut of = vec![0; layers.len()];
    for (l, le) in layers.iter().enumerate() {
        let Some(le) = le else { continue };
        let (bytes, region) = shape(l, le);
        let c = match out.iter().position(|c| c.bytes == bytes && c.region == region) {
            Some(c) => c,
            None => {
                out.push(SlotClass { bytes, region, layers: 0, start: 0, len: 0, off: 0 });
                out.len() - 1
            }
        };
        out[c].layers += 1;
        of[l] = c;
    }
    (out, of)
}

/// Cuts `budget` bytes among `classes` so that every MoE layer gets as many
/// slots as any other: a class gets `budget · layers / Σ slot bytes over
/// all layers` slots (rounded down).
fn split(classes: &mut [SlotClass], budget: usize) {
    let per_layer: usize = classes.iter().map(|c| c.bytes * c.layers).sum();
    let (mut start, mut off) = (0, 0);
    for c in classes.iter_mut() {
        c.len = (budget as u128 * c.layers as u128 / per_layer.max(1) as u128) as usize;
        c.start = start;
        c.off = off;
        start += c.len;
        off += c.len * c.bytes;
    }
}

/// The smallest budget [`split`] gives at least `per_class` slots in every
/// class.
fn min_budget(classes: &[SlotClass], per_class: usize) -> usize {
    let per_layer: usize = classes.iter().map(|c| c.bytes * c.layers).sum();
    classes.iter().map(|c| (per_class * per_layer).div_ceil(c.layers)).max().unwrap_or(0)
}

/// The cache's bookkeeping, under one lock.
struct State {
    /// The expert (global key: layer · experts + e) in each slot.
    slot_key: Vec<u32>,
    /// The slot of each expert key, or [`NONE`].
    key_slot: Vec<u32>,
    status: Vec<Status>,
    pins: Vec<u32>,
    /// When each slot was last used, for LRU eviction.
    used: Vec<u64>,
    tick: u64,
    /// The first read that failed: every later wait reports it.
    error: Option<String>,
}

/// A slot to read: (slot, key).
struct Queue {
    jobs: VecDeque<(usize, u32)>,
    stop: bool,
}

struct Inner {
    arena: Arc<Mmap>,
    /// The slots' sizes ([`SlotClass`]) and each layer's class.
    classes: Vec<SlotClass>,
    layer_class: Vec<usize>,
    slots: usize,
    layers: Vec<Option<LayerExperts>>,
    experts: usize,
    /// The model file, opened for direct I/O where the file system allows
    /// it, and plainly.
    direct: Option<File>,
    plain: File,
    /// Read from this expert pack instead, when there is one.
    pack: Option<Pack>,
    state: Mutex<State>,
    ready: Condvar,
    queue: Mutex<Queue>,
    work: Condvar,
    hits: AtomicU64,
    misses: AtomicU64,
    prefetched: AtomicU64,
    bytes_read: AtomicU64,
    cancelled: AtomicU64,
    wait_ns: AtomicU64,
    skipped: AtomicU64,
}

/// The expert cache: slots in anonymous memory and the threads that fill
/// them. Dropping it stops the threads.
struct ExpertCache {
    inner: Arc<Inner>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl ExpertCache {
    #[allow(clippy::too_many_arguments)]
    fn new(
        path: &Path,
        layers: &[Option<LayerExperts>],
        experts: usize,
        budget: usize,
        io_threads: usize,
        io_cores: &[usize],
        pack: Option<Pack>,
    ) -> io::Result<ExpertCache> {
        let (mut classes, layer_class) = slot_classes(layers, pack.as_ref().map(|p| &p.layout), slot_classes_enabled());
        split(&mut classes, budget);
        let slots = classes.iter().map(|c| c.len).sum();
        let bytes = classes.iter().map(|c| c.len * c.bytes).sum::<usize>();
        let arena = Arc::new(Mmap::anonymous(bytes.max(ALIGN))?);
        let direct = open_direct(path);
        let n_keys = layers.len() * experts;
        let inner = Arc::new(Inner {
            arena,
            classes,
            layer_class,
            slots,
            layers: layers.to_vec(),
            experts,
            direct,
            plain: File::open(path)?,
            pack,
            state: Mutex::new(State {
                slot_key: vec![NONE; slots],
                key_slot: vec![NONE; n_keys],
                status: vec![Status::Free; slots],
                pins: vec![0; slots],
                used: vec![0; slots],
                tick: 0,
                error: None,
            }),
            ready: Condvar::new(),
            queue: Mutex::new(Queue { jobs: VecDeque::new(), stop: false }),
            work: Condvar::new(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            prefetched: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            cancelled: AtomicU64::new(0),
            wait_ns: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
        });
        let threads = (0..io_threads)
            .map(|i| {
                let inner = Arc::clone(&inner);
                let cores = io_cores.to_vec();
                std::thread::Builder::new().name(format!("aether-experts-{i}")).spawn(move || {
                    if !cores.is_empty() {
                        // Unpinned is slower, not wrong.
                        let _ = crate::sys::affinity::pin_current_thread(&cores);
                    }
                    inner.serve()
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        Ok(ExpertCache { inner, threads })
    }
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        self.inner.queue.lock().unwrap().stop = true;
        self.inner.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

impl Inner {
    /// The class of `slot`.
    fn class_of(&self, slot: usize) -> &SlotClass {
        self.classes.iter().find(|c| (c.start..c.start + c.len).contains(&slot)).expect("a slot belongs to a class")
    }

    /// Where `slot` starts in the arena.
    fn slot_off(&self, slot: usize) -> usize {
        let c = self.class_of(slot);
        c.off + (slot - c.start) * c.bytes
    }

    /// The slots experts of the layer whose keys start at `base` go to.
    fn range(&self, base: usize) -> std::ops::Range<usize> {
        let c = &self.classes[self.layer_class[base / self.experts]];
        c.start..c.start + c.len
    }

    fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            prefetched: self.prefetched.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            cancelled: self.cancelled.load(Ordering::Relaxed),
            wait_ns: self.wait_ns.load(Ordering::Relaxed),
            skipped: self.skipped.load(Ordering::Relaxed),
        }
    }

    fn reset_stats(&self) {
        for a in [&self.hits, &self.misses, &self.prefetched, &self.bytes_read, &self.cancelled, &self.wait_ns, &self.skipped] {
            a.store(0, Ordering::Relaxed);
        }
    }

    /// The slot for `key`, pinned if `pin`: the one it is in, or the least
    /// recently used unpinned slot of `range` (its layer's class) that is
    /// not loading (a free one first), which then starts loading `key`
    /// (pushed onto `jobs`). `None` if every slot of `range` is pinned or
    /// loading. The bool says whether it was a hit.
    fn claim(st: &mut State, key: u32, pin: bool, range: std::ops::Range<usize>, jobs: &mut Vec<(usize, u32)>) -> Option<(usize, bool)> {
        st.tick += 1;
        let s = st.key_slot[key as usize];
        if s != NONE {
            let s = s as usize;
            st.used[s] = st.tick;
            st.pins[s] += u32::from(pin);
            return Some((s, true));
        }
        let victim = match range.clone().find(|&s| st.status[s] == Status::Free) {
            Some(f) => f,
            None => range.filter(|&s| st.status[s] == Status::Ready && st.pins[s] == 0).min_by_key(|&s| st.used[s])?,
        };
        let old = st.slot_key[victim];
        if old != NONE {
            st.key_slot[old as usize] = NONE;
        }
        st.slot_key[victim] = key;
        st.key_slot[key as usize] = victim as u32;
        st.status[victim] = Status::Loading;
        st.pins[victim] = u32::from(pin);
        st.used[victim] = st.tick;
        jobs.push((victim, key));
        Some((victim, false))
    }

    /// Queues reads: at the back, or (`urgent`, a layer's own misses) at
    /// the front, before any read-ahead still waiting, in their order.
    fn submit(&self, jobs: Vec<(usize, u32)>, urgent: bool) {
        if jobs.is_empty() {
            return;
        }
        let mut q = self.queue.lock().unwrap();
        if urgent {
            for j in jobs.into_iter().rev() {
                q.jobs.push_front(j);
            }
        } else {
            q.jobs.extend(jobs);
        }
        drop(q);
        self.work.notify_all();
    }

    /// Drops the queued, not yet started, read-ahead (unpinned reads) of
    /// keys `base..base + experts` that are not in `ids` (the layer chose
    /// otherwise), freeing their slots, and moves those that are in `ids` to
    /// the front. Under the
    /// state lock (taken before the queue's, as in [`Inner::request`]).
    fn settle(&self, st: &mut State, base: usize, ids: &[usize]) {
        let mut q = self.queue.lock().unwrap();
        let range = base..base + self.experts;
        let mut wanted = Vec::new();
        let mut dropped = 0;
        q.jobs.retain(|&(slot, key)| {
            let k = key as usize;
            if !range.contains(&k) {
                return true;
            }
            if st.pins[slot] > 0 {
                // An earlier request's read (a prompt asks in groups).
                return true;
            }
            if ids.contains(&(k - base)) {
                wanted.push((slot, key));
            } else {
                st.status[slot] = Status::Free;
                st.slot_key[slot] = NONE;
                st.key_slot[k] = NONE;
                st.used[slot] = 0;
                dropped += 1;
            }
            false
        });
        for j in wanted.into_iter().rev() {
            q.jobs.push_front(j);
        }
        drop(q);
        if dropped > 0 {
            self.prefetched.fetch_sub(dropped, Ordering::Relaxed);
            self.cancelled.fetch_add(dropped, Ordering::Relaxed);
            // A request may be waiting for a slot.
            self.ready.notify_all();
        }
    }

    /// Pins `ids` (keys `base + id`), queueing the misses; waits for a slot
    /// to free up when every one is pinned or loading.
    fn request(&self, base: usize, ids: &[usize]) -> Vec<usize> {
        let mut slots = Vec::with_capacity(ids.len());
        let mut jobs = Vec::new();
        let mut st = self.state.lock().unwrap();
        self.settle(&mut st, base, ids);
        for &e in ids {
            let key = (base + e) as u32;
            loop {
                if let Some((s, hit)) = Self::claim(&mut st, key, true, self.range(base), &mut jobs) {
                    (if hit { &self.hits } else { &self.misses }).fetch_add(1, Ordering::Relaxed);
                    slots.push(s);
                    break;
                }
                // Every slot is pinned or loading: hand over what is queued
                // and wait for one to come free.
                self.submit(std::mem::take(&mut jobs), true);
                st = self.ready.wait(st).unwrap();
            }
        }
        drop(st);
        self.submit(jobs, true);
        slots
    }

    fn prefetch(&self, base: usize, ids: &[usize]) {
        let mut jobs = Vec::new();
        let mut st = self.state.lock().unwrap();
        for &e in ids {
            let key = (base + e) as u32;
            if st.key_slot[key as usize] != NONE {
                continue;
            }
            if Self::claim(&mut st, key, false, self.range(base), &mut jobs).is_none() {
                break;
            }
        }
        drop(st);
        self.prefetched.fetch_add(jobs.len() as u64, Ordering::Relaxed);
        self.submit(jobs, false);
    }

    fn is_ready(&self, slot: usize) -> bool {
        self.state.lock().unwrap().status[slot] == Status::Ready
    }

    /// Waits until one of `slots` (pinned, so loading or ready) is ready,
    /// adding the time to `wait_ns`.
    fn wait_any(&self, slots: &[usize]) {
        let mut st = self.state.lock().unwrap();
        let ready = |st: &State| slots.iter().any(|&s| st.status[s] == Status::Ready);
        if !ready(&st) && st.error.is_none() {
            let t0 = std::time::Instant::now();
            while !ready(&st) && st.error.is_none() {
                st = self.ready.wait(st).unwrap();
            }
            self.wait_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if let Some(e) = &st.error {
            panic!("reading experts from the model file failed: {e}");
        }
    }

    fn unpin(&self, slots: &[usize]) {
        let mut st = self.state.lock().unwrap();
        for &s in slots {
            st.pins[s] -= 1;
        }
        drop(st);
        // A request may be waiting for an unpinned slot.
        self.ready.notify_all();
    }

    /// An I/O thread: reads queued slots until the cache is dropped.
    fn serve(&self) {
        loop {
            let (slot, key) = {
                let mut q = self.queue.lock().unwrap();
                loop {
                    if q.stop {
                        return;
                    }
                    if let Some(j) = q.jobs.pop_front() {
                        break j;
                    }
                    q = self.work.wait(q).unwrap();
                }
            };
            let result = self.load(slot, key as usize);
            let mut st = self.state.lock().unwrap();
            match result {
                Ok(()) => st.status[slot] = Status::Ready,
                Err(e) => {
                    st.error.get_or_insert_with(|| e.to_string());
                    st.status[slot] = Status::Free;
                    st.key_slot[key as usize] = NONE;
                    st.slot_key[slot] = NONE;
                }
            }
            drop(st);
            self.ready.notify_all();
        }
    }

    /// Reads expert `key`'s three matrices into `slot`: for each, the
    /// 4 KiB-aligned span around it, to the start of its region (so the
    /// matrix lands at `region + offset % 4096`).
    fn load(&self, slot: usize, key: usize) -> io::Result<()> {
        let (layer, e) = (key / self.experts, key % self.experts);
        if let Some(p) = &self.pack {
            let len = p.layout.record[layer];
            let start = p.layout.base[layer] + e * len;
            // SAFETY: as below; a record fits a slot of its layer's class
            // (sized for the record) and is whole 4 KiB blocks at a 4 KiB
            // offset.
            let buf = unsafe { std::slice::from_raw_parts_mut(self.arena.as_mut_ptr().add(self.slot_off(slot)), len) };
            Self::read_span(&p.direct, &p.plain, buf, start, len)?;
            self.bytes_read.fetch_add(len as u64, Ordering::Relaxed);
            return Ok(());
        }
        let le = self.layers[layer].as_ref().expect("a key names a MoE layer");
        for (k, t) in le.parts.iter().enumerate() {
            let at = t.at(e);
            let (start, end) = (at / ALIGN * ALIGN, (at + t.bytes).next_multiple_of(ALIGN));
            let dst = self.slot_off(slot) + self.class_of(slot).region[k];
            // SAFETY: the slot is loading, so no view of it exists and no
            // other thread writes it (one job per slot); the span fits its
            // region (sized for its class's matrix plus two alignments), and
            // the arena is a private read-write mapping.
            let buf = unsafe { std::slice::from_raw_parts_mut(self.arena.as_mut_ptr().add(dst), end - start) };
            Self::read_span(&self.direct, &self.plain, buf, start, at + t.bytes - start)?;
            self.bytes_read.fetch_add((end - start) as u64, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Fills `buf` from file offset `start` until at least `need` bytes are
    /// in (direct I/O reads whole aligned blocks; the last can be short at
    /// the end of the file).
    fn read_span(direct: &Option<File>, plain: &File, buf: &mut [u8], start: usize, need: usize) -> io::Result<()> {
        let mut done = 0;
        while done < need {
            let r = match direct {
                Some(f) => f.read_at(&mut buf[done..], (start + done) as u64),
                None => plain.read_at(&mut buf[done..], (start + done) as u64),
            };
            match r {
                Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the model file ends inside an expert")),
                Ok(n) => done += n,
                // A file system that takes O_DIRECT at open but not this
                // read: the plain descriptor does it.
                Err(e) if e.raw_os_error() == Some(libc::EINVAL) && direct.is_some() => {
                    let n = plain.read_at(&mut buf[done..], (start + done) as u64)?;
                    if n == 0 {
                        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the model file ends inside an expert"));
                    }
                    done += n;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(norm: bool, scale: f32) -> MoeShape {
        MoeShape { first: 0, experts: 8, used: 3, ff: 4, norm, scale }
    }

    /// The router against a direct computation: sigmoid scores, the three
    /// largest biased ones in order (the bias changes the choice, not the
    /// weights), normalized and scaled; equal values keep index order.
    #[test]
    fn route_picks_biased_top_k_with_unbiased_weights() {
        let raw = [0.5f32, -1.0, 2.0, 0.0, 1.0, -0.5, 0.25, 3.0];
        let bias = [0.0f32, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0];
        let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
        let mut logits = raw;
        let (mut chosen, mut w) = ([0usize; 3], [0f32; 3]);
        route(&shape(true, 2.5), &mut logits, Some(&bias), &mut chosen, &mut w);
        // biased: 0.62, 3.27, 0.88, 0.5, 0.73, 0.38, 0.56, -4.05
        assert_eq!(chosen, [1, 2, 4]);
        let s = [sig(-1.0), sig(2.0), sig(1.0)];
        let sum: f32 = s.iter().sum();
        for (got, want) in w.iter().zip(s) {
            assert!((got - want / sum * 2.5).abs() < 1e-6, "{got} vs {}", want / sum * 2.5);
        }
        // Ties: equal scores keep index order; no norm, scale 1.
        let mut flat = [0.0f32; 8];
        route(&shape(false, 1.0), &mut flat, None, &mut chosen, &mut w);
        assert_eq!((chosen, w), ([0, 1, 2], [0.5; 3]));
    }

    const MINICPM5: &str = "minicpm5/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf";

    fn minicpm5() -> Option<crate::model::transformer::Transformer> {
        let path = crate::testutil::host_golden(MINICPM5)?;
        let (c, w, _) = crate::model::gguf::load(&path, 256).unwrap();
        let mut m = crate::model::transformer::Transformer::new(c, w);
        m.set_pool(crate::pool::ThreadPool::new(&[0, 1, 2, 3]).unwrap());
        Some(m)
    }

    /// The file's shapes as llama.cpp reads them (`llama-cli`'s model
    /// print): 28 layers, the first dense; 160 experts of 512, 16 used, a
    /// shared expert of 512; the sigmoid router's normalized weights times
    /// 3.66; an element-wise attention gate.
    #[test]
    fn minicpm5_loads() {
        let Some(m) = minicpm5() else { return };
        let c = &m.config;
        let moe = c.moe.unwrap();
        assert_eq!((moe.first, moe.experts, moe.used, moe.ff, moe.norm, moe.scale), (1, 160, 16, 512, true, 3.66));
        assert_eq!((c.n_layers, c.dim, c.n_heads, c.n_kv_heads, c.head_dim), (28, 2048, 32, 2, 128));
        assert!(c.gate_elems && c.is_moe(1) && !c.is_moe(0));
        assert_eq!((c.hidden_of(0), c.hidden_of(1), c.hidden_of(27)), (8192, 512, 512));
        let x = m.weights.experts.as_ref().unwrap();
        assert!(x.layer(0).is_none() && x.layer(27).is_some());
        // 27 layers × 160 experts of gate, up (Q4_K) and down (Q4_K or Q6_K).
        assert!((8.0e9..8.5e9).contains(&(x.total_bytes() as f64)), "{}", x.total_bytes());
        assert!(m.weights.layers[1].moe.as_ref().unwrap().bias.is_some());
    }

    /// Experts read through a cache give the resident model's logits bit
    /// for bit, for a prompt and for decode steps after it, whatever the
    /// budget: the smallest (one token's experts a layer, so every layer evicts and
    /// nothing is read ahead), a small one, and one that holds a few layers;
    /// from the model file and from its expert pack.
    #[test]
    fn minicpm5_cache_matches_resident_bit_for_bit() {
        let Some(mut want) = minicpm5() else { return };
        let prompt: Vec<usize> = (0..21).map(|i| 1000 + 997 * i).collect();
        let run = |m: &mut crate::model::transformer::Transformer| {
            let mut logits = vec![m.forward_batch(&prompt, 0).to_vec()];
            let mut tok = argmax(logits.last().unwrap());
            for pos in prompt.len()..prompt.len() + 5 {
                logits.push(m.forward(tok, pos).to_vec());
                tok = argmax(logits.last().unwrap());
            }
            logits
        };
        let resident = run(&mut want);
        drop(want);
        // The model file, then its expert pack (written next to it once).
        let pack = crate::testutil::host_golden(MINICPM5).unwrap().with_extension("experts");
        if !pack.exists() {
            minicpm5().unwrap().weights.experts.as_ref().unwrap().write_pack(&pack).unwrap();
        }
        for (slots, from) in [(16, None), (40, None), (400, None), (16, Some(&pack)), (400, Some(&pack))] {
            let from = from.map(PathBuf::as_path);
            let mut m = minicpm5().unwrap();
            // `slots` for the layers of the class with the fewest.
            let budget = m.weights.experts.as_ref().unwrap().min_budget(slots, from.is_some());
            m.stream_experts(budget, 3, from).unwrap();
            let x = m.weights.experts.as_ref().unwrap();
            assert_eq!((1..28).map(|l| x.layer_slots(l)).min(), Some(slots));
            assert!(x.cache_bytes() <= budget);
            let got = run(&mut m);
            for (step, (g, w)) in got.iter().zip(&resident).enumerate() {
                assert!(g.iter().zip(w).all(|(a, b)| a.to_bits() == b.to_bits()), "{slots} slots, {from:?}: the logits of step {step} differ");
            }
            let st = m.weights.experts.as_ref().unwrap().stats().unwrap();
            assert!(st.misses > 0 && st.bytes_read > 0, "{st:?}");
            eprintln!("{slots} slots, {from:?}: {st:?}");
        }
    }

    /// OpenBMB's trained expert predictor (hostdata/minicpm5/predictor/,
    /// from openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF) only changes what is
    /// read ahead: the logits stay the same bits, and fewer of the experts a
    /// token needs are missing when it asks (the traces: 70 against 62
    /// stalls a token at 2 GB). A file that is not a predictor is refused.
    #[test]
    fn minicpm5_predictor_reads_ahead_and_changes_nothing() {
        let Some(model) = crate::testutil::host_golden(MINICPM5) else { return };
        let pred = model.parent().unwrap().parent().unwrap().join("predictor/MiniCPM5-15B-A2_5B-expert_prefetch_predictor.safetensors");
        if !pred.exists() {
            eprintln!("skipping: {} not found", pred.display());
            return;
        }
        let prompt: Vec<usize> = (0..21).map(|i| 1000 + 997 * i).collect();
        let run = |with: bool| {
            let mut m = minicpm5().unwrap();
            let budget = m.weights.experts.as_ref().unwrap().min_budget(200, false);
            m.stream_experts(budget, 3, None).unwrap();
            if with {
                m.load_expert_predictor(&pred).unwrap();
            }
            let mut logits = vec![m.forward_batch(&prompt, 0).to_vec()];
            let mut tok = argmax(logits.last().unwrap());
            for pos in prompt.len()..prompt.len() + 24 {
                logits.push(m.forward(tok, pos).to_vec());
                tok = argmax(logits.last().unwrap());
            }
            (logits, m.weights.experts.as_ref().unwrap().stats().unwrap())
        };
        let (want, plain) = run(false);
        let (got, trained) = run(true);
        for (step, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(g.iter().zip(w).all(|(a, b)| a.to_bits() == b.to_bits()), "the logits of step {step} differ with the predictor");
        }
        eprintln!("router's guess: {plain:?}\ntrained:        {trained:?}");
        assert!(trained.misses < plain.misses, "the predictor should leave fewer misses: {} against {}", trained.misses, plain.misses);
        let mut m = minicpm5().unwrap();
        m.stream_experts(m.weights.experts.as_ref().unwrap().min_budget(16, false), 1, None).unwrap();
        let e = m.load_expert_predictor(&model).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::InvalidData, "{e}");
    }

    /// The budget is cut so every layer gets as many slots as any other,
    /// within it; [`min_budget`] is the least that gives each class enough.
    #[test]
    fn split_gives_every_layer_the_same_slots() {
        let class = |bytes, layers| SlotClass { bytes, region: [0; 3], layers, start: 0, len: 0, off: 0 };
        // MiniCPM5 Q4_K_M from its pack: 13 layers of 2039808-byte records, 14 of 1769472.
        let mut c = vec![class(2039808, 13), class(1769472, 14)];
        split(&mut c, 2000 << 20);
        assert_eq!((c[0].len / 13, c[1].len / 14), (40, 40));
        assert_eq!((c[1].start, c[1].off), (c[0].len, c[0].len * c[0].bytes));
        assert!(c.iter().map(|k| k.len * k.bytes).sum::<usize>() <= 2000 << 20);
        // One size for all (AETHER_EXPERT_SLOT_CLASSES=0): 1028 slots.
        let mut one = vec![class(2039808, 27)];
        split(&mut one, 2000 << 20);
        assert_eq!(one[0].len, 1028);
        for n in [16, 17, 1000] {
            let b = min_budget(&c, n);
            split(&mut c, b);
            assert!(c.iter().all(|k| k.len >= n));
            split(&mut c, b - 1);
            assert!(c.iter().any(|k| k.len < n));
        }
    }

    /// A pack is checked against the model: one whose header says another
    /// file (here, the right header but a cut file) is refused.
    #[test]
    fn minicpm5_pack_is_checked() {
        let Some(mut m) = minicpm5() else { return };
        let pack = crate::testutil::host_golden(MINICPM5).unwrap().with_extension("experts");
        let Ok(f) = File::open(&pack) else { return };
        let dir = std::env::temp_dir().join(format!("aether-pack-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cut = dir.join("cut.experts");
        let mut head = vec![0; 1 << 20];
        f.read_exact_at(&mut head, 0).unwrap();
        std::fs::write(&cut, &head).unwrap();
        let e = m.stream_experts(64 << 20, 1, Some(&cut)).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::InvalidData, "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter().enumerate().fold(0, |b, (i, &x)| if x > v[b] { i } else { b })
    }
}
