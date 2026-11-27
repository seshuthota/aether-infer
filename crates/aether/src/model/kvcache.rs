//! The CPU KV cache's storage (`plans/kv-cache.md`): f32 as before, or f16
//! (half the memory and half the bytes attention reads each token, as
//! llama.cpp's default cache). Rows are written once, from f32
//! ([`KvBuf::store`]), and read by the attention kernels through
//! [`crate::kernels::KvRow`].

use crate::aligned::AlignedBuf;
use crate::kernels::kv::{F16Row, KvRow, f32_to_f16};

/// The element format of a CPU KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCache {
    /// 4 bytes an element: every result as before this option existed.
    #[default]
    F32,
    /// 2 bytes an element, rounded to nearest (ties to even) on store.
    F16,
}

impl KvCache {
    /// llama.cpp's name for it (`-ctk` / `-ctv`).
    pub fn name(self) -> &'static str {
        match self {
            KvCache::F32 => "f32",
            KvCache::F16 => "f16",
        }
    }

    /// Bytes per element.
    pub fn bytes(self) -> usize {
        match self {
            KvCache::F32 => 4,
            KvCache::F16 => 2,
        }
    }
}

/// Keys or values of a cache, or a staging copy of some rows of one.
pub enum KvBuf {
    F32(AlignedBuf),
    F16(Vec<u16>),
}

impl KvBuf {
    pub fn zeros(kind: KvCache, n: usize) -> KvBuf {
        match kind {
            KvCache::F32 => KvBuf::F32(AlignedBuf::zeros(n)),
            KvCache::F16 => KvBuf::F16(vec![0; n]),
        }
    }

    pub fn kind(&self) -> KvCache {
        match self {
            KvBuf::F32(_) => KvCache::F32,
            KvBuf::F16(_) => KvCache::F16,
        }
    }

    /// Elements held.
    pub fn len(&self) -> usize {
        match self {
            KvBuf::F32(b) => b.len(),
            KvBuf::F16(b) => b.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Writes `x` at element `at`, in this buffer's format.
    pub fn store(&mut self, at: usize, x: &[f32]) {
        match self {
            KvBuf::F32(b) => b[at..at + x.len()].copy_from_slice(x),
            KvBuf::F16(b) => f32_to_f16(&mut b[at..at + x.len()], x),
        }
    }

    /// Copies `len` elements from `src` at `from` to `at` (both buffers in
    /// the same format: no rounding).
    pub fn copy_from(&mut self, at: usize, src: &KvBuf, from: usize, len: usize) {
        match (self, src) {
            (KvBuf::F32(d), KvBuf::F32(s)) => d[at..at + len].copy_from_slice(&s[from..from + len]),
            (KvBuf::F16(d), KvBuf::F16(s)) => d[at..at + len].copy_from_slice(&s[from..from + len]),
            _ => panic!("KV buffers of different formats"),
        }
    }

    /// Element `i` as f32 (tests and the cache's export).
    pub fn at(&self, i: usize) -> f32 {
        match self {
            KvBuf::F32(b) => b[i],
            KvBuf::F16(b) => F16Row(&b[i..=i]).at(0),
        }
    }

    /// The elements from `from` on, for the attention kernels.
    pub fn view(&self, from: usize) -> KvView<'_> {
        match self {
            KvBuf::F32(b) => KvView::F32(&b[from..]),
            KvBuf::F16(b) => KvView::F16(F16Rows(&b[from..])),
        }
    }
}

/// A borrowed run of cache elements in either format.
#[derive(Clone, Copy)]
pub enum KvView<'a> {
    F32(&'a [f32]),
    F16(F16Rows<'a>),
}

/// Cache elements from which the attention kernels take rows.
pub trait KvRows: Copy + Send + Sync {
    type Row: KvRow;
    /// Elements `at..at + len`.
    fn row(self, at: usize, len: usize) -> Self::Row;
}

impl<'a> KvRows for &'a [f32] {
    type Row = &'a [f32];
    #[inline(always)]
    fn row(self, at: usize, len: usize) -> &'a [f32] {
        &self[at..at + len]
    }
}

/// f16 cache elements (raw bits).
#[derive(Clone, Copy)]
pub struct F16Rows<'a>(pub &'a [u16]);

impl<'a> KvRows for F16Rows<'a> {
    type Row = F16Row<'a>;
    #[inline(always)]
    fn row(self, at: usize, len: usize) -> F16Row<'a> {
        F16Row(&self.0[at..at + len])
    }
}

/// Runs `$body` with `$k` and `$v` bound to the two views' elements, one
/// monomorphised copy per format.
macro_rules! with_kv {
    ($kv:expr, $vv:expr, |$k:ident, $v:ident| $body:expr) => {
        match ($kv, $vv) {
            ($crate::model::kvcache::KvView::F32($k), $crate::model::kvcache::KvView::F32($v)) => $body,
            ($crate::model::kvcache::KvView::F16($k), $crate::model::kvcache::KvView::F16($v)) => $body,
            _ => panic!("keys and values in different formats"),
        }
    };
}
pub(crate) use with_kv;

#[cfg(test)]
mod tests {
    use super::KvCache;
    use crate::model::Transformer;
    use crate::testutil::{golden, max_errors};

    /// The f16 cache through a whole model (`plans/kv-cache.md`, C2): a
    /// prompt run batched (in `PREFILL_CHUNK` pieces, so the sliding rings
    /// are staged from a start past 0) and the same prompt one token at a
    /// time, on two caches of the same weights. On the host the two paths
    /// compute the same keys and values and sum in the same order, so with
    /// either cache every position's logits are equal bit for bit. Where
    /// they do not (the phone's kernels; stories15M's f32 weights, whose
    /// batch matmul sums in another order than the one-token matvec) the
    /// two paths' keys differ in the last bits, and the f16 store can round
    /// such a pair to neighbouring halves: there the f16 run's worst
    /// distance between decode and batch is held to that of the f32 run,
    /// with room for a few f16 roundings, and no position may be garbage
    /// (not finite, or off by the whole logit range).
    ///
    /// How far apart the two paths are off the host is not bounded per
    /// position: on the phone they differ by design (K-quant prompts take
    /// Q8_0 activations with `smmla`, decode Q8_K with `sdot`; Q8_0 blocks
    /// round scales the other way on last-bit differences), and these
    /// random tokens amplify that. Worst f32-cache distance measured on the
    /// iQOO 13 (2026-11-28): Gemma 3 270M 0.19, LFM3 0.57, Qwen2.5 0.096,
    /// stories15M 3e-6. On the host, where the two agree bit for bit, the
    /// f16 cache alone moves Gemma 3 270M's logits by 0.26. The paths are
    /// each checked against references elsewhere (the kernel goldens;
    /// transformers per model; on the phone LFM3's prompt path matches the
    /// PC's KL against BF16, 0.115, `plans/supra.md`).
    /// The f16 logits' distance from the f32 ones is printed (accuracy is
    /// C3's perplexity against llama.cpp's f16 cache).
    fn decode_matches_batch(mut batch: Transformer, n: usize, what: &str, exact: bool) {
        let exact = exact && !cfg!(target_arch = "aarch64");
        let vocab = batch.config.vocab_size;
        // Threads as the engine runs (results do not depend on them).
        let cores: Vec<usize> = crate::sys::affinity::online_cpus().unwrap().into_iter().take(6).collect();
        let pool = || crate::pool::ThreadPool::new(&cores).unwrap();
        batch.set_pool(pool());
        let ids: Vec<usize> = (0..n).map(|i| (i * 7919 + 13) % vocab).collect();
        let mut out = Vec::new();
        let mut spread = Vec::new();
        for kv in [KvCache::F32, KvCache::F16] {
            batch.set_kv_type(kv);
            let mut one = batch.share();
            one.set_pool(pool());
            assert_eq!(one.kv_type(), kv);
            let all = batch.forward_batch_logits(&ids, 0, 0).to_vec();
            let mut worst = 0f32;
            for (pos, &tok) in ids.iter().enumerate() {
                let got = one.forward(tok, pos);
                let want = &all[pos * vocab..(pos + 1) * vocab];
                if exact {
                    assert!(got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()), "{what} {kv:?} pos {pos}: decode differs from batch");
                } else {
                    let (_, rel) = max_errors(got, want);
                    worst = worst.max(rel);
                    assert!(rel < 1.0, "{what} {kv:?} pos {pos}: decode vs batch relative error {rel:.2e}");
                }
            }
            println!("{what} {kv:?}: {n} positions, decode against batch: worst relative difference {worst:.1e}");
            spread.push(worst);
            out.push(all);
        }
        // Four f16 ulps (2^-9) of room on top of four times the f32 run's.
        let room = (4.0 * spread[0]).max(1.0 / 512.0);
        assert!(spread[1] <= room, "{what}: f16 decode vs batch {:.2e}, f32 {:.2e}", spread[1], spread[0]);
        let mut worst = 0f32;
        let mut same = 0;
        for pos in 0..n {
            let (a, b) = (&out[0][pos * vocab..(pos + 1) * vocab], &out[1][pos * vocab..(pos + 1) * vocab]);
            worst = worst.max(max_errors(b, a).1);
            same += (crate::kernels::argmax(a) == crate::kernels::argmax(b)) as usize;
        }
        println!("{what}: f16 against f32 logits, worst relative difference {worst:.2e}, top token the same at {same} of {n} positions");
    }

    #[test]
    fn f16_cache_decode_matches_batch() {
        // Gemma 3: sliding layers (window 512) and head size 256.
        if let Some(p) = golden("gguf/Gemma-3-270M-it-Q8_0.gguf") {
            let (c, w, _) = crate::model::gguf::load(p, 640).unwrap();
            decode_matches_batch(Transformer::new(c, w), 600, "Gemma 3 270M Q8_0", true);
        }
        // LFM3: conv layers, full and sliding attention, head size 128.
        if let Some(p) = golden("gguf/LFM3-1.7B-Q4_K_M.gguf") {
            let (c, w, _) = crate::model::gguf::load(p, 640).unwrap();
            decode_matches_batch(Transformer::new(c, w), 600, "LFM3 1.7B Q4_K_M", true);
        }
        // Qwen2.5: grouped-query attention, head size 64.
        if let Some(p) = golden("gguf/qwen2.5-0.5b-q4_0.gguf") {
            let (c, w, _) = crate::model::gguf::load(p, 640).unwrap();
            decode_matches_batch(Transformer::new(c, w), 600, "Qwen2.5 0.5B Q4_0", true);
        }
        // stories15M: head size 48, no grouping, 256 positions, f32 weights.
        if let Some(p) = golden("models/stories15M/stories15M.bin") {
            let (c, w) = crate::model::llama2c::load(p).unwrap();
            decode_matches_batch(Transformer::new(c, w), 256, "stories15M", false);
        }
    }
}
