//! The decode step on the Hexagon DSP (`--features hexagon`): the whole
//! forward pass of one token in one call (dsp/model.c). The CPU uploads the
//! model once into a shared buffer; per token it writes the token's
//! embedding and the RoPE table, and the DSP runs every layer and the
//! classifier and finds the greedy next token.
//!
//! A prefill ([`DspModel::prefill`]) runs up to `batch` tokens through
//! every layer in one call, the matrix products on HMX (dsp/hmx.c).
//!
//! A few-token pass ([`DspModel::few`]) runs up to [`MAX_FEW`] tokens with
//! every token's logits, the products as in decode with the weights read
//! once for all of them: speculative decoding's check of its drafts.
//!
//! The matrices may be Q4_0, Q5_0, Q8_0, Q4_K or Q6_K (a `--pure` Q4_0
//! GGUF or llama.cpp's Q4_K_M mix). The prefill, on HMX, takes a matrix
//! when every run has a tile dequantizer ([`DspModel::hmx_prefill`]);
//! those five formats all do.
//!
//! Gemma 4 (per-layer shapes, shared KV, per-layer embeddings) runs its own
//! pass on the DSP (dsp/gemma.c, laid out by [`gemma`]) behind the same
//! calls: the CPU writes per token the scaled embedding, the per-layer
//! inputs and one RoPE table per (head size, θ), and the DSP does the rest.
//! LFM3's conv layers stay CPU-only.

mod gemma;
pub use gemma::GEMMA_STAGES;

use crate::kernels::hexagon::{Dsp, DspFormat, MAX_FEW, Result, Shared, repack_qx};
use crate::model::transformer::Weights;
use crate::model::{Config, RopeLayout};
use crate::weight::Weight;

fn format(w: &Weight, what: &str) -> Result<DspFormat> {
    DspFormat::of(w).ok_or_else(|| format!("{what} is {}, the DSP path needs Q4_0, Q5_0, Q8_0, Q4_K or Q6_K", w.format_name()))
}

/// The stages of the DSP's step that it times (dsp/model.c's `P_` enum):
/// each from the end of the one before to when every thread has finished
/// it. `start` is from the call's start to the threads' start.
pub const STAGES: [&str; 13] = [
    "attn norm + quantize",
    "q/k/v",
    "bias + RoPE + KV store",
    "attention + quantize",
    "wo",
    "ffn norm + quantize",
    "gate/up",
    "SwiGLU + quantize",
    "down",
    "final norm + quantize",
    "classifier",
    "argmax",
    "thread start",
];

/// Every product's weights by DMA into VTCM ([`DspModel::dma`]): 6.8 ms a
/// token on Qwen2.5-0.5B against 10.4 with `l2fetch` (results/phase-l5.md).
pub const DMA_ALL: u32 = 0x1f;

/// Byte offset of the streamed-attention counters past [`STAGES`], and how
/// many u64s each of the 8 DSP threads stores. Matches `ATTN_CY_OFF` and
/// `ATTN_CY_STRIDE` in dsp/model.c: pcycles of DMA wait, score + softmax,
/// value accumulation, barriers + merge, then exp (a subset of score),
/// then qtimer ticks of the four parts.
pub const ATTN_CY_OFF: usize = 128;
pub const ATTN_CY_STRIDE: usize = 9;
pub const ATTN_CY_PARTS: [&str; 4] = ["dma wait", "score + softmax", "value accumulate", "barriers + merge"];

/// Places byte ranges, 128-byte aligned (an HVX vector), one after another.
#[derive(Default)]
struct Layout(usize);

impl Layout {
    fn take(&mut self, bytes: usize) -> usize {
        let at = self.0;
        self.0 = (at + bytes).div_ceil(128) * 128;
        at
    }
}

/// What dsp/model.c's `desc` holds, in its order (see the enum there).
mod d {
    pub const DIM: usize = 0;
    pub const HIDDEN: usize = 1;
    pub const LAYERS: usize = 2;
    pub const HEADS: usize = 3;
    pub const KV_HEADS: usize = 4;
    pub const VOCAB: usize = 5;
    pub const SEQ_LEN: usize = 6;
    pub const HALVES: usize = 7;
    pub const EPS: usize = 8;
    pub const W_FD: usize = 9;
    pub const S_FD: usize = 10;
    pub const W_BYTES: usize = 11;
    pub const S_BYTES: usize = 12;
    pub const FINAL_NORM: usize = 13;
    pub const CLS: usize = 14;
    pub const X: usize = 15;
    pub const XB: usize = 16;
    pub const XQ: usize = 17;
    pub const QKV: usize = 18;
    pub const ATT: usize = 19;
    pub const HB: usize = 20;
    pub const LOGITS: usize = 21;
    pub const KC: usize = 22;
    pub const VC: usize = 23;
    pub const ROT: usize = 24;
    pub const PROF: usize = 25;
    pub const BATCH: usize = 26;
    pub const CLS_FMT: usize = 27;
    pub const LAYER0: usize = 28;
    // Per layer: q/k/v as three runs of (offset, format, rows), wo and its
    // format, gate/up as two runs, down and its format, norms, biases.
    pub const L_QKV: usize = 0;
    pub const L_WO: usize = 9;
    pub const L_GU: usize = 11;
    pub const L_WDOWN: usize = 17;
    pub const L_ATTN_NORM: usize = 19;
    pub const L_N: usize = 24;
}

/// Places matrices (weight, rows) of `cols` columns back to back and
/// returns their runs (offset, format, rows): one per change of format, so
/// matrices of one format are one product on the DSP. `mats` collects
/// where each goes.
fn place<'a>(wl: &mut Layout, mats: &mut Vec<(usize, &'a Weight, usize)>, parts: &[(&'a Weight, usize)], cols: usize, what: &str) -> Result<Vec<[u32; 3]>> {
    let mut runs: Vec<[u32; 3]> = Vec::new();
    for &(w, rows) in parts {
        let f = format(w, what)?;
        let at = wl.take(f.bytes(rows, cols / 32));
        mats.push((at, w, rows));
        match runs.last_mut() {
            Some(r) if r[1] == f as u32 => r[2] += rows as u32,
            _ => runs.push([at as u32, f as u32, rows as u32]),
        }
    }
    Ok(runs)
}

pub struct DspModel {
    pub config: Config,
    weights: Weights,
    /// The matrices, norms and biases, kept alive while the DSP uses them.
    _w: Shared,
    state: Shared,
    x_at: usize,
    rot_at: usize,
    logits_at: usize,
    /// The most tokens of a prefill.
    pub batch: usize,
    /// Whether the state holds logits for every token of a prefill.
    all_logits: bool,
    /// Every run has an HMX tile dequantizer: what [`DspModel::prefill`] needs.
    pub hmx_prefill: bool,
    prof_at: usize,
    pub threads: u32,
    /// Which products fetch by DMA ([`Dsp::model_decode`]); all by default.
    pub dma: u32,
    next: usize,
    /// The DSP's own time for the last step, in microseconds.
    pub last_us: u64,
    /// Gemma 4's per-token rows (dsp/gemma.c), or None for model.c's path.
    gemma: Option<gemma::Rows>,
    /// Gemma 4: long contexts' attention by blocks in VTCM (dsp/gemma.c's
    /// `PASS_STREAM`), else every layer reads its cache from DDR. On by
    /// default; off is the reference the phone checks the stream against.
    pub stream: bool,
    /// Gemma 4: the per-layer inputs on one CPU thread, not on the DSP
    /// (A/B only).
    pub ple_cpu: bool,
    /// Gemma's path: a prompt's attention on HMX (dsp/hmx_attn.h), else on
    /// HVX as decode's (A/B).
    pub hmx_attn: bool,
    /// Gemma's path: decode's norms and quantizing shared by all threads,
    /// else on one (A/B).
    pub split_rows: bool,
    /// Gemma's path: which row of the final norm's rows is the last pass's
    /// last token ([`DspModel::hidden`]).
    hidden_row: usize,
}

impl DspModel {
    /// `batch`: the most tokens of a [`DspModel::prefill`] (1 for decode
    /// only; up to ~320, what fits the DSP's VTCM); `all_logits`: room for
    /// every prefill token's logits (for perplexity), else the last's.
    pub fn new(dsp: &Dsp, config: Config, weights: Weights, threads: u32, batch: usize, all_logits: bool) -> Result<DspModel> {
        let c = &config;
        if c.has_delta() {
            return Err("Gated DeltaNet layers (Qwen3.5) are CPU-only; the DSP path is a later plan (plans/new-architectures.md)".into());
        }
        if !c.uniform() {
            return Self::new_gemma(dsp, config, weights, threads, batch, all_logits);
        }
        let (dim, kv_dim, hid, vocab) = (c.dim, c.kv_dim(), c.hidden_dim, c.vocab_size);
        let nl = weights.layers.len();

        // The weights buffer: first where everything goes, then the bytes.
        let mut wl = Layout::default();
        let mut desc = vec![0u32; d::LAYER0 + nl * d::L_N];
        let mut mats = Vec::new();
        let floats = |wl: &mut Layout, n: usize| wl.take(4 * n);
        let mut hmx_prefill = true;
        let mut runs = |o: &mut [u32], max: usize, r: Vec<[u32; 3]>| {
            // An empty slot (rows 0) is not a product. A format this loader
            // can place all dequantize into tiles; a later format would not
            // until it grew a tile function.
            hmx_prefill &= r.iter().all(|run| run[2] == 0 || DspFormat::on_hmx(run[1]));
            assert!(r.len() <= max);
            o[..3 * r.len()].copy_from_slice(r.as_flattened());
        };
        for (l, lw) in weights.layers.iter().enumerate() {
            let a = lw.attention().ok_or_else(|| format!("layer {l} is not attention"))?;
            let (wk, wv) = a.kv().ok_or_else(|| format!("layer {l} has no K/V"))?;
            let o = &mut desc[d::LAYER0 + l * d::L_N..][..d::L_N];
            let what = format!("layer {l}'s matrices");
            runs(&mut o[d::L_QKV..], 3, place(&mut wl, &mut mats, &[(&a.wq, dim), (wk, kv_dim), (wv, kv_dim)], dim, &what)?);
            runs(&mut o[d::L_WO..], 1, place(&mut wl, &mut mats, &[(&a.wo, dim)], dim, &what)?);
            runs(&mut o[d::L_GU..], 2, place(&mut wl, &mut mats, &[(&lw.w_gate, hid), (&lw.w_up, hid)], dim, &what)?);
            runs(&mut o[d::L_WDOWN..], 1, place(&mut wl, &mut mats, &[(&lw.w_down, dim)], hid, &what)?);
            for (i, n) in [dim, dim, dim, kv_dim, kv_dim].into_iter().enumerate() {
                o[d::L_ATTN_NORM + i] = floats(&mut wl, n) as u32;
            }
        }
        desc[d::FINAL_NORM] = floats(&mut wl, dim) as u32;
        let cls = weights.classifier.as_ref().unwrap_or(&weights.token_embedding);
        let mut cr = [0u32; 3];
        runs(&mut cr, 1, place(&mut wl, &mut mats, &[(cls, vocab)], dim, "the classifier")?);
        (desc[d::CLS], desc[d::CLS_FMT]) = (cr[0], cr[1]);
        let mut w = dsp.shared(wl.0)?;
        {
            let out = w.as_mut_slice::<u8>();
            let put_f32 = |out: &mut [u8], at: u32, v: &[f32]| {
                for (i, x) in v.iter().enumerate() {
                    out[at as usize + 4 * i..][..4].copy_from_slice(&x.to_le_bytes());
                }
            };
            for &(at, m, rows) in &mats {
                repack_qx(m, rows, &mut out[at..]);
            }
            for (l, lw) in weights.layers.iter().enumerate() {
                let a = lw.attention().ok_or_else(|| format!("layer {l} is not attention"))?;
                let o = desc[d::LAYER0 + l * d::L_N + d::L_ATTN_NORM..][..5].to_vec();
                put_f32(out, o[0], &lw.attn_norm);
                put_f32(out, o[1], &lw.ffn_norm);
                // No bias: zeros.
                for (at, b, n) in [(o[2], &a.bq, dim), (o[3], &a.bk, kv_dim), (o[4], &a.bv, kv_dim)] {
                    match b {
                        Some(b) => put_f32(out, at, b),
                        None => out[at as usize..][..4 * n].fill(0),
                    }
                }
            }
            put_f32(out, desc[d::FINAL_NORM], &weights.final_norm);
        }

        // The state buffer: `batch` rows of each activation, at least
        // MAX_FEW (decode uses the first); MAX_FEW Q8_0 rows, 128-byte
        // aligned; score rows for every head, and for every DSP thread in a
        // prefill (8 at most).
        let mut sl = Layout::default();
        let kv = nl * c.seq_len * kv_dim;
        let b = batch.max(1);
        let rows = b.max(MAX_FEW);
        // Same rule as model_load in dsp/model.c: the cache is f16, so round
        // the context up to 64 positions (one f16 vector), then one extra
        // vector when that is a power of two, so key rows are not a
        // power-of-two distance apart.
        let round = c.seq_len.div_ceil(64) * 64;
        let stride = if round.is_power_of_two() { round + 64 } else { round };
        for (i, n) in [
            (d::X, 4 * dim * rows),
            (d::XB, 4 * dim * rows),
            (d::XQ, MAX_FEW * (40 * hid.max(dim) / 32).div_ceil(128) * 128),
            (d::QKV, 4 * (dim + 2 * kv_dim) * rows),
            (d::ATT, 4 * c.n_heads.max(8) * stride),
            (d::HB, 4 * 2 * hid * rows),
            (d::LOGITS, 4 * vocab * if all_logits { rows } else { MAX_FEW }),
            // Keys transposed, f16: a row of every position per element.
            (d::KC, 2 * nl * kv_dim * stride),
            (d::VC, 2 * kv),
            (d::ROT, 4 * c.head_size() * rows),
            // Stage timers, then the per-thread streamed-attention counters
            // at the same offset dsp/model.c uses (ATTN_CY_OFF).
            (d::PROF, ATTN_CY_OFF + 8 * 8 * ATTN_CY_STRIDE),
        ] {
            desc[i] = sl.take(n) as u32;
        }
        let state = dsp.shared(sl.0)?;

        desc[d::DIM] = dim as u32;
        desc[d::HIDDEN] = hid as u32;
        desc[d::LAYERS] = nl as u32;
        desc[d::HEADS] = c.n_heads as u32;
        desc[d::KV_HEADS] = c.n_kv_heads as u32;
        desc[d::VOCAB] = vocab as u32;
        desc[d::SEQ_LEN] = c.seq_len as u32;
        desc[d::HALVES] = (c.rope_layout == RopeLayout::Halves) as u32;
        desc[d::EPS] = c.norm_eps.to_bits();
        desc[d::W_FD] = w.fd();
        desc[d::S_FD] = state.fd();
        desc[d::W_BYTES] = wl.0 as u32;
        desc[d::S_BYTES] = sl.0 as u32;
        desc[d::BATCH] = b as u32;
        dsp.model_load(&desc)?;
        let (x_at, rot_at, logits_at, prof_at) = (desc[d::X] as usize, desc[d::ROT] as usize, desc[d::LOGITS] as usize, desc[d::PROF] as usize);
        Ok(DspModel {
            config,
            weights,
            _w: w,
            state,
            x_at,
            rot_at,
            logits_at,
            batch: b,
            all_logits,
            hmx_prefill,
            prof_at,
            threads,
            dma: DMA_ALL,
            next: 0,
            last_us: 0,
            gemma: None,
            stream: true,
            ple_cpu: false,
            hmx_attn: true,
            split_rows: true,
            hidden_row: 0,
        })
    }

    /// Gemma 4 (dsp/gemma.c): the per-layer blocks' F32 matrices to Q8_0
    /// (as on the GPU), then [`gemma::plan`]'s layout uploaded. `batch` is
    /// capped by what HMX takes (128 tokens at Gemma's widest FFN).
    fn new_gemma(dsp: &Dsp, config: Config, mut weights: Weights, threads: u32, batch: usize, all_logits: bool) -> Result<DspModel> {
        let prof = std::env::var_os("AETHER_DSP_PROFILE").is_some();
        let t = std::time::Instant::now();
        let lap = |what: &str| {
            if prof {
                eprintln!("dsp load: {what} at {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
            }
        };
        weights.ple_to_q8_0(&config);
        weights.ple_table_to_q8_0(config.dim);
        lap("ple to q8_0");
        let (mut desc, w, state, b, hmx, rows) = {
            let p = gemma::plan(&config, &weights, batch, all_logits)?;
            lap("plan");
            let mut w = dsp.shared(p.w_bytes)?;
            lap(&format!("shared weights buffer, {} MB", p.w_bytes >> 20));
            let out = w.as_mut_slice::<u8>();
            for &(at, m, rows) in &p.mats {
                repack_qx(m, rows, &mut out[at..]);
            }
            lap("repack");
            for &(at, v) in &p.vecs {
                for (i, x) in v.iter().enumerate() {
                    out[at + 4 * i..][..4].copy_from_slice(&x.to_le_bytes());
                }
            }
            for (at, v) in &p.owned {
                for (i, x) in v.iter().enumerate() {
                    out[at + 4 * i..][..4].copy_from_slice(&x.to_le_bytes());
                }
            }
            let state = dsp.shared(p.s_bytes)?;
            (p.desc, w, state, p.batch, p.hmx, p.rows)
        };
        desc[gemma::g::W_FD] = w.fd();
        desc[gemma::g::S_FD] = state.fd();
        lap("vectors and the state buffer");
        dsp.gemma_load(&desc)?;
        lap("gemma_load on the DSP");
        Ok(DspModel {
            config,
            weights,
            _w: w,
            state,
            x_at: rows.x_at,
            rot_at: rows.rot_at,
            logits_at: rows.logits_at,
            batch: b,
            all_logits,
            hmx_prefill: hmx,
            prof_at: rows.prof_at,
            threads,
            dma: DMA_ALL,
            next: 0,
            last_us: 0,
            gemma: Some(rows),
            stream: true,
            ple_cpu: false,
            hmx_attn: true,
            split_rows: true,
            hidden_row: 0,
        })
    }

    /// The names of the stages [`DspModel::take_profile`] returns, in its
    /// order: [`STAGES`], or [`GEMMA_STAGES`] for Gemma 4.
    pub fn stages(&self) -> &'static [&'static str] {
        if self.gemma.is_some() { &GEMMA_STAGES } else { &STAGES }
    }

    /// Sets a switch by its name, for the A/B of the benches: `no-stream`,
    /// `ple-cpu`, `hvx-attn`, `one-thread-rows`. False: no such switch.
    pub fn switch(&mut self, name: &str) -> bool {
        match name {
            "no-stream" => self.stream = false,
            "ple-cpu" => self.ple_cpu = true,
            "hvx-attn" => self.hmx_attn = false,
            "one-thread-rows" => self.split_rows = false,
            _ => return false,
        }
        true
    }

    /// Whether the DSP makes the per-layer inputs from the table's rows.
    fn ple_on_dsp(&self) -> bool {
        !self.ple_cpu && self.gemma.as_ref().is_some_and(|g| g.ple_proj)
    }

    /// A Gemma pass of `n` tokens (rows written) with dsp/gemma.c's flags;
    /// the stream flag added when on.
    fn gemma_pass(&mut self, dsp: &Dsp, pos: usize, n: usize, flags: u32, dma: u32) -> Result<()> {
        let ple = if self.ple_on_dsp() { gemma::PASS_PLE } else { 0 };
        let hattn = if self.hmx_attn { gemma::PASS_HATTN } else { 0 };
        let rows = if self.split_rows { 0 } else { gemma::PASS_ROWS };
        let flags = flags | ple | hattn | rows | if self.stream { gemma::PASS_STREAM } else { 0 };
        let (next, us) = dsp.gemma_pass(pos as u32, n as u32, self.threads, flags, dma)?;
        self.next = next as usize;
        self.last_us = us;
        self.hidden_row = if flags & gemma::PASS_ALL != 0 { n - 1 } else { 0 };
        Ok(())
    }

    /// The last pass's last token's hidden state after the final norm (what
    /// the classifier read), as [`crate::model::Transformer::hidden`]; on
    /// Gemma's path (Gemma 4, LFM3) only.
    pub fn hidden(&self) -> Option<&[f32]> {
        let g = self.gemma.as_ref()?;
        let dim = self.config.dim;
        Some(&self.state.as_slice::<f32>()[g.xb_at / 4 + self.hidden_row * dim..][..dim])
    }

    /// Copies the KV cache of positions `0..n` (f16 on the DSP, keys
    /// transposed) and LFM3's conv states into `cpu`, through the CPU
    /// cache's rings: after this the CPU decodes from position `n`. Gemma's
    /// path only; `n` is the positions the passes so far have fed.
    pub fn download_cache(&self, dsp: &Dsp, cpu: &mut crate::model::transformer::Transformer, n: usize) -> Result<()> {
        let g = self.gemma.as_ref().ok_or("the cache hand-off runs on Gemma's DSP path (Gemma 4, LFM3) only")?;
        assert!(n > 0 && n <= self.config.seq_len, "{n} positions, seq_len {}", self.config.seq_len);
        // The DSP's last writes may still be in its cache.
        dsp.sync(&self.state, self.state.as_slice::<u8>().len())?;
        let half = self.state.as_slice::<u16>();
        let f16 = crate::format::safetensors::f16_to_f32;
        let (mut k, mut v) = (Vec::new(), Vec::new());
        for l in 0..self.config.n_layers {
            if let Some((kc, vc)) = g.cache[l] {
                let Some((_, rows, kv)) = cpu.cache_place(l) else {
                    return Err(format!("layer {l}: the CPU's KV cache has no rows"));
                };
                // The CPU keeps `min(n, rows)` positions (a sliding ring);
                // the DSP keeps all n. Feed the tail.
                let first = n - rows.min(n);
                let (kc, vc, s) = (kc / 2, vc / 2, g.kv_stride);
                k.clear();
                v.clear();
                for p in first..n {
                    k.extend((0..kv).map(|e| f16(half[kc + e * s + p])));
                    v.extend(half[vc + p * kv..][..kv].iter().map(|&h| f16(h)));
                }
                cpu.put_kv_range(l, n, &k, &v);
            }
            if let Some(at) = g.conv[l] {
                cpu.put_conv_state(l, &self.state.as_slice::<f32>()[at..at + 6 * self.config.dim]);
            }
        }
        Ok(())
    }

    /// [`DspModel::forward`] of a given input row at `pos` instead of a
    /// token's embedding (LFM3-Audio's frame rows); Gemma's path only, and
    /// not with per-layer embeddings.
    pub fn forward_embed(&mut self, dsp: &Dsp, row: &[f32], pos: usize) -> Result<&[f32]> {
        assert!(pos < self.config.seq_len && row.len() == self.config.dim);
        if self.gemma.is_none() {
            return Err("given rows in decode run on Gemma's DSP path (Gemma 4, LFM3) only".into());
        }
        // The RoPE table of `pos` (and a token's row, overwritten).
        self.put_row(0, 0, pos);
        self.put_embeds(pos, 1, &[(pos, row)])?;
        self.gemma_pass(dsp, pos, 1, 0, self.dma)?;
        Ok(&self.state.as_slice::<f32>()[self.logits_at / 4..][..self.config.vocab_size])
    }

    /// Runs `token` at position `pos` and returns the logits for the next
    /// token. Positions must be fed in order, as for the CPU path.
    pub fn forward(&mut self, dsp: &Dsp, token: usize, pos: usize) -> Result<&[f32]> {
        assert!(pos < self.config.seq_len && token < self.config.vocab_size);
        self.put_row(0, token, pos);
        if self.gemma.is_some() {
            self.gemma_pass(dsp, pos, 1, 0, self.dma)?;
            return Ok(&self.state.as_slice::<f32>()[self.logits_at / 4..][..self.config.vocab_size]);
        }
        let (next, us) = dsp.model_decode(pos as u32, self.threads, self.dma)?;
        self.next = next as usize;
        self.last_us = us;
        Ok(&self.state.as_slice::<f32>()[self.logits_at / 4..][..self.config.vocab_size])
    }

    /// Writes `token`'s embedding and the RoPE table of `pos` into row `i`
    /// of the state.
    fn put_row(&mut self, i: usize, token: usize, pos: usize) {
        let ple_on_dsp = self.ple_on_dsp();
        if let Some(g) = &self.gemma {
            // Gemma: the embedding × √dim, its row of the per-layer table
            // (which the DSP never sees whole), made into the per-layer
            // inputs there or here (`ple_inputs`), and a RoPE table per
            // (head size, θ).
            let c = &self.config;
            let (dim, n) = (c.dim, c.n_layers * c.ple_dim);
            let s = self.state.as_mut_slice::<f32>();
            let x = &mut s[self.x_at / 4 + i * dim..][..dim];
            self.weights.token_embedding.row_f32(token, x);
            if c.embed_scale != 1.0 {
                crate::kernels::scale_inplace(x, c.embed_scale);
            }
            if n > 0 {
                let ple = self.weights.ple.as_ref().expect("a model with `ple_dim` has the per-layer table");
                if ple_on_dsp {
                    ple.table.row_f32(token, &mut s[g.ple_at / 4 + i * n..][..n]);
                } else {
                    let e = x.to_vec();
                    crate::model::transformer::ple_inputs(None, c, ple, token, &e, &mut s[g.ple_at / 4 + i * n..][..n]);
                }
            }
            let rot = g.rot_at / 4 + i * g.rot_stride;
            for (hs, theta, first, freqs) in &g.rot_kinds {
                for (k, (sin, cos)) in crate::kernels::scalar::rotations_div(pos, *hs, *theta, freqs).into_iter().enumerate() {
                    s[rot + 2 * (first + k)] = sin;
                    s[rot + 2 * (first + k) + 1] = cos;
                }
            }
            return;
        }
        let c = &self.config;
        let (dim, hs) = (c.dim, c.head_size());
        let s = self.state.as_mut_slice::<f32>();
        self.weights.token_embedding.row_f32(token, &mut s[self.x_at / 4 + i * dim..][..dim]);
        let rot = self.rot_at / 4 + i * hs;
        let rope = c.rope(0);
        for (k, (sin, cos)) in crate::kernels::scalar::rotations_div(pos, hs, rope.theta, &rope.freqs).into_iter().enumerate() {
            s[rot + 2 * k] = sin;
            s[rot + 2 * k + 1] = cos;
        }
    }

    /// Runs `tokens` (at most [`DspModel::batch`]) at positions `pos`..
    /// in one call, the products on HMX (an error unless
    /// [`DspModel::hmx_prefill`]). Returns every token's logits, one
    /// row of `vocab_size` each, if the model was made with `all_logits`,
    /// else the last token's. Positions must follow those already run.
    pub fn prefill(&mut self, dsp: &Dsp, tokens: &[usize], pos: usize) -> Result<&[f32]> {
        self.prefill_with(dsp, tokens, pos, &[])
    }

    /// [`DspModel::prefill`] where the tokens in `embeds` take the given
    /// rows instead of their own embeddings (`(first position, rows [n,
    /// dim])`, used as they are; LFM3-VL's and LFM3-Audio's encoder rows).
    pub fn prefill_with(&mut self, dsp: &Dsp, tokens: &[usize], pos: usize, embeds: &[(usize, &[f32])]) -> Result<&[f32]> {
        let c = &self.config;
        let n = tokens.len();
        assert!(n >= 1 && n <= self.batch && pos + n <= c.seq_len);
        if !self.hmx_prefill {
            return Err("the DSP's prefill needs every matrix in a format it can dequantize into HMX tiles".into());
        }
        assert!(tokens.iter().all(|&t| t < c.vocab_size));
        for (i, &t) in tokens.iter().enumerate() {
            self.put_row(i, t, pos + i);
        }
        self.put_embeds(pos, n, embeds)?;
        if self.gemma.is_some() {
            // The classifier of the last token alone by DMA, as model.c's
            // prefill (its DMA_DEFAULT).
            let all = if self.all_logits { gemma::PASS_ALL } else { 0 };
            self.gemma_pass(dsp, pos, n, gemma::PASS_HMX | all, 0x10)?;
        } else {
            let (next, us) = dsp.model_prefill(pos as u32, n as u32, self.threads, self.all_logits)?;
            self.next = next as usize;
            self.last_us = us;
        }
        let rows = if self.all_logits { n } else { 1 };
        Ok(&self.state.as_slice::<f32>()[self.logits_at / 4..][..rows * self.config.vocab_size])
    }

    /// Overwrites the input rows of the tokens at positions `pos .. pos +
    /// n` that `embeds` covers (after [`DspModel::put_row`] wrote their
    /// token embeddings).
    fn put_embeds(&mut self, pos: usize, n: usize, embeds: &[(usize, &[f32])]) -> Result<()> {
        if embeds.is_empty() {
            return Ok(());
        }
        if self.config.ple_dim > 0 {
            return Err("per-layer embeddings (Gemma 4) need the tokens; given rows are not supported".into());
        }
        let dim = self.config.dim;
        let s = self.state.as_mut_slice::<f32>();
        for &(first, e) in embeds {
            assert!(e.len().is_multiple_of(dim) && first >= pos && first + e.len() / dim <= pos + n, "embeddings beyond the tokens");
            s[self.x_at / 4 + (first - pos) * dim..][..e.len()].copy_from_slice(e);
        }
        Ok(())
    }

    /// Runs `tokens` (at most [`MAX_FEW`]) at positions `pos`.. in one
    /// call with every token's logits (one row of `vocab_size` each):
    /// speculative decoding's check of a certain token and its drafts.
    /// Positions must follow those already run. [`DspModel::greedy`] is
    /// the last row's argmax (found on the CPU).
    pub fn few(&mut self, dsp: &Dsp, tokens: &[usize], pos: usize) -> Result<&[f32]> {
        self.few_with(dsp, tokens, pos, &[])
    }

    /// [`DspModel::few`] with given rows for some tokens, as
    /// [`DspModel::prefill_with`].
    pub fn few_with(&mut self, dsp: &Dsp, tokens: &[usize], pos: usize, embeds: &[(usize, &[f32])]) -> Result<&[f32]> {
        let c = &self.config;
        let n = tokens.len();
        assert!((1..=MAX_FEW).contains(&n) && pos + n <= c.seq_len);
        assert!(tokens.iter().all(|&t| t < c.vocab_size));
        // A conv layer's state cannot roll back with the cache when a
        // draft is rejected.
        if self.gemma.is_some() && c.has_conv() && n > 1 {
            return Err("LFM3 on the DSP has no few-token pass: its conv state cannot roll back".into());
        }
        for (i, &t) in tokens.iter().enumerate() {
            self.put_row(i, t, pos + i);
        }
        self.put_embeds(pos, n, embeds)?;
        if self.gemma.is_some() {
            self.gemma_pass(dsp, pos, n, gemma::PASS_ALL, self.dma)?;
        } else {
            self.last_us = dsp.model_few(pos as u32, n as u32, self.threads)?;
        }
        let vocab = self.config.vocab_size;
        let rows = &self.state.as_slice::<f32>()[self.logits_at / 4..][..n * vocab];
        self.next = crate::kernels::argmax(&rows[(n - 1) * vocab..]);
        Ok(rows)
    }

    /// `tokens` (at most [`MAX_FEW`]) at positions `pos`.. in one decode
    /// pass (HVX, the weights streamed once for every row), given rows for
    /// some as [`DspModel::prefill_with`]; the last row's logits, its hidden
    /// state in [`DspModel::hidden`]. Gemma's path only. Unlike
    /// [`DspModel::few_with`] this runs LFM3 too: the caller keeps every
    /// row (nothing rolls back), as the duplex step does.
    pub fn rows_with(&mut self, dsp: &Dsp, tokens: &[usize], pos: usize, embeds: &[(usize, &[f32])]) -> Result<&[f32]> {
        let c = &self.config;
        let n = tokens.len();
        assert!((1..=MAX_FEW).contains(&n) && pos + n <= c.seq_len);
        assert!(tokens.iter().all(|&t| t < c.vocab_size));
        if self.gemma.is_none() {
            return Err("a few-row decode pass with given rows runs on Gemma's DSP path (Gemma 4, LFM3) only".into());
        }
        for (i, &t) in tokens.iter().enumerate() {
            self.put_row(i, t, pos + i);
        }
        self.put_embeds(pos, n, embeds)?;
        self.gemma_pass(dsp, pos, n, 0, self.dma)?;
        Ok(&self.state.as_slice::<f32>()[self.logits_at / 4..][..self.config.vocab_size])
    }

    /// Microseconds the DSP spent in each of [`STAGES`] since the last
    /// call, summed over the steps; resets them.
    pub fn take_profile(&mut self) -> Vec<f64> {
        let len = self.stages().len();
        let p = &mut self.state.as_mut_slice::<u64>()[self.prof_at / 8..][..len];
        // The qtimer runs at 19.2 MHz.
        let us = p.iter().map(|&t| t as f64 / 19.2).collect();
        p.fill(0);
        us
    }

    /// Streamed-attention counters since the last call, per DSP thread
    /// (8, matching dsp.h's `MAX_THREADS`), then clears them. Each row is
    /// [`ATTN_CY_STRIDE`] u64s: pcycles of the four parts, pcycles inside
    /// exp, qtimer ticks of the four parts. The qtimer runs at 19.2 MHz.
    /// Gemma 4's pass keeps no such counters: zeros.
    pub fn take_attn_cycles(&mut self) -> [[u64; ATTN_CY_STRIDE]; 8] {
        if self.gemma.is_some() {
            return [[0; ATTN_CY_STRIDE]; 8];
        }
        let p = &mut self.state.as_mut_slice::<u64>()[(self.prof_at + ATTN_CY_OFF) / 8..][..8 * ATTN_CY_STRIDE];
        let mut out = [[0u64; ATTN_CY_STRIDE]; 8];
        for (row, chunk) in out.iter_mut().zip(p.chunks_exact(ATTN_CY_STRIDE)) {
            row.copy_from_slice(chunk);
        }
        p.fill(0);
        out
    }

    /// The most likely next token after the last [`DspModel::forward`] or
    /// [`DspModel::prefill`] (found on the DSP) or [`DspModel::few`].
    pub fn greedy(&self) -> usize {
        self.next
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::golden;

    /// The few-token pass gives every token the decode step's logits, bit
    /// for bit: its products add the same block sums in the same order,
    /// and both passes call the same attention. Checked for 1, 3 and 8
    /// tokens after decoded positions, again over cache entries a first
    /// pass wrote (as after rejected drafts), for 8 tokens where attention
    /// is two streamed blocks, for 8 tokens that cross the stream
    /// threshold and a block boundary (252..259), and for 8 that cross
    /// the next boundary (508..515); for Q4_0 and for the Q4_K_M mix
    /// (Q5_0, Q8_0, Q4_K, Q6_K).
    #[test]
    fn few_tokens_get_the_decode_logits() {
        for file in ["gguf/smollm2-135m-q4_0.gguf", "gguf/smollm2-135m-q4_k_m.gguf"] {
            few_matches_decode(file);
        }
    }

    /// A Q4_K_M prompt on HMX and the same prompt in 8-token HVX passes
    /// produce the same greedy continuation. Both paths are ours, so this
    /// is a smoke test: perplexity against llama.cpp is the check.
    #[test]
    fn q4km_hmx_prompt_matches_few_greedy() {
        let Some(path) = golden("gguf/smollm2-135m-q4_k_m.gguf") else { return };
        let _one = crate::kernels::hexagon::MODEL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
        let dsp = match Dsp::open(&dir) {
            Ok(d) => d,
            Err(e) => {
                assert!(!cfg!(target_os = "android"), "{e}");
                return;
            }
        };
        let (config, weights, _) = crate::model::gguf::load(&path, 64).unwrap();
        let mut m = DspModel::new(&dsp, config, weights, 6, 32, false).unwrap();
        assert!(m.hmx_prefill);
        let vocab = m.config.vocab_size;
        let prompt: Vec<usize> = (0..24).map(|i| (i * 7919 + 13) % vocab).collect();
        for (i, part) in prompt.chunks(crate::kernels::hexagon::MAX_FEW).enumerate() {
            m.few(&dsp, part, i * crate::kernels::hexagon::MAX_FEW).unwrap();
        }
        let mut few_seq = Vec::new();
        let mut tok = m.greedy();
        let mut pos = prompt.len();
        for _ in 0..8 {
            few_seq.push(tok);
            m.forward(&dsp, tok, pos).unwrap();
            tok = m.greedy();
            pos += 1;
        }
        m.prefill(&dsp, &prompt, 0).unwrap();
        let mut hmx_seq = Vec::new();
        tok = m.greedy();
        pos = prompt.len();
        for _ in 0..8 {
            hmx_seq.push(tok);
            m.forward(&dsp, tok, pos).unwrap();
            tok = m.greedy();
            pos += 1;
        }
        assert_eq!(hmx_seq, few_seq, "HMX greedy tokens differ from the 8-token path");
    }

    fn few_matches_decode(file: &str) {
        let Some(path) = golden(file) else { return };
        let _one = crate::kernels::hexagon::MODEL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
        let dsp = match Dsp::open(&dir) {
            Ok(d) => d,
            Err(e) => {
                assert!(!cfg!(target_os = "android"), "{e}");
                return;
            }
        };
        // 520 covers the prefetch path, one streamed block (128..255), a
        // pass that crosses 256 (some tokens prefetch, some stream, and
        // the later ones take a second block) and a pass that crosses 512.
        // Both passes call the same attention, so the logits match.
        let (config, weights, _) = crate::model::gguf::load(&path, 520).unwrap();
        let vocab = config.vocab_size;
        let mut m = DspModel::new(&dsp, config, weights, 6, 1, false).unwrap();
        assert!(m.hmx_prefill, "{file}");
        let tokens: Vec<usize> = (0..520).map(|i| (i * 7919 + 13) % vocab).collect();
        let want: Vec<Vec<f32>> = tokens.iter().enumerate().map(|(p, &t)| m.forward(&dsp, t, p).unwrap().to_vec()).collect();
        // Overwrite positions 4.. with other tokens first: their cache
        // entries must be replaced, not kept.
        m.few(&dsp, &[1, 2, 3, 4, 5, 6, 7, 8], 4).unwrap();
        let mut pos = 4;
        for n in [1, 3, 8, 8] {
            let got = m.few(&dsp, &tokens[pos..pos + n], pos).unwrap();
            for i in 0..n {
                assert!(got[i * vocab..][..vocab] == want[pos + i][..], "{file}, {n} tokens at {pos}: row {i} differs from the decode step's");
            }
            pos += n;
        }
        // Past 256 positions a token's attention is two blocks, merged.
        // Fill up to there, then eight decode steps against one few-token pass.
        while pos < 256 {
            m.forward(&dsp, tokens[pos], pos).unwrap();
            pos += 1;
        }
        let mut want_long = Vec::new();
        for _ in 0..8 {
            want_long.push(m.forward(&dsp, tokens[pos], pos).unwrap().to_vec());
            pos += 1;
        }
        let got = m.few(&dsp, &tokens[256..264], 256).unwrap();
        for i in 0..8 {
            assert!(got[i * vocab..][..vocab] == want_long[i][..], "{file}: streamed row {i} at 256 differs from the decode step's");
        }
        // 252..254 stay under the stream threshold, 255 is the first
        // streamed token, 256..259 take a second block. 508..511 end in
        // the block that starts at 256; 512..515 open the next one.
        for (at, count) in [(252, 8), (508, 8)] {
            let got = m.few(&dsp, &tokens[at..at + count], at).unwrap();
            for i in 0..count {
                assert!(got[i * vocab..][..vocab] == want[at + i][..], "{file}: row {i} at {at} differs from the decode step's");
            }
        }
    }
}
