//! A DFlash2 drafter on the DSP (dsp/dflash.c; plans/lfm3-dflash2.md, S5):
//! where [`Dflash`]'s weights and state go in two shared buffers, and its
//! passes. The target is the [`DspModel`] the DSP holds: the drafter reads
//! that model's tapped rows and output layer in place. The selector's
//! walk ([`Dflash::walk`]) stays on the CPU, over the candidates a pass
//! leaves.

use super::{DspModel, Layout, format};
use crate::kernels::hexagon::{Dsp, DspFormat, Result, Shared, repack_qx};
use crate::model::dflash::{Dflash, Lattice};
use crate::quant::{BlockQ4_0, QK, quantize_q4_0};
use crate::weight::{Store, Weight};

/// dsp/dflash.c's `desc` enum, in its order (a test reads the C file and
/// compares).
mod d {
    pub const NAMES: [&str; 44] = [
        "D_DIM",
        "D_LAYERS",
        "D_HEADS",
        "D_KV_HEADS",
        "D_HS",
        "D_FFN",
        "D_BLOCK",
        "D_GROUP",
        "D_RANK",
        "D_TOP_K",
        "D_HEAD",
        "D_HEAD_FMT",
        "D_HEAD_ROWS",
        "D_TAPS",
        "D_MAX_N",
        "D_SEQ",
        "D_KV_STRIDE",
        "D_EPS",
        "D_W_FD",
        "D_S_FD",
        "D_W_BYTES",
        "D_S_BYTES",
        "D_FC",
        "D_FC_FMT",
        "D_SEL",
        "D_SEL_FMT",
        "D_CTX_NORM",
        "D_OUT_NORM",
        "D_EMB",
        "D_ROT",
        "D_X",
        "D_XB",
        "D_XC",
        "D_TMP",
        "D_DYN",
        "D_QKV",
        "D_ATT",
        "D_HB",
        "D_LOGITS",
        "D_SCORES",
        "D_CANDS",
        "D_CAND_LOGITS",
        "D_GATES",
        "D_PROF",
    ];
    /// A field's index by its name in the C file.
    pub fn at(name: &str) -> usize {
        NAMES.iter().position(|n| *n == name).unwrap_or_else(|| panic!("no field {name}"))
    }
    pub const LAYER0: usize = NAMES.len();
    /// Per layer: nine matrices (offset, format), six f32 vectors, the
    /// keys and the values.
    pub const L_MATS: usize = 9;
    pub const L_VECS: usize = 6;
    pub const L_KC: usize = 2 * L_MATS + L_VECS;
    pub const L_N: usize = L_KC + 2;
}

/// `dflash_pass`'s flag (dsp/dflash.c's `DF_DRAFT`): run the block.
const DRAFT: u32 = 1;
/// `DF_DDR`: attention on HVX.
const DDR: u32 = 2;

/// The stages dsp/dflash.c times (its `DS_` enum), each from the end of the
/// one before to when every thread has finished it.
pub const DRAFT_STAGES: [&str; 15] = [
    "thread start",
    "context: fc + norm",
    "norms",
    "conv coefficients",
    "convolutions",
    "q/k/v",
    "q/k norm + RoPE + cache",
    "attention",
    "wo",
    "gate/up",
    "SiLU",
    "down",
    "output layer",
    "best tokens",
    "selector gates",
];

/// The output layer a drafter's hidden states go through.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Head {
    /// The first `n` tokens' rows of the target's own: no memory of its own.
    Target(usize),
    /// A Q4_0 copy of the target's first `n` rows, half the bytes to read of
    /// a Q6_K one. A draft needs no exact logits: the target checks it.
    Q4_0(usize),
}

/// The first `rows` rows of `w` as Q4_0.
fn to_q4_0(w: &Weight, rows: usize, dim: usize) -> Weight {
    let nb = dim / QK;
    let mut out = vec![BlockQ4_0 { d: 0, qs: [0; QK / 2] }; rows * nb];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (t, part) in out.chunks_mut(per * nb).enumerate() {
            s.spawn(move || {
                let mut row = vec![0.0; dim];
                for (i, o) in part.chunks_exact_mut(nb).enumerate() {
                    w.row_f32(t * per + i, &mut row);
                    quantize_q4_0(&row, o);
                }
            });
        }
    });
    Weight::Q4_0(Store::Owned(out))
}

pub struct DspDrafter {
    pub drafter: Dflash,
    /// The matrices and vectors, kept alive while the DSP uses them.
    _w: Shared,
    state: Shared,
    emb_at: usize,
    cands_at: usize,
    logits_at: usize,
    gates_at: usize,
    prof_at: usize,
    /// The most context rows of a pass.
    max_n: usize,
    /// The target's positions.
    seq: usize,
    /// Positions whose hidden states the drafter has.
    len: usize,
    pub threads: u32,
    /// Attention on HMX (default), else on HVX: its reference, and what a
    /// context too long for the DSP's VTCM falls back to.
    pub hmx_attention: bool,
    /// The DSP's own time for the last pass, in microseconds.
    pub last_us: u64,
}

impl DspDrafter {
    /// `drafter` for `target` ([`DspModel::for_drafting`], tapped at the
    /// drafter's layers), which must stay the model the DSP holds.
    pub fn new(dsp: &Dsp, drafter: Dflash, target: &DspModel, threads: u32, head: Head) -> Result<DspDrafter> {
        let c = &drafter.config;
        let keep = target.gemma.as_ref().map_or(0, |g| g.keep);
        if keep == 0 || target.gemma.as_ref().is_some_and(|g| g.taps != c.target_layers.len()) || !target.hmx_prefill {
            return Err("the drafter's target must be made for drafting, tapped at its layers, its products on HMX".into());
        }
        let (dim, qd, kv, b, seq) = (c.dim, c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim, c.block, target.config.seq_len);
        if c.group != 16 || !c.head_dim.is_multiple_of(64) || c.head_dim > 512 || !c.ffn.is_multiple_of(32) || !c.rank.is_multiple_of(32) || c.top_k > 32 {
            return Err(format!(
                "a drafter of convolution groups {}, head size {}, FFN {}, selector rank {} and {} candidates; the DSP takes groups of 16, heads of multiples of 64 up to 512, whole vectors and up to 32",
                c.group, c.head_dim, c.ffn, c.rank, c.top_k
            ));
        }
        let (Head::Target(rows) | Head::Q4_0(rows)) = head;
        if !rows.is_multiple_of(32) || !(c.top_k..=target.config.vocab_size).contains(&rows) {
            return Err(format!("a drafter's output layer of {rows} rows: whole groups of 32, up to the target's {}", target.config.vocab_size));
        }
        let own = matches!(head, Head::Q4_0(_)).then(|| to_q4_0(target.weights.classifier.as_ref().unwrap_or(&target.weights.token_embedding), rows, dim));
        let mut desc = vec![0u32; d::LAYER0 + c.n_layers * d::L_N];
        let word = |v: usize, what: &str| u32::try_from(v).map_err(|_| format!("the drafter's {what} does not fit 4 GB"));

        let mut wl = Layout::default();
        let mut mats: Vec<(usize, &Weight, usize)> = Vec::new();
        let mut vecs: Vec<(usize, &[f32])> = Vec::new();
        let mut mat = |wl: &mut Layout, o: &mut [u32], w, rows: usize, cols: usize| -> Result<()> {
            let f = format(w, "a drafter's matrix")?;
            if !DspFormat::on_hmx(f as u32) {
                return Err(format!("a drafter's matrix is {}, which HMX does not take", w.format_name()));
            }
            let at = wl.take(f.bytes(rows, cols / 32));
            mats.push((at, w, rows));
            (o[0], o[1]) = (word(at, "weights")?, f as u32);
            Ok(())
        };
        for (l, lw) in drafter.layers.iter().enumerate() {
            let o = &mut desc[d::LAYER0 + l * d::L_N..][..d::L_N];
            let conv = 4 * (dim / c.group);
            // In dsp/dflash.c's order; k and v, and gate and up, lie back
            // to back, so each pair is one product.
            let m: [(&Weight, usize, usize); d::L_MATS] = [
                (&lw.attn_conv.proj, conv, dim),
                (&lw.wq, qd, dim),
                (&lw.wk, kv, dim),
                (&lw.wv, kv, dim),
                (&lw.wo, dim, qd),
                (&lw.ffn_conv.proj, conv, dim),
                (&lw.w_gate, c.ffn, dim),
                (&lw.w_up, c.ffn, dim),
                (&lw.w_down, dim, c.ffn),
            ];
            for (i, (w, rows, cols)) in m.into_iter().enumerate() {
                mat(&mut wl, &mut o[2 * i..], w, rows, cols)?;
            }
            let v: [&[f32]; d::L_VECS] = [&lw.attn_conv.base, &lw.ffn_conv.base, &lw.attn_norm, &lw.ffn_norm, &lw.q_norm, &lw.k_norm];
            for (i, v) in v.into_iter().enumerate() {
                let at = wl.take(4 * v.len());
                vecs.push((at, v));
                o[2 * d::L_MATS + i] = word(at, "weights")?;
            }
        }
        mat(&mut wl, &mut desc[d::at("D_FC")..], &drafter.fc, dim, c.target_layers.len() * dim)?;
        mat(&mut wl, &mut desc[d::at("D_SEL")..], &drafter.sel_hidden, c.rank, dim)?;
        match &own {
            Some(w) => mat(&mut wl, &mut desc[d::at("D_HEAD")..], w, rows, dim)?,
            None => desc[d::at("D_HEAD_FMT")] = u32::MAX,
        }
        for (name, v) in [("D_CTX_NORM", &drafter.ctx_norm), ("D_OUT_NORM", &drafter.out_norm)] {
            let at = wl.take(4 * v.len());
            vecs.push((at, v));
            desc[d::at(name)] = word(at, "weights")?;
        }

        // The block's positions may reach past the target's last one: a
        // draft is cut to the context, but its block always runs whole.
        let (max_n, positions) = (keep.min(64), seq + b);
        let round = positions.div_ceil(64) * 64;
        let stride = if round.is_power_of_two() { round + 64 } else { round };
        let mut sl = Layout::default();
        for (name, floats) in [
            ("D_EMB", 2 * dim),
            ("D_ROT", positions * c.head_dim),
            ("D_X", b * dim),
            ("D_XB", b * dim),
            ("D_XC", (b + max_n) * dim),
            ("D_TMP", b * dim),
            ("D_DYN", b * 4 * (dim / c.group)),
            ("D_QKV", (b + max_n) * (qd + 2 * kv)),
            ("D_ATT", b * qd),
            ("D_HB", b * 2 * c.ffn),
            ("D_LOGITS", (b - 1) * rows),
            ("D_SCORES", 16 * stride),
            ("D_CANDS", (b - 1) * c.top_k),
            ("D_CAND_LOGITS", (b - 1) * c.top_k),
            ("D_GATES", (b - 1) * c.rank),
            ("D_PROF", 2 * DRAFT_STAGES.len()),
        ] {
            desc[d::at(name)] = word(sl.take(4 * floats), "state")?;
        }
        // Both whole 64 positions long: attention's tiles take them so.
        for l in 0..c.n_layers {
            let o = &mut desc[d::LAYER0 + l * d::L_N + d::L_KC..][..2];
            (o[0], o[1]) = (word(sl.take(2 * kv * stride), "cache")?, word(sl.take(2 * kv * stride), "cache")?);
        }

        let mut w = dsp.shared(wl.0)?;
        let out = w.as_mut_slice::<u8>();
        for &(at, m, rows) in &mats {
            repack_qx(m, rows, &mut out[at..]);
            m.release();
        }
        for &(at, v) in &vecs {
            for (i, x) in v.iter().enumerate() {
                out[at + 4 * i..][..4].copy_from_slice(&x.to_le_bytes());
            }
        }
        let mut state = dsp.shared(sl.0)?;
        let s = state.as_mut_slice::<f32>();
        s.fill(0.0);
        let (emb_at, rot_at) = (desc[d::at("D_EMB")] as usize, desc[d::at("D_ROT")] as usize);
        target.weights.token_embedding.row_f32(c.mask_token, &mut s[emb_at / 4 + dim..][..dim]);
        for (pos, row) in s[rot_at / 4..][..positions * c.head_dim].chunks_exact_mut(c.head_dim).enumerate() {
            for (pair, (sin, cos)) in row.chunks_exact_mut(2).zip(crate::kernels::scalar::rotations_div(pos, c.head_dim, c.theta, &[])) {
                (pair[0], pair[1]) = (sin, cos);
            }
        }
        for (name, v) in [
            ("D_DIM", dim),
            ("D_LAYERS", c.n_layers),
            ("D_HEADS", c.n_heads),
            ("D_KV_HEADS", c.n_kv_heads),
            ("D_HS", c.head_dim),
            ("D_FFN", c.ffn),
            ("D_BLOCK", b),
            ("D_GROUP", c.group),
            ("D_RANK", c.rank),
            ("D_TOP_K", c.top_k),
            ("D_HEAD_ROWS", rows),
            ("D_TAPS", c.target_layers.len()),
            ("D_MAX_N", max_n),
            ("D_SEQ", positions),
            ("D_KV_STRIDE", stride),
            ("D_EPS", c.eps.to_bits() as usize),
            ("D_W_FD", w.fd() as usize),
            ("D_S_FD", state.fd() as usize),
            ("D_W_BYTES", wl.0),
            ("D_S_BYTES", sl.0),
        ] {
            desc[d::at(name)] = word(v, "layout")?;
        }
        dsp.dflash_load(&desc)?;
        // The selector's tables are read a few scattered rows a draft: with
        // their file pages not in memory yet the first drafts took up to
        // 4 ms longer.
        let mut row = vec![0.0; c.rank];
        for i in (0..target.config.vocab_size).step_by(8) {
            drafter.sel_pred.row_f32(i, &mut row);
            drafter.sel_succ.row_f32(i, &mut row);
        }
        let at = |name: &str| desc[d::at(name)] as usize;
        let (cands_at, logits_at, gates_at, prof_at) = (at("D_CANDS"), at("D_CAND_LOGITS"), at("D_GATES"), at("D_PROF"));
        Ok(DspDrafter { drafter, _w: w, state, emb_at, cands_at, logits_at, gates_at, prof_at, max_n, seq, len: 0, threads, hmx_attention: true, last_us: 0 })
    }

    /// Positions whose hidden states the drafter has.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The most context rows one pass can take from the target.
    pub fn max_n(&self) -> usize {
        self.max_n
    }

    /// Forgets the context from position `len` on.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    fn pass(&mut self, dsp: &Dsp, target: &DspModel, n: usize, flags: u32) -> Result<()> {
        let (start, ran) = target.last_pass;
        assert!(n <= ran && n <= self.max_n, "{n} rows of context from a pass of {ran}; at most {}", self.max_n);
        assert!(n == 0 || self.len == start, "context at {} from a pass at {start}", self.len);
        self.last_us = dsp.dflash_pass(self.len as u32, n as u32, self.threads, flags)?;
        self.len += n;
        Ok(())
    }

    /// Takes the first `n` tokens of the target's last pass as context, as
    /// a prompt's chunks go in.
    pub fn push(&mut self, dsp: &Dsp, target: &DspModel, n: usize) -> Result<()> {
        self.pass(dsp, target, n, 0)
    }

    /// Takes the first `n` tokens of the target's last pass as context and
    /// drafts the block that follows `anchor`, the token after them: up to
    /// `want` positions, fewer near the end of the context.
    pub fn block(&mut self, dsp: &Dsp, target: &DspModel, n: usize, anchor: usize, want: usize) -> Result<Lattice> {
        let c = &self.drafter.config;
        let (dim, k, rank) = (c.dim, c.top_k, c.rank);
        // The block always runs whole on the DSP; skip drafting when the
        // context has no room for it (the last block's positions go plain).
        let want = if self.len + n + c.block > self.seq {
            0
        } else {
            want.min(c.block - 1).min(self.seq.saturating_sub(self.len + n + 1))
        };
        if want == 0 {
            if n > 0 {
                self.push(dsp, target, n)?;
            }
            return Ok(Lattice { cands: Vec::new(), logits: Vec::new(), gates: Vec::new() });
        }
        target.weights.token_embedding.row_f32(anchor, &mut self.state.as_mut_slice::<f32>()[self.emb_at / 4..][..dim]);
        self.pass(dsp, target, n, DRAFT | if self.hmx_attention { 0 } else { DDR })?;
        let cands = self.state.as_slice::<u32>()[self.cands_at / 4..][..want * k].chunks_exact(k).map(|r| r.iter().map(|&t| t as usize).collect()).collect();
        let f = self.state.as_slice::<f32>();
        let logits = f[self.logits_at / 4..][..want * k].chunks_exact(k).map(<[f32]>::to_vec).collect();
        Ok(Lattice { cands, logits, gates: f[self.gates_at / 4..][..want * rank].to_vec() })
    }

    /// [`DspDrafter::block`] and the selector's walk: the drafted tokens.
    pub fn draft(&mut self, dsp: &Dsp, target: &DspModel, n: usize, anchor: usize, want: usize) -> Result<Vec<usize>> {
        let lat = self.block(dsp, target, n, anchor, want)?;
        Ok(self.drafter.walk(&lat, anchor))
    }

    /// Microseconds the DSP spent in each of [`DRAFT_STAGES`] since the
    /// last call, summed over the passes; resets them.
    pub fn take_profile(&mut self) -> Vec<f64> {
        let p = &mut self.state.as_mut_slice::<u64>()[self.prof_at / 8..][..DRAFT_STAGES.len()];
        // The qtimer runs at 19.2 MHz.
        let us = p.iter().map(|&t| t as f64 / 19.2).collect();
        p.fill(0);
        us
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::dflash::DflashState;
    use crate::model::transformer::Transformer;
    use crate::testutil::{golden, rms_rel};

    /// The `desc` fields here and dsp/dflash.c's enums agree.
    #[test]
    fn desc_matches_dflash_c() {
        let src = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/dsp/dflash.c"));
        let top = super::super::tests::c_enum(src, "D_DIM");
        assert_eq!(top[..d::LAYER0], d::NAMES.map(String::from), "dsp/dflash.c's desc enum");
        assert_eq!(top.get(d::LAYER0).map(String::as_str), Some("D_LAYER0"));
        let layer = [
            "DL_ATTN_CONV",
            "DL_Q",
            "DL_K",
            "DL_V",
            "DL_WO",
            "DL_FFN_CONV",
            "DL_GATE",
            "DL_UP",
            "DL_DOWN",
            "DL_ATTN_BASE",
            "DL_FFN_BASE",
            "DL_ATTN_NORM",
            "DL_FFN_NORM",
            "DL_Q_NORM",
            "DL_K_NORM",
            "DL_KC",
            "DL_VC",
            "DL_N",
        ];
        assert_eq!(super::super::tests::c_enum(src, "DL_ATTN_CONV"), layer.map(String::from), "dsp/dflash.c's per-layer enum");
        assert_eq!(2 * d::L_MATS + layer.len() - d::L_MATS - 1, d::L_N);
        assert_eq!(super::super::tests::c_enum(src, "DS_START").len(), DRAFT_STAGES.len() + 1, "dsp/dflash.c's stages and their count");
    }

    /// The DSP's drafter against the CPU's (checked against the authors'
    /// model, model/dflash.rs) on the same hidden states: a short context,
    /// one that ends in a rolled-back pass, and a long one. Context taken
    /// along with a draft gives the same block, bit for bit, as context
    /// taken before it.
    #[test]
    fn dsp_drafter_follows_the_cpu() {
        let (Some(tp), Some(dp)) = (golden("gguf/LFM3-1.7B-QAD-Q4_0.gguf"), golden("gguf/LFM3-1.7B-DFlash2-Q4_0.gguf")) else { return };
        let _one = crate::kernels::hexagon::MODEL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
        let dsp = match Dsp::open(&dir) {
            Ok(d) => d,
            Err(e) => {
                assert!(!cfg!(target_os = "android"), "{e}");
                return;
            }
        };
        const SEQ: usize = 1800;
        let (config, weights, _) = crate::model::gguf::load(&tp, SEQ).unwrap();
        let cpu = Transformer::new(config, weights);
        let (config, weights, _) = crate::model::gguf::load(&tp, SEQ).unwrap();
        let on_cpu = Dflash::load(&dp, &config).unwrap();
        let mut m = DspModel::for_drafting(&dsp, config, weights, 6, 64, &on_cpu.config.target_layers).unwrap();
        let mut d = DspDrafter::new(&dsp, Dflash::load(&dp, &cpu.config).unwrap(), &m, 6, Head::Target(cpu.config.vocab_size)).unwrap();
        let mut s = DflashState::new(&on_cpu.config, SEQ);
        let (width, k) = (on_cpu.config.target_layers.len() * on_cpu.config.dim, on_cpu.config.top_k);
        let tokens: Vec<usize> = (0..SEQ).map(|i| (i * 7919 + 13) % 60000).collect();
        // Passes of the target: (tokens run, tokens kept, whether to draft).
        let mut passes = vec![
            (23, 23, true),
            (16, 1, true),
            (16, 7, true),
            (16, 16, true),
            (64, 64, false),
            (64, 64, false),
            (64, 64, false),
            (40, 40, true),
            (16, 3, true),
        ];
        passes.extend([(64, 64, false); 11]);
        passes.extend([(20, 20, true), (16, 5, true)]);
        // Past 1536 positions attention takes two K/V heads at a time.
        passes.extend([(64, 64, false); 9]);
        passes.extend([(30, 30, true), (16, 2, true)]);
        let (mut first, mut all) = (0, 0);
        for (ran, kept, draft) in passes {
            let at = d.len();
            m.prefill(&dsp, &tokens[at..at + ran], at).unwrap();
            m.roll_back(at + kept);
            on_cpu.push(cpu.pool(), &mut s, &m.features()[..kept * width]);
            if !draft {
                d.push(&dsp, &m, kept).unwrap();
                continue;
            }
            let anchor = tokens[at + kept];
            let want = on_cpu.block(&cpu, &mut s, anchor, usize::MAX);
            let got = d.block(&dsp, &m, kept, anchor, usize::MAX).unwrap();
            assert_eq!((got.cands.len(), d.len()), (on_cpu.config.block - 1, s.len()));
            let (g, w) = (got.logits.concat(), want.logits.concat());
            let same = got.cands.iter().zip(&want.cands).filter(|(a, b)| a[0] == b[0]).count();
            let shared: usize = got.cands.iter().zip(&want.cands).map(|(a, b)| a.iter().filter(|t| b.contains(t)).count()).sum();
            let (lr, gr) = (rms_rel(&g, &w), rms_rel(&got.gates, &want.gates));
            println!(
                "context {:3}: logits rel rms {lr:.2e}, gates {gr:.2e}, the same best token at {same} of {}, {shared} of {} candidates, {:.1} ms",
                d.len(),
                got.cands.len(),
                got.cands.len() * k,
                d.last_us as f64 / 1e3
            );
            assert!(lr < 1e-1 && gr < 2e-1, "context {}: logits {lr:.2e}, gates {gr:.2e}", d.len());
            (first, all) = (first + same, all + got.cands.len());
            // Attention on HVX from the same context.
            d.truncate(at);
            d.hmx_attention = false;
            let hvx = d.block(&dsp, &m, kept, anchor, usize::MAX).unwrap();
            d.hmx_attention = true;
            println!(
                "             attention on HVX: logits rel rms {:.2e}, gates {:.2e}, {:.1} ms",
                rms_rel(&hvx.logits.concat(), &w),
                rms_rel(&hvx.gates, &want.gates),
                d.last_us as f64 / 1e3
            );
            // Again with the context taken first.
            d.truncate(at);
            d.push(&dsp, &m, kept).unwrap();
            let again = d.block(&dsp, &m, 0, anchor, usize::MAX).unwrap();
            assert!(
                again.cands == got.cands && again.logits == got.logits && again.gates == got.gates,
                "context {}: context taken first changes the draft",
                d.len()
            );
        }
        assert!(10 * first >= 8 * all, "the best token agrees at {first} of {all}");
    }
}
