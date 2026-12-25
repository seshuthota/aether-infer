//! Gemma 4 on the DSP (dsp/gemma.c; plans/gemma4-close.md part C): where
//! its weights and state go in the two shared buffers, and the `desc` that
//! tells the DSP. [`plan`] is pure (no DSP), so the layout is checked on
//! the PC; [`super::DspModel::new`] uploads it.
//!
//! Per layer the DSP gets its own head size, q / K/V / FFN widths, window,
//! RoPE table, scales and cache offsets; a layer sharing K/V gets its
//! source layer's cache and no K/V matrices. The per-layer blocks' F32
//! matrices (Q4_K_M's `inp_gate` / `proj`) are Q8_0 by then
//! ([`Weights::ple_to_q8_0`], the GPU's conversion, gated in S4).

use super::{Layout, place};
use crate::kernels::hexagon::{DspFormat, MAX_FEW, Result};
use crate::model::Config;
use crate::model::config::{Activation, LayerKind, RopeLayout};
use crate::model::transformer::Weights;
use crate::weight::Weight;

/// dsp/gemma.c's `desc` enum, in its order (a test reads the C file and
/// compares).
pub(super) mod g {
    #[cfg(test)]
    pub const NAMES: [&str; 47] = [
        "G_DIM",
        "G_LAYERS",
        "G_HEADS",
        "G_KV_HEADS",
        "G_VOCAB",
        "G_SEQ_LEN",
        "G_PLE_DIM",
        "G_EPS",
        "G_CAP",
        "G_FLAGS",
        "G_W_FD",
        "G_S_FD",
        "G_W_BYTES",
        "G_S_BYTES",
        "G_BATCH",
        "G_FINAL_NORM",
        "G_CLS",
        "G_CLS_FMT",
        "G_X",
        "G_XB",
        "G_TMP",
        "G_XQ",
        "G_QKV",
        "G_ATT",
        "G_HB",
        "G_PG",
        "G_PLE_IN",
        "G_LOGITS",
        "G_ROT",
        "G_SCORES",
        "G_PROF",
        "G_XQ_STRIDE",
        "G_QKV_STRIDE",
        "G_ATT_STRIDE",
        "G_HB_STRIDE",
        "G_ROT_STRIDE",
        "G_KV_STRIDE",
        "G_CONV",
        "G_KEEP",
        "G_FEATS",
        "G_TAPS_LO",
        "G_TAPS_HI",
        "G_BEST",
        "G_PLE_OUT",
        "G_PLE_PROJ",
        "G_PLE_FMT",
        "G_PLE_NORM",
    ];
    pub const DIM: usize = 0;
    pub const LAYERS: usize = 1;
    pub const HEADS: usize = 2;
    pub const KV_HEADS: usize = 3;
    pub const VOCAB: usize = 4;
    pub const SEQ_LEN: usize = 5;
    pub const PLE_DIM: usize = 6;
    pub const EPS: usize = 7;
    pub const CAP: usize = 8;
    pub const FLAGS: usize = 9;
    pub const W_FD: usize = 10;
    pub const S_FD: usize = 11;
    pub const W_BYTES: usize = 12;
    pub const S_BYTES: usize = 13;
    pub const BATCH: usize = 14;
    pub const FINAL_NORM: usize = 15;
    pub const CLS: usize = 16;
    pub const CLS_FMT: usize = 17;
    pub const X: usize = 18;
    pub const XB: usize = 19;
    pub const TMP: usize = 20;
    pub const XQ: usize = 21;
    pub const QKV: usize = 22;
    pub const ATT: usize = 23;
    pub const HB: usize = 24;
    pub const PG: usize = 25;
    pub const PLE_IN: usize = 26;
    pub const LOGITS: usize = 27;
    pub const ROT: usize = 28;
    pub const SCORES: usize = 29;
    pub const PROF: usize = 30;
    pub const XQ_STRIDE: usize = 31;
    pub const QKV_STRIDE: usize = 32;
    pub const ATT_STRIDE: usize = 33;
    pub const HB_STRIDE: usize = 34;
    pub const ROT_STRIDE: usize = 35;
    pub const KV_STRIDE: usize = 36;
    pub const CONV: usize = 37;
    pub const KEEP: usize = 38;
    pub const FEATS: usize = 39;
    pub const TAPS_LO: usize = 40;
    pub const TAPS_HI: usize = 41;
    pub const BEST: usize = 42;
    pub const PLE_OUT: usize = 43;
    pub const PLE_PROJ: usize = 44;
    pub const PLE_FMT: usize = 45;
    pub const PLE_NORM: usize = 46;
    pub const LAYER0: usize = 47;
    // Per layer (the C file's GL_ enum).
    #[cfg(test)]
    pub const L_NAMES: [&str; 16] = [
        "GL_HS",
        "GL_Q_DIM",
        "GL_KV_DIM",
        "GL_HIDDEN",
        "GL_OWN",
        "GL_WINDOW",
        "GL_ROT_OFF",
        "GL_PAIRS",
        "GL_QSCALE",
        "GL_OUT_SCALE",
        "GL_KC",
        "GL_VC",
        "GL_KIND",
        "GL_WIDTH",
        "GL_CONV_STATE",
        "GL_TAPS",
    ];
    pub const L_HS: usize = 0;
    pub const L_Q_DIM: usize = 1;
    pub const L_KV_DIM: usize = 2;
    pub const L_HIDDEN: usize = 3;
    pub const L_OWN: usize = 4;
    pub const L_WINDOW: usize = 5;
    pub const L_ROT_OFF: usize = 6;
    pub const L_PAIRS: usize = 7;
    pub const L_QSCALE: usize = 8;
    pub const L_OUT_SCALE: usize = 9;
    pub const L_KC: usize = 10;
    pub const L_VC: usize = 11;
    pub const L_KIND: usize = 12;
    pub const L_WIDTH: usize = 13;
    pub const L_CONV_STATE: usize = 14;
    pub const L_TAPS: usize = 15;
    /// Three runs of (offset, format, rows).
    pub const L_QKV: usize = 16;
    /// The output gate's run (LFM3); zero rows without one.
    pub const L_GATE: usize = L_QKV + 9;
    pub const L_WO: usize = L_GATE + 3;
    /// Two runs.
    pub const L_GU: usize = L_WO + 2;
    pub const L_DOWN: usize = L_GU + 6;
    pub const L_INP_GATE: usize = L_DOWN + 2;
    pub const L_PROJ: usize = L_INP_GATE + 2;
    /// attn, post-attn, ffn, post-ffn, q, k, post-ple norms.
    pub const L_NORMS: usize = L_PROJ + 2;
    pub const L_N: usize = L_NORMS + 7;
}

/// `gemma_pass` flags (dsp/gemma.c's `PASS_`).
pub(super) const PASS_HMX: u32 = 1;
pub(super) const PASS_ALL: u32 = 2;
pub(super) const PASS_STREAM: u32 = 4;
pub(super) const PASS_BEST: u32 = 8;
/// Start the conv layers from their state after the first `k` tokens of
/// the pass before.
pub(super) fn pass_from(k: usize) -> u32 {
    (k as u32 + 1) << 8
}
pub(super) const PASS_PLE: u32 = 16;
pub(super) const PASS_HATTN: u32 = 32;
pub(super) const PASS_ROWS: u32 = 64;

/// The stages dsp/gemma.c times (its `S_` enum), each from the end of the
/// one before to when every thread has finished it; the first layer's norm
/// is in `thread start`.
pub const GEMMA_STAGES: [&str; 19] = [
    "q/k/v",
    "short conv",
    "q/k/v norm + RoPE + cache",
    "attention + quantize",
    "wo",
    "post-attn norm + add, ffn norm",
    "gate/up",
    "GELU + quantize",
    "down",
    "post-FFN norm + add",
    "per-layer gate",
    "per-layer GELU",
    "per-layer proj",
    "per-layer norm + add, next norm",
    "final norm + classifier",
    "soft-cap",
    "argmax",
    "thread start",
    "per-layer inputs",
];

/// Most tokens an HMX product of `nb` input blocks takes (dsp/hmx.c's
/// `hmx_fits`): the activations' tiles of 32 tokens fit 3 MB of VTCM and
/// one group of weight tiles 1.5 MB.
pub(super) fn hmx_tokens(nb: usize) -> usize {
    const TILE: usize = 2048;
    if nb == 0 || nb * TILE > 1536 << 10 { 0 } else { (3 << 20) / (nb * TILE) * 32 }
}

/// What the CPU writes per token, and where.
pub(super) struct Rows {
    pub x_at: usize,
    pub ple_at: usize,
    /// The weights hold the per-layer projection: the DSP can make the
    /// per-layer inputs from the table's rows (`PASS_PLE`).
    pub ple_proj: bool,
    pub rot_at: usize,
    pub logits_at: usize,
    /// The final norm's rows after a pass.
    pub xb_at: usize,
    pub prof_at: usize,
    /// Floats per row of the RoPE tables.
    pub rot_stride: usize,
    /// Every distinct (head size, θ, frequency scaling) once: its first pair
    /// in a row, and the divisors its table is built from.
    pub rot_kinds: Vec<(usize, f32, usize, Vec<f32>)>,
    /// Per layer that owns a cache: its keys' and values' byte offsets
    /// (keys transposed, `kv_stride` positions a row; values
    /// position-major), else `None`.
    pub cache: Vec<Option<(usize, usize)>>,
    /// Positions per key row of the cache.
    pub kv_stride: usize,
    /// Per conv layer: its state's first float (6 · dim floats; with
    /// `keep`, the last pass's six first rows and its own follow).
    pub conv: Vec<Option<usize>>,
    /// A pass of up to this many tokens can be rolled back; 0: none can.
    pub keep: usize,
    /// The tapped layers' rows after a pass, and how many layers.
    pub feats_at: usize,
    /// Every row's most likely next token (with `keep`).
    pub best_at: usize,
    pub taps: usize,
}

/// The two buffers' layout for a Gemma 4 model: `desc` (fds left 0), where
/// each matrix and each f32 vector goes in the weights buffer.
pub(super) struct Plan<'a> {
    pub desc: Vec<u32>,
    pub mats: Vec<(usize, &'a Weight, usize)>,
    pub vecs: Vec<(usize, &'a [f32])>,
    /// F32 vectors the layout builds itself (the transposed conv taps).
    pub owned: Vec<(usize, Vec<f32>)>,
    pub w_bytes: usize,
    pub s_bytes: usize,
    pub batch: usize,
    /// Every run has an HMX tile dequantizer and the widest input fits.
    pub hmx: bool,
    pub rows: Rows,
}

/// The layout of `w` (a Gemma 4 model whose per-layer F32 matrices are
/// already Q8_0) for the DSP, prompts of up to `batch` tokens (capped by
/// what HMX fits), with every token's logits if `all_logits`. With `taps`
/// (layers, ascending) a pass also leaves the residual after each of them,
/// and can be rolled back: what drafting needs. Anything the
/// DSP's Gemma path does not take is an error that says what.
pub(super) fn plan<'a>(c: &Config, w: &'a Weights, batch: usize, all_logits: bool, taps: &[usize]) -> Result<Plan<'a>> {
    let nl = w.layers.len();
    let (dim, pd, vocab, seq) = (c.dim, c.ple_dim, c.vocab_size, c.seq_len);
    if nl != c.n_layers || nl > 64 {
        return Err(format!("{nl} layers; the DSP's per-layer path takes up to 64"));
    }
    if c.n_kv_heads == 0 || !c.n_heads.is_multiple_of(c.n_kv_heads) || c.n_heads / c.n_kv_heads > 16 {
        return Err(format!("{} query heads on {} K/V heads; the DSP takes up to 16 per K/V head", c.n_heads, c.n_kv_heads));
    }
    if dim == 0 || !dim.is_multiple_of(32) || !pd.is_multiple_of(32) || vocab == 0 || !vocab.is_multiple_of(32) {
        return Err("dim, ple_dim (0 or a multiple of 32) and vocab must be multiples of 32 on the DSP".into());
    }
    if pd > 0 && w.ple.is_none() {
        return Err("the DSP's per-layer path needs the per-layer embedding table when `ple_dim` is set".into());
    }
    let mut max_q = 0;
    let mut max_qkv = 0;
    let mut max_hid = 0;
    let mut max_nb = dim / 32;
    for (l, lw) in w.layers.iter().enumerate() {
        let what = |s: &str| format!("layer {l} {s}");
        let hid = c.hidden_of(l);
        if !hid.is_multiple_of(32) {
            return Err(what("has an FFN width that is not a multiple of 32"));
        }
        if lw.post_attn_norm.is_none() || lw.post_ffn_norm.is_none() {
            return Err(what("lacks a post-norm"));
        }
        match c.kind(l) {
            LayerKind::Attention { rope, .. } => {
                let a = lw.attention().ok_or_else(|| what("is not attention"))?;
                let hs = c.head_dim_of(l);
                if !hs.is_multiple_of(64) || hs > 512 {
                    return Err(what(&format!("has head size {hs}; the DSP takes multiples of 64 up to 512")));
                }
                if rope.layout != RopeLayout::Halves || rope.pairs > hs / 2 {
                    return Err(what("rotates adjacent pairs; the DSP's per-layer path rotates halves"));
                }
                if a.bq.is_some() || a.bk.is_some() || a.bv.is_some() {
                    return Err(what("has q/k/v biases, which the DSP's per-layer path does not"));
                }
                if a.q_norm.is_none() || (c.owns_kv(l) && a.k_norm.is_none()) {
                    return Err(what("lacks a q/k norm"));
                }
                if c.owns_kv(l) && a.kv().is_none() {
                    return Err(what("owns its cache but has no K/V"));
                }
                let (q, kv) = (c.q_dim(l), c.kv_dim_of(l));
                // The gate is padded to a 32-row HMX tile.
                let gate = if a.gate.is_some() { 32 } else { 0 };
                max_q = max_q.max(q);
                max_qkv = max_qkv.max(q + if c.owns_kv(l) { 2 * kv } else { 0 } + gate);
                max_nb = max_nb.max(q / 32).max(hid / 32).max(pd / 32);
            }
            LayerKind::DeltaNet { .. } => return Err(format!("layer {l} is Gated DeltaNet, which is CPU-only")),
            LayerKind::Mlp => return Err(format!("layer {l} is a lone MLP, which is CPU-only")),
            LayerKind::Conv { .. } => {
                let cw = lw.conv().ok_or_else(|| what("is not a short convolution"))?;
                if !matches!(cw.conv, Weight::F32(_)) {
                    return Err(what("shortconv.conv is not f32"));
                }
                max_q = max_q.max(dim);
                max_qkv = max_qkv.max(3 * dim);
                max_nb = max_nb.max(dim / 32).max(hid / 32);
            }
        }
        max_hid = max_hid.max(hid);
    }
    let round32 = |n: usize| n.div_ceil(32) * 32;
    let (qkv_stride, att_stride, hb_stride) = (round32(max_qkv), round32(max_q), round32(2 * max_hid));
    let xq_stride = (40 * max_nb).div_ceil(128) * 128;

    // RoPE tables: one per distinct (head size, θ, scaling), hs / 2 pairs
    // each.
    let mut rot_kinds: Vec<(usize, f32, usize, Vec<f32>)> = Vec::new();
    let mut pairs = 0;
    for l in 0..nl {
        if !c.is_attention(l) {
            continue;
        }
        let (hs, theta) = (c.head_dim_of(l), c.rope(l).theta);
        let freqs = &c.rope(l).freqs;
        match rot_kinds.iter().find(|&&(h, t, _, _)| h == hs && t == theta) {
            Some((_, _, _, f)) if f != freqs => {
                return Err(format!("layers with head size {hs} and θ {theta} differ in RoPE scaling; the DSP has one table per (head size, θ)"));
            }
            Some(_) => {}
            None => {
                rot_kinds.push((hs, theta, pairs, freqs.clone()));
                pairs += hs / 2;
            }
        }
    }
    let rot_stride = round32(2 * pairs);

    // The weights buffer.
    let mut wl = Layout::default();
    let mut desc = vec![0u32; g::LAYER0 + nl * g::L_N];
    let mut mats = Vec::new();
    let mut vecs: Vec<(usize, &[f32])> = Vec::new();
    let mut owned: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut hmx = true;
    // Writes up to `max` runs into o; whether each dequantizes into HMX tiles.
    let put_runs = |o: &mut [u32], max: usize, r: Vec<[u32; 3]>| {
        assert!(r.len() <= max);
        o[..3 * r.len()].copy_from_slice(r.as_flattened());
        r.iter().all(|run| run[2] == 0 || DspFormat::on_hmx(run[1]))
    };
    let put_vec = |wl: &mut Layout, vecs: &mut Vec<(usize, &'a [f32])>, v: &'a [f32]| {
        let at = wl.take(4 * v.len());
        vecs.push((at, v));
        at as u32
    };
    let put_owned = |wl: &mut Layout, owned: &mut Vec<(usize, Vec<f32>)>, v: Vec<f32>| {
        let at = wl.take(4 * v.len());
        owned.push((at, v));
        at as u32
    };
    for (l, lw) in w.layers.iter().enumerate() {
        let p = if pd > 0 { Some(lw.ple.as_ref().ok_or_else(|| format!("layer {l} has no per-layer block"))?) } else { None };
        let hid = c.hidden_of(l);
        let what = format!("layer {l}'s matrices");
        let o = &mut desc[g::LAYER0 + l * g::L_N..][..g::L_N];
        let one = |o: &mut [u32], r: Vec<[u32; 3]>| {
            assert_eq!(r.len(), 1);
            o[0] = r[0][0];
            o[1] = r[0][1];
            r
        };
        let attn_norm = put_vec(&mut wl, &mut vecs, &lw.attn_norm);
        let post_attn = put_vec(&mut wl, &mut vecs, lw.post_attn_norm.as_ref().unwrap());
        let ffn_norm = put_vec(&mut wl, &mut vecs, &lw.ffn_norm);
        let post_ffn = put_vec(&mut wl, &mut vecs, lw.post_ffn_norm.as_ref().unwrap());
        let (kind, width, taps, q_norm, k_norm) = match c.kind(l) {
            LayerKind::Attention { rope, .. } => {
                let a = lw.attention().ok_or_else(|| format!("layer {l} is not attention"))?;
                let (hs, q, kv, own) = (c.head_dim_of(l), c.q_dim(l), c.kv_dim_of(l), c.owns_kv(l));
                let mut qkv = vec![(&a.wq, q)];
                if own {
                    let (wk, wv) = a.kv().unwrap();
                    qkv.extend([(wk, kv), (wv, kv)]);
                }
                hmx &= put_runs(&mut o[g::L_QKV..], 3, place(&mut wl, &mut mats, &qkv, dim, &what)?);
                match &a.gate {
                    Some(g) => {
                        let r = place(&mut wl, &mut mats, &[(g, c.n_heads)], dim, &what)?;
                        o[g::L_GATE..][..3].copy_from_slice(&r[0]);
                        o[g::L_GATE + 2] = 32;
                        hmx &= DspFormat::on_hmx(r[0][1]);
                    }
                    None => o[g::L_GATE..][..3].fill(0),
                }
                let r = one(&mut o[g::L_WO..], place(&mut wl, &mut mats, &[(&a.wo, dim)], q, &what)?);
                hmx &= DspFormat::on_hmx(r[0][1]);
                let q_norm = put_vec(&mut wl, &mut vecs, a.q_norm.as_ref().unwrap());
                let k_norm = match &a.k_norm {
                    Some(n) if own => put_vec(&mut wl, &mut vecs, n),
                    _ => q_norm,
                };
                let rot_off = rot_kinds.iter().find(|&&(h, t, _, ref f)| h == hs && t == rope.theta && f == &rope.freqs).unwrap().2;
                o[g::L_HS] = hs as u32;
                o[g::L_Q_DIM] = q as u32;
                o[g::L_KV_DIM] = kv as u32;
                o[g::L_OWN] = own as u32;
                o[g::L_WINDOW] = c.window(l).unwrap_or(0) as u32;
                o[g::L_ROT_OFF] = rot_off as u32;
                o[g::L_PAIRS] = rope.pairs as u32;
                // The kernels' 1/√hs, times this, is the model's score scale.
                o[g::L_QSCALE] = c.attn_scale.map_or(1.0, |s| s * (hs as f32).sqrt()).to_bits();
                (0, 0, 0, q_norm, k_norm)
            }
            LayerKind::DeltaNet { .. } => return Err(format!("layer {l} is Gated DeltaNet, which is CPU-only")),
            LayerKind::Mlp => return Err(format!("layer {l} is a lone MLP, which is CPU-only")),
            LayerKind::Conv { width } => {
                let cw = lw.conv().ok_or_else(|| format!("layer {l} is not a short convolution"))?;
                let r = place(&mut wl, &mut mats, &[(&cw.in_proj, 3 * dim)], dim, &what)?;
                o[g::L_QKV..][..3].copy_from_slice(&r[0]);
                o[g::L_QKV + 3..][..6].fill(0);
                hmx &= DspFormat::on_hmx(r[0][1]);
                o[g::L_GATE..][..3].fill(0);
                let r = one(&mut o[g::L_WO..], place(&mut wl, &mut mats, &[(&cw.out_proj, dim)], dim, &what)?);
                hmx &= DspFormat::on_hmx(r[0][1]);
                // The HVX kernel reads tap k for 32 channels at a time.
                let taps = match &cw.conv {
                    Weight::F32(f) => {
                        let mut t = vec![0.0; *width * dim];
                        for ch in 0..dim {
                            for k in 0..*width {
                                t[k * dim + ch] = f[ch * *width + k];
                            }
                        }
                        put_owned(&mut wl, &mut owned, t)
                    }
                    _ => unreachable!(),
                };
                o[g::L_HS] = 0;
                o[g::L_Q_DIM] = 0;
                o[g::L_KV_DIM] = 0;
                o[g::L_OWN] = 0;
                o[g::L_WINDOW] = 0;
                o[g::L_ROT_OFF] = 0;
                o[g::L_PAIRS] = 0;
                o[g::L_QSCALE] = 1.0f32.to_bits();
                (1, *width, taps, attn_norm, attn_norm)
            }
        };
        hmx &= put_runs(&mut o[g::L_GU..], 2, place(&mut wl, &mut mats, &[(&lw.w_gate, hid), (&lw.w_up, hid)], dim, &what)?);
        let r = one(&mut o[g::L_DOWN..], place(&mut wl, &mut mats, &[(&lw.w_down, dim)], hid, &what)?);
        hmx &= DspFormat::on_hmx(r[0][1]);
        // The per-layer block is Gemma 4's; without PLE its runs are empty.
        match p {
            Some(p) => {
                let r = one(&mut o[g::L_INP_GATE..], place(&mut wl, &mut mats, &[(&p.inp_gate, pd)], dim, &what)?);
                hmx &= DspFormat::on_hmx(r[0][1]);
                let r = one(&mut o[g::L_PROJ..], place(&mut wl, &mut mats, &[(&p.proj, dim)], pd, &what)?);
                hmx &= DspFormat::on_hmx(r[0][1]);
            }
            None => {
                o[g::L_INP_GATE..][..2].fill(0);
                o[g::L_PROJ..][..2].fill(0);
            }
        }
        let post_ple = match p {
            Some(p) => put_vec(&mut wl, &mut vecs, &p.post_norm),
            None => q_norm,
        };
        let norms = [attn_norm, post_attn, ffn_norm, post_ffn, q_norm, k_norm, post_ple];
        o[g::L_NORMS..][..7].copy_from_slice(&norms);
        o[g::L_HIDDEN] = hid as u32;
        o[g::L_KIND] = kind;
        o[g::L_WIDTH] = width as u32;
        o[g::L_TAPS] = taps;
        o[g::L_CONV_STATE] = 0;
        o[g::L_OUT_SCALE] = lw.out_scale.unwrap_or(1.0).to_bits();
        o[g::L_KC] = 0;
        o[g::L_VC] = 0;
    }
    desc[g::FINAL_NORM] = put_vec(&mut wl, &mut vecs, &w.final_norm);
    let cls = w.classifier.as_ref().unwrap_or(&w.token_embedding);
    let r = place(&mut wl, &mut mats, &[(cls, vocab)], dim, "the classifier")?;
    (desc[g::CLS], desc[g::CLS_FMT]) = (r[0][0], r[0][1]);
    // The per-layer table's projection, where it is in a DSP format
    // ([`Weights::ple_table_to_q8_0`]).
    desc[g::PLE_FMT] = u32::MAX;
    let mut ple_proj = false;
    if let Some(p) = w.ple.as_ref().filter(|p| pd > 0 && DspFormat::of(&p.proj).is_some()) {
        let r = place(&mut wl, &mut mats, &[(&p.proj, nl * pd)], dim, "the per-layer projection")?;
        (desc[g::PLE_PROJ], desc[g::PLE_FMT]) = (r[0][0], r[0][1]);
        desc[g::PLE_NORM] = put_vec(&mut wl, &mut vecs, &p.proj_norm);
        hmx &= DspFormat::on_hmx(r[0][1]);
        ple_proj = true;
    }
    // A prompt's products run on HMX only if each fits; the classifier's
    // run on HMX too when a prompt keeps every token's logits.
    hmx &= DspFormat::on_hmx(r[0][1]);
    let hmx_cap = hmx_tokens(max_nb);
    let hmx = hmx && hmx_cap > 0;
    let b = if hmx { batch.max(1).min(hmx_cap) } else { batch.max(1) }.min(seq);

    // The state buffer: `rows` rows of each activation (at least MAX_FEW,
    // a few-token pass's), the cache, scores for every DSP thread.
    let rows = b.max(MAX_FEW);
    if !taps.is_sorted_by(|a, b| a < b) || taps.iter().any(|&l| l >= nl) {
        return Err(format!("tapped layers {taps:?} of {nl}: they must ascend"));
    }
    let keep = if taps.is_empty() { 0 } else { rows };
    let mut conv_off = vec![0usize; nl];
    let mut conv_total = 0usize;
    for l in 0..nl {
        if !c.is_attention(l) {
            conv_off[l] = conv_total;
            conv_total += if keep > 0 { 12 + keep } else { 6 } * dim;
        }
    }
    let round = seq.div_ceil(64) * 64;
    let s_stride = if round.is_power_of_two() { round + 64 } else { round };
    let mut sl = Layout::default();
    for (i, n) in [
        (g::X, 4 * dim * rows),
        (g::XB, 4 * dim * rows),
        (g::TMP, 4 * dim * rows),
        (g::XQ, MAX_FEW * xq_stride),
        (g::QKV, 4 * qkv_stride * rows),
        (g::ATT, 4 * att_stride * rows),
        (g::HB, 4 * hb_stride * rows),
        (g::PG, 4 * pd * rows),
        (g::PLE_IN, 4 * nl * pd * rows),
        (g::LOGITS, 4 * vocab * if all_logits { rows } else { MAX_FEW }),
        (g::ROT, 4 * rot_stride * rows),
        (g::SCORES, 4 * s_stride * 8),
        (g::PROF, 8 * GEMMA_STAGES.len()),
        (g::CONV, 4 * conv_total),
        (g::FEATS, 4 * taps.len() * dim * rows),
        (g::BEST, 4 * keep),
        (g::PLE_OUT, if ple_proj { 4 * nl * pd * rows } else { 0 }),
    ] {
        desc[i] = u32::try_from(sl.take(n)).map_err(|_| "the DSP's state does not fit 4 GB")?;
    }
    for l in 0..nl {
        if !c.is_attention(l) {
            desc[g::LAYER0 + l * g::L_N + g::L_CONV_STATE] = desc[g::CONV] / 4 + conv_off[l] as u32;
        }
    }
    // The cache: the layers that own one, keys transposed (kv_dim rows of
    // s_stride positions), values position-major; a sharing layer points
    // at its source's.
    let mut cache = vec![(0u32, 0u32); nl];
    for (l, entry) in cache.iter_mut().enumerate() {
        if c.is_attention(l) && c.owns_kv(l) {
            let kv = c.kv_dim_of(l);
            let kc = sl.take(2 * kv * s_stride);
            let vc = sl.take(2 * kv * seq);
            *entry = (u32::try_from(kc).map_err(|_| "the KV cache does not fit 4 GB")?, vc as u32);
        }
    }
    for l in 0..nl {
        if !c.is_attention(l) {
            continue;
        }
        let src = c.kv_source_of(l);
        if !c.owns_kv(src) || (src != l && c.kv_dim_of(src) != c.kv_dim_of(l)) {
            return Err(format!("layer {l} reads layer {src}'s cache, which has another shape"));
        }
        let o = &mut desc[g::LAYER0 + l * g::L_N..][..g::L_N];
        (o[g::L_KC], o[g::L_VC]) = cache[src];
    }
    let s_bytes = u32::try_from(sl.0).map_err(|_| "the DSP's state does not fit 4 GB")?;
    let w_bytes = u32::try_from(wl.0).map_err(|_| "the weights do not fit one 4 GB DSP buffer")?;

    desc[g::DIM] = dim as u32;
    desc[g::LAYERS] = nl as u32;
    desc[g::HEADS] = c.n_heads as u32;
    desc[g::KV_HEADS] = c.n_kv_heads as u32;
    desc[g::VOCAB] = vocab as u32;
    desc[g::SEQ_LEN] = seq as u32;
    desc[g::PLE_DIM] = pd as u32;
    desc[g::EPS] = c.norm_eps.to_bits();
    desc[g::CAP] = c.logit_softcap.unwrap_or(0.0).to_bits();
    // Bit 0: v gets an RMSNorm without gain; bit 1: SwiGLU (else GELU).
    desc[g::FLAGS] = c.v_norm as u32 | (u32::from(c.activation == Activation::SwiGlu) << 1);
    desc[g::W_BYTES] = w_bytes;
    desc[g::S_BYTES] = s_bytes;
    desc[g::BATCH] = b as u32;
    desc[g::XQ_STRIDE] = xq_stride as u32;
    desc[g::QKV_STRIDE] = qkv_stride as u32;
    desc[g::ATT_STRIDE] = att_stride as u32;
    desc[g::HB_STRIDE] = hb_stride as u32;
    desc[g::ROT_STRIDE] = rot_stride as u32;
    desc[g::KV_STRIDE] = s_stride as u32;
    let mask = taps.iter().fold(0u64, |m, &l| m | 1 << l);
    (desc[g::KEEP], desc[g::TAPS_LO], desc[g::TAPS_HI]) = (keep as u32, mask as u32, (mask >> 32) as u32);
    let at = |i: usize| desc[i] as usize;
    let rows = Rows {
        x_at: at(g::X),
        ple_at: at(g::PLE_IN),
        ple_proj,
        rot_at: at(g::ROT),
        logits_at: at(g::LOGITS),
        xb_at: at(g::XB),
        prof_at: at(g::PROF),
        rot_stride,
        rot_kinds,
        cache: (0..nl).map(|l| (c.is_attention(l) && c.owns_kv(l)).then(|| (cache[l].0 as usize, cache[l].1 as usize))).collect(),
        kv_stride: s_stride,
        keep,
        feats_at: at(g::FEATS),
        best_at: at(g::BEST),
        taps: taps.len(),
        conv: (0..nl).map(|l| (!c.is_attention(l)).then(|| desc[g::LAYER0 + l * g::L_N + g::L_CONV_STATE] as usize)).collect(),
    };
    Ok(Plan { desc, mats, vecs, owned, w_bytes: wl.0, s_bytes: sl.0, batch: b, hmx, rows })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c_enum(first: &str) -> Vec<String> {
        super::super::tests::c_enum(include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/dsp/gemma.c")), first)
    }

    /// The `desc` constants here and dsp/gemma.c's enums agree: names in
    /// the same order, so each index means the same on both sides.
    #[test]
    fn desc_matches_gemma_c() {
        let top = c_enum("G_DIM");
        assert_eq!(top[..g::NAMES.len()], g::NAMES.map(String::from), "dsp/gemma.c's desc enum");
        assert_eq!(top.get(g::LAYER0).map(String::as_str), Some("G_LAYER0"));
        let per = c_enum("GL_HS");
        assert_eq!(per[..g::L_NAMES.len()], g::L_NAMES.map(String::from), "dsp/gemma.c's per-layer enum");
        let after = [
            "GL_QKV",
            "GL_GATE",
            "GL_WO",
            "GL_GU",
            "GL_DOWN",
            "GL_INP_GATE",
            "GL_PROJ",
            "GL_ATTN_NORM",
            "GL_POST_ATTN",
            "GL_FFN_NORM",
            "GL_POST_FFN",
            "GL_Q_NORM",
            "GL_K_NORM",
            "GL_POST_PLE",
            "GL_N",
        ];
        assert_eq!(per[g::L_NAMES.len()..], after.map(String::from));
        // The run slots are spaced as here.
        let src = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/dsp/gemma.c"));
        for (line, want) in [
            ("GL_GATE = GL_QKV + ", g::L_GATE - g::L_QKV),
            ("GL_WO = GL_GATE + ", g::L_WO - g::L_GATE),
            ("GL_GU = GL_WO + ", g::L_GU - g::L_WO),
            ("GL_DOWN = GL_GU + ", g::L_DOWN - g::L_GU),
        ] {
            assert!(src.contains(&format!("{line}{want},")), "dsp/gemma.c: {line}{want}");
        }
        assert_eq!(per.last().map(String::as_str), Some("GL_N"));
        let stages = c_enum("S_QKV");
        assert_eq!(stages.len(), GEMMA_STAGES.len() + 1, "dsp/gemma.c's stages: {stages:?}");
    }

    /// HMX's limit as dsp/hmx.c's `hmx_fits` (3 MB of activation tiles):
    /// Gemma's widest FFN input (12288, 384 blocks) takes 128 tokens.
    #[test]
    fn hmx_token_limit() {
        assert_eq!(hmx_tokens(384), 128);
        assert_eq!(hmx_tokens(152), 320);
        assert_eq!(hmx_tokens(48), 1024);
        assert_eq!(hmx_tokens(1000), 0);
    }

    /// The layout of the real Gemma 4 E2B files (Q4_0 and Q4_K_M) on the
    /// PC: every matrix in a DSP format (after the per-layer F32 matrices
    /// go to Q8_0), the per-layer shapes and RoPE tables as the config says,
    /// sharing layers on their source's cache, the prompt batch capped at
    /// HMX's 128, and every placed range inside its buffer.
    #[test]
    fn gemma4_layout() {
        for file in ["gguf/gemma-4-E2B-it-Q4_0.gguf", "gguf/gemma-4-E2B-it-Q4_K_M.gguf"] {
            let Some(path) = crate::testutil::golden(file) else { continue };
            let (c, mut w, _) = crate::model::gguf::load(&path, 4096).unwrap();
            w.ple_to_q8_0(&c);
            w.ple_table_to_q8_0(c.dim);
            let p = plan(&c, &w, 128, false, &[]).unwrap_or_else(|e| panic!("{file}: {e}"));
            assert!(p.hmx, "{file}: every run should dequantize into HMX tiles");
            assert_eq!(p.batch, 128, "{file}");
            // C0 mapped 1.6 GB + 192 MB at once on the phone; Q4_K_M's
            // DSP layout is larger than Q4_0's (its scales stored as f32).
            println!("{file}: weights {} MB, state {} MB at 4096 positions", p.w_bytes >> 20, p.s_bytes >> 20);
            assert!(p.w_bytes < 1800 << 20, "{file}: {} MB of weights", p.w_bytes >> 20);
            // Matrices back to back, each in a DSP format, inside the buffer.
            let mut prev = None;
            for &(at, m, rows) in &p.mats {
                assert!(DspFormat::of(m).is_some() && rows > 0 && at.is_multiple_of(128) && at < p.w_bytes, "{file}: a matrix at {at}");
                assert!(prev.is_none_or(|q| at > q), "{file}: matrices out of order at {at}");
                prev = Some(at);
            }
            for &(at, v) in &p.vecs {
                assert!(at.is_multiple_of(128) && at + 4 * v.len() <= p.w_bytes);
            }
            let d = &p.desc;
            assert!(p.rows.ple_proj && d[g::PLE_FMT] == DspFormat::Q8_0 as u32, "{file}: the per-layer projection");
            assert!(d[g::PLE_OUT] as usize + 4 * c.n_layers * c.ple_dim * 128 <= p.s_bytes);
            let s = d[g::KV_STRIDE] as usize;
            assert!(s >= 4096 && s.is_multiple_of(64) && !s.is_power_of_two());
            let mut sharing = 0;
            for l in 0..c.n_layers {
                let o = &d[g::LAYER0 + l * g::L_N..][..g::L_N];
                let hs = c.head_dim_of(l);
                assert_eq!(
                    (o[g::L_HS], o[g::L_Q_DIM], o[g::L_KV_DIM], o[g::L_HIDDEN]),
                    (hs as u32, c.q_dim(l) as u32, c.kv_dim_of(l) as u32, c.hidden_of(l) as u32)
                );
                assert_eq!(o[g::L_WINDOW] as usize, c.window(l).unwrap_or(0));
                assert_eq!(f32::from_bits(o[g::L_QSCALE]), (hs as f32).sqrt(), "Gemma's score scale 1, folded into q");
                let (h, theta, first, _) = p.rows.rot_kinds.iter().find(|k| k.2 == o[g::L_ROT_OFF] as usize).unwrap();
                assert_eq!((*h, *theta), (hs, c.rope(l).theta));
                assert!(2 * (first + hs / 2) <= p.rows.rot_stride);
                let src = c.kv_source_of(l);
                let so = &d[g::LAYER0 + src * g::L_N..][..g::L_N];
                assert_eq!((o[g::L_KC], o[g::L_VC]), (so[g::L_KC], so[g::L_VC]));
                assert!(o[g::L_KC] as usize + 2 * c.kv_dim_of(l) * s <= p.s_bytes && o[g::L_VC] as usize + 2 * c.kv_dim_of(l) * 4096 <= p.s_bytes);
                let q_rows: u32 = (0..3).map(|r| o[g::L_QKV + 3 * r + 2]).sum();
                assert_eq!(q_rows as usize, c.q_dim(l) + if c.owns_kv(l) { 2 * c.kv_dim_of(l) } else { 0 });
                sharing += usize::from(!c.owns_kv(l));
            }
            assert_eq!(sharing, 20, "{file}: layers 15-34 share K/V");
            assert_eq!(p.rows.rot_kinds.len(), 2, "{file}: sliding and full RoPE tables");
            assert!(f32::from_bits(d[g::CAP]) == 30.0 && d[g::FLAGS] == 1);
        }
    }

    /// LFM3's three official files: 13 conv / 11 attention layers, the conv
    /// matrices and state, the gate's run, and the prompt batch HMX's
    /// 192-token limit allows.
    #[test]
    fn lfm3_layout() {
        for file in ["gguf/LFM3-1.7B-Q4_K_M.gguf", "gguf/LFM3-1.7B-Q8_0.gguf", "gguf/LFM3-1.7B-QAD-Q4_0.gguf"] {
            let Some(path) = crate::testutil::golden(file) else { continue };
            let (c, w, _) = crate::model::gguf::load(&path, 4096).unwrap();
            let p = plan(&c, &w, 192, false, &[]).unwrap_or_else(|e| panic!("{file}: {e}"));
            assert!(p.hmx && p.batch == 192, "{file}: hmx {} batch {}", p.hmx, p.batch);
            assert_eq!(p.desc[g::FLAGS] & 2, 2, "{file}: SwiGLU");
            assert_eq!(p.rows.rot_kinds.len(), 2, "{file}: two RoPE tables");
            let d = &p.desc;
            assert_eq!(d[g::QKV_STRIDE] as usize, 3 * c.dim, "{file}: the conv in_proj's row");
            let mut conv = 0;
            let mut attn = 0;
            for l in 0..c.n_layers {
                let o = &d[g::LAYER0 + l * g::L_N..][..g::L_N];
                if c.is_attention(l) {
                    attn += 1;
                    assert_eq!(o[g::L_KIND], 0);
                    let q_rows: u32 = (0..3).map(|r| o[g::L_QKV + 3 * r + 2]).sum();
                    assert_eq!(q_rows as usize, c.q_dim(l) + 2 * c.kv_dim_of(l), "{file}: layer {l} q/k/v");
                    assert_eq!(o[g::L_GATE + 2], 32, "{file}: layer {l} gate rows");
                    continue;
                }
                conv += 1;
                assert_eq!(o[g::L_KIND], 1);
                assert_eq!(o[g::L_WIDTH], 7);
                assert_eq!(o[g::L_QKV + 2] as usize, 3 * c.dim, "{file}: layer {l} in_proj");
                assert_eq!(o[g::L_QKV + 5], 0, "{file}: layer {l}'s empty qkv runs");
                assert_eq!(o[g::L_QKV + 8], 0, "{file}: layer {l}'s empty qkv runs");
                assert_ne!(o[g::L_TAPS], 0);
                let state = o[g::L_CONV_STATE] as usize;
                assert!(state >= d[g::CONV] as usize / 4 && state + 6 * c.dim <= (d[g::CONV] as usize + 4 * 13 * 6 * c.dim) / 4);
            }
            assert_eq!((conv, attn), (13, 11), "{file}");
            assert!(p.w_bytes < 2 << 30 && p.s_bytes < 256 << 20, "{file}: weights {} MB, state {} MB", p.w_bytes >> 20, p.s_bytes >> 20);
        }
    }

    /// What the per-layer path refuses, it says: SmolLM2 has no post-norms,
    /// which this path needs.
    #[test]
    fn refuses_other_models() {
        let Some(path) = crate::testutil::golden("gguf/smollm2-135m-q4_0.gguf") else { return };
        let (c, w, _) = crate::model::gguf::load(&path, 64).unwrap();
        let e = plan(&c, &w, 32, false, &[]).err().unwrap();
        assert!(e.contains("lacks a post-norm"), "{e}");
    }
}
