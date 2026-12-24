//! Loader for GGUF model files (llama.cpp's format): `llama`, `qwen2`,
//! `qwen3`, `lfm3`, `gemma4` and `qwen35` architectures, tensors in f32 / f16 / bf16 / Q8_0 /
//! Q4_0 / Q5_0 / Q4_K / Q6_K (and Q5_K for Gemma 4's per-layer embedding
//! table, which is only looked up).
//!
//! Hyperparameters come from metadata keys prefixed with the architecture
//! name (`qwen2.embedding_length`, `qwen2.attention.head_count_kv`, …).
//! Tensor names follow llama.cpp: `token_embd`, `blk.N.attn_q`,
//! `blk.N.ffn_down`, `output_norm`, `output` (absent when tied).
//!
//! **RoPE layout depends on the architecture.** llama.cpp's converter
//! permutes the rows of Q and K for `llama` models so that the cheaper
//! adjacent-pair rotation gives the same result as Hugging Face's
//! rotate-half on the original rows; `qwen2` files are not permuted and use
//! rotate-half ("NeoX") directly. Using the wrong one for a file still runs —
//! and produces garbage.
//!
//! Family facts (norm placement, Q/K norms, RoPE variant and scaling,
//! sliding-window pattern, layer kinds, …) come from the [`Arch`] table in
//! `config.rs`, looked up by `general.architecture` once; this module has no
//! per-family branches.
//!
//! f32 and quantized matrices are used **in place** from the memory map (no
//! copy: the kernel can evict and re-read those pages under memory
//! pressure); f16/bf16 matrices are widened to owned f32. Norm gains and
//! biases (small, always f32) are copied.

use super::config::{Arch, Config, DeltaShape, LayerKind, LayerPlan, MoeShape, RopePairs};
use super::moe::{ExpertStore, ExpertTensor, LayerExperts};
use super::transformer::{AttentionWeights, ConvWeights, DeltaNetWeights, LayerWeights, Mixer, PleTable, PleWeights, Router, Weights};
use crate::aligned::AlignedBuf;
use crate::format::gguf::{GgmlType, Gguf, Value};
use crate::format::safetensors::{bf16_to_f32, f16_to_f32};
use crate::weight::{Floats, Mapped, Rows, Store, Weight};
use std::io;
use std::path::Path;

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Opens a GGUF file and builds the config and weights from it.
pub fn load(path: impl AsRef<Path>, max_seq: usize) -> io::Result<(Config, Weights, Gguf)> {
    load_loops(path, max_seq, None)
}

/// [`load`] with the loops per token of a looped model (Dory2); `None` is
/// the file's own count. A model without loops refuses a count.
pub fn load_loops(path: impl AsRef<Path>, max_seq: usize, loops: Option<usize>) -> io::Result<(Config, Weights, Gguf)> {
    let g = Gguf::open(path.as_ref())?;
    let arch = g.get("general.architecture").and_then(Value::as_str).ok_or_else(|| bad("no general.architecture".into()))?;
    if arch == "dory2" {
        let (config, weights) = super::transformer::dory2::load(&g, max_seq, loops)?;
        return Ok((config, weights, g));
    }
    if loops.is_some() {
        return Err(bad(format!("a loop count is for looped models (dory2); {arch:?} has none")));
    }
    let a = Arch::get(arch)
        .ok_or_else(|| bad(format!("architecture {arch:?} is not supported ({}, dory2)", Arch::all().map(|a| a.name).collect::<Vec<_>>().join(", "))))?;
    let key = |k: &str| g.get(&format!("{arch}.{k}"));
    let num = |k: &str| key(k).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| bad(format!("missing {arch}.{k}")));
    let arr = |k: &str| key(k).and_then(Value::as_array);
    let n_heads = num("attention.head_count")?;
    let dim = num("embedding_length")?;
    // `block_count` includes the multi-token-prediction layers at the end
    // (Qwen3.5: one), which llama.cpp's converter leaves out of the file
    // and a plain forward pass does not run.
    let n_layers = num("block_count")? - key("nextn_predict_layers").and_then(Value::as_u64).unwrap_or(0) as usize;
    let embd = g.tensor("token_embd.weight").ok_or_else(|| bad("no token_embd.weight".into()))?;
    let head_dim = key("attention.key_length").and_then(Value::as_u64).map(|v| v as usize).unwrap_or(dim / n_heads);
    let kv_arr: Option<Vec<usize>> = arr("attention.head_count_kv").map(|a| a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect());
    let n_kv_heads = kv_arr
        .as_ref()
        .and_then(|a| a.iter().copied().find(|&v| v > 0))
        .or_else(|| key("attention.head_count_kv").and_then(Value::as_u64).map(|v| v as usize))
        .unwrap_or(n_heads);
    let window = key("attention.sliding_window").and_then(Value::as_u64).unwrap_or(256) as usize;
    // Gemma 3's file has no pattern array: every 6th layer (the last of
    // each group) is full attention, as llama.cpp's `load_swa_pattern(6)`.
    let sliding: Option<Vec<bool>> = if a.sliding_window {
        match arr("attention.sliding_window_pattern") {
            Some(a) => Some(a.iter().take(n_layers).map(|v| matches!(v, Value::Bool(true))).collect()),
            None if a.swa_pattern > 0 => Some((0..n_layers).map(|l| l % a.swa_pattern < a.swa_pattern - 1).collect()),
            None => return Err(bad(format!("missing {arch}.attention.sliding_window_pattern"))),
        }
    } else {
        None
    };
    let theta_full = key("rope.freq_base").and_then(Value::as_f64).unwrap_or(10000.0) as f32;
    let theta_swa = key("rope.freq_base_swa").and_then(Value::as_f64).map(|v| v as f32).or(a.local_rope_theta).unwrap_or(theta_full);
    let scaling = key("rope.scaling.type").and_then(Value::as_str).unwrap_or("none");
    if !matches!(scaling, "none" | "llama3" | "yarn") {
        return Err(bad(format!("rope scaling {scaling:?} is not supported (llama3, yarn)")));
    }
    // llama.cpp's converter bakes scaling into `rope_freqs.weight`: per-pair
    // divisors of the rotary frequency (1 is no scaling), which Llama 3's
    // scaled RoPE reads and LFM3 / Gemma 4 only use to mark the finite
    // prefix of their partial RoPE (their values are all 1).
    let raw_freqs = match g.tensor("rope_freqs.weight") {
        Some(t) if t.dims == [head_dim / 2] => Some(widen(g.data(t)?, t.ty, head_dim / 2)),
        _ => None,
    };
    let pairs_full = match a.rope_pairs {
        RopePairs::Full => head_dim / 2,
        RopePairs::FreqFactors => raw_freqs.as_ref().map_or(head_dim / 2, |f| f.iter().filter(|&&v| v < 1e29).count()),
        RopePairs::DimensionCount => num("rope.dimension_count")? / 2,
    };
    // The 1e30 sentinel (do not rotate) becomes 1: it is never read, because
    // `pairs` stops before it, but a stray read must not divide by 1e30.
    // These are the divisors of every attention layer; a family whose layers
    // scale differently (Gemma 3) builds its own per layer.
    let mut rope_freqs: Vec<f32> = raw_freqs.map(|f| f.iter().map(|&v| if v.is_finite() && v < 1e29 { v } else { 1.0 }).collect()).unwrap_or_default();
    // YaRN (Bonsai's Qwen3 files): per-pair divisors on top of any baked
    // ones, and a score scale (see `yarn`).
    let mut yarn_scale = 1.0f32;
    if scaling == "yarn" {
        let factor = key("rope.scaling.factor").and_then(Value::as_f64).ok_or_else(|| bad(format!("yarn: missing {arch}.rope.scaling.factor")))? as f32;
        let orig = num("rope.scaling.original_context_length")?;
        let beta = |k: &str, d: f32| key(k).and_then(Value::as_f64).map_or(d, |v| v as f32);
        let (div, m) = yarn(head_dim, theta_full, factor, orig, beta("rope.scaling.yarn_beta_fast", 32.0), beta("rope.scaling.yarn_beta_slow", 1.0));
        rope_freqs.resize(head_dim / 2, 1.0);
        rope_freqs.iter_mut().zip(&div).for_each(|(f, d)| *f *= d);
        yarn_scale = m * m;
    }
    // Qwen3.5: which layers are Gated DeltaNet, and their shapes. llama.cpp
    // calls the q/k heads `ssm.group_count`, the v heads
    // `ssm.time_step_rank`, the q/k head width `ssm.state_size` and the v
    // width of all heads `ssm.inner_size`.
    let recurrent = a.layers == LayerPlan::Recurrent;
    let recurrent_layers: Vec<bool> = if recurrent {
        match arr("attention.recurrent_layers") {
            Some(list) => list.iter().take(n_layers).map(|v| matches!(v, Value::Bool(true))).collect(),
            // Newer Qwen3.5 GGUFs give the pattern as "every Nth layer is
            // full attention" instead of a boolean per layer.
            None => {
                let interval = key("full_attention_interval").and_then(Value::as_u64).unwrap_or(0) as usize;
                if interval == 0 {
                    return Err(bad(format!("missing {arch}.attention.recurrent_layers or {arch}.full_attention_interval")));
                }
                (0..n_layers).map(|l| (l + 1) % interval != 0).collect()
            }
        }
    } else {
        Vec::new()
    };
    let delta = if recurrent {
        let (k_heads, v_heads) = (num("ssm.group_count")?, num("ssm.time_step_rank")?);
        if k_heads == 0 || !v_heads.is_multiple_of(k_heads) {
            return Err(bad(format!("Gated DeltaNet with {v_heads} v heads over {k_heads} q/k heads")));
        }
        DeltaShape { heads: k_heads, v_heads, k_dim: num("ssm.state_size")?, v_dim: num("ssm.inner_size")? / v_heads, householder: 1 }
    } else {
        DeltaShape::default()
    };
    let delta_width = if recurrent { num("ssm.conv_kernel")? } else { 0 };
    // Gemma 4: sliding layers have their own head size; the last
    // `shared_kv_layers` layers read the cache of the last layer of the same
    // kind before them that has one (llama.cpp's `kv_source`).
    let head_dim_swa = key("attention.key_length_swa").and_then(Value::as_u64).map_or(head_dim, |v| v as usize);
    let is_sliding = |l: usize| a.sliding_window && sliding.as_ref().and_then(|a| a.get(l)).copied().unwrap_or(false);
    let shared = if a.shared_kv { key("attention.shared_kv_layers").and_then(Value::as_u64).unwrap_or(0) as usize } else { 0 };
    if shared > 0 && n_layers < shared + 2 {
        return Err(bad(format!("{shared} shared KV layers of {n_layers}")));
    }
    let kv_from = n_layers - shared;
    let mut ffn: Vec<usize> = match arr("feed_forward_length") {
        Some(a) => a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect(),
        None => vec![num("feed_forward_length")?; n_layers],
    };
    // Mixture of experts (MiniCPM5): the layers from `leading_dense_block_count`
    // on route each token to `expert_used_count` of `expert_count` experts,
    // and their dense FFN is the shared experts' (`expert_shared_count` of
    // them side by side, as wide as that many experts).
    let moe = if a.moe {
        let gating = num("expert_gating_func")?;
        if gating != 2 {
            return Err(bad(format!("expert_gating_func {gating}: only sigmoid gating (2) is supported")));
        }
        let m = MoeShape {
            first: num("leading_dense_block_count")?,
            experts: num("expert_count")?,
            used: num("expert_used_count")?,
            ff: num("expert_feed_forward_length")?,
            norm: key("expert_weights_norm").and_then(Value::as_bool).unwrap_or(false),
            scale: key("expert_weights_scale").and_then(Value::as_f64).unwrap_or(1.0) as f32,
        };
        if m.used == 0 || m.used > m.experts || m.experts > 256 || m.first > n_layers {
            return Err(bad(format!("{} of {} experts from layer {}", m.used, m.experts, m.first)));
        }
        let shared_width = m.ff * key("expert_shared_count").and_then(Value::as_u64).unwrap_or(0) as usize;
        if shared_width == 0 {
            return Err(bad("a MoE model without a shared expert is not supported".into()));
        }
        ffn.iter_mut().skip(m.first).for_each(|f| *f = shared_width);
        Some(m)
    } else {
        None
    };
    if ffn.len() != n_layers || ffn.contains(&0) {
        return Err(bad(format!("feed_forward_length {ffn:?} for {n_layers} layers")));
    }
    // The conv state keeps the last 6 inputs, so the kernel is 1..=7 wide.
    let conv_width = if a.layers == LayerPlan::ShortConv {
        let width = key("shortconv.l_cache").and_then(Value::as_u64).map(|v| v as usize).unwrap_or(7);
        if !(1..=7).contains(&width) {
            return Err(bad(format!("shortconv.l_cache {width}: the short convolution supports widths 1 to 7")));
        }
        width
    } else {
        0
    };
    let layers = (0..n_layers)
        .map(|l| {
            let is_conv = a.layers == LayerPlan::ShortConv && kv_arr.as_ref().is_some_and(|a| a.get(l).copied().unwrap_or(0) == 0);
            if recurrent_layers.get(l).copied().unwrap_or(false) {
                LayerKind::DeltaNet { width: delta_width }
            } else if is_conv {
                LayerKind::Conv { width: conv_width }
            } else {
                let sl = is_sliding(l);
                let (theta, pairs) = if sl { (theta_swa, head_dim_swa / 2) } else { (theta_full, pairs_full) };
                LayerKind::Attention {
                    window: if sl { Some(window) } else { None },
                    rope: crate::model::config::Rope { theta, pairs, layout: a.gguf_rope_layout, freqs: rope_freqs.clone() },
                }
            }
        })
        .collect::<Vec<_>>();
    // PrismML's folded weight basis: validate the metadata here, and the
    // transformer applies the activation transform at every folded matmul.
    let hadamard = if let Some(v) = g.get("prism.hadamard.version") {
        let version = v.as_u64().ok_or_else(|| bad("prism.hadamard.version is not an integer".into()))?;
        if !matches!(version, 1 | 2) {
            return Err(bad(format!("unsupported prism.hadamard.version {version}")));
        }
        let block_size = g.get("prism.hadamard.block_size").and_then(Value::as_u64).ok_or_else(|| bad("missing prism.hadamard.block_size".into()))? as usize;
        if block_size == 0 || !block_size.is_power_of_two() {
            return Err(bad(format!("prism.hadamard.block_size {block_size} is not a power of two")));
        }
        if g.get("prism.hadamard.transform").and_then(Value::as_str) != Some("normalized-sylvester-walsh-hadamard") {
            return Err(bad("prism.hadamard.transform is not normalized-sylvester-walsh-hadamard".into()));
        }
        if g.get("prism.hadamard.axis").and_then(Value::as_str) != Some("input-last-dimension") {
            return Err(bad("prism.hadamard.axis is not input-last-dimension".into()));
        }
        let sign_mode = g.get("prism.hadamard.sign_mode").and_then(Value::as_str).unwrap_or("identity");
        if !matches!(sign_mode, "identity" | "explicit") {
            return Err(bad(format!("unsupported prism.hadamard.sign_mode {sign_mode:?}")));
        }
        let mut signs = Vec::new();
        if sign_mode == "explicit" {
            let widths = g.get("prism.hadamard.sign_widths").and_then(Value::as_array).ok_or_else(|| bad("missing prism.hadamard.sign_widths".into()))?;
            let values = g.get("prism.hadamard.sign_values").and_then(Value::as_array).ok_or_else(|| bad("missing prism.hadamard.sign_values".into()))?;
            let widths = widths.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect::<Vec<_>>();
            let values = values.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect::<Vec<_>>();
            let mut at = 0;
            for width in widths {
                if width == 0 || !width.is_multiple_of(block_size) || at + width > values.len() {
                    return Err(bad(format!("invalid prism.hadamard sign width {width}")));
                }
                let s = &values[at..at + width];
                if s.iter().any(|&v| v != 1.0 && v != -1.0) {
                    return Err(bad("prism.hadamard.sign_values must be ±1".into()));
                }
                signs.push((width, s.to_vec()));
                at += width;
            }
            if at != values.len() {
                return Err(bad("prism.hadamard.sign_values length does not match sign_widths".into()));
            }
        }
        let names = g.get("prism.hadamard.weight_names").and_then(Value::as_array).ok_or_else(|| bad("missing prism.hadamard.weight_names".into()))?;
        if names.is_empty() {
            return Err(bad("prism.hadamard.weight_names is empty".into()));
        }
        for name in names {
            let name = name.as_str().ok_or_else(|| bad("prism.hadamard.weight_names holds a non-string".into()))?;
            let t = g.tensor(name).ok_or_else(|| bad(format!("prism.hadamard weight {name} is not in the file")))?;
            let width = t.dims[0];
            if !width.is_multiple_of(block_size) {
                return Err(bad(format!("{name}: input width {width} is not a multiple of the Hadamard block {block_size}")));
            }
            if sign_mode == "explicit" && !signs.iter().any(|(w, _)| *w == width) {
                return Err(bad(format!("{name}: no prism.hadamard sign vector for width {width}")));
            }
        }
        let inverse = g
            .get("prism.hadamard.inverse_weight_names")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).any(|n| n == "token_embd.weight"));
        let embed_inverse = inverse.unwrap_or(false);
        if embed_inverse {
            let t = g.tensor("token_embd.weight").ok_or_else(|| bad("no token_embd.weight for the inverse lookup".into()))?;
            if !t.dims[0].is_multiple_of(block_size) {
                return Err(bad("token_embd input width is not a multiple of the Hadamard block".into()));
            }
            if sign_mode == "explicit" && !signs.iter().any(|(w, _)| *w == t.dims[0]) {
                return Err(bad(format!("token_embd.width: no prism.hadamard sign vector for width {}", t.dims[0])));
            }
        }
        let tied = g.get("prism.hadamard.tied_output").and_then(Value::as_bool).unwrap_or(false);
        if tied && (version != 2 || !embed_inverse) {
            return Err(bad("prism.hadamard.tied_output needs version 2 and the latent token_embd".into()));
        }
        let gdn_v_grouped = g.get("prism.hadamard.gdn_v_grouped").and_then(Value::as_bool).unwrap_or(false);
        Some(crate::model::config::Hadamard { block_size, signs, embed_inverse, gdn_v_grouped })
    } else {
        None
    };
    let config = Config {
        dim,
        hidden_dim: ffn.iter().copied().max().unwrap_or(0),
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        vocab_size: embd.dims[1],
        seq_len: num("context_length")?.min(max_seq),
        rope_theta: theta_full,
        rope_layout: a.gguf_rope_layout,
        norm_eps: key("attention.layer_norm_rms_epsilon").and_then(Value::as_f64).ok_or_else(|| bad("missing rms epsilon".into()))? as f32,
        layers,
        qk_norm: a.norms.qk,
        output_gate: a.output_gate,
        q_gate: a.q_gate,
        mrope: match arr("rope.dimension_sections") {
            Some(sections) if a.mrope => [0, 1, 2].map(|i| sections.get(i).and_then(Value::as_u64).unwrap_or(0) as usize),
            _ => [0; 3],
        },
        delta,
        sandwich_norm: a.norms.sandwich,
        head_dims: if head_dim_swa != head_dim { (0..n_layers).map(|l| if is_sliding(l) { head_dim_swa } else { head_dim }).collect() } else { Vec::new() },
        hidden_dims: if ffn.iter().any(|&f| f != ffn[0]) { ffn.clone() } else { Vec::new() },
        kv_source: if shared > 0 {
            (0..n_layers)
                .map(|l| {
                    if l < kv_from {
                        l
                    } else if is_sliding(l) {
                        kv_from - 2
                    } else {
                        kv_from - 1
                    }
                })
                .collect()
        } else {
            Vec::new()
        },
        // YaRN's magnitude scale multiplies both q and k, so the scores.
        attn_scale: if yarn_scale != 1.0 { Some(a.attn_scale.unwrap_or(1.0 / (head_dim as f32).sqrt()) * yarn_scale) } else { a.attn_scale },
        embed_scale: a.embed_scale.of(dim),
        logit_softcap: if a.logit_softcap { key("final_logit_softcapping").and_then(Value::as_f64).map(|v| v as f32).filter(|&v| v > 0.0) } else { None },
        hadamard,
        v_norm: a.norms.v,
        activation: a.activation,
        ple_dim: if a.per_layer_embedding { key("embedding_length_per_layer_input").and_then(Value::as_u64).unwrap_or(0) as usize } else { 0 },
        gate_elems: a.gate_elems,
        moe,
    };
    let c = &config;
    if shared > 0 && (0..c.n_layers).any(|l| c.kv_source_of(l) != l && c.window(l) != c.window(c.kv_source_of(l))) {
        return Err(bad("a shared-KV layer reads a layer of the other kind".into()));
    }
    let dim = c.dim;

    let matrix = |name: &str, rows: usize, cols: usize| matrix(&g, name, rows, cols);
    let rows = |name: &str, r: usize, cols: usize| rows(&g, name, r, cols);
    let vector = |name: &str, n: usize| vector(&g, name, n);
    let required = |name: &str, n: usize| vector(name, n)?.ok_or_else(|| bad(format!("missing tensor {name}")));
    let optional_matrix = |name: &str, rows: usize, cols: usize| -> io::Result<Option<Weight>> {
        if g.tensor(name).is_some() { matrix(name, rows, cols).map(Some) } else { Ok(None) }
    };

    let layers = (0..c.n_layers)
        .map(|l| {
            let p = format!("blk.{l}");
            let (hd, qd, kv_dim, hidden, own) = (c.head_dim_of(l), c.q_dim(l), c.kv_dim_of(l), c.hidden_of(l), c.owns_kv(l));
            // Shared-KV layers compute no K/V; files that still carry those
            // tensors (unsloth's Gemma 4 Q4_K_M) have them ignored.
            let own_matrix = |name: &str| if own { matrix(name, kv_dim, dim).map(Some) } else { Ok(None) };
            let own_vector = |name: &str, n: usize| if own { vector(name, n) } else { Ok(None) };
            let ffx = if c.is_moe(l) { "_shexp" } else { "" };
            let mixer = match c.kind(l) {
                LayerKind::Attention { .. } => Mixer::Attention(AttentionWeights {
                    wq: matrix(&format!("{p}.attn_q.weight"), if c.q_gate { 2 * qd } else { qd }, dim)?,
                    wk: own_matrix(&format!("{p}.attn_k.weight"))?,
                    wv: own_matrix(&format!("{p}.attn_v.weight"))?,
                    wo: matrix(&format!("{p}.attn_output.weight"), dim, qd)?,
                    bq: vector(&format!("{p}.attn_q.bias"), qd)?,
                    bk: own_vector(&format!("{p}.attn_k.bias"), kv_dim)?,
                    bv: own_vector(&format!("{p}.attn_v.bias"), kv_dim)?,
                    q_norm: vector(&format!("{p}.attn_q_norm.weight"), hd)?,
                    k_norm: own_vector(&format!("{p}.attn_k_norm.weight"), hd)?,
                    gate: optional_matrix(&format!("{p}.attn_gate.weight"), if c.gate_elems { qd } else { n_heads }, dim)?,
                }),
                LayerKind::DeltaNet { width } => {
                    let d = c.delta;
                    Mixer::DeltaNet(DeltaNetWeights {
                        qkv: matrix(&format!("{p}.attn_qkv.weight"), d.conv_dim(), dim)?,
                        z: matrix(&format!("{p}.attn_gate.weight"), d.value_dim(), dim)?,
                        a: matrix(&format!("{p}.ssm_alpha.weight"), d.v_heads, dim)?,
                        b: matrix(&format!("{p}.ssm_beta.weight"), d.v_heads, dim)?,
                        conv: match matrix(&format!("{p}.ssm_conv1d.weight"), d.conv_dim(), *width)? {
                            w @ Weight::F32(_) => w,
                            _ => return Err(bad(format!("{p}.ssm_conv1d.weight: the conv kernel must be F32, F16 or BF16"))),
                        },
                        dt_bias: required(&format!("{p}.ssm_dt.bias"), d.v_heads)?,
                        // The converter stores −exp(A_log).
                        neg_a: required(&format!("{p}.ssm_a"), d.v_heads)?,
                        norm: required(&format!("{p}.ssm_norm.weight"), d.v_dim)?,
                        out: matrix(&format!("{p}.ssm_out.weight"), dim, d.value_dim())?,
                    })
                }
                LayerKind::Conv { width } => Mixer::Conv(ConvWeights {
                    in_proj: matrix(&format!("{p}.shortconv.in_proj.weight"), 3 * dim, dim)?,
                    conv: match matrix(&format!("{p}.shortconv.conv.weight"), dim, *width)? {
                        w @ Weight::F32(_) => w,
                        _ => return Err(bad(format!("{p}.shortconv.conv.weight: the short-conv kernel must be F32, F16 or BF16"))),
                    },
                    out_proj: matrix(&format!("{p}.shortconv.out_proj.weight"), dim, dim)?,
                }),
                LayerKind::Mlp => unreachable!("only dory2 has layers without a mixer"),
            };
            Ok(LayerWeights {
                attn_norm: required(&format!("{p}.attn_norm.weight"), dim)?,
                mixer,
                // Qwen3.5's `post_attention_norm` is its pre-MLP norm (HF's
                // `post_attention_layernorm`), not a sandwich norm: the table
                // names the right tensor for each family.
                post_attn_norm: match a.norms.post_attn {
                    Some(n) => vector(&format!("{p}.{n}.weight"), dim)?,
                    None => None,
                },
                ffn_norm: required(&format!("{p}.{}.weight", a.norms.ffn), dim)?,
                post_ffn_norm: vector(&format!("{p}.post_ffw_norm.weight"), dim)?,
                w_gate: matrix(&format!("{p}.ffn_gate{ffx}.weight"), hidden, dim)?,
                w_up: matrix(&format!("{p}.ffn_up{ffx}.weight"), hidden, dim)?,
                w_down: matrix(&format!("{p}.ffn_down{ffx}.weight"), dim, hidden)?,
                moe: match c.moe {
                    Some(m) if c.is_moe(l) => Some(Router {
                        w: match matrix(&format!("{p}.ffn_gate_inp.weight"), m.experts, dim)? {
                            w @ Weight::F32(_) => w,
                            _ => return Err(bad(format!("{p}.ffn_gate_inp.weight: the router must be F32, F16 or BF16"))),
                        },
                        bias: vector(&format!("{p}.exp_probs_b.bias"), m.experts)?,
                        pred: None,
                    }),
                    _ => None,
                },
                ple: if c.ple_dim > 0 {
                    Some(PleWeights {
                        inp_gate: matrix(&format!("{p}.inp_gate.weight"), c.ple_dim, dim)?,
                        proj: matrix(&format!("{p}.proj.weight"), dim, c.ple_dim)?,
                        post_norm: required(&format!("{p}.post_norm.weight"), dim)?,
                    })
                } else {
                    None
                },
                out_scale: vector(&format!("{p}.layer_output_scale.weight"), 1)?.map(|v| v[0]),
            })
        })
        .collect::<io::Result<Vec<_>>>()?;
    let weights = Weights {
        token_embedding: matrix("token_embd.weight", c.vocab_size, dim)?,
        layers,
        final_norm: required("output_norm.weight", dim)?,
        classifier: if g.tensor("output.weight").is_some() { Some(matrix("output.weight", c.vocab_size, dim)?) } else { None },
        ple: if c.ple_dim > 0 {
            let n = c.n_layers * c.ple_dim;
            Some(PleTable {
                table: rows("per_layer_token_embd.weight", c.vocab_size, n)?,
                proj: matrix("per_layer_model_proj.weight", n, dim)?,
                proj_norm: required("per_layer_proj_norm.weight", c.ple_dim)?,
            })
        } else {
            None
        },
        experts: match c.moe {
            Some(m) => {
                let layers = (0..c.n_layers)
                    .map(|l| {
                        if !c.is_moe(l) {
                            return Ok(None);
                        }
                        let part = |name: &str, rows: usize, cols: usize| -> io::Result<ExpertTensor> {
                            let name = format!("blk.{l}.{name}.weight");
                            let t = g.tensor(&name).ok_or_else(|| bad(format!("missing tensor {name}")))?;
                            if t.dims != [cols, rows, m.experts] {
                                return Err(bad(format!("{name}: dims {:?}, expected [{cols}, {rows}, {}]", t.dims, m.experts)));
                            }
                            let bytes = t.ty.bytes(rows * cols).ok_or_else(|| bad(format!("{name}: {:?} does not tile [{rows}, {cols}]", t.ty)))?;
                            Ok(ExpertTensor { ty: t.ty, offset: t.offset, rows, cols, bytes })
                        };
                        Ok(Some(LayerExperts {
                            parts: [part("ffn_gate_exps", m.ff, dim)?, part("ffn_up_exps", m.ff, dim)?, part("ffn_down_exps", dim, m.ff)?],
                        }))
                    })
                    .collect::<io::Result<Vec<_>>>()?;
                Some(ExpertStore::new(path.as_ref(), g.map.clone(), layers, m.experts)?)
            }
            None => None,
        },
        looped: None,
    };
    Ok((config, weights, g))
}

/// Whether a tensor's dims are `want`; some writers pad them to four
/// with trailing ones.
fn same_dims(dims: &[usize], want: &[usize]) -> bool {
    dims.len() >= want.len() && dims[..want.len()] == *want && dims[want.len()..].iter().all(|&d| d == 1)
}

/// A table `[rows, cols]` read a row at a time, left in the mapped file.
pub(crate) fn rows(g: &Gguf, name: &str, rows: usize, cols: usize) -> io::Result<Rows> {
    let t = g.tensor(name).ok_or_else(|| bad(format!("missing tensor {name}")))?;
    if !same_dims(&t.dims, &[cols, rows]) {
        return Err(bad(format!("{name}: dims {:?}, expected [{cols}, {rows}]", t.dims)));
    }
    let (n, m) = (rows * cols, g.map.clone());
    Ok(match t.ty {
        GgmlType::Q4_0 => Rows::Q4_0(Mapped::new(m, t.offset, n / 32)?),
        GgmlType::Q8_0 => Rows::Q8_0(Mapped::new(m, t.offset, n / 32)?),
        GgmlType::Q4_K => Rows::Q4_K(Mapped::new(m, t.offset, n / 256)?),
        GgmlType::Q5_K => Rows::Q5_K(Mapped::new(m, t.offset, n / 256)?),
        GgmlType::Q6_K => Rows::Q6_K(Mapped::new(m, t.offset, n / 256)?),
        GgmlType::BF16 => Rows::BF16(Mapped::new(m, t.offset, n)?),
        GgmlType::F16 => Rows::F16(Mapped::new(m, t.offset, n)?),
        GgmlType::F32 => Rows::F32(Mapped::new(m, t.offset, n)?),
        other => return Err(bad(format!("{name}: {other:?} is not supported for a lookup table"))),
    })
}

/// A matrix `[rows, cols]` (GGUF dims [cols, rows]), in place if possible
/// (F16 and BF16 are widened to f32).
pub(crate) fn matrix(g: &Gguf, name: &str, rows: usize, cols: usize) -> io::Result<Weight> {
    let t = g.tensor(name).ok_or_else(|| bad(format!("missing tensor {name}")))?;
    if !same_dims(&t.dims, &[cols, rows]) {
        return Err(bad(format!("{name}: dims {:?}, expected [{cols}, {rows}]", t.dims)));
    }
    let n = rows * cols;
    Ok(match t.ty {
        GgmlType::F32 => Weight::F32(Floats::Mapped(Mapped::new(g.map.clone(), t.offset, n)?)),
        GgmlType::Q8_0 => Weight::Q8_0(Store::Mapped(Mapped::new(g.map.clone(), t.offset, n / 32)?)),
        GgmlType::Q4_0 => Weight::Q4_0(Store::Mapped(Mapped::new(g.map.clone(), t.offset, n / 32)?)),
        GgmlType::Q5_0 => Weight::Q5_0(Store::Mapped(Mapped::new(g.map.clone(), t.offset, n / 32)?)),
        GgmlType::Q4_K => Weight::Q4_K(Store::Mapped(Mapped::new(g.map.clone(), t.offset, n / 256)?)),
        GgmlType::Q6_K => Weight::Q6_K(Store::Mapped(Mapped::new(g.map.clone(), t.offset, n / 256)?)),
        GgmlType::Q1_0 => Weight::Q1_0(Store::Mapped(Mapped::new(g.map.clone(), t.offset, n / 128)?)),
        GgmlType::Q2_0 => Weight::Q2_0(Store::Mapped(Mapped::new(g.map.clone(), t.offset, n / 64)?)),
        GgmlType::IQ1_S => Weight::IQ1_S(Store::Mapped(Mapped::new(g.map.clone(), t.offset, n / 256)?)),
        GgmlType::F16 | GgmlType::BF16 => Weight::from(widen(g.data(t)?, t.ty, n)),
        GgmlType::Q5_K => return Err(bad(format!("{name}: Q5_K is only supported for lookup tables"))),
        GgmlType::Other(id) => return Err(bad(format!("{name}: ggml type {id} is not supported"))),
    })
}

/// YaRN's rotary scaling for a head of `head_dim` (Peng et al. 2023, as
/// llama.cpp's `rope_yarn` and transformers' `_compute_yarn_parameters`
/// apply it, with ext_factor 1 and attn_factor 1): pair `i`'s frequency
/// blends from the original (pairs below `low`, which turn many times
/// within the original context) to the original divided by `factor`
/// (pairs above `high`), linearly in between, where `low`/`high` are the
/// pairs that make `beta_fast`/`beta_slow` turns over `orig` tokens. Also
/// returns the magnitude scale `1 + 0.1 ln(factor)` that cos and sin are
/// multiplied by (so q and k each by it). Returns (per-pair divisors,
/// scale).
pub(crate) fn yarn(head_dim: usize, theta: f32, factor: f32, orig: usize, beta_fast: f32, beta_slow: f32) -> (Vec<f32>, f32) {
    let n = head_dim as f32;
    let corr = |turns: f32| n * (orig as f32 / (turns * 2.0 * std::f32::consts::PI)).ln() / (2.0 * theta.ln());
    let low = corr(beta_fast).floor().max(0.0);
    let high = corr(beta_slow).ceil().min(n - 1.0);
    let div = (0..head_dim / 2)
        .map(|i| {
            // 1: keep the original frequency; 0: divide it by `factor`.
            let keep = 1.0 - ((i as f32 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
            1.0 / (keep + (1.0 - keep) / factor)
        })
        .collect();
    (div, if factor > 1.0 { 1.0 + 0.1 * factor.ln() } else { 1.0 })
}

/// A small f32 vector, copied (norm gains, biases); `None` if absent.
pub(crate) fn vector(g: &Gguf, name: &str, n: usize) -> io::Result<Option<AlignedBuf>> {
    let Some(t) = g.tensor(name) else { return Ok(None) };
    if !same_dims(&t.dims, &[n]) {
        return Err(bad(format!("{name}: dims {:?}, expected [{n}]", t.dims)));
    }
    float_type(name, t.ty)?;
    Ok(Some(widen(g.data(t)?, t.ty, n)))
}

/// Any float tensor of `n` elements, whatever its dims, as f32.
pub(crate) fn floats(g: &Gguf, name: &str, n: usize) -> io::Result<AlignedBuf> {
    let t = g.tensor(name).ok_or_else(|| bad(format!("missing tensor {name}")))?;
    if t.numel() != n {
        return Err(bad(format!("{name}: {} elements, expected {n}", t.numel())));
    }
    float_type(name, t.ty)?;
    Ok(widen(g.data(t)?, t.ty, n))
}

fn float_type(name: &str, ty: GgmlType) -> io::Result<()> {
    match ty {
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => Ok(()),
        other => Err(bad(format!("{name}: {other:?}, expected a float type"))),
    }
}

/// f32 / f16 / bf16 bytes → an owned f32 buffer.
fn widen(bytes: &[u8], ty: GgmlType, n: usize) -> AlignedBuf {
    let mut out = AlignedBuf::zeros(n);
    match ty {
        GgmlType::F32 => out.iter_mut().zip(bytes.as_chunks::<4>().0).for_each(|(o, b)| *o = f32::from_le_bytes(*b)),
        GgmlType::F16 => out.iter_mut().zip(bytes.as_chunks::<2>().0).for_each(|(o, b)| *o = f16_to_f32(u16::from_le_bytes(*b))),
        GgmlType::BF16 => out.iter_mut().zip(bytes.as_chunks::<2>().0).for_each(|(o, b)| *o = bf16_to_f32(u16::from_le_bytes(*b))),
        _ => unreachable!("only called for float types"),
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::format::safetensors::SafeTensors;

    /// `yarn`'s frequencies and scale against transformers' "yarn" rope
    /// initializer (`tools/gen_yarn.py`): inv_freq is θ^(−2i/d) / divisor.
    #[test]
    fn yarn_matches_transformers() {
        let Some(root) = crate::testutil::golden("rope") else { return };
        for (head_dim, theta, factor, orig) in [(128usize, 1_000_000.0f32, 4.0f32, 8192usize), (64, 10_000.0, 8.0, 2048)] {
            let (_, want) = crate::testutil::read_npy(&root.join(format!("yarn_{head_dim}_{}_{}_{orig}.npy", theta as u64, factor as u64)));
            let (div, scale) = yarn(head_dim, theta, factor, orig, 32.0, 1.0);
            let got: Vec<f32> = div.iter().enumerate().map(|(i, d)| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32) / d).collect();
            let (_, rel) = crate::testutil::max_errors(&got, &want[..head_dim / 2]);
            assert!(rel < 1e-5, "head {head_dim}: inv_freq rel {rel:.2e}");
            assert!((scale - want[head_dim / 2]).abs() < 1e-6, "head {head_dim}: scale {scale} against {}", want[head_dim / 2]);
        }
    }
    use crate::model::Observer;
    use crate::model::Transformer;
    use crate::model::config::RopeLayout;
    use crate::model::reference::check_against_transformers;
    use crate::testutil::{host_golden, max_errors};
    use std::collections::HashMap;

    fn model(rel: &str) -> Option<Transformer> {
        let (config, weights, _) = load(host_golden(rel)?, 256).unwrap();
        Some(Transformer::new(config, weights))
    }

    /// LFM3's mixed stack: 13 short-conv layers, 6 full and 5 sliding
    /// attention layers, QK-norm, per-head gate, sandwich norms and the
    /// zero-tail RoPE factors.
    #[test]
    fn lfm3_q4km_loads() {
        let Some(p) = crate::testutil::golden("gguf/LFM3-1.7B-Q4_K_M.gguf") else { return };
        let (c, w, _) = load(p, 2048).unwrap();
        assert_eq!((c.n_layers, c.dim, c.head_dim, c.n_heads, c.n_kv_heads), (24, 2048, 128, 16, 4));
        assert_eq!(c.kind(0), &crate::model::config::LayerKind::Conv { width: 7 });
        assert!(c.is_attention(2) && c.is_attention(4));
        assert_eq!(c.window(2), None);
        assert_eq!(c.window(4), Some(256));
        assert_eq!(c.rope(2).pairs, 32);
        assert_eq!(c.rope(4).pairs, 64);
        assert_eq!(c.rope(2).theta, 1e6);
        assert_eq!(c.rope(4).theta, 1e4);
        assert!(c.qk_norm && c.output_gate && c.sandwich_norm);
        assert!(w.layers[0].conv().is_some());
        let a = w.layers[2].attention().unwrap();
        assert_eq!(a.q_norm.as_ref().unwrap().len(), 128);
        assert_eq!(a.k_norm.as_ref().unwrap().len(), 128);
        assert!(a.gate.is_some());
        assert!(w.layers[0].post_attn_norm.is_some() && w.layers[0].post_ffn_norm.is_some());
    }

    #[derive(Default)]
    struct Collect(HashMap<(String, i32, usize), Vec<f32>>);
    impl Observer for Collect {
        fn tap(&mut self, name: &str, layer: Option<usize>, pos: usize, data: &[f32]) {
            self.0.insert((name.to_string(), layer.map_or(-1, |l| l as i32), pos), data.to_vec());
        }
    }

    pub(crate) fn ref_tensor(st: &SafeTensors, name: &str) -> (Vec<usize>, Vec<f32>) {
        let v = st.get(name).unwrap_or_else(|| panic!("reference has no {name}"));
        let mut all = vec![0.0; v.numel()];
        v.to_f32(&mut all);
        (v.shape.to_vec(), all)
    }

    fn ref_row(st: &SafeTensors, name: &str, row: usize, width: usize) -> Vec<f32> {
        let (shape, all) = ref_tensor(st, name);
        assert!(row < shape[0] && shape[1] == width);
        all[row * width..(row + 1) * width].to_vec()
    }

    fn check_logits(label: &str, ours: &[f32], want: &[f32]) {
        let (_, rel) = max_errors(ours, want);
        assert!(rel < 1e-3, "{label}: logits relative error {rel:.2e}");
    }

    /// LFM3 against the pinned HF repository (f32, eager): every layer's
    /// residual after a 29-token prompt, full short logits, selected logits
    /// from a 320-token prompt (past the 256-position sliding window), and
    /// 16 greedy tokens.
    #[test]
    fn lfm3_matches_transformers() {
        let (Some(p), Some(refp)) = (host_golden("gguf/LFM3-1.7B-BF16.gguf"), host_golden("lfm3/ref.safetensors")) else { return };
        let (c, w, _) = load(p, 320).unwrap();
        let mut t = Transformer::new(c.clone(), w);
        let st = SafeTensors::open(refp).unwrap();
        let vocab = c.vocab_size;

        let (_, ids) = ref_tensor(&st, "short_ids");
        let ids: Vec<usize> = ids.into_iter().map(|x| x as usize).collect();
        let (_, want) = ref_tensor(&st, "short_logits");
        let ours = t.forward_batch_logits(&ids, 0, 0).to_vec();
        for pos in 0..ids.len() {
            check_logits(&format!("short logits pos {pos}"), &ours[pos * vocab..(pos + 1) * vocab], &want[pos * vocab..(pos + 1) * vocab]);
        }

        let mut obs = Collect::default();
        t.forward_batch_traced(&ids, 0, &mut obs);
        for l in 0..c.n_layers {
            for pos in 0..ids.len() {
                let key = ("resid_ffn".to_string(), l as i32, pos);
                let got = obs.0.get(&key).unwrap_or_else(|| panic!("no tap {key:?}"));
                let want = ref_row(&st, &format!("L{l}.resid_ffn"), pos, c.dim);
                let (_, rel) = max_errors(got, &want);
                if rel >= 1e-3 {
                    let mut best = (usize::MAX, f32::INFINITY);
                    for ll in 0..c.n_layers {
                        let (_, r) = max_errors(got, &ref_row(&st, &format!("L{ll}.resid_ffn"), pos, c.dim));
                        if r < best.1 {
                            best = (ll, r);
                        }
                    }
                    println!("L{l} pos{pos} rel {rel:.3e}; best HF layer {:?}; got {:?} want {:?}", best, &got[..4], &want[..4]);
                }
                assert!(rel < 1e-3, "L{l}.resid_ffn pos {pos}: relative error {rel:.2e}");
            }
        }

        let (_, long) = ref_tensor(&st, "long_ids");
        let long: Vec<usize> = long.into_iter().map(|x| x as usize).collect();
        let (_, posv) = ref_tensor(&st, "long_positions");
        let (_, want_long) = ref_tensor(&st, "long_logits");
        let long_logits = t.forward_batch_logits(&long, 0, 0).to_vec();
        for (r, pv) in posv.iter().enumerate() {
            let pos = *pv as usize;
            check_logits(&format!("long logits pos {pos}"), &long_logits[pos * vocab..(pos + 1) * vocab], &want_long[r * vocab..(r + 1) * vocab]);
        }

        let (_, greedy) = ref_tensor(&st, "greedy_ids");
        let mut logits = t.forward_batch(&ids, 0).to_vec();
        for k in 0..16 {
            let next = crate::kernels::argmax(&logits);
            assert_eq!(next, greedy[ids.len() + k] as usize, "greedy token {k}");
            logits.copy_from_slice(t.forward(next, ids.len() + k));
        }
        println!("LFM3: 29 short + 9 long logits, every layer tap and 16 greedy tokens match HF");
    }

    /// Gemma 4 E2B's shapes, from both files: per-layer head sizes and FFN
    /// widths, shared KV (the Q4_K_M file's unused K/V in layers 15–34
    /// ignored), partial RoPE on full layers, and the per-layer embedding
    /// table left mapped in its own format.
    #[test]
    fn gemma4_loads() {
        for (file, table) in [("gguf/gemma-4-E2B-it-Q4_0.gguf", "q4_0"), ("gguf/gemma-4-E2B-it-Q4_K_M.gguf", "q5_k")] {
            let Some(p) = crate::testutil::golden(file) else { continue };
            let (c, w, _) = load(p, 1024).unwrap();
            assert_eq!((c.n_layers, c.dim, c.n_heads, c.n_kv_heads, c.vocab_size, c.ple_dim), (35, 1536, 8, 1, 262144, 256));
            let full = [4, 9, 14, 19, 24, 29, 34];
            for l in 0..35 {
                let is_full = full.contains(&l);
                assert_eq!(c.window(l), if is_full { None } else { Some(512) }, "layer {l}");
                assert_eq!(c.head_dim_of(l), if is_full { 512 } else { 256 }, "layer {l}");
                assert_eq!(c.hidden_of(l), if l < 15 { 6144 } else { 12288 }, "layer {l}");
                assert_eq!(
                    c.kv_source_of(l),
                    if l < 15 {
                        l
                    } else if is_full {
                        14
                    } else {
                        13
                    },
                    "layer {l}"
                );
                assert_eq!(c.rope(l).pairs, if is_full { 64 } else { 128 }, "layer {l}");
                assert_eq!(c.rope(l).theta, if is_full { 1e6 } else { 1e4 }, "layer {l}");
                let a = w.layers[l].attention().unwrap();
                assert_eq!((a.wk.is_some(), a.wv.is_some(), a.k_norm.is_some()), (l < 15, l < 15, l < 15), "layer {l}");
                assert!(w.layers[l].ple.is_some() && w.layers[l].out_scale.is_some());
            }
            assert_eq!((c.attn_scale, c.logit_softcap, c.v_norm), (Some(1.0), Some(30.0), true));
            assert_eq!(c.embed_scale, (1536f32).sqrt());
            assert_eq!(w.ple.as_ref().unwrap().table.format_name(), table);
            // The table is only looked up: repacking leaves it mapped as it was.
            let n = c.n_layers * c.ple_dim;
            let (mut before, mut after) = (vec![0f32; n], vec![0f32; n]);
            w.ple.as_ref().unwrap().table.row_f32(12345, &mut before);
            let w = w.repack(&c);
            let t = &w.ple.as_ref().unwrap().table;
            t.row_f32(12345, &mut after);
            assert_eq!((t.format_name(), before), (table, after));
        }
    }

    /// Gemma 4 E2B (BF16 file) against transformers' f32 run
    /// (`tools/hf_dump_gemma4.py`): every layer's output and the per-layer
    /// inputs of a 30-token prompt, its logits by the batched and the
    /// one-token path, logits of a 600-token prompt around the 512 window,
    /// and a 16-token greedy continuation.
    #[test]
    fn gemma4_matches_transformers() {
        let (Some(p), Some(refp)) = (host_golden("gguf/gemma-4-E2B-it-BF16.gguf"), host_golden("gemma4/ref.safetensors")) else { return };
        let (c, w, _) = load(p, 640).unwrap();
        let mut t = Transformer::new(c.clone(), w);
        let st = SafeTensors::open(refp).unwrap();
        let vocab = c.vocab_size;
        let as_ids = |v: Vec<f32>| -> Vec<usize> { v.into_iter().map(|x| x as usize).collect() };

        let ids = as_ids(ref_tensor(&st, "short_ids").1);
        let (_, want) = ref_tensor(&st, "short_logits");
        let mut obs = Collect::default();
        t.forward_batch_traced(&ids, 0, &mut obs);
        let mut worst = 0f32;
        for pos in 0..ids.len() {
            let n = c.n_layers * c.ple_dim;
            let (_, rel) = max_errors(&obs.0[&("ple".to_string(), -1, pos)], &ref_row(&st, "ple", pos, n));
            assert!(rel < 1e-3, "ple pos {pos}: relative error {rel:.2e}");
            for l in 0..c.n_layers {
                let got = &obs.0[&("layer_out".to_string(), l as i32, pos)];
                let (_, rel) = max_errors(got, &ref_row(&st, &format!("L{l}.layer_out"), pos, c.dim));
                worst = worst.max(rel);
                assert!(rel < 1e-3, "L{l}.layer_out pos {pos}: relative error {rel:.2e}");
            }
        }
        let ours = t.forward_batch_logits(&ids, 0, 0).to_vec();
        for pos in 0..ids.len() {
            check_logits(&format!("short logits pos {pos}"), &ours[pos * vocab..(pos + 1) * vocab], &want[pos * vocab..(pos + 1) * vocab]);
        }
        for (pos, &tok) in ids.iter().enumerate() {
            let one = t.forward(tok, pos).to_vec();
            check_logits(&format!("one-token logits pos {pos}"), &one, &want[pos * vocab..(pos + 1) * vocab]);
        }

        let long = as_ids(ref_tensor(&st, "long_ids").1);
        let (_, posv) = ref_tensor(&st, "long_positions");
        let (_, want_long) = ref_tensor(&st, "long_logits");
        let long_logits = t.forward_batch_logits(&long, 0, 0).to_vec();
        for (r, pv) in posv.iter().enumerate() {
            let pos = *pv as usize;
            check_logits(&format!("long logits pos {pos}"), &long_logits[pos * vocab..(pos + 1) * vocab], &want_long[r * vocab..(r + 1) * vocab]);
        }

        let greedy = as_ids(ref_tensor(&st, "greedy_ids").1);
        let mut logits = t.forward_batch(&ids, 0).to_vec();
        for k in 0..16 {
            let next = crate::kernels::argmax(&logits);
            assert_eq!(next, greedy[ids.len() + k], "greedy token {k}");
            logits.copy_from_slice(t.forward(next, ids.len() + k));
        }
        println!("Gemma 4: {} short + {} long logits, every layer (worst {worst:.2e}) and 16 greedy tokens match HF", ids.len(), posv.len());
    }

    /// Gemma 3 270M and 1B's shapes (our f32 conversions and unsloth's
    /// Q8_0 files): 5 sliding layers to 1 full with a 512 window (the files
    /// carry no pattern array), 4 heads of 256 over one K/V head (q is wider
    /// than the residual), per-head q/k norms, sandwich norms, no V norm, no
    /// KV sharing and no per-layer table, √dim embeddings, and two RoPE
    /// bases (the local layers' 10^4, the full ones' 10^6). The Q8_0 files
    /// leave out `gemma3.rope.freq_base_swa`, so the local base must come
    /// from the Arch entry, as llama.cpp's default does.
    #[test]
    fn gemma3_loads() {
        let check = |p: &std::path::Path, n_layers: usize, dim: usize| {
            let file = p.display();
            let (c, w, _) = load(p, 1024).unwrap();
            assert_eq!((c.n_layers, c.dim, c.n_heads, c.n_kv_heads, c.head_dim, c.vocab_size), (n_layers, dim, 4, 1, 256, 262144), "{file}");
            assert_eq!((c.q_dim(0), c.kv_dim_of(0)), (1024, 256), "{file}");
            for l in 0..n_layers {
                let full = l % 6 == 5;
                assert_eq!(c.window(l), if full { None } else { Some(512) }, "{file} layer {l}");
                let (theta, pairs, layout) = if full { (1e6, 128, RopeLayout::Halves) } else { (1e4, 128, RopeLayout::Halves) };
                assert_eq!((c.rope(l).theta, c.rope(l).pairs, c.rope(l).layout), (theta, pairs, layout), "{file} layer {l}");
                assert!(c.rope(l).freqs.is_empty(), "{file}: no scaling in this family");
            }
            assert!(c.qk_norm && c.sandwich_norm && !c.v_norm && !c.output_gate && !c.q_gate && !c.has_delta(), "{file}");
            assert_eq!((c.attn_scale, c.logit_softcap, c.ple_dim), (None, None, 0), "{file}");
            assert_eq!(c.embed_scale, (dim as f32).sqrt(), "{file}");
            assert!(w.classifier.is_none() && w.ple.is_none(), "{file}");
            assert!(w.layers.iter().all(|l| l.ple.is_none() && l.post_attn_norm.is_some() && l.post_ffn_norm.is_some()), "{file}");
            assert!(w.layers[0].attention().unwrap().k_norm.is_some(), "{file}");
        };
        for (file, n_layers, dim) in [("gguf/Gemma-3-270M-it-f32.gguf", 18, 640), ("gguf/Gemma-3-1B-it-f32.gguf", 26, 1152)] {
            if let Some(p) = host_golden(file) {
                check(&p, n_layers, dim);
            }
        }
        for (file, n_layers, dim) in [("gguf/Gemma-3-270M-it-Q8_0.gguf", 18, 640), ("gguf/Gemma-3-1B-it-Q8_0.gguf", 26, 1152)] {
            if let Some(p) = crate::testutil::golden(file) {
                check(&p, n_layers, dim);
            }
        }
    }

    /// Gemma 3 270M and 1B (f32 files) against transformers' f32 runs
    /// (`tools/hf_dump_gemma3.py`): every layer's output of a 30-token
    /// prompt, its logits by the batched and the one-token path, logits of a
    /// 600-token prompt around the 512 window, and a 16-token greedy
    /// continuation.
    #[test]
    fn gemma3_matches_transformers() {
        gemma3_check("gguf/Gemma-3-270M-it-f32.gguf", "gemma3-270m/ref.safetensors", "Gemma 3 270M");
        gemma3_check("gguf/Gemma-3-1B-it-f32.gguf", "gemma3-1b/ref.safetensors", "Gemma 3 1B");
    }

    fn gemma3_check(file: &str, reference: &str, what: &str) {
        let (Some(p), Some(refp)) = (host_golden(file), host_golden(reference)) else { return };
        let (c, w, _) = load(p, 640).unwrap();
        let mut t = Transformer::new(c.clone(), w);
        let st = SafeTensors::open(refp).unwrap();
        let vocab = c.vocab_size;
        let as_ids = |v: Vec<f32>| -> Vec<usize> { v.into_iter().map(|x| x as usize).collect() };
        let mut worst_logits = 0f32;
        let mut check = |label: &str, ours: &[f32], want: &[f32]| {
            let (_, rel) = max_errors(ours, want);
            worst_logits = worst_logits.max(rel);
            assert!(rel < 1e-3, "{label}: logits relative error {rel:.2e}");
        };

        let ids = as_ids(ref_tensor(&st, "short_ids").1);
        let (_, want) = ref_tensor(&st, "short_logits");
        let mut obs = Collect::default();
        t.forward_batch_traced(&ids, 0, &mut obs);
        let mut worst = 0f32;
        for pos in 0..ids.len() {
            for l in 0..c.n_layers {
                let got = &obs.0[&("layer_out".to_string(), l as i32, pos)];
                let (_, rel) = max_errors(got, &ref_row(&st, &format!("L{l}.layer_out"), pos, c.dim));
                worst = worst.max(rel);
                assert!(rel < 1e-3, "L{l}.layer_out pos {pos}: relative error {rel:.2e}");
            }
        }
        let ours = t.forward_batch_logits(&ids, 0, 0).to_vec();
        for pos in 0..ids.len() {
            check(&format!("{what} short logits pos {pos}"), &ours[pos * vocab..(pos + 1) * vocab], &want[pos * vocab..(pos + 1) * vocab]);
        }
        for (pos, &tok) in ids.iter().enumerate() {
            let one = t.forward(tok, pos).to_vec();
            check(&format!("{what} one-token logits pos {pos}"), &one, &want[pos * vocab..(pos + 1) * vocab]);
        }

        let long = as_ids(ref_tensor(&st, "long_ids").1);
        let (_, posv) = ref_tensor(&st, "long_positions");
        let (_, want_long) = ref_tensor(&st, "long_logits");
        let long_logits = t.forward_batch_logits(&long, 0, 0).to_vec();
        for (r, pv) in posv.iter().enumerate() {
            let pos = *pv as usize;
            check(&format!("{what} long logits pos {pos}"), &long_logits[pos * vocab..(pos + 1) * vocab], &want_long[r * vocab..(r + 1) * vocab]);
        }

        let greedy = as_ids(ref_tensor(&st, "greedy_ids").1);
        let mut logits = t.forward_batch(&ids, 0).to_vec();
        for k in 0..16 {
            let next = crate::kernels::argmax(&logits);
            assert_eq!(next, greedy[ids.len() + k], "greedy token {k}");
            logits.copy_from_slice(t.forward(next, ids.len() + k));
        }
        println!(
            "{what}: {} short + {} long logits (worst {worst_logits:.2e}), every layer (worst {worst:.2e}) and 16 greedy tokens match HF",
            ids.len(),
            posv.len()
        );
    }

    /// Qwen3.5-0.8B's shapes (Intern-Decision-0.8B, our llama.cpp Q8_0
    /// conversion): 18 Gated DeltaNet and 6 gated full-attention layers,
    /// the MTP layer left out, partial RoPE on 64 of 256.
    #[test]
    fn qwen35_loads() {
        let Some(p) = crate::testutil::golden("gguf/Intern-Decision-0.8B-q8_0.gguf") else { return };
        let (c, w, _) = load(p, 1024).unwrap();
        assert_eq!((c.n_layers, c.dim, c.n_heads, c.n_kv_heads, c.head_dim, c.vocab_size), (24, 1024, 8, 2, 256, 248320));
        assert_eq!(c.delta, DeltaShape { heads: 16, v_heads: 16, k_dim: 128, v_dim: 128, householder: 1 });
        for l in 0..24 {
            let full = l % 4 == 3;
            assert_eq!(c.is_attention(l), full, "layer {l}");
            if !full {
                assert_eq!(c.kind(l), &LayerKind::DeltaNet { width: 4 });
            }
        }
        assert_eq!((c.rope(3).pairs, c.rope(3).theta, c.rope(3).layout), (32, 1e7, RopeLayout::HalvesPrefix));
        assert!(c.qk_norm && c.q_gate && !c.output_gate && !c.sandwich_norm && c.has_delta() && c.has_recurrent());
        assert!(matches!(w.layers[0].mixer, Mixer::DeltaNet(_)) && w.layers[0].post_attn_norm.is_none());
        assert!(w.layers[3].attention().unwrap().gate.is_none() && w.classifier.is_none());
    }

    /// Qwen3.5 (Intern-Decision-0.8B, our F32 conversion) against
    /// transformers' f32 run (`tools/hf_dump_qwen35.py`): layer 0's DeltaNet
    /// internals (conv output, decay, β, the rule's output: ours runs the
    /// recurrent form, HF's prompt pass the chunked one), the mixer outputs
    /// of layers 0 and 3, every layer's output, the short prompt's logits by
    /// the batched and the one-token paths, a 1100-token prompt's logits on
    /// both sides of 64-token chunk edges (run through our 256-token prefill
    /// chunks), and 16 greedy tokens.
    #[test]
    fn qwen35_matches_transformers() {
        let (Some(p), Some(refp)) = (host_golden("gguf/Intern-Decision-0.8B-f32.gguf"), host_golden("qwen35/ref.safetensors")) else { return };
        let (c, w, _) = load(p, 1120).unwrap();
        let mut t = Transformer::new(c.clone(), w);
        let st = SafeTensors::open(refp).unwrap();
        let vocab = c.vocab_size;
        let as_ids = |v: Vec<f32>| -> Vec<usize> { v.into_iter().map(|x| x as usize).collect() };
        let check = |label: &str, got: &[f32], want: &[f32]| {
            let (_, rel) = max_errors(got, want);
            assert!(rel < 1e-3, "{label}: relative error {rel:.2e}");
            rel
        };

        let ids = as_ids(ref_tensor(&st, "short_ids").1);
        let mut obs = Collect::default();
        t.forward_batch_traced(&ids, 0, &mut obs);
        let tap = |name: &str, l: i32, pos: usize| obs.0.get(&(name.to_string(), l, pos)).unwrap_or_else(|| panic!("no tap {name} L{l} pos {pos}")).clone();
        let d = c.delta;
        let mut worst = 0f32;
        for pos in 0..ids.len() {
            let mut qkv = ref_row(&st, "L0.q", pos, d.heads * d.k_dim);
            qkv.extend(ref_row(&st, "L0.k", pos, d.heads * d.k_dim));
            qkv.extend(ref_row(&st, "L0.v", pos, d.value_dim()));
            check(&format!("L0 delta_qkv pos {pos}"), &tap("delta_qkv", 0, pos), &qkv);
            check(&format!("L0 delta_g pos {pos}"), &tap("delta_g", 0, pos), &ref_row(&st, "L0.g", pos, d.heads));
            check(&format!("L0 delta_beta pos {pos}"), &tap("delta_beta", 0, pos), &ref_row(&st, "L0.beta", pos, d.heads));
            check(&format!("L0 delta_core pos {pos}"), &tap("delta_core", 0, pos), &ref_row(&st, "L0.core", pos, d.value_dim()));
            for l in [0, 3] {
                check(&format!("L{l} mixer pos {pos}"), &tap("attn_out", l, pos), &ref_row(&st, &format!("L{l}.mixer"), pos, c.dim));
            }
            for l in 0..c.n_layers {
                worst = worst.max(check(&format!("L{l}.resid pos {pos}"), &tap("resid_ffn", l as i32, pos), &ref_row(&st, &format!("L{l}.resid"), pos, c.dim)));
            }
        }
        let (_, want) = ref_tensor(&st, "short_logits");
        let ours = t.forward_batch_logits(&ids, 0, 0).to_vec();
        for pos in 0..ids.len() {
            check_logits(&format!("short logits pos {pos}"), &ours[pos * vocab..(pos + 1) * vocab], &want[pos * vocab..(pos + 1) * vocab]);
        }
        for (pos, &tok) in ids.iter().enumerate() {
            let one = t.forward(tok, pos).to_vec();
            check_logits(&format!("one-token logits pos {pos}"), &one, &want[pos * vocab..(pos + 1) * vocab]);
        }

        let long = as_ids(ref_tensor(&st, "long_ids").1);
        let (_, posv) = ref_tensor(&st, "long_positions");
        let (_, want_long) = ref_tensor(&st, "long_logits");
        let long_logits = t.forward_batch_logits(&long, 0, 0).to_vec();
        for (r, pv) in posv.iter().enumerate() {
            let pos = *pv as usize;
            check_logits(&format!("long logits pos {pos}"), &long_logits[pos * vocab..(pos + 1) * vocab], &want_long[r * vocab..(r + 1) * vocab]);
        }

        let greedy = as_ids(ref_tensor(&st, "greedy_ids").1);
        let mut logits = t.forward_batch(&ids, 0).to_vec();
        for k in 0..16 {
            let next = crate::kernels::argmax(&logits);
            assert_eq!(next, greedy[ids.len() + k], "greedy token {k}");
            logits.copy_from_slice(t.forward(next, ids.len() + k));
        }
        println!(
            "Qwen3.5: DeltaNet internals, {} short + {} long logits, every layer (worst {worst:.2e}) and 16 greedy tokens match HF",
            ids.len(),
            posv.len()
        );
    }

    /// Qwen3.5-2B (plans/architectures-and-audio.md, D6): the family of
    /// Intern-Decision-0.8B one size up — 24 layers (every fourth a full
    /// attention layer, the rest Gated DeltaNet), 8 query heads of 256 over
    /// 2 K/V heads, 16 linear heads, a 2048-wide residual and a 248320-token
    /// vocabulary — loaded as it is, then checked against transformers' f32
    /// run (`tools/hf_dump_qwen35.py`): every layer's output and the logits
    /// of the short prompt by the batched and the one-token path, and 16
    /// greedy tokens.
    #[test]
    fn qwen35_2b_loads_and_matches_transformers() {
        let (Some(p), Some(refp)) = (host_golden("gguf/Qwen3.5-2B-f32.gguf"), host_golden("qwen35-2b/ref.safetensors")) else { return };
        let (c, w, _) = load(p, 512).unwrap();
        assert_eq!((c.n_layers, c.dim, c.n_heads, c.n_kv_heads, c.head_dim, c.vocab_size), (24, 2048, 8, 2, 256, 248320));
        assert_eq!(c.delta, DeltaShape { heads: 16, v_heads: 16, k_dim: 128, v_dim: 128, householder: 1 });
        for l in 0..24 {
            assert_eq!(c.is_attention(l), l % 4 == 3, "layer {l}");
        }
        assert_eq!((c.rope(3).pairs, c.rope(3).theta, c.rope(3).layout), (32, 1e7, RopeLayout::HalvesPrefix));
        assert!(c.qk_norm && c.q_gate && c.has_delta() && c.has_recurrent());
        assert!(w.classifier.is_none(), "tied embeddings reuse the table");

        let mut t = Transformer::new(c.clone(), w);
        let st = SafeTensors::open(refp).unwrap();
        let vocab = c.vocab_size;
        let as_ids = |v: Vec<f32>| -> Vec<usize> { v.into_iter().map(|x| x as usize).collect() };
        let check = |label: &str, got: &[f32], want: &[f32]| {
            let (_, rel) = max_errors(got, want);
            assert!(rel < 1e-3, "{label}: relative error {rel:.2e}");
            rel
        };

        let ids = as_ids(ref_tensor(&st, "short_ids").1);
        let mut obs = Collect::default();
        t.forward_batch_traced(&ids, 0, &mut obs);
        let tap = |name: &str, l: i32, pos: usize| obs.0.get(&(name.to_string(), l, pos)).unwrap_or_else(|| panic!("no tap {name} L{l} pos {pos}")).clone();
        let mut worst = 0f32;
        for pos in 0..ids.len() {
            for l in 0..c.n_layers {
                worst = worst.max(check(&format!("L{l}.resid pos {pos}"), &tap("resid_ffn", l as i32, pos), &ref_row(&st, &format!("L{l}.resid"), pos, c.dim)));
            }
        }
        let (_, want) = ref_tensor(&st, "short_logits");
        let ours = t.forward_batch_logits(&ids, 0, 0).to_vec();
        let mut worst_logit = 0f32;
        for pos in 0..ids.len() {
            worst_logit =
                worst_logit.max(check(&format!("short logits pos {pos}"), &ours[pos * vocab..(pos + 1) * vocab], &want[pos * vocab..(pos + 1) * vocab]));
        }
        for (pos, &tok) in ids.iter().enumerate() {
            let one = t.forward(tok, pos).to_vec();
            worst_logit = worst_logit.max(check(&format!("one-token logits pos {pos}"), &one, &want[pos * vocab..(pos + 1) * vocab]));
        }

        let greedy = as_ids(ref_tensor(&st, "greedy_ids").1);
        let mut logits = t.forward_batch(&ids, 0).to_vec();
        for k in 0..16 {
            let next = crate::kernels::argmax(&logits);
            assert_eq!(next, greedy[ids.len() + k], "greedy token {k}");
            logits.copy_from_slice(t.forward(next, ids.len() + k));
        }
        println!(
            "Qwen3.5-2B: every layer (worst {worst:.2e}) and the logits of {} positions (worst {worst_logit:.2e}) match HF; 16 greedy tokens equal",
            ids.len()
        );
    }

    /// Speculative decoding must roll the conv state back with the KV cache:
    /// after a batched check whose two drafts are rejected, the next batch
    /// gives the logits of a run that never saw them. Both runs put every
    /// position through a 3-token batch (on the phone a single token takes
    /// the GEMV path, whose rounding differs), so they agree bit for bit.
    /// The same check without the restore must fail, so the bound is known
    /// to catch a missing rollback.
    #[test]
    fn lfm3_conv_state_rolls_back() {
        let Some(p) = crate::testutil::golden("gguf/LFM3-1.7B-Q4_K_M.gguf") else { return };
        let (c, w, _) = load(&p, 64).unwrap();
        let (c2, w2, _) = load(&p, 64).unwrap();
        let mut plain = Transformer::new(c, w);
        let mut spec = Transformer::new(c2, w2);
        let tokens: Vec<usize> = (0..16).map(|i| 100 + (i * 37) % 5000).collect();
        let next = crate::kernels::argmax(plain.forward_batch(&tokens, 0));
        let vocab = plain.config.vocab_size;
        // Positions 16, 17, 18: the certain token, then two fixed tokens.
        let want = plain.forward_batch_logits(&[next, 777, 4321], 16, 0)[vocab..3 * vocab].to_vec();
        // Logits error at 17 and 18 after a check with rejected drafts at
        // 17 and 18, with or without the restore.
        let mut run = |restore: bool| {
            assert_eq!(crate::kernels::argmax(spec.forward_batch(&tokens, 0)), next);
            spec.forward_batch_logits(&[next, 1234, 5678], 16, 0);
            if restore {
                spec.restore_conv(16);
            }
            let got = &spec.forward_batch_logits(&[777, 4321, 99], 17, 0)[..2 * vocab];
            max_errors(got, &want).1
        };
        let rel = run(true);
        assert!(rel < 1e-5, "conv rollback: logits rel {rel:.2e}");
        let bad = run(false);
        assert!(bad > 1e-2, "without the restore: logits rel {bad:.2e}");
        println!("conv rollback: logits rel {rel:.2e}; without the restore {bad:.2e}");
    }

    /// Llama 3.2 1B's GGUF against the HF dump of the same checkpoint, the
    /// weights rounded as the file's converter rounded them: the 22-token
    /// prompt's logits at `bound` and the 16 greedy tokens after it.
    /// Quantization moves the logits, so each file passes its own bound.
    fn check_llama32_gguf(gguf: &str, reference: &str, bound: f32) {
        let (Some(p), Some(refp)) = (crate::testutil::golden(gguf), crate::testutil::golden(reference)) else { return };
        let (c, w, _) = load(p, 2048).unwrap();
        assert_eq!((c.n_layers, c.dim, c.head_dim, c.n_heads, c.n_kv_heads, c.vocab_size), (16, 2048, 64, 32, 8, 128256));
        assert_eq!((c.rope_theta, c.rope_layout, c.qk_norm), (500000.0, RopeLayout::AdjacentPairs, false));
        assert_eq!(c.rope(0).freqs.len(), 32);
        assert_eq!((c.rope(0).freqs[0], c.rope(0).freqs[31]), (1.0, 32.0));
        assert!(w.classifier.is_none(), "tied embeddings reuse the table");
        let mut t = Transformer::new(c.clone(), w);
        let st = SafeTensors::open(refp).unwrap();
        let vocab = c.vocab_size;
        let as_ids = |v: Vec<f32>| -> Vec<usize> { v.into_iter().map(|x| x as usize).collect() };

        let ids = as_ids(ref_tensor(&st, "short_ids").1);
        let (_, want) = ref_tensor(&st, "short_logits");
        let ours = t.forward_batch_logits(&ids, 0, 0).to_vec();
        let mut worst = 0f32;
        for pos in 0..ids.len() {
            let (_, rel) = max_errors(&ours[pos * vocab..(pos + 1) * vocab], &want[pos * vocab..(pos + 1) * vocab]);
            worst = worst.max(rel);
        }
        assert!(worst < bound, "short logits: worst relative error {worst:.2e}");

        let greedy = as_ids(ref_tensor(&st, "greedy_ids").1);
        let mut logits = t.forward_batch(&ids, 0).to_vec();
        for k in 0..16 {
            let next = crate::kernels::argmax(&logits);
            assert_eq!(next, greedy[ids.len() + k], "greedy token {k}");
            logits.copy_from_slice(t.forward(next, ids.len() + k));
        }
        println!("{gguf}: {} logits (worst {worst:.2e} against the HF reference) and 16 greedy tokens match", ids.len());
    }

    /// Llama 3's Q8_0 GGUF (unsloth): `llama` with the converter's permuted
    /// Q/K rows, `rope_freqs` holding the `llama3` scaling divisors, tied
    /// embeddings and a 128k vocabulary. Q8_0 is where the 8-bit weights
    /// show: 3.5e-2 worst relative error in the logits here.
    #[test]
    fn llama32_q8_gguf_matches_transformers() {
        check_llama32_gguf("gguf/Llama-3.2-1B-Instruct-Q8_0.gguf", "llama3.2-1b/ref.safetensors", 5e-2);
    }

    /// llama.cpp's own `--outtype f16` conversion of the checkpoint
    /// (`convert_hf_to_gguf.py` here) against the reference rounded by torch:
    /// no quantization to excuse an error, so the 1e-3 of the other f16 files.
    #[test]
    fn llama32_f16_gguf_matches_transformers() {
        check_llama32_gguf("gguf/Llama-3.2-1B-Instruct-f16.gguf", "llama3.2-1b/ref-f16.safetensors", 1e-3);
    }

    /// Llama 3.2 3B Instruct's Q8_0 GGUF: the same family one size up, so
    /// the same code paths at another width — 28 layers, 24 query heads over
    /// 8 K/V, head width 128 (the scaling table has 64 pairs).
    #[test]
    fn llama32_3b_q8_gguf_loads() {
        let Some(p) = crate::testutil::golden("gguf/Llama-3.2-3B-Instruct-Q8_0.gguf") else { return };
        let (c, w, _) = load(p, 2048).unwrap();
        assert_eq!((c.n_layers, c.dim, c.head_dim, c.n_heads, c.n_kv_heads, c.vocab_size), (28, 3072, 128, 24, 8, 128256));
        assert_eq!((c.rope_theta, c.rope_layout, c.qk_norm), (500000.0, RopeLayout::AdjacentPairs, false));
        assert_eq!((c.rope(0).freqs.len(), c.rope(0).freqs[0], c.rope(0).freqs[63]), (64, 1.0, 32.0));
        assert!(c.layers.iter().all(|l| matches!(l, crate::model::config::LayerKind::Attention { window: None, .. })));
        assert!(w.classifier.is_none(), "tied embeddings reuse the table");
    }

    /// Qwen3-0.6B's official Q8_0 GGUF: `qwen3`, whose Q/K rows are not
    /// permuted (rotate-half as in the HF checkpoint), with a norm per head
    /// on q and k before RoPE, no q/k/v biases and tied embeddings.
    #[test]
    fn qwen3_loads() {
        for (file, dim, heads) in [("gguf/Qwen3-0.6B-Q8_0.gguf", 1024, 16), ("gguf/Qwen3-1.7B-Q8_0.gguf", 2048, 16)] {
            let Some(p) = crate::testutil::golden(file) else { continue };
            let (c, w, _) = load(p, 1024).unwrap();
            assert_eq!((c.n_layers, c.dim, c.head_dim, c.n_heads, c.n_kv_heads, c.vocab_size), (28, dim, 128, heads, 8, 151936));
            assert_eq!((c.rope_theta, c.rope_layout, c.qk_norm, c.norm_eps), (1e6, RopeLayout::Halves, true, 1e-6));
            assert!(c.layers.iter().all(|l| matches!(l, LayerKind::Attention { window: None, .. })));
            assert!(c.rope(0).freqs.is_empty(), "no scaling in this family");
            let a = w.layers[0].attention().unwrap();
            assert_eq!((a.q_norm.as_ref().unwrap().len(), a.k_norm.as_ref().unwrap().len()), (128, 128));
            assert!(a.bq.is_none() && a.bk.is_none() && a.bv.is_none() && w.classifier.is_none());
        }
    }

    fn ids_from(s: &str) -> Vec<usize> {
        s.split_whitespace().map(|v| v.parse().unwrap()).collect()
    }

    /// A Bonsai file's prompt ids and greedy continuation against
    /// llama.cpp's (`tools/gen_bonsai_golden.sh`, `llama-tokenize` /
    /// `llama-completion` at `d02b4c0d6`). This is the end-to-end check the
    /// hand-run KLD passes never had: it goes through the real load, repack
    /// and CPU dispatch.
    fn bonsai_greedy(model: &str, golden: &str, what: &str) -> bool {
        let (Some(p), Some(g)) = (host_golden(model), crate::testutil::golden(golden)) else { return false };
        let text = std::fs::read_to_string(g).unwrap();
        let field = |name: &str| text.lines().find_map(|l| l.strip_prefix(name)?.strip_prefix('=')).unwrap_or_else(|| panic!("golden has no {name}"));
        let prompt_text = field("prompt");
        let prompt_ids = ids_from(field("prompt_ids"));
        let want = ids_from(field("completion_ids"));

        let (c, w, gg) = load(p, 512).unwrap();
        let text = crate::session::Text::from_gguf(&gg).unwrap();
        assert_eq!(text.encode(prompt_text), prompt_ids, "the tokenizer's prompt ids differ from llama.cpp's");
        let mut t = Transformer::new(c, w);
        let mut logits = t.forward_batch(&prompt_ids, 0).to_vec();
        for (k, &want) in want.iter().enumerate() {
            let next = crate::kernels::argmax(&logits);
            // A different pick is allowed only at a near tie: llama.cpp's
            // token within 2e-2 of the largest |logit| of ours. The two
            // continuations differ after it, so the comparison ends there.
            let scale = logits.iter().fold(0f32, |m, v| m.max(v.abs()));
            if next != want && logits[next] - logits[want] <= 2e-2 * scale {
                println!("{what}: near tie at greedy token {k}: ours {next}, llama.cpp's {want}, gap {:.4}", logits[next] - logits[want]);
                return true;
            }
            assert_eq!(next, want, "{what}: greedy token {k} ({} before it) against llama.cpp", prompt_ids.len() + k);
            logits.copy_from_slice(t.forward(next, prompt_ids.len() + k));
        }
        println!("{what}: {} prompt ids and {} greedy tokens match llama.cpp", prompt_ids.len(), want.len());
        true
    }

    /// A Bonsai file's KL against llama.cpp's log-probabilities on two
    /// wikitext-2 chunks (`llama-perplexity --kl-divergence-base`). The
    /// bound leaves room for a kernel's float order, not for a wrong decode
    /// or dispatch.
    fn bonsai_kl(model: &str, base_file: &str, measured: f64, what: &str) -> bool {
        let (Some(p), Some(basep)) = (host_golden(model), host_golden(base_file)) else { return false };
        let mut base = crate::eval::BaseFile::open(&basep).unwrap();
        let (c, w, gg) = load(&p, base.n_ctx).unwrap();
        assert_eq!(base.n_vocab, c.vocab_size, "the base file's vocabulary");
        let text = crate::session::Text::from_gguf(&gg).unwrap();
        let mut t = Transformer::new(c, w);
        let s = crate::eval::perplexity_vs_base(&mut base, text.chunk_bos(), 2, |chunk, first| t.forward_batch_logits(chunk, 0, first).to_vec(), |_, _| {})
            .unwrap();
        assert!(s.mean_kld() < 0.001, "{what}: KLD {:.6} against llama.cpp (measured {measured:.6})", s.mean_kld());
        assert!(s.same_top_pct() > 99.0, "{what}: same top token {:.3} %", s.same_top_pct());
        println!("{what}: PPL {:.4} (base {:.4}), KLD {:.6}, same top {:.3} %", s.ppl(), s.ppl_base(), s.mean_kld(), s.same_top_pct());
        true
    }

    /// Bonsai 1.7B Q1_0 (16 tokens: this file's two engines diverge at a
    /// near-tie after token 30).
    #[test]
    fn bonsai_q1_0_greedy_matches_llama() {
        bonsai_greedy("bonsai/Bonsai-1.7B-Q1_0.gguf", "bonsai/q1_0_1.7b_greedy.txt", "Bonsai 1.7B Q1_0");
    }

    #[test]
    fn bonsai_q1_0_kl_matches_llama() {
        bonsai_kl("bonsai/Bonsai-1.7B-Q1_0.gguf", "bonsai/kl-base-llama-q1_0-wiki2.bin", 0.000954, "Bonsai 1.7B Q1_0");
    }

    /// Ternary Bonsai 1.7B: `qwen3`, the same shapes and YaRN as the Q1_0
    /// file, tied embeddings, all matrices Q2_0 (197) and the norms F32.
    #[test]
    fn bonsai_q2_0_greedy_matches_llama() {
        let Some(p) = host_golden("bonsai/Ternary-Bonsai-1.7B-Q2_0_g64.gguf") else { return };
        let (c, w, g) = load(&p, 512).unwrap();
        assert_eq!((c.n_layers, c.dim, c.head_dim, c.n_heads, c.n_kv_heads, c.vocab_size), (28, 2048, 128, 16, 8, 151669));
        assert_eq!((c.rope_theta, c.rope(0).freqs.len(), c.attn_scale.is_some()), (1e6, 64, true));
        assert!(w.classifier.is_none() && w.token_embedding.format_name() == "q2_0");
        assert_eq!(g.get("general.file_type").and_then(crate::format::gguf::Value::as_u64), Some(41), "mostly Q2_0");
        drop((c, w));
        bonsai_greedy("bonsai/Ternary-Bonsai-1.7B-Q2_0_g64.gguf", "bonsai/q2_0_1.7b_greedy.txt", "Ternary Bonsai 1.7B Q2_0");
    }

    #[test]
    fn bonsai_q2_0_kl_matches_llama() {
        bonsai_kl("bonsai/Ternary-Bonsai-1.7B-Q2_0_g64.gguf", "bonsai/kl-base-llama-q2_0-wiki2.bin", 0.000937, "Ternary Bonsai 1.7B Q2_0");
    }

    /// Ternary Bonsai-2 2B: `qwen35` hybrid attention, tied, and PrismML's
    /// folded Hadamard basis (block 512, the new `full_attention_interval`
    /// key). The header facts plus the greedy continuation and KL against
    /// llama.cpp at `d02b4c0d6`.
    #[test]
    fn bonsai_2b_q2_0_greedy_matches_llama() {
        let Some(p) = host_golden("bonsai/Ternary-Bonsai-2-2B-Q2_0.gguf") else { return };
        let (c, w, _) = load(&p, 512).unwrap();
        assert_eq!((c.n_layers, c.dim, c.hidden_dim, c.head_dim, c.n_heads, c.n_kv_heads), (24, 2048, 6144, 256, 8, 2));
        assert_eq!((c.rope_theta, c.mrope, c.delta), (1e7, [11, 11, 10], DeltaShape { heads: 16, v_heads: 16, k_dim: 128, v_dim: 128, householder: 1 }));
        assert_eq!(c.layers.iter().filter(|l| matches!(l, LayerKind::DeltaNet { .. })).count(), 18);
        assert!(c.q_gate && c.qk_norm && c.has_delta());
        assert_eq!(c.hadamard.as_ref().map(|h| h.block_size), Some(512));
        assert!(w.classifier.is_none() && w.token_embedding.format_name() == "q2_0");
        drop((c, w));
        bonsai_greedy("bonsai/Ternary-Bonsai-2-2B-Q2_0.gguf", "bonsai/q2_0_t2_2b_greedy.txt", "Ternary Bonsai-2 2B Q2_0");
    }

    #[test]
    fn bonsai_2b_q2_0_kl_matches_llama() {
        bonsai_kl("bonsai/Ternary-Bonsai-2-2B-Q2_0.gguf", "bonsai/kl-base-llama-q2_0-t2-2b-wiki2.bin", 0.000310, "Ternary Bonsai-2 2B Q2_0");
    }

    /// Ternary Bonsai-2 4B: the first model with more v heads than q/k
    /// heads (32 over 16) and `prism.hadamard.gdn_v_grouped`, so it covers
    /// the v-head repeat and the ssm_out tiled→grouped permutation.
    #[test]
    fn bonsai_2b_q2_0_4b_greedy_matches_llama() {
        let Some(p) = host_golden("bonsai/Ternary-Bonsai-2-4B-Q2_0.gguf") else { return };
        let (c, w, _) = load(&p, 512).unwrap();
        assert_eq!((c.n_layers, c.dim, c.hidden_dim, c.head_dim, c.n_heads, c.n_kv_heads), (32, 2560, 9216, 256, 16, 4));
        assert_eq!(c.delta, DeltaShape { heads: 16, v_heads: 32, k_dim: 128, v_dim: 128, householder: 1 });
        assert!(c.hadamard.as_ref().is_some_and(|h| h.block_size == 512 && h.gdn_v_grouped));
        assert_eq!(c.layers.iter().filter(|l| matches!(l, LayerKind::DeltaNet { .. })).count(), 24);
        assert!(w.classifier.is_none() && w.token_embedding.format_name() == "q2_0");
        drop((c, w));
        bonsai_greedy("bonsai/Ternary-Bonsai-2-4B-Q2_0.gguf", "bonsai/q2_0_t2_4b_greedy.txt", "Ternary Bonsai-2 4B Q2_0");
    }

    #[test]
    fn bonsai_2b_q2_0_4b_kl_matches_llama() {
        bonsai_kl("bonsai/Ternary-Bonsai-2-4B-Q2_0.gguf", "bonsai/kl-base-llama-q2_0-t2-4b-wiki2.bin", 0.000264, "Ternary Bonsai-2 4B Q2_0");
    }

    /// Ternary Bonsai-2 9B: 32 layers, dim 4096, block 4096, an untied
    /// Q2_0 `output.weight`, and the same 32-v-head DeltaNet as the 4B.
    #[test]
    fn bonsai_2b_q2_0_9b_greedy_matches_llama() {
        let Some(p) = host_golden("bonsai/Ternary-Bonsai-2-9B-Q2_0.gguf") else { return };
        let (c, w, _) = load(&p, 512).unwrap();
        assert_eq!((c.n_layers, c.dim, c.hidden_dim, c.head_dim, c.n_heads, c.n_kv_heads), (32, 4096, 12288, 256, 16, 4));
        assert_eq!(c.delta, DeltaShape { heads: 16, v_heads: 32, k_dim: 128, v_dim: 128, householder: 1 });
        assert!(c.hadamard.as_ref().is_some_and(|h| h.block_size == 4096 && h.gdn_v_grouped));
        assert!(w.classifier.as_ref().is_some_and(|w| w.format_name() == "q2_0"));
        drop((c, w));
        bonsai_greedy("bonsai/Ternary-Bonsai-2-9B-Q2_0.gguf", "bonsai/q2_0_t2_9b_greedy.txt", "Ternary Bonsai-2 9B Q2_0");
    }

    /// An untied classifier's embedding table stays in the mapped file when
    /// the matrices are repacked: it is only looked up, never multiplied
    /// (`Weights::repack`). Bonsai 8B is the local model with a separate
    /// `output.weight`; no Q4_0 or Q8_0 file here has one, so this covers the
    /// branch with Q1_0 (the classifier becomes `Q1_0t`, the table does not).
    #[test]
    fn untied_embedding_stays_mapped() {
        use crate::weight::Weight;
        let Some(p) = host_golden("bonsai/Bonsai-8B-Q1_0.gguf") else { return };
        let (c, w, _) = load(&p, 512).unwrap();
        assert!(w.classifier.is_some(), "the 8B has a separate output.weight");
        assert!(matches!(w.token_embedding, Weight::Q1_0(_)));
        let mut before = vec![0f32; c.dim];
        w.token_embedding.row_f32(1234, &mut before);
        let w = w.repack(&c);
        assert!(matches!(w.token_embedding, Weight::Q1_0(_)), "an untied table must not be repacked");
        assert!(matches!(w.classifier, Some(Weight::Q1_0t(_))), "the classifier is multiplied and is repacked");
        let mut after = vec![0f32; c.dim];
        w.token_embedding.row_f32(1234, &mut after);
        assert_eq!(before, after, "the lookup changed when the other matrices were repacked");
        println!("Bonsai 8B Q1_0: untied embedding stays mapped, classifier repacked");
    }

    /// Qwen3's Q8_0 GGUF against the HF dump of the same checkpoint's f32
    /// weights: the short prompt's logits and the same 16 greedy tokens.
    /// 8-bit weights move the logits by 2.1e-2–9.7e-2 per position, except
    /// the first (4.4e-1): after one token the residual stream is only its
    /// embedding row (~0.02 against ~20 later), so the same weight error is
    /// amplified there. Quantizing the f32 conversion here ourselves gives
    /// 4.1e-1 at that position and 1.9e-2–5.9e-2 elsewhere, and the two
    /// Q8_0 files agree with each other to 9.7e-2 (3.4e-1 at position 0):
    /// the gap is the 8-bit weights, not the engine.
    fn check_qwen3_q8(gguf: &str, reference: &str) {
        let (Some(p), Some(refp)) = (crate::testutil::golden(gguf), crate::testutil::golden(reference)) else { return };
        let (c, w, _) = load(p, 2048).unwrap();
        let mut t = Transformer::new(c.clone(), w);
        let st = SafeTensors::open(refp).unwrap();
        let vocab = c.vocab_size;
        let as_ids = |v: Vec<f32>| -> Vec<usize> { v.into_iter().map(|x| x as usize).collect() };

        let ids = as_ids(ref_tensor(&st, "short_ids").1);
        let (_, want) = ref_tensor(&st, "short_logits");
        let ours = t.forward_batch_logits(&ids, 0, 0).to_vec();
        let (mut worst, mut worst_at) = (0f32, 0);
        for pos in 0..ids.len() {
            let (_, rel) = max_errors(&ours[pos * vocab..(pos + 1) * vocab], &want[pos * vocab..(pos + 1) * vocab]);
            if rel > worst {
                (worst, worst_at) = (rel, pos);
            }
        }
        assert!(worst < 5e-1, "{gguf}: short logits worst relative error {worst:.2e} at position {worst_at}");

        let greedy = as_ids(ref_tensor(&st, "greedy_ids").1);
        let mut logits = t.forward_batch(&ids, 0).to_vec();
        for k in 0..16 {
            let next = crate::kernels::argmax(&logits);
            assert_eq!(next, greedy[ids.len() + k], "{gguf}: greedy token {k}");
            logits.copy_from_slice(t.forward(next, ids.len() + k));
        }
        println!("{gguf}: {} logits (worst {worst:.2e}, at position {worst_at}, against the f32 reference) and 16 greedy tokens match", ids.len());
    }

    #[test]
    fn qwen3_q8_gguf_matches_transformers() {
        check_qwen3_q8("gguf/Qwen3-0.6B-Q8_0.gguf", "qwen3-0.6b/ref.safetensors");
        check_qwen3_q8("gguf/Qwen3-1.7B-Q8_0.gguf", "qwen3-1.7b/ref.safetensors");
    }

    /// Supra2.5's published F16 GGUF (re-labelled, `tools/supra_gguf.py`)
    /// against transformers' f32 run: logits and 16 greedy tokens. Its
    /// Q8_0 leaves HF's greedy path at the second token (KL against the
    /// F16 0.0016, the same as llama.cpp's on the file;
    /// `../Aether/results/supra/`), so it is checked by KL, not here.
    #[test]
    fn supra25_f16_gguf_matches_transformers() {
        check_qwen3_q8("gguf/Supra2.5-65M-fixed.F16.gguf", "supra2.5/ref.safetensors");
    }

    /// llama.cpp's own f32 conversion of Qwen3-0.6B (host-only) against the
    /// HF dump: the converter's round trip (the same weights, and no Q/K
    /// row permutation) at the f32 bound of 1e-3, logits and greedy tokens.
    #[test]
    fn qwen3_f32_gguf_matches_transformers() {
        let (Some(p), Some(refp)) = (crate::testutil::host_golden("gguf/Qwen3-0.6B-f32.gguf"), crate::testutil::golden("qwen3-0.6b/ref.safetensors")) else {
            return;
        };
        let (c, w, _) = load(p, 512).unwrap();
        let mut t = Transformer::new(c.clone(), w);
        let st = SafeTensors::open(refp).unwrap();
        let vocab = c.vocab_size;
        let as_ids = |v: Vec<f32>| -> Vec<usize> { v.into_iter().map(|x| x as usize).collect() };
        let ids = as_ids(ref_tensor(&st, "short_ids").1);
        let (_, want) = ref_tensor(&st, "short_logits");
        let ours = t.forward_batch_logits(&ids, 0, 0).to_vec();
        let mut worst = 0f32;
        for pos in 0..ids.len() {
            let (_, rel) = max_errors(&ours[pos * vocab..(pos + 1) * vocab], &want[pos * vocab..(pos + 1) * vocab]);
            assert!(rel < 1e-3, "Qwen3-0.6B f32 GGUF logits pos {pos}: relative error {rel:.2e}");
            worst = worst.max(rel);
        }
        let greedy = as_ids(ref_tensor(&st, "greedy_ids").1);
        let mut logits = t.forward_batch(&ids, 0).to_vec();
        for k in 0..16 {
            let next = crate::kernels::argmax(&logits);
            assert_eq!(next, greedy[ids.len() + k], "Qwen3-0.6B f32 GGUF: greedy token {k}");
            logits.copy_from_slice(t.forward(next, ids.len() + k));
        }
        println!("Qwen3-0.6B f32 GGUF: {} logits (worst {worst:.2e}) and 16 greedy tokens match HF", ids.len());
    }

    /// llama.cpp's own f32 conversion of SmolLM2 (`llama`: Q/K rows
    /// permuted, adjacent-pair RoPE), weights used in place from the mmap.
    #[test]
    fn smollm2_gguf_matches_transformers() {
        if let Some(mut t) = model("gguf/smollm2-135m-f32.gguf") {
            assert_eq!(t.config.rope_layout, RopeLayout::AdjacentPairs);
            check_against_transformers(&mut t, "smollm2-135m/acts.safetensors", "SmolLM2 (GGUF)");
        }
    }

    /// llama.cpp's f32 conversion of Qwen2.5 (`qwen2`: rotate-half, biases).
    #[test]
    fn qwen2_gguf_matches_transformers() {
        if let Some(mut t) = model("gguf/qwen2.5-0.5b-f32.gguf") {
            assert_eq!(t.config.rope_layout, RopeLayout::Halves);
            check_against_transformers(&mut t, "qwen2.5-0.5b/acts.safetensors", "Qwen2.5 (GGUF)");
        }
    }

    /// `--outtype bf16`: the checkpoint's own bf16 matrices, widened at
    /// load, so the same reference as the f32 file.
    #[test]
    fn qwen2_bf16_gguf_matches_transformers() {
        if let Some(mut t) = model("gguf/qwen2.5-0.5b-bf16.gguf") {
            check_against_transformers(&mut t, "qwen2.5-0.5b/acts.safetensors", "Qwen2.5 (bf16 GGUF)");
        }
    }

    /// `--outtype f16`: matrices rounded to f16 by the converter, against
    /// transformers with the same matrices rounded by torch (`hf_dump.py … f16`).
    #[test]
    fn qwen2_f16_gguf_matches_transformers() {
        if let Some(mut t) = model("gguf/qwen2.5-0.5b-f16.gguf") {
            check_against_transformers(&mut t, "qwen2.5-0.5b-f16/acts.safetensors", "Qwen2.5 (f16 GGUF)");
        }
    }
}
