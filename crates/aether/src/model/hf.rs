//! Loader for Hugging Face Llama-architecture checkpoints (`"model_type"`
//! `"llama"`: SmolLM2; `"qwen2"`: the same plus q/k/v biases; `"qwen3"`: no
//! biases and a norm per head on q and k, which may be split across shards):
//! `config.json` for the hyperparameters, the safetensors files for the
//! weights (`model.safetensors`, or the ones `model.safetensors.index.json`
//! names).
//! The family's facts come from the [`Arch`] table (which entries carry
//! `hf: true`); `config.json` supplies the numbers.
//!
//! Tensor names follow transformers' `LlamaForCausalLM` (`Qwen3ForCausalLM`
//! for `qwen3`):
//!
//! ```text
//! model.embed_tokens.weight                       [vocab, dim]
//! model.layers.{l}.input_layernorm.weight         [dim]
//! model.layers.{l}.self_attn.{q,k,v,o}_proj.weight [heads·head_dim or kv_dim, dim]
//! model.layers.{l}.self_attn.{q,k}_norm.weight    [head_dim] (qwen3)
//! model.layers.{l}.post_attention_layernorm.weight
//! model.layers.{l}.mlp.{gate,up,down}_proj.weight
//! model.norm.weight                               [dim]
//! lm_head.weight                                  [vocab, dim] (absent when tied)
//! ```
//!
//! `nn.Linear` stores its weight as `[out, in]` row-major, the same layout
//! as the engine's matrices, so tensors are copied in as they are (widened
//! from bf16 to f32). transformers applies RoPE in the rotate-half layout.

use super::config::{Arch, Config, RopeLayout};
use super::tensors::Tensors;
use super::transformer::{AttentionWeights, LayerWeights, Mixer, Weights};
use crate::aligned::AlignedBuf;
use crate::format::json::Json;
use crate::format::safetensors::SafeTensors;
use std::io;
use std::path::Path;

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Llama 3's `rope_scaling`: the per-pair divisors of the rotary frequency
/// that [`crate::kernels::scalar::rotations_div`] takes — the same numbers
/// llama.cpp's converter bakes into a GGUF's `rope_freqs.weight`. Empty for
/// a model without scaling; a kind other than `llama3` is refused rather
/// than run with unscaled RoPE silently.
fn rope_freqs(j: &Json, theta: f32, head_dim: usize) -> io::Result<Vec<f32>> {
    let Some(s) = rope_params(j) else { return Ok(Vec::new()) };
    let kind = s.get("rope_type").or_else(|| s.get("type")).and_then(Json::as_str).unwrap_or("?");
    if kind == "default" {
        // No scaling (Qwen3-TTS states it, with M-RoPE sections that its
        // text-only positions make plain RoPE).
        return Ok(Vec::new());
    }
    if kind != "llama3" {
        return Err(bad(format!("rope_scaling {kind:?} is not supported (llama3)")));
    }
    let num = |k: &str| s.get(k).and_then(Json::as_f64).ok_or_else(|| bad(format!("rope_scaling: missing {k}")));
    let (factor, orig, low, high) = (num("factor")?, num("original_max_position_embeddings")?, num("low_freq_factor")?, num("high_freq_factor")?);
    // transformers' `_compute_llama3_parameters`: wavelengths above
    // `orig / low` are divided by `factor`, below `orig / high` are left
    // alone, and in between the two blend smoothly. The divisor is the
    // unscaled over the scaled frequency.
    Ok((0..head_dim / 2)
        .map(|i| {
            let freq = (theta as f64).powf(-2.0 * i as f64 / head_dim as f64);
            let wavelen = 2.0 * std::f64::consts::PI / freq;
            if wavelen > orig / low {
                factor
            } else if wavelen < orig / high {
                1.0
            } else {
                let smooth = (orig / wavelen - low) / (high - low);
                1.0 / ((1.0 - smooth) / factor + smooth)
            }
        })
        .map(|d| d as f32)
        .collect())
}

/// The RoPE parameters: `rope_scaling`, or transformers 5's
/// `rope_parameters`, which holds `rope_theta` and the scaling kind in one
/// object (Supra2.5: `{"rope_theta": 10000.0, "rope_type": "default"}`).
fn rope_params(j: &Json) -> Option<&Json> {
    ["rope_scaling", "rope_parameters"].into_iter().find_map(|k| j.get(k).filter(|v| !matches!(v, Json::Null)))
}

/// Reads `config.json` into a [`Config`]. The KV cache is sized for
/// `max_seq` positions (or the model's own limit, if smaller): SmolLM2
/// allows 8192, which for 30 layers would cost ~380 MB of cache in f32.
pub fn load_config(dir: &Path, max_seq: usize) -> io::Result<Config> {
    let text = std::fs::read_to_string(dir.join("config.json"))?;
    let j = Json::parse(&text).map_err(|e| bad(format!("config.json: {e}")))?;
    let model_type = j.get("model_type").and_then(Json::as_str).unwrap_or("?");
    config_from_json(&j, model_type, max_seq)
}

/// A [`Config`] from a `config.json` object (or a nested one, such as
/// Qwen3-TTS's `talker_config`) read as the [`Arch`] named `arch`.
pub fn config_from_json(j: &Json, arch: &str, max_seq: usize) -> io::Result<Config> {
    let num = |k: &str| j.get(k).and_then(Json::as_usize).ok_or_else(|| bad(format!("config.json: missing {k}")));
    let float = |k: &str, default: f64| j.get(k).and_then(Json::as_f64).unwrap_or(default) as f32;
    let a = Arch::get(arch).filter(|a| a.hf).ok_or_else(|| {
        let known: Vec<&str> = Arch::all().filter(|a| a.hf).map(|a| a.name).collect();
        bad(format!("model_type {arch:?} is not supported ({})", known.join(", ")))
    })?;
    let n_heads = num("num_attention_heads")?;
    let dim = num("hidden_size")?;
    let head_dim = j.get("head_dim").and_then(Json::as_usize).unwrap_or(dim / n_heads);
    let theta = j.get("rope_theta").or_else(|| j.get("rope_parameters").and_then(|p| p.get("rope_theta"))).and_then(Json::as_f64).unwrap_or(10000.0) as f32;
    let mut config = Config {
        dim,
        hidden_dim: num("intermediate_size")?,
        n_layers: num("num_hidden_layers")?,
        n_heads,
        n_kv_heads: j.get("num_key_value_heads").and_then(Json::as_usize).unwrap_or(n_heads),
        head_dim,
        vocab_size: num("vocab_size")?,
        seq_len: num("max_position_embeddings")?.min(max_seq),
        rope_theta: theta,
        // transformers keeps the checkpoint's Q/K rows and rotates halves;
        // the GGUF converter's row permutation is what `Arch::gguf_rope_layout`
        // describes, and does not apply here.
        rope_layout: RopeLayout::Halves,
        norm_eps: float("rms_norm_eps", 1e-5),
        layers: Vec::new(),
        qk_norm: a.norms.qk,
        output_gate: a.output_gate,
        q_gate: a.q_gate,
        gate_elems: a.gate_elems,
        moe: None,
        mrope: [0; 3],
        delta: Default::default(),
        sandwich_norm: a.norms.sandwich,
        head_dims: Vec::new(),
        hidden_dims: Vec::new(),
        kv_source: Vec::new(),
        attn_scale: a.attn_scale,
        embed_scale: a.embed_scale.of(dim),
        logit_softcap: None,
        hadamard: None,
        v_norm: a.norms.v,
        activation: a.activation,
        ple_dim: 0,
    };
    config.all_attention(theta, RopeLayout::Halves, rope_freqs(j, theta, head_dim)?);
    Ok(config)
}

/// The checkpoint's safetensors files: `model.safetensors` when it exists,
/// else the shards `model.safetensors.index.json`'s `weight_map` names
/// (Qwen3's 1.7B and 4B are split in two).
fn shards(dir: &Path) -> io::Result<Vec<SafeTensors>> {
    let single = dir.join("model.safetensors");
    if single.exists() {
        return Ok(vec![SafeTensors::open(single)?]);
    }
    let index = dir.join("model.safetensors.index.json");
    let text = std::fs::read_to_string(&index)?;
    let j = Json::parse(&text).map_err(|e| bad(format!("model.safetensors.index.json: {e}")))?;
    let map = j.get("weight_map").and_then(Json::as_object).ok_or_else(|| bad("model.safetensors.index.json: no weight_map".into()))?;
    let mut files: Vec<&str> = map.iter().filter_map(|(_, file)| file.as_str()).collect();
    files.sort_unstable();
    files.dedup();
    if files.is_empty() {
        return Err(bad("model.safetensors.index.json: empty weight_map".into()));
    }
    files.iter().map(|f| SafeTensors::open(dir.join(f)).map_err(|e| bad(format!("{f}: {e}")))).collect()
}

/// Loads config and weights from a checkpoint directory.
pub fn load(dir: impl AsRef<Path>, max_seq: usize) -> io::Result<(Config, Weights)> {
    let dir = dir.as_ref();
    let config = load_config(dir, max_seq)?;
    let st = shards(dir)?;
    let weights = load_weights(&st, &config, &Names::CAUSAL_LM)?;
    Ok((config, weights))
}

/// Where a Llama-style stack's tensors are in a checkpoint.
pub struct Names<'a> {
    /// The prefix of `{layers}.{l}.self_attn…`.
    pub layers: &'a str,
    /// The token embedding; empty when the model is only run on embeddings
    /// the caller makes and without logits (an empty table is left).
    pub embed: &'a str,
    pub norm: &'a str,
    /// The classifier, if the checkpoint has one under this name (else the
    /// embedding is tied).
    pub head: &'a str,
}

impl Names<'_> {
    /// transformers' `…ForCausalLM`.
    pub const CAUSAL_LM: Names<'static> =
        Names { layers: "model.layers", embed: "model.embed_tokens.weight", norm: "model.norm.weight", head: "lm_head.weight" };
}

/// The weights of the stack `config` describes, from the tensors `names`
/// gives.
pub fn load_weights(st: &[SafeTensors], config: &Config, names: &Names) -> io::Result<Weights> {
    load_weights_from(&Tensors::Safetensors { st, conv: &|w, _, _| w }, config, names)
}

/// [`load_weights`] from any [`Tensors`]: from safetensors each matrix is
/// passed through the converter as soon as it is read (with its llama.cpp
/// tensor name), so the whole stack is never in memory as f32 at once.
pub(crate) fn load_weights_from(src: &Tensors, config: &Config, names: &Names) -> io::Result<Weights> {
    let c = config;
    let dim = c.dim;
    let tensor = |name: &str, shape: &[usize]| src.floats(name, shape);
    let mat = |name: &str, shape: &[usize], llama: &str| src.matrix(name, [shape[0], shape[1]], llama);
    // A bias vector if the checkpoint has one (Qwen2's q/k/v), else None.
    let has = |name: &str| src.has(name);
    let bias = |name: &str, n: usize| -> io::Result<Option<AlignedBuf>> { if has(name) { tensor(name, &[n]).map(Some) } else { Ok(None) } };
    let layers = (0..c.n_layers)
        .map(|l| {
            let p = format!("{}.{l}", names.layers);
            let (hs, qd, kv_dim, hidden) = (c.head_dim_of(l), c.q_dim(l), c.kv_dim_of(l), c.hidden_of(l));
            Ok(LayerWeights {
                attn_norm: tensor(&format!("{p}.input_layernorm.weight"), &[dim])?,
                mixer: Mixer::Attention(AttentionWeights {
                    wq: mat(&format!("{p}.self_attn.q_proj.weight"), &[qd, dim], &format!("blk.{l}.attn_q.weight"))?,
                    wk: Some(mat(&format!("{p}.self_attn.k_proj.weight"), &[kv_dim, dim], &format!("blk.{l}.attn_k.weight"))?),
                    wv: Some(mat(&format!("{p}.self_attn.v_proj.weight"), &[kv_dim, dim], &format!("blk.{l}.attn_v.weight"))?),
                    wo: mat(&format!("{p}.self_attn.o_proj.weight"), &[dim, qd], &format!("blk.{l}.attn_output.weight"))?,
                    bq: bias(&format!("{p}.self_attn.q_proj.bias"), qd)?,
                    bk: bias(&format!("{p}.self_attn.k_proj.bias"), kv_dim)?,
                    bv: bias(&format!("{p}.self_attn.v_proj.bias"), kv_dim)?,
                    // Qwen3: an RMSNorm per head on q and on k, before RoPE.
                    q_norm: if c.qk_norm { Some(tensor(&format!("{p}.self_attn.q_norm.weight"), &[hs])?) } else { None },
                    k_norm: if c.qk_norm { Some(tensor(&format!("{p}.self_attn.k_norm.weight"), &[hs])?) } else { None },
                    gate: None,
                }),
                post_attn_norm: None,
                ffn_norm: tensor(&format!("{p}.post_attention_layernorm.weight"), &[dim])?,
                post_ffn_norm: None,
                w_gate: mat(&format!("{p}.mlp.gate_proj.weight"), &[hidden, dim], &format!("blk.{l}.ffn_gate.weight"))?,
                w_up: mat(&format!("{p}.mlp.up_proj.weight"), &[hidden, dim], &format!("blk.{l}.ffn_up.weight"))?,
                w_down: mat(&format!("{p}.mlp.down_proj.weight"), &[dim, hidden], &format!("blk.{l}.ffn_down.weight"))?,
                ple: None,
                out_scale: None,
                moe: None,
            })
        })
        .collect::<io::Result<Vec<_>>>()?;
    let classifier = if has(names.head) { Some(mat(names.head, &[c.vocab_size, dim], "output.weight")?) } else { None };
    Ok(Weights {
        token_embedding: if names.embed.is_empty() {
            crate::weight::Weight::from(AlignedBuf::zeros(0))
        } else {
            mat(names.embed, &[c.vocab_size, dim], "token_embd.weight")?
        },
        layers,
        final_norm: tensor(names.norm, &[dim])?,
        classifier,
        ple: None,
        experts: None,
        looped: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Transformer;
    use crate::model::reference::check_against_transformers;
    use crate::testutil::{golden, max_errors};

    fn model(dir: &str) -> Option<Transformer> {
        let (config, weights) = load(golden(dir)?, 256).unwrap();
        Some(Transformer::new(config, weights))
    }

    /// SmolLM2-135M from its HF safetensors.
    #[test]
    fn smollm2_matches_transformers() {
        if let Some(mut t) = model("models/SmolLM2-135M") {
            check_against_transformers(&mut t, "smollm2-135m/acts.safetensors", "SmolLM2 (safetensors)");
        }
    }

    /// SmolLM2-360M: 15 query heads sharing 5 K/V heads (135M: 9 and 3),
    /// 32 layers, dim 960, theta 1e5. Same tokenizer.json as 135M, byte
    /// for byte, so the 135M tokenizer test covers it.
    #[test]
    fn smollm2_360m_matches_transformers() {
        if let Some(mut t) = model("models/SmolLM2-360M") {
            check_against_transformers(&mut t, "smollm2-360m/acts.safetensors", "SmolLM2-360M (safetensors)");
        }
    }

    /// Qwen2.5-0.5B: q/k/v biases, 14 query heads sharing 2 K/V heads,
    /// theta 1e6, eps 1e-6, 151k vocabulary.
    #[test]
    fn qwen2_matches_transformers() {
        if let Some(mut t) = model("models/Qwen2.5-0.5B-Instruct") {
            check_against_transformers(&mut t, "qwen2.5-0.5b/acts.safetensors", "Qwen2.5 (safetensors)");
        }
    }

    fn ref_tensor(st: &crate::format::safetensors::SafeTensors, name: &str) -> (Vec<usize>, Vec<f32>) {
        let v = st.get(name).unwrap_or_else(|| panic!("reference has no {name}"));
        let mut all = vec![0.0; v.numel()];
        v.to_f32(&mut all);
        (v.shape.to_vec(), all)
    }

    fn ref_row(st: &crate::format::safetensors::SafeTensors, name: &str, row: usize, width: usize) -> Vec<f32> {
        let (shape, all) = ref_tensor(st, name);
        assert!(row < shape[0] && shape[1] == width);
        all[row * width..(row + 1) * width].to_vec()
    }

    #[derive(Default)]
    struct Collect(std::collections::HashMap<(String, i32, usize), Vec<f32>>);
    impl crate::model::Observer for Collect {
        fn tap(&mut self, name: &str, layer: Option<usize>, pos: usize, data: &[f32]) {
            self.0.insert((name.to_string(), layer.map_or(-1, |l| l as i32), pos), data.to_vec());
        }
    }

    fn llama32(want_long: bool) -> Option<(Transformer, crate::format::safetensors::SafeTensors)> {
        let dir = crate::testutil::host_golden("Llama-3.2-1B-Instruct")?;
        let refp = golden("llama3.2-1b/ref.safetensors")?;
        let seq = if want_long { 8448 } else { 2048 };
        let (config, weights) = load(dir, seq).unwrap();
        Some((Transformer::new(config, weights), crate::format::safetensors::SafeTensors::open(refp).unwrap()))
    }

    /// Llama 3.2 1B Instruct (plans/architectures-and-audio.md, D1-D2): the
    /// `llama` tensor layout in HF form with `llama3` rope scaling, tied
    /// embeddings and a 128k vocabulary, against transformers' f32 run
    /// (`tools/hf_dump_llama3.py`): every layer's residual and the full
    /// logits of a short prompt, then 16 greedy tokens.
    #[test]
    fn llama32_matches_transformers() {
        let Some((mut t, st)) = llama32(false) else { return };
        let c = t.config.clone();
        assert_eq!((c.n_layers, c.dim, c.head_dim, c.n_heads, c.n_kv_heads, c.vocab_size), (16, 2048, 64, 32, 8, 128256));
        assert_eq!((c.rope_theta, c.rope_layout), (500000.0, RopeLayout::Halves));
        assert_eq!(c.rope(0).freqs.len(), 32);
        assert_eq!((c.rope(0).freqs[0], c.rope(0).freqs[31]), (1.0, 32.0));
        let vocab = c.vocab_size;
        let as_ids = |v: Vec<f32>| -> Vec<usize> { v.into_iter().map(|x| x as usize).collect() };

        let ids = as_ids(ref_tensor(&st, "short_ids").1);
        let mut obs = Collect::default();
        t.forward_batch_traced(&ids, 0, &mut obs);
        let (mut worst_layer, mut worst_logit) = (0f32, 0f32);
        for l in 0..c.n_layers {
            for pos in 0..ids.len() {
                let got = &obs.0[&("resid_ffn".to_string(), l as i32, pos)];
                let want = ref_row(&st, &format!("L{l}.resid"), pos, c.dim);
                let (_, rel) = max_errors(got, &want);
                assert!(rel < 1e-3, "L{l}.resid pos {pos}: relative error {rel:.2e}");
                worst_layer = worst_layer.max(rel);
            }
        }
        let (_, want) = ref_tensor(&st, "short_logits");
        let ours = t.forward_batch_logits(&ids, 0, 0).to_vec();
        for pos in 0..ids.len() {
            let (_, rel) = max_errors(&ours[pos * vocab..(pos + 1) * vocab], &want[pos * vocab..(pos + 1) * vocab]);
            assert!(rel < 1e-3, "short logits pos {pos}: relative error {rel:.2e}");
            worst_logit = worst_logit.max(rel);
        }

        let greedy = as_ids(ref_tensor(&st, "greedy_ids").1);
        let mut logits = t.forward_batch(&ids, 0).to_vec();
        for k in 0..16 {
            let next = crate::kernels::argmax(&logits);
            assert_eq!(next, greedy[ids.len() + k], "greedy token {k}");
            logits.copy_from_slice(t.forward(next, ids.len() + k));
        }
        println!(
            "Llama 3.2 1B: worst relative error {worst_layer:.2e} in the layers, {worst_logit:.2e} in the logits of {} positions; 16 greedy tokens match HF",
            ids.len()
        );
    }

    /// The same model on an 8448-token prompt: logits at positions on both
    /// sides of the 8192-token point where `llama3` scaling changes regime
    /// (`original_max_position_embeddings`). A prefill this long is an hour
    /// in a debug build, so it is off by default: `cargo test --release
    /// -- --ignored llama32_long`.
    #[test]
    #[ignore = "8448-token prefill: run with --release -- --ignored llama32_long"]
    fn llama32_long_positions_match_transformers() {
        let Some((mut t, st)) = llama32(true) else { return };
        let cores: Vec<usize> = (0..std::thread::available_parallelism().map_or(1, |n| n.get())).collect();
        t.set_pool(crate::pool::ThreadPool::new(&cores).unwrap());
        let vocab = t.config.vocab_size;
        let as_ids = |v: Vec<f32>| -> Vec<usize> { v.into_iter().map(|x| x as usize).collect() };
        let long = as_ids(ref_tensor(&st, "long_ids").1);
        let (_, posv) = ref_tensor(&st, "long_positions");
        let (_, want) = ref_tensor(&st, "long_logits");
        // Every row's logits would be 8448 · 128256 · 4 bytes (4.3 GB); the
        // first positions come from a two-token pass, the rest from the full
        // prefill asked for its last rows only.
        let cut = posv.iter().filter(|p| **p >= 2.0).map(|p| *p as usize).min().unwrap();
        let head = t.forward_batch_logits(&long[..2], 0, 0).to_vec();
        let tail = t.forward_batch_logits(&long, 0, cut).to_vec();
        for (r, pv) in posv.iter().enumerate() {
            let pos = *pv as usize;
            let ours = if pos < 2 { &head[pos * vocab..(pos + 1) * vocab] } else { &tail[(pos - cut) * vocab..(pos - cut + 1) * vocab] };
            let (_, rel) = max_errors(ours, &want[r * vocab..(r + 1) * vocab]);
            assert!(rel < 1e-3, "long logits pos {pos}: relative error {rel:.2e}");
            println!("long logits pos {pos}: relative error {rel:.2e}");
        }
    }

    /// A Qwen3 checkpoint (single file or sharded) and its
    /// `hf_dump_qwen3.py` reference.
    fn qwen3(hf: &str, reference: &str, seq: usize) -> Option<(Transformer, crate::format::safetensors::SafeTensors)> {
        let dir = crate::testutil::host_golden(hf)?;
        let refp = golden(reference)?;
        let (config, weights) = load(dir, seq).unwrap();
        Some((Transformer::new(config, weights), crate::format::safetensors::SafeTensors::open(refp).unwrap()))
    }

    /// Qwen3 dense (plans/architectures-and-audio.md, D5) against
    /// transformers' f32 run: every layer's residual and the full logits of
    /// a short prompt by the batched and the one-token paths, then 16 greedy
    /// tokens; with `long`, an 1100-token prompt's logits on both sides of
    /// the 256-token prefill chunks, asked for its tail rows only.
    fn check_qwen3(t: &mut Transformer, st: &crate::format::safetensors::SafeTensors, label: &str, long: bool) {
        let c = t.config.clone();
        let vocab = c.vocab_size;
        let as_ids = |v: Vec<f32>| -> Vec<usize> { v.into_iter().map(|x| x as usize).collect() };

        let ids = as_ids(ref_tensor(st, "short_ids").1);
        let mut obs = Collect::default();
        t.forward_batch_traced(&ids, 0, &mut obs);
        let mut worst_layer = 0f32;
        for l in 0..c.n_layers {
            for pos in 0..ids.len() {
                let got = &obs.0[&("resid_ffn".to_string(), l as i32, pos)];
                let want = ref_row(st, &format!("L{l}.resid"), pos, c.dim);
                let (_, rel) = max_errors(got, &want);
                assert!(rel < 1e-3, "{label} L{l}.resid pos {pos}: relative error {rel:.2e}");
                worst_layer = worst_layer.max(rel);
            }
        }
        let (_, want) = ref_tensor(st, "short_logits");
        let ours = t.forward_batch_logits(&ids, 0, 0).to_vec();
        let mut worst_logit = 0f32;
        for pos in 0..ids.len() {
            let (_, rel) = max_errors(&ours[pos * vocab..(pos + 1) * vocab], &want[pos * vocab..(pos + 1) * vocab]);
            assert!(rel < 1e-3, "{label} short logits pos {pos}: relative error {rel:.2e}");
            worst_logit = worst_logit.max(rel);
        }
        for (pos, &tok) in ids.iter().enumerate() {
            let one = t.forward(tok, pos).to_vec();
            let (_, rel) = max_errors(&one, &want[pos * vocab..(pos + 1) * vocab]);
            assert!(rel < 1e-3, "{label} one-token logits pos {pos}: relative error {rel:.2e}");
            worst_logit = worst_logit.max(rel);
        }

        let greedy = as_ids(ref_tensor(st, "greedy_ids").1);
        let mut logits = t.forward_batch(&ids, 0).to_vec();
        for k in 0..16 {
            let next = crate::kernels::argmax(&logits);
            assert_eq!(next, greedy[ids.len() + k], "{label}: greedy token {k}");
            logits.copy_from_slice(t.forward(next, ids.len() + k));
        }

        if long {
            let long_ids = as_ids(ref_tensor(st, "long_ids").1);
            let (_, posv) = ref_tensor(st, "long_positions");
            let (_, want_long) = ref_tensor(st, "long_logits");
            // The first 256 tokens' logits come from a pass of their own, the
            // rest from the full prefill asked for its tail rows only (every
            // row would be 1100 · 151936 · 4 bytes).
            let cut = 256;
            let head = t.forward_batch_logits(&long_ids[..cut], 0, 0).to_vec();
            let tail = t.forward_batch_logits(&long_ids, 0, cut).to_vec();
            let mut worst_long = 0f32;
            for (r, pv) in posv.iter().enumerate() {
                let pos = *pv as usize;
                let ours = if pos < cut { &head[pos * vocab..(pos + 1) * vocab] } else { &tail[(pos - cut) * vocab..(pos - cut + 1) * vocab] };
                let (_, rel) = max_errors(ours, &want_long[r * vocab..(r + 1) * vocab]);
                assert!(rel < 1e-3, "{label} long logits pos {pos}: relative error {rel:.2e}");
                worst_long = worst_long.max(rel);
            }
            println!("{label}: {} positions of a {} -token prompt, worst relative error {worst_long:.2e}", posv.len(), long_ids.len());
        }
        println!(
            "{label}: worst relative error {worst_layer:.2e} in the layers, {worst_logit:.2e} in the logits of {} positions; 16 greedy tokens match HF",
            ids.len()
        );
    }

    /// Qwen3-0.6B: 28 layers, 16 query heads of 128 sharing 8 K/V heads
    /// (the q projection is 2048 wide over a 1024-wide residual), an
    /// RMSNorm per head on q and k, no q/k/v biases, tied embeddings and a
    /// 151936-token vocabulary.
    #[test]
    fn qwen3_06b_matches_transformers() {
        let Some((mut t, st)) = qwen3("Qwen3-0.6B", "qwen3-0.6b/ref.safetensors", 1200) else { return };
        let c = t.config.clone();
        assert_eq!((c.n_layers, c.dim, c.head_dim, c.n_heads, c.n_kv_heads, c.vocab_size), (28, 1024, 128, 16, 8, 151936));
        assert_eq!((c.rope_theta, c.rope_layout, c.norm_eps), (1e6, RopeLayout::Halves, 1e-6));
        assert!(c.qk_norm && !c.output_gate && !c.sandwich_norm && c.rope(0).freqs.is_empty());
        let a = t.weights.layers[0].attention().unwrap();
        assert!(a.q_norm.as_ref().is_some_and(|n| n.len() == 128) && a.k_norm.as_ref().is_some_and(|n| n.len() == 128));
        // The checkpoint ships `lm_head.weight` even though the config ties
        // the embeddings; its values are the embedding table's.
        assert!(a.bq.is_none() && a.bk.is_none() && a.bv.is_none() && t.weights.classifier.is_some());
        check_qwen3(&mut t, &st, "Qwen3-0.6B", true);
    }

    /// Supra2.5-Pro-Instruct (plans/supra.md): a 65M Qwen3, 12 layers of
    /// 10 heads of 64 with no grouping (10 K/V heads), a 640-wide residual,
    /// a 16384-token vocabulary, f32 weights, and transformers 5's
    /// `rope_parameters` for its RoPE. The long prompt is its whole
    /// 512-position context.
    #[test]
    fn supra25_matches_transformers() {
        let Some((mut t, st)) = qwen3("Supra2.5-Pro-Instruct", "supra2.5/ref.safetensors", 512) else { return };
        let c = t.config.clone();
        assert_eq!((c.n_layers, c.dim, c.hidden_dim, c.head_dim, c.n_heads, c.n_kv_heads, c.vocab_size, c.seq_len), (12, 640, 1600, 64, 10, 10, 16384, 512));
        assert_eq!((c.rope_theta, c.rope_layout, c.norm_eps), (10000.0, RopeLayout::Halves, 1e-6));
        assert!(c.qk_norm && c.rope(0).freqs.is_empty());
        check_qwen3(&mut t, &st, "Supra2.5", true);
    }

    /// Qwen3-1.7B: the sharded checkpoint (two safetensors files behind
    /// `model.safetensors.index.json`), 28 layers, 16 query heads of 128
    /// sharing 8, a 2048-wide residual.
    #[test]
    fn qwen3_17b_matches_transformers() {
        let Some((mut t, st)) = qwen3("Qwen3-1.7B", "qwen3-1.7b/ref.safetensors", 256) else { return };
        let c = t.config.clone();
        assert_eq!((c.n_layers, c.dim, c.head_dim, c.n_heads, c.n_kv_heads, c.vocab_size), (28, 2048, 128, 16, 8, 151936));
        check_qwen3(&mut t, &st, "Qwen3-1.7B", false);
    }
}
