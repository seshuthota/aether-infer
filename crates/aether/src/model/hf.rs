//! Loader for Hugging Face Llama-architecture checkpoints (`"model_type"`
//! `"llama"`: SmolLM2; `"qwen2"`: the same plus q/k/v biases):
//! `config.json` for the hyperparameters, `model.safetensors` for the weights.
//! The family's facts come from the [`Arch`] table (which entries carry
//! `hf: true`); `config.json` supplies the numbers.
//!
//! Tensor names follow transformers' `LlamaForCausalLM`:
//!
//! ```text
//! model.embed_tokens.weight                       [vocab, dim]
//! model.layers.{l}.input_layernorm.weight         [dim]
//! model.layers.{l}.self_attn.{q,k,v,o}_proj.weight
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
use super::transformer::{AttentionWeights, LayerWeights, Mixer, Weights};
use crate::aligned::AlignedBuf;
use crate::format::json::Json;
use crate::format::safetensors::SafeTensors;
use crate::weight::Weight;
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
    let Some(s) = j.get("rope_scaling").filter(|v| !matches!(v, Json::Null)) else { return Ok(Vec::new()) };
    let kind = s.get("rope_type").or_else(|| s.get("type")).and_then(Json::as_str).unwrap_or("?");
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

/// Reads `config.json` into a [`Config`]. The KV cache is sized for
/// `max_seq` positions (or the model's own limit, if smaller): SmolLM2
/// allows 8192, which for 30 layers would cost ~380 MB of cache in f32.
pub fn load_config(dir: &Path, max_seq: usize) -> io::Result<Config> {
    let text = std::fs::read_to_string(dir.join("config.json"))?;
    let j = Json::parse(&text).map_err(|e| bad(format!("config.json: {e}")))?;
    let num = |k: &str| j.get(k).and_then(Json::as_usize).ok_or_else(|| bad(format!("config.json: missing {k}")));
    let float = |k: &str, default: f64| j.get(k).and_then(Json::as_f64).unwrap_or(default) as f32;
    let model_type = j.get("model_type").and_then(Json::as_str).unwrap_or("?");
    let a = Arch::get(model_type).filter(|a| a.hf).ok_or_else(|| {
        let known: Vec<&str> = Arch::all().filter(|a| a.hf).map(|a| a.name).collect();
        bad(format!("model_type {model_type:?} is not supported ({})", known.join(", ")))
    })?;
    let n_heads = num("num_attention_heads")?;
    let dim = num("hidden_size")?;
    let head_dim = j.get("head_dim").and_then(Json::as_usize).unwrap_or(dim / n_heads);
    let theta = float("rope_theta", 10000.0);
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
        rope_freqs: rope_freqs(&j, theta, head_dim)?,
        norm_eps: float("rms_norm_eps", 1e-5),
        layers: Vec::new(),
        qk_norm: a.norms.qk,
        output_gate: a.output_gate,
        q_gate: a.q_gate,
        mrope: [0; 3],
        delta: Default::default(),
        sandwich_norm: a.norms.sandwich,
        head_dims: Vec::new(),
        hidden_dims: Vec::new(),
        kv_source: Vec::new(),
        attn_scale: a.attn_scale,
        embed_scale: a.embed_scale.of(dim),
        logit_softcap: None,
        v_norm: a.norms.v,
        activation: a.activation,
        ple_dim: 0,
    };
    config.all_attention(theta, RopeLayout::Halves);
    Ok(config)
}

/// Loads config and weights from a checkpoint directory.
pub fn load(dir: impl AsRef<Path>, max_seq: usize) -> io::Result<(Config, Weights)> {
    let dir = dir.as_ref();
    let config = load_config(dir, max_seq)?;
    let st = SafeTensors::open(dir.join("model.safetensors"))?;
    let c = &config;
    let (dim, kv_dim, hidden) = (c.dim, c.kv_dim(), c.hidden_dim);

    // One tensor, checked against the shape the config implies, widened to f32.
    let tensor = |name: &str, shape: &[usize]| -> io::Result<AlignedBuf> {
        let v = st.get(name).ok_or_else(|| bad(format!("missing tensor {name}")))?;
        if v.shape != shape {
            return Err(bad(format!("{name}: shape {:?}, expected {shape:?}", v.shape)));
        }
        let mut buf = AlignedBuf::zeros(v.numel());
        v.to_f32(&mut buf);
        Ok(buf)
    };

    let mat = |name: &str, shape: &[usize]| tensor(name, shape).map(Weight::from);
    // A bias vector if the checkpoint has one (Qwen2's q/k/v), else None.
    let bias = |name: &str, n: usize| -> io::Result<Option<AlignedBuf>> { if st.info(name).is_some() { tensor(name, &[n]).map(Some) } else { Ok(None) } };
    let layers = (0..c.n_layers)
        .map(|l| {
            let p = format!("model.layers.{l}");
            Ok(LayerWeights {
                attn_norm: tensor(&format!("{p}.input_layernorm.weight"), &[dim])?,
                mixer: Mixer::Attention(AttentionWeights {
                    wq: mat(&format!("{p}.self_attn.q_proj.weight"), &[dim, dim])?,
                    wk: Some(mat(&format!("{p}.self_attn.k_proj.weight"), &[kv_dim, dim])?),
                    wv: Some(mat(&format!("{p}.self_attn.v_proj.weight"), &[kv_dim, dim])?),
                    wo: mat(&format!("{p}.self_attn.o_proj.weight"), &[dim, dim])?,
                    bq: bias(&format!("{p}.self_attn.q_proj.bias"), dim)?,
                    bk: bias(&format!("{p}.self_attn.k_proj.bias"), kv_dim)?,
                    bv: bias(&format!("{p}.self_attn.v_proj.bias"), kv_dim)?,
                    q_norm: None,
                    k_norm: None,
                    gate: None,
                }),
                post_attn_norm: None,
                ffn_norm: tensor(&format!("{p}.post_attention_layernorm.weight"), &[dim])?,
                post_ffn_norm: None,
                w_gate: mat(&format!("{p}.mlp.gate_proj.weight"), &[hidden, dim])?,
                w_up: mat(&format!("{p}.mlp.up_proj.weight"), &[hidden, dim])?,
                w_down: mat(&format!("{p}.mlp.down_proj.weight"), &[dim, hidden])?,
                ple: None,
                out_scale: None,
            })
        })
        .collect::<io::Result<Vec<_>>>()?;
    let classifier = match st.info("lm_head.weight") {
        Some(_) => Some(mat("lm_head.weight", &[c.vocab_size, dim])?),
        None => None, // tied: the classifier reuses the embedding table
    };
    let weights = Weights {
        token_embedding: mat("model.embed_tokens.weight", &[c.vocab_size, dim])?,
        layers,
        final_norm: tensor("model.norm.weight", &[dim])?,
        classifier,
        ple: None,
    };
    Ok((config, weights))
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
        assert_eq!(c.rope_freqs.len(), 32);
        assert_eq!((c.rope_freqs[0], c.rope_freqs[31]), (1.0, 32.0));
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
}
