//! Model hyperparameters: the numbers that fix every tensor's shape.

/// How RoPE pairs up the elements of a head (see `kernels::scalar`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeLayout {
    /// `(x[2i], x[2i+1])`: llama2.c, and Llama-architecture GGUF files.
    AdjacentPairs,
    /// `(x[i], x[i + d/2])` ("rotate_half"): HF transformers, Qwen2 GGUF.
    Halves,
    /// Rotate-half within the first `2 · pairs` elements of the head, as if
    /// they were a head of that size: pairs `(x[i], x[i + pairs])`, angle
    /// `pos · θ^(−i/pairs)`; the rest is left as it is (Qwen3.5's partial
    /// RoPE, `partial_rotary_factor` 0.25 of 256).
    HalvesPrefix,
}

/// Rotary embedding of one attention layer: the angle of pair `i` is
/// `pos * theta^(-2i / head_dim) / freqs[i]`, for `i < pairs`; the remaining
/// pairs are left unrotated (LFM3's zero-tail partial RoPE). `freqs` is the
/// layer's own scaling (Llama 3's `rope_scaling`, Gemma 3's on its global
/// layers only), kept here rather than once per model because a sliding
/// stack may scale some layers and not others.
#[derive(Debug, Clone, PartialEq)]
pub struct Rope {
    pub theta: f32,
    pub pairs: usize,
    pub layout: RopeLayout,
    /// Per-pair divisors of the rotary frequency; empty (or shorter than
    /// `pairs`, missing entries counting as 1) is no scaling.
    pub freqs: Vec<f32>,
}

impl Rope {
    /// Pair `i`'s divisor: 1 beyond the stored entries.
    pub fn div(&self, i: usize) -> f32 {
        self.freqs.get(i).copied().unwrap_or(1.0)
    }
}

/// What a layer does between the residual stream and the MLP.
#[derive(Debug, Clone, PartialEq)]
pub enum LayerKind {
    /// Attention over the KV cache. `window = Some(w)` masks positions more
    /// than `w` back; `None` sees the whole prefix.
    Attention { window: Option<usize>, rope: Rope },
    /// A depthwise causal short convolution with `width` taps.
    Conv { width: usize },
    /// Gated DeltaNet (Qwen3.5's linear attention): a causal depthwise conv
    /// of `width` taps over q/k/v, then a fixed-size state per head updated
    /// by the gated delta rule. Shapes in [`Config::delta`].
    DeltaNet { width: usize },
    /// No mixer: the layer is an MLP alone (Dory2, whose layers are one
    /// sublayer each).
    Mlp,
}

/// PrismML's folded weight basis (`prism.hadamard.*`): every folded matrix
/// is stored as `W · D · H`, where `D` is a per-column ±1 vector and `H` is
/// the normalized Walsh-Hadamard transform of `block_size` contiguous
/// inputs. A matmul therefore reads `H(D x)`; a latent lookup table
/// (`token_embd`) gets the inverse after its row is read. The transform is
/// its own inverse.
#[derive(Debug, Clone, PartialEq)]
pub struct Hadamard {
    pub block_size: usize,
    /// One ±1 vector per input width, in the order `prism.hadamard.sign_widths`.
    pub signs: Vec<(usize, Vec<f32>)>,
    /// `token_embd` is stored latent: its lookup row is inverse-transformed.
    pub embed_inverse: bool,
    /// `ssm_out` was folded with its v heads in grouped order; the mixer
    /// output is tiled and must be permuted before the transform.
    pub gdn_v_grouped: bool,
}

impl Hadamard {
    pub fn signs(&self, width: usize) -> Option<&[f32]> {
        self.signs.iter().find(|(w, _)| *w == width).map(|(_, s)| s.as_slice())
    }

    fn wht(x: &mut [f32]) {
        let n = x.len();
        let mut h = 1;
        while h < n {
            for i in (0..n).step_by(2 * h) {
                for j in i..i + h {
                    let (a, b) = (x[j], x[j + h]);
                    x[j] = a + b;
                    x[j + h] = a - b;
                }
            }
            h *= 2;
        }
        let scale = 1.0 / (n as f32).sqrt();
        for v in x {
            *v *= scale;
        }
    }

    /// `x ← H(D x)` for a folded weight's input.
    pub fn transform_into(&self, src: &[f32], dst: &mut [f32]) {
        dst.copy_from_slice(src);
        self.transform(dst);
    }

    fn apply_signs(&self, x: &mut [f32]) {
        if let Some(signs) = self.signs(x.len()) {
            for (v, &s) in x.iter_mut().zip(signs) {
                *v *= s;
            }
        }
    }

    /// In place [`Hadamard::transform_into`].
    pub fn transform(&self, x: &mut [f32]) {
        self.apply_signs(x);
        for block in x.chunks_mut(self.block_size) {
            Self::wht(block);
        }
    }

    /// The inverse after a latent row lookup: `x ← D(H x)`.
    pub fn inverse(&self, x: &mut [f32]) {
        for block in x.chunks_mut(self.block_size) {
            Self::wht(block);
        }
        self.apply_signs(x);
    }
}

/// Shapes of the Gated DeltaNet layers (all of them alike).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DeltaShape {
    /// q/k heads (llama.cpp's `ssm.group_count`).
    pub heads: usize,
    /// v heads (`ssm.time_step_rank`); a multiple of `heads`, each q/k head
    /// repeated over them.
    pub v_heads: usize,
    /// Width of one q/k head (the state's rows).
    pub k_dim: usize,
    /// Width of one v head (the state's columns).
    pub v_dim: usize,
    /// State updates per token, each with its own k, v and β: 1 for Gated
    /// DeltaNet, more for Gated DeltaProduct (Dory2).
    pub householder: usize,
}

impl DeltaShape {
    /// Channels of the q/k/v projection and of its convolution.
    pub fn conv_dim(&self) -> usize {
        self.heads * self.k_dim * (1 + self.householder) + self.v_heads * self.v_dim * self.householder
    }

    /// Width of the output before `out_proj` (and of the z gate).
    pub fn value_dim(&self) -> usize {
        self.v_heads * self.v_dim
    }

    /// Floats of one layer's recurrent state.
    pub fn state_len(&self) -> usize {
        self.v_heads * self.k_dim * self.v_dim
    }

    /// The q/k head a v head reads (`ggml_repeat` order).
    pub fn k_head(&self, v_head: usize) -> usize {
        v_head % self.heads
    }
}

/// A mixture-of-experts FFN (DeepSeek-V3's router, as MiniCPM5 uses it):
/// from layer `first` on, each token's FFN input goes to `used` of
/// `experts` routed experts (SwiGLU, `ff` wide) chosen by its router, and
/// to the layer's shared expert (its dense FFN, [`Config::hidden_of`]),
/// and the outputs are summed.
///
/// The router: `score = sigmoid(W x)` (f32), the `used` largest of `score
/// + bias` are chosen, and each chosen expert's output is weighted by its
/// unbiased score, normalized to sum to 1 when `norm` (the sum clamped
/// from below at 2⁻¹⁴, as llama.cpp does), times `scale`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeShape {
    pub first: usize,
    pub experts: usize,
    pub used: usize,
    pub ff: usize,
    pub norm: bool,
    pub scale: f32,
}

/// The MLP's nonlinearity on the gate branch, multiplied by the up branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// `silu(gate) · up` (Llama, Qwen, LFM3).
    SwiGlu,
    /// `gelu(gate) · up`, GELU's tanh approximation (Gemma).
    GeluTanh,
}

/// Where the number of rotated pairs per head comes from in a GGUF file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopePairs {
    /// `head_dim / 2`: every pair rotates.
    Full,
    /// The finite entries of `rope_freqs.weight` (LFM3's zero-tail partial
    /// RoPE, Gemma 4's partial RoPE on its full layers); `head_dim / 2` when
    /// the file carries no such tensor.
    FreqFactors,
    /// `rope.dimension_count / 2` (Qwen3.5's partial RoPE).
    DimensionCount,
}

/// What the layers that do not attend are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerPlan {
    /// Every layer attends.
    Attention,
    /// A layer whose `head_count_kv` is 0 is a short convolution with
    /// `shortconv.l_cache` taps (LFM3).
    ShortConv,
    /// `attention.recurrent_layers` marks Gated DeltaNet layers; the rest
    /// attend (Qwen3.5).
    Recurrent,
}

/// How the embedding row is scaled before layer 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedScale {
    /// As it is.
    One,
    /// `√dim` (Gemma's scaled embeddings).
    SqrtDim,
}

impl EmbedScale {
    pub fn of(self, dim: usize) -> f32 {
        match self {
            EmbedScale::One => 1.0,
            EmbedScale::SqrtDim => (dim as f32).sqrt(),
        }
    }
}

/// A family's norms, and the GGUF tensor names they are stored under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Norms {
    /// RMSNorm on q/k per head before RoPE.
    pub qk: bool,
    /// RMSNorm without a gain on v per head (Gemma 4).
    pub v: bool,
    /// Norm on the mixer and FFN outputs before the residual.
    pub sandwich: bool,
    /// The pre-MLP norm's tensor name: `ffn_norm`, or
    /// `post_attention_norm` in Qwen3.5's files, where that tensor is HF's
    /// `post_attention_layernorm` rather than a sandwich norm.
    pub ffn: &'static str,
    /// The post-attention norm's tensor name, for families that have one.
    pub post_attn: Option<&'static str>,
}

/// One model family, as the loaders see it: the facts that used to be
/// `arch == "lfm3"`-style switches. `gguf.rs` looks the entry up by
/// `general.architecture` once and reads everything from it; `hf.rs` does
/// the same by `model_type` for the families it can load. The forward pass
/// stays hand-written per family — this table only says how a checkpoint's
/// metadata and tensors map onto a [`Config`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Arch {
    /// `general.architecture` in a GGUF file, `model_type` in an HF config.
    pub name: &'static str,
    /// RoPE layout **in GGUF files**: llama.cpp's converter permutes
    /// `llama`'s Q/K rows so that the cheaper adjacent-pair rotation equals
    /// rotate-half. HF checkpoints keep the original rows and always use
    /// rotate-half, so `hf.rs` does not take this from here.
    pub gguf_rope_layout: RopeLayout,
    pub rope_pairs: RopePairs,
    pub layers: LayerPlan,
    /// A per-layer `attention.sliding_window_pattern` (or `swa_pattern`)
    /// marks the sliding (local-attention) layers.
    pub sliding_window: bool,
    /// When a file carries no pattern array: every `swa_pattern`-th layer
    /// sees the whole prefix (Gemma 3's 6, llama.cpp's `load_swa_pattern`).
    /// 0 reads the file's array.
    pub swa_pattern: usize,
    /// The sliding layers' RoPE base for a file that has no
    /// `rope.freq_base_swa` — Gemma 3's 10^4, which llama.cpp falls back to
    /// as well (unsloth's Q8_0 files leave the key out). `None` uses the
    /// full layers' base (LFM3, Gemma 4).
    pub local_rope_theta: Option<f32>,
    /// The last `attention.shared_kv_layers` layers read another layer's
    /// K/V instead of computing their own (Gemma 4).
    pub shared_kv: bool,
    pub norms: Norms,
    /// A sigmoid gate per head on the attention output (`attn_gate`).
    pub output_gate: bool,
    /// The q projection emits an interleaved gate per head (`[q_h, gate_h]`
    /// for each head h).
    pub q_gate: bool,
    /// `attn_gate` gives a sigmoid gate per attention output element, from
    /// the normed layer input (MiniCPM5's gated attention), rather than one
    /// per head.
    pub gate_elems: bool,
    /// The FFN of the layers from `leading_dense_block_count` on is a
    /// mixture of experts (`expert_count`, ...) beside a shared expert.
    pub moe: bool,
    /// Multimodal RoPE sections (`rope.dimension_sections`).
    pub mrope: bool,
    /// `final_logit_softcapping` caps the logits.
    pub logit_softcap: bool,
    /// `embedding_length_per_layer_input` (Gemma 4's per-layer embeddings).
    pub per_layer_embedding: bool,
    pub activation: Activation,
    pub embed_scale: EmbedScale,
    /// Scale of the attention scores; `None` is 1/√(head size).
    pub attn_scale: Option<f32>,
    /// A Hugging Face checkpoint of this family loads through `hf.rs`.
    pub hf: bool,
}

/// The table, in the order error messages list the families.
static ARCHES: [Arch; 8] = [
    Arch {
        name: "llama",
        gguf_rope_layout: RopeLayout::AdjacentPairs,
        rope_pairs: RopePairs::Full,
        layers: LayerPlan::Attention,
        sliding_window: false,
        swa_pattern: 0,
        local_rope_theta: None,
        shared_kv: false,
        norms: Norms { qk: false, v: false, sandwich: false, ffn: "ffn_norm", post_attn: None },
        output_gate: false,
        q_gate: false,
        gate_elems: false,
        moe: false,
        mrope: false,
        logit_softcap: false,
        per_layer_embedding: false,
        activation: Activation::SwiGlu,
        embed_scale: EmbedScale::One,
        attn_scale: None,
        hf: true,
    },
    Arch {
        name: "qwen2",
        gguf_rope_layout: RopeLayout::Halves,
        rope_pairs: RopePairs::Full,
        layers: LayerPlan::Attention,
        sliding_window: false,
        swa_pattern: 0,
        local_rope_theta: None,
        shared_kv: false,
        norms: Norms { qk: false, v: false, sandwich: false, ffn: "ffn_norm", post_attn: None },
        output_gate: false,
        q_gate: false,
        gate_elems: false,
        moe: false,
        mrope: false,
        logit_softcap: false,
        per_layer_embedding: false,
        activation: Activation::SwiGlu,
        embed_scale: EmbedScale::One,
        attn_scale: None,
        hf: true,
    },
    Arch {
        name: "qwen3",
        gguf_rope_layout: RopeLayout::Halves,
        rope_pairs: RopePairs::Full,
        layers: LayerPlan::Attention,
        sliding_window: false,
        swa_pattern: 0,
        local_rope_theta: None,
        shared_kv: false,
        norms: Norms { qk: true, v: false, sandwich: false, ffn: "ffn_norm", post_attn: None },
        output_gate: false,
        q_gate: false,
        gate_elems: false,
        moe: false,
        mrope: false,
        logit_softcap: false,
        per_layer_embedding: false,
        activation: Activation::SwiGlu,
        embed_scale: EmbedScale::One,
        attn_scale: None,
        hf: true,
    },
    Arch {
        name: "lfm3",
        gguf_rope_layout: RopeLayout::Halves,
        rope_pairs: RopePairs::FreqFactors,
        layers: LayerPlan::ShortConv,
        sliding_window: true,
        swa_pattern: 0,
        local_rope_theta: None,
        shared_kv: false,
        norms: Norms { qk: true, v: false, sandwich: true, ffn: "ffn_norm", post_attn: Some("post_attention_norm") },
        output_gate: true,
        q_gate: false,
        gate_elems: false,
        moe: false,
        mrope: false,
        logit_softcap: false,
        per_layer_embedding: false,
        activation: Activation::SwiGlu,
        embed_scale: EmbedScale::One,
        attn_scale: None,
        hf: false,
    },
    Arch {
        name: "gemma4",
        gguf_rope_layout: RopeLayout::Halves,
        rope_pairs: RopePairs::FreqFactors,
        layers: LayerPlan::Attention,
        sliding_window: true,
        swa_pattern: 0,
        local_rope_theta: None,
        shared_kv: true,
        norms: Norms { qk: true, v: true, sandwich: true, ffn: "ffn_norm", post_attn: Some("post_attention_norm") },
        output_gate: false,
        q_gate: false,
        gate_elems: false,
        moe: false,
        mrope: false,
        logit_softcap: true,
        per_layer_embedding: true,
        activation: Activation::GeluTanh,
        embed_scale: EmbedScale::SqrtDim,
        attn_scale: Some(1.0),
        hf: false,
    },
    Arch {
        name: "gemma3",
        gguf_rope_layout: RopeLayout::Halves,
        rope_pairs: RopePairs::Full,
        layers: LayerPlan::Attention,
        sliding_window: true,
        swa_pattern: 6,
        local_rope_theta: Some(1e4),
        shared_kv: false,
        norms: Norms { qk: true, v: false, sandwich: true, ffn: "ffn_norm", post_attn: Some("post_attention_norm") },
        output_gate: false,
        q_gate: false,
        gate_elems: false,
        moe: false,
        mrope: false,
        logit_softcap: false,
        per_layer_embedding: false,
        activation: Activation::GeluTanh,
        embed_scale: EmbedScale::SqrtDim,
        attn_scale: None,
        hf: false,
    },
    Arch {
        name: "qwen35",
        gguf_rope_layout: RopeLayout::HalvesPrefix,
        rope_pairs: RopePairs::DimensionCount,
        layers: LayerPlan::Recurrent,
        sliding_window: false,
        swa_pattern: 0,
        local_rope_theta: None,
        shared_kv: false,
        norms: Norms { qk: true, v: false, sandwich: false, ffn: "post_attention_norm", post_attn: None },
        output_gate: false,
        q_gate: true,
        gate_elems: false,
        moe: false,
        mrope: true,
        logit_softcap: false,
        per_layer_embedding: false,
        activation: Activation::SwiGlu,
        embed_scale: EmbedScale::One,
        attn_scale: None,
        hf: false,
    },
    // MiniCPM5's MoE (plans/minicpm5-moe.md): layer 0 dense, the rest a
    // mixture of experts beside one shared expert; gated attention.
    Arch {
        name: "minicpm5_moe",
        gguf_rope_layout: RopeLayout::Halves,
        rope_pairs: RopePairs::Full,
        layers: LayerPlan::Attention,
        sliding_window: false,
        swa_pattern: 0,
        local_rope_theta: None,
        shared_kv: false,
        norms: Norms { qk: false, v: false, sandwich: false, ffn: "ffn_norm", post_attn: None },
        output_gate: false,
        q_gate: false,
        gate_elems: true,
        moe: true,
        mrope: false,
        logit_softcap: false,
        per_layer_embedding: false,
        activation: Activation::SwiGlu,
        embed_scale: EmbedScale::One,
        attn_scale: None,
        hf: false,
    },
];

impl Arch {
    /// The entry for a GGUF `general.architecture` / HF `model_type`.
    pub fn get(name: &str) -> Option<&'static Arch> {
        ARCHES.iter().find(|a| a.name == name)
    }

    /// Every entry of the table, in the order error messages list them.
    pub fn all() -> impl Iterator<Item = &'static Arch> {
        ARCHES.iter()
    }
}

/// Shape and constants of a decoder-only transformer.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Width of the residual stream (the embedding size).
    pub dim: usize,
    /// Width of the MLP's inner layer.
    pub hidden_dim: usize,
    pub n_layers: usize,
    /// Query heads.
    pub n_heads: usize,
    /// Key/value heads of every attention layer. Fewer than `n_heads` means
    /// grouped-query attention.
    pub n_kv_heads: usize,
    /// Width of one attention head (stored: some models are not
    /// `dim / n_heads`, and LFM3's conv layers have none).
    pub head_dim: usize,
    pub vocab_size: usize,
    /// Longest sequence the KV cache is sized for.
    pub seq_len: usize,
    /// RoPE constants of the all-attention models (kept for the GPU/DSP
    /// paths, which do not handle mixed stacks yet).
    pub rope_theta: f32,
    pub rope_layout: RopeLayout,
    pub norm_eps: f32,
    /// One entry per layer; `len() == n_layers`.
    pub layers: Vec<LayerKind>,
    /// RMSNorm on q/k per head before RoPE.
    pub qk_norm: bool,
    /// A sigmoid gate per attention head on the attention output.
    pub output_gate: bool,
    /// The q projection also emits a sigmoid gate per element of the
    /// attention output, interleaved per head (`[q_h, gate_h]` for each head
    /// h; Qwen3.5's `attn_output_gate`), so `wq` has `2 · q_dim` rows.
    pub q_gate: bool,
    /// `attn_gate` has a row per attention output element (MiniCPM5), each
    /// output element times the sigmoid of its own gate.
    pub gate_elems: bool,
    /// The mixture of experts (MiniCPM5); `None` for a dense model.
    pub moe: Option<MoeShape>,
    /// Gated DeltaNet shapes (zero when there are no such layers).
    pub delta: DeltaShape,
    /// Multimodal RoPE (Qwen3.5): of the rotated pairs, how many turn with
    /// a token's time, height and width position, interleaved (pair `j`
    /// takes height if `j % 3 == 1` and `j < 3 · sections[1]`, width if
    /// `j % 3 == 2` and `j < 3 · sections[2]`, else time). A text token has
    /// all three equal, which is plain RoPE. All zero: no image positions.
    pub mrope: [usize; 3],
    /// RMSNorm on the mixer and FFN outputs before they enter the residual.
    pub sandwich_norm: bool,
    /// Per-layer head size when layers differ (Gemma 4: 256 on sliding
    /// layers, 512 on full ones); empty means `head_dim` everywhere.
    pub head_dims: Vec<usize>,
    /// Per-layer MLP width when layers differ; empty means `hidden_dim`.
    pub hidden_dims: Vec<usize>,
    /// The layer whose K/V cache each layer reads (Gemma 4's shared KV:
    /// layers 15–34 read 13 or 14 and compute no K/V); empty means its own.
    pub kv_source: Vec<usize>,
    /// Scale of the attention scores; `None` is 1/√(head size).
    pub attn_scale: Option<f32>,
    /// The embedding row is multiplied by this (Gemma: √dim).
    pub embed_scale: f32,
    /// Logits become `cap · tanh(logits / cap)` (Gemma).
    pub logit_softcap: Option<f32>,
    /// PrismML's folded weight basis (Qwen3.5 Bonsai-2); `None` for the
    /// ordinary basis.
    pub hadamard: Option<Hadamard>,
    /// RMSNorm without a gain on v per head (Gemma 4).
    pub v_norm: bool,
    pub activation: Activation,
    /// Width of the per-layer embedding of each layer (Gemma 4: 256); 0
    /// for none.
    pub ple_dim: usize,
}

impl Config {
    /// Width of one attention head.
    pub fn head_size(&self) -> usize {
        self.head_dim
    }

    /// Width of the K (and V) vector of one token: all K/V heads together.
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_size()
    }

    /// How many query heads share each K/V head.
    pub fn kv_group(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }

    /// Head size of `layer`'s attention.
    pub fn head_dim_of(&self, layer: usize) -> usize {
        self.head_dims.get(layer).copied().unwrap_or(self.head_dim)
    }

    /// Width of `layer`'s queries (all query heads), and of its attention
    /// output before `wo`.
    pub fn q_dim(&self, layer: usize) -> usize {
        self.n_heads * self.head_dim_of(layer)
    }

    /// Width of `layer`'s K (and V) row.
    pub fn kv_dim_of(&self, layer: usize) -> usize {
        self.n_kv_heads * self.head_dim_of(layer)
    }

    /// `layer`'s MLP width.
    pub fn hidden_of(&self, layer: usize) -> usize {
        self.hidden_dims.get(layer).copied().unwrap_or(self.hidden_dim)
    }

    /// The layer whose cache `layer` reads (itself unless KV is shared).
    pub fn kv_source_of(&self, layer: usize) -> usize {
        self.kv_source.get(layer).copied().unwrap_or(layer)
    }

    /// Whether `layer` computes and stores its own K/V.
    pub fn owns_kv(&self, layer: usize) -> bool {
        self.kv_source_of(layer) == layer
    }

    /// The widest q / attention output, K/V row and MLP over all layers
    /// (buffer sizes).
    pub fn max_q_dim(&self) -> usize {
        (0..self.n_layers).map(|l| self.q_dim(l)).max().unwrap_or(0).max(self.n_heads * self.head_dim)
    }

    pub fn max_kv_dim(&self) -> usize {
        (0..self.n_layers).map(|l| self.kv_dim_of(l)).max().unwrap_or(0).max(self.kv_dim())
    }

    pub fn max_hidden(&self) -> usize {
        (0..self.n_layers).map(|l| self.hidden_of(l)).max().unwrap_or(0).max(self.hidden_dim)
    }

    /// Whether the uniform device paths' assumptions hold: every layer the
    /// same shape and attention, and none of the per-layer path's extras
    /// (per-layer embeddings, shared K/V, norms, a gate, a window, scales).
    pub fn uniform(&self) -> bool {
        self.head_dims.is_empty()
            && self.hidden_dims.is_empty()
            && self.kv_source.is_empty()
            && self.ple_dim == 0
            && self.layers.iter().all(|l| matches!(l, LayerKind::Attention { window: None, .. }))
            && !self.qk_norm
            && !self.output_gate
            && !self.q_gate
            && !self.gate_elems
            && self.moe.is_none()
            && !self.sandwich_norm
            && !self.v_norm
            && self.activation == Activation::SwiGlu
            && self.attn_scale.is_none()
            && self.embed_scale == 1.0
            && self.logit_softcap.is_none()
    }

    /// Whether the GPU and DSP have a path for this model: the uniform one,
    /// or the per-layer one, written for Gemma 4 and LFM3 (sandwich norms on
    /// every layer). Anything else (Qwen3's Q/K norms without them, Qwen3.5's
    /// Gated DeltaNet) is CPU-only; the error says so instead of the
    /// per-layer path failing on a tensor the model never had.
    pub fn device_path(&self) -> Result<(), String> {
        if self.moe.is_some() {
            return Err("mixture-of-experts models (MiniCPM5) are CPU-only; the GPU path is a later step (plans/minicpm5-moe.md, M3)".into());
        }
        if self.has_delta() {
            return Err(
                "Gated DeltaNet and DeltaProduct layers (Qwen3.5, Dory2) are CPU-only; the GPU and DSP paths are a later plan (plans/new-architectures.md)"
                    .into(),
            );
        }
        if !self.uniform() && !self.sandwich_norm {
            return Err("this architecture (Q/K norms without sandwich norms, as Qwen3's) has no GPU or DSP path; it runs on the CPU".into());
        }
        Ok(())
    }

    pub fn has_window(&self) -> bool {
        (0..self.n_layers).any(|l| self.window(l).is_some())
    }

    pub fn kind(&self, layer: usize) -> &LayerKind {
        &self.layers[layer]
    }

    pub fn is_attention(&self, layer: usize) -> bool {
        matches!(self.layers[layer], LayerKind::Attention { .. })
    }

    pub fn has_conv(&self) -> bool {
        self.layers.iter().any(|l| matches!(l, LayerKind::Conv { .. }))
    }

    /// Whether `layer`'s FFN is a mixture of experts.
    pub fn is_moe(&self, layer: usize) -> bool {
        self.moe.is_some_and(|m| layer >= m.first)
    }

    pub fn has_delta(&self) -> bool {
        self.layers.iter().any(|l| matches!(l, LayerKind::DeltaNet { .. }))
    }

    /// A state besides the KV cache that a pass carries forward (conv or
    /// DeltaNet layers): the cache cannot simply be rewound.
    pub fn has_recurrent(&self) -> bool {
        self.has_conv() || self.has_delta()
    }

    /// The positions a token at `i` can see in this layer, or `None` for all
    /// of `0..=i`.
    pub fn window(&self, layer: usize) -> Option<usize> {
        match self.layers[layer] {
            LayerKind::Attention { window, .. } => window,
            LayerKind::Conv { .. } | LayerKind::DeltaNet { .. } | LayerKind::Mlp => None,
        }
    }

    /// `layer`'s attention RoPE, with that layer's own frequency scaling.
    /// A layer that does not attend (a short convolution or Gated DeltaNet)
    /// has none: every caller is on an attention path.
    pub fn rope(&self, layer: usize) -> &Rope {
        match &self.layers[layer] {
            LayerKind::Attention { rope, .. } => rope,
            LayerKind::Conv { .. } | LayerKind::DeltaNet { .. } | LayerKind::Mlp => panic!("layer {layer} does not attend, so it has no RoPE"),
        }
    }

    /// All-attention config for the existing model families, every layer
    /// rotating with the same `freqs`.
    pub fn all_attention(&mut self, theta: f32, layout: RopeLayout, freqs: Vec<f32>) {
        self.rope_theta = theta;
        self.rope_layout = layout;
        let rope = Rope { theta, pairs: self.head_dim / 2, layout, freqs };
        self.layers = (0..self.n_layers).map(|_| LayerKind::Attention { window: None, rope: rope.clone() }).collect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The block Hadamard is the normalized Sylvester matrix, its inverse
    /// undoes it, and the signs are applied in D·H order (the fold
    /// `W_f = W·D·H`).
    #[test]
    fn hadamard_matches_sylvester_and_inverts() {
        let n = 8;
        let signs: Vec<f32> = (0..n).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect();
        let h = Hadamard { block_size: n, signs: vec![(n, signs.clone())], embed_inverse: true, gdn_v_grouped: false };
        let x: Vec<f32> = (0..n).map(|i| (i as f32 - 3.0) * 0.7).collect();
        let mut got = x.clone();
        h.transform(&mut got);
        let mut want = vec![0.0; n];
        for (row, w) in want.iter_mut().enumerate() {
            for (col, &v) in x.iter().enumerate() {
                let parity = (row & col).count_ones() & 1;
                *w += if parity == 1 { -v } else { v } * signs[col] / (n as f32).sqrt();
            }
        }
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
        h.inverse(&mut got);
        for (a, b) in got.iter().zip(&x) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }
}
