//! Dory 2.0 (NVIDIA Nemotron-Labs Dory2.0-4B, `dory2`): a looped hybrid of
//! Gated DeltaProduct (GDP) layers, attention without position encoding and
//! squared-ReLU MLPs (plans/dory2.md).
//!
//! Written from the paper, "One Model to Loop Them All: Elastic Latent
//! Recurrence for Language Models" (arXiv 2610.12582, §3), and the GDP
//! layer of its authors' reference (flash-linear-attention's
//! `GatedDeltaProduct`). Every layer is **one** sublayer (a mixer or an
//! MLP), and the model runs an input block once, a shared recurrent block
//! `k` times and an output block once:
//!
//! ```text
//! h = input(embed)                        s_0 = h
//! s~_i = s_{i-1} + h
//! z_i  = s~_i                                                    (i = 1)
//!      = (1 + λe(c_i)) RMSNorm(s~_i) + μe(c_i) + η(c_i) h        (i > 1)
//! r_i  = recurrent(z_i; c_i)
//! s_i  = s_{i-1} + ([i = 1] + g_exit(c_i)) σ(W s~_i + b) softplus(γ) (r_i − s_{i-1})
//! ```
//!
//! and each layer of the recurrent and output blocks is conditioned on the
//! loop `i` of `k` through `c_i`:
//!
//! ```text
//! x~ = (1 + λ(c)) RMSNorm(x) + μ(c);  x^ = x~ + A (g(c) ⊙ B x~);  y = x + (1 + ω(c)) f(x^)
//! ```
//!
//! `c_i` depends only on `(i, k)`, so everything computed from it is made
//! once at load, for every `k` the model takes ([`Plan`], a few MB in all).
//!
//! The stack is unrolled: [`Config::layers`] has one entry per *step* (52 +
//! 24 (k − 1)), so that the KV cache and the recurrent states are per loop
//! as in every other model, while the steps of all loops share the 52
//! layers' weights ([`Looped::layers`]). The config alone says how many
//! loops a [`Transformer`] runs, so those of one [`Weights`] can differ.

use super::*;
use crate::format::gguf::{Gguf, Value};
use crate::kernels::columns::{Active, Columns};
use crate::kernels::delta_product::{Token, UPDATES, delta_product, dots};
use crate::model::gguf::{matrix, vector};

/// A Gated DeltaProduct layer: Gated DeltaNet with `householder` updates of
/// the state per token.
pub struct Gdp {
    /// `[heads · k_dim, dim]`.
    pub q: Weight,
    /// `[householder · heads · k_dim, dim]`.
    pub k: Weight,
    /// `[householder · v_heads · v_dim, dim]`.
    pub v: Weight,
    /// `[value_dim, dim]`: the output gate.
    pub z: Weight,
    /// `[v_heads, dim]`: the decay.
    pub a: Weight,
    /// `[householder · v_heads, dim]`: each update's strength.
    pub b: Weight,
    /// `[width, conv_dim]`: tap `i` (oldest first) of every q, k, v channel.
    pub taps: AlignedBuf,
    pub dt_bias: AlignedBuf,
    /// −exp(A_log).
    pub neg_a: AlignedBuf,
    /// `[value_dim]`: the gain of the gated output's RMSNorm, which is over
    /// the v heads of each q/k head (`heads` groups).
    pub norm: AlignedBuf,
    /// `[dim, value_dim]`.
    pub out: Weight,
}

pub enum Body {
    Attention(AttentionWeights),
    Gdp(Gdp),
    Mlp { up: Weight, down: Down },
}

/// An MLP's second matrix. Its input is mostly zeros (squared ReLU), so a
/// quantized one is stored by column to read only the columns it needs.
pub enum Down {
    Rows(Weight),
    Columns(Columns),
}

pub struct Layer {
    pub norm: AlignedBuf,
    pub body: Body,
    /// The low-rank correction `(B: [rank, dim], A: [dim, rank])` of the
    /// recurrent and output layers.
    pub adapter: Option<(Weight, Weight)>,
}

/// What `c_i` makes of one conditioned layer.
struct Modulation {
    /// `(1 + λ)` times the layer's norm gain.
    gain: AlignedBuf,
    shift: AlignedBuf,
    /// The adapter's gate, `[rank]`.
    gate: AlignedBuf,
    /// `1 + ω`.
    scale: AlignedBuf,
}

struct Step {
    layer: usize,
    modulation: Option<Modulation>,
}

/// The seam before and after one loop.
struct Seam {
    /// Loops after the first: `(1 + λe)` times the entry norm's gain, μe, η.
    entry: Option<[AlignedBuf; 3]>,
    /// `([i = 1] + g_exit) · softplus(γ)`.
    exit: AlignedBuf,
}

/// What running a token through `seams.len()` loops takes besides the
/// layers.
struct Plan {
    steps: Vec<Step>,
    seams: Vec<Seam>,
}

/// The weights of a looped model, in place of [`Weights::layers`].
pub struct Looped {
    pub layers: Vec<Layer>,
    /// One loop, two, and so on up to the most the model takes.
    plans: Vec<Plan>,
    /// `W` and `b` of the state update's gate.
    update: Weight,
    update_bias: AlignedBuf,
    n_input: usize,
    n_recurrent: usize,
    rank: usize,
    /// The prompt's products on the DSP.
    #[cfg(feature = "hexagon")]
    dsp: Option<super::dory2_dsp::Products>,
}

/// A layer's products by where they are in the layer (`dory2_dsp`).
#[derive(Clone, Copy)]
enum At {
    Input,
    Output,
    Low,
    High,
}

impl Looped {
    #[cfg(feature = "hexagon")]
    pub(super) fn update(&self) -> &Weight {
        &self.update
    }

    /// Copies the products' matrices to the DSP, if the experiment is on;
    /// before [`Looped::down_by_column`] and the repacking.
    #[cfg(feature = "hexagon")]
    pub(super) fn load_dsp(&mut self, c: &Config) {
        if super::dory2_dsp::wanted().is_some() {
            let t0 = std::time::Instant::now();
            match super::dory2_dsp::Products::new(self, c, self.rank) {
                Ok(p) => self.dsp = Some(p),
                Err(e) => eprintln!("dory2: the prompt stays on the CPU: {e}"),
            }
            eprintln!("dory2: matrices on the DSP in {:.1} s", t0.elapsed().as_secs_f64());
        }
    }

    /// The products of `ws` over `x`: layer `l`'s at `at` (`None`: the state
    /// update's), on the DSP for a prompt when they are there.
    #[allow(clippy::too_many_arguments, unused_variables)]
    fn products(&self, pool: Option<&ThreadPool>, l: Option<usize>, at: At, outs: &mut [&mut [f32]], x: &[f32], ws: &[&Weight], t: usize) {
        #[cfg(feature = "hexagon")]
        if let Some(d) = &self.dsp
            && t >= super::dory2_dsp::MIN_TOKENS
        {
            let slot = match (l, at) {
                (None, _) => &d.update,
                (Some(l), At::Input) => &d.layers[l].input,
                (Some(l), At::Output) => &d.layers[l].output,
                (Some(l), At::Low) => &d.layers[l].low,
                (Some(l), At::High) => &d.layers[l].high,
            };
            return d.run(pool, slot, outs, x, t);
        }
        k::linear_many_batch_on(pool, outs, x, ws, t);
    }

    /// Whether a pass of `t` tokens has its products on the DSP.
    #[allow(unused_variables)]
    fn on_dsp(&self, t: usize) -> bool {
        #[cfg(feature = "hexagon")]
        return self.dsp.is_some() && t >= super::dory2_dsp::MIN_TOKENS;
        #[cfg(not(feature = "hexagon"))]
        false
    }
    /// The loops per token that `c`, a config of this model, runs.
    pub fn loops(&self, c: &Config) -> usize {
        (c.n_layers - self.layers.len()) / self.n_recurrent + 1
    }

    /// `c` with `loops` loops per token; `None` if the model does not take
    /// that many.
    pub(super) fn with_loops(&self, c: &Config, loops: usize) -> Option<Config> {
        if loops == 0 || loops > self.plans.len() {
            return None;
        }
        let (input, rest) = c.layers.split_at(self.n_input);
        let recurrent = &rest[..self.n_recurrent];
        let output = &rest[self.loops(c) * self.n_recurrent..];
        let mut layers = input.to_vec();
        (0..loops).for_each(|_| layers.extend_from_slice(recurrent));
        layers.extend_from_slice(output);
        Some(Config { n_layers: layers.len(), layers, ..c.clone() })
    }

    pub(super) fn map_matrices(self, c: &Config, f: &impl Fn(Weight, usize, &str) -> Weight) -> Looped {
        let dim = c.dim;
        let (rank, d) = (self.rank, c.delta);
        let layers = self
            .layers
            .into_iter()
            .enumerate()
            .map(|(i, l)| {
                let g = |w, cols, name: &str| f(w, cols, &format!("blk.{i}.{name}.weight"));
                let body = match l.body {
                    Body::Attention(a) => Body::Attention(AttentionWeights {
                        wq: g(a.wq, dim, "attn_q"),
                        wk: a.wk.map(|w| g(w, dim, "attn_k")),
                        wv: a.wv.map(|w| g(w, dim, "attn_v")),
                        wo: g(a.wo, c.n_heads * c.head_dim, "attn_output"),
                        ..a
                    }),
                    Body::Gdp(p) => Body::Gdp(Gdp {
                        q: g(p.q, dim, "attn_q"),
                        k: g(p.k, dim, "attn_k"),
                        v: g(p.v, dim, "attn_v"),
                        z: g(p.z, dim, "attn_gate"),
                        a: g(p.a, dim, "ssm_alpha"),
                        b: g(p.b, dim, "ssm_beta"),
                        out: g(p.out, d.value_dim(), "ssm_out"),
                        ..p
                    }),
                    Body::Mlp { up, down } => {
                        let down = match down {
                            Down::Rows(w) => Down::Rows(g(w, c.hidden_dim, "ffn_down")),
                            by_column => by_column,
                        };
                        Body::Mlp { up: g(up, dim, "ffn_up"), down }
                    }
                };
                let adapter = l.adapter.map(|(b, a)| (g(b, dim, "loop_adapter_down"), g(a, rank, "loop_adapter_up")));
                Layer { norm: l.norm, body, adapter }
            })
            .collect();
        Looped { layers, update: f(self.update, dim, "state_update.weight"), ..self }
    }

    /// Turns the MLPs' second matrices of up to six bits to
    /// [`Down::Columns`] (`AETHER_DOWN_ROWS=1` leaves them as they are).
    pub(super) fn down_by_column(&mut self, c: &Config) {
        if std::env::var_os("AETHER_DOWN_ROWS").is_some_and(|v| v == "1") {
            return;
        }
        for l in &mut self.layers {
            let Body::Mlp { down, .. } = &mut l.body else { continue };
            if let Down::Rows(w @ (Weight::Q4_K(_) | Weight::Q6_K(_) | Weight::Q4_0(_) | Weight::Q5_0(_))) = &*down
                && Columns::fits(c.dim, c.hidden_dim)
            {
                let columns = Columns::new(c.dim, c.hidden_dim, &|r, o| w.row_f32(r, o));
                // Nothing reads the rows again: give their pages back.
                w.release();
                *down = Down::Columns(columns);
            }
        }
    }

    pub(super) fn bytes(&self) -> usize {
        let layer = |l: &Layer| {
            let body = match &l.body {
                Body::Attention(a) => a.wq.bytes() + a.wo.bytes() + a.kv().map_or(0, |(k, v)| k.bytes() + v.bytes()),
                Body::Gdp(p) => [&p.q, &p.k, &p.v, &p.z, &p.a, &p.b, &p.out].iter().map(|w| w.bytes()).sum::<usize>() + p.taps.len() * 4,
                Body::Mlp { up, down } => {
                    up.bytes()
                        + match down {
                            Down::Rows(w) => w.bytes(),
                            Down::Columns(c) => c.bytes(),
                        }
                }
            };
            body + l.norm.len() * 4 + l.adapter.as_ref().map_or(0, |(b, a)| b.bytes() + a.bytes())
        };
        self.layers.iter().map(layer).sum::<usize>() + self.update.bytes()
    }

    pub(super) fn format_name(&self) -> &'static str {
        self.update.format_name()
    }
}

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// The causal convolution's taps in a GDP layer.
const TAPS: usize = 4;

/// The sinusoidal embedding φ of `t` in `[0, 1]`: `n / 2` cosines, then the
/// sines, at frequencies from 100 down to (not including) 1, evenly spaced
/// in the logarithm. The paper does not give them; they were read off the
/// checkpoint: the row space of the conditioning MLP's first matrix holds
/// exactly the ten `[φ(i / k); φ(k / K)]` training saw, and these constants
/// put 0.92 of them in its first ten directions, where 1 % off gives 0.88
/// and other forms at most 0.32 (plans/dory2.md).
fn sinusoid(t: f32, n: usize) -> Vec<f32> {
    let half = n / 2;
    let angle = |i: usize| t * 100f32.powf(1.0 - i as f32 / half as f32);
    (0..half).map(|i| angle(i).cos()).chain((0..half).map(|i| angle(i).sin())).collect()
}

/// Loads a `dory2` GGUF to run `loops` loops per token (`None`: the file's
/// `dory2.num_loops`).
pub(crate) fn load(g: &Gguf, max_seq: usize, loops: Option<usize>) -> io::Result<(Config, Weights)> {
    let key = |k: &str| g.get(&format!("dory2.{k}"));
    let num = |k: &str| key(k).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| bad(format!("missing dory2.{k}")));
    let dim = num("embedding_length")?;
    let (n_heads, n_kv_heads, head_dim) = (num("attention.head_count")?, num("attention.head_count_kv")?, num("attention.key_length")?);
    let (n_input, n_recurrent, n_output) = (num("input_layer_count")?, num("recurrent_layer_count")?, num("output_layer_count")?);
    let (n_layers, hidden) = (num("block_count")?, num("feed_forward_length")?);
    let (max_loops, cond, rank) = (num("loop_conditioning.max_loops")?, num("loop_conditioning.hidden_size")?, num("loop_adapter_rank")?);
    let loops = loops.map_or_else(|| num("num_loops"), Ok)?;
    if loops == 0 || loops > max_loops {
        return Err(bad(format!("{loops} loops: this model runs 1 to {max_loops}")));
    }
    if n_input + n_recurrent + n_output != n_layers || n_recurrent == 0 {
        return Err(bad(format!("dory2: {n_input} + {n_recurrent} + {n_output} layers of {n_layers}")));
    }
    if key("loop_input_mixing").and_then(Value::as_bool) != Some(true) {
        return Err(bad("dory2 without loop_input_mixing is not supported".into()));
    }
    if key("recurrent_kv_cache_mode").and_then(Value::as_str).is_some_and(|m| m != "per_loop") {
        return Err(bad("dory2: only the per_loop KV cache mode is supported".into()));
    }
    let (heads, v_heads) = (num("ssm.group_count")?, num("ssm.time_step_rank")?);
    if heads == 0 || !v_heads.is_multiple_of(heads) {
        return Err(bad(format!("Gated DeltaProduct with {v_heads} v heads over {heads} q/k heads")));
    }
    let delta =
        DeltaShape { heads, v_heads, k_dim: num("ssm.state_size")?, v_dim: num("ssm.inner_size")? / v_heads, householder: num("ssm.householder_count")? };
    let width = num("ssm.conv_kernel")?;
    if delta.householder != UPDATES || width != TAPS || !delta.v_dim.is_multiple_of(8) || !delta.k_dim.is_multiple_of(4) {
        return Err(bad(format!("dory2: {delta:?} with a convolution of {width} taps")));
    }
    let pattern = key("layer_pattern").and_then(Value::as_str).ok_or_else(|| bad("missing dory2.layer_pattern".into()))?;
    // No position encoding: a RoPE that turns no pair.
    let rope = crate::model::config::Rope { theta: 10000.0, pairs: 0, layout: RopeLayout::Halves, freqs: Vec::new() };
    let kinds = pattern
        .chars()
        .map(|ch| match ch {
            'M' => Ok(LayerKind::DeltaNet { width }),
            '*' => Ok(LayerKind::Attention { window: None, rope: rope.clone() }),
            '-' => Ok(LayerKind::Mlp),
            _ => Err(bad(format!("dory2.layer_pattern {pattern:?}"))),
        })
        .collect::<io::Result<Vec<_>>>()?;
    if kinds.len() != n_layers {
        return Err(bad(format!("dory2.layer_pattern has {} layers of {n_layers}", kinds.len())));
    }

    // The steps of `k` loops: which layer, and in which loop (from 1).
    let order = |k: usize| -> Vec<(usize, Option<usize>)> {
        (0..n_input)
            .map(|l| (l, None))
            .chain((1..=k).flat_map(|i| (n_input..n_input + n_recurrent).map(move |l| (l, Some(i)))))
            .chain((n_input + n_recurrent..n_layers).map(|l| (l, Some(k))))
            .collect()
    };

    let mat = |name: &str, rows: usize, cols: usize| matrix(g, name, rows, cols);
    let vec_ = |name: &str, n: usize| vector(g, name, n)?.ok_or_else(|| bad(format!("missing tensor {name}")));
    let affine = |name: &str, x: &[f32], n: usize| -> io::Result<AlignedBuf> {
        let mut y = vec_(&format!("{name}.bias"), n)?;
        let mut o = AlignedBuf::zeros(n);
        k::linear_on(None, &mut o, x, &mat(&format!("{name}.weight"), n, x.len())?);
        k::add_inplace(&mut y, &o);
        Ok(y)
    };
    let one_plus = |mut v: AlignedBuf| {
        v.iter_mut().for_each(|v| *v += 1.0);
        v
    };
    let times = |mut v: AlignedBuf, by: &[f32]| {
        v.iter_mut().zip(by).for_each(|(v, b)| *v *= b);
        v
    };

    let layers = kinds
        .iter()
        .enumerate()
        .map(|(l, kind)| {
            let p = format!("blk.{l}");
            let m = |name: &str, rows: usize, cols: usize| mat(&format!("{p}.{name}.weight"), rows, cols);
            let body = match kind {
                LayerKind::Attention { .. } => Body::Attention(AttentionWeights {
                    wq: m("attn_q", n_heads * head_dim, dim)?,
                    wk: Some(m("attn_k", n_kv_heads * head_dim, dim)?),
                    wv: Some(m("attn_v", n_kv_heads * head_dim, dim)?),
                    wo: m("attn_output", dim, n_heads * head_dim)?,
                    bq: None,
                    bk: None,
                    bv: None,
                    q_norm: None,
                    k_norm: None,
                    gate: None,
                }),
                LayerKind::Mlp => Body::Mlp { up: m("ffn_up", hidden, dim)?, down: Down::Rows(m("ffn_down", dim, hidden)?) },
                _ => {
                    let (cd, n) = (delta.conv_dim(), delta.householder);
                    let conv = crate::model::gguf::floats(g, &format!("{p}.ssm_conv1d.weight"), cd * width)?;
                    let mut taps = AlignedBuf::zeros(cd * width);
                    // The file's channels are v, k, q; ours q, k, v.
                    let (qw, vw) = (heads * delta.k_dim, n * delta.value_dim());
                    for ch in 0..cd {
                        let from = match ch {
                            _ if ch < qw => cd - qw + ch,
                            _ if ch < cd - vw => vw + ch - qw,
                            _ => ch - (cd - vw),
                        };
                        for i in 0..width {
                            taps[i * cd + ch] = conv[from * width + i];
                        }
                    }
                    Body::Gdp(Gdp {
                        q: m("attn_q", heads * delta.k_dim, dim)?,
                        k: m("attn_k", n * heads * delta.k_dim, dim)?,
                        v: m("attn_v", n * delta.value_dim(), dim)?,
                        z: m("attn_gate", delta.value_dim(), dim)?,
                        a: m("ssm_alpha", v_heads, dim)?,
                        b: m("ssm_beta", n * v_heads, dim)?,
                        taps,
                        dt_bias: vec_(&format!("{p}.ssm_dt.bias"), v_heads)?,
                        neg_a: vec_(&format!("{p}.ssm_a"), v_heads)?,
                        norm: vec_(&format!("{p}.ssm_norm.weight"), delta.value_dim())?,
                        out: m("ssm_out", dim, delta.value_dim())?,
                    })
                }
            };
            let adapter = if l >= n_input { Some((m("loop_adapter_down", rank, dim)?, m("loop_adapter_up", dim, rank)?)) } else { None };
            Ok(Layer { norm: vec_(&format!("{p}.attn_norm.weight"), dim)?, body, adapter })
        })
        .collect::<io::Result<Vec<_>>>()?;

    let mut rate = vec_("state_alpha.weight", dim)?;
    rate.iter_mut().for_each(|r| *r = softplus(*r));
    let entry_norm = vec_("loop_entry_norm.weight", dim)?;
    let plan = |k: usize| -> io::Result<Plan> {
        // c_i for every loop: MLP([φ(i / k); φ(k / K)]).
        let c_of = (1..=k)
            .map(|i| {
                let mut x = sinusoid(i as f32 / k as f32, cond);
                x.extend(sinusoid(k as f32 / max_loops as f32, cond));
                let mut h = affine("loop_cond_up", &x, cond)?;
                k::silu_inplace(&mut h);
                affine("loop_cond_down", &h, cond)
            })
            .collect::<io::Result<Vec<_>>>()?;
        let steps = order(k)
            .into_iter()
            .map(|(l, i)| {
                let modulation = match i {
                    None => None,
                    Some(i) => {
                        let (c, p) = (&c_of[i - 1], format!("blk.{l}"));
                        Some(Modulation {
                            gain: times(one_plus(affine(&format!("{p}.loop_gamma"), c, dim)?), &layers[l].norm),
                            shift: affine(&format!("{p}.loop_beta"), c, dim)?,
                            gate: affine(&format!("{p}.loop_adapter_gate"), c, rank)?,
                            scale: one_plus(affine(&format!("{p}.loop_gate"), c, dim)?),
                        })
                    }
                };
                Ok(Step { layer: l, modulation })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let seams = c_of
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let exit = affine("loop_exit_gate", c, dim)?;
                Ok(Seam {
                    entry: if i == 0 {
                        None
                    } else {
                        Some([
                            times(one_plus(affine("loop_entry_gamma", c, dim)?), &entry_norm),
                            affine("loop_entry_beta", c, dim)?,
                            affine("loop_input_mix", c, dim)?,
                        ])
                    },
                    exit: times(if i == 0 { one_plus(exit) } else { exit }, &rate),
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        Ok(Plan { steps, seams })
    };
    let plans = (1..=max_loops).map(plan).collect::<io::Result<Vec<_>>>()?;

    let vocab = g.tensor("token_embd.weight").ok_or_else(|| bad("no token_embd.weight".into()))?.dims[1];
    let config = Config {
        dim,
        hidden_dim: hidden,
        n_layers: order(loops).len(),
        n_heads,
        n_kv_heads,
        head_dim,
        vocab_size: vocab,
        seq_len: num("context_length")?.min(max_seq),
        rope_theta: 10000.0,
        rope_layout: RopeLayout::Halves,
        norm_eps: key("attention.layer_norm_rms_epsilon").and_then(Value::as_f64).ok_or_else(|| bad("missing rms epsilon".into()))? as f32,
        layers: order(loops).iter().map(|&(l, _)| kinds[l].clone()).collect(),
        qk_norm: false,
        output_gate: false,
        q_gate: false,
        gate_elems: false,
        moe: None,
        delta,
        mrope: [0; 3],
        sandwich_norm: false,
        head_dims: Vec::new(),
        hidden_dims: Vec::new(),
        kv_source: Vec::new(),
        attn_scale: None,
        embed_scale: 1.0,
        logit_softcap: None,
        hadamard: None,
        v_norm: false,
        activation: Activation::SwiGlu,
        ple_dim: 0,
    };
    let weights = Weights {
        token_embedding: mat("token_embd.weight", vocab, dim)?,
        layers: Vec::new(),
        final_norm: vec_("output_norm.weight", dim)?,
        classifier: Some(mat("output.weight", vocab, dim)?),
        ple: None,
        experts: None,
        looped: Some(Looped {
            layers,
            plans,
            update: mat("state_update.weight", dim, dim)?,
            update_bias: vec_("state_update.bias", dim)?,
            n_input,
            n_recurrent,
            rank,
            #[cfg(feature = "hexagon")]
            dsp: None,
        }),
    };
    Ok((config, weights))
}

/// Scratch of the seams and adapters, one row per token.
pub(super) struct LoopBatch {
    /// The input block's output h, and the state s_{i-1}: `[cap, dim]`.
    h: AlignedBuf,
    state: AlignedBuf,
    /// This loop's step size: `[cap, dim]`.
    rate: AlignedBuf,
    /// `B x~`: `[cap, rank]`.
    low: AlignedBuf,
    /// The GDP layers' [`dots`]: `[cap, heads]`.
    dots: Vec<[f32; 6]>,
    /// The nonzero MLP activations of each token.
    active: Vec<Active>,
}

impl LoopBatch {
    pub(super) fn new(w: &Weights, c: &Config, cap: usize) -> LoopBatch {
        let (dim, rank) = w.looped.as_ref().map_or((0, 0), |l| (c.dim, l.rank));
        let z = |n: usize| AlignedBuf::zeros(cap * n);
        LoopBatch {
            h: z(dim),
            state: z(dim),
            rate: z(dim),
            low: z(rank),
            dots: vec![[0.0; 6]; if rank > 0 { cap * c.delta.heads } else { 0 }],
            active: vec![Active::default(); if w.looped.is_some() { cap } else { 0 }],
        }
    }
}

/// Runs the unrolled stack over the `t` embedded tokens in `b.x`, at
/// positions `start ..`, leaving the last layer's output there. One token
/// or many: the kernels pick decode's or prefill's path by `t`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run<O: Observer>(pool: Option<&ThreadPool>, c: &Config, m: &Looped, s: &mut State, b: &mut Batch, start: usize, t: usize, obs: &mut O) {
    let dim = c.dim;
    let n = t * dim;
    let loops = m.loops(c);
    let plan = &m.plans[loops - 1];
    let looped = m.n_input..m.n_input + loops * m.n_recurrent;
    #[cfg(feature = "hexagon")]
    let (t0, mut kinds) = (std::time::Instant::now(), [0f64; 3]);
    for (l, step) in plan.steps.iter().enumerate() {
        let at = looped.contains(&l).then(|| ((l - m.n_input) / m.n_recurrent, (l - m.n_input) % m.n_recurrent));
        if let Some((i, 0)) = at {
            enter(pool, m, &plan.seams[i], b, dim, c.norm_eps, t);
            for j in 0..t {
                obs.tap("loop_in", Some(l), start + j, &b.x[j * dim..(j + 1) * dim]);
            }
        }

        let layer = &m.layers[step.layer];
        let x = &b.x;
        match &step.modulation {
            None => par_chunks_mut(pool, &mut b.xb[..n], dim, &|i, o| k::rmsnorm(o, &x[i * dim..(i + 1) * dim], &layer.norm, c.norm_eps)),
            Some(md) => {
                par_chunks_mut(pool, &mut b.xb[..n], dim, &|i, o| {
                    k::rmsnorm(o, &x[i * dim..(i + 1) * dim], &md.gain, c.norm_eps);
                    k::add_inplace(o, &md.shift);
                });
                if let Some((down, up)) = &layer.adapter {
                    let low = &mut b.lp.low[..t * m.rank];
                    m.products(pool, Some(step.layer), At::Low, &mut [&mut *low], &b.xb[..n], &[down], t);
                    for r in low.chunks_exact_mut(m.rank) {
                        r.iter_mut().zip(md.gate.iter()).for_each(|(v, g)| *v *= g);
                    }
                    m.products(pool, Some(step.layer), At::High, &mut [&mut b.xb2[..n]], low, &[up], t);
                    let d = &b.xb2;
                    par_chunks_mut(pool, &mut b.xb[..n], dim, &|i, o| k::add_inplace(o, &d[i * dim..(i + 1) * dim]));
                }
            }
        }

        #[cfg(feature = "hexagon")]
        let t1 = std::time::Instant::now();
        match &layer.body {
            Body::Attention(a) => attend(pool, c, m, step.layer, s, b, l, a, start, t),
            Body::Gdp(p) => gdp(pool, c, m, step.layer, s, b, l, p, t),
            Body::Mlp { up, down } => {
                let h = &mut b.hb[..t * c.hidden_dim];
                m.products(pool, Some(step.layer), At::Input, &mut [&mut *h], &b.xb[..n], &[up], t);
                match down {
                    _ if m.on_dsp(t) && std::env::var_os("AETHER_DORY2_DOWN_CPU").is_none() => {
                        par_chunks_mut(pool, h, c.hidden_dim, &|_, r| k::relu2_inplace(r));
                        m.products(pool, Some(step.layer), At::Output, &mut [&mut b.xb2[..n]], h, &[], t);
                    }
                    Down::Rows(w) => {
                        par_chunks_mut(pool, h, c.hidden_dim, &|_, r| k::relu2_inplace(r));
                        k::linear_batch_on(pool, &mut b.xb2[..n], h, w, t);
                    }
                    Down::Columns(m) => m.mul_relu2(pool, &mut b.xb2[..n], h, t, &mut b.lp.active),
                }
            }
        }
        #[cfg(feature = "hexagon")]
        {
            kinds[match &layer.body {
                Body::Attention(_) => 0,
                Body::Gdp(_) => 1,
                Body::Mlp { .. } => 2,
            }] += t1.elapsed().as_secs_f64() * 1e3;
        }
        let out = &b.xb2;
        par_chunks_mut(pool, &mut b.x[..n], dim, &|i, x| {
            let o = &out[i * dim..(i + 1) * dim];
            match &step.modulation {
                None => k::add_inplace(x, o),
                Some(md) => x.iter_mut().zip(o).zip(md.scale.iter()).for_each(|((x, o), s)| *x += o * s),
            }
        });

        if at.is_some_and(|(_, j)| j + 1 == m.n_recurrent) {
            // s_i = s_{i-1} + rate (r_i − s_{i-1}).
            let (state, rate) = (&b.lp.state, &b.lp.rate);
            par_chunks_mut(pool, &mut b.x[..n], dim, &|i, x| {
                let r = i * dim..(i + 1) * dim;
                x.iter_mut().zip(&state[r.clone()]).zip(&rate[r]).for_each(|((x, s), g)| *x = s + g * (*x - s));
            });
            b.lp.state[..n].copy_from_slice(&b.x[..n]);
        }
        for j in 0..t {
            obs.tap("layer_out", Some(l), start + j, &b.x[j * dim..(j + 1) * dim]);
        }
    }
    #[cfg(feature = "hexagon")]
    if t > 1 && super::dory2_dsp::wanted() == Some(true) {
        let spent = |i: usize| m.dsp.as_ref().map_or(0.0, |d| d.spent[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6);
        eprintln!(
            "dory2: {t} tokens {:.0} ms; attention {:.0}, gdp {:.0}, mlp {:.0}; of it calls {:.0} (DSP's own {:.0}), copies {:.0}",
            t0.elapsed().as_secs_f64() * 1e3,
            kinds[0],
            kinds[1],
            kinds[2],
            spent(0),
            spent(1),
            spent(2)
        );
    }
}

/// The seam into a loop: `b.x` holds s_{i-1} and gets z_i; the
/// step size of the update at the loop's end is made here, from s~_i.
fn enter(pool: Option<&ThreadPool>, m: &Looped, seam: &Seam, b: &mut Batch, dim: usize, eps: f32, t: usize) {
    let n = t * dim;
    if seam.entry.is_none() {
        b.lp.h[..n].copy_from_slice(&b.x[..n]);
        b.lp.state[..n].copy_from_slice(&b.x[..n]);
    }
    let h = &b.lp.h;
    par_chunks_mut(pool, &mut b.x[..n], dim, &|j, x| k::add_inplace(x, &h[j * dim..(j + 1) * dim]));
    m.products(pool, None, At::Input, &mut [&mut b.lp.rate[..n]], &b.x[..n], &[&m.update], t);
    par_chunks_mut(pool, &mut b.lp.rate[..n], dim, &|_, r| {
        r.iter_mut().zip(m.update_bias.iter()).zip(seam.exit.iter()).for_each(|((r, b), e)| *r = sigmoid(*r + b) * e);
    });
    if let Some([gain, shift, mix]) = &seam.entry {
        par_chunks_mut(pool, &mut b.x[..n], dim, &|j, x| {
            k::rmsnorm_inplace(x, gain, eps);
            let h = &h[j * dim..(j + 1) * dim];
            x.iter_mut().zip(shift.iter()).zip(mix.iter().zip(h)).for_each(|((x, s), (m, h))| *x += s + m * h);
        });
    }
}

/// Grouped-query attention without position encoding: `b.xb` to `b.xb2`.
#[allow(clippy::too_many_arguments)]
fn attend(
    pool: Option<&ThreadPool>,
    c: &Config,
    m: &Looped,
    layer: usize,
    s: &mut State,
    b: &mut Batch,
    l: usize,
    a: &AttentionWeights,
    start: usize,
    t: usize,
) {
    let (dim, qd, kv) = (c.dim, c.q_dim(l), c.kv_dim_of(l));
    let (wk, wv) = a.kv().expect("every attention layer has K and V");
    let (q, kr, vr) = (&mut b.q[..t * qd], &mut b.k[..t * kv], &mut b.v[..t * kv]);
    m.products(pool, Some(layer), At::Input, &mut [&mut *q, &mut *kr, &mut *vr], &b.xb[..t * dim], &[&a.wq, wk, wv], t);
    let off = s.cache_off[l];
    s.key_cache.store(off + start * kv, kr);
    s.value_cache.store(off + start * kv, vr);
    let out = &mut b.xb[..t * qd];
    with_kv!(s.key_cache.view(off), s.value_cache.view(off), |kc, vc| if t == 1 {
        attention(pool, c, l, out, q, kc, vc, &mut s.att, start)
    } else {
        attention_batch(pool, c, l, out, q, kc, vc, &mut s.att, start, t)
    });
    m.products(pool, Some(layer), At::Output, &mut [&mut b.xb2[..t * dim]], &b.xb[..t * qd], &[&a.wo], t);
}

/// A Gated DeltaProduct layer: `b.xb` to `b.xb2`.
#[allow(clippy::too_many_arguments)]
fn gdp(pool: Option<&ThreadPool>, c: &Config, m: &Looped, layer: usize, s: &mut State, b: &mut Batch, l: usize, p: &Gdp, t: usize) {
    let d = c.delta;
    let (dim, cd, vdim, nv, nh) = (c.dim, d.conv_dim(), d.value_dim(), d.v_heads, d.householder);
    let kd = d.k_dim;
    let (qw, vw) = (d.heads * kd, nh * vdim);
    let kw = nh * qw;
    {
        let (q, rest) = b.dqkv[..t * cd].split_at_mut(t * qw);
        let (kk, v) = rest.split_at_mut(t * kw);
        let outs: &mut [&mut [f32]] = &mut [q, kk, v, &mut b.dz[..t * vdim], &mut b.da[..t * nv], &mut b.db[..t * nh * nv]];
        m.products(pool, Some(layer), At::Input, outs, &b.xb[..t * dim], &[&p.q, &p.k, &p.v, &p.z, &p.a, &p.b], t);
    }
    // The causal conv over each channel, SiLU, and q and k on the unit
    // sphere (q also scaled by 1/√k_dim). `row(i)` is token i's input to
    // the conv, from the saved rows before the first token.
    let co = s.dconv_off[l];
    let saved = &mut s.delta_conv[co..co + (TAPS - 1) * cd];
    let parts = [(0, qw), (qw, kw), (qw + kw, vw)];
    let raw = &b.dqkv;
    let scale = 1.0 / (d.k_dim as f32).sqrt();
    par_chunks_mut(pool, &mut b.dmix[..t * cd], cd, &|i, o| {
        for (at, n) in parts {
            // Tap j's row, counted from the first saved one.
            let u = |tap: usize| match i + tap {
                j if j < TAPS - 1 => &saved[j * cd + at..j * cd + at + n],
                j => &raw[t * at + (j + 1 - TAPS) * n..t * at + (j + 2 - TAPS) * n],
            };
            let w = |tap: usize| &p.taps[tap * cd + at..tap * cd + at + n];
            k::conv4_silu(&mut o[at..at + n], [u(0), u(1), u(2), u(3)], [w(0), w(1), w(2), w(3)]);
        }
        o[..qw + kw].chunks_exact_mut(d.k_dim).for_each(|h| k::l2norm_inplace(h, 1e-6));
        k::scale_inplace(&mut o[..qw], scale);
    });
    // The last `TAPS − 1` rows, for the next pass.
    let keep = (TAPS - 1).min(t);
    saved.copy_within(keep * cd.., 0);
    for (r, row) in saved.chunks_exact_mut(cd).skip(TAPS - 1 - keep).enumerate() {
        let i = t - keep + r;
        for (at, n) in parts {
            row[at..at + n].copy_from_slice(&raw[t * at + i * n..t * at + (i + 1) * n]);
        }
    }

    par_chunks_mut(pool, &mut b.da[..t * nv], nv, &|_, a| {
        a.iter_mut().zip(p.dt_bias.iter()).zip(p.neg_a.iter()).for_each(|((a, b), g)| *a = (g * softplus(*a + b)).exp());
    });
    par_chunks_mut(pool, &mut b.db[..t * nh * nv], nh * nv, &|_, b| b.iter_mut().for_each(|b| *b = sigmoid(*b)));

    let mix = &b.dmix;
    let keys = |i: usize, kh: usize| {
        let row = &mix[i * cd..(i + 1) * cd];
        (&row[kh * kd..(kh + 1) * kd], std::array::from_fn(|j| &row[qw + j * qw + kh * kd..qw + j * qw + (kh + 1) * kd]))
    };
    par_chunks_mut(pool, &mut b.lp.dots[..t * d.heads], d.heads, &|i, o| {
        o.iter_mut().enumerate().for_each(|(kh, o)| {
            let (q, k) = keys(i, kh);
            *o = dots(q, k);
        });
    });

    let (decay, beta, dot) = (&b.da, &b.db, &b.lp.dots);
    let so = s.delta_off[l];
    let (vd, repeat) = (d.v_dim, d.v_heads / d.heads);
    assert!(b.dout.len() >= t * vdim);
    let o = SharedOut(b.dout.as_mut_ptr());
    par_chunks_mut(pool, &mut s.delta_state[so..so + d.state_len()], kd * vd, &|h, st| {
        // Each q/k head serves `repeat` consecutive v heads.
        let kh = h / repeat;
        let token = |i: usize| {
            let row = &mix[i * cd..(i + 1) * cd];
            let (q, k) = keys(i, kh);
            Token {
                q,
                k,
                dots: dot[i * d.heads + kh],
                v: std::array::from_fn(|j| &row[qw + kw + j * vdim + h * vd..qw + kw + j * vdim + (h + 1) * vd]),
                beta: std::array::from_fn(|j| beta[(i * nh + j) * nv + h]),
                decay: decay[i * nv + h],
            }
        };
        delta_product(st, vd, t, token, |i, at, x| {
            assert!(i < t && at + x.len() <= vd);
            // SAFETY: head h writes only its own v_dim slice of each token's
            // row, and every head is handed to exactly one thread (lengths
            // checked above).
            unsafe { std::slice::from_raw_parts_mut(o.ptr().add(i * vdim + h * vd + at), x.len()) }.copy_from_slice(x);
        });
    });

    // Gated, then normed in one group per q/k head (as in Mamba-2).
    let out = &b.dout;
    par_chunks_mut(pool, &mut b.dz[..t * vdim], vdim, &|i, z| {
        k::swiglu(z, &out[i * vdim..(i + 1) * vdim]);
        z.chunks_exact_mut(vdim / d.heads).zip(p.norm.chunks_exact(vdim / d.heads)).for_each(|(z, g)| k::rmsnorm_inplace(z, g, c.norm_eps));
    });
    m.products(pool, Some(layer), At::Output, &mut [&mut b.xb2[..t * dim]], &b.dz[..t * vdim], &[&p.out], t);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::golden;
    use crate::tokenizer::bytelevel::Tokenizer;

    /// Mean negative log-likelihood of `text`'s first `chunks` pieces of 512
    /// tokens, each from an empty cache with its second half scored, as
    /// `llama-perplexity` does.
    fn nll(t: &mut Transformer, ids: &[usize], chunks: usize) -> f64 {
        let vocab = t.config.vocab_size;
        let (mut sum, mut n) = (0f64, 0);
        for (j, ids) in ids.chunks_exact(512).take(chunks).enumerate() {
            let l = t.forward_batch_logits(ids, 0, 256);
            for (r, &next) in l.chunks_exact(vocab).zip(&ids[257..]) {
                let m = r.iter().copied().fold(f32::MIN, f32::max);
                let z: f64 = r.iter().map(|&v| ((v - m) as f64).exp()).sum();
                sum += z.ln() - (r[next] - m) as f64;
                n += 1;
            }
            println!("  chunk {j}: PPL so far {:.4}", (sum / n as f64).exp());
        }
        sum / n as f64
    }

    #[test]
    #[ignore = "a measurement: DORY2_LOOPS, DORY2_CHUNKS, DORY2_TEXT"]
    fn dory2_ppl() {
        let var = |k: &str, d: &str| std::env::var(k).unwrap_or(d.into());
        let (Some(p), Some(text)) = (golden("dory2/Dory2.0-4B-Q4_K_M.gguf"), golden(&var("DORY2_TEXT", "dory2/calib_holdout.txt"))) else { return };
        let (c, w, g) = crate::model::gguf::load_loops(&p, 512, Some(var("DORY2_LOOPS", "2").parse().unwrap())).unwrap();
        let mut t = Transformer::new(c, w);
        t.set_pool(ThreadPool::new(&[0, 1, 2, 3, 4, 5, 6, 7]).unwrap());
        let text = std::fs::read_to_string(text).unwrap();
        let cut = (0..=text.len().min(60_000)).rev().find(|&i| text.is_char_boundary(i)).unwrap();
        let ids = Tokenizer::from_gguf(&g).unwrap().encode(&text[..cut]);
        let at = std::time::Instant::now();
        let v = nll(&mut t, &ids, var("DORY2_CHUNKS", "2").parse().unwrap());
        println!("PPL {:.4}, {:.1} s", v.exp(), at.elapsed().as_secs_f64());
    }

    /// [`delta_product`] against flash-linear-attention's reference
    /// (`tools/gen_dory2_golden.py`).
    #[test]
    fn delta_product_matches_fla() {
        use crate::format::json::Json;
        let Some(p) = golden("dory2/gdp.json") else { return };
        let j = Json::parse(&std::fs::read_to_string(p).unwrap()).unwrap();
        let f = |k: &str| -> Vec<f32> { j.get(k).unwrap().as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect() };
        let (q, key, v, decay, beta, want, end) = (f("q"), f("k"), f("v"), f("decay"), f("beta"), f("out"), f("state"));
        let (n, kd, vd, t) = (3, 8, 8, decay.len());
        let mut state = vec![0f32; kd * vd];
        let mut out = vec![0f32; t * vd];
        // The kernel takes eight columns: the reference's four, twice.
        let twice = |x: &[f32]| x.chunks_exact(vd / 2).flat_map(|c| [c, c].concat()).collect::<Vec<f32>>();
        let (v, want, end) = (twice(&v), twice(&want), twice(&end));
        let keys = |i: usize| (&q[i * kd..][..kd], std::array::from_fn(|j| &key[(i * n + j) * kd..][..kd]));
        let token = |i: usize| Token {
            q: keys(i).0,
            k: keys(i).1,
            dots: dots(keys(i).0, keys(i).1),
            v: std::array::from_fn(|j| &v[(i * n + j) * vd..][..vd]),
            beta: std::array::from_fn(|j| beta[i * n + j]),
            decay: decay[i],
        };
        // In one pass, and a token a pass.
        let one = |s: &mut [f32], o: &mut [f32], from: usize, t: usize| {
            delta_product(s, vd, t, |i| token(from + i), |i, at, x| o[(from + i) * vd + at..][..x.len()].copy_from_slice(x));
        };
        let mut single = (state.clone(), out.clone());
        (0..t).for_each(|i| one(&mut single.0, &mut single.1, i, 1));
        one(&mut state, &mut out, 0, t);
        for (state, out) in [(&state, &out), (&single.0, &single.1)] {
            assert!(out.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-5), "{out:?} against {want:?}");
            assert!(state.iter().zip(&end).all(|(a, b)| (a - b).abs() < 1e-5));
        }
    }

    /// One pass, two passes and a decode after a pass give the same logits, up to
    /// the rounding of the phone's different decode and batch kernels.
    #[test]
    fn dory2_passes_agree() {
        let Some(p) = golden("dory2/Dory2.0-4B-Q4_K_M.gguf") else { return };
        let (c, w, g) = crate::model::gguf::load_loops(&p, 64, Some(2)).unwrap();
        let mut t = Transformer::new(c, w);
        t.set_pool(ThreadPool::new(&[0, 1, 2, 3]).unwrap());
        let ids = Tokenizer::from_gguf(&g).unwrap().encode("The capital of France is Paris. The capital of Germany is");
        let whole = t.forward_batch(&ids, 0).to_vec();
        let best = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();
        assert_eq!(Tokenizer::from_gguf(&g).unwrap().decode(&[best(&whole)]), " Berlin");
        let probs = |l: &[f32]| {
            let max = l[best(l)];
            let e: Vec<f32> = l.iter().map(|v| (v - max).exp()).collect();
            let sum: f32 = e.iter().sum();
            e.into_iter().map(|e| e / sum).collect::<Vec<f32>>()
        };
        // The last three tokens as a second pass, then one by one.
        let cut = ids.len() - 3;
        t.forward_batch(&ids[..cut], 0);
        let split = t.forward_batch(&ids[cut..], cut).to_vec();
        t.forward_batch(&ids[..cut], 0);
        let mut step = Vec::new();
        for (i, &id) in ids.iter().enumerate().skip(cut) {
            step = t.forward(id, i).to_vec();
        }
        for (name, l) in [("split", &split), ("step", &step)] {
            let worst = l.iter().zip(&whole).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            // The share of probability that moved, 0 to 1.
            let moved = probs(l).iter().zip(probs(&whole)).map(|(a, b)| (a - b).abs()).sum::<f32>() / 2.0;
            println!("{name}: {moved} of the probability moved, worst logit difference {worst}");
            assert!(moved < 0.02 && best(l) == best(&whole), "{name}: {moved}");
        }
    }

    /// A model switched to another loop count gives the bits of one loaded
    /// with it, and its own again when switched back.
    #[test]
    fn dory2_switches_loops() {
        let Some(p) = golden("dory2/Dory2.0-4B-Q4_K_M.gguf") else { return };
        let ids = [791, 6864, 315, 9822, 374, 12366];
        let open = |loops| {
            let (c, w, _) = crate::model::gguf::load_loops(&p, 64, Some(loops)).unwrap();
            let mut t = Transformer::new(c, w);
            t.set_pool(ThreadPool::new(&[0, 1, 2, 3]).unwrap());
            t.set_kv_type(KvCache::F16);
            t
        };
        // A prompt, then one token on the state it left.
        let pass = |t: &mut Transformer| {
            let mut l = t.forward_batch(&ids[..5], 0).to_vec();
            l.extend_from_slice(t.forward(ids[5], 5));
            l
        };
        let want = [1, 3].map(|n| pass(&mut open(n)));
        let mut t = open(2);
        let two = pass(&mut t);
        for (n, want) in [(1, &want[0]), (3, &want[1]), (2, &two)] {
            assert!(t.set_loops(n));
            assert_eq!((t.loops(), t.kv_type()), (Some(n), KvCache::F16));
            assert!(pass(&mut t) == *want, "{n} loops");
        }
        assert!(want[0] != two && want[1] != two);
        assert!(!t.set_loops(0) && !t.set_loops(5));
        assert_eq!(t.loops(), Some(2));
    }

    #[test]
    fn dory2_refuses_bad_loop_counts() {
        let Some(p) = golden("dory2/Dory2.0-4B-Q4_K_M.gguf") else { return };
        for n in [0, 5] {
            assert!(crate::model::gguf::load_loops(&p, 64, Some(n)).is_err());
        }
    }
}
