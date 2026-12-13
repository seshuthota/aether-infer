//! What one Gemma 4 E2B matrix costs at `t` = 1..8 rows, over its `t` = 1
//! time: the micro-benchmark of plans/few-row-decode.md, F1. Each weight is
//! loaded once from the model file (or a real layer's matrix), and the same
//! input rows are multiplied by it for every `t`.
//!
//!   cargo run --release --target aarch64-linux-android -p aether-bench --example few_rows -- \
//!       testdata/gguf/gemma-4-E2B-it-Q4_K_M.gguf [CORES]
//!
//! `CORES` is a cpu list (default 2-7); `mmla` as another argument forces the
//! `smmla` path (`AETHER_FEW=0`) for an A/B run. Prints
//! `matrix,rows,cols,layout,t,ms,vs_one`; five timed runs after one warm-up,
//! the median.

use aether::bench::bench;
use aether::kernels::linear_batch_on;
use aether::model::gguf;
use aether::model::transformer::Mixer;
use aether::pool::ThreadPool;
use aether::sys::affinity;
use aether::weight::Weight;
use std::hint::black_box;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = &a[1];
    if a.iter().any(|s| s == "mmla") {
        // SAFETY: set before any thread reads the environment (the pool is
        // made below), and this process is single-threaded here.
        unsafe { std::env::set_var("AETHER_FEW", "0") };
    }
    let cores: Vec<usize> = a.get(2).filter(|c| *c != "mmla").map_or_else(|| (2..8).collect(), |c| affinity::parse_cpu_list(c).unwrap());
    let (config, weights, _) = gguf::load(path, 2048).unwrap_or_else(|e| panic!("{path}: {e}"));
    // As the model does at load (Transformer::new): the four-row layouts the
    // phone's kernels read on this CPU.
    let weights = if aether::kernels::repack_weights() { weights.repack(&config) } else { weights };
    let pool = ThreadPool::new(&cores).unwrap();
    let c = &config;
    let mut mats: Vec<(String, &Weight, usize, usize)> = Vec::new();
    mats.push(("output".into(), &weights.token_embedding, c.vocab_size, c.dim));
    if let Some(w) = &weights.classifier {
        mats.push(("classifier".into(), w, c.vocab_size, c.dim));
    }
    for l in [0usize, 15, 34] {
        let Some(lw) = weights.layers.get(l) else { continue };
        let Mixer::Attention(att) = &lw.mixer else { continue };
        let (qd, kvd, hd) = (c.q_dim(l), c.kv_dim_of(l), c.hidden_of(l));
        mats.push((format!("l{l}.q"), &att.wq, qd, c.dim));
        if let (Some(k), Some(v)) = (&att.wk, &att.wv) {
            mats.push((format!("l{l}.k"), k, kvd, c.dim));
            mats.push((format!("l{l}.v"), v, kvd, c.dim));
        }
        mats.push((format!("l{l}.o"), &att.wo, c.dim, qd));
        mats.push((format!("l{l}.gate"), &lw.w_gate, hd, c.dim));
        mats.push((format!("l{l}.up"), &lw.w_up, hd, c.dim));
        mats.push((format!("l{l}.down"), &lw.w_down, c.dim, hd));
        if let Some(p) = &lw.ple {
            let pd = c.ple_dim;
            mats.push((format!("l{l}.ple_in"), &p.inp_gate, pd, c.dim));
            mats.push((format!("l{l}.ple_proj"), &p.proj, c.dim, pd));
        }
    }
    println!("# {path} | cores {cores:?}");
    println!("matrix,rows,cols,layout,t,ms,vs_one");
    // Fixed pseudo-random inputs (an LCG), like cpu_few's tokens.
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    for (name, w, rows, cols) in mats {
        let x: Vec<f32> = (0..8 * cols).map(|_| rnd()).collect();
        let mut out = vec![0.0f32; 8 * rows];
        let mut one = 0.0f64;
        for t in 1..=8 {
            let st = bench(1, 5, || {
                linear_batch_on(Some(&pool), &mut out[..t * rows], &x[..t * cols], w, t);
                black_box(&out[..t * rows]);
            });
            let ms = st.median / 1e6;
            if t == 1 {
                one = ms;
            }
            println!("{name},{rows},{cols},{},{t},{ms:.4},{:.3}", w.layout(), ms / one);
        }
    }
}
