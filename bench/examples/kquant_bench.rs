//! Quantized decode/prefill GEMV benchmark (plans/kquant-decode.md, K0;
//! plans/one-bit.md, B2): one matmul per distinct (format, shape) found in
//! a K-quant GGUF, using the file's real block bytes, next to the Q4_0
//! file's matrix at the same shape, and optionally a Q1_0 model's.
//!
//!   cargo run --release --target aarch64-linux-android --example kquant_bench -- \
//!       testdata/gguf/LFM3-1.7B-Q4_K_M.gguf --q1_0 hostdata/bonsai/Bonsai-1.7B-Q1_0.gguf
//!
//! Flags (all optional):
//!   --q4_0 FILE   the comparison file (default: the LFM3 QAD-Q4_0 file)
//!   --q1_0 FILE   also time this Q1_0 model's matrices (printed `q1_0`)
//!   --q2_0 FILE   also time this Q2_0 model's matrices (printed `q2_0`)
//!   --shape RxC   also time synthetic Q1_0 and Q2_0 matrices at this shape
//!                 (e.g. 4096x4096), with the same kernel dispatch as a model
//!   --cores LIST  the single-thread arm's cores (default 7)
//!   --pool LIST   the multi-thread arm's cores (default 2-7)
//!   --only NAME   keep cases whose tensor name contains NAME
//!   --iters N     timed runs per case (default: ~4 GB of weights per case)
//!   --max-seq N   config only; the weights are what is measured (default 2048)
//!   --tokens LIST the token counts to time, comma-separated (default 1):
//!                 each token is a deterministic activation, so it is the
//!                 kernel cost of a t-token prompt, not a real prompt
//!   --repack      also time the 4-row interleaved K-quant layout (phone only)
//!   --ab          (aarch64) time the Q1_0 `dot4` and `mmla4` kernels with
//!                 the register sign expansion against the `SIGNS` table,
//!                 on the largest Q1_0 matrix: `ab,tensor,expansion,tokens,threads,...`
//!
//! GB/s = weight bytes / median time (× tokens: the weights are read once
//! per matmul call). ns/256 = median time divided by the number of 256-weight
//! super-blocks (rows × cols / 256 × tokens), so shapes of different sizes
//! compare: it is the time to stream and dot one super-block of one row,
//! with the per-call activation quantization and interleaving included.
//!
//! The ceiling to compare with is a pure read of the same bytes at the same
//! working-set size (`bw_sweep` / `bw_sustained`), and the Q4_0 line at the
//! same shape is the format the engine already decodes at the ceiling.

use aether::bench::bench;
use aether::model::config::Config;
use aether::model::load_any;
use aether::model::transformer::Weights;
use aether::pool::ThreadPool;
use aether::sys::affinity;
use aether::weight::Weight;
use std::collections::{HashMap, HashSet};
use std::hint::black_box;
use std::path::PathBuf;

/// Columns of a matrix, from its llama.cpp tensor name. `None` for the
/// matrices this benchmark does not cover (the f32 depthwise kernel).
fn cols(name: &str, c: &Config) -> Option<usize> {
    Some(match name {
        "ffn_down" => c.hidden_dim,
        "ffn_gate" | "ffn_up" | "attn_q" | "attn_k" | "attn_v" | "attn_output" | "attn_gate" | "shortconv.in_proj" | "shortconv.out_proj" | "token_embd"
        | "output" => c.dim,
        _ => return None,
    })
}

/// Bytes one row of `w` occupies, for a row of `cols` values.
fn per_row_bytes(w: &Weight, cols: usize) -> usize {
    match w {
        Weight::F32(_) => cols * 4,
        Weight::BF16(_) => cols * 2,
        Weight::Q8_0(_) | Weight::Q8_0x4(_) => cols / 32 * 34,
        Weight::Q4_0(_) | Weight::Q4_0x4(_) => cols / 32 * 18,
        Weight::Q5_0(_) | Weight::Q5_0x4(_) => cols / 32 * 22,
        Weight::Q4_K(_) => cols / 256 * 144,
        Weight::Q6_K(_) => cols / 256 * 210,
        // A repacked group is 592 bytes for four rows (148 per row); Q6_K
        // keeps its size (840 for four rows).
        Weight::Q4_Kx4(_) => cols / 256 * 148,
        Weight::Q6_Kx4(_) => cols / 256 * 210,
        Weight::Q1_0(_) | Weight::Q1_0t(_) => cols / 128 * 18,
        Weight::Q2_0(_) | Weight::Q2_0t(_) => cols / 64 * 18,
        Weight::IQ1_S(_) => cols / 256 * 50,
    }
}

fn rows(w: &Weight, cols: usize) -> usize {
    w.bytes() / per_row_bytes(w, cols)
}

/// A matrix of one-bit or two-bit blocks with deterministic bytes: the
/// kernel cost does not depend on which codes are stored, so this is for the
/// same-shape Q1_0 / Q2_0 comparison only.
fn synthetic(rows: usize, cols: usize, q2: bool) -> Weight {
    use aether::quant::{BlockQ1_0, BlockQ2_0, QK1, QK2, f32_to_f16};
    use aether::weight::Store;
    let d = f32_to_f16(0.02);
    let n = rows * cols;
    if q2 {
        let mut b = vec![BlockQ2_0 { d, qs: [0; QK2 / 4] }; n / QK2];
        for (i, w) in b.iter_mut().enumerate() {
            for (j, q) in w.qs.iter_mut().enumerate() {
                *q = (i * 37 + j * 13) as u8;
            }
        }
        Weight::Q2_0(Store::Owned(b))
    } else {
        let mut b = vec![BlockQ1_0 { d, qs: [0; QK1 / 8] }; n / QK1];
        for (i, w) in b.iter_mut().enumerate() {
            for (j, q) in w.qs.iter_mut().enumerate() {
                *q = (i * 37 + j * 13) as u8;
            }
        }
        Weight::Q1_0(Store::Owned(b))
    }
}

struct Case<'a> {
    name: String,
    w: &'a Weight,
    rows: usize,
    cols: usize,
    format: &'static str,
}

#[allow(clippy::too_many_arguments)]
fn add<'a>(out: &mut Vec<Case<'a>>, seen: &mut HashSet<(&'static str, usize, usize)>, c: &Config, name: &str, w: &'a Weight, want: &dyn Fn(&Weight) -> bool) {
    if !want(w) {
        return;
    }
    let Some(cols) = cols(name, c) else { return };
    let rows = rows(w, cols);
    if seen.insert((w.format_name(), rows, cols)) {
        out.push(Case { name: name.to_string(), w, rows, cols, format: w.format_name() });
    }
}

fn cases<'a>(ws: &'a Weights, c: &Config, want: &dyn Fn(&Weight) -> bool) -> Vec<Case<'a>> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    add(&mut out, &mut seen, c, "token_embd", &ws.token_embedding, want);
    if let Some(w) = &ws.classifier {
        add(&mut out, &mut seen, c, "output", w, want);
    }
    for l in &ws.layers {
        for (name, w) in l.matrices() {
            add(&mut out, &mut seen, c, name, w, want);
        }
    }
    out
}

/// One case's median and best GB/s, and ns per 256-weight super-block, for
/// `t` tokens (each a deterministic activation): the weights stream once
/// per matmul call, so GB/s counts `t` reads of them.
fn measure(c: &Case, x: &[f32], out: &mut [f32], pool: Option<&ThreadPool>, iters: Option<usize>, t: usize) -> (f64, f64, f64, f64) {
    let bytes = c.w.bytes() as f64 * t as f64;
    let n = iters.unwrap_or_else(|| ((4e9 / bytes) as usize).clamp(5, 5000));
    let s = bench(3, n, || aether::kernels::linear_batch_on(pool, black_box(out), black_box(x), black_box(c.w), black_box(t)));
    let blocks = (c.rows * c.cols / 256) as f64 * t as f64;
    (s.median / 1e3, bytes / s.median, bytes / s.min, s.median / blocks)
}

/// The A/B arm: the Q1_0 sign expansion built in registers
/// (`dot4`/`mmla4`) against the `SIGNS` table (`_table`), on one matrix.
/// Printed for the phone session so the choice can be made by measurement.
#[cfg(target_arch = "aarch64")]
fn ab(c: &Case, iters: Option<usize>) {
    use aether::kernels::neon_quant;
    use aether::quant::{BlockQ8_0, f16_to_f32};
    let Weight::Q1_0(b) = c.w else { return };
    if !neon_quant::has_dotprod() || !neon_quant::has_i8mm() {
        eprintln!("# --ab: this CPU lacks dotprod or i8mm; skipped");
        return;
    }
    let (nb, nq) = (c.cols / 32, c.cols / 128);
    let x: Vec<f32> = (0..c.cols).map(|j| ((j % 13) as f32 - 6.0) * 0.01).collect();
    let mut xq = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; nb];
    neon_quant::quantize_q8_0(&x, &mut xq);
    let xd: Vec<f32> = xq.iter().map(|b| f16_to_f32(b.d)).collect();
    let bytes = c.w.bytes() as f64;
    let groups = c.rows.div_ceil(4);
    let rows = |g: usize| [0, 1, 2, 3].map(|k| &b[(4 * g + k).min(c.rows - 1) * nq..((4 * g + k).min(c.rows - 1) + 1) * nq]);
    let n = iters.unwrap_or_else(|| ((4e9 / bytes) as usize).clamp(5, 5000));
    // SAFETY: i8mm and dotprod are present (checked above); every row group
    // has nq blocks.
    unsafe {
        let run = |table: bool| {
            let s = bench(3, n, || {
                for g in 0..groups {
                    let v = if table { neon_quant::dot4_q1_0_q8_0_table(rows(g), &xq, &xd) } else { neon_quant::dot4_q1_0_q8_0(rows(g), &xq, &xd) };
                    black_box(v);
                }
            });
            (s.median / 1e3, bytes / s.median)
        };
        for (name, table) in [("registers", false), ("table", true)] {
            let (us, gbps) = run(table);
            println!("ab,{},{name},1,1,{us:.1},{gbps:.2}", c.name);
        }
        // The transposed layout: the same rows, repacked in memory here so
        // one run measures both.
        let bt = aether::quant::repack_q1_0(b);
        let rows_t = |g: usize| {
            [0, 1, 2, 3].map(|k| {
                let r = (4 * g + k).min(c.rows - 1);
                &bt[r * nq..(r + 1) * nq]
            })
        };
        let s = bench(3, n, || {
            for g in 0..groups {
                black_box(neon_quant::dot4_q1_0t_q8_0(rows_t(g), &xq, &xd));
            }
        });
        println!("ab,{},transposed,1,1,{:.1},{:.2}", c.name, s.median / 1e3, bytes / s.median);
        // Eight tokens: two NP-wide `smmla` tiles per four rows.
        let tokens = 8;
        let mut xq8 = Vec::with_capacity(tokens * nb);
        for _ in 0..tokens {
            xq8.extend_from_slice(&xq);
        }
        let xd8: Vec<f32> = xq8.iter().map(|b| f16_to_f32(b.d)).collect();
        let xp = neon_quant::interleave_pairs(None, &xq8, &xd8, tokens);
        let ps = [0, 1, 2, 3].map(|p| &xp[p * nb..(p + 1) * nb]);
        let n8 = (n / tokens).max(1);
        let run = |table: bool| {
            let s = bench(3, n8, || {
                for g in 0..groups {
                    let v = if table { neon_quant::mmla4_q1_0_table::<4>(rows(g), ps) } else { neon_quant::mmla4_q1_0::<4>(rows(g), ps) };
                    black_box(v);
                }
            });
            (s.median / 1e3, bytes * tokens as f64 / s.median)
        };
        for (name, table) in [("registers", false), ("table", true)] {
            let (us, gbps) = run(table);
            println!("ab,{},{name},{tokens},1,{us:.1},{gbps:.2}", c.name);
        }
        let s = bench(3, n8, || {
            for g in 0..groups {
                black_box(neon_quant::mmla4_q1_0t::<4>(rows_t(g), ps));
            }
        });
        println!("ab,{},transposed,{tokens},1,{:.1},{:.2}", c.name, s.median / 1e3, bytes * tokens as f64 / s.median);
    }
}

fn main() {
    let mut model = PathBuf::from("testdata/gguf/LFM3-1.7B-Q4_K_M.gguf");
    let mut q4 = PathBuf::from("testdata/gguf/LFM3-1.7B-QAD-Q4_0.gguf");
    let mut cores = vec![7];
    let mut pool_cores = vec![2, 3, 4, 5, 6, 7];
    let mut only = String::new();
    let mut iters = None;
    let mut max_seq = 2048;
    let mut repack = false;
    let mut positional = true;
    let mut q1: Option<PathBuf> = None;
    let mut q2: Option<PathBuf> = None;
    let mut q1_repack = false;
    let mut tokens = vec![1usize];
    let mut shape: Option<(usize, usize)> = None;
    #[cfg(target_arch = "aarch64")]
    let mut ab_arm = false;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--q4_0" => q4 = PathBuf::from(it.next().expect("--q4_0 FILE")),
            "--q1_0" => q1 = Some(PathBuf::from(it.next().expect("--q1_0 FILE"))),
            "--q2_0" => q2 = Some(PathBuf::from(it.next().expect("--q2_0 FILE"))),
            "--q1-repack" => q1_repack = true,
            "--cores" => cores = affinity::parse_cpu_list(&it.next().expect("--cores LIST")).unwrap(),
            "--pool" => pool_cores = affinity::parse_cpu_list(&it.next().expect("--pool LIST")).unwrap(),
            "--only" => only = it.next().expect("--only NAME"),
            "--iters" => iters = Some(it.next().expect("--iters N").parse().expect("number")),
            "--max-seq" => max_seq = it.next().expect("--max-seq N").parse().expect("number"),
            "--tokens" => tokens = it.next().expect("--tokens LIST").split(',').map(|s| s.parse().expect("token count")).collect(),
            "--shape" => {
                let a = it.next().expect("--shape RxC");
                let (r, c) = a.split_once('x').expect("--shape RxC");
                shape = Some((r.parse().expect("rows"), c.parse().expect("cols")));
            }
            "--ab" => {
                #[cfg(target_arch = "aarch64")]
                {
                    ab_arm = true;
                }
                #[cfg(not(target_arch = "aarch64"))]
                eprintln!("# --ab measures the AArch64 kernels; ignored here");
            }
            "--repack" => repack = true,
            other if positional && !other.starts_with('-') => {
                model = PathBuf::from(other);
                positional = false;
            }
            other => panic!("unknown flag {other}"),
        }
    }

    let (kc, kw) = load_any(&model, max_seq).expect("load the K-quant model");
    let (qc, qw) = load_any(&q4, max_seq).expect("load the Q4_0 model");
    let q1_model = q1.as_ref().map(|p| {
        let (c, w) = load_any(p, max_seq).expect("load the Q1_0 model");
        let w = if q1_repack { w.repack(&c) } else { w };
        (c, w)
    });
    let q2_model = q2.as_ref().map(|p| load_any(p, max_seq).expect("load the Q2_0 model"));
    let k_quants = |w: &Weight| matches!(w.format_name(), "q4_k" | "q6_k");
    let q4_0 = |w: &Weight| w.format_name() == "q4_0";
    let k: Vec<Case> = cases(&kw, &kc, &k_quants).into_iter().filter(|c| c.name.contains(&only)).collect();
    let q: Vec<Case> = cases(&qw, &qc, &q4_0).into_iter().filter(|c| c.name.contains(&only)).collect();
    let q1_cases: Vec<Case> = q1_model
        .as_ref()
        .map(|(mc, mw)| cases(mw, mc, &|w: &Weight| w.format_name() == "q1_0").into_iter().filter(|c| c.name.contains(&only)).collect())
        .unwrap_or_default();
    let q2_cases: Vec<Case> = q2_model
        .as_ref()
        .map(|(mc, mw)| cases(mw, mc, &|w: &Weight| w.format_name() == "q2_0").into_iter().filter(|c| c.name.contains(&only)).collect())
        .unwrap_or_default();
    let q_by_shape: HashMap<(usize, usize), &Case> = q.iter().map(|c| ((c.rows, c.cols), c)).collect();
    // The 4-row interleaved K layout, when the CPU's kernels use it.
    let repacked = (repack && aether::kernels::repack_weights()).then(|| {
        let (rc, rw) = load_any(&model, max_seq).expect("reload for --repack");
        let rw = rw.repack(&rc);
        (rc, rw)
    });
    let kr: Vec<Case> = repacked.as_ref().map(|(rc, rw)| cases(rw, rc, &k_quants).into_iter().filter(|c| c.name.contains(&only)).collect()).unwrap_or_default();
    if repack && kr.is_empty() {
        eprintln!("# --repack: this CPU does not run the 4-row K kernels; skipped");
    }

    println!(
        "# kquant_bench: model {}, q4_0 {}, q1_0 {:?}, q2_0 {:?}, repack {q1_repack}, cores {cores:?}, pool {pool_cores:?}, tokens {tokens:?}",
        model.display(),
        q4.display(),
        q1.as_ref().map(|p| p.display().to_string()),
        q2.as_ref().map(|p| p.display().to_string())
    );
    println!("# file,tensor,format,rows,cols,weight_bytes,threads,tokens,median_us,median_gbps,best_gbps,ns_per_256");
    let print = |file: &str, c: &Case, threads: usize, t: usize, m: (f64, f64, f64, f64)| {
        println!("{file},{},{},{},{},{},{threads},{t},{:.1},{:.2},{:.2},{:.3}", c.name, c.format, c.rows, c.cols, c.w.bytes(), m.0, m.1, m.2, m.3);
    };

    // Single thread, pinned to `cores`: the kernel's own cost.
    affinity::pin_current_thread(&cores).expect("pin the single-thread arm");
    let mut x = vec![0.0f32; 0];
    let mut out = Vec::new();
    let mut q4_printed = HashSet::new();
    for c in &k {
        for &t in &tokens {
            x.resize(c.cols * t, 0.0);
            for (j, v) in x.iter_mut().enumerate() {
                *v = ((j % 13) as f32 - 6.0) * 0.01;
            }
            out.resize(c.rows * t, 0.0);
            let m = measure(c, &x, &mut out, None, iters, t);
            print("kquant", c, 1, t, m);
            if t == 1
                && let Some(q) = q_by_shape.get(&(c.rows, c.cols))
                && q4_printed.insert((c.rows, c.cols))
            {
                let m = measure(q, &x, &mut out, None, iters, 1);
                print("q4_0", q, 1, 1, m);
            }
        }
    }
    for c in &kr {
        for &t in &tokens {
            x.resize(c.cols * t, 0.0);
            for (j, v) in x.iter_mut().enumerate() {
                *v = ((j % 13) as f32 - 6.0) * 0.01;
            }
            out.resize(c.rows * t, 0.0);
            let m = measure(c, &x, &mut out, None, iters, t);
            print("kquant_x4", c, 1, t, m);
        }
    }
    for c in &q1_cases {
        for &t in &tokens {
            x.resize(c.cols * t, 0.0);
            for (j, v) in x.iter_mut().enumerate() {
                *v = ((j % 13) as f32 - 6.0) * 0.01;
            }
            out.resize(c.rows * t, 0.0);
            let m = measure(c, &x, &mut out, None, iters, t);
            print("q1_0", c, 1, t, m);
        }
    }
    for c in &q2_cases {
        for &t in &tokens {
            x.resize(c.cols * t, 0.0);
            for (j, v) in x.iter_mut().enumerate() {
                *v = ((j % 13) as f32 - 6.0) * 0.01;
            }
            out.resize(c.rows * t, 0.0);
            let m = measure(c, &x, &mut out, None, iters, t);
            print("q2_0", c, 1, t, m);
        }
    }
    if let Some((r, c)) = shape {
        for q2 in [false, true] {
            let w = synthetic(r, c, q2);
            let w = if !q2 && aether::kernels::repack_weights() { w.repack(c) } else { w };
            let case = Case { name: "synthetic".into(), w: &w, rows: r, cols: c, format: if q2 { "q2_0" } else { "q1_0" } };
            for &t in &tokens {
                x.resize(c * t, 0.0);
                for (j, v) in x.iter_mut().enumerate() {
                    *v = ((j % 13) as f32 - 6.0) * 0.01;
                }
                out.resize(r * t, 0.0);
                let m = measure(&case, &x, &mut out, None, iters, t);
                print("synthetic", &case, 1, t, m);
            }
        }
    }

    // The pool arm: the caller plus one worker per listed core, as a model
    // runs it (`ThreadPool::new` pins the caller to the first core).
    let pool = ThreadPool::new(&pool_cores).expect("create the thread pool");
    let mut q4_printed = HashSet::new();
    for c in &k {
        for &t in &tokens {
            x.resize(c.cols * t, 0.0);
            for (j, v) in x.iter_mut().enumerate() {
                *v = ((j % 13) as f32 - 6.0) * 0.01;
            }
            out.resize(c.rows * t, 0.0);
            let m = measure(c, &x, &mut out, Some(&pool), iters, t);
            print("kquant", c, pool_cores.len(), t, m);
            if t == 1
                && let Some(q) = q_by_shape.get(&(c.rows, c.cols))
                && q4_printed.insert((c.rows, c.cols))
            {
                let m = measure(q, &x, &mut out, Some(&pool), iters, 1);
                print("q4_0", q, pool_cores.len(), 1, m);
            }
        }
    }
    for c in &kr {
        for &t in &tokens {
            x.resize(c.cols * t, 0.0);
            for (j, v) in x.iter_mut().enumerate() {
                *v = ((j % 13) as f32 - 6.0) * 0.01;
            }
            out.resize(c.rows * t, 0.0);
            let m = measure(c, &x, &mut out, Some(&pool), iters, t);
            print("kquant_x4", c, pool_cores.len(), t, m);
        }
    }
    for c in &q1_cases {
        for &t in &tokens {
            x.resize(c.cols * t, 0.0);
            for (j, v) in x.iter_mut().enumerate() {
                *v = ((j % 13) as f32 - 6.0) * 0.01;
            }
            out.resize(c.rows * t, 0.0);
            let m = measure(c, &x, &mut out, Some(&pool), iters, t);
            print("q1_0", c, pool_cores.len(), t, m);
        }
    }
    for c in &q2_cases {
        for &t in &tokens {
            x.resize(c.cols * t, 0.0);
            for (j, v) in x.iter_mut().enumerate() {
                *v = ((j % 13) as f32 - 6.0) * 0.01;
            }
            out.resize(c.rows * t, 0.0);
            let m = measure(c, &x, &mut out, Some(&pool), iters, t);
            print("q2_0", c, pool_cores.len(), t, m);
        }
    }
    if let Some((r, c)) = shape {
        for q2 in [false, true] {
            let w = synthetic(r, c, q2);
            let w = if !q2 && aether::kernels::repack_weights() { w.repack(c) } else { w };
            let case = Case { name: "synthetic".into(), w: &w, rows: r, cols: c, format: if q2 { "q2_0" } else { "q1_0" } };
            for &t in &tokens {
                x.resize(c * t, 0.0);
                for (j, v) in x.iter_mut().enumerate() {
                    *v = ((j % 13) as f32 - 6.0) * 0.01;
                }
                out.resize(r * t, 0.0);
                let m = measure(&case, &x, &mut out, Some(&pool), iters, t);
                print("synthetic", &case, pool_cores.len(), t, m);
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    if ab_arm {
        if let Some(c) = q1_cases.iter().max_by_key(|c| c.w.bytes()) {
            ab(c, iters);
        } else {
            eprintln!("# --ab needs --q1_0 FILE");
        }
    }
}
