//! Q1_0 decode on the GPU (`plans/one-bit.md`, B4): the matrix-vector
//! product of the 8B Bonsai model's real Q1_0 matrices on the Adreno against
//! the CPU's NEON kernel, per shape and sustained, and the whole-model
//! decode estimate the gate is decided on.
//!
//!   cargo run --release --target aarch64-linux-android --features vulkan \
//!       --example vk_q1_0 -- hostdata/bonsai/Bonsai-8B-Q1_0.gguf
//!
//! GPU: timestamps around back-to-back `qx_gemv_q8` dispatches (no submit
//! or wait in the time), median of 5 after a warm-up, plus a sustained run
//! of at least `--sustain` seconds (wall time, so throttling counts).
//! CPU: `linear_on` on the transposed layout the model uses, same cores.
//! The GPU's output is checked against the CPU's on the same integer codes;
//! only f32 rounding differs.

use aether::bench::bench;
use aether::kernels::linear_on;
use aether::kernels::vulkan::{Gpu, MatQ};
use aether::model::load_any;
use aether::pool::ThreadPool;
use aether::quant::{BlockQ8_0, f16_to_f32, quantize_q8_0, repack_q1_0};
use aether::weight::Weight;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::PathBuf;

/// The 48-byte activation pieces `qx_gemv_q8.comp` reads, from Q8_0 blocks
/// (so both sides see the same integer codes and f16 d).
fn pieces(blocks: &[BlockQ8_0]) -> Vec<u8> {
    let mut v = vec![0u8; 48 * blocks.len()];
    for (p, b) in blocks.iter().enumerate() {
        let o = &mut v[48 * p..48 * p + 48];
        for (k, &q) in b.qs.iter().enumerate() {
            o[k] = q as u8;
        }
        o[32..36].copy_from_slice(&f16_to_f32(b.d).to_le_bytes());
        let s0: i32 = b.qs[..16].iter().map(|&q| i32::from(q)).sum();
        let s1: i32 = b.qs[16..].iter().map(|&q| i32::from(q)).sum();
        o[36..40].copy_from_slice(&s0.to_le_bytes());
        o[40..44].copy_from_slice(&s1.to_le_bytes());
    }
    v
}

/// The phone's thermal state: SoC, the hottest GPU zone, the board sensor
/// (which the vendor's clock caps follow) and the two core caps.
fn temps() -> String {
    let mut gpu = 0i64;
    let mut board = 0i64;
    let mut soc = 0i64;
    if let Ok(dir) = std::fs::read_dir("/sys/class/thermal") {
        for e in dir.flatten() {
            let p = e.path();
            let Ok(kind) = std::fs::read_to_string(p.join("type")) else { continue };
            let Ok(v) = std::fs::read_to_string(p.join("temp")) else { continue };
            let Ok(t) = v.trim().parse::<i64>() else { continue };
            match kind.trim() {
                "quiet_therm" => board = t,
                "aoss-0" => soc = t,
                k if k.starts_with("gpuss") => gpu = gpu.max(t),
                _ => {}
            }
        }
    }
    let cap = |n: u8| {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{n}/cpufreq/scaling_max_freq")).ok().and_then(|v| v.trim().parse::<i64>().ok()).unwrap_or(0)
    };
    format!(
        "soc {:.1} C, gpu {:.1} C, board {:.1} C, caps {:.2}/{:.2} GHz",
        soc as f64 / 1000.0,
        gpu as f64 / 1000.0,
        board as f64 / 1000.0,
        cap(2) as f64 / 1e6,
        cap(6) as f64 / 1e6
    )
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    a.iter().zip(b).fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs())) / scale.max(1e-30)
}

fn main() {
    let mut path = PathBuf::from("hostdata/bonsai/Bonsai-8B-Q1_0.gguf");
    let mut pool_cores = vec![2, 3, 4, 5, 6, 7];
    let mut sustain = 30.0f64;
    let mut only = String::new();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--cores" => pool_cores = aether::sys::affinity::parse_cpu_list(&it.next().expect("--cores LIST")).unwrap(),
            "--sustain" => sustain = it.next().expect("--sustain SECONDS").parse().unwrap(),
            "--only" => only = it.next().expect("--only SHAPE"),
            other if !other.starts_with('-') => path = PathBuf::from(other),
            other => panic!("unknown flag {other}"),
        }
    }
    let gpu = Gpu::new().unwrap_or_else(|e| panic!("{e}"));
    let i = &gpu.info;
    println!("# {} | Vulkan {}.{}.{} | driver {:#x}", i.name, i.api_version.0, i.api_version.1, i.api_version.2, i.driver_version);
    println!("# subgroup {} {:?} | int8 dot {} | extensions: {}", i.subgroup_size, i.subgroup_ops, i.int_dot, i.extensions.join(" "));
    let pool = ThreadPool::new(&pool_cores).unwrap();

    let (c, ws) = load_any(&path, 2048).expect("load the Q1_0 model");
    // One matrix per distinct shape, and how many the model has of it.
    let mut seen: BTreeMap<(usize, usize), (&'static str, usize)> = BTreeMap::new();
    for l in &ws.layers {
        for (name, w) in l.matrices() {
            let cols = match name {
                "ffn_down" => c.hidden_dim,
                "attn_q" | "attn_k" | "attn_v" | "attn_output" | "ffn_gate" | "ffn_up" => c.dim,
                _ => continue,
            };
            let rows = w.bytes() / (cols / 128 * 18);
            seen.entry((rows, cols)).or_insert((name, 0)).1 += 1;
        }
    }
    if ws.classifier.is_some() {
        seen.entry((c.vocab_size, c.dim)).or_insert(("output", 0)).1 += 1;
    }
    let cases: Vec<_> = seen.into_iter().collect();
    // One representative matrix of each shape (they all share the format).
    let find = |name: &str| -> &Weight {
        if name == "output" {
            return ws.classifier.as_ref().unwrap_or(&ws.token_embedding);
        }
        ws.layers.iter().find_map(|l| l.matrices().into_iter().find(|(n, _)| *n == name).map(|(_, w)| w)).expect("a matrix of every counted shape")
    };
    println!("# model {}: {} layers, dim {}, ffn {}, vocab {}; {} shapes", path.display(), c.n_layers, c.dim, c.hidden_dim, c.vocab_size, cases.len());
    println!("shape,rows,cols,count,bytes,cpu_us,cpu_gbps,gpu_us,gpu_gbps,gpu_quant_us,gpu_quant_gbps,cpu_rel");
    let mut total_us = 0.0f64;
    let mut total_bytes = 0u64;
    for ((rows, cols), (name, count)) in cases {
        if !only.is_empty() && name != only {
            continue;
        }
        let w = find(name);
        let Weight::Q1_0(blocks) = w else { panic!("{name} is {}", w.format_name()) };
        let bytes = w.bytes() as f64;
        let x: Vec<f32> = (0..cols).map(|j| ((j * 7 % 13) as f32 - 6.0) * 0.01).collect();

        // CPU: the transposed layout the model's CPU path uses.
        let wt = Weight::Q1_0t(repack_q1_0(blocks));
        let mut out = vec![0.0f32; rows];
        let iters = ((1.5e9 / bytes) as usize).clamp(3, 2000);
        let s = bench(3, iters, || linear_on(Some(&pool), black_box(&mut out), black_box(&x), black_box(&wt)));
        let cpu_us = s.median / 1e3;

        // GPU: the same matrix, activations quantized once on the GPU for
        // the timed GEMV (a model quantizes once per layer input).
        let m = MatQ::new(&gpu, w, rows).unwrap();
        let nb = cols / 32;
        let mut xb = gpu.buffer(cols * 4).unwrap();
        xb.as_mut_slice::<f32>().copy_from_slice(&x);
        let mut xq = gpu.buffer(nb * 48).unwrap();
        let gq = gpu.quant_x_kernel(false).unwrap();
        gpu.quant_x(&gq, &xb, nb, 1, &xq, 1).unwrap();
        let k = gpu.qx_gemv_q8_kernel(41, false, 1).unwrap();
        let outg = gpu.buffer(rows * 4).unwrap();

        // Correctness: the CPU's own Q8_0 blocks, so both sides have the
        // same integer codes and d; the integer sums must agree exactly.
        let mut blocks8 = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; nb];
        quantize_q8_0(&x, &mut blocks8);
        xq.as_mut_slice::<u8>().copy_from_slice(&pieces(&blocks8));
        gpu.qx_gemv_q8(&k, &m, &xq, 1, &outg, 1).unwrap();
        let g: &[f32] = &outg.as_slice::<f32>()[..rows];
        let err = rel(g, &out);

        // Back to the GPU's own f32-d quantization for the timings.
        gpu.quant_x(&gq, &xb, nb, 1, &xq, 1).unwrap();
        let reps = ((3e7 / (bytes / 20e9 * 1e9)) as u32).clamp(3, 200);
        let mut warm = 0.0;
        while warm < 0.3 {
            warm += gpu.qx_gemv_q8(&k, &m, &xq, 1, &outg, reps).unwrap();
        }
        let mut t: Vec<f64> = (0..5).map(|_| gpu.qx_gemv_q8(&k, &m, &xq, 1, &outg, reps).unwrap() / reps as f64).collect();
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let gpu_us = t[2] * 1e6;
        // Quantize + GEMV, as a layer actually runs it: the median quant
        // over the GEMV's reps, added to its per-token time.
        let mut q: Vec<f64> = (0..5).map(|_| gpu.quant_x(&gq, &xb, nb, 1, &xq, reps).unwrap() / reps as f64).collect();
        q.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let quant_us = gpu_us + q[2] * 1e6;

        println!(
            "{name},{rows},{cols},{count},{},{cpu_us:.1},{:.2},{gpu_us:.1},{:.2},{quant_us:.1},{:.2},{err:.1e}",
            w.bytes(),
            bytes / cpu_us / 1e3,
            bytes / gpu_us / 1e3,
            bytes / quant_us / 1e3,
        );
        total_us += gpu_us * count as f64;
        total_bytes += w.bytes() as u64 * count as u64;

        // Sustained: the same dispatch until `sustain` seconds of wall time
        // have passed, so the governor and the thermal cap both count.
        let block = ((2e7 / (bytes / 20e9 * 1e9)) as u32).clamp(3, 100);
        let before = temps();
        let t0 = std::time::Instant::now();
        let mut calls = 0u64;
        while t0.elapsed().as_secs_f64() < sustain {
            gpu.qx_gemv_q8(&k, &m, &xq, 1, &outg, block).unwrap();
            calls += u64::from(block);
        }
        let secs = t0.elapsed().as_secs_f64();
        eprintln!(
            "#   {name} {rows}x{cols} sustained: {:.2} GB/s over {secs:.1} s ({} dispatches); {before} -> {}",
            bytes * calls as f64 / secs / 1e9,
            calls,
            temps()
        );
    }
    let est = 1.0 / (total_us / 1e6);
    println!("# matrix-only: {total_bytes} bytes, {:.2} ms, {est:.2} tok/s ({:.1} GB/s)", total_us / 1e3, total_bytes as f64 / total_us / 1e3);
}
