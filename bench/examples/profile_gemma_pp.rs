//! Gemma 4's (or LFM3's) GPU prompt pass, split into the CPU's share and
//! the GPU's stages: the wall time of `GemmaGpu::forward_batch` against the
//! sum of its stage timestamps (`Options::profile`).
//!
//!   cargo run --release --features vulkan --example profile_gemma_pp -- \
//!       gemma-4-E2B-it-Q4_0.gguf [PROMPT_TOKENS] [f32]
//!
//! The tokens are arbitrary ids; positions start at 0. The batch is the
//! model's own (`GemmaGpu::batch`). `f32` keeps the f32 products
//! (`qx_gemm`) instead of the int8 ones, for the A/B.

use aether::kernels::vulkan::Gpu;
use aether::model::gpu::{GemmaGpu, Options};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(args.next().expect("usage: profile_gemma_pp MODEL.gguf [PROMPT_TOKENS]"));
    let n: usize = args.next().map_or(512, |v| v.parse().unwrap());
    let f32_gemm = args.next().as_deref() == Some("f32");
    let (config, weights, _) = aether::model::gguf::load(&path, n.max(256)).unwrap();
    let gpu = Gpu::new().unwrap();
    let mut m = GemmaGpu::with(&gpu, config, weights, Options { profile: true, f32_gemm, ..Options::default() }).unwrap_or_else(|e| panic!("{e}"));
    let b = m.batch;
    let ids: Vec<usize> = (0..n).map(|i| 100 + (i * 37) % 5000).collect();
    // One untimed batch first: shader and buffer warm-up.
    m.forward_batch(&gpu, &ids[..b.min(n)], 0).unwrap();
    let mut profile: Vec<(&'static str, f64)> = Vec::new();
    let t0 = Instant::now();
    for (i, part) in ids.chunks(b).enumerate() {
        m.forward_batch(&gpu, part, i * b).unwrap();
        for &(name, t) in &m.batch_profile {
            match profile.iter_mut().find(|(k, _)| *k == name) {
                Some(e) => e.1 += t,
                None => profile.push((name, t)),
            }
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let gpu_sum: f64 = profile.iter().map(|&(_, t)| t).sum();
    println!(
        "# {} on {} | {n} tokens, batch {b}, {} products | {:.1} tok/s",
        path.display(),
        gpu.info.name,
        if f32_gemm {
            "f32"
        } else if gpu.info.int_dot {
            "int8"
        } else {
            "f32 (no int8 dot product)"
        },
        n as f64 / wall
    );
    profile.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (name, t) in &profile {
        println!("{name:28} {:9.1} ms {:5.1}% of wall", t * 1e3, 100.0 * t / wall);
    }
    println!("{:28} {:9.1} ms {:5.1}% of wall", "GPU stages, sum", gpu_sum * 1e3, 100.0 * gpu_sum / wall);
    println!("{:28} {:9.1} ms {:5.1}% of wall", "rest (CPU, submits, waits)", (wall - gpu_sum) * 1e3, 100.0 * (wall - gpu_sum) / wall);
    println!("{:28} {:9.1} ms", "wall", wall * 1e3);
}
