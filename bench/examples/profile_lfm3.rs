//! LFM3's GPU decode step, stage by stage (the B7 profile): the stage
//! timestamps `GemmaGpu` writes with `Options::profile`.
//!
//!   cargo run --release --features vulkan --example profile_lfm3 -- \
//!       testdata/gguf/LFM3-1.7B-Q4_K_M.gguf [STEPS] [SEQ_LEN] [POS] [ROWS] [KV]
//!
//! The tokens are arbitrary ids (the decode step's cost does not depend on
//! them); positions start at POS (default 0) in a cache of SEQ_LEN
//! positions (default 256; the positions before POS hold zeros). ROWS > 1:
//! each step is a few-row pass of that many rows (a duplex step's), its
//! times per pass. KV: f32 (default) or f16, the cache's elements.

use aether::kernels::vulkan::Gpu;
use aether::model::gpu::{GemmaGpu, Options};
use std::path::PathBuf;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(args.next().expect("usage: profile_lfm3 MODEL.gguf [STEPS]"));
    let steps: usize = args.next().map_or(16, |v| v.parse().unwrap());
    let seq_len: usize = args.next().map_or(256, |v| v.parse().unwrap());
    let pos0: usize = args.next().map_or(0, |v| v.parse().unwrap());
    let rows: usize = args.next().map_or(1, |v| v.parse().unwrap());
    let kv_f16 = Some(args.next().is_some_and(|v| v == "f16"));
    let (config, weights, _) = aether::model::gguf::load(&path, seq_len).unwrap();
    let gpu = Gpu::new().unwrap();
    let mut m = GemmaGpu::with(&gpu, config, weights, Options { profile: true, kv_f16, ..Options::default() }).unwrap_or_else(|e| panic!("{e}"));
    println!("# {} on {} | {} decode steps of {} rows at {} of {}", path.display(), gpu.info.name, steps, rows, pos0, seq_len);
    // The timestamps hold the last submission only: read them after every
    // step (until 2026-11-25 this read them once, after the last step, and
    // divided one step's time by STEPS).
    let mut profile: Vec<(&str, f64)> = Vec::new();
    let mut wall = std::time::Duration::ZERO;
    for p in 0..steps {
        let t = std::time::Instant::now();
        let stages = if rows == 1 {
            m.forward(&gpu, 100 + p, pos0 + p).unwrap();
            wall += t.elapsed();
            m.profile(&gpu).unwrap()
        } else {
            let ids: Vec<usize> = (0..rows).map(|i| 100 + p + i).collect();
            m.forward_few_with(&gpu, &ids, pos0 + p * rows, &[]).unwrap();
            wall += t.elapsed();
            m.batch_profile.clone()
        };
        for (name, t) in stages {
            match profile.iter_mut().find(|(s, _)| *s == name) {
                Some(e) => e.1 += t,
                None => profile.push((name, t)),
            }
        }
    }
    let total: f64 = profile.iter().map(|&(_, t)| t).sum();
    for (name, t) in profile {
        println!("{name:28} {:9.3} ms/token {:5.1}%", t * 1e3 / steps as f64, 100.0 * t / total);
    }
    println!("{:28} {:9.3} ms/token", "sum", total * 1e3 / steps as f64);
    println!("{:28} {:9.3} ms/token", "wall (forward)", wall.as_secs_f64() * 1e3 / steps as f64);
}
