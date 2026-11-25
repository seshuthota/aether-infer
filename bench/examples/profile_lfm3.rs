//! LFM3's GPU decode step, stage by stage (the B7 profile): the stage
//! timestamps `GemmaGpu` writes with `Options::profile`.
//!
//!   cargo run --release --features vulkan --example profile_lfm3 -- \
//!       testdata/gguf/LFM3-1.7B-Q4_K_M.gguf [STEPS]
//!
//! The tokens are arbitrary ids (the decode step's cost does not depend on
//! them); positions start at 0.

use aether::kernels::vulkan::Gpu;
use aether::model::gpu::{GemmaGpu, Options};
use std::path::PathBuf;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(args.next().expect("usage: profile_lfm3 MODEL.gguf [STEPS]"));
    let steps: usize = args.next().map_or(16, |v| v.parse().unwrap());
    let (config, weights, _) = aether::model::gguf::load(&path, 256).unwrap();
    let gpu = Gpu::new().unwrap();
    let mut m = GemmaGpu::with(&gpu, config, weights, Options { profile: true, ..Options::default() }).unwrap_or_else(|e| panic!("{e}"));
    println!("# {} on {} | {} decode steps", path.display(), gpu.info.name, steps);
    // The timestamps hold the last submission only: read them after every
    // step (until 2026-11-25 this read them once, after the last step, and
    // divided one step's time by STEPS).
    let mut profile: Vec<(&str, f64)> = Vec::new();
    for p in 0..steps {
        m.forward(&gpu, 100 + p, p).unwrap();
        for (name, t) in m.profile(&gpu).unwrap() {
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
}
