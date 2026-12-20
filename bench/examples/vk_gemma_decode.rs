//! Where a `GemmaGpu` decode token goes (Gemma 4, LFM3; plans/next-six.md
//! T5, P0), at several context depths:
//!
//! - **wall**: `forward` from call to return, in a build without
//!   timestamps (`plain`), the number a user sees;
//! - **GPU**: the decode command buffer's first to last timestamp, read
//!   after *every* token (a profiled build);
//! - **CPU before submit**: the embedding, the per-layer inputs (Gemma 4's
//!   PLE, on the CPU at decode) and the RoPE tables (`debug_token`, which is
//!   `forward`'s CPU part);
//! - **the rest**: wall − GPU − CPU, i.e. submit, the GPU starting, and the
//!   CPU waking on the fence;
//! - the GPU time by kind of stage.
//!
//! Run:
//!
//! ```text
//! cargo run --release --target aarch64-linux-android --features vulkan --example vk_gemma_decode -- \
//!     MODEL.gguf [DEPTHS, default 0,512,2048] [TOKENS, default 32] [spin] [per-head] [unsplit] [dec-f32] [plain]
//! ```
//!
//! `per-head`: decode attention with `attention.comp` per query head
//! (`Options::attn_per_head`); `unsplit`: the Q4_0 decode products one
//! thread a row (`Options::gemv_unsplit`), the A/B of T5's P2 and P1;
//! `dec-f32`: the products on `qx_gemv`'s layout with x in f32 instead of
//! int8 (`Options::decode_f32`, P3);
//! `plain`: the wall time only (no profiled build).
//! Also the A/B switches of plans/gemma4-perf-unlock.md, by name
//! (`Options::set_ab`: `old` for all of them, `ple-cpu`, `q4-f32`, …).
//!
//! The prefix up to each depth goes through the prompt pass; the tokens
//! are arbitrary ids (a step's cost does not depend on them).

use aether::kernels::vulkan::Gpu;
use aether::model::gpu::{GemmaGpu, Options};
use std::path::PathBuf;
use std::time::Instant;

fn fill(m: &mut GemmaGpu, gpu: &Gpu, d: usize) {
    let mut pos = 0;
    while pos < d {
        let n = m.batch.min(d - pos);
        let toks: Vec<usize> = (pos..pos + n).map(|p| 100 + p % 1000).collect();
        m.forward_batch(gpu, &toks, pos).unwrap();
        pos += n;
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(args.next().expect("usage: vk_gemma_decode MODEL.gguf [DEPTHS] [TOKENS] [spin]"));
    let depths: Vec<usize> = args.next().map_or(vec![0, 512, 2048], |v| v.split(',').map(|d| d.parse().unwrap()).collect());
    let n: usize = args.next().map_or(32, |v| v.parse().unwrap());
    let flags: Vec<String> = args.collect();
    let flag = |f: &str| flags.iter().any(|a| a == f);
    let spin = flag("spin");
    let mut opt = Options { attn_per_head: flag("per-head"), gemv_unsplit: flag("unsplit"), decode_f32: flag("dec-f32"), ..Options::default() };
    for f in &flags {
        assert!(opt.set_ab(f) || ["spin", "per-head", "unsplit", "dec-f32", "plain"].contains(&f.as_str()), "unknown flag {f:?}");
    }
    let ctx = depths.iter().max().unwrap() + n + 64;
    let gpu = Gpu::new().unwrap();
    println!(
        "# {} on {} | {n} tokens per depth | fence {} | attention {} | Q4_0 products {} | other products x in {}",
        path.display(),
        gpu.info.name,
        if spin { "polled" } else { "slept on" },
        if opt.attn_per_head { "per query head" } else { "per K/V head where it fits" },
        if opt.gemv_unsplit { "unsplit" } else { "split by rows" },
        if opt.decode_f32 { "f32" } else { "int8 where the GPU has it" }
    );
    println!("depth,wall_ms,tok_s,gpu_ms,cpu_before_ms,rest_ms");

    // Wall time and the CPU's part, without timestamps.
    let mut wall = Vec::new();
    {
        let (config, weights, _) = aether::model::gguf::load(&path, ctx).unwrap();
        let mut m = GemmaGpu::with(&gpu, config, weights, opt).unwrap_or_else(|e| panic!("{e}"));
        m.spin = spin;
        for &d in &depths {
            // Warm up (clocks rise under load), then the prefix.
            for p in 0..16 {
                m.forward(&gpu, 100 + p, p).unwrap();
            }
            fill(&mut m, &gpu, d);
            let t = Instant::now();
            for i in 0..n {
                m.forward(&gpu, 100 + i, d + i).unwrap();
            }
            let w = t.elapsed().as_secs_f64() / n as f64;
            let t = Instant::now();
            for i in 0..n {
                m.debug_token(100 + i, d + i);
            }
            let cpu = t.elapsed().as_secs_f64() / n as f64;
            wall.push((w, cpu));
        }
    }

    if flag("plain") {
        for (&d, (w, cpu)) in depths.iter().zip(&wall) {
            println!("{d},{:.2},{:.1},,{:.2},", w * 1e3, 1.0 / w, cpu * 1e3);
        }
        return;
    }
    // GPU time per token, every token's timestamps.
    let (config, weights, _) = aether::model::gguf::load(&path, ctx).unwrap();
    let mut m = GemmaGpu::with(&gpu, config, weights, Options { profile: true, ..opt }).unwrap_or_else(|e| panic!("{e}"));
    m.spin = spin;
    let mut tables = Vec::new();
    for (k, &d) in depths.iter().enumerate() {
        for p in 0..16 {
            m.forward(&gpu, 100 + p, p).unwrap();
        }
        fill(&mut m, &gpu, d);
        let mut sums: Vec<(&str, f64)> = Vec::new();
        for i in 0..n {
            m.forward(&gpu, 100 + i, d + i).unwrap();
            for (name, t) in m.profile(&gpu).unwrap() {
                match sums.iter_mut().find(|(s, _)| *s == name) {
                    Some(e) => e.1 += t,
                    None => sums.push((name, t)),
                }
            }
        }
        let g = sums.iter().map(|s| s.1).sum::<f64>() / n as f64;
        let (w, cpu) = wall[k];
        println!("{d},{:.2},{:.1},{:.2},{:.2},{:.2}", w * 1e3, 1.0 / w, g * 1e3, cpu * 1e3, (w - g - cpu) * 1e3);
        tables.push((d, g, sums));
    }
    for (d, g, sums) in tables {
        println!("# depth {d}: GPU {:.2} ms per token", g * 1e3);
        for (name, t) in sums {
            println!("#   {name:<24} {:7.3} ms {:5.1} %", t / n as f64 * 1e3, t / n as f64 / g * 100.0);
        }
    }
}
