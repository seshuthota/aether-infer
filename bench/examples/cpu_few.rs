//! What a few-token pass (`forward_batch_logits`, prompt lookup's check of
//! its drafts, and the MTP head's check pass) costs on the CPU against one
//! decode step, at position 256 and 1024: the wall time of the call, and the
//! ratio to one `forward` (`C(n)` in plans/gemma4-mtp.md, M0).
//!
//!   cargo run --release --target aarch64-linux-android --example cpu_few -- \
//!       testdata/gguf/gemma-4-E2B-it-Q4_K_M.gguf [CORES] [profile] [mmla]
//!
//! `CORES` is a cpu list (default 2-7). Sizes 1 (one `forward`), 2, 3, 4, 5,
//! 8, 9, 12 and 16, alternated over three rounds; the median of the three is
//! printed. `mmla` forces the `smmla` path (`AETHER_FEW=0`), for the switch
//! point of plans/few-row-decode.md F3.
//! The cache is filled to the position once with single steps; every pass
//! then rewrites the same rows, so each is measured at the same position.
//! `profile` runs the last round with the pool profiler on and prints its
//! report for each pass (it sets `AETHER_POOL_PROFILE=1` itself).

use aether::model::Transformer;
use aether::model::gguf;
use aether::pool::ThreadPool;
use aether::sys::affinity;
use std::time::Instant;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = &a[1];
    let profile = a.iter().any(|s| s == "profile");
    let mmla = a.iter().any(|s| s == "mmla");
    if profile || mmla {
        // SAFETY: set before any thread reads the environment (the pool is
        // made below), and this process is single-threaded here.
        unsafe {
            if profile {
                std::env::set_var("AETHER_POOL_PROFILE", "1");
            }
            if mmla {
                std::env::set_var("AETHER_FEW", "0");
            }
        }
    }
    let cores: Vec<usize> = a.get(2).filter(|c| *c != "profile" && *c != "mmla").map_or_else(|| (2..8).collect(), |c| affinity::parse_cpu_list(c).unwrap());
    let seq = 2048;
    let (config, weights, _) = gguf::load(path, seq).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut m = Transformer::new(config, weights);
    m.set_pool(ThreadPool::new(&cores).unwrap());
    let vocab = m.config.vocab_size;
    // Fixed pseudo-random token ids (an LCG), away from special tokens.
    let tokens: Vec<usize> = (0..seq as u64).map(|i| 100 + ((i * 2654435761 + 12345) % (vocab as u64 - 200)) as usize).collect();
    println!("# {path} | cores {cores:?} | vocab {vocab} | seq {seq}");
    println!("pos,tokens,ms,vs_one");
    for &pos in &[256usize, 1024] {
        for p in 0..pos {
            std::hint::black_box(m.forward(tokens[p], p));
        }
        let sizes = [1usize, 2, 3, 4, 5, 8, 9, 12, 16];
        // Warm up every size once, then three rounds, sizes alternating.
        for &n in &sizes {
            pass(&mut m, &tokens, pos, n);
        }
        let mut times = vec![Vec::new(); sizes.len()];
        for round in 0..3 {
            for (i, &n) in sizes.iter().enumerate() {
                let prof = profile && round == 2;
                if prof {
                    aether::pool::profile::start();
                }
                times[i].push(pass(&mut m, &tokens, pos, n));
                if prof {
                    aether::pool::profile::report(&format!("pos {pos} n {n}"), n);
                }
            }
        }
        let one = median(times[0].clone());
        for (i, &n) in sizes.iter().enumerate() {
            let ms = median(times[i].clone());
            println!("{pos},{n},{ms:.3},{:.3}", ms / one);
        }
    }
}

/// One timed pass of `n` tokens at `pos`: a single `forward` for 1, the
/// batched pass with every row's logits wanted otherwise.
fn pass(m: &mut Transformer, tokens: &[usize], pos: usize, n: usize) -> f64 {
    let t = Instant::now();
    if n == 1 {
        std::hint::black_box(m.forward(tokens[pos], pos));
    } else {
        std::hint::black_box(m.forward_batch_logits(&tokens[pos..pos + n], pos, 0));
    }
    t.elapsed().as_secs_f64() * 1e3
}
