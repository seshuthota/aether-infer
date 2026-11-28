//! The prompt read whole against in chunks (plans/app-api.md): the API's
//! `chat_with_progress` reads a prompt PROMPT_CHUNK tokens at a time so it
//! can report and stop between chunks; this times that against one pass,
//! through `Session::eval` (the same engine prefill), alternated, each
//! from position 0.
//!
//!   cargo run --release --target aarch64-linux-android -p aether-bench --example prompt_chunks -- \
//!       --model /data/local/tmp/aether/LFM3-1.7B-Q4_K_M.gguf --n 2048 --cores 2-7 --chunks 256,512

use aether::sys::affinity;
use aether::{Backend, LoadOptions, Model};
use std::time::Instant;

fn main() {
    let (mut model, mut n, mut cores, mut chunks, mut reps) = (String::new(), 2048, vec![2, 3, 4, 5, 6, 7], vec![256], 3);
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| panic!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => model = v(),
            "--n" => n = v().parse().unwrap(),
            "--cores" => cores = affinity::parse_cpu_list(&v()).unwrap(),
            "--chunks" => chunks = v().split(',').map(|c| c.parse().unwrap()).collect(),
            "--reps" => reps = v().parse().unwrap(),
            other => panic!("unknown flag {other}"),
        }
    }
    let m = Model::load(&model, &LoadOptions { backend: Backend::Cpu { cores: Some(cores) }, context: n + 8, ..Default::default() }).unwrap();
    let text = "The lighthouse keeper counted the ships that passed each night, writing their names in a worn blue book. ";
    let mut ids = Vec::new();
    while ids.len() < n {
        ids.extend(m.tokenize(text));
    }
    ids.truncate(n);
    let mut s = m.session().unwrap();
    let mut run = |chunk: usize| {
        let t = Instant::now();
        let mut at = 0;
        while at < n {
            let end = (at + chunk).min(n);
            std::hint::black_box(s.eval(&ids[at..end], at).unwrap());
            at = end;
        }
        n as f64 / t.elapsed().as_secs_f64()
    };
    run(n); // warm-up
    println!("{model}: {n} tokens; tok/s per rep, whole / chunked alternated");
    for &c in &chunks {
        let (mut whole, mut chunked) = (Vec::new(), Vec::new());
        for r in 0..reps {
            // whole, chunked, chunked, whole, ...
            if r % 2 == 0 {
                whole.push(run(n));
                chunked.push(run(c));
            } else {
                chunked.push(run(c));
                whole.push(run(n));
            }
        }
        let fmt = |v: &[f64]| v.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>().join(" ");
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        println!("  chunk {c}: whole {} | chunked {} | {:+.1} %", fmt(&whole), fmt(&chunked), 100.0 * (mean(&chunked) / mean(&whole) - 1.0));
    }
}
