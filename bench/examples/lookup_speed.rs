//! Prompt lookup against plain decode on the four MTP prompts: the before/after
//! of plans/few-row-decode.md F4, step 2. With `mmla`, `AETHER_FEW=0` restores
//! the smmla check path (the "before" of this branch).
//!
//!   cargo run --release --target aarch64-linux-android -p aether-bench --example lookup_speed -- \
//!       testdata/gguf/gemma-4-E2B-it-Q4_0.gguf [CORES] [mmla]
//!
//! Prints `prompt,mode,tok_per_s,vs_plain` (median of three rounds, a new
//! session each round), then the tokens a pass and peak RSS.

use aether::{GenerateOptions, LoadOptions, Model};

const PROMPTS: [(&str, &str); 4] = [
    ("story", "Once upon a time, in a small village by the sea, there lived a fisherman who"),
    ("code", "fn main() {\n    let numbers = vec![3, 1, 4, 1, 5];\n    let total: i32 = numbers.iter().sum();\n    println!(\"{total}\");\n}"),
    ("explain", "The reason the sky looks blue is that sunlight is scattered by the air. The"),
    ("math", "Let x be the number of apples. If 3x + 7 = 22, then x ="),
];

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn peak_rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1).map(str::to_string)))
        .and_then(|k| k.parse::<f64>().ok())
        .unwrap_or(0.0)
        / 1024.0
}

fn main() -> Result<(), aether::Error> {
    let a: Vec<String> = std::env::args().collect();
    let path = &a[1];
    if a.iter().any(|s| s == "mmla") {
        // SAFETY: before the pool exists, single-threaded here.
        unsafe { std::env::set_var("AETHER_FEW", "0") };
    }
    let cores: Vec<usize> = a.get(2).filter(|c| *c != "mmla").map_or_else(|| (2..8).collect(), |c| aether::sys::affinity::parse_cpu_list(c).unwrap());
    let model = Model::load(path, &LoadOptions { context: 512, ..Default::default() })?;
    println!("# {path} | cores {cores:?}");
    println!("prompt,mode,tok_per_s,vs_plain");
    let mut rss = 0.0f64;
    for (name, prompt) in PROMPTS {
        let mut t = [Vec::new(), Vec::new()];
        let mut look = [(0usize, 0usize), (0usize, 0usize)];
        for _ in 0..3 {
            for (i, lookup) in [0usize, 3].into_iter().enumerate() {
                let mut s = model.session_on(&cores)?;
                let opts = GenerateOptions { temperature: Some(0.0), max_tokens: 128, lookup, ..Default::default() };
                let st = s.generate(prompt, &opts, |_| true)?;
                t[i].push(st.decode_tokens as f64 / st.decode.as_secs_f64());
                look[i] = (st.decode_tokens, st.decode.as_secs_f64().mul_add(1e3, 0.0) as usize);
                rss = rss.max(peak_rss_mb());
            }
        }
        let plain = median(t[0].clone());
        for (i, mode) in ["plain", "lookup"].into_iter().enumerate() {
            let m = median(t[i].clone());
            println!("{name},{mode},{m:.2},{:.3}", m / plain);
        }
        eprintln!("# {name}: lookup {} tokens in {} ms", look[1].0, look[1].1);
    }
    println!("# peak RSS {rss:.0} MB");
    Ok(())
}
