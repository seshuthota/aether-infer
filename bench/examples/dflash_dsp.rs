//! LFM3 on the DSP with a DFlash2 drafter on the phone's CPU
//! (plans/lfm3-dflash2.md, S5's first step): how many drafts are accepted
//! when the drafter reads the DSP's hidden states, and what each part of a
//! cycle costs. Greedy. The text is compared with the DSP's own plain
//! decode, whose products round differently (HVX, not HMX), so it may part
//! at a near-tie; the logit gap there is printed.
//!
//!   cargo run --release --target aarch64-linux-android --features hexagon -p aether-bench --example dflash_dsp -- TARGET.gguf DRAFTER.gguf [NEW] [PROMPT|all] [CORES, as 0,1,2] [DRAFTS]

use aether::kernels::argmax;
use aether::kernels::hexagon::Dsp;
use aether::model::dflash::{Dflash, DflashState};
use aether::model::dsp::DspModel;
use aether::session::Session;
use aether::weight::Format;
use std::path::Path;
use std::time::Instant;

const SEQ: usize = 512;
const BATCH: usize = 64;
const PROMPTS: [(&str, &str); 5] = [
    (
        "math",
        "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did she sell altogether in April and May?",
    ),
    ("code", "Write a Python function that returns the n-th Fibonacci number iteratively."),
    ("story", "Write a short story about a lighthouse keeper who finds a letter."),
    ("explain", "Explain in two paragraphs why the sky is blue."),
    ("chat", "I slept badly and have a long day ahead. Any advice?"),
];

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// The prompt through the DSP, `push` given every pass's hidden states;
/// the first token.
fn prompt(m: &mut DspModel, dsp: &Dsp, ids: &[usize], mut push: impl FnMut(&[f32])) -> usize {
    let mut next = 0;
    for (i, part) in ids.chunks(BATCH).enumerate() {
        next = argmax(m.prefill_last(dsp, part, i * BATCH).unwrap());
        push(m.features());
    }
    next
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let new: usize = a.get(3).map_or(96, |s| s.parse().unwrap());
    let only = a.get(4).filter(|s| *s != "all");
    let cores: Vec<usize> = a.get(5).map_or("2,3,4,5,6,7", |s| s).split(',').map(|c| c.parse().unwrap()).collect();
    let drafts: usize = a.get(6).map_or(15, |s| s.parse().unwrap());
    // The CPU's copy lends the drafter its embeddings, output head and threads.
    let Session { model: cpu, text, .. } = Session::open(Path::new(&a[1]), None, SEQ, Format::F32, Some(&cores)).unwrap();
    let d = Dflash::load(&a[2], &cpu.config).unwrap_or_else(|e| panic!("{e}"));
    let dsp = Dsp::open(std::env::current_exe().unwrap().parent().unwrap()).unwrap_or_else(|e| panic!("{e}"));
    let (config, weights, _) = aether::model::gguf::load(Path::new(&a[1]), SEQ).unwrap();
    let vocab = config.vocab_size;
    let mut m = DspModel::for_drafting(&dsp, config, weights, 6, BATCH, &d.config.target_layers).unwrap_or_else(|e| panic!("{e}"));
    for (name, ask) in PROMPTS.into_iter().filter(|(n, _)| only.is_none_or(|o| o == n)) {
        let ids = text.encode(&format!("<|startoftext|><|im_start|>user\n{ask}<|im_end|>\n<|im_start|>assistant\n"));
        let n = ids.len();
        assert!(n + new + BATCH <= SEQ, "{name}: {n} prompt tokens and {new} new ones do not fit {SEQ}");

        let mut plain = vec![prompt(&mut m, &dsp, &ids, |_| {})];
        let mut gaps = vec![0.0f32];
        let t = Instant::now();
        while plain.len() < new && !text.is_stop(plain[plain.len() - 1]) {
            let l = m.forward(&dsp, plain[plain.len() - 1], n + plain.len() - 1).unwrap();
            let best = argmax(l);
            gaps.push(l[best] - l.iter().enumerate().filter(|(i, _)| *i != best).fold(f32::MIN, |a, (_, &b)| a.max(b)));
            plain.push(best);
        }
        let plain_ms = ms(t) / (plain.len() - 1).max(1) as f64;

        let mut s = DflashState::new(&d.config, SEQ);
        let mut out = vec![prompt(&mut m, &dsp, &ids, |f| d.push(cpu.pool(), &mut s, f))];
        let (mut accepted, mut draft, mut check, mut push) = (Vec::new(), 0.0, 0.0, 0.0);
        let t = Instant::now();
        while out.len() < new && !text.is_stop(out[out.len() - 1]) {
            let (start, anchor) = (n + out.len() - 1, out[out.len() - 1]);
            let t = Instant::now();
            let path = d.draft(&cpu, &mut s, anchor, drafts);
            draft += ms(t);
            let input: Vec<usize> = std::iter::once(anchor).chain(path.iter().copied()).collect();
            let t = Instant::now();
            let after: Vec<usize> = m.prefill(&dsp, &input, start).unwrap().chunks_exact(vocab).map(argmax).collect();
            check += ms(t);
            let ok = path.iter().zip(&after).take_while(|(a, b)| a == b && !text.is_stop(**a)).count();
            let t = Instant::now();
            d.push(cpu.pool(), &mut s, &m.features()[..(ok + 1) * d.config.target_layers.len() * d.config.dim]);
            push += ms(t);
            m.roll_back(start + ok + 1);
            out.extend_from_slice(&path[..ok]);
            out.push(after[ok]);
            accepted.push(ok);
        }
        let (all, c) = (ms(t), accepted.len().max(1) as f64);
        let same = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
        let end = plain.len().min(out.len());
        println!("{name}: accepted {accepted:?}, mean {:.2}", accepted.iter().sum::<usize>() as f64 / c);
        println!(
            "  a cycle {:.1} ms: draft {:.1}, check {:.1} (and the {} argmaxes), push {:.1}; {:.1} tok/s, plain decode {:.1}",
            all / c,
            draft / c,
            check / c,
            drafts + 1,
            push / c,
            (out.len() - 1) as f64 / all * 1e3,
            1e3 / plain_ms
        );
        let parted = if same < end { format!(", the plain decode's gap there {:.3}", gaps[same]) } else { String::new() };
        println!("  text as plain decode's for {same} of {end}{parted}");
    }
}
