//! What a draft tree would have accepted (plans/lfm3-dflash2.md, before
//! S6), without checking trees: the target's text is made first, greedy or
//! sampled, and a tree is right as far as it holds that text. For a tree
//! fixed before the target samples, "sample, then look for the token among
//! the children" keeps the target's distribution, so this is the sampled
//! case's acceptance too. LFM3 on the DSP, the drafter on the CPU.
//!
//!   dflash_tree TARGET.gguf DRAFTER.gguf PROMPT NEW TEMPERATURE SEED [CORES]
//!   dflash_tree TARGET.gguf DRAFTER.gguf time
//!
//! A line of JSON: for every position of the text but the last 15, the
//! tree's node (from 0, best first) that holds the next token, the one
//! after it and so on (`ranks`; a tree of `n` nodes accepts the leading
//! ones below `n`), and what the chain accepts there (`chain`).
//! TEMPERATURE 0 is greedy; else also LFM3's top-k 50 and repeat penalty
//! 1.1 (over the last 64 tokens). `time` prints the check pass by size.

use aether::kernels::hexagon::Dsp;
use aether::model::dflash::{Dflash, DflashState};
use aether::model::dsp::DspModel;
use aether::model::sampler::{Penalties, Sampler};
use aether::session::Session;
use aether::weight::Format;
use std::path::Path;
use std::time::Instant;

const SEQ: usize = 512;
const BATCH: usize = 64;
const NODES: usize = 95;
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let cores: Vec<usize> = a.get(7).map_or("2,3,4,5,6,7", |s| s).split(',').map(|c| c.parse().unwrap()).collect();
    let Session { model: cpu, text, .. } = Session::open(Path::new(&a[1]), None, SEQ, Format::F32, Some(&cores)).unwrap();
    let d = Dflash::load(&a[2], &cpu.config).unwrap_or_else(|e| panic!("{e}"));
    let dsp = Dsp::open(std::env::current_exe().unwrap().parent().unwrap()).unwrap_or_else(|e| panic!("{e}"));
    let (config, weights, _) = aether::model::gguf::load(Path::new(&a[1]), SEQ).unwrap();
    let vocab = config.vocab_size;
    let mut m = DspModel::for_drafting(&dsp, config, weights, 6, BATCH, &d.config.target_layers).unwrap_or_else(|e| panic!("{e}"));
    if a[3] == "time" {
        let tokens: Vec<usize> = (0..200).map(|i| (i * 7919 + 13) % 60000).collect();
        for n in [8, 16, 24, 32, 35, 40, 48, 56, 64] {
            m.prefill(&dsp, &tokens[..64], 0).unwrap();
            let (mut dsp_ms, mut all_ms) = (Vec::new(), Vec::new());
            for _ in 0..7 {
                let t = Instant::now();
                let best: usize = m.prefill(&dsp, &tokens[64..64 + n], 64).unwrap().chunks_exact(vocab).map(aether::kernels::argmax).sum();
                std::hint::black_box(best);
                all_ms.push(t.elapsed().as_secs_f64() * 1e3);
                dsp_ms.push(m.last_us as f64 / 1e3);
                m.roll_back(64);
            }
            all_ms.sort_by(f64::total_cmp);
            dsp_ms.sort_by(f64::total_cmp);
            println!("{n} tokens at 64: {:.1} ms on the DSP, {:.1} with the call and the argmaxes", dsp_ms[3], all_ms[3]);
        }
        return;
    }
    let (name, ask) = PROMPTS.into_iter().find(|(n, _)| *n == a[3]).expect("a prompt's name");
    let (new, temperature, seed): (usize, f32, u64) = (a[4].parse().unwrap(), a[5].parse().unwrap(), a[6].parse().unwrap());
    let mut ids = text.encode(&format!("<|startoftext|><|im_start|>user\n{ask}<|im_end|>\n<|im_start|>assistant\n"));
    let n = ids.len();
    assert!(n + new < SEQ);
    let mut sampler = Sampler::new(temperature, 0.0, if temperature > 0.0 { 50 } else { 0 }, seed).unwrap();
    if temperature > 0.0 {
        sampler.set_penalties(Penalties { last_n: 64, repeat: 1.1, ..Penalties::default() }).unwrap();
    }
    ids.iter().for_each(|&t| sampler.accept(t));

    // The text by plain decode.
    let mut logits = Vec::new();
    for (i, part) in ids.chunks(BATCH).enumerate() {
        logits = m.prefill_last(&dsp, part, i * BATCH).unwrap().to_vec();
    }
    loop {
        let t = sampler.sample(&mut logits).unwrap();
        sampler.accept(t);
        ids.push(t);
        if ids.len() == n + new || text.is_stop(t) {
            break;
        }
        logits.clear();
        logits.extend_from_slice(m.forward(&dsp, t, ids.len() - 1).unwrap());
    }

    // Its hidden states, by the passes a check would run.
    let mut feats: Vec<f32> = Vec::new();
    for (i, part) in ids[..ids.len() - 1].chunks(BATCH).enumerate() {
        m.prefill_last(&dsp, part, i * BATCH).unwrap();
        feats.extend_from_slice(m.features());
    }
    let w = d.config.target_layers.len() * d.config.dim;
    let mut s = DflashState::new(&d.config, SEQ);
    d.push(cpu.pool(), &mut s, &feats[..n * w]);
    let (mut ranks, mut chain) = (Vec::new(), Vec::new());
    for p in n..ids.len().saturating_sub(15) {
        let next = &ids[p + 1..(p + 16).min(ids.len())];
        let lat = d.block(&cpu, &mut s, ids[p], usize::MAX);
        let tree = d.tree(&lat, ids[p], NODES);
        let (mut at, mut found) = (None, Vec::new());
        for &t in next {
            let Some(i) = tree.iter().position(|x| x.parent == at && x.token == t) else { break };
            found.push(i);
            at = Some(i);
        }
        ranks.push(found);
        let path = d.draft(&cpu, &mut s, ids[p], usize::MAX);
        chain.push(path.iter().zip(next).take_while(|(a, b)| a == b).count());
        d.push(cpu.pool(), &mut s, &feats[p * w..(p + 1) * w]);
    }
    println!("{{\"name\":{name:?},\"temperature\":{temperature},\"seed\":{seed},\"tokens\":{},\"ranks\":{ranks:?},\"chain\":{chain:?}}}", ids.len() - n);
}
