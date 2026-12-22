//! Greedy generation with a DFlash2 drafter on the CPU
//! (plans/lfm3-dflash2.md, S4): the tokens accepted in every pass, and
//! whether the text is plain greedy decoding's. One JSON line a prompt,
//! with the exact prompt text and tokens, to compare with llama.cpp's
//! `--spec-type draft-dflash2` on the same files.
//!
//!   cargo run --release -p aether-bench --example dflash_accept -- TARGET.gguf DRAFTER.gguf [NEW] [PROMPT|all] [CORES, as 0,1,2]
//!
//! Two engines' greedy texts part at the first near-tie, and accepted
//! lengths on different texts say nothing. So with `forced FILE` in place
//! of NEW, each line of FILE holds another engine's run (name, prompt
//! tokens, generated tokens, accepted a pass; tabs between, commas within):
//! its text is fed to the target, a draft is made where each of its passes
//! began, and what this drafter would have had accepted is printed beside
//! what it did, with the logit gap wherever the target prefers another
//! token than the text's.
//!
//!   dflash_accept TARGET.gguf DRAFTER.gguf forced FILE [CORES]

use aether::kernels::argmax;
use aether::model::dflash::{Dflash, DflashState, Features};
use aether::model::transformer::Transformer;
use aether::session::Session;
use aether::weight::Format;
use std::path::Path;

const PROMPTS: [(&str, &str); 4] = [
    (
        "math",
        "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did she sell altogether in April and May?",
    ),
    ("code", "Write a Python function that returns the n-th Fibonacci number iteratively."),
    ("story", "Write a short story about a lighthouse keeper who finds a letter."),
    ("explain", "Explain in two paragraphs why the sky is blue."),
];

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let new: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(128);
    let only = a.get(4).filter(|s| *s != "all");
    let cores: Vec<usize> = a.get(5).map_or("0,1,2,3", |s| s).split(',').map(|c| c.parse().unwrap()).collect();
    let Session { mut model, text, .. } = Session::open(Path::new(&a[1]), None, 512, Format::F32, Some(&cores)).unwrap();
    let d = Dflash::load(&a[2], &model.config).unwrap_or_else(|e| panic!("{e}"));
    let vocab = model.config.vocab_size;
    if a.get(3).is_some_and(|s| s == "forced") {
        return forced(&mut model, &d, &std::fs::read_to_string(&a[4]).unwrap());
    }
    for (name, ask) in PROMPTS.into_iter().filter(|(n, _)| only.is_none_or(|o| o == n)) {
        let t = std::time::Instant::now();
        let prompt = format!("<|startoftext|><|im_start|>user\n{ask}<|im_end|>\n<|im_start|>assistant\n");
        let prompt_ids = text.encode(&prompt);
        let n = prompt_ids.len();

        let mut plain = vec![argmax(model.forward_batch(&prompt_ids, 0))];
        while plain.len() < new && !text.is_stop(plain[plain.len() - 1]) {
            plain.push(argmax(model.forward(plain[plain.len() - 1], n + plain.len() - 1)));
        }

        eprintln!("{name}: {} prompt tokens; plain, {} tokens in {:.1?}", n, plain.len(), t.elapsed());

        let t = std::time::Instant::now();
        let (mut s, mut f) = (DflashState::new(&d.config, 512), Features::new(&d.config));
        f.reset(0, n);
        let mut ids = prompt_ids.clone();
        ids.push(argmax(model.forward_batch_traced(&prompt_ids, 0, &mut f)));
        d.push(model.pool(), &mut s, &f.rows);
        let mut accepted = Vec::new();
        while ids.len() - n < new && !text.is_stop(ids[ids.len() - 1]) {
            let start = ids.len() - 1;
            let path = d.draft(&model, &mut s, ids[start], usize::MAX);
            let input: Vec<usize> = std::iter::once(ids[start]).chain(path.iter().copied()).collect();
            f.reset(start, input.len());
            let after: Vec<usize> = model.forward_batch_logits_traced(&input, start, 0, &mut f).chunks_exact(vocab).map(argmax).collect();
            let ok = path.iter().zip(&after).take_while(|(a, b)| a == b && !text.is_stop(**a)).count();
            model.restore_conv(start + ok);
            d.push(model.pool(), &mut s, &f.rows[..(ok + 1) * f.width()]);
            ids.extend_from_slice(&path[..ok]);
            ids.push(after[ok]);
            accepted.push(ok);
        }
        let got = &ids[n..];
        let same = got.iter().zip(&plain).take_while(|(a, b)| a == b).count();
        eprintln!(
            "{name}: {} tokens in {} passes ({:.1?}), {:.2} accepted a pass; same as plain for {same} of {}",
            got.len(),
            accepted.len(),
            t.elapsed(),
            accepted.iter().sum::<usize>() as f64 / accepted.len() as f64,
            plain.len().min(got.len())
        );
        println!("{{\"name\":{name:?},\"prompt\":{prompt:?},\"prompt_ids\":{prompt_ids:?},\"ids\":{got:?},\"accepted\":{accepted:?}}}");
    }
}

fn forced(model: &mut Transformer, d: &Dflash, runs: &str) {
    let vocab = model.config.vocab_size;
    let list = |s: &str| -> Vec<usize> { s.split(',').map(|t| t.parse().unwrap()).collect() };
    for line in runs.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let (name, prompt, text, theirs) = (f[0], list(f[1]), list(f[2]), list(f[3]));
        let n = prompt.len();
        let ids = [prompt, text].concat();
        let mut feats = Features::new(&d.config);
        feats.reset(0, ids.len() - 1);
        let logits = model.forward_batch_logits_traced(&ids[..ids.len() - 1], 0, n - 1, &mut feats);
        for (i, row) in logits.chunks_exact(vocab).enumerate() {
            let (best, chosen) = (argmax(row), ids[n + i]);
            if best != chosen {
                println!("{name}: token {i} is {chosen}, the target here prefers {best} by {:.3}", row[best] - row[chosen]);
            }
        }
        let mut s = DflashState::new(&d.config, 512);
        let (mut start, mut ours) = (n, Vec::new());
        for &k in &theirs {
            let w = feats.width();
            let have = s.len();
            d.push(model.pool(), &mut s, &feats.rows[have * w..start * w]);
            let path = d.draft(model, &mut s, ids[start], usize::MAX);
            ours.push(path.iter().zip(&ids[start + 1..]).take_while(|(a, b)| a == b).count());
            start += k + 1;
        }
        println!("{name}: ours   {ours:?}\n{name}: theirs {theirs:?}");
    }
}
