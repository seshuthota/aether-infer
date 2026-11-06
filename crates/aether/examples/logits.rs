//! The low-level loop: run the prompt with `eval`, look at the logits, pick
//! the next token yourself, and feed it back. What `generate` does inside,
//! open for a server, a binding or an experiment.
//!
//!   cargo run --release --example logits -- MODEL "The capital of France is" [steps]
//!
//! Each step prints the five most likely next tokens with their
//! probabilities, then takes the most likely one (greedy decoding).
use aether::{LoadOptions, Model, Sampler};

fn main() -> Result<(), aether::Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(path), Some(prompt)) = (args.first(), args.get(1)) else {
        eprintln!("usage: logits MODEL \"prompt\" [steps]");
        std::process::exit(2);
    };
    let steps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let mut session = Model::load(path, &LoadOptions { context: 512, ..Default::default() })?.session()?;

    // The prompt in one batched pass: the logits are those after its last
    // token, a score for every token in the vocabulary.
    let ids = session.tokenize(prompt);
    let mut logits = session.eval(&ids, 0)?;
    let mut prev = *ids.last().expect("the prompt has tokens");
    // Temperature 0 is greedy: the sampler takes the largest logit.
    let mut sampler = Sampler::new(0.0, 1.0, 0, 1)?;
    let mut text = Vec::new();

    for pos in ids.len()..ids.len() + steps {
        print_top(&session, prev, &logits, 5)?;
        let next = sampler.sample(&mut logits)? as u32;
        text.extend_from_slice(&session.piece(prev, next)?);
        logits = session.eval(&[next], pos)?;
        prev = next;
    }
    println!("\n{prompt}{}", String::from_utf8_lossy(&text));
    Ok(())
}

/// The `k` most likely tokens after `prev`, with their softmax probability.
fn print_top(session: &aether::Session, prev: u32, logits: &[f32], k: usize) -> Result<(), aether::Error> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|&l| (l - max).exp()).sum();
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    order.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    let top: Vec<String> = order[..k]
        .iter()
        .map(|&t| {
            let p = (logits[t as usize] - max).exp() / sum;
            let piece = session.piece(prev, t).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
            format!("{piece:?} {:.1}%", p * 100.0)
        })
        .collect();
    println!("{}", top.join("  "));
    Ok(())
}
