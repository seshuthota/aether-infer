//! LFM3 on the DSP with a DFlash2 drafter on the DSP too, or on the phone's
//! CPU (plans/lfm3-dflash2.md, S5): how many drafts are accepted when the
//! drafter reads the DSP's hidden states, and what each part of a cycle
//! costs. On the DSP a draft also takes the context of the check before it
//! (`push` is then only a prompt's), and its stages are printed. Greedy. The text is compared with the DSP's own plain
//! decode, whose products round differently (HVX, not HMX), so it may part
//! at a near-tie; the logit gap there is printed.
//!
//! SUSTAIN=cpu|dsp|draft:SECONDS instead generates prose for that long, plain
//! on the CPU, plain on the DSP or with drafts, for energy per token (the
//! battery's charge counter is read outside, over minutes).
//!
//!   cargo run --release --target aarch64-linux-android --features hexagon -p aether-bench --example dflash_dsp -- TARGET.gguf DRAFTER.gguf [NEW] [PROMPT|all] [CORES, as 0,1,2] [DRAFTS] [npu|cpu] [HEAD: q6 or q4, and rows, as q4:65536]

use aether::kernels::argmax;
use aether::kernels::hexagon::Dsp;
use aether::model::dflash::{Dflash, DflashState};
use aether::model::dsp::{DRAFT_STAGES, DspDrafter, DspModel, Head};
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

fn wrap(ask: &str) -> String {
    format!("<|startoftext|><|im_start|>user\n{ask}<|im_end|>\n<|im_start|>assistant\n")
}

/// The prompt through the DSP, `push` given every pass's hidden states;
/// the first token.
fn prompt(m: &mut DspModel, dsp: &Dsp, ids: &[usize], mut push: impl FnMut(&DspModel, usize)) -> usize {
    let mut next = 0;
    for (i, part) in ids.chunks(BATCH).enumerate() {
        next = argmax(m.prefill_last(dsp, part, i * BATCH).unwrap());
        push(m, part.len());
    }
    next
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let new: usize = a.get(3).map_or(96, |s| s.parse().unwrap());
    let only = a.get(4).filter(|s| *s != "all");
    let cores: Vec<usize> = a.get(5).map_or("2,3,4,5,6,7", |s| s).split(',').map(|c| c.parse().unwrap()).collect();
    let drafts: usize = a.get(6).map_or(15, |s| s.parse().unwrap());
    let npu = a.get(7).is_none_or(|s| s == "npu");
    // The CPU's copy lends the drafter its embeddings, output head and threads.
    let Session { model: cpu, text, .. } = Session::open(Path::new(&a[1]), None, SEQ, Format::F32, Some(&cores)).unwrap();
    let d = Dflash::load(&a[2], &cpu.config).unwrap_or_else(|e| panic!("{e}"));
    let dsp = Dsp::open(std::env::current_exe().unwrap().parent().unwrap()).unwrap_or_else(|e| panic!("{e}"));
    let (config, weights, _) = aether::model::gguf::load(Path::new(&a[1]), SEQ).unwrap();
    let sustain = std::env::var("SUSTAIN").ok();
    let mut cpu = cpu;
    let mut m = DspModel::for_drafting(&dsp, config, weights, 6, BATCH, &d.config.target_layers).unwrap_or_else(|e| panic!("{e}"));
    let head = match a.get(8).map_or("q6", |s| s).split_once(':').unwrap_or((a.get(8).map_or("q6", |s| s), "128000")) {
        ("q4", rows) => Head::Q4_0(rows.parse().unwrap()),
        (_, rows) => Head::Target(rows.parse().unwrap()),
    };
    let mut on_dsp = npu.then(|| DspDrafter::new(&dsp, Dflash::load(&a[2], &cpu.config).unwrap(), &m, 6, head).unwrap_or_else(|e| panic!("{e}")));
    if let Some((mode, secs)) = sustain.as_deref().and_then(|s| s.split_once(':')) {
        let secs: f64 = secs.parse().unwrap();
        let prompts: Vec<Vec<usize>> = PROMPTS[2..].iter().map(|(_, ask)| text.encode(&wrap(ask))).collect();
        let epoch = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
        println!("start {}", epoch());
        let (t, mut total, mut cycles) = (Instant::now(), 0, 0);
        for ids in prompts.iter().cycle() {
            if ms(t) / 1e3 > secs {
                break;
            }
            let n = ids.len();
            let (mut made, mut last) = (1, 0);
            if mode == "cpu" {
                last = argmax(cpu.forward_batch(ids, 0));
            } else {
                on_dsp.as_mut().unwrap().truncate(0);
                for (i, part) in ids.chunks(BATCH).enumerate() {
                    last = argmax(m.prefill_last(&dsp, part, i * BATCH).unwrap());
                    if mode == "draft" {
                        on_dsp.as_mut().unwrap().push(&dsp, &m, part.len()).unwrap();
                    }
                }
            }
            let mut kept = 0;
            while made < new && !text.is_stop(last) {
                let at = n + made - 1;
                match mode {
                    "cpu" => last = argmax(cpu.forward(last, at)),
                    "dsp" => {
                        m.forward(&dsp, last, at).unwrap();
                        last = m.greedy();
                    }
                    _ => {
                        let path = on_dsp.as_mut().unwrap().draft(&dsp, &m, kept, last, drafts).unwrap();
                        let input: Vec<usize> = std::iter::once(last).chain(path.iter().copied()).collect();
                        let after = m.check(&dsp, &input, at).unwrap();
                        let ok = path.iter().zip(after).take_while(|(a, b)| **a == **b as usize && !text.is_stop(**a)).count();
                        last = after[ok] as usize;
                        kept = ok + 1;
                        m.roll_back(at + kept);
                        made += ok;
                        cycles += 1;
                    }
                }
                made += 1;
            }
            total += made;
        }
        let secs = ms(t) / 1e3;
        println!("end {}", epoch());
        println!("{mode}: {total} tokens in {secs:.1} s, {:.1} tok/s with the prompts, {cycles} cycles", total as f64 / secs);
        return;
    }
    for (name, ask) in PROMPTS.into_iter().filter(|(n, _)| only.is_none_or(|o| o == n)) {
        let ids = text.encode(&wrap(ask));
        let n = ids.len();
        assert!(n + new + BATCH <= SEQ, "{name}: {n} prompt tokens and {new} new ones do not fit {SEQ}");

        let mut plain = vec![prompt(&mut m, &dsp, &ids, |_, _| {})];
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
        if let Some(p) = &mut on_dsp {
            p.truncate(0);
        }
        let first = prompt(&mut m, &dsp, &ids, |m, n| match &mut on_dsp {
            Some(p) => p.push(&dsp, m, n).unwrap(),
            None => d.push(cpu.pool(), &mut s, m.features()),
        });
        let mut out = vec![first];
        // Tokens of the last check the DSP's drafter has not taken in yet.
        let mut kept = 0;
        if let Some(p) = &mut on_dsp {
            p.take_profile();
        }
        let (mut accepted, mut draft, mut dsp_draft, mut check, mut push) = (Vec::new(), 0.0, 0.0, 0.0, 0.0);
        let (mut walk, mut dsp_check) = (0.0, 0.0);
        let t = Instant::now();
        while out.len() < new && !text.is_stop(out[out.len() - 1]) {
            let (start, anchor) = (n + out.len() - 1, out[out.len() - 1]);
            let t = Instant::now();
            let path = match &mut on_dsp {
                Some(p) => {
                    let lat = p.block(&dsp, &m, kept, anchor, drafts).unwrap();
                    let w = Instant::now();
                    let path = p.drafter.walk(&lat, anchor);
                    walk += ms(w);
                    path
                }
                None => d.draft(&cpu, &mut s, anchor, drafts),
            };
            draft += ms(t);
            dsp_draft += on_dsp.as_ref().map_or(0.0, |p| p.last_us as f64 / 1e3);
            let input: Vec<usize> = std::iter::once(anchor).chain(path.iter().copied()).collect();
            let t = Instant::now();
            let after: Vec<usize> = m.check(&dsp, &input, start).unwrap().iter().map(|&t| t as usize).collect();
            check += ms(t);
            dsp_check += m.last_us as f64 / 1e3;
            let ok = path.iter().zip(&after).take_while(|(a, b)| a == b && !text.is_stop(**a)).count();
            let t = Instant::now();
            if on_dsp.is_some() {
                kept = ok + 1;
            } else {
                d.push(cpu.pool(), &mut s, &m.features()[..(ok + 1) * d.config.target_layers.len() * d.config.dim]);
                push += ms(t);
            }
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
            "  a cycle {:.1} ms: draft {:.1}, check {:.1}, push {:.1}; {:.1} tok/s, plain decode {:.1}",
            all / c,
            draft / c,
            check / c,
            push / c,
            (out.len() - 1) as f64 / all * 1e3,
            1e3 / plain_ms
        );
        if let Some(p) = &mut on_dsp {
            let stages = p.take_profile();
            let parts: Vec<String> = DRAFT_STAGES.iter().zip(&stages).map(|(n, us)| format!("{n} {:.2}", us / 1e3 / c)).collect();
            println!("  a draft on the DSP {:.2} ms, the selector's walk {:.2}; a check on the DSP {:.2}", dsp_draft / c, walk / c, dsp_check / c);
            println!("  a draft's stages: {}", parts.join(", "));
        }
        let parted = if same < end { format!(", the plain decode's gap there {:.3}", gaps[same]) } else { String::new() };
        println!("  text as plain decode's for {same} of {end}{parted}");
    }
}
