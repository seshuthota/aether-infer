//! Gemma 4 through the DSP (`model::dsp::DspModel`, dsp/gemma.c): a greedy
//! continuation by the decode step with the DSP's stage profile and speed,
//! then perplexity and KL divergence against the log-probabilities
//! llama.cpp saved with `--kl-divergence-base` (its BF16 run;
//! `eval::BaseFile`), on that file's tokens, every position through the
//! decode step (`decode`), the HMX prompt pass (`batch`, every token's
//! logits) or the few-token pass (`few`, 8 tokens a call).
//!
//!   cargo run --release --target aarch64-linux-android --features hexagon --example dsp_gemma -- \
//!       testdata/gguf/gemma-4-E2B-it-Q4_0.gguf KLBASE [CHUNKS] [decode|batch|few] [THREADS]
//!
//!   dsp_gemma MODEL.gguf window TEXT [THREADS]
//!
//! `window` checks the sliding window and the shared caches past 512
//! positions, as `gemma_window` does for the GPU: the logits at 12
//! positions of 640 wikitext tokens from the DSP's decode step (streamed
//! and from DDR), its few-token pass and its HMX prompt pass, each against
//! the CPU path's. A window one position off, or a shared layer reading the
//! wrong cache, shows as a jump from position 512 on.
//!
//!   dsp_gemma MODEL.gguf split PROMPT_FILE TEXT_A TEXT_B [THREADS]
//!
//! `split` measures where two greedy continuations of one prompt part
//! (e.g. the DSP's and the CPU's from `aether run --temp 0`): at the first
//! token where prompt + A and prompt + B differ, the logits of both tokens
//! from the CPU path, the DSP's decode step and its HMX prompt pass over
//! the shared prefix. A near-tie is a gap smaller than the paths' shift.
//!
//! AETHER_DSP_STREAM=0 reads every layer's cache from DDR instead of
//! streaming long contexts through VTCM (the two must agree). AETHER_DSP
//! names A/B switches, separated by spaces (`DspModel::switch`: ple-cpu,
//! hvx-attn, one-thread-rows). The numbers
//! compare with `aether --ppl FILE --kl-base KLBASE` (the CPU path), with
//! `vk_gemma` (the GPU) and with `llama-perplexity --kl-divergence`.

use aether::eval::{BaseFile, perplexity_vs_base};
use aether::kernels::hexagon::{Dsp, MAX_FEW};
use aether::model::dsp::DspModel;
use aether::session::Session;
use aether::weight::Format;
use std::path::PathBuf;
use std::time::Instant;

const N: usize = 640;
const AT: [usize; 12] = [0, 100, 255, 500, 510, 511, 512, 513, 520, 600, 620, 639];

/// AETHER_DSP_STREAM and the A/B switches named in AETHER_DSP.
fn switches(m: &mut DspModel) {
    m.stream = std::env::var("AETHER_DSP_STREAM").map_or(true, |v| v != "0");
    for s in std::env::var("AETHER_DSP").unwrap_or_default().split_whitespace() {
        assert!(m.switch(s), "no such switch: {s}");
        println!("# switch {s}");
    }
}

/// The largest logit difference over the largest |logit|, and whether the
/// top tokens agree.
fn compare(a: &[f32], b: &[f32]) -> (f32, bool) {
    let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
    let d = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    (d / scale, aether::kernels::argmax(a) == aether::kernels::argmax(b))
}

fn window(path: PathBuf, raw: &str, threads: u32) {
    let Session { mut model, text, .. } = Session::open(&path, None, N, Format::F32, None).unwrap();
    let tokens = &text.encode(raw)[..N];
    let mut cpu = Vec::new();
    for (p, &t) in tokens.iter().enumerate() {
        let l = model.forward(t, p);
        if AT.contains(&p) {
            cpu.push(l.to_vec());
        }
    }
    drop(model);
    let (config, weights, _) = aether::model::gguf::load(&path, N).unwrap();
    let dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
    let dsp = Dsp::open(&dir).unwrap_or_else(|e| panic!("{e}"));
    let mut m = DspModel::new(&dsp, config, weights, threads, 128, true).unwrap_or_else(|e| panic!("{e}"));
    switches(&mut m);
    let vocab = m.config.vocab_size;
    // (name, rows at AT)
    let mut runs: Vec<(&str, Vec<Vec<f32>>)> = Vec::new();
    for stream in [false, true] {
        m.stream = stream;
        let mut rows = Vec::new();
        for (p, &t) in tokens.iter().enumerate() {
            let l = m.forward(&dsp, t, p).unwrap();
            if AT.contains(&p) {
                rows.push(l.to_vec());
            }
        }
        runs.push((if stream { "decode, streamed" } else { "decode, DDR" }, rows));
    }
    let mut take = |name: &'static str, step: usize, m: &mut DspModel, few: bool| {
        let mut rows = Vec::new();
        let mut p = 0;
        while p < N {
            let n = step.min(N - p);
            let all = if few { m.few(&dsp, &tokens[p..p + n], p) } else { m.prefill(&dsp, &tokens[p..p + n], p) }.unwrap().to_vec();
            for i in 0..n {
                if AT.contains(&(p + i)) {
                    rows.push(all[i * vocab..(i + 1) * vocab].to_vec());
                }
            }
            p += n;
        }
        runs.push((name, rows));
    };
    take("few-token pass", MAX_FEW, &mut m, true);
    let b = m.batch;
    if m.hmx_prefill {
        take("HMX prompt pass", b, &mut m, false);
    }
    println!("# {} on the DSP, {threads} threads, {N} tokens of wikitext, prompt batch {b}", path.display());
    println!("# each run against the CPU path: largest logit difference / largest logit, same top token");
    print!("position");
    for (name, _) in &runs {
        print!(" | {name}");
    }
    println!();
    for (i, &p) in AT.iter().enumerate() {
        print!("{p:8}");
        for (_, rows) in &runs {
            let (r, same) = compare(&rows[i], &cpu[i]);
            print!(" | {r:.2e} {same}");
        }
        println!();
    }
}

fn split(path: PathBuf, prompt: &str, a: &str, b: &str, threads: u32) {
    let Session { mut model, text, .. } = Session::open(&path, None, 2048, Format::F32, None).unwrap();
    let (ta, tb) = (text.encode(&format!("{prompt}{a}")), text.encode(&format!("{prompt}{b}")));
    let at = ta.iter().zip(&tb).position(|(x, y)| x != y).expect("the texts tokenize the same");
    let (x, y) = (ta[at], tb[at]);
    let show = |name: &str, l: &[f32]| {
        let top = aether::kernels::argmax(l);
        println!("{name:16} A {:9.4}  B {:9.4}  A - B {:+.4}  top {top} {:?}", l[x], l[y], l[x] - l[y], String::from_utf8_lossy(&text.piece(0, top)));
    };
    println!(
        "# {} split at token {at} (prompt {} tokens): A {:?} | B {:?}",
        path.display(),
        text.encode(prompt).len(),
        String::from_utf8_lossy(&text.piece(0, x)),
        String::from_utf8_lossy(&text.piece(0, y))
    );
    let mut l = Vec::new();
    for (p, &t) in ta[..at].iter().enumerate() {
        l = model.forward(t, p).to_vec();
    }
    show("CPU decode", &l);
    drop(model);
    let (config, weights, _) = aether::model::gguf::load(&path, 2048).unwrap();
    let dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
    let dsp = Dsp::open(&dir).unwrap_or_else(|e| panic!("{e}"));
    let mut m = DspModel::new(&dsp, config, weights, threads, 128, true).unwrap_or_else(|e| panic!("{e}"));
    switches(&mut m);
    for (p, &t) in ta[..at].iter().enumerate() {
        l = m.forward(&dsp, t, p).unwrap().to_vec();
    }
    show("DSP decode", &l);
    let vocab = m.config.vocab_size;
    let mut p = 0;
    while p < at {
        let n = m.batch.min(at - p);
        let all = m.prefill(&dsp, &ta[p..p + n], p).unwrap();
        l = all[(n - 1) * vocab..n * vocab].to_vec();
        p += n;
    }
    show("DSP HMX prompt", &l);
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(args.next().expect("usage: dsp_gemma MODEL.gguf KLBASE [CHUNKS] [decode|batch|few] [THREADS] | MODEL.gguf window TEXT [THREADS]"));
    let second = args.next().expect("KLBASE or window");
    if second == "split" {
        let read = |a: Option<String>| std::fs::read_to_string(a.expect("PROMPT_FILE TEXT_A TEXT_B")).unwrap();
        let (prompt, a, b) = (read(args.next()), read(args.next()), read(args.next()));
        split(path, &prompt, &a, &b, args.next().map_or(6, |v| v.parse().unwrap()));
        return;
    }
    if second == "window" {
        let raw = std::fs::read_to_string(args.next().expect("TEXT")).unwrap();
        window(path, &raw, args.next().map_or(6, |v| v.parse().unwrap()));
        return;
    }
    let base_path = PathBuf::from(second);
    let chunks: usize = args.next().map_or(4, |v| v.parse().unwrap());
    let mode = args.next().unwrap_or_else(|| "decode".into());
    assert!(["decode", "batch", "few"].contains(&mode.as_str()), "mode: decode, batch or few");
    let threads: u32 = args.next().map_or(6, |v| v.parse().unwrap());
    let mut base = BaseFile::open(&base_path).unwrap();
    let ctx = base.n_ctx;
    let text = Session::open(&path, None, ctx, Format::F32, None).unwrap().text;
    let (config, weights, _) = aether::model::gguf::load(&path, ctx).unwrap();
    let dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
    let dsp = Dsp::open(&dir).unwrap_or_else(|e| panic!("{e}"));
    let t0 = Instant::now();
    let batched = mode == "batch";
    let mut m = DspModel::new(&dsp, config, weights, threads, 128, batched).unwrap_or_else(|e| panic!("{e}"));
    switches(&mut m);
    let vocab = m.config.vocab_size;
    println!(
        "# {} on the DSP, {threads} threads, stream {} | upload {:.0} ms, prompt batch {} (HMX: {})",
        path.display(),
        m.stream,
        t0.elapsed().as_secs_f64() * 1e3,
        m.batch,
        m.hmx_prefill
    );

    // Greedy continuation (the DSP's argmax) and the decode speed.
    let prompt = text.encode("Once upon a time, in a small village by the sea, there lived");
    let (mut out, mut prev, steps) = (String::new(), 0, prompt.len() + 24);
    let (t1, mut dsp_us) = (Instant::now(), 0);
    for p in 0..steps {
        let next = if p < prompt.len() { prompt[p] } else { m.greedy() };
        if p >= prompt.len() {
            out += &String::from_utf8_lossy(&text.piece(prev, next));
        }
        let logits = m.forward(&dsp, next, p).unwrap();
        assert_eq!(aether::kernels::argmax(logits), m.greedy(), "the DSP's argmax at position {p}");
        dsp_us += m.last_us;
        prev = next;
    }
    let dt = t1.elapsed().as_secs_f64();
    let prof = m.take_profile();
    let total: f64 = prof.iter().sum();
    for (name, us) in m.stages().iter().zip(&prof) {
        println!("#   {name:32} {:8.1} us/token {:5.1}%", us / steps as f64, 100.0 * us / total);
    }
    println!("# greedy: {out:?}");
    println!("# {steps} positions in {:.1} ms: {:.1} tok/s ({:.2} ms per token on the DSP)", dt * 1e3, steps as f64 / dt, dsp_us as f64 / steps as f64 / 1e3);

    let t2 = Instant::now();
    let s = perplexity_vs_base(
        &mut base,
        text.chunk_bos(),
        chunks,
        |chunk, first| {
            let mut rows = Vec::with_capacity((chunk.len() - first) * vocab);
            let mut keep = |p: usize, l: &[f32]| {
                if p >= first {
                    rows.extend_from_slice(l);
                }
            };
            match mode.as_str() {
                "batch" => {
                    let mut p = 0;
                    while p < chunk.len() {
                        let n = m.batch.min(chunk.len() - p);
                        let all = m.prefill(&dsp, &chunk[p..p + n], p).unwrap();
                        for i in 0..n {
                            keep(p + i, &all[i * vocab..(i + 1) * vocab]);
                        }
                        p += n;
                    }
                }
                "few" => {
                    for p in (0..chunk.len()).step_by(MAX_FEW) {
                        let n = MAX_FEW.min(chunk.len() - p);
                        let all = m.few(&dsp, &chunk[p..p + n], p).unwrap();
                        for i in 0..n {
                            keep(p + i, &all[i * vocab..(i + 1) * vocab]);
                        }
                    }
                }
                _ => {
                    for (p, &t) in chunk.iter().enumerate() {
                        keep(p, m.forward(&dsp, t, p).unwrap());
                    }
                }
            }
            rows
        },
        |i, s| eprint!("[{i}]{:.4} kld {:.5},", s.ppl(), s.mean_kld()),
    )
    .unwrap();
    eprintln!();
    println!("Final estimate: PPL = {:.4} +/- {:.5}  ({} tokens scored, {:.1} s, {mode})", s.ppl(), s.ppl_err(), s.count, t2.elapsed().as_secs_f64());
    println!("PPL(base file) = {:.4}   Mean KLD: {:.6}   Same top p: {:.3} %", s.ppl_base(), s.mean_kld(), s.same_top_pct());
}
