//! A chat turn through the public API: the model family's chat template, a
//! system message, sampling, and the backend as an option.
//!
//!   cargo run --release --example chat -- MODEL "Why is the sky blue?"
//!   cargo run --release --features vulkan --example chat -- MODEL "..." --gpu
//!   cargo run --release --example chat -- MODEL "..." --cores 2-7
//!
//! `--gpu` and `--dsp` need a build with their feature; without it the load
//! returns `ErrorKind::Unsupported` (shown below), not a panic.
use aether::{Backend, GenerateOptions, LoadOptions, Model};
use std::io::Write;

fn main() -> Result<(), aether::Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(path), Some(prompt)) = (args.first(), args.get(1)) else {
        eprintln!("usage: chat MODEL \"prompt\" [--gpu | --dsp] [--cores 2-7]");
        std::process::exit(2);
    };
    let flag = args.iter().any(|a| a == "--gpu");
    let backend = if flag {
        Backend::Gpu
    } else if args.iter().any(|a| a == "--dsp") {
        Backend::Dsp { dir: None, threads: 6 }
    } else {
        Backend::Cpu { cores: cores(&args)? }
    };
    let model = Model::load(path, &LoadOptions { backend, context: 4096, ..Default::default() })?;
    let mut session = model.session()?;
    let mut out = Print::default();
    let stats = session.generate(
        prompt,
        &GenerateOptions {
            chat: true,
            system: Some("You answer in one or two sentences.".to_string()),
            temperature: Some(0.7),
            max_tokens: 256,
            ..Default::default()
        },
        |piece| {
            out.push(piece);
            true
        },
    )?;
    out.finish();
    eprintln!(
        "\n[prefill {} tokens in {:.1} ms, {} decode steps in {:.2} s]",
        stats.prefill_tokens,
        stats.prefill.as_secs_f64() * 1e3,
        stats.decode_tokens,
        stats.decode.as_secs_f64()
    );
    Ok(())
}

/// `--cores 2-7` or `--cores 2,3,6` as the core list; `None` leaves the
/// threads' own placement alone.
fn cores(args: &[String]) -> Result<Option<Vec<usize>>, aether::Error> {
    let Some(i) = args.iter().position(|a| a == "--cores") else { return Ok(None) };
    let text = args.get(i + 1).ok_or_else(|| aether::Error::new(aether::ErrorKind::InvalidInput, "--cores needs a list, e.g. 2-7"))?;
    let mut cores = Vec::new();
    for part in text.split(',') {
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b) = (parse(a)?, parse(b)?);
                cores.extend(a..=b);
            }
            None => cores.push(parse(part)?),
        }
    }
    Ok(Some(cores))
}

fn parse(core: &str) -> Result<usize, aether::Error> {
    core.trim().parse().map_err(|_| aether::Error::new(aether::ErrorKind::InvalidInput, format!("{core:?} is not a core number")))
}

/// Bytes that are not yet a whole character; see `examples/generate.rs`.
#[derive(Default)]
struct Print(Vec<u8>);

impl Print {
    fn push(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
        let whole = match std::str::from_utf8(&self.0) {
            Ok(text) => text.len(),
            Err(e) => e.valid_up_to(),
        };
        if whole > 0 {
            print!("{}", std::str::from_utf8(&self.0[..whole]).unwrap());
            let _ = std::io::stdout().flush();
            self.0.drain(..whole);
        }
    }

    fn finish(&mut self) {
        print!("{}", String::from_utf8_lossy(&self.0));
        let _ = std::io::stdout().flush();
        self.0.clear();
    }
}
