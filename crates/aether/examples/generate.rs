//! The public API in one file: load a model, generate, stream the reply.
//!
//!   cargo run --release --example generate -- MODEL "Once upon a time"
//!
//! Greedy decoding (`temperature: 0`), so the text is the same on every run
//! and on every backend; the last line is the run's stats.
use aether::{GenerateOptions, LoadOptions, Model};
use std::io::Write;

fn main() -> Result<(), aether::Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(path), Some(prompt)) = (args.first(), args.get(1)) else {
        eprintln!("usage: generate MODEL \"prompt\"");
        std::process::exit(2);
    };
    let model = Model::load(path, &LoadOptions { context: 512, ..Default::default() })?;
    let mut session = model.session();
    print!("{prompt}");
    let _ = std::io::stdout().flush();
    let mut out = Print::default();
    let stats = session.generate(
        prompt,
        &GenerateOptions { temperature: Some(0.0), max_tokens: 128, ..Default::default() },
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

/// Bytes that are not yet a whole character. `emit` receives bytes, and one
/// token can end in the middle of a multi-byte character, so printing each
/// piece as text would show a replacement character for that half.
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

    /// Whatever is left, lossily: a model that stops mid-character cannot be
    /// made whole.
    fn finish(&mut self) {
        print!("{}", String::from_utf8_lossy(&self.0));
        let _ = std::io::stdout().flush();
        self.0.clear();
    }
}
