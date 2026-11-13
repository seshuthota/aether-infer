//! `aether perplexity`: perplexity and KL divergence with
//! `llama-perplexity`'s flags and procedure (chunks of `-c` tokens, each
//! from position 0, the second half of each scored) and its output lines.
//!
//!   aether perplexity -m qwen2.5-0.5b-q4_0.gguf -f wiki.test.raw -c 512 --chunks 20 -t 6
//!   aether perplexity -m qwen2.5-0.5b-q4_0.gguf -f wiki.test.raw --kl-divergence-base base.kld --kl-divergence

use crate::args::{Args, Device, Kind};
use aether::KvCache;
use aether::eval::{BaseFile, Score};
use aether::session::Session;
use aether::weight::Format;
use std::path::{Path, PathBuf};
use std::time::Instant;

const HELP: &str = "usage: aether perplexity -m MODEL -f TEXT [flags]

llama.cpp's flags (llama-perplexity):
  -m, --model PATH              GGUF file, Hugging Face directory or llama2.c .bin
  -f, --file FILE               the text (wikitext-2's wiki.test.raw for published numbers)
  -c, --ctx-size N              chunk length (default 512)
  --kv TYPE                     CPU KV cache: f32 (default) or f16
  --chunks N                    score only the first N chunks (default: all)
  -t, --threads N               CPU threads, one per core (default: one per physical core)
  -C, --cpu-mask M              the cores, as a hex mask
  --kl-divergence-base FILE     with --kl-divergence: the log-probabilities
                                llama-perplexity saved with --kl-divergence-base
                                (writing one is left to llama-perplexity)
  --kl-divergence               KL divergence and top-token agreement against that file

Aether's own:
  --cores LIST                  the cores as a list (2-7)
  --kl-model PATH               KL against another model run here on the CPU
                                (an f32 GGUF or the HF directory)

The CPU runs this command; the GPU's and the DSP's perplexity runs are the
bench programs vk_ppl and dsp_ppl (docs/benchmarks.md).
Accepted and ignored (with a warning): --mlock, --no-mmap, -fa, -b, -ub, --log-disable";

pub fn main(items: Vec<String>) {
    let mut args = Args::new("perplexity", items);
    let mut dev = Device::default();
    let (mut model, mut file, mut base_file, mut kl_model) = (None::<PathBuf>, None::<PathBuf>, None::<PathBuf>, None::<PathBuf>);
    let (mut ctx, mut chunks, mut kl) = (512usize, usize::MAX, false);
    let mut kv_cache = KvCache::F32;
    while let Some(flag) = args.next() {
        if dev.take(&flag, &mut args) || args.ignored(&flag) {
            continue;
        }
        match flag.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return;
            }
            "-m" | "--model" => model = Some(args.value(&flag).into()),
            "-f" | "--file" => file = Some(args.value(&flag).into()),
            "-c" | "--ctx-size" => ctx = args.parse(&flag),
            "--chunks" => {
                // llama.cpp's -1 is "all".
                let n: i64 = args.parse(&flag);
                chunks = if n < 0 { usize::MAX } else { n as usize };
            }
            "--kl-divergence-base" => base_file = Some(args.value(&flag).into()),
            "--kl-divergence" => kl = true,
            "--kl-model" => kl_model = Some(args.value(&flag).into()),
            "--kv" | "-ctk" | "-ctv" | "--cache-type-k" | "--cache-type-v" => {
                kv_cache = match args.value(&flag).as_str() {
                    "f32" => KvCache::F32,
                    "f16" => KvCache::F16,
                    v => args.fail(&format!("{flag}: cache type {v:?} is not f32 or f16")),
                }
            }
            _ => args.unknown(&flag),
        }
    }
    if dev.kind != Kind::Cpu {
        args.fail("the CPU runs this command; for the GPU and the DSP use the bench programs vk_ppl and dsp_ppl");
    }
    let model = model.unwrap_or_else(|| args.fail("-m MODEL is required"));
    let file = file.unwrap_or_else(|| args.fail("-f TEXT is required"));
    if ctx < 4 {
        args.fail("-c must be at least 4");
    }
    match (&base_file, kl) {
        (Some(_), true) if kl_model.is_some() => args.fail("--kl-model and --kl-divergence-base: give one reference"),
        (Some(_), false) => args.fail(
            "--kl-divergence-base without --kl-divergence writes llama.cpp's base file, which aether does not do yet; make it with llama-perplexity, then pass both flags",
        ),
        (None, true) => args.fail("--kl-divergence needs --kl-divergence-base FILE (or use --kl-model PATH alone)"),
        _ => {}
    }
    let cores = dev.cpu_cores();
    let raw = std::fs::read_to_string(&file).unwrap_or_else(|e| crate::fail(&file, e));
    match base_file {
        Some(base) => vs_base_file(&model, &raw, &file, &base, chunks, &cores, kv_cache),
        None => plain(&model, &raw, ctx, chunks, kl_model, &cores, kv_cache),
    }
}

fn open(path: &Path, ctx: usize, cores: &[usize], kv: KvCache) -> Session {
    let mut s = Session::open(path, None, ctx, Format::F32, Some(cores)).unwrap_or_else(|e| crate::fail(path, e));
    s.model.set_kv_cache(kv);
    s
}

/// Perplexity, and with `--kl-model` KL against a second model run here.
fn plain(model_path: &Path, raw: &str, ctx: usize, chunks: usize, kl_model: Option<PathBuf>, cores: &[usize], kv: KvCache) {
    let Session { mut model, text, .. } = open(model_path, ctx, cores, kv);
    let mut base = kl_model.as_deref().map(|b| open(b, ctx, cores, kv).model);
    let tokens = text.encode(raw);
    let n_chunks = (tokens.len() / ctx).min(chunks);
    eprintln!("perplexity: tokenizing the input: {} tokens", tokens.len());
    eprintln!(
        "perplexity: calculating perplexity over {n_chunks} chunks, n_ctx={ctx}, weights {} {:.1} MB, {} threads",
        model.weights.format_name(),
        model.weights.bytes() as f64 / 1e6,
        cores.len()
    );
    if n_chunks == 0 {
        eprintln!("perplexity: the text has {} tokens, fewer than one chunk of {ctx}", tokens.len());
        std::process::exit(1);
    }
    let t = Instant::now();
    let s = aether::eval::perplexity(&mut model, base.as_mut(), &tokens, text.chunk_bos(), ctx, chunks, progress);
    finish(&s, t, base.is_some());
}

/// Perplexity and KL against llama-perplexity's `--kl-divergence-base` file,
/// on that file's tokens (ours must equal them: checked, so a tokenizer
/// difference cannot hide in the comparison).
fn vs_base_file(model_path: &Path, raw: &str, file: &Path, base_path: &Path, chunks: usize, cores: &[usize], kv: KvCache) {
    let mut base = BaseFile::open(base_path).unwrap_or_else(|e| crate::fail(base_path, e));
    let ctx = base.n_ctx;
    let Session { mut model, text, .. } = open(model_path, ctx, cores, kv);
    let n = base.n_chunk.min(chunks) * ctx;
    let ours = text.encode(raw);
    if ours.len() < n || ours[..n] != base.tokens[..n] {
        let at = ours.iter().zip(&base.tokens[..n]).position(|(a, b)| a != b).unwrap_or(ours.len().min(n));
        eprintln!("perplexity: {}: our tokens differ from the base file's at {at}", file.display());
        std::process::exit(1);
    }
    if base.n_vocab != model.config.vocab_size {
        eprintln!("perplexity: the base file's vocabulary is {}, the model's {}", base.n_vocab, model.config.vocab_size);
        std::process::exit(1);
    }
    eprintln!(
        "perplexity: calculating perplexity and KL over {} chunks, n_ctx={ctx} (from {}), weights {} {:.1} MB, {} threads",
        n / ctx,
        base_path.display(),
        model.weights.format_name(),
        model.weights.bytes() as f64 / 1e6,
        cores.len()
    );
    let t = Instant::now();
    let s = aether::eval::perplexity_vs_base(&mut base, text.chunk_bos(), chunks, |c, first| model.forward_batch_logits(c, 0, first).to_vec(), progress)
        .unwrap_or_else(|e| crate::fail(base_path, e));
    finish(&s, t, true);
}

/// llama-perplexity's running estimate, `[chunk]ppl,`.
fn progress(i: usize, s: &Score) {
    eprint!("[{i}]{:.4},", s.ppl());
}

/// The closing lines in llama-perplexity's shape: `Final estimate`, and with
/// KL its statistics sections (the measures Aether has: the PPLs, their
/// ratio, mean KLD, same top token).
fn finish(s: &Score, t: Instant, kl: bool) {
    eprintln!();
    eprintln!("perplexity: {} tokens scored in {:.1} s", s.count, t.elapsed().as_secs_f64());
    if !kl {
        println!("Final estimate: PPL = {:.4} +/- {:.5}", s.ppl(), s.ppl_err());
        return;
    }
    println!("====== Perplexity statistics ======");
    println!("Mean PPL(Q)                   : {:10.6} ± {:10.6}", s.ppl(), s.ppl_err());
    println!("Mean PPL(base)                : {:10.6}", s.ppl_base());
    println!("Mean PPL(Q)/PPL(base)         : {:10.6}", s.ppl() / s.ppl_base());
    println!();
    println!("====== KL divergence statistics ======");
    println!("Mean    KLD: {:10.6}", s.mean_kld());
    println!();
    println!("====== Token probability statistics ======");
    println!("Same top p: {:6.3} %", s.same_top_pct());
}
