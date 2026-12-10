//! `aether`: generate text with a llama2.c model file, a Hugging Face
//! checkpoint directory (llama / qwen2), or a GGUF file.
//!
//! Two forms. The subcommands take llama.cpp's flags, so a llama.cpp
//! command line carries over (`docs/llama-cpp-migration.md`):
//!
//!   aether run -m MODEL -p PROMPT ...        as llama-completion / llama-cli -no-cnv
//!   aether serve -m MODEL --port 8080 ...    as llama-server (OpenAI-compatible HTTP)
//!   aether bench -m MODEL -p 512 -n 128 ...  as llama-bench (same columns, -o md|csv|json|jsonl)
//!   aether perplexity -m MODEL -f TEXT ...   as llama-perplexity
//!   aether quantize IN OUT TYPE ...          as llama-quantize
//!   aether imatrix -m MODEL -f TEXT -o OUT   as llama-imatrix
//!   aether transcribe -m DIR -f AUDIO.wav    as whisper.cpp's whisper-cli
//!   aether speak -m DIR -p TEXT -o OUT.wav   text to speech (Qwen3-TTS; llama-tts's -p / -o)
//!   aether duplex -m MODEL --mmproj MM --duplex duplex.json -f IN.wav
//!                                             a full-duplex voice conversation (LFM3-Audio)
//!
//! The bare form below keeps llama2.c's `run` flags (the learning track's
//! comparisons with llama2.c use it); `-t`, `-p`, `-c`, `-i` and `-n` mean
//! different things in the two forms. A model file whose name is a
//! subcommand's is given as `./run`.
//!
//!   aether stories15M.bin -i "Once upon a time" -n 256
//!   aether SmolLM2-135M/ -i "The capital of France is" -t 0
//!   aether qwen2.5-0.5b-q4_0.gguf --chat -i "Why is the sky blue?" -c 2-7
//!
//! Flags follow llama2.c's `run` so the two can be compared directly:
//!   -z PATH   tokenizer.bin for a .bin model (default: next to the model)
//!   -t F      temperature, 0 = greedy (default 1.0)
//!   -p F      top-p (default 0.9)
//!   -k N      top-k, 0 = off (default 0; not in llama2.c)
//!   -s N      random seed (default: from the clock)
//!   -n N      positions to run, prompt included (default 256, capped at seq_len)
//!   -i TEXT   prompt
//!   -c LIST   cores to run on, one thread each, e.g. 7 or 0-7 (default:
//!             one unpinned thread)
//!   -q FMT    store the matrices as f32 (default), q8_0, q4_0, q5_0 or
//!             q4_k_m (llama.cpp's mix; GGUF files keep the formats they
//!             were saved in)
//!   --imatrix FILE  quantize -q q4_0 / q5_0 / q4_k_m with llama.cpp's
//!             importance matrix (a GGUF from llama-imatrix), as
//!             llama-quantize (--pure) --imatrix does
//!   --chat    wrap the prompt in the chat template: Qwen/SmolLM2 ChatML,
//!             LFM3's ChatML with a starting <think> (reasoning on), or
//!             Gemma 4's turns (reasoning off)
//!   --no-think  LFM3: start the assistant turn with an empty think block
//!   --think   Gemma 4: put <|think|> in the system turn (reasoning on)
//!   --hide-think  keep a <think>...</think> span (Gemma 4:
//!             <|channel>...<channel|>) out of the printed reply
//!   --lookup K  greedy decoding with prompt lookup: up to K draft tokens
//!             copied from the last earlier match of the last --ngram N
//!             tokens (default 2), checked in one batched pass; with -t > 0
//!             by speculative sampling, which keeps the sampler's distribution
//!   --lookup-fixed  check K drafts every time (default: the length adapts
//!             to how many were accepted, down to plain decoding while
//!             drafts keep failing; session::DraftLen)
//!   --draft PATH  speculative decoding with a draft model of the same
//!             vocabulary (e.g. SmolLM2-135M for SmolLM2-360M; -q applies to
//!             it too): up to --draft-k K (default 4) greedy draft tokens,
//!             checked like --lookup's
//!   --gpu     decode on the GPU through Vulkan (builds with --features
//!             vulkan; a Q4_0 or Q4_K_M GGUF). With -c, the prompt runs on
//!             the CPU (batched) and its KV cache goes to the GPU; without,
//!             on the GPU (batched as well). --lookup K works here too (up
//!             to 7 drafts, checked in one few-token pass; results/phase-l3.md
//!             step 14)
//!   --cpu-decode  with --gpu and -c: the prompt on the GPU, its KV cache
//!             copied to a CPU copy of the model, decode on the CPU (Gemma 4,
//!             LFM3; twice the memory)
//!   --times   with --gpu: print the time of every decode token
//!   --dsp     run on the Hexagon DSP (builds with --features hexagon; a
//!             --pure Q4_0 GGUF, or Q4_K_M): the prompt in batches on HMX
//!             (Q4_K_M: 8 tokens a call on HVX), then one DSP call per token. --lookup K works here too (up to 7
//!             drafts, checked in one few-token pass)
//!   --system TEXT   system message for --chat (default: Qwen's; LFM3 adds
//!             a system turn only when this is given)
//!
//! LFM3's sampling defaults (temperature 0.1, top-k 50) are used when -t/-k
//! are not given. llama.cpp's LFM3 default adds a repetition penalty of 1.1;
//! this form has no flag for it, `aether run --repeat-penalty 1.1` does.
//!
//! Scoring mode (like llama.cpp's llama-perplexity), instead of generating:
//!   --ppl FILE    perplexity of the model on the text in FILE
//!   --ctx N       chunk length (default 512)
//!   --chunks N    score only the first N chunks (default: all)
//!   --kl          also load the f32 model and report KL divergence and
//!                 top-token agreement of the -q model against it
//!   --base PATH   the reference model for --kl (default: MODEL as f32;
//!                 give the HF directory or f32 GGUF when MODEL is a
//!                 quantized GGUF)
//!   --kl-base FILE  instead of --kl: KL against the log-probabilities
//!                 llama-perplexity --kl-divergence-base saved (its own
//!                 reference run, 16 bits a value), on that file's tokens
//!   --ple-q8      with --kl-base: Gemma 4's F32 per-layer matrices in Q8_0,
//!                 as the GPU loads them (the accuracy gate on that)
//!
//! After the text, a timing line goes to stderr: prefill (the whole prompt
//! in one batched pass) and decode (one forward pass per token), measured
//! separately.

mod args;
mod bench;
mod decide;
mod duplex;
mod images;
mod multipart;
mod perplexity;
mod quantize;
mod run;
mod serve;
mod speak;
mod transcribe;
mod wav;

use aether::format::imatrix::Imatrix;
use aether::session::Session;
use aether::{Backend, Format, GenerateOptions, LoadOptions, Model};
use args::Kind;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn main() {
    let mut all = std::env::args().skip(1);
    let first = all.next();
    let rest = |all: std::iter::Skip<std::env::Args>| all.collect::<Vec<String>>();
    match first.as_deref() {
        Some("run") => run::main(rest(all)),
        Some("serve") => serve::main(rest(all)),
        Some("bench") => bench::main(rest(all)),
        Some("perplexity") => perplexity::main(rest(all)),
        Some("decide") => decide::main(rest(all)),
        Some("transcribe") => transcribe::main(rest(all)),
        Some("speak") => speak::main(rest(all)),
        Some("duplex") => duplex::main(rest(all)),
        Some("quantize") => quantize::main(rest(all)),
        Some("imatrix") => quantize::imatrix(rest(all)),
        Some("pack-experts") => pack_experts(rest(all)),
        Some("-h" | "--help") => help(),
        None => {
            help();
            std::process::exit(2)
        }
        Some(_) => legacy(first.into_iter().chain(all)),
    }
}

/// `aether pack-experts -m MODEL -o OUT`: [`Model::pack_experts`].
fn pack_experts(items: Vec<String>) {
    let mut args = args::Args::new("pack-experts", items);
    let (mut model, mut out) = (None::<PathBuf>, None::<PathBuf>);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "-m" | "--model" => model = Some(args.value(&flag).into()),
            "-o" | "--output" => out = Some(args.value(&flag).into()),
            "-h" | "--help" => {
                println!(
                    "usage: aether pack-experts -m MODEL -o OUT\n\nWrites a mixture-of-experts model's routed experts with each expert's matrices side by side,\nfor --expert-pack (run, bench, perplexity) and LoadOptions::expert_pack: one read an expert."
                );
                return;
            }
            _ => args.unknown(&flag),
        }
    }
    let (Some(model), Some(out)) = (model, out) else { args.fail("-m MODEL and -o OUT are required") };
    let t = Instant::now();
    Model::pack_experts(&model, &out).unwrap_or_else(|e| die(e));
    eprintln!("{}: {:.1} GB in {:.1} s", out.display(), std::fs::metadata(&out).map_or(0, |m| m.len()) as f64 / 1e9, t.elapsed().as_secs_f64());
}

fn help() {
    eprintln!(
        "usage:
  aether run -m MODEL -p PROMPT [flags]         generate (llama-completion's flags)
  aether serve -m MODEL [--port 8080] ...       OpenAI-compatible server (llama-server's flags)
  aether bench -m MODEL [-p 512] [-n 128] ...   speed (llama-bench's flags and columns)
  aether perplexity -m MODEL -f TEXT [flags]    perplexity, KL (llama-perplexity's flags)
  aether quantize [--imatrix F] IN OUT TYPE     quantize a GGUF (llama-quantize's)
  aether decide -m MODEL -f REQUEST.json        typed answers from a decision model (JSON)
  aether transcribe -m MODEL -f AUDIO.wav       speech to text (whisper.cpp's flags; Whisper, Moonshine, LFM3-Audio)
  aether speak -m TTS -p TEXT -o OUT.wav        text to speech (Qwen3-TTS, LFM3-Audio)
  aether duplex -m MODEL --mmproj MM --duplex SIDECAR -f IN.wav   full-duplex voice chat (LFM3-Audio; docs/duplex.md)
  aether imatrix -m MODEL -f TEXT -o OUT        importance matrix (llama-imatrix's)
  aether pack-experts -m MODEL -o OUT           a MoE model's expert pack (--expert-pack; MiniCPM5)
  aether MODEL [-i PROMPT] [-t temp] ...        the llama2.c-style form (its flags: see main.rs)

`aether <command> --help` lists a command's flags."
    );
}

/// The bare `aether MODEL [flags]` form, with llama2.c's flags.
fn legacy(args: impl Iterator<Item = String>) {
    let mut args = args.into_iter();
    let model_path = PathBuf::from(args.next().unwrap_or_else(|| usage()));
    let mut tok_path = model_path.with_file_name("tokenizer.bin");
    let mut cores = None;
    let mut format = Format::F32;
    let mut imatrix_path: Option<PathBuf> = None;
    let (mut ppl_file, mut ctx, mut chunks, mut kl) = (None::<PathBuf>, 512usize, usize::MAX, false);
    let mut chat = false;
    let mut system: Option<String> = None;
    let mut thinking = None::<bool>;
    let mut hide_think = false;
    let (mut temp_set, mut top_p_set, mut top_k_set) = (false, false, false);
    let mut base_path: Option<PathBuf> = None;
    let mut kl_base: Option<PathBuf> = None;
    let mut ple_q8 = false;
    let (mut lookup, mut ngram, mut fixed) = (0usize, 2usize, false);
    let (mut draft_path, mut draft_k) = (None::<PathBuf>, 4usize);
    let (mut gpu, mut times, mut dsp, mut cpu_decode) = (false, false, false, false);
    let (mut temp, mut top_p, mut top_k, mut seed, mut steps, mut prompt) = (1.0f32, 0.9f32, 0usize, 0u64, 256usize, String::new());
    while let Some(flag) = args.next() {
        if flag == "--kl"
            || flag == "--chat"
            || flag == "--gpu"
            || flag == "--times"
            || flag == "--dsp"
            || flag == "--cpu-decode"
            || flag == "--lookup-fixed"
            || flag == "--no-think"
            || flag == "--think"
            || flag == "--hide-think"
            || flag == "--ple-q8"
        {
            match flag.as_str() {
                "--lookup-fixed" => fixed = true,
                "--kl" => kl = true,
                "--chat" => chat = true,
                "--times" => times = true,
                "--dsp" => dsp = true,
                "--cpu-decode" => cpu_decode = true,
                "--no-think" => thinking = Some(false),
                "--think" => thinking = Some(true),
                "--hide-think" => hide_think = true,
                "--ple-q8" => ple_q8 = true,
                _ => gpu = true,
            }
            continue;
        }
        let val = args.next().unwrap_or_else(|| usage());
        match flag.as_str() {
            "-z" => tok_path = val.into(),
            "-t" => {
                temp = val.parse().unwrap_or_else(|_| usage());
                temp_set = true;
            }
            "-p" => {
                top_p = val.parse().unwrap_or_else(|_| usage());
                top_p_set = true;
            }
            "-k" => {
                top_k = val.parse().unwrap_or_else(|_| usage());
                top_k_set = true;
            }
            "-s" => seed = val.parse().unwrap_or_else(|_| usage()),
            "-n" => steps = val.parse().unwrap_or_else(|_| usage()),
            "-i" => prompt = val,
            "--ppl" => ppl_file = Some(val.into()),
            "--lookup" => lookup = val.parse().unwrap_or_else(|_| usage()),
            "--draft" => draft_path = Some(val.into()),
            "--draft-k" => draft_k = val.parse().unwrap_or_else(|_| usage()),
            "--ngram" => ngram = val.parse().unwrap_or_else(|_| usage()),
            "--system" => system = Some(val),
            "--base" => base_path = Some(val.into()),
            "--kl-base" => kl_base = Some(val.into()),
            "--ctx" => ctx = val.parse().unwrap_or_else(|_| usage()),
            "--chunks" => chunks = val.parse().unwrap_or_else(|_| usage()),
            "-q" => format = Format::parse(&val).unwrap_or_else(|| usage()),
            "--imatrix" => imatrix_path = Some(val.into()),
            "-c" => {
                cores = Some(aether::parse_cpu_list(&val).unwrap_or_else(|e| {
                    eprintln!("-c {val}: {e}");
                    std::process::exit(2)
                }))
            }
            _ => usage(),
        }
    }

    if let Some(file) = ppl_file {
        let imatrix = imatrix_path.map(|p| {
            let im = Imatrix::open(&p).unwrap_or_else(|e| fail(&p, e));
            eprintln!("imatrix: {} matrices, {} chunks of {:?}", im.len(), im.chunks, im.datasets);
            im
        });
        if let Some(kb) = kl_base {
            return score_vs_base(&model_path, &tok_path, &file, format, chunks, &kb, ple_q8, cores);
        }
        let base = kl.then(|| base_path.unwrap_or_else(|| model_path.clone()));
        return score(&model_path, &tok_path, &file, format, imatrix.as_ref(), ctx, chunks, base, cores);
    }

    // Generation runs on the public API (`aether::Model`), as a user's
    // program would; only the scoring modes above reach into the engine.
    let backend = match (dsp, gpu, cores, cpu_decode) {
        (true, _, _, _) => Backend::Dsp { dir: None, threads: 6 },
        (false, true, Some(cores), false) => Backend::GpuWithCpuPrompt { cores },
        (false, true, Some(cores), true) => Backend::GpuWithCpuDecode { cores },
        (false, true, None, true) => {
            eprintln!("--cpu-decode needs -c cores");
            std::process::exit(2)
        }
        (false, true, None, false) => Backend::Gpu,
        (false, false, cores, _) => Backend::Cpu { cores },
    };
    let load = LoadOptions { backend, context: steps, format, l2c_tokenizer: Some(tok_path), imatrix: imatrix_path, draft: draft_path, ..Default::default() };
    let model = Model::load(&model_path, &load).unwrap_or_else(|e| die(e));
    eprintln!("{}", model.summary());
    let mut session = model.session().unwrap_or_else(|e| die(e));
    let opts = GenerateOptions {
        chat,
        system,
        thinking,
        temperature: temp_set.then_some(temp),
        top_p: top_p_set.then_some(top_p),
        top_k: top_k_set.then_some(top_k),
        seed,
        // -n counts positions, prompt included (llama2.c's steps); the run is
        // capped at the context, which is -n too.
        max_tokens: steps.max(1),
        hide_think,
        echo: true,
        // A draft model takes the place of prompt lookup.
        lookup: if load.draft.is_some() { 0 } else { lookup },
        ngram,
        lookup_fixed: fixed,
        draft_k,
        ..Default::default()
    };
    let mut out = std::io::stdout().lock();
    // --times: the time between emitted pieces (one decode step plus
    // sampling), to see whether decode starts slow and speeds up. The first
    // piece is the echoed prompt.
    let mut stamps = times.then(Vec::new);
    let stats = session
        .generate(&prompt, &opts, |piece| {
            if let Some(v) = &mut stamps {
                v.push(Instant::now());
            }
            out.write_all(piece).and_then(|_| out.flush()).is_ok()
        })
        .unwrap_or_else(|e| die(e));
    let _ = writeln!(out);
    if let Some(look) = stats.speculative {
        eprintln!("speculative: {} passes, {} of {} drafts accepted", look.passes, look.accepted, look.drafted);
    }
    if let Some(v) = stamps.filter(|v| v.len() > 2) {
        let ms: Vec<f64> = v[1..].windows(2).map(|w| (w[1] - w[0]).as_secs_f64() * 1e3).collect();
        eprintln!("token ms: {}", ms.iter().map(|m| format!("{m:.1}")).collect::<Vec<_>>().join(" "));
    }

    let kind = match (dsp, gpu) {
        (true, _) => Kind::Dsp,
        (false, true) => Kind::Gpu,
        (false, false) => Kind::Cpu,
    };
    print_stats(&stats, &session, kind);
}

/// The timing line on stderr: prefill (the whole prompt in one batched pass)
/// and decode (one forward pass per token), measured separately.
pub(crate) fn print_stats(stats: &aether::Stats, session: &aether::Session, kind: Kind) {
    let rate = |n: usize, t: Duration| n as f64 / t.as_secs_f64();
    let (np, n_dec) = (stats.prefill_tokens, stats.decode_tokens);
    let how = match kind {
        Kind::Dsp => " (DSP)",
        Kind::Gpu if session.decode_on_cpu() => " (prompt on the GPU, decode on the CPU)",
        Kind::Gpu if session.prompt_on_cpu() => " (on the CPU)",
        Kind::Gpu => " (on the GPU)",
        Kind::Cpu => "",
    };
    eprint!("prefill{how}: {np} tokens in {:.1} ms ({:.1} tok/s)", stats.prefill.as_secs_f64() * 1e3, rate(np, stats.prefill));
    let dec = if session.decode_on_cpu() { " on the CPU" } else { "" };
    if n_dec > 0 {
        eprint!(" | decode{dec}: {n_dec} tokens in {:.1} ms ({:.1} tok/s)", stats.decode.as_secs_f64() * 1e3, rate(n_dec, stats.decode));
    }
    eprintln!(" | peak RSS {}", peak_rss());
}

/// The process's peak resident memory (`VmHWM` in /proc/self/status): how
/// much RAM the run actually held at its worst moment. Memory-mapped weight
/// pages count while resident, but the kernel can drop them again.
pub(crate) fn peak_rss() -> String {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).map(|l| l["VmHWM:".len()..].trim().to_string()))
        .unwrap_or_else(|| "?".into())
}

/// `--ppl` mode: perplexity (and with `--kl`, KL divergence against the f32
/// model) over a text file, printed like llama-perplexity.
#[allow(clippy::too_many_arguments)]
fn score(
    model_path: &Path,
    tok_path: &Path,
    file: &Path,
    format: Format,
    imatrix: Option<&Imatrix>,
    ctx: usize,
    chunks: usize,
    base: Option<PathBuf>,
    cores: Option<Vec<usize>>,
) {
    let open =
        |p: &Path, f: Format, im: Option<&Imatrix>, c: Option<&[usize]>| Session::open_imatrix(p, Some(tok_path), ctx, f, im, c).unwrap_or_else(|e| fail(p, e));
    let Session { mut model, text, .. } = open(model_path, format, imatrix, cores.as_deref());
    let kl = base.is_some();
    let mut base = base.map(|b| open(&b, Format::F32, None, None).model);
    let raw = std::fs::read_to_string(file).unwrap_or_else(|e| fail(file, e));
    let t0 = Instant::now();
    let tokens = text.encode(&raw);
    eprintln!(
        "{}: {} tokens (tokenized in {:.0} ms), weights {} {:.1} MB",
        file.display(),
        tokens.len(),
        t0.elapsed().as_secs_f64() * 1e3,
        model.weights.format_name(),
        model.weights.bytes() as f64 / 1e6
    );
    let t1 = Instant::now();
    let s = aether::eval::perplexity(&mut model, base.as_mut(), &tokens, text.chunk_bos(), ctx, chunks, |i, s| {
        eprint!("[{i}]{:.4},", s.ppl());
    });
    eprintln!();
    println!("Final estimate: PPL = {:.4} +/- {:.5}  ({} tokens scored in {:.1} s)", s.ppl(), s.ppl_err(), s.count, t1.elapsed().as_secs_f64());
    if kl {
        println!("PPL(base f32) = {:.4}, PPL(Q)/PPL(base) = {:.6}", s.ppl_base(), s.ppl() / s.ppl_base());
        println!("Mean KLD: {:.6}   Same top p: {:.3} %", s.mean_kld(), s.same_top_pct());
    }
}

/// `--ppl FILE --kl-base BASE`: perplexity and KL against the log-probs
/// llama.cpp saved with `--kl-divergence-base` (`eval::BaseFile`), on the
/// tokens in that file. FILE must tokenize to the same tokens: checked, so
/// a tokenizer difference cannot hide in the comparison.
#[allow(clippy::too_many_arguments)]
fn score_vs_base(model_path: &Path, tok_path: &Path, file: &Path, format: Format, chunks: usize, base_path: &Path, ple_q8: bool, cores: Option<Vec<usize>>) {
    let mut base = aether::eval::BaseFile::open(base_path).unwrap_or_else(|e| fail(base_path, e));
    let ctx = base.n_ctx;
    let Session { mut model, text, .. } =
        Session::open_imatrix(model_path, Some(tok_path), ctx, format, None, cores.as_deref()).unwrap_or_else(|e| fail(model_path, e));
    let n = base.n_chunk.min(chunks) * ctx;
    let raw = std::fs::read_to_string(file).unwrap_or_else(|e| fail(file, e));
    let ours = text.encode(&raw);
    // Our encode starts with BOS where the family adds one; llama.cpp's
    // tokens for perplexity do too, so the streams line up from 0.
    if ours.len() < n || ours[..n] != base.tokens[..n] {
        let at = ours.iter().zip(&base.tokens[..n]).position(|(a, b)| a != b).unwrap_or(ours.len().min(n));
        eprintln!("{}: our tokens differ from the base file's at {at}", file.display());
        std::process::exit(1);
    }
    assert_eq!(base.n_vocab, model.config.vocab_size, "vocabulary size");
    if ple_q8 {
        let c = model.config.clone();
        std::sync::Arc::get_mut(&mut model.weights).expect("a freshly opened model owns its weights").ple_to_q8_0(&c);
    }
    eprintln!(
        "{}: {} chunks of {ctx}, tokens equal to the base file's; weights {} {:.1} MB",
        base_path.display(),
        n / ctx,
        model.weights.format_name(),
        model.weights.bytes() as f64 / 1e6
    );
    let t1 = Instant::now();
    let s = aether::eval::perplexity_vs_base(
        &mut base,
        text.chunk_bos(),
        chunks,
        |c, first| model.forward_batch_logits(c, 0, first).to_vec(),
        |i, s| eprint!("[{i}]{:.4},", s.ppl()),
    )
    .unwrap_or_else(|e| fail(base_path, e));
    eprintln!();
    println!("Final estimate: PPL = {:.4} +/- {:.5}  ({} tokens scored in {:.1} s)", s.ppl(), s.ppl_err(), s.count, t1.elapsed().as_secs_f64());
    println!("PPL(base file) = {:.4}, PPL(Q)/PPL(base) = {:.6}", s.ppl_base(), s.ppl() / s.ppl_base());
    println!("Mean KLD: {:.6}   Same top p: {:.3} %", s.mean_kld(), s.same_top_pct());
}

fn usage() -> ! {
    eprintln!(
        "usage: aether run|bench|perplexity|quantize|imatrix ... (llama.cpp's flags; aether --help)\n   or: aether (MODEL.bin | HF_MODEL_DIR) [-z tokenizer.bin] [-t temp] [-p top_p] [-k top_k] [-s seed] [-n steps] [-i prompt] [-c cores] [-q f32|q8_0|q4_0|q5_0|q4_k_m] [--imatrix FILE]"
    );
    std::process::exit(2)
}

pub(crate) fn die(e: aether::Error) -> ! {
    eprintln!("{}", e.message());
    std::process::exit(1)
}

pub(crate) fn fail(path: &Path, e: std::io::Error) -> ! {
    eprintln!("{}: {e}", path.display());
    std::process::exit(1)
}
