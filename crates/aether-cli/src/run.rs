//! `aether run`: generate text with llama.cpp's flags, as `llama-completion`
//! (`llama-cli -no-cnv`) and `llama-simple` do.
//!
//!   aether run -m qwen2.5-0.5b-q4_0.gguf -p "The capital of France is" -n 64 --temp 0
//!   aether run -m qwen2.5-0.5b-q4_0.gguf -cnv -p "Why is the sky blue?" -t 6
//!   aether run -m LFM3-VL-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-VL-2B-F16.gguf --image photo.jpg -p "What is in the picture?"
//!
//! The differences from llama.cpp are in `docs/llama-cpp-migration.md`.

use crate::args::{Args, CacheType, Device, unescape};
use aether::{GenerateOptions, LoadOptions, Message, Model, Sampler};
use std::io::Write;
use std::path::PathBuf;

const HELP: &str = "usage: aether run -m MODEL [-p PROMPT | -f FILE] [flags]

llama.cpp's flags (llama-completion / llama-cli -no-cnv):
  -m, --model PATH          GGUF file, Hugging Face directory or llama2.c .bin
  -p, --prompt TEXT         the prompt (\\n and the other escapes are read, as -e does)
  -f, --file FILE           read the prompt from FILE
  -n, --n-predict N         tokens to generate (default -1: until the context is full)
  -c, --ctx-size N          context positions (default 4096; 0 = the model's own)
  -ctk, --cache-type-k T    KV cache format on the CPU: f32 (default), f16 or q8_0
  -ctv, --cache-type-v T    the same as -ctk (keys and values share one format)
  -t, --threads N           CPU threads, pinned one per core (default: one per physical core)
  -C, --cpu-mask M          the cores, as a hex mask (0xfc = cores 2-7)
  -ngl, --n-gpu-layers N    0 = CPU, more = the whole model on the GPU (Vulkan builds)
  -dev, --device D          cpu | gpu | dsp (also none, Vulkan0, HTP0)
  --temp F                  temperature, 0 = greedy (default: the family's, 1.0 for most)
  --top-k N                 top-k, 0 = off
  --top-p F                 top-p
  -s, --seed N              sampling seed (default -1: from the clock)
  -cnv, --conversation      put the prompt in the model's chat template (one turn)
  -no-cnv, --no-conversation  plain completion (the default)
  -sys, --system-prompt T   system message with -cnv
  -r, --reverse-prompt T    stop once the output contains T (may be repeated)
  --no-display-prompt       print only the reply
  --no-escape               take the prompt's backslashes literally
  --reasoning-budget N      0 = reasoning off (LFM3, Gemma 4); -1 = the family's default
  -md, --model-draft PATH   speculative decoding with a draft model (CPU)
  --draft-max N             draft tokens per pass (default 4)
  --min-p F                 drop tokens less likely than F times the most likely (default 0: off)
  --repeat-penalty F        divide a repeated token's positive logit by F (default 1: off)
  --frequency-penalty F     subtract F per repeat of a token (default 0: off)
  --presence-penalty F      subtract F once if a token occurs (default 0: off)
  --repeat-last-n N         tokens the penalties look back over (default 64; 0 = off, -1 = the context)
  --mmproj FILE             the vision encoder (llama.cpp's mmproj GGUF; LFM3-VL)
  --image FILE              a picture for the prompt (PNG, JPEG, WebP), with --mmproj; repeat for
                            more. Images put the prompt in the chat template (as -cnv), before its text
  --image-max-tokens N      the most tokens one image becomes (default 256; each is 32 x 32 pixels)

Aether's own:
  --cores LIST              the cores as a list (2-7)
  --cpu-prompt              with the GPU: the prompt on the CPU, decode on the GPU
  --cpu-decode              with the GPU or the DSP: the prompt there, decode on the CPU (Gemma 4, LFM3)
  --mmproj-gpu              the mmproj's encoders (images, audio) on the GPU, the LM on -dev
  --hide-reasoning          keep a <think> span out of the output
  --lookup K                prompt-lookup decoding with up to K draft tokens
  --loops N                 a looped model (Dory2): loops per token, 1 to 4 (default: the file's; also
                            llama.cpp's --override-kv dory2.num_loops=int:N)
  --expert-cache MB         a mixture-of-experts model (MiniCPM5): its experts read from the
                            file through a cache of MB megabytes (default: all mapped)
  --expert-pack FILE        with --expert-cache: read them from FILE (`aether pack-experts`), one read an expert
  --expert-predictor FILE   with --expert-cache: a trained predictor of the experts to read ahead (same output)

Accepted and ignored (with a warning): --mlock, --no-mmap, -fa, -b, -ub, --jinja, --log-disable";

pub fn main(items: Vec<String>) {
    let mut args = Args::new("run", items);
    let mut dev = Device::default();
    let (mut model, mut draft) = (None::<PathBuf>, None::<PathBuf>);
    let (mut prompt, mut file) = (None::<String>, None::<PathBuf>);
    let (mut n_predict, mut ctx) = (-1i64, 4096usize);
    let mut opts = GenerateOptions { echo: true, ..Default::default() };
    let (mut escape, mut reverse) = (true, Vec::<String>::new());
    let mut last_n = 64i64;
    let (mut mmproj, mut image_files, mut image_max_tokens) = (None::<PathBuf>, Vec::<PathBuf>::new(), 256usize);
    let mut cache = CacheType::default();
    let mut loops = None::<usize>;
    let mut experts = None::<usize>;
    let mut pack = None::<PathBuf>;
    let mut predictor = None::<PathBuf>;
    while let Some(flag) = args.next() {
        if dev.take(&flag, &mut args) || cache.take(&flag, &mut args) || args.ignored(&flag) || sampling(&flag, &mut args, &mut opts, &mut last_n) {
            continue;
        }
        match flag.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return;
            }
            "-m" | "--model" => model = Some(args.value(&flag).into()),
            "-p" | "--prompt" => prompt = Some(args.value(&flag)),
            "-f" | "--file" => file = Some(args.value(&flag).into()),
            "-n" | "--n-predict" | "--predict" => n_predict = args.parse(&flag),
            "-c" | "--ctx-size" => ctx = args.parse(&flag),
            "-s" | "--seed" => {
                // -1 (llama.cpp's "random") is our 0, "from the clock".
                let s: i64 = args.parse(&flag);
                opts.seed = if s < 0 { 0 } else { s as u64 };
            }
            "-cnv" | "--conversation" => opts.chat = true,
            "-no-cnv" | "--no-conversation" | "-st" | "--single-turn" => {}
            "-sys" | "--system-prompt" => opts.system = Some(args.value(&flag)),
            "-r" | "--reverse-prompt" => reverse.push(args.value(&flag)),
            "--no-display-prompt" => opts.echo = false,
            "-e" | "--escape" => escape = true,
            "--no-escape" => escape = false,
            "--reasoning-budget" => {
                let b: i64 = args.parse(&flag);
                opts.thinking = match b {
                    0 => Some(false),
                    b if b < 0 => None,
                    _ => args.fail("--reasoning-budget: only 0 (off) and -1 (the family's default) are supported"),
                };
            }
            "-md" | "--model-draft" => draft = Some(args.value(&flag).into()),
            "--draft-max" | "--draft" | "--draft-n" => opts.draft_k = args.parse(&flag),
            "--hide-reasoning" => opts.hide_think = true,
            "--lookup" => opts.lookup = args.parse(&flag),
            "--loops" | "--override-kv" => loops = Some(args.loops(&flag)),
            "--expert-cache" => experts = Some(args.parse::<usize>(&flag) << 20),
            "--expert-pack" => pack = Some(args.value(&flag).into()),
            "--expert-predictor" => predictor = Some(args.value(&flag).into()),
            "--mmproj" => mmproj = Some(args.value(&flag).into()),
            "--image" => image_files.push(args.value(&flag).into()),
            "--image-max-tokens" => image_max_tokens = args.parse(&flag),
            "-i" | "--interactive" | "-if" | "--interactive-first" => {
                args.fail(&format!("{flag}: interactive mode is not supported yet; -cnv answers one prompt"))
            }
            _ => args.unknown(&flag),
        }
    }
    let model_path = model.unwrap_or_else(|| args.fail("-m MODEL is required"));
    // The sampler's own checks, before the model is loaded.
    if let Err(e) = check_sampling(&opts) {
        args.fail(&e.to_string());
    }
    if (opts.lookup > 0 || draft.is_some()) && (opts.min_p > 0.0 || !penalties_off(&opts, last_n)) {
        args.fail("--min-p and the penalties are not supported with --lookup or -md yet");
    }
    let mut prompt = match (prompt, file) {
        (Some(_), Some(_)) => args.fail("give -p or -f, not both"),
        (Some(p), None) => p,
        (None, Some(f)) => std::fs::read_to_string(&f).unwrap_or_else(|e| {
            eprintln!("aether run: {}: {e}", f.display());
            std::process::exit(1)
        }),
        (None, None) if opts.chat => args.fail("-cnv needs a prompt (-p or -f); interactive mode is not supported yet"),
        (None, None) => String::new(),
    };
    if escape {
        prompt = unescape(&prompt);
        opts.system = opts.system.map(|s| unescape(&s));
    }
    let images: Vec<aether::Image> = image_files.iter().map(|p| crate::images::open(p).unwrap_or_else(|e: String| args.fail(&e))).collect();
    if !images.is_empty() {
        if mmproj.is_none() {
            args.fail("images need the vision encoder: --mmproj FILE");
        }
        opts.chat = true;
    }
    // A chat reply starts after the template; llama.cpp prints no template.
    if opts.chat {
        opts.echo = false;
    }

    let load = LoadOptions {
        backend: dev.backend(),
        // 0 is the model's own length: the load caps the context at it.
        context: if ctx == 0 { usize::MAX } else { ctx },
        draft,
        mmproj,
        image_max_tokens,
        encoders_on_gpu: dev.mmproj_gpu,
        kv_cache: cache.get(&args, LoadOptions::default().kv_cache),
        expert_cache: experts,
        expert_pack: pack,
        expert_predictor: predictor,
        loops,
        ..Default::default()
    };
    let model = Model::load(&model_path, &load).unwrap_or_else(|e| crate::die(e));
    eprintln!("{}", model.summary());
    let mut session = model.session().unwrap_or_else(|e| crate::die(e));
    // -n -1 (and -2) run until the context is full; the run is capped there.
    // max_tokens is the reply's exact token count, as llama.cpp's -n.
    if n_predict == 0 {
        return;
    }
    opts.max_tokens = if n_predict < 0 { session.context() } else { n_predict as usize };
    // --repeat-last-n -1 is the whole context, as in llama.cpp.
    opts.penalties.last_n = if last_n < 0 { session.context() } else { last_n as usize };

    // -r: stop once the output so far contains a reverse prompt. The whole
    // output is searched, so a prompt split across tokens is still found.
    let mut out = std::io::stdout().lock();
    let mut seen = Vec::<u8>::new();
    let echoed = opts.echo;
    let mut first = true;
    let emit = |piece: &[u8]| {
        let ok = out.write_all(piece).and_then(|_| out.flush()).is_ok();
        // The echoed prompt is the first piece: it does not count.
        if std::mem::take(&mut first) && echoed {
            return ok;
        }
        seen.extend_from_slice(piece);
        ok && !reverse.iter().any(|r| contains(&seen, r.as_bytes()))
    };
    let stats = if images.is_empty() {
        session.generate(&prompt, &opts, emit)
    } else {
        // The pictures go in the user's turn, before its text.
        let mut messages: Vec<Message> = opts.system.iter().map(Message::system).collect();
        messages.push(Message::user_with_images(prompt, images));
        session.chat(&messages, &opts, emit)
    }
    .unwrap_or_else(|e| crate::die(e));
    let _ = writeln!(out);
    crate::print_stats(&stats, &session, dev.kind);
    if let Some(x) = model.expert_cache_stats() {
        let need = (x.hits + x.misses).max(1);
        eprintln!(
            "experts: {} hits, {} misses ({:.1} % hits), {} read ahead ({} dropped unread), {:.1} MB read, {:.1} ms waiting for them, {} skipped",
            x.hits,
            x.misses,
            100.0 * x.hits as f64 / need as f64,
            x.prefetched,
            x.cancelled,
            x.bytes_read as f64 / 1e6,
            x.wait_ns as f64 / 1e6,
            x.skipped
        );
    }
}

/// The sampling flags: `--temp`, `--top-k`, `--top-p`, `--min-p` and the
/// penalties. Returns false for any other flag. `--repeat-last-n` goes to
/// `last_n` (-1 is the context, known only once the model is loaded).
fn sampling(flag: &str, args: &mut Args, opts: &mut GenerateOptions, last_n: &mut i64) -> bool {
    match flag {
        "--temp" => opts.temperature = Some(args.parse(flag)),
        "--top-k" => opts.top_k = Some(args.parse(flag)),
        "--top-p" => opts.top_p = Some(args.parse(flag)),
        "--min-p" => opts.min_p = args.parse(flag),
        "--repeat-penalty" => opts.penalties.repeat = args.parse(flag),
        "--frequency-penalty" => opts.penalties.frequency = args.parse(flag),
        "--presence-penalty" => opts.penalties.presence = args.parse(flag),
        "--repeat-last-n" => {
            *last_n = args.parse(flag);
            if *last_n < -1 {
                args.fail(&format!("--repeat-last-n {last_n}: give N >= 0, or -1 for the context"));
            }
        }
        _ => return false,
    }
    true
}

/// The values the library would reject at generation, checked by a
/// sampler of the same settings.
fn check_sampling(opts: &GenerateOptions) -> Result<(), aether::Error> {
    let mut s = Sampler::new(opts.temperature.unwrap_or(1.0), opts.top_p.unwrap_or(1.0), opts.top_k.unwrap_or(0), 1)?;
    s.set_min_p(opts.min_p)?;
    s.set_penalties(opts.penalties)
}

/// True when the penalties change nothing (llama.cpp's neutral values).
fn penalties_off(opts: &GenerateOptions, last_n: i64) -> bool {
    let p = opts.penalties;
    last_n == 0 || (p.repeat == 1.0 && p.frequency == 0.0 && p.presence == 0.0)
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && hay.windows(needle.len()).any(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `sampling` over a command line, as `main`'s loop does.
    fn parse(line: &[&str]) -> (GenerateOptions, i64) {
        let mut args = Args::new("run", line.iter().map(|s| s.to_string()));
        let (mut opts, mut last_n) = (GenerateOptions::default(), 64i64);
        while let Some(flag) = args.next() {
            assert!(sampling(&flag, &mut args, &mut opts, &mut last_n), "{flag} not taken");
        }
        (opts, last_n)
    }

    #[test]
    fn sampling_flags_reach_the_options() {
        let (o, n) = parse(&[
            "--temp",
            "0.7",
            "--top-k",
            "40",
            "--top-p",
            "0.95",
            "--min-p",
            "0.05",
            "--repeat-penalty",
            "1.1",
            "--frequency-penalty",
            "0.2",
            "--presence-penalty",
            "0.3",
            "--repeat-last-n",
            "128",
        ]);
        assert_eq!((o.temperature, o.top_k, o.top_p, o.min_p), (Some(0.7), Some(40), Some(0.95), 0.05));
        assert_eq!((o.penalties.repeat, o.penalties.frequency, o.penalties.presence, n), (1.1, 0.2, 0.3, 128));
        assert!(check_sampling(&o).is_ok());
        assert!(!penalties_off(&o, n));
    }

    #[test]
    fn neutral_values_are_off() {
        let (o, n) = parse(&["--min-p", "0", "--repeat-penalty", "1", "--frequency-penalty", "0", "--presence-penalty", "0"]);
        assert_eq!(o.min_p, 0.0);
        assert!(penalties_off(&o, n) && check_sampling(&o).is_ok());
        // A penalty with no window to look at is off too.
        let (o, n) = parse(&["--repeat-penalty", "1.3", "--repeat-last-n", "0"]);
        assert!(penalties_off(&o, n));
        assert_eq!(parse(&["--repeat-last-n", "-1"]).1, -1);
    }

    #[test]
    fn out_of_range_values_are_caught_before_the_load() {
        assert!(check_sampling(&parse(&["--min-p", "1.5"]).0).is_err());
        assert!(check_sampling(&parse(&["--repeat-penalty", "0"]).0).is_err());
        assert!(check_sampling(&parse(&["--frequency-penalty", "inf"]).0).is_err());
        assert!(check_sampling(&parse(&["--temp", "-1"]).0).is_err());
    }

    #[test]
    fn other_flags_are_left_alone() {
        let mut args = Args::new("run", ["8".to_string()]);
        let (mut o, mut n) = (GenerateOptions::default(), 64);
        assert!(!sampling("-n", &mut args, &mut o, &mut n));
        assert_eq!(args.next().as_deref(), Some("8"));
    }
}
