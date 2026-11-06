//! `aether run`: generate text with llama.cpp's flags, as `llama-completion`
//! (`llama-cli -no-cnv`) and `llama-simple` do.
//!
//!   aether run -m qwen2.5-0.5b-q4_0.gguf -p "The capital of France is" -n 64 --temp 0
//!   aether run -m qwen2.5-0.5b-q4_0.gguf -cnv -p "Why is the sky blue?" -t 6
//!
//! The differences from llama.cpp are in `docs/llama-cpp-migration.md`.

use crate::args::{Args, Device, unescape};
use aether::{GenerateOptions, LoadOptions, Model};
use std::io::Write;
use std::path::PathBuf;

const HELP: &str = "usage: aether run -m MODEL [-p PROMPT | -f FILE] [flags]

llama.cpp's flags (llama-completion / llama-cli -no-cnv):
  -m, --model PATH          GGUF file, Hugging Face directory or llama2.c .bin
  -p, --prompt TEXT         the prompt (\\n and the other escapes are read, as -e does)
  -f, --file FILE           read the prompt from FILE
  -n, --n-predict N         tokens to generate (default -1: until the context is full)
  -c, --ctx-size N          context positions (default 4096; 0 = the model's own)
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
  --min-p F, --repeat-penalty F, --presence-penalty F, --frequency-penalty F
                            accepted at their neutral values only (0, 1, 0, 0):
                            the sampler does not have them yet

Aether's own:
  --cores LIST              the cores as a list (2-7)
  --cpu-prompt              with the GPU: the prompt on the CPU, decode on the GPU
  --hide-reasoning          keep a <think> span out of the output
  --lookup K                prompt-lookup decoding with up to K draft tokens

Accepted and ignored (with a warning): --mlock, --no-mmap, -fa, -b, -ub, --jinja, --log-disable";

pub fn main(items: Vec<String>) {
    let mut args = Args::new("run", items);
    let mut dev = Device::default();
    let (mut model, mut draft) = (None::<PathBuf>, None::<PathBuf>);
    let (mut prompt, mut file) = (None::<String>, None::<PathBuf>);
    let (mut n_predict, mut ctx) = (-1i64, 4096usize);
    let mut opts = GenerateOptions { echo: true, ..Default::default() };
    let (mut escape, mut reverse) = (true, Vec::<String>::new());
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
            "-p" | "--prompt" => prompt = Some(args.value(&flag)),
            "-f" | "--file" => file = Some(args.value(&flag).into()),
            "-n" | "--n-predict" | "--predict" => n_predict = args.parse(&flag),
            "-c" | "--ctx-size" => ctx = args.parse(&flag),
            "--temp" => opts.temperature = Some(args.parse(&flag)),
            "--top-k" => opts.top_k = Some(args.parse(&flag)),
            "--top-p" => opts.top_p = Some(args.parse(&flag)),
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
            "--min-p" | "--repeat-penalty" | "--presence-penalty" | "--frequency-penalty" => {
                let v: f32 = args.parse(&flag);
                let neutral = if flag == "--repeat-penalty" { 1.0 } else { 0.0 };
                if v != neutral {
                    args.fail(&format!("{flag} {v}: the sampler has no {} yet; only {neutral} (off) is accepted", flag.trim_start_matches("--")));
                }
            }
            "-i" | "--interactive" | "-if" | "--interactive-first" => {
                args.fail(&format!("{flag}: interactive mode is not supported yet; -cnv answers one prompt"))
            }
            _ => args.unknown(&flag),
        }
    }
    let model_path = model.unwrap_or_else(|| args.fail("-m MODEL is required"));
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
    // A chat reply starts after the template; llama.cpp prints no template.
    if opts.chat {
        opts.echo = false;
    }

    let load = LoadOptions {
        backend: dev.backend(),
        // 0 is the model's own length: the load caps the context at it.
        context: if ctx == 0 { usize::MAX } else { ctx },
        draft,
        ..Default::default()
    };
    let model = Model::load(&model_path, &load).unwrap_or_else(|e| crate::die(e));
    eprintln!("{}", model.summary());
    let mut session = model.session();
    // -n -1 (and -2) run until the context is full; the run is capped there.
    // generate emits max_tokens + 1 tokens (as llama2.c's run: the token
    // that reaches the limit is emitted without its own forward pass), so
    // -n N asks for N - 1 to emit N, as llama.cpp does.
    if n_predict == 0 {
        return;
    }
    opts.max_tokens = if n_predict < 0 { session.context() } else { n_predict as usize - 1 };

    // -r: stop once the output so far contains a reverse prompt. The whole
    // output is searched, so a prompt split across tokens is still found.
    let mut out = std::io::stdout().lock();
    let mut seen = Vec::<u8>::new();
    let echoed = opts.echo;
    let mut first = true;
    let stats = session
        .generate(&prompt, &opts, |piece| {
            let ok = out.write_all(piece).and_then(|_| out.flush()).is_ok();
            // The echoed prompt is the first piece: it does not count.
            if std::mem::take(&mut first) && echoed {
                return ok;
            }
            seen.extend_from_slice(piece);
            ok && !reverse.iter().any(|r| contains(&seen, r.as_bytes()))
        })
        .unwrap_or_else(|e| crate::die(e));
    let _ = writeln!(out);
    crate::print_stats(&stats, &session, dev.kind);
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && hay.windows(needle.len()).any(|w| w == needle)
}
