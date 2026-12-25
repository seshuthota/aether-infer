//! `aether quantize` and `aether imatrix`, with the flags of
//! `llama-quantize` and `llama-imatrix`. The older `aether-quantize` and
//! `aether-imatrix` binaries do the same with their positional arguments,
//! and stay for one release.
//!
//!   aether quantize --pure --imatrix imatrix.gguf model-f32.gguf model-q4_0.gguf Q4_0
//!   aether imatrix -m model-f32.gguf -f calibration.txt -o imatrix.gguf -c 512 --chunks 100

use crate::args::{Args, Device, Kind};
use aether::format::imatrix::Imatrix;
use aether::format::quantize::{Override, Recipe, quantize_with};
use aether::model::qwen3tts::{TtsImatrix, write_gguf};
use aether::session::Session;
use aether::weight::Format;
use std::path::{Path, PathBuf};
use std::time::Instant;

const QUANTIZE_HELP: &str = "usage: aether quantize [--imatrix FILE] [--pure] [--tensor-type NAME=TYPE]... IN.gguf OUT.gguf TYPE [NTHREADS]

llama.cpp's flags (llama-quantize):
  --imatrix FILE   importance matrix (a GGUF from llama-imatrix or aether imatrix)
  --pure           every matrix in TYPE (Q4_0 and Q5_0 are always made pure here)
  --tensor-type NAME=TYPE    the matrices whose name contains NAME (plain text, not
                   a regular expression) in Q4_K, Q6_K, Q8_0, Q4_0 or Q5_0; repeatable
  --output-tensor-type TYPE  the same for output.weight
  TYPE             Q8_0, Q4_0, Q5_0 or Q4_K_M (any case)

For the same input, the file is the same byte for byte as llama-quantize's
(--pure for the plain types). NTHREADS is accepted and ignored.

With a Qwen3-TTS checkpoint directory as IN, OUT is one GGUF with the whole
text-to-speech model (talker, code predictor, codec, tokenizer) that
aether speak -m OUT.gguf and the libraries load in place; TYPE is F32, Q8_0,
Q5_0, Q4_0 or Q4_K_M, and --imatrix takes the file aether imatrix -m DIR made:

  aether quantize --imatrix DIR/imatrix.gguf DIR qwen3-tts-0.6b-q4_k_m.gguf Q4_K_M";

pub fn main(items: Vec<String>) {
    let mut args = Args::new("quantize", items);
    let (mut imatrix, mut pure) = (None::<String>, false);
    let mut overrides = Vec::new();
    let mut positional = Vec::new();
    while let Some(a) = args.next() {
        match a.as_str() {
            "-h" | "--help" => {
                println!("{QUANTIZE_HELP}");
                return;
            }
            "--imatrix" => imatrix = Some(args.value(&a)),
            "--pure" => pure = true,
            "--tensor-type" | "--output-tensor-type" => {
                let v = args.value(&a);
                let made = if a == "--output-tensor-type" {
                    Override::parse_type(&v).map(Override::Output)
                } else {
                    v.split_once('=').filter(|(n, _)| !n.is_empty()).and_then(|(n, t)| Some(Override::Named(n.into(), Override::parse_type(t)?)))
                };
                overrides.push(made.unwrap_or_else(|| args.fail(&format!("{a} {v}: expected Q4_K, Q6_K, Q8_0, Q4_0 or Q5_0"))));
            }
            _ if a.starts_with('-') && a.len() > 1 => args.unknown(&a),
            _ => positional.push(a),
        }
    }
    let (input, output, ty) = match &positional[..] {
        [i, o, t] => (i, o, t),
        [i, o, t, n] if n.parse::<usize>().is_ok() => {
            eprintln!("aether quantize: ignoring NTHREADS {n}: the quantizer picks its own threads");
            (i, o, t)
        }
        _ => args.fail("expected IN.gguf OUT.gguf TYPE"),
    };
    if Path::new(input).join("speech_tokenizer").is_dir() {
        if !overrides.is_empty() {
            args.fail("--tensor-type and --output-tensor-type do not apply to a Qwen3-TTS checkpoint");
        }
        let format = Format::parse(ty).unwrap_or_else(|| args.fail(&format!("type {ty}: expected F32, Q8_0, Q5_0, Q4_0 or Q4_K_M")));
        let im = imatrix.as_ref().map(|p| TtsImatrix::open(p).unwrap_or_else(|e| crate::fail(Path::new(p), e)));
        let t = Instant::now();
        if let Err(e) = write_gguf(Path::new(input), Path::new(output), format, im.as_ref(), true) {
            eprintln!("aether quantize: {input} -> {output}: {e}");
            std::process::exit(1)
        }
        let mb = std::fs::metadata(output).map_or(0, |m| m.len()) / 1_000_000;
        eprintln!("{output}: Qwen3-TTS {ty}{}, {mb} MB, in {:.1} s", if im.is_some() { " with the imatrix" } else { "" }, t.elapsed().as_secs_f64());
        return;
    }
    let recipe = Recipe::parse(ty).unwrap_or_else(|| args.fail(&format!("type {ty}: expected Q8_0, Q4_0, Q5_0 or Q4_K_M")));
    match recipe {
        Recipe::Q4KM if pure => args.fail("--pure with Q4_K_M (every matrix in Q4_K) is not supported; drop --pure for llama.cpp's Q4_K_M mix"),
        // Q8_0 comes out the same with or without --pure (checked on
        // SmolLM2); Q4_0 and Q5_0 do not.
        Recipe::Pure(f) if !pure && f != Format::Q8_0 => {
            eprintln!("aether quantize: {ty} makes every matrix {ty}, as llama-quantize --pure does (without --pure, llama.cpp puts a few tensors in Q6_K)")
        }
        _ => {}
    }
    let im = imatrix.as_ref().map(|p| (Imatrix::open(p).unwrap_or_else(|e| crate::fail(Path::new(p), e)), p.as_str()));
    let t = Instant::now();
    if let Err(e) = quantize_with(Path::new(input), Path::new(output), recipe, &overrides, im.as_ref().map(|(im, p)| (im, *p))) {
        eprintln!("aether quantize: {input} -> {output}: {e}");
        std::process::exit(1)
    }
    eprintln!("{output}: {recipe:?} in {:.1} s", t.elapsed().as_secs_f64());
}

const IMATRIX_HELP: &str = "usage: aether imatrix -m MODEL -f TEXT [-o OUT.gguf] [flags]

llama.cpp's flags (llama-imatrix):
  -m, --model PATH     the f32 (or f16) model the quantized one will be made from
  -f, --file FILE      calibration text
  -o, --output FILE    where to write the matrix, in llama-imatrix's GGUF format (default imatrix.gguf)
  -c, --ctx-size N     chunk length (default 512)
  --chunks N           use only the first N chunks (default: all)
  -t, --threads N / -C, --cpu-mask M / --cores LIST   the CPU threads

With a Qwen3-TTS checkpoint directory as the model, each non-empty line of
the text is spoken (the voices in turn) and the matrix covers the talker and
the code predictor: aether speak -q q4_0 --imatrix OUT.gguf uses it.";

pub fn imatrix(items: Vec<String>) {
    let mut args = Args::new("imatrix", items);
    let mut dev = Device::default();
    let (mut model, mut file, mut out) = (None::<PathBuf>, None::<PathBuf>, PathBuf::from("imatrix.gguf"));
    let (mut ctx, mut chunks) = (512usize, usize::MAX);
    while let Some(flag) = args.next() {
        if dev.take(&flag, &mut args) || args.ignored(&flag) {
            continue;
        }
        match flag.as_str() {
            "-h" | "--help" => {
                println!("{IMATRIX_HELP}");
                return;
            }
            "-m" | "--model" => model = Some(args.value(&flag).into()),
            "-f" | "--file" => file = Some(args.value(&flag).into()),
            "-o" | "--output" | "--output-file" => out = args.value(&flag).into(),
            "-c" | "--ctx-size" => ctx = args.parse(&flag),
            "--chunks" => {
                let n: i64 = args.parse(&flag);
                chunks = if n < 0 { usize::MAX } else { n as usize };
            }
            _ => args.unknown(&flag),
        }
    }
    if dev.kind != Kind::Cpu {
        args.fail("the importance matrix is collected on the CPU");
    }
    let model = model.unwrap_or_else(|| args.fail("-m MODEL is required"));
    let file = file.unwrap_or_else(|| args.fail("-f TEXT is required"));
    if model.join("speech_tokenizer").is_dir() {
        let text = std::fs::read_to_string(&file).unwrap_or_else(|e| crate::fail(&file, e));
        let lines: Vec<String> = text.lines().map(String::from).collect();
        let tts = aether::Synthesizer::load(&model, &dev.backend()).unwrap_or_else(|e| crate::die(e));
        let t = Instant::now();
        let frames = tts.collect_imatrix(&lines, &out).unwrap_or_else(|e| crate::die(e));
        eprintln!("{}: {frames} frames of speech in {:.1} s", out.display(), t.elapsed().as_secs_f64());
        return;
    }
    let cores = dev.cpu_cores();
    let mut s = Session::open(&model, None, ctx, Format::F32, Some(&cores)).unwrap_or_else(|e| crate::fail(&model, e));
    let tokens = s.text.encode(&std::fs::read_to_string(&file).unwrap_or_else(|e| crate::fail(&file, e)));
    let t = Instant::now();
    let mut im = Imatrix::collect(&mut s.model, &tokens, s.text.chunk_bos(), ctx, chunks);
    im.datasets = vec![file.display().to_string()];
    let out_s = out.display().to_string();
    im.write(&out_s).unwrap_or_else(|e| crate::fail(&out, e));
    eprintln!("{out_s}: {} matrices, {} chunks of {ctx} in {:.1} s", im.len(), im.chunks, t.elapsed().as_secs_f64());
}
