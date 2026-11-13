//! `aether speak`: text to speech with Qwen3-TTS, written to a WAV file
//! (llama.cpp's `llama-tts` names the same flags: `-p`, `-o`).
//!
//!   aether speak -m Qwen3-TTS-12Hz-0.6B-CustomVoice/ -p "Hello there." -o hello.wav
//!   aether speak -m DIR -f story.txt --voice vivian -l zh -o story.wav

use crate::args::{Args, CacheType, Device, Kind};
use aether::{Format, KvCache, SpeakOptions, Synthesizer, SynthesizerOptions};
use std::path::PathBuf;
use std::time::Instant;

const HELP: &str = "usage: aether speak -m MODEL (-p TEXT | -f FILE) [-o OUT.wav] [flags]

Speaks text with Qwen3-TTS, and writes 24 kHz mono 16-bit WAV. MODEL is the
GGUF aether quantize made from a checkpoint (what an app ships), or the
checkpoint directory itself (Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice, with its
speech_tokenizer/).

  -m, --model MODEL       the Qwen3-TTS GGUF or checkpoint directory
  -p, --prompt TEXT       the text to speak
  -f, --file FILE         ... or read it from a file
  -o, --output FILE       the WAV file (default output.wav)
  --voice NAME            a preset voice (default: the first; --list-voices)
  -l, --language LANG     english, chinese, ... or en, zh, ... (default auto)
  --temp F                temperature, 0 = greedy (default 0.9)
  --top-k N               top-k (default 50)
  --top-p F               top-p (default 1.0: off)
  --repeat-penalty F      on the first code of each frame (default 1.05)
  -s, --seed N            random seed (default: from the clock)
  --max-seconds F         stop after this much audio
  -q FORMAT               a directory's talker and code predictor quantized at load time:
                          f32 (default), q8_0, q5_0, q4_0 or q4_k_m (a GGUF is already quantized)
  --imatrix FILE          quantize -q with this importance matrix (aether imatrix -m DIR)
  -ctk, -ctv T            KV cache format: f32 (default) or f16 (one for both)
  --list-voices           print the voices and languages, then exit
  -t, --threads N         CPU threads, one per core
  -C, --cpu-mask M        the cores, as a hex mask
  --cores LIST            the cores as a list (2-7)

The CPU runs this command.";

pub fn main(items: Vec<String>) {
    let mut args = Args::new("speak", items);
    let mut dev = Device::default();
    let (mut model, mut text, mut file, mut out, mut list) = (None::<PathBuf>, None::<String>, None::<PathBuf>, PathBuf::from("output.wav"), false);
    let mut opts = SpeakOptions::default();
    let mut load = SynthesizerOptions::default();
    let mut cache = CacheType::default();
    while let Some(flag) = args.next() {
        if dev.take(&flag, &mut args) || cache.take(&flag, &mut args) {
            continue;
        }
        match flag.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return;
            }
            "-m" | "--model" => model = Some(args.value(&flag).into()),
            "-p" | "--prompt" => text = Some(args.value(&flag)),
            "-f" | "--file" => file = Some(args.value(&flag).into()),
            "-o" | "--output" => out = args.value(&flag).into(),
            "--voice" => opts.voice = Some(args.value(&flag)),
            "-l" | "--language" => opts.language = Some(args.value(&flag)).filter(|l| l != "auto"),
            "--temp" => opts.temperature = Some(args.parse(&flag)),
            "--top-k" => opts.top_k = Some(args.parse(&flag)),
            "-q" => {
                let v = args.value(&flag);
                load.format = match Format::parse(&v) {
                    Some(f) => f,
                    _ => args.fail(&format!("-q {v}: f32, q8_0, q5_0, q4_0 or q4_k_m")),
                }
            }
            "--top-p" => opts.top_p = Some(args.parse(&flag)),
            "--repeat-penalty" => opts.repetition_penalty = Some(args.parse(&flag)),
            "-s" | "--seed" => opts.seed = args.parse(&flag),
            "--imatrix" => load.imatrix = Some(args.value(&flag).into()),
            "--max-seconds" => opts.max_seconds = Some(args.parse(&flag)),
            "--list-voices" => list = true,
            _ => args.unknown(&flag),
        }
    }
    if dev.kind != Kind::Cpu {
        args.fail("the CPU runs speech synthesis for now");
    }
    let model = model.unwrap_or_else(|| args.fail("-m MODEL is required"));
    load.kv_cache = cache.get(&args, KvCache::F32);
    let start = Instant::now();
    let tts = Synthesizer::load_with(&model, &dev.backend(), &load).unwrap_or_else(|e| crate::die(e));
    if list {
        println!("voices: {}", tts.voices().join(", "));
        println!("languages: auto, {}", tts.languages().join(", "));
        return;
    }
    let text = match (text, file) {
        (Some(t), None) => t,
        (None, Some(f)) => std::fs::read_to_string(&f).unwrap_or_else(|e| args.fail(&format!("{}: {e}", f.display()))),
        (Some(_), Some(_)) => args.fail("-p and -f both give the text; use one"),
        (None, None) => args.fail("-p TEXT or -f FILE is required"),
    };
    let loaded = start.elapsed();
    let t0 = Instant::now();
    let mut first = None;
    let audio = tts
        .speak(text.trim(), &opts, &mut |_| {
            first.get_or_insert(t0.elapsed());
            true
        })
        .unwrap_or_else(|e| crate::die(e));
    let took = t0.elapsed().as_secs_f64();
    std::fs::write(&out, crate::wav::write(audio.rate, &audio.samples)).unwrap_or_else(|e| args.fail(&format!("{}: {e}", out.display())));
    let secs = audio.seconds();
    eprintln!(
        "speak: {}: {secs:.2} s of audio in {took:.2} s ({:.2}x real time); first audio after {:.0} ms; loaded in {:.1} s",
        out.display(),
        secs / took.max(1e-9),
        first.map_or(0.0, |d| d.as_secs_f64() * 1e3),
        loaded.as_secs_f64()
    );
}
