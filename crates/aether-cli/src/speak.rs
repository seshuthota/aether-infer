//! `aether speak`: text to speech with Qwen3-TTS, written to a WAV file
//! (llama.cpp's `llama-tts` names the same flags: `-p`, `-o`).
//!
//!   aether speak -m Qwen3-TTS-12Hz-0.6B-CustomVoice/ -p "Hello there." -o hello.wav
//!   aether speak -m DIR -f story.txt --voice vivian -l zh -o story.wav
//!   aether speak -m LFM3-Audio-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-Audio-2B-Q8_0.gguf -p "Hello there." --voice male
//!   aether speak -m LFM3-Audio-2B-Q4_K_M.gguf --mmproj MMPROJ --chat -p "What is the capital of France?" -o reply.wav

use crate::args::{Args, CacheType, Device, Kind};
use aether::{Audio, Format, GenerateOptions, KvCache, LoadOptions, Message, Model, SpeakOptions, SpeechEvent, Synthesizer, SynthesizerOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

const HELP: &str = "usage: aether speak -m MODEL (-p TEXT | -f FILE) [-o OUT.wav] [flags]

Speaks text with Qwen3-TTS or LFM3-Audio, and writes 24 kHz mono 16-bit WAV.
For Qwen3-TTS, MODEL is the GGUF aether quantize made from a checkpoint (what
an app ships), or the checkpoint directory itself
(Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice, with its speech_tokenizer/). For
LFM3-Audio, MODEL is its GGUF and --mmproj its audio mmproj; the voices are
female and male, the sampling defaults the model card's (temperature 1,
top-k 128, repetition penalty 1.1).

  -m, --model MODEL       the Qwen3-TTS GGUF or checkpoint directory, or LFM3-Audio's GGUF
  --mmproj FILE           LFM3-Audio's audio mmproj (with the speech generator)
  -p, --prompt TEXT       the text to speak
  -f, --file FILE         ... or read it from a file
  -o, --output FILE       the WAV file (default output.wav)
  --voice NAME            a preset voice (default: the first; --list-voices)
  -l, --language LANG     english, chinese, ... or en, zh, ... (default auto; LFM3-Audio:
                          american english)
  --temp F                temperature, 0 = greedy (default 0.9; LFM3-Audio 1.0)
  --top-k N               top-k (default 50; LFM3-Audio 128)
  --top-p F               top-p (default 1.0: off)
  --repeat-penalty F      on the first code of each frame (default 1.05; LFM3-Audio: on
                          every codebook, 1.1)
  -s, --seed N            random seed (default: from the clock)
  --max-seconds F         stop after this much audio
  -q FORMAT               a directory's talker and code predictor quantized at load time:
                          f32 (default), q8_0, q5_0, q4_0 or q4_k_m (a GGUF is already quantized)
  --imatrix FILE          quantize -q with this importance matrix (aether imatrix -m DIR)
  -ctk, -ctv T            KV cache format: f32 (default), f16 or q8_0 (one for both)
  --list-voices           print the voices and languages, then exit
  --chat                  LFM3-Audio: answer the text (or --audio) as a voice chat, text and
                          speech interleaved; the text on stdout, the speech in -o
  --audio FILE            with --chat: the question spoken (a 16 kHz WAV), before -p's text if any
  -n, --n-predict N       with --chat: the most text tokens and frames (default 1024)
  -t, --threads N         CPU threads, one per core
  -C, --cpu-mask M        the cores, as a hex mask
  --cores LIST            the cores as a list (2-7)
  -dev, --device DEV      cpu, gpu or dsp (LFM3-Audio's LM, with --mmproj)
  --mmproj-gpu            LFM3-Audio's audio encoder on the GPU, the LM on -dev
  --cpu-decode            with -dev gpu or dsp: the prompt there, the LM's steps on the CPU

The CPU runs this command.";

pub fn main(items: Vec<String>) {
    let mut args = Args::new("speak", items);
    let mut dev = Device::default();
    let (mut model, mut text, mut file, mut out, mut list) = (None::<PathBuf>, None::<String>, None::<PathBuf>, PathBuf::from("output.wav"), false);
    let mut mmproj = None::<PathBuf>;
    let (mut chat, mut question, mut n_predict) = (false, None::<PathBuf>, 1024usize);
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
            "--mmproj" => mmproj = Some(args.value(&flag).into()),
            "--chat" => chat = true,
            "--audio" => question = Some(args.value(&flag).into()),
            "-n" | "--n-predict" => n_predict = args.parse(&flag),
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
    // LFM3-Audio's LM runs on the GPU (the depth decoder and the codec on
    // the CPU); Qwen3-TTS on the CPU only, for now.
    if dev.kind != Kind::Cpu && mmproj.is_none() {
        args.fail("off the CPU, speech runs LFM3-Audio's LM on the GPU or the DSP (-m with --mmproj) only, for now");
    }
    let model = model.unwrap_or_else(|| args.fail("-m MODEL is required"));
    load.kv_cache = cache.get(&args, KvCache::F32);
    let start = Instant::now();
    if (chat || question.is_some()) && mmproj.is_none() {
        args.fail("--chat and --audio need LFM3-Audio (-m and --mmproj)");
    }
    let lfm3 = mmproj.map(|mm| {
        if load.format != Format::F32 || load.imatrix.is_some() {
            args.fail("-q and --imatrix are Qwen3-TTS's; LFM3-Audio's GGUF is already quantized");
        }
        // The context holds the prompt and the frames (12.5 a second).
        Model::load(&model, &LoadOptions { backend: dev.backend(), context: 4096, mmproj: Some(mm), encoders_on_gpu: dev.mmproj_gpu, ..Default::default() })
            .unwrap_or_else(|e| crate::die(e))
    });
    if chat {
        let text = text.unwrap_or_default();
        let audio = question.map(|f| {
            let bytes = std::fs::read(&f).unwrap_or_else(|e| args.fail(&format!("{}: {e}", f.display())));
            let wav = crate::wav::read(&bytes).unwrap_or_else(|e| args.fail(&format!("{}: {e}", f.display())));
            Audio::new(wav.rate, wav.samples).unwrap_or_else(|e| args.fail(&format!("{}: {e}", f.display())))
        });
        if text.is_empty() && audio.is_none() {
            args.fail("--chat needs a question: -p TEXT or --audio FILE");
        }
        let model = lfm3.expect("checked above");
        return voice_chat(&model, Message::user_with_audio(text, audio.into_iter().collect()), &opts, n_predict, &out, start.elapsed());
    }
    let tts = match lfm3 {
        None => Synthesizer::load_with(&model, &dev.backend(), &load),
        Some(m) => Synthesizer::from_model(&m),
    }
    .unwrap_or_else(|e| crate::die(e));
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

/// `--chat`: one interleaved reply to `question`, the text printed as it
/// comes, the speech written to `out`; the times to the first text and the
/// first audio on stderr.
fn voice_chat(model: &Model, question: Message, opts: &SpeakOptions, n_predict: usize, out: &PathBuf, loaded: std::time::Duration) {
    let mut s = model.session().unwrap_or_else(|e| crate::die(e));
    let speech = SpeakOptions { voice: None, language: None, max_seconds: None, ..opts.clone() };
    let greedy = GenerateOptions { temperature: Some(0.0), max_tokens: n_predict, seed: opts.seed, ..Default::default() };
    let t0 = Instant::now();
    let (mut first_text, mut first_audio, mut samples) = (None, None, Vec::new());
    let stats = s
        .chat_speech(&[question], &greedy, &speech, &mut |e| {
            match e {
                SpeechEvent::Text(b) => {
                    first_text.get_or_insert(t0.elapsed());
                    let mut o = std::io::stdout();
                    let _ = o.write_all(b).and_then(|_| o.flush());
                }
                SpeechEvent::Audio(a) => {
                    first_audio.get_or_insert(t0.elapsed());
                    samples.extend_from_slice(a);
                }
            }
            true
        })
        .unwrap_or_else(|e| crate::die(e));
    println!();
    let took = t0.elapsed().as_secs_f64();
    if let Err(e) = std::fs::write(out, crate::wav::write(24000, &samples)) {
        eprintln!("{}: {e}", out.display());
        std::process::exit(1);
    }
    let secs = samples.len() as f64 / 24000.0;
    let ms = |d: Option<std::time::Duration>| d.map_or(0.0, |d| d.as_secs_f64() * 1e3);
    eprintln!(
        "speak --chat: {}: {secs:.2} s of speech in {took:.2} s ({:.2}x real time); prompt {} tokens in {:.0} ms; first text after {:.0} ms, first audio after {:.0} ms; {} slots; loaded in {:.1} s",
        out.display(),
        secs / took.max(1e-9),
        stats.prefill_tokens,
        stats.prefill.as_secs_f64() * 1e3,
        ms(first_text),
        ms(first_audio),
        stats.decode_tokens,
        loaded.as_secs_f64()
    );
}
