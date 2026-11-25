//! `aether transcribe`: speech to text with Whisper, whisper.cpp's common
//! flags.
//!
//!   aether transcribe -m whisper-base/ -f clip.wav
//!   aether transcribe -m whisper-small/ -f talk.wav -l de -tr
//!   aether transcribe -m LFM3-Audio-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-Audio-2B-Q8_0.gguf -f clip.wav -l en

use crate::args::{Args, Device, Kind};
use aether::{Audio, LoadOptions, Model, TranscribeOptions, Transcriber};
use std::path::PathBuf;

const HELP: &str = "usage: aether transcribe -m MODEL -f AUDIO.wav [flags]

Transcribes speech with Whisper or Moonshine Streaming (a Hugging Face
checkpoint directory: openai/whisper-tiny, -base, -small), or with
LFM3-Audio (its GGUF and audio mmproj, --mmproj). The audio is a WAV file at 16 kHz,
mono or more channels (averaged); convert anything else first, e.g.

  ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav

Prints each segment with its times, as whisper.cpp does, or the text alone
with -nt. Whisper decodes long audio 30 seconds at a time; LFM3-Audio gives
one segment over the clip, which must fit the context (12.5 tokens a
second).

  -m, --model PATH        the Whisper / Moonshine checkpoint directory, or
                          the LFM3-Audio GGUF
  --mmproj FILE           LFM3-Audio's audio mmproj GGUF
  -c, --ctx-size N        LFM3-Audio's context in tokens (default 4096:
                          about 5 minutes of audio)
  -f, --file FILE         the audio (a WAV file); may be repeated
  -l, --language LANG     the spoken language (en, de, ...; default auto:
                          Whisper detects it from the first 30 seconds)
  -tr, --translate        translate into English (LFM3-Audio needs -l)
  -nt, --no-timestamps    print the text only
  -t, --threads N         CPU threads, one per core
  -C, --cpu-mask M        the cores, as a hex mask
  --cores LIST            the cores as a list (2-7)
  -dev, --device DEV      cpu, gpu or dsp (LFM3-Audio's LM; Whisper's encoder)
  --mmproj-gpu            LFM3-Audio's audio encoder on the GPU, the LM on -dev
";

/// `hh:mm:ss.mmm`, whisper.cpp's segment times.
fn clock(t: f64) -> String {
    let ms = (t * 1000.0).round() as u64;
    format!("{:02}:{:02}:{:02}.{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

pub fn main(items: Vec<String>) {
    let mut args = Args::new("transcribe", items);
    let mut dev = Device::default();
    let (mut model, mut files, mut language, mut translate, mut no_ts) = (None::<PathBuf>, Vec::<PathBuf>::new(), None::<String>, false, false);
    let (mut mmproj, mut context) = (None::<PathBuf>, 4096usize);
    while let Some(flag) = args.next() {
        if dev.take(&flag, &mut args) {
            continue;
        }
        match flag.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return;
            }
            "-m" | "--model" => model = Some(args.value(&flag).into()),
            "--mmproj" => mmproj = Some(args.value(&flag).into()),
            "-c" | "--ctx-size" => context = args.parse(&flag),
            "-f" | "--file" => files.push(args.value(&flag).into()),
            "-l" | "--language" => language = Some(args.value(&flag)),
            "-tr" | "--translate" => translate = true,
            "-nt" | "--no-timestamps" => no_ts = true,
            _ => args.unknown(&flag),
        }
    }
    // The GPU: Whisper's encoder, or LFM3-Audio's LM and encoder (with
    // --mmproj); the DSP: LFM3-Audio's LM. The library refuses the rest.
    if dev.kind == Kind::Dsp && mmproj.is_none() {
        args.fail("on the DSP, speech recognition runs LFM3-Audio (-m with --mmproj) only");
    }
    let model = model.unwrap_or_else(|| args.fail("-m MODEL is required"));
    if files.is_empty() {
        args.fail("-f AUDIO.wav is required");
    }
    let language = language.filter(|l| l != "auto");
    let whisper = match mmproj {
        None => Transcriber::load(&model, &dev.backend()),
        Some(mm) => {
            Model::load(&model, &LoadOptions { backend: dev.backend(), context, mmproj: Some(mm), encoders_on_gpu: dev.mmproj_gpu, ..Default::default() })
                .and_then(|m| Transcriber::from_model(&m))
        }
    }
    .unwrap_or_else(|e| crate::die(e));
    if let Some(l) = &language
        && !whisper.languages().contains(l)
    {
        args.fail(&format!("-l {l}: not a language this model knows ({})", whisper.languages().join(", ")));
    }
    let opts = TranscribeOptions { language, translate };
    for file in &files {
        let bytes = std::fs::read(file).unwrap_or_else(|e| args.fail(&format!("{}: {e}", file.display())));
        let wav = crate::wav::read(&bytes).unwrap_or_else(|e| args.fail(&format!("{}: {e}", file.display())));
        if wav.rate != 16000 {
            args.fail(&format!("{}: {} Hz; the model takes 16 kHz (ffmpeg -i IN -ar 16000 -ac 1 OUT.wav)", file.display(), wav.rate));
        }
        let audio = Audio::new(wav.rate, wav.samples).unwrap_or_else(|e| args.fail(&format!("{}: {e}", file.display())));
        let t = whisper.transcribe(&audio, &opts).unwrap_or_else(|e| crate::die(e));
        if no_ts {
            println!("{}", t.text.trim());
        } else {
            for s in &t.segments {
                println!("[{} --> {}]  {}", clock(s.start), clock(s.end), s.text.trim());
            }
        }
        let secs = audio.seconds();
        eprintln!(
            "transcribe: {}: {secs:.1} s of audio, language {}, {} segments in {:.2} s ({:.1}x real time)",
            file.display(),
            t.language,
            t.segments.len(),
            t.elapsed.as_secs_f64(),
            secs / t.elapsed.as_secs_f64().max(1e-9)
        );
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn clock_formats_like_whisper_cpp() {
        assert_eq!(super::clock(0.0), "00:00:00.000");
        assert_eq!(super::clock(84.36), "00:01:24.360");
        assert_eq!(super::clock(3723.5), "01:02:03.500");
    }
}
