//! The `live` feature's side: cpal for the microphone and the speaker, and
//! the loop that drives a `DuplexSession` from them (`--replay` swaps the
//! microphone for a 16 kHz WAV played at real time).

use super::{FIRST, FRAME, IN_RATE, Linear, Mic, OUT_RATE, Options, STEP, STEP_MS, Speaker, Step, median_of};
use crate::duplex::{absorb_one, drop_unplayed_murmurs, listening_rows, num, quote, turn_rows, upsample};
use crate::wav;
use aether::{DuplexEvent, DuplexOptions, DuplexSession, Model};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SizedSample};
use std::io::IsTerminal;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// `aether duplex --live`: the microphone's 16 kHz in, the model's 24 kHz
/// out, one 80 ms step at a time. `--replay FILE` plays a WAV as the
/// microphone; the loop, rings and log are the same.
pub(crate) fn run(model: &Model, sidecar: &Path, dup: &DuplexOptions, cfg: &Options) -> Result<(), String> {
    if cfg.buffer_ms == 0 {
        return Err("--buffer 0: the speaker needs a jitter buffer (160 ms is the default)".into());
    }
    let least_late = (FIRST * 1000).div_ceil(IN_RATE as usize) as u32;
    if cfg.max_late_ms < least_late {
        return Err(format!("--max-late {}: the first step reads {least_late} ms of microphone audio", cfg.max_late_ms));
    }
    let seconds = match cfg.seconds {
        Some(s) => Some(Duration::try_from_secs_f64(s).map_err(|_| format!("--seconds {s}: out of range"))?),
        None => None,
    };
    if cfg.seconds.is_none() && cfg.replay.is_none() && !std::io::stdin().is_terminal() {
        return Err("no terminal for the Enter prompt: give --seconds N, or --replay FILE".into());
    }
    let mut session = DuplexSession::open(model, sidecar, dup).map_err(|e| e.message().to_string())?;
    let settings = session.settings();
    let mic = Arc::new(Mic::new(cfg.max_late_ms as usize * IN_RATE as usize / 1000));
    let stop = Arc::new(AtomicBool::new(false));

    let host = cpal::default_host();
    let (replay, input_stream, input_name, input_rate) = match &cfg.replay {
        Some(path) => (Some(open_replay(path, Arc::clone(&mic), Arc::clone(&stop))?), None, path.display().to_string(), IN_RATE),
        None => {
            let (stream, name, rate) = open_mic(&host, cfg.mic.as_deref(), Arc::clone(&mic))?;
            (None, Some(stream), name, rate)
        }
    };
    let (speaker, output_stream, output_name, output_rate) = if cfg.silent {
        (Arc::new(Speaker::new(cfg.buffer_ms, OUT_RATE)), None, "none (--silent)".to_string(), OUT_RATE)
    } else {
        let dev = pick(&host, cfg.speaker.as_deref(), Direction::Out)?;
        let config = output_config(&dev)?;
        let rate = config.sample_rate();
        let speaker = Arc::new(Speaker::new(cfg.buffer_ms, rate));
        let stream = build_output(&dev, config, Arc::clone(&speaker))?;
        stream.play().map_err(|e| format!("{dev}: {e}"))?;
        (speaker, Some(stream), dev.to_string(), rate)
    };
    let mut io = Io { input: input_stream, output: output_stream, replay, input_name, input_rate, output_name, output_rate };
    eprintln!(
        "duplex: live on {} -> {} ({} Hz in, {} Hz out); headphones only, there is no echo cancellation",
        io.input_name, io.output_name, io.input_rate, io.output_rate
    );
    eprintln!(
        "duplex: {}",
        match cfg.seconds {
            Some(s) => format!("stopping after {s:.0} s"),
            None => "press Enter to stop".to_string(),
        }
    );

    if std::io::stdin().is_terminal() {
        let (m, s) = (Arc::clone(&mic), Arc::clone(&stop));
        std::thread::spawn(move || {
            let mut line = String::new();
            let _ = std::io::stdin().read_line(&mut line);
            s.store(true, Ordering::Relaxed);
            m.close();
        });
    }

    let until = seconds.map(|s| Instant::now() + s);
    let (mut turns, mut murmurs, mut listening, mut open) = (Vec::new(), Vec::new(), Vec::new(), None);
    let mut steps: Vec<Step> = Vec::new();
    let (mut mark, mut waited) = (None::<Instant>, Duration::ZERO);
    let (mut step, mut first) = (0usize, true);
    let mut ended = "AUDIO_ENDED";
    let mut failure = None;
    let sound = !cfg.silent;
    while !stop.load(Ordering::Relaxed) && !session.is_closed() && !session.is_full() {
        if until.is_some_and(|u| Instant::now() >= u) {
            ended = "SECONDS";
            break;
        }
        let want = if first { FIRST } else { STEP };
        let Some(taken) = mic.take(want, &stop, until, &mut waited) else {
            ended = if stop.load(Ordering::Relaxed) {
                "STOPPED"
            } else if until.is_some_and(|u| Instant::now() >= u) {
                "SECONDS"
            } else {
                "AUDIO_ENDED"
            };
            break;
        };
        first = false;
        let events = match session.push(&taken.block) {
            Ok(events) => events,
            Err(e) => {
                failure = Some(e.message().to_string());
                ended = "ERROR";
                break;
            }
        };
        let now = Instant::now();
        let behind_ms = taken.arrived.map_or(f64::NAN, |at| now.saturating_duration_since(at).as_secs_f64() * 1000.0);
        let (mut frame, mut speaking) = (None, false);
        for event in events {
            if let DuplexEvent::Listening(l) = &event {
                frame = Some(l.frame);
            }
            if let DuplexEvent::Audio(samples) = &event {
                speaking = true;
                if sound {
                    speaker.enqueue(samples);
                }
            }
            let ended_turn = match &event {
                DuplexEvent::TurnEnd { start, backchannel, .. } => Some((*start, *backchannel)),
                _ => None,
            };
            absorb_one(event, &mut turns, &mut murmurs, &mut listening, &mut open);
            if let Some((start, backchannel)) = ended_turn {
                let list = if backchannel { &murmurs } else { &turns };
                if let Some(t) = list.iter().rev().find(|t| t.start == start) {
                    let frames = t.audio.len().div_ceil(FRAME);
                    if backchannel {
                        eprintln!("duplex: murmur at {:.2} s ({} frame{})", start as f32 * 0.08, frames, if frames == 1 { "" } else { "s" });
                    } else {
                        let text = session.detokenize(&t.tokens).unwrap_or_default();
                        eprintln!("duplex: answer at {:.2} s ({} frames): {text}", start as f32 * 0.08, frames);
                    }
                }
            }
        }
        speaker.owed(sound && open.is_some());
        // Every push is one step: the engine only logs a reading while it
        // listens, so a speaking step has no `Listening` event to take its
        // frame from (the frame is the step's 1-based index, as the offset
        // makes it).
        let frame = frame.unwrap_or(step + 1);
        step += 1;
        let ms = mark.map(|m| (now.saturating_duration_since(m) - waited).as_secs_f64() * 1000.0);
        steps.push(Step { frame, speaking, ms, behind_ms });
        mark = Some(now);
        waited = Duration::ZERO;
    }
    if session.is_closed() {
        ended = "TURN_CLOSED";
    } else if session.is_full() {
        // The context's last positions are kept free (`eval/live.py`'s
        // CONTEXT_ROOM): a clean end, as the reference's.
        ended = "CONTEXT";
    } else if let Some(e) = mic.device_error() {
        ended = "MIC_ERROR";
        if failure.is_none() {
            failure = Some(format!("microphone: {e}"));
        }
    } else if ended == "AUDIO_ENDED" && stop.load(Ordering::Relaxed) {
        ended = "STOPPED";
    }
    stop.store(true, Ordering::Relaxed);
    mic.close();
    // The next step's frame (the reference's `seq.k`): after the run, the
    // conversation's length, as live.py's `save` takes it from the session.
    let frames = session.frame();

    // The tab, the turns still open and the checksum's tail, then let the
    // speaker play what it holds before its stream goes.
    match session.finish() {
        Ok(events) => {
            for event in events {
                if let (DuplexEvent::Audio(samples), true) = (&event, sound) {
                    speaker.enqueue(samples);
                }
                absorb_one(event, &mut turns, &mut murmurs, &mut listening, &mut open);
            }
        }
        Err(e) => {
            if failure.is_none() {
                failure = Some(e.message().to_string());
            }
        }
    }
    drop_unplayed_murmurs(&mut murmurs, session.settings().has_head);
    speaker.owed(false);
    let drain = Duration::from_millis(speaker.queued_ms().ceil() as u64 + 200).min(Duration::from_secs(5));
    let drain = Instant::now() + drain;
    while !speaker.empty() && Instant::now() < drain {
        std::thread::sleep(Duration::from_millis(10));
    }
    io.stop();

    // The two sides: the microphone at 24 kHz (what was heard), the model's
    // turns at their start frames (`two_sided`'s placement), and the
    // reference's `n = frames * 1920`. A run stopped early (`--seconds`, a
    // device error) heard more than it stepped through; the left channel
    // keeps it.
    let heard = mic.heard();
    let n = (frames * FRAME).max(heard.len() * OUT_RATE as usize / IN_RATE as usize);
    let left = upsample(&heard, n);
    let mut right = vec![0f32; n];
    for turn in turns.iter().chain(&murmurs) {
        let at = turn.start * FRAME;
        if at >= n {
            continue;
        }
        let len = turn.audio.len().min(n - at);
        for (r, &s) in right[at..at + len].iter_mut().zip(&turn.audio[..len]) {
            *r += s;
        }
    }
    std::fs::write(&cfg.wav, wav::write_stereo(OUT_RATE, &left, &right)).map_err(|e| format!("{}: {e}", cfg.wav.display()))?;

    let report = speaker.report();
    let late = steps.iter().filter(|s| s.late()).count();
    if let Some(path) = &cfg.json {
        let step_rows: Vec<String> = steps
            .iter()
            .map(|s| {
                let ms = s.ms.map_or_else(|| "null".to_string(), |v| format!("{v:.1}"));
                format!("{{\"frame\": {}, \"speaking\": {}, \"ms\": {ms}, \"behind_ms\": {}}}", s.frame, s.speaking, num(s.behind_ms as f32))
            })
            .collect();
        let name = cfg.wav.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let doc = format!(
            "{{\n \"name\": {},\n \"input\": {},\n \"seconds\": {:.2},\n \"frames\": {},\n \"start_over\": {},\n \"end_over\": {},\n \
             \"bc_over\": {},\n \"bc_gain\": {},\n \"bc_refractory\": {},\n \"text_penalty\": {},\n \"speech_top_k\": {},\n \"seed\": {},\n \"offset\": {},\n \
             \"bc_on\": {},\n \"ended\": \"{ended}\",\n \"turns\": {},\n \"backchannels\": {},\n \"listening\": {},\n \
             \"timing\": {},\n \"late_steps\": {late},\n \"steps\": [{}],\n \
             \"speaker\": {{\"underruns\": {}, \"underrun_ms\": {:.1}, \"high_water_ms\": {:.1}, \"dropped_ms\": {:.1}}},\n \
             \"microphone\": {{\"dropped_ms\": {:.1}}},\n \
             \"tick_ms\": 80,\n \"prefill_ms\": {},\n \"input_device\": {},\n \"output_device\": {},\n \"input_rate\": {},\n \"output_rate\": {},\n \
             \"replay\": {},\n \"device\": \"cpu\",\n \"dtype\": \"float32\",\n \"engine\": \"aether\"\n}}",
            quote(&name),
            quote(&io.input_name),
            frames as f64 * STEP_MS / 1000.0,
            frames,
            num(settings.start_over),
            num(settings.end_over),
            settings.bc_over.map_or_else(|| "null".to_string(), num),
            num(settings.bc_gain),
            settings.bc_refractory,
            num(settings.text_penalty),
            settings.speech_top_k,
            settings.seed,
            settings.offset,
            settings.backchannels,
            turn_rows(&turns, &session),
            turn_rows(&murmurs, &session),
            listening_rows(&listening, settings.has_head),
            super::timing_json(&steps),
            step_rows.join(", "),
            report.underruns,
            report.underrun_ms,
            report.high_water_ms,
            report.dropped_ms,
            mic.dropped() as f64 / IN_RATE as f64 * 1000.0,
            cfg.buffer_ms,
            quote(&io.input_name),
            quote(&io.output_name),
            io.input_rate,
            io.output_rate,
            cfg.replay.is_some(),
        );
        std::fs::write(path, doc).map_err(|e| format!("{}: {e}", path.display()))?;
    }

    let mut behind: Vec<f64> = steps.iter().map(|s| s.behind_ms).collect();
    let behind_median = if behind.is_empty() { f64::NAN } else { median_of(&mut behind) };
    let p95 = behind.get(((0.95 * (behind.len().saturating_sub(1)) as f64) as usize).min(behind.len().saturating_sub(1))).copied().unwrap_or(f64::NAN);
    eprintln!(
        "duplex: {:.2} s, {} steps, {ended}: {}; {} steps over 80 ms; behind the microphone: median {behind_median:.1} ms, 95th {p95:.1} ms",
        frames as f64 * STEP_MS / 1000.0,
        steps.len(),
        timing_line(&steps),
        late,
    );
    eprintln!(
        "duplex: speaker: {} underruns ({:.0} ms of silence while a turn was open), {:.0} ms high water, {:.0} ms dropped; microphone dropped {:.0} ms; wrote {} and {}",
        report.underruns,
        report.underrun_ms,
        report.high_water_ms,
        report.dropped_ms,
        mic.dropped() as f64 / IN_RATE as f64 * 1000.0,
        cfg.wav.display(),
        cfg.json.as_ref().map_or_else(|| "no JSON".to_string(), |p| p.display().to_string()),
    );
    match failure {
        Some(msg) => Err(msg),
        None => Ok(()),
    }
}

fn timing_line(steps: &[Step]) -> String {
    let split = |speaking: bool| {
        let mut v: Vec<f64> = steps.iter().filter(|s| s.speaking == speaking).filter_map(|s| s.ms).collect();
        if v.is_empty() {
            return String::from("no timed steps");
        }
        let n = v.len();
        let median = median_of(&mut v);
        let p95 = v[((0.95 * (n - 1) as f64) as usize).min(n - 1)];
        format!("median {median:.1} ms, p95 {p95:.1} ms, slowest {:.1} ms ({n} steps)", v.last().copied().unwrap_or(f64::NAN))
    };
    format!("listening {}, speaking {}", split(false), split(true))
}

/// The microphone's stream: converted to 16 kHz mono here, timestamped when
/// it reaches the callback.
fn open_mic(host: &cpal::Host, want: Option<&str>, mic: Arc<Mic>) -> Result<(cpal::Stream, String, u32), String> {
    let dev = pick(host, want, Direction::In)?;
    let (config, resampled) = input_config(&dev)?;
    let rate = config.sample_rate();
    if resampled {
        eprintln!("duplex: {dev}: no 16 kHz capture mode; resampling {rate} Hz with a linear filter");
    }
    let stream = build_input(&dev, config, mic)?;
    stream.play().map_err(|e| format!("{dev}: {e}"))?;
    Ok((stream, dev.to_string(), rate))
}

fn open_replay(path: &Path, mic: Arc<Mic>, stop: Arc<AtomicBool>) -> Result<std::thread::JoinHandle<()>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let audio = wav::read(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    if audio.rate != IN_RATE {
        return Err(format!("{}: {} Hz; --replay takes a 16 kHz WAV (ffmpeg -i IN -ar 16000 -ac 1 OUT)", path.display(), audio.rate));
    }
    Ok(std::thread::spawn(move || {
        // 20 ms pieces, the reference's browser chunks (`live.py`'s PIECE),
        // so the arrival timestamps are not quantised to the 80 ms step.
        const PIECE: usize = 320;
        let t0 = Instant::now();
        let mut at = 0;
        while at < audio.samples.len() && !stop.load(Ordering::Relaxed) {
            let due = t0 + Duration::from_millis(20 * (at / PIECE + 1) as u64);
            let now = Instant::now();
            if due > now {
                std::thread::sleep(due - now);
            }
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let end = (at + PIECE).min(audio.samples.len());
            mic.push(&audio.samples[at..end], Instant::now());
            at = end;
        }
        mic.close();
    }))
}

/// The stream `run` keeps alive (and stops); the replay thread is joined.
struct Io {
    input: Option<cpal::Stream>,
    output: Option<cpal::Stream>,
    replay: Option<std::thread::JoinHandle<()>>,
    input_name: String,
    input_rate: u32,
    output_name: String,
    output_rate: u32,
}

impl Io {
    fn stop(&mut self) {
        self.input = None;
        self.output = None;
        if let Some(thread) = self.replay.take() {
            let _ = thread.join();
        }
    }
}

#[derive(Clone, Copy)]
enum Direction {
    In,
    Out,
}

impl Direction {
    fn noun(self) -> &'static str {
        match self {
            Direction::In => "input",
            Direction::Out => "output",
        }
    }

    fn usable(self, dev: &cpal::Device) -> bool {
        match self {
            Direction::In => dev.default_input_config().is_ok(),
            Direction::Out => dev.default_output_config().is_ok(),
        }
    }

    fn default(self, host: &cpal::Host) -> Option<cpal::Device> {
        match self {
            Direction::In => host.default_input_device(),
            Direction::Out => host.default_output_device(),
        }
    }
}

/// The named device (a case-insensitive substring of its description) or the
/// host's default one.
fn pick(host: &cpal::Host, want: Option<&str>, dir: Direction) -> Result<cpal::Device, String> {
    match want {
        Some(name) => {
            let needle = name.to_lowercase();
            let mut named = host.devices().map_err(|e| e.to_string())?.filter(|dev| dev.to_string().to_lowercase().contains(&needle));
            let Some(first) = named.next() else {
                return Err(format!("no {} device matches {name:?} (--devices lists them)", dir.noun()));
            };
            if dir.usable(&first) {
                return Ok(first);
            }
            // Another device with the same name may be the usable one.
            for dev in named {
                if dir.usable(&dev) {
                    return Ok(dev);
                }
            }
            Err(format!("{first}: it has no {} configuration", dir.noun()))
        }
        None => dir.default(host).filter(|dev| dir.usable(dev)).ok_or_else(|| format!("no default {} device (--devices lists them)", dir.noun())),
    }
}

/// `--devices`: what cpal can open, and the host's defaults.
pub(crate) fn devices() -> Result<(), String> {
    let host = cpal::default_host();
    let all: Vec<cpal::Device> = host.devices().map_err(|e| e.to_string())?.collect();
    for (dir, label) in [(Direction::In, "input"), (Direction::Out, "output")] {
        println!("{label} devices:");
        let mut seen = std::collections::BTreeSet::new();
        for dev in &all {
            let config = match dir {
                Direction::In => dev.default_input_config(),
                Direction::Out => dev.default_output_config(),
            };
            if let Ok(c) = config
                && seen.insert(dev.to_string())
            {
                println!("  {dev} ({} ch, {} Hz, {:?})", c.channels(), c.sample_rate(), c.sample_format());
            }
        }
        println!("  default: {}", dir.default(&host).map_or_else(|| "none".to_string(), |d| d.to_string()));
    }
    Ok(())
}

/// Prefers a mono 16 kHz mode (F32 when offered), then stereo; a device that
/// offers neither gets its default mode and a linear resampler.
fn input_config(dev: &cpal::Device) -> Result<(cpal::SupportedStreamConfig, bool), String> {
    let mut best: Option<(i32, cpal::SupportedStreamConfig)> = None;
    for range in dev.supported_input_configs().map_err(|e| format!("{dev}: {e}"))? {
        if range.min_sample_rate() <= IN_RATE && IN_RATE <= range.max_sample_rate() {
            let config = range.with_sample_rate(IN_RATE);
            let score = match config.channels() {
                1 => 2,
                2 => 1,
                _ => 0,
            } + i32::from(config.sample_format() == cpal::SampleFormat::F32);
            if best.as_ref().is_none_or(|(s, _)| score > *s) {
                best = Some((score, config));
            }
        }
    }
    match best {
        Some((_, config)) => Ok((config, false)),
        None => {
            let config = dev.default_input_config().map_err(|e| format!("{dev}: {e}"))?;
            Ok((config, true))
        }
    }
}

/// The speaker's mode: mono 24 kHz when offered, then stereo, then the
/// device's default (resampled at enqueue time).
fn output_config(dev: &cpal::Device) -> Result<cpal::SupportedStreamConfig, String> {
    let mut best: Option<(i32, cpal::SupportedStreamConfig)> = None;
    for range in dev.supported_output_configs().map_err(|e| format!("{dev}: {e}"))? {
        if range.min_sample_rate() <= OUT_RATE && OUT_RATE <= range.max_sample_rate() {
            let config = range.with_sample_rate(OUT_RATE);
            let score = match config.channels() {
                1 => 2,
                2 => 1,
                _ => 0,
            } + i32::from(config.sample_format() == cpal::SampleFormat::F32);
            if best.as_ref().is_none_or(|(s, _)| score > *s) {
                best = Some((score, config));
            }
        }
    }
    match best {
        Some((_, config)) => Ok(config),
        None => {
            let config = dev.default_output_config().map_err(|e| format!("{dev}: {e}"))?;
            eprintln!("duplex: {dev}: no 24 kHz output mode; resampling 24 kHz to {} Hz with a linear filter", config.sample_rate());
            Ok(config)
        }
    }
}

fn build_input(dev: &cpal::Device, config: cpal::SupportedStreamConfig, mic: Arc<Mic>) -> Result<cpal::Stream, String> {
    use cpal::SampleFormat as F;
    match config.sample_format() {
        F::F32 => input_stream::<f32>(dev, config, mic),
        F::F64 => input_stream::<f64>(dev, config, mic),
        F::I8 => input_stream::<i8>(dev, config, mic),
        F::I16 => input_stream::<i16>(dev, config, mic),
        F::I24 => input_stream::<cpal::I24>(dev, config, mic),
        F::I32 => input_stream::<i32>(dev, config, mic),
        F::I64 => input_stream::<i64>(dev, config, mic),
        F::U8 => input_stream::<u8>(dev, config, mic),
        F::U16 => input_stream::<u16>(dev, config, mic),
        F::U24 => input_stream::<cpal::U24>(dev, config, mic),
        F::U32 => input_stream::<u32>(dev, config, mic),
        F::U64 => input_stream::<u64>(dev, config, mic),
        other => Err(format!("{dev}: capture in {other} is not supported")),
    }
}

fn input_stream<T>(dev: &cpal::Device, config: cpal::SupportedStreamConfig, mic: Arc<Mic>) -> Result<cpal::Stream, String>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = config.channels() as usize;
    let mut resample = (config.sample_rate() != IN_RATE).then(|| Linear::new(config.sample_rate(), IN_RATE));
    let (mut mono, mut converted) = (Vec::new(), Vec::new());
    let on_error = Arc::clone(&mic);
    dev.build_input_stream::<T, _, _>(
        config.config(),
        move |data: &[T], _| {
            mono.clear();
            for frame in data.chunks(channels) {
                mono.push(frame.iter().map(|s| s.to_sample::<f32>()).sum::<f32>() / channels as f32);
            }
            let samples: &[f32] = match &mut resample {
                Some(linear) => {
                    converted.clear();
                    linear.run(&mono, &mut converted);
                    &converted
                }
                None => &mono,
            };
            mic.push(samples, Instant::now());
        },
        move |e| {
            eprintln!("duplex: microphone: {e}");
            // An xrun or a route change is recovered by the backend; only a
            // lost device ends the conversation.
            use cpal::ErrorKind;
            if matches!(e.kind(), ErrorKind::DeviceNotAvailable | ErrorKind::HostUnavailable | ErrorKind::PermissionDenied | ErrorKind::StreamInvalidated) {
                on_error.fail(e.to_string());
            }
        },
        None,
    )
    .map_err(|e| format!("{dev}: {e}"))
}

fn build_output(dev: &cpal::Device, config: cpal::SupportedStreamConfig, speaker: Arc<Speaker>) -> Result<cpal::Stream, String> {
    use cpal::SampleFormat as F;
    match config.sample_format() {
        F::F32 => output_stream::<f32>(dev, config, speaker),
        F::F64 => output_stream::<f64>(dev, config, speaker),
        F::I8 => output_stream::<i8>(dev, config, speaker),
        F::I16 => output_stream::<i16>(dev, config, speaker),
        F::I24 => output_stream::<cpal::I24>(dev, config, speaker),
        F::I32 => output_stream::<i32>(dev, config, speaker),
        F::I64 => output_stream::<i64>(dev, config, speaker),
        F::U8 => output_stream::<u8>(dev, config, speaker),
        F::U16 => output_stream::<u16>(dev, config, speaker),
        F::U24 => output_stream::<cpal::U24>(dev, config, speaker),
        F::U32 => output_stream::<u32>(dev, config, speaker),
        F::U64 => output_stream::<u64>(dev, config, speaker),
        other => Err(format!("{dev}: playback in {other} is not supported")),
    }
}

fn output_stream<T>(dev: &cpal::Device, config: cpal::SupportedStreamConfig, speaker: Arc<Speaker>) -> Result<cpal::Stream, String>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels() as usize;
    dev.build_output_stream::<T, _, _>(
        config.config(),
        move |data: &mut [T], _| {
            let mut st = speaker.state.lock().unwrap();
            let mut buf = std::mem::take(&mut st.frames);
            let frames = data.len() / channels;
            if buf.len() != frames {
                buf.resize(frames, 0.0);
            }
            st.pull(&mut buf);
            for (frame, value) in data.chunks_mut(channels).zip(buf.iter()) {
                for sample in frame.iter_mut() {
                    *sample = T::from_sample(*value);
                }
            }
            st.frames = buf;
        },
        |e| eprintln!("duplex: speaker: {e}"),
        None,
    )
    .map_err(|e| format!("{dev}: {e}"))
}
