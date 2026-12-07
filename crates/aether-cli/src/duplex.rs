//! `aether duplex`: a full-duplex voice conversation with LFM3-Audio, from a
//! WAV, written as a two-sided WAV (you on the left, the model on the right)
//! and, optionally, the reference's JSON (`eval/demo.py`'s turn, backchannel
//! and listening rows).
//!
//!   aether duplex -m LFM3-Duplex-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-Duplex-F32.gguf \
//!       --duplex duplex.json -f question.wav -o answer.wav --json answer.json
//!
//! The input is 16 kHz mono, the output 24 kHz stereo. Each turn sounds at
//! its start frame's place in the output, as the reference's `two_sided`
//! mixes it. The engine hands backchannel samples over at `bc_gain` already
//! (`on_step`'s contract), so the mix adds them as they are.

use crate::args::{Args, CacheType, Device};
use crate::wav;
use aether::{Backend, DuplexEvent, DuplexOptions, DuplexSession, LoadOptions, Model};
use std::path::{Path, PathBuf};
use std::time::Instant;

mod live;
mod power;

const HELP: &str = "usage: aether duplex -m MODEL --mmproj MMPROJ --duplex SIDECAR -f IN.wav [-o OUT.wav] [flags]
                        aether duplex ... --live [--replay IN.wav] [--seconds N] [flags]

A full-duplex voice conversation with LFM3-Audio: the model listens to 16 kHz
mono audio (IN.wav), answers in speech and text, and murmurs while it listens;
OUT.wav is stereo at 24 kHz, you on the left and the model on the right.
--duplex is the sidecar the reference's data makes
(tools/make_lfm3_duplex_sidecar.py): duplex.json, next to earhead.safetensors.
The weights, the clips and the ear head are the reference's non-commercial
duplex release: see docs/duplex.md and the model's license.

  -m, --model MODEL       LFM3-Audio's GGUF
  --mmproj FILE           its audio mmproj (with the speech generator)
  --duplex FILE           the sidecar (duplex.json)
  -f, --file FILE         the audio (a 16 kHz WAV, mono or more channels)
  -o, --output FILE       the stereo WAV (default out.wav)
  --json FILE             also write the turn, murmur and listening rows
  --live                  talk through the microphone and the speaker instead
                          of a file (needs the `live` feature: build with
                          --features live; headphones only, there is no echo
                          cancellation)
  --replay FILE           with --live: the microphone is this 16 kHz WAV,
                          played at real time (the same loop and log)
  --seconds N             with --live: stop after N seconds (default: Enter)
  --mic NAME              with --live: an input device (part of its name)
  --speaker NAME          with --live: an output device (part of its name)
  --devices               list the audio devices and exit
  --silent                with --live: no speaker (the WAV still records)
  --buffer MS             with --live: the speaker's jitter buffer (default 160)
  --max-late MS           with --live: microphone audio kept while the model is
                          behind; the oldest goes first and is counted
                          (default 30000)
  --start-over F          an answer opens above this p_start (default: the sidecar's 0.4)
  --end-over F            a frame ends the speech at this r (default: the sidecar's 0.5)
  --bc on|off             murmurs at all (default: on)
  --bc-gain F             a murmur's gain (default: the sidecar's 0.5)
  --text-penalty F        the text sampler's repetition penalty (default: the sidecar's 1.12)
  --speech-top-k N        the speech samplers' top-k (default: the sidecar's 128; 1 is
                          greedy, the reference's test input)
  --bench                 time the parts of a listening step at several KV depths
                          (D6's 80 ms budget) instead of running a conversation
  --depths LIST           with --bench: the KV depths (default 0,2000,6000)
  --steps N               with --bench: timed runs per part (default 100)
  --rest S                with --bench: seconds to rest after each depth's fill, before
                          timing (default 0; the fill heats a phone)
  --paced S               with --bench: then S seconds on the real clock, a tick every
                          80 ms (the encoder and a listening step, then idle), as a
                          conversation runs; on a phone on battery, the battery's
                          power in the rest, the timed listening steps and the paced
                          run, and the energy of a step and of an 80 ms frame
  --paced-speaking        with --paced: every tick also speaks (depth decoder + codec)
  --overlap-ear           with --paced: the ear runs on its own thread while the LM steps
  --late-codec            with --paced-speaking: a tick's codec runs beside the next tick's LM step (GPU)
  --paced-only WHAT       with --paced: each tick runs only the ear or only the listening step (listen)
  -s, --seed N            the sampler's seed (default: the sidecar's 0, a seed)
  -c, --ctx-size N        the conversation's context in tokens (default 4096)
  -ctk, -ctv T            the KV cache's format: f32 (default), f16 or q8_0
  -t, --threads N         the LM's CPU threads, one per core
  -C, --cpu-mask M        the cores, as a hex mask
  --cores LIST            the cores as a list (2-7)
  -dev, --device DEV      cpu; gpu or dsp: the LM there, the ear, the depth decoder
                          and the codec on the CPU

The CPU runs this command.";

/// A turn as the reference's log writes it: its frames, its text and the
/// audio it played (24 kHz, at its own rate).
struct Turn {
    start: usize,
    end: Option<usize>,
    by_itself: bool,
    r: f32,
    tokens: Vec<u32>,
    audio: Vec<f32>,
}

pub fn main(items: Vec<String>) {
    let mut args = Args::new("duplex", items);
    let mut dev = Device::default();
    let (mut model, mut mmproj, mut sidecar, mut input) = (None::<PathBuf>, None::<PathBuf>, None::<PathBuf>, None::<PathBuf>);
    let (mut out, mut json) = (PathBuf::from("out.wav"), None::<PathBuf>);
    let mut opts = DuplexOptions::default();
    let mut context = 4096usize;
    let mut cache = CacheType::default();
    let (mut bench, mut depths, mut runs, mut rest) = (false, vec![0usize, 2_000, 6_000], 100usize, 0f64);
    let (mut paced, mut paced_speaking, mut overlap_ear, mut paced_only, mut late_codec) = (0f64, false, false, None, false);
    let (mut live, mut list_devices, mut silent) = (false, false, false);
    let (mut replay, mut mic, mut speaker) = (None::<PathBuf>, None::<String>, None::<String>);
    let (mut seconds, mut buffer, mut max_late) = (None::<f64>, 160u32, 30_000u32);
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
            "--duplex" => sidecar = Some(args.value(&flag).into()),
            "-f" | "--file" => input = Some(args.value(&flag).into()),
            "-o" | "--output" => out = args.value(&flag).into(),
            "--json" => json = Some(args.value(&flag).into()),
            "--live" => live = true,
            "--devices" => list_devices = true,
            "--replay" => replay = Some(args.value(&flag).into()),
            "--silent" => silent = true,
            "--mic" => mic = Some(args.value(&flag)),
            "--speaker" => speaker = Some(args.value(&flag)),
            "--seconds" => {
                let v: f64 = args.parse(&flag);
                if !(v.is_finite() && v > 0.0 && v <= 86_400.0) {
                    args.fail(&format!("--seconds {v}: from 0 up to 86400 (a day)"));
                }
                seconds = Some(v);
            }
            "--buffer" => {
                buffer = args.parse(&flag);
                if buffer == 0 {
                    args.fail("--buffer 0: the speaker needs a jitter buffer");
                }
            }
            "--max-late" => {
                max_late = args.parse(&flag);
                if max_late == 0 {
                    args.fail("--max-late 0: no microphone backlog would survive");
                }
            }
            "--start-over" => opts.start_over = Some(finite(&mut args, &flag)),
            "--end-over" => opts.end_over = Some(finite(&mut args, &flag)),
            "--bc" => {
                opts.backchannels = match args.value(&flag).as_str() {
                    "on" | "yes" | "true" => true,
                    "off" | "no" | "false" => false,
                    v => args.fail(&format!("--bc {v}: on or off")),
                }
            }
            "--bc-gain" => opts.bc_gain = Some(finite(&mut args, &flag)),
            "--text-penalty" => {
                let v: f32 = args.parse(&flag);
                if !(v.is_finite() && v > 0.0) {
                    args.fail(&format!("--text-penalty {v}: finite and > 0"));
                }
                opts.text_penalty = Some(v);
            }
            "--speech-top-k" => opts.speech_top_k = Some(args.parse(&flag)),
            "-s" | "--seed" => opts.seed = Some(args.parse(&flag)),
            "-c" | "--ctx-size" => context = args.parse(&flag),
            "--bench" => bench = true,
            "--depths" => depths = args.list(&flag),
            "--steps" => runs = args.parse(&flag),
            "--rest" => rest = args.parse(&flag),
            "--paced" => paced = args.parse(&flag),
            "--paced-speaking" => paced_speaking = true,
            "--overlap-ear" => overlap_ear = true,
            "--late-codec" => late_codec = true,
            "--paced-only" => {
                paced_only = Some(match args.value(&flag).as_str() {
                    "ear" => true,
                    "listen" => false,
                    v => args.fail(&format!("--paced-only {v}: ear or listen")),
                })
            }
            _ => args.unknown(&flag),
        }
    }
    if list_devices {
        #[cfg(feature = "live")]
        return live::devices().unwrap_or_else(|msg| args.fail(&msg));
        #[cfg(not(feature = "live"))]
        args.fail("--devices needs the `live` feature: cargo build --release -p aether-cli --features live");
    }
    if live && input.is_some() {
        args.fail("-f is for a file conversation; --live takes --replay instead");
    }
    if bench && (live || replay.is_some() || silent || seconds.is_some() || mic.is_some() || speaker.is_some() || buffer != 160 || max_late != 30_000) {
        args.fail("--bench times the parts; it takes none of the --live flags");
    }
    if replay.is_some() && mic.is_some() {
        args.fail("--replay is the microphone; drop --mic");
    }
    if silent && speaker.is_some() {
        args.fail("--silent runs without a speaker; drop --speaker");
    }
    let live_flags = replay.is_some() || silent || mic.is_some() || speaker.is_some() || seconds.is_some() || buffer != 160 || max_late != 30_000;
    #[cfg(not(feature = "live"))]
    if live || live_flags {
        args.fail("live audio needs the `live` feature: cargo build --release -p aether-cli --features live");
    }
    #[cfg(feature = "live")]
    if live_flags && !live {
        args.fail("--replay, --mic, --speaker, --silent, --seconds, --buffer and --max-late are for --live");
    }
    let model = model.unwrap_or_else(|| args.fail("-m MODEL is required"));
    let mmproj = mmproj.unwrap_or_else(|| args.fail("--mmproj is required (LFM3-Audio's audio mmproj)"));
    let sidecar = sidecar.unwrap_or_else(|| args.fail("--duplex is required (duplex.json)"));
    if bench {
        let (cores, dsp, gpu) = match dev.backend() {
            Backend::Cpu { cores } => (cores.map(|c| c.to_vec()), None, false),
            Backend::Gpu => (Some(dev.cpu_cores()), None, true),
            // The DSP library sits beside the binary, as `Backend::Dsp`'s default.
            Backend::Dsp { threads, .. } | Backend::DspWithCpuDecode { threads, .. } => {
                let dir = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf())).unwrap_or_else(|| ".".into());
                (Some(dev.cpu_cores()), Some((dir, threads)), false)
            }
            _ => args.fail("the duplex bench runs on the CPU, the GPU or the DSP"),
        };
        let kv = cache.get(&args, aether::KvCache::F32);
        if !(rest.is_finite() && rest >= 0.0 && paced.is_finite() && paced >= 0.0) {
            args.fail("--rest and --paced take seconds (0 or more)");
        }
        let setup = aether::model::lfm3_duplex::BenchSetup {
            depths,
            runs,
            cores,
            kv,
            rest: std::time::Duration::from_secs_f64(rest),
            paced: std::time::Duration::from_secs_f64(paced),
            paced_speaking,
            dsp,
            gpu,
            overlap_ear,
            paced_only_ear: paced_only,
            late_codec,
        };
        return run_bench(&args, &model, &mmproj, &sidecar, &setup, json.as_deref());
    }
    #[cfg(feature = "live")]
    if live {
        let kv_cache = cache.get(&args, aether::KvCache::F32);
        let model = Model::load(&model, &LoadOptions { backend: dev.backend(), context, mmproj: Some(mmproj), kv_cache, ..Default::default() })
            .unwrap_or_else(|e| crate::die(e));
        let config = live::Options { replay, silent, seconds, buffer_ms: buffer, max_late_ms: max_late, wav: out, json, mic, speaker };
        return live::run(&model, &sidecar, &opts, &config).unwrap_or_else(|msg| args.fail(&msg));
    }
    let input = input.unwrap_or_else(|| args.fail("-f IN.wav is required"));
    let bytes = std::fs::read(&input).unwrap_or_else(|e| args.fail(&format!("{}: {e}", input.display())));
    let audio = wav::read(&bytes).unwrap_or_else(|e| args.fail(&format!("{}: {e}", input.display())));
    if audio.rate != 16_000 {
        args.fail(&format!("{}: {} Hz; the model takes 16 kHz (ffmpeg -i IN -ar 16000 -ac 1 OUT)", input.display(), audio.rate));
    }
    let kv_cache = cache.get(&args, aether::KvCache::F32);
    let model = Model::load(&model, &LoadOptions { backend: dev.backend(), context, mmproj: Some(mmproj), kv_cache, ..Default::default() })
        .unwrap_or_else(|e| crate::die(e));
    let mut session = DuplexSession::open(&model, &sidecar, &opts).unwrap_or_else(|e| crate::die(e));
    let settings = session.settings();
    // The offline loop's `last`: the last listening row is heard, not read.
    let steps = if audio.samples.len() >= 1_520 { (audio.samples.len() - 1_520) / 1_280 + 1 } else { 0 };
    let last = steps + settings.offset;
    session.set_audio_end(last);
    let (mut turns, mut murmurs) = (Vec::<Turn>::new(), Vec::<Turn>::new());
    let mut listening: Vec<aether::Listening> = Vec::new();
    // The turn the events belong to: the one opened last.
    let mut open: Option<(bool, usize)> = None;
    let t0 = Instant::now();
    for chunk in audio.samples.chunks(1_280 * 10) {
        let events = session.push(chunk).unwrap_or_else(|e| crate::die(e));
        absorb(events, &mut turns, &mut murmurs, &mut listening, &mut open);
    }
    let events = session.finish().unwrap_or_else(|e| crate::die(e));
    absorb(events, &mut turns, &mut murmurs, &mut listening, &mut open);
    drop_unplayed_murmurs(&mut murmurs, settings.has_head);
    let took = t0.elapsed().as_secs_f64();

    // The two sides: the input at 24 kHz, and every turn at its start frame
    // (`two_sided`'s placement).
    let n = last * 1_920;
    let left = upsample(&audio.samples, n);
    let mut right = vec![0f32; n];
    // The engine's backchannel samples are already at `bc_gain`
    // (`conversation.py`'s `on_step` contract), so the mix adds them as they
    // are, as `two_sided` does with a codec-less session.
    for turn in turns.iter().chain(&murmurs) {
        let at = turn.start * 1_920;
        if at >= n {
            continue;
        }
        let len = turn.audio.len().min(n - at);
        for (r, &s) in right[at..at + len].iter_mut().zip(&turn.audio[..len]) {
            *r += s;
        }
    }
    std::fs::write(&out, wav::write_stereo(24_000, &left, &right)).unwrap_or_else(|e| args.fail(&format!("{}: {e}", out.display())));

    let (rows, bc_rows) = (turn_rows(&turns, &session), turn_rows(&murmurs, &session));
    let listening_rows = listening_rows(&listening, settings.has_head);
    let ended = if session.is_closed() {
        "TURN_CLOSED"
    } else if session.is_full() {
        "CONTEXT"
    } else {
        "AUDIO_ENDED"
    };
    if let Some(path) = &json {
        let doc = format!(
            "{{\n \"name\": {},\n \"input\": {},\n \"seconds\": {:.2},\n \"frames\": {},\n \"start_over\": {},\n \"end_over\": {},\n \
             \"bc_over\": {},\n \"bc_gain\": {},\n \"bc_refractory\": {},\n \"text_penalty\": {},\n \"speech_top_k\": {},\n \"seed\": {},\n \"offset\": {},\n \
             \"bc_on\": {},\n \"ended\": \"{}\",\n \"turns\": {},\n \"backchannels\": {},\n \"listening\": {},\n \
             \"seconds_per_step\": {:.4},\n \"device\": \"cpu\",\n \"dtype\": \"float32\",\n \"engine\": \"aether\"\n}}",
            quote(&input.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()),
            quote(&input.display().to_string()),
            last as f32 * 0.08,
            last,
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
            ended,
            rows,
            bc_rows,
            listening_rows,
            took / steps.max(1) as f64,
        );
        std::fs::write(path, doc).unwrap_or_else(|e| args.fail(&format!("{}: {e}", path.display())));
    }
    eprintln!(
        "duplex: {}: {:.2} s of audio, {} turn{}, {} murmur{}, {} speech frames in {:.2} s ({:.2}x real time)",
        input.display(),
        last as f32 * 0.08,
        turns.len(),
        if turns.len() == 1 { "" } else { "s" },
        murmurs.len(),
        if murmurs.len() == 1 { "" } else { "s" },
        turns.iter().chain(&murmurs).map(|t| t.audio.len().div_ceil(1_920)).sum::<usize>(),
        took,
        (last as f64 * 0.08) / took.max(1e-9),
    );
}

/// With an ear head every murmur is a KV-isolated overlay, and the
/// reference's log keeps one only once a row of it has played: the engine
/// still closes an overlay that opened as the audio ended (every start gets
/// its end), so the log drops those with no audio here.
fn drop_unplayed_murmurs(murmurs: &mut Vec<Turn>, has_head: bool) {
    if has_head {
        murmurs.retain(|t| !t.audio.is_empty());
    }
}

/// Folds one batch of events into the log. The event order within a step is
/// listening, turn starts, text, audio, turn ends (so a turn's audio sits
/// between its start and its end).
fn absorb(events: Vec<DuplexEvent>, turns: &mut Vec<Turn>, murmurs: &mut Vec<Turn>, listening: &mut Vec<aether::Listening>, open: &mut Option<(bool, usize)>) {
    for e in events {
        absorb_one(e, turns, murmurs, listening, open);
    }
}

/// One event, so a driver that also plays the audio (the live loop) does not
/// have to take the batch apart.
fn absorb_one(e: DuplexEvent, turns: &mut Vec<Turn>, murmurs: &mut Vec<Turn>, listening: &mut Vec<aether::Listening>, open: &mut Option<(bool, usize)>) {
    match e {
        DuplexEvent::Listening(l) => listening.push(l),
        DuplexEvent::TurnStart { frame, backchannel } => {
            let t = Turn { start: frame, end: None, by_itself: false, r: f32::NAN, tokens: Vec::new(), audio: Vec::new() };
            let list = if backchannel { &mut *murmurs } else { &mut *turns };
            list.push(t);
            *open = Some((backchannel, list.len() - 1));
        }
        DuplexEvent::Text(token) => {
            if let Some((false, i)) = *open {
                turns[i].tokens.push(token);
            }
        }
        DuplexEvent::Audio(samples) => {
            if let Some((backchannel, i)) = *open {
                if backchannel {
                    murmurs[i].audio.extend_from_slice(&samples);
                } else {
                    turns[i].audio.extend_from_slice(&samples);
                }
            }
        }
        DuplexEvent::TurnEnd { start, end, backchannel, by_itself, r } => {
            let list = if backchannel { &mut *murmurs } else { &mut *turns };
            if let Some(t) = list.iter_mut().find(|t| t.start == start && t.end.is_none()) {
                t.end = end;
                t.by_itself = by_itself;
                t.r = r;
            }
            // A murmur's end in the step an answer opens must not close
            // the answer (`bc-overlap`: the start comes first).
            if open.is_some_and(|(bc, _)| bc == backchannel) {
                *open = None;
            }
        }
    }
}

/// `--bench`: the per-part numbers, printed as a table.
fn run_bench(args: &Args, lm: &Path, mm: &Path, sidecar: &Path, setup: &aether::model::lfm3_duplex::BenchSetup, json: Option<&Path>) {
    let runs = setup.runs;
    if runs == 0 {
        args.fail("--steps 0: no timed runs");
    }
    // Power only for a paced run, which is what it is for.
    let meter = (!setup.paced.is_zero()).then(|| power::Meter::start().map_err(|why| eprintln!("bench: {why}")).ok()).flatten();
    // The phases on stderr, so a profiler can be started on "listen"; each
    // opens or closes a power window.
    let mut on_phase = |depth: usize, phase: &str| {
        eprintln!("bench: depth {depth} {phase}");
        if let Some(m) = &meter {
            m.open(match phase {
                "filled" => Some(format!("idle {depth}")),
                "listen" => Some(format!("listen {depth}")),
                "paced" => Some(format!("paced {depth}")),
                _ => None,
            });
        }
    };
    let parts = aether::model::lfm3_duplex::bench(lm, mm, sidecar, setup, &mut on_phase)
        .unwrap_or_else(|e| args.fail(&format!("{} / {} / {}: {e}", lm.display(), mm.display(), sidecar.display())));
    println!("{:>6}  {:<34} {:>7} {:>7} {:>7}", "depth", "part", "p50 ms", "p95 ms", "max ms");
    let mut depth = usize::MAX;
    for p in &parts {
        if p.depth != depth {
            depth = p.depth;
        }
        println!("{:>6}  {:<34} {:>7.2} {:>7.2} {:>7.2}", p.depth, p.part, p.p50_ms, p.p95_ms, p.max_ms);
        if p.part.starts_with("paced tick") {
            println!("{:>6}  {:<34} {} of {} ticks over 80 ms", "", "", p.late, p.runs);
        }
    }
    // Per depth: the battery's mean draw idle (the rest), in the timed
    // listening steps and in the paced run, from the samples and (the long
    // windows) from the charge counter; a step's and a frame's energy above
    // idle (what the work adds), and the frame's in all. `n/d`: samples and
    // distinct currents among them (a coarse source refreshes rarely).
    let mut power_rows = Vec::new();
    if let Some(m) = &meter {
        println!(
            "\n{:>6}  {:>7} {:>9} {:>8} {:>9} {:>9} {:>14} {:>15} {:>13} {:>9} {:>9}",
            "depth", "idle W", "listen W", "paced W", "idle W c", "paced W c", "step mJ > idle", "frame mJ > idle", "frame mJ all", "idle n/d", "paced n/d"
        );
        let mut seen = Vec::new();
        for p in &parts {
            if seen.contains(&p.depth) {
                continue;
            }
            seen.push(p.depth);
            let win = |name: &str| m.window(&format!("{name} {}", p.depth));
            let (wi, wl, wp) = (win("idle"), win("listen"), win("paced"));
            let (idle, listen, paced) = (wi.mean(), wl.mean(), wp.mean());
            let (idle_c, paced_c) = (wi.counter_watts(), wp.counter_watts());
            let step_ms = parts.iter().find(|q| q.depth == p.depth && q.part.starts_with("listen step")).map(|q| q.p50_ms);
            let above = |a: Option<f64>, ms: Option<f64>| Some((a? - idle?) * ms?);
            let (step_mj, frame_mj, frame_all) = (above(listen, step_ms), above(paced, Some(80.0)), paced.map(|w| w * 80.0));
            let f = |v: Option<f64>, d: usize| v.map_or("-".to_string(), |v| format!("{v:.d$}"));
            let nd = |w: power::Window| format!("{}/{}", w.samples, w.distinct);
            println!(
                "{:>6}  {:>7} {:>9} {:>8} {:>9} {:>9} {:>14} {:>15} {:>13} {:>9} {:>9}",
                p.depth,
                f(idle, 2),
                f(listen, 2),
                f(paced, 2),
                f(idle_c, 2),
                f(paced_c, 2),
                f(step_mj, 0),
                f(frame_mj, 0),
                f(frame_all, 0),
                nd(wi),
                nd(wp)
            );
            let j = |v: Option<f64>| v.map_or("null".to_string(), |v| format!("{v:.4}"));
            let wj = |w: power::Window| {
                format!(
                    "{{\"samples\": {}, \"distinct\": {}, \"mean_w\": {}, \"counter_w\": {}, \"counter_drop_uah\": {}}}",
                    w.samples,
                    w.distinct,
                    j(w.mean()),
                    j(w.counter_watts()),
                    w.counter_drop()
                )
            };
            power_rows.push(format!(
                "{{\"depth\": {}, \"idle\": {}, \"listen\": {}, \"paced\": {}, \"step_mj_above_idle\": {}, \"frame_mj_above_idle\": {}, \"frame_mj\": {}}}",
                p.depth,
                wj(wi),
                wj(wl),
                wj(wp),
                j(step_mj),
                j(frame_mj),
                j(frame_all)
            ));
        }
    }
    if let Some(path) = json {
        let rows: Vec<String> = parts
            .iter()
            .map(|p| {
                format!(
                    "{{\"depth\": {}, \"part\": {}, \"runs\": {}, \"p50_ms\": {:.3}, \"p95_ms\": {:.3}, \"max_ms\": {:.3}, \"late\": {}}}",
                    p.depth,
                    quote(p.part),
                    p.runs,
                    p.p50_ms,
                    p.p95_ms,
                    p.max_ms,
                    p.late
                )
            })
            .collect();
        let doc = format!(
            "{{\n \"runs\": {runs},\n \"kv\": {},\n \"paced_s\": {},\n \"paced_speaking\": {},\n \"device\": {},\n \"overlap_ear\": {},\n \"late_codec\": {},\n \"paced_only\": {},\n \"parts\": [\n  {}\n ],\n \"power\": [\n  {}\n ]\n}}",
            quote(setup.kv.name()),
            setup.paced.as_secs_f64(),
            setup.paced_speaking,
            quote(if setup.dsp.is_some() {
                "dsp"
            } else if setup.gpu {
                "gpu"
            } else {
                "cpu"
            }),
            setup.overlap_ear,
            setup.late_codec,
            match setup.paced_only_ear {
                Some(true) => quote("ear"),
                Some(false) => quote("listen"),
                None => "null".to_string(),
            },
            rows.join(",\n  "),
            power_rows.join(",\n  ")
        );
        std::fs::write(path, doc).unwrap_or_else(|e| args.fail(&format!("{}: {e}", path.display())));
    }
}

/// A flag's value, refused unless it is a finite number.
fn finite(args: &mut Args, flag: &str) -> f32 {
    let v: f32 = args.parse(flag);
    if !v.is_finite() {
        args.fail(&format!("{flag} {v}: a finite number"));
    }
    v
}

/// `eval/demo.py`'s `turn_rows`: `ended_by_itself` is "the turn closed on its
/// own" (an end frame), and `r_end` the reading that closed it.
fn turn_rows(turns: &[Turn], session: &DuplexSession) -> String {
    let rows: Vec<String> = turns
        .iter()
        .map(|t| {
            // A turn's samples are 1,920 a frame, whatever the codec's
            // first-frame and close split.
            let frames = t.audio.len().div_ceil(1_920);
            let end = t.end.unwrap_or(t.start + frames);
            let text = session.detokenize(&t.tokens).unwrap_or_default();
            format!(
                "{{\"start_s\": {:.2}, \"end_s\": {:.2}, \"speech_frames\": {}, \"ended_by_itself\": {}, \"r_end\": {}, \"text\": {}}}",
                t.start as f32 * 0.08,
                end as f32 * 0.08,
                frames,
                t.end.is_some(),
                if t.by_itself { num(t.r) } else { "null".to_string() },
                quote(&text)
            )
        })
        .collect();
    format!("[{}]", rows.join(", "))
}

/// `eval/demo.py`'s `listening_rows`.
fn listening_rows(listening: &[aether::Listening], head: bool) -> String {
    let rows: Vec<String> = listening
        .iter()
        .map(|l| {
            let audio = if head { format!(", \"p_audio_start\": {}", num(l.p_audio_start)) } else { String::new() };
            format!(
                "{{\"t\": {:.2}, \"p_start\": {}, \"started\": {}, \"p_bc\": {}, \"backchannel\": {}{}}}",
                l.frame as f32 * 0.08,
                num(l.p_start),
                l.started,
                num(l.p_bc),
                l.backchannel,
                audio
            )
        })
        .collect();
    format!("[{}]", rows.join(", "))
}

/// 16 kHz to 24 kHz, linearly (the left channel is for listening; the
/// reference's `resample_poly` is a polyphase sinc).
fn upsample(x: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    for (i, v) in out.iter_mut().enumerate() {
        let t = i as f64 * 2.0 / 3.0;
        let j = t.floor() as usize;
        let f = (t - j as f64) as f32;
        *v = match (x.get(j), x.get(j + 1)) {
            (Some(a), Some(b)) => a * (1.0 - f) + b * f,
            (Some(a), None) => *a,
            _ => 0.0,
        };
    }
    out
}

fn num(v: f32) -> String {
    if v.is_finite() { format!("{v}") } else { "null".to_string() }
}

fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quotes_escape_and_numbers_look_like_json() {
        assert_eq!(quote("a \"b\" \\ c\n"), "\"a \\\"b\\\" \\\\ c\\n\"");
        assert_eq!(quote("\u{1}"), "\"\\u0001\"");
        assert_eq!(num(0.1), "0.1");
    }

    /// The event order of `bc-overlap`: an overlay's last row, the murmur's
    /// end, then the answer's start in the same step. The answer keeps its
    /// text and audio; the murmur keeps its row.
    #[test]
    fn a_murmur_ending_as_an_answer_opens_keeps_the_answer() {
        let (mut turns, mut murmurs, mut listening, mut open) = (Vec::new(), Vec::new(), Vec::new(), None);
        let ev = |e| vec![e];
        absorb(ev(DuplexEvent::TurnStart { frame: 1, backchannel: true }), &mut turns, &mut murmurs, &mut listening, &mut open);
        absorb(ev(DuplexEvent::Audio(vec![0.5; 1_920])), &mut turns, &mut murmurs, &mut listening, &mut open);
        absorb(ev(DuplexEvent::Audio(vec![0.5; 480])), &mut turns, &mut murmurs, &mut listening, &mut open);
        absorb(
            ev(DuplexEvent::TurnEnd { start: 1, end: Some(3), backchannel: true, by_itself: false, r: f32::NAN }),
            &mut turns,
            &mut murmurs,
            &mut listening,
            &mut open,
        );
        absorb(ev(DuplexEvent::TurnStart { frame: 3, backchannel: false }), &mut turns, &mut murmurs, &mut listening, &mut open);
        absorb(vec![DuplexEvent::Text(7), DuplexEvent::Audio(vec![0.25; 1_920])], &mut turns, &mut murmurs, &mut listening, &mut open);
        absorb(
            ev(DuplexEvent::TurnEnd { start: 3, end: None, backchannel: false, by_itself: false, r: f32::NAN }),
            &mut turns,
            &mut murmurs,
            &mut listening,
            &mut open,
        );
        assert_eq!(murmurs.len(), 1);
        assert_eq!((murmurs[0].audio.len(), murmurs[0].start, murmurs[0].end), (2_400, 1, Some(3)));
        assert_eq!(turns.len(), 1, "the answer is one turn");
        assert_eq!((turns[0].tokens.clone(), turns[0].audio.len()), (vec![7], 1_920));
        assert_eq!((turns[0].start, turns[0].end), (3, None));
    }

    #[test]
    fn upsample_covers_the_clip_at_three_halves() {
        let x: Vec<f32> = (0..160).map(|i| i as f32).collect();
        let y = upsample(&x, 240);
        assert_eq!(y.len(), 240);
        assert_eq!(y[0], 0.0);
        assert!((y[3] - 2.0).abs() < 1e-6, "{}", y[3]);
        // Past the end the last sample is held.
        assert_eq!(*y.last().unwrap(), 159.0);
    }
}
