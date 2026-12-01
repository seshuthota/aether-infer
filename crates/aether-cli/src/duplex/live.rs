//! `aether duplex --live`: the microphone and the speaker through the PC's
//! audio, one 80 ms step at a time, with the reference's per-step log
//! (`eval/live.py`'s `steps` and `timing`).
//!
//! The microphone is the clock. A step starts when its ear row's last sample
//! (`1280·j + 1519`) has arrived, exactly as the reference's `EarStream`
//! pulls it; a step slower than 80 ms pushes the next one back. Nothing is
//! dropped silently: the microphone's ring bounds its backlog and counts
//! what it dropped, the speaker counts the frames it played as silence while
//! the model still owed audio, and every step's `ms` (the engine's own time,
//! microphone waits excluded) and `behind_ms` (how long ago the row's last
//! sample arrived) go to the JSON.
//!
//! `--replay FILE` replaces the microphone with a 16 kHz WAV played in real
//! time. The loop, the rings and the log are the same, which is how the
//! plumbing is checked without a talker and how a run is repeated.

#![cfg_attr(not(feature = "live"), allow(dead_code))]

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

pub(crate) const IN_RATE: u32 = 16_000;
pub(crate) const OUT_RATE: u32 = 24_000;
/// The first ear row reads 240 samples of lookahead past its 1280, so the
/// first step takes 1520 samples and every later one 1280 (the reference's
/// `EarStream` asks for exactly this much on each row).
const FIRST: usize = 1_520;
const STEP: usize = 1_280;
/// 80 ms of the codec's 24 kHz.
const FRAME: usize = 1_920;
const STEP_MS: f64 = 80.0;

/// What `--live` runs with, from the CLI's flags.
pub(crate) struct Options {
    pub replay: Option<PathBuf>,
    pub mic: Option<String>,
    pub speaker: Option<String>,
    pub silent: bool,
    pub seconds: Option<f64>,
    pub buffer_ms: u32,
    pub max_late_ms: u32,
    pub wav: PathBuf,
    pub json: Option<PathBuf>,
}

/// The microphone's 16 kHz stream. The device (or the replay) pushes what the
/// reference calls the microphone's chunks; the engine takes one row's worth
/// at a time and blocks until it is there.
struct Mic {
    state: Mutex<MicState>,
    ready: Condvar,
    /// How many samples the ring keeps while the engine is behind; the oldest
    /// go first and are counted.
    cap: usize,
}

struct MicState {
    queued: VecDeque<f32>,
    /// The absolute index (16 kHz samples since opening) of `queued`'s front.
    head: u64,
    /// `(one past a chunk's last sample, when the chunk arrived)`.
    arrivals: VecDeque<(u64, Instant)>,
    /// Everything the microphone delivered, for the left channel of the WAV
    /// (what was said, not only what was stepped through).
    heard: Vec<f32>,
    closed: bool,
    /// The device failed (not a transient xrun): the run ends with it.
    error: Option<String>,
    dropped: u64,
}

impl Mic {
    fn new(cap: usize) -> Mic {
        // A cap below the first row's 1520 samples would make `take`
        // unsatisfiable; `run` refuses such a flag, this is the backstop.
        let cap = cap.max(FIRST);
        Mic {
            state: Mutex::new(MicState {
                queued: VecDeque::new(),
                head: 0,
                arrivals: VecDeque::new(),
                // Two minutes of headroom: a reallocation inside the audio
                // callback is a glitch, and the context bounds the run.
                heard: Vec::with_capacity(IN_RATE as usize * 120),
                closed: false,
                error: None,
                dropped: 0,
            }),
            ready: Condvar::new(),
            cap,
        }
    }

    /// One chunk of 16 kHz samples, timestamped when it reached the host (the
    /// device callback, or the replay clock).
    fn push(&self, samples: &[f32], at: Instant) {
        let mut st = self.state.lock().unwrap();
        if st.closed {
            return;
        }
        st.heard.extend_from_slice(samples);
        st.queued.extend(samples.iter().copied());
        let end = st.head + st.queued.len() as u64;
        st.arrivals.push_back((end, at));
        let excess = st.queued.len().saturating_sub(self.cap);
        if excess > 0 {
            st.queued.drain(..excess);
            st.head += excess as u64;
            st.dropped += excess as u64;
        }
        self.ready.notify_all();
    }

    /// Waits for `want` samples and takes them; `None` when the stream is
    /// closed and fewer than one full row is left (the reference's
    /// `AudioEnded`: the last, partial row is heard but never read).
    /// `waited` accumulates the time spent waiting, which the step's `ms`
    /// excludes.
    fn take(&self, want: usize, stop: &AtomicBool, until: Option<Instant>, waited: &mut Duration) -> Option<Taken> {
        let t = Instant::now();
        let mut st = self.state.lock().unwrap();
        loop {
            if st.queued.len() >= want {
                break;
            }
            if st.closed || stop.load(Ordering::Relaxed) || until.is_some_and(|u| Instant::now() >= u) {
                *waited += t.elapsed();
                return None;
            }
            let (guard, _) = self.ready.wait_timeout(st, Duration::from_millis(20)).unwrap();
            st = guard;
        }
        *waited += t.elapsed();
        if st.queued.len() < want {
            return None;
        }
        let last = st.head + want as u64 - 1;
        // The chunk that brought the row's last sample (`live.py`'s
        // `mic.arrived`): the driver reads its age after the step, as the
        // reference does, not before it.
        let arrived = st.arrivals.iter().find(|(end, _)| *end > last).map(|(_, at)| *at);
        let block: Vec<f32> = st.queued.drain(..want).collect();
        st.head += want as u64;
        while st.arrivals.front().is_some_and(|(end, _)| *end <= st.head) {
            st.arrivals.pop_front();
        }
        Some(Taken { block, arrived })
    }

    fn close(&self) {
        let mut st = self.state.lock().unwrap();
        st.closed = true;
        self.ready.notify_all();
    }

    /// A device failure (as opposed to an xrun, which the backend recovers
    /// from): the stream is gone.
    fn fail(&self, msg: String) {
        let mut st = self.state.lock().unwrap();
        st.error = Some(msg);
        st.closed = true;
        self.ready.notify_all();
    }

    fn device_error(&self) -> Option<String> {
        self.state.lock().unwrap().error.clone()
    }

    fn heard(&self) -> Vec<f32> {
        self.state.lock().unwrap().heard.clone()
    }

    fn dropped(&self) -> u64 {
        self.state.lock().unwrap().dropped
    }
}

struct Taken {
    block: Vec<f32>,
    /// When the row's last sample reached the host.
    arrived: Option<Instant>,
}

/// The speaker's jitter buffer: the engine enqueues a step's 24 kHz samples,
/// the device callback drains them. `prefill` frames are collected before the
/// first sound so a step boundary does not starve the device; after that the
/// callback plays what is there (and counts the frames it had to play as
/// silence while a turn was open).
struct Speaker {
    state: Mutex<Spk>,
}

struct Spk {
    queue: VecDeque<f32>,
    scratch: Vec<f32>,
    /// The callback's mono frames, reused across callbacks.
    frames: Vec<f32>,
    /// 24 kHz to the device's rate; `None` when they are the same.
    resample: Option<Linear>,
    /// The device's rate: the queue is at it, not at the codec's 24 kHz.
    rate: u32,
    prefill: usize,
    /// A stalled output stream must not grow the queue forever.
    cap: usize,
    started: bool,
    /// A turn is open: the model owes the next frame.
    owed: bool,
    underruns: u64,
    underrun_frames: u64,
    played: u64,
    high_water: usize,
    dropped: u64,
}

/// What the speaker did, in the JSON's shape.
struct SpkReport {
    underruns: u64,
    underrun_ms: f64,
    high_water_ms: f64,
    dropped_ms: f64,
}

impl Speaker {
    fn new(buffer_ms: u32, out_rate: u32) -> Speaker {
        Speaker {
            state: Mutex::new(Spk {
                queue: VecDeque::new(),
                scratch: Vec::new(),
                frames: Vec::new(),
                resample: (out_rate != OUT_RATE).then(|| Linear::new(OUT_RATE, out_rate)),
                rate: out_rate,
                prefill: buffer_ms as usize * out_rate as usize / 1000,
                cap: 2 * out_rate as usize,
                started: false,
                owed: false,
                underruns: 0,
                underrun_frames: 0,
                played: 0,
                high_water: 0,
                dropped: 0,
            }),
        }
    }

    /// A step's 24 kHz samples.
    fn enqueue(&self, samples: &[f32]) {
        let mut guard = self.state.lock().unwrap();
        let st = &mut *guard;
        match &mut st.resample {
            None => st.queue.extend(samples.iter().copied()),
            Some(r) => {
                st.scratch.clear();
                r.run(samples, &mut st.scratch);
                st.queue.extend(st.scratch.iter().copied());
            }
        }
        st.high_water = st.high_water.max(st.queue.len());
        let excess = st.queue.len().saturating_sub(st.cap);
        if excess > 0 {
            st.queue.drain(..excess);
            st.dropped += excess as u64;
        }
    }

    /// A turn opened or closed. A turn that ends with less queued than the
    /// prefill (a one-frame murmur, or the tail of the run) still plays: the
    /// prefill is only there to survive a step boundary, and waiting for
    /// more audio that will never come would drop it.
    fn owed(&self, owed: bool) {
        let mut st = self.state.lock().unwrap();
        st.owed = owed;
        if !owed && !st.queue.is_empty() {
            st.started = true;
        }
    }

    fn empty(&self) -> bool {
        self.state.lock().unwrap().queue.is_empty()
    }

    /// How much is waiting, in milliseconds at the device's rate.
    fn queued_ms(&self) -> f64 {
        let st = self.state.lock().unwrap();
        st.queue.len() as f64 / st.rate as f64 * 1000.0
    }

    fn report(&self) -> SpkReport {
        let st = self.state.lock().unwrap();
        SpkReport {
            underruns: st.underruns,
            underrun_ms: st.underrun_frames as f64 / st.rate as f64 * 1000.0,
            high_water_ms: st.high_water as f64 / st.rate as f64 * 1000.0,
            dropped_ms: st.dropped as f64 / st.rate as f64 * 1000.0,
        }
    }
}

impl Spk {
    /// The next output sample: `Some` from the queue, `None` for silence.
    fn next(&mut self) -> Option<f32> {
        if !self.started {
            if self.queue.len() < self.prefill {
                return None;
            }
            self.started = true;
        }
        self.queue.pop_front()
    }

    /// One device callback's worth of mono frames. Silence before the
    /// prefill is the buffer working, not a starve; a callback that runs
    /// dry once started, while a turn is open, is counted.
    fn pull(&mut self, out: &mut [f32]) {
        let mut silent = 0u64;
        for v in out.iter_mut() {
            match self.next() {
                Some(x) => *v = x,
                None => {
                    *v = 0.0;
                    silent += 1;
                }
            }
        }
        self.played += out.len() as u64;
        if silent > 0 && self.started && self.owed {
            self.underruns += 1;
            self.underrun_frames += silent;
        }
    }
}

/// A streaming linear resampler: `step` input samples per output sample. It
/// carries the last input sample across calls, so a stream keeps its phase.
/// Good enough for a device that cannot take 16 or 24 kHz itself; the ALSA
/// plug layer, PipeWire and CoreAudio convert in the OS when they can.
struct Linear {
    step: f64,
    at: f64,
    carry: Option<f32>,
}

impl Linear {
    fn new(input: u32, output: u32) -> Linear {
        Linear { step: input as f64 / output as f64, at: 0.0, carry: None }
    }

    fn run(&mut self, x: &[f32], out: &mut Vec<f32>) {
        if x.is_empty() {
            return;
        }
        // The sample just before this chunk is the previous chunk's last, or
        // (at the start of a stream) the first sample itself.
        let before = *self.carry.get_or_insert(x[0]);
        while self.at < x.len() as f64 {
            let j = self.at.floor();
            let f = (self.at - j) as f32;
            let value = if j < 0.0 {
                // The deferred last fraction of the previous chunk.
                before + (x[0] - before) * f
            } else {
                let j = j as usize;
                if f == 0.0 {
                    x[j]
                } else if let Some(&b) = x.get(j + 1) {
                    x[j] + (b - x[j]) * f
                } else {
                    // The next sample is the next chunk's; ask again then.
                    break;
                }
            };
            out.push(value);
            self.at += self.step;
        }
        self.at -= x.len() as f64;
        self.carry = x.last().copied();
    }
}

/// One step as `eval/live.py` logs it.
struct Step {
    frame: usize,
    speaking: bool,
    /// The engine's own time for the step (microphone waits excluded); `None`
    /// for the first step, which has no previous mark.
    ms: Option<f64>,
    behind_ms: f64,
}

impl Step {
    fn late(&self) -> bool {
        self.ms.is_some_and(|ms| ms > STEP_MS)
    }
}

/// live.py's `timing`: per class of step and behind the microphone, with the
/// median, the 95th percentile, the slowest, and how many went over 80 ms.
fn timing_json(steps: &[Step]) -> String {
    let listening: Vec<f64> = steps.iter().filter(|s| !s.speaking).filter_map(|s| s.ms).collect();
    let speaking: Vec<f64> = steps.iter().filter(|s| s.speaking).filter_map(|s| s.ms).collect();
    let behind: Vec<f64> = steps.iter().map(|s| s.behind_ms).collect();
    let mut minutes: std::collections::BTreeMap<u64, Vec<f64>> = std::collections::BTreeMap::new();
    for s in steps.iter().filter(|s| s.speaking) {
        if let Some(ms) = s.ms {
            let minute = (s.frame as f64 * 0.08 / 60.0) as u64;
            minutes.entry(minute).or_default().push(ms);
        }
    }
    let by_minute: Vec<String> = minutes.iter_mut().map(|(m, v)| format!("\"{m}\": {}", one(median_of(v)))).collect();
    format!(
        "{{\"ms per step, listening\": {}, \"ms per step, speaking\": {}, \"ms behind the microphone\": {}, \"ms per speaking step, median by minute\": {{{}}}}}",
        summary(&listening),
        summary(&speaking),
        summary(&behind),
        by_minute.join(", ")
    )
}

fn summary(values: &[f64]) -> String {
    if values.is_empty() {
        return "null".to_string();
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let p95 = v[((0.95 * (v.len() - 1) as f64) as usize).min(v.len() - 1)];
    let over = v.iter().filter(|ms| **ms > STEP_MS).count();
    format!(
        "{{\"steps\": {}, \"median\": {}, \"95th\": {}, \"slowest\": {}, \"over 80 ms\": {}}}",
        v.len(),
        one(median_of(&mut v)),
        one(p95),
        one(*v.last().unwrap()),
        over
    )
}

/// `statistics.median`: the middle value, or the mean of the two middles.
fn median_of(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n == 0 {
        f64::NAN
    } else if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

fn one(v: f64) -> String {
    format!("{v:.1}")
}

#[cfg(feature = "live")]
mod device;

#[cfg(feature = "live")]
pub(crate) use device::{devices, run};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_resampler_carries_phase_across_chunks() {
        // 48 kHz to 16 kHz is every third sample, and a chunk boundary is
        // not allowed to shift it.
        let x: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let mut r = Linear::new(48_000, 16_000);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        r.run(&x[..5], &mut a);
        r.run(&x[5..], &mut b);
        let mut y = a.clone();
        y.extend(b);
        assert_eq!(y, vec![0.0, 3.0, 6.0, 9.0]);
        // 24 kHz to 48 kHz puts a sample halfway between each pair. The
        // position past the chunk's last sample belongs to the next chunk.
        let mut r = Linear::new(24_000, 48_000);
        let mut y = Vec::new();
        r.run(&[0.0, 2.0, 4.0], &mut y);
        assert_eq!(y, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        let mut z = Vec::new();
        r.run(&[6.0, 8.0], &mut z);
        assert_eq!(z, vec![5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn the_microphone_times_the_row_it_hands_over_and_bounds_its_backlog() {
        let stop = AtomicBool::new(false);
        let mic = Mic::new(4_096);
        let mut waited = Duration::ZERO;
        assert!(mic.take(FIRST, &stop, Some(Instant::now()), &mut waited).is_none(), "nothing pushed yet");
        let t0 = Instant::now();
        mic.push(&vec![0.5; 1_280], t0);
        mic.push(&vec![0.5; 1_280], t0 + Duration::from_millis(80));
        let taken = mic.take(FIRST, &stop, None, &mut waited).unwrap();
        assert_eq!(taken.block.len(), FIRST);
        // The row's last sample (1519) is in the second chunk, not the newest
        // one the ring holds: the age is that chunk's, as `mic.arrived` is.
        assert_eq!(taken.arrived, Some(t0 + Duration::from_millis(80)));
        // The ring drops the oldest, never the newest.
        let small = Mic::new(2_000);
        small.push(&[1.0; 1_500], Instant::now());
        small.push(&[2.0; 1_500], Instant::now());
        assert_eq!(small.dropped(), 1_000);
        let taken = small.take(1_000, &stop, None, &mut waited).unwrap();
        assert!(taken.block[..500].iter().all(|v| *v == 1.0), "the oldest of the kept samples");
        assert!(taken.block[500..].iter().all(|v| *v == 2.0), "the newest samples survive");
        // Closed with a partial row left: heard, never read.
        small.push(&[3.0; 100], Instant::now());
        small.close();
        assert!(small.take(STEP, &stop, None, &mut waited).is_none());
        assert_eq!(small.heard().len(), 3_100);
        // A cap below the first row cannot stall the loop.
        let tiny = Mic::new(1);
        tiny.push(&vec![0.5; FIRST], Instant::now());
        assert!(tiny.take(FIRST, &stop, Some(Instant::now()), &mut waited).is_some());
    }

    #[test]
    fn the_speaker_prefills_but_never_holds_a_turn_short_of_the_prefill() {
        let spk = Speaker::new(160, OUT_RATE);
        let mut cb = vec![0.0; 480];
        spk.enqueue(&vec![0.25; FRAME]);
        // One frame is less than the 160 ms prefill: silence, and the prefill
        // is not counted as a starve even though a turn is open.
        spk.owed(true);
        spk.state.lock().unwrap().pull(&mut cb);
        assert_eq!(spk.report().underruns, 0);
        assert_eq!(spk.report().underrun_ms, 0.0);
        // A turn shorter than the prefill still plays when it ends.
        spk.owed(false);
        let mut heard = 0usize;
        for _ in 0..(FRAME + 480) {
            let mut one = [0.0f32];
            spk.state.lock().unwrap().pull(&mut one);
            if one[0] == 0.25 {
                heard += 1;
            }
        }
        assert_eq!(heard, FRAME, "the whole frame plays after the turn closes");
        // Once started, a dry callback while a turn is open is a starve;
        // between turns it is not.
        spk.owed(false);
        spk.state.lock().unwrap().pull(&mut cb);
        assert_eq!(spk.report().underruns, 0);
        spk.owed(true);
        spk.state.lock().unwrap().pull(&mut cb);
        let report = spk.report();
        assert_eq!(report.underruns, 1);
        assert!((report.underrun_ms - 480.0 / OUT_RATE as f64 * 1000.0).abs() < 1e-6, "{}", report.underrun_ms);
        // One frame was enqueued: the high water is 80 ms, below the prefill.
        assert!((report.high_water_ms - 80.0).abs() < 0.001, "{}", report.high_water_ms);
    }

    #[test]
    fn the_speaker_bounds_its_queue_and_counts_what_it_drops() {
        let spk = Speaker::new(160, OUT_RATE);
        spk.enqueue(&vec![0.5; 3 * OUT_RATE as usize]);
        let report = spk.report();
        assert!((report.dropped_ms - 1000.0).abs() < 1.0, "{}", report.dropped_ms);
        assert!((report.high_water_ms - 3000.0).abs() < 1.0, "{}", report.high_water_ms);
    }

    #[test]
    fn the_timing_summary_is_live_pys() {
        // live.py: median, 95th at floor(0.95*(n-1)), slowest, and `> 80`.
        let mut steps = Vec::new();
        for (i, ms) in [10.0, 20.0, 30.0, 90.0, 100.0].into_iter().enumerate() {
            steps.push(Step { frame: i + 1, speaking: i % 2 == 0, ms: Some(ms), behind_ms: 5.0 });
        }
        steps.push(Step { frame: 6, speaking: true, ms: None, behind_ms: 5.0 });
        let t = timing_json(&steps);
        // Listening [20, 90], speaking [10, 30, 100]; 95th at floor(0.95·(n−1)).
        assert!(t.contains("\"ms per step, listening\": {\"steps\": 2, \"median\": 55.0, \"95th\": 20.0, \"slowest\": 90.0, \"over 80 ms\": 1}"), "{t}");
        assert!(t.contains("\"ms per step, speaking\": {\"steps\": 3, \"median\": 30.0, \"95th\": 30.0, \"slowest\": 100.0, \"over 80 ms\": 1}"), "{t}");
        assert!(!t.contains("\"timed\""), "live.py's timing has four keys: {t}");
    }
}
