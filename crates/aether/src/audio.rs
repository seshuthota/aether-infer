//! Audio for a speech encoder: Whisper's log-mel spectrogram, as its
//! feature extractor (`WhisperFeatureExtractor`) computes it.
//!
//! The library takes samples, not files: decoding WAV / FLAC and resampling
//! are not inference, and live in the CLI and the app. An [`Audio`] is mono
//! f32 PCM at a stated rate; Whisper wants 16 kHz.
//!
//! The features of one 30-second window ([`LogMel::features`]):
//!
//! 1. the samples are cut or zero-padded to 30 s (480 000);
//! 2. reflected by 200 samples at each end (`center=True`), then framed:
//!    400-sample frames every 160, a periodic Hann window, 3001 frames of
//!    which the last is dropped;
//! 3. the power spectrum of each frame (an FFT of 400 points: 201 bins);
//! 4. a mel filter bank ([`mel_filters`]: Slaney's scale and area
//!    normalization, 0–8 kHz);
//! 5. `log10` (floored at 1e-10), clamped to the window's maximum − 8, then
//!    `(x + 4) / 4`.
//!
//! The arithmetic is f64 up to the logarithm (the reference's torch path is
//! f32, so the two agree to f32 rounding, not bit for bit).
//!
//! LFM3-Audio's features ([`LogMel::features_clip`], [`MelStyle::Floor`])
//! use the same filter bank and frames at 128 bins, with three differences:
//! the whole clip, right-padded to whole hops; no centring (frame `t` starts
//! at sample `160 t`); and `log10` clamped at a fixed −12 instead of the
//! maximum − 8.

use crate::pool::{ThreadPool, par_chunks_mut};
use std::f64::consts::PI;

/// Mono PCM: `samples` in `[-1, 1]` at `rate` samples a second.
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    pub rate: u32,
    pub samples: Vec<f32>,
}

impl Audio {
    /// Audio from its samples; the rate must be positive and every sample
    /// finite.
    pub fn new(rate: u32, samples: Vec<f32>) -> Result<Audio, String> {
        if rate == 0 {
            return Err("a sample rate of 0".into());
        }
        if let Some(i) = samples.iter().position(|s| !s.is_finite()) {
            return Err(format!("sample {i} is not a finite number"));
        }
        Ok(Audio { rate, samples })
    }

    /// The clip's length in seconds.
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / self.rate as f64
    }
}

/// A complex number as (re, im).
type C = (f64, f64);

fn mul(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

/// A complex FFT of one size, any size: Cooley–Tukey decimation in time over
/// the size's factors (4, 2, 3, 5, then any odd prime), each combined by a
/// direct DFT of that radix. Whisper's 400 is 4 · 4 · 5 · 5.
pub struct Fft {
    n: usize,
    factors: Vec<usize>,
    /// `twiddle[k] = exp(-2πi k / n)`.
    twiddle: Vec<C>,
}

impl Fft {
    pub fn new(n: usize) -> Fft {
        assert!(n > 0, "an FFT of size 0");
        let mut factors = Vec::new();
        let mut m = n;
        for p in [4, 2, 3, 5] {
            while m.is_multiple_of(p) {
                factors.push(p);
                m /= p;
            }
        }
        let mut p = 7;
        while m > 1 {
            while m.is_multiple_of(p) {
                factors.push(p);
                m /= p;
            }
            p += 2;
        }
        let twiddle = (0..n).map(|k| (-2.0 * PI * k as f64 / n as f64).sin_cos()).map(|(s, c)| (c, s)).collect();
        Fft { n, factors, twiddle }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// `out[k] = Σ_j x[j] · exp(-2πi jk / n)`.
    pub fn run(&self, x: &[C], out: &mut [C]) {
        assert!(x.len() == self.n && out.len() == self.n);
        self.step(x, 0, 1, out, 0);
    }

    /// The DFT of `x[offset + j · stride]` for `j < out.len()`, into `out`,
    /// whose length is `n / stride`; `f` indexes the factor to split by.
    fn step(&self, x: &[C], offset: usize, stride: usize, out: &mut [C], f: usize) {
        let m = out.len();
        if m == 1 {
            out[0] = x[offset];
            return;
        }
        let p = self.factors[f];
        let q = m / p;
        // p interleaved sub-sequences, each transformed into its own run of
        // q outputs.
        for r in 0..p {
            self.step(x, offset + r * stride, stride * p, &mut out[r * q..(r + 1) * q], f + 1);
        }
        // X[k + s·q] = Σ_r W_m^{r (k + s q)} · Sub_r[k]: the positions read
        // for one k (r·q + k) are the ones written (k + s·q), so a k at a
        // time through a small buffer works in place. W_m is W_n^stride.
        let mut sub = [(0.0, 0.0); 16];
        let mut big = Vec::new();
        let sub: &mut [C] = if p <= 16 {
            &mut sub[..p]
        } else {
            big.resize(p, (0.0, 0.0));
            &mut big
        };
        for k in 0..q {
            for (r, s) in sub.iter_mut().enumerate() {
                *s = out[r * q + k];
            }
            for s in 0..p {
                let idx = k + s * q;
                let mut acc = (0.0, 0.0);
                for (r, &v) in sub.iter().enumerate() {
                    let w = self.twiddle[(r * idx) % m * stride];
                    let t = mul(w, v);
                    acc = (acc.0 + t.0, acc.1 + t.1);
                }
                out[idx] = acc;
            }
        }
    }
}

/// Slaney's mel scale (librosa's default, `htk=False`): linear below 1 kHz,
/// logarithmic above.
fn hz_to_mel(f: f64) -> f64 {
    if f < 1000.0 { 3.0 * f / 200.0 } else { 15.0 + (f / 1000.0).ln() * 27.0 / 6.4f64.ln() }
}

fn mel_to_hz(m: f64) -> f64 {
    if m < 15.0 { 200.0 * m / 3.0 } else { 1000.0 * (6.4f64.ln() / 27.0 * (m - 15.0)).exp() }
}

/// The mel filter bank, `[mels][bins]` with `bins = n_fft / 2 + 1`: `mels`
/// triangles evenly spaced on Slaney's mel scale between 0 Hz and `max_hz`,
/// each scaled by 2 / its width in Hz (Slaney's area normalization). The
/// FFT bins sit at `k · (rate / 2) / (bins − 1)`, as the reference computes
/// them (`linspace(0, rate // 2, bins)`).
pub fn mel_filters(mels: usize, n_fft: usize, rate: u32, max_hz: f64) -> Vec<f64> {
    let bins = n_fft / 2 + 1;
    let top = hz_to_mel(max_hz);
    let pts: Vec<f64> = (0..mels + 2).map(|i| mel_to_hz(top * i as f64 / (mels + 1) as f64)).collect();
    let nyquist = (rate / 2) as f64;
    let mut out = vec![0.0; mels * bins];
    for m in 0..mels {
        let (lo, mid, hi) = (pts[m], pts[m + 1], pts[m + 2]);
        let norm = 2.0 / (hi - lo);
        for b in 0..bins {
            let f = nyquist * b as f64 / (bins - 1) as f64;
            let w = ((f - lo) / (mid - lo)).min((hi - f) / (hi - mid)).max(0.0);
            out[m * bins + b] = w * norm;
        }
    }
    out
}

/// How the log energies are bounded and where the frames sit: the two
/// front ends differ only here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MelStyle {
    /// Whisper's: frames centred (the signal reflected by `n_fft / 2` at
    /// each end), `log10` floored at 1e-10 and clamped to the maximum − 8.
    Whisper,
    /// LFM3-Audio's (`Lfm3AudioFeatureExtractor`): frames from sample 0 with
    /// no padding in front, `log10` clamped below at `floor` (−12).
    Floor(f32),
}

/// A log-mel front end for one model: the filter bank and the FFT, built
/// once.
pub struct LogMel {
    pub mels: usize,
    pub n_fft: usize,
    pub hop: usize,
    pub rate: u32,
    /// Samples of one window (30 s; Whisper's only).
    pub window_samples: usize,
    pub style: MelStyle,
    filters: Vec<f64>,
    hann: Vec<f64>,
    fft: Fft,
}

impl LogMel {
    /// Whisper's: 16 kHz, a 400-point FFT every 160 samples, `mels` bins
    /// (80, or 128 for large-v3), 30-second windows.
    pub fn whisper(mels: usize) -> LogMel {
        LogMel::new(mels, MelStyle::Whisper)
    }

    /// LFM3-Audio's: Whisper's filter bank at 128 bins, 400-point frames every
    /// 160 samples, but no centring and a fixed floor (see
    /// [`LogMel::features_clip`]).
    pub fn lfm3_audio() -> LogMel {
        LogMel::new(128, MelStyle::Floor(-12.0))
    }

    fn new(mels: usize, style: MelStyle) -> LogMel {
        let n_fft = 400;
        LogMel {
            mels,
            n_fft,
            hop: 160,
            rate: 16000,
            window_samples: 30 * 16000,
            style,
            filters: mel_filters(mels, n_fft, 16000, 8000.0),
            // Periodic Hann: torch.hann_window's default.
            hann: (0..n_fft).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / n_fft as f64).cos()).collect(),
            fft: Fft::new(n_fft),
        }
    }

    /// LFM3-Audio's frame count for a clip of `samples`: the clip is
    /// right-padded with zeros to `n_fft` plus a whole number of hops (at
    /// least `n_fft`), so no sample is dropped.
    pub fn clip_frames(&self, samples: usize) -> usize {
        let padded = if samples < self.n_fft { self.n_fft } else { samples + (self.hop - (samples - self.n_fft) % self.hop) % self.hop };
        1 + (padded - self.n_fft) / self.hop
    }

    /// The features of a whole clip under [`MelStyle::Floor`]:
    /// [`LogMel::clip_frames`] frames, frame `t` over samples `t · hop ..
    /// t · hop + n_fft` (zeros past the end), frame-major `[frames][mels]`.
    pub fn features_clip(&self, samples: &[f32], pool: Option<&ThreadPool>) -> Vec<f32> {
        let frames = self.clip_frames(samples.len());
        self.log_mel(samples, samples.len(), frames, pool)
    }

    /// Complete windows in a stream that has `avail` samples buffered: the
    /// reference's `Lfm3AudioFeatureExtractor.stream` without `is_final` (no
    /// padding, the tail waits for the next chunk).
    pub fn stream_frames(&self, avail: usize) -> usize {
        if avail < self.n_fft { 0 } else { 1 + (avail - self.n_fft) / self.hop }
    }

    /// [`LogMel::stream_frames`]'s `count` frames over `x`, which starts at the
    /// stream's current sample: frame `r` reads `x[r · hop .. r · hop +
    /// n_fft]` (zeros past the end), frame-major into `out`. The
    /// [`MelStyle::Floor`] path only (LFM3-Audio's streaming front end).
    pub(crate) fn frames_into(&self, x: &[f32], count: usize, out: &mut [f32], pool: Option<&ThreadPool>) {
        assert!(matches!(self.style, MelStyle::Floor(_)), "streaming mel is LFM3-Audio's style");
        assert_eq!(self.n_fft, 400, "the streaming front end's stack scratch holds 400 bins");
        let MelStyle::Floor(floor) = self.style else { unreachable!() };
        let floor = 10f64.powf(floor as f64);
        let (mels, bins, n_fft, hop) = (self.mels, self.n_fft / 2 + 1, self.n_fft, self.hop);
        assert!(out.len() >= count * mels);
        par_chunks_mut(pool, &mut out[..count * mels], mels, &|t, row| {
            // The FFT's windows, its spectra and the mel powers, on the stack:
            // 400 points and 201 bins, one alloc-free frame.
            let mut buf = [(0.0f64, 0.0f64); 400];
            for (i, b) in buf[..n_fft].iter_mut().enumerate() {
                b.0 = x.get(t * hop + i).map_or(0.0, |&v| v as f64) * self.hann[i];
            }
            let mut spec = [(0.0f64, 0.0f64); 400];
            self.fft.run(&buf[..n_fft], &mut spec[..n_fft]);
            let mut power = [0.0f64; 201];
            for (p, s) in power[..bins].iter_mut().zip(&spec[..bins]) {
                *p = s.0 * s.0 + s.1 * s.1;
            }
            for (m, o) in row.iter_mut().enumerate() {
                let e: f64 = self.filters[m * bins..(m + 1) * bins].iter().zip(&power[..bins]).map(|(w, p)| w * p).sum();
                *o = ((e.max(floor).log10() as f32) + 4.0) / 4.0;
            }
        });
    }

    /// Frames of one window: 3000 for Whisper.
    pub fn frames(&self) -> usize {
        self.window_samples / self.hop
    }

    /// The features of the window starting at `samples[0]`, frame-major:
    /// `[frames][mels]` (the reference's `input_features` is the transpose).
    /// Samples past the window are ignored; a short clip is zero-padded to
    /// the window first (the processor's default, `max_length` padding).
    pub fn features(&self, samples: &[f32], pool: Option<&ThreadPool>) -> Vec<f32> {
        let x = &samples[..samples.len().min(self.window_samples)];
        self.log_mel(x, self.window_samples, self.frames(), pool)
    }

    /// The features of a whole clip, any length: `len / hop` frames, the
    /// reflection at the clip's own ends and the clamp at the clip's own
    /// maximum. This is the processor's long-form setting (`truncation=False,
    /// padding="longest"`), whose windows [`LogMel::window`] cuts. A clip of
    /// at most one window gets [`LogMel::features`] instead, as the
    /// processor gives it by default.
    pub fn features_long(&self, samples: &[f32], pool: Option<&ThreadPool>) -> Vec<f32> {
        if samples.len() <= self.window_samples {
            return self.features(samples, pool);
        }
        self.log_mel(samples, samples.len(), samples.len() / self.hop, pool)
    }

    /// The window of `frames()` frames of `features` (`[n][mels]`) starting
    /// at frame `seek`, zero-padded past the end (zeros of the normalized
    /// features, as the reference pads a window's input).
    pub fn window(&self, features: &[f32], seek: usize) -> Vec<f32> {
        let (mels, frames) = (self.mels, self.frames());
        let n = features.len() / mels;
        let mut out = vec![0f32; frames * mels];
        let take = n.saturating_sub(seek).min(frames);
        out[..take * mels].copy_from_slice(&features[seek * mels..(seek + take) * mels]);
        out
    }

    /// `frames` frames over a signal of `len` samples whose first
    /// `x.len()` are `x` and the rest zeros.
    fn log_mel(&self, x: &[f32], len: usize, frames: usize, pool: Option<&ThreadPool>) -> Vec<f32> {
        if self.style != MelStyle::Whisper {
            let mut out = vec![0f32; frames * self.mels];
            self.frames_into(x, frames, &mut out, pool);
            return out;
        }
        let at = |i: usize| x.get(i).map_or(0.0, |&v| v as f64);
        let whisper = self.style == MelStyle::Whisper;
        // Whisper's `center=True`: the signal reflected by n_fft / 2 at each
        // end, its edge sample not repeated. LFM3-Audio's frames start at
        // sample 0 and read zeros past the end.
        let half = if whisper { self.n_fft / 2 } else { 0 };
        let sample = |e: isize| -> f64 {
            if !whisper {
                return at(e as usize);
            }
            let i = if e < 0 {
                (-e) as usize
            } else if e as usize >= len {
                2 * (len - 1) - e as usize
            } else {
                e as usize
            };
            at(i)
        };
        let floor = match self.style {
            MelStyle::Whisper => 1e-10,
            // log10 then a clamp at the floor: the same as flooring the energy.
            MelStyle::Floor(f) => 10f64.powf(f as f64),
        };
        let (mels, bins) = (self.mels, self.n_fft / 2 + 1);
        let mut out = vec![0f32; frames * mels];
        par_chunks_mut(pool, &mut out, mels, &|t, row| {
            let start = (t * self.hop) as isize - half as isize;
            let buf: Vec<C> = (0..self.n_fft).map(|i| (sample(start + i as isize) * self.hann[i], 0.0)).collect();
            let mut spec = vec![(0.0, 0.0); self.n_fft];
            self.fft.run(&buf, &mut spec);
            let power: Vec<f64> = spec[..bins].iter().map(|&(re, im)| re * re + im * im).collect();
            for (m, o) in row.iter_mut().enumerate() {
                let e: f64 = self.filters[m * bins..(m + 1) * bins].iter().zip(&power).map(|(w, p)| w * p).sum();
                *o = e.max(floor).log10() as f32;
            }
        });
        let top = if whisper { out.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)) - 8.0 } else { f32::NEG_INFINITY };
        for v in &mut out {
            *v = (v.max(top) + 4.0) / 4.0;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::json::Json;
    use crate::format::safetensors::SafeTensors;
    use crate::testutil::golden;

    fn get(st: &SafeTensors, name: &str) -> Option<(Vec<usize>, Vec<f32>)> {
        let v = st.get(name)?;
        let mut out = vec![0.0; v.numel()];
        v.to_f32(&mut out);
        Some((v.shape.to_vec(), out))
    }

    /// A cosine at bin `b` of an n-point FFT puts n/2 on bins b and n − b and
    /// nothing elsewhere (an identity, for sizes with each kind of factor).
    #[test]
    fn fft_of_a_cosine_is_two_bins() {
        for n in [1, 2, 3, 4, 5, 8, 12, 25, 49, 60, 77, 400, 512] {
            let fft = Fft::new(n);
            for b in [0, 1, n / 3, n / 2] {
                let x: Vec<C> = (0..n).map(|j| ((2.0 * PI * (b * j) as f64 / n as f64).cos(), 0.0)).collect();
                let mut out = vec![(0.0, 0.0); n];
                fft.run(&x, &mut out);
                for (k, &(re, im)) in out.iter().enumerate() {
                    let want = match (k == b % n, k == (n - b) % n) {
                        (true, true) => n as f64,
                        (true, false) | (false, true) => n as f64 / 2.0,
                        _ => 0.0,
                    };
                    assert!((re - want).abs() < 1e-9 * n as f64 && im.abs() < 1e-9 * n as f64, "n {n} b {b} k {k}: ({re}, {im}), want {want}");
                }
            }
        }
    }

    /// The filter bank equals the one the checkpoint's processor saved
    /// (`preprocessor_config.json`'s `mel_filters`, [80][201] as stored).
    #[test]
    fn mel_filters_match_the_processor() {
        let Some(p) = golden("models/whisper-tiny/preprocessor_config.json") else { return };
        let j = Json::parse(&std::fs::read_to_string(p).unwrap()).unwrap();
        let rows = j.get("mel_filters").and_then(Json::as_array).unwrap();
        let ours = mel_filters(80, 400, 16000, 8000.0);
        let mut worst = 0f64;
        // Stored mel-major: one row of 201 bins per filter.
        assert_eq!((rows.len(), rows[0].as_array().unwrap().len()), (80, 201));
        for (m, row) in rows.iter().enumerate() {
            for (b, v) in row.as_array().unwrap().iter().enumerate() {
                worst = worst.max((ours[m * 201 + b] - v.as_f64().unwrap()).abs());
            }
        }
        // The stored values are f32-rounded (measured: 1.3e-9 on weights
        // up to ~0.03, i.e. f32's relative 6e-8).
        assert!(worst < 1e-8, "filters differ by {worst:.2e}");
    }

    /// F1: every clip's features against the processor's `input_features`
    /// (torch, f32): speech, a tone, noise and near-silence, all shorter
    /// than the 30-second window, so the zero padding is checked too.
    #[test]
    fn features_match_the_processor() {
        let Some(p) = golden("whisper-tiny/ref.safetensors") else { return };
        let st = SafeTensors::open(p).unwrap();
        let mel = LogMel::whisper(80);
        let pool = ThreadPool::new(&(0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect::<Vec<_>>()).unwrap();
        let mut clips = 0;
        for i in 0.. {
            let Some((_, samples)) = get(&st, &format!("clip{i}.samples")) else { break };
            let (shape, want) = get(&st, &format!("clip{i}.features")).unwrap();
            assert_eq!(shape, [80, 3000]);
            let ours = mel.features(&samples, Some(&pool));
            let mut worst = 0f32;
            for t in 0..3000 {
                for m in 0..80 {
                    worst = worst.max((ours[t * 80 + m] - want[m * 3000 + t]).abs());
                }
            }
            eprintln!("clip {i} ({} samples): features differ by at most {worst:.2e}", samples.len());
            assert!(worst < 1e-4, "clip {i}: features differ by {worst:.2e}");
            clips += 1;
        }
        assert!(clips >= 8, "{clips} clips in the reference");
    }

    /// F4: a clip longer than a window, through the processor's long-form
    /// setting: the whole clip's frames, clamped at its own maximum.
    #[test]
    fn long_features_match_the_processor() {
        let Some(p) = golden("whisper-tiny/ref.safetensors") else { return };
        let st = SafeTensors::open(p).unwrap();
        let Some((_, samples)) = get(&st, "long.samples") else { panic!("the reference has no long clip (tools/hf_dump_whisper.py)") };
        let (shape, want) = get(&st, "long.features").unwrap();
        let mel = LogMel::whisper(80);
        let pool = ThreadPool::new(&(0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect::<Vec<_>>()).unwrap();
        let ours = mel.features_long(&samples, Some(&pool));
        let frames = shape[1];
        assert_eq!((shape[0], ours.len() / 80), (80, frames), "{} samples", samples.len());
        let mut worst = 0f32;
        for t in 0..frames {
            for m in 0..80 {
                worst = worst.max((ours[t * 80 + m] - want[m * frames + t]).abs());
            }
        }
        eprintln!("long clip ({} samples, {frames} frames): features differ by at most {worst:.2e}", samples.len());
        assert!(worst < 1e-4, "long clip: features differ by {worst:.2e}");
        let last = mel.window(&ours, frames - 100);
        assert!(last[100 * 80..].iter().all(|&v| v == 0.0) && last[..100 * 80] == ours[(frames - 100) * 80..]);
    }

    /// LFM3-Audio's frame count (`Lfm3AudioFeatureExtractor.num_frames`):
    /// at least one frame, and a partial last hop still makes a frame.
    #[test]
    fn lfm3_audio_frame_count() {
        let mel = LogMel::lfm3_audio();
        for (samples, frames) in [(0, 1), (1, 1), (400, 1), (401, 2), (560, 2), (561, 3), (16000, 99), (176000, 1099)] {
            assert_eq!(mel.clip_frames(samples), frames, "{samples} samples");
        }
    }

    /// T2 H1: LFM3-Audio's features against its processor's
    /// `input_features` (torch, f32) on the four ASR clips. The reference
    /// computes the STFT in f32, which is loose at near-silent mel bins: an
    /// f64 numpy run of the same pipeline differs from it by 1.27e-3 at a
    /// bin of energy 2e-10 (clip 0), as ours does. So: at most 2e-3, and
    /// fewer than 1% of the values off by more than 1e-4.
    #[test]
    fn lfm3_audio_features_match_the_processor() {
        let Some(p) = golden("lfm3-audio/asr.safetensors") else { return };
        let st = SafeTensors::open(p).unwrap();
        let mel = LogMel::lfm3_audio();
        let mut clips = 0;
        for i in 0.. {
            let Some((_, samples)) = get(&st, &format!("clip{i}.samples")) else { break };
            let (shape, want) = get(&st, &format!("clip{i}.features")).unwrap();
            let ours = mel.features_clip(&samples, None);
            let frames = shape[1];
            assert_eq!((shape[0], ours.len() / 128), (128, frames), "clip {i}: {} samples", samples.len());
            let (mut worst, mut loose) = (0f32, 0);
            for t in 0..frames {
                for m in 0..128 {
                    let e = (ours[t * 128 + m] - want[m * frames + t]).abs();
                    worst = worst.max(e);
                    loose += usize::from(e > 1e-4);
                }
            }
            eprintln!("clip {i} ({} samples, {frames} frames): features differ by at most {worst:.2e}; {loose} over 1e-4", samples.len());
            assert!(worst < 2e-3 && loose * 100 < frames * 128, "clip {i}: features differ by {worst:.2e}, {loose} over 1e-4");
            clips += 1;
        }
        assert_eq!(clips, 4);
    }
}
