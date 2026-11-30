//! Choosing the next token from the logits.
//!
//! - **Greedy** (temperature 0): always the most likely token. Deterministic;
//!   used for every correctness comparison.
//! - **Temperature**: divide the logits by T before softmax. T < 1 sharpens
//!   the distribution, T > 1 flattens it.
//! - **Top-k**: keep only the k most likely tokens, renormalise, sample.
//! - **Top-p** (nucleus): keep the smallest set of most likely tokens whose
//!   probabilities add up to more than p, renormalise, sample. Unlike top-k
//!   the set grows when the model is unsure and shrinks when it is confident.
//!   With both, top-k runs first and top-p applies to the k renormalised.
//!
//! - **Min-p**: drop every token less likely than `min_p` times the most
//!   likely one (on the raw logits: `logit < max + ln(min_p)`), as
//!   llama.cpp's `min_p` does.
//! - **Penalties** (llama.cpp's `penalties` sampler, applied first, on the
//!   raw logits): for each token seen `count > 0` times among the last
//!   `last_n` accepted ([`Sampler::accept`]), divide a positive logit by
//!   `repeat` (multiply a negative one), then subtract
//!   `count · frequency + presence`.
//!
//! The random number generator and the top-p procedure reproduce llama2.c's
//! (`xorshift*`, same cutoff and tie handling), so for the same seed this
//! sampler picks the same tokens as `run -s SEED` — a sampled run can be
//! checked against the reference too, not just greedy decoding.

use crate::api::Error;
use crate::kernels::scalar::{argmax, softmax};
use std::collections::{HashMap, VecDeque};

/// The repetition, frequency and presence penalties, as llama.cpp's
/// `--repeat-last-n`, `--repeat-penalty`, `--frequency-penalty` and
/// `--presence-penalty` (and the OpenAI API's last two). The default turns
/// them all off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Penalties {
    /// How many of the most recent accepted tokens count; 0 turns the
    /// penalties off.
    pub last_n: usize,
    /// Divides a positive logit, multiplies a negative one (> 0; 1 is off).
    pub repeat: f32,
    /// Subtracted once per occurrence (finite; 0 is off).
    pub frequency: f32,
    /// Subtracted once if the token occurs at all (finite; 0 is off).
    pub presence: f32,
}

impl Default for Penalties {
    fn default() -> Penalties {
        Penalties { last_n: 64, repeat: 1.0, frequency: 0.0, presence: 0.0 }
    }
}

impl Penalties {
    fn check(&self) -> Result<(), Error> {
        if !(self.repeat.is_finite() && self.repeat > 0.0) {
            return Err(Error::invalid(format!("the repeat penalty must be finite and > 0, not {}", self.repeat)));
        }
        if !self.frequency.is_finite() || !self.presence.is_finite() {
            return Err(Error::invalid(format!("the frequency and presence penalties must be finite, not {} and {}", self.frequency, self.presence)));
        }
        Ok(())
    }

    pub(crate) fn off(&self) -> bool {
        self.last_n == 0 || (self.repeat == 1.0 && self.frequency == 0.0 && self.presence == 0.0)
    }
}

/// The last `last_n` accepted tokens and how often each occurs among them.
#[derive(Default)]
struct Window {
    recent: VecDeque<usize>,
    count: HashMap<usize, u32>,
}

/// The public methods check their input and return an [`Error`] for a value
/// they cannot sample with; the engine's own loops use the unchecked
/// `pub(crate)` forms, whose inputs the API has already checked.
pub struct Sampler {
    pub(crate) temperature: f32,
    /// Nucleus threshold; `<= 0` or `>= 1` disables top-p.
    pub(crate) top_p: f32,
    /// Keep only the k most likely tokens; 0 disables top-k.
    pub(crate) top_k: usize,
    /// Keep tokens at least this likely relative to the most likely; 0
    /// turns min-p off.
    pub(crate) min_p: f32,
    penalties: Penalties,
    window: Window,
    rng: u64,
    /// Scratch for top-k / top-p: (probability, token id).
    candidates: Vec<(f32, usize)>,
}

impl Sampler {
    /// A sampler with `temperature` (finite, >= 0; 0 is greedy), `top_p`
    /// (0..=1; 0 or 1 turns it off), `top_k` (0 turns it off) and `seed` (the
    /// random sequence; llama2.c's `-s`). Anything else is
    /// [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput).
    pub fn new(temperature: f32, top_p: f32, top_k: usize, seed: u64) -> Result<Sampler, Error> {
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(Error::invalid(format!("temperature must be finite and >= 0, not {temperature}")));
        }
        if !(0.0..=1.0).contains(&top_p) {
            return Err(Error::invalid(format!("top_p must be between 0 and 1, not {top_p}")));
        }
        Ok(Sampler::unchecked(temperature, top_p, top_k, seed))
    }

    /// [`Sampler::new`] without the checks, for the engine's own callers.
    pub(crate) fn unchecked(temperature: f32, top_p: f32, top_k: usize, seed: u64) -> Sampler {
        Sampler {
            temperature,
            top_p,
            top_k,
            min_p: 0.0,
            penalties: Penalties { last_n: 0, ..Penalties::default() },
            window: Window::default(),
            rng: seed,
            candidates: Vec::new(),
        }
    }

    /// Turns min-p on (0 < `min_p` <= 1) or off (0). Anything else is
    /// [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput).
    pub fn set_min_p(&mut self, min_p: f32) -> Result<(), Error> {
        if !(0.0..=1.0).contains(&min_p) {
            return Err(Error::invalid(format!("min_p must be between 0 and 1, not {min_p}")));
        }
        self.min_p = min_p;
        Ok(())
    }

    /// Sets the penalties and empties the window of accepted tokens. A
    /// repeat penalty that is not finite and > 0, or a frequency / presence
    /// penalty that is not finite, is
    /// [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput).
    pub fn set_penalties(&mut self, penalties: Penalties) -> Result<(), Error> {
        penalties.check()?;
        self.penalties = penalties;
        self.window = Window::default();
        Ok(())
    }

    pub fn min_p(&self) -> f32 {
        self.min_p
    }

    pub fn penalties(&self) -> Penalties {
        self.penalties
    }

    /// Records `token` as part of the text so far, for the penalties: the
    /// prompt's tokens (llama-server counts them too) and every token
    /// sampled. Only the last [`Penalties::last_n`] count.
    pub fn accept(&mut self, token: usize) {
        let n = self.penalties.last_n;
        if n == 0 {
            return;
        }
        let w = &mut self.window;
        if w.recent.len() == n
            && let Some(old) = w.recent.pop_front()
            && let Some(c) = w.count.get_mut(&old)
        {
            *c -= 1;
            if *c == 0 {
                w.count.remove(&old);
            }
        }
        w.recent.push_back(token);
        *w.count.entry(token).or_insert(0) += 1;
    }

    /// Forgets the accepted tokens (a new conversation).
    pub fn reset(&mut self) {
        self.window = Window::default();
    }

    /// Whether the logits are changed before the choice: by penalties or
    /// min-p. Greedy decoding on a device (its own argmax) has to read the
    /// logits back then.
    pub(crate) fn shapes_logits(&self) -> bool {
        self.min_p > 0.0 || !self.penalties.off()
    }

    /// The penalties, then min-p, on the raw logits, in llama.cpp's order;
    /// a token min-p drops becomes -inf.
    pub(crate) fn shape(&self, logits: &mut [f32]) {
        let p = &self.penalties;
        if !p.off() {
            for (&id, &count) in &self.window.count {
                let Some(l) = logits.get_mut(id) else { continue };
                // As llama.cpp: dividing a negative logit would make the
                // token more likely, so it is multiplied instead.
                if *l <= 0.0 {
                    *l *= p.repeat;
                } else {
                    *l /= p.repeat;
                }
                *l -= count as f32 * p.frequency + (count > 0) as u32 as f32 * p.presence;
            }
        }
        if self.min_p > 0.0 {
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let min = max + self.min_p.ln();
            for l in logits.iter_mut() {
                if *l < min {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
    }

    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    pub fn top_p(&self) -> f32 {
        self.top_p
    }

    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// Picks the next token from `logits` (one per vocabulary token).
    /// Modifies `logits` in place (scaled, then turned into probabilities),
    /// as llama2.c does. Empty logits, or a NaN or +inf among them, are
    /// [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput); -inf
    /// is allowed (a masked token).
    pub fn sample(&mut self, logits: &mut [f32]) -> Result<usize, Error> {
        check_logits(logits)?;
        Ok(self.pick(logits))
    }

    /// Speculative sampling of a fixed draft token: `(token, accepted)`,
    /// with the token distributed exactly as [`Sampler::sample`]'s. Logits
    /// [`Sampler::sample`] refuses, or a draft outside them, are
    /// [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput).
    pub fn sample_draft(&mut self, logits: &mut [f32], draft: usize) -> Result<(usize, bool), Error> {
        check_logits(logits)?;
        if draft >= logits.len() {
            return Err(Error::invalid(format!("draft token {draft} is outside the {} logits", logits.len())));
        }
        Ok(self.pick_draft(logits, draft))
    }

    /// llama2.c's `random_u32`: xorshift with a multiplicative output step.
    fn next_u32(&mut self) -> u32 {
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        (self.rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    /// Uniform in [0, 1): the top 24 bits of a u32, which an f32 holds exactly.
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_216.0
    }

    /// [`Sampler::sample`] without the check: `logits` is not empty.
    pub(crate) fn pick(&mut self, logits: &mut [f32]) -> usize {
        self.shape(logits);
        self.draw(logits)
    }

    /// [`Sampler::pick`] with `suppress` set to −∞ after the penalties and
    /// before the temperature, as the reference's `_sample` does (the audio
    /// placeholder, the end-of-audio code).
    pub(crate) fn pick_suppressed(&mut self, logits: &mut [f32], suppress: &[usize]) -> usize {
        self.shape(logits);
        for &t in suppress {
            if let Some(l) = logits.get_mut(t) {
                *l = f32::NEG_INFINITY;
            }
        }
        self.draw(logits)
    }

    fn draw(&mut self, logits: &mut [f32]) -> usize {
        if self.temperature == 0.0 {
            return argmax(logits);
        }
        for l in logits.iter_mut() {
            *l /= self.temperature;
        }
        softmax(logits);
        let coin = self.next_f32();
        if !self.truncates(logits.len()) {
            return sample_cdf(logits.iter().copied().enumerate().map(|(i, p)| (p, i)), 1.0, coin);
        }
        self.keep(logits);
        let mass: f32 = self.candidates.iter().map(|c| c.0).sum();
        sample_cdf(self.candidates.iter().copied(), mass, coin)
    }

    /// Speculative sampling of a fixed draft token `draft` (prompt lookup:
    /// the draft "distribution" puts all its mass on one token). With p the
    /// distribution [`Sampler::sample`] would draw from (after temperature,
    /// top-k / top-p and renormalising), `draft` is accepted with
    /// probability p(draft); otherwise a token is drawn from p without
    /// `draft`, renormalised. The token returned is then distributed exactly
    /// as p: p(draft)·1 for `draft`, and (1 − p(draft))·p(x)/(1 − p(draft))
    /// = p(x) for every other x. Returns (token, accepted). Temperature 0:
    /// the argmax, accepted if it is `draft`.
    pub(crate) fn pick_draft(&mut self, logits: &mut [f32], draft: usize) -> (usize, bool) {
        self.shape(logits);
        if self.temperature == 0.0 {
            let t = argmax(logits);
            return (t, t == draft);
        }
        for l in logits.iter_mut() {
            *l /= self.temperature;
        }
        softmax(logits);
        // The kept set, as `sample` keeps it, in self.candidates.
        if self.truncates(logits.len()) {
            self.keep(logits);
        } else {
            self.candidates.clear();
            self.candidates.extend(logits.iter().copied().enumerate().map(|(i, p)| (p, i)));
        }
        let mass: f32 = self.candidates.iter().map(|c| c.0).sum();
        let pd = self.candidates.iter().find(|c| c.1 == draft).map_or(0.0, |c| c.0);
        if self.next_f32() * mass < pd {
            return (draft, true);
        }
        let coin = self.next_f32();
        (sample_cdf(self.candidates.iter().copied().filter(|c| c.1 != draft), mass - pd, coin), false)
    }

    fn top_k_on(&self, n: usize) -> bool {
        self.top_k > 0 && self.top_k < n
    }

    fn top_p_on(&self) -> bool {
        self.top_p > 0.0 && self.top_p < 1.0
    }

    /// Whether top-k or top-p drops any of `n` tokens.
    fn truncates(&self, n: usize) -> bool {
        self.top_k_on(n) || self.top_p_on()
    }

    /// Fills `self.candidates` with the tokens top-k and top-p keep, most
    /// likely first: top-k, then top-p over the k renormalised (as
    /// transformers' and llama.cpp's samplers chain them); top-p alone is
    /// llama2.c's `sample_topp`.
    fn keep(&mut self, probs: &[f32]) {
        let n = probs.len();
        self.candidates.clear();
        if self.top_k_on(n) {
            self.candidates.extend(probs.iter().copied().enumerate().map(|(i, p)| (p, i)));
            let k = self.top_k;
            // Partition so the k largest come first, then order just those.
            self.candidates.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
            self.candidates.truncate(k);
        } else {
            // Tokens below this probability cannot be in the nucleus (if they
            // were, the n-1 others would hold less than p), so they are dropped
            // before sorting: a 32000-token sort becomes a few-hundred-token one.
            let cutoff = (1.0 - self.top_p) / (n - 1) as f32;
            self.candidates.extend(probs.iter().copied().enumerate().filter(|&(_, p)| p >= cutoff).map(|(i, p)| (p, i)));
        }
        self.candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        if self.top_p_on() {
            // Shortest prefix whose share of the kept mass exceeds top_p.
            let limit = self.top_p * if self.top_k_on(n) { self.candidates.iter().map(|c| c.0).sum() } else { 1.0 };
            let mut mass = 0.0f32;
            let mut last = self.candidates.len() - 1;
            for (i, c) in self.candidates.iter().enumerate() {
                mass += c.0;
                if mass > limit {
                    last = i;
                    break;
                }
            }
            self.candidates.truncate(last + 1);
        }
    }
}

/// What the public methods can sample from: at least one logit, none NaN
/// or +inf (either turns the softmax into NaNs). -inf is a masked token.
fn check_logits(logits: &[f32]) -> Result<(), Error> {
    if logits.is_empty() {
        return Err(Error::invalid("no logits to sample from"));
    }
    if let Some(i) = logits.iter().position(|&l| l.is_nan() || l == f32::INFINITY) {
        return Err(Error::invalid(format!("logit {i} is {}", logits[i])));
    }
    Ok(())
}

/// Walks the cumulative distribution of `(prob, token)` pairs until it
/// passes `coin * mass`. Falls back to the last token if rounding leaves the
/// sum just short.
fn sample_cdf(items: impl Iterator<Item = (f32, usize)>, mass: f32, coin: f32) -> usize {
    let r = coin * mass;
    let mut cdf = 0.0f32;
    let mut last = 0;
    for (p, i) in items {
        cdf += p;
        last = i;
        if r < cdf {
            return i;
        }
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The public constructor and methods return an error for what they
    /// cannot sample with, instead of panicking or picking token 0.
    #[test]
    fn bad_input_is_an_error() {
        use crate::ErrorKind::InvalidInput;
        for t in [f32::NAN, f32::INFINITY, -0.5] {
            assert_eq!(Sampler::new(t, 0.9, 0, 1).err().map(|e| e.kind()), Some(InvalidInput), "{t}");
        }
        for p in [f32::NAN, -0.1, 1.5] {
            assert_eq!(Sampler::new(1.0, p, 0, 1).err().map(|e| e.kind()), Some(InvalidInput), "{p}");
        }
        let mut s = Sampler::new(0.8, 0.9, 0, 1).unwrap();
        assert_eq!(s.sample(&mut []).err().map(|e| e.kind()), Some(InvalidInput));
        assert_eq!(s.sample_draft(&mut [], 0).err().map(|e| e.kind()), Some(InvalidInput));
        assert_eq!(s.sample_draft(&mut [1.0, 2.0], 2).err().map(|e| e.kind()), Some(InvalidInput));
        // A NaN or +inf from the caller, at every setting that once panicked
        // or picked garbage (greedy, plain, top-k, top-p, draft).
        for bad in [f32::NAN, f32::INFINITY] {
            for (t, p, k) in [(0.0, 0.9, 0), (0.8, 1.0, 0), (0.8, 0.0, 2), (0.8, 0.9, 0)] {
                let mut s = Sampler::new(t, p, k, 1).unwrap();
                assert_eq!(s.sample(&mut [1.0, bad, 2.0]).err().map(|e| e.kind()), Some(InvalidInput), "{bad} {t} {p} {k}");
                assert_eq!(s.sample_draft(&mut [1.0, bad, 2.0], 0).err().map(|e| e.kind()), Some(InvalidInput), "{bad} {t} {p} {k}");
            }
        }
        // -inf masks a token: never picked.
        for _ in 0..20 {
            assert_ne!(s.sample(&mut [1.0, f32::NEG_INFINITY, 2.0]).unwrap(), 1);
        }
        assert!(s.sample(&mut [1.0, 5.0, 2.0]).unwrap() < 3);
        assert_eq!(Sampler::new(0.0, 0.9, 0, 1).unwrap().sample(&mut [1.0, 5.0, 2.0]).unwrap(), 1);
    }

    /// The penalties and min-p give llama.cpp's logits exactly, on the
    /// fixed logits and token histories of `tools/sampler_golden.c` (run
    /// against libllama's own samplers).
    #[test]
    fn penalties_and_min_p_match_llama_cpp() {
        let Some(path) = crate::testutil::golden("sampler/llamacpp.txt") else { return };
        let text = std::fs::read_to_string(path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines.len() >= 32);
        for case in lines.chunks(4) {
            let field = |i: usize, name: &str| case[i].strip_prefix(name).unwrap().split_whitespace().collect::<Vec<_>>();
            let p = field(0, "case");
            let num = |i: usize| p[i].parse::<f32>().unwrap();
            let mut s = Sampler::new(0.0, 1.0, 0, 1).unwrap();
            s.set_penalties(Penalties { last_n: p[0].parse().unwrap(), repeat: num(1), frequency: num(2), presence: num(3) }).unwrap();
            s.set_min_p(num(4)).unwrap();
            for t in field(1, "history") {
                s.accept(t.parse().unwrap());
            }
            let mut logits: Vec<f32> = field(2, "logits").iter().map(|x| x.parse().unwrap()).collect();
            s.shape(&mut logits);
            for (i, (got, want)) in logits.iter().zip(field(3, "out")).enumerate() {
                match want {
                    "x" => assert_eq!(*got, f32::NEG_INFINITY, "{} token {i}", case[0]),
                    w => assert_eq!(got.to_bits(), w.parse::<f32>().unwrap().to_bits(), "{} token {i}: {got} vs {w}", case[0]),
                }
            }
        }
    }

    /// A repeat penalty steers greedy decoding off a repeated token; bad
    /// settings are errors.
    #[test]
    fn penalties_change_the_greedy_choice() {
        let mut s = Sampler::new(0.0, 1.0, 0, 1).unwrap();
        s.set_penalties(Penalties { last_n: 4, repeat: 2.0, ..Penalties::default() }).unwrap();
        assert_eq!(s.pick(&mut [1.0, 3.0, 2.0]), 1);
        s.accept(1);
        assert_eq!(s.pick(&mut [1.0, 3.0, 2.0]), 2);
        for _ in 0..4 {
            s.accept(0);
        }
        // Token 1 has left the window of 4.
        assert_eq!(s.pick(&mut [1.0, 3.0, 2.0]), 1);
        use crate::ErrorKind::InvalidInput;
        let bad = |p: Penalties| Sampler::new(0.0, 1.0, 0, 1).unwrap().set_penalties(p).err().map(|e| e.kind());
        assert_eq!(bad(Penalties { repeat: 0.0, ..Penalties::default() }), Some(InvalidInput));
        assert_eq!(bad(Penalties { frequency: f32::NAN, ..Penalties::default() }), Some(InvalidInput));
        assert_eq!(Sampler::new(0.0, 1.0, 0, 1).unwrap().set_min_p(1.5).err().map(|e| e.kind()), Some(InvalidInput));
    }

    #[test]
    fn temperature_zero_is_argmax() {
        let mut s = Sampler::unchecked(0.0, 0.9, 0, 1);
        assert_eq!(s.pick(&mut [0.1, 3.0, 2.9, -1.0]), 1);
    }

    /// k = 1 leaves only the most likely token, whatever the coin.
    #[test]
    fn top_k_one_is_argmax() {
        let mut s = Sampler::unchecked(1.0, 0.0, 1, 7);
        for _ in 0..20 {
            assert_eq!(s.pick(&mut [0.5, 0.1, 2.0, 1.9]), 2);
        }
    }

    /// One token with almost all the mass: top-p = 0.5 keeps only it.
    #[test]
    fn top_p_keeps_only_the_nucleus() {
        let mut s = Sampler::unchecked(1.0, 0.5, 0, 3);
        for _ in 0..20 {
            assert_eq!(s.pick(&mut [0.0, 10.0, 0.0, 0.0]), 1);
        }
    }

    /// Speculative sampling of a draft token yields the sampler's own
    /// distribution: for logits ln(1), ln(2), ln(3), ln(4) at temperature 1
    /// the probabilities are exactly 0.1, 0.2, 0.3, 0.4, and with top-k = 3
    /// 2/9, 3/9, 4/9 over the top three; with top-k = 3 and then top-p =
    /// 0.5, 3/7 and 4/7 (4/9 alone is short of half the three's mass).
    /// 200,000 draws with draft token 1 (and, separately, 3) must match
    /// within 0.005, and so must plain sampling.
    #[test]
    fn draft_sampling_keeps_the_distribution() {
        let logits = [1.0f32, 2.0, 3.0, 4.0].map(f32::ln);
        let cases = [(0, 0.0, [0.1, 0.2, 0.3, 0.4]), (3, 0.0, [0.0, 2.0 / 9.0, 3.0 / 9.0, 4.0 / 9.0]), (3, 0.5, [0.0, 0.0, 3.0 / 7.0, 4.0 / 7.0])];
        for (top_k, top_p, want) in cases {
            let mut s = Sampler::unchecked(1.0, top_p, top_k, 5);
            let mut count = [0usize; 4];
            let n = 200_000;
            for _ in 0..n {
                count[s.pick(&mut logits.clone())] += 1;
            }
            for (c, w) in count.iter().zip(want) {
                assert!((*c as f64 / n as f64 - w).abs() < 0.005, "top_k {top_k} top_p {top_p}: {count:?} vs {want:?}");
            }
            for draft in [1, 3] {
                let mut s = Sampler::unchecked(1.0, top_p, top_k, 11);
                let mut count = [0usize; 4];
                let n = 200_000;
                for _ in 0..n {
                    let (t, accepted) = s.pick_draft(&mut logits.clone(), draft);
                    assert_eq!(accepted, t == draft);
                    count[t] += 1;
                }
                for (c, w) in count.iter().zip(want) {
                    let f = *c as f64 / n as f64;
                    assert!((f - w).abs() < 0.005, "top_k {top_k} top_p {top_p} draft {draft}: {count:?} vs {want:?}");
                }
            }
        }
    }

    /// The generator's output is in [0, 1) and not constant.
    #[test]
    fn rng_range() {
        let mut s = Sampler::unchecked(1.0, 0.0, 0, 42);
        let v: Vec<f32> = (0..1000).map(|_| s.next_f32()).collect();
        assert!(v.iter().all(|&x| (0.0..1.0).contains(&x)));
        assert!(v.iter().any(|&x| x != v[0]));
    }
}
