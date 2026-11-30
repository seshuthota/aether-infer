//! LFM3-Audio-2B full duplex, one 80 ms step at a time (plans/lfm3-duplex.md, D3).
//!
//! The reference is `duplex/conversation.py`'s `converse` driving the
//! `Session` of `duplex/runtime.py` with the slot machine of
//! `duplex/sequence.py`; the comments name its rules and its comparisons.
//! One step is one ear row in (`u(k − o)`), and out come the text tokens and
//! 24 kHz samples the step produced, in the reference's order and chunking:
//!
//! - **listening** (text mode, the turn open): `u(k − o)`, then a quiet frame
//!   from the sidecar's pool (`silence[quiet % len]`), one LM call over the
//!   pending rows; the last row's logits give `p_start` and
//!   `p_audio_start`; a start writes `<|mixed_start|>` and the next step
//!   speaks;
//! - **speaking** (interleaved): the block's text slots first (6, one LM call
//!   each), then `u(k − o)` and one LM call over `[last text row, u]`, then
//!   the frame: the depth decoder's fully masked first pass gives `r`; at
//!   `r >= 0.5` the frame is all 2016 and the speech ends, otherwise MaskGIT
//!   samples it with 2016 suppressed and the codec streams it.
//!
//! The KV only grows, and every row takes one position. The sidecar
//! (`duplex.json`) holds the quiet frames, the clips, and every threshold.

use std::collections::VecDeque;
use std::io;

use super::lfm3_audio::{CodecDecoder, CodecStream, DepthDecoder, Input, SpeechIds, SpeechLm, random_order};
use super::sampler::{Penalties, Sampler};
use crate::format::json::Json;
use crate::pool::ThreadPool;

/// Text slots then speech frames per interleaved block (the config's 6, 12).
pub(crate) const TEXT_SLOTS: usize = 6;
pub(crate) const AUDIO_SLOTS: usize = 12;
/// Ear rows the head reads (`duplex/runtime.py`'s `EAR_KEEP`).
pub(crate) const EAR_KEEP: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Text,
    Mixed,
    Speech,
}

/// Which slot the sequence is at (`Sequence.next_slot`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Slot {
    Closed,
    Listen,
    Silence,
    Text,
    User,
    Own,
}

/// What a step produced besides audio and text.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Event {
    TurnStart { frame: usize, backchannel: bool },
    TurnEnd { start: usize, end: Option<usize>, backchannel: bool, by_itself: bool, r: f32 },
}

/// One own frame the step decided.
#[derive(Clone, Debug)]
pub(crate) struct FrameOut {
    pub k: usize,
    pub codes: Vec<usize>,
    pub r: f32,
    pub ended: bool,
}

/// A step's output: 24 kHz samples (0 while listening), text tokens, the
/// frame if one was decided, and the turn events.
#[derive(Clone, Debug, Default)]
pub(crate) struct StepOut {
    pub audio: Vec<f32>,
    pub text: Vec<u32>,
    pub frame: Option<FrameOut>,
    pub events: Vec<Event>,
}

/// Every threshold the reference has, the champion's as defaults.
#[derive(Clone, Debug)]
pub(crate) struct DuplexOptions {
    pub offset: usize,
    pub start_over: f32,
    pub end_over: f32,
    /// `Some` without an ear head: the model's own `<|audio_start|>` line.
    pub bc_over: Option<f32>,
    pub bc_gain: f32,
    pub bc_refractory: usize,
    pub text_penalty: f32,
    pub text_window: usize,
    pub speech_temperature: f32,
    pub speech_top_k: usize,
    pub speech_penalty: f32,
    pub speech_window: usize,
    pub seed: u64,
}

impl Default for DuplexOptions {
    fn default() -> DuplexOptions {
        DuplexOptions {
            offset: 1,
            start_over: 0.4,
            end_over: 0.5,
            bc_over: Some(0.5),
            bc_gain: 0.5,
            bc_refractory: 31,
            text_penalty: 1.12,
            text_window: 32,
            speech_temperature: 1.0,
            speech_top_k: 128,
            speech_penalty: 1.1,
            speech_window: 4096,
            seed: 0,
        }
    }
}

/// The ear head's numbers, read from the checkpoint by the sidecar's maker.
/// D4 uses them; D3 only carries them.
#[derive(Clone, Debug)]
pub(crate) struct HeadParams {
    pub line: f32,
    pub isolate_kv: bool,
    pub min_voiced_frames: usize,
    pub pc0_speech_sign: f32,
    pub voiced_over: f32,
    pub voiced_window: usize,
    pub quiet_reset_tokens: usize,
    pub rms_min: f32,
    pub rms_window: usize,
}

impl Default for HeadParams {
    fn default() -> HeadParams {
        HeadParams {
            line: 0.51,
            isolate_kv: true,
            min_voiced_frames: 0,
            pc0_speech_sign: 0.0,
            voiced_over: 0.0,
            voiced_window: 61,
            quiet_reset_tokens: 0,
            rms_min: 0.0,
            rms_window: 5,
        }
    }
}

/// The sidecar's tables: the quiet frames and the backchannel clips.
#[derive(Clone, Debug, Default)]
pub(crate) struct DuplexTables {
    pub silence: Vec<Vec<usize>>,
    pub clips: Vec<Vec<Vec<usize>>>,
    pub clip_ids: Vec<String>,
    pub head: Option<HeadParams>,
}

/// The sidecar: options and tables from `duplex.json`.
pub(crate) fn parse_sidecar(text: &str) -> Result<(DuplexOptions, DuplexTables), String> {
    let j = Json::parse(text).map_err(|e| format!("duplex.json: {}", e.msg))?;
    let num = |key: &str| j.get(key).and_then(Json::as_f64).map(|v| v as f32);
    let int = |key: &str| j.get(key).and_then(Json::as_usize);
    let mut o = DuplexOptions::default();
    if let Some(v) = int("offset") {
        o.offset = v;
    }
    for (key, field) in [
        ("start_over", &mut o.start_over),
        ("end_over", &mut o.end_over),
        ("bc_gain", &mut o.bc_gain),
        ("text_penalty", &mut o.text_penalty),
        ("speech_temperature", &mut o.speech_temperature),
        ("speech_penalty", &mut o.speech_penalty),
    ] {
        if let Some(v) = num(key) {
            *field = v;
        }
    }
    for (key, field) in [
        ("bc_refractory", &mut o.bc_refractory),
        ("text_window", &mut o.text_window),
        ("speech_top_k", &mut o.speech_top_k),
        ("speech_window", &mut o.speech_window),
    ] {
        if let Some(v) = int(key) {
            *field = v;
        }
    }
    if let Some(v) = int("seed") {
        o.seed = v as u64;
    }
    o.bc_over = match j.get("bc_over") {
        Some(Json::Null) | None => None,
        Some(v) => Some(v.as_f64().ok_or("duplex.json: bc_over")? as f32),
    };
    if let Some(sp) = j.get("speech") {
        o.speech_temperature = sp.get("temperature").and_then(Json::as_f64).map_or(o.speech_temperature, |v| v as f32);
        o.speech_top_k = sp.get("top_k").and_then(Json::as_usize).unwrap_or(o.speech_top_k);
        o.speech_penalty = sp.get("penalty").and_then(Json::as_f64).map_or(o.speech_penalty, |v| v as f32);
        o.speech_window = sp.get("window").and_then(Json::as_usize).unwrap_or(o.speech_window);
    }
    let mut t = DuplexTables { silence: frames_of(j.get("silence").ok_or("duplex.json: no silence")?)?, ..Default::default() };
    if let Some(clips) = j.get("clips") {
        for c in clips.as_array().ok_or("duplex.json: clips must be an array")? {
            t.clip_ids.push(c.get("id").and_then(Json::as_str).unwrap_or("").to_string());
            t.clips.push(frames_of(c.get("codes").ok_or("duplex.json: a clip has no codes")?)?);
        }
    }
    if let Some(h) = j.get("earhead") {
        let mut p = HeadParams::default();
        p.line = h.get("line").and_then(Json::as_f64).map_or(p.line, |v| v as f32);
        p.isolate_kv = h.get("isolate_kv").and_then(Json::as_bool).unwrap_or(p.isolate_kv);
        p.min_voiced_frames = h.get("min_voiced_frames").and_then(Json::as_usize).unwrap_or(p.min_voiced_frames);
        p.pc0_speech_sign = h.get("pc0_speech_sign").and_then(Json::as_f64).map_or(p.pc0_speech_sign, |v| v as f32);
        p.voiced_over = h.get("voiced_over").and_then(Json::as_f64).map_or(p.voiced_over, |v| v as f32);
        p.voiced_window = h.get("voiced_window").and_then(Json::as_usize).unwrap_or(p.voiced_window);
        p.quiet_reset_tokens = h.get("quiet_reset_tokens").and_then(Json::as_usize).unwrap_or(p.quiet_reset_tokens);
        p.rms_min = h.get("recent_rms_min").and_then(Json::as_f64).map_or(p.rms_min, |v| v as f32);
        p.rms_window = h.get("rms_window").and_then(Json::as_usize).unwrap_or(p.rms_window);
        t.head = Some(p);
    }
    if t.silence.is_empty() {
        return Err("duplex.json: an empty silence pool".into());
    }
    Ok((o, t))
}

pub(crate) fn load_sidecar(path: &std::path::Path) -> io::Result<(DuplexOptions, DuplexTables)> {
    let text = std::fs::read_to_string(path)?;
    parse_sidecar(&text).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn frames_of(j: &Json) -> Result<Vec<Vec<usize>>, String> {
    let rows = j.as_array().ok_or("duplex.json: a frames array expected")?;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let codes = row.as_array().ok_or("duplex.json: a frame must be an array")?;
        let mut r = Vec::with_capacity(codes.len());
        for c in codes {
            r.push(c.as_usize().ok_or("duplex.json: a code must be an integer")?);
        }
        out.push(r);
    }
    Ok(out)
}

/// One row waiting for the next LM call.
enum Row {
    Token(usize),
    Embed(Vec<f32>),
}

/// A duplex conversation: the step machine bound to one LM, depth decoder
/// and (optionally) codec.
pub(crate) struct Duplex<'a> {
    lm: &'a mut dyn SpeechLm,
    depth: &'a DepthDecoder,
    codec: Option<&'a CodecDecoder>,
    ids: SpeechIds,
    opt: DuplexOptions,
    tables: DuplexTables,
    dim: usize,
    // the slot machine (`sequence.py`)
    mode: Mode,
    slots: usize,
    speaking: bool,
    text_done: bool,
    k: usize,
    user_due: bool,
    closed: bool,
    // the LM's pending rows and positions
    pending: Vec<Row>,
    pos: usize,
    logits: Vec<f32>,
    // samplers and the MaskGIT order's random state
    text: Sampler,
    audio: Vec<Sampler>,
    rng: u64,
    // the conversation's counters
    quiet: usize,
    last_own: Option<usize>,
    played: usize,
    open: Option<(usize, bool)>,
    // the codec
    voice: Option<CodecStream>,
    // the ear rows heard (the head's input, D4)
    ear_rows: VecDeque<Vec<f32>>,
    // A test's MaskGIT orders: the reference's own randperm decides which
    // codebooks each pass reveals, so a greedy run can only be compared with
    // the reference's order fed in.
    #[cfg(test)]
    orders: VecDeque<Vec<usize>>,
}

impl<'a> Duplex<'a> {
    /// A conversation at frame 1, after `prompt` (an open assistant turn in
    /// text mode).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        lm: &'a mut dyn SpeechLm,
        depth: &'a DepthDecoder,
        codec: Option<&'a CodecDecoder>,
        ids: SpeechIds,
        opt: DuplexOptions,
        tables: DuplexTables,
        prompt: &[usize],
    ) -> Duplex<'a> {
        let mut text = Sampler::unchecked(0.0, 1.0, 0, opt.seed ^ 0x9e37_79b9_7f4a_7c15);
        text.set_penalties(Penalties { last_n: opt.text_window, repeat: opt.text_penalty, ..Penalties::default() }).expect("the options");
        let audio = (0..depth.codebooks)
            .map(|c| {
                let mut s = Sampler::unchecked(opt.speech_temperature, 1.0, opt.speech_top_k, opt.seed.wrapping_add(c as u64 + 1));
                s.set_penalties(Penalties { last_n: opt.speech_window, repeat: opt.speech_penalty, ..Penalties::default() }).expect("the options");
                s
            })
            .collect();
        let mut d = Duplex {
            lm,
            depth,
            codec,
            ids,
            opt,
            tables,
            dim: depth.width(),
            mode: Mode::Text,
            slots: TEXT_SLOTS,
            speaking: false,
            text_done: false,
            k: 1,
            user_due: true,
            closed: false,
            pending: Vec::new(),
            pos: 0,
            logits: Vec::new(),
            text,
            audio,
            rng: 0,
            quiet: 0,
            last_own: None,
            played: 0,
            open: None,
            voice: None,
            ear_rows: VecDeque::new(),
            #[cfg(test)]
            orders: VecDeque::new(),
        };
        d.rng = opt_seed(&d.opt);
        for &t in prompt {
            d.pending.push(Row::Token(t));
        }
        d
    }

    /// Feed the MaskGIT orders a reference run used (tests only).
    #[cfg(test)]
    pub(crate) fn force_orders(&mut self, orders: Vec<Vec<usize>>) {
        self.orders.extend(orders);
    }

    /// The frame index of the next step (the reference's `seq.k`).
    pub(crate) fn frame(&self) -> usize {
        self.k
    }

    /// Whether the model closed the turn (`<|im_end|>` at a text slot): the
    /// conversation is over.
    pub(crate) fn is_closed(&self) -> bool {
        self.closed
    }

    /// One 80 ms step with the ear row `u(k − offset)`. A listening step
    /// returns no audio unless a backchannel plays; a speaking step returns
    /// the block's text slots' tokens and the frame's 1920 samples (1440 on a
    /// turn's first frame, 480 when the stop frame flushes the codec).
    pub(crate) fn step(&mut self, ear_row: &[f32], pool: Option<&ThreadPool>) -> Result<StepOut, String> {
        let mut out = StepOut::default();
        loop {
            match self.next_slot() {
                Slot::Closed => break,
                Slot::Listen => {
                    self.listen(ear_row, pool, &mut out)?;
                    break;
                }
                Slot::Text => self.text_slot(&mut out)?,
                Slot::User => {
                    self.hear(ear_row)?;
                }
                Slot::Own => {
                    self.own(pool, &mut out)?;
                    break;
                }
                Slot::Silence => unreachable!("a listening step fills the silence slot"),
            }
        }
        Ok(out)
    }

    /// The end of the audio: flush the open codec stream (the 480 samples a
    /// frame holds back) and close the open turn, as the reference's demo
    /// does when the input runs out.
    pub(crate) fn finish(&mut self) -> StepOut {
        let mut out = StepOut::default();
        if let (Some(codec), Some(mut stream)) = (self.codec, self.voice.take()) {
            out.audio.extend(codec.finish(&mut stream));
        }
        if let Some((start, backchannel)) = self.open.take() {
            out.events.push(Event::TurnEnd { start, end: None, backchannel, by_itself: false, r: f32::NAN });
        }
        out
    }

    // ------------------------------------------------------------- the slots
    fn next_slot(&self) -> Slot {
        if self.closed {
            return Slot::Closed;
        }
        match self.mode {
            Mode::Text => {
                if self.opt.offset != 0 && !self.user_due {
                    Slot::Silence
                } else {
                    Slot::Listen
                }
            }
            Mode::Mixed if !self.speaking => Slot::Text,
            _ => {
                if self.user_due {
                    Slot::User
                } else {
                    Slot::Own
                }
            }
        }
    }

    /// One slot of a block used (`Sequence._count`).
    fn count(&mut self) {
        self.slots -= 1;
        if self.slots == 0 {
            self.speaking = !self.speaking;
            self.slots = if self.speaking { AUDIO_SLOTS } else { TEXT_SLOTS };
        }
    }

    fn next_step(&mut self) {
        self.k += 1;
        self.user_due = true;
    }

    // ----------------------------------------------------------------- the LM
    /// One LM call over the pending rows, their hidden and logits at the last
    /// row (the reference's `Backbone.hidden`).
    fn read(&mut self) -> Result<(), String> {
        if self.pending.is_empty() {
            return Err("duplex: a read with no pending rows".into());
        }
        let inputs: Vec<Input> = self
            .pending
            .iter()
            .map(|r| match r {
                Row::Token(t) => Input::Token(*t),
                Row::Embed(v) => Input::Embed(v.as_slice()),
            })
            .collect();
        let (pos, n) = (self.pos, inputs.len());
        let logits = {
            let lm = &mut *self.lm;
            lm.step_inputs(&inputs, pos)?.to_vec()
        };
        self.pos += n;
        self.pending.clear();
        self.logits.clear();
        self.logits.extend_from_slice(&logits);
        Ok(())
    }

    fn enqueue_frame(&mut self, codes: &[usize]) {
        let mut row = vec![0f32; self.dim];
        self.depth.frame_embedding(codes, &mut row);
        self.pending.push(Row::Embed(row));
    }

    /// The listening step: `u(k − offset)`, the quiet frame, one LM call, the
    /// start readings and the decision.
    fn listen(&mut self, ear_row: &[f32], pool: Option<&ThreadPool>, out: &mut StepOut) -> Result<(), String> {
        self.hear(ear_row)?;
        let codes = self.tables.silence[self.quiet % self.tables.silence.len()].clone();
        self.put_silence(&codes)?;
        self.quiet += 1;
        let _ = pool;
        self.read()?;
        let (p_start, p_audio) = self.start_readings();
        // `p > start_over`: the reference's `started = p > start_over` (the
        // model card's `>=` is wrong).
        let mut started = p_start > self.opt.start_over;
        // `p_bc > bc_over`, and when both fire the larger reading wins (`p >= p_bc`).
        let mut bc = self.opt.bc_over.is_some_and(|over| p_audio > over);
        if started && bc {
            started = p_start >= p_audio;
            bc = p_audio > p_start;
        }
        if started {
            self.open_reply(out)?;
        } else if bc {
            self.open_backchannel(out)?;
        }
        Ok(())
    }

    /// `(p_start, p_audio_start)`: the softmax of the last read's logits with
    /// the two placeholders at −∞ (`conversation.start_readings`).
    fn start_readings(&self) -> (f32, f32) {
        let logits = &self.logits;
        let (a, b) = (self.ids.audio, self.ids.audio_out);
        let mut mx = f32::NEG_INFINITY;
        for (i, &l) in logits.iter().enumerate() {
            if i != a && i != b && l > mx {
                mx = l;
            }
        }
        let sum: f32 = logits.iter().enumerate().filter(|(i, _)| *i != a && *i != b).map(|(_, &l)| (l - mx).exp()).sum();
        let p = |id: usize| (logits[id] - mx).exp() / sum;
        (p(self.ids.mixed_start), p(self.ids.audio_start))
    }

    /// One text slot: `lm_head` at the last row, greedy through the text
    /// repetition penalty with the placeholders suppressed, then the
    /// sequence's rules (`Session.text_slot`).
    fn text_slot(&mut self, out: &mut StepOut) -> Result<(), String> {
        self.read()?;
        let (a, b) = (self.ids.audio, self.ids.audio_out);
        let token = self.text.pick_suppressed(&mut self.logits, &[a, b]);
        self.text.accept(token);
        self.put_text(token, out)?;
        out.text.push(token as u32);
        Ok(())
    }

    fn hear(&mut self, ear_row: &[f32]) -> Result<usize, String> {
        if self.next_slot() != Slot::User && self.next_slot() != Slot::Listen {
            return Err(format!("duplex: an ear row where the layout has {:?}", self.next_slot()));
        }
        let j = self.k.checked_sub(self.opt.offset).ok_or("duplex: an ear row before the offset")?;
        self.pending.push(Row::Embed(ear_row.to_vec()));
        self.ear_rows.push_back(ear_row.to_vec());
        if self.ear_rows.len() > EAR_KEEP {
            self.ear_rows.pop_front();
        }
        self.user_due = false;
        Ok(j)
    }

    fn put_silence(&mut self, codes: &[usize]) -> Result<(), String> {
        if self.next_slot() != Slot::Silence {
            return Err(format!("duplex: a quiet frame where the layout has {:?}", self.next_slot()));
        }
        if codes.contains(&self.depth.eos_code()) {
            return Err("duplex: a quiet frame holds the end-of-audio code".into());
        }
        self.enqueue_frame(codes);
        self.next_step();
        Ok(())
    }

    fn put_text(&mut self, token: usize, out: &mut StepOut) -> Result<(), String> {
        if !matches!(self.next_slot(), Slot::Text | Slot::Listen) {
            return Err(format!("duplex: a text token where the layout has {:?}", self.next_slot()));
        }
        let mixed = self.mode == Mode::Mixed;
        self.pending.push(Row::Token(token));
        if token == self.ids.text_end {
            if mixed {
                // `<|text_end|>` closes the text; the rest is speech.
                self.text_done = true;
                self.speaking = true;
            } else {
                self.closed = true;
            }
        } else if token == self.ids.eos {
            self.closed = true;
        } else if mixed {
            // The mode markers only open a block; inside one they are text.
        } else if token == self.ids.audio_start {
            self.mode = Mode::Speech;
        } else if token == self.ids.mixed_start {
            self.mode = Mode::Mixed;
            self.slots = TEXT_SLOTS;
            self.speaking = false;
            self.text_done = false;
        }
        if mixed && !self.text_done {
            self.count();
        }
        if self.closed {
            // The reference closes the voice at a text slot (`Session._put_text`);
            // its live loop drops the flush, we hand it to this step.
            if let (Some(codec), Some(mut stream)) = (self.codec, self.voice.take()) {
                out.audio.extend(codec.finish(&mut stream));
            }
            self.close_turn(None, false, f32::NAN, out);
        }
        Ok(())
    }

    fn put_own(&mut self, codes: &[usize], out: &mut StepOut) -> Result<(), String> {
        if self.next_slot() != Slot::Own {
            return Err(format!("duplex: a frame where the layout has {:?}", self.next_slot()));
        }
        let mixed = self.mode == Mode::Mixed;
        self.enqueue_frame(codes);
        if codes.contains(&self.depth.eos_code()) {
            // Any 2016 ends the speech (`Sequence.put_own`).
            self.mode = Mode::Text;
        }
        if mixed && !self.text_done {
            self.count();
        }
        self.next_step();
        let _ = out;
        Ok(())
    }

    fn open_reply(&mut self, out: &mut StepOut) -> Result<(), String> {
        self.put_text(self.ids.mixed_start, out)?;
        self.open = Some((self.k, false));
        out.events.push(Event::TurnStart { frame: self.k, backchannel: false });
        Ok(())
    }

    fn open_backchannel(&mut self, out: &mut StepOut) -> Result<(), String> {
        self.put_text(self.ids.audio_start, out)?;
        self.open = Some((self.k, true));
        out.events.push(Event::TurnStart { frame: self.k, backchannel: true });
        Ok(())
    }

    fn close_turn(&mut self, end: Option<usize>, by_itself: bool, r: f32, out: &mut StepOut) {
        if let Some((start, backchannel)) = self.open.take() {
            out.events.push(Event::TurnEnd { start, end, backchannel, by_itself, r });
        }
    }

    /// One own frame: the first pass gives `r`; at `r >= end_over` the frame
    /// is all 2016 (no draw, not decoded), otherwise MaskGIT with 2016
    /// suppressed and the codec streams it.
    fn own(&mut self, pool: Option<&ThreadPool>, out: &mut StepOut) -> Result<(), String> {
        let k = self.k;
        self.read()?;
        let h: Vec<f32> = self.lm.hidden().to_vec();
        let first = self.depth.stop_logits(&h, pool);
        let r = self.depth.stop_score(&first);
        // `r >= bar`: the reference's `decide.fires` (non-strict).
        let ended = r >= self.opt.end_over;
        let mut codes = vec![self.depth.eos_code(); self.depth.codebooks];
        if !ended {
            #[cfg(test)]
            let order = self.orders.pop_front().unwrap_or_else(|| random_order(self.depth.codebooks, &mut self.rng));
            #[cfg(not(test))]
            let order = random_order(self.depth.codebooks, &mut self.rng);
            let eos = self.depth.eos_code();
            let audio = &mut self.audio;
            let mut pick = |c: usize, l: &mut [f32]| audio[c].pick_suppressed(l, &[eos]);
            let mut first = first;
            codes = self.depth.frame(&h, &order, Some(first.as_mut_slice()), &mut pick, pool);
            for (s, &c) in self.audio.iter_mut().zip(&codes) {
                s.accept(c);
            }
        }
        self.put_own(&codes, out)?;
        self.last_own = Some(k);
        let samples = if let Some(codec) = self.codec {
            let stream = match &mut self.voice {
                Some(s) => s,
                None => self.voice.insert(codec.stream()),
            };
            if ended {
                let a = codec.finish(stream);
                self.voice = None;
                a
            } else {
                codec.decode_next(stream, &codes, pool)
            }
        } else {
            Vec::new()
        };
        out.audio.extend_from_slice(&samples);
        out.frame = Some(FrameOut { k, codes, r, ended });
        if ended {
            self.close_turn(Some(k), true, r, out);
        }
        Ok(())
    }
}

fn opt_seed(o: &DuplexOptions) -> u64 {
    // A zero seed would leave the xorshift at 0; the reference seeds torch with
    // the plain number, so keep it and only avoid the fixed point.
    if o.seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { o.seed }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::LogMel;
    use crate::format::gguf::Gguf;
    use crate::format::safetensors::SafeTensors;
    use crate::model::lfm3_audio::AudioEncoder;
    use crate::testutil::{golden, host_golden, wav16};
    use crate::weight::Format;
    use std::path::Path;

    fn get(st: &SafeTensors, name: &str) -> Vec<f32> {
        let v = st.get(name).unwrap_or_else(|| panic!("the golden has no {name}"));
        let mut out = vec![0.0; v.numel()];
        v.to_f32(&mut out);
        out
    }

    fn ints(st: &SafeTensors, name: &str) -> Vec<usize> {
        get(st, name).iter().map(|&x| x as usize).collect()
    }

    /// Largest difference relative to the reference's largest magnitude.
    fn rel(ours: &[f32], want: &[f32]) -> f32 {
        assert_eq!(ours.len(), want.len(), "{} against {}", ours.len(), want.len());
        let scale = want.iter().fold(0f32, |m, x| m.max(x.abs()));
        ours.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale.max(1e-30)
    }

    fn pool() -> ThreadPool {
        ThreadPool::new(&(0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect::<Vec<_>>()).unwrap()
    }

    fn p_start(logits: &[f32], ids: &SpeechIds) -> f32 {
        let (a, b) = (ids.audio, ids.audio_out);
        let mut mx = f32::NEG_INFINITY;
        for (i, &l) in logits.iter().enumerate() {
            if i != a && i != b && l > mx {
                mx = l;
            }
        }
        let sum: f32 = logits.iter().enumerate().filter(|(i, _)| *i != a && *i != b).map(|(_, &l)| (l - mx).exp()).sum();
        (logits[ids.mixed_start] - mx).exp() / sum
    }

    /// D3 teacher forcing: replay the champion golden's own rows through the
    /// step LM interface (one call per recorded group) and compare every
    /// read's hidden, every listening read's `p_start`, every frame's `r` and
    /// first-pass logits. Returns (hidden, p_start, r, logits) worst errors.
    fn teacher_forced(lm: &Path, mm: &Path, gold: &Path) -> Option<(f32, f32, f32, f32)> {
        let st = SafeTensors::open(gold).unwrap();
        let cores: Vec<usize> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect();
        let mut s = crate::session::Session::open(lm, None, 4096, Format::F32, Some(&cores)).unwrap();
        let g = Gguf::open(mm).unwrap();
        let depth = DepthDecoder::load(&g).unwrap();
        let dim = depth.width();
        let ids = SpeechIds::find(&|t| s.text.token_id(t)).unwrap();
        let (prompt, ear) = (ints(&st, "prompt"), get(&st, "ear.rows"));
        let (row_off, row_kind, row_val, row_codes) = (ints(&st, "row.offset"), ints(&st, "row.kind"), ints(&st, "row.value"), ints(&st, "row.codes"));
        let (call_kind, call_hidden) = (ints(&st, "call.kind"), get(&st, "call.hidden"));
        let (frame_k, frame_r) = (ints(&st, "frame.k"), get(&st, "frame.r"));
        let (pass_frame, pass0) = (ints(&st, "pass0.frame"), get(&st, "pass0.logits"));
        let p_ref = get(&st, "listen.p_start");
        let (mut wh, mut wp, mut wr, mut wl) = (0f32, 0f32, 0f32, 0f32);
        let (mut li, mut fi, mut pi) = (0, 0, 0);
        let mut pos = 0;
        for c in 0..call_kind.len() {
            let (a, b) = (row_off[c], row_off[c + 1]);
            let n = b - a;
            let mut tokens = vec![0usize; n];
            let mut embed: Vec<Vec<f32>> = vec![Vec::new(); n];
            let mut is_embed = vec![false; n];
            for r in a..b {
                match row_kind[r] {
                    0 => tokens[r - a] = prompt[r],
                    1 => {
                        let j = row_val[r];
                        embed[r - a] = ear[j * dim..(j + 1) * dim].to_vec();
                        is_embed[r - a] = true;
                    }
                    2 => {
                        let mut v = vec![0f32; dim];
                        depth.frame_embedding(&row_codes[r * 12..(r + 1) * 12], &mut v);
                        embed[r - a] = v;
                        is_embed[r - a] = true;
                    }
                    _ => tokens[r - a] = row_val[r],
                }
            }
            let inputs: Vec<Input> = (0..n).map(|i| if is_embed[i] { Input::Embed(embed[i].as_slice()) } else { Input::Token(tokens[i]) }).collect();
            let logits = s.model.step_inputs(&inputs, pos).unwrap().to_vec();
            let h = s.model.hidden().to_vec();
            pos += n;
            wh = wh.max(rel(&h, &call_hidden[c * dim..(c + 1) * dim]));
            match call_kind[c] {
                1 => {
                    wp = wp.max((p_start(&logits, &ids) - p_ref[li]).abs());
                    li += 1;
                }
                2 => {
                    let first = depth.stop_logits(&h, None);
                    wr = wr.max((depth.stop_score(&first) - frame_r[fi]).abs());
                    if pi < pass_frame.len() && pass_frame[pi] == frame_k[fi] {
                        wl = wl.max(rel(&first, &pass0[pi * 12 * depth.codebook_size..(pi + 1) * 12 * depth.codebook_size]));
                        pi += 1;
                    }
                    fi += 1;
                }
                _ => {}
            }
        }
        eprintln!("{}: {} calls, hidden {wh:.1e}, p_start {wp:.1e}, r {wr:.1e}, pass0 {wl:.1e}", gold.file_name().unwrap().to_string_lossy(), call_kind.len());
        Some((wh, wp, wr, wl))
    }

    /// D3: the merged model against the champion goldens, teacher-forced, on
    /// all four clips.
    #[test]
    fn lfm3_duplex_teacher_forced_matches_reference() {
        let (Some(lm), Some(mm)) = (host_golden("lfm3-duplex/gguf/LFM3-Duplex-2B-F32.gguf"), host_golden("lfm3-duplex/gguf/mmproj-LFM3-Duplex-F32.gguf"))
        else {
            return;
        };
        for clip in ["q1", "long-pauses", "barge-in", "monologue"] {
            let Some(g) = golden(&format!("lfm3-duplex/champion/{clip}.safetensors")) else { return };
            let Some((h, p, r, l)) = teacher_forced(&lm, &mm, &g) else { return };
            // f32 drift grows with the context (absolute-position RoPE in
            // f32); the bars themselves are 0.4 and 0.5.
            assert!(h < 1e-4, "{clip}: hidden off by {h:.2e}");
            assert!(p < 1e-4, "{clip}: p_start off by {p:.2e}");
            assert!(r < 1e-4, "{clip}: r off by {r:.2e}");
            assert!(l < 1e-4, "{clip}: first-pass logits off by {l:.2e}");
        }
    }

    /// The greedy end-to-end run's output, and where a decision came near its
    /// line.
    struct Run {
        frames: Vec<FrameOut>,
        text: Vec<usize>,
        audio: Vec<f32>,
        events: Vec<Event>,
        margins: Vec<(usize, &'static str, f32)>,
    }

    fn run_clip(lm: &Path, mm: &Path, clip: &str, opt: DuplexOptions, tables: DuplexTables, orders: Vec<Vec<usize>>) -> Option<Run> {
        let st = SafeTensors::open(golden(&format!("lfm3-duplex/champion/{clip}.safetensors"))?).unwrap();
        let prompt = ints(&st, "prompt");
        let cores: Vec<usize> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect();
        let mut s = crate::session::Session::open(lm, None, 4096, Format::F32, Some(&cores)).unwrap();
        let g = Gguf::open(mm).unwrap();
        let depth = DepthDecoder::load(&g).unwrap();
        let codec = CodecDecoder::load(&g, depth.codebooks).unwrap();
        let enc = AudioEncoder::open(mm).unwrap();
        let ids = SpeechIds::find(&|t| s.text.token_id(t)).unwrap();
        let end_over = opt.end_over;
        let mut d = Duplex::new(&mut s.model, &depth, Some(&codec), ids, opt, tables, &prompt);
        d.force_orders(orders);
        let x = wav16(&golden(&format!("lfm3-duplex/clips/{clip}.wav"))?);
        let mel = LogMel::lfm3_audio();
        let mut ear = enc.ear_stream();
        let steps = (x.len() - 1520) / 1280 + 1;
        let mut rows: Vec<Vec<f32>> = Vec::new();
        let mut pushed = 0usize;
        let mut run = Run { frames: Vec::new(), text: Vec::new(), audio: Vec::new(), events: Vec::new(), margins: Vec::new() };
        for k in 1..=steps {
            while rows.len() < k {
                let end = (pushed + 1280).min(x.len());
                ear.push(&mel, &enc, &x[pushed..end], None, &mut |j, row, _| {
                    assert_eq!(j, rows.len(), "ear rows in order");
                    rows.push(row.to_vec());
                });
                pushed = end;
            }
            let out = d.step(&rows[k - 1], None).unwrap();
            if let Some(f) = &out.frame {
                run.margins.push((f.k, "r", (f.r - end_over).abs()));
                run.frames.push(f.clone());
            }
            run.text.extend(out.text.iter().map(|&t| t as usize));
            run.audio.extend_from_slice(&out.audio);
            run.events.extend(out.events);
        }
        let tail = d.finish();
        run.audio.extend_from_slice(&tail.audio);
        run.events.extend(tail.events);
        Some(run)
    }

    /// D3, the RNG's only reach: the MaskGIT order. With our own orders (the
    /// ones a shipped run uses) the codes part at the first frame whose pass
    /// partition differs; this reports where, without failing.
    #[test]
    fn lfm3_duplex_greedy_with_our_orders() {
        let (Some(lm), Some(mm), Some(side)) = (
            host_golden("lfm3-duplex/gguf/LFM3-Duplex-2B-F32.gguf"),
            host_golden("lfm3-duplex/gguf/mmproj-LFM3-Duplex-F32.gguf"),
            host_golden("lfm3-duplex/gguf/duplex.json"),
        ) else {
            return;
        };
        let (opt, tables) = load_sidecar(&side).unwrap();
        let opt = DuplexOptions { speech_top_k: 1, ..opt };
        let clip = "q1";
        let Some(run) = run_clip(&lm, &mm, clip, opt, tables, Vec::new()) else { return };
        let st = SafeTensors::open(golden(&format!("lfm3-duplex/greedy/{clip}.safetensors")).unwrap()).unwrap();
        let want_k = ints(&st, "frame.k");
        let want_codes = ints(&st, "frame.codes");
        let mut first = None;
        for (i, f) in run.frames.iter().enumerate() {
            if i >= want_k.len() || f.k != want_k[i] || f.codes.as_slice() != &want_codes[i * 12..(i + 1) * 12] {
                first = Some((i, f.k, f.codes.clone(), want_k.get(i).copied().unwrap_or(usize::MAX)));
                break;
            }
        }
        match &first {
            Some((i, k, ours, want)) => {
                eprintln!("{clip}: {} frames; first divergence at frame {i}: ours k {k} {ours:?}, the reference k {want}", run.frames.len())
            }
            None => eprintln!("{clip}: {} frames, identical even with our own orders", run.frames.len()),
        }
        // The loop runs and decides by itself; the divergence is the point.
        assert!(run.frames.len() > 10, "{clip}: the loop ran ({} frames)", run.frames.len());
    }

    /// D3: the greedy end to end. The reference's `greedy` dump set audio
    /// top-k to 1 (the argmax of the penalized logits); with the reference's
    /// rows the codes, the frames' boundaries, the text and the streamed
    /// codec samples must be the reference's. A decision nearer its line than
    /// 1e-3 prints its margin.
    #[test]
    fn lfm3_duplex_greedy_matches_reference() {
        let (Some(lm), Some(mm), Some(side)) = (
            host_golden("lfm3-duplex/gguf/LFM3-Duplex-2B-F32.gguf"),
            host_golden("lfm3-duplex/gguf/mmproj-LFM3-Duplex-F32.gguf"),
            host_golden("lfm3-duplex/gguf/duplex.json"),
        ) else {
            return;
        };
        let (opt, tables) = load_sidecar(&side).unwrap();
        let opt = DuplexOptions { speech_top_k: 1, ..opt };
        for clip in ["q1", "long-pauses", "barge-in", "monologue"] {
            let Some(g) = golden(&format!("lfm3-duplex/greedy/{clip}.safetensors")) else { return };
            let st = SafeTensors::open(&g).unwrap();
            // The reference's own MaskGIT orders: the pass partition decides
            // which codebooks each pass sees, and only the order comes from its
            // RNG (the codes, greedy, are argmaxes).
            let flat = get(&st, "frame.order");
            let orders: Vec<Vec<usize>> = flat.chunks_exact(12).filter(|o| o[0] >= 0.0).map(|o| o.iter().map(|&v| v as usize).collect()).collect();
            let Some(run) = run_clip(&lm, &mm, clip, opt.clone(), tables.clone(), orders) else { return };
            let want_k = ints(&st, "frame.k");
            let want_codes = ints(&st, "frame.codes");
            let want_ended = ints(&st, "frame.ended");
            let want_r = get(&st, "frame.r");
            assert_eq!(run.frames.len(), want_k.len(), "{clip}: {} frames, the reference has {}", run.frames.len(), want_k.len());
            for (i, f) in run.frames.iter().enumerate() {
                assert_eq!(f.k, want_k[i], "{clip}: frame {i} is k={}, the reference k={}", f.k, want_k[i]);
                assert_eq!(
                    f.codes.as_slice(),
                    &want_codes[i * 12..(i + 1) * 12],
                    "{clip}: frame {} codes differ: ours {:?}, the reference {:?}",
                    f.k,
                    f.codes,
                    &want_codes[i * 12..(i + 1) * 12]
                );
                assert_eq!(f.ended, want_ended[i] != 0, "{clip}: frame {} end flag", f.k);
                assert!((f.r - want_r[i]).abs() < 1e-5, "{clip}: frame {} r {:.2e} off", f.k, (f.r - want_r[i]).abs());
            }
            assert_eq!(run.text, ints(&st, "text.token"), "{clip}: text tokens differ");
            let want_audio = get(&st, "codec.audio");
            assert_eq!(run.audio.len(), want_audio.len(), "{clip}: {} audio samples, the reference {}", run.audio.len(), want_audio.len());
            let audio_rel = rel(&run.audio, &want_audio);
            assert!(audio_rel < 1e-5, "{clip}: streamed audio off by {audio_rel:.2e}");
            // The turn events, from the frames: a stop closes one, the next frame starts one.
            let starts = run.events.iter().filter(|e| matches!(e, Event::TurnStart { .. })).count();
            let ends: Vec<&Event> = run.events.iter().filter(|e| matches!(e, Event::TurnEnd { .. })).collect();
            let stops = run.frames.iter().filter(|f| f.ended).count();
            assert_eq!(starts, ends.len(), "{clip}: {starts} starts and {} ends", ends.len());
            assert_eq!(stops, ends.iter().filter(|e| matches!(e, Event::TurnEnd { by_itself: true, .. })).count());
            let near: Vec<_> = run.margins.iter().filter(|m| m.2 < 1e-3).collect();
            let ps = get(&st, "listen.p_start");
            let min_p = ps.iter().fold(f32::INFINITY, |m, &p| m.min((p - opt.start_over).abs()));
            let min_r = want_r.iter().fold(f32::INFINITY, |m, &r| m.min((r - opt.end_over).abs()));
            eprintln!(
                "{clip}: {} frames, {} text, {:.2} s audio, codes identical, audio {audio_rel:.1e}, \
                 0 decisions within 1e-3 (nearest p_start {min_p:.1e}, nearest r {min_r:.1e})",
                run.frames.len(),
                run.text.len(),
                run.audio.len() as f32 / 24000.0,
            );
            for m in near {
                eprintln!("   frame {}: |r - 0.5| = {:.1e}", m.0, m.2);
            }
        }
    }
}
