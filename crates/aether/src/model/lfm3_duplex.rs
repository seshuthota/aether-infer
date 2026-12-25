//! LFM3-Audio-2B full duplex, one 80 ms step at a time (plans/lfm3-duplex.md,
//! D3 and D4).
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
//!   speaks. With an ear head loaded, the backchannel reading is the head's
//!   (its gates, then the conversation's RMS gate and refractory rule) and a
//!   murmur plays a clip on a second codec stream while the LM listens;
//! - **speaking** (interleaved): the block's text slots first (6, one LM call
//!   each), then `u(k − o)` and one LM call over `[last text row, u]`, then
//!   the frame: the depth decoder's fully masked first pass gives `r`; at
//!   `r >= 0.5` the frame is all 2016 and the speech ends, otherwise MaskGIT
//!   samples it with 2016 suppressed and the codec streams it.
//!
//! The KV only grows, and every row takes one position; an overlay's rows
//! never enter it. The sidecar (`duplex.json`) holds the prompt's ids, the
//! quiet frames, the clips, the head's line and gates, and every threshold.

use std::collections::VecDeque;
use std::io;
use std::sync::Arc;

use super::lfm3_audio::{CodecDecoder, CodecStream, DepthDecoder, Input, Lfm3Audio, SpeechIds, SpeechLm, random_order};
use super::sampler::{Penalties, Sampler};
use crate::format::json::Json;
use crate::pool::ThreadPool;

/// Text slots then speech frames per interleaved block (the config's 6, 12).
pub(crate) const TEXT_SLOTS: usize = 6;
pub(crate) const AUDIO_SLOTS: usize = 12;
/// Ear rows the head reads (`duplex/runtime.py`'s `EAR_KEEP`).
pub(crate) const EAR_KEEP: usize = 96;
/// Positions kept free at the end of the context: a conversation past
/// `context − CONTEXT_ROOM` ends cleanly (`eval/live.py`'s `CONTEXT_ROOM`)
/// rather than failing inside a step.
pub(crate) const CONTEXT_ROOM: usize = 256;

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

/// A listening step's readings, the reference's `Listen` row and log.
#[derive(Clone, Debug)]
pub(crate) struct ListenOut {
    /// The step's frame (`k`).
    pub frame: usize,
    pub p_start: f32,
    pub p_audio_start: f32,
    /// The backchannel reading actually used (the head's after its gates, or
    /// the model's `<|audio_start|>`).
    pub p_bc: f32,
    /// The head's own reading (before the conversation's RMS gate), if a head
    /// is loaded.
    pub head_p: Option<f32>,
    /// The rows the head saw.
    pub head_rows: usize,
    pub started: bool,
    pub backchannel: bool,
}

/// A step's output: 24 kHz samples (0 while listening), text tokens, the
/// frame if one was decided, the turn events, and a listening step's readings.
#[derive(Clone, Debug, Default)]
pub(crate) struct StepOut {
    pub audio: Vec<f32>,
    pub text: Vec<u32>,
    pub frame: Option<FrameOut>,
    pub events: Vec<Event>,
    pub listening: Option<ListenOut>,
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
    /// Backchannels at all (the API's `bc off`): the reading is still logged,
    /// nothing opens.
    pub backchannels: bool,
    pub bc_refractory: usize,
    pub text_penalty: f32,
    pub text_window: usize,
    pub speech_temperature: f32,
    pub speech_top_k: usize,
    pub speech_penalty: f32,
    pub speech_window: usize,
    pub seed: u64,
    /// A frame's codec runs a tick late, beside the next step's LM call,
    /// where the LM steps off the CPU ([`SpeechLm::overlaps`]): 80 ms more
    /// playback delay, the codec off the tick's critical path. A turn's last
    /// samples still come before its `TurnEnd` (the stop frame flushes
    /// without decoding). Off unless `AETHER_LATE_CODEC=1`: on the phone it
    /// saved 1–2 ms a tick at 2000 and 6000 positions, for that delay and
    /// perhaps more energy.
    pub late_codec: bool,
}

impl Default for DuplexOptions {
    fn default() -> DuplexOptions {
        DuplexOptions {
            offset: 1,
            start_over: 0.4,
            end_over: 0.5,
            bc_over: Some(0.5),
            bc_gain: 0.5,
            backchannels: true,
            bc_refractory: 31,
            text_penalty: 1.12,
            text_window: 32,
            speech_temperature: 1.0,
            speech_top_k: 128,
            speech_penalty: 1.1,
            speech_window: 4096,
            seed: 0,
            // `AETHER_LATE_CODEC=1`: a tick late (4l S2, opt-in).
            late_codec: std::env::var("AETHER_LATE_CODEC").is_ok_and(|v| v == "1"),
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
            isolate_kv: false,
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
    /// The prompt the conversation opens with (`LD.open_turn_ids`: the chat
    /// template's turn, an open assistant turn in text mode), dumped by the
    /// reference rather than rebuilt here.
    pub prompt: Vec<usize>,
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
    if let Some(p) = j.get("prompt") {
        for v in p.as_array().ok_or("duplex.json: prompt must be an array")? {
            t.prompt.push(v.as_usize().ok_or("duplex.json: a prompt id must be an integer")?);
        }
    }
    if let Some(clips) = j.get("clips") {
        for c in clips.as_array().ok_or("duplex.json: clips must be an array")? {
            t.clip_ids.push(c.get("id").and_then(Json::as_str).unwrap_or("").to_string());
            let codes = frames_of(c.get("codes").ok_or("duplex.json: a clip has no codes")?)?;
            if codes.is_empty() {
                return Err("duplex.json: an empty backchannel clip".into());
            }
            t.clips.push(codes);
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
    if t.head.is_some() && t.clips.is_empty() {
        return Err("duplex.json: a backchannel head needs the clips: the reference refuses one without them (the frozen model never learned its own backchannel's frames)".into());
    }
    if t.head.as_ref().is_some_and(|h| !h.isolate_kv) {
        return Err("duplex.json: isolate_kv = false is not implemented (the clip rows would have to enter the KV)".into());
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

/// The backchannel head's geometry (`duplex/bc_head.py`).
const HEAD_WIDTH: usize = 64;
const HEAD_KERNEL: usize = 5;
const HEAD_DILATIONS: [usize; 4] = [1, 2, 4, 8];
const HEAD_COMPONENTS: usize = 128;
const HEAD_CHANNELS: usize = HEAD_COMPONENTS + 1;
/// Rows the head reads (`FIELD`): 1 + (kernel − 1) · Σ dilations.
pub(crate) const HEAD_FIELD: usize = 1 + (HEAD_KERNEL - 1) * (1 + 2 + 4 + 8);

/// The backchannel head (`duplex/bc_head.py`, `head-isolated-v4.pt`): the
/// standardising projection (128 PCA components plus the L2 norm as a 129th
/// channel) and the causal Conv1D (129 → 64, four residual kernel-5 blocks at
/// dilations 1, 2, 4, 8, 64 → 1). Its gates are the checkpoint's:
/// `min_voiced_frames` of the last `voiced_window` rows with
/// `sign · PC0 > voiced_over` must be voiced, else it reads 0.
#[derive(Clone)]
pub(crate) struct Head {
    mean: Vec<f32>,
    std: Vec<f32>,
    components: Vec<f32>,
    norm_mean: f32,
    norm_std: f32,
    inp_w: Vec<f32>,
    inp_b: Vec<f32>,
    blocks: Vec<(Vec<f32>, Vec<f32>)>,
    out_w: Vec<f32>,
    out_b: f32,
    pub params: HeadParams,
}

impl Head {
    /// The head from the safetensors `make_lfm3_duplex_sidecar.py` writes,
    /// with the line and gates from `duplex.json`.
    pub(crate) fn load(path: &std::path::Path, params: HeadParams) -> io::Result<Head> {
        use crate::format::safetensors::SafeTensors;

        let st = SafeTensors::open(path)?;
        let one = |name: &str| -> io::Result<Vec<f32>> {
            let v = st.get(name).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("ear head: no {name}")))?;
            let mut out = vec![0f32; v.numel()];
            v.to_f32(&mut out);
            Ok(out)
        };
        let scalar = |name: &str| -> io::Result<f32> {
            let v = one(name)?;
            v.first().copied().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("ear head: empty {name}")))
        };
        let mut blocks = Vec::new();
        for b in 0..HEAD_DILATIONS.len() {
            blocks.push((one(&format!("blocks.{b}.conv.weight"))?, one(&format!("blocks.{b}.conv.bias"))?));
        }
        let (mean, std, components) = (one("projection.mean")?, one("projection.std")?, one("projection.components")?);
        if mean.len() != 2048 || std.len() != 2048 || components.len() != HEAD_COMPONENTS * 2048 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "ear head: the projection's shape"));
        }
        let bad = |what: String| io::Error::new(io::ErrorKind::InvalidData, format!("ear head: {what}"));
        for (b, (w, bias)) in blocks.iter().enumerate() {
            if w.len() != HEAD_WIDTH * HEAD_WIDTH * HEAD_KERNEL || bias.len() != HEAD_WIDTH {
                return Err(bad(format!("block {b}'s shape")));
            }
        }
        // The conv kernels are [out][in][kernel] (the 1 × 1 input conv is
        // [64][129][1]); keep them [kernel][in][out] so the inner loop runs
        // down the outputs.
        let w = one("inp.weight")?;
        if w.len() != HEAD_WIDTH * HEAD_CHANNELS {
            return Err(bad("the input conv's shape".into()));
        }
        let (inp_b, out_w) = (one("inp.bias")?, one("out.weight")?);
        if inp_b.len() != HEAD_WIDTH || out_w.len() != HEAD_WIDTH {
            return Err(bad("the input or output conv's bias".into()));
        }
        let mut inp_w = vec![0f32; w.len()];
        for c in 0..HEAD_WIDTH {
            for k in 0..HEAD_CHANNELS {
                inp_w[k * HEAD_WIDTH + c] = w[c * HEAD_CHANNELS + k];
            }
        }
        let blocks: Vec<(Vec<f32>, Vec<f32>)> = blocks
            .into_iter()
            .map(|(w, b)| {
                let mut t = vec![0f32; w.len()];
                for c in 0..HEAD_WIDTH {
                    for ch in 0..HEAD_WIDTH {
                        for j in 0..HEAD_KERNEL {
                            t[(j * HEAD_WIDTH + ch) * HEAD_WIDTH + c] = w[(c * HEAD_WIDTH + ch) * HEAD_KERNEL + j];
                        }
                    }
                }
                (t, b)
            })
            .collect();
        Ok(Head {
            mean,
            std,
            components,
            norm_mean: scalar("projection.norm_mean")?,
            norm_std: scalar("projection.norm_std")?,
            inp_w,
            inp_b,
            blocks,
            out_w,
            out_b: scalar("out.bias")?,
            params,
        })
    }

    pub(crate) fn line(&self) -> f32 {
        self.params.line
    }

    /// One ear row's 129 features: `(x − mean)/std` on 128 principal
    /// components, plus `(‖x‖ − norm_mean)/norm_std`.
    pub(crate) fn features(&self, x: &[f32]) -> Vec<f32> {
        let mut z = vec![0f32; x.len()];
        let mut norm = 0f64;
        for i in 0..x.len() {
            z[i] = (x[i] - self.mean[i]) / self.std[i];
            norm += (x[i] as f64) * (x[i] as f64);
        }
        let mut f = vec![0f32; HEAD_CHANNELS];
        for c in 0..HEAD_COMPONENTS {
            let row = &self.components[c * 2048..(c + 1) * 2048];
            let mut s = 0f32;
            for (a, b) in row.iter().zip(&z) {
                s += a * b;
            }
            f[c] = s;
        }
        f[HEAD_COMPONENTS] = (norm.sqrt() as f32 - self.norm_mean) / self.norm_std;
        f
    }

    /// The chance at the last of `rows` (one feature vector per heard ear
    /// row, oldest first), from the last [`HEAD_FIELD`] of them: the voiced
    /// gate first, then the net.
    pub(crate) fn probability(&self, rows: &VecDeque<Vec<f32>>) -> f32 {
        let n = rows.len();
        if n == 0 {
            return 0.0;
        }
        let p = &self.params;
        if p.min_voiced_frames > 0 && p.pc0_speech_sign != 0.0 {
            let counted = rows.range(n.saturating_sub(p.voiced_window.max(1))..).collect::<Vec<_>>();
            if counted.len() < p.min_voiced_frames {
                return 0.0;
            }
            let voiced = counted.iter().filter(|f| f[0] * p.pc0_speech_sign > p.voiced_over).count();
            if voiced < p.min_voiced_frames {
                return 0.0;
            }
        }
        let t = n.min(HEAD_FIELD);
        let tail: Vec<&[f32]> = rows.range(n - t..).map(|v| v.as_slice()).collect();
        let logits = self.logits(&tail);
        sigmoid(logits[t - 1])
    }

    /// The net over `rows` (≤ FIELD features each): one logit per row.
    fn logits(&self, rows: &[&[f32]]) -> Vec<f32> {
        let t = rows.len();
        let mut h = vec![0f32; t * HEAD_WIDTH];
        for (i, f) in rows.iter().enumerate() {
            let acc = &mut h[i * HEAD_WIDTH..(i + 1) * HEAD_WIDTH];
            acc.copy_from_slice(&self.inp_b);
            for (k, &x) in f.iter().enumerate() {
                let w = &self.inp_w[k * HEAD_WIDTH..(k + 1) * HEAD_WIDTH];
                for (a, b) in acc.iter_mut().zip(w) {
                    *a += b * x;
                }
            }
        }
        let mut prev = vec![0f32; t * HEAD_WIDTH];
        for (block, &d) in HEAD_DILATIONS.iter().enumerate() {
            let (bw, bb) = &self.blocks[block];
            prev.copy_from_slice(&h);
            h.fill(0f32);
            for j in 0..HEAD_KERNEL {
                // The reference's left padding of (kernel − 1) · d.
                let shift = (HEAD_KERNEL - 1 - j) * d;
                for i in shift..t {
                    let at = &prev[(i - shift) * HEAD_WIDTH..][..HEAD_WIDTH];
                    let acc = &mut h[i * HEAD_WIDTH..][..HEAD_WIDTH];
                    for ch in 0..HEAD_WIDTH {
                        let x = at[ch];
                        let w = &bw[(j * HEAD_WIDTH + ch) * HEAD_WIDTH..][..HEAD_WIDTH];
                        for (a, b) in acc.iter_mut().zip(w) {
                            *a += b * x;
                        }
                    }
                }
            }
            for i in 0..t {
                for c in 0..HEAD_WIDTH {
                    let v = h[i * HEAD_WIDTH + c] + bb[c];
                    h[i * HEAD_WIDTH + c] = prev[i * HEAD_WIDTH + c] + crate::model::vision::gelu_erf(v);
                }
            }
        }
        let mut out = vec![0f32; t];
        for i in 0..t {
            let mut s = self.out_b;
            for c in 0..HEAD_WIDTH {
                s += self.out_w[c] * h[i * HEAD_WIDTH + c];
            }
            out[i] = s;
        }
        out
    }
}

/// The mmproj's speech generator (depth decoder and codec decoder).
/// A frame's depth decoder pass for [`Duplex::draw`]: `(h, codes, masked, heads)`, with `h` (the
/// LM's hidden state) on the frame's first pass.
type FramePass<'a> = dyn FnMut(Option<&[f32]>, &[usize], &[bool], &[usize]) -> Result<Vec<f32>, String> + 'a;

fn speech_of(audio: &Lfm3Audio) -> &(DepthDecoder, CodecDecoder) {
    audio.speech.as_ref().expect("a duplex model has a speech generator")
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// One row waiting for the next LM call.
enum Row {
    Token(usize),
    Embed(Vec<f32>),
}

/// A KV-isolated backchannel: the clip plays on its own codec stream, scaled
/// by `bc_gain`, while the LM keeps listening.
struct Overlay {
    start: usize,
    codes: Vec<Vec<usize>>,
    remaining: VecDeque<Vec<usize>>,
    stream: Option<CodecStream>,
}

/// An own frame whose codec runs a tick late, on the voice's stream, at
/// its turn's gain.
struct Held {
    codes: Vec<usize>,
    gain: f32,
}

/// A duplex conversation: the step machine, the mmproj's speech parts
/// (depth decoder and codec, which never change) and an optional backchannel
/// head. The LM is handed to each step, so the owner can keep it in the same
/// struct as this state.
pub(crate) struct Duplex {
    audio: Arc<Lfm3Audio>,
    ids: SpeechIds,
    opt: DuplexOptions,
    tables: DuplexTables,
    /// The LM's positions: the conversation is refused past them.
    context: usize,
    /// The frame the audio ends at, when the caller knows it (the
    /// reference's offline `last`): the listening step at `last - 1` hears
    /// its row but does not read it, as `converse` breaks before
    /// `start_readings`.
    last: Option<usize>,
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
    samplers: Vec<Sampler>,
    rng: u64,
    // the conversation's counters
    quiet: usize,
    last_own: Option<usize>,
    played: usize,
    open: Option<(usize, bool)>,
    /// A head-less backchannel's clip rows and end frame, forced into the
    /// KV at the next own frames (`converse`'s `Session.forced_frame` loop).
    forced: VecDeque<Vec<usize>>,
    /// The open turn plays a forced clip: its samples are at `bc_gain`.
    clip_turn: bool,
    // the codec
    voice: Option<CodecStream>,
    /// The last own frame, decoded at the next step ([`DuplexOptions::late_codec`]).
    held: Option<Held>,
    /// This step's held frame: decoded beside its first LM call, or at its end.
    due: Option<Held>,
    /// The held frames' samples, ahead of the step's own.
    late_audio: Vec<f32>,
    // the backchannel head and what it reads
    head: Option<Head>,
    ear_feats: VecDeque<Vec<f32>>,
    rms: VecDeque<f32>,
    quiet_run: usize,
    overlay: Option<Overlay>,
    // A test's MaskGIT orders: the reference's own randperm decides which
    // codebooks each pass reveals, so a greedy run can only be compared with
    // the reference's order fed in.
    #[cfg(test)]
    orders: VecDeque<Vec<usize>>,
}

impl Duplex {
    /// A conversation at frame 1, after `prompt` (an open assistant turn in
    /// text mode). `audio` must carry the speech generator (`speech`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        audio: Arc<Lfm3Audio>,
        ids: SpeechIds,
        opt: DuplexOptions,
        tables: DuplexTables,
        head: Option<Head>,
        prompt: &[usize],
        context: usize,
    ) -> Duplex {
        let codebooks = speech_of(&audio).0.codebooks;
        let width = speech_of(&audio).0.width();
        let mut text = Sampler::unchecked(0.0, 1.0, 0, opt.seed ^ 0x9e37_79b9_7f4a_7c15);
        text.set_penalties(Penalties { last_n: opt.text_window, repeat: opt.text_penalty, ..Penalties::default() }).expect("the options");
        let samplers = (0..codebooks)
            .map(|c| {
                let mut s = Sampler::unchecked(opt.speech_temperature, 1.0, opt.speech_top_k, opt.seed.wrapping_add(c as u64 + 1));
                s.set_penalties(Penalties { last_n: opt.speech_window, repeat: opt.speech_penalty, ..Penalties::default() }).expect("the options");
                s
            })
            .collect();
        let mut d = Duplex {
            audio,
            ids,
            opt,
            tables,
            context,
            last: None,
            dim: width,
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
            samplers,
            rng: 0,
            quiet: 0,
            last_own: None,
            played: 0,
            open: None,
            forced: VecDeque::new(),
            clip_turn: false,
            voice: None,
            held: None,
            due: None,
            late_audio: Vec::new(),
            head,
            ear_feats: VecDeque::new(),
            rms: VecDeque::new(),
            quiet_run: 0,
            overlay: None,
            #[cfg(test)]
            orders: VecDeque::new(),
        };
        d.rng = opt_seed(&d.opt);
        for &t in prompt {
            d.pending.push(Row::Token(t));
        }
        d
    }

    /// The frame the audio ends at (the reference's offline `last`): the last
    /// listening step is heard but not read.
    pub(crate) fn set_last(&mut self, last: usize) {
        self.last = Some(last);
    }

    /// Feed the MaskGIT orders a reference run used (tests only).
    #[cfg(test)]
    pub(crate) fn force_orders(&mut self, orders: Vec<Vec<usize>>) {
        self.orders.extend(orders);
    }

    /// The mmproj's depth decoder (the speech generator's first half).
    fn depth(&self) -> &DepthDecoder {
        &speech_of(&self.audio).0
    }

    /// The mmproj's codec decoder.
    fn codec(&self) -> &CodecDecoder {
        &speech_of(&self.audio).1
    }

    /// Hold `codes` for the next step's codec, as an own frame does with
    /// [`DuplexOptions::late_codec`] (the bench's paced speaking ticks).
    #[cfg(feature = "internals")]
    fn hold(&mut self, codes: &[usize]) {
        let media = Arc::clone(&self.audio);
        self.voice.get_or_insert_with(|| speech_of(&media).1.stream());
        self.held = Some(Held { codes: codes.to_vec(), gain: 1.0 });
    }

    /// The frame index of the next step (the reference's `seq.k`).
    pub(crate) fn frame(&self) -> usize {
        self.k
    }

    /// The LM positions the conversation has used (every row fed so far).
    pub(crate) fn positions(&self) -> usize {
        self.pos
    }

    /// The LM positions the conversation may use.
    pub(crate) fn context(&self) -> usize {
        self.context
    }

    /// Whether the conversation has used its context but [`CONTEXT_ROOM`]
    /// positions (`eval/live.py`'s stop rule): it takes no more steps.
    pub(crate) fn is_full(&self) -> bool {
        self.pos > self.context.saturating_sub(CONTEXT_ROOM)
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
    pub(crate) fn step(&mut self, lm: &mut dyn SpeechLm, ear_row: &[f32], chunk_rms: f32, pool: Option<&ThreadPool>) -> Result<StepOut, String> {
        if self.rms.len() == 16 {
            self.rms.pop_front();
        }
        self.rms.push_back(chunk_rms);
        let mut out = StepOut::default();
        self.due = self.held.take();
        loop {
            match self.next_slot() {
                Slot::Closed => break,
                Slot::Listen => {
                    self.listen(lm, ear_row, pool, &mut out)?;
                    break;
                }
                Slot::Text => self.text_slot(lm, &mut out)?,
                Slot::User => {
                    self.hear(ear_row)?;
                }
                Slot::Own => {
                    self.own(lm, pool, &mut out)?;
                    break;
                }
                Slot::Silence => unreachable!("a listening step fills the silence slot"),
            }
        }
        // A step without an LM call (a forced clip frame) decodes it here.
        self.decode_due(pool.or_else(|| lm.pool()));
        self.prepend_late(&mut out);
        Ok(out)
    }

    /// Decode this step's held frame now, in order on the voice's stream
    /// (before anything else touches it).
    fn decode_due(&mut self, pool: Option<&ThreadPool>) {
        if let Some(h) = self.due.take() {
            let media = Arc::clone(&self.audio);
            let codec = &speech_of(&media).1;
            let stream = self.voice.as_mut().expect("a held frame keeps its voice open");
            self.late_audio.extend(codec.decode_next(stream, &h.codes, pool).iter().map(|&v| v * h.gain));
        }
    }

    /// The held frames' samples go ahead of the step's own.
    fn prepend_late(&mut self, out: &mut StepOut) {
        if !self.late_audio.is_empty() {
            let mut audio = std::mem::take(&mut self.late_audio);
            audio.append(&mut out.audio);
            out.audio = audio;
        }
    }

    /// The end of the audio: flush the open codec stream (the 480 samples a
    /// frame holds back) and close the open turn, as the reference's demo
    /// does when the input runs out.
    pub(crate) fn finish(&mut self) -> StepOut {
        let mut out = StepOut::default();
        if self.due.is_none() {
            self.due = self.held.take();
        }
        self.decode_due(None);
        let voice = self.voice.take();
        let overlay = self.overlay.take();
        let gain = self.turn_gain();
        let media = Arc::clone(&self.audio);
        let codec = &speech_of(&media).1;
        if let Some(mut stream) = voice {
            out.audio.extend(codec.finish(&mut stream).iter().map(|v| v * gain));
        }
        if let Some(mut o) = overlay {
            if let Some(s) = o.stream.as_mut() {
                out.audio.extend(codec.finish(s).iter().map(|v| v * self.opt.bc_gain));
            }
            // Every TurnStart gets its TurnEnd, even an overlay that opened on
            // the last read step and played nothing (the reference's log
            // drops such a murmur; a caller sees it has no audio).
            out.events.push(Event::TurnEnd { start: o.start, end: None, backchannel: true, by_itself: false, r: f32::NAN });
        }
        if let Some((start, backchannel)) = self.open.take() {
            out.events.push(Event::TurnEnd { start, end: None, backchannel, by_itself: false, r: f32::NAN });
        }
        self.clip_turn = false;
        self.forced.clear();
        self.prepend_late(&mut out);
        out
    }

    /// The current turn's gain: a forced clip's samples are scaled by
    /// `bc_gain` as they are made, as the reference's `on_step` receives
    /// them; a reply's, and a backchannel the model samples itself, are not.
    fn turn_gain(&self) -> f32 {
        if self.clip_turn { self.opt.bc_gain } else { 1.0 }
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
    fn read(&mut self, lm: &mut dyn SpeechLm) -> Result<(), String> {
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
        if pos + n > self.context {
            return Err(format!("the conversation passed its context ({pos} + {n} > {} positions): widen it", self.context));
        }
        // A held frame's codec runs beside the call.
        let logits = match self.due.take() {
            Some(h) => {
                let media = Arc::clone(&self.audio);
                let codec = &speech_of(&media).1;
                let stream = self.voice.as_mut().ok_or("duplex: a held frame without its voice")?;
                let late = &mut self.late_audio;
                let mut beside = |pool: Option<&ThreadPool>| late.extend(codec.decode_next(stream, &h.codes, pool).iter().map(|&v| v * h.gain));
                lm.step_inputs_beside(&inputs, pos, &mut beside)?.to_vec()
            }
            None => lm.step_inputs(&inputs, pos)?.to_vec(),
        };
        self.pos += n;
        self.pending.clear();
        self.logits.clear();
        self.logits.extend_from_slice(&logits);
        Ok(())
    }

    fn enqueue_frame(&mut self, codes: &[usize]) {
        let mut row = vec![0f32; self.dim];
        self.depth().frame_embedding(codes, &mut row);
        self.pending.push(Row::Embed(row));
    }

    /// The listening step: `u(k − offset)`, the quiet frame, one LM call, the
    /// start readings and the decision.
    fn listen(&mut self, lm: &mut dyn SpeechLm, ear_row: &[f32], pool: Option<&ThreadPool>, out: &mut StepOut) -> Result<(), String> {
        let k = self.k;
        self.hear(ear_row)?;
        let codes = self.tables.silence[self.quiet % self.tables.silence.len()].clone();
        self.put_silence(&codes)?;
        self.quiet += 1;
        // The overlay's next row plays before this step's reading, on the
        // LM's threads (a device session may have none).
        let pool = pool.or_else(|| lm.pool());
        self.play_overlay(k, pool, out)?;
        self.read(lm)?;
        if self.last.is_some_and(|l| k + 1 >= l) {
            // `converse` breaks here (`if s.seq.k >= last`), before
            // `start_readings`: the row is heard, nothing is decided.
            return Ok(());
        }
        let (p_start, p_audio) = self.start_readings();
        // `p > start_over`: the reference's `started = p > start_over` (the
        // model card's `>=` is wrong).
        let mut started = p_start > self.opt.start_over;
        let (mut p_bc, mut head_p, mut head_rows) = (p_audio, None, 0);
        let mut bc;
        if let Some(head) = &self.head {
            let (reset, rms_min) = (head.params.quiet_reset_tokens, head.params.rms_min);
            if reset > 0 && rms_min > 0.0 && !self.rms.is_empty() {
                // Stage E: an unanswered pause drops what was heard before it.
                self.quiet_run = if self.rms.back().is_some_and(|&r| r < rms_min) { self.quiet_run + 1 } else { 0 };
                if self.quiet_run >= reset {
                    self.ear_feats.clear();
                    self.quiet_run = 0;
                }
            }
            let mut p = head.probability(&self.ear_feats);
            head_p = Some(p);
            head_rows = self.ear_feats.len();
            if rms_min > 0.0 && !self.rms.is_empty() {
                let recent = self.rms.range(self.rms.len().saturating_sub(head.params.rms_window.max(1))..);
                if recent.fold(f32::NEG_INFINITY, |m, &v| m.max(v)) < rms_min {
                    p = 0.0;
                }
            }
            // The reference reads `s.seq.k`, which its `listen` has already
            // stepped past this row, so it is this step's k + 1.
            let resting = self.overlay.is_some() || self.last_own.is_some_and(|l| (k + 1).saturating_sub(l) <= self.opt.bc_refractory);
            p_bc = p;
            // `p_bc > line` strict: `conversation.py`'s `p_bc > bc_head.line`.
            bc = self.opt.backchannels && !started && !resting && p > head.line();
        } else {
            // `p_bc > bc_over` strict, and when both fire the larger reading wins (`p >= p_bc`).
            bc = self.opt.backchannels && self.opt.bc_over.is_some_and(|over| p_audio > over);
            if started && bc {
                started = p_start >= p_audio;
                bc = p_audio > p_start;
            }
        }
        if started {
            self.cancel_overlay(k, out);
            self.open_reply(out)?;
        } else if bc {
            let isolate = self.head.as_ref().is_some_and(|h| h.params.isolate_kv);
            if isolate && !self.tables.clips.is_empty() {
                // `self.k` is the frame after this listening row (`put_silence`
                // has stepped); the reference opens on `s.seq.k` too.
                self.start_overlay(self.k, out);
            } else {
                self.open_backchannel(out)?;
                if !self.tables.clips.is_empty() {
                    // The start is the model's, the sound is the clip's: its
                    // rows and an end frame are forced at the next own frames.
                    let clip = self.tables.clips[self.played % self.tables.clips.len()].clone();
                    self.played += 1;
                    self.forced.extend(clip);
                    self.forced.push_back(vec![self.depth().eos_code(); self.depth().codebooks]);
                    self.clip_turn = true;
                }
            }
        }
        out.listening = Some(ListenOut { frame: k, p_start, p_audio_start: p_audio, p_bc, head_p, head_rows, started, backchannel: bc });
        Ok(())
    }

    /// The overlay's next row: decode it on its own stream at `bc_gain`, or
    /// close it on the end row. `last_own` moves to every row played.
    fn play_overlay(&mut self, k: usize, pool: Option<&ThreadPool>, out: &mut StepOut) -> Result<(), String> {
        let Some(mut o) = self.overlay.take() else { return Ok(()) };
        let Some(row) = o.remaining.pop_front() else {
            self.overlay = Some(o);
            return Ok(());
        };
        self.last_own = Some(k);
        let ended = row.contains(&self.depth().eos_code());
        let mut audio = Vec::new();
        if let Some(stream) = o.stream.as_mut() {
            let media = Arc::clone(&self.audio);
            let codec = &speech_of(&media).1;
            audio = if ended { codec.finish(stream) } else { codec.decode_next(stream, &row, pool) };
        }
        out.audio.extend(audio.iter().map(|v| v * self.opt.bc_gain));
        if ended {
            if !o.codes.is_empty() {
                out.events.push(Event::TurnEnd { start: o.start, end: Some(k), backchannel: true, by_itself: false, r: f32::NAN });
            }
        } else {
            o.codes.push(row);
            self.overlay = Some(o);
        }
        Ok(())
    }

    /// A reply opens: the overlay's played rows stay as a backchannel and its
    /// stream is dropped (the reference abandons it without a flush).
    fn cancel_overlay(&mut self, k: usize, out: &mut StepOut) {
        if let Some(o) = self.overlay.take()
            && !o.codes.is_empty()
        {
            out.events.push(Event::TurnEnd { start: o.start, end: Some(k), backchannel: true, by_itself: false, r: f32::NAN });
        }
    }

    /// Start a KV-isolated backchannel: the next clip (`played % n`) and an
    /// end row on a second codec stream; the LM keeps listening.
    fn start_overlay(&mut self, k: usize, out: &mut StepOut) {
        let clip = self.tables.clips[self.played % self.tables.clips.len()].clone();
        self.played += 1;
        let mut remaining: VecDeque<Vec<usize>> = clip.into_iter().collect();
        remaining.push_back(vec![self.depth().eos_code(); self.depth().codebooks]);
        let stream = Some(self.codec().stream());
        self.overlay = Some(Overlay { start: k, codes: Vec::new(), remaining, stream });
        out.events.push(Event::TurnStart { frame: k, backchannel: true });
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
    fn text_slot(&mut self, lm: &mut dyn SpeechLm, out: &mut StepOut) -> Result<(), String> {
        self.read(lm)?;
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
        if let Some(head) = &self.head {
            self.ear_feats.push_back(head.features(ear_row));
            if self.ear_feats.len() > EAR_KEEP {
                self.ear_feats.pop_front();
            }
        }
        self.user_due = false;
        Ok(j)
    }

    fn put_silence(&mut self, codes: &[usize]) -> Result<(), String> {
        if self.next_slot() != Slot::Silence {
            return Err(format!("duplex: a quiet frame where the layout has {:?}", self.next_slot()));
        }
        if codes.contains(&self.depth().eos_code()) {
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
            self.decode_due(None);
            let voice = self.voice.take();
            let gain = self.turn_gain();
            let media = Arc::clone(&self.audio);
            let codec = &speech_of(&media).1;
            if let Some(mut stream) = voice {
                out.audio.extend(codec.finish(&mut stream).iter().map(|v| v * gain));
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
        if codes.contains(&self.depth().eos_code()) {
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
        self.clip_turn = false;
        self.forced.clear();
    }

    /// A frame's codes from the LM's hidden state `h`: the first pass (`pass(Some(h), ..)`, every codebook
    /// masked) gives the stop score `r`; at `r >= end_over` the frame is all 2016, otherwise MaskGIT's later
    /// passes (`pass(None, ..)`) with 2016 suppressed. `(codes, r, ended)`.
    fn draw(&mut self, depth: &DepthDecoder, h: &[f32], pass: &mut FramePass<'_>) -> Result<(Vec<usize>, f32, bool), String> {
        let (eos, nc) = (depth.eos_code(), depth.codebooks);
        let all: Vec<usize> = (0..nc).collect();
        let mut first = pass(Some(h), &vec![0; nc], &vec![true; nc], &all)?;
        let r = depth.stop_score(&first);
        // `r >= bar`: the reference's `decide.fires` (non-strict).
        let ended = r >= self.opt.end_over;
        let mut codes = vec![eos; nc];
        if !ended {
            #[cfg(test)]
            let order = self.orders.pop_front().unwrap_or_else(|| random_order(nc, &mut self.rng));
            #[cfg(not(test))]
            let order = random_order(nc, &mut self.rng);
            let samplers = &mut self.samplers;
            let mut pick = |c: usize, l: &mut [f32]| samplers[c].pick_suppressed(l, &[eos]);
            let mut later = |codes: &[usize], masked: &[bool], heads: &[usize]| pass(None, codes, masked, heads);
            codes = depth.frame_by(&order, Some(first.as_mut_slice()), &mut later, &mut pick)?;
            for (s, &c) in self.samplers.iter_mut().zip(&codes) {
                s.accept(c);
            }
        }
        Ok((codes, r, ended))
    }

    /// One own frame: the first pass gives `r`; at `r >= end_over` the frame
    /// is all 2016 (no draw, not decoded), otherwise MaskGIT with 2016
    /// suppressed and the codec streams it. A forced clip row takes the
    /// frame instead (`Session.forced_frame`): no LM read, no draw, no speech
    /// history; its rows wait for the next read.
    fn own(&mut self, lm: &mut dyn SpeechLm, pool: Option<&ThreadPool>, out: &mut StepOut) -> Result<(), String> {
        let k = self.k;
        let forced = self.forced.pop_front();
        if forced.is_none() {
            self.read(lm)?;
        }
        let eos = self.depth().eos_code();
        let (codes, r, ended, forced) = if let Some(codes) = forced {
            let ended = codes.contains(&eos);
            (codes, f32::NAN, ended, true)
        } else {
            let h: Vec<f32> = lm.hidden().to_vec();
            let media = Arc::clone(&self.audio);
            let depth = &speech_of(&media).0;
            #[allow(unused_mut)]
            let mut drawn = None;
            // The depth decoder on the LM's GPU where it has one; otherwise on the LM's threads.
            #[cfg(feature = "vulkan")]
            if let Some((g, d)) = lm.depth_gpu(depth) {
                let (nc, cs) = (depth.codebooks, depth.codebook_size);
                let mut pass = |h: Option<&[f32]>, codes: &[usize], masked: &[bool], heads: &[usize]| {
                    let mut l = vec![0f32; nc * cs];
                    d.pass(g, depth, h, codes, masked, heads, &mut l)?;
                    Ok(l)
                };
                drawn = Some(self.draw(depth, &h, &mut pass)?);
            }
            let (codes, r, ended) = match drawn {
                Some(d) => d,
                None => {
                    let pool = pool.or_else(|| lm.pool());
                    let mut projected = Vec::new();
                    let mut pass = |h: Option<&[f32]>, codes: &[usize], masked: &[bool], heads: &[usize]| {
                        if let Some(h) = h {
                            projected = depth.project(h, pool);
                        }
                        Ok(depth.logits_of(&projected, codes, masked, heads, pool))
                    };
                    self.draw(depth, &h, &mut pass)?
                }
            };
            (codes, r, ended, false)
        };
        // The codec runs on the LM's threads; a tick late beside the next LM
        // call where that overlaps. A frame not yet decoded goes first.
        let pool = pool.or_else(|| lm.pool());
        self.decode_due(pool);
        let late = self.opt.late_codec && lm.overlaps() && !ended;
        self.put_own(&codes, out)?;
        self.last_own = Some(k);
        let gain = self.turn_gain();
        let media = Arc::clone(&self.audio);
        let codec = &speech_of(&media).1;
        let stream = self.voice.get_or_insert_with(|| codec.stream());
        if late {
            self.held = Some(Held { codes: codes.clone(), gain });
        } else {
            let samples = if ended { codec.finish(stream) } else { codec.decode_next(stream, &codes, pool) };
            if ended {
                self.voice = None;
            }
            out.audio.extend(samples.iter().map(|&s| s * gain));
        }
        out.frame = Some(FrameOut { k, codes, r, ended });
        if ended {
            // A forced end frame closes the clip's turn at its frame, as
            // `converse` does (`close(step.frame, None)`): no stop reading.
            self.close_turn(Some(k), !forced, r, out);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- the bench

/// The bench's speaking frame: the stop score and MaskGIT's codes, on the LM's GPU where it has one (as
/// [`Duplex::draw`]), otherwise on its threads.
#[cfg(feature = "internals")]
fn bench_frame(
    lm: &mut dyn SpeechLm,
    dd: &DepthDecoder,
    h: &[f32],
    order: &[usize],
    pick: &mut dyn FnMut(usize, &mut [f32]) -> usize,
) -> Result<(f32, Vec<usize>), String> {
    #[cfg(feature = "vulkan")]
    if let Some((g, d)) = lm.depth_gpu(dd) {
        let (nc, cs) = (dd.codebooks, dd.codebook_size);
        let all: Vec<usize> = (0..nc).collect();
        let mut first = vec![0f32; nc * cs];
        d.pass(g, dd, Some(h), &vec![0; nc], &vec![true; nc], &all, &mut first)?;
        let r = dd.stop_score(&first);
        let mut pass = |codes: &[usize], masked: &[bool], heads: &[usize]| {
            let mut l = vec![0f32; nc * cs];
            d.pass(g, dd, None, codes, masked, heads, &mut l)?;
            Ok(l)
        };
        return Ok((r, dd.frame_by(order, Some(&mut first), &mut pass, pick)?));
    }
    let pool = lm.pool();
    let projected = dd.project(h, pool);
    let mut first = dd.stop_logits(&projected, pool);
    let r = dd.stop_score(&first);
    Ok((r, dd.frame(&projected, order, Some(&mut first), pick, pool)))
}

/// One part's cost in [`bench`] (D6's 80 ms budget): nanoseconds, from a
/// sorted sample of `runs`.
#[cfg(feature = "internals")]
#[derive(Debug, Clone, Copy)]
pub struct BenchPart {
    /// The KV positions the measurement ran at.
    pub depth: usize,
    pub part: &'static str,
    pub runs: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    /// Paced ticks only: those whose work took longer than 80 ms.
    pub late: usize,
}

/// What [`bench`] measures and how.
#[cfg(feature = "internals")]
pub struct BenchSetup {
    /// The KV depths, each in a fresh session.
    pub depths: Vec<usize>,
    /// Timed runs per part.
    pub runs: usize,
    /// The LM's cores.
    pub cores: Option<Vec<usize>>,
    /// The KV cache's element format.
    pub kv: crate::model::kvcache::KvCache,
    /// A pause after each depth's fill, before its timed parts (the fill
    /// heats the phone).
    pub rest: std::time::Duration,
    /// After the timed parts, this long on the real clock: one tick every
    /// 80 ms, each the audio encoder and a listening step (and with
    /// `paced_speaking` a speaking frame's depth decoder and codec too),
    /// then idle until the next tick, as a conversation runs. Zero: none.
    /// Its average power, not the parts' times, is what heats the phone.
    pub paced: std::time::Duration,
    /// Each paced tick also speaks (the worst case: an answer that never ends).
    pub paced_speaking: bool,
    /// The LM on the DSP (`Some((dir, threads))`: the DSP library's
    /// directory and its threads); the depth decoder and the codec stay on
    /// the CPU over `cores`. `None`: the LM on the CPU.
    pub dsp: Option<(std::path::PathBuf, u32)>,
    /// The LM on the GPU (Vulkan; the depth decoder and the codec on the
    /// CPU over `cores`), instead of the CPU. Not with `dsp`.
    pub gpu: bool,
    /// A paced tick runs the ear on its own thread while the LM steps,
    /// instead of before it (the row it feeds the LM is the one before, as
    /// a live loop's `u(k − 1)`).
    pub overlap_ear: bool,
    /// The paced ticks leave out the ear (`Some(false)`: the LM alone) or the
    /// LM (`Some(true)`: the ear alone), to split the tick's power. `None`:
    /// both.
    pub paced_only_ear: Option<bool>,
    /// A paced speaking tick's codec runs a tick late, beside the next
    /// tick's LM call ([`DuplexOptions::late_codec`]), where the LM steps
    /// off the CPU.
    pub late_codec: bool,
}

/// The duplex LM on the DSP (LFM3 on Gemma's DSP path): one step's rows as
/// one HMX pass, as the CPU's batched pass; the depth decoder and the
/// codec on `pool`.
#[cfg(all(feature = "internals", feature = "hexagon"))]
pub(crate) struct DspDuplexLm {
    pub(crate) s: crate::session::DspSession,
    pub(crate) pool: Option<ThreadPool>,
}

#[cfg(all(feature = "internals", feature = "hexagon"))]
impl SpeechLm for DspDuplexLm {
    fn step(&mut self, token: usize, pos: usize) -> Result<&[f32], String> {
        let s = &mut self.s;
        s.model.forward(&s.dsp, token, pos)
    }

    fn step_embed(&mut self, row: &[f32], pos: usize) -> Result<&[f32], String> {
        let s = &mut self.s;
        s.model.forward_embed(&s.dsp, row, pos)
    }

    fn hidden(&self) -> &[f32] {
        self.s.model.hidden().expect("LFM3 runs on Gemma's DSP path")
    }

    fn pool(&self) -> Option<&ThreadPool> {
        self.pool.as_ref()
    }

    fn step_inputs(&mut self, inputs: &[Input<'_>], pos: usize) -> Result<&[f32], String> {
        dsp_step_inputs(&mut self.s, inputs, pos)
    }
}

/// The duplex LM on the GPU (LFM3 on the per-layer path): a step's few rows
/// in one few-row pass (each matrix read once, recorded once, one
/// submission); with `AETHER_GPU_ROWS=steps` as one decode step each, with
/// `batch` as one prompt pass (recorded per call, one submission per layer);
/// a prompt's rows as prompt passes. The depth decoder and the codec on
/// `pool`.
#[cfg(all(feature = "internals", feature = "vulkan"))]
pub(crate) struct GpuDuplexLm {
    pub(crate) s: crate::session::GpuSession,
    pub(crate) pool: Option<ThreadPool>,
    /// `AETHER_GPU_ROWS`: "few" (the default), "steps" or "batch".
    pub(crate) rows: GpuRows,
}

/// How [`gpu_step_inputs`] runs a step's few rows.
#[cfg(feature = "vulkan")]
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum GpuRows {
    Few,
    Steps,
    Batch,
}

#[cfg(all(feature = "internals", feature = "vulkan"))]
impl SpeechLm for GpuDuplexLm {
    fn step(&mut self, token: usize, pos: usize) -> Result<&[f32], String> {
        let s = &mut self.s;
        s.model.forward(&s.gpu, token, pos)
    }

    fn step_embed(&mut self, row: &[f32], pos: usize) -> Result<&[f32], String> {
        let s = &mut self.s;
        s.model.forward_embed(&s.gpu, row, pos)
    }

    fn hidden(&self) -> &[f32] {
        self.s.model.hidden().expect("LFM3 runs on the per-layer GPU path")
    }

    fn pool(&self) -> Option<&ThreadPool> {
        self.pool.as_ref()
    }

    fn depth_gpu(&mut self, dd: &DepthDecoder) -> Option<(&crate::kernels::vulkan::Gpu, &mut crate::model::lfm3_audio::gpu::DepthGpu)> {
        self.s.depth_gpu(dd)
    }

    fn step_inputs(&mut self, inputs: &[Input<'_>], pos: usize) -> Result<&[f32], String> {
        gpu_step_inputs(&mut self.s, inputs, pos, self.rows)
    }

    fn overlaps(&self) -> bool {
        true
    }

    fn step_inputs_beside(&mut self, inputs: &[Input<'_>], pos: usize, beside: &mut (dyn FnMut(Option<&ThreadPool>) + Send)) -> Result<&[f32], String> {
        let (s, rows) = (&mut self.s, self.rows);
        crate::model::lfm3_audio::step_beside(self.pool.as_ref(), beside, move || gpu_step_inputs(s, inputs, pos, rows))
    }
}

/// A duplex step's rows on the GPU (LFM3's per-layer path): 2 to
/// `FEW_ROWS` rows in one few-row pass (each matrix read once), as the
/// CPU's batched pass ([`GpuRows::Few`]); one decode step a row
/// ([`GpuRows::Steps`]); more (the prompt), or with [`GpuRows::Batch`], prompt
/// passes of at most `batch` rows. The logits after the last row, whose
/// hidden state the model keeps.
#[cfg(feature = "vulkan")]
pub(crate) fn gpu_step_inputs<'s>(s: &'s mut crate::session::GpuSession, inputs: &[Input<'_>], pos: usize, rows: GpuRows) -> Result<&'s [f32], String> {
    let n = inputs.len();
    // The rows' tokens, and the given rows by position (the first at `at`).
    fn gather<'a>(part: &[Input<'a>], at: usize) -> (Vec<usize>, Vec<(usize, &'a [f32])>) {
        let mut tokens = vec![0usize; part.len()];
        let mut embeds = Vec::new();
        for (i, input) in part.iter().enumerate() {
            match input {
                Input::Token(t) => tokens[i] = *t,
                Input::Embed(row) => embeds.push((at + i, *row)),
            }
        }
        (tokens, embeds)
    }
    if n > 1 && n <= s.model.few_rows() && rows == GpuRows::Few {
        let (tokens, embeds) = gather(inputs, pos);
        return s.model.forward_few_with(&s.gpu, &tokens, pos, &embeds);
    }
    if n <= 8 && rows != GpuRows::Batch {
        // Row by row, each a recorded decode step.
        let last = n - 1;
        for (i, input) in inputs.iter().enumerate().take(last) {
            match input {
                Input::Token(t) => s.model.forward(&s.gpu, *t, pos + i)?,
                Input::Embed(row) => s.model.forward_embed(&s.gpu, row, pos + i)?,
            };
        }
        return match inputs[last] {
            Input::Token(t) => s.model.forward(&s.gpu, t, pos + last),
            Input::Embed(row) => s.model.forward_embed(&s.gpu, row, pos + last),
        };
    }
    // Prompt passes of at most `batch` rows; the last one's logits and
    // hidden state are the step's.
    let batch = s.model.batch();
    let last = (n - 1) / batch * batch;
    for at in (0..last).step_by(batch) {
        let (tokens, embeds) = gather(&inputs[at..at + batch], pos + at);
        s.model.forward_batch_with(&s.gpu, &tokens, pos + at, &embeds)?;
    }
    let (tokens, embeds) = gather(&inputs[last..], pos + last);
    s.model.forward_batch_with(&s.gpu, &tokens, pos + last, &embeds)
}
/// A duplex step's rows on the DSP, as the CPU's batched pass: a step's few
/// rows in one decode pass (HVX, the weights streamed once); more (the
/// prompt) as a prefill on HMX, which re-tiles every matrix per pass (258 ms
/// for two rows on the phone, against a step's budget of 80).
#[cfg(feature = "hexagon")]
pub(crate) fn dsp_step_inputs<'s>(s: &'s mut crate::session::DspSession, inputs: &[Input<'_>], pos: usize) -> Result<&'s [f32], String> {
    let mut tokens = vec![0usize; inputs.len()];
    let mut embeds: Vec<(usize, &[f32])> = Vec::new();
    for (i, input) in inputs.iter().enumerate() {
        match input {
            Input::Token(t) => tokens[i] = *t,
            Input::Embed(row) => embeds.push((pos + i, row)),
        }
    }
    if inputs.len() <= crate::kernels::hexagon::MAX_FEW {
        s.model.rows_with(&s.dsp, &tokens, pos, &embeds)
    } else {
        s.model.prefill_with(&s.dsp, &tokens, pos, &embeds)
    }
}

/// Times the parts of a duplex step at several KV depths, for
/// `aether duplex --bench` (`plans/lfm3-duplex.md`, D6): the front end, a
/// listening step (the LM over its two rows and the ear head), the depth
/// decoder's three passes, and a codec frame.
///
/// Each depth gets a fresh engine at that depth (silence steps to fill the
/// KV, untimed), then `runs` samples of each part. The engine's
/// `start_over` is put out of reach so every step is a listening step and
/// every frame of the sample is comparable. `on_phase(depth, phase)` is
/// called at "filled" and "rested" (around the rest), "listen" and
/// "listened" (around the timed listening steps), and "paced" and
/// "paced-done" (around the paced run), so a profiler or a power meter can
/// be pointed at them. The paced run's ticks are a part of their own (its
/// `late`: ticks whose work took longer than 80 ms).
#[cfg(feature = "internals")]
pub fn bench(
    lm: &std::path::Path,
    mm: &std::path::Path,
    sidecar: &std::path::Path,
    setup: &BenchSetup,
    on_phase: &mut dyn FnMut(usize, &str),
) -> io::Result<Vec<BenchPart>> {
    use std::time::Instant;
    let (depths, runs, cores) = (setup.depths.as_slice(), setup.runs, setup.cores.as_deref());

    let g = crate::format::gguf::Gguf::open(mm)?;
    let audio = Arc::new(Lfm3Audio::load(&g)?);
    let (opt, mut tables) = load_sidecar(sidecar)?;
    if tables.prompt.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "the sidecar has no prompt"));
    }
    let head = match tables.head.take() {
        Some(params) => {
            let path = sidecar.parent().unwrap_or_else(|| std::path::Path::new(".")).join("earhead.safetensors");
            Some(Head::load(&path, params)?)
        }
        None => None,
    };
    let prompt = std::mem::take(&mut tables.prompt);
    // A bench conversation listens only: nothing to murmur, no answer.
    let opt = DuplexOptions { backchannels: false, start_over: 2.0, ..opt };
    let (depth_dec, codec) = speech_of(&audio);
    let (codebooks, eos) = (depth_dec.codebooks, depth_dec.eos_code());
    let mut parts = Vec::new();
    let summarize = |depth: usize, part: &'static str, mut d: Vec<std::time::Duration>, parts: &mut Vec<BenchPart>| {
        d.sort_unstable();
        let at = |q: f64| d[((d.len() - 1) as f64 * q).round() as usize].as_secs_f64() * 1e3;
        parts.push(BenchPart { depth, part, runs: d.len(), p50_ms: at(0.5), p95_ms: at(0.95), max_ms: d[d.len() - 1].as_secs_f64() * 1e3, late: 0 });
    };
    for &depth in depths {
        let ticks = (setup.paced.as_secs_f64() / 0.08).ceil() as usize;
        let context = depth + 3 * runs + 2 * ticks + 4096;
        let mut cpu_s;
        #[cfg(feature = "hexagon")]
        let mut dsp_s;
        #[cfg(feature = "vulkan")]
        let mut gpu_s;
        let (model, text): (&mut dyn SpeechLm, Arc<crate::session::Text>) = match &setup.dsp {
            #[cfg(feature = "vulkan")]
            None if setup.gpu => {
                // The KV cache in f16 with `-ctk f16`, as on the CPU.
                use crate::model::kvcache::KvCache;
                if !matches!(setup.kv, KvCache::F32 | KvCache::F16) {
                    return Err(io::Error::new(io::ErrorKind::Unsupported, "the GPU's KV cache is f32 or f16"));
                }
                let kv_f16 = Some(setup.kv == KvCache::F16);
                let s = crate::session::GpuSession::open_with(lm, context, crate::model::gpu::Options { kv_f16, ..Default::default() })?;
                if s.model.hidden().is_none() {
                    return Err(io::Error::new(io::ErrorKind::Unsupported, "the duplex LM on the GPU needs the per-layer path (LFM3)"));
                }
                let all: Vec<usize>;
                let cores = match cores {
                    Some(c) => c,
                    None => {
                        all = crate::sys::affinity::online_cpus()?;
                        &all
                    }
                };
                let text = Arc::clone(&s.text);
                let rows = match std::env::var("AETHER_GPU_ROWS").as_deref() {
                    Ok("steps") => GpuRows::Steps,
                    Ok("batch") => GpuRows::Batch,
                    _ => GpuRows::Few,
                };
                gpu_s = GpuDuplexLm { s, pool: Some(ThreadPool::new(cores)?), rows };
                (&mut gpu_s, text)
            }
            #[cfg(not(feature = "vulkan"))]
            None if setup.gpu => return Err(io::Error::new(io::ErrorKind::Unsupported, "the LM on the GPU needs the `vulkan` feature")),
            None => {
                cpu_s = crate::session::Session::open(lm, None, context, crate::weight::Format::F32, cores)?;
                cpu_s.model.set_kv_type(setup.kv);
                let text = Arc::clone(&cpu_s.text);
                (&mut cpu_s.model, text)
            }
            #[cfg(feature = "hexagon")]
            Some((dir, threads)) => {
                let s = crate::session::DspSession::open(lm, context, dir, *threads)?;
                let all: Vec<usize>;
                let cores = match cores {
                    Some(c) => c,
                    None => {
                        all = crate::sys::affinity::online_cpus()?;
                        &all
                    }
                };
                let text = Arc::clone(&s.text);
                dsp_s = DspDuplexLm { s, pool: Some(ThreadPool::new(cores)?) };
                (&mut dsp_s, text)
            }
            #[cfg(not(feature = "hexagon"))]
            Some(_) => return Err(io::Error::new(io::ErrorKind::Unsupported, "the LM on the DSP needs the `hexagon` feature")),
        };
        let ids = SpeechIds::find(&|t| text.token_id(t)).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let mut engine = Duplex::new(Arc::clone(&audio), ids, opt.clone(), tables.clone(), head.clone(), &prompt, context);
        let mut ear = audio.encoder.ear_stream();
        let chunk = vec![0f32; 1280];
        let (mut rows, mut rms) = (Vec::new(), Vec::new());
        let feed = |ear: &mut crate::model::lfm3_audio::EarStream, rows: &mut Vec<Vec<f32>>, rms: &mut Vec<f32>| {
            ear.push(&audio.mel, &audio.encoder, &chunk, None, &mut |_, row, r| {
                rows.push(row.to_vec());
                rms.push(r);
            });
        };
        // Fill the KV to `depth` with silence steps (untimed).
        while engine.frame() < depth / 2 + 1 {
            while rows.is_empty() {
                feed(&mut ear, &mut rows, &mut rms);
            }
            let (row, r) = (rows.remove(0), rms.remove(0));
            engine.step(model, &row, r, None).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        }
        // One more row for the timed listening steps.
        while rows.is_empty() {
            feed(&mut ear, &mut rows, &mut rms);
        }
        let row = rows.remove(0);
        // The fill heats the phone: let it cool before anything is timed.
        on_phase(depth, "filled");
        std::thread::sleep(setup.rest);
        on_phase(depth, "rested");

        let mut d = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t0 = Instant::now();
            ear.push(&audio.mel, &audio.encoder, &chunk, None, &mut |_, _, _| {});
            d.push(t0.elapsed());
        }
        // The ear's own pushes above do not feed the engine; its row stream
        // is separate and only timed.
        summarize(depth, "ear (mel + encode)", d, &mut parts);

        on_phase(depth, "listen");
        let mut d = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t0 = Instant::now();
            let out = engine.step(model, &row, 0.02, None).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            std::hint::black_box(&out);
            d.push(t0.elapsed());
        }
        summarize(depth, "listen step (LM 2 rows + head)", d, &mut parts);
        on_phase(depth, "listened");

        let mut d = Vec::with_capacity(runs);
        if let Some(head) = &head {
            // Rows the voiced gate opens on (its sign flips the channel), so
            // the net runs rather than the gate's early return.
            let deque: VecDeque<Vec<f32>> = (0..HEAD_FIELD)
                .map(|_| {
                    let mut f = vec![0f32; HEAD_CHANNELS];
                    f[0] = 20.0 * head.params.pc0_speech_sign;
                    f
                })
                .collect();
            for _ in 0..runs {
                let t0 = Instant::now();
                std::hint::black_box(head.probability(&deque));
                d.push(t0.elapsed());
            }
            summarize(depth, "ear head (1 row + 61)", d, &mut parts);
        }

        // The speaking frame's parts, on the hidden state just read.
        let h: Vec<f32> = model.hidden().to_vec();
        let mut samplers: Vec<Sampler> = (0..codebooks).map(|c| Sampler::unchecked(1.0, 1.0, 1, 7 + c as u64)).collect();
        let mut rng = 7u64;
        let mut d = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t0 = Instant::now();
            let order = random_order(codebooks, &mut rng);
            let mut pick = |c: usize, l: &mut [f32]| samplers[c].pick_suppressed(l, &[eos]);
            std::hint::black_box(bench_frame(model, depth_dec, &h, &order, &mut pick).map_err(io::Error::other)?);
            d.push(t0.elapsed());
        }
        summarize(depth, "r + 2 MaskGIT passes + sampling", d, &mut parts);

        let pool = model.pool();
        let mut d = Vec::with_capacity(runs);
        let mut stream = codec.stream();
        let codes = tables.silence[0].clone();
        for _ in 0..runs {
            let t0 = Instant::now();
            std::hint::black_box(codec.decode_next(&mut stream, &codes, pool));
            d.push(t0.elapsed());
        }
        summarize(depth, "codec (1 frame)", d, &mut parts);

        if ticks > 0 {
            on_phase(depth, "paced");
            let tick = std::time::Duration::from_millis(80);
            let (start, mut d) = (Instant::now(), Vec::with_capacity(ticks));
            // A paced tick's own parts (ear, step, depth decoder, codec), in
            // the default order: what a tick costs beyond the parts timed alone.
            let mut split: [Vec<std::time::Duration>; 4] = Default::default();
            for i in 0..ticks {
                let t0 = Instant::now();
                let out = if let Some(only_ear) = setup.paced_only_ear {
                    if only_ear {
                        ear.push(&audio.mel, &audio.encoder, &chunk, None, &mut |_, _, _| {});
                        None
                    } else {
                        Some(engine.step(model, &row, 0.02, None))
                    }
                    .transpose()
                    .map(|o| o.unwrap_or_default())
                } else if setup.overlap_ear {
                    let (ear, enc, chunk) = (&mut ear, &audio, &chunk);
                    std::thread::scope(|sc| {
                        let h = sc.spawn(move || ear.push(&enc.mel, &enc.encoder, chunk, None, &mut |_, _, _| {}));
                        let out = engine.step(&mut *model, &row, 0.02, None);
                        h.join().expect("the ear's thread");
                        out
                    })
                } else {
                    ear.push(&audio.mel, &audio.encoder, &chunk, None, &mut |_, _, _| {});
                    split[0].push(t0.elapsed());
                    let t1 = Instant::now();
                    let out = engine.step(model, &row, 0.02, None);
                    split[1].push(t1.elapsed());
                    out
                }
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
                std::hint::black_box(&out);
                if setup.paced_speaking {
                    let t2 = Instant::now();
                    let h: Vec<f32> = model.hidden().to_vec();
                    let order = random_order(codebooks, &mut rng);
                    let mut pick = |c: usize, l: &mut [f32]| samplers[c].pick_suppressed(l, &[eos]);
                    std::hint::black_box(bench_frame(model, depth_dec, &h, &order, &mut pick).map_err(io::Error::other)?);
                    split[2].push(t2.elapsed());
                    if setup.late_codec && model.overlaps() {
                        engine.hold(&codes);
                    } else {
                        let t3 = Instant::now();
                        let pool = model.pool();
                        std::hint::black_box(codec.decode_next(&mut stream, &codes, pool));
                        split[3].push(t3.elapsed());
                    }
                }
                d.push(t0.elapsed());
                // The next tick is on the clock, not after this one's work: a
                // late tick leaves less idle time, as the live loop does.
                if let Some(wait) = (start + tick * (i as u32 + 1)).checked_duration_since(Instant::now()) {
                    std::thread::sleep(wait);
                }
            }
            on_phase(depth, "paced-done");
            let late = d.iter().filter(|&&t| t > tick).count();
            let what = match (setup.paced_only_ear, setup.paced_speaking) {
                (Some(true), _) => "paced tick (ear only)",
                (Some(false), _) => "paced tick (listen only)",
                (None, true) => "paced tick (ear + listen + speak)",
                (None, false) => "paced tick (ear + listen)",
            };
            summarize(depth, what, d, &mut parts);
            parts.last_mut().expect("just pushed").late = late;
            let names = ["paced: ear", "paced: listen step", "paced: r + passes + sampling", "paced: codec"];
            for (name, v) in names.into_iter().zip(split) {
                if !v.is_empty() {
                    summarize(depth, name, v, &mut parts);
                }
            }
        }
    }
    Ok(parts)
}

fn opt_seed(o: &DuplexOptions) -> u64 {
    // A zero seed would leave the xorshift at 0; the reference seeds torch with
    // the plain number, so keep it and only avoid the fixed point.
    if o.seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { o.seed }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::gguf::Gguf;
    use crate::format::safetensors::SafeTensors;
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
                    let first = depth.stop_logits(&depth.project(&h, None), None);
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
        margins: Vec<(usize, f32)>,
        steps: Vec<(usize, StepOut)>,
    }

    /// The head from the sidecar's weights, with an optional test-only line.
    fn head_from(side: &Path, line: Option<f32>) -> Option<Head> {
        let (_, mut tables) = load_sidecar(side).ok()?;
        let mut params = tables.head.take()?;
        if let Some(l) = line {
            params.line = l;
        }
        Some(Head::load(&host_golden("lfm3-duplex/gguf/earhead.safetensors")?, params).unwrap())
    }

    #[allow(clippy::too_many_arguments)]
    /// `offline_end`: tell the engine where the audio ends (the offline
    /// reference's `last`), so the last listening step is heard but not read.
    fn run_clip(
        lm: &Path,
        mm: &Path,
        clip: &str,
        opt: DuplexOptions,
        tables: DuplexTables,
        head: Option<Head>,
        orders: Vec<Vec<usize>>,
        offline_end: bool,
    ) -> Option<Run> {
        let st = SafeTensors::open(golden(&format!("lfm3-duplex/champion/{clip}.safetensors"))?).unwrap();
        let prompt = ints(&st, "prompt");
        assert_eq!(tables.prompt, prompt, "{clip}: the sidecar's prompt is the reference's");
        let cores: Vec<usize> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect();
        let mut s = crate::session::Session::open(lm, None, 4096, Format::F32, Some(&cores)).unwrap();
        let audio = Arc::new(Lfm3Audio::load(&Gguf::open(mm).unwrap()).unwrap());
        let ids = SpeechIds::find(&|t| s.text.token_id(t)).unwrap();
        let end_over = opt.end_over;
        let mut d = Duplex::new(Arc::clone(&audio), ids, opt, tables, head, &prompt, 4096);
        d.force_orders(orders);
        let x = wav16(&golden(&format!("lfm3-duplex/clips/{clip}.wav"))?);
        let mut ear = audio.encoder.ear_stream();
        let steps = (x.len() - 1520) / 1280 + 1;
        if offline_end {
            d.set_last(steps + 1);
        }
        let mut rows: Vec<Vec<f32>> = Vec::new();
        let mut rms: Vec<f32> = Vec::new();
        let mut pushed = 0usize;
        let mut run = Run { frames: Vec::new(), text: Vec::new(), audio: Vec::new(), events: Vec::new(), margins: Vec::new(), steps: Vec::new() };
        for k in 1..=steps {
            while rows.len() < k {
                let end = (pushed + 1280).min(x.len());
                ear.push(&audio.mel, &audio.encoder, &x[pushed..end], None, &mut |j, row, r| {
                    assert_eq!(j, rows.len(), "ear rows in order");
                    rows.push(row.to_vec());
                    rms.push(r);
                });
                pushed = end;
            }
            let out = d.step(&mut s.model, &rows[k - 1], rms[k - 1], None).unwrap();
            if let Some(f) = &out.frame {
                run.margins.push((f.k, (f.r - end_over).abs()));
                run.frames.push(f.clone());
            }
            run.text.extend(out.text.iter().map(|&t| t as usize));
            run.audio.extend_from_slice(&out.audio);
            run.events.extend(out.events.clone());
            run.steps.push((k, out));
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
        let Some(run) = run_clip(&lm, &mm, clip, opt, tables, head_from(&side, None), Vec::new(), false) else { return };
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

    // ---------------------------------------------------------------- D4

    /// D4: the ear head against the reference, from the golden's recorded
    /// rows and deque lengths: every read's raw reading (`listen.head_p`, the
    /// head's before the conversation's RMS gate).
    #[test]
    fn lfm3_duplex_head_matches_reference() {
        let Some(side) = host_golden("lfm3-duplex/gguf/duplex.json") else { return };
        let Some(head) = head_from(&side, None) else { return };
        for clip in ["q1", "long-pauses", "barge-in", "monologue"] {
            let Some(g) = golden(&format!("lfm3-duplex/champion/{clip}.safetensors")) else { return };
            let st = SafeTensors::open(&g).unwrap();
            let ear = get(&st, "ear.rows");
            let tokens = ear.len() / 2048;
            let feats: Vec<Vec<f32>> = (0..tokens).map(|j| head.features(&ear[j * 2048..(j + 1) * 2048])).collect();
            // The starts (and head readings) are one fewer than the listen
            // steps when the last step is a listen that is never read.
            let (k, n, p) = (ints(&st, "listen.k"), ints(&st, "listen.head_rows"), get(&st, "listen.head_p"));
            let mut worst = 0f32;
            for i in 0..p.len() {
                let len = n[i].min(k[i]);
                let deque: VecDeque<Vec<f32>> = feats[k[i] - len..k[i]].iter().cloned().collect();
                worst = worst.max((head.probability(&deque) - p[i]).abs());
            }
            let nonzero = p.iter().filter(|&&v| v > 0.0).count();
            // All-zero readings must be the voiced gate's doing, not a dead net.
            let params = &head.params;
            if nonzero == 0 {
                let voiced = feats.iter().filter(|f| f[0] * params.pc0_speech_sign > params.voiced_over).count();
                assert!(params.min_voiced_frames > 0 && voiced < params.min_voiced_frames, "{clip}: all readings 0 with {voiced} voiced rows");
            }
            // The head's cost per listening step: one new row's features and
            // the net over the last 61.
            let deque: VecDeque<Vec<f32>> = feats[feats.len().saturating_sub(61)..].iter().cloned().collect();
            let row = &ear[..2048];
            let t = std::time::Instant::now();
            for _ in 0..100 {
                std::hint::black_box(head.features(row));
            }
            let feats_ms = t.elapsed().as_secs_f64() * 10.0;
            let tail: Vec<&[f32]> = deque.iter().map(|v| v.as_slice()).collect();
            let t = std::time::Instant::now();
            for _ in 0..100 {
                let l = head.logits(&tail);
                std::hint::black_box(l[tail.len() - 1]);
            }
            let net_ms = t.elapsed().as_secs_f64() * 10.0;
            eprintln!(
                "{clip}: {} reads ({} nonzero), head reading off by {worst:.1e}, {:.2} ms per step ({feats_ms:.2} features + {net_ms:.2} net)",
                p.len(),
                nonzero,
                feats_ms + net_ms
            );
            assert!(worst < 1e-4, "{clip}: head reading off by {worst:.2e}");
        }
    }

    /// The overlay steps' audio of a greedy run against a golden's own
    /// streamed overlay events (`codec.kind` 1, pre-gain).
    fn overlay_audio(run: &Run, gold: &Path, gain: f32) -> (Vec<f32>, Vec<f32>) {
        let st = SafeTensors::open(gold).unwrap();
        let (kind, off, audio) = (ints(&st, "codec.kind"), ints(&st, "codec.offset"), get(&st, "codec.audio"));
        let mut want = Vec::new();
        for i in 0..kind.len() {
            if kind[i] == 1 {
                want.extend_from_slice(&audio[off[i]..off[i + 1]]);
            }
        }
        let want: Vec<f32> = want.iter().map(|v| v * gain).collect();
        let mut ours = Vec::new();
        for (_, o) in &run.steps {
            if o.listening.is_some() {
                ours.extend_from_slice(&o.audio);
            }
        }
        (ours, want)
    }

    /// D4: the KV-isolated overlay on monologue (the head at 0.35): the
    /// murmur at 5.52 s, its six-frame clip at gain 0.5, and the samples
    /// against the reference's second codec stream.
    #[test]
    fn lfm3_duplex_overlay_matches_reference() {
        let (Some(lm), Some(mm), Some(side)) = (
            host_golden("lfm3-duplex/gguf/LFM3-Duplex-2B-F32.gguf"),
            host_golden("lfm3-duplex/gguf/mmproj-LFM3-Duplex-F32.gguf"),
            host_golden("lfm3-duplex/gguf/duplex.json"),
        ) else {
            return;
        };
        let (opt, tables) = load_sidecar(&side).unwrap();
        let opt = DuplexOptions { speech_top_k: 1, ..opt };
        let Some(head) = head_from(&side, Some(0.35)) else { return };
        let Some(run) = run_clip(&lm, &mm, "monologue", opt, tables, Some(head), Vec::new(), false) else { return };
        let (_, out) = run.steps.iter().find(|(k, _)| *k == 69).expect("the murmur's listening step");
        let l = out.listening.as_ref().unwrap();
        assert!(l.backchannel && !l.started, "the murmur fires at 5.52 s: {l:?}");
        assert!((l.p_bc - 0.3846).abs() < 1e-3, "p_bc {:.4}", l.p_bc);
        let Some(gold) = golden("lfm3-duplex/bc-lowline/monologue.safetensors") else { return };
        let (ours, want) = overlay_audio(&run, &gold, 0.5);
        assert_eq!(ours.len(), want.len(), "{} overlay samples, the reference {}", ours.len(), want.len());
        let rel = rel(&ours, &want);
        let bc: Vec<_> = run.events.iter().filter(|e| matches!(e, Event::TurnEnd { backchannel: true, .. })).collect();
        eprintln!("overlay: p_bc {:.4}, {} samples at gain 0.5, rel {rel:.1e}, turn {bc:?}", l.p_bc, ours.len());
        assert!(rel < 1e-5, "the overlay audio is off by {rel:.2e}");
        assert_eq!(bc.len(), 1, "the reference records one backchannel on this clip");
        assert!(matches!(bc[0], Event::TurnEnd { start: 70, end: Some(76), .. }), "the backchannel turn 70..76");
    }

    /// D4: an answer starting while an overlay plays (`bc-overlap`: q1 with
    /// audio top-k 1, the head's line at 0, its gates off and the start bar
    /// at 0.02, which puts a murmur at the first step and the answer at the
    /// third, inside the six-frame clip). The knobs are the golden JSON's.
    #[test]
    fn lfm3_duplex_overlap_start_matches_reference() {
        let (Some(lm), Some(mm), Some(side)) = (
            host_golden("lfm3-duplex/gguf/LFM3-Duplex-2B-F32.gguf"),
            host_golden("lfm3-duplex/gguf/mmproj-LFM3-Duplex-F32.gguf"),
            host_golden("lfm3-duplex/gguf/duplex.json"),
        ) else {
            return;
        };
        let (opt, mut tables) = load_sidecar(&side).unwrap();
        // The degenerate head the golden ran with, as its JSON records it.
        let mut hp = tables.head.take().expect("a head");
        hp.line = 0.0;
        hp.min_voiced_frames = 0;
        hp.pc0_speech_sign = 0.0;
        hp.rms_min = 0.0;
        hp.quiet_reset_tokens = 0;
        let Some(w) = host_golden("lfm3-duplex/gguf/earhead.safetensors") else { return };
        let head = Head::load(&w, hp).unwrap();
        let opt = DuplexOptions { speech_top_k: 1, start_over: 0.02, ..opt };
        let Some(g) = golden("lfm3-duplex/bc-overlap/q1.safetensors") else { return };
        let st = SafeTensors::open(&g).unwrap();
        let flat = get(&st, "frame.order");
        let orders: Vec<Vec<usize>> = flat.chunks_exact(12).filter(|o| o[0] >= 0.0).map(|o| o.iter().map(|&v| v as usize).collect()).collect();
        let Some(run) = run_clip(&lm, &mm, "q1", opt, tables, Some(head), orders, false) else { return };
        // The reference's frames and text, exactly.
        let (want_k, want_codes, want_ended) = (ints(&st, "frame.k"), ints(&st, "frame.codes"), ints(&st, "frame.ended"));
        assert_eq!(run.frames.len(), want_k.len(), "{} frames, the reference {}", run.frames.len(), want_k.len());
        for (i, f) in run.frames.iter().enumerate() {
            assert_eq!(f.k, want_k[i], "frame {i}");
            assert_eq!(f.codes.as_slice(), &want_codes[i * 12..(i + 1) * 12], "frame {} codes", f.k);
            assert_eq!(f.ended, want_ended[i] != 0, "frame {} end", f.k);
        }
        assert_eq!(run.text, ints(&st, "text.token"), "text");
        // The murmur at 1, the answer at 3: the played rows stay a backchannel.
        let l1 = run.steps.iter().find(|(k, _)| *k == 1).unwrap().1.listening.as_ref().unwrap();
        assert!(l1.backchannel && !l1.started, "the murmur fires at the first step: {l1:?}");
        let l3 = run.steps.iter().find(|(k, _)| *k == 3).unwrap().1.listening.as_ref().unwrap();
        assert!(l3.started && !l3.backchannel, "the answer starts at the third: {l3:?}");
        let bc: Vec<_> = run.events.iter().filter(|e| matches!(e, Event::TurnEnd { backchannel: true, .. })).collect();
        assert_eq!(bc.len(), 1, "one murmur in the reference's log");
        assert!(matches!(bc[0], Event::TurnEnd { start: 2, end: Some(3), .. }), "the cancelled overlay's turn 2..3");
        // The two played rows' samples. The reference's replay closes the
        // stream (480 samples); a live run never does, and neither do we.
        let (ours, want) = overlay_audio(&run, &g, 0.5);
        assert_eq!(ours.len() + 480, want.len(), "{} played samples, the reference's replay {}", ours.len(), want.len());
        let rel = rel(&ours, &want[..ours.len()]);
        eprintln!("overlap: murmur at 1, answer at 3, {} played samples ({} frames' worth) to {rel:.1e}, turn {bc:?}", ours.len(), (ours.len() + 480) / 1920);
        assert!(rel < 1e-5, "the played rows are off by {rel:.2e}");
    }

    /// REVIEW B: the Q4_K_M LM's drift from the f32 run on the greedy clips
    /// (the reference's orders kept, so the sampler is not the variable).
    #[test]
    fn lfm3_duplex_greedy_q4_k_m() {
        let (Some(lm), Some(mm), Some(side)) = (
            host_golden("lfm3-duplex/gguf/LFM3-Duplex-2B-Q4_K_M.gguf"),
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
            let flat = get(&st, "frame.order");
            let orders: Vec<Vec<usize>> = flat.chunks_exact(12).filter(|o| o[0] >= 0.0).map(|o| o.iter().map(|&v| v as usize).collect()).collect();
            let Some(run) = run_clip(&lm, &mm, clip, opt.clone(), tables.clone(), head_from(&side, None), orders, false) else { return };
            let (want_k, want_codes, want_ended) = (ints(&st, "frame.k"), ints(&st, "frame.codes"), ints(&st, "frame.ended"));
            let mut common = 0;
            for i in 0..run.frames.len().min(want_k.len()) {
                if run.frames[i].k == want_k[i]
                    && run.frames[i].codes.as_slice() == &want_codes[i * 12..(i + 1) * 12]
                    && run.frames[i].ended == (want_ended[i] != 0)
                {
                    common += 1;
                } else {
                    break;
                }
            }
            let want_text = ints(&st, "text.token");
            let text_common = run.text.iter().zip(&want_text).take_while(|(a, b)| a == b).count();
            let first = run.frames.first().map(|f| f.k);
            let want_first = want_k.first().copied();
            eprintln!(
                "{clip}: Q4_K_M {} frames (f32 {}), first frame {first:?} ({want_first:?}), {common} frames and {text_common} text tokens identical from the start ({} text)",
                run.frames.len(),
                want_k.len(),
                run.text.len(),
            );
            // The table in the plan is this run: pin it so it cannot go stale.
            let want = match clip {
                "q1" => (61, Some(62), 3, 17, 17),
                "long-pauses" => (112, Some(86), 0, 3, 66),
                "barge-in" => (133, Some(48), 0, 8, 44),
                _ => (2, Some(182), 2, 6, 6),
            };
            assert_eq!(
                (run.frames.len(), first, common, text_common, run.text.len()),
                want,
                "{clip}: Q4_K_M's drift moved; the plan's table needs the new numbers"
            );
        }
    }

    /// The sidecar refuses what the engine cannot run: a head without clips
    /// (the reference raises too) and `isolate_kv = false` (not implemented).
    #[test]
    fn lfm3_duplex_sidecar_refuses_unsupported_heads() {
        let silence = r#""silence": [[1, 2]]"#;
        let clip = r#""clips": [{"id": "a", "codes": [[1, 2]]}]"#;
        let head = |kv: bool| format!(r#""earhead": {{"line": 0.5, "isolate_kv": {kv}}}"#);
        assert!(parse_sidecar(&format!("{{{silence}, {clip}, {}}}", head(true))).is_ok());
        let e = parse_sidecar(&format!("{{{silence}, {}}}", head(true))).unwrap_err();
        assert!(e.contains("clips"), "{e}");
        let e = parse_sidecar(&format!("{{{silence}, {clip}, {}}}", head(false))).unwrap_err();
        assert!(e.contains("isolate_kv"), "{e}");
        let e = parse_sidecar(&format!(r#"{{{silence}, "clips": [{{"id": "a", "codes": []}}]}}"#)).unwrap_err();
        assert!(e.contains("empty backchannel clip"), "{e}");
    }

    /// The head-less clip path against the reference (`bc-forced`: no ear
    /// head, the champion's clips, the model's own `<|audio_start|>` reading
    /// against a line of 0, audio top-k 1, the reference's MaskGIT orders; the four clips):
    /// every backchannel's frames are its clip's and an end frame, forced into
    /// the KV with no LM read and no draw (`Session.forced_frame`), and its
    /// samples are at `bc_gain`; replies are drawn as usual, at gain 1.
    #[test]
    fn lfm3_duplex_forced_clips_match_reference() {
        use crate::format::json::Json;
        let (Some(lm), Some(mm), Some(side)) = (
            host_golden("lfm3-duplex/gguf/LFM3-Duplex-2B-F32.gguf"),
            host_golden("lfm3-duplex/gguf/mmproj-LFM3-Duplex-F32.gguf"),
            host_golden("lfm3-duplex/gguf/duplex.json"),
        ) else {
            return;
        };
        for clip in ["q1", "long-pauses", "barge-in", "monologue"] {
            let (Some(gold), Some(json)) =
                (golden(&format!("lfm3-duplex/bc-forced/{clip}.safetensors")), golden(&format!("lfm3-duplex/bc-forced/{clip}.json")))
            else {
                return;
            };
            let st = SafeTensors::open(&gold).unwrap();
            let j = Json::parse(&std::fs::read_to_string(json).unwrap()).unwrap();
            let (opt, mut tables) = load_sidecar(&side).unwrap();
            tables.head = None;
            let over = j.get("bc_over").and_then(Json::as_f64).expect("the golden's bc_over") as f32;
            let opt = DuplexOptions { speech_top_k: 1, bc_over: Some(over), ..opt };
            let gain = opt.bc_gain;
            let orders: Vec<Vec<usize>> =
                get(&st, "frame.order").chunks_exact(12).filter(|o| o[0] >= 0.0).map(|o| o.iter().map(|&v| v as usize).collect()).collect();
            let Some(run) = run_clip(&lm, &mm, clip, opt, tables, None, orders, true) else { return };

            // The forced frames: the clips' rows and end frames, at the reference's frames.
            let ours: Vec<(usize, Vec<usize>)> = run.frames.iter().filter(|f| f.r.is_nan()).map(|f| (f.k, f.codes.clone())).collect();
            let (fk, fc) = (ints(&st, "forced.k"), ints(&st, "forced.codes"));
            let want: Vec<(usize, Vec<usize>)> = fk.iter().enumerate().map(|(i, &k)| (k, fc[i * 12..(i + 1) * 12].to_vec())).collect();
            assert!(!want.is_empty(), "the variant forces clips");
            assert_eq!(ours, want, "the forced frames");
            // The drawn frames, the reference's.
            let drawn: Vec<(usize, Vec<usize>)> = run.frames.iter().filter(|f| !f.r.is_nan()).map(|f| (f.k, f.codes.clone())).collect();
            let (dk, dc) = (ints(&st, "frame.k"), ints(&st, "frame.codes"));
            let want: Vec<(usize, Vec<usize>)> = dk.iter().enumerate().map(|(i, &k)| (k, dc[i * 12..(i + 1) * 12].to_vec())).collect();
            assert_eq!(drawn, want, "the drawn frames");

            // Each turn's audio, against the reference's codec rows for that turn
            // (replies first, then backchannels, as the log lists them), the
            // backchannels' at bc_gain.
            let mut per_turn: Vec<(usize, bool, Vec<f32>)> = Vec::new();
            let mut open: Option<usize> = None;
            let mut take = |events: &[Event], audio: &[f32], per_turn: &mut Vec<(usize, bool, Vec<f32>)>| {
                for e in events {
                    if let Event::TurnStart { frame, backchannel } = e {
                        per_turn.push((*frame, *backchannel, Vec::new()));
                        open = Some(per_turn.len() - 1);
                    }
                }
                if !audio.is_empty() {
                    per_turn[open.expect("audio inside a turn")].2.extend_from_slice(audio);
                }
            };
            for (_, o) in &run.steps {
                take(&o.events, &o.audio, &mut per_turn);
            }
            // The tail after the last step (no new turn opens there).
            let steps_audio: usize = run.steps.iter().map(|(_, o)| o.audio.len()).sum();
            take(&[], &run.audio[steps_audio..], &mut per_turn);
            let rows = |key: &str| j.get(key).and_then(Json::as_array).map(<[Json]>::to_vec).unwrap_or_default();
            let logged: Vec<(usize, bool)> = rows("turns")
                .iter()
                .map(|t| (t, false))
                .chain(rows("backchannels").iter().map(|t| (t, true)))
                .map(|(t, bc)| (((t.get("start_s").and_then(Json::as_f64).unwrap()) / 0.08).round() as usize, bc))
                .collect();
            let (turn, kind, off, audio) = (ints(&st, "codec.turn"), ints(&st, "codec.kind"), ints(&st, "codec.offset"), get(&st, "codec.audio"));
            let mut worst = 0f32;
            for (ti, &(start, bc)) in logged.iter().enumerate() {
                let mut want = Vec::new();
                for i in 0..turn.len() {
                    if turn[i] == ti {
                        assert_eq!(kind[i] == 1, bc, "turn {ti}'s kind");
                        want.extend(audio[off[i]..off[i + 1]].iter().map(|v| v * if bc { gain } else { 1.0 }));
                    }
                }
                let (_, _, got) = per_turn.iter().find(|(s, b, _)| *s == start && *b == bc).unwrap_or_else(|| panic!("no turn at {start} (bc {bc})"));
                assert_eq!(got.len(), want.len(), "turn at {start}: {} samples, the reference {}", got.len(), want.len());
                worst = worst.max(rel(got, &want));
            }
            assert_eq!(per_turn.len(), logged.len(), "the turns and backchannels");
            assert!(worst < 1e-5, "the turns' audio is off by {worst:.2e}");
            // The listening chain: the readings and both decisions.
            let refs = rows("listening");
            let listens: Vec<&ListenOut> = run.steps.iter().filter_map(|(_, o)| o.listening.as_ref()).collect();
            assert_eq!(listens.len(), refs.len(), "listening steps");
            for (l, r) in listens.iter().zip(&refs) {
                let flag = |key: &str| r.get(key).and_then(Json::as_bool).unwrap_or(false);
                assert_eq!((l.started, l.backchannel), (flag("started"), flag("backchannel")), "frame {}", l.frame);
            }
            let bcs = logged.iter().filter(|(_, bc)| *bc).count();
            eprintln!(
                "bc-forced {clip}: {} forced frames, {} drawn, {} backchannels, {} replies, audio to {worst:.1e}",
                fk.len(),
                dk.len(),
                bcs,
                logged.len() - bcs
            );
        }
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
            let Some(run) = run_clip(&lm, &mm, clip, opt.clone(), tables.clone(), head_from(&side, None), orders, false) else { return };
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
            // The champion's head at its own line fires no murmur on any of
            // the four clips (the reference's JSON has none).
            assert!(!run.events.iter().any(|e| matches!(e, Event::TurnEnd { backchannel: true, .. })), "{clip}: a murmur the reference does not have");
            // The turn events, from the frames: a stop closes one, the next frame starts one.
            let starts = run.events.iter().filter(|e| matches!(e, Event::TurnStart { .. })).count();
            let ends: Vec<&Event> = run.events.iter().filter(|e| matches!(e, Event::TurnEnd { .. })).collect();
            let stops = run.frames.iter().filter(|f| f.ended).count();
            assert_eq!(starts, ends.len(), "{clip}: {starts} starts and {} ends", ends.len());
            assert_eq!(stops, ends.iter().filter(|e| matches!(e, Event::TurnEnd { by_itself: true, .. })).count());
            // The listening chain against the reference's own log, not only
            // the head's raw readings: the gated p_bc (RMS gate and all), the
            // start and murmur decisions, and the rows the head saw (so a
            // wrong quiet reset or trim shows).
            let Some(path) = golden(&format!("lfm3-duplex/greedy/{clip}.json")) else { return };
            let Ok(text) = std::fs::read_to_string(&path) else { return };
            let Ok(j) = Json::parse(&text) else { return };
            let refs = j.get("listening").and_then(Json::as_array).unwrap_or(&[]);
            let ours: Vec<&ListenOut> = run.steps.iter().filter_map(|(_, o)| o.listening.as_ref()).collect();
            assert!(ours.len() == refs.len() || ours.len() == refs.len() + 1, "{clip}: {} listening steps, the reference {}", ours.len(), refs.len());
            let want_rows = ints(&st, "listen.head_rows");
            let mut worst_pbc = 0f32;
            for (i, (o, r)) in ours.iter().zip(refs).enumerate() {
                let p = r.get("p_bc").and_then(Json::as_f64).unwrap_or(f64::NAN) as f32;
                worst_pbc = worst_pbc.max((o.p_bc - p).abs());
                let flag = |key: &str| r.get(key).and_then(Json::as_bool).unwrap_or(false);
                assert_eq!(o.started, flag("started"), "{clip}: step {i} start");
                assert_eq!(o.backchannel, flag("backchannel"), "{clip}: step {i} murmur");
                assert_eq!(o.head_rows, want_rows[i], "{clip}: step {i} rows");
            }
            assert!(worst_pbc < 1e-4, "{clip}: the gated p_bc off by {worst_pbc:.2e}");
            let near: Vec<_> = run.margins.iter().filter(|m| m.1 < 1e-3).collect();
            let ps = get(&st, "listen.p_start");
            let min_p = ps.iter().fold(f32::INFINITY, |m, &p| m.min((p - opt.start_over).abs()));
            let min_r = want_r.iter().fold(f32::INFINITY, |m, &r| m.min((r - opt.end_over).abs()));
            eprintln!(
                "{clip}: {} frames, {} text, {:.2} s audio, codes identical, audio {audio_rel:.1e}, \
                 p_bc {worst_pbc:.1e}, 0 decisions within 1e-3 (nearest p_start {min_p:.1e}, nearest r {min_r:.1e})",
                run.frames.len(),
                run.text.len(),
                run.audio.len() as f32 / 24000.0,
            );
            for m in near {
                eprintln!("   frame {}: |r - 0.5| = {:.1e}", m.0, m.1);
            }
        }
    }
}
