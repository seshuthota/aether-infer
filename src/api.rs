//! The public API: one model, the backend as an option, sessions that
//! generate text.
//!
//! ```no_run
//! use aether::{Backend, GenerateOptions, LoadOptions, Model};
//!
//! # fn main() -> Result<(), aether::Error> {
//! let model = Model::load("qwen2.5-0.5b-q4_0.gguf", &LoadOptions {
//!     backend: Backend::Cpu { cores: Some(vec![2, 3, 4, 5, 6, 7]) },
//!     context: 4096,
//!     ..Default::default()
//! })?;
//! let mut session = model.session();
//! session.generate("Why is the sky blue?", &GenerateOptions {
//!     chat: true, temperature: Some(0.7), max_tokens: 256, ..Default::default()
//! }, |piece| { print!("{}", String::from_utf8_lossy(piece)); true })?;
//! # Ok(())
//! # }
//! ```
//!
//! The three existing session types (`session::Session`,
//! `session::GpuSession`, `session::DspSession`) stay public for now; R2
//! rebuilds the CLI and the C ABI on this module and makes them
//! `pub(crate)`.

use crate::chat::ThinkFilter;
use crate::model::sampler::Sampler;
use crate::session::{Drafter, Session as CpuSession, Text};
#[cfg(feature = "hexagon")]
use crate::session::DspSession;
#[cfg(feature = "vulkan")]
use crate::session::GpuSession;
use crate::weight::Format;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub use crate::session::Stats;

/// What went wrong, at the level the API promises to distinguish.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// The arguments cannot produce a session (a zero context, no cores
    /// where the backend needs one, lookup and a draft model together).
    InvalidInput,
    /// This build or this phone cannot do it (the `vulkan` / `hexagon`
    /// feature is off, or a draft model was asked of a non-CPU backend).
    Unsupported,
    /// Reading the model, the tokenizer, the weights or the importance
    /// matrix failed.
    Load,
    /// The backend failed while running.
    Backend,
}

/// An error with a kind and a message. Nothing in this module panics on bad
/// input; an `assert!` there stays for internal invariants only.
#[derive(Debug, Clone)]
pub struct Error {
    kind: ErrorKind,
    message: String,
}

impl Error {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Error {
        Error { kind, message: message.into() }
    }

    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    fn load(path: &Path, e: io::Error) -> Error {
        // Some loader errors (a bad magic, a missing tool) already name the
        // file; don't show it twice.
        let message = e.to_string();
        let shown = path.display().to_string();
        if message.contains(&shown) { Error::new(ErrorKind::Load, message) } else { Error::new(ErrorKind::Load, format!("{shown}: {message}")) }
    }

    fn invalid(message: impl Into<String>) -> Error {
        Error::new(ErrorKind::InvalidInput, message)
    }

    fn unsupported(message: impl Into<String>) -> Error {
        Error::new(ErrorKind::Unsupported, message)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}

impl std::error::Error for Error {}

/// Where the model runs.
///
/// [`Backend::Cpu`] is the default and builds on any target.
/// [`Backend::Gpu`] and [`Backend::Dsp`] need a build with `vulkan` and
/// `hexagon` respectively; without the feature they load to an
/// [`ErrorKind::Unsupported`] error.
#[derive(Debug, Clone)]
pub enum Backend {
    /// The CPU, optionally pinned to `cores`, one thread each (the calling
    /// thread becomes the first).
    Cpu { cores: Option<Vec<usize>> },
    /// The GPU for both the prompt (batched) and decode, a quantized GGUF.
    Gpu,
    /// The prompt on the CPU over `cores` (batched), whose KV cache is then
    /// copied to the GPU, and decode on the GPU. Costs a second copy of the
    /// weights in memory.
    GpuWithCpuPrompt { cores: Vec<usize> },
    /// The Hexagon DSP: the prompt batched on HMX, one DSP call per decode
    /// step. `dir` is a writable directory the DSP library is put in and
    /// loaded from (default: next to the executable); `threads` is the
    /// number of DSP threads (6 is the fastest measured).
    Dsp { dir: Option<PathBuf>, threads: u32 },
}

impl Default for Backend {
    fn default() -> Backend {
        Backend::Cpu { cores: None }
    }
}

/// What [`Model::load`] needs besides the path.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    pub backend: Backend,
    /// Positions the KV cache holds (the CLI's `-n` when a model's own
    /// sequence length is larger).
    pub context: usize,
    /// Storage format for the weights of a CPU session. A GGUF keeps the
    /// formats it was saved in; the GPU and DSP paths ignore this.
    pub format: Format,
    /// The `tokenizer.bin` of a llama2.c `.bin` model (default: next to
    /// the model).
    pub l2c_tokenizer: Option<PathBuf>,
    /// A llama.cpp importance matrix (a GGUF) to quantize with the CPU
    /// backend, as `llama-quantize --imatrix` does.
    pub imatrix: Option<PathBuf>,
}

impl Default for LoadOptions {
    fn default() -> LoadOptions {
        LoadOptions { backend: Backend::default(), context: 4096, format: Format::F32, l2c_tokenizer: None, imatrix: None }
    }
}

/// A model loaded on one backend, ready to make sessions of.
pub struct Model {
    engine: Engine,
    format: Format,
}

impl Model {
    /// Loads a GGUF file, a Hugging Face checkpoint directory, or a
    /// llama2.c `.bin`.
    pub fn load(path: impl AsRef<Path>, opts: &LoadOptions) -> Result<Model, Error> {
        let path = path.as_ref();
        if opts.context == 0 {
            return Err(Error::invalid("context must be at least one position"));
        }
        Ok(Model { engine: load_engine(path, opts)?, format: opts.format })
    }

    /// The token ids for `text`, with whatever start token the family adds
    /// (BOS for llama2.c and Gemma 4, none for the byte-level BPE models).
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        tokenize(self.engine.text(), text)
    }

    /// The bytes those tokens stand for: the inverse of [`Model::tokenize`]
    /// for the text the tokenizer can carry.
    pub fn detokenize(&self, tokens: &[u32]) -> Vec<u8> {
        detokenize(self.engine.text(), tokens)
    }

    /// A session over this model. The model moves into it: one model, one
    /// session at a time, which is what the backends hold anyway.
    pub fn session(self) -> Session {
        Session { engine: self.engine, format: self.format }
    }
}

/// A model with a KV cache, generating text.
pub struct Session {
    engine: Engine,
    /// The CPU format a draft model converts to as well.
    format: Format,
}

impl Session {
    /// As [`Model::tokenize`].
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        tokenize(self.engine.text(), text)
    }

    /// As [`Model::detokenize`].
    pub fn detokenize(&self, tokens: &[u32]) -> Vec<u8> {
        detokenize(self.engine.text(), tokens)
    }

    /// Generates from `prompt` and passes each piece of the reply to `emit`
    /// as soon as it exists, in the order it is produced. Pieces are bytes,
    /// not text: one character can be split across two tokens, so collect
    /// bytes and decode at the end (or use a lossy decoder that keeps its
    /// partial state). `emit` returning `false` stops the generation.
    ///
    /// A stop token, [`GenerateOptions::max_tokens`] positions, or the end
    /// of the context ends it first.
    pub fn generate(&mut self, prompt: &str, opts: &GenerateOptions, mut emit: impl FnMut(&[u8]) -> bool) -> Result<Stats, Error> {
        if opts.max_tokens == 0 {
            return Err(Error::invalid("max_tokens must be at least one position"));
        }
        if opts.lookup > 0 && opts.draft.is_some() {
            return Err(Error::invalid("lookup and a draft model cannot be used together"));
        }
        if opts.draft.is_some() && !matches!(self.engine, Engine::Cpu(_)) {
            return Err(Error::unsupported("a draft model runs on the cpu backend only"));
        }
        let text = self.engine.text();
        let mut sampler = sampler(text, opts);
        let prompt = match opts.chat {
            false => prompt.to_string(),
            true => text.chat_prompt(opts.system.as_deref(), prompt, opts.thinking.unwrap_or(text.thinks_by_default())),
        };
        // The thinking-span filter is always in the path; with hide_think
        // off it passes everything through.
        let (open, close) = text.think_tags();
        let mut filter = ThinkFilter::tags(opts.hide_think, open, close);
        // The templates of the reasoning models open the span in the prompt
        // (LFM3 ends the assistant turn with `<think>`), so the filter has
        // to see it, as the CLI's prompt echo does.
        filter.feed(prompt.as_bytes());
        let mut write = |piece: &[u8]| emit(&filter.feed(piece));
        let stats = match &mut self.engine {
            Engine::Cpu(s) => match &opts.draft {
                Some(path) => {
                    let draft = CpuSession::open(path, None, opts.max_tokens, self.format, None).map_err(|e| Error::load(path, e))?;
                    let (stats, _) = s.generate_draft(&mut Drafter::new(draft), &prompt, &mut sampler, opts.max_tokens, opts.draft_k, &mut write);
                    stats
                }
                None if opts.lookup > 0 => s.generate_lookup(&prompt, &mut sampler, opts.max_tokens, opts.lookup, opts.ngram, &mut write).0,
                None => s.generate(&prompt, &mut sampler, opts.max_tokens, false, &mut write),
            },
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => {
                if opts.lookup > 0 {
                    s.generate_lookup(&prompt, &mut sampler, opts.max_tokens, opts.lookup, opts.ngram, &mut write).0
                } else {
                    s.generate(&prompt, &mut sampler, opts.max_tokens, &mut write)
                }
            }
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => {
                if opts.lookup > 0 {
                    s.generate_lookup(&prompt, &mut sampler, opts.max_tokens, opts.lookup, opts.ngram, &mut write).0
                } else {
                    s.generate(&prompt, &mut sampler, opts.max_tokens, &mut write)
                }
            }
        };
        drop(write);
        let tail = filter.finish();
        if !tail.is_empty() {
            emit(&tail);
        }
        Ok(stats)
    }
}

/// What [`Session::generate`] needs besides the prompt.
///
/// The sampling fields are `Option`: `None` takes the model family's
/// default, which for LFM3 differs from the rest (temperature 0.1, top-p
/// 1.0, top-k 50, against 1.0 / 0.9 / off). Temperature 0 is greedy
/// decoding, the mode every correctness check uses.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// Wrap the prompt in the family's chat template.
    pub chat: bool,
    /// The system message for `chat` (default: the family's own).
    pub system: Option<String>,
    /// The template's reasoning switch (default: the family's).
    pub thinking: Option<bool>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    /// The sampler's seed; 0 takes one from the clock.
    pub seed: u64,
    /// Positions to run, prompt included (the CLI's `-n`), capped at the
    /// context length.
    pub max_tokens: usize,
    /// Keep a reasoning span out of what `emit` receives.
    pub hide_think: bool,
    /// Prompt lookup decoding: up to this many draft tokens are copied from
    /// the most recent earlier match of the last `ngram` tokens and checked
    /// in one batched pass. 0 is plain decoding.
    pub lookup: usize,
    /// Tokens the lookup compares (default 2).
    pub ngram: usize,
    /// Speculative decoding with a draft model of the same vocabulary (CPU
    /// backend only).
    pub draft: Option<PathBuf>,
    /// Draft tokens proposed per pass (default 4).
    pub draft_k: usize,
}

impl Default for GenerateOptions {
    fn default() -> GenerateOptions {
        GenerateOptions {
            chat: false,
            system: None,
            thinking: None,
            temperature: None,
            top_p: None,
            top_k: None,
            seed: 0,
            max_tokens: 256,
            hide_think: false,
            lookup: 0,
            ngram: 2,
            draft: None,
            draft_k: 4,
        }
    }
}

enum Engine {
    Cpu(CpuSession),
    #[cfg(feature = "vulkan")]
    Gpu(Box<GpuSession>),
    #[cfg(feature = "hexagon")]
    Dsp(Box<DspSession>),
}

impl Engine {
    fn text(&self) -> &Text {
        match self {
            Engine::Cpu(s) => &s.text,
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => &s.text,
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => &s.text,
        }
    }
}

fn load_engine(path: &Path, opts: &LoadOptions) -> Result<Engine, Error> {
    match &opts.backend {
        Backend::Cpu { cores } => {
            let imatrix = match &opts.imatrix {
                Some(p) => Some(crate::format::imatrix::Imatrix::open(p).map_err(|e| Error::load(p, e))?),
                None => None,
            };
            let s = CpuSession::open_imatrix(path, opts.l2c_tokenizer.as_deref(), opts.context, opts.format, imatrix.as_ref(), cores.as_deref())
                .map_err(|e| Error::load(path, e))?;
            Ok(Engine::Cpu(s))
        }
        Backend::Gpu => gpu(path, opts, None),
        Backend::GpuWithCpuPrompt { cores } => {
            if cores.is_empty() {
                return Err(Error::invalid("GpuWithCpuPrompt needs at least one core"));
            }
            gpu(path, opts, Some(cores))
        }
        Backend::Dsp { dir, threads } => {
            if *threads == 0 {
                return Err(Error::invalid("the dsp backend needs at least one thread"));
            }
            dsp(path, opts, dir.as_deref(), *threads)
        }
    }
}

#[cfg(feature = "vulkan")]
fn gpu(path: &Path, opts: &LoadOptions, cores: Option<&[usize]>) -> Result<Engine, Error> {
    let s = match cores {
        Some(c) => GpuSession::open_hybrid(path, opts.context, c),
        None => GpuSession::open(path, opts.context),
    }
    .map_err(|e| Error::load(path, e))?;
    Ok(Engine::Gpu(Box::new(s)))
}

#[cfg(not(feature = "vulkan"))]
fn gpu(_: &Path, _: &LoadOptions, _: Option<&[usize]>) -> Result<Engine, Error> {
    Err(Error::unsupported("the gpu backend needs a build with the `vulkan` feature"))
}

#[cfg(feature = "hexagon")]
fn dsp(path: &Path, opts: &LoadOptions, dir: Option<&Path>, threads: u32) -> Result<Engine, Error> {
    let default_dir;
    let dir = match dir {
        Some(d) => d,
        None => {
            default_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)).unwrap_or_else(|| PathBuf::from("."));
            &default_dir
        }
    };
    let s = DspSession::open(path, opts.context, dir, threads).map_err(|e| Error::load(path, e))?;
    Ok(Engine::Dsp(Box::new(s)))
}

#[cfg(not(feature = "hexagon"))]
fn dsp(_: &Path, _: &LoadOptions, _: Option<&Path>, _: u32) -> Result<Engine, Error> {
    Err(Error::unsupported("the dsp backend needs a build with the `hexagon` feature"))
}

fn sampler(text: &Text, opts: &GenerateOptions) -> Sampler {
    let lfm3 = text.is_lfm3();
    let temperature = opts.temperature.unwrap_or(if lfm3 { 0.1 } else { 1.0 });
    let top_p = opts.top_p.unwrap_or(if lfm3 { 1.0 } else { 0.9 });
    let top_k = opts.top_k.unwrap_or(if lfm3 { 50 } else { 0 });
    let seed = match opts.seed {
        0 => SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        seed => seed,
    };
    Sampler::new(temperature, top_p, top_k, seed)
}

fn tokenize(text: &Text, prompt: &str) -> Vec<u32> {
    text.encode(prompt).into_iter().map(|t| t as u32).collect()
}

fn detokenize(text: &Text, tokens: &[u32]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut ids = tokens.iter().map(|&t| t as usize);
    if let Some(first) = ids.next() {
        out.extend_from_slice(&text.first_piece(first));
        let mut prev = first;
        for id in ids {
            out.extend_from_slice(&text.piece(prev, id));
            prev = id;
        }
    }
    out
}
