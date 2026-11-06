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
//! let mut session = model.session()?;
//! session.generate("Why is the sky blue?", &GenerateOptions {
//!     chat: true, temperature: Some(0.7), max_tokens: 256, ..Default::default()
//! }, |piece| { print!("{}", String::from_utf8_lossy(piece)); true })?;
//! # Ok(())
//! # }
//! ```
//!
//! This module is the library's public surface: the CLI's generation, the C
//! ABI (`crates/aether-capi`) and the examples all run on it. The engine's
//! session types, kernels, formats and models underneath are `pub(crate)`
//! (public only with the unstable `internals` feature, for the workspace's
//! tools and benchmarks).
//!
//! Deliberate shapes: a [`Model`] is a shared handle and
//! [`Model::session`] borrows it, so sessions on the CPU share one copy of
//! the weights (the GPU and the DSP make one session at a time); the
//! sampling fields are `Option`, where `None` is the family's default;
//! `emit` takes bytes, not `&str`, because a character can span tokens;
//! `seed` 0 means "from the clock"; [`Backend::Dsp`] carries its load
//! directory and thread count.
//!
//! The low-level layer of plan section 4 is [`Session::eval`] (one batched
//! pass, the last token's logits) plus [`Sampler`] and [`Session::piece`]: a
//! caller can run its own loop (eval a token, sample the next, emit its
//! piece) instead of `generate`. A device error on the GPU or the DSP, in
//! `eval` or in `generate`, is [`ErrorKind::Backend`], not an abort. KV
//! cache save / restore is not here yet.

use crate::chat::ThinkFilter;
use crate::model::Transformer;
use crate::model::config::Config;
pub use crate::model::sampler::{Penalties, Sampler};
use crate::model::transformer::Weights;
use crate::pool::ThreadPool;
#[cfg(feature = "hexagon")]
use crate::session::DspSession;
#[cfg(feature = "vulkan")]
use crate::session::GpuSession;
use crate::session::{Drafter, Lookup, Session as CpuSession, Text};
use crate::weight::Format;
use std::fmt;
use std::io;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// What one [`Session::generate`] call did, and how long it took.
#[derive(Debug, Clone, Copy, Default)]
pub struct Stats {
    /// Prompt tokens processed in the batched prefill.
    pub prefill_tokens: usize,
    pub prefill: Duration,
    /// Forward passes after the prefill (one per generated token after the
    /// first; the first comes from the prefill's logits).
    pub decode_tokens: usize,
    pub decode: Duration,
    /// With [`GenerateOptions::lookup`] or a draft model: the checking
    /// passes and how many proposed tokens the model accepted.
    pub speculative: Option<Speculative>,
}

/// Counts of a speculative run (prompt lookup or a draft model).
#[derive(Debug, Clone, Copy, Default)]
pub struct Speculative {
    /// Batched checking passes (each also yields one certain token).
    pub passes: usize,
    /// Tokens proposed, and how many of them the model agreed with.
    pub drafted: usize,
    pub accepted: usize,
}

impl Stats {
    fn plain(s: crate::session::Stats) -> Stats {
        Stats { prefill_tokens: s.prefill_tokens, prefill: s.prefill, decode_tokens: s.decode_tokens, decode: s.decode, speculative: None }
    }

    fn speculative((s, l): (crate::session::Stats, Lookup)) -> Stats {
        Stats { speculative: Some(Speculative { passes: l.passes, drafted: l.drafted, accepted: l.accepted }), ..Stats::plain(s) }
    }
}

/// What went wrong, at the level the API promises to distinguish.
#[non_exhaustive]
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
        // The input was wrong (a bad core list, an impossible request), not
        // the file.
        let kind = match e.kind() {
            io::ErrorKind::InvalidInput => ErrorKind::InvalidInput,
            io::ErrorKind::Unsupported => ErrorKind::Unsupported,
            _ => ErrorKind::Load,
        };
        // Some loader errors (a bad magic, a missing tool) already name the
        // file; don't show it twice.
        let message = e.to_string();
        let shown = path.display().to_string();
        if message.contains(&shown) { Error::new(kind, message) } else { Error::new(kind, format!("{shown}: {message}")) }
    }

    pub(crate) fn invalid(message: impl Into<String>) -> Error {
        Error::new(ErrorKind::InvalidInput, message)
    }

    fn unsupported(message: impl Into<String>) -> Error {
        Error::new(ErrorKind::Unsupported, message)
    }

    #[cfg_attr(not(any(feature = "vulkan", feature = "hexagon")), allow(dead_code))]
    fn backend(message: impl Into<String>) -> Error {
        Error::new(ErrorKind::Backend, message)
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
    /// A draft model for speculative decoding, with the same vocabulary as
    /// the model (CPU backend only). It is loaded once with the model and
    /// reused by every [`Session::generate`] that sets
    /// [`GenerateOptions::draft_k`].
    pub draft: Option<PathBuf>,
}

impl Default for LoadOptions {
    fn default() -> LoadOptions {
        LoadOptions { backend: Backend::default(), context: 4096, format: Format::F32, l2c_tokenizer: None, imatrix: None, draft: None }
    }
}

/// A model loaded on one backend, ready to make sessions of.
///
/// A `Model` is a handle: cloning it is cheap, and every clone and every
/// [`Session`] made from it share one copy of the weights. It is `Send` and
/// `Sync`, so a server can keep one and make a session per conversation on
/// any thread.
#[derive(Clone)]
pub struct Model {
    shared: Arc<Shared>,
}

/// What every session of a model shares.
struct Shared {
    text: Arc<Text>,
    summary: String,
    seq_len: usize,
    vocab_size: usize,
    /// On the CPU, the parts a new session is built from: its own KV cache
    /// and threads around these weights.
    cpu: Option<CpuParts>,
    /// The engine loaded with the model, or one a dropped session left,
    /// ready for the next session. The GPU and the DSP have only the one;
    /// on the CPU it saves allocating a KV cache again.
    idle: Mutex<Option<Idle>>,
}

struct CpuParts {
    config: Config,
    weights: Arc<Weights>,
    cores: Option<Vec<usize>>,
    /// The draft model's, likewise.
    draft: Option<(Config, Arc<Weights>)>,
}

struct Idle {
    engine: Engine,
    draft: Option<Drafter>,
}

impl Model {
    /// Loads a GGUF file, a Hugging Face checkpoint directory, or a
    /// llama2.c `.bin`.
    pub fn load(path: impl AsRef<Path>, opts: &LoadOptions) -> Result<Model, Error> {
        let path = path.as_ref();
        if opts.context == 0 {
            return Err(Error::invalid("context must be at least one position"));
        }
        if opts.draft.is_some() && !matches!(opts.backend, Backend::Cpu { .. }) {
            return Err(Error::unsupported("a draft model runs on the cpu backend only"));
        }
        let engine = load_engine(path, opts)?;
        let draft = match &opts.draft {
            None => None,
            Some(p) => {
                let d = CpuSession::open(p, None, opts.context, opts.format, None).map_err(|e| Error::load(p, e))?;
                let (target, draft) = (engine.vocab_size(), d.model.config.vocab_size);
                if draft != target {
                    return Err(Error::invalid(format!("the draft model's vocabulary has {draft} tokens, the model's {target}")));
                }
                Some(Drafter::new(d))
            }
        };
        let cpu = match (&engine, &opts.backend) {
            (Engine::Cpu(s), Backend::Cpu { cores }) => {
                let parts = |m: &Transformer| (m.config.clone(), Arc::clone(&m.weights));
                let (config, weights) = parts(&s.model);
                Some(CpuParts { config, weights, cores: cores.clone(), draft: draft.as_ref().map(|d| parts(&d.model)) })
            }
            _ => None,
        };
        let shared = Shared {
            text: Arc::clone(engine.text_arc()),
            summary: summary(&engine, draft.as_ref()),
            seq_len: engine.seq_len(),
            vocab_size: engine.vocab_size(),
            cpu,
            idle: Mutex::new(Some(Idle { engine, draft })),
        };
        Ok(Model { shared: Arc::new(shared) })
    }

    /// The token ids for `text`, with whatever start token the family adds
    /// (BOS for llama2.c and Gemma 4, none for the byte-level BPE models).
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        tokenize(&self.shared.text, text)
    }

    /// The bytes those tokens stand for: the inverse of [`Model::tokenize`]
    /// for the text the tokenizer can carry. An id outside the vocabulary
    /// is [`ErrorKind::InvalidInput`].
    pub fn detokenize(&self, tokens: &[u32]) -> Result<Vec<u8>, Error> {
        detokenize(&self.shared.text, tokens)
    }

    /// What was loaded, one line per part, for a log or a status line: the
    /// weights' format and size on the CPU, the GPU's name, the draft model.
    pub fn summary(&self) -> String {
        self.shared.summary.clone()
    }

    /// Positions a session's KV cache holds: [`LoadOptions::context`],
    /// capped at the model's own sequence length.
    pub fn context(&self) -> usize {
        self.shared.seq_len
    }

    /// Tokens in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.shared.vocab_size
    }

    /// A new session: a KV cache of its own over this model's weights.
    ///
    /// On [`Backend::Cpu`] there can be any number at once, each costing its
    /// KV cache (and, with `cores`, a thread pool on those cores: sessions
    /// that run at the same time share the cores). The GPU and the DSP hold
    /// one model state on the device, so they make one session at a time; a
    /// second while the first is alive is [`ErrorKind::Unsupported`]. A
    /// dropped session's state goes back to the model for the next one.
    pub fn session(&self) -> Result<Session, Error> {
        let idle = self.shared.idle.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Idle { engine, draft } = match (idle, &self.shared.cpu) {
            (Some(idle), _) => idle,
            (None, Some(cpu)) => {
                let mut model = Transformer::on(cpu.config.clone(), Arc::clone(&cpu.weights));
                if let Some(cores) = &cpu.cores {
                    model.set_pool(ThreadPool::new(cores).map_err(|e| Error::new(ErrorKind::Backend, format!("the session's threads: {e}")))?);
                }
                let engine = Engine::Cpu(CpuSession { model, text: Arc::clone(&self.shared.text), lookup_fixed: false });
                Idle { engine, draft: cpu.draft.as_ref().map(|(c, w)| Drafter::on(Transformer::on(c.clone(), Arc::clone(w)))) }
            }
            (None, None) => return Err(Error::unsupported("this backend runs one session at a time; drop the other session first")),
        };
        Ok(Session { shared: Arc::clone(&self.shared), engine: ManuallyDrop::new(engine), draft, filled: 0 })
    }
}

/// A model with a KV cache, generating text.
pub struct Session {
    shared: Arc<Shared>,
    /// Taken back by the model when the session is dropped.
    engine: ManuallyDrop<Engine>,
    /// The draft model from [`LoadOptions::draft`], loaded once.
    draft: Option<Drafter>,
    /// Positions `0..filled` hold the tokens [`Session::eval`] has run; the
    /// next eval may start at most here. [`Session::generate`] resets it to 0.
    filled: usize,
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: `engine` is not used after this, and drop runs once.
        let engine = unsafe { ManuallyDrop::take(&mut self.engine) };
        let mut idle = self.shared.idle.lock().unwrap_or_else(|e| e.into_inner());
        if idle.is_none() {
            *idle = Some(Idle { engine, draft: self.draft.take() });
        }
    }
}

impl Session {
    /// As [`Model::tokenize`].
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        tokenize(self.engine.text(), text)
    }

    /// As [`Model::detokenize`].
    pub fn detokenize(&self, tokens: &[u32]) -> Result<Vec<u8>, Error> {
        detokenize(self.engine.text(), tokens)
    }

    /// Positions the KV cache holds: [`LoadOptions::context`], capped at the
    /// model's own sequence length.
    pub fn context(&self) -> usize {
        self.engine.seq_len()
    }

    /// Tokens in the vocabulary: the length of [`Session::eval`]'s logits.
    pub fn vocab_size(&self) -> usize {
        self.engine.vocab_size()
    }

    /// As [`Model::summary`].
    pub fn summary(&self) -> String {
        self.shared.summary.clone()
    }

    #[cfg(test)]
    fn cpu_weights(&self) -> &Arc<Weights> {
        match &*self.engine {
            Engine::Cpu(s) => &s.model.weights,
            #[allow(unreachable_patterns)]
            _ => panic!("not a cpu session"),
        }
    }

    /// The model this session runs on (a handle to the same weights), to
    /// make more sessions of.
    pub fn model(&self) -> Model {
        Model { shared: Arc::clone(&self.shared) }
    }

    /// Whether prompts run on the CPU: always on [`Backend::Cpu`], and on
    /// [`Backend::GpuWithCpuPrompt`]; not on the GPU or the DSP alone.
    pub fn prompt_on_cpu(&self) -> bool {
        match &*self.engine {
            Engine::Cpu(_) => true,
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => s.cpu.is_some(),
            #[cfg(feature = "hexagon")]
            Engine::Dsp(_) => false,
        }
    }

    /// The positions `prompt` takes once [`Session::generate`] has put it
    /// in the chat template (when `opts.chat`): the prompt part of the
    /// context, before [`GenerateOptions::max_tokens`].
    pub fn prompt_len(&self, prompt: &str, opts: &GenerateOptions) -> usize {
        self.engine.text().encode(&render(self.engine.text(), prompt, opts)).len()
    }

    /// The bytes token `next` adds after token `prev`, which is what
    /// [`Session::generate`] streams: a piece depends on its predecessor (a
    /// llama2.c token's leading space, a BPE merge across the boundary), so a
    /// caller that streams keeps the last id and asks for `piece(last, next)`
    /// every step. [`Session::detokenize`] is the whole-run inverse; for
    /// llama2.c its first piece is empty by construction, which is why the
    /// streaming form is separate.
    pub fn piece(&self, prev: u32, next: u32) -> Result<Vec<u8>, Error> {
        let vocab = self.engine.vocab_size();
        for id in [prev, next] {
            if id as usize >= vocab {
                return Err(Error::invalid(format!("token id {id} is outside the vocabulary (0..{vocab})")));
            }
        }
        Ok(self.engine.text().piece(prev as usize, next as usize))
    }

    /// Runs `tokens` from position `pos` in one pass through whichever backend
    /// the model was loaded on, and returns the logits of the **last** token
    /// (the vocabulary, f32). The KV cache advances by `tokens.len()`.
    ///
    /// `tokens` is one token or a prompt chunk no longer than the backend's
    /// batch (the CPU has no fixed limit), `pos + tokens.len()` must fit the
    /// context, and every id must be in the vocabulary. `pos` may not leave a
    /// gap after the positions already filled; it may step back (to re-run
    /// from an earlier point) only on models whose whole state is the KV
    /// cache, and LFM3 (conv layers) and Gemma 4 (sliding-window rings) can
    /// only continue or restart at 0. Anything else is
    /// [`ErrorKind::InvalidInput`]. Together with [`Sampler`] this is the
    /// low-level loop a server or a binding wants: `eval` a token, sample the
    /// next from the logits, repeat.
    pub fn eval(&mut self, tokens: &[u32], pos: usize) -> Result<Vec<f32>, Error> {
        if tokens.is_empty() {
            return Err(Error::invalid("eval needs at least one token"));
        }
        let end = pos.checked_add(tokens.len()).ok_or_else(|| Error::invalid("the position overflows"))?;
        let limit = self.engine.seq_len();
        if end > limit {
            return Err(Error::invalid(format!("tokens at {pos}..{end} do not fit the {limit}-position context")));
        }
        let batch = self.engine.batch();
        if tokens.len() > batch {
            return Err(Error::invalid(format!("{} tokens is more than this backend's batch of {batch}", tokens.len())));
        }
        let vocab = self.engine.vocab_size();
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(Error::invalid(format!("token id {bad} is outside the vocabulary (0..{vocab})")));
        }
        // A gap would read KV entries nobody wrote. Stepping back is fine
        // where the state is only the KV cache (later entries are simply
        // overwritten), but not where it also carries a running state: LFM3's
        // conv layers hold the last tokens' inputs, and Gemma 4's sliding
        // layers keep a ring of the last positions only. Those restart at 0.
        let filled = self.filled;
        if pos > filled {
            return Err(Error::invalid(format!("position {pos} leaves a gap: positions 0..{filled} are filled, so eval may start at {filled} at most")));
        }
        if pos != 0 && pos < filled && !self.engine.can_rewind() {
            return Err(Error::invalid(format!(
                "this model keeps a running state (conv layers or a sliding-window ring) and cannot step back from {filled} to {pos}; continue at {filled} or restart at 0"
            )));
        }
        // Until the pass succeeds, nothing past `pos` is trusted.
        self.filled = pos;
        let ids: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
        let mut logits = match &mut *self.engine {
            Engine::Cpu(s) => s.model.forward_batch(&ids, pos).to_vec(),
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => s.model.forward_batch(&s.gpu, &ids, pos).map_err(Error::backend)?.to_vec(),
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => s.model.prefill(&s.dsp, &ids, pos).map_err(Error::backend)?.to_vec(),
        };
        // A backend loaded with all_logits on returns every position's row;
        // the last one is this call's answer.
        if logits.len() > vocab {
            logits.drain(..logits.len() - vocab);
        }
        self.filled = end;
        Ok(logits)
    }

    /// Generates from `prompt` and passes each piece of the reply to `emit`
    /// as soon as it exists, in the order it is produced. Pieces are bytes,
    /// not text: one character can be split across two tokens, so collect
    /// bytes and decode at the end (or use a lossy decoder that keeps its
    /// partial state). `emit` returning `false` stops the generation.
    ///
    /// A stop token, [`GenerateOptions::max_tokens`] reply tokens, or the
    /// end of the context ends it first.
    pub fn generate(&mut self, prompt: &str, opts: &GenerateOptions, mut emit: impl FnMut(&[u8]) -> bool) -> Result<Stats, Error> {
        validate(opts)?;
        if opts.lookup > 0 && self.draft.is_some() {
            return Err(Error::invalid("lookup and a draft model cannot be used together"));
        }
        let text = self.engine.text();
        let mut sampler = sampler(text, opts);
        let prompt = render(text, prompt, opts);
        // `max_tokens` counts the reply, not the prompt: the prompt's own
        // positions come first, and the run is capped at the context.
        let prompt_ids = text.encode(&prompt);
        let n_prompt = prompt_ids.len();
        let limit = self.engine.seq_len();
        if n_prompt == 0 {
            return Err(Error::invalid("the prompt is empty (it has no tokens; give text, or chat for a template)"));
        }
        if n_prompt >= limit {
            return Err(Error::invalid(format!("the prompt needs {n_prompt} positions, the context holds {limit}")));
        }
        let positions = (n_prompt + opts.max_tokens).min(limit);
        if let Some(d) = &self.draft {
            let draft_limit = d.model.config.seq_len;
            if positions > draft_limit {
                return Err(Error::invalid(format!("the draft model's context is {draft_limit} positions, the run needs {positions}")));
            }
        }
        // The thinking-span filter is always in the path; with hide_think
        // off it passes everything through.
        let (open, close) = text.think_tags();
        let mut filter = ThinkFilter::tags(opts.hide_think, open, close);
        // The templates of the reasoning models open the span in the prompt
        // (LFM3 ends the assistant turn with `<think>`), so the filter has
        // to see it. With `echo`, what it lets through is emitted first.
        let echoed = filter.feed(&detokenize(text, &prompt_ids.iter().map(|&t| t as u32).collect::<Vec<_>>())?);
        if opts.echo && !echoed.is_empty() && !emit(&echoed) {
            return Ok(Stats::default());
        }
        // generate runs from position 0 and leaves the cache in a state of
        // its own (rejected drafts, rolled-back conv layers): a later eval
        // starts over at 0.
        self.filled = 0;
        let mut write = |piece: &[u8]| emit(&filter.feed(piece));
        let stats = match &mut *self.engine {
            Engine::Cpu(s) => {
                s.lookup_fixed = opts.lookup_fixed;
                let k = opts.draft_k;
                match &mut self.draft {
                    Some(d) => Stats::speculative(s.generate_draft(d, &prompt, &mut sampler, positions, k, &mut write)),
                    None if opts.lookup > 0 => Stats::speculative(s.generate_lookup(&prompt, &mut sampler, positions, opts.lookup, opts.ngram, &mut write)),
                    None => Stats::plain(s.generate(&prompt, &mut sampler, positions, false, &mut write)),
                }
            }
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => {
                s.lookup_fixed = opts.lookup_fixed;
                if opts.lookup > 0 {
                    Stats::speculative(s.generate_lookup(&prompt, &mut sampler, positions, opts.lookup, opts.ngram, &mut write).map_err(Error::backend)?)
                } else {
                    Stats::plain(s.generate(&prompt, &mut sampler, positions, &mut write).map_err(Error::backend)?)
                }
            }
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => {
                s.lookup_fixed = opts.lookup_fixed;
                if opts.lookup > 0 {
                    Stats::speculative(s.generate_lookup(&prompt, &mut sampler, positions, opts.lookup, opts.ngram, &mut write).map_err(Error::backend)?)
                } else {
                    Stats::plain(s.generate(&prompt, &mut sampler, positions, &mut write).map_err(Error::backend)?)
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
    /// How many tokens the reply may add, prompt excluded (the CLI's `-n`
    /// counts the prompt too). The run is capped at the context; a prompt
    /// that does not fit returns [`ErrorKind::InvalidInput`].
    pub max_tokens: usize,
    /// Keep a reasoning span out of what `emit` receives.
    pub hide_think: bool,
    /// Emit the prompt (after the template) before the reply, as llama2.c's
    /// `run` prints it.
    pub echo: bool,
    /// Prompt lookup decoding: up to this many draft tokens are copied from
    /// the most recent earlier match of the last `ngram` tokens and checked
    /// in one batched pass. 0 is plain decoding.
    pub lookup: usize,
    /// Tokens the lookup compares (default 2).
    pub ngram: usize,
    /// Check [`GenerateOptions::lookup`] drafts every time (default: the
    /// draft length adapts to how many were accepted, down to plain decoding
    /// while drafts keep failing).
    pub lookup_fixed: bool,
    /// Draft tokens proposed per pass when [`LoadOptions::draft`] is set
    /// (default 4).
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
            echo: false,
            lookup: 0,
            ngram: 2,
            lookup_fixed: false,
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
    fn seq_len(&self) -> usize {
        match self {
            Engine::Cpu(s) => s.model.config.seq_len,
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => s.model.config().seq_len,
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => s.model.config.seq_len,
        }
    }

    fn vocab_size(&self) -> usize {
        match self {
            Engine::Cpu(s) => s.model.config.vocab_size,
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => s.model.config().vocab_size,
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => s.model.config.vocab_size,
        }
    }

    /// Whether a pass may start before the last filled position: true when
    /// the KV cache is the whole state, and it is a plain array.
    fn can_rewind(&self) -> bool {
        let c = match self {
            Engine::Cpu(s) => &s.model.config,
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => s.model.config(),
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => &s.model.config,
        };
        !c.has_conv() && !c.has_window()
    }

    /// Tokens one batched pass may carry: the CPU has no fixed limit, the GPU
    /// and the DSP hold a prompt buffer of their own size.
    fn batch(&self) -> usize {
        match self {
            Engine::Cpu(_) => usize::MAX,
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => s.model.batch(),
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => s.model.batch,
        }
    }

    fn text(&self) -> &Text {
        self.text_arc()
    }

    fn text_arc(&self) -> &Arc<Text> {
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
            if let Some(c) = cores {
                validate_cores(c)?;
            }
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
            validate_cores(cores)?;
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

fn validate(opts: &GenerateOptions) -> Result<(), Error> {
    if opts.max_tokens == 0 {
        return Err(Error::invalid("max_tokens must be at least one token"));
    }
    if let Some(t) = opts.temperature
        && (!t.is_finite() || t < 0.0)
    {
        return Err(Error::invalid(format!("temperature must be finite and >= 0, not {t}")));
    }
    if let Some(p) = opts.top_p
        && !(0.0..=1.0).contains(&p)
    {
        return Err(Error::invalid(format!("top_p must be between 0 and 1, not {p}")));
    }
    Ok(())
}

/// A non-empty core list, and every core online. The kernel would refuse an
/// offline core with EINVAL; naming the core is more useful.
fn validate_cores(cores: &[usize]) -> Result<(), Error> {
    if cores.is_empty() {
        return Err(Error::invalid("cores must name at least one core"));
    }
    if let Ok(online) = crate::sys::affinity::online_cpus()
        && let Some(&bad) = cores.iter().find(|c| !online.contains(c))
    {
        return Err(Error::invalid(format!("core {bad} is not online; the online cores are {}", core_ranges(&online))));
    }
    Ok(())
}

/// `[0, 1, 2, 5]` as `0-2,5`, the kernel's CPU-list syntax.
fn core_ranges(cores: &[usize]) -> String {
    let mut out = Vec::new();
    let mut cores = cores.to_vec();
    cores.sort_unstable();
    cores.dedup();
    let mut i = 0;
    while i < cores.len() {
        let start = cores[i];
        let mut end = start;
        while i + 1 < cores.len() && cores[i + 1] == end + 1 {
            i += 1;
            end = cores[i];
        }
        out.push(if start == end { format!("{start}") } else { format!("{start}-{end}") });
        i += 1;
    }
    out.join(",")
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
    // validate() has checked the options.
    Sampler::unchecked(temperature, top_p, top_k, seed)
}

/// The prompt as the model sees it: in the family's chat template when
/// `opts.chat`.
fn render(text: &Text, prompt: &str, opts: &GenerateOptions) -> String {
    match opts.chat {
        false => prompt.to_string(),
        true => text.chat_prompt(opts.system.as_deref(), prompt, opts.thinking.unwrap_or(text.thinks_by_default())),
    }
}

fn summary(engine: &Engine, draft: Option<&Drafter>) -> String {
    let mb = |b: usize| b as f64 / 1e6;
    let mut lines = vec![match engine {
        Engine::Cpu(s) => format!("weights: {}, {:.1} MB", s.model.weights.format_name(), mb(s.model.weights.bytes())),
        #[cfg(feature = "vulkan")]
        Engine::Gpu(s) => format!("GPU: {}", s.gpu.info.name),
        #[cfg(feature = "hexagon")]
        Engine::Dsp(_) => "DSP: Hexagon".to_string(),
    }];
    if let Some(d) = draft {
        lines.push(format!("draft: {}, {:.1} MB", d.model.weights.format_name(), mb(d.model.weights.bytes())));
    }
    lines.join("\n")
}

fn tokenize(text: &Text, prompt: &str) -> Vec<u32> {
    text.encode(prompt).into_iter().map(|t| t as u32).collect()
}

fn detokenize(text: &Text, tokens: &[u32]) -> Result<Vec<u8>, Error> {
    let vocab = text.vocab_size();
    if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= vocab) {
        return Err(Error::invalid(format!("token id {bad} is outside the vocabulary (0..{vocab})")));
    }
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
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{golden, optional_golden};

    fn stories() -> Option<PathBuf> {
        golden("models/stories15M/stories15M.bin")
    }

    /// One greedy run through the API, `positions` prompt + reply tokens,
    /// as llama2.c's `run -n positions` counts them.
    fn greedy_reply(session: &mut Session, prompt: &str, positions: usize) -> Vec<u8> {
        let n = session.tokenize(prompt).len();
        let mut out = Vec::new();
        session
            .generate(prompt, &GenerateOptions { temperature: Some(0.0), top_p: Some(0.9), max_tokens: positions - n, ..Default::default() }, |b| {
                out.extend_from_slice(b);
                true
            })
            .unwrap();
        out
    }

    /// The API's greedy text is the external golden's (llama2.c's own run),
    /// and the tokenizer round-trips the prompt.
    #[test]
    fn greedy_text_matches_the_llama2c_golden() {
        let (Some(model), Some(want)) = (stories(), golden("stories15M/greedy.txt")) else { return };
        let want = std::fs::read_to_string(want).unwrap();
        let model = Model::load(&model, &LoadOptions { context: 64, ..Default::default() }).unwrap();
        let mut session = model.session().unwrap();
        let prompt = "Once upon a time";
        assert_eq!(session.detokenize(&session.tokenize(prompt)).unwrap(), prompt.as_bytes());
        let out = greedy_reply(&mut session, prompt, 64);
        let expected = want.strip_suffix('\n').unwrap();
        assert!(expected.starts_with(prompt), "{expected:?}");
        assert_eq!(String::from_utf8(out).unwrap(), &expected[prompt.len()..]);
    }

    /// The low-level loop the CLI and the C ABI move onto in R2: `eval` a
    /// token, `Sampler` the next from the logits, and the same greedy text as
    /// `generate` (the external golden), plus the input checks.
    #[test]
    fn eval_and_sample_give_the_greedy_golden() {
        let (Some(model), Some(want)) = (stories(), golden("stories15M/greedy.txt")) else { return };
        let want = std::fs::read_to_string(want).unwrap();
        let expected = want.strip_suffix('\n').unwrap();
        let prompt = "Once upon a time";
        let mut session = Model::load(&model, &LoadOptions { context: 64, ..Default::default() }).unwrap().session().unwrap();
        let mut ids = session.tokenize(prompt);
        let n = ids.len();
        let mut sampler = Sampler::new(0.0, 0.9, 0, 42).unwrap();
        let mut logits = session.eval(&ids, 0).unwrap();
        let mut reply = Vec::new();
        let mut prev = ids[n - 1];
        let mut pos = n;
        loop {
            let next = sampler.sample(&mut logits).unwrap() as u32;
            // generate stops before emitting a stop token (BOS ends a
            // llama2.c story) and emits the token that reaches the limit
            // without forward-passing it: the low-level loop says both.
            if session.engine.text().is_stop(next as usize) {
                break;
            }
            reply.extend_from_slice(&session.piece(prev, next).unwrap());
            prev = next;
            ids.push(next);
            if pos >= 64 {
                break;
            }
            logits = session.eval(&[next], pos).unwrap();
            pos += 1;
        }
        assert_eq!(String::from_utf8(reply).unwrap(), &expected[prompt.len()..]);

        // The prompt in one batched pass gives the same first logits as the
        // per-token walk, and the last row is what the vocabulary holds.
        let mut s = Model::load(&model, &LoadOptions { context: 64, ..Default::default() }).unwrap().session().unwrap();
        let prompt_ids = s.tokenize(prompt);
        let batched = s.eval(&prompt_ids, 0).unwrap();
        assert_eq!(batched.len(), s.engine.vocab_size());

        // Stepping back on an attention-only model re-runs a position: the
        // KV cache is the whole state, so the logits come out as before.
        let next = s.eval(&[1], prompt_ids.len()).unwrap();
        let again = s.eval(&prompt_ids[prompt_ids.len() - 1..], prompt_ids.len() - 1).unwrap();
        assert_eq!(again, batched);
        assert_eq!(s.eval(&[1], prompt_ids.len()).unwrap(), next);
        // A gap would read KV entries nobody wrote.
        assert_eq!(s.eval(&[1], prompt_ids.len() + 2).err().map(|e| e.kind()), Some(ErrorKind::InvalidInput));

        // Bad input is an Error, not a panic.
        assert_eq!(s.eval(&[], 0).err().map(|e| e.kind()), Some(ErrorKind::InvalidInput));
        assert_eq!(s.eval(&[0], 64).err().map(|e| e.kind()), Some(ErrorKind::InvalidInput));
        assert_eq!(s.eval(&[u32::MAX], 0).err().map(|e| e.kind()), Some(ErrorKind::InvalidInput));
    }

    /// LFM3's conv layers carry the last tokens' inputs, so stepping back
    /// would give wrong logits: eval refuses it, and continuing or restarting
    /// at 0 still works (restarting gives the first run's logits again).
    #[test]
    fn eval_refuses_to_step_back_a_conv_model() {
        let Some(model) = optional_golden("gguf/LFM3-1.7B-QAD-Q4_0.gguf") else { return };
        let mut s = Model::load(&model, &LoadOptions { context: 32, ..Default::default() }).unwrap().session().unwrap();
        let ids = s.tokenize("The sky is");
        let first = s.eval(&ids, 0).unwrap();
        s.eval(&[ids[0]], ids.len()).unwrap();
        let back = s.eval(&[ids[ids.len() - 1]], ids.len() - 1);
        assert_eq!(back.err().map(|e| e.kind()), Some(ErrorKind::InvalidInput));
        s.eval(&[ids[0]], ids.len() + 1).unwrap();
        assert_eq!(s.eval(&ids, 0).unwrap(), first);
    }

    /// The draft model loads with the model and a session runs more than
    /// once with it (it used to be reopened on every generate call).
    #[test]
    fn a_draft_model_loads_once_and_runs_twice() {
        let (Some(model), Some(want)) = (stories(), golden("stories15M/greedy.txt")) else { return };
        let want = std::fs::read_to_string(want).unwrap();
        let expected = want.strip_suffix('\n').unwrap();
        let prompt = "Once upon a time";
        let model = Model::load(&model, &LoadOptions { context: 64, draft: Some(model.clone()), ..Default::default() }).unwrap();
        let mut session = model.session().unwrap();
        for _ in 0..2 {
            let out = greedy_reply(&mut session, prompt, 64);
            assert_eq!(String::from_utf8(out).unwrap(), &expected[prompt.len()..]);
        }
    }

    /// A server keeps the model on one thread and runs sessions on others.
    #[test]
    fn model_and_session_cross_threads() {
        fn send_sync<T: Send + Sync>() {}
        fn send<T: Send>() {}
        send_sync::<Model>();
        send::<Session>();
    }

    /// Two sessions on one model (one copy of the weights) give the
    /// external golden's greedy text, one after the other, interleaved
    /// step by step, and on two threads at once; a dropped session's state
    /// is reused by the next.
    #[test]
    fn sessions_share_one_model() {
        let (Some(path), Some(want)) = (stories(), golden("stories15M/greedy.txt")) else { return };
        let want = std::fs::read_to_string(want).unwrap();
        let expected = &want.strip_suffix('\n').unwrap()["Once upon a time".len()..];
        let model = Model::load(&path, &LoadOptions { context: 64, ..Default::default() }).unwrap();
        let (mut a, mut b) = (model.session().unwrap(), model.session().unwrap());
        assert!(Arc::ptr_eq(a.cpu_weights(), b.cpu_weights()));
        assert_eq!(String::from_utf8(greedy_reply(&mut a, "Once upon a time", 64)).unwrap(), expected);
        assert_eq!(String::from_utf8(greedy_reply(&mut b, "Once upon a time", 64)).unwrap(), expected);

        // Interleaved: each session's KV cache is its own.
        let prompt = a.tokenize("Once upon a time");
        let mut sampler = Sampler::new(0.0, 0.9, 0, 1).unwrap();
        let mut la = a.eval(&prompt, 0).unwrap();
        b.eval(&prompt[..2], 0).unwrap();
        let mut lb = b.eval(&prompt[2..], 2).unwrap();
        let mut text = [Vec::new(), Vec::new()];
        let mut prev = [*prompt.last().unwrap(); 2];
        for pos in prompt.len()..48 {
            for (i, (s, l)) in [(&mut a, &mut la), (&mut b, &mut lb)].into_iter().enumerate() {
                let next = sampler.sample(l).unwrap() as u32;
                text[i].extend(s.piece(prev[i], next).unwrap());
                prev[i] = next;
                *l = s.eval(&[next], pos).unwrap();
            }
        }
        assert_eq!(text[0], text[1]);
        assert!(expected.as_bytes().starts_with(&text[0]), "{:?}", String::from_utf8_lossy(&text[0]));

        // Two threads at once.
        drop((a, b));
        let outs: Vec<Vec<u8>> = std::thread::scope(|scope| {
            let runs: Vec<_> = (0..2)
                .map(|_| {
                    let m = model.clone();
                    scope.spawn(move || greedy_reply(&mut m.session().unwrap(), "Once upon a time", 64))
                })
                .collect();
            runs.into_iter().map(|r| r.join().unwrap()).collect()
        });
        for out in outs {
            assert_eq!(String::from_utf8(out).unwrap(), expected);
        }
    }

    /// The GPU holds one model state: one session at a time, and a dropped
    /// session's state serves the next.
    #[cfg(feature = "vulkan")]
    #[test]
    fn gpu_makes_one_session_at_a_time() {
        let Some(path) = optional_golden("gguf/qwen2.5-0.5b-q4_0.gguf") else { return };
        let Ok(model) = Model::load(&path, &LoadOptions { backend: Backend::Gpu, context: 64, ..Default::default() }) else { return };
        let mut a = model.session().unwrap();
        assert_eq!(model.session().err().map(|e| e.kind()), Some(ErrorKind::Unsupported));
        let opts = GenerateOptions { temperature: Some(0.0), max_tokens: 16, ..Default::default() };
        let mut first = Vec::new();
        a.generate("The capital of France is", &opts, |p| {
            first.extend_from_slice(p);
            true
        })
        .unwrap();
        drop(a);
        let mut again = Vec::new();
        model
            .session()
            .unwrap()
            .generate("The capital of France is", &opts, |p| {
                again.extend_from_slice(p);
                true
            })
            .unwrap();
        assert_eq!(first, again);
    }

    /// Bad input returns an error of the right kind, not a panic.
    #[test]
    fn bad_input_returns_an_error() {
        let Some(model) = stories() else { return };
        let load = |opts: LoadOptions| Model::load(&model, &opts).err().map(|e| e.kind());
        assert_eq!(load(LoadOptions { context: 0, ..Default::default() }), Some(ErrorKind::InvalidInput));
        assert_eq!(load(LoadOptions { backend: Backend::Cpu { cores: Some(Vec::new()) }, ..Default::default() }), Some(ErrorKind::InvalidInput));
        let bad_core = crate::sys::affinity::online_cpus().map_or(4096, |c| c.iter().max().unwrap() + 1);
        assert_eq!(load(LoadOptions { backend: Backend::Cpu { cores: Some(vec![bad_core]) }, ..Default::default() }), Some(ErrorKind::InvalidInput));
        if let Some(draft) = optional_golden("gguf/smollm2-135m-q4_0.gguf") {
            assert_eq!(load(LoadOptions { draft: Some(draft), ..Default::default() }), Some(ErrorKind::InvalidInput));
        }

        let mut session = Model::load(&model, &LoadOptions { context: 64, ..Default::default() }).unwrap().session().unwrap();
        {
            let mut run = |opts: GenerateOptions| session.generate("Once upon a time", &opts, |_| true).err().map(|e| e.kind());
            assert_eq!(run(GenerateOptions { max_tokens: 0, ..Default::default() }), Some(ErrorKind::InvalidInput));
            assert_eq!(run(GenerateOptions { temperature: Some(f32::NAN), ..Default::default() }), Some(ErrorKind::InvalidInput));
            assert_eq!(run(GenerateOptions { temperature: Some(-0.5), ..Default::default() }), Some(ErrorKind::InvalidInput));
            assert_eq!(run(GenerateOptions { top_p: Some(f32::NAN), ..Default::default() }), Some(ErrorKind::InvalidInput));
            assert_eq!(run(GenerateOptions { top_p: Some(1.5), ..Default::default() }), Some(ErrorKind::InvalidInput));
        }
        assert_eq!(session.detokenize(&[u32::MAX]).err().map(|e| e.kind()), Some(ErrorKind::InvalidInput));

        // A prompt longer than the context, and a file that is no model.
        let mut short = Model::load(&model, &LoadOptions { context: 4, ..Default::default() }).unwrap().session().unwrap();
        assert_eq!(
            short.generate("Once upon a time", &GenerateOptions { max_tokens: 1, ..Default::default() }, |_| true).err().map(|e| e.kind()),
            Some(ErrorKind::InvalidInput)
        );
        let text = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        assert_eq!(Model::load(&text, &LoadOptions::default()).err().map(|e| e.kind()), Some(ErrorKind::Load));
    }
}
