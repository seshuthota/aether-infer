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
//! sampling fields are `Option`, where `None` is the family's default (a
//! duplex conversation's own options follow the same rule, except the two
//! that are not a model default: its murmurs and its offset);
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

pub use crate::audio::Audio;
use crate::chat::ThinkFilter;
pub use crate::chat::{Message, Role, Tool, ToolCall};
pub use crate::decision::{Answer, Decision, QuestionKind};
use crate::format::gguf::{Gguf, Value};
use crate::format::imatrix::Collector;
pub use crate::image::Image;
use crate::model::Transformer;
use crate::model::codec12hz::Codec;
use crate::model::config::Config;
pub use crate::model::kvcache::KvCache;
use crate::model::lfm3_audio::{EarStream, Lfm3Audio, SpeechIds};
use crate::model::lfm3_duplex::{self, Duplex as DuplexEngine, Event as DuplexStepEvent, Head, StepOut};
use crate::model::moonshine::Moonshine;
use crate::model::qwen3tts::{self, Qwen3Tts};
pub use crate::model::sampler::{Penalties, Sampler};
use crate::model::transformer::Weights;
use crate::model::vision::{Kind as VisionKind, Vision};
use crate::model::whisper::{Task, Whisper};
use crate::pool::ThreadPool;
#[cfg(feature = "hexagon")]
use crate::session::DspSession;
#[cfg(feature = "vulkan")]
use crate::session::GpuSession;
use crate::session::{Drafter, Lookup, Session as CpuSession, Text};
use crate::tokenizer::bytelevel::Tokenizer as ByteLevel;
use crate::tokenizer::spm_bpe::Tokenizer as SpmBpe;
use crate::weight::Format;
use std::fmt;
use std::io;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// What one [`Session::generate`] call did, and how long it took.
#[derive(Debug, Clone, Default)]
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
    /// Prompt tokens whose KV entries the session already held from its
    /// last generation, and did not run again.
    pub reused_tokens: usize,
    /// Tokens of the reply (an end-of-generation token not counted).
    pub reply_tokens: usize,
    /// Why the generation ended.
    pub finish: Finish,
    /// The reply's calls to [`GenerateOptions::tools`], in order (with
    /// [`Finish::ToolCalls`]); their markup is not in the emitted text.
    pub tool_calls: Vec<ToolCall>,
    /// Sampling this call did without: with prompt lookup or a draft model,
    /// which check drafts against the plain distribution, min-p and the
    /// penalties are dropped rather than refused ([`Dropped`]).
    pub dropped: Dropped,
}

/// The sampling settings a call dropped ([`Stats::dropped`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Dropped {
    pub min_p: bool,
    /// The repetition, frequency or presence penalty.
    pub penalties: bool,
}

impl Dropped {
    pub fn any(&self) -> bool {
        self.min_p || self.penalties
    }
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
        Stats { prefill_tokens: s.prefill_tokens, prefill: s.prefill, decode_tokens: s.decode_tokens, decode: s.decode, ..Stats::default() }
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

    pub(crate) fn unsupported(message: impl Into<String>) -> Error {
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
    /// The prompt on the GPU (batched), whose KV cache (and LFM3's conv
    /// states) is then copied to a CPU copy of the model, and decode on the
    /// CPU. Gemma 4 and LFM3 (the per-layer GPU path); costs a second copy
    /// of the weights in memory. Later turns prompt on the CPU.
    GpuWithCpuDecode { cores: Vec<usize> },
    /// The Hexagon DSP: the prompt batched on HMX, one DSP call per decode
    /// step. `dir` is a writable directory the DSP library is put in and
    /// loaded from (default: next to the executable); `threads` is the
    /// number of DSP threads (6 is the fastest measured).
    Dsp { dir: Option<PathBuf>, threads: u32 },
    /// The prompt on the DSP (as [`Backend::Dsp`]), whose KV cache (and
    /// LFM3's conv states) is then copied to a CPU copy of the model over
    /// `cores`, which decodes. For Gemma's DSP path (LFM3, Gemma 4): the
    /// DSP's prompt is faster than the CPU's, its decode slower. Costs a
    /// second copy of the weights in memory. Later turns prompt on the CPU.
    ///
    /// Dory2 too, its own way: a CPU session over weights in memory that the
    /// DSP reads as well, whose prompts of 32 tokens or more, later turns'
    /// included, have their matrix products there. No second copy, and all
    /// that a CPU session does (sessions beside each other, loops).
    DspWithCpuDecode { dir: Option<PathBuf>, threads: u32, cores: Vec<usize> },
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
    /// A vision encoder for image input (llama.cpp's `--mmproj` GGUF,
    /// e.g. `mmproj-Intern-Decision-0.8B-f16.gguf`): loaded once with the
    /// model, used by [`Session::decide_images`].
    pub mmproj: Option<PathBuf>,
    /// The most LM tokens one image becomes (each is 32 × 32 pixels): a
    /// larger image is scaled down to fit. The checkpoint's own processor
    /// allows 16 M pixels (16 384 tokens), far too many for a phone.
    pub image_max_tokens: usize,
    /// Runs the mmproj's encoders (LFM3-VL's vision encoder, LFM3-Audio's
    /// audio encoder) on the GPU whatever the backend runs the LM on: on
    /// the phone (Adreno 830) they are about twice as fast there as on the
    /// CPU, while the LM is faster on the CPU or the DSP. Made at load (the
    /// GPU's pipelines and matrices, about 0.7 s for LFM3-VL's). Needs the
    /// `vulkan` feature and a GPU with int8 dot products
    /// ([`ErrorKind::Unsupported`] otherwise). With [`Backend::Gpu`] and
    /// [`Backend::GpuWithCpuDecode`] the encoders run on the GPU anyway.
    pub encoders_on_gpu: bool,
    /// The element format of a CPU session's KV cache (keys and values, and
    /// a draft model's): f32, or f16 at half the memory and half the bytes
    /// attention reads per token (llama.cpp's default). The GPU and DSP
    /// paths keep their own caches and ignore this.
    pub kv_cache: KvCache,
    /// For a mixture-of-experts model (MiniCPM5) on the CPU: read the
    /// routed experts from the model file through a cache of this many
    /// bytes instead of keeping all of them mapped, so the model runs in
    /// less memory than its file (`None`: all mapped, the default). The
    /// output is the same either way; speed depends on how often a token's
    /// experts are in the cache and on the storage. A model without
    /// experts ignores it; a budget below one token's experts (16 for
    /// MiniCPM5, about 33 MB) is [`ErrorKind::InvalidInput`].
    pub expert_cache: Option<usize>,
    /// With [`LoadOptions::expert_cache`]: read the experts from this expert
    /// pack ([`Model::pack_experts`]) instead of the model file: each miss is
    /// then one read of a whole expert instead of three, which flash serves
    /// faster. Same output. A pack made from another file is
    /// [`ErrorKind::Load`].
    pub expert_pack: Option<PathBuf>,
    /// With [`LoadOptions::expert_cache`]: a trained predictor of each
    /// layer's experts (MiniCPM5: OpenBMB's
    /// `MiniCPM5-15B-A2_5B-expert_prefetch_predictor.safetensors`, 35 MB) to
    /// choose what the cache reads ahead, instead of the next layer's router
    /// on this layer's state. Same output; fewer wasted reads and waits. A
    /// file that is not a predictor of this model is [`ErrorKind::Load`];
    /// without an expert cache it is [`ErrorKind::InvalidInput`].
    pub expert_predictor: Option<PathBuf>,
    /// For a looped model (Dory2) on the CPU: how many times a token runs
    /// the model's shared middle layers, 1 to 4 (`None`: the file's own
    /// count, 4 for Dory2.0-4B; NVIDIA recommends 2). More loops answer
    /// better and cost more time and KV cache per token. A count the model
    /// does not take, or any for a model without loops, is
    /// [`ErrorKind::Load`]. [`Session::set_loops`] changes it for a session
    /// without loading again.
    pub loops: Option<usize>,
}

impl Default for LoadOptions {
    fn default() -> LoadOptions {
        LoadOptions {
            backend: Backend::default(),
            context: 4096,
            format: Format::F32,
            l2c_tokenizer: None,
            imatrix: None,
            draft: None,
            mmproj: None,
            image_max_tokens: 256,
            encoders_on_gpu: false,
            kv_cache: KvCache::F32,
            expert_cache: None,
            expert_pack: None,
            expert_predictor: None,
            loops: None,
        }
    }
}

/// What a [`LoadOptions::expert_cache`] did: [`Model::expert_cache_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExpertCacheStats {
    /// Experts a token needed that were in the cache (or on their way in).
    pub hits: u64,
    /// Experts a token needed that had to be read then.
    pub misses: u64,
    /// Experts read ahead for the next layer, before it asked.
    pub prefetched: u64,
    /// Bytes read from the model file.
    pub bytes_read: u64,
    /// Read-ahead guesses dropped before their read started (the layer
    /// chose other experts).
    pub cancelled: u64,
    /// Nanoseconds the model waited for experts to arrive from the file.
    pub wait_ns: u64,
    /// Chosen experts left unused because they missed (only with the
    /// opt-in `AETHER_EXPERT_SKIP`, which changes the output).
    pub skipped: u64,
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
    /// The vision encoder from [`LoadOptions::mmproj`].
    vision: Option<Arc<Vision>>,
    /// LFM3-Audio's audio encoder, depth decoder and codec, from an audio
    /// [`LoadOptions::mmproj`].
    audio: Option<Arc<Lfm3Audio>>,
    /// Tokens a text reply never samples: LFM3-Audio's speech placeholders
    /// and its switches to speech (`suppress_audio_out`, `suppress_mixed`).
    suppress: Vec<usize>,
    /// With a GPU or DSP model and an mmproj: the CPU threads the encoders
    /// run on (made at the first image or clip), on `media_cores`.
    media_pool: Mutex<Option<ThreadPool>>,
    media_cores: Vec<usize>,
    /// With [`LoadOptions::encoders_on_gpu`] on a CPU or DSP model: the
    /// encoders on the GPU.
    #[cfg(feature = "vulkan")]
    media_gpu: Option<Mutex<MediaGpu>>,
    /// The engine loaded with the model, or one a dropped session left,
    /// ready for the next session. The GPU and the DSP have only the one;
    /// on the CPU it saves allocating a KV cache again.
    idle: Mutex<Option<Idle>>,
}

impl Shared {
    /// The encoders' threads for a GPU or DSP model ([`Shared::media_pool`]
    /// field), made on first use.
    fn media_pool(&self) -> Result<std::sync::MutexGuard<'_, Option<ThreadPool>>, Error> {
        let mut g = self.media_pool.lock().unwrap_or_else(|p| p.into_inner());
        if g.is_none() && self.media_cores.len() > 1 {
            *g = Some(ThreadPool::new(&self.media_cores).map_err(|e| Error::backend(e.to_string()))?);
        }
        Ok(g)
    }
}

struct CpuParts {
    config: Config,
    weights: Arc<Weights>,
    cores: Option<Vec<usize>>,
    kv: KvCache,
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
        // A DFlash2 drafter (`general.architecture = dflash`) runs on the
        // DSP beside LFM3; a standalone draft model runs on the CPU.
        let is_dflash = match &opts.draft {
            None => false,
            Some(p) if p.extension().is_some_and(|e| e == "gguf") => {
                let g = Gguf::open(p).map_err(|e| Error::load(p, e))?;
                g.get("general.architecture").and_then(Value::as_str) == Some("dflash")
            }
            Some(_) => false,
        };
        if opts.draft.is_some() {
            match (&opts.backend, is_dflash) {
                (Backend::Cpu { .. }, false) => {}
                (Backend::Dsp { .. }, true) => {}
                (Backend::Cpu { .. }, true) => {
                    return Err(Error::unsupported("a DFlash2 drafter runs on the DSP backend only (with LFM3 on the DSP)"));
                }
                (Backend::Dsp { .. }, false) => {
                    return Err(Error::unsupported("the DSP backend takes a DFlash2 drafter (general.architecture = dflash) only"));
                }
                _ => return Err(Error::unsupported("a draft model runs on the CPU or DSP backend only")),
            }
        }
        let engine = load_engine(path, opts)?;
        let (vision, audio) = match &opts.mmproj {
            None => (None, None),
            Some(p) => {
                let g = Gguf::open(p).map_err(|e| Error::load(p, e))?;
                if Lfm3Audio::is_audio(&g) {
                    if !engine.text().is_lfm3() {
                        return Err(Error::invalid("an LFM3-Audio mmproj (lfm3a) goes with an LFM3-Audio model"));
                    }
                    let a = Lfm3Audio::load(&g).map_err(|e| Error::load(p, e))?;
                    if a.encoder.lm_dim != engine.config().dim {
                        return Err(Error::invalid(format!(
                            "the audio encoder gives {}-wide tokens, the model takes {}",
                            a.encoder.lm_dim,
                            engine.config().dim
                        )));
                    }
                    (None, Some(Arc::new(a)))
                } else {
                    drop(g);
                    if opts.image_max_tokens == 0 {
                        return Err(Error::invalid("image_max_tokens must be at least 1"));
                    }
                    let v = Vision::load(p, opts.image_max_tokens).map_err(|e| Error::load(p, e))?;
                    match v.kind {
                        VisionKind::Qwen3Vl if engine.config().mrope == [0; 3] => {
                            return Err(Error::unsupported(
                                "this model takes no images (no multimodal RoPE): a qwen3vl_merger mmproj goes with a Qwen3.5 model",
                            ));
                        }
                        VisionKind::Lfm3Vl if !engine.text().is_lfm3() => {
                            return Err(Error::invalid("an LFM3-VL mmproj (lfm3vl) goes with an LFM3-VL model"));
                        }
                        _ => {}
                    }
                    if v.out_dim != engine.config().dim {
                        return Err(Error::invalid(format!("the vision encoder gives {}-wide tokens, the model takes {}", v.out_dim, engine.config().dim)));
                    }
                    (Some(Arc::new(v)), None)
                }
            }
        };
        let suppress = match &audio {
            Some(_) => {
                let ids = SpeechIds::find(&|t| engine.text().token_id(t)).map_err(Error::invalid)?;
                vec![ids.audio, ids.audio_out, ids.audio_start, ids.mixed_start]
            }
            None => Vec::new(),
        };
        let draft = if is_dflash {
            None
        } else {
            match &opts.draft {
                None => None,
                Some(p) => {
                    let mut d = CpuSession::open(p, None, opts.context, opts.format, None).map_err(|e| Error::load(p, e))?;
                    kv_fits(&d.model.config, opts.kv_cache)?;
                    d.model.set_kv_type(opts.kv_cache);
                    let (target, draft) = (engine.vocab_size(), d.model.config.vocab_size);
                    if draft != target {
                        return Err(Error::invalid(format!("the draft model's vocabulary has {draft} tokens, the model's {target}")));
                    }
                    Some(Drafter::new(d))
                }
            }
        };
        let cpu = match (&engine, &opts.backend) {
            (Engine::Cpu(s), Backend::Cpu { .. } | Backend::DspWithCpuDecode { .. }) => {
                let cores = match &opts.backend {
                    Backend::DspWithCpuDecode { cores, .. } => Some(cores.clone()),
                    Backend::Cpu { cores } => cores.clone(),
                    _ => None,
                };
                let parts = |m: &Transformer| (m.config.clone(), Arc::clone(&m.weights));
                let (config, weights) = parts(&s.model);
                Some(CpuParts { config, weights, cores, kv: opts.kv_cache, draft: draft.as_ref().map(|d| parts(&d.model)) })
            }
            _ => None,
        };
        let on_gpu_anyway = matches!(opts.backend, Backend::Gpu | Backend::GpuWithCpuDecode { .. });
        if opts.encoders_on_gpu && !cfg!(feature = "vulkan") {
            return Err(Error::unsupported("encoders_on_gpu needs the vulkan feature"));
        }
        #[cfg(feature = "vulkan")]
        let media_gpu = if opts.encoders_on_gpu && !on_gpu_anyway && (vision.is_some() || audio.is_some()) {
            Some(Mutex::new(MediaGpu::new(vision.as_deref(), audio.as_deref())?))
        } else {
            None
        };
        let _ = on_gpu_anyway;
        let shared = Shared {
            text: Arc::clone(engine.text_arc()),
            summary: summary(&engine, draft.as_ref()),
            seq_len: engine.seq_len(),
            vocab_size: engine.vocab_size(),
            cpu,
            vision,
            audio,
            suppress,
            media_pool: Mutex::new(None),
            media_cores: match &opts.backend {
                Backend::Cpu { cores: Some(c) } => c.clone(),
                Backend::GpuWithCpuDecode { cores } | Backend::GpuWithCpuPrompt { cores } | Backend::DspWithCpuDecode { cores, .. } => cores.clone(),
                _ => (0..std::thread::available_parallelism().map_or(1, |n| n.get())).collect(),
            },
            #[cfg(feature = "vulkan")]
            media_gpu,
            idle: Mutex::new(Some(Idle { engine, draft })),
        };
        Ok(Model { shared: Arc::new(shared) })
    }

    /// The token ids for `text`, with whatever start token the family adds
    /// (BOS for llama2.c, Gemma 3 and Gemma 4, none for the byte-level BPE
    /// models).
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

    /// What the [`LoadOptions::expert_cache`] did since the model was
    /// loaded or [`Model::reset_expert_cache_stats`] (summed over its
    /// sessions); `None` without one.
    pub fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        let s = self.shared.cpu.as_ref()?.weights.experts.as_ref()?.stats()?;
        Some(ExpertCacheStats {
            hits: s.hits,
            misses: s.misses,
            prefetched: s.prefetched,
            bytes_read: s.bytes_read,
            cancelled: s.cancelled,
            wait_ns: s.wait_ns,
            skipped: s.skipped,
        })
    }

    /// Writes the expert pack of the mixture-of-experts model at `model`
    /// to `out` ([`LoadOptions::expert_pack`]): its routed experts with each
    /// expert's matrices side by side (8.2 GB for MiniCPM5 Q4_K_M), made once,
    /// offline or at install. [`ErrorKind::InvalidInput`] for a model without
    /// experts.
    pub fn pack_experts(model: impl AsRef<Path>, out: impl AsRef<Path>) -> Result<(), Error> {
        let model = model.as_ref();
        let (_, w, _) = crate::model::gguf::load(model, 1).map_err(|e| Error::load(model, e))?;
        let x = w.experts.as_ref().ok_or_else(|| Error::new(ErrorKind::InvalidInput, format!("{} has no experts to pack", model.display())))?;
        x.write_pack(out.as_ref()).map_err(|e| Error::load(out.as_ref(), e))
    }

    /// Zeroes [`Model::expert_cache_stats`].
    pub fn reset_expert_cache_stats(&self) {
        if let Some(x) = self.shared.cpu.as_ref().and_then(|c| c.weights.experts.as_ref()) {
            x.reset_stats();
        }
    }

    /// Tokens in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.shared.vocab_size
    }

    /// The conversation `messages` in the model family's chat template,
    /// ready for the assistant's next message: what [`Session::chat`] runs.
    /// Supported: ChatML (Qwen2.5, with Qwen's default system message, and
    /// SmolLM2), LFM3, Gemma 3 and Gemma 4, text only, each checked against HF
    /// `apply_chat_template`. `thinking` is the template's reasoning switch
    /// (`None`: the family's default). A llama2.c model has no template
    /// ([`ErrorKind::Unsupported`]); no messages is
    /// [`ErrorKind::InvalidInput`].
    pub fn render_chat(&self, messages: &[Message], thinking: Option<bool>) -> Result<String, Error> {
        render_chat(&self.shared.text, self.shared.audio.is_some(), messages, &[], thinking)
    }

    /// [`Model::render_chat`] with `tools` the model may call (and messages
    /// that may carry calls and results): [`ErrorKind::Unsupported`] for a
    /// template whose tools the engine does not render.
    pub fn render_chat_with_tools(&self, messages: &[Message], tools: &[Tool], thinking: Option<bool>) -> Result<String, Error> {
        render_chat(&self.shared.text, self.shared.audio.is_some(), messages, tools, thinking)
    }

    /// Whether the engine renders this model's tools ([`GenerateOptions::tools`]).
    pub fn has_tools(&self) -> bool {
        self.shared.audio.is_none() && self.shared.text.has_tools()
    }

    /// Whether `token` ends a generation: the family's end-of-text and
    /// end-of-turn tokens (BOS for llama2.c, which starts a new story).
    pub fn is_eog(&self, token: u32) -> bool {
        self.shared.text.is_stop(token as usize)
    }

    /// Every token [`Model::is_eog`] accepts.
    pub fn eog_tokens(&self) -> Vec<u32> {
        self.shared.text.stop_tokens().into_iter().map(|t| t as u32).collect()
    }

    /// Whether the model was loaded with an audio encoder (LFM3-Audio with
    /// its mmproj, [`LoadOptions::mmproj`]): its chats take audio
    /// ([`Message::user_with_audio`]), and [`Transcriber::from_model`] and
    /// [`Synthesizer::from_model`] run on it.
    pub fn has_audio(&self) -> bool {
        self.shared.audio.is_some()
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
        self.open(None)
    }

    /// A new CPU session whose threads run on `cores`, one each (the
    /// thread that calls this is pinned to the fastest of them and does the
    /// first share), instead of the model's [`Backend::Cpu`] cores. A server
    /// gives each of its slots cores of its own this way, so slots that
    /// generate at the same time do not spin on the same cores. The other
    /// backends are [`ErrorKind::Unsupported`]; no cores is
    /// [`ErrorKind::InvalidInput`].
    pub fn session_on(&self, cores: &[usize]) -> Result<Session, Error> {
        if self.shared.cpu.is_none() {
            return Err(Error::unsupported("only a cpu session runs on cores of its own"));
        }
        if cores.is_empty() {
            return Err(Error::invalid("a session needs at least one core"));
        }
        self.open(Some(cores))
    }

    fn open(&self, cores: Option<&[usize]>) -> Result<Session, Error> {
        let (engine, draft) = self.engine(cores)?;
        Ok(Session { shared: Arc::clone(&self.shared), engine: ManuallyDrop::new(engine), draft, history: Vec::new(), images: Vec::new() })
    }

    /// The engine a new session runs: the idle one when there is one, else a
    /// fresh model state on the CPU (or the GPU / the DSP, when loaded
    /// there). Taken out of the model's idle slot here; the session puts it
    /// back when it drops.
    fn engine(&self, cores: Option<&[usize]>) -> Result<(Engine, Option<Drafter>), Error> {
        let pool = |c: &[usize]| ThreadPool::new(c).map_err(|e| Error::new(ErrorKind::Backend, format!("the session's threads: {e}")));
        // Made before the idle engine is taken, so a failure loses nothing.
        let mut own = cores.map(pool).transpose()?;
        let idle = self.shared.idle.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Idle { mut engine, draft } = match (idle, &self.shared.cpu) {
            (Some(idle), _) => idle,
            (None, Some(cpu)) => {
                let mut model = Transformer::on_kv(cpu.config.clone(), Arc::clone(&cpu.weights), cpu.kv);
                // A new engine gets the model's cores unless it has its own.
                if let (None, Some(c)) = (&own, &cpu.cores) {
                    own = Some(pool(c)?);
                }
                if let Some(p) = own.take() {
                    model.set_pool(p);
                }
                let engine = Engine::Cpu(CpuSession { model, text: Arc::clone(&self.shared.text), lookup_fixed: false });
                Idle { engine, draft: cpu.draft.as_ref().map(|(c, w)| Drafter::on(Transformer::on_kv(c.clone(), Arc::clone(w), cpu.kv))) }
            }
            (None, None) => return Err(Error::unsupported("this backend runs one session at a time; drop the other session first")),
        };
        // An idle engine (the one loaded with the model, or a dropped
        // session's) keeps its KV cache and changes cores.
        #[allow(irrefutable_let_patterns)]
        if let Engine::Cpu(s) = &mut engine {
            if let Some(p) = own {
                s.model.set_pool(p);
            }
            // As loaded, whatever the last session set.
            if let Some(cpu) = &self.shared.cpu
                && let Some(n) = cpu.weights.looped.as_ref().map(|l| l.loops(&cpu.config))
                && s.model.loops() != Some(n)
            {
                s.model.set_loops(n);
            }
        }
        Ok((engine, draft))
    }
}

/// What a [`DuplexSession`] hands back for one step or for the end of the
/// audio: the model's reply and murmurs, and the conversation's turns.
#[derive(Debug, Clone, PartialEq)]
pub enum DuplexEvent {
    /// 24 kHz mono samples from the model: a reply's frame, a backchannel
    /// clip's row, or a tail the codec was holding back. A backchannel's
    /// samples are already scaled by [`DuplexOptions::bc_gain`], as the
    /// reference's `on_step` hands them over.
    Audio(Vec<f32>),
    /// One text token of a reply, in order. Decode a turn's with
    /// [`DuplexSession::detokenize`].
    Text(u32),
    /// A turn opened at this frame (80 ms each); `backchannel` marks a
    /// murmur.
    TurnStart { frame: usize, backchannel: bool },
    /// A turn closed: where it started, where it ended (`None`: the audio
    /// ran out or a text token closed the turn; [`DuplexSession::is_closed`]
    /// tells them apart), whether the model ended it itself, and its stop
    /// reading `r` (NaN unless a stop frame ended it).
    TurnEnd { start: usize, end: Option<usize>, backchannel: bool, by_itself: bool, r: f32 },
    /// A listening step's readings, as the reference's own log records them.
    Listening(Listening),
}

/// A listening step's readings ([`DuplexEvent::Listening`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Listening {
    pub frame: usize,
    /// `p(<|mixed_start|>)`: an answer above [`DuplexOptions::start_over`].
    pub p_start: f32,
    /// The model's `p(<|audio_start|>)` (the reference logs it beside
    /// `p_start`).
    pub p_audio_start: f32,
    /// The backchannel reading after its gates (the ear head's) or the
    /// model's own.
    pub p_bc: f32,
    pub started: bool,
    pub backchannel: bool,
}

/// What a [`DuplexSession`] is run with; `None` takes the sidecar's value,
/// which is the reference's champion.
#[derive(Debug, Clone)]
pub struct DuplexOptions {
    /// The sampler's seed (`0` is a seed too here: the reference's default).
    pub seed: Option<u64>,
    /// An answer opens above this `p_start`.
    pub start_over: Option<f32>,
    /// A frame ends the speech at this `r` or above.
    pub end_over: Option<f32>,
    /// Murmurs at all; off, the model still logs its readings. Not a
    /// sidecar setting: the reference's champion murmurs.
    pub backchannels: bool,
    /// A murmur's clip plays at this gain.
    pub bc_gain: Option<f32>,
    /// The text sampler's repetition penalty.
    pub text_penalty: Option<f32>,
    /// The speech samplers' top-k; 1 is the argmax, the reference's `greedy`
    /// test input, which is how the engine's output is compared with it.
    pub speech_top_k: Option<usize>,
    /// The listening offset (`u(k − offset)`); the reference's 1, and the
    /// only value the engine runs so far ([`ErrorKind::Unsupported`]
    /// otherwise).
    pub offset: usize,
}

impl Default for DuplexOptions {
    fn default() -> DuplexOptions {
        DuplexOptions { seed: None, start_over: None, end_over: None, backchannels: true, bc_gain: None, text_penalty: None, speech_top_k: None, offset: 1 }
    }
}

/// The settings a [`DuplexSession`] runs with: the sidecar's (the
/// reference's champion) with the caller's overrides applied, for logging
/// beside the turns.
#[derive(Debug, Clone, Copy)]
pub struct DuplexSettings {
    pub start_over: f32,
    pub end_over: f32,
    pub bc_over: Option<f32>,
    pub bc_gain: f32,
    pub bc_refractory: usize,
    pub text_penalty: f32,
    pub speech_top_k: usize,
    pub seed: u64,
    pub offset: usize,
    pub backchannels: bool,
    /// Whether the sidecar carries an ear head (the reference's murmurs).
    pub has_head: bool,
}

impl Drop for DuplexSession {
    fn drop(&mut self) {
        // SAFETY: the engine is not used after this, and drop runs once.
        let engine = unsafe { ManuallyDrop::take(&mut self.lm) };
        let mut idle = self.model.shared.idle.lock().unwrap_or_else(|e| e.into_inner());
        if idle.is_none() {
            *idle = Some(Idle { engine, draft: self.draft.take() });
        }
    }
}

/// A full-duplex conversation: 16 kHz audio in, text tokens and 24 kHz audio
/// out, one 80 ms step at a time, on LFM3-Audio with its audio mmproj and
/// the reference's sidecar (`duplex.json`, next to `earhead.safetensors`).
///
/// The reference is `duplex/conversation.py`'s `converse`; the engine is
/// `model/lfm3_duplex.rs`. The audio in is the user's microphone or a file
/// at 16 kHz; pushes may be any length (the front end buffers its 80 ms).
/// The conversation listens, answers when the start reading passes its bar,
/// speaks, and murmurs when the ear head hears a short acknowledgement
/// (`backchannels`).
pub struct DuplexSession {
    model: Model,
    /// The LM's own state, taken from the model's idle slot and returned to
    /// it when the session drops.
    lm: ManuallyDrop<Engine>,
    /// A draft model the loaded model carried; unused by a conversation,
    /// kept to go back with the engine.
    draft: Option<Drafter>,
    engine: DuplexEngine,
    /// The ids a turn's text never shows (the speech markers, the turn's
    /// ends): `eval/demo.py`'s `skip_special_tokens=True`.
    special: Vec<u32>,
    ear: EarStream,
    media: Arc<Lfm3Audio>,
    settings: DuplexSettings,
    /// The model closed the turn: the reference's `TURN_CLOSED`.
    closed: bool,
    /// The audio ran out: the session takes nothing more.
    finished: bool,
}

impl DuplexSession {
    /// Opens a conversation on `model` (an LFM3-Audio model with its audio
    /// mmproj, loaded as [`Model`]) from the sidecar `sidecar`
    /// (`duplex.json`; the ear head's weights are `earhead.safetensors` in
    /// the same directory). The CPU runs it for now. A model without a
    /// speech generator, or a sidecar without a prompt, is
    /// [`ErrorKind::Unsupported`] or [`ErrorKind::Load`].
    pub fn open(model: &Model, sidecar: impl AsRef<Path>, opts: &DuplexOptions) -> Result<DuplexSession, Error> {
        let sidecar = sidecar.as_ref();
        let Some(media) = &model.shared.audio else {
            return Err(Error::unsupported("a duplex session needs an LFM3-Audio model with its audio mmproj (LoadOptions::mmproj)"));
        };
        if media.speech.is_none() {
            return Err(Error::unsupported("this mmproj has no speech generator (clip.has_gen_audio_encoder)"));
        }
        let (mut o, mut tables) = lfm3_duplex::load_sidecar(sidecar).map_err(|e| Error::load(sidecar, e))?;
        if let Some(v) = opts.seed {
            o.seed = v;
        }
        if let Some(v) = opts.start_over {
            o.start_over = v;
        }
        if let Some(v) = opts.end_over {
            o.end_over = v;
        }
        if let Some(v) = opts.bc_gain {
            o.bc_gain = v;
        }
        if let Some(v) = opts.text_penalty {
            o.text_penalty = v;
        }
        if let Some(v) = opts.speech_top_k {
            o.speech_top_k = v;
        }
        o.backchannels = opts.backchannels;
        o.offset = opts.offset;
        if tables.prompt.is_empty() {
            return Err(Error::load(sidecar, io::Error::new(io::ErrorKind::InvalidData, "no prompt: remake it with tools/make_lfm3_duplex_sidecar.py")));
        }
        let has_head = tables.head.is_some();
        let head = match tables.head.take() {
            Some(params) => {
                let path = sidecar.parent().unwrap_or_else(|| Path::new(".")).join("earhead.safetensors");
                Some(Head::load(&path, params).map_err(|e| Error::load(&path, e))?)
            }
            None => None,
        };
        if o.offset != 1 {
            return Err(Error::unsupported("the duplex session's offset is 1 for now"));
        }
        let context = model.context();
        if context <= lfm3_duplex::CONTEXT_ROOM + tables.prompt.len() {
            return Err(Error::invalid(format!(
                "a context of {context} leaves no room for a conversation: it needs more than {} positions",
                lfm3_duplex::CONTEXT_ROOM + tables.prompt.len()
            )));
        }
        if !(o.text_penalty.is_finite() && o.text_penalty > 0.0) {
            return Err(Error::invalid(format!("the text repetition penalty must be finite and > 0, not {}", o.text_penalty)));
        }
        if !(o.speech_penalty.is_finite() && o.speech_penalty > 0.0) {
            return Err(Error::load(sidecar, io::Error::new(io::ErrorKind::InvalidData, "the sidecar's speech penalty must be > 0")));
        }
        if !(o.speech_temperature.is_finite() && o.speech_temperature >= 0.0) || o.speech_top_k == 0 {
            return Err(Error::load(sidecar, io::Error::new(io::ErrorKind::InvalidData, "the sidecar's speech sampling is not usable")));
        }
        for (name, v) in [("start_over", o.start_over), ("end_over", o.end_over), ("bc_gain", o.bc_gain)] {
            if !v.is_finite() {
                return Err(Error::invalid(format!("{name} must be finite, not {v}")));
            }
        }
        let ids = SpeechIds::find(&|t| model.shared.text.token_id(t)).map_err(Error::unsupported)?;
        let (lm, draft) = model.engine(None)?;
        let lm = ManuallyDrop::new(lm);
        let on_dsp = || {
            #[cfg(feature = "hexagon")]
            if let Engine::Dsp(s) = &*lm {
                // LFM3 runs on Gemma's DSP path, which gives the hidden state.
                return s.model.hidden().is_some();
            }
            false
        };
        let on_gpu = || {
            #[cfg(feature = "vulkan")]
            if let Engine::Gpu(s) = &*lm {
                // LFM3's per-layer GPU path, whose steps stay on the GPU.
                return s.model.hidden().is_some() && s.decode.is_none();
            }
            false
        };
        if !matches!(&*lm, Engine::Cpu(_)) && !on_dsp() && !on_gpu() {
            return Err(Error::unsupported("a duplex session runs on the cpu, the gpu (its decode there) or the dsp backend"));
        }
        let settings = DuplexSettings {
            start_over: o.start_over,
            end_over: o.end_over,
            bc_over: o.bc_over,
            bc_gain: o.bc_gain,
            bc_refractory: o.bc_refractory,
            text_penalty: o.text_penalty,
            speech_top_k: o.speech_top_k,
            seed: o.seed,
            offset: o.offset,
            backchannels: o.backchannels,
            has_head,
        };
        let mut special: Vec<u32> = [ids.audio, ids.audio_out, ids.audio_start, ids.mixed_start, ids.text_end, ids.eos].map(|i| i as u32).to_vec();
        special.extend(model.eog_tokens());
        special.sort_unstable();
        special.dedup();
        let prompt = std::mem::take(&mut tables.prompt);
        let ear = media.encoder.ear_stream();
        let engine = DuplexEngine::new(Arc::clone(media), ids, o, tables, head, &prompt, context);
        Ok(DuplexSession { model: model.clone(), lm, draft, engine, ear, media: Arc::clone(media), special, settings, closed: false, finished: false })
    }

    /// Feeds 16 kHz mono samples (any number of them) and returns everything
    /// the steps they complete produced, in order. After the model closes
    /// the conversation ([`DuplexSession::is_closed`]) later pushes do
    /// nothing.
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<DuplexEvent>, Error> {
        if self.closed || self.finished || self.engine.is_full() {
            return Ok(Vec::new());
        }
        // The front end calls back once per 80 ms row it completes; the rows
        // are stepped after, so the session's own fields are not borrowed
        // twice.
        let mut rows: Vec<(Vec<f32>, f32)> = Vec::new();
        self.ear.push(&self.media.mel, &self.media.encoder, samples, None, &mut |_, row, rms| rows.push((row.to_vec(), rms)));
        let mut out = Vec::new();
        for (row, rms) in rows {
            if self.engine.is_full() {
                // The context's last positions stay free: the conversation
                // ends here, cleanly (`eval/live.py`'s `CONTEXT_ROOM`); call
                // `finish` for the tail and the open turns.
                break;
            }
            #[cfg_attr(not(any(feature = "hexagon", feature = "vulkan")), allow(unused_variables))]
            let DuplexSession { lm, engine: flow, model, .. } = self;
            let step = match &mut **lm {
                Engine::Cpu(cpu) => flow.step(&mut cpu.model, &row, rms, None).map_err(Error::invalid)?,
                #[cfg(feature = "hexagon")]
                Engine::Dsp(s) => {
                    // The depth decoder and the codec on the media pool.
                    let guard = model.shared.media_pool()?;
                    let mut dsp = DspLm { s, pool: guard.as_ref() };
                    flow.step(&mut dsp, &row, rms, None).map_err(Error::invalid)?
                }
                #[cfg(feature = "vulkan")]
                Engine::Gpu(s) => {
                    let guard = model.shared.media_pool()?;
                    let mut gpu = GpuLm { s, pool: guard.as_ref() };
                    flow.step(&mut gpu, &row, rms, None).map_err(Error::invalid)?
                }
                #[allow(unreachable_patterns)]
                _ => unreachable!("a duplex session opens on the cpu, the gpu or the dsp engine"),
            };
            events(&mut out, step);
            if flow.is_closed() {
                self.closed = true;
                break;
            }
        }
        Ok(out)
    }

    /// The frame the audio ends at, when the caller knows it (an offline
    /// file): the reference's offline loop hears its last listening row but
    /// does not read it, so its log has one reading fewer than its steps. A
    /// live stream leaves this unset and reads every row.
    pub fn set_audio_end(&mut self, frame: usize) {
        self.engine.set_last(frame);
    }

    /// The end of the audio: the codec's held-back tail, the turns that were
    /// still open, and nothing after. Idempotent.
    pub fn finish(&mut self) -> Result<Vec<DuplexEvent>, Error> {
        if self.finished {
            return Ok(Vec::new());
        }
        self.finished = true;
        let mut out = Vec::new();
        events(&mut out, self.engine.finish());
        Ok(out)
    }

    /// Whether the conversation has filled its context, all but the last
    /// 256 positions (`eval/live.py`'s stop rule): later pushes do nothing,
    /// and [`DuplexSession::finish`] gives the tail and closes the open
    /// turns. A longer conversation needs a larger [`LoadOptions::context`].
    pub fn is_full(&self) -> bool {
        self.engine.is_full()
    }

    /// The LM positions the conversation has used so far: about 25 a second
    /// (two rows a step, a text slot one more). The conversation ends at
    /// [`DuplexSession::context`] less 256 ([`DuplexSession::is_full`]), so
    /// the two give the time left.
    pub fn positions(&self) -> usize {
        self.engine.positions()
    }

    /// The LM positions the conversation may use ([`LoadOptions::context`]).
    pub fn context(&self) -> usize {
        self.engine.context()
    }

    /// The settings this session runs with.
    pub fn settings(&self) -> DuplexSettings {
        self.settings
    }

    /// Whether the model ended the conversation (a text slot closed the
    /// turn): the reference's `TURN_CLOSED`.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// The frame index of the next step (the reference's `seq.k`): after a
    /// run it is the conversation's length in 80 ms frames, which the
    /// reference's live log writes as `frames` (and `two_sided` as the
    /// stereo WAV's length).
    pub fn frame(&self) -> usize {
        self.engine.frame()
    }

    /// The step's length: 80 ms.
    pub fn step_seconds(&self) -> f32 {
        0.08
    }

    /// 24 kHz, the codec's rate for [`DuplexEvent::Audio`].
    pub fn sample_rate(&self) -> u32 {
        24_000
    }

    /// 16 kHz, what [`DuplexSession::push`] takes.
    pub fn input_rate(&self) -> u32 {
        16_000
    }

    /// A turn's text tokens as text, as `eval/demo.py` writes it
    /// (`tokenizer.decode(tokens, skip_special_tokens=True).strip()`).
    pub fn detokenize(&self, tokens: &[u32]) -> Result<String, Error> {
        let text: Vec<u32> = tokens.iter().copied().filter(|t| self.special.binary_search(t).is_err()).collect();
        let bytes = self.model.detokenize(&text)?;
        Ok(String::from_utf8_lossy(&bytes).trim().to_string())
    }
}

/// A step's output as events: the listening reading, then the audio, the
/// text and the turn events in the engine's own order. Audio comes before
/// the step's turns because it is made before they are decided (an
/// overlay's last row plays while its murmur is still open, and a stop
/// frame's flush belongs to the turn it closes).
fn events(out: &mut Vec<DuplexEvent>, step: StepOut) {
    if let Some(l) = step.listening {
        out.push(DuplexEvent::Listening(Listening {
            frame: l.frame,
            p_start: l.p_start,
            p_audio_start: l.p_audio_start,
            p_bc: l.p_bc,
            started: l.started,
            backchannel: l.backchannel,
        }));
    }
    if !step.audio.is_empty() {
        out.push(DuplexEvent::Audio(step.audio));
    }
    for t in step.text {
        out.push(DuplexEvent::Text(t));
    }
    for e in step.events {
        out.push(match e {
            DuplexStepEvent::TurnStart { frame, backchannel } => DuplexEvent::TurnStart { frame, backchannel },
            DuplexStepEvent::TurnEnd { start, end, backchannel, by_itself, r } => DuplexEvent::TurnEnd { start, end, backchannel, by_itself, r },
        });
    }
}

/// What [`Transcriber::transcribe`] is asked for.
#[derive(Debug, Clone, Default)]
pub struct TranscribeOptions {
    /// The spoken language's code (`"en"`, `"de"`, … — see
    /// [`Transcriber::languages`]); `None` detects it from the first 30 s.
    pub language: Option<String>,
    /// Translate the speech into English instead of transcribing it.
    pub translate: bool,
}

/// A stretch of a transcript: its times in seconds from the clip's start
/// and its text.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// What [`Transcriber::transcribe`] heard.
#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    /// The whole text, the segments' in order.
    pub text: String,
    /// The language's code, given or detected.
    pub language: String,
    pub segments: Vec<TranscriptSegment>,
    pub elapsed: Duration,
}

impl Transcript {
    /// As JSON: `{"text": …, "language": …, "segments": [{"start": s,
    /// "end": s, "text": …}, …], "elapsed_ms": ms}` (the C ABI's and the
    /// server's form).
    pub fn to_json(&self) -> String {
        use crate::format::json::{python_float, python_string};
        let mut o = String::from("{\"text\": ");
        python_string(&mut o, &self.text);
        o.push_str(", \"language\": ");
        python_string(&mut o, &self.language);
        o.push_str(", \"segments\": [");
        for (i, s) in self.segments.iter().enumerate() {
            if i > 0 {
                o.push_str(", ");
            }
            o.push_str(&format!("{{\"start\": {}, \"end\": {}, \"text\": ", python_float(s.start), python_float(s.end)));
            python_string(&mut o, &s.text);
            o.push('}');
        }
        o.push_str(&format!("], \"elapsed_ms\": {}}}", python_float(self.elapsed.as_secs_f64() * 1e3)));
        o
    }
}

/// What [`Synthesizer::speak`] is asked for. `None` fields are the
/// model's defaults (the reference's: top-k 50 at temperature 0.9, a
/// repetition penalty of 1.05).
#[derive(Debug, Clone, Default)]
pub struct SpeakOptions {
    /// One of [`Synthesizer::voices`] (case does not matter); `None` is the
    /// first.
    pub voice: Option<String>,
    /// One of [`Synthesizer::languages`], or its ISO 639-1 code (`"en"`,
    /// `"zh"`, …); `None` lets the model tell from the text.
    pub language: Option<String>,
    /// For the first code of each frame and for the other 15 alike; 0 is
    /// greedy.
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    /// The sampler's seed; 0 takes one from the clock.
    pub seed: u64,
    /// The longest audio to make, in seconds; `None` is what the context
    /// holds (about two and a half minutes, less a long text's prompt).
    pub max_seconds: Option<f64>,
    /// How much audio each callback gets after the first (which comes
    /// after one 80 ms frame, for the shortest wait), in milliseconds;
    /// `None` is 320.
    pub chunk_ms: Option<u32>,
}

/// LFM3-Audio's speech sampling, per codebook: temperature, top-k, top-p,
/// and the repetition penalty over the codebook's last 4096 frames.
#[derive(Debug, Clone, Copy)]
struct SpeechSampling {
    temperature: f32,
    top_k: usize,
    top_p: f32,
    penalty: f32,
    seed: u64,
}

/// What [`Session::chat_speech`] streams.
#[derive(Debug, Clone, Copy)]
pub enum SpeechEvent<'a> {
    /// A piece of the reply's text (UTF-8 bytes; a character may span two).
    Text(&'a [u8]),
    /// Samples of the reply's speech, 24 kHz mono in [-1, 1].
    Audio(&'a [f32]),
}

/// ISO 639-1 codes for the languages Qwen3-TTS names in full.
const LANGUAGE_CODES: [(&str, &str); 10] = [
    ("en", "english"),
    ("zh", "chinese"),
    ("de", "german"),
    ("it", "italian"),
    ("pt", "portuguese"),
    ("es", "spanish"),
    ("ja", "japanese"),
    ("ko", "korean"),
    ("fr", "french"),
    ("ru", "russian"),
];

/// Positions the talker's KV cache holds: prompt rows plus frames (12.5 a
/// second), about 2.7 minutes of audio; 470 MB of f32 cache.
const SPEAK_CONTEXT: usize = 2048;

/// A speech synthesizer: Qwen3-TTS 12 Hz (0.6B CustomVoice: nine preset
/// voices, ten languages), from its checkpoint directory (`config.json`,
/// `model.safetensors`, `vocab.json`, `merges.txt`,
/// `tokenizer_config.json`, and the codec in `speech_tokenizer/`). The
/// audio is 24 kHz mono.
///
/// Like [`Transcriber`] it is a cheap clone, `Send` and `Sync`; calls take
/// turns on its threads.
///
/// ```no_run
/// use aether::{Backend, SpeakOptions, Synthesizer};
///
/// # fn main() -> Result<(), aether::Error> {
/// let tts = Synthesizer::load("Qwen3-TTS-12Hz-0.6B-CustomVoice", &Backend::Cpu { cores: None })?;
/// let opts = SpeakOptions { voice: Some("ryan".into()), language: Some("en".into()), ..Default::default() };
/// let audio = tts.speak("Hello there.", &opts, &mut |chunk| {
///     // play `chunk` (24 kHz samples) as it arrives
///     true
/// })?;
/// println!("{:.2} s of audio", audio.seconds());
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct Synthesizer {
    voice: Arc<Voice>,
}

/// The models a [`Synthesizer`] runs.
enum Voice {
    Qwen3(SynthesizerInner),
    /// LFM3-Audio: a chat model with a speech generator, prompted to speak;
    /// each call runs in a session of its own.
    Lfm3(Model),
}

/// LFM3-Audio's speech languages and locales (its model card), lowercase;
/// the prompt names them capitalized.
const LFM3_SPEECH_LANGUAGES: [&str; 19] = [
    "american english",
    "arabic",
    "british english",
    "chinese",
    "danish",
    "dutch",
    "finnish",
    "french",
    "german",
    "greek",
    "hebrew",
    "italian",
    "japanese",
    "korean",
    "polish",
    "portuguese",
    "spanish",
    "swedish",
    "turkish",
];

/// LFM3-Audio's voices: the prompt's gender.
const LFM3_VOICES: [&str; 2] = ["female", "male"];

/// How [`Synthesizer::load_with`] stores the model.
#[derive(Debug, Clone)]
pub struct SynthesizerOptions {
    /// The talker's and the code predictor's matrices: `F32` (the
    /// default), `Q8_0`, `Q5_0`, `Q4_0` (the output heads and the text
    /// projection in Q8_0) or `Q4_K_M` (llama.cpp's mix, the heads in
    /// Q6_K). The codec and the lookup tables stay f32. Quantized audio is
    /// not the f32 model's: see docs/text-to-speech.md.
    pub format: Format,
    /// An importance matrix for the quantization, from
    /// [`Synthesizer::collect_imatrix`] (ignored for `F32`).
    pub imatrix: Option<PathBuf>,
    /// The talker's and the code predictor's KV caches, as
    /// [`LoadOptions::kv_cache`]: `F32` (the default) or `F16`.
    pub kv_cache: KvCache,
}

impl Default for SynthesizerOptions {
    fn default() -> SynthesizerOptions {
        SynthesizerOptions { format: Format::F32, imatrix: None, kv_cache: KvCache::F32 }
    }
}

struct SynthesizerInner {
    /// The talker and the code predictor (their KV caches are per call):
    /// one call at a time.
    model: Mutex<Qwen3Tts>,
    codec: Codec,
    tokenizer: ByteLevel,
    voices: Vec<String>,
    languages: Vec<String>,
    /// Loaded from a checkpoint directory as f32, the one source an
    /// importance matrix is collected from.
    full_precision: bool,
}

impl Synthesizer {
    /// Loads a Qwen3-TTS model: a GGUF file made by `aether quantize` (the
    /// quantized model an app ships, read in place), or the checkpoint
    /// directory (f32). The CPU runs it (the GPU and the DSP are
    /// [`ErrorKind::Unsupported`] for now), on `cores` as for a [`Model`],
    /// every core when `None`.
    pub fn load(path: impl AsRef<Path>, backend: &Backend) -> Result<Synthesizer, Error> {
        Synthesizer::load_as(path, backend, Format::F32)
    }

    /// [`Synthesizer::load`] with the talker's and the code predictor's
    /// matrices stored as `format` ([`SynthesizerOptions::format`]).
    pub fn load_as(path: impl AsRef<Path>, backend: &Backend, format: Format) -> Result<Synthesizer, Error> {
        Synthesizer::load_with(path, backend, &SynthesizerOptions { format, ..SynthesizerOptions::default() })
    }

    /// [`Synthesizer::load`] as `opts` says; a format or an importance
    /// matrix applies to a checkpoint directory, quantized at load time (for
    /// experiments; an app ships a GGUF made once by `aether quantize`).
    pub fn load_with(path: impl AsRef<Path>, backend: &Backend, opts: &SynthesizerOptions) -> Result<Synthesizer, Error> {
        let path = path.as_ref();
        let format = opts.format;
        let imatrix = match (&opts.imatrix, format) {
            (Some(p), f) if f != Format::F32 => Some(qwen3tts::TtsImatrix::open(p).map_err(|e| Error::load(p, e))?),
            _ => None,
        };
        let Backend::Cpu { cores } = backend else { return Err(Error::unsupported("speech synthesis runs on the cpu backend for now")) };
        let cores = match cores {
            Some(c) if c.is_empty() => return Err(Error::invalid("an empty core list")),
            Some(c) => c.clone(),
            None => (0..std::thread::available_parallelism().map_or(1, |n| n.get())).collect(),
        };
        let (mut model, codec, tokenizer) = if path.is_file() {
            if format != Format::F32 || opts.imatrix.is_some() {
                return Err(Error::invalid(format!("{} is a GGUF, already in its formats: load it without a format or an importance matrix", path.display())));
            }
            let g = Gguf::open(path).map_err(|e| Error::load(path, e))?;
            let text = |k| qwen3tts::meta(&g, k).map_err(|e| Error::load(path, e));
            let tokenizer =
                ByteLevel::from_vocab_merges_text(text(qwen3tts::META_VOCAB)?, text(qwen3tts::META_MERGES)?, text(qwen3tts::META_TOKENIZER_CONFIG)?)
                    .map_err(|e| Error::load(path, e))?;
            let model = Qwen3Tts::load_gguf(&g, SPEAK_CONTEXT).map_err(|e| Error::load(path, e))?;
            (model, Codec::load_gguf(&g).map_err(|e| Error::load(path, e))?, tokenizer)
        } else {
            let model = Qwen3Tts::load_with(path, SPEAK_CONTEXT, format, imatrix.as_ref()).map_err(|e| Error::load(path, e))?;
            let codec = Codec::load(path.join("speech_tokenizer")).map_err(|e| Error::load(path, e))?;
            (model, codec, ByteLevel::from_vocab_merges(path).map_err(|e| Error::load(path, e))?)
        };
        if cores.len() > 1 {
            model.set_pool(ThreadPool::new(&cores).map_err(|e| Error::load(path, e))?);
        }
        let (voices, languages) = (model.voices(), model.languages());
        if let Some(why) = model.kv_refuses(opts.kv_cache) {
            return Err(Error::unsupported(why));
        }
        model.set_kv_type(opts.kv_cache);
        let full_precision = !path.is_file() && format == Format::F32 && opts.kv_cache == KvCache::F32;
        let inner = SynthesizerInner { model: Mutex::new(model), codec, tokenizer, voices, languages, full_precision };
        Ok(Synthesizer { voice: Arc::new(Voice::Qwen3(inner)) })
    }

    /// A synthesizer on a loaded chat model that speaks: LFM3-Audio with
    /// its audio mmproj ([`LoadOptions::mmproj`]; LiquidAI's carries the
    /// speech generator). It shares the model's weights, so an app that
    /// chats, transcribes and speaks loads them once; each call runs in a
    /// session of its own on the model's backend (the CPU) and cores, with
    /// the model card's prompt (`Perform TTS in <language> using a <voice>
    /// voice.`). The voices are `female` and `male`; the languages are the
    /// card's 19 (`None`: American English); the sampling defaults are the
    /// card's (temperature 1, top-k 128, a repetition penalty of 1.1 over
    /// 4096 frames). A model without the speech generator is
    /// [`ErrorKind::Unsupported`].
    pub fn from_model(model: &Model) -> Result<Synthesizer, Error> {
        match &model.shared.audio {
            Some(a) if a.speech.is_some() => Ok(Synthesizer { voice: Arc::new(Voice::Lfm3(model.clone())) }),
            Some(_) => Err(Error::unsupported("this mmproj has no speech generator (clip.has_gen_audio_encoder)")),
            None => Err(Error::unsupported("this model does not speak (an LFM3-Audio model loaded with its audio mmproj)")),
        }
    }

    /// The Qwen3-TTS model, if that is what this runs.
    fn qwen(&self) -> Option<&SynthesizerInner> {
        match &*self.voice {
            Voice::Qwen3(inner) => Some(inner),
            Voice::Lfm3(_) => None,
        }
    }

    /// The voices [`SpeakOptions::voice`] takes, sorted: Qwen3-TTS's preset
    /// speakers, LFM3-Audio's `female` and `male`.
    pub fn voices(&self) -> Vec<String> {
        match &*self.voice {
            Voice::Qwen3(inner) => inner.voices.clone(),
            Voice::Lfm3(_) => LFM3_VOICES.map(String::from).to_vec(),
        }
    }

    /// The languages [`SpeakOptions::language`] takes, sorted (their ISO
    /// 639-1 codes work too).
    pub fn languages(&self) -> Vec<String> {
        match &*self.voice {
            Voice::Qwen3(inner) => inner.languages.clone(),
            Voice::Lfm3(_) => LFM3_SPEECH_LANGUAGES.map(String::from).to_vec(),
        }
    }

    /// The output's sample rate (24 kHz for both models).
    pub fn sample_rate(&self) -> u32 {
        match &*self.voice {
            Voice::Qwen3(inner) => inner.codec.sample_rate as u32,
            Voice::Lfm3(_) => 24000,
        }
    }

    /// As JSON: `{"voices": […], "languages": […], "sample_rate": 24000}`
    /// (the C ABI's form).
    pub fn info_json(&self) -> String {
        use crate::format::json::python_string;
        let list = |o: &mut String, v: &[String]| {
            for (i, n) in v.iter().enumerate() {
                if i > 0 {
                    o.push_str(", ");
                }
                python_string(o, n);
            }
        };
        let mut o = String::from("{\"voices\": [");
        list(&mut o, &self.voices());
        o.push_str("], \"languages\": [");
        list(&mut o, &self.languages());
        o.push_str(&format!("], \"sample_rate\": {}}}", self.sample_rate()));
        o
    }

    /// The speech of `text`. `on_audio` gets the samples as they are made
    /// (24 kHz; the first chunk after one frame, then about
    /// [`SpeakOptions::chunk_ms`] at a time) and may stop early by
    /// returning false. Returns all the audio made.
    pub fn speak(&self, text: &str, opts: &SpeakOptions, on_audio: &mut dyn FnMut(&[f32]) -> bool) -> Result<Audio, Error> {
        let inner = match &*self.voice {
            Voice::Qwen3(inner) => inner,
            Voice::Lfm3(model) => return Self::speak_lfm3(model, text, opts, on_audio),
        };
        let mut m = inner.model.lock().unwrap_or_else(|p| p.into_inner());
        let (prompt, mo) = self.prepare(&m, text, opts)?;
        let frame_ms = 1000 * inner.codec.upsample_rate as u32 / inner.codec.sample_rate as u32;
        let chunk = (opts.chunk_ms.unwrap_or(320) / frame_ms.max(1)).max(1) as usize;
        let mut cs = inner.codec.stream();
        let (mut pending, mut all, mut stopped) = (Vec::new(), Vec::new(), false);
        let g = qwen3tts::GROUPS;
        let codes = m.generate(&prompt, &mo, &mut |codes, pool| {
            pending.extend_from_slice(codes);
            let want = if cs.frames() == 0 { 1 } else { chunk };
            if pending.len() / g >= want {
                let w = inner.codec.decode_next(pool, &mut cs, &pending);
                pending.clear();
                all.extend_from_slice(&w);
                if !on_audio(&w) {
                    stopped = true;
                    return false;
                }
            }
            true
        })?;
        if !pending.is_empty() && !stopped {
            let w = inner.codec.decode_next(m.talker.pool(), &mut cs, &pending);
            all.extend_from_slice(&w);
            on_audio(&w);
        }
        drop(m);
        debug_assert!(stopped || all.len() == codes.len() / g * inner.codec.upsample_rate);
        Audio::new(inner.codec.sample_rate as u32, all).map_err(Error::invalid)
    }

    /// [`Synthesizer::speak`] on LFM3-Audio: the options checked and
    /// mapped to the model card's prompt, then a session speaks.
    fn speak_lfm3(model: &Model, text: &str, opts: &SpeakOptions, on_audio: &mut dyn FnMut(&[f32]) -> bool) -> Result<Audio, Error> {
        if text.trim().is_empty() {
            return Err(Error::invalid("no text to speak"));
        }
        let voice = match &opts.voice {
            None => LFM3_VOICES[0].to_string(),
            Some(v) => {
                let v = v.to_lowercase();
                if !LFM3_VOICES.contains(&v.as_str()) {
                    return Err(Error::invalid(format!("unknown voice {v:?} (one of {})", LFM3_VOICES.join(", "))));
                }
                v
            }
        };
        let language = match &opts.language {
            None => LFM3_SPEECH_LANGUAGES[0].to_string(),
            Some(l) => {
                let l = l.to_lowercase();
                let name = match l.as_str() {
                    "en" | "en-us" => "american english".to_string(),
                    "en-gb" => "british english".to_string(),
                    "english" => "american english".to_string(),
                    code => LFM3_AUDIO_LANGUAGES.iter().find(|(c, _)| *c == code).map_or(l.clone(), |(_, n)| n.to_lowercase()),
                };
                if !LFM3_SPEECH_LANGUAGES.contains(&name.as_str()) {
                    return Err(Error::invalid(format!("unknown language {l:?} (one of {})", LFM3_SPEECH_LANGUAGES.join(", "))));
                }
                name
            }
        };
        let capitalized: Vec<String> = language
            .split(' ')
            .map(|w| {
                let mut c = w.chars();
                c.next().map_or(String::new(), |f| f.to_uppercase().chain(c).collect())
            })
            .collect();
        let system = format!("Perform TTS in {} using a {voice} voice.", capitalized.join(" "));
        let seed = match opts.seed {
            0 => SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1),
            s => s,
        };
        let sampling = SpeechSampling {
            temperature: opts.temperature.unwrap_or(1.0),
            top_k: opts.top_k.unwrap_or(128),
            top_p: opts.top_p.unwrap_or(1.0),
            penalty: opts.repetition_penalty.unwrap_or(1.1),
            seed,
        };
        if !(sampling.temperature >= 0.0 && sampling.top_p > 0.0 && sampling.top_p <= 1.0 && sampling.penalty > 0.0) {
            return Err(Error::invalid("temperature must be ≥ 0, top_p in (0, 1] and the repetition penalty > 0"));
        }
        let max_frames = match opts.max_seconds {
            None => usize::MAX,
            Some(s) if s.is_finite() && s > 0.0 => (s * 12.5).ceil() as usize,
            Some(s) => return Err(Error::invalid(format!("max_seconds must be positive, not {s}"))),
        };
        // One 80 ms frame first, then chunk_ms at a time.
        let chunk = (opts.chunk_ms.unwrap_or(320) / 80).max(1) as usize;
        let samples = model.session()?.speak_lfm3(&system, text, &sampling, max_frames, chunk, on_audio)?;
        Audio::new(24000, samples).map_err(Error::invalid)
    }

    /// `text`'s prompt rows and the model's options for `opts`.
    fn prepare(&self, m: &Qwen3Tts, text: &str, opts: &SpeakOptions) -> Result<(qwen3tts::Prompt, qwen3tts::SpeakOptions), Error> {
        let inner = self.qwen().expect("a Qwen3-TTS synthesizer");
        if text.trim().is_empty() {
            return Err(Error::invalid("no text to speak"));
        }
        let voice = match &opts.voice {
            None => inner.voices.first().cloned().ok_or_else(|| Error::unsupported("this model has no preset voices"))?,
            Some(v) => {
                let v = v.to_lowercase();
                if !inner.voices.contains(&v) {
                    return Err(Error::invalid(format!("unknown voice {v:?} (one of {})", inner.voices.join(", "))));
                }
                v
            }
        };
        let language = match &opts.language {
            None => "auto".to_string(),
            Some(l) => {
                let l = l.to_lowercase();
                let name = LANGUAGE_CODES.iter().find(|(c, _)| *c == l).map_or(l.clone(), |(_, n)| n.to_string());
                if name != "auto" && !inner.languages.contains(&name) {
                    return Err(Error::invalid(format!("unknown language {l:?} (auto, or one of {})", inner.languages.join(", "))));
                }
                name
            }
        };
        let d = qwen3tts::SpeakOptions::default();
        let seed = match opts.seed {
            0 => SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1),
            s => s,
        };
        let temperature = opts.temperature.unwrap_or(d.temperature);
        let (top_k, top_p) = (opts.top_k.unwrap_or(d.top_k), opts.top_p.unwrap_or(d.top_p));
        let max_frames = match opts.max_seconds {
            None => usize::MAX,
            Some(s) if s.is_finite() && s > 0.0 => (s * inner.codec.sample_rate as f64 / inner.codec.upsample_rate as f64).ceil() as usize,
            Some(s) => return Err(Error::invalid(format!("max_seconds must be positive, not {s}"))),
        };
        let mo = qwen3tts::SpeakOptions {
            temperature,
            top_k,
            top_p,
            repetition_penalty: opts.repetition_penalty.unwrap_or(d.repetition_penalty),
            sub_temperature: temperature,
            sub_top_k: top_k,
            sub_top_p: top_p,
            seed,
            max_frames,
        };
        let ids = inner.tokenizer.encode(&format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"));
        let prompt = m.prompt(&ids, Some(&voice), &language, false).map_err(|e| Error::invalid(e.to_string()))?;
        Ok((prompt, mo))
    }

    /// Collects an importance matrix for quantizing this model
    /// ([`SynthesizerOptions::imatrix`]) and writes it to `path` (a
    /// llama.cpp imatrix GGUF): each of `texts` spoken (the voices in
    /// turn, the language left to the model, the default sampling with a
    /// fixed seed), x² summed per input column of every layer matrix of
    /// the talker and the code predictor. The model must be a checkpoint
    /// directory loaded as f32 ([`Synthesizer::load`]), not a GGUF, and
    /// have preset voices. Returns the frames spoken.
    pub fn collect_imatrix(&self, texts: &[String], path: impl AsRef<Path>) -> Result<usize, Error> {
        let path = path.as_ref();
        let Some(inner) = self.qwen() else { return Err(Error::unsupported("an importance matrix is collected for Qwen3-TTS")) };
        if !inner.full_precision {
            return Err(Error::invalid("an importance matrix is collected from the f32 checkpoint directory (Synthesizer::load), not a GGUF"));
        }
        if inner.voices.is_empty() {
            return Err(Error::unsupported("this checkpoint has no preset voices to speak the calibration text with"));
        }
        let mut m = inner.model.lock().unwrap_or_else(|p| p.into_inner());
        let (mut talker, mut cp) = (Collector::default(), Collector::default());
        let (mut spoken, mut frames) = (0, 0);
        for (i, text) in texts.iter().map(|t| t.trim()).filter(|t| !t.is_empty()).enumerate() {
            let voice = inner.voices[i % inner.voices.len()].clone();
            let opts = SpeakOptions { voice: Some(voice), seed: i as u64 + 1, max_seconds: Some(30.0), ..Default::default() };
            let (prompt, mo) = self.prepare(&m, text, &opts)?;
            frames += m.generate_observed(&prompt, &mo, &mut |_, _| true, &mut talker, &mut cp)?.len() / qwen3tts::GROUPS;
            spoken += 1;
        }
        if spoken == 0 {
            return Err(Error::invalid("no calibration text"));
        }
        let im = qwen3tts::TtsImatrix { talker: talker.finish(spoken, 0), code_predictor: cp.finish(frames as u64, qwen3tts::GROUPS as u64) };
        im.write(path, Vec::new()).map_err(|e| Error::load(path, e))?;
        Ok(frames)
    }
}

/// A speech recognizer: Whisper (tiny to small, multilingual), from a
/// Hugging Face checkpoint directory (`config.json`,
/// `generation_config.json`, `model.safetensors`, `tokenizer.json`).
///
/// A separate handle from [`Model`]: a speech model has no chat, sessions
/// or KV cache to share, and takes samples, not text. Like `Model` it is a
/// cheap clone, `Send` and `Sync`; transcriptions on one `Transcriber` take
/// turns on its threads.
///
/// ```no_run
/// use aether::{Audio, Backend, Transcriber, TranscribeOptions};
///
/// # fn main() -> Result<(), aether::Error> {
/// let whisper = Transcriber::load("whisper-base", &Backend::Cpu { cores: None })?;
/// let samples: Vec<f32> = vec![0.0; 16000]; // 16 kHz mono PCM in [-1, 1]
/// let t = whisper.transcribe(&Audio::new(16000, samples).unwrap(), &TranscribeOptions::default())?;
/// for s in &t.segments {
///     println!("[{:.2} --> {:.2}] {}", s.start, s.end, s.text);
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct Transcriber {
    inner: Arc<TranscriberInner>,
}

/// The speech models the API runs: Whisper and Moonshine Streaming, each with
/// its tokenizer.
enum Speech {
    Whisper(Whisper, ByteLevel),
    Moonshine(Moonshine, SpmBpe),
    /// A chat model with an audio encoder (LFM3-Audio), prompted to
    /// transcribe; each call runs in a session of its own.
    Chat(Model),
}

/// The languages LFM3-Audio's model card lists for speech, by ISO 639-1
/// code, with the English names its prompts take.
const LFM3_AUDIO_LANGUAGES: [(&str, &str); 18] = [
    ("ar", "Arabic"),
    ("da", "Danish"),
    ("de", "German"),
    ("el", "Greek"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fi", "Finnish"),
    ("fr", "French"),
    ("he", "Hebrew"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("sv", "Swedish"),
    ("tr", "Turkish"),
    ("zh", "Chinese"),
];

struct TranscriberInner {
    speech: Speech,
    /// One transcription at a time runs on the pool (it has one job slot).
    pool: Mutex<Option<ThreadPool>>,
    /// With [`Backend::Gpu`]: Whisper's encoder on the GPU (the decoder
    /// stays on the pool).
    #[cfg(feature = "vulkan")]
    gpu: Option<Mutex<WhisperOnGpu>>,
}

/// The encoders on the GPU for a CPU or DSP model
/// ([`LoadOptions::encoders_on_gpu`]); the encoders' buffers before the
/// device, which is dropped last.
#[cfg(feature = "vulkan")]
struct MediaGpu {
    vision: Option<crate::model::vision_lfm3::gpu::VisionGpu>,
    audio: Option<crate::model::lfm3_audio::gpu::AudioGpu>,
    gpu: crate::kernels::vulkan::Gpu,
}

// SAFETY: as `WhisperOnGpu`'s: it owns every Vulkan object it uses, and the
// Mutex around it keeps two threads from using it at once.
#[cfg(feature = "vulkan")]
unsafe impl Send for MediaGpu {}

#[cfg(feature = "vulkan")]
impl MediaGpu {
    fn new(vision: Option<&Vision>, audio: Option<&Lfm3Audio>) -> Result<MediaGpu, Error> {
        let gpu = crate::kernels::vulkan::Gpu::new().map_err(|e| Error::unsupported(format!("encoders_on_gpu: {e}")))?;
        let unsupported = |e: String| Error::unsupported(format!("encoders_on_gpu: {e}"));
        let vision = match vision {
            Some(v) => Some(crate::model::vision_lfm3::gpu::VisionGpu::new(&gpu, v).map_err(unsupported)?),
            None => None,
        };
        let audio = match audio {
            Some(a) => Some(crate::model::lfm3_audio::gpu::AudioGpu::new(&gpu, &a.encoder).map_err(unsupported)?),
            None => None,
        };
        Ok(MediaGpu { vision, audio, gpu })
    }
}

/// A GPU session's LM for LFM3-Audio's speech replies: decode steps on the
/// GPU, the depth decoder and the codec on `pool` (the model's media pool).
#[cfg(feature = "vulkan")]
struct GpuLm<'a> {
    s: &'a mut GpuSession,
    pool: Option<&'a ThreadPool>,
}

#[cfg(feature = "vulkan")]
impl crate::model::lfm3_audio::SpeechLm for GpuLm<'_> {
    fn step(&mut self, token: usize, pos: usize) -> Result<&[f32], String> {
        let s = &mut *self.s;
        s.model.forward(&s.gpu, token, pos)
    }

    fn step_embed(&mut self, row: &[f32], pos: usize) -> Result<&[f32], String> {
        let s = &mut *self.s;
        s.model.forward_embed(&s.gpu, row, pos)
    }

    fn hidden(&self) -> &[f32] {
        self.s.model.hidden().expect("checked when the reply began: the per-layer path")
    }

    fn pool(&self) -> Option<&ThreadPool> {
        self.pool
    }

    fn depth_gpu(
        &mut self,
        dd: &crate::model::lfm3_audio::DepthDecoder,
    ) -> Option<(&crate::kernels::vulkan::Gpu, &mut crate::model::lfm3_audio::gpu::DepthGpu)> {
        self.s.depth_gpu(dd)
    }

    /// A duplex step's rows in one few-row pass (each matrix read once).
    fn step_inputs(&mut self, inputs: &[crate::model::lfm3_audio::Input<'_>], pos: usize) -> Result<&[f32], String> {
        crate::model::lfm3_duplex::gpu_step_inputs(self.s, inputs, pos, crate::model::lfm3_duplex::GpuRows::Few)
    }

    fn overlaps(&self) -> bool {
        true
    }

    fn step_inputs_beside(
        &mut self,
        inputs: &[crate::model::lfm3_audio::Input<'_>],
        pos: usize,
        beside: &mut (dyn FnMut(Option<&ThreadPool>) + Send),
    ) -> Result<&[f32], String> {
        let s = &mut *self.s;
        crate::model::lfm3_audio::step_beside(self.pool, beside, move || {
            crate::model::lfm3_duplex::gpu_step_inputs(s, inputs, pos, crate::model::lfm3_duplex::GpuRows::Few)
        })
    }
}

/// A DSP session's LM for LFM3-Audio's speech replies
/// ([`crate::model::lfm3_audio::SpeechLm`]): steps on the DSP, the depth
/// decoder and the codec on the CPU's `pool`.
#[cfg(feature = "hexagon")]
struct DspLm<'a> {
    s: &'a mut crate::session::DspSession,
    pool: Option<&'a ThreadPool>,
}

#[cfg(feature = "hexagon")]
impl crate::model::lfm3_audio::SpeechLm for DspLm<'_> {
    fn step(&mut self, token: usize, pos: usize) -> Result<&[f32], String> {
        let s = &mut *self.s;
        s.model.forward(&s.dsp, token, pos)
    }

    fn step_embed(&mut self, row: &[f32], pos: usize) -> Result<&[f32], String> {
        let s = &mut *self.s;
        s.model.forward_embed(&s.dsp, row, pos)
    }

    fn hidden(&self) -> &[f32] {
        self.s.model.hidden().expect("checked when the reply began: Gemma's DSP path")
    }

    fn pool(&self) -> Option<&ThreadPool> {
        self.pool
    }

    fn step_inputs(&mut self, inputs: &[crate::model::lfm3_audio::Input<'_>], pos: usize) -> Result<&[f32], String> {
        lfm3_duplex::dsp_step_inputs(self.s, inputs, pos)
    }
}

/// Whisper's GPU encoder and its device (the encoder's buffers first: they
/// are dropped before the device).
#[cfg(feature = "vulkan")]
struct WhisperOnGpu {
    encoder: crate::model::whisper::gpu::WhisperGpu,
    gpu: crate::kernels::vulkan::Gpu,
}

// SAFETY: as `GpuSession`'s: a WhisperOnGpu owns every Vulkan object it
// uses (the device, its queue and command pool, the encoder's buffers and
// their CPU mappings) and shares none, so moving it to another thread moves
// all of them; the Mutex around it keeps two threads from using it at once.
#[cfg(feature = "vulkan")]
unsafe impl Send for WhisperOnGpu {}

impl Transcriber {
    /// Loads a speech checkpoint directory (Whisper or Moonshine Streaming;
    /// `config.json`'s `model_type` selects it). The CPU runs it, `cores`
    /// as for a [`Model`] (every core when `None`). Whisper also takes
    /// [`Backend::Gpu`] (with the `vulkan` feature and int8 dot products):
    /// its encoder then runs on the GPU, its matrices as Q8_0, and the
    /// decoder on every core. The other backends are
    /// [`ErrorKind::Unsupported`] for now.
    pub fn load(path: impl AsRef<Path>, backend: &Backend) -> Result<Transcriber, Error> {
        let path = path.as_ref();
        let (cores, on_gpu) = match backend {
            Backend::Cpu { cores } => (cores, false),
            #[cfg(feature = "vulkan")]
            Backend::Gpu => (&None, true),
            _ => return Err(Error::unsupported("speech recognition runs on the cpu backend (and Whisper's encoder on the gpu) for now")),
        };
        let config = std::fs::read_to_string(path.join("config.json")).map_err(|e| Error::load(path, e))?;
        let config = crate::format::json::Json::parse(&config)
            .map_err(|e| Error::load(path, io::Error::new(io::ErrorKind::InvalidData, format!("config.json: {e}"))))?;
        let speech = match config.get("model_type").and_then(crate::format::json::Json::as_str) {
            Some("whisper") => {
                let w = Whisper::load(path).map_err(|e| Error::load(path, e))?;
                let t = ByteLevel::load(path.join("tokenizer.json")).map_err(|e| Error::load(path, e))?;
                Speech::Whisper(w, t)
            }
            Some("moonshine_streaming") => {
                let m = Moonshine::load(path).map_err(|e| Error::load(path, e))?;
                let t = SpmBpe::from_hf_json(&path.join("tokenizer.json")).map_err(|e| Error::load(path, e))?;
                Speech::Moonshine(m, t)
            }
            other => {
                return Err(Error::load(
                    path,
                    io::Error::new(io::ErrorKind::InvalidData, format!("model_type {other:?} is not a speech model (whisper, moonshine_streaming)")),
                ));
            }
        };
        let cores = match cores {
            Some(c) if c.is_empty() => return Err(Error::invalid("an empty core list")),
            Some(c) => c.clone(),
            None => (0..std::thread::available_parallelism().map_or(1, |n| n.get())).collect(),
        };
        let pool = if cores.len() > 1 { Some(ThreadPool::new(&cores).map_err(|e| Error::load(path, e))?) } else { None };
        #[cfg(feature = "vulkan")]
        let gpu = match (&speech, on_gpu) {
            (Speech::Whisper(w, _), true) => {
                let gpu = crate::kernels::vulkan::Gpu::new().map_err(Error::backend)?;
                let encoder = crate::model::whisper::gpu::WhisperGpu::new(&gpu, w).map_err(Error::backend)?;
                Some(Mutex::new(WhisperOnGpu { encoder, gpu }))
            }
            (_, true) => return Err(Error::unsupported("only Whisper's encoder runs on the gpu for now")),
            _ => None,
        };
        #[cfg(not(feature = "vulkan"))]
        let _ = on_gpu;
        Ok(Transcriber {
            inner: Arc::new(TranscriberInner {
                speech,
                pool: Mutex::new(pool),
                #[cfg(feature = "vulkan")]
                gpu,
            }),
        })
    }

    /// A transcriber on a loaded chat model that hears audio: LFM3-Audio
    /// with its audio mmproj ([`LoadOptions::mmproj`]). It shares the
    /// model's weights, so an app that chats and transcribes loads them
    /// once; each transcription runs in a session of its own, on the
    /// model's backend and cores, with the model card's prompt
    /// (`Perform ASR in <language>.`, or `Perform ASR.` when no language
    /// is given) and greedy decoding. A model without an audio encoder is
    /// [`ErrorKind::Unsupported`].
    pub fn from_model(model: &Model) -> Result<Transcriber, Error> {
        if !model.has_audio() {
            return Err(Error::unsupported("this model hears no audio (an LFM3-Audio model loaded with its audio mmproj)"));
        }
        Ok(Transcriber {
            inner: Arc::new(TranscriberInner {
                speech: Speech::Chat(model.clone()),
                pool: Mutex::new(None),
                #[cfg(feature = "vulkan")]
                gpu: None,
            }),
        })
    }

    /// The language codes [`TranscribeOptions::language`] takes.
    pub fn languages(&self) -> Vec<String> {
        match &self.inner.speech {
            Speech::Whisper(w, _) => w.tokens.languages.iter().map(|(c, _)| c.clone()).collect(),
            // Moonshine Streaming is English-only.
            Speech::Moonshine(..) => vec!["en".to_string()],
            Speech::Chat(_) => LFM3_AUDIO_LANGUAGES.iter().map(|(c, _)| c.to_string()).collect(),
        }
    }

    /// The text of `audio` (16 kHz mono; resampling is the caller's), with
    /// timed segments: Whisper's long-form decoding, greedy, window by
    /// window as transformers' `generate` does with timestamps. Moonshine
    /// has no timestamps, so its transcript is one segment over the clip.
    pub fn transcribe(&self, audio: &Audio, opts: &TranscribeOptions) -> Result<Transcript, Error> {
        match &self.inner.speech {
            Speech::Whisper(w, tok) => self.transcribe_whisper(w, tok, audio, opts),
            Speech::Moonshine(m, tok) => self.transcribe_moonshine(m, tok, audio, opts),
            Speech::Chat(model) => Self::transcribe_chat(model, audio, opts),
        }
    }

    /// LFM3-Audio: the transcript as one segment over the clip; the
    /// language is the one given (the model names none), `"?"` otherwise.
    /// Translation into English needs the spoken language, which the model
    /// card's prompt names.
    fn transcribe_chat(model: &Model, audio: &Audio, opts: &TranscribeOptions) -> Result<Transcript, Error> {
        if audio.samples.is_empty() {
            return Err(Error::invalid("no samples"));
        }
        let name = match &opts.language {
            None => None,
            Some(code) => {
                let code = code.to_lowercase();
                Some(LFM3_AUDIO_LANGUAGES.iter().find(|(c, _)| *c == code).map(|(_, n)| *n).ok_or_else(|| {
                    Error::invalid(format!("language {code:?} is not one this model knows ({})", LFM3_AUDIO_LANGUAGES.map(|(c, _)| c).join(", ")))
                })?)
            }
        };
        let system = match (name, opts.translate) {
            (None, false) => "Perform ASR.".to_string(),
            (Some(n), false) => format!("Perform ASR in {n}."),
            (Some(n), true) => format!("Translate the following speech from {n} to English in text form."),
            (None, true) => return Err(Error::invalid("translation with this model needs the spoken language (TranscribeOptions::language)")),
        };
        let start = Instant::now();
        let messages = [Message::system(system), Message::user_with_audio("", vec![audio.clone()])];
        let greedy = GenerateOptions { temperature: Some(0.0), max_tokens: model.shared.seq_len, ..Default::default() };
        let mut reply = Vec::new();
        model.session()?.chat(&messages, &greedy, |b| {
            reply.extend_from_slice(b);
            true
        })?;
        let text = String::from_utf8_lossy(&reply).trim().to_string();
        Ok(Transcript {
            text: text.clone(),
            language: opts.language.as_ref().map_or("?".to_string(), |l| l.to_lowercase()),
            segments: vec![TranscriptSegment { start: 0.0, end: audio.seconds(), text }],
            elapsed: start.elapsed(),
        })
    }

    fn transcribe_whisper(&self, w: &Whisper, tok: &ByteLevel, audio: &Audio, opts: &TranscribeOptions) -> Result<Transcript, Error> {
        if audio.rate != w.mel.rate {
            return Err(Error::invalid(format!("audio at {} Hz: Whisper takes {} Hz (resample it first)", audio.rate, w.mel.rate)));
        }
        if audio.samples.is_empty() {
            return Err(Error::invalid("no samples"));
        }
        let language = match &opts.language {
            None => None,
            Some(code) => Some(w.tokens.language(code).ok_or_else(|| Error::invalid(format!("language {code:?} is not one this model knows")))?),
        };
        let task = if opts.translate { Task::Translate } else { Task::Transcribe };
        let start = Instant::now();
        let pool = self.inner.pool.lock().unwrap_or_else(|p| p.into_inner());
        #[cfg(feature = "vulkan")]
        let t = match &self.inner.gpu {
            Some(g) => {
                let mut g = g.lock().unwrap_or_else(|p| p.into_inner());
                let WhisperOnGpu { encoder, gpu } = &mut *g;
                w.transcribe_with(&audio.samples, language, task, pool.as_ref(), &mut |f| encoder.encode(gpu, w, f, pool.as_ref())).map_err(Error::backend)?
            }
            None => w.transcribe(&audio.samples, language, task, pool.as_ref()),
        };
        #[cfg(not(feature = "vulkan"))]
        let t = w.transcribe(&audio.samples, language, task, pool.as_ref());
        drop(pool);
        let eot = w.tokens.eot;
        let text = |ids: &[usize]| tok.decode(&ids.iter().copied().filter(|&id| id < eot).collect::<Vec<_>>());
        Ok(Transcript {
            text: text(&t.text_tokens(eot)),
            language: w.tokens.language_code(t.language).unwrap_or("?").to_string(),
            segments: t.segments.iter().map(|s| TranscriptSegment { start: s.start, end: s.end, text: text(&s.tokens) }).collect(),
            elapsed: start.elapsed(),
        })
    }

    /// Moonshine's refusals for `len` samples at `rate` (all but the
    /// shortest-clip one, which a stream may still grow out of).
    fn check_moonshine(m: &Moonshine, rate: u32, len: usize, opts: &TranscribeOptions) -> Result<(), Error> {
        if rate as usize != m.sample_rate {
            return Err(Error::invalid(format!("audio at {rate} Hz: Moonshine takes {} Hz (resample it first)", m.sample_rate)));
        }
        if len > m.max_samples() {
            return Err(Error::invalid(format!(
                "{:.1} s of audio: Moonshine's positions cover {:.1} s (split it, or stream it in utterances)",
                len as f64 / rate as f64,
                m.max_samples() as f64 / m.sample_rate as f64
            )));
        }
        if opts.translate {
            return Err(Error::unsupported("Moonshine Streaming is English-only and does not translate"));
        }
        if let Some(code) = &opts.language
            && code != "en"
        {
            return Err(Error::invalid(format!("Moonshine Streaming only knows en, not {code:?}")));
        }
        Ok(())
    }

    fn check_moonshine_min(m: &Moonshine, len: usize) -> Result<(), Error> {
        if len < m.min_samples() {
            return Err(Error::invalid(format!("{len} samples: Moonshine needs at least one {}-sample frame", m.min_samples())));
        }
        Ok(())
    }

    /// The one-segment transcript of Moonshine's tokens for `seconds` of audio.
    fn moonshine_transcript(tok: &SpmBpe, ids: &[usize], seconds: f64, start: Instant) -> Transcript {
        // `<unk>`, `<s>` and `</s>` are 0, 1 and 2; the reference decodes
        // with skip_special_tokens, then strips the normalizer's leading ▁.
        let words: Vec<usize> = ids.iter().copied().filter(|&id| id > 2).collect();
        let text = tok.decode(&words);
        let text = text.strip_prefix(' ').unwrap_or(&text).to_string();
        Transcript {
            text: text.clone(),
            language: "en".to_string(),
            segments: vec![TranscriptSegment { start: 0.0, end: seconds, text }],
            elapsed: start.elapsed(),
        }
    }

    fn transcribe_moonshine(&self, m: &Moonshine, tok: &SpmBpe, audio: &Audio, opts: &TranscribeOptions) -> Result<Transcript, Error> {
        Self::check_moonshine(m, audio.rate, audio.samples.len(), opts)?;
        Self::check_moonshine_min(m, audio.samples.len())?;
        let start = Instant::now();
        let pool = self.inner.pool.lock().unwrap_or_else(|p| p.into_inner());
        let max_new = m.max_new_tokens(audio.samples.len());
        let ids = m.transcribe(&audio.samples, max_new, pool.as_ref());
        drop(pool);
        Ok(Self::moonshine_transcript(tok, &ids, audio.seconds(), start))
    }

    /// A streaming transcription: push PCM chunks, get the transcript of
    /// everything pushed so far. Moonshine encodes only the new audio and its
    /// receptive field on each push (the decoder re-runs on the prefix);
    /// Whisper re-runs the model on the prefix.
    pub fn stream(&self, rate: u32, opts: TranscribeOptions) -> Result<TranscribeStream, Error> {
        let audio = Audio::new(rate, Vec::new()).map_err(Error::invalid)?;
        let moonshine = match &self.inner.speech {
            Speech::Moonshine(m, _) => {
                Self::check_moonshine(m, rate, 0, &opts)?;
                Some(crate::model::moonshine::Stream::new())
            }
            Speech::Whisper(..) | Speech::Chat(_) => None,
        };
        Ok(TranscribeStream { transcriber: self.clone(), audio, opts, moonshine })
    }
}

/// The handle [`Transcriber::stream`] returns.
pub struct TranscribeStream {
    transcriber: Transcriber,
    /// The rate, and for Whisper the samples (Moonshine's stream keeps its own).
    audio: Audio,
    opts: TranscribeOptions,
    moonshine: Option<crate::model::moonshine::Stream>,
}

impl TranscribeStream {
    /// Adds samples and transcribes the prefix so far. A chunk with a
    /// non-finite sample, or one that takes Moonshine past its positions, is
    /// refused and not kept.
    pub fn push(&mut self, samples: &[f32]) -> Result<Transcript, Error> {
        if let Some(i) = samples.iter().position(|s| !s.is_finite()) {
            return Err(Error::invalid(format!("sample {i} of the chunk is not finite")));
        }
        let Some(stream) = &mut self.moonshine else {
            self.audio.samples.extend_from_slice(samples);
            return self.transcriber.transcribe(&self.audio, &self.opts);
        };
        let Speech::Moonshine(m, tok) = &self.transcriber.inner.speech else { unreachable!("a Moonshine stream on another model") };
        let len = stream.samples().len() + samples.len();
        Transcriber::check_moonshine(m, self.audio.rate, len, &self.opts)?;
        let start = Instant::now();
        let pool = self.transcriber.inner.pool.lock().unwrap_or_else(|p| p.into_inner());
        let ids = stream.push(samples, m, m.max_new_tokens(len), pool.as_ref());
        drop(pool);
        Transcriber::check_moonshine_min(m, len)?;
        Ok(Transcriber::moonshine_transcript(tok, &ids, len as f64 / self.audio.rate as f64, start))
    }

    /// Everything pushed so far.
    pub fn samples(&self) -> &[f32] {
        match &self.moonshine {
            Some(s) => s.samples(),
            None => &self.audio.samples,
        }
    }

    /// Drops the audio, for a new utterance.
    pub fn reset(&mut self) {
        self.audio.samples.clear();
        if let Some(s) = &mut self.moonshine {
            s.reset();
        }
    }
}

/// A model with a KV cache, generating text.
pub struct Session {
    shared: Arc<Shared>,
    /// Taken back by the model when the session is dropped.
    engine: ManuallyDrop<Engine>,
    /// The draft model from [`LoadOptions::draft`], loaded once.
    draft: Option<Drafter>,
    /// The tokens the KV cache holds, `history[i]` at position i: what
    /// [`Session::eval`] ran, or the prompt and reply of the last
    /// [`Session::generate`]. The next eval may start at most at its end; the
    /// next generate reuses the part its prompt shares.
    history: Vec<u32>,
    /// The images and audio clips among `history`'s tokens (LFM3-VL and
    /// LFM3-Audio chats): a prompt reuses the cache past one only if it
    /// holds the same one there.
    images: Vec<ImageSpan>,
}

/// An image's or a clip's tokens in a prompt: where they start, how many,
/// and a hash of its pixels or samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ImageSpan {
    first: usize,
    len: usize,
    key: u64,
}

/// An image or a clip of a chat prompt, to encode if its tokens have to
/// run.
struct PromptImage {
    span: ImageSpan,
    media: Media,
}

enum Media {
    Image(crate::image::Patches),
    /// 16 kHz samples.
    Audio(Vec<f32>),
}

/// The LM rows of one image or clip of a prompt. With a GPU model, LFM3-VL
/// images and LFM3-Audio clips go through the GPU's encoders
/// (`GpuSession::encode_image`, `encode_audio`); the rest run on the CPU:
/// on a CPU session's own threads, else on the model's media pool.
fn encode_media(engine: &mut Engine, shared: &Shared, media: &Media) -> Result<Vec<f32>, Error> {
    let vision = || shared.vision.as_ref().expect("images need the vision encoder");
    let audio = || shared.audio.as_ref().expect("audio needs the audio encoder");
    #[cfg(feature = "vulkan")]
    if let Some(m) = &shared.media_gpu {
        let mut m = m.lock().unwrap_or_else(|p| p.into_inner());
        let MediaGpu { vision: vg, audio: ag, gpu } = &mut *m;
        let pool = shared.media_pool()?;
        let rows = match (media, vg, ag) {
            (Media::Image(p), Some(vg), _) => Some(vg.encode(gpu, vision(), p, pool.as_ref())),
            (Media::Audio(x), _, Some(ag)) => {
                let a = audio();
                let feats = a.mel.features_clip(x, pool.as_ref());
                Some(ag.encode(gpu, &a.encoder, &feats, pool.as_ref()))
            }
            _ => None,
        };
        if let Some(rows) = rows {
            return rows.map_err(Error::backend);
        }
    }
    #[allow(irrefutable_let_patterns)]
    if let Engine::Cpu(s) = engine {
        return Ok(match media {
            Media::Image(p) => vision().encode(p, s.model.pool()),
            Media::Audio(x) => audio().encode(x, s.model.pool()),
        });
    }
    let pool = shared.media_pool()?;
    #[cfg(feature = "vulkan")]
    if let (Engine::Gpu(s), Media::Image(p)) = (&mut *engine, media)
        && let Some(rows) = s.encode_image(vision(), p, pool.as_ref())
    {
        return rows.map_err(Error::backend);
    }
    #[cfg(feature = "hexagon")]
    if let (Engine::Dsp(s), Media::Image(p)) = (&mut *engine, media)
        && let Some(rows) = s.encode_image(vision(), p, pool.as_ref())
    {
        return rows.map_err(Error::backend);
    }
    #[cfg(feature = "vulkan")]
    if let (Engine::Gpu(s), Media::Audio(x)) = (&mut *engine, media) {
        let a = audio();
        let feats = a.mel.features_clip(x, pool.as_ref());
        if let Some(rows) = s.encode_audio(&a.encoder, &feats, pool.as_ref()) {
            return rows.map_err(Error::backend);
        }
    }
    Ok(match media {
        Media::Image(p) => vision().encode(p, pool.as_ref()),
        Media::Audio(x) => audio().encode(x, pool.as_ref()),
    })
}

fn audio_key(a: &Audio) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    // A different seed from the images' (`image_key` hashes the size first).
    (u64::MAX, a.rate, a.samples.iter().map(|s| s.to_bits()).collect::<Vec<u32>>()).hash(&mut h);
    h.finish()
}

fn image_key(img: &Image) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (img.width, img.height, &img.rgb).hash(&mut h);
    h.finish()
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
    /// Drops what the cache holds from position `pos` on: the tokens, and
    /// the images among them.
    fn forget_from(&mut self, pos: usize) {
        self.history.truncate(pos);
        self.images.retain(|i| i.first + i.len <= pos);
    }

    /// Whether the model was loaded with a draft model or drafter
    /// ([`LoadOptions::draft`]): a CPU draft model or an LFM3 DFlash2
    /// drafter on the DSP.
    pub fn has_draft(&self) -> bool {
        if self.draft.is_some() {
            return true;
        }
        #[cfg(feature = "hexagon")]
        if let Engine::Dsp(s) = &*self.engine {
            return s.drafter.is_some();
        }
        false
    }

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

    /// The most tokens one [`Session::eval`] call takes: the GPU's and the
    /// DSP's prompt batch; on the CPU, and with
    /// [`Backend::GpuWithCpuDecode`] (whose GPU prompt is the one pass from
    /// position 0, so the whole prompt belongs in it), no fixed limit.
    pub fn batch(&self) -> usize {
        self.engine.batch()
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
    /// [`Backend::GpuWithCpuPrompt`]; not on the GPU or the DSP alone, and
    /// not with [`Backend::GpuWithCpuDecode`] (its prompt is the GPU's;
    /// [`Session::decode_on_cpu`] says where decode runs).
    pub fn prompt_on_cpu(&self) -> bool {
        match &*self.engine {
            Engine::Cpu(s) => !s.model.has_dsp_prompt(),
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => s.cpu.is_some(),
            #[cfg(feature = "hexagon")]
            Engine::Dsp(_) => false,
        }
    }

    /// Whether decode runs on the CPU behind a GPU or DSP prompt
    /// ([`Backend::GpuWithCpuDecode`], [`Backend::DspWithCpuDecode`]):
    /// false everywhere else.
    pub fn decode_on_cpu(&self) -> bool {
        self.engine.decode_on_cpu() || matches!(&*self.engine, Engine::Cpu(s) if s.model.has_dsp_prompt())
    }

    /// The positions `prompt` takes once [`Session::generate`] has put it
    /// in the chat template (when `opts.chat`): the prompt part of the
    /// context, before [`GenerateOptions::max_tokens`].
    pub fn prompt_len(&self, prompt: &str, opts: &GenerateOptions) -> usize {
        self.engine.text().encode(&render(self.engine.text(), prompt, opts)).len()
    }

    /// The positions a conversation takes once [`Session::chat`] has put it
    /// in the chat template (with `opts.thinking`): what a chat app checks
    /// against [`Session::context`] before it sends the next turn, to know
    /// when to drop old ones. Errors as [`Model::render_chat`].
    pub fn chat_prompt_len(&self, messages: &[Message], opts: &GenerateOptions) -> Result<usize, Error> {
        let text = self.engine.text();
        let n = text.encode(&render_chat(text, self.shared.audio.is_some(), messages, &opts.tools, opts.thinking)?).len();
        if let Some(a) = self.chat_audio_model(messages)? {
            // Each clip's one placeholder becomes a row per 80 ms.
            return Ok(n + messages.iter().flat_map(|m| &m.audio).map(|c| a.tokens(c.samples.len()) - 1).sum::<usize>());
        }
        if messages.iter().all(|m| m.images.is_empty()) {
            return Ok(n);
        }
        let v = self.chat_vision(messages)?;
        let mut extra = 0;
        for (k, img) in messages.iter().flat_map(|m| &m.images).enumerate() {
            extra += v.tokens_for(img).map_err(|e| Error::invalid(format!("image {}: {e}", k + 1)))? - 1;
        }
        Ok(n + extra)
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
        let filled = self.history.len();
        if pos > filled {
            return Err(Error::invalid(format!("position {pos} leaves a gap: positions 0..{filled} are filled, so eval may start at {filled} at most")));
        }
        if pos != 0 && pos < filled && !self.engine.can_rewind() {
            return Err(Error::invalid(format!(
                "this model keeps a running state (conv layers or a sliding-window ring) and cannot step back from {filled} to {pos}; continue at {filled} or restart at 0"
            )));
        }
        // Until the pass succeeds, nothing past `pos` is trusted.
        self.forget_from(pos);
        let ids: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
        // One token takes the decode step, as `generate` does after the
        // prompt: on the GPU and the DSP the batch path for one token is much
        // slower, and a caller's own loop should decode at generate's speed.
        let mut logits = match (&mut *self.engine, &ids[..]) {
            (Engine::Cpu(s), &[t]) => s.model.forward(t, pos).to_vec(),
            (Engine::Cpu(s), _) => s.model.forward_batch(&ids, pos).to_vec(),
            #[cfg(feature = "vulkan")]
            (Engine::Gpu(s), _) => {
                if s.decode.is_some() {
                    // `prefill`'s two branches: a pass from 0 is the GPU
                    // prompt (then the handover); later positions prompt
                    // (and decode) on the CPU copy, whose cache is the
                    // live one.
                    if pos == 0 {
                        s.prefill(&ids, 0).map_err(Error::backend)?
                    } else {
                        let cpu = s.decode.as_mut().unwrap();
                        if let &[t] = &ids[..] { cpu.forward(t, pos).to_vec() } else { cpu.forward_batch(&ids, pos).to_vec() }
                    }
                } else if let &[t] = &ids[..] {
                    s.model.forward(&s.gpu, t, pos).map_err(Error::backend)?.to_vec()
                } else {
                    s.model.forward_batch(&s.gpu, &ids, pos).map_err(Error::backend)?.to_vec()
                }
            }
            #[cfg(feature = "hexagon")]
            (Engine::Dsp(s), _) if s.decode.is_some() => {
                // As the GPU's: a pass from 0 is the DSP prompt (then the
                // hand-off); later positions run on the CPU copy.
                if pos == 0 {
                    s.prefill(&ids, 0).map_err(Error::backend)?
                } else {
                    let cpu = s.decode.as_mut().unwrap();
                    if let &[t] = &ids[..] { cpu.forward(t, pos).to_vec() } else { cpu.forward_batch(&ids, pos).to_vec() }
                }
            }
            #[cfg(feature = "hexagon")]
            (Engine::Dsp(s), &[t]) => s.model.forward(&s.dsp, t, pos).map_err(Error::backend)?.to_vec(),
            #[cfg(feature = "hexagon")]
            (Engine::Dsp(s), _) => s.model.prefill(&s.dsp, &ids, pos).map_err(Error::backend)?.to_vec(),
        };
        // A backend loaded with all_logits on returns every position's row;
        // the last one is this call's answer.
        if logits.len() > vocab {
            logits.drain(..logits.len() - vocab);
        }
        self.history.extend_from_slice(tokens);
        Ok(logits)
    }

    /// Generates from `prompt` and passes each piece of the reply to `emit`
    /// as soon as it exists, in the order it is produced. Pieces are bytes,
    /// not text: one character can be split across two tokens, so collect
    /// bytes and decode at the end (or use a lossy decoder that keeps its
    /// partial state). `emit` returning `false` stops the generation.
    ///
    /// An end-of-generation token ([`Session::is_eog`]), a
    /// [`GenerateOptions::stop`] string, [`GenerateOptions::max_tokens`]
    /// reply tokens, or the end of the context ends it first;
    /// [`Stats::finish`] says which.
    ///
    /// The session keeps the tokens its KV cache holds, so a prompt that
    /// starts like the last prompt and reply (the next turn of a chat) runs
    /// only from where they differ ([`Stats::reused_tokens`]). That needs a
    /// model whose whole state is the KV cache; LFM3 and Gemma 4 reuse only a
    /// prompt that continues the cache exactly, and restart at 0 otherwise.
    pub fn generate(&mut self, prompt: &str, opts: &GenerateOptions, emit: impl FnMut(&[u8]) -> bool) -> Result<Stats, Error> {
        self.generate_with_progress(prompt, opts, |_, _| true, emit)
    }

    /// [`Session::generate`] that reports reading the prompt:
    /// `on_prompt(done, total)` before the first token is read and after
    /// each chunk, in new tokens (`total` leaves out the tokens the cache
    /// already holds). Returning `false` stops: the call returns
    /// [`Finish::Stopped`] with no reply, and the cache keeps the chunks
    /// read, so the next call reuses them as it would a finished turn.
    ///
    /// The chunks are [`PROMPT_CHUNK`] tokens where the backend continues
    /// a prompt as it would run it whole (the CPU; the GPU and the DSP on
    /// their own); a backend whose first prompt is handed over to another
    /// (`GpuWithCpuDecode`, `GpuWithCpuPrompt`, `DspWithCpuDecode`), a
    /// prompt with images or clips, and lookup on the GPU or DSP read it in
    /// one step, between a report of 0 and one of `total`.
    pub fn generate_with_progress(
        &mut self,
        prompt: &str,
        opts: &GenerateOptions,
        mut on_prompt: impl FnMut(usize, usize) -> bool,
        emit: impl FnMut(&[u8]) -> bool,
    ) -> Result<Stats, Error> {
        validate(opts)?;
        if !opts.tools.is_empty() {
            return Err(Error::invalid("tools are given to a chat (Session::chat), not to a plain prompt"));
        }
        let text = Arc::clone(&self.shared.text);
        let rendered = render(&text, prompt, opts);
        self.run(&text.encode(&rendered), &[], opts, &mut on_prompt, emit)
    }

    /// Generates the assistant's next message of a conversation, rendered
    /// in the model family's chat template ([`Model::render_chat`]), as
    /// [`Session::generate`] does for one prompt; [`GenerateOptions::chat`]
    /// and [`GenerateOptions::system`] are not used. Successive calls with
    /// the conversation so far reuse the KV cache of the turns before.
    ///
    /// Images ([`Message::images`], user messages only) need a model loaded
    /// with an LFM3-VL vision encoder ([`LoadOptions::mmproj`]), on the CPU
    /// backend, without lookup or a draft model ([`ErrorKind::Unsupported`]
    /// otherwise). Each is scaled to fit [`LoadOptions::image_max_tokens`]
    /// and encoded on the session's threads when its tokens run (not again
    /// for an earlier turn the cache still holds); [`Stats::prefill`]
    /// includes the encoding.
    pub fn chat(&mut self, messages: &[Message], opts: &GenerateOptions, emit: impl FnMut(&[u8]) -> bool) -> Result<Stats, Error> {
        self.chat_with_progress(messages, opts, |_, _| true, emit)
    }

    /// [`Session::chat`] that reports reading the prompt and can stop it,
    /// as [`Session::generate_with_progress`].
    pub fn chat_with_progress(
        &mut self,
        messages: &[Message],
        opts: &GenerateOptions,
        mut on_prompt: impl FnMut(usize, usize) -> bool,
        emit: impl FnMut(&[u8]) -> bool,
    ) -> Result<Stats, Error> {
        validate(opts)?;
        let text = Arc::clone(&self.shared.text);
        let rendered = render_chat(&text, self.shared.audio.is_some(), messages, &opts.tools, opts.thinking)?;
        let ids = text.encode(&rendered);
        if let Some(a) = self.chat_audio_model(messages)? {
            return self.chat_audio(&a, messages, &ids, opts, &mut on_prompt, emit);
        }
        if messages.iter().all(|m| m.images.is_empty()) {
            return self.run(&ids, &[], opts, &mut on_prompt, emit);
        }
        let v = Arc::clone(self.chat_vision(messages)?);
        if opts.lookup > 0 || self.has_draft() {
            return Err(Error::unsupported("lookup and draft models do not take images yet"));
        }
        let image = text.token_id("<|image|>").ok_or_else(|| Error::unsupported("the tokenizer has no <|image|> token"))?;
        let mut patches = Vec::new();
        for (k, img) in messages.iter().flat_map(|m| &m.images).enumerate() {
            let p = crate::image::patches(img, &v.geometry).map_err(|e| Error::invalid(format!("image {}: {e}", k + 1)))?;
            patches.push((image_key(img), p));
        }
        let counts: Vec<usize> = patches.iter().map(|(_, p)| v.tokens(p)).collect();
        let (ids, firsts) = crate::model::vision::expand_image_tokens(&ids, image, &counts).map_err(Error::invalid)?;
        let images: Vec<PromptImage> = patches
            .into_iter()
            .zip(firsts)
            .zip(counts)
            .map(|(((key, patches), first), len)| PromptImage { span: ImageSpan { first, len, key }, media: Media::Image(patches) })
            .collect();
        self.run(&ids, &images, opts, &mut on_prompt, emit)
    }

    /// [`Session::chat`] on LFM3-Audio: each clip's `<|audio|>` repeated
    /// once per encoder row, the rows encoded when their tokens run.
    fn chat_audio(
        &mut self,
        a: &Lfm3Audio,
        messages: &[Message],
        ids: &[usize],
        opts: &GenerateOptions,
        on_prompt: &mut dyn FnMut(usize, usize) -> bool,
        emit: impl FnMut(&[u8]) -> bool,
    ) -> Result<Stats, Error> {
        let clips: Vec<&Audio> = messages.iter().flat_map(|m| &m.audio).collect();
        if clips.is_empty() {
            return self.run(ids, &[], opts, on_prompt, emit);
        }
        if opts.lookup > 0 || self.has_draft() {
            return Err(Error::unsupported("lookup and draft models do not take audio yet"));
        }
        let placeholder = self.shared.text.token_id(crate::chat::LFM3_AUDIO).ok_or_else(|| Error::unsupported("the tokenizer has no <|audio|> token"))?;
        let counts: Vec<usize> = clips.iter().map(|c| a.tokens(c.samples.len())).collect();
        let (ids, firsts) = crate::model::vision::expand_image_tokens(ids, placeholder, &counts).map_err(|e| Error::invalid(e.replace("image", "audio")))?;
        let media: Vec<PromptImage> = clips
            .iter()
            .zip(firsts)
            .zip(counts)
            .map(|((c, first), len)| PromptImage { span: ImageSpan { first, len, key: audio_key(c) }, media: Media::Audio(c.samples.clone()) })
            .collect();
        self.run(&ids, &media, opts, on_prompt, emit)
    }

    /// LFM3-Audio's speech for `text` (the system prompt names the language
    /// and the voice): the prompt prefilled with `<|audio_start|>`, then
    /// frames until the end-of-audio code, at most `max_frames`, decoded by
    /// the codec as they come (`on_audio` gets the first frame's samples,
    /// then `chunk` frames' at a time, and may stop it). Returns all the
    /// samples (24 kHz).
    fn speak_lfm3(
        &mut self,
        system: &str,
        text: &str,
        sampling: &SpeechSampling,
        max_frames: usize,
        chunk: usize,
        on_audio: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<Vec<f32>, Error> {
        let messages = [Message::system(system), Message::user(text)];
        let mut all = Vec::new();
        let text_sampler = Sampler::unchecked(0.0, 0.0, 0, sampling.seed);
        // Frames, plus the end-of-audio frame and the text slot after it.
        let max = max_frames.saturating_add(2);
        self.speech_reply(&messages, "<|audio_start|>", text_sampler, sampling, max, Some(max_frames), chunk, &mut |e| match e {
            SpeechEvent::Audio(w) => {
                all.extend_from_slice(w);
                on_audio(w)
            }
            SpeechEvent::Text(_) => true,
        })?;
        Ok(all)
    }

    /// A reply in speech and text from LFM3-Audio ([`LoadOptions::mmproj`]
    /// with the speech generator): the model card's voice chat, text and
    /// speech interleaved (6 text tokens, then 12 frames of 80 ms, and so
    /// on until the text is done, then the rest of the speech). `on` gets
    /// [`SpeechEvent::Text`] pieces and [`SpeechEvent::Audio`] chunks
    /// (24 kHz) as they are made, and returns false to stop.
    ///
    /// `messages` as for [`Session::chat`], clips (16 kHz) in user
    /// messages; without a system message the card's (`Respond with
    /// interleaved text and audio.`) is added. `opts` samples the text
    /// (`temperature`, `top_p`, `top_k`, `seed`; `max_tokens` caps the
    /// reply's slots, text tokens and frames together); `speech` samples
    /// the frames (`temperature`, `top_k`, `top_p`, `repetition_penalty`
    /// with the card's defaults) and sets the chunk size (`chunk_ms`); its
    /// `voice`, `language` and `max_seconds` do not apply. The session's
    /// cache is replaced (no reuse across calls yet). CPU only.
    pub fn chat_speech(
        &mut self,
        messages: &[Message],
        opts: &GenerateOptions,
        speech: &SpeakOptions,
        on: &mut dyn FnMut(SpeechEvent) -> bool,
    ) -> Result<Stats, Error> {
        validate(opts)?;
        if speech.voice.is_some() || speech.language.is_some() || speech.max_seconds.is_some() {
            return Err(Error::invalid("an interleaved reply takes no voice, language or max_seconds"));
        }
        if opts.lookup > 0 || self.has_draft() {
            return Err(Error::unsupported("lookup and draft models do not speak"));
        }
        let mut talk: Vec<Message> = Vec::with_capacity(messages.len() + 1);
        if messages.first().is_none_or(|m| m.role != Role::System) {
            talk.push(Message::system("Respond with interleaved text and audio."));
        }
        talk.extend_from_slice(messages);
        let text_sampler = sampler(&self.shared.text, &GenerateOptions { temperature: Some(opts.temperature.unwrap_or(0.0)), ..opts.clone() })?;
        let seed = match speech.seed {
            0 => opts.seed,
            s => s,
        };
        let sampling = SpeechSampling {
            temperature: speech.temperature.unwrap_or(1.0),
            top_k: speech.top_k.unwrap_or(128),
            top_p: speech.top_p.unwrap_or(1.0),
            penalty: speech.repetition_penalty.unwrap_or(1.1),
            seed: if seed == 0 { SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1) } else { seed },
        };
        if !(sampling.temperature >= 0.0 && sampling.top_p > 0.0 && sampling.top_p <= 1.0 && sampling.penalty > 0.0) {
            return Err(Error::invalid("the speech's temperature must be ≥ 0, top_p in (0, 1] and the repetition penalty > 0"));
        }
        let chunk = (speech.chunk_ms.unwrap_or(320) / 80).max(1) as usize;
        self.speech_reply(&talk, "<|mixed_start|>", text_sampler, &sampling, opts.max_tokens, None, chunk, on)
    }

    /// The body of [`Session::speak_lfm3`] and [`Session::chat_speech`]:
    /// the prompt (`messages` with `prefill`, clips encoded into it), then
    /// [`crate::model::lfm3_audio::generate`] from the mode the prefill
    /// starts, the frames decoded `chunk` at a time (the first alone). With
    /// `frames_only`, the reply ends at the speech's end or after that many
    /// frames.
    #[allow(clippy::too_many_arguments)]
    fn speech_reply(
        &mut self,
        messages: &[Message],
        prefill: &str,
        mut text_sampler: Sampler,
        sampling: &SpeechSampling,
        max_slots: usize,
        frames_only: Option<usize>,
        chunk: usize,
        on: &mut dyn FnMut(SpeechEvent) -> bool,
    ) -> Result<Stats, Error> {
        use crate::model::lfm3_audio::{Mode, Slot, SpeechLm, generate, random_order};
        let a = self
            .chat_audio_model(messages)?
            .ok_or_else(|| Error::unsupported("this model does not speak (an LFM3-Audio model loaded with its audio mmproj)"))?;
        let Some((depth, codec)) = &a.speech else { return Err(Error::unsupported("this mmproj has no speech generator (clip.has_gen_audio_encoder)")) };
        let text = Arc::clone(&self.shared.text);
        let ids = SpeechIds::find(&|t| text.token_id(t)).map_err(Error::invalid)?;
        let prompt = text.encode(&crate::chat::lfm3_audio_messages(messages, prefill));
        let clips: Vec<&Audio> = messages.iter().flat_map(|m| &m.audio).collect();
        let counts: Vec<usize> = clips.iter().map(|c| a.tokens(c.samples.len())).collect();
        let (prompt, firsts) =
            crate::model::vision::expand_image_tokens(&prompt, ids.audio, &counts).map_err(|e| Error::invalid(e.replace("image", "audio")))?;
        let seq_len = self.shared.seq_len;
        if prompt.len() + 2 > seq_len {
            return Err(Error::invalid(format!("the prompt takes {} tokens; the context holds {seq_len}", prompt.len())));
        }
        let mode = if prefill == "<|audio_start|>" { Mode::Audio } else { Mode::Interleaved };
        self.history.clear();
        self.images.clear();
        let t0 = Instant::now();
        // The clips' rows (on a GPU model, through the GPU's encoder).
        let rows: Vec<Vec<f32>> =
            clips.iter().map(|c| encode_media(&mut self.engine, &self.shared, &Media::Audio(c.samples.clone()))).collect::<Result<_, _>>()?;
        let embeds: Vec<(usize, &[f32])> = firsts.iter().zip(&rows).map(|(&f, r)| (f, r.as_slice())).collect();
        #[cfg(any(feature = "vulkan", feature = "hexagon"))]
        let n = prompt.len();
        // The LM: the CPU's, or the GPU's (its decode on the GPU, or on its
        // CPU copy). A device runs the prompt but its last token, then a
        // decode step for that one, which leaves the hidden state the depth
        // decoder reads.
        #[cfg(any(feature = "vulkan", feature = "hexagon"))]
        let media_pool;
        #[cfg(feature = "vulkan")]
        let mut on_gpu;
        #[cfg(feature = "hexagon")]
        let mut on_dsp;
        let (lm, logits): (&mut dyn SpeechLm, Vec<f32>) = match &mut *self.engine {
            Engine::Cpu(cpu) => {
                let l = cpu.model.forward_batch_with(&prompt, 0, &embeds).to_vec();
                (&mut cpu.model, l)
            }
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => {
                let s = &mut **s;
                if s.model.hidden().is_none() && s.decode.is_none() {
                    return Err(Error::unsupported("speech on the gpu runs on the per-layer path (LFM3)"));
                }
                s.prefill_with(&prompt[..n - 1], 0, &embeds).map_err(Error::backend)?;
                match &mut s.decode {
                    Some(cpu) => {
                        let l = cpu.forward(prompt[n - 1], n - 1).to_vec();
                        (cpu, l)
                    }
                    None => {
                        media_pool = self.shared.media_pool()?;
                        on_gpu = GpuLm { s, pool: media_pool.as_ref() };
                        let l = on_gpu.step(prompt[n - 1], n - 1).map_err(Error::backend)?.to_vec();
                        (&mut on_gpu, l)
                    }
                }
            }
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => {
                let s = &mut **s;
                if s.model.hidden().is_none() {
                    return Err(Error::unsupported("speech on the dsp runs on its per-layer path (LFM3)"));
                }
                s.prefill_with(&prompt[..n - 1], 0, &embeds).map_err(Error::backend)?;
                match &mut s.decode {
                    Some(cpu) => {
                        let l = cpu.forward(prompt[n - 1], n - 1).to_vec();
                        (cpu, l)
                    }
                    None => {
                        media_pool = self.shared.media_pool()?;
                        on_dsp = DspLm { s, pool: media_pool.as_ref() };
                        let l = on_dsp.step(prompt[n - 1], n - 1).map_err(Error::backend)?.to_vec();
                        (&mut on_dsp, l)
                    }
                }
            }
        };
        let prefill_time = t0.elapsed();
        let nc = depth.codebooks;
        let mut audio: Vec<Sampler> = (0..nc)
            .map(|c| {
                let mut s = Sampler::unchecked(sampling.temperature, sampling.top_p, sampling.top_k, sampling.seed.wrapping_add(c as u64 + 1));
                s.set_penalties(Penalties { last_n: 4096, repeat: sampling.penalty, ..Penalties::default() }).map_err(|e| Error::invalid(e.to_string()))?;
                Ok(s)
            })
            .collect::<Result<_, Error>>()?;
        let mut rng = sampling.seed | 1;
        let (mut stream, mut pending, mut frames) = (codec.stream(), Vec::new(), 0usize);
        let (mut stopped, mut last, mut prev, mut slots) = (false, None::<usize>, ids.eos, 0usize);
        let max_slots = max_slots.min(seq_len - prompt.len());
        let t1 = Instant::now();
        generate(
            &mut *lm,
            depth,
            &ids,
            logits,
            prompt.len(),
            mode,
            max_slots,
            &self.shared.suppress[..2],
            &mut text_sampler,
            &mut audio,
            &mut || random_order(nc, &mut rng),
            &mut |slot, pool| match slot {
                Slot::Text(t) => {
                    last = Some(t);
                    if frames_only.is_some() {
                        return false;
                    }
                    if [ids.eos, ids.text_end, ids.audio_start, ids.mixed_start].contains(&t) {
                        return true;
                    }
                    slots += 1;
                    let piece = text.piece(prev, t);
                    prev = t;
                    if !piece.is_empty() && !on(SpeechEvent::Text(&piece)) {
                        stopped = true;
                        return false;
                    }
                    true
                }
                Slot::Frame(codes) => {
                    last = None;
                    slots += 1;
                    pending.extend_from_slice(codes);
                    frames += 1;
                    let want = if frames == 1 { 1 } else { chunk };
                    if pending.len() / nc >= want {
                        let w = codec.decode_next(&mut stream, &pending, pool);
                        pending.clear();
                        if !on(SpeechEvent::Audio(&w)) {
                            stopped = true;
                            return false;
                        }
                    }
                    frames_only.is_none_or(|m| frames < m)
                }
            },
        )
        .map_err(Error::backend)?;
        if !stopped {
            let mut w = codec.decode_next(&mut stream, &pending, lm.pool());
            w.extend(codec.finish(&mut stream));
            if !w.is_empty() {
                on(SpeechEvent::Audio(&w));
            }
        }
        let ended = last.is_some_and(|t| t == ids.eos || t == ids.text_end) || (frames_only.is_some() && last.is_some());
        let finish = if stopped {
            Finish::Stopped
        } else if ended {
            Finish::EndOfGeneration
        } else {
            Finish::Length
        };
        Ok(Stats {
            prefill_tokens: prompt.len(),
            prefill: prefill_time,
            decode_tokens: slots,
            decode: t1.elapsed(),
            reply_tokens: slots,
            finish,
            ..Default::default()
        })
    }

    /// The audio model of an LFM3-Audio session, `messages` checked for it
    /// (no images, clips at 16 kHz in user messages, the CPU); `None` for
    /// other models, which take no clips.
    fn chat_audio_model(&self, messages: &[Message]) -> Result<Option<Arc<Lfm3Audio>>, Error> {
        let Some(a) = &self.shared.audio else {
            if messages.iter().any(|m| !m.audio.is_empty()) {
                return Err(Error::unsupported("this model was loaded without an audio encoder (an LFM3-Audio model with its mmproj)"));
            }
            return Ok(None);
        };
        if messages.iter().any(|m| !m.images.is_empty()) {
            return Err(Error::unsupported("LFM3-Audio takes no images"));
        }
        if messages.iter().any(|m| m.role != Role::User && !m.audio.is_empty()) {
            return Err(Error::invalid("audio goes in user messages"));
        }
        for (k, c) in messages.iter().flat_map(|m| &m.audio).enumerate() {
            if c.rate != 16000 {
                return Err(Error::invalid(format!("clip {}: {} Hz; LFM3-Audio takes 16 kHz (resample it first)", k + 1, c.rate)));
            }
            if c.samples.is_empty() {
                return Err(Error::invalid(format!("clip {}: no samples", k + 1)));
            }
        }
        Ok(Some(Arc::clone(a)))
    }

    /// The vision encoder a chat with `messages`' images runs on, or why
    /// there is none.
    fn chat_vision(&self, messages: &[Message]) -> Result<&Arc<Vision>, Error> {
        if messages.iter().any(|m| m.role != Role::User && !m.images.is_empty()) {
            return Err(Error::invalid("images go in user messages"));
        }
        let v = self.shared.vision.as_ref().ok_or_else(|| Error::unsupported("this model was loaded without a vision encoder (LoadOptions::mmproj)"))?;
        if v.kind != VisionKind::Lfm3Vl {
            return Err(Error::unsupported("chat with images needs an LFM3-VL model; Qwen3.5's vision encoder answers decide_images"));
        }
        Ok(v)
    }

    /// Whether the model answers decision requests ([`Session::decide`]).
    pub fn is_decision_model(&self) -> bool {
        self.shared.text.decision().is_some()
    }

    /// Answers a decision request: typed answers (`choice`, `score`,
    /// `noul`) with a calibrated probability for every option, from one
    /// forward pass and no generated text. `request` is JSON:
    ///
    /// ```json
    /// {"state": "The customer was charged twice and wants the money back.",
    ///  "questions": {
    ///    "team": {"type": "choice", "instructions": "Which team?",
    ///             "criteria": {"billing": "Payments", "delivery": "Shipping"}},
    ///    "urgency": {"type": "score", "criteria": ["Low", "Medium", "High"]},
    ///    "refund": {"type": "noul", "instructions": "Is it a refund request?"}}}
    /// ```
    ///
    /// The state may be any JSON value; 1 to 16 questions with 1 to 62
    /// options each. [`Decision::to_json`] gives the answer in the shape of
    /// the model's reference `DecisionEngine.predict`.
    ///
    /// Only a decision model can answer ([`ErrorKind::Unsupported`]
    /// otherwise, and on the GPU and the DSP for now); a malformed request
    /// or one longer than the context is [`ErrorKind::InvalidInput`]. The
    /// pass starts at position 0, so the session's cache is replaced.
    pub fn decide(&mut self, request: &str) -> Result<Decision, Error> {
        self.decide_images(request, &[])
    }

    /// Whether the model was loaded with a vision encoder
    /// ([`LoadOptions::mmproj`]) and so takes images.
    pub fn has_vision(&self) -> bool {
        self.shared.vision.is_some()
    }

    /// [`Session::decide`] with images: the pictures the request is about,
    /// decoded to RGB by the caller (the library opens no files). They
    /// lead the user turn as "Picture 1", "Picture 2", …; a request may
    /// name them in `"images"` (as the reference's file paths), and then
    /// the count must match. At most 8. Each image is scaled to fit
    /// [`LoadOptions::image_max_tokens`] and encoded on the session's
    /// threads; the timing includes the encoding.
    pub fn decide_images(&mut self, request: &str, images: &[Image]) -> Result<Decision, Error> {
        let t0 = Instant::now();
        let text = Arc::clone(&self.shared.text);
        let profile = text.decision().ok_or_else(|| Error::unsupported("this model is not a decision model"))?;
        let req = crate::format::json::Json::parse(request).map_err(|e| Error::invalid(format!("the request is not JSON: {e}")))?;
        let compiled = crate::decision::compile(&req, images.len()).map_err(Error::invalid)?;
        let mut ids = text.encode(&compiled.prompt);
        let vision = match (images.is_empty(), &self.shared.vision) {
            (true, _) => None,
            (false, Some(v)) => Some(Arc::clone(v)),
            (false, None) => return Err(Error::unsupported("this model was loaded without a vision encoder (LoadOptions::mmproj)")),
        };
        let vocab = self.engine.vocab_size();
        let limit = self.engine.seq_len();
        self.forget_from(0);
        // The only engine of a CPU-only build.
        #[allow(irrefutable_let_patterns)]
        let Engine::Cpu(s) = &mut *self.engine else {
            return Err(Error::unsupported("decision requests run on the CPU backend only, for now"));
        };
        let logits = match vision {
            None => {
                let rows = crate::decision::read_positions(&ids, profile.marker, compiled.fields.len()).map_err(Error::invalid)?;
                if ids.len() > limit {
                    return Err(Error::invalid(format!("the request is {} tokens, more than the {limit}-position context", ids.len())));
                }
                let logits = s.model.forward_batch_rows(&ids, 0, &rows).to_vec();
                self.history.extend(ids.iter().map(|&t| t as u32));
                (logits, ids.len())
            }
            Some(v) => {
                let pad = profile.image_pad.ok_or_else(|| Error::unsupported("the tokenizer has no image token"))?;
                let mut encoded = Vec::with_capacity(images.len());
                for (k, img) in images.iter().enumerate() {
                    let p = crate::image::patches(img, &v.geometry).map_err(|e| Error::invalid(format!("image {}: {e}", k + 1)))?;
                    let (gh, gw) = (p.grid_h / v.geometry.merge, p.grid_w / v.geometry.merge);
                    encoded.push((gh, gw, v.encode(&p, s.model.pool())));
                }
                let grids: Vec<(usize, usize)> = encoded.iter().map(|&(gh, gw, _)| (gh, gw)).collect();
                let x = crate::decision::expand_images(&ids, pad, &grids).map_err(Error::invalid)?;
                let spans: Vec<(usize, &[f32])> = x.firsts.iter().zip(&encoded).map(|(&f, (_, _, e))| (f, e.as_slice())).collect();
                let pos = x.pos;
                ids = x.ids;
                let rows = crate::decision::read_positions(&ids, profile.marker, compiled.fields.len()).map_err(Error::invalid)?;
                if ids.len() > limit {
                    return Err(Error::invalid(format!("the request is {} tokens with its images, more than the {limit}-position context", ids.len())));
                }
                let mm = crate::model::Multimodal { pos: &pos, embeds: &spans };
                // The cache now holds positions that are not token indices:
                // nothing may continue from it, so the history stays empty.
                (s.model.forward_batch_rows_mm(&ids, &rows, &mm).to_vec(), ids.len())
            }
        };
        let (logits, n) = logits;
        let answers = crate::decision::read(profile, &compiled, &logits, vocab);
        Ok(Decision { answers, model: profile.name.clone(), input_tokens: n, temperature: profile.temperature, elapsed: t0.elapsed() })
    }

    /// Forgets what the KV cache holds, so the next [`Session::generate`] or
    /// [`Session::chat`] runs its whole prompt from position 0 (as
    /// `llama-server`'s `cache_prompt: false`). A reused prompt runs its new
    /// part, and at least its last token, as decode steps or a smaller batch,
    /// which can differ from one whole prefill in the last bits and so turn
    /// a greedy near-tie; a fresh run is the same for every cache state.
    pub fn clear(&mut self) {
        self.forget_from(0);
    }

    /// The loops per token of a looped model (Dory2, [`LoadOptions::loops`]);
    /// `None` for a model without loops.
    pub fn loops(&self) -> Option<usize> {
        match &*self.engine {
            Engine::Cpu(s) => s.model.loops(),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Runs a looped model with `loops` loops per token from now on, in this
    /// session only (a new one starts with [`LoadOptions::loops`]). Nothing
    /// is loaded again, but each loop has its own KV cache: another count
    /// empties it as [`Session::clear`] does, so the next prompt is read
    /// whole. The count it already has changes nothing. A count the model
    /// does not take is [`ErrorKind::InvalidInput`], a model without loops
    /// [`ErrorKind::Unsupported`].
    pub fn set_loops(&mut self, loops: usize) -> Result<(), Error> {
        match self.loops() {
            None => return Err(Error::unsupported("a loop count is for looped models (a dory2 GGUF on the CPU)")),
            Some(now) if now == loops => return Ok(()),
            Some(_) => {}
        }
        let done = match &mut *self.engine {
            Engine::Cpu(s) => s.model.set_loops(loops),
            #[allow(unreachable_patterns)]
            _ => false,
        };
        if !done {
            return Err(Error::invalid(format!("{loops} loops: more than this model runs, or none")));
        }
        self.clear();
        Ok(())
    }

    /// Whether `token` ends a generation: the family's end-of-text and
    /// end-of-turn tokens. As [`Model::is_eog`].
    pub fn is_eog(&self, token: u32) -> bool {
        self.shared.text.is_stop(token as usize)
    }

    /// The generation itself, for a prompt already in tokens.
    fn run(
        &mut self,
        prompt_ids: &[usize],
        images: &[PromptImage],
        opts: &GenerateOptions,
        on_prompt: &mut dyn FnMut(usize, usize) -> bool,
        mut emit: impl FnMut(&[u8]) -> bool,
    ) -> Result<Stats, Error> {
        let has_draft = self.has_draft();
        if opts.lookup > 0 && has_draft {
            return Err(Error::invalid("lookup and a draft model cannot be used together"));
        }
        let speculative = opts.lookup > 0 || (has_draft && opts.draft_k > 0);
        if speculative && self.engine.config().has_delta() {
            return Err(Error::unsupported("lookup and draft models need a state that rolls back; Gated DeltaNet layers (Qwen3.5, Dory2) keep none"));
        }
        let text = Arc::clone(&self.shared.text);
        // Lookup and draft models check drafts against the plain
        // distribution: min-p and the penalties are dropped, and said so.
        let mut dropped = Dropped::default();
        let plain_opts;
        let opts = if speculative {
            dropped = Dropped { min_p: opts.min_p > 0.0, penalties: !opts.penalties.off() };
            plain_opts = GenerateOptions { min_p: 0.0, penalties: Penalties::default(), ..opts.clone() };
            &plain_opts
        } else {
            opts
        };
        let mut sampler = sampler(&text, opts)?;
        let n_prompt = prompt_ids.len();
        let limit = self.engine.seq_len();
        if n_prompt == 0 {
            return Err(Error::invalid("the prompt is empty (it has no tokens; give text, or chat for a template)"));
        }
        if n_prompt >= limit {
            return Err(Error::invalid(format!("the prompt needs {n_prompt} positions, the context holds {limit}")));
        }
        // The thinking-span filter is always in the path; with hide_think
        // off it passes everything through.
        let (open, close) = text.think_tags();
        let mut filter = ThinkFilter::tags(opts.hide_think, open, close);
        // The templates of the reasoning models open the span in the prompt
        // (LFM3 ends the assistant turn with `<think>`), so the filter has
        // to see it. With `echo`, what it lets through is emitted first.
        let ids32: Vec<u32> = prompt_ids.iter().map(|&t| t as u32).collect();
        let prompt_text = detokenize(&text, &ids32)?;
        let echoed = filter.prompt(&prompt_text);
        if opts.echo && !echoed.is_empty() && !emit(&echoed) {
            return Ok(Stats { finish: Finish::Stopped, ..Stats::default() });
        }
        // Stop strings, then the think filter, then the caller. A stop string
        // is matched on the model's own text (a reasoning span included) and
        // is not emitted.
        let mut stops = StopMatcher::new(&opts.stop);
        // With tools, a call's markup is taken out after the stop strings
        // and before the think filter (the capture follows the reasoning
        // span itself: a call inside it is text).
        let mut capture = (!opts.tools.is_empty()).then(|| {
            // The prompt leaves the span open when its last opening tag
            // comes after its last closing one (LFM3 with thinking on).
            let last = |tag: &[u8]| if tag.is_empty() { None } else { prompt_text.windows(tag.len()).rposition(|w| w == tag) };
            let in_think = match (last(open), last(close)) {
                (Some(o), Some(c)) => o > c,
                (o, _) => o.is_some(),
            };
            crate::toolcall::ToolCapture::new(text.tool_call_open(), (open, close), in_think)
        });
        let mut finish = None;
        let mut replied = 0;
        // A stop while the prompt is read ends the call as a stop.
        let cancelled = std::cell::Cell::new(false);
        let mut on_prompt = |done: usize, total: usize| {
            let go = on_prompt(done, total);
            cancelled.set(cancelled.get() || !go);
            go
        };
        let mut write = |piece: &[u8]| {
            replied += 1;
            let (out, hit) = stops.feed(piece);
            let out = match &mut capture {
                Some(c) => c.feed(&out),
                None => out,
            };
            let more = emit(&filter.feed(&out));
            if hit {
                finish = Some(Finish::StopString);
            } else if !more {
                finish = Some(Finish::Stopped);
            }
            !hit && more
        };

        let mut stats = if speculative {
            // Prompt lookup and draft models run their own loops from 0, and
            // count positions as llama2.c does: one reply token more than the
            // positions after the prompt.
            let positions = (n_prompt + opts.max_tokens - 1).min(limit);
            let prompt = detokenize(&text, &ids32)?;
            // Their loops encode text; the ids round-trip through it.
            let prompt = String::from_utf8_lossy(&prompt).into_owned();
            self.forget_from(0);
            self.speculative(&prompt, &mut sampler, positions, opts, &mut on_prompt, &mut write)?
        } else {
            self.plain(prompt_ids, images, &mut sampler, opts.max_tokens, &mut on_prompt, &mut write)?
        };
        drop(write);
        if cancelled.get() {
            finish = Some(Finish::Stopped);
        }
        let mut tail = stops.finish();
        let mut calls = Vec::new();
        if let Some(c) = &mut capture {
            if finish != Some(Finish::StopString) {
                let more = c.feed(&tail);
                tail = more;
            }
            let (held, captured) = c.finish();
            tail.extend(held);
            if let Some(captured) = captured {
                let parsed = std::str::from_utf8(&captured).ok().and_then(|t| text.parse_tool_calls(t, &opts.tools));
                match parsed {
                    Some(p) => calls = p,
                    // Not a well-formed call (cut short, or not one): text.
                    None => tail.extend(captured),
                }
            }
        }
        if finish != Some(Finish::StopString) {
            tail = filter.feed(&tail);
        }
        tail.extend(filter.finish());
        if !tail.is_empty() && finish != Some(Finish::Stopped) {
            emit(&tail);
        }
        stats.reply_tokens = replied;
        stats.dropped = dropped;
        stats.finish = finish.unwrap_or(if replied >= opts.max_tokens || n_prompt + replied > limit { Finish::Length } else { Finish::EndOfGeneration });
        if !calls.is_empty() && stats.finish != Finish::Stopped {
            stats.finish = Finish::ToolCalls;
            stats.tool_calls = calls;
        }
        Ok(stats)
    }

    /// Plain decoding: the prompt from the first position the cache does not
    /// already hold, then one decode step per reply token.
    fn plain(
        &mut self,
        prompt: &[usize],
        images: &[PromptImage],
        sampler: &mut Sampler,
        max_tokens: usize,
        on_prompt: &mut dyn FnMut(usize, usize) -> bool,
        write: &mut impl FnMut(&[u8]) -> bool,
    ) -> Result<Stats, Error> {
        let n = prompt.len();
        let limit = self.engine.seq_len();
        let start = self.reusable(prompt, images);
        self.forget_from(start);
        // The penalties count the whole prompt, as llama-server's do.
        for &t in prompt {
            sampler.accept(t);
        }
        let text = Arc::clone(&self.shared.text);
        let t0 = Instant::now();
        // The images whose tokens run now: encoded, then given as rows.
        let fresh: Vec<&PromptImage> = images.iter().filter(|i| i.span.first >= start).collect();
        // The new tokens, in chunks where the backend continues a prompt as
        // it would run it whole; each chunk joins the history when it is in
        // the cache, so a stop keeps what was read for the next call.
        let total = n - start;
        let stopped = |read: usize| Ok(Stats { prefill_tokens: read, prefill: t0.elapsed(), reused_tokens: start, ..Stats::default() });
        if !on_prompt(0, total) {
            return stopped(0);
        }
        let mut logits = Vec::new();
        if fresh.is_empty() {
            let chunk = self.engine.prompt_chunk(start).unwrap_or(total).max(1);
            let mut at = start;
            while at < n {
                let end = (at + chunk).min(n);
                logits = self.engine.prefill(&prompt[at..end], at)?;
                self.history.extend(prompt[at..end].iter().map(|&t| t as u32));
                at = end;
                if !on_prompt(at - start, total) {
                    return stopped(at - start);
                }
            }
        } else {
            let mut rows = Vec::with_capacity(fresh.len());
            for i in &fresh {
                rows.push(encode_media(&mut self.engine, &self.shared, &i.media)?);
            }
            let embeds: Vec<(usize, &[f32])> = fresh.iter().zip(&rows).map(|(i, r)| (i.span.first, r.as_slice())).collect();
            logits = self.engine.prefill_with(&prompt[start..], start, &embeds)?;
            self.history.extend(prompt[start..].iter().map(|&t| t as u32));
            self.images.extend(fresh.iter().map(|i| i.span));
            if !on_prompt(total, total) {
                return stopped(total);
            }
        }
        let mut stats = Stats { prefill_tokens: total, prefill: t0.elapsed(), reused_tokens: start, ..Stats::default() };
        // Greedy decoding without penalties takes the device's own argmax
        // (GPU, DSP) instead of reading the logits back.
        let suppress = self.shared.suppress.clone();
        let device_argmax = sampler.temperature == 0.0 && !sampler.shapes_logits() && suppress.is_empty() && self.engine.has_device_argmax();
        let t1 = Instant::now();
        crate::pool::profile::start();
        let (mut token, mut pos, mut replied, mut next_known) = (prompt[n - 1], n, 0, None);
        loop {
            let next = match next_known.take() {
                Some(t) => t,
                None => {
                    for &t in &suppress {
                        logits[t] = f32::NEG_INFINITY;
                    }
                    sampler.pick(&mut logits)
                }
            };
            sampler.accept(next);
            if text.is_stop(next) || !write(&text.piece(token, next)) {
                break;
            }
            replied += 1;
            // The last reply token needs no pass: nothing reads its logits.
            if replied >= max_tokens || pos >= limit {
                break;
            }
            next_known = self.engine.step(next, pos, &mut logits, device_argmax)?;
            self.history.push(next as u32);
            token = next;
            pos += 1;
        }
        stats.decode = t1.elapsed();
        stats.decode_tokens = pos - n;
        crate::pool::profile::report("decode", pos - n);
        Ok(stats)
    }

    /// The first position `prompt` has to run from: past the part the cache
    /// already holds, where the model allows it.
    fn reusable(&self, prompt: &[usize], images: &[PromptImage]) -> usize {
        let held = &self.history;
        let mut common = held.iter().zip(prompt).take_while(|(a, b)| **a as usize == **b).count();
        // Image tokens are all the same id: the cache holds an image's part
        // of the prompt only if the same image is there (and runs again from
        // its first token otherwise).
        let new: Vec<ImageSpan> = images.iter().map(|i| i.span).collect();
        for (a, b) in [(&self.images, &new), (&new, &self.images)] {
            for span in a.iter().filter(|x| !b.contains(x)) {
                common = common.min(span.first);
            }
        }
        // The last prompt token always runs: its logits pick the first reply
        // token.
        let start = common.min(prompt.len() - 1);
        let start = if self.engine.can_rewind() {
            start
        } else if start == held.len() {
            // A running state (conv, sliding window) can only go on.
            start
        } else {
            0
        };
        // With a CPU copy for the prompt, a pass from a later position takes
        // the GPU's decode step per token: worth it for a short new turn
        // only.
        if self.engine.hybrid() && prompt.len() - start > HYBRID_STEPS { 0 } else { start }
    }

    fn speculative(
        &mut self,
        prompt: &str,
        sampler: &mut Sampler,
        positions: usize,
        opts: &GenerateOptions,
        on_prompt: &mut dyn FnMut(usize, usize) -> bool,
        write: &mut impl FnMut(&[u8]) -> bool,
    ) -> Result<Stats, Error> {
        if self.engine.decode_on_cpu() {
            return Err(Error::unsupported(
                "lookup/draft decoding needs the device's decode loop; this backend decodes on the CPU (LFM3's conv rollback and the device's speculative pass are not part of it)",
            ));
        }
        Ok(match &mut *self.engine {
            Engine::Cpu(s) => {
                s.lookup_fixed = opts.lookup_fixed;
                let k = opts.draft_k;
                match &mut self.draft {
                    Some(d) if k > 0 => Stats::speculative(s.generate_draft(d, prompt, sampler, positions, k, on_prompt, write)),
                    _ => Stats::speculative(s.generate_lookup(prompt, sampler, positions, opts.lookup, opts.ngram, on_prompt, write)),
                }
            }
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => {
                s.lookup_fixed = opts.lookup_fixed;
                Stats::speculative(s.generate_lookup(prompt, sampler, positions, opts.lookup, opts.ngram, on_prompt, write).map_err(Error::backend)?)
            }
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => {
                s.lookup_fixed = opts.lookup_fixed;
                if s.drafter.is_some() && opts.draft_k > 0 {
                    Stats::speculative(s.generate_dflash(prompt, sampler, positions, opts.draft_k, on_prompt, write).map_err(Error::backend)?)
                } else {
                    Stats::speculative(s.generate_lookup(prompt, sampler, positions, opts.lookup, opts.ngram, on_prompt, write).map_err(Error::backend)?)
                }
            }
        })
    }
}

/// The tokens a prompt is read in between reports to
/// [`Session::chat_with_progress`]'s `on_prompt` (a stop takes effect at the
/// next one). On the phone's CPU the batched pass keeps its speed at this
/// size (plans/app-api.md).
pub const PROMPT_CHUNK: usize = 256;

/// With a CPU copy of the model for the prompt ([`Backend::GpuWithCpuPrompt`]),
/// the most new prompt tokens a reused cache runs as GPU decode steps; more
/// restart the prompt at 0 on the CPU.
const HYBRID_STEPS: usize = 32;

/// Why a generation ended.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Finish {
    /// [`GenerateOptions::max_tokens`], or the end of the context (OpenAI's
    /// `"length"`).
    #[default]
    Length,
    /// The model produced an end-of-generation token (OpenAI's `"stop"`).
    EndOfGeneration,
    /// The reply reached one of [`GenerateOptions::stop`] (OpenAI's
    /// `"stop"`).
    StopString,
    /// `emit` returned `false`.
    Stopped,
    /// The model called tools ([`Stats::tool_calls`]; OpenAI's
    /// `"tool_calls"`).
    ToolCalls,
}

/// Holds back the end of the reply while it could still be the start of a
/// stop string, so a stop string split across tokens is never emitted.
struct StopMatcher<'a> {
    stops: Vec<&'a [u8]>,
    held: Vec<u8>,
}

impl<'a> StopMatcher<'a> {
    fn new(stops: &'a [String]) -> StopMatcher<'a> {
        StopMatcher { stops: stops.iter().map(|s| s.as_bytes()).filter(|s| !s.is_empty()).collect(), held: Vec::new() }
    }

    /// The bytes now safe to emit, and whether a stop string was reached
    /// (the bytes are then those before it).
    fn feed(&mut self, piece: &[u8]) -> (Vec<u8>, bool) {
        if self.stops.is_empty() {
            return (piece.to_vec(), false);
        }
        self.held.extend_from_slice(piece);
        let first = self.stops.iter().filter_map(|s| find(&self.held, s)).min();
        if let Some(at) = first {
            let out = self.held[..at].to_vec();
            self.held.clear();
            return (out, true);
        }
        // Keep the longest tail that is a prefix of some stop string.
        let keep =
            self.stops.iter().map(|s| (1..s.len().min(self.held.len() + 1)).rev().find(|&k| self.held.ends_with(&s[..k])).unwrap_or(0)).max().unwrap_or(0);
        let out = self.held.drain(..self.held.len() - keep).collect();
        (out, false)
    }

    /// What is still held when the generation ends without a stop string.
    fn finish(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.held)
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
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
    /// Functions the model may call in a chat ([`Session::chat`]); its
    /// calls end the reply ([`Finish::ToolCalls`], [`Stats::tool_calls`]).
    /// Only for a model that [`Model::has_tools`].
    pub tools: Vec<Tool>,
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
    /// (default 4); without a draft model it means nothing.
    pub draft_k: usize,
    /// Min-p: drop tokens less likely than this times the most likely one
    /// (0, the default, is off).
    pub min_p: f32,
    /// The repetition / frequency / presence penalties (default: off),
    /// counted over the prompt and the reply.
    pub penalties: Penalties,
    /// Strings that end the reply when it reaches one; the string itself is
    /// not emitted. Matched on the model's own text, bytes for bytes.
    pub stop: Vec<String>,
}

impl Default for GenerateOptions {
    fn default() -> GenerateOptions {
        GenerateOptions {
            chat: false,
            tools: Vec::new(),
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
            min_p: 0.0,
            penalties: Penalties::default(),
            stop: Vec::new(),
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

    fn config(&self) -> &crate::model::Config {
        match self {
            Engine::Cpu(s) => &s.model.config,
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => s.model.config(),
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => &s.model.config,
        }
    }

    /// Whether a pass may start before the last filled position: true when
    /// the KV cache is the whole state, and it is a plain array.
    fn can_rewind(&self) -> bool {
        let c = self.config();
        !c.has_recurrent() && !c.has_window()
    }

    /// Tokens one batched pass may carry: the CPU has no fixed limit, the GPU
    /// and the DSP hold a prompt buffer of their own size.
    fn batch(&self) -> usize {
        match self {
            Engine::Cpu(_) => usize::MAX,
            // GPU prompt / CPU decode: only a pass from position 0 runs on
            // the GPU (then the handover), so a caller that split the prompt
            // at the GPU's batch would prompt all but its first chunk on the
            // CPU. `prefill` splits it on the GPU itself; no limit here.
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) if s.decode.is_some() => usize::MAX,
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => s.model.batch(),
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) if s.decode.is_some() => usize::MAX,
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => s.model.batch,
        }
    }

    fn text(&self) -> &Text {
        self.text_arc()
    }

    /// Runs `ids` from position `start` in as many batched passes as the
    /// backend's batch needs; the last token's logits.
    /// [`Engine::prefill`] where the tokens in `embeds` take the given rows
    /// (`(first position, rows [n, dim])`): images' and clips' encoder rows.
    fn prefill_with(&mut self, ids: &[usize], start: usize, embeds: &[(usize, &[f32])]) -> Result<Vec<f32>, Error> {
        Ok(match self {
            Engine::Cpu(s) => s.model.forward_batch_with(ids, start, embeds).to_vec(),
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => s.prefill_with(ids, start, embeds).map_err(Error::backend)?,
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => s.prefill_with(ids, start, embeds).map_err(Error::backend)?,
        })
    }

    /// The tokens [`Session::plain`] runs a prompt from `start` in at a
    /// time, or `None` for all at once: where the backend would not run a
    /// continued prompt as it runs it whole (a first prompt handed from one
    /// device to another).
    fn prompt_chunk(&self, start: usize) -> Option<usize> {
        let _ = start;
        match self {
            Engine::Cpu(_) => Some(PROMPT_CHUNK),
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => s.prompt_chunk(start, PROMPT_CHUNK),
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => s.prompt_chunk(start, PROMPT_CHUNK),
        }
    }

    fn prefill(&mut self, ids: &[usize], start: usize) -> Result<Vec<f32>, Error> {
        Ok(match self {
            Engine::Cpu(s) => s.model.forward_batch(ids, start).to_vec(),
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => s.prefill(ids, start).map_err(Error::backend)?,
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => s.prefill(ids, start).map_err(Error::backend)?,
        })
    }

    /// One decode step of `token` at `pos`: the next token when the device
    /// picked it (`device_argmax`), otherwise the logits in `logits`.
    fn step(&mut self, token: usize, pos: usize, logits: &mut [f32], device_argmax: bool) -> Result<Option<usize>, Error> {
        let _ = device_argmax;
        match self {
            Engine::Cpu(s) => logits.copy_from_slice(s.model.forward(token, pos)),
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => {
                if let Some(cpu) = &mut s.decode {
                    logits.copy_from_slice(cpu.forward(token, pos));
                } else {
                    let l = s.model.forward(&s.gpu, token, pos).map_err(Error::backend)?;
                    if device_argmax {
                        return Ok(Some(s.model.greedy()));
                    }
                    logits.copy_from_slice(l);
                }
            }
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => {
                if let Some(cpu) = &mut s.decode {
                    logits.copy_from_slice(cpu.forward(token, pos));
                    return Ok(None);
                }
                let l = s.model.forward(&s.dsp, token, pos).map_err(Error::backend)?;
                if device_argmax {
                    return Ok(Some(s.model.greedy()));
                }
                logits.copy_from_slice(l);
            }
        }
        Ok(None)
    }

    /// Whether greedy decoding can take the device's own argmax.
    fn has_device_argmax(&self) -> bool {
        match self {
            Engine::Cpu(_) => false,
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => s.decode.is_none(),
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => s.decode.is_none(),
        }
    }

    /// Whether decode runs on a CPU copy behind a GPU or DSP prompt
    /// ([`Backend::GpuWithCpuDecode`], [`Backend::DspWithCpuDecode`]).
    fn decode_on_cpu(&self) -> bool {
        match self {
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => s.decode.is_some(),
            #[cfg(feature = "hexagon")]
            Engine::Dsp(s) => s.decode.is_some(),
            _ => false,
        }
    }

    /// Whether prompts from 0 run on a CPU copy of a GPU model.
    fn hybrid(&self) -> bool {
        match self {
            #[cfg(feature = "vulkan")]
            Engine::Gpu(s) => s.hybrid(),
            _ => false,
        }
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
    if opts.expert_predictor.is_some() && opts.expert_cache.is_none() {
        return Err(Error::invalid("an expert predictor only chooses what an expert cache reads ahead: set LoadOptions::expert_cache"));
    }
    match &opts.backend {
        Backend::Cpu { cores } => {
            if let Some(c) = cores {
                validate_cores(c)?;
            }
            Ok(Engine::Cpu(cpu_session(path, opts, cores.as_deref())?))
        }
        Backend::Gpu => gpu(path, opts, None, None),
        Backend::GpuWithCpuPrompt { cores } => {
            validate_cores(cores)?;
            gpu(path, opts, Some(cores), None)
        }
        Backend::GpuWithCpuDecode { cores } => {
            validate_cores(cores)?;
            gpu(path, opts, None, Some(cores))
        }
        Backend::Dsp { dir, threads } => {
            if *threads == 0 {
                return Err(Error::invalid("the dsp backend needs at least one thread"));
            }
            dsp(path, opts, dir.as_deref(), *threads, None)
        }
        Backend::DspWithCpuDecode { dir, threads, cores } => {
            if *threads == 0 {
                return Err(Error::invalid("the dsp backend needs at least one thread"));
            }
            validate_cores(cores)?;
            dsp(path, opts, dir.as_deref(), *threads, Some(cores))
        }
    }
}

fn cpu_session(path: &Path, opts: &LoadOptions, cores: Option<&[usize]>) -> Result<CpuSession, Error> {
    let imatrix = match &opts.imatrix {
        Some(p) => Some(crate::format::imatrix::Imatrix::open(p).map_err(|e| Error::load(p, e))?),
        None => None,
    };
    let mut s = CpuSession::open_loops(path, opts.l2c_tokenizer.as_deref(), opts.context, opts.format, imatrix.as_ref(), cores, opts.loops)
        .map_err(|e| Error::load(path, e))?;
    kv_fits(&s.model.config, opts.kv_cache)?;
    s.model.set_kv_type(opts.kv_cache);
    if let Some(budget) = opts.expert_cache
        && s.model.config.moe.is_some()
    {
        s.model.stream_experts(budget, crate::model::moe::io_threads(), opts.expert_pack.as_deref()).map_err(|e| Error::load(path, e))?;
        if let Some(p) = &opts.expert_predictor {
            s.model.load_expert_predictor(p).map_err(|e| Error::load(p, e))?;
        }
    }
    Ok(s)
}

#[cfg(feature = "vulkan")]
fn gpu(path: &Path, opts: &LoadOptions, cpu_prompt: Option<&[usize]>, cpu_decode: Option<&[usize]>) -> Result<Engine, Error> {
    let s = match (cpu_prompt, cpu_decode) {
        (Some(c), None) => GpuSession::open_hybrid(path, opts.context, c),
        (None, Some(c)) => GpuSession::open_prompt_gpu(path, opts.context, c),
        _ => GpuSession::open(path, opts.context),
    }
    .map_err(|e| Error::load(path, e))?;
    Ok(Engine::Gpu(Box::new(s)))
}

#[cfg(not(feature = "vulkan"))]
fn gpu(_: &Path, _: &LoadOptions, _: Option<&[usize]>, _: Option<&[usize]>) -> Result<Engine, Error> {
    Err(Error::unsupported("the gpu backend needs a build with the `vulkan` feature"))
}

#[cfg(feature = "hexagon")]
fn dsp(path: &Path, opts: &LoadOptions, dir: Option<&Path>, threads: u32, cpu_decode: Option<&[usize]>) -> Result<Engine, Error> {
    let default_dir;
    let dir = match dir {
        Some(d) => d,
        None => {
            default_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)).unwrap_or_else(|| PathBuf::from("."));
            &default_dir
        }
    };
    // A looped model's state stays with the CPU: a CPU session whose prompts'
    // products run on the DSP.
    if let Some(cores) = cpu_decode
        && path.extension().is_some_and(|e| e == "gguf")
    {
        let (_, w, _) = crate::model::gguf::load_loops(path, opts.context, opts.loops).map_err(|e| Error::load(path, e))?;
        if w.looped.is_some() {
            drop(w);
            let mut s = cpu_session(path, opts, Some(cores))?;
            s.model.prompt_on_dsp(dir, threads).map_err(|e| Error::load(path, std::io::Error::new(std::io::ErrorKind::Unsupported, e)))?;
            return Ok(Engine::Cpu(s));
        }
    }
    let s = match cpu_decode {
        Some(cores) => {
            if opts.draft.is_some() {
                return Err(Error::unsupported(
                    "lookup/draft decoding needs the device's decode loop; a draft model is not part of the DSP-prompt/CPU-decode backend",
                ));
            }
            DspSession::open_prompt_dsp(path, opts.context, dir, threads, cores)
        }
        None => match &opts.draft {
            Some(draft) => DspSession::open_draft(path, opts.context, dir, threads, draft),
            None => DspSession::open(path, opts.context, dir, threads),
        },
    }
    .map_err(|e| Error::load(path, e))?;
    Ok(Engine::Dsp(Box::new(s)))
}

#[cfg(not(feature = "hexagon"))]
fn dsp(_: &Path, _: &LoadOptions, _: Option<&Path>, _: u32, _: Option<&[usize]>) -> Result<Engine, Error> {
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

fn sampler(text: &Text, opts: &GenerateOptions) -> Result<Sampler, Error> {
    let lfm3 = text.is_lfm3();
    let temperature = opts.temperature.unwrap_or(if lfm3 { 0.1 } else { 1.0 });
    let top_p = opts.top_p.unwrap_or(if lfm3 { 1.0 } else { 0.9 });
    let top_k = opts.top_k.unwrap_or(if lfm3 { 50 } else { 0 });
    let seed = match opts.seed {
        0 => SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        seed => seed,
    };
    // validate() has checked the options.
    let mut s = Sampler::unchecked(temperature, top_p, top_k, seed);
    s.set_min_p(opts.min_p)?;
    s.set_penalties(opts.penalties)?;
    Ok(s)
}

/// `audio`: an LFM3-Audio model (loaded with its mmproj), whose template
/// is its own: no think block, the clips as `<|audio|>`.
fn render_chat(text: &Text, audio: bool, messages: &[Message], tools: &[Tool], thinking: Option<bool>) -> Result<String, Error> {
    if messages.is_empty() {
        return Err(Error::invalid("a chat needs at least one message"));
    }
    let with_tools = !tools.is_empty() || messages.iter().any(|m| m.role == Role::Tool || !m.tool_calls.is_empty());
    if with_tools && (audio || !text.has_tools()) {
        return Err(Error::unsupported("tools: the engine renders tool calls for LFM3, Qwen2.5, Qwen3, Qwen3.5, Dory2, Llama 3 and Gemma 4 only"));
    }
    text.check_tools(messages, tools).map_err(Error::invalid)?;
    if let Some(m) = messages.iter().find(|m| !m.tool_calls.is_empty() && m.role != Role::Assistant) {
        return Err(Error::invalid(format!("tool calls in a {:?} message (only the assistant's make them)", m.role)));
    }
    if audio {
        // The model card: `<think>` to reason first, `<think></think>` to
        // answer directly, nothing by default.
        let prefill = match thinking {
            None => "",
            Some(true) => "<think>",
            Some(false) => "<think></think>",
        };
        return Ok(crate::chat::lfm3_audio_messages(messages, prefill));
    }
    text.render_chat(messages, tools, thinking.unwrap_or(text.thinks_by_default())).ok_or_else(|| match text.chat_template() {
        Some(_) => Error::unsupported("this model's chat template is not one the engine renders (ChatML, Qwen3.5, LFM3, Gemma 3, Gemma 4, Dory2)"),
        None => Error::unsupported("this model has no chat template"),
    })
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
        Engine::Cpu(s) => {
            let mut l = format!(
                "weights: {}, {:.1} MB\nKV cache: {}, {:.1} MB",
                s.model.weights.format_name(),
                mb(s.model.weights.bytes()),
                s.model.kv_type().name(),
                mb(s.model.kv_bytes())
            );
            if s.model.has_dsp_prompt() {
                l += "\nprompt: matrix products on the DSP; CPU decode";
            }
            if let Some(x) = &s.model.weights.experts {
                l += &match x.streaming() {
                    true => format!("\nexperts: {:.1} MB in the file, a cache of {:.1} MB ({} experts)", mb(x.total_bytes()), mb(x.cache_bytes()), x.slots()),
                    false => format!("\nexperts: {:.1} MB, mapped", mb(x.total_bytes())),
                };
            }
            l
        }
        #[cfg(feature = "vulkan")]
        Engine::Gpu(s) => format!("GPU: {}", s.gpu.info.name),
        #[cfg(feature = "hexagon")]
        Engine::Dsp(_) => "DSP: Hexagon".to_string(),
    }];
    if let Some(d) = draft {
        lines.push(format!("draft: {}, {:.1} MB", d.model.weights.format_name(), mb(d.model.weights.bytes())));
    }
    #[cfg(feature = "vulkan")]
    if let Engine::Gpu(s) = engine
        && s.decode.is_some()
    {
        lines.push(format!("CPU decode: {} cores {:?}", s.decode_cores.len(), s.decode_cores));
    }
    #[cfg(feature = "hexagon")]
    if let Engine::Dsp(s) = engine
        && s.decode.is_some()
    {
        lines.push(format!("CPU decode: {} cores {:?}", s.decode_cores.len(), s.decode_cores));
    }
    #[cfg(feature = "hexagon")]
    if let Engine::Dsp(s) = engine
        && let Some(d) = &s.drafter
    {
        lines.push(format!("draft: LFM3 DFlash2 on the DSP, {} layers, {} drafts a block", d.drafter.config.n_layers, d.drafter.config.block - 1));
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

/// [`Error::unsupported`] if a model of config `c` cannot keep its CPU
/// cache as `kv` ([`KvCache::refuses`]).
fn kv_fits(c: &crate::model::config::Config, kv: KvCache) -> Result<(), Error> {
    kv.refuses(c).map_or(Ok(()), |why| Err(Error::unsupported(why)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{golden, host_golden, max_errors, optional_golden};

    /// An expert predictor only chooses what an expert cache reads ahead:
    /// without one it is refused before anything is read.
    #[test]
    fn expert_predictor_needs_an_expert_cache() {
        let opts = LoadOptions { expert_predictor: Some("predictor.safetensors".into()), ..Default::default() };
        let e = Model::load("no-such-model.gguf", &opts).err().expect("refused");
        assert_eq!(e.kind(), ErrorKind::InvalidInput, "{e}");
    }

    /// A conversation of more than one prompt chunk for Supra2.5 (512 positions).
    fn long_chat() -> Vec<Message> {
        let story = "The lighthouse keeper counted the ships that passed each night, writing their names in a worn blue book. ".repeat(14);
        vec![Message::user(format!("{story}\nHow many ships did the keeper count, and where did he write them?"))]
    }

    /// The prompt in chunks: reports of new tokens (0, 256, all), a stop
    /// after the first chunk that finishes as a stop with no reply, and a
    /// next call that reuses the chunk read and answers as a fresh session
    /// does; the whole prompt's first greedy token as `eval` gives it in one
    /// pass. A follow-up turn counts only its new tokens.
    #[test]
    fn prompt_progress_stops_and_resumes() {
        let Some(path) = optional_golden("gguf/Supra2.5-65M-fixed.Q4_0.gguf") else { return };
        let model = Model::load(&path, &LoadOptions { context: 512, ..Default::default() }).unwrap();
        let opts = GenerateOptions { temperature: Some(0.0), max_tokens: 24, ..Default::default() };
        let msgs = long_chat();
        let n = model.session().unwrap().chat_prompt_len(&msgs, &opts).unwrap();
        assert!(n > PROMPT_CHUNK && n + 24 <= 512, "{n}");

        let mut fresh = model.session().unwrap();
        let mut reports = Vec::new();
        let mut want = Vec::new();
        let st = fresh
            .chat_with_progress(
                &msgs,
                &opts,
                |d, t| {
                    reports.push((d, t));
                    true
                },
                |b| {
                    want.extend_from_slice(b);
                    true
                },
            )
            .unwrap();
        assert_eq!(reports, [(0, n), (PROMPT_CHUNK, n), (n, n)]);
        assert_eq!((st.prefill_tokens, st.reused_tokens), (n, 0));
        assert!(!want.is_empty());

        // The first reply token against the whole prompt in one pass.
        let mut one = model.session().unwrap();
        let ids = model.tokenize(&model.render_chat(&msgs, None).unwrap());
        assert_eq!(ids.len(), n);
        let logits = one.eval(&ids, 0).unwrap();
        let first = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let piece = one.piece(ids[n - 1], first).unwrap();
        assert!(want.starts_with(&piece), "{:?} against {:?}", String::from_utf8_lossy(&piece), String::from_utf8_lossy(&want));

        // Stopped after the first chunk: no reply, a stop, no error.
        let mut s = model.session().unwrap();
        let mut got = Vec::new();
        let st = s.chat_with_progress(
            &msgs,
            &opts,
            |d, _| d == 0,
            |b| {
                got.extend_from_slice(b);
                true
            },
        );
        let st = st.unwrap();
        assert_eq!((st.finish, st.reply_tokens, st.prefill_tokens), (Finish::Stopped, 0, PROMPT_CHUNK));
        assert!(got.is_empty());
        // Sent again: the chunk read is reused, the rest read, the same reply.
        let mut reports = Vec::new();
        let st = s
            .chat_with_progress(
                &msgs,
                &opts,
                |d, t| {
                    reports.push((d, t));
                    true
                },
                |b| {
                    got.extend_from_slice(b);
                    true
                },
            )
            .unwrap();
        assert_eq!((st.reused_tokens, st.prefill_tokens), (PROMPT_CHUNK, n - PROMPT_CHUNK));
        assert_eq!(reports, [(0, n - PROMPT_CHUNK), (n - PROMPT_CHUNK, n - PROMPT_CHUNK)]);
        assert_eq!(got, want);

        // Stopped before the first chunk: nothing read, nothing kept.
        let mut s = model.session().unwrap();
        let st = s.chat_with_progress(&msgs, &opts, |_, _| false, |_| true).unwrap();
        assert_eq!((st.finish, st.prefill_tokens), (Finish::Stopped, 0));
        let st = s.chat(&msgs, &opts, |_| true).unwrap();
        assert_eq!(st.reused_tokens, 0);

        // A follow-up turn: its total is the new tokens only.
        let mut convo = msgs.clone();
        convo.push(Message::assistant(String::from_utf8_lossy(&want).into_owned()));
        convo.push(Message::user("Thanks."));
        let mut reports = Vec::new();
        let short = GenerateOptions { max_tokens: 4, ..opts.clone() };
        let st = fresh
            .chat_with_progress(
                &convo,
                &short,
                |d, t| {
                    reports.push((d, t));
                    true
                },
                |_| true,
            )
            .unwrap();
        assert!(st.reused_tokens >= n, "{}", st.reused_tokens);
        assert_eq!(reports.first(), Some(&(0, st.prefill_tokens)));
        assert_eq!(reports.last(), Some(&(st.prefill_tokens, st.prefill_tokens)));
    }

    /// With prompt lookup, min-p and the penalties are dropped and said so,
    /// not refused; without lookup they are kept.
    #[test]
    fn lookup_drops_min_p_and_penalties() {
        let Some(path) = optional_golden("gguf/Supra2.5-65M-fixed.Q4_0.gguf") else { return };
        let model = Model::load(&path, &LoadOptions { context: 512, ..Default::default() }).unwrap();
        let shaped = GenerateOptions {
            temperature: Some(0.0),
            max_tokens: 8,
            min_p: 0.05,
            penalties: Penalties { repeat: 1.1, ..Penalties::default() },
            ..Default::default()
        };
        let msgs = [Message::user("Say hello.")];
        let st = model.session().unwrap().chat(&msgs, &GenerateOptions { lookup: 4, ..shaped.clone() }, |_| true).unwrap();
        assert_eq!(st.dropped, Dropped { min_p: true, penalties: true });
        assert!(st.speculative.is_some());
        let st = model.session().unwrap().chat(&msgs, &shaped, |_| true).unwrap();
        assert!(!st.dropped.any());
    }

    /// F5: the API on Whisper tiny: the reference's English transcript of
    /// each speech clip, and its refusals.
    #[test]
    fn transcriber_matches_the_reference() {
        let (Some(dir), Some(refp), Some(tj)) =
            (golden("models/whisper-tiny"), golden("whisper-tiny/ref.safetensors"), golden("whisper-tiny/transcripts.json"))
        else {
            return;
        };
        let w =
            Transcriber::load(&dir, &Backend::Cpu { cores: Some((0..std::thread::available_parallelism().map_or(1, |n| n.get()).min(8)).collect()) }).unwrap();
        assert!(w.languages().iter().any(|l| l == "en") && w.languages().len() >= 99);
        let Speech::Whisper(whisper, tokenizer) = &w.inner.speech else { panic!("not a Whisper model") };
        let st = crate::format::safetensors::SafeTensors::open(refp).unwrap();
        let clips = crate::format::json::Json::parse(&std::fs::read_to_string(tj).unwrap()).unwrap();
        let en = TranscribeOptions { language: Some("en".into()), ..Default::default() };
        let mut n = 0;
        for (i, clip) in clips.as_array().unwrap().iter().enumerate() {
            // The transcript decodes with timestamps: its text is the
            // reference's timestamped tokens' (which can differ from the
            // no-timestamp text by punctuation).
            let Some(ids) = clip.get("timestamp_ids").and_then(crate::format::json::Json::as_array) else { continue };
            let ids: Vec<usize> = ids.iter().filter_map(crate::format::json::Json::as_usize).filter(|&id| id < whisper.tokens.eot).collect();
            let want = tokenizer.decode(&ids);
            let v = st.get(&format!("clip{i}.samples")).unwrap();
            let mut samples = vec![0f32; v.numel()];
            v.to_f32(&mut samples);
            let t = w.transcribe(&Audio::new(16000, samples).unwrap(), &en).unwrap();
            assert_eq!(t.text, want, "clip {i}");
            assert_eq!(t.language, "en");
            n += 1;
            assert!(!t.segments.is_empty() && t.segments.iter().all(|s| s.start <= s.end));
        }
        assert!(n >= 5);
        let audio = Audio::new(8000, vec![0.0; 8000]).unwrap();
        assert_eq!(w.transcribe(&audio, &TranscribeOptions::default()).unwrap_err().kind(), ErrorKind::InvalidInput);
        let audio = Audio::new(16000, vec![0.0; 16000]).unwrap();
        let bad = TranscribeOptions { language: Some("xx".into()), ..Default::default() };
        assert_eq!(w.transcribe(&audio, &bad).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(w.transcribe(&Audio::new(16000, Vec::new()).unwrap(), &en).unwrap_err().kind(), ErrorKind::InvalidInput);
        let dsp = Backend::Dsp { dir: None, threads: 6 };
        assert_eq!(Transcriber::load(&dir, &dsp).err().map(|e| e.kind()), Some(ErrorKind::Unsupported));
        // The JSON form parses back to the same fields.
        let t = Transcript {
            text: " Say \"hi\"\n".into(),
            language: "en".into(),
            segments: vec![TranscriptSegment { start: 0.0, end: 1.5, text: " Say \"hi\"\n".into() }],
            elapsed: Duration::from_millis(250),
        };
        let j = crate::format::json::Json::parse(&t.to_json()).unwrap();
        assert_eq!(j.get("text").and_then(crate::format::json::Json::as_str), Some(" Say \"hi\"\n"));
        let seg = &j.get("segments").and_then(crate::format::json::Json::as_array).unwrap()[0];
        assert_eq!(
            (seg.get("start").and_then(crate::format::json::Json::as_f64), seg.get("end").and_then(crate::format::json::Json::as_f64)),
            (Some(0.0), Some(1.5))
        );
        assert_eq!(j.get("elapsed_ms").and_then(crate::format::json::Json::as_f64), Some(250.0));
    }

    /// M2: Whisper with its encoder on the GPU (`Backend::Gpu`; Q8_0
    /// matrices, 8-bit activations) against the reference's timestamped
    /// transcripts, as `transcriber_matches_the_reference` does on the CPU:
    /// all but at most one each. (Clip 4 is Spanish forced to English: the
    /// reference's own text there is nonsense, "kymetic birds", and any
    /// change of the encoder's numbers moves it; measured, base's differs,
    /// tiny's does not.)
    #[cfg(feature = "vulkan")]
    #[test]
    fn transcriber_runs_whisper_on_the_gpu() {
        if crate::kernels::vulkan::Gpu::new().is_err() {
            return;
        }
        for model in ["tiny", "base"] {
            let (Some(dir), Some(refp), Some(tj)) = (
                golden(&format!("models/whisper-{model}")),
                golden(&format!("whisper-{model}/ref.safetensors")),
                golden(&format!("whisper-{model}/transcripts.json")),
            ) else {
                continue;
            };
            let w = Transcriber::load(&dir, &Backend::Gpu).unwrap();
            let Speech::Whisper(whisper, tokenizer) = &w.inner.speech else { panic!("not a Whisper model") };
            let st = crate::format::safetensors::SafeTensors::open(refp).unwrap();
            let clips = crate::format::json::Json::parse(&std::fs::read_to_string(tj).unwrap()).unwrap();
            let en = TranscribeOptions { language: Some("en".into()), ..Default::default() };
            let (mut n, mut differ) = (0, 0);
            for (i, clip) in clips.as_array().unwrap().iter().enumerate() {
                let Some(ids) = clip.get("timestamp_ids").and_then(crate::format::json::Json::as_array) else { continue };
                let ids: Vec<usize> = ids.iter().filter_map(crate::format::json::Json::as_usize).filter(|&id| id < whisper.tokens.eot).collect();
                let want = tokenizer.decode(&ids);
                let v = st.get(&format!("clip{i}.samples")).unwrap();
                let mut samples = vec![0f32; v.numel()];
                v.to_f32(&mut samples);
                let t = w.transcribe(&Audio::new(16000, samples).unwrap(), &en).unwrap();
                if t.text != want {
                    println!("whisper-{model} on the GPU, clip {i}: {:?}, the reference {want:?}", t.text);
                    differ += 1;
                }
                n += 1;
            }
            println!("whisper-{model} on the GPU: {} of {n} transcripts as the reference's", n - differ);
            assert!(n >= 5 && differ <= 1, "whisper-{model}: {differ} of {n} transcripts differ");
        }
    }

    /// F6: the API on a Moonshine Streaming model, and its streaming handle
    /// on the 4 s and 8 s prefixes.
    fn check_moonshine_transcriber(name: &str, dir: &Path, refp: &Path, tj: &Path) {
        let t = Transcriber::load(dir, &Backend::Cpu { cores: Some(vec![0, 1]) }).unwrap();
        assert_eq!(t.languages(), vec!["en"]);
        let st = crate::format::safetensors::SafeTensors::open(refp).unwrap();
        let clips = crate::format::json::Json::parse(&std::fs::read_to_string(tj).unwrap()).unwrap();
        let mut n = 0;
        for (i, clip) in clips.as_array().unwrap().iter().enumerate() {
            let v = st.get(&format!("clip{i}.samples")).unwrap();
            let mut samples = vec![0f32; v.numel()];
            v.to_f32(&mut samples);
            let want = clip.get("text").and_then(crate::format::json::Json::as_str).unwrap();
            let got = t.transcribe(&Audio::new(16000, samples.clone()).unwrap(), &TranscribeOptions::default()).unwrap();
            assert_eq!(got.text, want.trim_start(), "{name} clip {i}");
            assert_eq!(got.language, "en");
            assert_eq!(got.segments.len(), 1);
            assert!((got.segments[0].end - samples.len() as f64 / 16000.0).abs() < 1e-9);
            // The streaming handle's prefix at 4 s or 8 s is the reference's.
            if let Some(prefixes) = clip.get("prefixes").and_then(crate::format::json::Json::as_array) {
                for p in prefixes {
                    let secs = p.get("seconds").and_then(crate::format::json::Json::as_usize).unwrap();
                    if secs < 4 {
                        continue;
                    }
                    let mut stream = t.stream(16000, TranscribeOptions::default()).unwrap();
                    for c in 0..secs {
                        let tr = stream.push(&samples[c * 16000..(c + 1) * 16000]).unwrap();
                        if c + 1 == secs {
                            assert_eq!(
                                tr.text,
                                p.get("text").and_then(crate::format::json::Json::as_str).unwrap().trim_start(),
                                "{name} clip {i} stream {secs}s"
                            );
                        }
                    }
                }
            }
            n += 1;
        }
        assert!(n >= 4);
        let audio = Audio::new(8000, vec![0.0; 8000]).unwrap();
        assert_eq!(t.transcribe(&audio, &TranscribeOptions::default()).unwrap_err().kind(), ErrorKind::InvalidInput);
        let audio = Audio::new(16000, vec![0.0; 16000]).unwrap();
        assert_eq!(t.transcribe(&audio, &TranscribeOptions { translate: true, ..Default::default() }).unwrap_err().kind(), ErrorKind::Unsupported);
        let de = TranscribeOptions { language: Some("de".into()), ..Default::default() };
        assert_eq!(t.transcribe(&audio, &de).unwrap_err().kind(), ErrorKind::InvalidInput);
        // Less than one frame, more than the positions cover, a non-finite
        // chunk (refused and not kept).
        let audio = Audio::new(16000, vec![0.0; 79]).unwrap();
        assert_eq!(t.transcribe(&audio, &TranscribeOptions::default()).unwrap_err().kind(), ErrorKind::InvalidInput);
        let audio = Audio::new(16000, vec![0.0; 4096 * 4 * 80 + 1]).unwrap();
        assert_eq!(t.transcribe(&audio, &TranscribeOptions::default()).unwrap_err().kind(), ErrorKind::InvalidInput);
        let mut stream = t.stream(16000, TranscribeOptions::default()).unwrap();
        assert_eq!(stream.push(&[0.0, f32::NAN]).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert!(stream.samples().is_empty());
        // Less than a frame is refused but kept (the next chunk completes it);
        // a chunk that takes the stream past the positions is refused and not
        // kept, before anything runs.
        assert_eq!(stream.push(&[0.0; 40]).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(stream.samples().len(), 40);
        assert_eq!(stream.push(&vec![0.0; 4096 * 4 * 80]).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(stream.samples().len(), 40);
        stream.reset();
        assert!(stream.samples().is_empty());
        assert_eq!(t.stream(0, TranscribeOptions::default()).err().map(|e| e.kind()), Some(ErrorKind::InvalidInput));
        assert_eq!(t.stream(8000, TranscribeOptions::default()).err().map(|e| e.kind()), Some(ErrorKind::InvalidInput));
        let translate = TranscribeOptions { translate: true, ..Default::default() };
        assert_eq!(t.stream(16000, translate).err().map(|e| e.kind()), Some(ErrorKind::Unsupported));
    }

    /// G5: the API on Qwen3-TTS (host-only checkpoint): greedy speech of
    /// the reference's first case equals its waveform, streamed in chunks
    /// that add up to the returned audio; a callback stops it; refusals.
    #[test]
    fn synthesizer_matches_the_reference() {
        let (Some(dir), Some(refp)) = (host_golden("Qwen3-TTS-12Hz-0.6B-CustomVoice"), host_golden("Qwen3-TTS-12Hz-0.6B-CustomVoice/ref.safetensors")) else {
            return;
        };
        let tts = Synthesizer::load(&dir, &Backend::Cpu { cores: None }).unwrap();
        assert!(tts.voices().contains(&"ryan".to_string()) && tts.voices().len() == 9, "{:?}", tts.voices());
        assert!(tts.languages().contains(&"english".to_string()) && !tts.languages().iter().any(|l| l.contains("dialect")));
        let st = crate::format::safetensors::SafeTensors::open(refp).unwrap();
        let v = st.get("c0.wav").unwrap();
        let mut want = vec![0f32; v.numel()];
        v.to_f32(&mut want);
        let greedy = SpeakOptions { voice: Some("Ryan".into()), language: Some("en".into()), temperature: Some(0.0), ..Default::default() };
        let mut chunks: Vec<Vec<f32>> = Vec::new();
        let audio = tts
            .speak("Hello! This is a quick test of the speech engine.", &greedy, &mut |c| {
                chunks.push(c.to_vec());
                true
            })
            .unwrap();
        assert_eq!(audio.rate, 24000);
        assert_eq!(audio.samples.len(), want.len());
        let (abs, _) = max_errors(&audio.samples, &want);
        assert!(abs < 1e-4, "waveform max error {abs:.2e}");
        assert_eq!(chunks[0].len(), 1920, "the first chunk is one frame");
        assert!(chunks[1..chunks.len() - 1].iter().all(|c| c.len() == 4 * 1920), "320 ms chunks");
        assert_eq!(chunks.concat(), audio.samples);

        // A callback that stops after the second chunk: what was made so far.
        let mut n = 0;
        let part = tts
            .speak("Hello! This is a quick test of the speech engine.", &greedy, &mut |_| {
                n += 1;
                n < 2
            })
            .unwrap();
        assert_eq!(part.samples, audio.samples[..5 * 1920]);
        let short = tts.speak("Hello!", &SpeakOptions { max_seconds: Some(0.2), ..greedy.clone() }, &mut |_| true).unwrap();
        assert_eq!(short.samples.len(), 3 * 1920, "0.2 s rounds up to three frames");

        let refuse = |text: &str, o: SpeakOptions| tts.speak(text, &o, &mut |_| true).err().map(|e| e.kind());
        assert_eq!(refuse("  ", greedy.clone()), Some(ErrorKind::InvalidInput));
        assert_eq!(refuse("Hi.", SpeakOptions { voice: Some("nobody".into()), ..greedy.clone() }), Some(ErrorKind::InvalidInput));
        assert_eq!(refuse("Hi.", SpeakOptions { language: Some("xx".into()), ..greedy.clone() }), Some(ErrorKind::InvalidInput));
        assert_eq!(refuse("Hi.", SpeakOptions { temperature: Some(-1.0), ..greedy.clone() }), Some(ErrorKind::InvalidInput));
        assert_eq!(refuse("Hi.", SpeakOptions { max_seconds: Some(0.0), ..greedy.clone() }), Some(ErrorKind::InvalidInput));
        assert_eq!(Synthesizer::load(&dir, &Backend::Gpu).err().map(|e| e.kind()), Some(ErrorKind::Unsupported));
    }

    /// A GGUF from `aether quantize` (here in f32: the checkpoint's tensors
    /// as stored) loads through the same call and speaks the reference's
    /// first case; a format or an importance matrix for it is refused.
    #[test]
    fn synthesizer_loads_a_gguf() {
        let (Some(dir), Some(refp)) = (host_golden("Qwen3-TTS-12Hz-0.6B-CustomVoice"), host_golden("Qwen3-TTS-12Hz-0.6B-CustomVoice/ref.safetensors")) else {
            return;
        };
        let path = std::env::temp_dir().join(format!("aether-synth-{}.gguf", std::process::id()));
        qwen3tts::write_gguf(&dir, &path, Format::F32, None, true).unwrap();
        let cpu = Backend::Cpu { cores: None };
        let tts = Synthesizer::load(&path, &cpu).unwrap();
        assert_eq!(tts.voices().len(), 9);
        let info = crate::format::json::Json::parse(&tts.info_json()).unwrap();
        assert_eq!(info.get("voices").and_then(crate::format::json::Json::as_array).map(|v| v.len()), Some(9));
        let st = crate::format::safetensors::SafeTensors::open(refp).unwrap();
        let v = st.get("c0.wav").unwrap();
        let mut want = vec![0f32; v.numel()];
        v.to_f32(&mut want);
        let greedy = SpeakOptions { voice: Some("ryan".into()), language: Some("en".into()), temperature: Some(0.0), ..Default::default() };
        let audio = tts.speak("Hello! This is a quick test of the speech engine.", &greedy, &mut |_| true).unwrap();
        assert_eq!(audio.samples.len(), want.len());
        let (abs, _) = max_errors(&audio.samples, &want);
        assert!(abs < 1e-4, "waveform max error {abs:.2e}");
        // A GGUF's weights may be quantized: no importance matrix from it.
        let im = path.with_extension("imatrix.gguf");
        assert_eq!(tts.collect_imatrix(&["Hi.".to_string()], &im).err().map(|e| e.kind()), Some(ErrorKind::InvalidInput));
        assert!(!im.exists());
        drop(tts);
        for opts in [
            SynthesizerOptions { format: Format::Q4_K_M, ..SynthesizerOptions::default() },
            SynthesizerOptions { format: Format::F32, imatrix: Some(path.clone()), ..SynthesizerOptions::default() },
        ] {
            assert_eq!(Synthesizer::load_with(&path, &cpu, &opts).err().map(|e| e.kind()), Some(ErrorKind::InvalidInput));
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn moonshine_transcriber_matches_the_reference() {
        let (Some(dir), Some(refp), Some(tj)) = (
            golden("models/moonshine-streaming-tiny"),
            golden("moonshine-streaming-tiny/ref.safetensors"),
            golden("moonshine-streaming-tiny/transcripts.json"),
        ) else {
            return;
        };
        check_moonshine_transcriber("tiny", &dir, &refp, &tj);
    }

    /// Small's checkpoint and dump are host-only, so the phone skips this.
    #[test]
    fn moonshine_small_transcriber_matches_the_reference() {
        let (Some(dir), Some(refp), Some(tj)) = (
            host_golden("moonshine-streaming-small"),
            host_golden("moonshine-streaming-small/ref.safetensors"),
            host_golden("moonshine-streaming-small/transcripts.json"),
        ) else {
            return;
        };
        check_moonshine_transcriber("small", &dir, &refp, &tj);
    }

    fn stories() -> Option<PathBuf> {
        golden("models/stories15M/stories15M.bin")
    }

    /// One greedy run through the API, `positions` prompt + reply tokens,
    /// as llama2.c's `run -n positions` counts them.
    fn greedy_reply(session: &mut Session, prompt: &str, positions: usize) -> Vec<u8> {
        let n = session.tokenize(prompt).len();
        let mut out = Vec::new();
        session
            .generate(prompt, &GenerateOptions { temperature: Some(0.0), top_p: Some(0.9), max_tokens: positions - n + 1, ..Default::default() }, |b| {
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
        // per-token walk up to the kernels' summation order, and the last row
        // is what the vocabulary holds.
        let mut s = Model::load(&model, &LoadOptions { context: 64, ..Default::default() }).unwrap().session().unwrap();
        let prompt_ids = s.tokenize(prompt);
        let batched = s.eval(&prompt_ids, 0).unwrap();
        assert_eq!(batched.len(), s.engine.vocab_size());

        // Stepping back on an attention-only model re-runs a position: the
        // KV cache is the whole state, so the logits come out as before, up
        // to the batched and single-token kernels' summation order (the host's
        // AVX2 GEMM and GEMV round differently, as NEON's already do).
        let next = s.eval(&[1], prompt_ids.len()).unwrap();
        let again = s.eval(&prompt_ids[prompt_ids.len() - 1..], prompt_ids.len() - 1).unwrap();
        let (_, rel) = max_errors(&again, &batched);
        assert!(rel < 1e-4, "re-running the last position: relative error {rel:.2e}");
        // The KV the re-run wrote is the same value, so the next token's
        // logits again agree up to the kernels' rounding.
        let after = s.eval(&[1], prompt_ids.len()).unwrap();
        let (_, rel) = max_errors(&after, &next);
        assert!(rel < 1e-4, "the next token after stepping back: relative error {rel:.2e}");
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

    /// Sessions on cores of their own (a server's slots), on two threads at
    /// once, give the external golden's greedy text; no cores is an error.
    #[test]
    fn sessions_on_their_own_cores() {
        let (Some(path), Some(want)) = (stories(), golden("stories15M/greedy.txt")) else { return };
        let want = std::fs::read_to_string(want).unwrap();
        let expected = &want.strip_suffix('\n').unwrap()["Once upon a time".len()..];
        let model = Model::load(&path, &LoadOptions { backend: Backend::Cpu { cores: Some(vec![0, 1]) }, context: 64, ..Default::default() }).unwrap();
        assert_eq!(model.session_on(&[]).err().map(|e| e.kind()), Some(ErrorKind::InvalidInput));
        let outs: Vec<Vec<u8>> = std::thread::scope(|scope| {
            let runs: Vec<_> = [[0usize, 1], [1, 0]]
                .into_iter()
                .map(|cores| {
                    let m = model.clone();
                    scope.spawn(move || greedy_reply(&mut m.session_on(&cores).unwrap(), "Once upon a time", 64))
                })
                .collect();
            runs.into_iter().map(|r| r.join().unwrap()).collect()
        });
        for out in outs {
            assert_eq!(String::from_utf8(out).unwrap(), expected);
        }
    }

    /// After `clear`, the same prompt runs whole again instead of reusing
    /// the cache.
    #[test]
    fn clear_forgets_the_cache() {
        let Some(path) = stories() else { return };
        let model = Model::load(&path, &LoadOptions { context: 64, ..Default::default() }).unwrap();
        let mut s = model.session().unwrap();
        let opts = GenerateOptions { temperature: Some(0.0), max_tokens: 4, ..Default::default() };
        let run = |s: &mut Session| s.generate("Once upon a time", &opts, |_| true).unwrap();
        let first = run(&mut s);
        assert!(run(&mut s).reused_tokens > 0);
        s.clear();
        let again = run(&mut s);
        assert_eq!((again.reused_tokens, again.prefill_tokens), (0, first.prefill_tokens));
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
        assert_eq!(model.session_on(&[0]).err().map(|e| e.kind()), Some(ErrorKind::Unsupported));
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

    fn collect(session: &mut Session, prompt: &str, opts: &GenerateOptions) -> (String, Stats) {
        let mut out = Vec::new();
        let stats = session
            .generate(prompt, opts, |b| {
                out.extend_from_slice(b);
                true
            })
            .unwrap();
        (String::from_utf8(out).unwrap(), stats)
    }

    /// Greedy text with the repetition / frequency / presence penalties is
    /// llama.cpp's (`tools/penalty_text_golden.sh`: `llama-completion` on
    /// the same GGUF, 24 tokens, the prompt counted in the window).
    ///
    /// The two engines' kernels round differently, so a near tie can break
    /// either way. llama.cpp's tokens, fed back one by one, must each be our
    /// pick after the penalties or within `TIE` of it; our own greedy text
    /// must be llama.cpp's up to the first step where its token is not our
    /// pick (on the PC that is all 24 tokens; on the phone, "repeat" reaches
    /// " smile" against " heavy" at step 12, 0.0055 behind, and its worst is
    /// 0.097 at step 20).
    #[test]
    fn penalties_give_llama_cpp_greedy_text() {
        const TIE: f32 = 0.25;
        let Some(model) = optional_golden("gguf/smollm2-135m-q8_0.gguf") else { return };
        let model = Model::load(&model, &LoadOptions { context: 128, ..Default::default() }).unwrap();
        let mut session = model.session().unwrap();
        let prompt = "The cat sat on the mat. The cat sat on the";
        let p = model.tokenize(prompt);
        for case in ["repeat", "freq", "all"] {
            let Some(path) = golden(&format!("sampler/penalty_text_{case}.txt")) else { return };
            let file = std::fs::read_to_string(path).unwrap();
            let (settings, want) = file.split_once('\n').unwrap();
            let want = want.trim_end();
            let v: Vec<f32> = settings.split(' ').map(|x| x.parse().unwrap()).collect();
            let penalties = Penalties { last_n: v[0] as usize, repeat: v[1], frequency: v[2], presence: v[3] };

            let all = model.tokenize(&format!("{prompt}{want}"));
            assert_eq!(all[..p.len()], p[..], "{case}");
            let reply = &all[p.len()..];
            let mut sampler = Sampler::new(0.0, 0.9, 0, 1).unwrap();
            sampler.set_penalties(penalties).unwrap();
            for &t in &p {
                sampler.accept(t as usize);
            }
            let mut forced = model.session().unwrap();
            let mut logits = forced.eval(&p, 0).unwrap();
            let mut agree = reply.len();
            for (k, &t) in reply.iter().enumerate() {
                sampler.shape(&mut logits);
                let rival = logits.iter().enumerate().filter(|&(i, _)| i != t as usize).fold(f32::MIN, |m, (_, &l)| m.max(l));
                let behind = rival - logits[t as usize];
                assert!(behind < TIE, "{case}: step {k}: llama.cpp's token is {behind} behind ours");
                if behind > 0.0 {
                    agree = agree.min(k);
                }
                sampler.accept(t as usize);
                logits = forced.eval(&[t], p.len() + k).unwrap();
            }

            let opts = GenerateOptions { temperature: Some(0.0), max_tokens: 24, penalties, ..Default::default() };
            let (got, stats) = collect(&mut session, prompt, &opts);
            let same = String::from_utf8(model.detokenize(&reply[..agree]).unwrap()).unwrap();
            if agree == reply.len() {
                assert_eq!(got.trim_end(), want, "{case}");
            } else {
                assert!(got.starts_with(&same), "{case}: {got:?} does not start with {same:?}");
            }
            assert_eq!((stats.reply_tokens, stats.finish), (24, Finish::Length), "{case}");
        }
    }

    /// A stop string ends the reply where the greedy golden first reaches
    /// it, unemitted, also when it spans tokens; emit returning false is
    /// `Stopped`; `max_tokens` counts the reply exactly.
    #[test]
    fn stop_strings_and_finish_reasons() {
        let (Some(model), Some(want)) = (stories(), golden("stories15M/greedy.txt")) else { return };
        let want = std::fs::read_to_string(want).unwrap();
        let prompt = "Once upon a time";
        let reply = &want.strip_suffix('\n').unwrap()[prompt.len()..];
        let mut session = Model::load(&model, &LoadOptions { context: 64, ..Default::default() }).unwrap().session().unwrap();
        let greedy = |stop: Vec<String>, max_tokens| GenerateOptions { temperature: Some(0.0), max_tokens, stop, ..Default::default() };
        // A word, a span across a token boundary (" named" + mid-word), and
        // a string that never comes.
        for stop in [&reply[30..34], &reply[17..26], "a purple elephant"] {
            let (got, stats) = collect(&mut session, prompt, &greedy(vec!["zzz".into(), stop.to_string()], 40));
            match reply.find(stop) {
                Some(at) if at < got.len() + stop.len() || stats.finish == Finish::StopString => {
                    assert_eq!(got, &reply[..at], "{stop:?}");
                    assert_eq!(stats.finish, Finish::StopString);
                }
                _ => {
                    assert!(reply.starts_with(&got), "{stop:?}: {got:?}");
                    assert_eq!(stats.finish, Finish::Length);
                    assert_eq!(stats.reply_tokens, 40);
                }
            }
        }
        let mut n = 0;
        let stats = session
            .generate(prompt, &greedy(Vec::new(), 40), |_| {
                n += 1;
                n < 3
            })
            .unwrap();
        assert_eq!((n, stats.finish), (3, Finish::Stopped));
        let (got, stats) = collect(&mut session, prompt, &greedy(Vec::new(), 5));
        assert_eq!(stats.reply_tokens, 5);
        assert_eq!(session.tokenize(&format!("{prompt}{got}")).len(), session.tokenize(prompt).len() + 5);
        assert!(model_eog(&session));
    }

    fn model_eog(session: &Session) -> bool {
        let m = session.model();
        let eog = m.eog_tokens();
        !eog.is_empty() && eog.iter().all(|&t| m.is_eog(t) && session.is_eog(t)) && !m.is_eog(eog[0] + 1)
    }

    /// The next turn of a chat runs only from where it differs from the
    /// last prompt and reply; a model with a running state (LFM3) reuses a
    /// prompt that continues its cache and restarts otherwise.
    ///
    /// What the cache holds is checked bit for bit: a session that ran the
    /// first turn and then the second turn's new part gives the logits of a
    /// fresh session that runs the same positions through `eval` the same
    /// way (the first prompt as one batch, the reply one token at a time).
    /// Against one fresh batch over the whole prompt it is close, not equal:
    /// the reply's KV entries come from the decode kernel rather than the
    /// batch kernel, which differ in rounding on the phone (0.55 of logits
    /// near 33 for SmolLM2 Q8_0), so a near tie in greedy text (here 0.03)
    /// may break either way.
    #[test]
    fn the_next_turn_reuses_the_cache() {
        for (file, context, bound) in [("gguf/smollm2-135m-q8_0.gguf", 256, 5e-2), ("gguf/LFM3-1.7B-QAD-Q4_0.gguf", 96, 5e-2)] {
            let Some(path) = optional_golden(file) else { continue };
            let model = Model::load(&path, &LoadOptions { context, ..Default::default() }).unwrap();
            let opts = GenerateOptions { temperature: Some(0.0), max_tokens: 6, thinking: Some(false), ..Default::default() };
            let mut chat = vec![Message::user("Name a colour.")];
            let reply = |s: &mut Session, chat: &[Message]| {
                let mut out = Vec::new();
                let stats = s
                    .chat(chat, &opts, |b| {
                        out.extend_from_slice(b);
                        true
                    })
                    .unwrap();
                (String::from_utf8(out).unwrap(), stats)
            };
            let tokens = |chat: &[Message]| model.tokenize(&model.render_chat(chat, Some(false)).unwrap());
            let mut session = model.session().unwrap();
            let (first, stats) = reply(&mut session, &chat);
            assert_eq!(stats.reused_tokens, 0);
            let p1 = tokens(&chat);
            chat.push(Message::assistant(first.clone()));
            chat.push(Message::user("Another one."));
            let p2 = tokens(&chat);
            // The conversation's length is what the turn runs.
            assert_eq!(session.chat_prompt_len(&chat, &opts).unwrap(), p2.len(), "{file}");
            let ids: Vec<usize> = p2.iter().map(|&t| t as usize).collect();
            let start = session.reusable(&ids, &[]);
            let held = session.history.len();

            // The cache after the first turn, then the new part.
            let mut s = model.session().unwrap();
            reply(&mut s, &chat[..1]);
            let reused = s.eval(&p2[start..], start).unwrap();
            // The same positions from scratch, the same way.
            let mut replay = model.session().unwrap();
            if start > 0 {
                replay.eval(&p2[..p1.len()], 0).unwrap();
                for k in p1.len()..start {
                    replay.eval(&p2[k..k + 1], k).unwrap();
                }
            }
            let replayed = replay.eval(&p2[start..], start).unwrap();
            assert!(reused == replayed, "{file}: {:?}", max_errors(&reused, &replayed));
            let fresh = model.session().unwrap().eval(&p2, 0).unwrap();
            let (abs, rel) = max_errors(&reused, &fresh);
            eprintln!("{file}: {start} of {} positions reused ({held} held), logits {abs:.3} ({rel:.2e}) from one fresh batch", p2.len());
            assert!(rel < bound, "{file}: {abs} ({rel})");

            let (second, stats) = reply(&mut session, &chat);
            assert_eq!((stats.reused_tokens, stats.reused_tokens + stats.prefill_tokens), (start, p2.len()), "{file}");
            if file.contains("smollm2") {
                assert!(stats.reused_tokens > 10, "{file}: {stats:?}");
            }
            // The same request again: everything but the last prompt token
            // comes from the cache on a model that can step back.
            let (third, stats) = reply(&mut session, &chat);
            assert_eq!(third, second, "{file}");
            if file.contains("smollm2") {
                assert_eq!(stats.prefill_tokens, 1, "{stats:?}");
            }
        }
    }

    /// On the GPU the API's loop gives the backend's own plain greedy text
    /// (its device argmax), and a next turn that reuses the cache (on the
    /// GPU, and through GPU decode steps with a CPU prompt copy) replies as a
    /// fresh session does.
    #[cfg(feature = "vulkan")]
    #[test]
    fn gpu_generation_and_reuse() {
        let Some(path) = optional_golden("gguf/qwen2.5-0.5b-q4_0.gguf") else { return };
        let cores = crate::sys::affinity::online_cpus().unwrap();
        for backend in [Backend::Gpu, Backend::GpuWithCpuPrompt { cores: cores[..cores.len().min(4)].to_vec() }] {
            let Ok(model) = Model::load(&path, &LoadOptions { backend: backend.clone(), context: 256, ..Default::default() }) else { return };
            let opts = GenerateOptions { temperature: Some(0.0), max_tokens: 24, ..Default::default() };
            let prompt = "The capital of France is";
            let (api_text, _) = collect(&mut model.session().unwrap(), prompt, &opts);
            let mut s = model.session().unwrap();
            let Engine::Gpu(g) = &mut *s.engine else { unreachable!() };
            let ids = g.text.encode(prompt);
            let mut plain = Vec::new();
            g.generate(prompt, &mut Sampler::unchecked(0.0, 0.9, 0, 1), ids.len() + 23, |b| {
                plain.extend_from_slice(b);
                true
            })
            .unwrap();
            assert_eq!(api_text, String::from_utf8(plain).unwrap(), "{backend:?}");
            drop(s);

            let chat_opts = GenerateOptions { max_tokens: 8, ..opts };
            let mut chat = vec![Message::user("Name a colour.")];
            let mut s = model.session().unwrap();
            let mut first = Vec::new();
            s.chat(&chat, &chat_opts, |b| {
                first.extend_from_slice(b);
                true
            })
            .unwrap();
            chat.push(Message::assistant(String::from_utf8(first).unwrap()));
            chat.push(Message::user("Another one."));
            let mut second = Vec::new();
            let stats = s
                .chat(&chat, &chat_opts, |b| {
                    second.extend_from_slice(b);
                    true
                })
                .unwrap();
            assert!(stats.reused_tokens > 10, "{backend:?}: {stats:?}");
            drop(s);
            let mut fresh = Vec::new();
            model
                .session()
                .unwrap()
                .chat(&chat, &chat_opts, |b| {
                    fresh.extend_from_slice(b);
                    true
                })
                .unwrap();
            assert_eq!(String::from_utf8_lossy(&second), String::from_utf8_lossy(&fresh), "{backend:?}");
        }
    }

    /// On the DSP a next turn reuses the cache (the prompt's new part goes
    /// through the DSP prefill from a position > 0) and replies as a fresh
    /// session does. The second turn runs on another thread, so a
    /// `DspSession` is used from a thread other than the one that opened it.
    #[cfg(feature = "hexagon")]
    #[test]
    fn dsp_reuse_across_threads() {
        let Some(path) = optional_golden("gguf/qwen2.5-0.5b-q4_0.gguf") else { return };
        let load = LoadOptions { backend: Backend::Dsp { dir: None, threads: 6 }, context: 256, ..Default::default() };
        let Ok(model) = Model::load(&path, &load) else { return };
        let opts = GenerateOptions { temperature: Some(0.0), max_tokens: 8, ..Default::default() };
        let reply = |s: &mut Session, chat: &[Message]| {
            let mut out = Vec::new();
            let stats = s
                .chat(chat, &opts, |b| {
                    out.extend_from_slice(b);
                    true
                })
                .unwrap();
            (String::from_utf8_lossy(&out).into_owned(), stats)
        };
        let mut chat = vec![Message::user("Name a colour.")];
        let mut s = model.session().unwrap();
        let (first, _) = reply(&mut s, &chat);
        chat.push(Message::assistant(first));
        chat.push(Message::user("Another one."));
        let (second, stats, s) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let mut s = s;
                    let (text, stats) = reply(&mut s, &chat);
                    (text, stats, s)
                })
                .join()
                .unwrap()
        });
        assert!(stats.reused_tokens > 10, "{stats:?}");
        drop(s);
        let (fresh, fresh_stats) = reply(&mut model.session().unwrap(), &chat);
        assert_eq!(stats.reused_tokens + stats.prefill_tokens, fresh_stats.prefill_tokens);
        assert_eq!(second, fresh);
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

    /// LFM3-VL V5: chat with an image through the API, against the HF
    /// greedy of the V0 dump (the checkpoint's numbers: the bf16 LM and the
    /// f32 mmproj); a next turn reuses the cache without encoding the image
    /// again, a changed image runs again from it; the refusals.
    #[test]
    fn lfm3_vl_chat_with_images() {
        let (Some(lm), Some(mm), Some(refp), Some(q8)) = (
            host_golden("lfm3-vl/gguf/LFM3-VL-2B-bf16.gguf"),
            host_golden("lfm3-vl/gguf/mmproj-LFM3-VL-2B-f32.gguf"),
            golden("lfm3-vl/ref.safetensors"),
            host_golden("lfm3-vl/gguf/mmproj-LFM3-VL-2B-F16.gguf"),
        ) else {
            return;
        };
        let st = crate::format::safetensors::SafeTensors::open(refp).unwrap();
        let get = |name: &str| {
            let v = st.get(name).unwrap();
            let mut out = vec![0f32; v.numel()];
            v.to_f32(&mut out);
            (v.shape.to_vec(), out)
        };
        let images: Vec<Image> = (0..4)
            .map(|i| {
                let (shape, rgb) = get(&format!("img{i}.rgb"));
                Image::new(shape[1], shape[0], rgb.iter().map(|&x| x as u8).collect()).unwrap()
            })
            .collect();
        let cores = Some((0..std::thread::available_parallelism().map_or(1, |n| n.get()).min(8)).collect());
        let load = LoadOptions { backend: Backend::Cpu { cores }, context: 1024, mmproj: Some(mm), ..Default::default() };
        let model = Model::load(&lm, &load).unwrap();
        let mut s = model.session().unwrap();
        assert!(s.has_vision());
        let opts = GenerateOptions { thinking: Some(false), temperature: Some(0.0), max_tokens: 32, ..Default::default() };
        let ask = |img: &Image| vec![Message::user_with_images("Describe the image in one sentence.", vec![img.clone()])];
        for (i, img) in images.iter().enumerate() {
            let (_, ids) = get(&format!("img{i}.ids"));
            assert_eq!(s.chat_prompt_len(&ask(img), &opts).unwrap(), ids.len(), "image {i}: prompt length");
            let mut reply = Vec::new();
            s.clear();
            let stats = s
                .chat(&ask(img), &opts, |b| {
                    reply.extend_from_slice(b);
                    true
                })
                .unwrap();
            // HF's dump masked the end token for 32 steps: ours, which may
            // stop, is a prefix of it.
            let (_, greedy) = get(&format!("img{i}.greedy"));
            let hf: Vec<u8> = greedy.iter().flat_map(|&t| s.piece(0, t as u32).unwrap()).collect();
            assert!(
                hf.starts_with(&reply) && reply.len() > 40,
                "image {i}: {:?} is not a prefix of HF's {:?}",
                String::from_utf8_lossy(&reply),
                String::from_utf8_lossy(&hf)
            );
            assert_eq!(stats.prefill_tokens, ids.len());
        }
        // The next turn: the image is not encoded again, the cache runs on.
        let mut talk = ask(&images[0]);
        let mut first = Vec::new();
        s.clear();
        s.chat(&talk, &opts, |b| {
            first.extend_from_slice(b);
            true
        })
        .unwrap();
        talk.push(Message::assistant(String::from_utf8(first).unwrap()));
        talk.push(Message::user("What colour is the sun?"));
        let mut second = Vec::new();
        let stats = s
            .chat(&talk, &opts, |b| {
                second.extend_from_slice(b);
                true
            })
            .unwrap();
        assert!(stats.reused_tokens > 256, "the image's turn is reused: {stats:?}");
        assert!(String::from_utf8_lossy(&second).to_lowercase().contains("yellow"), "{:?}", String::from_utf8_lossy(&second));
        // The same conversation with another picture of the same size in
        // turn one runs from that picture's first token.
        talk[0] = Message::user_with_images("Describe the image in one sentence.", vec![images[1].clone()]);
        let stats = s.chat(&talk, &opts, |_| true).unwrap();
        assert_eq!(stats.reused_tokens, 0, "LFM3 cannot step back, so a changed image restarts at 0: {stats:?}");
        // Refusals.
        let user_only = [Message::user("hi"), Message { images: vec![images[3].clone()], ..Message::assistant("look") }];
        assert_eq!(s.chat(&user_only, &opts, |_| true).unwrap_err().kind(), ErrorKind::InvalidInput);
        let lookup = GenerateOptions { lookup: 4, ..opts.clone() };
        assert_eq!(s.chat(&ask(&images[3]), &lookup, |_| true).unwrap_err().kind(), ErrorKind::Unsupported);
        drop(s);
        drop(model);
        let plain = Model::load(&lm, &LoadOptions { mmproj: None, ..load.clone() }).unwrap();
        assert_eq!(plain.session().unwrap().chat(&ask(&images[3]), &opts, |_| true).unwrap_err().kind(), ErrorKind::Unsupported);
        drop(plain);
        // An LFM3-VL mmproj with a model that is not LFM3, and Qwen3.5's
        // mmproj with LFM3-VL.
        if let Some(qwen) = golden("gguf/Intern-Decision-0.8B-q8_0.gguf") {
            let e = Model::load(&qwen, &LoadOptions { mmproj: Some(q8.clone()), ..Default::default() }).err().unwrap();
            assert_eq!(e.kind(), ErrorKind::InvalidInput, "{e}");
        }
        if let Some(qmm) = golden("gguf/mmproj-Intern-Decision-0.8B-f16.gguf") {
            let e = Model::load(&lm, &LoadOptions { context: 64, mmproj: Some(qmm), ..Default::default() }).err().unwrap();
            assert_eq!(e.kind(), ErrorKind::Unsupported, "{e}");
        }
    }

    /// LFM3-Audio H5: speech recognition through `Session::chat` (the
    /// README's `Perform ASR in <language>.` with the clip in a user
    /// message), against the HF greedy transcripts of the H0 dump, with the
    /// checkpoint's numbers (the BF16 LM and the F16 mmproj); a next turn
    /// reuses the clip's tokens; the refusals.
    #[test]
    fn lfm3_audio_chat_with_speech() {
        let (Some(lm), Some(mm), Some(refp)) = (
            host_golden("lfm3-audio/gguf/LFM3-Audio-2B-BF16.gguf"),
            host_golden("lfm3-audio/gguf/mmproj-LFM3-Audio-2B-F16.gguf"),
            golden("lfm3-audio/asr.safetensors"),
        ) else {
            return;
        };
        let st = crate::format::safetensors::SafeTensors::open(refp).unwrap();
        let get = |name: &str| {
            let v = st.get(name).unwrap();
            let mut out = vec![0f32; v.numel()];
            v.to_f32(&mut out);
            out
        };
        let cores = Some((0..std::thread::available_parallelism().map_or(1, |n| n.get()).min(8)).collect());
        let load = LoadOptions { backend: Backend::Cpu { cores }, context: 1024, mmproj: Some(mm), ..Default::default() };
        let model = Model::load(&lm, &load).unwrap();
        let mut s = model.session().unwrap();
        let opts = GenerateOptions { temperature: Some(0.0), max_tokens: 64, ..Default::default() };
        let ask = |lang: &str, clip: &Audio| vec![Message::system(format!("Perform ASR in {lang}.")), Message::user_with_audio("", vec![clip.clone()])];
        let clips: Vec<Audio> = (0..4).map(|i| Audio::new(16000, get(&format!("clip{i}.samples"))).unwrap()).collect();
        for (i, (lang, clip)) in ["English", "English", "Chinese", "French"].iter().zip(&clips).enumerate() {
            let ids = get(&format!("clip{i}.ids"));
            assert_eq!(s.chat_prompt_len(&ask(lang, clip), &opts).unwrap(), ids.len(), "clip {i}: prompt length");
            let mut reply = Vec::new();
            s.clear();
            let stats = s
                .chat(&ask(lang, clip), &opts, |b| {
                    reply.extend_from_slice(b);
                    true
                })
                .unwrap();
            let greedy = get(&format!("clip{i}.greedy"));
            let hf: Vec<u8> = greedy.iter().filter(|&&t| t as u32 != 124900).flat_map(|&t| s.piece(0, t as u32).unwrap()).collect();
            assert_eq!(String::from_utf8_lossy(&reply), String::from_utf8_lossy(&hf), "clip {i}");
            assert_eq!(stats.prefill_tokens, ids.len());
        }
        // The next turn reuses the clip's tokens.
        let mut talk = ask("English", &clips[0]);
        let mut first = Vec::new();
        s.clear();
        s.chat(&talk, &opts, |b| {
            first.extend_from_slice(b);
            true
        })
        .unwrap();
        talk.push(Message::assistant(String::from_utf8(first).unwrap()));
        talk.push(Message::user("Who said that?"));
        let stats = s.chat(&talk, &opts, |_| true).unwrap();
        assert!(stats.reused_tokens > 130, "the clip's turn is reused: {stats:?}");
        // Refusals: another rate, audio from the assistant, an image.
        let loud = Audio::new(44100, vec![0.0; 44100]).unwrap();
        assert_eq!(s.chat(&ask("English", &loud), &opts, |_| true).unwrap_err().kind(), ErrorKind::InvalidInput);
        let from_assistant = [Message { audio: vec![clips[3].clone()], ..Message::assistant("") }];
        assert_eq!(s.chat(&from_assistant, &opts, |_| true).unwrap_err().kind(), ErrorKind::InvalidInput);
        let img = Image::new(2, 2, vec![0; 12]).unwrap();
        assert_eq!(s.chat(&[Message::user_with_images("what is it", vec![img])], &opts, |_| true).unwrap_err().kind(), ErrorKind::Unsupported);
        drop(s);
        drop(model);
        // The LM without its mmproj takes no audio.
        let plain = Model::load(&lm, &LoadOptions { mmproj: None, context: 256, ..load.clone() }).unwrap();
        assert_eq!(plain.session().unwrap().chat(&ask("French", &clips[3]), &opts, |_| true).unwrap_err().kind(), ErrorKind::Unsupported);
        assert!(!plain.has_audio());
        assert_eq!(Transcriber::from_model(&plain).err().map(|e| e.kind()), Some(ErrorKind::Unsupported));
    }

    /// H8 through the API: `Synthesizer::from_model` on LFM3-Audio (the Q8_0
    /// LM and mmproj, sampled with the card's defaults and a fixed seed)
    /// speaks words Whisper hears; the stream adds up to the result, the
    /// first chunk comes after one frame; the refusals.
    #[test]
    fn lfm3_audio_synthesizer() {
        let (Some(lm), Some(mm), Some(whisper)) = (
            host_golden("lfm3-audio/gguf/LFM3-Audio-2B-Q8_0.gguf"),
            host_golden("lfm3-audio/gguf/mmproj-LFM3-Audio-2B-Q8_0.gguf"),
            golden("models/whisper-base"),
        ) else {
            return;
        };
        let model = Model::load(&lm, &LoadOptions { context: 1024, mmproj: Some(mm), ..Default::default() }).unwrap();
        let tts = Synthesizer::from_model(&model).unwrap();
        assert_eq!((tts.voices().len(), tts.languages().len(), tts.sample_rate()), (2, 19, 24000));
        let whisper = Transcriber::load(&whisper, &Backend::Cpu { cores: None }).unwrap();
        let cases = [
            ("The quick brown fox jumps over the lazy dog.", "female", "en", ["quick brown fox", "lazy dog"]),
            ("Please call me back after three o'clock.", "male", "en-gb", ["call me back", "o'clock"]),
        ];
        for (text, voice, lang, words) in cases {
            let opts = SpeakOptions { voice: Some(voice.into()), language: Some(lang.into()), seed: 7, ..Default::default() };
            let mut chunks: Vec<Vec<f32>> = Vec::new();
            let audio = tts
                .speak(text, &opts, &mut |c| {
                    chunks.push(c.to_vec());
                    true
                })
                .unwrap();
            assert_eq!(audio.rate, 24000);
            assert_eq!(chunks.concat(), audio.samples);
            assert_eq!(chunks[0].len(), 1440, "the first chunk: one frame less the codec's trim");
            assert_eq!(audio.samples.len() % 1920, 0);
            let secs = audio.seconds();
            assert!(secs > 1.0 && secs < 8.0, "{secs:.2} s for {text:?}");
            // 24 kHz to 16 kHz for Whisper: linear interpolation suffices to hear words.
            let n = audio.samples.len() * 2 / 3;
            let pcm: Vec<f32> = (0..n)
                .map(|i| {
                    let x = i as f64 * 1.5;
                    let (j, f) = (x as usize, (x - x.floor()) as f32);
                    let b = audio.samples.get(j + 1).copied().unwrap_or(0.0);
                    audio.samples[j] * (1.0 - f) + b * f
                })
                .collect();
            let heard = whisper.transcribe(&Audio::new(16000, pcm).unwrap(), &TranscribeOptions { language: Some("en".into()), translate: false }).unwrap();
            eprintln!("{voice} {lang}: {secs:.2} s, Whisper heard {:?}", heard.text);
            let low = heard.text.to_lowercase();
            for w in words {
                assert!(low.contains(w), "{w:?} not in {:?}", heard.text);
            }
        }
        // A stop from the callback ends it early.
        let mut calls = 0;
        let cut = tts
            .speak("One two three four five six seven eight nine ten.", &SpeakOptions { seed: 3, chunk_ms: Some(80), ..Default::default() }, &mut |_| {
                calls += 1;
                calls < 3
            })
            .unwrap();
        assert_eq!((calls, cut.samples.len()), (3, 1440 + 2 * 1920));
        let max = tts
            .speak("One two three four five six seven eight nine ten.", &SpeakOptions { seed: 3, max_seconds: Some(0.5), ..Default::default() }, &mut |_| true)
            .unwrap();
        assert_eq!(max.samples.len(), 7 * 1920, "0.5 s is 7 frames");
        let bad = |opts: SpeakOptions| tts.speak("hello", &opts, &mut |_| true).unwrap_err().kind();
        assert_eq!(bad(SpeakOptions { voice: Some("robot".into()), ..Default::default() }), ErrorKind::InvalidInput);
        assert_eq!(bad(SpeakOptions { language: Some("xx".into()), ..Default::default() }), ErrorKind::InvalidInput);
        assert_eq!(tts.speak(" ", &SpeakOptions::default(), &mut |_| true).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(tts.collect_imatrix(&["x".into()], "/nonexistent").unwrap_err().kind(), ErrorKind::Unsupported);

        // Phase 3: an interleaved reply. Greedy text (the reference's starts
        // "The capital of France is Paris."), sampled speech that Whisper
        // hears saying it, both streamed.
        let mut s = model.session().unwrap();
        let (mut text, mut speech, mut order) = (Vec::new(), Vec::new(), String::new());
        let opts = GenerateOptions { temperature: Some(0.0), max_tokens: 400, ..Default::default() };
        let stats = s
            .chat_speech(&[Message::user("What is the capital of France?")], &opts, &SpeakOptions { seed: 5, ..Default::default() }, &mut |e| {
                match e {
                    SpeechEvent::Text(b) => {
                        text.extend_from_slice(b);
                        order.push('t');
                    }
                    SpeechEvent::Audio(a) => {
                        speech.extend_from_slice(a);
                        order.push('a');
                    }
                }
                true
            })
            .unwrap();
        let text = String::from_utf8(text).unwrap();
        eprintln!("interleaved: {text:?}, {:.2} s of speech, events {order}, {stats:?}", speech.len() as f64 / 24000.0);
        assert!(text.starts_with("The capital of France is Paris"), "{text:?}");
        assert_eq!(stats.finish, Finish::EndOfGeneration);
        assert!(order.starts_with("tttttta"), "6 text tokens, then speech: {order}");
        let n = speech.len() * 2 / 3;
        let pcm: Vec<f32> = (0..n).map(|i| speech[(i as f64 * 1.5) as usize]).collect();
        let heard = whisper.transcribe(&Audio::new(16000, pcm).unwrap(), &TranscribeOptions { language: Some("en".into()), translate: false }).unwrap();
        eprintln!("Whisper heard {:?}", heard.text);
        assert!(heard.text.to_lowercase().contains("paris"), "{:?}", heard.text);
        let bad = SpeakOptions { voice: Some("female".into()), ..Default::default() };
        assert_eq!(s.chat_speech(&[Message::user("hi")], &opts, &bad, &mut |_| true).unwrap_err().kind(), ErrorKind::InvalidInput);
    }

    /// M3: LFM3-Audio's voice chat with its LM on the GPU (`Backend::Gpu`:
    /// decode steps there too; `GpuWithCpuDecode`), the depth decoder and the
    /// codec on the CPU: a typed question gets the CPU's greedy text and
    /// speech Whisper hears saying it; a spoken question (jfk, "what did he
    /// say?") goes through the GPU's audio encoder.
    #[cfg(feature = "vulkan")]
    #[test]
    fn voice_chat_runs_its_lm_on_the_gpu() {
        let (Some(lm), Some(mm), Some(whisper), Some(aref)) = (
            host_golden("lfm3-audio/gguf/LFM3-Audio-2B-Q4_K_M.gguf"),
            host_golden("lfm3-audio/gguf/mmproj-LFM3-Audio-2B-Q8_0.gguf"),
            golden("models/whisper-base"),
            golden("lfm3-audio/asr.safetensors"),
        ) else {
            return;
        };
        if crate::kernels::vulkan::Gpu::new().is_err() {
            return;
        }
        let whisper = Transcriber::load(&whisper, &Backend::Cpu { cores: None }).unwrap();
        let st = crate::format::safetensors::SafeTensors::open(aref).unwrap();
        let v = st.get("clip0.samples").unwrap();
        let mut samples = vec![0f32; v.numel()];
        v.to_f32(&mut samples);
        let clip = Audio::new(16000, samples).unwrap();
        let cores: Vec<usize> = crate::sys::affinity::online_cpus().unwrap().into_iter().take(4).collect();
        let opts = GenerateOptions { temperature: Some(0.0), max_tokens: 400, ..Default::default() };
        let load = |backend| LoadOptions { backend, context: 1024, mmproj: Some(mm.clone()), ..Default::default() };
        for backend in [Backend::Gpu, Backend::GpuWithCpuDecode { cores: cores.clone() }] {
            let name = format!("{backend:?}");
            let model = Model::load(&lm, &load(backend)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut s = model.session().unwrap();
            let questions = [vec![Message::user("What is the capital of France?")], vec![Message::user_with_audio("What did he say?", vec![clip.clone()])]];
            for (q, messages) in questions.iter().enumerate() {
                let (mut text, mut speech) = (Vec::new(), Vec::new());
                let t0 = std::time::Instant::now();
                let stats = s
                    .chat_speech(messages, &opts, &SpeakOptions { seed: 5, ..Default::default() }, &mut |e| {
                        match e {
                            SpeechEvent::Text(b) => text.extend_from_slice(b),
                            SpeechEvent::Audio(a) => speech.extend_from_slice(a),
                        }
                        true
                    })
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let text = String::from_utf8(text).unwrap();
                let secs = speech.len() as f64 / 24000.0;
                let n = speech.len() * 2 / 3;
                let pcm: Vec<f32> = (0..n).map(|i| speech[(i as f64 * 1.5) as usize]).collect();
                let heard = whisper.transcribe(&Audio::new(16000, pcm).unwrap(), &TranscribeOptions { language: Some("en".into()), translate: false }).unwrap();
                println!(
                    "{name}, question {q}: {text:?}, {secs:.2} s of speech in {:.1} s ({} slots), Whisper heard {:?}",
                    t0.elapsed().as_secs_f64(),
                    stats.decode_tokens,
                    heard.text
                );
                assert_eq!(stats.finish, Finish::EndOfGeneration, "{name}");
                assert!(secs > 1.0, "{name}: {secs:.2} s of speech");
                let key = if q == 0 { "paris" } else { "country" };
                assert!(text.to_lowercase().contains(key), "{name}: {text:?}");
                assert!(heard.text.to_lowercase().contains(key), "{name}: Whisper heard {:?}", heard.text);
            }
        }
    }

    /// H5: `Transcriber::from_model` on LFM3-Audio gives the H4 transcripts
    /// (the language named), and the refusals.
    #[test]
    fn lfm3_audio_transcriber() {
        let (Some(lm), Some(mm), Some(refp)) = (
            host_golden("lfm3-audio/gguf/LFM3-Audio-2B-BF16.gguf"),
            host_golden("lfm3-audio/gguf/mmproj-LFM3-Audio-2B-F16.gguf"),
            golden("lfm3-audio/asr.safetensors"),
        ) else {
            return;
        };
        let st = crate::format::safetensors::SafeTensors::open(refp).unwrap();
        let get = |name: &str| {
            let v = st.get(name).unwrap();
            let mut out = vec![0f32; v.numel()];
            v.to_f32(&mut out);
            out
        };
        let load = LoadOptions { context: 1024, mmproj: Some(mm), ..Default::default() };
        let model = Model::load(&lm, &load).unwrap();
        assert!(model.has_audio());
        let t = Transcriber::from_model(&model).unwrap();
        assert_eq!(t.languages().len(), 18);
        for (i, lang) in ["en", "en", "zh", "fr"].iter().enumerate() {
            let clip = Audio::new(16000, get(&format!("clip{i}.samples"))).unwrap();
            let got = t.transcribe(&clip, &TranscribeOptions { language: Some(lang.to_string()), translate: false }).unwrap();
            let greedy = get(&format!("clip{i}.greedy"));
            let toks: Vec<u32> = greedy.iter().map(|&x| x as u32).filter(|&x| x != 124900).collect();
            let hf = String::from_utf8(model.detokenize(&toks).unwrap()).unwrap();
            assert_eq!(got.text, hf.trim(), "clip {i}");
            assert_eq!((got.language.as_str(), got.segments.len()), (*lang, 1));
        }
        let clip = Audio::new(16000, get("clip3.samples")).unwrap();
        let bad = |language: Option<&str>, translate: bool| {
            t.transcribe(&clip, &TranscribeOptions { language: language.map(String::from), translate }).unwrap_err().kind()
        };
        assert_eq!(bad(Some("xx"), false), ErrorKind::InvalidInput);
        assert_eq!(bad(None, true), ErrorKind::InvalidInput);
        assert_eq!(t.transcribe(&Audio::new(8000, vec![0.0; 800]).unwrap(), &TranscribeOptions::default()).unwrap_err().kind(), ErrorKind::InvalidInput);
        // With no language named the model still hears French.
        let auto = t.transcribe(&clip, &TranscribeOptions::default()).unwrap();
        eprintln!("no language named: {:?}", auto.text);
        assert!(auto.text.contains("Paris"), "{:?}", auto.text);
    }

    /// The uniform GPU path is refused by the Rust surface too, before any
    /// GPU work: its CPU prompt is slower and its GPU decode is the reason
    /// to use the GPU (the C ABI's test checks the same refusal there).
    #[cfg(feature = "vulkan")]
    #[test]
    fn uniform_model_is_refused_for_cpu_decode() {
        let Some(path) = optional_golden("gguf/qwen2.5-0.5b-q4_0.gguf") else { return };
        let load = LoadOptions { backend: Backend::GpuWithCpuDecode { cores: vec![0] }, context: 64, ..Default::default() };
        let Err(err) = Model::load(&path, &load) else { panic!("a uniform model loaded on the CPU-decode backend") };
        assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
    }

    /// P6 through the API: [`Backend::GpuWithCpuDecode`] runs the prompt on
    /// the GPU, hands the cache (and LFM3's conv states) to its CPU copy,
    /// and decodes there. Its logits follow a CPU session's, it prompts a
    /// later turn on the CPU's live cache, `summary` says where decode runs,
    /// and lookup decoding is refused rather than run on the wrong engine.
    #[cfg(feature = "vulkan")]
    #[test]
    fn gpu_prompt_cpu_decode_matches_the_cpu() {
        let Some(path) = optional_golden("gguf/gemma-4-E2B-it-Q4_0.gguf") else { return };
        let cores: Vec<usize> = crate::sys::affinity::online_cpus().unwrap().into_iter().take(4).collect();
        let load = |backend| LoadOptions { backend, context: 128, ..Default::default() };
        let Ok(gm) = Model::load(&path, &load(Backend::GpuWithCpuDecode { cores: cores.clone() })) else { return };
        let Ok(cm) = Model::load(&path, &load(Backend::Cpu { cores: Some(cores) })) else { return };
        assert!(gm.summary().contains("CPU decode"), "{}", gm.summary());
        let mut gs = gm.session().unwrap();
        let mut cs = cm.session().unwrap();
        assert!(!gs.prompt_on_cpu() && gs.decode_on_cpu());
        assert!(cs.prompt_on_cpu() && !cs.decode_on_cpu());
        // The whole prompt is one eval: only a pass from 0 runs on the GPU.
        assert_eq!(gs.batch(), usize::MAX);
        let ids = gs.tokenize("The capital of France is");
        let (mut lg, mut lc) = (gs.eval(&ids, 0).unwrap(), cs.eval(&ids, 0).unwrap());
        let (_, mut worst) = max_errors(&lg, &lc);
        for k in 0..4 {
            let (a, b) = (crate::kernels::argmax(&lg), crate::kernels::argmax(&lc));
            if a != b {
                let scale = lc.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                assert!((lc[a] - lc[b]).abs() / scale < 2e-2, "step {k}: {a} vs {b}, gap {:.2e}", (lc[a] - lc[b]).abs() / scale);
            }
            // The same token through both, so a fork cannot hide a bad row.
            lg = gs.eval(&[b as u32], ids.len() + k).unwrap();
            lc = cs.eval(&[b as u32], ids.len() + k).unwrap();
            worst = worst.max(max_errors(&lg, &lc).1);
        }
        // The two prompts are not bit-equal by design (the GPU's 8-bit
        // activations against the CPU's Q4_0); the model-level proof measured
        // 1.10e-1 over 16 steps, and a misplaced cache row is >= 0.5.
        println!("GPU prompt -> CPU decode through eval: {worst:.2e} of max over 4 steps");
        assert!(worst < 1.5e-1, "the handed-over cache's logits drift: {worst:.2e}");
        drop(gs);
        // Greedy chat through the API, and a second turn that prompts on
        // the CPU's live cache (the CPU is the only cache after the
        // handover, so turn 2 must not go back to the GPU).
        let opts = GenerateOptions { temperature: Some(0.0), max_tokens: 4, ..Default::default() };
        let mut s = gm.session().unwrap();
        let reply = |s: &mut Session, chat: &[Message]| {
            let mut out = Vec::new();
            let stats = s
                .chat(chat, &opts, |b| {
                    out.extend_from_slice(b);
                    true
                })
                .unwrap();
            (String::from_utf8(out).unwrap(), stats)
        };
        let mut chat = vec![Message::user("Name a colour.")];
        let (first, stats) = reply(&mut s, &chat);
        assert!(!first.is_empty() && stats.prefill_tokens >= 1 && stats.decode_tokens > 0, "{stats:?}");
        chat.push(Message::assistant(first));
        chat.push(Message::user("Another one."));
        let (second, stats) = reply(&mut s, &chat);
        assert!(!second.is_empty(), "{stats:?}");
        assert!(stats.reused_tokens > 0, "a later turn did not reuse the cache: {stats:?}");
        // Lookup runs the GPU's decode loop: refused here.
        let lookup = GenerateOptions { lookup: 1, ..opts };
        let err = s.generate("Name a colour.", &lookup, |_| true).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
    }

    /// [`Backend::DspWithCpuDecode`]: the prompt on the DSP (HMX), its f16
    /// cache and LFM3's conv states handed to the CPU copy, decode there.
    /// Its logits follow a CPU session's (a misplaced cache row or conv
    /// state is >= 0.5 of the max), later positions run on the CPU, a
    /// second chat turn hands off again, the summary says where decode
    /// runs, lookup is refused, and a uniform model is refused. Phone only
    /// (the DSP).
    #[cfg(feature = "hexagon")]
    #[test]
    fn dsp_prompt_cpu_decode_matches_the_cpu() {
        let Some(path) = optional_golden("gguf/LFM3-1.7B-Q4_K_M.gguf") else { return };
        let cores: Vec<usize> = crate::sys::affinity::online_cpus().unwrap().into_iter().rev().take(6).collect();
        let load = |backend| LoadOptions { backend, context: 256, ..Default::default() };
        let dsp = Backend::DspWithCpuDecode { dir: None, threads: 6, cores: cores.clone() };
        let dm = match Model::load(&path, &load(dsp)) {
            Ok(m) => m,
            Err(e) => {
                assert!(!cfg!(target_os = "android"), "{e}");
                return;
            }
        };
        let cm = Model::load(&path, &load(Backend::Cpu { cores: Some(cores.clone()) })).unwrap();
        assert!(dm.summary().contains("CPU decode"), "{}", dm.summary());
        let mut ds = dm.session().unwrap();
        let mut cs = cm.session().unwrap();
        assert!(!ds.prompt_on_cpu() && ds.decode_on_cpu());
        assert_eq!(ds.batch(), usize::MAX);
        let ids = ds.tokenize("The ocean covers most of the Earth, and its deepest point is");
        let (mut ld, mut lc) = (ds.eval(&ids, 0).unwrap(), cs.eval(&ids, 0).unwrap());
        let (_, mut worst) = max_errors(&ld, &lc);
        for k in 0..8 {
            let (a, b) = (crate::kernels::argmax(&ld), crate::kernels::argmax(&lc));
            if a != b {
                let scale = lc.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                assert!((lc[a] - lc[b]).abs() / scale < 2e-2, "step {k}: {a} vs {b}, gap {:.2e}", (lc[a] - lc[b]).abs() / scale);
            }
            // The same token through both, so a fork cannot hide a bad row.
            ld = ds.eval(&[b as u32], ids.len() + k).unwrap();
            lc = cs.eval(&[b as u32], ids.len() + k).unwrap();
            worst = worst.max(max_errors(&ld, &lc).1);
        }
        println!("DSP prompt -> CPU decode through eval: {worst:.2e} of max over 8 steps");
        // The DSP prompt's fp16 products and f16 cache against the CPU's
        // 8-bit activations, as the GPU route's bound.
        assert!(worst < 1.5e-1, "the handed-over cache's logits drift: {worst:.2e}");
        drop(ds);
        let opts = GenerateOptions { temperature: Some(0.0), max_tokens: 6, ..Default::default() };
        let mut s = dm.session().unwrap();
        let reply = |s: &mut Session, chat: &[Message]| {
            let mut out = Vec::new();
            let stats = s
                .chat(chat, &opts, |b| {
                    out.extend_from_slice(b);
                    true
                })
                .unwrap();
            (String::from_utf8(out).unwrap(), stats)
        };
        let mut chat = vec![Message::user("Name a colour.")];
        let (first, stats) = reply(&mut s, &chat);
        assert!(!first.is_empty() && stats.decode_tokens > 0, "{stats:?}");
        chat.push(Message::assistant(first));
        chat.push(Message::user("Another one."));
        // LFM3's template drops the cut reasoning from the history and its
        // conv state cannot roll back, so this turn prompts from 0 again:
        // a second DSP prompt and hand-off over the CPU's used cache.
        let (second, stats) = reply(&mut s, &chat);
        assert!(!second.is_empty() && stats.decode_tokens > 0, "{second:?} {stats:?}");
        let lookup = GenerateOptions { lookup: 1, ..opts };
        let err = s.generate("Name a colour.", &lookup, |_| true).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
        drop(s);
        let Some(qwen) = optional_golden("gguf/qwen2.5-0.5b-q4_0.gguf") else { return };
        let Err(err) = Model::load(&qwen, &load(Backend::DspWithCpuDecode { dir: None, threads: 6, cores })) else {
            panic!("a uniform model loaded on the DSP-prompt/CPU-decode backend")
        };
        assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
    }

    /// M1 (plans/multimodal-devices.md): LFM3-VL and LFM3-Audio prompts with
    /// an image or a clip run their LM on the GPU, on both of LFM3's GPU
    /// routes (the whole prompt on the GPU, and the GPU prompt then CPU
    /// decode). The encoder rows are the CPU's; the GPU's
    /// last logits follow the CPU's (Q4_K_M; the GPU's 8-bit activations
    /// against the CPU's), and a greedy chat through the API answers.
    #[cfg(feature = "vulkan")]
    #[test]
    fn media_chat_runs_its_lm_on_the_gpu() {
        let (Some(vl), Some(vmm), Some(au), Some(amm), Some(vref), Some(aref)) = (
            host_golden("lfm3-vl/gguf/LFM3-VL-2B-Q4_K_M.gguf"),
            host_golden("lfm3-vl/gguf/mmproj-LFM3-VL-2B-Q8_0.gguf"),
            host_golden("lfm3-audio/gguf/LFM3-Audio-2B-Q4_K_M.gguf"),
            host_golden("lfm3-audio/gguf/mmproj-LFM3-Audio-2B-Q8_0.gguf"),
            golden("lfm3-vl/ref.safetensors"),
            golden("lfm3-audio/asr.safetensors"),
        ) else {
            return;
        };
        let get = |st: &crate::format::safetensors::SafeTensors, name: &str| {
            let v = st.get(name).unwrap();
            let mut out = vec![0f32; v.numel()];
            v.to_f32(&mut out);
            (v.shape.to_vec(), out)
        };
        let vst = crate::format::safetensors::SafeTensors::open(vref).unwrap();
        let ast = crate::format::safetensors::SafeTensors::open(aref).unwrap();
        let (shape, rgb) = get(&vst, "img0.rgb");
        let image = Image::new(shape[1], shape[0], rgb.iter().map(|&x| x as u8).collect()).unwrap();
        let clip = Audio::new(16000, get(&ast, "clip0.samples").1).unwrap();
        let cores: Vec<usize> = crate::sys::affinity::online_cpus().unwrap().into_iter().take(4).collect();
        let cases: [(&PathBuf, &PathBuf, Vec<Message>); 2] = [
            (&vl, &vmm, vec![Message::user_with_images("Describe the image in one sentence.", vec![image])]),
            (&au, &amm, vec![Message::system("Perform ASR."), Message::user_with_audio("", vec![clip])]),
        ];
        for (lm, mm, messages) in cases {
            let load = |backend| LoadOptions { backend, context: 1024, mmproj: Some(mm.clone()), ..Default::default() };
            let cm = Model::load(lm, &load(Backend::Cpu { cores: Some(cores.clone()) })).unwrap();
            let mut cs = cm.session().unwrap();
            // The prompt as chat builds it: placeholders expanded, the rows encoded once.
            let text = Arc::clone(&cs.shared.text);
            let ids = text.encode(&render_chat(&text, cm.shared.audio.is_some(), &messages, &[], Some(false)).unwrap());
            let (placeholder, counts, rows): (usize, Vec<usize>, Vec<Vec<f32>>) = match (&cm.shared.vision, &cm.shared.audio) {
                (Some(v), _) => {
                    let p = crate::image::patches(&messages[0].images[0], &v.geometry).unwrap();
                    (text.token_id("<|image|>").unwrap(), vec![v.tokens(&p)], vec![v.encode(&p, None)])
                }
                (_, Some(a)) => {
                    let x = &messages[1].audio[0].samples;
                    (text.token_id(crate::chat::LFM3_AUDIO).unwrap(), vec![a.tokens(x.len())], vec![a.encode(x, None)])
                }
                _ => unreachable!(),
            };
            let (ids, firsts) = crate::model::vision::expand_image_tokens(&ids, placeholder, &counts).unwrap();
            let embeds: Vec<(usize, &[f32])> = firsts.iter().zip(&rows).map(|(&f, r)| (f, r.as_slice())).collect();
            let lc = cs.engine.prefill_with(&ids, 0, &embeds).unwrap();
            drop(cs);
            // (GpuWithCpuPrompt is the uniform path's; LFM3 refuses it.)
            let routes = [Backend::Gpu, Backend::GpuWithCpuDecode { cores: cores.clone() }];
            for backend in routes {
                let name = format!("{} on {backend:?}", lm.file_name().unwrap().to_string_lossy());
                let gm = Model::load(lm, &load(backend)).unwrap_or_else(|e| panic!("{name}: {e}"));
                let mut gs = gm.session().unwrap();
                let lg = gs.engine.prefill_with(&ids, 0, &embeds).unwrap();
                let (_, rel) = max_errors(&lg, &lc);
                let (a, b) = (crate::kernels::argmax(&lg), crate::kernels::argmax(&lc));
                let scale = lc.iter().fold(0f32, |m, &x| m.max(x.abs()));
                println!("{name}: {} prompt tokens, last logits {rel:.2e} of max, argmax {a} / CPU {b}", ids.len());
                assert!(rel < 1.5e-1, "{name}: logits off the CPU's by {rel:.2e}");
                assert!(a == b || (lc[b] - lc[a]) / scale < 2e-2, "{name}: argmax {a} against the CPU's {b}");
                drop(gs);
                let mut s = gm.session().unwrap();
                let mut reply = Vec::new();
                let opts = GenerateOptions { thinking: Some(false), temperature: Some(0.0), max_tokens: 16, ..Default::default() };
                s.chat(&messages, &opts, |t| {
                    reply.extend_from_slice(t);
                    true
                })
                .unwrap();
                let reply = String::from_utf8_lossy(&reply).to_string();
                println!("{name}: {reply:?}");
                assert!(!reply.trim().is_empty(), "{name}: no reply");
            }
        }
    }

    /// [`LoadOptions::encoders_on_gpu`]: a CPU model's image and audio rows
    /// come from the GPU encoders (their rows close to the CPU encoders',
    /// Q8_0 mmproj and 8-bit activations), a greedy chat answers, and a GPU
    /// model makes no second set of encoders.
    #[cfg(feature = "vulkan")]
    #[test]
    fn encoders_on_gpu_beside_a_cpu_lm() {
        let (Some(vl), Some(vmm), Some(au), Some(amm), Some(vref), Some(aref)) = (
            host_golden("lfm3-vl/gguf/LFM3-VL-2B-Q4_K_M.gguf"),
            host_golden("lfm3-vl/gguf/mmproj-LFM3-VL-2B-Q8_0.gguf"),
            host_golden("lfm3-audio/gguf/LFM3-Audio-2B-Q4_K_M.gguf"),
            host_golden("lfm3-audio/gguf/mmproj-LFM3-Audio-2B-Q8_0.gguf"),
            golden("lfm3-vl/ref.safetensors"),
            golden("lfm3-audio/asr.safetensors"),
        ) else {
            return;
        };
        let get = |st: &crate::format::safetensors::SafeTensors, name: &str| {
            let v = st.get(name).unwrap();
            let mut out = vec![0f32; v.numel()];
            v.to_f32(&mut out);
            (v.shape.to_vec(), out)
        };
        let vst = crate::format::safetensors::SafeTensors::open(vref).unwrap();
        let ast = crate::format::safetensors::SafeTensors::open(aref).unwrap();
        let (shape, rgb) = get(&vst, "img0.rgb");
        let image = Image::new(shape[1], shape[0], rgb.iter().map(|&x| x as u8).collect()).unwrap();
        let clip = Audio::new(16000, get(&ast, "clip0.samples").1).unwrap();
        let cores: Vec<usize> = crate::sys::affinity::online_cpus().unwrap().into_iter().take(4).collect();
        let cases: [(&PathBuf, &PathBuf, Vec<Message>); 2] = [
            (&vl, &vmm, vec![Message::user_with_images("Describe the image in one sentence.", vec![image.clone()])]),
            (&au, &amm, vec![Message::system("Perform ASR."), Message::user_with_audio("", vec![clip.clone()])]),
        ];
        for (lm, mm, messages) in cases {
            let name = lm.file_name().unwrap().to_string_lossy().to_string();
            let load = |backend, encoders_on_gpu| LoadOptions { backend, context: 1024, mmproj: Some(mm.clone()), encoders_on_gpu, ..Default::default() };
            let m = Model::load(lm, &load(Backend::Cpu { cores: Some(cores.clone()) }, true)).unwrap();
            assert!(m.shared.media_gpu.is_some(), "{name}: no GPU encoders");
            let mut s = m.session().unwrap();
            let media = match (&m.shared.vision, &m.shared.audio) {
                (Some(v), _) => Media::Image(crate::image::patches(&image, &v.geometry).unwrap()),
                _ => Media::Audio(clip.samples.clone()),
            };
            let want = match &media {
                Media::Image(p) => m.shared.vision.as_ref().unwrap().encode(p, None),
                Media::Audio(x) => m.shared.audio.as_ref().unwrap().encode(x, None),
            };
            let got = encode_media(&mut s.engine, &s.shared, &media).unwrap();
            let rel = crate::testutil::rms_rel(&got, &want);
            println!("{name}: GPU encoder rows {rel:.2e} RMS of the CPU's");
            assert!(rel < 0.1, "{name}: GPU encoder rows off the CPU's by {rel:.2e} RMS");
            let mut reply = Vec::new();
            let opts = GenerateOptions { thinking: Some(false), temperature: Some(0.0), max_tokens: 16, ..Default::default() };
            s.chat(&messages, &opts, |t| {
                reply.extend_from_slice(t);
                true
            })
            .unwrap();
            let reply = String::from_utf8_lossy(&reply).to_string();
            println!("{name}: {reply:?}");
            assert!(!reply.trim().is_empty(), "{name}: no reply");
            drop(s);
            drop(m);
            let g = Model::load(lm, &load(Backend::Gpu, true)).unwrap();
            assert!(g.shared.media_gpu.is_none(), "{name}: a GPU model made a second set of encoders");
        }
    }

    /// [`Backend::DspWithCpuDecode`] for Dory2: its logits after a prompt
    /// follow the CPU's at every loop count, decode goes on from there, two
    /// sessions share the weights, and a later turn's prompt is read there.
    /// Phone only (the DSP).
    #[cfg(feature = "hexagon")]
    #[test]
    fn dory2_dsp_prompt_matches_the_cpu() {
        let Some(path) = golden("dory2/Dory2.0-4B-Q4_K_M.gguf") else { return };
        let cores: Vec<usize> = crate::sys::affinity::online_cpus().unwrap().into_iter().rev().take(6).collect();
        let load = |backend| LoadOptions { backend, context: 512, loops: Some(2), ..Default::default() };
        let dm = match Model::load(&path, &load(Backend::DspWithCpuDecode { dir: None, threads: 6, cores: cores.clone() })) {
            Ok(m) => m,
            Err(e) => {
                assert!(!cfg!(target_os = "android"), "{e}");
                assert_eq!(e.kind(), ErrorKind::Unsupported);
                return;
            }
        };
        assert!(dm.summary().contains("CPU decode"), "{}", dm.summary());
        let text = "The ocean covers most of the Earth, and its deepest point is in the Mariana Trench. ".repeat(6);
        let ids = dm.tokenize(&text);
        let more = dm.tokenize(&"Few people have been there, fewer than have walked on the Moon. ".repeat(4));
        assert!(ids.len() > 64 && more.len() >= 32);
        let run = |m: &Model, loops: usize| {
            let mut s = m.session().unwrap();
            s.set_loops(loops).unwrap();
            let mut all = vec![s.eval(&ids, 0).unwrap().to_vec()];
            for (k, &t) in more[..4].iter().enumerate() {
                all.push(s.eval(&[t], ids.len() + k).unwrap().to_vec());
            }
            all.push(s.eval(&more[4..], ids.len() + 4).unwrap().to_vec());
            (all, s.prompt_on_cpu(), s.decode_on_cpu())
        };
        let mut beside = dm.session().unwrap();
        let first = beside.eval(&ids, 0).unwrap().to_vec();
        let on_dsp: Vec<_> = [1, 2, 4].map(|n| run(&dm, n)).into();
        assert!(on_dsp[1].0[0] == first, "two sessions of a model differ");
        drop((beside, dm));
        let cm = Model::load(&path, &load(Backend::Cpu { cores: Some(cores) })).unwrap();
        for (n, (d, prompt, decode)) in [1, 2, 4].into_iter().zip(on_dsp) {
            assert!(!prompt && decode);
            let (c, prompt, decode) = run(&cm, n);
            assert!(prompt && !decode);
            let worst = d.iter().zip(&c).map(|(d, c)| max_errors(d, c).1).fold(0.0, f32::max);
            println!("{n} loops: DSP prompt {worst:.2e} of max from the CPU's");
            assert!(d[0] != c[0], "the prompt did not run on the DSP");
            // fp16 products against 8-bit activations, as the other hand-overs.
            assert!(worst < 1.5e-1, "{n} loops: {worst:.2e}");
        }
    }

    /// [`Session::set_loops`] on Dory2: this session only, an emptied cache,
    /// and the loaded count again in the next session. Then a tool call at
    /// that count: no other engine we use runs the model, so the reference is
    /// the question's own answer.
    #[test]
    fn dory2_sessions_set_loops_and_call_tools() {
        let Some(path) = golden("dory2/Dory2.0-4B-Q4_K_M.gguf") else { return };
        let cores = crate::sys::affinity::online_cpus().unwrap().into_iter().take(4).collect();
        let opts = LoadOptions { backend: Backend::Cpu { cores: Some(cores) }, context: 1024, loops: Some(2), ..Default::default() };
        let model = Model::load(&path, &opts).unwrap();
        let ids = model.tokenize("The capital of France is");
        let mut s = model.session().unwrap();
        let two = s.eval(&ids, 0).unwrap().to_vec();
        s.set_loops(2).unwrap();
        assert_eq!((s.loops(), s.history.len()), (Some(2), ids.len()), "the same count keeps the cache");
        s.set_loops(1).unwrap();
        assert_eq!((s.loops(), s.history.len()), (Some(1), 0));
        let one = s.eval(&ids, 0).unwrap().to_vec();
        assert!(one != two);
        for bad in [0, 5] {
            assert_eq!(s.set_loops(bad).unwrap_err().kind(), ErrorKind::InvalidInput);
        }
        assert_eq!(s.loops(), Some(1));
        // Another session of the model beside it, then the idle one again.
        let mut other = model.session().unwrap();
        assert!(other.loops() == Some(2) && other.eval(&ids, 0).unwrap() == two);
        assert!(s.eval(&ids, 0).unwrap() == one);
        drop(s);
        let mut s = model.session().unwrap();
        assert!(s.loops() == Some(2) && s.eval(&ids, 0).unwrap() == two);

        assert!(model.has_tools());
        let tool = r#"{"name": "get_weather", "description": "The current weather in a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}"#;
        let opts = GenerateOptions {
            tools: vec![Tool::from_json(tool).unwrap()],
            thinking: Some(false),
            temperature: Some(0.0),
            max_tokens: 64,
            ..Default::default()
        };
        let mut text = Vec::new();
        let stats = s
            .chat(&[Message::user("What's the weather in Paris right now?")], &opts, |t| {
                text.extend_from_slice(t);
                true
            })
            .unwrap();
        println!("{:?} {:?}", String::from_utf8_lossy(&text), stats.tool_calls);
        assert_eq!(stats.tool_calls.len(), 1);
        assert_eq!((stats.tool_calls[0].name.as_str(), stats.tool_calls[0].arguments().as_str()), ("get_weather", r#"{"city": "Paris"}"#));
    }

    /// A model without loops has no count to set.
    #[test]
    fn set_loops_refuses_other_models() {
        let Some(path) = stories() else { return };
        let mut s = Model::load(&path, &LoadOptions::default()).unwrap().session().unwrap();
        assert_eq!(s.loops(), None);
        assert_eq!(s.set_loops(1).unwrap_err().kind(), ErrorKind::Unsupported);
    }

    /// T2, T4 and T5 (plans/tool-calling.md): a model's greedy replies with
    /// tools through [`Session::chat`] against llama.cpp's server on the same
    /// file (tools/tool_reply_golden.py): the same finish, the same calls
    /// (names, and arguments as JSON values), the same text (or
    /// transformers', where it and llama.cpp's differ); the call markup never
    /// reaches the emitted text. A case the server could not parse
    /// (`server_error`) has no reference and is skipped.
    fn tool_replies_match_llama_server(gguf: &str, gold: &str) {
        use crate::format::json::Json;
        let (Some(path), Some(gold)) = (optional_golden(gguf), golden(gold)) else { return };
        let cores = (0..std::thread::available_parallelism().map_or(1, |n| n.get())).collect();
        let model = Model::load(&path, &LoadOptions { backend: Backend::Cpu { cores: Some(cores) }, context: 2048, ..Default::default() }).unwrap();
        assert!(model.has_tools());
        let cases = Json::parse(&std::fs::read_to_string(gold).unwrap()).unwrap();
        for c in cases.as_array().unwrap() {
            let name = format!("{gguf}: {}", c.get("name").and_then(Json::as_str).unwrap());
            if c.get("server_error").is_some() {
                println!("{name}: skipped (llama-server could not parse the model's reply)");
                continue;
            }
            let (messages, tools) = crate::chat::tests::tool_case(c);
            let opts = GenerateOptions {
                tools,
                thinking: c.get("thinking").and_then(Json::as_bool),
                hide_think: true,
                temperature: Some(0.0),
                max_tokens: 400,
                ..Default::default()
            };
            let mut s = model.session().unwrap();
            let mut text = Vec::new();
            let stats = s
                .chat(&messages, &opts, |b| {
                    text.extend_from_slice(b);
                    true
                })
                .unwrap();
            let text = String::from_utf8(text).unwrap();
            let want_calls = c.get("tool_calls").and_then(Json::as_array).unwrap();
            let got: Vec<(String, Json)> = stats.tool_calls.iter().map(|k| (k.name.clone(), Json::parse(&k.arguments()).unwrap())).collect();
            let want: Vec<(String, Json)> =
                want_calls.iter().map(|k| (k.get("name").and_then(Json::as_str).unwrap().to_string(), k.get("arguments").unwrap().clone())).collect();
            println!("{name}: {:?}, {got:?}, {text:?}", stats.finish);
            assert_eq!(got, want, "{name}: calls");
            let finish = if want.is_empty() { Finish::EndOfGeneration } else { Finish::ToolCalls };
            assert_eq!(stats.finish, finish, "{name}");
            // Where transformers' greedy text (F32) differs from
            // llama.cpp's (the same quantized file), a near choice the
            // two references make apart, the engine's is one of them.
            let refs: Vec<&str> = ["content", "hf_content"].iter().filter_map(|k| c.get(k).and_then(Json::as_str)).map(str::trim).collect();
            assert!(refs.contains(&text.trim()), "{name}: text {text:?}, the references' {refs:?}");
            assert!(
                !["<tool_call>", "<function=", "{\"name\"", "<|tool_call>", "<|python_tag|>"].iter().any(|m| text.contains(m)),
                "{name}: markup in the text"
            );
        }
    }

    /// T2: LFM3-1.7B Q4_K_M.
    #[test]
    fn lfm3_tool_calls_match_llama_server() {
        tool_replies_match_llama_server("gguf/LFM3-1.7B-Q4_K_M.gguf", "lfm3/tool_replies.json");
    }

    /// T4: Qwen3-1.7B Q8_0.
    #[test]
    fn qwen3_tool_calls_match_llama_server() {
        tool_replies_match_llama_server("gguf/Qwen3-1.7B-Q8_0.gguf", "qwen3-1.7b/tool_replies.json");
    }

    /// T4: Qwen3.5-2B Q8_0.
    #[test]
    fn qwen35_tool_calls_match_llama_server() {
        tool_replies_match_llama_server("gguf/Qwen3.5-2B-q8_0.gguf", "qwen35-2b/tool_replies.json");
    }

    /// T5: Llama 3.2-3B Q8_0 (the 1B writes calls llama-server cannot read:
    /// `{"type": "function", "function": "get_weather", ...}`).
    #[test]
    fn llama32_tool_calls_match_llama_server() {
        tool_replies_match_llama_server("gguf/Llama-3.2-3B-Instruct-Q8_0.gguf", "llama3.2-3b/tool_replies.json");
    }

    /// T5: Gemma 4 E2B Q4_K_M.
    #[test]
    fn gemma4_tool_calls_match_llama_server() {
        tool_replies_match_llama_server("gguf/gemma-4-E2B-it-Q4_K_M.gguf", "gemma4/tool_replies.json");
    }

    /// A conversation that fills its context ends cleanly (`eval/live.py`'s
    /// CONTEXT_ROOM): no error, later pushes do nothing, and `finish` closes
    /// every turn that opened. A small context reaches it on q1.
    #[test]
    fn duplex_session_ends_at_its_context() {
        let (Some(lm), Some(mm), Some(side)) = (
            host_golden("lfm3-duplex/gguf/LFM3-Duplex-2B-F32.gguf"),
            host_golden("lfm3-duplex/gguf/mmproj-LFM3-Duplex-F32.gguf"),
            host_golden("lfm3-duplex/gguf/duplex.json"),
        ) else {
            return;
        };
        let Some(wav) = golden("lfm3-duplex/clips/q1.wav") else { return };
        let context = 400;
        let model = Model::load(&lm, &LoadOptions { mmproj: Some(mm), context, ..Default::default() }).unwrap();
        let mut s = DuplexSession::open(&model, &side, &DuplexOptions { speech_top_k: Some(1), ..Default::default() }).unwrap();
        let x = crate::testutil::wav16(&wav);
        let mut events = Vec::new();
        for chunk in x.chunks(1_280) {
            events.extend(s.push(chunk).expect("the context's end is not an error"));
            if s.is_full() {
                break;
            }
        }
        assert!(s.is_full(), "q1 fills a {context}-position context");
        let frame = s.frame();
        assert!(s.push(&x[..1_280]).unwrap().is_empty(), "a full session takes nothing more");
        assert_eq!(s.frame(), frame);
        events.extend(s.finish().unwrap());
        let starts = events.iter().filter(|e| matches!(e, DuplexEvent::TurnStart { .. })).count();
        let ends = events.iter().filter(|e| matches!(e, DuplexEvent::TurnEnd { .. })).count();
        assert!(starts > 0, "q1's answer opened before the end");
        assert_eq!(starts, ends, "every turn closed");
        // The room left: no step ran past `context - CONTEXT_ROOM` by more than one step's rows.
        assert_eq!(s.context(), context);
        assert!(s.positions() <= context - lfm3_duplex::CONTEXT_ROOM + 16, "{} positions", s.positions());
        eprintln!("duplex at its context: {frame} frames, {} positions of {context}, {starts} turn(s)", s.positions());
    }

    /// The API's duplex conversation against the reference's greedy run, with
    /// the reference's own MaskGIT orders fed in (their pass partition is the
    /// RNG's only reach): the sidecar's prompt, the streaming ear, the head
    /// and the engine through the public surface, then every turn's frames,
    /// its text and its audio.
    #[test]
    fn duplex_session_matches_the_reference() {
        let (Some(lm), Some(mm), Some(side)) = (
            host_golden("lfm3-duplex/gguf/LFM3-Duplex-2B-F32.gguf"),
            host_golden("lfm3-duplex/gguf/mmproj-LFM3-Duplex-F32.gguf"),
            host_golden("lfm3-duplex/gguf/duplex.json"),
        ) else {
            return;
        };
        let clip = "q1";
        let (Some(gold), Some(wav)) = (golden(&format!("lfm3-duplex/greedy/{clip}.safetensors")), golden(&format!("lfm3-duplex/clips/{clip}.wav"))) else {
            return;
        };
        let st = crate::format::safetensors::SafeTensors::open(&gold).unwrap();
        let get = |name: &str| {
            let v = st.get(name).unwrap_or_else(|| panic!("the golden has no {name}"));
            let mut out = vec![0f32; v.numel()];
            v.to_f32(&mut out);
            out
        };
        let model = Model::load(&lm, &LoadOptions { mmproj: Some(mm), context: 4096, ..Default::default() }).unwrap();
        let mut s = DuplexSession::open(&model, &side, &DuplexOptions { seed: Some(0), speech_top_k: Some(1), ..Default::default() }).unwrap();
        // The reference's orders, one per drawn frame.
        let flat = get("frame.order");
        let orders: Vec<Vec<usize>> = flat.chunks_exact(12).filter(|o| o[0] >= 0.0).map(|o| o.iter().map(|&v| v as usize).collect()).collect();
        s.engine.force_orders(orders);

        let x = crate::testutil::wav16(&wav);
        let mut events = Vec::new();
        for chunk in x.chunks(1_280 * 10) {
            events.extend(s.push(chunk).unwrap());
        }
        events.extend(s.finish().unwrap());

        let (mut starts, mut ends, mut text, mut audio) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for e in &events {
            match e {
                DuplexEvent::TurnStart { frame, backchannel } => {
                    assert!(!backchannel, "the champion head fires no murmur on this clip");
                    starts.push(*frame);
                }
                DuplexEvent::TurnEnd { end, backchannel, .. } => {
                    assert!(!backchannel);
                    ends.push(*end);
                }
                DuplexEvent::Text(t) => text.push(*t),
                DuplexEvent::Audio(a) => audio.extend_from_slice(a),
                DuplexEvent::Listening(_) => {}
            }
        }
        let (want_k, want_ended, want_text, want_audio) = (get("frame.k"), get("frame.ended"), get("text.token"), get("codec.audio"));
        let want_text: Vec<u32> = want_text.iter().map(|&v| v as u32).collect();
        assert_eq!(text, want_text, "the reply's tokens");
        let stop = want_k.iter().zip(&want_ended).find(|(_, e)| **e != 0.0).map(|(k, _)| *k as usize);
        assert_eq!(starts, vec![want_k[0] as usize], "the turn opens on the first frame");
        assert_eq!(ends, vec![stop], "no stop frame: the audio closes the turn, as the reference's log has it");
        assert_eq!(audio.len(), want_audio.len(), "{} samples, the reference's {}", audio.len(), want_audio.len());
        let (_, rel) = max_errors(&audio, &want_audio);
        assert!(rel < 1e-5, "the audio is off by {rel:.2e}");
        // The listening chain through the API, against the reference's own
        // log: every p_start and p_bc, every start and murmur.
        let Some(json) = golden(&format!("lfm3-duplex/greedy/{clip}.json")) else { return };
        let j = crate::format::json::Json::parse(&std::fs::read_to_string(json).unwrap()).unwrap();
        let refs = j.get("listening").and_then(crate::format::json::Json::as_array).unwrap();
        let listens: Vec<&Listening> = events.iter().filter_map(|e| if let DuplexEvent::Listening(l) = e { Some(l) } else { None }).collect();
        assert_eq!(listens.len(), refs.len(), "listening steps");
        let mut worst = 0f32;
        for (l, r) in listens.iter().zip(refs) {
            let p = |key: &str| r.get(key).and_then(crate::format::json::Json::as_f64).unwrap_or(f64::NAN) as f32;
            worst = worst.max((l.p_start - p("p_start")).abs()).max((l.p_bc - p("p_bc")).abs());
            assert_eq!(l.started, r.get("started").and_then(crate::format::json::Json::as_bool).unwrap_or(false), "a start");
            assert_eq!(l.backchannel, r.get("backchannel").and_then(crate::format::json::Json::as_bool).unwrap_or(false), "a murmur");
        }
        assert!(worst < 1e-4, "the readings are off by {worst:.2e}");
        assert!(!s.is_closed(), "the reference's run ends with the audio, not with the turn");
        eprintln!(
            "api duplex {clip}: {} turns, {} text tokens, {:.2} s of audio to {rel:.1e}, {} listening steps to {worst:.1e}",
            starts.len(),
            text.len(),
            audio.len() as f32 / 24_000.0,
            listens.len()
        );
    }
}
