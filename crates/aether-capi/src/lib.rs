//! A C ABI for the engine, so other languages can load a model and stream
//! generated text (the Android app calls it through a small JNI shim).
//! The header is `crates/aether-capi/include/aether.h`.
//!
//! Rules every function here follows, because C cannot see Rust's:
//!
//! - **Opaque handle**: C gets a pointer to an `AetherSession` it cannot look
//!   inside; it must hand it back to `aether_close` exactly once.
//! - **Error codes, not panics**: a Rust panic unwinding into C is undefined
//!   behaviour, so every entry point runs its body under `catch_unwind` and
//!   turns a panic into `AETHER_ERR_PANIC`. The message of the last error on
//!   this thread is available from `aether_last_error`.
//! - **Borrowed strings**: C strings passed in must be NUL-terminated UTF-8
//!   and are only read during the call.

use aether::{
    Audio, Backend, DuplexEvent, DuplexOptions, DuplexSession, Error, ErrorKind, Finish, Format, GenerateOptions, KvCache, LoadOptions, Message, Model,
    Penalties, Role, Session, SpeakOptions, SpeechEvent, Stats, Synthesizer, SynthesizerOptions, Tool, TranscribeOptions, Transcriber,
};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

pub const AETHER_OK: c_int = 0;
pub const AETHER_ERR_ARGUMENT: c_int = 1;
pub const AETHER_ERR_LOAD: c_int = 2;
pub const AETHER_ERR_PANIC: c_int = 3;
pub const AETHER_ERR_BACKEND: c_int = 4;
pub const AETHER_ERR_UNSUPPORTED: c_int = 5;
pub const AETHER_ERR_CONTEXT: c_int = 6;

pub const AETHER_ROLE_SYSTEM: c_int = 0;
pub const AETHER_ROLE_USER: c_int = 1;
pub const AETHER_ROLE_ASSISTANT: c_int = 2;

pub const AETHER_FINISH_LENGTH: c_int = 0;
pub const AETHER_FINISH_EOG: c_int = 1;
pub const AETHER_FINISH_STOP: c_int = 2;
pub const AETHER_FINISH_CANCELLED: c_int = 3;
pub const AETHER_FINISH_TOOL_CALLS: c_int = 4;

pub const AETHER_KV_F32: c_int = 0;
pub const AETHER_KV_F16: c_int = 1;
pub const AETHER_KV_Q8_0: c_int = 2;

/// What C holds: a session of the Rust API ([`aether::Session`]) and the
/// prompt lookup settings (`aether_set_lookup`; draft length 0 = off).
pub struct AetherSession {
    session: Session,
    lookup_k: usize,
    lookup_ngram: usize,
    /// `aether_set_draft`: the draft length (0 = off; a call's options override it).
    draft_k: usize,
    /// `aether_set_hide_think`: keep a reasoning span out of the callback.
    hide_think: bool,
    /// `aether_set_thinking`: the template's reasoning switch; -1 = the family's default.
    thinking: c_int,
    /// `aether_set_sampling`: top-k (None: as the call's top-p says), min-p
    /// and the repetition penalty (off by default).
    top_k: Option<usize>,
    min_p: f32,
    penalties: Penalties,
    /// What the last `aether_generate` or `aether_chat` did (`aether_last_stats`).
    last: Stats,
    /// The JSON answer of the last `aether_decide`, owned until the next one.
    decision: CString,
    /// The reply of the last `aether_chat_json` (an OpenAI assistant
    /// message), owned until the next one.
    reply: CString,
}

/// Timings of one `aether_generate` call (milliseconds).
#[repr(C)]
#[derive(Default)]
pub struct AetherStats {
    pub prefill_tokens: u32,
    pub prefill_ms: f64,
    pub decode_tokens: u32,
    pub decode_ms: f64,
}

/// One message of a conversation for `aether_chat`: `role` is one of
/// `AETHER_ROLE_*`, `content` NUL-terminated UTF-8.
#[repr(C)]
pub struct AetherMessage {
    pub role: c_int,
    pub content: *const c_char,
}

/// The full stats of one `aether_chat` or `aether_generate` call. `size`
/// comes first and the caller sets it to the size of the struct it was
/// compiled with, so fields can be added at the end without breaking old
/// callers: only the first `size` bytes are written.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct AetherStatsV2 {
    pub size: usize,
    pub prefill_tokens: u32,
    pub prefill_ms: f64,
    pub decode_tokens: u32,
    pub decode_ms: f64,
    /// Prompt tokens taken from the KV cache of the call before, not run again.
    pub reused_tokens: u32,
    /// Tokens of the reply (an end-of-generation token not counted).
    pub reply_tokens: u32,
    /// Why the reply ended: one of `AETHER_FINISH_*`.
    pub finish: c_int,
    /// Sampling the call dropped (`AETHER_DROPPED_*` bits): min-p and the
    /// penalties with prompt lookup.
    pub dropped: u32,
    /// Speculative decoding counts: checking passes, tokens proposed, and
    /// how many the target accepted (prompt lookup or a draft model).
    pub draft_passes: u32,
    pub drafted: u32,
    pub accepted: u32,
}

pub const AETHER_DROPPED_MIN_P: u32 = 1;
pub const AETHER_DROPPED_PENALTIES: u32 = 2;

/// Everything one call samples with ([`aether_chat_opts`]): nothing is kept
/// in the session. Fields are only ever added at the end; `size` says how
/// many bytes the caller's struct has, and the fields past it take
/// [`aether_options_default`]'s values.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AetherOptions {
    pub size: usize,
    pub max_tokens: u32,
    /// 0: from the clock.
    pub seed: u64,
    /// Negative: the model family's (top-p negative: its top-k too).
    pub temperature: f32,
    pub top_p: f32,
    /// -1: as `top_p` says (the family's with a negative `top_p`, else off); 0 off.
    pub top_k: c_int,
    /// 0 off.
    pub min_p: f32,
    /// llama.cpp's repetition penalty over the last `repeat_last_n` tokens; 1 off.
    pub repeat_penalty: f32,
    pub repeat_last_n: u32,
    /// Prompt lookup: draft tokens per step (0 off) and the n-gram matched.
    pub lookup: u32,
    pub lookup_ngram: u32,
    /// The template's reasoning switch: -1 the family's default, 0 off, 1 on.
    pub thinking: c_int,
    /// Non-zero: a reasoning span is kept out of `on_text`.
    pub hide_think: c_int,
    /// Draft tokens a pass with a loaded draft model (0, the default, is off).
    pub draft_k: u32,
}

impl Default for AetherOptions {
    fn default() -> AetherOptions {
        AetherOptions {
            size: size_of::<AetherOptions>(),
            max_tokens: 256,
            seed: 0,
            temperature: -1.0,
            top_p: -1.0,
            top_k: -1,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            lookup: 0,
            lookup_ngram: 2,
            thinking: -1,
            hide_think: 0,
            draft_k: 0,
        }
    }
}

/// Reports reading the prompt: `done` of `total` new tokens (the tokens
/// the cache already held not counted). Return non-zero to continue, 0 to
/// stop (the call then finishes with `AETHER_FINISH_CANCELLED`).
pub type AetherProgressCallback = extern "C" fn(done: usize, total: usize, user: *mut c_void) -> c_int;

/// The caller's options, its missing tail from the defaults, as the Rust
/// API's (`Err`: an `AETHER_ERR_*`).
///
/// # Safety
/// `o` null or pointing to at least `o.size` readable bytes.
unsafe fn options_arg(o: *const AetherOptions) -> Result<GenerateOptions, c_int> {
    if o.is_null() {
        set_error("options is null");
        return Err(AETHER_ERR_ARGUMENT);
    }
    // SAFETY: the size field is readable (caller's contract).
    let size = unsafe { o.cast::<usize>().read_unaligned() };
    if size < size_of::<usize>() {
        set_error(format!("options.size is {size}; set it to sizeof(AetherOptions)"));
        return Err(AETHER_ERR_ARGUMENT);
    }
    let mut v = AetherOptions::default();
    let n = size.min(size_of::<AetherOptions>());
    // SAFETY: `n` <= both sizes; `o` holds `size` >= `n` readable bytes.
    unsafe { std::ptr::copy_nonoverlapping(o.cast::<u8>(), (&mut v as *mut AetherOptions).cast::<u8>(), n) };
    if v.top_k < -1 || !(0.0..=1.0).contains(&v.min_p) || !(v.repeat_penalty.is_finite() && v.repeat_penalty > 0.0) || v.lookup_ngram == 0 {
        set_error(format!(
            "bad options: top_k {} (>= -1), min_p {} (0..=1), repeat_penalty {} (> 0), lookup_ngram {} (>= 1)",
            v.top_k, v.min_p, v.repeat_penalty, v.lookup_ngram
        ));
        return Err(AETHER_ERR_ARGUMENT);
    }
    let family = |x: f32| (x >= 0.0).then_some(x);
    Ok(GenerateOptions {
        temperature: family(v.temperature),
        top_p: family(v.top_p),
        top_k: usize::try_from(v.top_k).ok().or(family(v.top_p).map(|_| 0)),
        min_p: v.min_p,
        penalties: Penalties { last_n: v.repeat_last_n as usize, repeat: v.repeat_penalty, ..Penalties::default() },
        seed: v.seed,
        max_tokens: v.max_tokens as usize,
        lookup: v.lookup as usize,
        ngram: v.lookup_ngram as usize,
        draft_k: v.draft_k as usize,
        hide_think: v.hide_think != 0,
        thinking: match v.thinking {
            -1 => None,
            0 => Some(false),
            _ => Some(true),
        },
        ..Default::default()
    })
}

/// Fills `out` with the defaults: 256 tokens, the clock's seed, the
/// family's sampling, no min-p, penalty or lookup (n-gram 2), the family's
/// reasoning switch, reasoning shown.
///
/// # Safety
/// `out` null or writable for `sizeof(AetherOptions)` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_options_default(out: *mut AetherOptions) {
    if !out.is_null() {
        // SAFETY: writable (caller's contract).
        unsafe { out.write(AetherOptions::default()) };
    }
}

impl AetherStatsV2 {
    fn of(st: &Stats) -> AetherStatsV2 {
        AetherStatsV2 {
            size: size_of::<AetherStatsV2>(),
            prefill_tokens: st.prefill_tokens as u32,
            prefill_ms: st.prefill.as_secs_f64() * 1e3,
            decode_tokens: st.decode_tokens as u32,
            decode_ms: st.decode.as_secs_f64() * 1e3,
            reused_tokens: st.reused_tokens as u32,
            reply_tokens: st.reply_tokens as u32,
            finish: match st.finish {
                Finish::Length => AETHER_FINISH_LENGTH,
                Finish::EndOfGeneration => AETHER_FINISH_EOG,
                Finish::StopString => AETHER_FINISH_STOP,
                Finish::Stopped => AETHER_FINISH_CANCELLED,
                Finish::ToolCalls => AETHER_FINISH_TOOL_CALLS,
                // A later reason: the closest old one.
                _ => AETHER_FINISH_LENGTH,
            },
            dropped: u32::from(st.dropped.min_p) * AETHER_DROPPED_MIN_P + u32::from(st.dropped.penalties) * AETHER_DROPPED_PENALTIES,
            draft_passes: st.speculative.map_or(0, |x| x.passes as u32),
            drafted: st.speculative.map_or(0, |x| x.drafted as u32),
            accepted: st.speculative.map_or(0, |x| x.accepted as u32),
        }
    }
}

/// Writes `st` to `out` (null: nothing), as many bytes as `out.size` says.
///
/// # Safety
/// `out` must be null or point to at least `out.size` writable bytes whose
/// first field is the `size`.
unsafe fn write_stats(st: &Stats, out: *mut AetherStatsV2) -> c_int {
    if out.is_null() {
        return AETHER_OK;
    }
    // SAFETY: non-null; the size field is readable (caller's contract).
    let size = unsafe { out.cast::<usize>().read_unaligned() };
    if size < size_of::<usize>() {
        set_error(format!("stats.size is {size}; set it to sizeof(AetherStatsV2)"));
        return AETHER_ERR_ARGUMENT;
    }
    let n = size.min(size_of::<AetherStatsV2>());
    let full = AetherStatsV2 { size: n, ..AetherStatsV2::of(st) };
    // SAFETY: `n` <= both sizes; `out` holds `size` >= `n` writable bytes.
    unsafe { std::ptr::copy_nonoverlapping((&full as *const AetherStatsV2).cast::<u8>(), out.cast::<u8>(), n) };
    AETHER_OK
}

/// The options of `aether_generate` / `aether_chat`: the session's settings
/// plus the call's sampling. A negative `temperature` or `top_p` takes the
/// model family's (with a negative `top_p`, its top-k too); otherwise top-k
/// is off. `aether_set_sampling`'s top-k, min-p and penalty apply either way.
fn options(s: &AetherSession, temperature: f32, top_p: f32, max_tokens: u32, seed: u64) -> GenerateOptions {
    let family = |v: f32| (v >= 0.0 || v.is_nan()).then_some(v);
    GenerateOptions {
        temperature: family(temperature),
        top_p: family(top_p),
        top_k: s.top_k.or(family(top_p).map(|_| 0)),
        min_p: s.min_p,
        penalties: s.penalties,
        seed: seed.max(1),
        max_tokens: max_tokens as usize,
        lookup: s.lookup_k,
        ngram: s.lookup_ngram,
        draft_k: s.draft_k,
        hide_think: s.hide_think,
        thinking: match s.thinking {
            -1 => None,
            0 => Some(false),
            _ => Some(true),
        },
        ..Default::default()
    }
}

/// Message `i`'s role and text.
///
/// # Safety
/// `content` null or NUL-terminated.
unsafe fn message_arg(i: usize, role: c_int, content: *const c_char) -> Result<(Role, String), c_int> {
    let role = match role {
        AETHER_ROLE_SYSTEM => Role::System,
        AETHER_ROLE_USER => Role::User,
        AETHER_ROLE_ASSISTANT => Role::Assistant,
        r => {
            set_error(format!("message {i}: role {r} is not an AETHER_ROLE_*"));
            return Err(AETHER_ERR_ARGUMENT);
        }
    };
    // SAFETY: caller's contract.
    let content = unsafe { str_arg(content, &format!("message {i}'s content")) }?;
    Ok((role, content.to_string()))
}

/// The conversation C passes to `aether_chat`, as the Rust API's messages.
///
/// # Safety
/// `msgs` must be null (with `n` = 0) or point to `n` messages whose
/// `content` strings are NUL-terminated.
unsafe fn messages_arg(msgs: *const AetherMessage, n: usize) -> Result<Vec<Message>, c_int> {
    if n == 0 {
        set_error("a chat needs at least one message");
        return Err(AETHER_ERR_ARGUMENT);
    }
    if msgs.is_null() {
        set_error("messages is null");
        return Err(AETHER_ERR_ARGUMENT);
    }
    // SAFETY: `n` readable messages (caller's contract).
    let msgs = unsafe { std::slice::from_raw_parts(msgs, n) };
    msgs.iter()
        .enumerate()
        .map(|(i, m)| {
            // SAFETY: caller's contract.
            let (role, content) = unsafe { message_arg(i, m.role, m.content) }?;
            Ok(Message::new(role, content))
        })
        .collect()
}

/// Receives each piece of generated text: `len` bytes of UTF-8 (a piece can
/// end in the middle of a multi-byte character; the next piece completes
/// it). Return non-zero to continue, 0 to stop generating.
pub type AetherTokenCallback = extern "C" fn(bytes: *const u8, len: usize, user: *mut c_void) -> c_int;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
    static LAST_CODE: std::cell::Cell<c_int> = const { std::cell::Cell::new(AETHER_OK) };
}

fn set_error(msg: impl Into<Vec<u8>>) {
    let msg = CString::new(msg).unwrap_or_else(|_| CString::new("error message contained NUL").unwrap());
    LAST_ERROR.with(|e| *e.borrow_mut() = msg);
}

/// Records `e` as the last error and returns its code: bad arguments are
/// `AETHER_ERR_ARGUMENT`, a device failure while running
/// `AETHER_ERR_BACKEND`, what this build, this phone or this backend
/// cannot do (no `vulkan` feature, no DSP, a model without a GPU path)
/// `AETHER_ERR_UNSUPPORTED`, and anything else (a file, a format)
/// `AETHER_ERR_LOAD`.
fn error_code(e: &Error) -> c_int {
    set_error(e.message());
    match e.kind() {
        ErrorKind::InvalidInput => AETHER_ERR_ARGUMENT,
        ErrorKind::Backend => AETHER_ERR_BACKEND,
        ErrorKind::Unsupported => AETHER_ERR_UNSUPPORTED,
        _ => AETHER_ERR_LOAD,
    }
}

/// Runs `body`, converting a panic into `AETHER_ERR_PANIC`.
/// A failure's code is kept for `aether_last_error_code`.
fn guard(body: impl FnOnce() -> c_int) -> c_int {
    let code = match catch_unwind(AssertUnwindSafe(body)) {
        Ok(code) => code,
        Err(p) => {
            let msg = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "panic".into());
            set_error(format!("internal error: {msg}"));
            AETHER_ERR_PANIC
        }
    };
    if code != AETHER_OK {
        LAST_CODE.with(|c| c.set(code));
    }
    code
}

/// # Safety
/// `s` must be null or a valid NUL-terminated string.
unsafe fn str_arg<'a>(s: *const c_char, what: &str) -> Result<&'a str, c_int> {
    if s.is_null() {
        set_error(format!("{what} is null"));
        return Err(AETHER_ERR_ARGUMENT);
    }
    // SAFETY: non-null and NUL-terminated per the caller's contract.
    unsafe { CStr::from_ptr(s) }.to_str().map_err(|_| {
        set_error(format!("{what} is not UTF-8"));
        AETHER_ERR_ARGUMENT
    })
}

/// # Safety
/// `session` must be null or a live handle from an `aether_open*` call that
/// no other thread is using.
unsafe fn session_arg<'a>(session: *mut AetherSession) -> Result<&'a mut AetherSession, c_int> {
    if session.is_null() {
        set_error("session is null");
        return Err(AETHER_ERR_ARGUMENT);
    }
    // SAFETY: caller's contract.
    Ok(unsafe { &mut *session })
}

/// `buf`/`cap` as a writable slice, checking it is long enough for `need`.
///
/// # Safety
/// `buf` must be null or point to `cap` writable elements.
unsafe fn out_slice<'a, T>(buf: *mut T, cap: usize, need: usize, what: &str) -> Result<&'a mut [T], c_int> {
    if cap < need {
        set_error(format!("{what} holds {cap}, {need} are needed"));
        return Err(AETHER_ERR_ARGUMENT);
    }
    if need == 0 {
        return Ok(&mut []);
    }
    if buf.is_null() {
        set_error(format!("{what} is null"));
        return Err(AETHER_ERR_ARGUMENT);
    }
    // SAFETY: non-null, `cap` >= `need` writable elements (caller's contract).
    Ok(unsafe { std::slice::from_raw_parts_mut(buf, need) })
}

/// Message describing the last error on this thread ("" if none). Valid
/// until the next aether call on this thread.
#[unsafe(no_mangle)]
pub extern "C" fn aether_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// The code (an `AETHER_ERR_*`) of the last failed call on this thread, the
/// one `aether_last_error` describes; `AETHER_OK` if none failed yet. For
/// layers that keep only "it failed" (a JNI bridge throwing an exception).
#[unsafe(no_mangle)]
pub extern "C" fn aether_last_error_code() -> c_int {
    LAST_CODE.with(|c| c.get())
}

/// The library's version ("0.1.0"), a static string.
#[unsafe(no_mangle)]
pub extern "C" fn aether_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// `cores` of `aether_open`/`aether_open_gpu`: null or "" is None.
///
/// # Safety
/// `cores`, if non-null, is a NUL-terminated string.
unsafe fn cores_arg(cores: *const c_char) -> Result<Option<Vec<usize>>, c_int> {
    if cores.is_null() {
        return Ok(None);
    }
    // SAFETY: caller's contract.
    match unsafe { str_arg(cores, "cores") }? {
        "" => Ok(None),
        c => aether::parse_cpu_list(c).map(Some).map_err(|e| {
            set_error(e);
            AETHER_ERR_ARGUMENT
        }),
    }
}

/// Loads `path` on `backend` (with a fallback to try when the first is
/// unsupported) and stores the handle in `*out`.
///
/// # Safety
/// `path` must be null or NUL-terminated; `out` null or writable.
unsafe fn open(path: *const c_char, out: *mut *mut AetherSession, max_seq: u32, backend: Backend, fallback: Option<Backend>) -> c_int {
    // SAFETY: caller's contract.
    unsafe { open_with(path, out, max_seq, backend, fallback, None, LoadOptions::default().kv_cache, None) }
}

/// [`open`] with a vision encoder: (mmproj path, image token cap).
///
/// # Safety
/// As [`open`].
#[allow(clippy::too_many_arguments)]
unsafe fn open_with(
    path: *const c_char,
    out: *mut *mut AetherSession,
    max_seq: u32,
    backend: Backend,
    fallback: Option<Backend>,
    vision: Option<(PathBuf, usize, bool)>,
    kv_cache: KvCache,
    draft: Option<PathBuf>,
) -> c_int {
    // SAFETY: caller's contract.
    unsafe { open_experts(path, out, max_seq, backend, fallback, vision, kv_cache, draft, None, None, None, None) }
}

/// [`open_with`] with [`LoadOptions::expert_cache`], `expert_pack`, `expert_predictor` and `loops`.
#[allow(clippy::too_many_arguments)]
unsafe fn open_experts(
    path: *const c_char,
    out: *mut *mut AetherSession,
    max_seq: u32,
    backend: Backend,
    fallback: Option<Backend>,
    vision: Option<(PathBuf, usize, bool)>,
    kv_cache: KvCache,
    draft: Option<PathBuf>,
    expert_cache: Option<usize>,
    expert_pack: Option<PathBuf>,
    expert_predictor: Option<PathBuf>,
    loops: Option<usize>,
) -> c_int {
    if out.is_null() {
        set_error("out is null");
        return AETHER_ERR_ARGUMENT;
    }
    // SAFETY: caller's contract.
    let path = match unsafe { str_arg(path, "path") } {
        Ok(p) => p,
        Err(code) => return code,
    };
    let (mmproj, image_max_tokens, encoders_on_gpu) = match vision {
        Some((p, n, g)) => (Some(p), n, g),
        None => (None, LoadOptions::default().image_max_tokens, false),
    };
    let load = |backend| {
        Model::load(
            path,
            &LoadOptions {
                backend,
                context: max_seq as usize,
                mmproj: mmproj.clone(),
                image_max_tokens,
                encoders_on_gpu,
                kv_cache,
                draft: draft.clone(),
                expert_cache,
                expert_pack: expert_pack.clone(),
                expert_predictor: expert_predictor.clone(),
                loops,
                ..Default::default()
            },
        )
    };
    let mut model = load(backend);
    if let (Err(e), Some(b)) = (&model, fallback)
        && e.kind() == ErrorKind::Unsupported
    {
        model = load(b);
    }
    match model {
        Ok(m) => {
            let session = match m.session() {
                Ok(s) => s,
                Err(e) => return error_code(&e),
            };
            let s = AetherSession {
                session,
                lookup_k: 0,
                lookup_ngram: 2,
                draft_k: 0,
                hide_think: false,
                thinking: -1,
                top_k: None,
                min_p: 0.0,
                penalties: Penalties::default(),
                last: Stats::default(),
                decision: CString::default(),
                reply: CString::default(),
            };
            // SAFETY: `out` is non-null and writable (caller's contract).
            unsafe { *out = Box::into_raw(Box::new(s)) };
            AETHER_OK
        }
        Err(e) => error_code(&e),
    }
}

/// Loads a model (`.gguf`, Hugging Face directory, or llama2.c `.bin`).
/// `cores`: CPU list such as "2-7" (one thread per core), or null/"" for one
/// unpinned thread. `max_seq`: longest conversation in tokens (sizes the KV
/// cache). On success stores the handle in `*out`.
///
/// # Safety
/// `path` and `cores` (if non-null) must be NUL-terminated strings; `out`
/// must point to writable memory for one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open(path: *const c_char, cores: *const c_char, max_seq: u32, out: *mut *mut AetherSession) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let cores = match unsafe { cores_arg(cores) } {
            Ok(c) => c,
            Err(code) => return code,
        };
        // SAFETY: caller's contract.
        unsafe { open(path, out, max_seq, Backend::Cpu { cores }, None) }
    })
}

/// [`aether_open`] with a vision encoder (`mmproj`, llama.cpp's mmproj GGUF)
/// for [`aether_decide_images`] (Intern-Decision) or [`aether_chat_vision`]
/// (LFM3-VL). `image_max_tokens`: the most tokens one
/// image becomes (0: the default, 256). On the CPU; [`aether_open_media_gpu`]
/// and [`aether_open_media_dsp`] open LFM3-VL and LFM3-Audio on the others.
///
/// # Safety
/// `path`, `mmproj` and `cores` (if non-null) must be NUL-terminated
/// strings; `out` must point to writable memory for one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open_vision(
    path: *const c_char,
    mmproj: *const c_char,
    cores: *const c_char,
    max_seq: u32,
    image_max_tokens: u32,
    out: *mut *mut AetherSession,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (cores, mmproj) = match unsafe { (cores_arg(cores), str_arg(mmproj, "mmproj")) } {
            (Ok(c), Ok(m)) => (c, m),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        let n = if image_max_tokens == 0 { LoadOptions::default().image_max_tokens } else { image_max_tokens as usize };
        // SAFETY: caller's contract.
        unsafe { open_with(path, out, max_seq, Backend::Cpu { cores }, None, Some((PathBuf::from(mmproj), n, false)), LoadOptions::default().kv_cache, None) }
    })
}

/// [`aether_open`] with LFM3-Audio's audio mmproj (`mmproj`, e.g.
/// `mmproj-LFM3-Audio-2B-Q8_0.gguf`): its chats take audio
/// ([`aether_chat_audio`]) and [`aether_transcriber_from_session`]
/// transcribes on its weights. On the CPU; [`aether_open_media_gpu`] and
/// [`aether_open_media_dsp`] for the others.
///
/// # Safety
/// As [`aether_open_vision`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open_audio(
    path: *const c_char,
    mmproj: *const c_char,
    cores: *const c_char,
    max_seq: u32,
    out: *mut *mut AetherSession,
) -> c_int {
    // SAFETY: caller's contract.
    unsafe { aether_open_vision(path, mmproj, cores, max_seq, 0, out) }
}

/// [`aether_open_vision`] / [`aether_open_audio`] on the GPU, for LFM3-VL
/// and LFM3-Audio (`mmproj` says which): the LM's prompt runs on the GPU
/// with the images' or clips' rows in it, and so do LFM3-VL's vision encoder
/// and LFM3-Audio's audio encoder (where the GPU has int8 dot products;
/// else they run on the CPU). `cores` null or "": decode on the GPU too;
/// given: decode on a CPU copy of the model on those cores (as
/// [`aether_open_gpu_cpu_decode`], twice the weights in memory).
/// `image_max_tokens` as in [`aether_open_vision`]. Fails with
/// `AETHER_ERR_UNSUPPORTED` without the `vulkan` feature or a usable GPU.
///
/// # Safety
/// As [`aether_open_vision`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open_media_gpu(
    path: *const c_char,
    mmproj: *const c_char,
    cores: *const c_char,
    max_seq: u32,
    image_max_tokens: u32,
    out: *mut *mut AetherSession,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (mmproj, cores) = match unsafe { (str_arg(mmproj, "mmproj"), cores_arg(cores)) } {
            (Ok(m), Ok(c)) => (m, c),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        let backend = match cores {
            Some(cores) if !cores.is_empty() => Backend::GpuWithCpuDecode { cores },
            _ => Backend::Gpu,
        };
        let n = if image_max_tokens == 0 { LoadOptions::default().image_max_tokens } else { image_max_tokens as usize };
        // SAFETY: caller's contract.
        unsafe { open_with(path, out, max_seq, backend, None, Some((PathBuf::from(mmproj), n, false)), LoadOptions::default().kv_cache, None) }
    })
}

/// [`aether_open_vision`] / [`aether_open_audio`] on the Hexagon DSP, for
/// LFM3-VL and LFM3-Audio: the LM's prompt and decode run on the DSP (as
/// [`aether_open_dsp`], `dir` the same), the encoders on the CPU's cores.
/// Fails with `AETHER_ERR_UNSUPPORTED` without the `hexagon` feature or the DSP.
///
/// # Safety
/// `path`, `mmproj` and `dir` must be NUL-terminated strings; `out` as in
/// `aether_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open_media_dsp(
    path: *const c_char,
    mmproj: *const c_char,
    dir: *const c_char,
    max_seq: u32,
    image_max_tokens: u32,
    out: *mut *mut AetherSession,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (mmproj, dir) = match unsafe { (str_arg(mmproj, "mmproj"), str_arg(dir, "dir")) } {
            (Ok(m), Ok(d)) => (m, PathBuf::from(d)),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        let n = if image_max_tokens == 0 { LoadOptions::default().image_max_tokens } else { image_max_tokens as usize };
        // SAFETY: caller's contract.
        unsafe {
            open_with(
                path,
                out,
                max_seq,
                Backend::Dsp { dir: Some(dir), threads: 6 },
                None,
                Some((PathBuf::from(mmproj), n, false)),
                LoadOptions::default().kv_cache,
                None,
            )
        }
    })
}

/// [`aether_open_vision`] / [`aether_open_audio`] with LFM3-VL's vision
/// encoder and LFM3-Audio's audio encoder on the GPU and the LM on the CPU
/// (`dir` null: on `cores`) or the Hexagon DSP (`dir` given, as
/// [`aether_open_media_dsp`]; `cores` unused). On the phone the encoders are
/// about twice as fast on the GPU, the LM faster on the CPU or the DSP.
/// Fails with `AETHER_ERR_UNSUPPORTED` without the `vulkan` feature or a GPU with
/// int8 dot products.
///
/// # Safety
/// `path` and `mmproj` must be NUL-terminated strings, `cores` and `dir`
/// NUL-terminated or null; `out` as in `aether_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open_media_encoders_gpu(
    path: *const c_char,
    mmproj: *const c_char,
    cores: *const c_char,
    dir: *const c_char,
    max_seq: u32,
    image_max_tokens: u32,
    out: *mut *mut AetherSession,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (mmproj, cores) = match unsafe { (str_arg(mmproj, "mmproj"), cores_arg(cores)) } {
            (Ok(m), Ok(c)) => (m, c),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        let backend = if dir.is_null() {
            Backend::Cpu { cores }
        } else {
            // SAFETY: caller's contract.
            match unsafe { str_arg(dir, "dir") } {
                Ok(d) => Backend::Dsp { dir: Some(PathBuf::from(d)), threads: 6 },
                Err(code) => return code,
            }
        };
        let n = if image_max_tokens == 0 { LoadOptions::default().image_max_tokens } else { image_max_tokens as usize };
        // SAFETY: caller's contract.
        unsafe { open_with(path, out, max_seq, backend, None, Some((PathBuf::from(mmproj), n, true)), LoadOptions::default().kv_cache, None) }
    })
}

/// [`aether_open`] with the KV cache's element format: `AETHER_KV_F32`,
/// `AETHER_KV_F16` (half the cache's memory) or `AETHER_KV_Q8_0` (about a
/// quarter; `LoadOptions::kv_cache`).
///
/// # Safety
/// As [`aether_open`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open_kv(path: *const c_char, cores: *const c_char, max_seq: u32, kv_cache: c_int, out: *mut *mut AetherSession) -> c_int {
    guard(|| {
        let kv = match kv_cache {
            AETHER_KV_F32 => KvCache::F32,
            AETHER_KV_F16 => KvCache::F16,
            AETHER_KV_Q8_0 => KvCache::Q8_0,
            _ => {
                set_error(format!("kv_cache {kv_cache}: expected AETHER_KV_F32, AETHER_KV_F16 or AETHER_KV_Q8_0"));
                return AETHER_ERR_ARGUMENT;
            }
        };
        // SAFETY: caller's contract.
        let cores = match unsafe { cores_arg(cores) } {
            Ok(c) => c,
            Err(code) => return code,
        };
        // SAFETY: caller's contract.
        unsafe { open_with(path, out, max_seq, Backend::Cpu { cores }, None, None, kv, None) }
    })
}

/// [`aether_open_kv`] for a mixture-of-experts model (MiniCPM5) whose
/// routed experts are read from the file through a cache of
/// `expert_cache_bytes` (`LoadOptions::expert_cache`): the model runs in
/// less memory than its file, with the same output. 0 keeps every expert
/// mapped. A model without experts ignores it; a budget below one token's
/// experts is `AETHER_ERR_ARGUMENT`. `expert_pack`: null, or the model's
/// expert pack ([`aether_pack_experts`]) to read the experts from (one read
/// an expert); a pack of another file is `AETHER_ERR_LOAD`.
/// `expert_predictor`: null, or a trained predictor of the experts
/// (`LoadOptions::expert_predictor`; MiniCPM5: OpenBMB's
/// `expert_prefetch_predictor.safetensors`) to choose what the cache reads
/// ahead, same output; one of another model is `AETHER_ERR_LOAD`, one without
/// an expert cache `AETHER_ERR_ARGUMENT`.
///
/// # Safety
/// As [`aether_open`]; `expert_pack` and `expert_predictor` null or C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open_experts(
    path: *const c_char,
    cores: *const c_char,
    max_seq: u32,
    kv_cache: c_int,
    expert_cache_bytes: u64,
    expert_pack: *const c_char,
    expert_predictor: *const c_char,
    out: *mut *mut AetherSession,
) -> c_int {
    guard(|| {
        let kv = match kv_cache {
            AETHER_KV_F32 => KvCache::F32,
            AETHER_KV_F16 => KvCache::F16,
            AETHER_KV_Q8_0 => KvCache::Q8_0,
            _ => {
                set_error(format!("kv_cache {kv_cache}: expected AETHER_KV_F32, AETHER_KV_F16 or AETHER_KV_Q8_0"));
                return AETHER_ERR_ARGUMENT;
            }
        };
        // SAFETY: caller's contract.
        let cores = match unsafe { cores_arg(cores) } {
            Ok(c) => c,
            Err(code) => return code,
        };
        let budget = (expert_cache_bytes > 0).then_some(expert_cache_bytes as usize);
        let opt_path = |p: *const c_char, name: &str| -> Result<Option<PathBuf>, c_int> {
            if p.is_null() {
                return Ok(None);
            }
            // SAFETY: caller's contract.
            unsafe { str_arg(p, name) }.map(|s| Some(PathBuf::from(s)))
        };
        let (pack, predictor) = match (opt_path(expert_pack, "expert_pack"), opt_path(expert_predictor, "expert_predictor")) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        // SAFETY: caller's contract.
        unsafe { open_experts(path, out, max_seq, Backend::Cpu { cores }, None, None, kv, None, budget, pack, predictor, None) }
    })
}

/// [`aether_open_kv`] for a looped model (Dory2), running its shared middle
/// layers `loops` times a token (`LoadOptions::loops`): 1 to 4, 0 for the
/// file's own count. A count the model does not take, or any but 0 for a
/// model without loops, is `AETHER_ERR_LOAD`.
///
/// # Safety
/// As [`aether_open`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open_loops(
    path: *const c_char,
    cores: *const c_char,
    max_seq: u32,
    kv_cache: c_int,
    loops: u32,
    out: *mut *mut AetherSession,
) -> c_int {
    guard(|| {
        let kv = match kv_cache {
            AETHER_KV_F32 => KvCache::F32,
            AETHER_KV_F16 => KvCache::F16,
            AETHER_KV_Q8_0 => KvCache::Q8_0,
            _ => {
                set_error(format!("kv_cache {kv_cache}: expected AETHER_KV_F32, AETHER_KV_F16 or AETHER_KV_Q8_0"));
                return AETHER_ERR_ARGUMENT;
            }
        };
        // SAFETY: caller's contract.
        let cores = match unsafe { cores_arg(cores) } {
            Ok(c) => c,
            Err(code) => return code,
        };
        let loops = (loops > 0).then_some(loops as usize);
        // SAFETY: caller's contract.
        unsafe { open_experts(path, out, max_seq, Backend::Cpu { cores }, None, None, kv, None, None, None, None, loops) }
    })
}

/// [`aether_open_loops`] with the prompts' matrix products on the DSP: a
/// Dory2 session on `cores` whose prompts of 32 tokens or more, later turns'
/// too, run about four times as fast, over the same one copy of the weights.
/// `dir` as in [`aether_open_dsp`]. `AETHER_ERR_UNSUPPORTED` without the
/// `hexagon` feature or a usable DSP: open it with [`aether_open_loops`]
/// then. A model without loops takes only `loops` 0, and opens as
/// [`aether_open_dsp_cpu_decode`] does.
///
/// # Safety
/// `path`, `dir` and `cores` must be valid NUL-terminated strings; `out`
/// as in `aether_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open_loops_dsp(
    path: *const c_char,
    dir: *const c_char,
    cores: *const c_char,
    max_seq: u32,
    kv_cache: c_int,
    loops: u32,
    out: *mut *mut AetherSession,
) -> c_int {
    guard(|| {
        let kv = match kv_cache {
            AETHER_KV_F32 => KvCache::F32,
            AETHER_KV_F16 => KvCache::F16,
            AETHER_KV_Q8_0 => KvCache::Q8_0,
            _ => {
                set_error(format!("kv_cache {kv_cache}: expected AETHER_KV_F32, AETHER_KV_F16 or AETHER_KV_Q8_0"));
                return AETHER_ERR_ARGUMENT;
            }
        };
        // SAFETY: caller's contract.
        let backend = match unsafe { dsp_cpu_decode(dir, cores) } {
            Ok(b) => b,
            Err(code) => return code,
        };
        let loops = (loops > 0).then_some(loops as usize);
        // SAFETY: caller's contract.
        unsafe { open_experts(path, out, max_seq, backend, None, None, kv, None, None, None, None, loops) }
    })
}

/// The loops per token of a looped model (Dory2); 0 for a model without
/// loops; `AETHER_ERR_ARGUMENT` for null.
///
/// # Safety
/// `session` must come from `aether_open` and not be closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_loops(session: *const AetherSession) -> c_int {
    guard(|| {
        // SAFETY: caller's contract (only read).
        match unsafe { session_arg(session.cast_mut()) } {
            Ok(s) => s.session.loops().unwrap_or(0) as c_int,
            Err(code) => code,
        }
    })
}

/// Runs a looped model (Dory2) with `loops` loops per token from now on
/// (`Session::set_loops`), without loading it again. Another count than
/// `aether_loops` empties the KV cache, so the next prompt is read whole;
/// the same one changes nothing. A count the model does not take, or a model
/// without loops, is an error and changes nothing.
///
/// # Safety
/// `session` must come from `aether_open` and not be closed; no other call
/// may be running on it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_set_loops(session: *mut AetherSession, loops: u32) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let s = match unsafe { session_arg(session) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        match s.session.set_loops(loops as usize) {
            Ok(()) => AETHER_OK,
            Err(e) => error_code(&e),
        }
    })
}

/// Writes the expert pack of the mixture-of-experts model at `path` to
/// `out_path` (`Model::pack_experts`), for [`aether_open_experts`]: once,
/// offline or at install (8.2 GB for MiniCPM5 Q4_K_M). `AETHER_ERR_ARGUMENT`
/// for a model without experts, `AETHER_ERR_LOAD` if reading or writing
/// fails.
///
/// # Safety
/// `path` and `out_path` C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_pack_experts(path: *const c_char, out_path: *const c_char) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (path, out) = match unsafe { (str_arg(path, "path"), str_arg(out_path, "out_path")) } {
            (Ok(p), Ok(o)) => (p, o),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        match Model::pack_experts(path, out) {
            Ok(()) => AETHER_OK,
            Err(e) => error_code(&e),
        }
    })
}

/// What a session's expert cache did since its model was loaded (summed
/// over the model's sessions), from [`aether_open_experts`].
#[repr(C)]
#[derive(Default)]
pub struct AetherExpertStats {
    pub hits: u64,
    pub misses: u64,
    pub prefetched: u64,
    pub bytes_read: u64,
    pub cancelled: u64,
    pub wait_ns: u64,
    pub skipped: u64,
}

/// Fills `out` with the expert cache's counts. Returns `AETHER_OK`, or
/// `AETHER_ERR_ARGUMENT` for a null argument or a session without an
/// expert cache.
///
/// # Safety
/// `session` from [`aether_open`] and not freed; `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_expert_cache_stats(session: *const AetherSession, out: *mut AetherExpertStats) -> c_int {
    guard(|| {
        if session.is_null() || out.is_null() {
            set_error("session or out is null");
            return AETHER_ERR_ARGUMENT;
        }
        // SAFETY: caller's contract.
        let s = unsafe { &*session };
        let Some(x) = s.session.model().expert_cache_stats() else {
            set_error("the session's model has no expert cache");
            return AETHER_ERR_ARGUMENT;
        };
        // SAFETY: caller's contract.
        unsafe {
            *out = AetherExpertStats {
                hits: x.hits,
                misses: x.misses,
                prefetched: x.prefetched,
                bytes_read: x.bytes_read,
                cancelled: x.cancelled,
                wait_ns: x.wait_ns,
                skipped: x.skipped,
            }
        };
        AETHER_OK
    })
}

/// Generates a reply to `prompt`, calling `on_text` with each piece as soon
/// as it is decoded. `chat` non-zero wraps the prompt in the model's chat
/// template. `temperature` 0 is greedy; `top_p` in (0, 1) enables nucleus
/// sampling; `seed` fixes the random choices (0 is taken as 1). Stops at the
/// model's end token, after `max_tokens` new tokens, or when `on_text`
/// returns 0. `stats` may be null.
///
/// # Safety
/// `session` must come from `aether_open` and not be closed; `prompt` must
/// be a NUL-terminated string; `stats`, if non-null, must be writable.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn aether_generate(
    session: *mut AetherSession,
    prompt: *const c_char,
    chat: c_int,
    temperature: f32,
    top_p: f32,
    max_tokens: u32,
    seed: u64,
    on_text: AetherTokenCallback,
    user: *mut c_void,
    stats: *mut AetherStats,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let s = match unsafe { session_arg(session) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        // SAFETY: caller's contract.
        let prompt = match unsafe { str_arg(prompt, "prompt") } {
            Ok(p) => p,
            Err(code) => return code,
        };
        let opts = GenerateOptions { chat: chat != 0, ..options(s, temperature, top_p, max_tokens, seed) };
        // The C ABI promises the whole reply fits: a request past the
        // context is an error, not a shorter reply.
        let (prompt_len, context) = (s.session.prompt_len(prompt, &opts), s.session.context());
        if prompt_len + max_tokens as usize > context {
            set_error(format!("prompt ({prompt_len} tokens) + max_tokens ({max_tokens}) exceeds the context ({context})"));
            return AETHER_ERR_CONTEXT;
        }
        let st = match s.session.generate(prompt, &opts, |piece| on_text(piece.as_ptr(), piece.len(), user) != 0) {
            Ok(st) => st,
            Err(e) => return error_code(&e),
        };
        s.last = st.clone();
        if !stats.is_null() {
            // SAFETY: non-null and writable (caller's contract).
            unsafe {
                *stats = AetherStats {
                    prefill_tokens: st.prefill_tokens as u32,
                    prefill_ms: st.prefill.as_secs_f64() * 1e3,
                    decode_tokens: st.decode_tokens as u32,
                    decode_ms: st.decode.as_secs_f64() * 1e3,
                }
            };
        }
        AETHER_OK
    })
}

/// Generates the assistant's next message of the conversation `msgs[0..n]`,
/// rendered in the model family's chat template (with `aether_set_thinking`'s
/// switch), streaming it as `aether_generate` does. The session keeps its KV
/// cache between calls: sent again with the reply and a new user message
/// appended, a conversation runs only its new tokens
/// (`stats.reused_tokens`). Sampling as in `aether_generate`, and a negative
/// `temperature` or `top_p` takes the family's own. The rendered
/// conversation plus `max_tokens` must fit the context
/// (`aether_chat_prompt_len`; `AETHER_ERR_CONTEXT` otherwise), and a model
/// without a chat template (llama2.c) is `AETHER_ERR_UNSUPPORTED`. `stats` may be
/// null; else its `size` must be set.
///
/// # Safety
/// `session` as in `aether_generate`; `msgs` `n` messages with
/// NUL-terminated contents; `stats` null or writable for `stats.size` bytes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn aether_chat(
    session: *mut AetherSession,
    msgs: *const AetherMessage,
    n: usize,
    temperature: f32,
    top_p: f32,
    max_tokens: u32,
    seed: u64,
    on_text: AetherTokenCallback,
    user: *mut c_void,
    stats: *mut AetherStatsV2,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (s, messages) = match unsafe { (session_arg(session), messages_arg(msgs, n)) } {
            (Ok(s), Ok(m)) => (s, m),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        // SAFETY: caller's contract.
        unsafe { chat_with(s, &messages, (temperature, top_p, max_tokens, seed), on_text, user, stats) }
    })
}

/// The body of [`aether_chat`] and [`aether_chat_vision`].
///
/// # Safety
/// `stats` null or writable for `stats.size` bytes.
unsafe fn chat_with(
    s: &mut AetherSession,
    messages: &[Message],
    (temperature, top_p, max_tokens, seed): (f32, f32, u32, u64),
    on_text: AetherTokenCallback,
    user: *mut c_void,
    stats: *mut AetherStatsV2,
) -> c_int {
    // SAFETY: caller's contract.
    unsafe { chat_tools_with(s, messages, Vec::new(), (temperature, top_p, max_tokens, seed), on_text, user, stats, None) }
}

/// [`chat_with`] with tools; `text`, if given, receives what the callback
/// was given.
///
/// # Safety
/// As [`chat_with`].
#[allow(clippy::too_many_arguments)]
unsafe fn chat_tools_with(
    s: &mut AetherSession,
    messages: &[Message],
    tools: Vec<Tool>,
    (temperature, top_p, max_tokens, seed): (f32, f32, u32, u64),
    on_text: AetherTokenCallback,
    user: *mut c_void,
    stats: *mut AetherStatsV2,
    text: Option<&mut Vec<u8>>,
) -> c_int {
    let opts = GenerateOptions { tools, ..options(s, temperature, top_p, max_tokens, seed) };
    // SAFETY: caller's contract.
    unsafe { chat_opts_with(s, messages, &opts, on_text, None, user, stats, text) }
}

/// The body of the chats: `opts` whole, `on_prompt` (if given) told of the
/// prompt's reading.
///
/// # Safety
/// As [`chat_with`].
#[allow(clippy::too_many_arguments)]
unsafe fn chat_opts_with(
    s: &mut AetherSession,
    messages: &[Message],
    opts: &GenerateOptions,
    on_text: AetherTokenCallback,
    on_prompt: Option<AetherProgressCallback>,
    user: *mut c_void,
    stats: *mut AetherStatsV2,
    mut text: Option<&mut Vec<u8>>,
) -> c_int {
    let max_tokens = opts.max_tokens;
    let prompt_len = match s.session.chat_prompt_len(messages, opts) {
        Ok(n) => n,
        Err(e) => return error_code(&e),
    };
    let context = s.session.context();
    if prompt_len + max_tokens > context {
        set_error(format!("conversation ({prompt_len} tokens) + max_tokens ({max_tokens}) exceeds the context ({context})"));
        return AETHER_ERR_CONTEXT;
    }
    let progress = |done: usize, total: usize| on_prompt.is_none_or(|f| f(done, total, user) != 0);
    let st = match s.session.chat_with_progress(messages, opts, progress, |piece| {
        if let Some(t) = text.as_deref_mut() {
            t.extend_from_slice(piece);
        }
        on_text(piece.as_ptr(), piece.len(), user) != 0
    }) {
        Ok(st) => st,
        Err(e) => return error_code(&e),
    };
    s.last = st.clone();
    // SAFETY: caller's contract.
    unsafe { write_stats(&st, stats) }
}

/// Whether the session's model renders tools (`aether_chat_json`'s
/// `tools`): LFM3, Qwen2.5, Qwen3, Qwen3.5, Dory2, Llama 3 and Gemma 4. 1 or 0;
/// a null session is 0.
///
/// # Safety
/// `session` null or from `aether_open*`, not closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_has_tools(session: *const AetherSession) -> c_int {
    // SAFETY: caller's contract.
    match unsafe { session.as_ref() } {
        Some(s) => c_int::from(s.session.model().has_tools()),
        None => 0,
    }
}

/// [`aether_chat`] with the conversation and tools as JSON, for tool
/// calling: `messages` is OpenAI's `messages` array (text only; roles
/// system, user, assistant with `tool_calls`, tool with `tool_call_id`),
/// `tools` OpenAI's `tools` array (null or `"[]"` for none). The reply's
/// text streams to `on_text` without any call markup; `*reply` receives
/// the reply as an OpenAI assistant message
/// (`{"role": "assistant", "content": .., "tool_calls": [{"id": "call_0",
/// "type": "function", "function": {"name": .., "arguments": "<JSON>"}}]}`),
/// to append to `messages` before the tools' results; it is owned by the
/// session and valid until the next `aether_chat_json` or `aether_close`.
/// A reply with calls finishes with `AETHER_FINISH_TOOL_CALLS`. Malformed
/// JSON, or a conversation the template refuses (Llama 3: two calls in
/// one message), is `AETHER_ERR_ARGUMENT`; tools for a model without them
/// (`aether_has_tools`) `AETHER_ERR_UNSUPPORTED`.
///
/// # Safety
/// As [`aether_chat`]; `messages` NUL-terminated, `tools` null or
/// NUL-terminated, `reply` writable.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn aether_chat_json(
    session: *mut AetherSession,
    messages: *const c_char,
    tools: *const c_char,
    temperature: f32,
    top_p: f32,
    max_tokens: u32,
    seed: u64,
    on_text: AetherTokenCallback,
    user: *mut c_void,
    stats: *mut AetherStatsV2,
    reply: *mut *const c_char,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (s, messages) = match unsafe { (session_arg(session), str_arg(messages, "messages")) } {
            (Ok(s), Ok(m)) => (s, m),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        if reply.is_null() {
            set_error("reply is null");
            return AETHER_ERR_ARGUMENT;
        }
        let tools = if tools.is_null() {
            ""
        } else {
            // SAFETY: NUL-terminated (caller's contract).
            match unsafe { str_arg(tools, "tools") } {
                Ok(t) => t,
                Err(code) => return code,
            }
        };
        let opts = options(s, temperature, top_p, max_tokens, seed);
        // SAFETY: caller's contract.
        unsafe { chat_json_with(s, messages, tools, opts, on_text, None, user, stats, reply) }
    })
}

/// The body of [`aether_chat_json`] and [`aether_chat_json_opts`], from the
/// JSON on.
///
/// # Safety
/// As [`aether_chat_json`]; `reply` non-null.
#[allow(clippy::too_many_arguments)]
unsafe fn chat_json_with(
    s: &mut AetherSession,
    messages: &str,
    tools: &str,
    opts: GenerateOptions,
    on_text: AetherTokenCallback,
    on_prompt: Option<AetherProgressCallback>,
    user: *mut c_void,
    stats: *mut AetherStatsV2,
    reply: *mut *const c_char,
) -> c_int {
    let (messages, tools) = match (Message::list_from_json(messages), Tool::list_from_json(tools)) {
        (Ok(m), Ok(t)) => (m, t),
        (Err(e), _) | (_, Err(e)) => return error_code(&e),
    };
    let opts = GenerateOptions { tools, ..opts };
    let mut text = Vec::new();
    // SAFETY: caller's contract.
    let code = unsafe { chat_opts_with(s, &messages, &opts, on_text, on_prompt, user, stats, Some(&mut text)) };
    if code == AETHER_OK {
        let message = Message::assistant_with_tool_calls(String::from_utf8_lossy(&text), s.last.tool_calls.clone());
        // JSON escapes control characters, so there is no NUL inside.
        s.reply = CString::new(message.to_json()).unwrap_or_default();
        // SAFETY: non-null and writable (caller's contract).
        unsafe { *reply = s.reply.as_ptr() };
    }
    code
}

/// [`aether_chat`] with every setting in `opts` (nothing kept in the
/// session: `aether_set_sampling`, `aether_set_lookup`,
/// `aether_set_thinking` and `aether_set_hide_think` do not apply), and
/// `on_prompt` (may be null) told of the prompt's reading, in chunks of
/// up to 256 new tokens, before the first and after each. A stop there
/// returns `AETHER_OK` with `AETHER_FINISH_CANCELLED` and no reply; the
/// cache keeps the chunks read, and the next call reuses them as any
/// earlier turn. With lookup, min-p and the penalties are dropped
/// (`stats->dropped`), not refused. A turn past the context is
/// `AETHER_ERR_CONTEXT`.
///
/// # Safety
/// As [`aether_chat`]; `opts` points to at least `opts.size` readable bytes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn aether_chat_opts(
    session: *mut AetherSession,
    msgs: *const AetherMessage,
    n: usize,
    opts: *const AetherOptions,
    on_text: AetherTokenCallback,
    on_prompt: Option<AetherProgressCallback>,
    user: *mut c_void,
    stats: *mut AetherStatsV2,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (s, messages, opts) = match unsafe { (session_arg(session), messages_arg(msgs, n), options_arg(opts)) } {
            (Ok(s), Ok(m), Ok(o)) => (s, m, o),
            (Err(code), _, _) | (_, Err(code), _) | (_, _, Err(code)) => return code,
        };
        // SAFETY: caller's contract.
        unsafe { chat_opts_with(s, &messages, &opts, on_text, on_prompt, user, stats, None) }
    })
}

/// [`aether_chat_json`] with every setting in `opts` and `on_prompt`, as
/// [`aether_chat_opts`].
///
/// # Safety
/// As [`aether_chat_json`]; `opts` as in [`aether_chat_opts`].
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn aether_chat_json_opts(
    session: *mut AetherSession,
    messages: *const c_char,
    tools: *const c_char,
    opts: *const AetherOptions,
    on_text: AetherTokenCallback,
    on_prompt: Option<AetherProgressCallback>,
    user: *mut c_void,
    stats: *mut AetherStatsV2,
    reply: *mut *const c_char,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (s, messages, opts) = match unsafe { (session_arg(session), str_arg(messages, "messages"), options_arg(opts)) } {
            (Ok(s), Ok(m), Ok(o)) => (s, m, o),
            (Err(code), _, _) | (_, Err(code), _) | (_, _, Err(code)) => return code,
        };
        if reply.is_null() {
            set_error("reply is null");
            return AETHER_ERR_ARGUMENT;
        }
        let tools = if tools.is_null() {
            ""
        } else {
            // SAFETY: NUL-terminated (caller's contract).
            match unsafe { str_arg(tools, "tools") } {
                Ok(t) => t,
                Err(code) => return code,
            }
        };
        // SAFETY: caller's contract.
        unsafe { chat_json_with(s, messages, tools, opts, on_text, on_prompt, user, stats, reply) }
    })
}

/// [`aether_chat`] with images, for an LFM3-VL session from
/// [`aether_open_vision`]: each message's images go before its text (user
/// messages only). The pixels are copied during the call. Each image is
/// scaled to the session's image token cap and encoded when its tokens run;
/// a next turn that keeps the same pictures does not encode them again. A
/// session without an LFM3-VL vision encoder, or a GPU or DSP one, is
/// `AETHER_ERR_UNSUPPORTED`; a bad image `AETHER_ERR_ARGUMENT`.
///
/// # Safety
/// As [`aether_chat`]; `msgs` `n` messages as [`AetherVisionMessage`]
/// describes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn aether_chat_vision(
    session: *mut AetherSession,
    msgs: *const AetherVisionMessage,
    n: usize,
    temperature: f32,
    top_p: f32,
    max_tokens: u32,
    seed: u64,
    on_text: AetherTokenCallback,
    user: *mut c_void,
    stats: *mut AetherStatsV2,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (s, messages) = match unsafe { (session_arg(session), vision_messages_arg(msgs, n)) } {
            (Ok(s), Ok(m)) => (s, m),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        // SAFETY: caller's contract.
        unsafe { chat_with(s, &messages, (temperature, top_p, max_tokens, seed), on_text, user, stats) }
    })
}

/// [`aether_chat_prompt_len`] for [`aether_chat_vision`]'s messages: the
/// images' tokens included.
///
/// # Safety
/// `session` as in `aether_generate`; `msgs` as in [`aether_chat_vision`];
/// `len` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_chat_vision_prompt_len(session: *mut AetherSession, msgs: *const AetherVisionMessage, n: usize, len: *mut usize) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (s, messages) = match unsafe { (session_arg(session), vision_messages_arg(msgs, n)) } {
            (Ok(s), Ok(m)) => (s, m),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        // SAFETY: caller's contract.
        unsafe { prompt_len_with(s, &messages, len) }
    })
}

/// The body of the two prompt-length calls.
///
/// # Safety
/// `len` null or writable.
unsafe fn prompt_len_with(s: &mut AetherSession, messages: &[Message], len: *mut usize) -> c_int {
    if len.is_null() {
        set_error("len is null");
        return AETHER_ERR_ARGUMENT;
    }
    match s.session.chat_prompt_len(messages, &options(s, 0.0, 1.0, 1, 1)) {
        Ok(n) => {
            // SAFETY: non-null and writable (caller's contract).
            unsafe { *len = n };
            AETHER_OK
        }
        Err(e) => error_code(&e),
    }
}

/// The tokens the conversation `msgs[0..n]` takes in the chat template, as
/// `aether_chat` would run it now (with `aether_set_thinking`'s switch):
/// check it plus `max_tokens` against the context before sending a turn,
/// and drop old turns when it does not fit.
///
/// # Safety
/// `session` as in `aether_generate`; `msgs` as in `aether_chat`; `len`
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_chat_prompt_len(session: *mut AetherSession, msgs: *const AetherMessage, n: usize, len: *mut usize) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (s, messages) = match unsafe { (session_arg(session), messages_arg(msgs, n)) } {
            (Ok(s), Ok(m)) => (s, m),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        // SAFETY: caller's contract.
        unsafe { prompt_len_with(s, &messages, len) }
    })
}

/// The full stats of the session's last `aether_generate` or `aether_chat`
/// (zeros before the first), for a caller of `aether_generate`, whose
/// `AetherStats` lacks the reused tokens and the finish reason. `stats.size`
/// must be set.
///
/// # Safety
/// `session` as in `aether_generate`; `stats` writable for `stats.size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_last_stats(session: *const AetherSession, stats: *mut AetherStatsV2) -> c_int {
    guard(|| {
        // SAFETY: caller's contract (only read).
        let s = match unsafe { session_arg(session.cast_mut()) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        if stats.is_null() {
            set_error("stats is null");
            return AETHER_ERR_ARGUMENT;
        }
        // SAFETY: caller's contract.
        unsafe { write_stats(&s.last, stats) }
    })
}

/// The context the session was opened with (`max_seq`): the most tokens a
/// prompt plus its reply may take. 0 for null.
///
/// # Safety
/// `session` must be null or come from `aether_open` and not be closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_n_ctx(session: *const AetherSession) -> u32 {
    // SAFETY: caller's contract (only read).
    let n = catch_unwind(AssertUnwindSafe(|| unsafe { session.as_ref() }.map_or(0, |s| s.session.context())));
    n.unwrap_or(0) as u32
}

/// Loads a Q4_0 or Q4_K_M `.gguf` for decoding on the GPU (Vulkan). With
/// `cores` (as in `aether_open`), a second copy of the model on those CPU
/// cores runs each prompt as one batch and hands its KV cache to the GPU;
/// with null or "", the prompt runs on the GPU, batched as well. Gemma 4
/// has no CPU prompt on this path yet: it runs its prompt on the GPU even
/// with `cores` (`aether_prompt_on_cpu` tells which).
/// `max_seq` as in `aether_open`. Fails with `AETHER_ERR_UNSUPPORTED` when the
/// library was built without the `vulkan` feature, there is no usable GPU,
/// or a matrix is in a format the GPU does not read (other than Q4_0,
/// Q5_0, Q8_0, Q4_K, Q6_K).
///
/// # Safety
/// As for `aether_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open_gpu(path: *const c_char, cores: *const c_char, max_seq: u32, out: *mut *mut AetherSession) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let cores = match unsafe { cores_arg(cores) } {
            Ok(c) => c,
            Err(code) => return code,
        };
        // SAFETY: caller's contract.
        match cores {
            Some(cores) => unsafe { open(path, out, max_seq, Backend::GpuWithCpuPrompt { cores }, Some(Backend::Gpu)) },
            None => unsafe { open(path, out, max_seq, Backend::Gpu, None) },
        }
    })
}

/// Loads for the GPU prompt and the CPU decode: the prompt runs batched on
/// the GPU, then its KV cache (and LFM3's conv states) is copied into a CPU
/// copy of the model on `cores`, which decodes from there. Later turns
/// prompt on the CPU (the CPU's cache is the live one).
/// `aether_prompt_on_cpu` stays 0 and `aether_decode_on_cpu` is 1 for these
/// sessions. Costs a second copy of the weights in memory (the GPU's mapped
/// weight pages are released after the upload). Gemma 4 and LFM3 only: a
/// uniform model (Qwen, SmolLM2, Llama) returns `AETHER_ERR_UNSUPPORTED` with an
/// "unsupported" message. `max_seq` as in `aether_open`. A build without the
/// `vulkan` feature falls back to a plain CPU session on `cores`; a Vulkan
/// build with no usable GPU fails with `AETHER_ERR_UNSUPPORTED`, as
/// `aether_open_gpu` does (the caller can open a CPU session then).
///
/// # Safety
/// As for `aether_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open_gpu_cpu_decode(path: *const c_char, cores: *const c_char, max_seq: u32, out: *mut *mut AetherSession) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let cores = match unsafe { cores_arg(cores) } {
            Ok(Some(c)) if !c.is_empty() => c,
            Ok(_) => {
                set_error("the GPU-prompt/CPU-decode backend needs cores");
                return AETHER_ERR_ARGUMENT;
            }
            Err(code) => return code,
        };
        // A build without the feature has no GPU path at all: a CPU session
        // keeps an app working. A Vulkan build with no usable GPU fails with
        // AETHER_ERR_UNSUPPORTED (as aether_open_gpu does), and so does a model this
        // backend refuses (the uniform path): neither is silently switched.
        #[cfg(not(feature = "vulkan"))]
        let fallback = Some(Backend::Cpu { cores: Some(cores.clone()) });
        #[cfg(feature = "vulkan")]
        let fallback = None;
        // SAFETY: caller's contract.
        unsafe { open(path, out, max_seq, Backend::GpuWithCpuDecode { cores }, fallback) }
    })
}

/// Loads a `--pure` Q4_0 `.gguf` (or a Q4_K_M one) for the Hexagon DSP:
/// prompts in batches on its matrix unit (HMX; for Q4_K_M, 8 tokens a
/// call on the vector units), then one DSP call per token. `dir` is a
/// writable directory the DSP library is written to and loaded from (an
/// app's files directory). `max_seq` as in `aether_open`. Fails with
/// `AETHER_ERR_UNSUPPORTED` when the library was built without the `hexagon`
/// feature, the DSP cannot be opened, or a matrix is in another format
/// (Q4_0, Q5_0, Q8_0, Q4_K and Q6_K work).
///
/// # Safety
/// `path` and `dir` must be valid NUL-terminated strings; `out` as in
/// `aether_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open_dsp(path: *const c_char, dir: *const c_char, max_seq: u32, out: *mut *mut AetherSession) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let dir = match unsafe { str_arg(dir, "dir") } {
            Ok(d) => PathBuf::from(d),
            Err(code) => return code,
        };
        // SAFETY: caller's contract.
        unsafe { open(path, out, max_seq, Backend::Dsp { dir: Some(dir), threads: 6 }, None) }
    })
}

/// [`aether_open_dsp`] with an LFM3 DFlash2 drafter (`draft`, a
/// `dflash`-architecture GGUF; plans/lfm3-dflash2.md): the target and the
/// drafter both run on the DSP. Drafting is off until `aether_set_draft`
/// or `AetherOptions.draft_k` turns it on. The target's matrices must be
/// ones the DSP's HMX path takes (Q4_0 or Q4_K_M), and it must be LFM3.
///
/// # Safety
/// `path`, `draft` and `dir` must be valid NUL-terminated strings; `out`
/// as in `aether_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open_dsp_draft(
    path: *const c_char,
    draft: *const c_char,
    dir: *const c_char,
    max_seq: u32,
    out: *mut *mut AetherSession,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (draft, dir) = match unsafe { (str_arg(draft, "draft"), str_arg(dir, "dir")) } {
            (Ok(d), Ok(f)) => (PathBuf::from(d), PathBuf::from(f)),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        let backend = Backend::Dsp { dir: Some(dir), threads: 6 };
        // SAFETY: caller's contract.
        unsafe { open_with(path, out, max_seq, backend, None, None, LoadOptions::default().kv_cache, Some(draft)) }
    })
}

/// [`aether_open_dsp`] for the DSP's prompt and the CPU's decode: the
/// prompt on the DSP, then its KV cache (and LFM3's conv states) copied
/// to a CPU copy of the model on `cores` (e.g. `"2-7"`), which decodes;
/// later turns prompt on the CPU. LFM3 and Gemma 4; a uniform model
/// (Qwen, SmolLM2, Llama) fails with `AETHER_ERR_UNSUPPORTED`, as does a build
/// without the `hexagon` feature. Twice the weights in memory.
///
/// Dory2 as well: a session of [`aether_open_loops`] at the default count
/// whose prompts of 32 tokens or more, later turns' too, have their matrix
/// products on the DSP, over one copy of the weights;
/// [`aether_set_loops`] works on it.
///
/// # Safety
/// `path`, `dir` and `cores` must be valid NUL-terminated strings; `out`
/// as in `aether_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open_dsp_cpu_decode(
    path: *const c_char,
    dir: *const c_char,
    cores: *const c_char,
    max_seq: u32,
    out: *mut *mut AetherSession,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let backend = match unsafe { dsp_cpu_decode(dir, cores) } {
            Ok(b) => b,
            Err(code) => return code,
        };
        // SAFETY: caller's contract.
        unsafe { open(path, out, max_seq, backend, None) }
    })
}

/// [`aether_open_media_dsp`] with the decode on a CPU copy of the model on
/// `cores`, as [`aether_open_dsp_cpu_decode`]: the image's or clip's
/// prompt on the DSP, the reply (and LFM3-Audio's speech steps) on the CPU.
///
/// # Safety
/// `path`, `mmproj`, `dir` and `cores` must be NUL-terminated strings;
/// `out` as in `aether_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_open_media_dsp_cpu_decode(
    path: *const c_char,
    mmproj: *const c_char,
    dir: *const c_char,
    cores: *const c_char,
    max_seq: u32,
    image_max_tokens: u32,
    out: *mut *mut AetherSession,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (mmproj, backend) = match unsafe { (str_arg(mmproj, "mmproj"), dsp_cpu_decode(dir, cores)) } {
            (Ok(m), Ok(b)) => (m, b),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        let n = if image_max_tokens == 0 { LoadOptions::default().image_max_tokens } else { image_max_tokens as usize };
        // SAFETY: caller's contract.
        unsafe { open_with(path, out, max_seq, backend, None, Some((PathBuf::from(mmproj), n, false)), LoadOptions::default().kv_cache, None) }
    })
}

/// `Backend::DspWithCpuDecode` from a C caller's `dir` and `cores`.
///
/// # Safety
/// Both must be NUL-terminated strings (null is refused).
unsafe fn dsp_cpu_decode(dir: *const c_char, cores: *const c_char) -> Result<Backend, c_int> {
    // SAFETY: caller's contract.
    let dir = PathBuf::from(unsafe { str_arg(dir, "dir") }?);
    // SAFETY: caller's contract.
    match unsafe { cores_arg(cores) }? {
        Some(cores) if !cores.is_empty() => Ok(Backend::DspWithCpuDecode { dir: Some(dir), threads: 6, cores }),
        _ => {
            set_error("the DSP-prompt/CPU-decode backend needs cores");
            Err(AETHER_ERR_ARGUMENT)
        }
    }
}

/// Keeps a reasoning span (LFM3's and Gemma 4's ` thinking` … `</think>`)
/// out of `aether_generate`'s callback. Off by default.
///
/// # Safety
/// `session` must come from `aether_open` and not be closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_set_hide_think(session: *mut AetherSession, hide: c_int) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        match unsafe { session_arg(session) } {
            Ok(s) => {
                s.hide_think = hide != 0;
                AETHER_OK
            }
            Err(code) => code,
        }
    })
}

/// The chat template's reasoning switch: 0 renders the prompt without a
/// reasoning span (LFM3 then answers directly), 1 with one, -1 the model
/// family's default (also the initial state). Unlike `aether_set_hide_think`,
/// this changes the prompt, not just the callback.
///
/// # Safety
/// `session` must come from `aether_open` and not be closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_set_thinking(session: *mut AetherSession, thinking: c_int) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        match unsafe { session_arg(session) } {
            Ok(s) => {
                s.thinking = match thinking {
                    0 => 0,
                    1 => 1,
                    -1 => -1,
                    _ => return AETHER_ERR_ARGUMENT,
                };
                AETHER_OK
            }
            Err(code) => code,
        }
    })
}

/// Sampling beyond `aether_generate`'s temperature and top-p, for later
/// calls: `top_k` (-1: as the call's top-p says, 0: off), `min_p` (0..=1, 0
/// off) and llama.cpp's repetition penalty (`repeat_penalty` > 0, 1 off,
/// over the last `repeat_last_n` tokens, prompt included). Small chat models
/// loop without some penalty; their model cards give the values. With
/// prompt lookup, min-p and the penalty are dropped (`stats.dropped`).
///
/// # Safety
/// `session` must come from `aether_open` and not be closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_set_sampling(session: *mut AetherSession, top_k: c_int, min_p: f32, repeat_penalty: f32, repeat_last_n: u32) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        match unsafe { session_arg(session) } {
            Ok(s) => {
                if top_k < -1 || !(0.0..=1.0).contains(&min_p) || !(repeat_penalty.is_finite() && repeat_penalty > 0.0) {
                    set_error(format!("bad sampling: top_k {top_k} (>= -1), min_p {min_p} (0..=1), repeat_penalty {repeat_penalty} (> 0)"));
                    return AETHER_ERR_ARGUMENT;
                }
                s.top_k = usize::try_from(top_k).ok();
                s.min_p = min_p;
                s.penalties = Penalties { last_n: repeat_last_n as usize, repeat: repeat_penalty, ..Penalties::default() };
                AETHER_OK
            }
            Err(code) => code,
        }
    })
}

/// Turns prompt lookup decoding on for later `aether_generate` calls:
/// after each token, up to `k` draft tokens are copied from the last
/// earlier place where the last `ngram` tokens occurred, and checked in one
/// batched pass. Faster when the reply repeats the prompt (code edits,
/// quoting); the output keeps the sampler's distribution. `k` = 0 turns it
/// off; `ngram` must be at least 1. The DSP and the GPU check up to 7
/// drafts in one few-token pass. On the GPU the pass rounds x to 8 bits, so
/// the greedy text may part from plain decoding's at a near tie, as the
/// CPU's batched pass does (results/phase-l3.md, step 14).
///
/// # Safety
/// `session` must come from `aether_open` and not be closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_set_lookup(session: *mut AetherSession, k: u32, ngram: u32) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let s = match unsafe { session_arg(session) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        if ngram == 0 {
            set_error("ngram must be at least 1");
            return AETHER_ERR_ARGUMENT;
        }
        (s.lookup_k, s.lookup_ngram) = (k as usize, ngram as usize);
        AETHER_OK
    })
}

/// Turns draft-model decoding on for later `aether_generate` / `aether_chat`
/// calls (`k` = draft tokens a pass, 0 turns it off): needs a session
/// opened with a draft model (`aether_open_dsp_draft`), else
/// `AETHER_ERR_UNSUPPORTED`. An `AetherOptions.draft_k` on a call overrides
/// it.
///
/// # Safety
/// `session` must come from `aether_open*` and not be closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_set_draft(session: *mut AetherSession, k: u32) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let s = match unsafe { session_arg(session) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        if k > 0 && !s.session.has_draft() {
            set_error("the session has no draft model: open it with aether_open_dsp_draft");
            return AETHER_ERR_UNSUPPORTED;
        }
        s.draft_k = k as usize;
        AETHER_OK
    })
}

/// Whether `session` runs its prompts on the CPU: 1 for an `aether_open`
/// session and for a GPU one opened with `cores` whose model takes a CPU
/// prompt; 0 where the GPU or the DSP runs the prompt (a GPU session of
/// Gemma 4 does even with `cores`, and so does an
/// `aether_open_gpu_cpu_decode` one); `AETHER_ERR_ARGUMENT` for null.
///
/// # Safety
/// `session` must come from `aether_open` and not be closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_prompt_on_cpu(session: *const AetherSession) -> c_int {
    guard(|| {
        // SAFETY: caller's contract (only read).
        match unsafe { session_arg(session.cast_mut()) } {
            Ok(s) => s.session.prompt_on_cpu().into(),
            Err(code) => code,
        }
    })
}

/// Whether `session` decodes on the CPU behind a GPU prompt
/// (`aether_open_gpu_cpu_decode`) or a DSP prompt
/// (`aether_open_dsp_cpu_decode`): 0 everywhere else.
/// `AETHER_ERR_ARGUMENT` for null.
///
/// # Safety
/// `session` must come from `aether_open` and not be closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_decode_on_cpu(session: *const AetherSession) -> c_int {
    guard(|| {
        // SAFETY: caller's contract (only read).
        match unsafe { session_arg(session.cast_mut()) } {
            Ok(s) => s.session.decode_on_cpu().into(),
            Err(code) => code,
        }
    })
}

/// Tokens in the model's vocabulary: the number of floats `aether_eval`
/// writes. 0 for null.
///
/// # Safety
/// `session` must be null or come from `aether_open` and not be closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_vocab_size(session: *const AetherSession) -> u32 {
    // SAFETY: caller's contract (only read).
    let n = catch_unwind(AssertUnwindSafe(|| unsafe { session.as_ref() }.map_or(0, |s| s.session.vocab_size())));
    n.unwrap_or(0) as u32
}

/// The token ids of `text` (with the start token the model family adds).
/// Always stores the count in `*n_tokens`; writes the ids to `tokens` only
/// if `cap` is large enough, else returns `AETHER_ERR_ARGUMENT` (call again
/// with `cap` = `*n_tokens`).
///
/// # Safety
/// `session` as in `aether_generate`; `text` NUL-terminated; `tokens` null
/// or `cap` writable ids; `n_tokens` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_tokenize(session: *mut AetherSession, text: *const c_char, tokens: *mut u32, cap: usize, n_tokens: *mut usize) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (s, text) = match unsafe { (session_arg(session), str_arg(text, "text")) } {
            (Ok(s), Ok(t)) => (s, t),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        if n_tokens.is_null() {
            set_error("n_tokens is null");
            return AETHER_ERR_ARGUMENT;
        }
        let ids = s.session.tokenize(text);
        // SAFETY: non-null and writable (caller's contract).
        unsafe { *n_tokens = ids.len() };
        // SAFETY: caller's contract.
        match unsafe { out_slice(tokens, cap, ids.len(), "tokens") } {
            Ok(out) => {
                out.copy_from_slice(&ids);
                AETHER_OK
            }
            Err(code) => code,
        }
    })
}

/// The bytes `tokens` stand for (UTF-8, not NUL-terminated), as
/// `aether_tokenize`'s inverse. Sizes as in `aether_tokenize`: `*n_bytes`
/// always gets the length. An id outside the vocabulary is
/// `AETHER_ERR_ARGUMENT`.
///
/// # Safety
/// `session` as in `aether_generate`; `tokens` null or `n` ids; `buf` null
/// or `cap` writable bytes; `n_bytes` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_detokenize(session: *mut AetherSession, tokens: *const u32, n: usize, buf: *mut u8, cap: usize, n_bytes: *mut usize) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let s = match unsafe { session_arg(session) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        if n_bytes.is_null() || (tokens.is_null() && n > 0) {
            set_error(if n_bytes.is_null() { "n_bytes is null" } else { "tokens is null" });
            return AETHER_ERR_ARGUMENT;
        }
        // SAFETY: `n` readable ids (caller's contract).
        let ids = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(tokens, n) } };
        let bytes = match s.session.detokenize(ids) {
            Ok(b) => b,
            Err(e) => return error_code(&e),
        };
        // SAFETY: non-null and writable (caller's contract).
        unsafe { *n_bytes = bytes.len() };
        // SAFETY: caller's contract.
        match unsafe { out_slice(buf, cap, bytes.len(), "buf") } {
            Ok(out) => {
                out.copy_from_slice(&bytes);
                AETHER_OK
            }
            Err(code) => code,
        }
    })
}

/// Runs `n` tokens from position `pos` in one pass and writes the logits of
/// the last one (`aether_vocab_size` floats) to `logits`: the low-level step
/// for a caller's own sampling loop. Positions run in order: `pos` may not
/// skip past the positions already run, and a model with conv layers or a
/// sliding window (LFM3, Gemma 4) cannot step back except to 0. `n` is at
/// most the backend's batch on the GPU and the DSP. `aether_generate`
/// starts over at 0.
///
/// # Safety
/// `session` as in `aether_generate`; `tokens` `n` ids; `logits` `cap`
/// writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_eval(session: *mut AetherSession, tokens: *const u32, n: usize, pos: u32, logits: *mut f32, cap: usize) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let s = match unsafe { session_arg(session) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        if tokens.is_null() || n == 0 {
            set_error("eval needs at least one token");
            return AETHER_ERR_ARGUMENT;
        }
        let vocab = s.session.vocab_size();
        // SAFETY: caller's contract.
        let out = match unsafe { out_slice(logits, cap, vocab, "logits") } {
            Ok(o) => o,
            Err(code) => return code,
        };
        // SAFETY: `n` readable ids (caller's contract).
        let ids = unsafe { std::slice::from_raw_parts(tokens, n) };
        match s.session.eval(ids, pos as usize) {
            Ok(l) => {
                out.copy_from_slice(&l);
                AETHER_OK
            }
            Err(e) => error_code(&e),
        }
    })
}

/// Answers a decision request (a decision model only: Intern-Decision):
/// `request` is the JSON of `Session::decide` (a state and up to 16
/// `choice` / `score` / `noul` questions), and `*json` receives the answers
/// as JSON (every option's probability, the decision, `noul` / `score`),
/// owned by the session and valid until the next `aether_decide` on it or
/// `aether_close`. One forward pass from position 0, on the CPU; a
/// malformed request is `AETHER_ERR_ARGUMENT`, a model that is not a
/// decision model or a GPU/DSP session `AETHER_ERR_UNSUPPORTED`.
///
/// # Safety
/// `session` as in `aether_generate`; `request` NUL-terminated; `json`
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_decide(session: *mut AetherSession, request: *const c_char, json: *mut *const c_char) -> c_int {
    // SAFETY: caller's contract.
    guard(|| unsafe { decide_with(session, request, &[], json) })
}

/// The body of [`aether_decide`] and [`aether_decide_images`].
///
/// # Safety
/// As [`aether_decide`].
unsafe fn decide_with(session: *mut AetherSession, request: *const c_char, images: &[aether::Image], json: *mut *const c_char) -> c_int {
    // SAFETY: caller's contract.
    let (s, request) = match unsafe { (session_arg(session), str_arg(request, "request")) } {
        (Ok(s), Ok(r)) => (s, r),
        (Err(code), _) | (_, Err(code)) => return code,
    };
    if json.is_null() {
        set_error("json is null");
        return AETHER_ERR_ARGUMENT;
    }
    match s.session.decide_images(request, images) {
        Ok(d) => {
            // JSON escapes control characters, so there is no NUL inside.
            s.decision = CString::new(d.to_json()).unwrap_or_default();
            // SAFETY: non-null and writable (caller's contract).
            unsafe { *json = s.decision.as_ptr() };
            AETHER_OK
        }
        Err(e) => error_code(&e),
    }
}

/// One decoded image: `width × height` pixels, RGB with 8 bits a channel,
/// row-major, `3 · width · height` bytes at `rgb`.
#[repr(C)]
pub struct AetherImage {
    pub width: u32,
    pub height: u32,
    pub rgb: *const u8,
}

/// `images[0..n]` copied into the Rust API's images; `what` prefixes the
/// errors ("message 2's " or nothing).
///
/// # Safety
/// `images` points to `n` valid `AetherImage`s (null if `n` is 0), each
/// `rgb` to `3 · width · height` readable bytes.
unsafe fn images_arg(images: *const AetherImage, n: usize, what: &str) -> Result<Vec<aether::Image>, c_int> {
    if n > 0 && images.is_null() {
        set_error(format!("{what}images is null"));
        return Err(AETHER_ERR_ARGUMENT);
    }
    let mut owned = Vec::with_capacity(n);
    for k in 0..n {
        // SAFETY: `images` holds `n` entries (caller's contract).
        let im = unsafe { &*images.add(k) };
        let len = (im.width as usize).saturating_mul(im.height as usize).saturating_mul(3);
        if im.rgb.is_null() || len == 0 {
            set_error(format!("{what}image {}: no pixels", k + 1));
            return Err(AETHER_ERR_ARGUMENT);
        }
        // SAFETY: `rgb` points to `len` readable bytes (caller's contract).
        let rgb = unsafe { std::slice::from_raw_parts(im.rgb, len) }.to_vec();
        match aether::Image::new(im.width as usize, im.height as usize, rgb) {
            Ok(i) => owned.push(i),
            Err(e) => {
                set_error(format!("{what}image {}: {e}", k + 1));
                return Err(AETHER_ERR_ARGUMENT);
            }
        }
    }
    Ok(owned)
}

/// One message of a conversation for [`aether_chat_vision`]: as
/// [`AetherMessage`], plus the images it shows (`images[0..n_images]`,
/// null when `n_images` is 0), which go before its text.
#[repr(C)]
pub struct AetherVisionMessage {
    pub role: c_int,
    pub content: *const c_char,
    pub images: *const AetherImage,
    pub n_images: usize,
}

/// The conversation C passes to [`aether_chat_vision`], with its images
/// copied.
///
/// # Safety
/// `msgs` null (with `n` = 0) or `n` messages as [`AetherVisionMessage`]
/// describes.
unsafe fn vision_messages_arg(msgs: *const AetherVisionMessage, n: usize) -> Result<Vec<Message>, c_int> {
    if n == 0 {
        set_error("a chat needs at least one message");
        return Err(AETHER_ERR_ARGUMENT);
    }
    if msgs.is_null() {
        set_error("messages is null");
        return Err(AETHER_ERR_ARGUMENT);
    }
    // SAFETY: `n` readable messages (caller's contract).
    let msgs = unsafe { std::slice::from_raw_parts(msgs, n) };
    msgs.iter()
        .enumerate()
        .map(|(i, m)| {
            // SAFETY: caller's contract.
            let (role, content) = unsafe { message_arg(i, m.role, m.content) }?;
            // SAFETY: caller's contract.
            let images = unsafe { images_arg(m.images, m.n_images, &format!("message {i}'s ")) }?;
            Ok(Message { images, ..Message::new(role, content) })
        })
        .collect()
}

/// One clip of mono PCM: `n` samples in [-1, 1] at `rate` Hz.
#[repr(C)]
pub struct AetherAudio {
    pub samples: *const f32,
    pub n: usize,
    pub rate: u32,
}

/// One message of a conversation for [`aether_chat_audio`]: as
/// [`AetherMessage`], plus the clips it holds (`audio[0..n_audio]`, null
/// when `n_audio` is 0), which go before its text.
#[repr(C)]
pub struct AetherAudioMessage {
    pub role: c_int,
    pub content: *const c_char,
    pub audio: *const AetherAudio,
    pub n_audio: usize,
}

/// The conversation C passes to [`aether_chat_audio`], with its clips
/// copied.
///
/// # Safety
/// `msgs` null (with `n` = 0) or `n` messages as [`AetherAudioMessage`]
/// describes, each clip's `samples` `n` readable floats.
unsafe fn audio_messages_arg(msgs: *const AetherAudioMessage, n: usize) -> Result<Vec<Message>, c_int> {
    if n == 0 {
        set_error("a chat needs at least one message");
        return Err(AETHER_ERR_ARGUMENT);
    }
    if msgs.is_null() {
        set_error("messages is null");
        return Err(AETHER_ERR_ARGUMENT);
    }
    // SAFETY: `n` readable messages (caller's contract).
    let msgs = unsafe { std::slice::from_raw_parts(msgs, n) };
    let mut out = Vec::with_capacity(n);
    for (i, m) in msgs.iter().enumerate() {
        // SAFETY: caller's contract.
        let (role, content) = unsafe { message_arg(i, m.role, m.content) }?;
        if m.n_audio > 0 && m.audio.is_null() {
            set_error(format!("message {i}'s audio is null"));
            return Err(AETHER_ERR_ARGUMENT);
        }
        let mut audio = Vec::with_capacity(m.n_audio);
        for k in 0..m.n_audio {
            // SAFETY: `audio` holds `n_audio` entries (caller's contract).
            let a = unsafe { &*m.audio.add(k) };
            if a.samples.is_null() || a.n == 0 {
                set_error(format!("message {i}'s clip {}: no samples", k + 1));
                return Err(AETHER_ERR_ARGUMENT);
            }
            // SAFETY: `samples` points to `n` readable floats (caller's contract).
            let samples = unsafe { std::slice::from_raw_parts(a.samples, a.n) }.to_vec();
            match Audio::new(a.rate, samples) {
                Ok(clip) => audio.push(clip),
                Err(e) => {
                    set_error(format!("message {i}'s clip {}: {e}", k + 1));
                    return Err(AETHER_ERR_ARGUMENT);
                }
            }
        }
        out.push(Message { audio, ..Message::new(role, content) });
    }
    Ok(out)
}

/// [`aether_chat`] with audio, for an LFM3-Audio session from
/// [`aether_open_audio`]: each clip (16 kHz) becomes the model's audio
/// tokens, encoded when they run; a next turn that keeps the same clips
/// does not encode them again. The samples are copied during the call. A
/// session without an audio encoder is `AETHER_ERR_UNSUPPORTED`; a bad
/// clip or another rate `AETHER_ERR_ARGUMENT`.
///
/// # Safety
/// As [`aether_chat`]; `msgs` `n` messages as [`AetherAudioMessage`]
/// describes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn aether_chat_audio(
    session: *mut AetherSession,
    msgs: *const AetherAudioMessage,
    n: usize,
    temperature: f32,
    top_p: f32,
    max_tokens: u32,
    seed: u64,
    on_text: AetherTokenCallback,
    user: *mut c_void,
    stats: *mut AetherStatsV2,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (s, messages) = match unsafe { (session_arg(session), audio_messages_arg(msgs, n)) } {
            (Ok(s), Ok(m)) => (s, m),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        // SAFETY: caller's contract.
        unsafe { chat_with(s, &messages, (temperature, top_p, max_tokens, seed), on_text, user, stats) }
    })
}

/// [`aether_chat_prompt_len`] for [`aether_chat_audio`]'s messages: the
/// clips' tokens included.
///
/// # Safety
/// `session` as in `aether_generate`; `msgs` as in [`aether_chat_audio`];
/// `len` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_chat_audio_prompt_len(session: *mut AetherSession, msgs: *const AetherAudioMessage, n: usize, len: *mut usize) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (s, messages) = match unsafe { (session_arg(session), audio_messages_arg(msgs, n)) } {
            (Ok(s), Ok(m)) => (s, m),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        // SAFETY: caller's contract.
        unsafe { prompt_len_with(s, &messages, len) }
    })
}

/// [`aether_decide`] with images (a session from [`aether_open_vision`]):
/// `images[0..n]` become "Picture 1", "Picture 2", … of the request. The
/// pixels are copied; the caller keeps them.
///
/// # Safety
/// As [`aether_decide`]; `images` points to `n` valid `AetherImage`s (null
/// if `n` is 0), each `rgb` to `3 · width · height` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_decide_images(
    session: *mut AetherSession,
    request: *const c_char,
    images: *const AetherImage,
    n: usize,
    json: *mut *const c_char,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let owned = match unsafe { images_arg(images, n, "") } {
            Ok(i) => i,
            Err(code) => return code,
        };
        // SAFETY: caller's contract.
        unsafe { decide_with(session, request, &owned, json) }
    })
}

/// A speech recognizer (Whisper, Moonshine, or LFM3-Audio) for C: the Rust API's [`Transcriber`] and
/// the JSON of its last transcript.
pub struct AetherTranscriber {
    transcriber: Transcriber,
    json: CString,
}

/// Loads a Whisper checkpoint directory (`config.json`,
/// `generation_config.json`, `model.safetensors`, `tokenizer.json`) on the
/// CPU. `cores` as for [`aether_open`] (null or "" for every core). On
/// success stores the handle in `*out`.
///
/// # Safety
/// `dir` and `cores` (if non-null) must be NUL-terminated strings; `out`
/// must point to writable memory for one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_transcriber_open(dir: *const c_char, cores: *const c_char, out: *mut *mut AetherTranscriber) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (dir, cores) = match unsafe { (str_arg(dir, "dir"), cores_arg(cores)) } {
            (Ok(d), Ok(c)) => (d, c),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        if out.is_null() {
            set_error("out is null");
            return AETHER_ERR_ARGUMENT;
        }
        match Transcriber::load(dir, &Backend::Cpu { cores }) {
            Ok(transcriber) => {
                // SAFETY: non-null and writable (caller's contract).
                unsafe { *out = Box::into_raw(Box::new(AetherTranscriber { transcriber, json: CString::default() })) };
                AETHER_OK
            }
            Err(e) => error_code(&e),
        }
    })
}

/// [`aether_transcriber_open`] with Whisper's encoder on the GPU (its
/// matrices as Q8_0); the decoder runs on every CPU core. Fails with
/// `AETHER_ERR_UNSUPPORTED` for Moonshine, without the `vulkan` feature, or
/// without a GPU with int8 dot products.
///
/// # Safety
/// `dir` must be a NUL-terminated string; `out` must point to writable
/// memory for one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_transcriber_open_gpu(dir: *const c_char, out: *mut *mut AetherTranscriber) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let dir = match unsafe { str_arg(dir, "dir") } {
            Ok(d) => d,
            Err(code) => return code,
        };
        if out.is_null() {
            set_error("out is null");
            return AETHER_ERR_ARGUMENT;
        }
        match Transcriber::load(dir, &Backend::Gpu) {
            Ok(transcriber) => {
                // SAFETY: non-null and writable (caller's contract).
                unsafe { *out = Box::into_raw(Box::new(AetherTranscriber { transcriber, json: CString::default() })) };
                AETHER_OK
            }
            Err(e) => error_code(&e),
        }
    })
}

/// A transcriber on the weights of an LFM3-Audio session (from
/// [`aether_open_audio`]): the Rust API's `Transcriber::from_model`. It
/// outlives the session if need be (the weights are shared and freed with
/// the last of them); each transcription runs in a KV cache of its own. A
/// session without an audio encoder is `AETHER_ERR_UNSUPPORTED`.
///
/// # Safety
/// `session` as in `aether_generate`; `out` writable for one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_transcriber_from_session(session: *mut AetherSession, out: *mut *mut AetherTranscriber) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let s = match unsafe { session_arg(session) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        if out.is_null() {
            set_error("out is null");
            return AETHER_ERR_ARGUMENT;
        }
        match Transcriber::from_model(&s.session.model()) {
            Ok(transcriber) => {
                // SAFETY: non-null and writable (caller's contract).
                unsafe { *out = Box::into_raw(Box::new(AetherTranscriber { transcriber, json: CString::default() })) };
                AETHER_OK
            }
            Err(e) => error_code(&e),
        }
    })
}

/// Transcribes `n` samples of mono PCM in [-1, 1] at `rate` Hz (Whisper
/// takes 16000: resample first). `language`: a code such as "en", or null /
/// "" to detect it; `translate` non-zero translates into English. `*json`
/// receives `{"text", "language", "segments": [{"start", "end", "text"}],
/// "elapsed_ms"}` (times in seconds), owned by the handle and valid until
/// the next `aether_transcribe` on it or `aether_transcriber_close`. A wrong
/// rate, an unknown language or no samples is `AETHER_ERR_ARGUMENT`.
///
/// # Safety
/// `t` must come from `aether_transcriber_open`, not be closed, and not be
/// in use on another thread; `samples` must point to `n` readable floats;
/// `language` null or NUL-terminated; `json` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_transcribe(
    t: *mut AetherTranscriber,
    samples: *const f32,
    n: usize,
    rate: u32,
    language: *const c_char,
    translate: c_int,
    json: *mut *const c_char,
) -> c_int {
    guard(|| {
        if t.is_null() || json.is_null() || (samples.is_null() && n > 0) {
            set_error("transcriber, samples or json is null");
            return AETHER_ERR_ARGUMENT;
        }
        // SAFETY: a live handle, used by this thread only (caller's contract).
        let t = unsafe { &mut *t };
        let language = if language.is_null() {
            None
        } else {
            // SAFETY: non-null and NUL-terminated (caller's contract).
            match unsafe { str_arg(language, "language") } {
                Ok("") => None,
                Ok(l) => Some(l.to_string()),
                Err(code) => return code,
            }
        };
        // SAFETY: `n` readable floats (caller's contract).
        let pcm = if n == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(samples, n) }.to_vec() };
        let audio = match Audio::new(rate, pcm) {
            Ok(a) => a,
            Err(e) => {
                set_error(e);
                return AETHER_ERR_ARGUMENT;
            }
        };
        match t.transcriber.transcribe(&audio, &TranscribeOptions { language, translate: translate != 0 }) {
            Ok(tr) => {
                t.json = CString::new(tr.to_json()).unwrap_or_default();
                // SAFETY: non-null and writable (caller's contract).
                unsafe { *json = t.json.as_ptr() };
                AETHER_OK
            }
            Err(e) => error_code(&e),
        }
    })
}

/// Frees a transcriber. Null is allowed (does nothing).
///
/// # Safety
/// `t` must come from `aether_transcriber_open` and not have been closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_transcriber_close(t: *mut AetherTranscriber) {
    let _ = guard(|| {
        if !t.is_null() {
            // SAFETY: created by Box::into_raw in `aether_transcriber_open`, freed once.
            drop(unsafe { Box::from_raw(t) });
        }
        AETHER_OK
    });
}

/// A speech synthesizer (Qwen3-TTS) for C: the Rust API's [`Synthesizer`]
/// and the JSON of its voices.
pub struct AetherSynthesizer {
    synthesizer: Synthesizer,
    json: CString,
}

/// Receives audio from [`aether_speak`]: `n` samples of 24 kHz mono PCM in
/// [-1, 1], valid during the call. Return non-zero to go on, 0 to stop.
pub type AetherAudioCallback = extern "C" fn(samples: *const f32, n: usize, user: *mut c_void) -> c_int;

/// Loads a Qwen3-TTS model on the CPU: the GGUF made by `aether quantize`
/// (what an app ships; `format` and `imatrix` NULL) or a checkpoint
/// directory (with its `speech_tokenizer/`). `cores` as for
/// [`aether_open`]. For a directory, `format` is the talker's and the code
/// predictor's weights, quantized at load time: `"f32"` (NULL or ""),
/// `"q8_0"`, `"q5_0"`, `"q4_0"` or `"q4_k_m"`; `imatrix` (NULL or "" for
/// none) an importance matrix to quantize them with (`aether imatrix -m
/// DIR`). On success stores the handle in `*out`.
///
/// # Safety
/// `dir`, `cores`, `format` and `imatrix` (if non-null) must be
/// NUL-terminated strings; `out` must point to writable memory for one
/// pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_synthesizer_open(
    dir: *const c_char,
    cores: *const c_char,
    format: *const c_char,
    imatrix: *const c_char,
    out: *mut *mut AetherSynthesizer,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let (dir, cores) = match unsafe { (str_arg(dir, "dir"), cores_arg(cores)) } {
            (Ok(d), Ok(c)) => (d, c),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        let format = if format.is_null() {
            Format::F32
        } else {
            // SAFETY: non-null and NUL-terminated (caller's contract).
            match unsafe { str_arg(format, "format") } {
                Ok("") => Format::F32,
                Ok(f) => match Format::parse(f) {
                    Some(f) => f,
                    _ => {
                        set_error(format!("format {f:?}: f32, q8_0, q5_0, q4_0 or q4_k_m"));
                        return AETHER_ERR_ARGUMENT;
                    }
                },
                Err(code) => return code,
            }
        };
        let imatrix = if imatrix.is_null() {
            None
        } else {
            // SAFETY: non-null and NUL-terminated (caller's contract).
            match unsafe { str_arg(imatrix, "imatrix") } {
                Ok("") => None,
                Ok(p) => Some(PathBuf::from(p)),
                Err(code) => return code,
            }
        };
        if out.is_null() {
            set_error("out is null");
            return AETHER_ERR_ARGUMENT;
        }
        match Synthesizer::load_with(dir, &Backend::Cpu { cores }, &SynthesizerOptions { format, imatrix, ..SynthesizerOptions::default() }) {
            Ok(synthesizer) => {
                // SAFETY: non-null and writable (caller's contract).
                unsafe { *out = Box::into_raw(Box::new(AetherSynthesizer { synthesizer, json: CString::default() })) };
                AETHER_OK
            }
            Err(e) => error_code(&e),
        }
    })
}

/// `*json` receives `{"voices": [...], "languages": [...], "sample_rate":
/// 24000}`, owned by the handle and valid until the next call on it.
///
/// # Safety
/// `s` must come from `aether_synthesizer_open` and not be closed; `json`
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_synthesizer_info(s: *mut AetherSynthesizer, json: *mut *const c_char) -> c_int {
    guard(|| {
        if s.is_null() || json.is_null() {
            set_error("synthesizer or json is null");
            return AETHER_ERR_ARGUMENT;
        }
        // SAFETY: a live handle, used by this thread only (caller's contract).
        let s = unsafe { &mut *s };
        s.json = CString::new(s.synthesizer.info_json()).unwrap_or_default();
        // SAFETY: non-null and writable (caller's contract).
        unsafe { *json = s.json.as_ptr() };
        AETHER_OK
    })
}

/// Speaks `text` (UTF-8), streaming the audio through `on_audio` as it is
/// made (the first chunk after 80 ms of speech, then 320 ms at a time).
/// `voice`: one of the info's voices, or null / "" for the first;
/// `language`: a name or ISO 639-1 code, or null / "" to let the model
/// tell; `temperature` < 0 is the model's default (0.9), 0 greedy; `seed`
/// 0 takes one from the clock. The callback returning 0 stops it (still
/// `AETHER_OK`). Empty text, an unknown voice or language is
/// `AETHER_ERR_ARGUMENT`.
///
/// # Safety
/// `s` must come from `aether_synthesizer_open`, not be closed, and not be
/// in use on another thread; the strings null (where allowed) or
/// NUL-terminated; `on_audio` a valid function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_speak(
    s: *mut AetherSynthesizer,
    text: *const c_char,
    voice: *const c_char,
    language: *const c_char,
    temperature: f32,
    seed: u64,
    on_audio: Option<AetherAudioCallback>,
    user: *mut c_void,
) -> c_int {
    guard(|| {
        let Some(on_audio) = on_audio else {
            set_error("on_audio is null");
            return AETHER_ERR_ARGUMENT;
        };
        if s.is_null() {
            set_error("synthesizer is null");
            return AETHER_ERR_ARGUMENT;
        }
        // SAFETY: a live handle, used by this thread only (caller's contract).
        let s = unsafe { &mut *s };
        // SAFETY: caller's contract.
        let text = match unsafe { str_arg(text, "text") } {
            Ok(t) => t,
            Err(code) => return code,
        };
        let opt = |p: *const c_char, name: &str| -> Result<Option<String>, c_int> {
            if p.is_null() {
                return Ok(None);
            }
            // SAFETY: non-null and NUL-terminated (caller's contract).
            match unsafe { str_arg(p, name) } {
                Ok("") => Ok(None),
                Ok(v) => Ok(Some(v.to_string())),
                Err(code) => Err(code),
            }
        };
        let (voice, language) = match (opt(voice, "voice"), opt(language, "language")) {
            (Ok(v), Ok(l)) => (v, l),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        let temperature = if temperature < 0.0 { None } else { Some(temperature) };
        let opts = SpeakOptions { voice, language, temperature, seed, ..Default::default() };
        let r = s.synthesizer.speak(text, &opts, &mut |chunk| on_audio(chunk.as_ptr(), chunk.len(), user) != 0);
        match r {
            Ok(_) => AETHER_OK,
            Err(e) => error_code(&e),
        }
    })
}

/// A synthesizer on the weights of an LFM3-Audio session (from
/// [`aether_open_audio`], its mmproj with the speech generator): the Rust
/// API's `Synthesizer::from_model`. Voices `female` and `male`; the model
/// card's 19 languages (null: American English); the card's sampling
/// (`temperature` < 0 in [`aether_speak`] is 1.0). It may outlive the
/// session; each call runs in a KV cache of its own. A session that does
/// not speak is `AETHER_ERR_UNSUPPORTED`.
///
/// # Safety
/// `session` as in `aether_generate`; `out` writable for one pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_synthesizer_from_session(session: *mut AetherSession, out: *mut *mut AetherSynthesizer) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let s = match unsafe { session_arg(session) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        if out.is_null() {
            set_error("out is null");
            return AETHER_ERR_ARGUMENT;
        }
        match Synthesizer::from_model(&s.session.model()) {
            Ok(synthesizer) => {
                // SAFETY: non-null and writable (caller's contract).
                unsafe { *out = Box::into_raw(Box::new(AetherSynthesizer { synthesizer, json: CString::default() })) };
                AETHER_OK
            }
            Err(e) => error_code(&e),
        }
    })
}

/// A reply in text and speech from an LFM3-Audio session
/// ([`aether_open_audio`], its mmproj with the speech generator): the
/// model card's voice chat, text and speech interleaved. `on_text` gets the
/// text's pieces, `on_audio` the speech (24 kHz) as it is made, both with
/// `user`; either returning 0 stops it (still `AETHER_OK`). Without a
/// system message the card's is added. `temperature`, `top_p`, `seed` and
/// `aether_set_sampling` sample the text (`temperature` < 0: greedy, the
/// card's); the speech is sampled as the card says. `max_tokens` caps the
/// reply's text tokens and 80 ms frames together. The session's cache is
/// replaced. `stats` may be null.
///
/// # Safety
/// As [`aether_chat_audio`]; `on_audio` a valid function.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn aether_chat_speech(
    session: *mut AetherSession,
    msgs: *const AetherAudioMessage,
    n: usize,
    temperature: f32,
    top_p: f32,
    max_tokens: u32,
    seed: u64,
    on_text: AetherTokenCallback,
    on_audio: Option<AetherAudioCallback>,
    user: *mut c_void,
    stats: *mut AetherStatsV2,
) -> c_int {
    guard(|| {
        let Some(on_audio) = on_audio else {
            set_error("on_audio is null");
            return AETHER_ERR_ARGUMENT;
        };
        // SAFETY: caller's contract.
        let (s, messages) = match unsafe { (session_arg(session), audio_messages_arg(msgs, n)) } {
            (Ok(s), Ok(m)) => (s, m),
            (Err(code), _) | (_, Err(code)) => return code,
        };
        let mut opts = options(s, temperature, top_p, max_tokens, seed);
        if temperature < 0.0 {
            opts.temperature = Some(0.0);
        }
        let speech = SpeakOptions { seed: seed.max(1), ..Default::default() };
        let r = s.session.chat_speech(&messages, &opts, &speech, &mut |e| match e {
            SpeechEvent::Text(b) => on_text(b.as_ptr(), b.len(), user) != 0,
            SpeechEvent::Audio(a) => on_audio(a.as_ptr(), a.len(), user) != 0,
        });
        match r {
            Ok(st) => {
                s.last = st.clone();
                // SAFETY: caller's contract.
                unsafe { write_stats(&st, stats) }
            }
            Err(e) => error_code(&e),
        }
    })
}

/// Frees a synthesizer. Null is allowed (does nothing).
///
/// # Safety
/// `s` must come from `aether_synthesizer_open` and not have been closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_synthesizer_close(s: *mut AetherSynthesizer) {
    let _ = guard(|| {
        if !s.is_null() {
            // SAFETY: created by Box::into_raw in `aether_synthesizer_open`, freed once.
            drop(unsafe { Box::from_raw(s) });
        }
        AETHER_OK
    });
}

/// Frees a session. Null is allowed (does nothing).
///
/// # Safety
/// `session` must come from `aether_open` and not have been closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_close(session: *mut AetherSession) {
    let _ = guard(|| {
        if !session.is_null() {
            // SAFETY: created by Box::into_raw in `open`, freed once.
            drop(unsafe { Box::from_raw(session) });
        }
        AETHER_OK
    });
}

// ------------------------------------------------------------------ duplex

/// A full-duplex conversation ([`aether_duplex_open`]): 16 kHz mono in,
/// 24 kHz out, one 80 ms step at a time, on the CPU.
pub struct AetherDuplex {
    session: DuplexSession,
    /// The callback returned 0: the caller stopped it.
    stopped: bool,
    /// Where the LM's steps run: `AETHER_DUPLEX_CPU`, `_GPU` or `_DSP`.
    device: c_int,
}

/// [`AetherDuplexOptions::device`]: the GPU where this build and phone have
/// it, else the CPU (the default).
pub const AETHER_DUPLEX_AUTO: c_int = 0;
/// The LM's steps on the CPU, on `cores`.
pub const AETHER_DUPLEX_CPU: c_int = 1;
/// The LM's steps on the GPU (Vulkan), the ear and the speech on the CPU's
/// cores: on the iQOO 13 the fastest and the least energy a frame
/// (plans/lfm3-duplex.md L8).
pub const AETHER_DUPLEX_GPU: c_int = 2;
/// The LM's steps on the Hexagon DSP (`dsp_dir`), the ear and the speech on
/// the CPU's cores.
pub const AETHER_DUPLEX_DSP: c_int = 3;

/// What [`aether_duplex_open`] runs with. Fill it with
/// [`aether_duplex_options_default`], then change fields; `size` says how
/// many bytes the caller has, so fields can be added at the end.
#[repr(C)]
pub struct AetherDuplexOptions {
    pub size: usize,
    /// The conversation's context in tokens; 0: 4096 (about 2.7 minutes at
    /// 25 rows a second; `-c`/`--ctx-size` in the CLI).
    pub context: u32,
    /// `AETHER_KV_F32`, `AETHER_KV_F16` or `AETHER_KV_Q8_0`.
    pub kv_cache: c_int,
    /// The cores, as [`aether_open`]'s `cores`; null or "" leaves it to the
    /// model (one unpinned thread).
    pub cores: *const c_char,
    /// The sampler's seed; -1 (default): the sidecar's, which is the
    /// reference's 0 (a seed too); 0 or more: that seed.
    pub seed: i64,
    /// An answer opens above this `p_start`; negative: the sidecar's.
    pub start_over: f32,
    /// A frame ends the speech at this `r` or above; negative: the sidecar's.
    pub end_over: f32,
    /// A murmur's gain; negative: the sidecar's.
    pub bc_gain: f32,
    /// The text sampler's repetition penalty; negative: the sidecar's.
    pub text_penalty: f32,
    /// The speech samplers' top-k; -1: the sidecar's; 0 is the argmax, the
    /// reference's test input.
    pub speech_top_k: c_int,
    /// Murmurs: -1 (default) the sidecar's (on), 0 off, 1 on.
    pub backchannels: c_int,
    /// Where the LM's steps run: `AETHER_DUPLEX_AUTO` (default: the GPU
    /// where it opens, else the CPU), `_CPU`, `_GPU` or `_DSP`. On the GPU
    /// and the DSP `cores` and `kv_cache` are unused (they keep their own
    /// f32 cache; the ear and the speech run on all the CPU's cores).
    pub device: c_int,
    /// `AETHER_DUPLEX_DSP`'s writable directory for the DSP library, as
    /// [`aether_open_dsp`]'s `dir`.
    pub dsp_dir: *const c_char,
}

impl Default for AetherDuplexOptions {
    fn default() -> AetherDuplexOptions {
        AetherDuplexOptions {
            size: size_of::<AetherDuplexOptions>(),
            context: 0,
            kv_cache: AETHER_KV_F32,
            cores: std::ptr::null(),
            seed: -1,
            start_over: -1.0,
            end_over: -1.0,
            bc_gain: -1.0,
            text_penalty: -1.0,
            speech_top_k: -1,
            backchannels: -1,
            device: AETHER_DUPLEX_AUTO,
            dsp_dir: std::ptr::null(),
        }
    }
}

/// Fills `out` with the defaults of [`AetherDuplexOptions`].
///
/// # Safety
/// `out` null or writable for `size_of(AetherDuplexOptions)` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_duplex_options_default(out: *mut AetherDuplexOptions) {
    if !out.is_null() {
        // SAFETY: writable (caller's contract).
        unsafe { out.write(AetherDuplexOptions::default()) };
    }
}

/// The options argument: `null` is the defaults, else the caller's struct
/// (read only up to its `size`, so an older header keeps working).
///
/// # Safety
/// `o` null or pointing to at least `o.size` readable bytes.
unsafe fn duplex_options_arg(o: *const AetherDuplexOptions) -> Result<AetherDuplexOptions, c_int> {
    if o.is_null() {
        return Ok(AetherDuplexOptions::default());
    }
    // SAFETY: the size field is readable (caller's contract).
    let size = unsafe { o.cast::<usize>().read_unaligned() };
    if size < size_of::<usize>() {
        set_error(format!("options.size is {size}; set it to sizeof(AetherDuplexOptions)"));
        return Err(AETHER_ERR_ARGUMENT);
    }
    let mut v = AetherDuplexOptions::default();
    let n = size.min(size_of::<AetherDuplexOptions>());
    // SAFETY: `n` <= both sizes; `o` holds `size` >= `n` readable bytes.
    unsafe { std::ptr::copy_nonoverlapping(o.cast::<u8>(), (&mut v as *mut AetherDuplexOptions).cast::<u8>(), n) };
    Ok(v)
}

/// One event of a step, as a JSON object, with the audio's samples when
/// there are any (`pcm`, `n_pcm` at 24 kHz mono; null and 0 otherwise):
///
/// - `{"type":"listening","frame":F,"p_start":P,"p_audio_start":A,"p_bc":B,
///   "started":x,"backchannel":x}`
/// - `{"type":"audio","samples":N}` (the step's speech or murmur frame)
/// - `{"type":"text","token":T}` (a reply token)
/// - `{"type":"turn_start","frame":F,"backchannel":x}`
/// - `{"type":"turn_end","start":S,"end":E|null,"backchannel":x,
///   "by_itself":x,"r":R}` (`r` and `end` null when there is none)
///
/// `event` is only valid during the call; return non-zero to continue, 0 to
/// stop the conversation (later pushes do nothing).
pub type AetherDuplexCallback = extern "C" fn(event: *const c_char, pcm: *const f32, n_pcm: usize, user: *mut c_void) -> c_int;

/// The JSON of one event ([`aether_duplex_push`]'s callback). Audio carries
/// its sample count; the samples are the callback's `pcm`.
fn duplex_event_json(e: &DuplexEvent) -> String {
    let num = |v: f32| if v.is_finite() { format!("{v}") } else { "null".to_string() };
    match e {
        DuplexEvent::Audio(samples) => format!("{{\"type\":\"audio\",\"samples\":{}}}", samples.len()),
        DuplexEvent::Text(token) => format!("{{\"type\":\"text\",\"token\":{token}}}"),
        DuplexEvent::TurnStart { frame, backchannel } => {
            format!("{{\"type\":\"turn_start\",\"frame\":{frame},\"backchannel\":{backchannel}}}")
        }
        DuplexEvent::TurnEnd { start, end, backchannel, by_itself, r } => format!(
            "{{\"type\":\"turn_end\",\"start\":{start},\"end\":{},\"backchannel\":{backchannel},\"by_itself\":{by_itself},\"r\":{}}}",
            end.map_or_else(|| "null".to_string(), |v| v.to_string()),
            num(*r)
        ),
        DuplexEvent::Listening(l) => format!(
            "{{\"type\":\"listening\",\"frame\":{},\"p_start\":{},\"p_audio_start\":{},\"p_bc\":{},\"started\":{},\"backchannel\":{}}}",
            l.frame,
            num(l.p_start),
            num(l.p_audio_start),
            num(l.p_bc),
            l.started,
            l.backchannel
        ),
    }
}

/// Hands `events` to `cb` in order; false when the callback asked to stop.
fn duplex_deliver(events: Vec<DuplexEvent>, cb: AetherDuplexCallback, user: *mut c_void) -> bool {
    for e in events {
        let json = CString::new(duplex_event_json(&e)).unwrap_or_default();
        let (pcm, n) = match &e {
            DuplexEvent::Audio(samples) => (samples.as_ptr(), samples.len()),
            _ => (std::ptr::null(), 0),
        };
        if cb(json.as_ptr(), pcm, n, user) == 0 {
            return false;
        }
    }
    true
}

/// # Safety
/// `d` null or a live handle from [`aether_duplex_open`].
unsafe fn duplex_arg<'a>(d: *mut AetherDuplex) -> Result<&'a mut AetherDuplex, c_int> {
    if d.is_null() {
        set_error("duplex is null");
        return Err(AETHER_ERR_ARGUMENT);
    }
    // SAFETY: caller's contract.
    Ok(unsafe { &mut *d })
}

/// Opens a full-duplex conversation on an LFM3-Audio GGUF with its audio
/// mmproj and the reference's sidecar (`duplex.json`, next to
/// `earhead.safetensors`). On the device `opts.device` names (by default the
/// GPU where it opens, else the CPU), one conversation per handle, one call
/// at a time. The weights, the clips and the ear head are the reference's
/// non-commercial duplex release (docs/duplex.md): an app must load the
/// user's own files and bundle none.
///
/// # Safety
/// `model`, `mmproj` and `sidecar` NUL-terminated UTF-8; `opts` null or as
/// [`AetherDuplexOptions`]; `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_duplex_open(
    model: *const c_char,
    mmproj: *const c_char,
    sidecar: *const c_char,
    opts: *const AetherDuplexOptions,
    out: *mut *mut AetherDuplex,
) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let path = match unsafe { str_arg(model, "model") } {
            Ok(v) => v,
            Err(code) => return code,
        };
        // SAFETY: caller's contract.
        let mmproj = match unsafe { str_arg(mmproj, "mmproj") } {
            Ok(v) => v,
            Err(code) => return code,
        };
        // SAFETY: caller's contract.
        let sidecar = match unsafe { str_arg(sidecar, "sidecar") } {
            Ok(v) => v,
            Err(code) => return code,
        };
        if out.is_null() {
            set_error("out is null");
            return AETHER_ERR_ARGUMENT;
        }
        // SAFETY: caller's contract.
        let o = match unsafe { duplex_options_arg(opts) } {
            Ok(o) => o,
            Err(code) => return code,
        };
        let kv_cache = match o.kv_cache {
            AETHER_KV_F32 => KvCache::F32,
            AETHER_KV_F16 => KvCache::F16,
            AETHER_KV_Q8_0 => KvCache::Q8_0,
            v => {
                set_error(format!("kv_cache {v}: AETHER_KV_F32, AETHER_KV_F16 or AETHER_KV_Q8_0"));
                return AETHER_ERR_ARGUMENT;
            }
        };
        // SAFETY: caller's contract.
        let cores = match unsafe { cores_arg(o.cores) } {
            Ok(c) => c,
            Err(code) => return code,
        };
        let dsp_dir = match o.device {
            AETHER_DUPLEX_DSP if o.dsp_dir.is_null() => {
                set_error("AETHER_DUPLEX_DSP needs dsp_dir");
                return AETHER_ERR_ARGUMENT;
            }
            // SAFETY: caller's contract.
            AETHER_DUPLEX_DSP => match unsafe { str_arg(o.dsp_dir, "dsp_dir") } {
                Ok(d) => Some(PathBuf::from(d)),
                Err(code) => return code,
            },
            AETHER_DUPLEX_AUTO | AETHER_DUPLEX_CPU | AETHER_DUPLEX_GPU => None,
            v => {
                set_error(format!("device {v}: AETHER_DUPLEX_AUTO, _CPU, _GPU or _DSP"));
                return AETHER_ERR_ARGUMENT;
            }
        };
        let context = if o.context == 0 { 4096 } else { o.context as usize };
        let dup = DuplexOptions {
            seed: (o.seed >= 0).then_some(o.seed as u64),
            start_over: (o.start_over >= 0.0).then_some(o.start_over),
            end_over: (o.end_over >= 0.0).then_some(o.end_over),
            backchannels: o.backchannels != 0,
            bc_gain: (o.bc_gain >= 0.0).then_some(o.bc_gain),
            text_penalty: (o.text_penalty >= 0.0).then_some(o.text_penalty),
            // 0 is the argmax, as the header says: the engine's top-k of 1.
            speech_top_k: (o.speech_top_k >= 0).then_some((o.speech_top_k as usize).max(1)),
            offset: 1,
        };
        let open = |backend: Backend| {
            let load = LoadOptions { backend, context, mmproj: Some(PathBuf::from(mmproj)), kv_cache, ..Default::default() };
            DuplexSession::open(&Model::load(path, &load)?, sidecar, &dup)
        };
        let cpu = || Backend::Cpu { cores: cores.clone() };
        let opened = match o.device {
            // A GPU that fails to open (no `vulkan` in this build, no
            // Vulkan or int8 dot products on the phone) leaves the CPU.
            AETHER_DUPLEX_AUTO => open(Backend::Gpu).map(|s| (s, AETHER_DUPLEX_GPU)).or_else(|_| open(cpu()).map(|s| (s, AETHER_DUPLEX_CPU))),
            AETHER_DUPLEX_CPU => open(cpu()).map(|s| (s, AETHER_DUPLEX_CPU)),
            AETHER_DUPLEX_GPU => open(Backend::Gpu).map(|s| (s, AETHER_DUPLEX_GPU)),
            _ => open(Backend::Dsp { dir: dsp_dir, threads: 6 }).map(|s| (s, AETHER_DUPLEX_DSP)),
        };
        let (session, device) = match opened {
            Ok(v) => v,
            Err(e) => return error_code(&e),
        };
        // SAFETY: writable (caller's contract).
        unsafe { *out = Box::into_raw(Box::new(AetherDuplex { session, stopped: false, device })) };
        AETHER_OK
    })
}

/// Feeds `n` samples of 16 kHz mono PCM in [-1, 1] and hands every event of
/// the 80 ms steps they complete to `cb`, in order (the contract is
/// [`AetherDuplexCallback`]). A push may carry any number of samples; the
/// session buffers its 80 ms rows. After the model closes the conversation
/// or fills its context ([`aether_duplex_done`]) later pushes do nothing.
///
/// # Safety
/// `d` as [`aether_duplex_open`]; `samples` `n` readable floats (null only
/// when `n` is 0); `cb` a valid callback.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_duplex_push(d: *mut AetherDuplex, samples: *const f32, n: usize, cb: Option<AetherDuplexCallback>, user: *mut c_void) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let d = match unsafe { duplex_arg(d) } {
            Ok(d) => d,
            Err(code) => return code,
        };
        let Some(cb) = cb else {
            set_error("cb is null");
            return AETHER_ERR_ARGUMENT;
        };
        if n > 0 && samples.is_null() {
            set_error("samples is null");
            return AETHER_ERR_ARGUMENT;
        }
        if d.stopped {
            return AETHER_OK;
        }
        // SAFETY: `n` readable samples (caller's contract).
        let input = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(samples, n) } };
        let events = match d.session.push(input) {
            Ok(e) => e,
            Err(e) => return error_code(&e),
        };
        if !duplex_deliver(events, cb, user) {
            d.stopped = true;
        }
        AETHER_OK
    })
}

/// The end of the audio: the codec's held-back tail, the turns still open,
/// and nothing after. Idempotent; the events go to `cb` as in
/// [`aether_duplex_push`].
///
/// # Safety
/// As [`aether_duplex_push`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_duplex_finish(d: *mut AetherDuplex, cb: Option<AetherDuplexCallback>, user: *mut c_void) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let d = match unsafe { duplex_arg(d) } {
            Ok(d) => d,
            Err(code) => return code,
        };
        let Some(cb) = cb else {
            set_error("cb is null");
            return AETHER_ERR_ARGUMENT;
        };
        if d.stopped {
            return AETHER_OK;
        }
        let events = match d.session.finish() {
            Ok(e) => e,
            Err(e) => return error_code(&e),
        };
        if !duplex_deliver(events, cb, user) {
            d.stopped = true;
        }
        AETHER_OK
    })
}

/// The frame index of the next step (the reference's `seq.k`): after a run,
/// the conversation's length in 80 ms frames. 0 for null.
///
/// # Safety
/// `d` null or as [`aether_duplex_open`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_duplex_frame(d: *const AetherDuplex) -> u32 {
    if d.is_null() {
        return 0;
    }
    // SAFETY: caller's contract.
    let d = unsafe { &*d };
    d.session.frame().min(u32::MAX as usize) as u32
}

/// Whether the conversation is over (the model closed the turn, the
/// context is full but its last 256 positions, or the callback returned 0).
/// 1 when it is, 0 otherwise or for null. Call [`aether_duplex_finish`] then
/// for the tail and the open turns.
///
/// # Safety
/// `d` null or as [`aether_duplex_open`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_duplex_done(d: *const AetherDuplex) -> c_int {
    if d.is_null() {
        return 0;
    }
    // SAFETY: caller's contract.
    let d = unsafe { &*d };
    c_int::from(d.stopped || d.session.is_closed() || d.session.is_full())
}

/// [`aether_duplex_ended`]: the conversation still runs.
pub const AETHER_DUPLEX_RUNNING: c_int = 0;
/// [`aether_duplex_ended`]: the model closed the turn (`<|im_end|>`).
pub const AETHER_DUPLEX_CLOSED: c_int = 1;
/// [`aether_duplex_ended`]: the context is full but its last 256 positions.
pub const AETHER_DUPLEX_FULL: c_int = 2;
/// [`aether_duplex_ended`]: the callback returned 0.
pub const AETHER_DUPLEX_STOPPED: c_int = 3;

/// Why the conversation is over: `AETHER_DUPLEX_RUNNING` (it is not),
/// `AETHER_DUPLEX_CLOSED`, `AETHER_DUPLEX_FULL` or `AETHER_DUPLEX_STOPPED`
/// (the first that happened wins: a conversation that the callback stopped
/// and that is also full says `STOPPED` only if the callback came first).
/// `AETHER_DUPLEX_RUNNING` for null.
///
/// # Safety
/// `d` null or as [`aether_duplex_open`]; not during another call on `d`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_duplex_ended(d: *const AetherDuplex) -> c_int {
    if d.is_null() {
        return AETHER_DUPLEX_RUNNING;
    }
    // SAFETY: caller's contract.
    let d = unsafe { &*d };
    if d.stopped {
        AETHER_DUPLEX_STOPPED
    } else if d.session.is_closed() {
        AETHER_DUPLEX_CLOSED
    } else if d.session.is_full() {
        AETHER_DUPLEX_FULL
    } else {
        AETHER_DUPLEX_RUNNING
    }
}

/// The LM positions the conversation has used: about 25 a second. It ends at
/// [`aether_duplex_context`] less 256, so the two give the time left. 0 for
/// null.
///
/// # Safety
/// `d` null or as [`aether_duplex_open`]; not during another call on `d`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_duplex_positions(d: *const AetherDuplex) -> u32 {
    if d.is_null() {
        return 0;
    }
    // SAFETY: caller's contract.
    let d = unsafe { &*d };
    d.session.positions().min(u32::MAX as usize) as u32
}

/// Where the conversation's LM steps run: `AETHER_DUPLEX_CPU`, `_GPU` or
/// `_DSP` (what `AETHER_DUPLEX_AUTO` chose). 0 for null.
///
/// # Safety
/// `d` null or as [`aether_duplex_open`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_duplex_device(d: *const AetherDuplex) -> c_int {
    if d.is_null() {
        return 0;
    }
    // SAFETY: caller's contract.
    unsafe { &*d }.device
}

/// The LM positions the conversation may use (the options' `context`). 0
/// for null.
///
/// # Safety
/// `d` null or as [`aether_duplex_open`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_duplex_context(d: *const AetherDuplex) -> u32 {
    if d.is_null() {
        return 0;
    }
    // SAFETY: caller's contract.
    let d = unsafe { &*d };
    d.session.context().min(u32::MAX as usize) as u32
}

/// A turn's tokens as text, as the CLI's `--json` writes it: the speech
/// markers and the turn's end tokens dropped, the bytes UTF-8. `*n_bytes`
/// is the length needed; `buf` of `cap` bytes receives them (`cap` smaller
/// is `AETHER_ERR_ARGUMENT`).
///
/// # Safety
/// `d` as [`aether_duplex_open`]; `tokens` `n` readable ids; `buf` null or
/// `cap` writable bytes; `n_bytes` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_duplex_detokenize(d: *mut AetherDuplex, tokens: *const u32, n: usize, buf: *mut u8, cap: usize, n_bytes: *mut usize) -> c_int {
    guard(|| {
        // SAFETY: caller's contract.
        let d = match unsafe { duplex_arg(d) } {
            Ok(d) => d,
            Err(code) => return code,
        };
        if n_bytes.is_null() || (tokens.is_null() && n > 0) {
            set_error(if n_bytes.is_null() { "n_bytes is null" } else { "tokens is null" });
            return AETHER_ERR_ARGUMENT;
        }
        // SAFETY: `n` readable ids (caller's contract).
        let ids = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(tokens, n) } };
        let text = match d.session.detokenize(ids) {
            Ok(t) => t,
            Err(e) => return error_code(&e),
        };
        let bytes = text.as_bytes();
        // SAFETY: writable (caller's contract).
        unsafe { *n_bytes = bytes.len() };
        // SAFETY: caller's contract.
        match unsafe { out_slice(buf, cap, bytes.len(), "buf") } {
            Ok(out) => {
                out.copy_from_slice(bytes);
                AETHER_OK
            }
            Err(code) => code,
        }
    })
}

/// Frees a conversation. Null is allowed (does nothing).
///
/// # Safety
/// `d` must come from [`aether_duplex_open`] and not have been closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aether_duplex_close(d: *mut AetherDuplex) {
    let _ = guard(|| {
        if !d.is_null() {
            // SAFETY: created by Box::into_raw in `aether_duplex_open`, freed once.
            drop(unsafe { Box::from_raw(d) });
        }
        AETHER_OK
    });
}

// The library's test helpers, compiled into this crate for its tests only:
// `golden` finds testdata at the workspace root (`../..`).
#[cfg(test)]
#[path = "../../aether/src/testutil.rs"]
#[allow(dead_code)] // this crate's tests use only `golden`
mod testutil;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{golden, host_golden};

    /// F5 through C: the same transcript as the Rust API, and the
    /// refusals as error codes.
    #[test]
    fn c_abi_transcribe() {
        let (Some(dir), Some(wav)) = (golden("models/whisper-tiny"), golden("audio/jfk.wav")) else { return };
        let bytes = std::fs::read(wav).unwrap();
        // jfk.wav: 16-bit mono PCM at 16 kHz in its `data` chunk (after a
        // LIST chunk; the CLI's reader parses WAV in general).
        assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 16000);
        let at = bytes.windows(4).position(|w| w == b"data").unwrap();
        let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let pcm: Vec<f32> = bytes[at + 8..at + 8 + len].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect();
        let want = Transcriber::load(&dir, &Backend::Cpu { cores: Some(vec![0, 1]) })
            .unwrap()
            .transcribe(&Audio::new(16000, pcm.clone()).unwrap(), &TranscribeOptions { language: Some("en".into()), ..Default::default() })
            .unwrap();
        let (cdir, cores, en, xx) = (CString::new(dir.to_str().unwrap()).unwrap(), CString::new("0-1").unwrap(), c"en", c"xx");
        let mut t = std::ptr::null_mut();
        let mut json: *const c_char = std::ptr::null();
        // SAFETY: valid strings and pointers; the handle is closed once.
        unsafe {
            assert_eq!(aether_transcriber_open(cdir.as_ptr(), cores.as_ptr(), &mut t), AETHER_OK);
            assert_eq!(aether_transcribe(t, pcm.as_ptr(), pcm.len(), 16000, en.as_ptr(), 0, &mut json), AETHER_OK);
            let got = CStr::from_ptr(json).to_str().unwrap();
            let text_of = |j: &str| j.split("\"language\"").next().unwrap().to_string();
            assert_eq!(text_of(got), text_of(&want.to_json()), "{got}");
            assert!(got.contains("\"language\": \"en\"") && got.contains("\"segments\": [{\"start\": 0.0, \"end\": "), "{got}");
            assert_eq!(aether_transcribe(t, pcm.as_ptr(), pcm.len(), 8000, en.as_ptr(), 0, &mut json), AETHER_ERR_ARGUMENT);
            assert_eq!(aether_transcribe(t, pcm.as_ptr(), pcm.len(), 16000, xx.as_ptr(), 0, &mut json), AETHER_ERR_ARGUMENT);
            assert_eq!(aether_transcribe(t, std::ptr::null(), 0, 16000, std::ptr::null(), 0, &mut json), AETHER_ERR_ARGUMENT);
            assert_eq!(aether_transcribe(std::ptr::null_mut(), pcm.as_ptr(), pcm.len(), 16000, std::ptr::null(), 0, &mut json), AETHER_ERR_ARGUMENT);
            aether_transcriber_close(t);
            aether_transcriber_close(std::ptr::null_mut());
            let missing = c"/nonexistent/whisper";
            assert_eq!(aether_transcriber_open(missing.as_ptr(), std::ptr::null(), &mut t), AETHER_ERR_LOAD);
        }
    }

    /// The same through Moonshine Streaming tiny, which the C ABI picks up
    /// through `Transcriber` (one segment, en, no translation).
    #[test]
    fn c_abi_moonshine_transcribe() {
        let (Some(dir), Some(wav)) = (golden("models/moonshine-streaming-tiny"), golden("audio/jfk.wav")) else { return };
        let bytes = std::fs::read(wav).unwrap();
        let at = bytes.windows(4).position(|w| w == b"data").unwrap();
        let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let pcm: Vec<f32> = bytes[at + 8..at + 8 + len].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect();
        let want = Transcriber::load(&dir, &Backend::Cpu { cores: Some(vec![0, 1]) })
            .unwrap()
            .transcribe(&Audio::new(16000, pcm.clone()).unwrap(), &TranscribeOptions { language: Some("en".into()), ..Default::default() })
            .unwrap();
        let (cdir, cores, en) = (CString::new(dir.to_str().unwrap()).unwrap(), CString::new("0-1").unwrap(), c"en");
        let mut t = std::ptr::null_mut();
        let mut json: *const c_char = std::ptr::null();
        // SAFETY: valid strings and pointers; the handle is closed once.
        unsafe {
            assert_eq!(aether_transcriber_open(cdir.as_ptr(), cores.as_ptr(), &mut t), AETHER_OK);
            assert_eq!(aether_transcribe(t, pcm.as_ptr(), pcm.len(), 16000, en.as_ptr(), 0, &mut json), AETHER_OK);
            let got = CStr::from_ptr(json).to_str().unwrap();
            let text_of = |j: &str| j.split("\"language\"").next().unwrap().to_string();
            assert_eq!(text_of(got), text_of(&want.to_json()), "{got}");
            assert!(got.contains("\"language\": \"en\"") && got.contains("\"segments\": [{\"start\": 0.0, \"end\": "), "{got}");
            assert_eq!(aether_transcribe(t, pcm.as_ptr(), pcm.len(), 8000, en.as_ptr(), 0, &mut json), AETHER_ERR_ARGUMENT);
            aether_transcriber_close(t);
        }
    }

    extern "C" fn collect_audio(samples: *const f32, n: usize, user: *mut c_void) -> c_int {
        // SAFETY: `user` is the &mut Vec<f32> passed below; samples/n valid.
        let out = unsafe { &mut *(user as *mut Vec<f32>) };
        out.extend_from_slice(unsafe { std::slice::from_raw_parts(samples, n) });
        1
    }

    extern "C" fn first_chunk_only(_: *const f32, _: usize, _: *mut c_void) -> c_int {
        0
    }

    /// G5 through C: the same audio as the Rust API (greedy), the info
    /// JSON, a callback that stops, and refusals.
    #[test]
    fn c_abi_speak() {
        let Some(dir) = host_golden("Qwen3-TTS-12Hz-0.6B-CustomVoice") else { return };
        let text = "Hello! This is a quick test of the speech engine.";
        let opts = SpeakOptions { voice: Some("ryan".into()), language: Some("en".into()), temperature: Some(0.0), ..Default::default() };
        let want = Synthesizer::load(&dir, &Backend::Cpu { cores: None }).unwrap().speak(text, &opts, &mut |_| true).unwrap();
        let cdir = CString::new(dir.to_str().unwrap()).unwrap();
        let (ctext, ryan, en) = (CString::new(text).unwrap(), c"ryan", c"en");
        let mut s = std::ptr::null_mut();
        let mut got: Vec<f32> = Vec::new();
        let mut json: *const c_char = std::ptr::null();
        // SAFETY: valid strings and pointers; the handle is closed once.
        unsafe {
            assert_eq!(aether_synthesizer_open(cdir.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), &mut s), AETHER_OK);
            assert_eq!(aether_synthesizer_info(s, &mut json), AETHER_OK);
            let info = CStr::from_ptr(json).to_str().unwrap();
            assert!(info.contains("\"ryan\"") && info.contains("\"english\"") && info.ends_with("\"sample_rate\": 24000}"), "{info}");
            let user = &mut got as *mut Vec<f32> as *mut c_void;
            assert_eq!(aether_speak(s, ctext.as_ptr(), ryan.as_ptr(), en.as_ptr(), 0.0, 1, Some(collect_audio), user), AETHER_OK);
            assert_eq!(got, want.samples);
            assert_eq!(aether_speak(s, ctext.as_ptr(), ryan.as_ptr(), en.as_ptr(), 0.0, 1, Some(first_chunk_only), std::ptr::null_mut()), AETHER_OK);
            let nobody = c"nobody";
            assert_eq!(aether_speak(s, ctext.as_ptr(), nobody.as_ptr(), en.as_ptr(), 0.0, 1, Some(collect_audio), user), AETHER_ERR_ARGUMENT);
            assert_eq!(aether_speak(s, c"".as_ptr(), std::ptr::null(), std::ptr::null(), -1.0, 0, Some(collect_audio), user), AETHER_ERR_ARGUMENT);
            assert_eq!(aether_speak(s, ctext.as_ptr(), std::ptr::null(), std::ptr::null(), -1.0, 0, None, user), AETHER_ERR_ARGUMENT);
            assert_eq!(
                aether_speak(std::ptr::null_mut(), ctext.as_ptr(), std::ptr::null(), std::ptr::null(), -1.0, 0, Some(collect_audio), user),
                AETHER_ERR_ARGUMENT
            );
            aether_synthesizer_close(s);
            aether_synthesizer_close(std::ptr::null_mut());
        }
    }

    extern "C" fn collect(bytes: *const u8, len: usize, user: *mut c_void) -> c_int {
        // SAFETY: `user` is the &mut Vec<u8> passed below; bytes/len valid.
        let out = unsafe { &mut *(user as *mut Vec<u8>) };
        out.extend_from_slice(unsafe { std::slice::from_raw_parts(bytes, len) });
        1
    }

    /// Through the C ABI exactly as C would call it: load, generate greedy
    /// llama2.c text, check errors are reported, close.
    #[test]
    fn c_abi_round_trip() {
        let Some(model) = golden("models/stories15M/stories15M.bin") else { return };
        let path = CString::new(model.to_str().unwrap()).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        unsafe {
            assert_eq!(aether_open(path.as_ptr(), std::ptr::null(), 256, &mut s), AETHER_OK);
            let mut out = Vec::<u8>::new();
            let mut stats = AetherStats::default();
            let prompt = CString::new("Once upon a time").unwrap();
            let code = aether_generate(s, prompt.as_ptr(), 0, 0.0, 0.9, 60, 1, collect, &mut out as *mut _ as *mut c_void, &mut stats);
            assert_eq!(code, AETHER_OK);
            // llama2.c's greedy text minus the echoed prompt: 60 tokens after
            // the 5 of the prompt (llama2.c's -n 64 counts positions).
            let want = std::fs::read_to_string(golden("stories15M/greedy.txt").unwrap()).unwrap();
            assert_eq!(String::from_utf8(out).unwrap(), want.trim_end().trim_start_matches("Once upon a time"));
            assert_eq!(stats.prefill_tokens, 5);
            // Prompt lookup decoding gives the same greedy text.
            assert_eq!(aether_set_lookup(s, 4, 1), AETHER_OK);
            let mut out = Vec::<u8>::new();
            assert_eq!(aether_generate(s, prompt.as_ptr(), 0, 0.0, 0.9, 60, 1, collect, &mut out as *mut _ as *mut c_void, &mut stats), AETHER_OK);
            assert_eq!(String::from_utf8(out).unwrap(), want.trim_end().trim_start_matches("Once upon a time"));
            assert_eq!(aether_set_lookup(s, 4, 0), AETHER_ERR_ARGUMENT);
            // Errors come back as codes plus a message, never as a panic.
            let bad = CString::new("/nonexistent/model.gguf").unwrap();
            let mut s2: *mut AetherSession = std::ptr::null_mut();
            assert_eq!(aether_open(bad.as_ptr(), std::ptr::null(), 256, &mut s2), AETHER_ERR_LOAD);
            assert!(CStr::from_ptr(aether_last_error()).to_str().unwrap().contains("nonexistent"));
            assert_eq!(aether_last_error_code(), AETHER_ERR_LOAD);
            assert_eq!(aether_generate(s, std::ptr::null(), 0, 0.0, 0.9, 8, 1, collect, std::ptr::null_mut(), std::ptr::null_mut()), AETHER_ERR_ARGUMENT);
            // A model that is not a decision model cannot answer one.
            let req = CString::new(r#"{"state": 1, "questions": {"q": {"type": "noul"}}}"#).unwrap();
            let mut json: *const c_char = std::ptr::null();
            assert_eq!(aether_decide(s, req.as_ptr(), &mut json), AETHER_ERR_UNSUPPORTED);
            assert!(CStr::from_ptr(aether_last_error()).to_str().unwrap().contains("not a decision model"));
            aether_close(s);
        }
    }

    /// `aether_open_kv` with an f16 cache: stories15M's greedy text is still
    /// llama2.c's (whose cache is f32; no near-tie in these 60 tokens), and
    /// an unknown format is an argument error.
    #[test]
    fn c_abi_open_kv() {
        let Some(model) = golden("models/stories15M/stories15M.bin") else { return };
        let path = CString::new(model.to_str().unwrap()).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        unsafe {
            assert_eq!(aether_open_kv(path.as_ptr(), std::ptr::null(), 256, 7, &mut s), AETHER_ERR_ARGUMENT);
            assert!(CStr::from_ptr(aether_last_error()).to_str().unwrap().contains("AETHER_KV_F16"));
            // Head size 48: Q8_0 blocks of 32 would straddle heads.
            assert_eq!(aether_open_kv(path.as_ptr(), std::ptr::null(), 256, AETHER_KV_Q8_0, &mut s), AETHER_ERR_UNSUPPORTED);
            assert!(CStr::from_ptr(aether_last_error()).to_str().unwrap().contains("multiples of 32"));
            assert_eq!(aether_open_kv(path.as_ptr(), std::ptr::null(), 256, AETHER_KV_F16, &mut s), AETHER_OK);
            let mut out = Vec::<u8>::new();
            let prompt = CString::new("Once upon a time").unwrap();
            let code = aether_generate(s, prompt.as_ptr(), 0, 0.0, 0.9, 60, 1, collect, &mut out as *mut _ as *mut c_void, std::ptr::null_mut());
            assert_eq!(code, AETHER_OK);
            let want = std::fs::read_to_string(golden("stories15M/greedy.txt").unwrap()).unwrap();
            assert_eq!(String::from_utf8(out).unwrap(), want.trim_end().trim_start_matches("Once upon a time"));
            aether_close(s);
        }
    }

    /// A decision request through the C ABI: the first request of
    /// `testdata/decision/intern-decision-0.8b.jsonl`, whose clear answers
    /// (transformers: billing 0.94, yes 0.54) Q8_0 keeps.
    /// Image decisions through the C ABI: a red disc on blue, drawn here.
    /// The probabilities are checked against the reference in the
    /// library's tests; this checks the calls, the image passing and the
    /// errors.
    /// The icon of the LFM3-VL V0 dump as RGB bytes: `img3.rgb` of
    /// `ref.safetensors` (f32 [40, 40, 3]), read from its JSON header.
    fn lfm3_vl_icon(path: &std::path::Path) -> Vec<u8> {
        let b = std::fs::read(path).unwrap();
        let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
        let header = std::str::from_utf8(&b[8..8 + n]).unwrap();
        let entry = &header[header.find("\"img3.rgb\"").unwrap()..];
        let offs = &entry[entry.find("data_offsets").unwrap()..];
        let nums: Vec<usize> = offs[offs.find('[').unwrap() + 1..offs.find(']').unwrap()].split(',').map(|x| x.trim().parse().unwrap()).collect();
        b[8 + n + nums[0]..8 + n + nums[1]].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as u8).collect()
    }

    /// LFM3-VL V5: chat with a picture through the C ABI (the Q8_0 GGUF and
    /// F16 mmproj an app ships): HF's greedy answer for the V0 icon, the
    /// image's tokens in the prompt length, and the refusals.
    #[test]
    fn c_abi_chat_vision() {
        let (Some(model), Some(mmproj), Some(refp), Some(prompts)) = (
            host_golden("lfm3-vl/gguf/LFM3-VL-2B-Q8_0.gguf"),
            host_golden("lfm3-vl/gguf/mmproj-LFM3-VL-2B-F16.gguf"),
            golden("lfm3-vl/ref.safetensors"),
            golden("lfm3-vl/prompts.json"),
        ) else {
            return;
        };
        let rgb = lfm3_vl_icon(&refp);
        assert_eq!(rgb.len(), 40 * 40 * 3);
        // HF's greedy text for the icon (the last entry of prompts.json).
        let json = std::fs::read_to_string(prompts).unwrap();
        let tail = &json[json.rfind("\"greedy_text\": \"").unwrap() + 16..];
        let want = tail[..tail.find("\"\n").unwrap()].to_string();
        let (path, mm) = (CString::new(model.to_str().unwrap()).unwrap(), CString::new(mmproj.to_str().unwrap()).unwrap());
        let img = AetherImage { width: 40, height: 40, rgb: rgb.as_ptr() };
        let q = c"Describe the image in one sentence.";
        let msgs = [AetherVisionMessage { role: AETHER_ROLE_USER, content: q.as_ptr(), images: &img, n_images: 1 }];
        let mut s: *mut AetherSession = std::ptr::null_mut();
        unsafe {
            assert_eq!(aether_open_vision(path.as_ptr(), mm.as_ptr(), std::ptr::null(), 512, 0, &mut s), AETHER_OK);
            aether_set_thinking(s, 0);
            let mut n = 0usize;
            assert_eq!(aether_chat_vision_prompt_len(s, msgs.as_ptr(), 1, &mut n), AETHER_OK);
            assert_eq!(n, 84, "HF's prompt: 64 image tokens and the text");
            let (mut out, mut st) = (Vec::<u8>::new(), AetherStatsV2 { size: size_of::<AetherStatsV2>(), ..Default::default() });
            let code = aether_chat_vision(s, msgs.as_ptr(), 1, 0.0, 1.0, 32, 1, collect, &mut out as *mut _ as *mut c_void, &mut st);
            assert_eq!(code, AETHER_OK, "{:?}", CStr::from_ptr(aether_last_error()));
            let got = String::from_utf8(out).unwrap();
            assert!(!got.is_empty() && want.starts_with(&got), "{got:?} is not a prefix of HF's {want:?}");
            assert_eq!(st.prefill_tokens as usize, n);
            // A message without pixels, and pictures in an assistant message.
            let bad = AetherImage { width: 40, height: 40, rgb: std::ptr::null() };
            let msgs_bad = [AetherVisionMessage { role: AETHER_ROLE_USER, content: q.as_ptr(), images: &bad, n_images: 1 }];
            assert_eq!(aether_chat_vision_prompt_len(s, msgs_bad.as_ptr(), 1, &mut n), AETHER_ERR_ARGUMENT);
            let msgs_null = [AetherVisionMessage { role: AETHER_ROLE_USER, content: q.as_ptr(), images: std::ptr::null(), n_images: 2 }];
            assert_eq!(aether_chat_vision_prompt_len(s, msgs_null.as_ptr(), 1, &mut n), AETHER_ERR_ARGUMENT);
            let assistant = [AetherVisionMessage { role: AETHER_ROLE_ASSISTANT, content: q.as_ptr(), images: &img, n_images: 1 }];
            assert_eq!(aether_chat_vision_prompt_len(s, assistant.as_ptr(), 1, &mut n), AETHER_ERR_ARGUMENT);
            aether_close(s);
            // Without a vision encoder, pictures are refused; text alone works.
            assert_eq!(aether_open(path.as_ptr(), std::ptr::null(), 512, &mut s), AETHER_OK);
            assert_eq!(aether_chat_vision_prompt_len(s, msgs.as_ptr(), 1, &mut n), AETHER_ERR_UNSUPPORTED);
            assert!(CStr::from_ptr(aether_last_error()).to_str().unwrap().contains("vision encoder"));
            let text = [AetherVisionMessage { role: AETHER_ROLE_USER, content: q.as_ptr(), images: std::ptr::null(), n_images: 0 }];
            assert_eq!(aether_chat_vision_prompt_len(s, text.as_ptr(), 1, &mut n), AETHER_OK);
            aether_close(s);
        }
    }

    /// LFM3-Audio through C: a chat with a clip and the transcriber on the
    /// session's weights give the reference's transcript (the Q8_0 LM and
    /// mmproj answer as HF on this clip, `lfm3_audio_asr_quantized_*`), and
    /// the refusals.
    #[test]
    fn c_abi_chat_audio() {
        let (Some(model), Some(mmproj), Some(wav)) =
            (host_golden("lfm3-audio/gguf/LFM3-Audio-2B-Q8_0.gguf"), host_golden("lfm3-audio/gguf/mmproj-LFM3-Audio-2B-Q8_0.gguf"), golden("audio/jfk.wav"))
        else {
            return;
        };
        let bytes = std::fs::read(wav).unwrap();
        let at = bytes.windows(4).position(|w| w == b"data").unwrap();
        let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let pcm: Vec<f32> = bytes[at + 8..at + 8 + len].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect();
        let want = "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.";
        let (path, mm, cores) = (CString::new(model.to_str().unwrap()).unwrap(), CString::new(mmproj.to_str().unwrap()).unwrap(), c"0-7");
        let clip = AetherAudio { samples: pcm.as_ptr(), n: pcm.len(), rate: 16000 };
        let (sys, empty) = (c"Perform ASR in English.", c"");
        let msgs = [
            AetherAudioMessage { role: AETHER_ROLE_SYSTEM, content: sys.as_ptr(), audio: std::ptr::null(), n_audio: 0 },
            AetherAudioMessage { role: AETHER_ROLE_USER, content: empty.as_ptr(), audio: &clip, n_audio: 1 },
        ];
        let mut s: *mut AetherSession = std::ptr::null_mut();
        let mut t: *mut AetherTranscriber = std::ptr::null_mut();
        let mut json: *const c_char = std::ptr::null();
        // SAFETY: valid strings and pointers; each handle is closed once.
        unsafe {
            assert_eq!(aether_open_audio(path.as_ptr(), mm.as_ptr(), cores.as_ptr(), 512, &mut s), AETHER_OK, "{:?}", CStr::from_ptr(aether_last_error()));
            let mut n = 0usize;
            assert_eq!(aether_chat_audio_prompt_len(s, msgs.as_ptr(), 2, &mut n), AETHER_OK);
            assert_eq!(n, 158, "HF's prompt: 138 audio tokens and the text");
            let (mut out, mut st) = (Vec::<u8>::new(), AetherStatsV2 { size: size_of::<AetherStatsV2>(), ..Default::default() });
            let code = aether_chat_audio(s, msgs.as_ptr(), 2, 0.0, 1.0, 64, 1, collect, &mut out as *mut _ as *mut c_void, &mut st);
            assert_eq!(code, AETHER_OK, "{:?}", CStr::from_ptr(aether_last_error()));
            assert_eq!(String::from_utf8(out).unwrap(), want);
            assert_eq!(st.prefill_tokens as usize, n);
            // The transcriber on the session's weights, alive after it.
            assert_eq!(aether_transcriber_from_session(s, &mut t), AETHER_OK);
            aether_close(s);
            assert_eq!(aether_transcribe(t, pcm.as_ptr(), pcm.len(), 16000, c"en".as_ptr(), 0, &mut json), AETHER_OK);
            let got = CStr::from_ptr(json).to_str().unwrap();
            assert!(got.starts_with(&format!("{{\"text\": \"{want}\", \"language\": \"en\"")), "{got}");
            assert_eq!(aether_transcribe(t, pcm.as_ptr(), pcm.len(), 16000, c"xx".as_ptr(), 0, &mut json), AETHER_ERR_ARGUMENT);
            aether_transcriber_close(t);
            // Refusals: another rate, a clip without samples, audio from
            // the assistant; without the audio encoder, no clips and no
            // transcriber.
            assert_eq!(aether_open_audio(path.as_ptr(), mm.as_ptr(), cores.as_ptr(), 512, &mut s), AETHER_OK);
            // Speech out: the synthesizer on the session's weights, and an
            // interleaved reply.
            let mut syn: *mut AetherSynthesizer = std::ptr::null_mut();
            assert_eq!(aether_synthesizer_from_session(s, &mut syn), AETHER_OK);
            assert_eq!(aether_synthesizer_info(syn, &mut json), AETHER_OK);
            assert!(CStr::from_ptr(json).to_str().unwrap().starts_with("{\"voices\": [\"female\", \"male\"]"));
            extern "C" fn count(_: *const f32, n: usize, user: *mut c_void) -> c_int {
                // SAFETY: `user` is the test's `usize`.
                unsafe { *(user as *mut usize) += n };
                1
            }
            let mut samples = 0usize;
            let code =
                aether_speak(syn, c"Hello there.".as_ptr(), c"male".as_ptr(), std::ptr::null(), -1.0, 7, Some(count), &mut samples as *mut _ as *mut c_void);
            assert_eq!(code, AETHER_OK, "{:?}", CStr::from_ptr(aether_last_error()));
            assert!(samples > 24000 / 2 && samples.is_multiple_of(1920), "{samples} samples");
            aether_synthesizer_close(syn);
            struct Both {
                text: Vec<u8>,
                samples: usize,
            }
            extern "C" fn both_text(b: *const u8, n: usize, user: *mut c_void) -> c_int {
                // SAFETY: `user` is the test's `Both`, `b` `n` bytes.
                unsafe { (*(user as *mut Both)).text.extend_from_slice(std::slice::from_raw_parts(b, n)) };
                1
            }
            extern "C" fn both_audio(_: *const f32, n: usize, user: *mut c_void) -> c_int {
                // SAFETY: `user` is the test's `Both`.
                unsafe { (*(user as *mut Both)).samples += n };
                1
            }
            let q = c"What is the capital of France?";
            let ask = [AetherAudioMessage { role: AETHER_ROLE_USER, content: q.as_ptr(), audio: std::ptr::null(), n_audio: 0 }];
            let mut both = Both { text: Vec::new(), samples: 0 };
            let mut st = AetherStatsV2 { size: size_of::<AetherStatsV2>(), ..Default::default() };
            let code = aether_chat_speech(s, ask.as_ptr(), 1, -1.0, 1.0, 400, 5, both_text, Some(both_audio), &mut both as *mut _ as *mut c_void, &mut st);
            assert_eq!(code, AETHER_OK, "{:?}", CStr::from_ptr(aether_last_error()));
            let text = String::from_utf8(both.text).unwrap();
            assert!(text.starts_with("The capital of France is Paris"), "{text:?}");
            assert!(both.samples > 24000, "{} samples", both.samples);
            assert_eq!(st.finish, AETHER_FINISH_EOG);
            let slow = AetherAudio { rate: 8000, ..clip };
            let msgs_slow = [AetherAudioMessage { role: AETHER_ROLE_USER, content: empty.as_ptr(), audio: &slow, n_audio: 1 }];
            let code =
                aether_chat_audio(s, msgs_slow.as_ptr(), 1, 0.0, 1.0, 4, 1, collect, &mut Vec::<u8>::new() as *mut _ as *mut c_void, std::ptr::null_mut());
            assert_eq!(code, AETHER_ERR_ARGUMENT);
            let none = AetherAudio { samples: std::ptr::null(), n: 0, rate: 16000 };
            let msgs_none = [AetherAudioMessage { role: AETHER_ROLE_USER, content: empty.as_ptr(), audio: &none, n_audio: 1 }];
            assert_eq!(aether_chat_audio_prompt_len(s, msgs_none.as_ptr(), 1, &mut n), AETHER_ERR_ARGUMENT);
            let assistant = [AetherAudioMessage { role: AETHER_ROLE_ASSISTANT, content: empty.as_ptr(), audio: &clip, n_audio: 1 }];
            assert_eq!(aether_chat_audio_prompt_len(s, assistant.as_ptr(), 1, &mut n), AETHER_ERR_ARGUMENT);
            aether_close(s);
            assert_eq!(aether_open(path.as_ptr(), cores.as_ptr(), 512, &mut s), AETHER_OK);
            assert_eq!(aether_chat_audio_prompt_len(s, msgs.as_ptr(), 2, &mut n), AETHER_ERR_UNSUPPORTED);
            assert_eq!(aether_transcriber_from_session(s, &mut t), AETHER_ERR_UNSUPPORTED);
            let mut syn: *mut AetherSynthesizer = std::ptr::null_mut();
            assert_eq!(aether_synthesizer_from_session(s, &mut syn), AETHER_ERR_UNSUPPORTED);
            aether_close(s);
        }
    }

    /// M1 / M2 through C: an LFM3-Audio chat opened on the GPU
    /// (`aether_open_media_gpu`: the LM's prompt and decode and the audio
    /// encoder there) gives the CPU's reply on jfk, and Whisper with its
    /// encoder on the GPU (`aether_transcriber_open_gpu`) its text. A build
    /// or a machine without a GPU refuses with `AETHER_ERR_UNSUPPORTED`.
    #[test]
    fn c_abi_media_on_the_gpu() {
        let (Some(model), Some(mmproj), Some(whisper), Some(wav)) = (
            host_golden("lfm3-audio/gguf/LFM3-Audio-2B-Q4_K_M.gguf"),
            host_golden("lfm3-audio/gguf/mmproj-LFM3-Audio-2B-Q8_0.gguf"),
            golden("models/whisper-tiny"),
            golden("audio/jfk.wav"),
        ) else {
            return;
        };
        let bytes = std::fs::read(wav).unwrap();
        let at = bytes.windows(4).position(|w| w == b"data").unwrap();
        let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let pcm: Vec<f32> = bytes[at + 8..at + 8 + len].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect();
        let (path, mm, wdir) =
            (CString::new(model.to_str().unwrap()).unwrap(), CString::new(mmproj.to_str().unwrap()).unwrap(), CString::new(whisper.to_str().unwrap()).unwrap());
        let mut t: *mut AetherTranscriber = std::ptr::null_mut();
        let mut json: *const c_char = std::ptr::null();
        // SAFETY: valid strings and pointers; each handle is closed once.
        unsafe {
            if aether_transcriber_open_gpu(wdir.as_ptr(), &mut t) != AETHER_OK {
                assert!(!cfg!(feature = "vulkan") || aether::Transcriber::load(&whisper, &Backend::Gpu).is_err());
                return;
            }
            assert_eq!(aether_transcribe(t, pcm.as_ptr(), pcm.len(), 16000, c"en".as_ptr(), 0, &mut json), AETHER_OK);
            let got = CStr::from_ptr(json).to_str().unwrap();
            // The words; the 8-bit encoder can move a comma (measured: tiny
            // on the PC's GPU drops the one after "Americans").
            let words = |j: &str| -> String { j.split("\"language\"").next().unwrap().chars().filter(|c| c.is_alphabetic() || *c == ' ').collect() };
            assert!(words(got).contains("And so my fellow Americans ask not what your country can do for you ask what you can do for your country"), "{got}");
            aether_transcriber_close(t);

            let clip = AetherAudio { samples: pcm.as_ptr(), n: pcm.len(), rate: 16000 };
            let (sys, empty) = (c"Perform ASR in English.", c"");
            let msgs = [
                AetherAudioMessage { role: AETHER_ROLE_SYSTEM, content: sys.as_ptr(), audio: std::ptr::null(), n_audio: 0 },
                AetherAudioMessage { role: AETHER_ROLE_USER, content: empty.as_ptr(), audio: &clip, n_audio: 1 },
            ];
            // The LM on the GPU; then on the CPU with the encoder on the GPU.
            for split in [false, true] {
                let mut s: *mut AetherSession = std::ptr::null_mut();
                let code = if split {
                    aether_open_media_encoders_gpu(path.as_ptr(), mm.as_ptr(), c"0-3".as_ptr(), std::ptr::null(), 512, 0, &mut s)
                } else {
                    aether_open_media_gpu(path.as_ptr(), mm.as_ptr(), std::ptr::null(), 512, 0, &mut s)
                };
                assert_eq!(code, AETHER_OK, "{:?}", CStr::from_ptr(aether_last_error()));
                let mut out = Vec::<u8>::new();
                let code = aether_chat_audio(s, msgs.as_ptr(), 2, 0.0, 1.0, 16, 1, collect, &mut out as *mut _ as *mut c_void, std::ptr::null_mut());
                assert_eq!(code, AETHER_OK, "{:?}", CStr::from_ptr(aether_last_error()));
                let text = String::from_utf8(out).unwrap();
                assert!(text.trim_start().starts_with("And so, my fellow Americans"), "split {split}: {text:?}");
                aether_close(s);
            }
        }
    }

    #[test]
    fn c_abi_decide_images() {
        let (Some(model), Some(mmproj)) = (golden("gguf/Intern-Decision-0.8B-q8_0.gguf"), golden("gguf/mmproj-Intern-Decision-0.8B-f16.gguf")) else { return };
        let (path, mm) = (CString::new(model.to_str().unwrap()).unwrap(), CString::new(mmproj.to_str().unwrap()).unwrap());
        let (w, h) = (200u32, 150u32);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = (x as f32 - 100.0, y as f32 - 75.0);
                rgb.extend_from_slice(if dx * dx + dy * dy < 40.0 * 40.0 { &[220, 20, 20] } else { &[30, 60, 200] });
            }
        }
        let img = AetherImage { width: w, height: h, rgb: rgb.as_ptr() };
        let req = CString::new(r#"{"state": "A drawing.", "questions": {"color": {"type": "choice", "instructions": "Color of the shape?", "criteria": {"red": "", "green": "", "blue": ""}}}}"#).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        unsafe {
            assert_eq!(aether_open_vision(path.as_ptr(), mm.as_ptr(), std::ptr::null(), 1024, 0, &mut s), AETHER_OK);
            let mut json: *const c_char = std::ptr::null();
            assert_eq!(aether_decide_images(s, req.as_ptr(), &img, 1, &mut json), AETHER_OK, "{:?}", CStr::from_ptr(aether_last_error()));
            let out = CStr::from_ptr(json).to_str().unwrap().to_string();
            assert!(out.contains(r#""choice": "red", "source": "local", "decision": "red"}"#), "{out}");
            // 150 × 200 is scaled up to 224 × 320: 70 image tokens, plus the text.
            let n: usize = out.split(r#""input_tokens": "#).nth(1).unwrap().split(',').next().unwrap().parse().unwrap();
            assert!(n > 70 + 100, "{out}");
            // Text alone still works on a vision session.
            assert_eq!(aether_decide_images(s, req.as_ptr(), std::ptr::null(), 0, &mut json), AETHER_OK);
            let bad = AetherImage { width: w, height: h, rgb: std::ptr::null() };
            assert_eq!(aether_decide_images(s, req.as_ptr(), &bad, 1, &mut json), AETHER_ERR_ARGUMENT);
            assert_eq!(aether_decide_images(s, req.as_ptr(), std::ptr::null(), 1, &mut json), AETHER_ERR_ARGUMENT);
            aether_close(s);
            // Without a vision encoder, images are refused.
            assert_eq!(aether_open(path.as_ptr(), std::ptr::null(), 1024, &mut s), AETHER_OK);
            assert_ne!(aether_decide_images(s, req.as_ptr(), &img, 1, &mut json), AETHER_OK);
            assert!(CStr::from_ptr(aether_last_error()).to_str().unwrap().contains("vision encoder"));
            aether_close(s);
        }
    }

    #[test]
    fn c_abi_decide() {
        let Some(model) = golden("gguf/Intern-Decision-0.8B-q8_0.gguf") else { return };
        let path = CString::new(model.to_str().unwrap()).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        let req = CString::new(
            r#"{"state": "The customer was charged twice and asks for the extra payment back.", "questions": {"team": {"type": "choice", "instructions": "Which team should handle this request?", "criteria": {"billing": "Payments and refunds", "delivery": "Shipping and delivery"}}, "urgency": {"type": "score", "instructions": "Rate the priority.", "criteria": ["Low", "Medium", "High"]}, "refund_requested": {"type": "noul", "instructions": "Is the customer asking for a refund?"}}}"#,
        )
        .unwrap();
        unsafe {
            assert_eq!(aether_open(path.as_ptr(), std::ptr::null(), 1024, &mut s), AETHER_OK);
            let mut json: *const c_char = std::ptr::null();
            assert_eq!(aether_decide(s, req.as_ptr(), &mut json), AETHER_OK);
            let out = CStr::from_ptr(json).to_str().unwrap().to_string();
            assert!(out.contains(r#""team": {"type": "choice", "probabilities": {"billing": "#), "{out}");
            assert!(out.contains(r#""choice": "billing", "source": "local", "decision": "billing"}"#), "{out}");
            assert!(out.contains(r#""source": "local", "decision": "yes"}"#), "{out}");
            assert!(out.contains(r#""legend": {"0": "Low", "1": "Medium", "2": "High"}"#), "{out}");
            let bad = CString::new(r#"{"state": 1, "questions": {}}"#).unwrap();
            assert_eq!(aether_decide(s, bad.as_ptr(), &mut json), AETHER_ERR_ARGUMENT);
            assert_eq!(aether_decide(s, req.as_ptr(), std::ptr::null_mut()), AETHER_ERR_ARGUMENT);
            aether_close(s);
        }
    }

    /// The low-level calls as C would make them: tokenize the prompt, eval
    /// it, argmax, eval each new token, detokenize; the same greedy text as
    /// llama2.c's. Plus their size and order checks.
    #[test]
    fn c_abi_tokenize_eval_detokenize() {
        let Some(model) = golden("models/stories15M/stories15M.bin") else { return };
        let want = std::fs::read_to_string(golden("stories15M/greedy.txt").unwrap()).unwrap();
        let path = CString::new(model.to_str().unwrap()).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        unsafe {
            assert_eq!(CStr::from_ptr(aether_version()).to_str().unwrap(), env!("CARGO_PKG_VERSION"));
            assert_eq!(aether_open(path.as_ptr(), std::ptr::null(), 64, &mut s), AETHER_OK);
            let vocab = aether_vocab_size(s) as usize;
            assert_eq!(vocab, 32000);
            let prompt = c"Once upon a time";
            let mut n = 0usize;
            // Too small a buffer: the count comes back, nothing is written.
            assert_eq!(aether_tokenize(s, prompt.as_ptr(), std::ptr::null_mut(), 0, &mut n), AETHER_ERR_ARGUMENT);
            let mut ids = vec![0u32; n];
            assert_eq!(aether_tokenize(s, prompt.as_ptr(), ids.as_mut_ptr(), n, &mut n), AETHER_OK);
            let mut logits = vec![0f32; vocab];
            assert_eq!(aether_eval(s, ids.as_ptr(), ids.len(), 0, logits.as_mut_ptr(), vocab - 1), AETHER_ERR_ARGUMENT);
            assert_eq!(aether_eval(s, ids.as_ptr(), ids.len(), 0, logits.as_mut_ptr(), vocab), AETHER_OK);
            let argmax = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
            // llama2.c ends a story at BOS (1); `run -n 64` runs 64 positions
            // and prints the token the last one predicts.
            loop {
                let next = argmax(&logits);
                if next == 1 {
                    break;
                }
                ids.push(next);
                if ids.len() > 64 {
                    break;
                }
                assert_eq!(aether_eval(s, &next, 1, (ids.len() - 1) as u32, logits.as_mut_ptr(), vocab), AETHER_OK);
            }
            let mut len = 0usize;
            assert_eq!(aether_detokenize(s, ids.as_ptr(), ids.len(), std::ptr::null_mut(), 0, &mut len), AETHER_ERR_ARGUMENT);
            let mut text = vec![0u8; len];
            assert_eq!(aether_detokenize(s, ids.as_ptr(), ids.len(), text.as_mut_ptr(), len, &mut len), AETHER_OK);
            assert_eq!(std::str::from_utf8(&text).unwrap(), want.trim_end());
            // A gap, and an id outside the vocabulary.
            assert_eq!(aether_eval(s, ids.as_ptr(), 1, 70, logits.as_mut_ptr(), vocab), AETHER_ERR_ARGUMENT);
            let bad = [u32::MAX];
            assert_eq!(aether_detokenize(s, bad.as_ptr(), 1, text.as_mut_ptr(), text.len(), &mut len), AETHER_ERR_ARGUMENT);
            assert!(CStr::from_ptr(aether_last_error()).to_str().unwrap().contains("vocabulary"));
            aether_close(s);
        }
    }

    fn v2() -> AetherStatsV2 {
        AetherStatsV2 { size: size_of::<AetherStatsV2>(), ..Default::default() }
    }

    /// Multi-turn chat as a chat app runs it: the length of the
    /// conversation, a first turn, then the conversation with the reply and
    /// a new user message, which reuses the first turn's cache (and the same
    /// request again reuses all but its last token, with the same reply).
    /// Whether a reused cache holds what a fresh pass writes is the
    /// library's `the_next_turn_reuses_the_cache`: one fresh batch over the
    /// whole prompt rounds differently on the phone, so its greedy text may
    /// break a near tie the other way. Plus the stats' size rule, the finish reasons,
    /// `aether_last_stats` after `aether_generate`, and bad messages.
    #[test]
    fn c_abi_multi_turn_chat() {
        let Some(model) = golden("gguf/smollm2-135m-q8_0.gguf") else { return };
        let path = CString::new(model.to_str().unwrap()).unwrap();
        let open = || {
            let mut s: *mut AetherSession = std::ptr::null_mut();
            assert_eq!(unsafe { aether_open(path.as_ptr(), std::ptr::null(), 256, &mut s) }, AETHER_OK);
            s
        };
        let chat = |s, msgs: &[AetherMessage], max_tokens| {
            let (mut out, mut st) = (Vec::<u8>::new(), v2());
            let code = unsafe { aether_chat(s, msgs.as_ptr(), msgs.len(), 0.0, 0.9, max_tokens, 1, collect, &mut out as *mut _ as *mut c_void, &mut st) };
            assert_eq!(code, AETHER_OK, "{:?}", unsafe { CStr::from_ptr(aether_last_error()) });
            (CString::new(out).unwrap(), st)
        };
        let len = |s, msgs: &[AetherMessage]| {
            let mut n = 0usize;
            assert_eq!(unsafe { aether_chat_prompt_len(s, msgs.as_ptr(), msgs.len(), &mut n) }, AETHER_OK);
            n
        };
        let msg = |role, content: &CStr| AetherMessage { role, content: content.as_ptr() };
        let s = open();
        assert_eq!(unsafe { aether_n_ctx(s) }, 256);
        let mut msgs = vec![msg(AETHER_ROLE_USER, c"Name a colour.")];
        let (first, st) = chat(s, &msgs, 6);
        assert_eq!((st.size, st.reused_tokens, st.prefill_tokens as usize), (size_of::<AetherStatsV2>(), 0, len(s, &msgs)));
        assert_eq!(st.finish, AETHER_FINISH_LENGTH);
        msgs.push(msg(AETHER_ROLE_ASSISTANT, &first));
        msgs.push(msg(AETHER_ROLE_USER, c"Another one."));
        let n = len(s, &msgs);
        let (second, st) = chat(s, &msgs, 6);
        assert!(st.reused_tokens > 10, "reused {}", st.reused_tokens);
        assert_eq!((st.reused_tokens + st.prefill_tokens) as usize, n);
        let (again, st) = chat(s, &msgs, 6);
        assert_eq!((again, st.prefill_tokens), (second, 1));
        let fresh = open();
        let (_, fresh_st) = chat(fresh, &msgs, 6);
        assert_eq!(fresh_st.prefill_tokens as usize, n);
        let (_, st) = chat(fresh, &msgs[..1], 6);
        assert_eq!((st.finish, st.reply_tokens), (AETHER_FINISH_LENGTH, 6));
        unsafe {
            // A caller built against an older, shorter struct: only its bytes are written.
            let mut short = [7u8; 24];
            short[..8].copy_from_slice(&16usize.to_ne_bytes());
            assert_eq!(aether_last_stats(fresh, short.as_mut_ptr().cast()), AETHER_OK);
            assert_eq!(short[16..], [7u8; 8]);
            assert_eq!(u32::from_ne_bytes(short[8..12].try_into().unwrap()), st.prefill_tokens);
            let mut bad = AetherStatsV2::default();
            assert_eq!(aether_last_stats(fresh, &mut bad), AETHER_ERR_ARGUMENT);
            // aether_generate's full stats; stopping from the callback is "cancelled".
            extern "C" fn stop(_: *const u8, _: usize, _: *mut c_void) -> c_int {
                0
            }
            assert_eq!(aether_generate(fresh, c"Hello".as_ptr(), 1, -1.0, -1.0, 8, 3, stop, std::ptr::null_mut(), std::ptr::null_mut()), AETHER_OK);
            let mut st = v2();
            assert_eq!(aether_last_stats(fresh, &mut st), AETHER_OK);
            assert_eq!((st.finish, st.reply_tokens), (AETHER_FINISH_CANCELLED, 1));
            // Bad conversations are errors, not panics.
            let mut n = 0usize;
            assert_eq!(aether_chat_prompt_len(s, msgs.as_ptr(), 0, &mut n), AETHER_ERR_ARGUMENT);
            let bad_role = [msg(9, c"hi")];
            assert_eq!(aether_chat_prompt_len(s, bad_role.as_ptr(), 1, &mut n), AETHER_ERR_ARGUMENT);
            assert!(CStr::from_ptr(aether_last_error()).to_str().unwrap().contains("role 9"));
            let null_content = [AetherMessage { role: AETHER_ROLE_USER, content: std::ptr::null() }];
            assert_eq!(aether_chat_prompt_len(s, null_content.as_ptr(), 1, &mut n), AETHER_ERR_ARGUMENT);
            // Too long for the context.
            let code = aether_chat(s, msgs.as_ptr(), msgs.len(), 0.0, 0.9, 250, 1, collect, std::ptr::null_mut(), std::ptr::null_mut());
            assert_eq!(code, AETHER_ERR_CONTEXT);
            assert_eq!(aether_last_error_code(), AETHER_ERR_CONTEXT);
            aether_close(s);
            aether_close(fresh);
        }
    }

    /// Tool calling through the C ABI (plans/tool-calling.md, T6), on
    /// LFM3-1.7B Q4_K_M against llama-server's greedy replies
    /// (tools/tool_reply_golden.py, testdata/lfm3/tool_replies.json): "one
    /// call" gives its call; the reply JSON sent back with a result gives
    /// "answer from a result"'s text (the same conversation but for the
    /// call's id, which LFM3's template does not print). Bad JSON and tools
    /// for a model without them are errors.
    #[test]
    fn c_abi_chat_json_tools() {
        let Some(model) = golden("gguf/LFM3-1.7B-Q4_K_M.gguf") else { return };
        let path = CString::new(model.to_str().unwrap()).unwrap();
        let cores = CString::new(format!("0-{}", std::thread::available_parallelism().map_or(1, |n| n.get()) - 1)).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        assert_eq!(unsafe { aether_open(path.as_ptr(), cores.as_ptr(), 2048, &mut s) }, AETHER_OK);
        assert_eq!(unsafe { (aether_has_tools(s), aether_set_thinking(s, 0)) }, (1, AETHER_OK));
        let weather = r#"{"type": "function", "function": {"name": "get_weather", "description": "The current weather in a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}"#;
        let search = r#"{"type": "function", "function": {"name": "search", "description": "Search the web.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "description": "How many results"}}, "required": ["query"]}}}"#;
        let chat = |messages: &str, tools: &str| {
            let (messages, tools) = (CString::new(messages).unwrap(), CString::new(tools).unwrap());
            let (mut out, mut st, mut reply) = (Vec::<u8>::new(), v2(), std::ptr::null());
            let code = unsafe {
                aether_chat_json(s, messages.as_ptr(), tools.as_ptr(), 0.0, 1.0, 300, 1, collect, &mut out as *mut _ as *mut c_void, &mut st, &mut reply)
            };
            assert_eq!(code, AETHER_OK, "{:?}", unsafe { CStr::from_ptr(aether_last_error()) });
            (String::from_utf8(out).unwrap(), st.finish, unsafe { CStr::from_ptr(reply) }.to_str().unwrap().to_string())
        };
        let (text, finish, reply) = chat(r#"[{"role": "user", "content": "What's the weather like in Paris right now?"}]"#, &format!("[{weather}, {search}]"));
        assert_eq!((text.as_str(), finish), ("", AETHER_FINISH_TOOL_CALLS));
        assert_eq!(
            reply,
            r#"{"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}"#
        );
        let result = r#"{"role": "tool", "content": "{\"temperature\": 21, \"unit\": \"celsius\", \"sky\": \"clear\"}", "tool_call_id": "call_0"}"#;
        let (text, finish, reply) =
            chat(&format!(r#"[{{"role": "user", "content": "What's the weather in Paris?"}}, {reply}, {result}]"#), &format!("[{weather}]"));
        assert_eq!((text.as_str(), finish), ("The current weather in Paris is 21°C with clear skies.", AETHER_FINISH_EOG));
        assert_eq!(reply, r#"{"role": "assistant", "content": "The current weather in Paris is 21°C with clear skies."}"#);
        unsafe {
            let mut reply = std::ptr::null();
            let bad = |m: &CStr, t: &CStr, reply: &mut *const c_char| {
                aether_chat_json(s, m.as_ptr(), t.as_ptr(), 0.0, 1.0, 8, 1, collect, std::ptr::null_mut(), std::ptr::null_mut(), reply)
            };
            assert_eq!(bad(c"[{\"role\": \"user\"", c"[]", &mut reply), AETHER_ERR_ARGUMENT);
            assert_eq!(bad(c"[{\"role\": \"user\", \"content\": \"x\"}]", c"{}", &mut reply), AETHER_ERR_ARGUMENT);
            assert_eq!(bad(c"[{\"role\": \"robot\", \"content\": \"x\"}]", c"[]", &mut reply), AETHER_ERR_ARGUMENT);
            aether_close(s);
        }
        // A model whose template has no tools.
        let Some(other) = golden("gguf/smollm2-135m-q8_0.gguf") else { return };
        let path = CString::new(other.to_str().unwrap()).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        assert_eq!(unsafe { aether_open(path.as_ptr(), std::ptr::null(), 256, &mut s) }, AETHER_OK);
        let tools = CString::new(format!("[{weather}]")).unwrap();
        let mut reply = std::ptr::null();
        unsafe {
            assert_eq!(aether_has_tools(s), 0);
            let code = aether_chat_json(
                s,
                c"[{\"role\": \"user\", \"content\": \"x\"}]".as_ptr(),
                tools.as_ptr(),
                0.0,
                1.0,
                8,
                1,
                collect,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut reply,
            );
            assert_eq!(code, AETHER_ERR_UNSUPPORTED, "{:?}", CStr::from_ptr(aether_last_error()));
            aether_close(s);
        }
    }

    /// llama2.c has no chat template: `aether_chat` says so.
    #[test]
    fn c_abi_chat_without_template() {
        let Some(model) = golden("models/stories15M/stories15M.bin") else { return };
        let path = CString::new(model.to_str().unwrap()).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        unsafe {
            assert_eq!(aether_open(path.as_ptr(), std::ptr::null(), 64, &mut s), AETHER_OK);
            let msgs = [AetherMessage { role: AETHER_ROLE_USER, content: c"hi".as_ptr() }];
            let mut n = 0usize;
            assert_eq!(aether_chat_prompt_len(s, msgs.as_ptr(), 1, &mut n), AETHER_ERR_UNSUPPORTED);
            assert!(CStr::from_ptr(aether_last_error()).to_str().unwrap().contains("chat template"));
            aether_close(s);
        }
    }

    /// A GPU session through the C ABI (skipped without a Vulkan GPU or
    /// the feature), with the prompt on the GPU and on two CPU cores:
    /// greedy output on SmolLM2-135M Q4_0 is real text, starting the same
    /// both ways, and generation stops at max_tokens. Only the start: with
    /// x rounded to 8 bits in decode, the prompt pass's last bits can flip
    /// a near tie a few tokens on (on the PC's GPU, at the 5th token: "the
    /// capital of the United States" / "of the country"); its KL against
    /// the f32 model is llama.cpp's (results/phase-l3.md, step 24).
    #[test]
    fn c_abi_gpu_session() {
        let Some(model) = golden("gguf/smollm2-135m-q4_0.gguf") else { return };
        let path = CString::new(model.to_str().unwrap()).unwrap();
        let mut texts = Vec::new();
        for cores in [std::ptr::null(), c"0-1".as_ptr()] {
            let mut s: *mut AetherSession = std::ptr::null_mut();
            unsafe {
                if aether_open_gpu(path.as_ptr(), cores, 128, &mut s) != AETHER_OK {
                    assert!(!cfg!(all(feature = "vulkan", target_os = "android")), "{:?}", CStr::from_ptr(aether_last_error()));
                    return;
                }
                assert_eq!(aether_prompt_on_cpu(s), (!cores.is_null()).into());
                let (mut out, mut stats) = (Vec::<u8>::new(), AetherStats::default());
                let prompt = CString::new("The capital of France is").unwrap();
                assert_eq!(aether_generate(s, prompt.as_ptr(), 0, 0.0, 0.9, 16, 1, collect, &mut out as *mut _ as *mut c_void, &mut stats), AETHER_OK);
                // 16 reply tokens: the first from the prompt pass, 15 decode steps.
                assert_eq!(stats.decode_tokens, 15);
                aether_close(s);
                texts.push(String::from_utf8(out).unwrap());
            }
        }
        assert!(texts[0].starts_with(" the capital of the"), "{}", texts[0]);
        assert!(texts[1].starts_with(" the capital of the"), "{}", texts[1]);
    }

    /// What `aether_chat_opts`' callbacks see (both get the same `user`).
    struct OptsCall {
        text: Vec<u8>,
        reports: Vec<(usize, usize)>,
        /// Stop at the first report with `done` at least this.
        stop_at: usize,
    }

    extern "C" fn opts_text(bytes: *const u8, len: usize, user: *mut c_void) -> c_int {
        // SAFETY: the test passes an OptsCall; `bytes` holds `len` bytes.
        let c = unsafe { &mut *user.cast::<OptsCall>() };
        c.text.extend_from_slice(unsafe { std::slice::from_raw_parts(bytes, len) });
        1
    }

    extern "C" fn opts_prompt(done: usize, total: usize, user: *mut c_void) -> c_int {
        // SAFETY: the test passes an OptsCall.
        let c = unsafe { &mut *user.cast::<OptsCall>() };
        c.reports.push((done, total));
        c_int::from(done < c.stop_at)
    }

    /// `aether_chat_opts` and `aether_chat_json_opts`: the options per call
    /// (the session's setters do not apply), progress in new tokens, a stop
    /// while the prompt is read that returns `AETHER_OK` with
    /// `AETHER_FINISH_CANCELLED`, the chunk read reused by the next call, a
    /// short `size` taking the defaults, and bad options refused.
    #[test]
    fn c_abi_chat_opts() {
        let Some(model) = golden("gguf/Supra2.5-65M-fixed.Q4_0.gguf") else { return };
        let path = CString::new(model.to_str().unwrap()).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        let story = "The lighthouse keeper counted the ships that passed each night, writing their names in a worn blue book. ".repeat(14);
        let q = CString::new(format!("{story}\nHow many ships did the keeper count?")).unwrap();
        let msgs = [AetherMessage { role: AETHER_ROLE_USER, content: q.as_ptr() }];
        unsafe {
            assert_eq!(aether_open(path.as_ptr(), std::ptr::null(), 512, &mut s), AETHER_OK);
            // A session setting that would fail the call if it applied.
            assert_eq!(aether_set_sampling(s, -1, 0.5, 1.0, 64), AETHER_OK);
            let mut n = 0;
            assert_eq!(aether_chat_prompt_len(s, msgs.as_ptr(), 1, &mut n), AETHER_OK);
            let mut o = AetherOptions::default();
            aether_options_default(&mut o);
            (o.max_tokens, o.temperature, o.seed) = (16, 0.0, 1);
            let mut c = OptsCall { text: Vec::new(), reports: Vec::new(), stop_at: 1 };
            let mut st = AetherStatsV2 { size: size_of::<AetherStatsV2>(), ..AetherStatsV2::of(&Stats::default()) };
            let user = &mut c as *mut OptsCall as *mut c_void;
            let rc = aether_chat_opts(s, msgs.as_ptr(), 1, &o, opts_text, Some(opts_prompt), user, &mut st);
            assert_eq!(rc, AETHER_OK, "{:?}", CStr::from_ptr(aether_last_error()));
            assert_eq!((st.finish, st.reply_tokens), (AETHER_FINISH_CANCELLED, 0));
            assert_eq!(c.reports, [(0, n), (256, n)]);
            assert!(c.text.is_empty());
            // Again, to the end: the chunk read is reused.
            c.stop_at = usize::MAX;
            c.reports.clear();
            let rc = aether_chat_opts(s, msgs.as_ptr(), 1, &o, opts_text, Some(opts_prompt), user, &mut st);
            assert_eq!(rc, AETHER_OK);
            assert_eq!((st.reused_tokens as usize, st.prefill_tokens as usize), (256, n - 256));
            assert_eq!(c.reports, [(0, n - 256), (n - 256, n - 256)]);
            assert!(st.reply_tokens > 0 && !c.text.is_empty());
            let reply = c.text.clone();

            // The same through JSON, without a progress callback, on a fresh
            // session; a short size takes the defaults for the rest.
            let mut s2: *mut AetherSession = std::ptr::null_mut();
            assert_eq!(aether_open(path.as_ptr(), std::ptr::null(), 512, &mut s2), AETHER_OK);
            let json = CString::new(format!("[{}]", Message::user(q.to_str().unwrap()).to_json())).unwrap();
            let mut json_reply: *const c_char = std::ptr::null();
            c.text.clear();
            let rc = aether_chat_json_opts(s2, json.as_ptr(), std::ptr::null(), &o, opts_text, None, user, &mut st, &mut json_reply);
            assert_eq!(rc, AETHER_OK, "{:?}", CStr::from_ptr(aether_last_error()));
            assert_eq!(c.text, reply);
            assert!(CStr::from_ptr(json_reply).to_str().unwrap().contains("assistant"));
            let mut short = o;
            short.size = std::mem::offset_of!(AetherOptions, temperature);
            c.text.clear();
            let rc = aether_chat_opts(s2, msgs.as_ptr(), 1, &short, opts_text, None, user, &mut st);
            assert_eq!(rc, AETHER_OK);

            // Refused: a bad option, a turn past the context.
            let mut bad = o;
            bad.min_p = 2.0;
            assert_eq!(aether_chat_opts(s, msgs.as_ptr(), 1, &bad, opts_text, None, user, &mut st), AETHER_ERR_ARGUMENT);
            let mut long = o;
            long.max_tokens = 512;
            assert_eq!(aether_chat_opts(s, msgs.as_ptr(), 1, &long, opts_text, None, user, &mut st), AETHER_ERR_CONTEXT);
            assert_eq!(aether_chat_opts(s, msgs.as_ptr(), 1, std::ptr::null(), opts_text, None, user, &mut st), AETHER_ERR_ARGUMENT);
            aether_close(s);
            aether_close(s2);
        }
    }

    /// `aether_set_sampling`: bad values are refused; a repetition penalty
    /// changes greedy text that repeats; min-p and the penalty with prompt
    /// lookup are dropped and said so in the stats; and
    /// SmolLM2-Instruct's chat gets its own default system message (it
    /// answers as SmolLM, not as Qwen), with reasoning hidden too.
    #[test]
    fn c_abi_sampling_and_smollm2_chat() {
        let Some(model) = golden("gguf/smollm2-360m-instruct-q8_0.gguf") else { return };
        let path = CString::new(model.to_str().unwrap()).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        unsafe {
            assert_eq!(aether_open(path.as_ptr(), std::ptr::null(), 512, &mut s), AETHER_OK);
            assert_eq!(aether_set_sampling(s, -2, 0.0, 1.0, 64), AETHER_ERR_ARGUMENT);
            assert_eq!(aether_set_sampling(s, -1, 1.5, 1.0, 64), AETHER_ERR_ARGUMENT);
            assert_eq!(aether_set_sampling(s, -1, 0.0, 0.0, 64), AETHER_ERR_ARGUMENT);
            let prompt = CString::new("1, 2, 3, 1, 2, 3, 1, 2, 3,").unwrap();
            let run = |s: *mut AetherSession| {
                let mut out = Vec::<u8>::new();
                let mut stats = AetherStats::default();
                let rc = aether_generate(s, prompt.as_ptr(), 0, 0.0, 0.9, 24, 1, collect, &mut out as *mut _ as *mut c_void, &mut stats);
                (rc, String::from_utf8_lossy(&out).into_owned())
            };
            let (rc, plain) = run(s);
            assert_eq!(rc, AETHER_OK);
            assert_eq!(aether_set_sampling(s, 40, 0.05, 1.5, 64), AETHER_OK);
            let (rc, penalized) = run(s);
            assert_eq!(rc, AETHER_OK);
            assert_ne!(plain, penalized, "the penalty changed nothing");
            assert_eq!(aether_set_lookup(s, 4, 2), AETHER_OK);
            assert_eq!(run(s).0, AETHER_OK);
            let mut v2 = AetherStatsV2 { size: size_of::<AetherStatsV2>(), ..AetherStatsV2::of(&Stats::default()) };
            assert_eq!(aether_last_stats(s, &mut v2), AETHER_OK);
            assert_eq!(v2.dropped, AETHER_DROPPED_MIN_P | AETHER_DROPPED_PENALTIES);
            assert_eq!(aether_set_lookup(s, 0, 2), AETHER_OK);
            assert_eq!(aether_set_sampling(s, -1, 0.0, 1.0, 64), AETHER_OK);

            let q = CString::new("What is your name? Answer in one short sentence.").unwrap();
            let msgs = [AetherMessage { role: AETHER_ROLE_USER, content: q.as_ptr() }];
            let mut out = Vec::<u8>::new();
            let rc = aether_chat(s, msgs.as_ptr(), 1, 0.0, 0.9, 32, 1, collect, &mut out as *mut _ as *mut c_void, std::ptr::null_mut());
            assert_eq!(rc, AETHER_OK);
            let reply = String::from_utf8_lossy(&out).into_owned();
            assert!(reply.contains("SmolLM") && !reply.contains("Qwen"), "{reply}");
            // As the app chats: reasoning hidden. The filter sees the prompt,
            // and its held-back tail (`stant\n`) must not start the reply.
            assert_eq!(aether_set_hide_think(s, 1), AETHER_OK);
            let mut out = Vec::<u8>::new();
            let rc = aether_chat(s, msgs.as_ptr(), 1, 0.0, 0.9, 32, 1, collect, &mut out as *mut _ as *mut c_void, std::ptr::null_mut());
            aether_close(s);
            assert_eq!(rc, AETHER_OK);
            let hidden = String::from_utf8_lossy(&out);
            assert!(!hidden.starts_with("stant") && hidden.contains("SmolLM"), "{hidden:?} (visible: {reply:?})");
        }
    }

    /// LFM3 on the GPU through the C ABI as the app opens it, with
    /// `cores`: its conv state has no CPU-prompt transfer, so the fallback
    /// runs the prompt on the GPU (`aether_prompt_on_cpu` 0).
    #[test]
    fn c_abi_gpu_lfm3() {
        let Some(model) = golden("gguf/LFM3-1.7B-Q4_K_M.gguf") else { return };
        let path = CString::new(model.to_str().unwrap()).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        unsafe {
            if aether_open_gpu(path.as_ptr(), c"0-1".as_ptr(), 256, &mut s) != AETHER_OK {
                assert!(!cfg!(all(feature = "vulkan", target_os = "android")), "{:?}", CStr::from_ptr(aether_last_error()));
                return;
            }
            assert_eq!(aether_prompt_on_cpu(s), 0);
            assert_eq!(aether_set_hide_think(s, 1), AETHER_OK);
            assert_eq!(aether_set_thinking(s, 0), AETHER_OK);
            let (mut out, mut stats) = (Vec::<u8>::new(), AetherStats::default());
            let prompt = CString::new("Once upon a time, in a small village by the sea, there lived").unwrap();
            assert_eq!(aether_generate(s, prompt.as_ptr(), 0, 0.0, 0.9, 8, 1, collect, &mut out as *mut _ as *mut c_void, &mut stats), AETHER_OK);
            aether_close(s);
            assert!(!out.is_empty() && stats.decode_tokens == 7, "decode {} out {}", stats.decode_tokens, out.len());
            assert!(!out.windows(8).any(|w| w == b"</think"), "the thinking span leaked: {:?}", String::from_utf8_lossy(&out));
        }
    }

    /// The GPU prompt / CPU decode symbol: a Gemma-4-path file (LFM3 here)
    /// opens, reports `aether_prompt_on_cpu` 0 and `aether_decode_on_cpu` 1,
    /// and generates. A uniform model (Qwen) is refused before any GPU work,
    /// with no CPU fallback in a Vulkan build: refused, not silently
    /// switched. A build without vulkan is a CPU session by design and is
    /// not this test's subject.
    #[test]
    fn c_abi_gpu_cpu_decode() {
        if !cfg!(feature = "vulkan") {
            return;
        }
        // The refusal needs no GPU (the guard is before `Gpu::new`), so it
        // runs even on a host with no usable Vulkan device.
        let Some(qwen) = golden("gguf/qwen2.5-0.5b-q4_0.gguf") else { return };
        let qpath = CString::new(qwen.to_str().unwrap()).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        unsafe {
            let code = aether_open_gpu_cpu_decode(qpath.as_ptr(), c"0-1".as_ptr(), 128, &mut s);
            if code == AETHER_OK {
                aether_close(s);
            }
            assert_eq!(code, AETHER_ERR_UNSUPPORTED, "a uniform model must be refused, not switched: {:?}", CStr::from_ptr(aether_last_error()));
        }
        let Some(model) = golden("gguf/LFM3-1.7B-QAD-Q4_0.gguf") else { return };
        let path = CString::new(model.to_str().unwrap()).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        unsafe {
            if aether_open_gpu_cpu_decode(path.as_ptr(), c"0-3".as_ptr(), 128, &mut s) != AETHER_OK {
                assert!(!cfg!(all(feature = "vulkan", target_os = "android")), "{:?}", CStr::from_ptr(aether_last_error()));
                return;
            }
            assert_eq!(aether_prompt_on_cpu(s), 0);
            assert_eq!(aether_decode_on_cpu(s), 1);
            let (mut out, mut stats) = (Vec::<u8>::new(), AetherStats::default());
            let prompt = CString::new("Once upon a time").unwrap();
            assert_eq!(aether_generate(s, prompt.as_ptr(), 0, 0.0, 0.9, 4, 1, collect, &mut out as *mut _ as *mut c_void, &mut stats), AETHER_OK);
            assert_eq!(aether_decode_on_cpu(s), 1);
            aether_close(s);
            assert!(!out.is_empty() && stats.decode_tokens > 0, "decode {} out {}", stats.decode_tokens, out.len());
        }
    }

    /// `aether_open_dsp_cpu_decode`: a uniform model and missing cores are
    /// refused; LFM3 prompts on the DSP and decodes on the CPU. Phone only
    /// (the DSP); the library is written next to the test binary.
    #[test]
    fn c_abi_dsp_cpu_decode() {
        if !cfg!(feature = "hexagon") {
            return;
        }
        let dir = std::env::current_exe().unwrap().parent().unwrap().to_str().unwrap().to_string();
        let dir = CString::new(dir).unwrap();
        let Some(model) = golden("gguf/LFM3-1.7B-Q4_K_M.gguf") else { return };
        let path = CString::new(model.to_str().unwrap()).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        unsafe {
            assert_eq!(aether_open_dsp_cpu_decode(path.as_ptr(), dir.as_ptr(), std::ptr::null(), 128, &mut s), AETHER_ERR_ARGUMENT);
            if aether_open_dsp_cpu_decode(path.as_ptr(), dir.as_ptr(), c"2-7".as_ptr(), 128, &mut s) != AETHER_OK {
                assert!(!cfg!(all(feature = "hexagon", target_os = "android")), "{:?}", CStr::from_ptr(aether_last_error()));
                return;
            }
            assert_eq!((aether_prompt_on_cpu(s), aether_decode_on_cpu(s)), (0, 1));
            let (mut out, mut stats) = (Vec::<u8>::new(), AetherStats::default());
            let prompt = CString::new("Once upon a time").unwrap();
            assert_eq!(aether_generate(s, prompt.as_ptr(), 0, 0.0, 0.9, 8, 1, collect, &mut out as *mut _ as *mut c_void, &mut stats), AETHER_OK);
            aether_close(s);
            assert!(!out.is_empty() && stats.decode_tokens > 0, "decode {} out {}", stats.decode_tokens, out.len());
        }
        let Some(qwen) = golden("gguf/qwen2.5-0.5b-q4_0.gguf") else { return };
        let qpath = CString::new(qwen.to_str().unwrap()).unwrap();
        unsafe {
            let code = aether_open_dsp_cpu_decode(qpath.as_ptr(), dir.as_ptr(), c"2-7".as_ptr(), 128, &mut s);
            if code == AETHER_OK {
                aether_close(s);
            }
            assert_eq!(code, AETHER_ERR_UNSUPPORTED, "a uniform model must be refused: {:?}", CStr::from_ptr(aether_last_error()));
        }
    }

    /// `aether_open_loops_dsp`: Dory2 at the asked loop count with its
    /// prompt on the DSP, the count changed after, the same greedy text as
    /// the CPU's; counts the model does not take are refused. Phone only.
    #[test]
    fn c_abi_loops_dsp() {
        if !cfg!(all(feature = "hexagon", target_os = "android")) {
            return;
        }
        let dir = std::env::current_exe().unwrap().parent().unwrap().to_str().unwrap().to_string();
        let dir = CString::new(dir).unwrap();
        let Some(model) = golden("dory2/Dory2.0-4B-Q4_K_M.gguf") else { return };
        let path = CString::new(model.to_str().unwrap()).unwrap();
        let prompt = CString::new("The ocean covers most of the Earth, and its deepest point is in the Mariana Trench. ".repeat(4)).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        let reply = |s: *mut AetherSession| {
            let (mut out, mut stats) = (Vec::<u8>::new(), AetherStats::default());
            // SAFETY: an open session, and `out` and `stats` outlive the call.
            let code = unsafe { aether_generate(s, prompt.as_ptr(), 0, 0.0, 0.9, 8, 1, collect, &mut out as *mut _ as *mut c_void, &mut stats) };
            assert_eq!(code, AETHER_OK);
            assert!(stats.prefill_tokens >= 32 && !out.is_empty());
            out
        };
        unsafe {
            let open = |loops, s: &mut *mut AetherSession| aether_open_loops_dsp(path.as_ptr(), dir.as_ptr(), c"2-7".as_ptr(), 256, AETHER_KV_F16, loops, s);
            assert_ne!(open(5, &mut s), AETHER_OK);
            assert_eq!(open(1, &mut s), AETHER_OK, "{:?}", CStr::from_ptr(aether_last_error()));
            assert_eq!((aether_loops(s), aether_prompt_on_cpu(s), aether_decode_on_cpu(s)), (1, 0, 1));
            let one = reply(s);
            assert_eq!((aether_set_loops(s, 2), aether_loops(s)), (AETHER_OK, 2));
            let two = reply(s);
            aether_close(s);
            assert_eq!(aether_open_loops(path.as_ptr(), c"2-7".as_ptr(), 256, AETHER_KV_F16, 1, &mut s), AETHER_OK);
            assert_eq!(aether_prompt_on_cpu(s), 1);
            assert_eq!(reply(s), one, "1 loop");
            assert_eq!(aether_set_loops(s, 2), AETHER_OK);
            assert_eq!(reply(s), two, "2 loops");
            aether_close(s);
        }
    }

    /// Gemma 4 on the GPU through the C ABI as the app opens it, with
    /// `cores`: its GPU path has no CPU prompt yet, so the session runs the
    /// prompt on the GPU (`aether_prompt_on_cpu` 0) instead of failing. In
    /// chat mode, greedy, it answers as the CPU path and llama.cpp do
    /// (results/phase-gemma4.md) and stops at the end of its turn.
    #[test]
    fn c_abi_gpu_gemma4() {
        let Some(model) = golden("gguf/gemma-4-E2B-it-Q4_0.gguf") else { return };
        let path = CString::new(model.to_str().unwrap()).unwrap();
        let mut s: *mut AetherSession = std::ptr::null_mut();
        unsafe {
            if aether_open_gpu(path.as_ptr(), c"0-1".as_ptr(), 128, &mut s) != AETHER_OK {
                assert!(!cfg!(all(feature = "vulkan", target_os = "android")), "{:?}", CStr::from_ptr(aether_last_error()));
                return;
            }
            assert_eq!(aether_prompt_on_cpu(s), 0);
            let (mut out, mut stats) = (Vec::<u8>::new(), AetherStats::default());
            let prompt = CString::new("What is 2+2? Answer in one sentence.").unwrap();
            assert_eq!(aether_generate(s, prompt.as_ptr(), 1, 0.0, 0.9, 32, 1, collect, &mut out as *mut _ as *mut c_void, &mut stats), AETHER_OK);
            aether_close(s);
            let text = String::from_utf8(out).unwrap();
            assert_eq!(text.trim(), "Two plus two equals four.", "{text:?}");
            assert!(stats.decode_tokens < 32, "did not stop at the end of the turn");
        }
    }
}
