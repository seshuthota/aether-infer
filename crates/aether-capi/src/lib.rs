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

use aether::{Backend, Error, ErrorKind, GenerateOptions, LoadOptions, Model, Session};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

pub const AETHER_OK: c_int = 0;
pub const AETHER_ERR_ARGUMENT: c_int = 1;
pub const AETHER_ERR_LOAD: c_int = 2;
pub const AETHER_ERR_PANIC: c_int = 3;
pub const AETHER_ERR_BACKEND: c_int = 4;

/// What C holds: a session of the Rust API ([`aether::Session`]) and the
/// prompt lookup settings (`aether_set_lookup`; draft length 0 = off).
pub struct AetherSession {
    session: Session,
    lookup_k: usize,
    lookup_ngram: usize,
    /// `aether_set_hide_think`: keep a reasoning span out of the callback.
    hide_think: bool,
    /// `aether_set_thinking`: the template's reasoning switch; -1 = the family's default.
    thinking: c_int,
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

/// Receives each piece of generated text: `len` bytes of UTF-8 (a piece can
/// end in the middle of a multi-byte character; the next piece completes
/// it). Return non-zero to continue, 0 to stop generating.
pub type AetherTokenCallback = extern "C" fn(bytes: *const u8, len: usize, user: *mut c_void) -> c_int;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: impl Into<Vec<u8>>) {
    let msg = CString::new(msg).unwrap_or_else(|_| CString::new("error message contained NUL").unwrap());
    LAST_ERROR.with(|e| *e.borrow_mut() = msg);
}

/// Records `e` as the last error and returns its code: bad arguments are
/// `AETHER_ERR_ARGUMENT`, a device failure while running
/// `AETHER_ERR_BACKEND`, and anything else (a file, a format, a build
/// without the feature) `AETHER_ERR_LOAD`.
fn error_code(e: &Error) -> c_int {
    set_error(e.message());
    match e.kind() {
        ErrorKind::InvalidInput => AETHER_ERR_ARGUMENT,
        ErrorKind::Backend => AETHER_ERR_BACKEND,
        _ => AETHER_ERR_LOAD,
    }
}

/// Runs `body`, converting a panic into `AETHER_ERR_PANIC`.
fn guard(body: impl FnOnce() -> c_int) -> c_int {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(code) => code,
        Err(p) => {
            let msg = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "panic".into());
            set_error(format!("internal error: {msg}"));
            AETHER_ERR_PANIC
        }
    }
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
    if out.is_null() {
        set_error("out is null");
        return AETHER_ERR_ARGUMENT;
    }
    // SAFETY: caller's contract.
    let path = match unsafe { str_arg(path, "path") } {
        Ok(p) => p,
        Err(code) => return code,
    };
    let load = |backend| Model::load(path, &LoadOptions { backend, context: max_seq as usize, ..Default::default() });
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
            let s = AetherSession { session, lookup_k: 0, lookup_ngram: 2, hide_think: false, thinking: -1 };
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
        let AetherSession { session, lookup_k, lookup_ngram, hide_think, thinking } = match unsafe { session_arg(session) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        // SAFETY: caller's contract.
        let prompt = match unsafe { str_arg(prompt, "prompt") } {
            Ok(p) => p,
            Err(code) => return code,
        };
        let opts = GenerateOptions {
            chat: chat != 0,
            temperature: Some(temperature),
            top_p: Some(top_p),
            top_k: Some(0),
            seed: seed.max(1),
            max_tokens: max_tokens as usize,
            lookup: *lookup_k,
            ngram: *lookup_ngram,
            hide_think: *hide_think,
            thinking: match *thinking {
                -1 => None,
                0 => Some(false),
                _ => Some(true),
            },
            ..Default::default()
        };
        // The C ABI promises the whole reply fits: a request past the
        // context is an error, not a shorter reply.
        let (prompt_len, context) = (session.prompt_len(prompt, &opts), session.context());
        if prompt_len + max_tokens as usize > context {
            set_error(format!("prompt ({prompt_len} tokens) + max_tokens ({max_tokens}) exceeds the context ({context})"));
            return AETHER_ERR_ARGUMENT;
        }
        let st = match session.generate(prompt, &opts, |piece| on_text(piece.as_ptr(), piece.len(), user) != 0) {
            Ok(st) => st,
            Err(e) => return error_code(&e),
        };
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

/// Loads a Q4_0 or Q4_K_M `.gguf` for decoding on the GPU (Vulkan). With
/// `cores` (as in `aether_open`), a second copy of the model on those CPU
/// cores runs each prompt as one batch and hands its KV cache to the GPU;
/// with null or "", the prompt runs on the GPU, batched as well. Gemma 4
/// has no CPU prompt on this path yet: it runs its prompt on the GPU even
/// with `cores` (`aether_prompt_on_cpu` tells which).
/// `max_seq` as in `aether_open`. Fails with `AETHER_ERR_LOAD` when the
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

/// Loads a `--pure` Q4_0 `.gguf` (or a Q4_K_M one) for the Hexagon DSP:
/// prompts in batches on its matrix unit (HMX; for Q4_K_M, 8 tokens a
/// call on the vector units), then one DSP call per token. `dir` is a
/// writable directory the DSP library is written to and loaded from (an
/// app's files directory). `max_seq` as in `aether_open`. Fails with
/// `AETHER_ERR_LOAD` when the library was built without the `hexagon`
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

/// Whether `session` runs its prompts on the CPU: 1 for an `aether_open`
/// session and for a GPU one opened with `cores` whose model takes a CPU
/// prompt; 0 where the GPU or the DSP runs the prompt (a GPU session of
/// Gemma 4 does even with `cores`); `AETHER_ERR_ARGUMENT` for null.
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

// The library's test helpers, compiled into this crate for its tests only:
// `golden` finds testdata at the workspace root (`../..`).
#[cfg(test)]
#[path = "../../aether/src/testutil.rs"]
#[allow(dead_code)] // this crate's tests use only `golden`
mod testutil;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::golden;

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
            assert_eq!(aether_generate(s, std::ptr::null(), 0, 0.0, 0.9, 8, 1, collect, std::ptr::null_mut(), std::ptr::null_mut()), AETHER_ERR_ARGUMENT);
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
