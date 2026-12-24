//! `aether serve`: an OpenAI-compatible HTTP server, with `llama-server`'s
//! flags and endpoints, so clients written for either work by changing the
//! base URL.
//!
//!   aether serve -m qwen2.5-0.5b-q4_0.gguf --port 8080
//!   curl localhost:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"Hi"}]}'
//!
//! Endpoints: `POST /v1/chat/completions`, `POST /v1/completions` (both
//! with `stream`, server-sent events ending in `data: [DONE]`),
//! `GET /v1/models`, `GET /health`, `POST /tokenize`, `POST /detokenize`,
//! and with `--whisper` OpenAI's `POST /v1/audio/transcriptions` and
//! `/v1/audio/translations` (multipart uploads of a 16 kHz WAV), and with
//! `--tts` OpenAI's `POST /v1/audio/speech` (a WAV, or raw PCM streamed as
//! it is made);
//! the `/v1` prefix is optional, as in `llama-server`. The JSON is shaped
//! as `llama-server`'s (`usage`, `timings`, the chunks of a stream).
//!
//! The shape (plan `release-and-llamacpp-compat.md`, section 4.3): threads,
//! not async. The model is loaded once; each of the `-np` slots is a thread
//! with a session of its own (its own KV cache; on the CPU its own cores),
//! and every HTTP request gets a thread that waits for a free slot, at most
//! `--queue` of them at once (then 503). A request goes to the free slot
//! whose last conversation shares the longest start with it, so the next
//! turn of a chat reuses that slot's KV cache.
//!
//! HTTP comes from `tiny_http`; the JSON from `serde_json`. Networking stays
//! out of the engine (the library has no dependency on either).

use crate::args::{Args, CacheType, Device, Kind};
use aether::{
    Audio, Backend, Error, ErrorKind, Finish, Format, GenerateOptions, KvCache, LoadOptions, Message, Model, Role, SpeakOptions, Stats, Synthesizer,
    SynthesizerOptions, Tool, ToolCall, TranscribeOptions, Transcriber, Transcript,
};
use serde_json::{Map, Value, json};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};
use tiny_http::{Header, Method, Request, Response, Server};

const HELP: &str = "usage: aether serve -m MODEL [flags]

An OpenAI-compatible server (llama-server's flags and endpoints):
  POST /v1/chat/completions, POST /v1/completions, GET /v1/models,
  GET /health, POST /tokenize, POST /detokenize
and with --whisper (or an LFM3-Audio model and its --mmproj), OpenAI's speech endpoints:
  POST /v1/audio/transcriptions, POST /v1/audio/translations
and with --tts (or an LFM3-Audio model and its --mmproj), OpenAI's speech synthesis:
  POST /v1/audio/speech

llama-server's flags:
  -m, --model PATH          GGUF file, Hugging Face directory or llama2.c .bin
  -a, --alias NAME          the model's name in the API (default: the file's name)
  --host ADDR               address to listen on (default 127.0.0.1; 0.0.0.0 for every interface)
  --port N                  port (default 8080)
  --api-key KEY             require `Authorization: Bearer KEY` (a comma list for several keys)
  --api-key-file FILE       the keys, one per line
  -np, --parallel N         slots: conversations served at once (default 1). On the CPU
                            the cores are dealt out among the slots, each its own
  -c, --ctx-size N          context positions of each slot (default 4096; 0 = the model's own)
  -ctk, --cache-type-k T    KV cache format on the CPU: f32 (default), f16 or q8_0
  -ctv, --cache-type-v T    the same as -ctk (keys and values share one format)
  --loops N                 a looped model (Dory2): loops per token, 1 to 4 (default: the file's; also
                            llama.cpp's --override-kv dory2.num_loops=int:N)
  --mmproj FILE             a vision encoder: /v1/chat/completions (LFM3-VL) or /v1/decide
                            (Intern-Decision) then takes images, as data URLs; or
                            LFM3-Audio's audio mmproj: the audio endpoints transcribe and
                            speak with the model itself (unless --whisper / --tts is given)
  --image-max-tokens N      the most tokens one image becomes (default 256)
  -n, --n-predict N         a request's default max_tokens (default -1: until the context is full)
  -t, --threads N           CPU threads, one per core (default: one per physical core)
  -C, --cpu-mask M          the cores, as a hex mask (0xfc = cores 2-7)
  -ngl, --n-gpu-layers N    0 = CPU, more = the whole model on the GPU (Vulkan builds; -np 1)
  -dev, --device D          cpu | gpu | dsp (also none, Vulkan0, HTP0)
  --temp, --top-k, --top-p, --min-p, -s/--seed, --repeat-penalty, --repeat-last-n,
  --presence-penalty, --frequency-penalty
                            sampling defaults, for requests that do not set them
                            (unset: the model family's, as `aether run`)
  --reasoning-budget N      0 = reasoning off by default (LFM3, Gemma 4); -1 = the family's

Aether's own:
  --whisper DIR             a Whisper checkpoint directory for the audio endpoints (a 16 kHz
                            WAV in the multipart `file` field; response_format json, text,
                            verbose_json, srt or vtt). It runs on the same cores as the slots
  --tts MODEL               a Qwen3-TTS GGUF (aether quantize) or checkpoint directory for /v1/audio/speech (JSON: input,
                            voice, response_format wav or pcm (24 kHz 16-bit mono, streamed),
                            and Aether's language, seed, temperature). Same cores as the slots
  --tts-format F            the synthesizer's talker and code predictor: f32 (default), q8_0, q5_0, q4_0 or q4_k_m
  --tts-imatrix FILE        quantize --tts-format with this importance matrix (aether imatrix -m TTS_DIR)
  --cores LIST              the cores as a list (2-7)
  --cpu-prompt              with the GPU: the prompt on the CPU, decode on the GPU
  --cpu-decode              with the GPU or the DSP: the prompt there, decode on the CPU (Gemma 4, LFM3)
  --mmproj-gpu              the mmproj's encoders (images, audio) on the GPU, the LM on -dev
  --queue N                 requests that may wait for a slot (default 64; more get 503)

Accepted and ignored (with a warning): -cb, --cont-batching, -kvu, --kv-unified, --no-webui,
  --metrics, --slots, --no-slots, --jinja, --chat-template T, --threads-http N, -to N,
  -fa, --mlock, --no-mmap, -b, -ub";

/// What the server holds: the model, the slots and the request defaults.
struct App {
    model: Model,
    alias: String,
    keys: Vec<String>,
    /// Sampling and template defaults from the flags; a request overrides them.
    defaults: GenerateOptions,
    /// A request's max_tokens when it gives none (-1: the context).
    n_predict: i64,
    created: u64,
    slots: Slots,
    /// `--whisper`: the speech model of the audio endpoints.
    whisper: Option<Transcriber>,
    /// `--tts`: the speech synthesizer of `/v1/audio/speech`.
    tts: Option<Synthesizer>,
    /// `--queue`: the requests that may wait for the speech recognizer and
    /// for the synthesizer (each runs one request at a time), and the
    /// requests each has now, running or waiting.
    queue: usize,
    in_whisper: AtomicUsize,
    in_tts: AtomicUsize,
}

/// A request's place with a one-at-a-time audio model: `None` (503) when
/// one is running and `queue` are already waiting; given back on drop.
struct Place<'a>(&'a AtomicUsize);

impl<'a> Place<'a> {
    fn take(count: &'a AtomicUsize, queue: usize) -> Option<Place<'a>> {
        let mut n = count.load(Ordering::Acquire);
        while n <= queue {
            match count.compare_exchange_weak(n, n + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(Place(count)),
                Err(now) => n = now,
            }
        }
        None
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn queue_full() -> ApiError {
    ApiError { status: 503, kind: "unavailable_error", message: "the model is busy and the queue is full".into() }
}

pub fn main(items: Vec<String>) {
    let mut args = Args::new("serve", items);
    let mut dev = Device::default();
    let mut model = None::<PathBuf>;
    let (mut alias, mut host, mut port) = (None::<String>, "127.0.0.1".to_string(), 8080u16);
    let (mut keys, mut parallel, mut ctx, mut n_predict, mut queue) = (Vec::<String>::new(), 1usize, 4096usize, -1i64, 64usize);
    let (mut mmproj, mut image_max_tokens, mut whisper) = (None::<PathBuf>, 256usize, None::<PathBuf>);
    let (mut tts, mut tts_load) = (None::<PathBuf>, SynthesizerOptions::default());
    let mut defaults = GenerateOptions::default();
    let mut cache = CacheType::default();
    let mut loops = None::<usize>;
    while let Some(flag) = args.next() {
        if dev.take(&flag, &mut args) || cache.take(&flag, &mut args) || args.ignored(&flag) || ignored(&flag, &mut args) {
            continue;
        }
        match flag.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return;
            }
            "-m" | "--model" => model = Some(args.value(&flag).into()),
            "-a" | "--alias" => alias = Some(args.value(&flag)),
            "--host" => host = args.value(&flag),
            "--port" => port = args.parse(&flag),
            "--api-key" => keys.extend(args.value(&flag).split(',').map(str::to_string)),
            "--api-key-file" => {
                let f = args.value(&flag);
                let text = std::fs::read_to_string(&f).unwrap_or_else(|e| args.fail(&format!("{flag} {f}: {e}")));
                keys.extend(text.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_string));
            }
            "-np" | "--parallel" => parallel = args.parse(&flag),
            "-c" | "--ctx-size" => ctx = args.parse(&flag),
            "--loops" | "--override-kv" => loops = Some(args.loops(&flag)),
            "--mmproj" => mmproj = Some(args.value(&flag).into()),
            "--image-max-tokens" => image_max_tokens = args.parse(&flag),
            "--whisper" => whisper = Some(args.value(&flag).into()),
            "--tts" => tts = Some(args.value(&flag).into()),
            "--tts-format" => {
                let v = args.value(&flag);
                tts_load.format = match Format::parse(&v) {
                    Some(f) => f,
                    _ => args.fail(&format!("{flag} {v}: f32, q8_0, q5_0, q4_0 or q4_k_m")),
                }
            }
            "--tts-imatrix" => tts_load.imatrix = Some(args.value(&flag).into()),
            "-n" | "--n-predict" | "--predict" => n_predict = args.parse(&flag),
            "--queue" => queue = args.parse(&flag),
            "--temp" => defaults.temperature = Some(args.parse(&flag)),
            "--top-k" => defaults.top_k = Some(args.parse(&flag)),
            "--top-p" => defaults.top_p = Some(args.parse(&flag)),
            "--min-p" => defaults.min_p = args.parse(&flag),
            "-s" | "--seed" => defaults.seed = seed(args.parse(&flag)),
            "--repeat-penalty" => defaults.penalties.repeat = args.parse(&flag),
            "--repeat-last-n" => defaults.penalties.last_n = last_n(args.parse(&flag), usize::MAX),
            "--presence-penalty" => defaults.penalties.presence = args.parse(&flag),
            "--frequency-penalty" => defaults.penalties.frequency = args.parse(&flag),
            "--reasoning-budget" => {
                defaults.thinking = match args.parse::<i64>(&flag) {
                    0 => Some(false),
                    b if b < 0 => None,
                    _ => args.fail("--reasoning-budget: only 0 (off) and -1 (the family's default) are supported"),
                }
            }
            _ => args.unknown(&flag),
        }
    }
    let model_path = model.unwrap_or_else(|| args.fail("-m MODEL is required"));
    keys.retain(|k| !k.is_empty());
    if parallel == 0 {
        args.fail("-np must be at least 1");
    }
    if parallel > 1 && dev.kind != Kind::Cpu {
        args.fail("the GPU and the DSP hold one session at a time: use -np 1 there");
    }
    // Each slot gets cores of its own, dealt out fastest first, so every
    // slot's first thread (the one that also samples) is on a fast core.
    let cores = dev.cpu_cores();
    if dev.kind == Kind::Cpu && parallel > cores.len() {
        args.fail(&format!("-np {parallel} needs at least {parallel} cores, one per slot; {} are given", cores.len()));
    }
    let groups: Vec<Option<Vec<usize>>> =
        (0..parallel).map(|i| (dev.kind == Kind::Cpu).then(|| cores.iter().skip(i).step_by(parallel).copied().collect())).collect();

    let load = LoadOptions {
        backend: dev.backend(),
        context: if ctx == 0 { usize::MAX } else { ctx },
        mmproj,
        image_max_tokens,
        encoders_on_gpu: dev.mmproj_gpu,
        kv_cache: cache.get(&args, KvCache::F32),
        loops,
        ..Default::default()
    };
    let model = Model::load(&model_path, &load).unwrap_or_else(|e| crate::die(e));
    eprintln!("{}", model.summary());
    let slots = Slots::start(&model, groups, queue).unwrap_or_else(|e| crate::die(e));
    let alias = alias.unwrap_or_else(|| model_path.file_name().map_or_else(|| model_path.display().to_string(), |n| n.to_string_lossy().into_owned()));
    let whisper = match whisper {
        Some(dir) => {
            let t = Transcriber::load(&dir, &Backend::Cpu { cores: Some(cores.clone()) }).unwrap_or_else(|e| crate::die(e));
            eprintln!("whisper: {} ({} languages)", dir.display(), t.languages().len());
            Some(t)
        }
        None if model.has_audio() => {
            let t = Transcriber::from_model(&model).unwrap_or_else(|e| crate::die(e));
            eprintln!("speech recognition: the model itself ({} languages)", t.languages().len());
            Some(t)
        }
        None => None,
    };
    let tts = match tts {
        Some(dir) => {
            let t = Synthesizer::load_with(&dir, &Backend::Cpu { cores: Some(cores.clone()) }, &tts_load).unwrap_or_else(|e| crate::die(e));
            eprintln!("tts: {} ({} voices)", dir.display(), t.voices().len());
            Some(t)
        }
        // LFM3-Audio speaks itself when its mmproj has the speech generator.
        None => Synthesizer::from_model(&model).ok().inspect(|t| eprintln!("tts: the model itself (voices {})", t.voices().join(", "))),
    };
    let (in_whisper, in_tts) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let app = Arc::new(App { model, alias, keys, defaults, n_predict, created: now(), slots, whisper, tts, queue, in_whisper, in_tts });

    let server = Server::http((host.as_str(), port)).unwrap_or_else(|e| {
        eprintln!("aether serve: cannot listen on {host}:{port}: {e}");
        std::process::exit(1)
    });
    eprintln!("aether serve: listening on http://{host}:{port} ({parallel} slot(s), {} positions each)", app.model.context());
    for request in server.incoming_requests() {
        let app = Arc::clone(&app);
        std::thread::spawn(move || handle(&app, request));
    }
}

/// `llama-server` flags that change nothing here, named in a warning.
fn ignored(flag: &str, args: &mut Args) -> bool {
    let why = match flag {
        "-cb" | "--cont-batching" | "-nocb" | "--no-cont-batching" => "each slot runs its own session; there is no batching across slots",
        "-kvu" | "--kv-unified" | "-no-kvu" | "--no-kv-unified" => "each slot has a KV cache of its own, -c positions long",
        "--no-webui" | "--webui" => "there is no web UI here",
        "--metrics" | "--slots" | "--no-slots" => "that endpoint is not served here",
        "--chat-template" | "--chat-template-file" => {
            args.value(flag);
            "chat templates are the model family's own (docs/llama-cpp-migration.md)"
        }
        "--threads-http" | "-to" | "--timeout" => {
            args.value(flag);
            "one thread per request, no timeout"
        }
        _ => return false,
    };
    eprintln!("aether serve: ignoring {flag}: {why}");
    true
}

/// llama.cpp's seed (-1 = random) as ours (0 = from the clock); a request's
/// seed 0 still gives a repeatable run.
fn seed(s: i64) -> u64 {
    match s {
        s if s < 0 => 0,
        0 => 0x5eed,
        s => s as u64,
    }
}

/// `repeat_last_n`: -1 is the whole context, 0 turns the penalties off.
fn last_n(n: i64, ctx: usize) -> usize {
    if n < 0 { ctx } else { n as usize }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

// ---------------------------------------------------------------- slots ---

/// What a slot is asked to generate.
enum Prompt {
    Chat(Vec<Message>),
    Text(String),
    /// A decision request's JSON (`POST /v1/decide`): the answer comes back
    /// as one `Event::Text` holding the answer's JSON.
    /// A decision request and its decoded images.
    Decide(String, Vec<aether::Image>),
}

struct Job {
    prompt: Prompt,
    opts: GenerateOptions,
    /// The prompt as text (the chat template applied), to choose the slot
    /// next time.
    rendered: String,
    /// `cache_prompt`: reuse what the slot's KV cache holds (the default).
    reuse: bool,
    events: mpsc::Sender<Event>,
}

/// What a slot reports while it generates.
enum Event {
    /// Reply text, whole UTF-8 characters only.
    Text(String),
    Done(Stats),
    Failed(Error),
}

/// The slots: one thread each, with a session of its own.
struct Slots {
    jobs: Vec<mpsc::Sender<Job>>,
    state: Arc<(Mutex<SlotState>, Condvar)>,
    queue: usize,
}

struct SlotState {
    /// Per slot: free or not, the text of its last conversation (prompt and
    /// reply), and when it was last used.
    free: Vec<bool>,
    text: Vec<String>,
    used: Vec<u64>,
    clock: u64,
    waiting: usize,
}

impl Slots {
    /// One thread per entry of `groups`, each making its session there:
    /// on the cores of its group (CPU), or the model's one session.
    fn start(model: &Model, groups: Vec<Option<Vec<usize>>>, queue: usize) -> Result<Slots, Error> {
        let n = groups.len();
        let state =
            Arc::new((Mutex::new(SlotState { free: vec![true; n], text: vec![String::new(); n], used: vec![0; n], clock: 0, waiting: 0 }), Condvar::new()));
        let mut jobs = Vec::new();
        for (i, cores) in groups.into_iter().enumerate() {
            let (tx, rx) = mpsc::channel::<Job>();
            let (ready_tx, ready_rx) = mpsc::channel();
            let (model, state) = (model.clone(), Arc::clone(&state));
            std::thread::Builder::new()
                .name(format!("aether-slot{i}"))
                .spawn(move || {
                    // The session is made on this thread: the CPU pool pins
                    // its caller, and this thread runs the session's share 0.
                    let session = match &cores {
                        Some(c) => model.session_on(c),
                        None => model.session(),
                    };
                    let mut session = match session {
                        Ok(s) => {
                            let _ = ready_tx.send(Ok(()));
                            s
                        }
                        Err(e) => {
                            let _ = ready_tx.send(Err(e));
                            return;
                        }
                    };
                    for job in rx {
                        let text = run(&mut session, &job);
                        let (lock, cv) = &*state;
                        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                        st.clock += 1;
                        (st.free[i], st.text[i], st.used[i]) = (true, text, st.clock);
                        cv.notify_all();
                    }
                })
                .map_err(|e| Error::new(ErrorKind::Backend, format!("a slot's thread: {e}")))?;
            ready_rx.recv().map_err(|_| Error::new(ErrorKind::Backend, "a slot's thread ended"))??;
            jobs.push(tx);
        }
        Ok(Slots { jobs, state, queue })
    }

    /// Waits for a free slot and gives it the job; `None` when the queue is
    /// full. The free slot whose last conversation shares the longest start
    /// with the prompt is taken (its KV cache is reused), else the one used
    /// longest ago.
    fn submit(&self, job: Job) -> Option<()> {
        let (lock, cv) = &*self.state;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !st.free.contains(&true) {
            if st.waiting >= self.queue {
                return None;
            }
            st.waiting += 1;
            while !st.free.contains(&true) {
                st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.waiting -= 1;
        }
        let common = |t: &str| t.bytes().zip(job.rendered.bytes()).take_while(|(a, b)| a == b).count();
        let i = (0..st.free.len()).filter(|&i| st.free[i]).max_by_key(|&i| (common(&st.text[i]), std::cmp::Reverse(st.used[i]))).unwrap();
        st.free[i] = false;
        drop(st);
        // A slot thread lives as long as the server; if it has died, the job
        // is dropped and the request sees its channel close.
        let _ = self.jobs[i].send(job);
        Some(())
    }
}

/// Runs one job on a slot's session, sending its events; returns the
/// conversation's text as the slot now holds it.
fn run(session: &mut aether::Session, job: &Job) -> String {
    let mut utf8 = Utf8::default();
    let mut reply = String::new();
    let tx = &job.events;
    let mut emit = |bytes: &[u8]| {
        let s = utf8.push(bytes);
        reply.push_str(&s);
        // A closed channel is a client that went away: stop generating.
        s.is_empty() || tx.send(Event::Text(s)).is_ok()
    };
    if !job.reuse {
        session.clear();
    }
    // A panic in the engine fails this request, not the server.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match &job.prompt {
        Prompt::Chat(m) => session.chat(m, &job.opts, &mut emit),
        Prompt::Text(p) => session.generate(p, &job.opts, &mut emit),
        Prompt::Decide(r, images) => session.decide_images(r, images).map(|d| {
            let _ = tx.send(Event::Text(d.to_json()));
            Stats::default()
        }),
    }));
    let tail = utf8.finish();
    reply.push_str(&tail);
    let event = match result {
        Ok(Ok(stats)) => {
            if !tail.is_empty() {
                let _ = tx.send(Event::Text(tail));
            }
            Event::Done(stats)
        }
        Ok(Err(e)) => Event::Failed(e),
        Err(_) => Event::Failed(Error::new(ErrorKind::Backend, "the engine panicked on this request")),
    };
    let _ = tx.send(event);
    job.rendered.clone() + &reply
}

/// Holds back an incomplete UTF-8 character at the end of a piece (a
/// token may end inside one), so every text sent is whole characters.
#[derive(Default)]
struct Utf8 {
    held: Vec<u8>,
}

impl Utf8 {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.held.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.held) {
                Ok(s) => {
                    out.push_str(s);
                    self.held.clear();
                    return out;
                }
                Err(e) => {
                    let ok = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.held[..ok]).unwrap_or_default());
                    match e.error_len() {
                        // Incomplete at the end: keep it for the next piece.
                        None => {
                            self.held.drain(..ok);
                            return out;
                        }
                        // Invalid: a replacement character, then go on.
                        Some(bad) => {
                            out.push(char::REPLACEMENT_CHARACTER);
                            self.held.drain(..ok + bad);
                        }
                    }
                }
            }
        }
    }

    fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.held).into_owned();
        self.held.clear();
        out
    }
}

// ----------------------------------------------------------------- HTTP ---

/// An error answer, shaped as `llama-server`'s.
struct ApiError {
    status: u16,
    kind: &'static str,
    message: String,
}

impl ApiError {
    fn bad(message: impl Into<String>) -> ApiError {
        ApiError { status: 400, kind: "invalid_request_error", message: message.into() }
    }

    fn body(&self) -> Value {
        json!({"error": {"code": self.status, "message": self.message, "type": self.kind}})
    }
}

impl From<Error> for ApiError {
    fn from(e: Error) -> ApiError {
        match e.kind() {
            ErrorKind::InvalidInput | ErrorKind::Unsupported => ApiError::bad(e.message()),
            _ => ApiError { status: 500, kind: "server_error", message: e.message().to_string() },
        }
    }
}

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("a valid header")
}

/// The headers every answer carries: CORS, so a page in a browser can call
/// the server, as `llama-server` allows.
fn common_headers() -> Vec<Header> {
    vec![
        header("Server", concat!("aether/", env!("CARGO_PKG_VERSION"))),
        header("Access-Control-Allow-Origin", "*"),
        header("Access-Control-Allow-Headers", "*"),
        header("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
    ]
}

fn respond_json(request: Request, status: u16, body: &Value) {
    let mut response = Response::from_string(body.to_string()).with_status_code(status);
    for h in common_headers() {
        response.add_header(h);
    }
    response.add_header(header("Content-Type", "application/json; charset=utf-8"));
    let _ = request.respond(response);
}

fn handle(app: &App, mut request: Request) {
    let path = request.url().split('?').next().unwrap_or("").trim_end_matches('/').to_string();
    let method = request.method().clone();
    if method == Method::Options {
        let mut response = Response::empty(204);
        for h in common_headers() {
            response.add_header(h);
        }
        let _ = request.respond(response);
        return;
    }
    // As llama-server: the health and model list need no key.
    let public = matches!(path.as_str(), "/health" | "/v1/health" | "/models" | "/v1/models");
    if !app.keys.is_empty() && !public {
        let given = request.headers().iter().find(|h| h.field.equiv("Authorization")).map(|h| h.value.as_str().to_string());
        let key = given.as_deref().and_then(|v| v.strip_prefix("Bearer ")).map(str::trim);
        if !key.is_some_and(|k| app.keys.iter().any(|a| a == k)) {
            let e = ApiError { status: 401, kind: "authentication_error", message: "Invalid API Key".into() };
            return respond_json(request, 401, &e.body());
        }
    }
    let result = match (&method, path.as_str()) {
        (Method::Get, "/health" | "/v1/health") => Ok(json!({"status": "ok"})),
        (Method::Get, "/models" | "/v1/models") => Ok(models(app)),
        (Method::Post, "/v1/chat/completions" | "/chat/completions") => return completion(app, request, true),
        (Method::Post, "/v1/completions" | "/completions") => return completion(app, request, false),
        (Method::Post, "/tokenize") => body(&mut request).and_then(|b| tokenize(app, &b)),
        (Method::Post, "/detokenize") => body(&mut request).and_then(|b| detokenize(app, &b)),
        (Method::Post, "/v1/decide" | "/decide") => return decide(app, request),
        (Method::Post, "/v1/audio/transcriptions" | "/audio/transcriptions") => return audio(app, request, false),
        (Method::Post, "/v1/audio/translations" | "/audio/translations") => return audio(app, request, true),
        (Method::Post, "/v1/audio/speech" | "/audio/speech") => return speech(app, request),
        _ => Err(ApiError { status: 404, kind: "not_found_error", message: "File Not Found".into() }),
    };
    match result {
        Ok(v) => respond_json(request, 200, &v),
        Err(e) => respond_json(request, e.status, &e.body()),
    }
}

/// The request's body as a JSON object.
fn body(request: &mut Request) -> Result<Map<String, Value>, ApiError> {
    let mut text = String::new();
    request.as_reader().take(64 << 20).read_to_string(&mut text).map_err(|e| ApiError::bad(format!("reading the body: {e}")))?;
    match serde_json::from_str(&text) {
        Ok(Value::Object(m)) => Ok(m),
        Ok(_) => Err(ApiError::bad("the body must be a JSON object")),
        Err(e) => Err(ApiError::bad(format!("the body is not valid JSON: {e}"))),
    }
}

/// `POST /v1/decide`: a decision request (`aether decide`'s JSON, read as
/// sent: its key order is the question order) on a free slot; the answer's
/// JSON as it comes from `Decision::to_json`. Its `"images"` are data URLs
/// (`data:image/png;base64,...`): a server opens no files a request names.
fn decide(app: &App, mut request: Request) {
    let mut text = String::new();
    if let Err(e) = request.as_reader().take(64 << 20).read_to_string(&mut text) {
        let e = ApiError::bad(format!("reading the body: {e}"));
        return respond_json(request, e.status, &e.body());
    }
    let images = crate::images::named(&text).and_then(|named| {
        named
            .iter()
            .enumerate()
            .map(|(k, n)| crate::images::from_data_url(n).map_err(|e| format!("image {}: {e} (images are data URLs: data:image/png;base64,...)", k + 1)))
            .collect::<Result<Vec<_>, _>>()
    });
    let images = match images {
        Ok(i) => i,
        Err(e) => {
            let e = ApiError::bad(e);
            return respond_json(request, e.status, &e.body());
        }
    };
    let (tx, rx) = mpsc::channel();
    let job = Job { prompt: Prompt::Decide(text, images), opts: app.defaults.clone(), rendered: String::new(), reuse: false, events: tx };
    if app.slots.submit(job).is_none() {
        let e = ApiError { status: 503, kind: "unavailable_error", message: "all slots are busy and the queue is full".into() };
        return respond_json(request, 503, &e.body());
    }
    match rx.recv() {
        Ok(Event::Text(json)) => {
            let mut response = Response::from_string(json).with_status_code(200);
            for h in common_headers() {
                response.add_header(h);
            }
            response.add_header(header("Content-Type", "application/json; charset=utf-8"));
            let _ = request.respond(response);
        }
        Ok(Event::Failed(e)) => {
            let e = ApiError::from(e);
            respond_json(request, e.status, &e.body())
        }
        _ => {
            let e = ApiError::from(Error::new(ErrorKind::Backend, "the slot went away"));
            respond_json(request, e.status, &e.body())
        }
    }
}

/// `POST /v1/audio/transcriptions` and `/v1/audio/translations`, OpenAI's
/// shape: a multipart form with the audio in `file` (here a 16 kHz WAV) and
/// optionally `language`, `response_format` (`json`, `text`,
/// `verbose_json`, `srt`, `vtt`) and `model` (ignored: the server has one).
/// Decoding is greedy with no prompt, so a `prompt` or a `temperature`
/// other than 0 is refused rather than ignored.
fn audio(app: &App, mut request: Request, translate: bool) {
    let fail = |request: Request, e: ApiError| respond_json(request, e.status, &e.body());
    let Some(whisper) = &app.whisper else {
        return fail(
            request,
            ApiError {
                status: 404,
                kind: "not_found_error",
                message: "no speech model: start the server with --whisper DIR (or an LFM3-Audio model and its --mmproj)".into(),
            },
        );
    };
    let content_type = request.headers().iter().find(|h| h.field.equiv("Content-Type")).map(|h| h.value.as_str().to_string()).unwrap_or_default();
    let Some(boundary) = crate::multipart::boundary(&content_type) else {
        return fail(request, ApiError::bad("the body must be multipart/form-data (curl -F file=@clip.wav)"));
    };
    let mut body = Vec::new();
    if let Err(e) = request.as_reader().take(256 << 20).read_to_end(&mut body) {
        return fail(request, ApiError::bad(format!("reading the body: {e}")));
    }
    let parts = match crate::multipart::parse(&body, &boundary) {
        Ok(p) => p,
        Err(e) => return fail(request, ApiError::bad(e)),
    };
    let field = |name: &str| parts.iter().find(|p| p.name == name).map(|p| String::from_utf8_lossy(&p.data).trim().to_string());
    let Some(file) = parts.iter().find(|p| p.name == "file") else { return fail(request, ApiError::bad("no `file` field")) };
    if field("prompt").is_some_and(|p| !p.is_empty()) {
        return fail(request, ApiError::bad("`prompt` is not supported (decoding starts from no previous text)"));
    }
    if field("temperature").is_some_and(|t| !t.parse::<f64>().is_ok_and(|t| t == 0.0)) {
        return fail(request, ApiError::bad("only `temperature` 0 is supported (greedy decoding)"));
    }
    let format = field("response_format").unwrap_or_else(|| "json".into());
    if !matches!(format.as_str(), "json" | "text" | "verbose_json" | "srt" | "vtt") {
        return fail(request, ApiError::bad(format!("response_format {format:?}: json, text, verbose_json, srt or vtt")));
    }
    let wav = match crate::wav::read(&file.data) {
        Ok(w) if w.rate == 16000 => w,
        Ok(w) => return fail(request, ApiError::bad(format!("audio at {} Hz: send 16 kHz (ffmpeg -i IN -ar 16000 -ac 1 OUT.wav)", w.rate))),
        Err(e) => return fail(request, ApiError::bad(format!("`file`: {e} (send a WAV file)"))),
    };
    let audio = match Audio::new(wav.rate, wav.samples) {
        Ok(a) => a,
        Err(e) => return fail(request, ApiError::bad(e)),
    };
    // For a translation, `language` (not in OpenAI's form) names the
    // spoken language, which LFM3-Audio needs.
    let language = field("language").filter(|l| !l.is_empty());
    let Some(_place) = Place::take(&app.in_whisper, app.queue) else { return fail(request, queue_full()) };
    let t = match whisper.transcribe(&audio, &TranscribeOptions { language, translate }) {
        Ok(t) => t,
        Err(e) => return fail(request, ApiError::from(e)),
    };
    let (body, kind) = match format.as_str() {
        "text" => (format!("{}\n", t.text.trim()), "text/plain"),
        "srt" => (subtitles(&t, false), "application/x-subrip"),
        "vtt" => (subtitles(&t, true), "text/vtt"),
        "verbose_json" => (verbose(&t, &audio, translate).to_string(), "application/json"),
        _ => (json!({"text": t.text.trim()}).to_string(), "application/json"),
    };
    let mut response = Response::from_string(body).with_status_code(200);
    for h in common_headers() {
        response.add_header(h);
    }
    response.add_header(header("Content-Type", &format!("{kind}; charset=utf-8")));
    let _ = request.respond(response);
}

/// `POST /v1/audio/speech`, OpenAI's shape: a JSON body with `input` (the
/// text), `voice` (one of the model's: `ryan`, `serena`, …; OpenAI's names
/// are not ours, so they are refused with the list), `response_format`
/// (`wav`, the default here, or `pcm`: raw 24 kHz 16-bit little-endian mono,
/// streamed as it is made with chunked encoding) and `model` (ignored).
/// `speed` other than 1 and `instructions` are refused. Aether's own fields:
/// `language` (a name or an ISO code; default the model's guess), `seed`
/// (as the completions': -1 or none is random, 0 a fixed seed),
/// `temperature`, `top_k`, `top_p`, `repetition_penalty`, `max_seconds`.
/// If the client goes away, the stream's write fails and synthesis stops.
fn speech(app: &App, mut request: Request) {
    let fail = |request: Request, e: ApiError| respond_json(request, e.status, &e.body());
    let Some(tts) = &app.tts else {
        return fail(
            request,
            ApiError {
                status: 404,
                kind: "not_found_error",
                message: "no speech synthesizer: start the server with --tts DIR (or an LFM3-Audio model and its --mmproj)".into(),
            },
        );
    };
    let b = match body(&mut request) {
        Ok(b) => b,
        Err(e) => return fail(request, e),
    };
    let opts = match speak_options(&b) {
        Ok(o) => o,
        Err(e) => return fail(request, e),
    };
    let Some(input) = b.get("input").and_then(Value::as_str).map(str::to_string) else { return fail(request, ApiError::bad("\"input\" must be a string")) };
    let format = b.get("response_format").and_then(Value::as_str).unwrap_or("wav").to_string();
    if !matches!(format.as_str(), "wav" | "pcm") {
        return fail(request, ApiError::bad(format!("response_format {format:?}: wav or pcm (24 kHz 16-bit mono)")));
    }
    let Some(_place) = Place::take(&app.in_tts, app.queue) else { return fail(request, queue_full()) };
    if format == "wav" {
        let audio = match tts.speak(&input, &opts, &mut |_| true) {
            Ok(a) => a,
            Err(e) => return fail(request, ApiError::from(e)),
        };
        let mut response = Response::from_data(crate::wav::write(audio.rate, &audio.samples)).with_status_code(200);
        for h in common_headers() {
            response.add_header(h);
        }
        response.add_header(header("Content-Type", "audio/wav"));
        let _ = request.respond(response);
        return;
    }
    // pcm: the head goes out with the first chunk, so that an error before
    // any audio (a bad voice, say) is still a 400.
    let mut request = Some(request);
    let mut writer = None::<Box<dyn Write + Send>>;
    let result = tts.speak(&input, &opts, &mut |chunk| {
        if let Some(r) = request.take() {
            let mut w = r.into_writer();
            let mut head = String::from("HTTP/1.1 200 OK\r\n");
            for h in common_headers() {
                head += &format!("{}: {}\r\n", h.field, h.value);
            }
            head += "Content-Type: audio/pcm\r\nX-Sample-Rate: 24000\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n";
            if w.write_all(head.as_bytes()).is_err() {
                return false;
            }
            writer = Some(w);
        }
        let Some(w) = writer.as_mut() else { return false };
        let mut bytes = format!("{:x}\r\n", chunk.len() * 2).into_bytes();
        bytes.extend(chunk.iter().flat_map(|&s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()));
        bytes.extend(b"\r\n");
        w.write_all(&bytes).and_then(|_| w.flush()).is_ok()
    });
    match (request, writer) {
        (Some(r), _) => {
            let e = match result {
                Err(e) => ApiError::from(e),
                Ok(_) => ApiError { status: 500, kind: "server_error", message: "no audio was made".into() },
            };
            fail(r, e)
        }
        (None, Some(mut w)) => {
            // An error after the 200 can only end the stream early.
            let _ = w.write_all(b"0\r\n\r\n").and_then(|_| w.flush());
        }
        (None, None) => {}
    }
}

/// A speech request's options; OpenAI's fields we cannot honour are refused.
fn speak_options(b: &Map<String, Value>) -> Result<SpeakOptions, ApiError> {
    if b.get("speed").is_some_and(|s| s.as_f64() != Some(1.0)) {
        return Err(ApiError::bad("only `speed` 1 is supported"));
    }
    if b.get("instructions").and_then(Value::as_str).is_some_and(|s| !s.is_empty()) {
        return Err(ApiError::bad("`instructions` is not supported by this model (0.6B CustomVoice)"));
    }
    if b.get("stream_format").and_then(Value::as_str).is_some_and(|s| s != "audio") {
        return Err(ApiError::bad("only `stream_format` audio is supported (response_format pcm streams)"));
    }
    let text = |k: &str| -> Result<Option<String>, ApiError> {
        match b.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok(Some(s.clone())),
            _ => Err(ApiError::bad(format!("\"{k}\" must be a string"))),
        }
    };
    let num = |k: &str| -> Result<Option<f64>, ApiError> {
        match b.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v.as_f64().map(Some).ok_or_else(|| ApiError::bad(format!("\"{k}\" must be a number"))),
        }
    };
    let uint = |k: &str| -> Result<Option<u64>, ApiError> {
        match b.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v.as_u64().map(Some).ok_or_else(|| ApiError::bad(format!("\"{k}\" must be a non-negative integer"))),
        }
    };
    Ok(SpeakOptions {
        voice: text("voice")?,
        language: text("language")?,
        temperature: num("temperature")?.map(|t| t as f32),
        top_k: uint("top_k")?.map(|k| k as usize),
        top_p: num("top_p")?.map(|p| p as f32),
        repetition_penalty: num("repetition_penalty")?.map(|p| p as f32),
        seed: match b.get("seed") {
            None | Some(Value::Null) => seed(-1),
            Some(v) => seed(v.as_i64().ok_or_else(|| ApiError::bad("\"seed\" must be an integer"))?),
        },
        max_seconds: num("max_seconds")?,
        chunk_ms: None,
    })
}

/// OpenAI's `verbose_json`: the task, the language (its code here, where
/// OpenAI writes the name), the duration, the text and the segments.
fn verbose(t: &Transcript, audio: &Audio, translate: bool) -> Value {
    let segments: Vec<Value> = t.segments.iter().enumerate().map(|(i, s)| json!({"id": i, "start": s.start, "end": s.end, "text": s.text.trim()})).collect();
    json!({
        "task": if translate { "translate" } else { "transcribe" },
        "language": t.language,
        "duration": audio.seconds(),
        "text": t.text.trim(),
        "segments": segments,
    })
}

/// SubRip (`00:00:01,500`) or WebVTT (`WEBVTT` header, `00:00:01.500`).
fn subtitles(t: &Transcript, vtt: bool) -> String {
    let stamp = |x: f64| {
        let ms = (x.max(0.0) * 1000.0).round() as u64;
        let sep = if vtt { '.' } else { ',' };
        format!("{:02}:{:02}:{:02}{sep}{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
    };
    let mut out = if vtt { String::from("WEBVTT\n\n") } else { String::new() };
    for (i, s) in t.segments.iter().enumerate() {
        if !vtt {
            out.push_str(&format!("{}\n", i + 1));
        }
        out.push_str(&format!("{} --> {}\n{}\n\n", stamp(s.start), stamp(s.end), s.text.trim()));
    }
    out
}

fn models(app: &App) -> Value {
    json!({
        "object": "list",
        "data": [{
            "id": app.alias,
            "object": "model",
            "created": app.created,
            "owned_by": "aether",
            "meta": {"n_vocab": app.model.vocab_size(), "n_ctx": app.model.context()},
        }],
    })
}

fn tokenize(app: &App, b: &Map<String, Value>) -> Result<Value, ApiError> {
    let content = b.get("content").and_then(Value::as_str).ok_or_else(|| ApiError::bad("\"content\" must be a string"))?;
    let special = b.get("add_special").and_then(Value::as_bool).unwrap_or(false);
    let mut tokens = app.model.tokenize(content);
    // The tokenizer adds the family's start token (BOS for llama2.c and
    // Gemma 4); llama-server adds it only with add_special.
    let start = app.model.tokenize("");
    if !special && tokens.starts_with(&start) {
        tokens.drain(..start.len());
    }
    if b.get("with_pieces").and_then(Value::as_bool).unwrap_or(false) {
        let pieces = tokens
            .iter()
            .map(|&t| {
                let bytes = app.model.detokenize(&[t])?;
                Ok(match String::from_utf8(bytes) {
                    Ok(s) => json!({"id": t, "piece": s}),
                    Err(e) => json!({"id": t, "piece": e.into_bytes()}),
                })
            })
            .collect::<Result<Vec<Value>, Error>>()?;
        return Ok(json!({"tokens": pieces}));
    }
    Ok(json!({"tokens": tokens}))
}

fn detokenize(app: &App, b: &Map<String, Value>) -> Result<Value, ApiError> {
    let tokens = b.get("tokens").and_then(Value::as_array).ok_or_else(|| ApiError::bad("\"tokens\" must be an array of token ids"))?;
    let ids = tokens
        .iter()
        .map(|t| t.as_u64().and_then(|t| u32::try_from(t).ok()).ok_or_else(|| ApiError::bad("\"tokens\" must be an array of token ids")))
        .collect::<Result<Vec<u32>, _>>()?;
    let bytes = app.model.detokenize(&ids)?;
    Ok(json!({"content": String::from_utf8_lossy(&bytes)}))
}

// ---------------------------------------------------------- completions ---

/// A parsed completion request.
struct Ask {
    prompt: Prompt,
    rendered: String,
    opts: GenerateOptions,
    stream: bool,
    include_usage: bool,
    reuse: bool,
}

/// Reads the fields of a chat or text completion request. Unknown fields
/// are ignored; known ones we do not support are a 400 that names them, so
/// a client never gets silently different output.
fn parse(app: &App, b: &Map<String, Value>, chat: bool) -> Result<Ask, ApiError> {
    let num = |k: &str| -> Result<Option<f64>, ApiError> {
        match b.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v.as_f64().map(Some).ok_or_else(|| ApiError::bad(format!("\"{k}\" must be a number"))),
        }
    };
    let int = |k: &str| -> Result<Option<i64>, ApiError> {
        match num(k)? {
            Some(v) if v.fract() == 0.0 => Ok(Some(v as i64)),
            Some(_) => Err(ApiError::bad(format!("\"{k}\" must be an integer"))),
            None => Ok(None),
        }
    };
    let flag = |k: &str| b.get(k).and_then(Value::as_bool).unwrap_or(false);

    // Known, and not supported (yet): refuse rather than ignore.
    if int("n")?.is_some_and(|n| n != 1) {
        return Err(ApiError::bad("\"n\" > 1 is not supported; send one request per choice"));
    }
    if int("best_of")?.is_some_and(|n| n != 1) {
        return Err(ApiError::bad("\"best_of\" is not supported"));
    }
    if b.get("functions").is_some_and(|f| !f.is_null()) || b.get("function_call").is_some_and(|f| !f.is_null()) {
        return Err(ApiError::bad("\"functions\" (the legacy form) is not supported; send \"tools\""));
    }
    let tools = match b.get("tools") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => a
            .iter()
            .enumerate()
            .map(|(i, t)| Tool::from_json(&t.to_string()).map_err(|e| ApiError::bad(format!("tools[{i}]: {e}"))))
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err(ApiError::bad("\"tools\" must be an array")),
    };
    // `auto` (the default) lets the model choose; `none` keeps the tools
    // out of the prompt. Forcing a call needs constrained decoding.
    let tools = match b.get("tool_choice") {
        None | Some(Value::Null) => tools,
        Some(Value::String(c)) if c == "auto" => tools,
        Some(Value::String(c)) if c == "none" => Vec::new(),
        Some(_) => return Err(ApiError::bad("\"tool_choice\": only \"auto\" and \"none\" are supported (forcing a call is not yet)")),
    };
    if !tools.is_empty() && !chat {
        return Err(ApiError::bad("\"tools\" are for /v1/chat/completions"));
    }
    if b.get("response_format").is_some_and(|rf| !rf.is_null() && rf.get("type").and_then(Value::as_str) != Some("text")) {
        return Err(ApiError::bad("\"response_format\" other than text (JSON mode) is not supported yet"));
    }
    if flag("logprobs") || b.get("top_logprobs").is_some_and(|v| !v.is_null()) || b.get("logprobs").is_some_and(Value::is_number) {
        return Err(ApiError::bad("\"logprobs\" is not supported yet"));
    }
    if flag("echo") {
        return Err(ApiError::bad("\"echo\" is not supported"));
    }
    if b.get("suffix").is_some_and(|v| !v.is_null()) {
        return Err(ApiError::bad("\"suffix\" (fill in the middle) is not supported"));
    }

    let mut opts = app.defaults.clone();
    opts.tools = tools;
    if let Some(t) = num("temperature")? {
        opts.temperature = Some(t as f32);
    }
    if let Some(p) = num("top_p")? {
        opts.top_p = Some(p as f32);
    }
    if let Some(k) = int("top_k")? {
        // llama.cpp: top_k <= 0 is off.
        opts.top_k = Some(k.max(0) as usize);
    }
    if let Some(p) = num("min_p")? {
        opts.min_p = p as f32;
    }
    if let Some(s) = int("seed")? {
        opts.seed = seed(s);
    }
    if let Some(p) = num("presence_penalty")? {
        opts.penalties.presence = p as f32;
    }
    if let Some(p) = num("frequency_penalty")? {
        opts.penalties.frequency = p as f32;
    }
    if let Some(p) = num("repeat_penalty")? {
        opts.penalties.repeat = p as f32;
    }
    let ctx = app.model.context();
    if let Some(n) = int("repeat_last_n")? {
        opts.penalties.last_n = last_n(n, ctx);
    }
    opts.penalties.last_n = opts.penalties.last_n.min(ctx);
    let max = match (int("max_completion_tokens")?, int("max_tokens")?, int("n_predict")?) {
        (Some(n), _, _) | (None, Some(n), _) | (None, None, Some(n)) => n,
        (None, None, None) => app.n_predict,
    };
    if max == 0 {
        return Err(ApiError::bad("\"max_tokens\" must be at least 1 (or -1: until the context is full)"));
    }
    opts.max_tokens = if max < 0 { ctx } else { max as usize };
    opts.stop = match b.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .map(|s| s.as_str().map(str::to_string))
            .collect::<Option<_>>()
            .ok_or_else(|| ApiError::bad("\"stop\" must be a string or an array of strings"))?,
        Some(_) => return Err(ApiError::bad("\"stop\" must be a string or an array of strings")),
    };
    if let Some(t) = b.get("chat_template_kwargs").and_then(|k| k.get("enable_thinking")).and_then(Value::as_bool) {
        opts.thinking = Some(t);
    }
    let stream = flag("stream");
    let include_usage = b.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);

    let (prompt, rendered) = if chat {
        let messages = messages(b.get("messages"))?;
        let rendered = app.model.render_chat_with_tools(&messages, &opts.tools, opts.thinking)?;
        (Prompt::Chat(messages), rendered)
    } else {
        let prompt = match b.get("prompt") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(a)) if a.len() == 1 && a[0].is_string() => a[0].as_str().unwrap_or_default().to_string(),
            Some(Value::Array(a)) if a.len() > 1 && a.iter().all(Value::is_string) => {
                return Err(ApiError::bad("several prompts in one request are not supported; send one request each"));
            }
            _ => return Err(ApiError::bad("\"prompt\" must be a string")),
        };
        (Prompt::Text(prompt.clone()), prompt)
    };
    let reuse = b.get("cache_prompt").and_then(Value::as_bool).unwrap_or(true);
    Ok(Ask { prompt, rendered, opts, stream, include_usage, reuse })
}

/// OpenAI's `messages`: a role and a content that is a string, null, or a
/// list of text, `image_url` and `input_audio` parts. An image is a data URL
/// (the server fetches nothing); a clip is base64 WAV at 16 kHz (LFM3-Audio
/// with its `--mmproj`). A message's images and clips go before its text,
/// whatever the parts' order.
fn messages(v: Option<&Value>) -> Result<Vec<Message>, ApiError> {
    let list = v.and_then(Value::as_array).ok_or_else(|| ApiError::bad("\"messages\" must be an array"))?;
    if list.is_empty() {
        return Err(ApiError::bad("\"messages\" is empty"));
    }
    list.iter()
        .enumerate()
        .map(|(i, m)| {
            let role = match m.get("role").and_then(Value::as_str) {
                Some("system" | "developer") => Role::System,
                Some("user") => Role::User,
                Some("assistant") => Role::Assistant,
                Some("tool") => Role::Tool,
                Some(r) => return Err(ApiError::bad(format!("messages[{i}]: the role {r:?} is not supported (system, user, assistant, tool)"))),
                None => return Err(ApiError::bad(format!("messages[{i}] has no \"role\""))),
            };
            let (mut images, mut audio) = (Vec::new(), Vec::new());
            let content = match m.get("content") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(parts)) => {
                    let mut text = String::new();
                    for p in parts {
                        match (p.get("type").and_then(Value::as_str), p.get("text").and_then(Value::as_str)) {
                            (Some("text"), Some(t)) => text.push_str(t),
                            (Some("image_url"), _) => {
                                // `{"url": ...}`, or the bare string some clients send.
                                let url = p.get("image_url").and_then(|u| u.get("url").and_then(Value::as_str).or_else(|| u.as_str()));
                                let url = url.ok_or_else(|| ApiError::bad(format!("messages[{i}]: an image_url part has no \"url\"")))?;
                                if !url.starts_with("data:") {
                                    return Err(ApiError::bad(format!(
                                        "messages[{i}]: images are data URLs (data:image/png;base64,...); the server does not fetch remote URLs"
                                    )));
                                }
                                let k = images.len() + 1;
                                images.push(crate::images::from_data_url(url).map_err(|e| ApiError::bad(format!("messages[{i}]: image {k}: {e}")))?);
                            }
                            (Some("input_audio"), _) => {
                                let k = audio.len() + 1;
                                let bad = |e: String| ApiError::bad(format!("messages[{i}]: clip {k}: {e}"));
                                let a = p.get("input_audio");
                                let data =
                                    a.and_then(|a| a.get("data")).and_then(Value::as_str).ok_or_else(|| bad("an input_audio part has no \"data\"".into()))?;
                                let format = a.and_then(|a| a.get("format")).and_then(Value::as_str).unwrap_or("wav");
                                if format != "wav" {
                                    return Err(bad(format!("format {format:?}: send wav (16 kHz)")));
                                }
                                use base64::Engine as _;
                                let bytes = base64::engine::general_purpose::STANDARD.decode(data.trim()).map_err(|e| bad(format!("base64: {e}")))?;
                                let wav = crate::wav::read(&bytes).map_err(bad)?;
                                if wav.rate != 16000 {
                                    return Err(bad(format!("{} Hz: send 16 kHz (ffmpeg -i IN -ar 16000 -ac 1 OUT.wav)", wav.rate)));
                                }
                                audio.push(Audio::new(wav.rate, wav.samples).map_err(bad)?);
                            }
                            (t, _) => {
                                return Err(ApiError::bad(format!(
                                    "messages[{i}]: content parts of type {t:?} are not supported (text, image_url, input_audio)"
                                )));
                            }
                        }
                    }
                    text
                }
                Some(_) => return Err(ApiError::bad(format!("messages[{i}]: \"content\" must be a string or an array of text parts"))),
            };
            let tool_calls = match m.get("tool_calls") {
                None | Some(Value::Null) => Vec::new(),
                Some(Value::Array(calls)) => calls
                    .iter()
                    .enumerate()
                    .map(|(k, c)| tool_call(c).map_err(|e| ApiError::bad(format!("messages[{i}].tool_calls[{k}]: {e}"))))
                    .collect::<Result<_, _>>()?,
                Some(_) => return Err(ApiError::bad(format!("messages[{i}]: \"tool_calls\" must be an array"))),
            };
            let tool_call_id = m.get("tool_call_id").and_then(Value::as_str).map(str::to_string);
            Ok(Message { images, audio, tool_calls, tool_call_id, ..Message::new(role, content) })
        })
        .collect()
}

/// An assistant message's call: `{"id", "type": "function", "function":
/// {"name", "arguments"}}`, the arguments a JSON string (OpenAI's) or an
/// object.
fn tool_call(c: &Value) -> Result<ToolCall, String> {
    let f = c.get("function").ok_or("no \"function\"")?;
    let name = f.get("name").and_then(Value::as_str).ok_or("no function \"name\"")?;
    let args = match f.get("arguments") {
        None | Some(Value::Null) => "{}".to_string(),
        Some(Value::String(s)) if s.trim().is_empty() => "{}".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
    };
    let id = c.get("id").and_then(Value::as_str).map(str::to_string);
    ToolCall::new(id, name, &args).map_err(|e| e.to_string())
}

/// A reply's calls as OpenAI's `tool_calls`, with ids of our own
/// (`call_` and 24 hex digits); `index` for a stream's delta.
fn tool_calls_json(calls: &[ToolCall], with_index: bool) -> Value {
    Value::Array(
        calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let id = new_id(false).replacen("cmpl", "call", 1).replacen('-', "_", 1);
                let mut v = json!({"id": id, "type": "function", "function": {"name": c.name, "arguments": c.arguments()}});
                if with_index {
                    v["index"] = json!(i);
                }
                v
            })
            .collect(),
    )
}

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// A completion's id: `chatcmpl-` / `cmpl-` and 24 hex digits.
fn new_id(chat: bool) -> String {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let n = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    format!("{}-{nanos:016x}{n:08x}", if chat { "chatcmpl" } else { "cmpl" })
}

fn finish_reason(f: Finish) -> &'static str {
    match f {
        Finish::Length => "length",
        Finish::ToolCalls => "tool_calls",
        _ => "stop",
    }
}

fn usage(s: &Stats) -> Value {
    let prompt = s.reused_tokens + s.prefill_tokens;
    json!({
        "completion_tokens": s.reply_tokens,
        "prompt_tokens": prompt,
        "total_tokens": prompt + s.reply_tokens,
        "prompt_tokens_details": {"cached_tokens": s.reused_tokens},
    })
}

/// `llama-server`'s `timings`, which chat UIs show.
fn timings(s: &Stats) -> Value {
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    let per = |n: usize, t: f64| if n == 0 { 0.0 } else { t / n as f64 };
    let rate = |n: usize, t: f64| if t == 0.0 { 0.0 } else { n as f64 * 1e3 / t };
    let (pn, pt, dn, dt) = (s.prefill_tokens, ms(s.prefill), s.reply_tokens, ms(s.decode));
    json!({
        "cache_n": s.reused_tokens,
        "prompt_n": pn, "prompt_ms": pt, "prompt_per_token_ms": per(pn, pt), "prompt_per_second": rate(pn, pt),
        "predicted_n": dn, "predicted_ms": dt, "predicted_per_token_ms": per(dn, dt), "predicted_per_second": rate(dn, dt),
    })
}

/// The fields every response and chunk carries.
struct Head {
    id: String,
    created: u64,
    model: String,
    chat: bool,
}

impl Head {
    fn object(&self, stream: bool) -> &'static str {
        match (self.chat, stream) {
            (true, false) => "chat.completion",
            (true, true) => "chat.completion.chunk",
            (false, _) => "text_completion",
        }
    }

    fn wrap(&self, choices: Value, stream: bool) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("choices".into(), choices);
        m.insert("created".into(), json!(self.created));
        m.insert("id".into(), json!(self.id));
        m.insert("model".into(), json!(self.model));
        m.insert("system_fingerprint".into(), json!(concat!("aether-", env!("CARGO_PKG_VERSION"))));
        m.insert("object".into(), json!(self.object(stream)));
        m
    }

    /// One chunk of a stream: a delta of text, or the end with its reason.
    fn chunk(&self, text: Option<&str>, finish: Option<&str>) -> Map<String, Value> {
        let choice = if self.chat {
            let delta = match text {
                Some(t) => json!({"content": t}),
                None => json!({}),
            };
            json!({"finish_reason": finish, "index": 0, "delta": delta})
        } else {
            json!({"text": text.unwrap_or(""), "index": 0, "logprobs": null, "finish_reason": finish})
        };
        self.wrap(json!([choice]), true)
    }
}

fn completion(app: &App, mut request: Request, chat: bool) {
    let ask = match body(&mut request).and_then(|b| parse(app, &b, chat)) {
        Ok(a) => a,
        Err(e) => return respond_json(request, e.status, &e.body()),
    };
    let (tx, rx) = mpsc::channel();
    let job = Job { prompt: ask.prompt, opts: ask.opts, rendered: ask.rendered, reuse: ask.reuse, events: tx };
    if app.slots.submit(job).is_none() {
        let e = ApiError { status: 503, kind: "unavailable_error", message: "all slots are busy and the queue is full".into() };
        return respond_json(request, 503, &e.body());
    }
    let head = Head { id: new_id(chat), created: now(), model: app.alias.clone(), chat };
    // The first event decides the status: an error before any text (a
    // prompt longer than the context, a bad sampling value) is a plain JSON
    // error, even for a stream.
    let first = rx.recv().unwrap_or_else(|_| Event::Failed(Error::new(ErrorKind::Backend, "the slot went away")));
    if let Event::Failed(e) = first {
        let e = ApiError::from(e);
        return respond_json(request, e.status, &e.body());
    }
    if ask.stream {
        stream(request, &head, first, rx, ask.include_usage);
        return;
    }
    let mut text = String::new();
    let mut event = first;
    let stats = loop {
        match event {
            Event::Text(t) => text.push_str(&t),
            Event::Done(s) => break s,
            Event::Failed(e) => {
                let e = ApiError::from(e);
                return respond_json(request, e.status, &e.body());
            }
        }
        event = rx.recv().unwrap_or_else(|_| Event::Failed(Error::new(ErrorKind::Backend, "the slot went away")));
    };
    let reason = finish_reason(stats.finish);
    let choice = if chat {
        let mut message = json!({"role": "assistant", "content": text});
        if !stats.tool_calls.is_empty() {
            message["tool_calls"] = tool_calls_json(&stats.tool_calls, false);
        }
        json!({"finish_reason": reason, "index": 0, "message": message})
    } else {
        json!({"text": text, "index": 0, "logprobs": null, "finish_reason": reason})
    };
    let mut body = head.wrap(json!([choice]), false);
    body.insert("usage".into(), usage(&stats));
    body.insert("timings".into(), timings(&stats));
    respond_json(request, 200, &Value::Object(body));
}

/// A streamed answer: server-sent events, one `data:` line per chunk, sent
/// as they come (our own chunked framing, flushed per event: `tiny_http`'s
/// buffers 8 KB before it writes). The chunks follow `llama-server`'s: a
/// first chat chunk with the role, one per piece of text, one with the
/// finish reason and the timings (and the usage, for text completions),
/// with `stream_options.include_usage` a last chat chunk with the usage, the
/// timings and no choices, then `data: [DONE]`. If the client goes away, the write
/// fails, `rx` is dropped and the slot stops generating.
fn stream(request: Request, head: &Head, first: Event, rx: mpsc::Receiver<Event>, include_usage: bool) {
    let mut w = request.into_writer();
    let mut out = String::from("HTTP/1.1 200 OK\r\n");
    for h in common_headers() {
        out += &format!("{}: {}\r\n", h.field, h.value);
    }
    out += "Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n";
    let send = |w: &mut Box<dyn Write + Send>, text: &str| -> bool {
        let chunk = format!("{:x}\r\n{text}\r\n", text.len());
        w.write_all(chunk.as_bytes()).and_then(|_| w.flush()).is_ok()
    };
    let event = |m: Map<String, Value>| format!("data: {}\n\n", Value::Object(m));
    if w.write_all(out.as_bytes()).is_err() {
        return;
    }
    if head.chat {
        let m = head.wrap(json!([{"finish_reason": null, "index": 0, "delta": {"role": "assistant", "content": null}}]), true);
        if !send(&mut w, &event(m)) {
            return;
        }
    }
    let mut next = Some(first);
    loop {
        let ev = match next.take() {
            Some(e) => e,
            None => match rx.recv() {
                Ok(e) => e,
                Err(_) => break,
            },
        };
        match ev {
            Event::Text(t) => {
                if !send(&mut w, &event(head.chunk(Some(&t), None))) {
                    return;
                }
            }
            Event::Done(stats) => {
                // The calls, whole, in one delta before the end.
                if head.chat && !stats.tool_calls.is_empty() {
                    let calls =
                        head.wrap(json!([{"finish_reason": null, "index": 0, "delta": {"tool_calls": tool_calls_json(&stats.tool_calls, true)}}]), true);
                    if !send(&mut w, &event(calls)) {
                        return;
                    }
                }
                let mut last = head.chunk(None, Some(finish_reason(stats.finish)));
                if !head.chat {
                    last.insert("usage".into(), usage(&stats));
                }
                // With a usage chunk to follow, the timings go there.
                if !(head.chat && include_usage) {
                    last.insert("timings".into(), timings(&stats));
                }
                let mut text = event(last);
                if head.chat && include_usage {
                    let mut u = head.wrap(json!([]), true);
                    u.insert("usage".into(), usage(&stats));
                    u.insert("timings".into(), timings(&stats));
                    text += &event(u);
                }
                text += "data: [DONE]\n\n";
                send(&mut w, &text);
                break;
            }
            Event::Failed(e) => {
                // After the 200 the error goes in the stream, as llama-server's.
                let e = ApiError::from(e);
                send(&mut w, &format!("error: {}\n\n", e.body()));
                break;
            }
        }
    }
    let _ = w.write_all(b"0\r\n\r\n").and_then(|_| w.flush());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_held_across_pieces() {
        let mut u = Utf8::default();
        let e = "é".as_bytes();
        assert_eq!(u.push(&[b'a', e[0]]), "a");
        assert_eq!(u.push(&[e[1], b'b']), "éb");
        assert_eq!(u.push(&[0xff, b'c']), "\u{fffd}c");
        assert_eq!(u.push(&[e[0]]), "");
        assert_eq!(u.finish(), "\u{fffd}");
    }

    #[test]
    fn messages_read_as_openai_sends_them() {
        let v = json!([
            {"role": "developer", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]},
            {"role": "assistant", "content": null},
        ]);
        let m = messages(Some(&v)).ok().unwrap();
        assert_eq!(m, vec![Message::system("Be brief."), Message::user("Hi there"), Message::assistant("")]);
        let m = messages(Some(&json!([{"role": "tool", "content": "x", "tool_call_id": "c1"}]))).ok().unwrap();
        assert_eq!((m[0].role, m[0].tool_call_id.as_deref()), (Role::Tool, Some("c1")));
        let m = messages(Some(&json!([{"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]}]))).ok().unwrap();
        assert_eq!((m[0].tool_calls[0].name.as_str(), m[0].tool_calls[0].arguments()), ("f", r#"{"a": 1}"#.to_string()));
        assert!(messages(Some(&json!([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "[1]"}}]}]))).is_err());
        assert!(messages(Some(&json!([{"role": "robot", "content": "x"}]))).is_err());
        assert!(messages(Some(&json!([{"role": "user", "content": [{"type": "image_url"}]}]))).is_err());
        assert!(messages(Some(&json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]))).is_err());
        assert!(messages(Some(&json!([{"role": "user", "content": [{"type": "input_audio"}]}]))).is_err());
        assert!(messages(Some(&json!([{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "mp3"}}]}]))).is_err());
        // A clip: base64 WAV at 16 kHz, before the text.
        let wav = |rate: u32| {
            use base64::Engine as _;
            base64::engine::general_purpose::STANDARD.encode(crate::wav::write(rate, &[0.0, 0.5, -0.5, 0.25]))
        };
        let v = json!([{"role": "user", "content": [{"type": "text", "text": "Who speaks?"}, {"type": "input_audio", "input_audio": {"data": wav(16000), "format": "wav"}}]}]);
        let m = messages(Some(&v)).ok().unwrap();
        assert_eq!((m[0].content.as_str(), m[0].audio.len(), m[0].audio[0].samples.len()), ("Who speaks?", 1, 4));
        assert!(messages(Some(&json!([{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": wav(24000)}}]}]))).is_err());
        // A data URL, in either spelling, before the text whatever the order.
        let png = crate::images::tests_png_data_url();
        let v = json!([{"role": "user", "content": [
            {"type": "text", "text": "What is it?"},
            {"type": "image_url", "image_url": {"url": png, "detail": "auto"}},
            {"type": "image_url", "image_url": png},
        ]}]);
        let m = messages(Some(&v)).ok().unwrap();
        assert_eq!((m[0].content.as_str(), m[0].images.len()), ("What is it?", 2));
        assert_eq!((m[0].images[0].width, m[0].images[0].height), (3, 2));
        assert!(messages(Some(&json!([]))).is_err());
    }

    #[test]
    fn subtitle_formats() {
        let t = aether::Transcript {
            text: " Hi. There.".into(),
            language: "en".into(),
            segments: vec![
                aether::TranscriptSegment { start: 0.0, end: 1.5, text: " Hi.".into() },
                aether::TranscriptSegment { start: 61.25, end: 3723.5, text: " There.".into() },
            ],
            elapsed: std::time::Duration::ZERO,
        };
        assert_eq!(subtitles(&t, false), "1\n00:00:00,000 --> 00:00:01,500\nHi.\n\n2\n00:01:01,250 --> 01:02:03,500\nThere.\n\n");
        assert_eq!(subtitles(&t, true), "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHi.\n\n00:01:01.250 --> 01:02:03.500\nThere.\n\n");
        let v = verbose(&t, &Audio::new(16000, vec![0.0; 32000]).unwrap(), false);
        assert_eq!((v["task"].as_str(), v["duration"].as_f64(), v["segments"][1]["text"].as_str()), (Some("transcribe"), Some(2.0), Some("There.")));
    }

    #[test]
    fn audio_places() {
        let count = AtomicUsize::new(0);
        let (a, b) = (Place::take(&count, 1), Place::take(&count, 1));
        assert!(a.is_some() && b.is_some());
        assert!(Place::take(&count, 1).is_none());
        drop(a);
        assert!(Place::take(&count, 1).is_some());
        drop(b);
        assert_eq!(count.load(Ordering::Acquire), 0);
    }

    #[test]
    fn speech_seed() {
        let opts = |v: Value| speak_options(v.as_object().unwrap()).map_err(|e| e.message);
        assert_eq!(opts(json!({"seed": 42})).unwrap().seed, 42);
        assert_eq!(opts(json!({"seed": -1})).unwrap().seed, 0);
        assert_ne!(opts(json!({"seed": 0})).unwrap().seed, 0);
        assert!(opts(json!({"seed": "x"})).is_err());
    }

    #[test]
    fn seeds_and_last_n() {
        assert_eq!(seed(-1), 0);
        assert_ne!(seed(0), 0);
        assert_eq!(seed(42), 42);
        assert_eq!(last_n(-1, 512), 512);
        assert_eq!(last_n(0, 512), 0);
    }
}
