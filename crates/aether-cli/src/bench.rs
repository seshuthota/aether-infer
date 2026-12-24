//! `aether bench`: prompt and decode speed with `llama-bench`'s flags,
//! procedure and output columns, so the two engines' JSON can be put in one
//! table (`bench/compare.py`; the method is in `docs/benchmarks.md`).
//!
//!   aether bench -m qwen2.5-0.5b-q4_0.gguf -p 64,256,512 -n 128 -d 0,512 -r 5 -t 6 -o json
//!
//! As llama-bench does: every test runs once unrecorded (warm-up), then
//! `-r` times; a prompt test (`ppN`) times N random tokens through the batched
//! prompt path, a generation test (`tgN`) N single-token decode steps, `-pg`
//! the two in a row; `-d D` first fills D positions of the KV cache (not
//! timed) and runs the test after them. Every step goes through the public
//! `Session::eval`, the same calls a program on the library makes.

use crate::args::{Args, CacheType, Device, Kind};
use aether::format::gguf::Gguf;
use aether::{KvCache, LoadOptions, Model, Session};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

const HELP: &str = "usage: aether bench -m MODEL [flags]

llama.cpp's flags (llama-bench; lists are comma-separated, flags may repeat):
  -m, --model PATH          model file (repeat for several)
  -p, --n-prompt LIST       prompt tests, tokens (default 512; 0 = none)
  -n, --n-gen LIST          generation tests, tokens (default 128; 0 = none)
  -pg PP,TG                 a prompt of PP then TG generated, timed together
  -d, --n-depth LIST        KV positions filled before each test (default 0)
  -r, --repetitions N       timed runs per test (default 5)
  -t, --threads LIST        CPU threads, one per core (default: one per physical core)
  -C, --cpu-mask M          the cores, as a hex mask (threads take the first ones)
  -ngl, --n-gpu-layers LIST 0 = CPU, more = the whole model on the GPU
  -ctk, --cache-type-k LIST KV cache formats on the CPU: f32 (default), f16, q8_0
  -ctv, --cache-type-v LIST the same as -ctk (keys and values share one format)
  -dev, --device D          cpu | gpu | dsp
  -o, --output FMT          md (default), csv, json or jsonl, on stdout
  --progress                a line on stderr per test

Aether's own:
  --cores LIST              the cores as a list (2-7)
  --cpu-prompt              with the GPU: the prompt on the CPU, decode on the GPU
  --cpu-decode              with the GPU or the DSP: the prompt there, decode on the CPU (Gemma 4, LFM3)
  --loops N                 a looped model (Dory2): loops per token, 1 to 4 (default: the file's; also
                            llama.cpp's --override-kv dory2.num_loops=int:N)
  --expert-cache MB         a mixture-of-experts model (MiniCPM5): its experts read from the file into a
                            cache of MB (default: all mapped); the cache's hits and reads per test on stderr
  --expert-pack FILE        with --expert-cache: read them from FILE (`aether pack-experts`), one read an expert
  --expert-predictor FILE   with --expert-cache: a trained predictor of the experts to read ahead (same output)

Accepted and ignored (with a warning): -fa, -b, -ub, --mlock, --no-mmap, --prio, --poll, --delay";

/// One test: llama-bench's `n_prompt`, `n_gen`, `n_depth`.
#[derive(Clone, Copy)]
struct Test {
    prompt: usize,
    n_gen: usize,
    depth: usize,
}

impl Test {
    /// llama-bench's `test` column: `pp512`, `tg128`, `pp512+tg128`, `… @ d512`.
    fn name(&self) -> String {
        let mut s = match (self.prompt, self.n_gen) {
            (p, 0) => format!("pp{p}"),
            (0, g) => format!("tg{g}"),
            (p, g) => format!("pp{p}+tg{g}"),
        };
        if self.depth > 0 {
            let _ = write!(s, " @ d{}", self.depth);
        }
        s
    }
}

/// What llama-bench reports about a model file.
struct ModelInfo {
    filename: String,
    kind: String,
    size: u64,
    params: u64,
}

/// One row of output: a test on one model, backend and thread count.
struct Record {
    model: std::rc::Rc<ModelInfo>,
    backend: Kind,
    gpu_info: String,
    threads: usize,
    /// The cache format (the GPU keeps its own f32 cache, the DSP f16).
    kv: KvCache,
    mask: String,
    batch: usize,
    test: Test,
    time: String,
    samples_ns: Vec<u64>,
}

impl Record {
    fn samples_ts(&self) -> Vec<f64> {
        let n = (self.test.prompt + self.test.n_gen) as f64;
        self.samples_ns.iter().map(|&ns| n * 1e9 / ns as f64).collect()
    }
}

/// Mean and sample standard deviation (n − 1), as llama-bench computes them.
fn mean_sd(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let sd = if v.len() < 2 { 0.0 } else { (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt() };
    (mean, sd)
}

pub fn main(items: Vec<String>) {
    let mut args = Args::new("bench", items);
    let mut dev = Device::default();
    let mut models: Vec<PathBuf> = Vec::new();
    let (mut prompts, mut gens, mut pgs, mut depths) = (None::<Vec<usize>>, None::<Vec<usize>>, Vec::<(usize, usize)>::new(), None::<Vec<usize>>);
    let (mut threads, mut kinds) = (None::<Vec<usize>>, None::<Vec<Kind>>);
    let (mut reps, mut output, mut progress) = (5usize, String::from("md"), false);
    let mut cache = CacheType::default();
    let mut loops = None::<usize>;
    let mut experts = None::<usize>;
    let mut pack = None::<PathBuf>;
    let mut predictor = None::<PathBuf>;
    let extend = |v: &mut Option<Vec<usize>>, more: Vec<usize>| v.get_or_insert_with(Vec::new).extend(more);
    while let Some(flag) = args.next() {
        // -t and -ngl take lists here, so they are read before Device's.
        match flag.as_str() {
            "-t" | "--threads" => {
                let l = args.list(&flag);
                extend(&mut threads, l);
                continue;
            }
            "-ngl" | "--n-gpu-layers" => {
                let v = args.value(&flag);
                let more =
                    v.split(',').map(|s| Kind::from_ngl(s.trim()).unwrap_or_else(|| args.fail(&format!("{flag} {v}: expected numbers")))).collect::<Vec<_>>();
                kinds.get_or_insert_with(Vec::new).extend(more);
                continue;
            }
            _ => {}
        }
        if dev.take(&flag, &mut args) || cache.take(&flag, &mut args) || args.ignored(&flag) {
            continue;
        }
        match flag.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return;
            }
            "-m" | "--model" => models.extend(args.value(&flag).split(',').map(PathBuf::from)),
            "-p" | "--n-prompt" => {
                let l = args.list(&flag);
                extend(&mut prompts, l);
            }
            "-n" | "--n-gen" => {
                let l = args.list(&flag);
                extend(&mut gens, l);
            }
            "-d" | "--n-depth" => {
                let l = args.list(&flag);
                extend(&mut depths, l);
            }
            "-pg" => match args.list::<usize>(&flag)[..] {
                [p, g] => pgs.push((p, g)),
                _ => args.fail("-pg takes PP,TG"),
            },
            "-r" | "--repetitions" => reps = args.parse(&flag),
            "-o" | "--output" => output = args.value(&flag),
            "--progress" => progress = true,
            "--loops" | "--override-kv" => loops = Some(args.loops(&flag)),
            "--expert-cache" => experts = Some(args.parse::<usize>(&flag) << 20),
            "--expert-pack" => pack = Some(args.value(&flag).into()),
            "--expert-predictor" => predictor = Some(args.value(&flag).into()),
            _ => args.unknown(&flag),
        }
    }
    if models.is_empty() {
        args.fail("-m MODEL is required");
    }
    if !matches!(output.as_str(), "md" | "csv" | "json" | "jsonl") {
        args.fail(&format!("-o {output}: expected md, csv, json or jsonl"));
    }
    if reps == 0 {
        args.fail("-r must be at least 1");
    }
    let kinds = kinds.unwrap_or_else(|| vec![dev.kind]);
    let threads: Vec<Option<usize>> = threads.map_or(vec![dev.threads], |t| t.into_iter().map(Some).collect());
    let mut tests = Vec::new();
    for &depth in depths.as_deref().unwrap_or(&[0]) {
        tests.extend(prompts.as_deref().unwrap_or(&[512]).iter().filter(|&&p| p > 0).map(|&prompt| Test { prompt, n_gen: 0, depth }));
        tests.extend(gens.as_deref().unwrap_or(&[128]).iter().filter(|&&g| g > 0).map(|&n_gen| Test { prompt: 0, n_gen, depth }));
        tests.extend(pgs.iter().filter(|&&(p, g)| p + g > 0).map(|&(prompt, n_gen)| Test { prompt, n_gen, depth }));
    }
    if tests.is_empty() {
        args.fail("no tests: every -p, -n and -pg is 0");
    }
    let context = tests.iter().map(|t| t.depth + t.prompt + t.n_gen).max().unwrap();
    let caches = cache.list(&args, KvCache::F32);

    let mut records = Vec::new();
    for path in &models {
        let info = std::rc::Rc::new(model_info(path));
        for &kind in &kinds {
            for (&t, &kv) in threads.iter().flat_map(|t| caches.iter().map(move |c| (t, c))) {
                let d = Device { kind, threads: t, ..dev.clone() };
                let load = LoadOptions {
                    backend: d.backend(),
                    context,
                    kv_cache: kv,
                    expert_cache: experts,
                    expert_pack: pack.clone(),
                    expert_predictor: predictor.clone(),
                    loops,
                    ..Default::default()
                };
                let model = Model::load(path, &load).unwrap_or_else(|e| crate::die(e));
                let gpu_info = if kind == Kind::Cpu { String::new() } else { model.summary() };
                let mut s = model.session().unwrap_or_else(|e| crate::die(e));
                if s.context() < context {
                    eprintln!("aether bench: {}: the tests need {context} positions, the model holds {}", path.display(), s.context());
                    std::process::exit(1);
                }
                let n_threads = if kind == Kind::Dsp { 6 } else { d.cpu_cores().len() };
                for &test in &tests {
                    if progress {
                        eprintln!("aether bench: {} {} {} threads: {}", info.filename, kind.name(), n_threads, test.name());
                    }
                    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
                    // Warm-up, as llama-bench: the prompt once, one decode step.
                    run(&mut s, &mut rng, Test { n_gen: test.n_gen.min(1), ..test });
                    model.reset_expert_cache_stats();
                    let samples_ns = (0..reps).map(|_| run(&mut s, &mut rng, test)).collect();
                    if let Some(x) = model.expert_cache_stats() {
                        eprintln!(
                            "aether bench: {} {}: experts {} hits, {} misses, {} read ahead ({} dropped unread), {:.1} MB read, {:.1} ms waiting ({} runs)",
                            info.filename,
                            test.name(),
                            x.hits,
                            x.misses,
                            x.prefetched,
                            x.cancelled,
                            x.bytes_read as f64 / 1e6,
                            x.wait_ns as f64 / 1e6,
                            reps
                        );
                    }
                    records.push(Record {
                        model: info.clone(),
                        backend: kind,
                        gpu_info: gpu_info.clone(),
                        threads: n_threads,
                        kv: match kind {
                            Kind::Cpu => kv,
                            Kind::Gpu => KvCache::F32,
                            Kind::Dsp => KvCache::F16,
                        },
                        mask: d.mask_hex(),
                        batch: s.batch().min(1 << 31),
                        test,
                        time: now_iso(),
                        samples_ns,
                    });
                }
            }
        }
    }
    let out = match output.as_str() {
        "md" => markdown(&records),
        "csv" => csv(&records),
        "json" => format!("[\n{}\n]\n", records.iter().map(|r| json(r, "  ")).collect::<Vec<_>>().join(",\n")),
        _ => records.iter().map(|r| json(r, "").replace('\n', " ") + "\n").collect(),
    };
    print!("{out}");
}

/// One timed run of `t`, in nanoseconds: the depth filled first (not timed),
/// then the prompt in the backend's batches, then single-token decode steps.
fn run(s: &mut Session, rng: &mut Rng, t: Test) -> u64 {
    let vocab = s.vocab_size();
    let batch = s.batch().max(1);
    let eval = |s: &mut Session, tokens: &[u32], pos: usize| {
        for (i, c) in tokens.chunks(batch).enumerate() {
            std::hint::black_box(s.eval(c, pos + i * batch).unwrap_or_else(|e| crate::die(e)));
        }
    };
    // Restart at 0: eval at position 0 resets the cache on every model.
    let depth: Vec<u32> = (0..t.depth).map(|_| rng.token(vocab)).collect();
    eval(s, &depth, 0);
    let prompt: Vec<u32> = (0..t.prompt).map(|_| rng.token(vocab)).collect();
    let decode: Vec<u32> = (0..t.n_gen).map(|_| rng.token(vocab)).collect();
    let start = Instant::now();
    eval(s, &prompt, t.depth);
    for (i, &tok) in decode.iter().enumerate() {
        eval(s, &[tok], t.depth + t.prompt + i);
    }
    start.elapsed().as_nanos() as u64
}

/// xorshift64*: the random prompt tokens (llama-bench also feeds random
/// ids; their values do not change the work).
struct Rng(u64);

impl Rng {
    fn token(&mut self, vocab: usize) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 33) as u32 % vocab as u32
    }
}

/// The model columns: for a GGUF, llama-bench's (`arch size-label TYPE`, the
/// tensors' bytes and elements); otherwise the file's or directory's name
/// and size.
fn model_info(path: &Path) -> ModelInfo {
    let filename = path.display().to_string();
    if let Ok(g) = Gguf::open(path) {
        let s = |k: &str| g.get(k).and_then(|v| v.as_str()).map(str::to_string);
        let params: u64 = g.tensors.iter().map(|t| t.numel() as u64).sum();
        let size: u64 = g.tensors.iter().map(|t| t.ty.bytes(t.numel()).unwrap_or(0) as u64).sum();
        let arch = s("general.architecture").unwrap_or_else(|| "?".into());
        let label = s("general.size_label").unwrap_or_else(|| format!("{:.1}B", params as f64 / 1e9));
        let ftype = g.get("general.file_type").and_then(|v| v.as_u64()).map_or("?".into(), ftype_name);
        return ModelInfo { filename, kind: format!("{arch} {label} {ftype}"), size, params };
    }
    let size = if path.is_dir() {
        std::fs::read_dir(path).map_or(0, |d| d.filter_map(|e| e.ok()?.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum())
    } else {
        std::fs::metadata(path).map_or(0, |m| m.len())
    };
    let name = path.file_name().map_or(filename.clone(), |n| n.to_string_lossy().into_owned());
    ModelInfo { filename, kind: name, size, params: 0 }
}

/// llama.cpp's `llama_ftype` names, for the `model_type` column.
fn ftype_name(t: u64) -> String {
    let name = match t {
        0 => "all F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K - Medium",
        11 => "Q3_K - Small",
        12 => "Q3_K - Medium",
        13 => "Q3_K - Large",
        14 => "Q4_K - Small",
        15 => "Q4_K - Medium",
        16 => "Q5_K - Small",
        17 => "Q5_K - Medium",
        18 => "Q6_K",
        32 => "BF16",
        _ => return format!("ftype {t}"),
    };
    name.into()
}

fn cpu_info() -> String {
    let info = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let field = |k: &str| info.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_once(':')).map(|(_, v)| v.trim().to_string());
    // Android's kernels name the SoC in soc0 (SM8750), not in cpuinfo.
    let soc = std::fs::read_to_string("/sys/devices/soc0/machine").ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    field("model name").or(soc).or_else(|| field("Hardware")).unwrap_or_else(|| std::env::consts::ARCH.into())
}

/// Seconds since the epoch as `YYYY-MM-DDTHH:MM:SSZ`.
fn now_iso() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    // Days to a civil date (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem / 60 % 60, rem % 60)
}

/// The build: the crate's version and, where the build saw a git checkout,
/// its commit.
fn build_commit() -> String {
    match option_env!("AETHER_GIT_COMMIT") {
        Some(c) if !c.is_empty() => c.into(),
        _ => format!("v{}", env!("CARGO_PKG_VERSION")),
    }
}

/// llama-bench's fields, in its order, for the ones Aether has; the rest of
/// its fields (split mode, tensor overrides, …) describe llama.cpp options
/// that do not exist here and are left out (`docs/benchmarks.md`).
fn fields(r: &Record) -> Vec<(&'static str, Value)> {
    let ts = r.samples_ts();
    let ns: Vec<f64> = r.samples_ns.iter().map(|&n| n as f64).collect();
    let ((avg_ns, sd_ns), (avg_ts, sd_ts)) = (mean_sd(&ns), mean_sd(&ts));
    use Value::*;
    vec![
        ("build_commit", Str(build_commit())),
        ("build_number", Int(0)),
        ("cpu_info", Str(cpu_info())),
        ("gpu_info", Str(r.gpu_info.clone())),
        ("backends", Str(r.backend.name().into())),
        ("model_filename", Str(r.model.filename.clone())),
        ("model_type", Str(r.model.kind.clone())),
        ("model_size", Int(r.model.size as i64)),
        ("model_n_params", Int(r.model.params as i64)),
        ("n_batch", Int(r.batch as i64)),
        ("n_threads", Int(r.threads as i64)),
        ("cpu_mask", Str(r.mask.clone())),
        ("type_k", Str(r.kv.name().into())),
        ("type_v", Str(r.kv.name().into())),
        ("n_gpu_layers", Int(if r.backend == Kind::Gpu { 99 } else { 0 })),
        ("n_prompt", Int(r.test.prompt as i64)),
        ("n_gen", Int(r.test.n_gen as i64)),
        ("n_depth", Int(r.test.depth as i64)),
        ("test_time", Str(r.time.clone())),
        ("avg_ns", Int(avg_ns.round() as i64)),
        ("stddev_ns", Int(sd_ns.round() as i64)),
        ("avg_ts", Float(avg_ts)),
        ("stddev_ts", Float(sd_ts)),
        ("samples_ns", Ints(r.samples_ns.iter().map(|&n| n as i64).collect())),
        ("samples_ts", Floats(ts)),
    ]
}

enum Value {
    Str(String),
    Int(i64),
    Float(f64),
    Ints(Vec<i64>),
    Floats(Vec<f64>),
}

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o + "\""
}

fn json(r: &Record, indent: &str) -> String {
    let body: Vec<String> = fields(r)
        .into_iter()
        .map(|(k, v)| {
            let v = match v {
                Value::Str(s) => json_str(&s),
                Value::Int(i) => i.to_string(),
                Value::Float(f) => format!("{f:.6}"),
                Value::Ints(v) => format!("[ {} ]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")),
                Value::Floats(v) => format!("[ {} ]", v.iter().map(|x| format!("{x:.6}")).collect::<Vec<_>>().join(", ")),
            };
            format!("{indent}  \"{k}\": {v}")
        })
        .collect();
    format!("{indent}{{\n{}\n{indent}}}", body.join(",\n"))
}

/// llama-bench's CSV: every value quoted, the sample lists left out.
fn csv(records: &[Record]) -> String {
    let Some(first) = records.first() else { return String::new() };
    let keep = |k: &str| k != "samples_ns" && k != "samples_ts";
    let mut out = fields(first).iter().map(|(k, _)| *k).filter(|k| keep(k)).collect::<Vec<_>>().join(",") + "\n";
    for r in records {
        let row: Vec<String> = fields(r)
            .into_iter()
            .filter(|(k, _)| keep(k))
            .map(|(_, v)| match v {
                Value::Str(s) => format!("\"{}\"", s.replace('"', "\"\"")),
                Value::Int(i) => format!("\"{i}\""),
                Value::Float(f) => format!("\"{f:.6}\""),
                Value::Ints(_) | Value::Floats(_) => String::new(),
            })
            .collect();
        out += &(row.join(",") + "\n");
    }
    out
}

/// llama-bench's Markdown table.
fn markdown(records: &[Record]) -> String {
    let head = ["model", "size", "params", "backend", "threads", "test", "t/s"];
    let rows: Vec<[String; 7]> = records
        .iter()
        .map(|r| {
            let (avg, sd) = mean_sd(&r.samples_ts());
            [
                r.model.kind.clone(),
                format!("{:.2} MiB", r.model.size as f64 / (1024.0 * 1024.0)),
                if r.model.params == 0 { "?".into() } else { format!("{:.2} M", r.model.params as f64 / 1e6) },
                r.backend.name().into(),
                r.threads.to_string(),
                r.test.name(),
                format!("{avg:.2} ± {sd:.2}"),
            ]
        })
        .collect();
    let width = |i: usize| rows.iter().map(|r| r[i].chars().count()).chain([head[i].len()]).max().unwrap();
    // Text columns left-aligned, numbers right-aligned, as llama-bench.
    let right = |i: usize| !matches!(i, 0 | 3);
    let cell = |s: &str, i: usize| if right(i) { format!(" {s:>w$} ", w = width(i)) } else { format!(" {s:<w$} ", w = width(i)) };
    let line = |cells: Vec<String>| format!("|{}|\n", cells.join("|"));
    let mut out = line((0..7).map(|i| cell(head[i], i)).collect());
    out += &line((0..7).map(|i| if right(i) { format!(" {}: ", "-".repeat(width(i) - 1)) } else { format!(" {} ", "-".repeat(width(i))) }).collect());
    for r in &rows {
        out += &line((0..7).map(|i| cell(&r[i], i)).collect());
    }
    out + &format!("\nbuild: {} (aether)\n", build_commit())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_names() {
        assert_eq!(Test { prompt: 512, n_gen: 0, depth: 0 }.name(), "pp512");
        assert_eq!(Test { prompt: 0, n_gen: 128, depth: 512 }.name(), "tg128 @ d512");
        assert_eq!(Test { prompt: 512, n_gen: 128, depth: 0 }.name(), "pp512+tg128");
    }

    #[test]
    fn stats() {
        let (m, s) = mean_sd(&[1.0, 2.0, 3.0]);
        assert!((m - 2.0).abs() < 1e-12 && (s - 1.0).abs() < 1e-12);
    }

    #[test]
    fn iso_time() {
        // A shape check: the clock's value itself is not known here.
        let t = now_iso();
        assert_eq!(t.len(), 20);
        assert!(t.ends_with('Z') && &t[4..5] == "-" && &t[10..11] == "T");
    }
}
