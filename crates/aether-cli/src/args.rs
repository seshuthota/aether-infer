//! The flag reader the llama.cpp-style subcommands share
//! (`docs/llama-cpp-migration.md`): llama.cpp's spellings, the device and
//! thread flags, and the flags accepted and ignored with a warning.
//!
//! Every unknown flag is an error that names it, so a copied llama.cpp
//! command never runs with part of it silently dropped.

use aether::{Backend, KvCache};
use std::collections::VecDeque;
use std::str::FromStr;

/// The command line after the subcommand's name.
pub struct Args {
    cmd: &'static str,
    items: VecDeque<String>,
}

impl Args {
    pub fn new(cmd: &'static str, items: impl IntoIterator<Item = String>) -> Args {
        Args { cmd, items: items.into_iter().collect() }
    }

    /// The next argument, flag or not.
    pub fn next(&mut self) -> Option<String> {
        self.items.pop_front()
    }

    /// The next argument, if it does not look like a flag (for optional
    /// values such as `-fa`'s).
    pub fn peek(&self) -> Option<&str> {
        self.items.front().map(String::as_str)
    }

    /// The value after `flag`.
    pub fn value(&mut self, flag: &str) -> String {
        self.items.pop_front().unwrap_or_else(|| self.fail(&format!("{flag} needs a value")))
    }

    /// The value after `flag`, parsed.
    pub fn parse<T: FromStr>(&mut self, flag: &str) -> T {
        let v = self.value(flag);
        v.parse().unwrap_or_else(|_| self.fail(&format!("{flag} {v}: not a valid value")))
    }

    /// The value after `flag` as a comma-separated list (llama-bench's lists;
    /// a flag may also be repeated).
    pub fn list<T: FromStr>(&mut self, flag: &str) -> Vec<T> {
        let v = self.value(flag);
        v.split(',').map(|s| s.trim().parse().unwrap_or_else(|_| self.fail(&format!("{flag} {v}: {s:?} is not a valid value")))).collect()
    }

    /// `--loops N`, or llama.cpp's `--override-kv dory2.num_loops=int:N`:
    /// the loops per token of a looped model. Other overrides are refused.
    pub fn loops(&mut self, flag: &str) -> usize {
        if flag == "--loops" {
            return self.parse(flag);
        }
        let v = self.value(flag);
        let mut loops = None;
        for kv in v.split(',') {
            match kv.split_once('=') {
                Some(("dory2.num_loops", n)) => loops = n.strip_prefix("int:").and_then(|n| n.parse().ok()),
                Some(("dory2.recurrent_kv_cache_mode", "str:per_loop")) => {}
                _ => self.fail(&format!("{flag} {kv}: only dory2.num_loops=int:N can be overridden (and per_loop is the only KV cache mode)")),
            }
        }
        loops.unwrap_or_else(|| self.fail(&format!("{flag} {v}: expected dory2.num_loops=int:N")))
    }

    /// Exits with a usage error that names the subcommand.
    pub fn fail(&self, msg: &str) -> ! {
        eprintln!("aether {}: {msg} (aether {} --help lists the flags)", self.cmd, self.cmd);
        std::process::exit(2)
    }

    /// The error for a flag the subcommand does not know.
    pub fn unknown(&self, flag: &str) -> ! {
        self.fail(&format!("unknown flag {flag}"))
    }

    /// Flags that are common in copied llama.cpp commands and change nothing
    /// that matters here: accepted, consumed with their value, and named in
    /// one warning line. Returns false for any other flag.
    pub fn ignored(&mut self, flag: &str) -> bool {
        let why = match flag {
            "--mlock" | "--no-mmap" | "--mmap" => "weights are memory-mapped, as llama.cpp's default",
            "--log-disable" | "--no-warmup" | "--verbose-prompt" => "no effect here",
            "--jinja" => "chat templates are the model family's own (docs/llama-cpp-migration.md)",
            "-fa" | "--flash-attn" => {
                // Recent llama.cpp takes on|off|auto, older builds nothing.
                if matches!(self.peek(), Some("on" | "off" | "auto" | "0" | "1")) {
                    self.next();
                }
                "attention is always the engine's own (flash-decoding where it helps)"
            }
            "-b" | "--batch-size" | "-ub" | "--ubatch-size" | "--prio" | "--poll" | "--delay" => {
                self.value(flag);
                "the engine picks its own batches and scheduling"
            }
            _ => return false,
        };
        eprintln!("aether {}: ignoring {flag}: {why}", self.cmd);
        true
    }
}

/// llama.cpp's `-ctk` / `-ctv` (`--cache-type-k` / `--cache-type-v`): the
/// element format of the CPU KV cache, `f32` or `f16`. Keys and values take
/// one format together here, so the two flags must agree.
#[derive(Default)]
pub struct CacheType {
    k: Vec<KvCache>,
    v: Vec<KvCache>,
}

impl CacheType {
    /// Takes `flag` (and its value, a comma-separated list for
    /// llama-bench) if it is a cache-type flag.
    pub fn take(&mut self, flag: &str, args: &mut Args) -> bool {
        let to = match flag {
            "-ctk" | "--cache-type-k" => &mut self.k,
            "-ctv" | "--cache-type-v" => &mut self.v,
            _ => return false,
        };
        let v = args.value(flag);
        for name in v.split(',').map(str::trim) {
            to.push(match name.to_ascii_lowercase().as_str() {
                "f32" => KvCache::F32,
                "f16" => KvCache::F16,
                "q8_0" => KvCache::Q8_0,
                _ => args.fail(&format!("{flag} {name}: expected f32, f16 or q8_0")),
            });
        }
        true
    }

    /// The formats to run, one per list entry (`default` when neither
    /// flag is given); -ctk and -ctv must name the same ones.
    pub fn list(&self, args: &Args, default: KvCache) -> Vec<KvCache> {
        match (&self.k[..], &self.v[..]) {
            ([], []) => vec![default],
            (k, []) => k.to_vec(),
            ([], v) => v.to_vec(),
            (k, v) if k == v => k.to_vec(),
            _ => args.fail("-ctk and -ctv must be the same: keys and values take one format here"),
        }
    }

    /// The one format (`default` when neither flag is given).
    pub fn get(&self, args: &Args, default: KvCache) -> KvCache {
        match self.list(args, default)[..] {
            [one] => one,
            _ => args.fail("-ctk / -ctv take one format here"),
        }
    }
}

/// Where a subcommand runs, from llama.cpp's flags (`-ngl`, `-dev`,
/// `-t`, `-C`) and Aether's (`--device`, `--cores`, `--cpu-prompt`).
#[derive(Default, Clone)]
pub struct Device {
    pub kind: Kind,
    pub threads: Option<usize>,
    /// Cores from `-C` / `--cpu-mask` or `--cores`.
    pub cores: Option<Vec<usize>>,
    /// With the GPU: run the prompt on the CPU (`Backend::GpuWithCpuPrompt`).
    pub cpu_prompt: bool,
    /// With the GPU or the DSP: run the prompt there and decode on the CPU
    /// (`Backend::GpuWithCpuDecode`, `Backend::DspWithCpuDecode`).
    pub cpu_decode: bool,
    /// The mmproj's encoders on the GPU whatever runs the LM
    /// (`LoadOptions::encoders_on_gpu`).
    pub mmproj_gpu: bool,
}

#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    #[default]
    Cpu,
    Gpu,
    Dsp,
}

impl Kind {
    /// llama.cpp's `-dev` names (`none`, `Vulkan0`, `HTP0`) and ours.
    pub fn parse(s: &str) -> Option<Kind> {
        let s = s.to_ascii_lowercase();
        Some(match s.as_str() {
            "none" | "cpu" => Kind::Cpu,
            _ if s.starts_with("gpu") || s.starts_with("vulkan") => Kind::Gpu,
            _ if s.starts_with("dsp") || s.starts_with("htp") || s.starts_with("hexagon") || s.starts_with("npu") => Kind::Dsp,
            _ => return None,
        })
    }

    /// `-ngl N`: Aether runs a whole model on one backend, so 0 is the CPU
    /// and any positive count (or `all`) the GPU. llama.cpp's `auto` (also
    /// spelled -1) is the GPU when this build has Vulkan, else the CPU.
    pub fn from_ngl(s: &str) -> Option<Kind> {
        let auto = if cfg!(feature = "vulkan") { Kind::Gpu } else { Kind::Cpu };
        match s {
            "all" => Some(Kind::Gpu),
            "auto" => Some(auto),
            _ => s.parse::<i64>().ok().map(|n| match n {
                0 => Kind::Cpu,
                n if n < 0 => auto,
                _ => Kind::Gpu,
            }),
        }
    }

    /// llama-bench's `backends` column.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Cpu => "CPU",
            Kind::Gpu => "Vulkan",
            Kind::Dsp => "Hexagon",
        }
    }
}

impl Device {
    /// Takes `flag` (and its value) if it is a device or thread flag.
    pub fn take(&mut self, flag: &str, args: &mut Args) -> bool {
        match flag {
            "-ngl" | "--n-gpu-layers" | "--gpu-layers" => {
                let v = args.value(flag);
                self.kind = Kind::from_ngl(&v).unwrap_or_else(|| args.fail(&format!("{flag} {v}: expected a number, auto or all")));
            }
            "-dev" | "--device" => {
                let v = args.value(flag);
                // llama.cpp takes a comma list of devices; one backend runs here.
                let kinds: Vec<Kind> = v
                    .split(',')
                    .map(|d| Kind::parse(d).unwrap_or_else(|| args.fail(&format!("{flag} {d}: expected cpu, gpu or dsp (or none, Vulkan0, HTP0)"))))
                    .collect();
                if kinds.windows(2).any(|w| w[0] != w[1]) {
                    args.fail(&format!("{flag} {v}: a model runs on one backend here, not split across several"));
                }
                self.kind = kinds[0];
            }
            "-t" | "--threads" => self.threads = Some(args.parse(flag)),
            "-C" | "--cpu-mask" => {
                let v = args.value(flag);
                self.cores = Some(parse_mask(&v).unwrap_or_else(|e| args.fail(&format!("{flag} {v}: {e}"))));
            }
            "--cores" => {
                let v = args.value(flag);
                self.cores = Some(aether::parse_cpu_list(&v).unwrap_or_else(|e| args.fail(&format!("{flag} {v}: {e}"))));
            }
            "--cpu-prompt" => self.cpu_prompt = true,
            "--cpu-decode" => self.cpu_decode = true,
            "--mmproj-gpu" => self.mmproj_gpu = true,
            _ => return false,
        }
        true
    }

    /// The cores the CPU threads run on, one thread each: the mask's or
    /// `--cores`' list (its first `-t` when both are given); otherwise the
    /// first `-t` of [`cpu_order`] (default: one per physical core). On the
    /// Snapdragon 8 Elite that is the prime cores 6-7 first, then 0-5; on a
    /// desktop with SMT one thread per physical core, the fastest first.
    pub fn cpu_cores(&self) -> Vec<usize> {
        match (&self.cores, self.threads) {
            (Some(c), Some(t)) => c[..t.min(c.len()).max(1)].to_vec(),
            (Some(c), None) => c.clone(),
            (None, t) => {
                let order = cpu_order();
                let physical = order.iter().filter(|c| c.sibling == 0).count().max(1);
                let t = t.unwrap_or(physical).clamp(1, order.len());
                order[..t].iter().map(|c| c.id).collect()
            }
        }
    }

    pub fn backend(&self) -> Backend {
        match self.kind {
            Kind::Cpu => Backend::Cpu { cores: Some(self.cpu_cores()) },
            Kind::Gpu if self.cpu_prompt => Backend::GpuWithCpuPrompt { cores: self.cpu_cores() },
            Kind::Gpu if self.cpu_decode => Backend::GpuWithCpuDecode { cores: self.cpu_cores() },
            Kind::Gpu => Backend::Gpu,
            // Six DSP threads are the fastest measured; -t is the CPU's.
            Kind::Dsp if self.cpu_decode => Backend::DspWithCpuDecode { dir: None, threads: 6, cores: self.cpu_cores() },
            Kind::Dsp => Backend::Dsp { dir: None, threads: 6 },
        }
    }

    /// The `cpu_mask` column: the cores as llama.cpp's hex mask.
    pub fn mask_hex(&self) -> String {
        let mask = self.cpu_cores().iter().filter(|&&c| c < 128).fold(0u128, |m, &c| m | 1 << c);
        format!("{mask:#x}")
    }
}

/// One online CPU: its number, its place among its SMT siblings (0 for the
/// first thread of a physical core) and its maximum clock.
struct Cpu {
    id: usize,
    sibling: usize,
    khz: u64,
}

/// The online CPUs in the order threads are given to them without a mask:
/// first threads of physical cores before SMT siblings, fastest clock first,
/// then by number. Read from sysfs; read fresh each time and not from the
/// process's affinity, which a loaded model has already narrowed.
fn cpu_order() -> Vec<Cpu> {
    let sys = |p: String| std::fs::read_to_string(p).ok();
    let ids = sys("/sys/devices/system/cpu/online".into())
        .and_then(|s| aether::parse_cpu_list(&s).ok())
        .unwrap_or_else(|| (0..std::thread::available_parallelism().map_or(1, |n| n.get())).collect());
    let mut cpus: Vec<Cpu> = ids
        .into_iter()
        .map(|id| {
            let base = format!("/sys/devices/system/cpu/cpu{id}");
            let khz = sys(format!("{base}/cpufreq/cpuinfo_max_freq")).and_then(|s| s.trim().parse().ok()).unwrap_or(0);
            let siblings = sys(format!("{base}/topology/thread_siblings_list")).and_then(|s| aether::parse_cpu_list(&s).ok()).unwrap_or_default();
            Cpu { id, sibling: siblings.iter().position(|&s| s == id).unwrap_or(0), khz }
        })
        .collect();
    cpus.sort_by_key(|c| (c.sibling, std::cmp::Reverse(c.khz), c.id));
    cpus
}

/// llama.cpp's `-C` / `--cpu-mask`: a hex mask, `0x` optional, lowest bit
/// core 0 (`0xfc` is cores 2-7).
pub fn parse_mask(s: &str) -> Result<Vec<usize>, String> {
    let hex = s.trim().trim_start_matches("0x").trim_start_matches("0X");
    let mut cores = Vec::new();
    for (i, ch) in hex.chars().rev().enumerate() {
        let d = ch.to_digit(16).ok_or_else(|| format!("{ch:?} is not a hex digit"))? as usize;
        cores.extend((0..4).filter(|b| d >> b & 1 == 1).map(|b| 4 * i + b));
    }
    if cores.is_empty() { Err("the mask selects no core".into()) } else { Ok(cores) }
}

/// llama.cpp's `--escape` (on by default): `\n`, `\t`, `\r`, `\\`, `\"`,
/// `\'` in a prompt given on the command line become the characters.
pub fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('\\') => out.push('\\'),
            Some('"') => out.push('"'),
            Some('\'') => out.push('\''),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks() {
        assert_eq!(parse_mask("0xfc").unwrap(), vec![2, 3, 4, 5, 6, 7]);
        assert_eq!(parse_mask("3").unwrap(), vec![0, 1]);
        assert_eq!(parse_mask("0x100").unwrap(), vec![8]);
        assert!(parse_mask("0x0").is_err() && parse_mask("0xg").is_err());
    }

    #[test]
    fn devices() {
        assert_eq!(Kind::parse("Vulkan0"), Some(Kind::Gpu));
        assert_eq!(Kind::parse("none"), Some(Kind::Cpu));
        assert_eq!(Kind::parse("HTP0"), Some(Kind::Dsp));
        assert_eq!(Kind::parse("CUDA0"), None);
        assert_eq!(Kind::from_ngl("0"), Some(Kind::Cpu));
        assert_eq!(Kind::from_ngl("99"), Some(Kind::Gpu));
        assert_eq!(Kind::from_ngl("-1"), Some(if cfg!(feature = "vulkan") { Kind::Gpu } else { Kind::Cpu }));
    }

    #[test]
    fn threads_and_cores() {
        let d = Device { threads: Some(2), cores: Some(vec![2, 3, 4, 5, 6, 7]), ..Default::default() };
        assert_eq!(d.cpu_cores(), vec![2, 3]);
        assert_eq!(d.mask_hex(), "0xc");
        let order = cpu_order();
        let d = Device { threads: Some(1), ..Default::default() };
        assert_eq!(d.cpu_cores(), vec![order[0].id]);
        assert!(order.windows(2).all(|w| (w[0].sibling, std::cmp::Reverse(w[0].khz)) <= (w[1].sibling, std::cmp::Reverse(w[1].khz))));
    }

    #[test]
    fn escapes() {
        assert_eq!(unescape(r"a\nb\t\\c\q"), "a\nb\t\\c\\q");
    }
}
