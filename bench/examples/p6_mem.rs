//! P6's memory question: a GPU prompt model and a CPU decode model of the
//! same file in one process (what `GpuWithCpuDecode` would hold), measured
//! at each step, with or without the GPU's mapped matrix pages released
//! after the upload.
//!
//!   p6_mem MODEL.gguf [PROMPT_TOKENS] [release] [cores=2-7]
//!
//! Each step prints the process's VmRSS / VmHWM (/proc/self/status), its
//! Pss split into anonymous, file and shared memory (/proc/self/smaps_rollup),
//! the system's MemAvailable, and `dumpsys meminfo`'s TOTAL PSS and GL
//! (the driver's own count of GPU memory, which smaps may not show). The
//! steps: start; the GPU model (`GemmaGpu::with`, the upload); with
//! `release`, its mapped matrices' pages dropped; the CPU model
//! (`Transformer::new`, which repacks); a GPU prompt pass of
//! PROMPT_TOKENS (2048); 32 CPU decode steps.

use aether::kernels::vulkan::Gpu;
use aether::model::gpu::{GemmaGpu, Options};
use aether::model::transformer::Transformer;
use aether::pool::ThreadPool;
use std::path::PathBuf;
use std::time::Instant;

fn field(text: &str, key: &str) -> f64 {
    text.lines().find(|l| l.starts_with(key)).and_then(|l| l[key.len()..].split_whitespace().next()).and_then(|v| v.parse::<f64>().ok()).unwrap_or(f64::NAN)
}

fn dumpsys(pid: u32) -> (f64, f64) {
    let Ok(out) = std::process::Command::new("dumpsys").args(["meminfo", &pid.to_string()]).output() else {
        return (f64::NAN, f64::NAN);
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let first = |key: &str| {
        text.lines().find(|l| l.trim_start().starts_with(key)).and_then(|l| l.trim_start()[key.len()..].split_whitespace().next()?.parse::<f64>().ok())
    };
    (first("TOTAL PSS:").or_else(|| first("TOTAL")).unwrap_or(f64::NAN), first("GL mtrack").unwrap_or(f64::NAN))
}

fn report(step: &str, t0: Instant) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let roll = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap_or_default();
    let mem = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let (dpss, gl) = dumpsys(std::process::id());
    let mb = |kb: f64| kb / 1024.0;
    println!(
        "{step:34} {:7.1} s | RSS {:7.0} HWM {:7.0} | Pss {:7.0} (anon {:7.0} file {:7.0} shmem {:5.0}) | dumpsys PSS {:7.0} GL {:6.0} | MemAvailable {:7.0} MB",
        t0.elapsed().as_secs_f64(),
        mb(field(&status, "VmRSS:")),
        mb(field(&status, "VmHWM:")),
        mb(field(&roll, "Pss:")),
        mb(field(&roll, "Pss_Anon:")),
        mb(field(&roll, "Pss_File:")),
        mb(field(&roll, "Pss_Shmem:")),
        mb(dpss),
        mb(gl),
        mb(field(&mem, "MemAvailable:")),
    );
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(args.next().expect("usage: p6_mem MODEL.gguf [PROMPT_TOKENS] [release] [cores=2-7]"));
    let n: usize = args.next().map_or(2048, |v| v.parse().unwrap());
    let rest: Vec<String> = args.collect();
    let release = rest.iter().any(|a| a == "release");
    let cores: Vec<usize> = rest
        .iter()
        .find_map(|a| a.strip_prefix("cores="))
        .map(|r| {
            let (a, b) = r.split_once('-').unwrap();
            (a.parse().unwrap()..=b.parse().unwrap()).collect()
        })
        .unwrap_or_else(|| (2..=7).collect());
    let seq = n + 64;
    let t0 = Instant::now();
    println!("# {} | prompt {n}, seq_len {seq}, release {release}, CPU cores {cores:?}", path.display());
    report("start", t0);
    let gpu = Gpu::new().unwrap();
    let (config, weights, _) = aether::model::gguf::load(&path, seq).unwrap();
    let mut m = GemmaGpu::with(&gpu, config, weights, Options::default()).unwrap_or_else(|e| panic!("{e}"));
    report("GPU model uploaded", t0);
    if release {
        m.release_uploaded();
        report("GPU's mapped matrices released", t0);
    }
    let (config, weights, _) = aether::model::gguf::load(&path, seq).unwrap();
    let mut cpu = Transformer::new(config, weights);
    cpu.set_pool(ThreadPool::new(&cores).unwrap());
    report("CPU model loaded (repacked)", t0);
    let ids: Vec<usize> = (0..n).map(|i| 100 + (i * 37) % 5000).collect();
    let b = m.batch;
    let tp = Instant::now();
    for (i, part) in ids.chunks(b).enumerate() {
        m.forward_batch(&gpu, part, i * b).unwrap();
    }
    let prompt_s = tp.elapsed().as_secs_f64();
    report(&format!("GPU prompt {n} ({:.0} tok/s)", n as f64 / prompt_s), t0);
    let td = Instant::now();
    let mut tok = 100;
    for p in 0..32 {
        let logits = cpu.forward(tok, p);
        tok = aether::kernels::argmax(logits);
    }
    report(&format!("CPU decode 32 ({:.1} tok/s)", 32.0 / td.elapsed().as_secs_f64()), t0);
}
