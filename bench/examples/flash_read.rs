//! Random reads from flash at an expert's size (plans/minicpm5-moe.md, M0b):
//! how fast can a MoE's experts come from the model file when they are not
//! in RAM? An expert of MiniCPM5-15B-A2.5B at Q4_K_M is about 1.8 MB, in
//! three slices (gate, up, down) of about 0.6 MB in three tensors.
//!
//!   flash_read FILE [sizes_kib=64,256,512,1024,2048] [inflight=1,2,4,8,16,32] [modes=direct,mmap] [secs=3]
//!
//! For each mode, size and number of reads in flight (one thread each,
//! pinned nowhere), the threads read blocks of that size at random 4 KiB-
//! aligned offsets of FILE for `secs` seconds; printed: MB/s of all the
//! threads, and each read's latency (p50, p90, p99, ms).
//!
//! - `direct`: `pread` with `O_DIRECT` into 4 KiB-aligned buffers (no page
//!   cache), as the expert cache of M2 would read.
//! - `mmap`: the file mapped (as the engine maps models today), the block
//!   read by touching each of its 4 KiB pages: page faults with the
//!   kernel's readahead. Before each run the file's cached pages are dropped
//!   (`posix_fadvise(DONTNEED)`), so the reads come from flash; a block can
//!   still be a hit if an earlier read of the same run brought it in.

use std::alloc::{Layout, alloc, dealloc};
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

const ALIGN: usize = 4096;

fn list(a: Option<&String>, d: &str) -> Vec<String> {
    a.map(String::as_str).unwrap_or(d).split(',').map(str::to_string).collect()
}

/// xorshift64*: a per-thread stream of offsets.
fn next(s: &mut u64) -> u64 {
    *s ^= *s >> 12;
    *s ^= *s << 25;
    *s ^= *s >> 27;
    s.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn open(path: &str, flags: i32) -> i32 {
    let c = CString::new(path).unwrap();
    let fd = unsafe { libc::open(c.as_ptr(), flags) };
    assert!(fd >= 0, "open {path}: {}", std::io::Error::last_os_error());
    fd
}

fn drop_cache(path: &str) {
    let fd = open(path, libc::O_RDONLY);
    unsafe {
        libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
        libc::close(fd);
    }
}

fn pct(v: &[f64], p: f64) -> f64 {
    v[((v.len() as f64 - 1.0) * p).round() as usize]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: flash_read FILE [sizes_kib] [inflight] [modes] [secs]").clone();
    let sizes: Vec<usize> = list(args.get(2), "64,256,512,1024,2048").iter().map(|s| s.parse::<usize>().unwrap() * 1024).collect();
    let inflight: Vec<usize> = list(args.get(3), "1,2,4,8,16,32").iter().map(|s| s.parse().unwrap()).collect();
    let modes = list(args.get(4), "direct,mmap");
    let secs: f64 = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(3.0);
    let len = std::fs::metadata(&path).unwrap().len() as usize;
    println!("file {path}: {:.2} GB; {secs} s a run", len as f64 / 1e9);
    println!("{:>7} {:>8} {:>9} {:>8} {:>8} {:>8} {:>8}", "mode", "KiB", "inflight", "MB/s", "p50 ms", "p90 ms", "p99 ms");

    // the mapping for `mmap`, made once
    let map = unsafe {
        let fd = open(&path, libc::O_RDONLY);
        let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, fd, 0);
        assert!(p != libc::MAP_FAILED, "mmap: {}", std::io::Error::last_os_error());
        libc::close(fd);
        p as usize
    };

    for mode in &modes {
        for &size in &sizes {
            for &n in &inflight {
                drop_cache(&path);
                std::thread::sleep(Duration::from_millis(200));
                let stop = Arc::new(AtomicBool::new(false));
                let start = Arc::new(Barrier::new(n + 1));
                let handles: Vec<_> = (0..n)
                    .map(|t| {
                        let (stop, start, path, mode) = (Arc::clone(&stop), Arc::clone(&start), path.clone(), mode.clone());
                        std::thread::spawn(move || {
                            let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ ((t as u64 + 1) * 0x1000_0001) ^ size as u64;
                            let blocks = (len - size) / ALIGN;
                            let mut lat = Vec::new();
                            let mut bytes = 0usize;
                            let lay = Layout::from_size_align(size, ALIGN).unwrap();
                            let buf = unsafe { alloc(lay) };
                            let fd = if mode == "direct" { open(&path, libc::O_RDONLY | libc::O_DIRECT) } else { -1 };
                            start.wait();
                            let mut sink = 0u8;
                            while !stop.load(Ordering::Relaxed) {
                                let off = (next(&mut seed) as usize % blocks) * ALIGN;
                                let t0 = Instant::now();
                                if mode == "direct" {
                                    let r = unsafe { libc::pread(fd, buf as *mut libc::c_void, size, off as libc::off_t) };
                                    assert!(r == size as isize, "pread: {r} {}", std::io::Error::last_os_error());
                                } else {
                                    for p in (0..size).step_by(ALIGN) {
                                        sink ^= unsafe { std::ptr::read_volatile((map + off + p) as *const u8) };
                                    }
                                }
                                lat.push(t0.elapsed().as_secs_f64() * 1e3);
                                bytes += size;
                            }
                            std::hint::black_box(sink);
                            if fd >= 0 {
                                unsafe { libc::close(fd) };
                            }
                            unsafe { dealloc(buf, lay) };
                            (lat, bytes)
                        })
                    })
                    .collect();
                start.wait();
                let t0 = Instant::now();
                std::thread::sleep(Duration::from_secs_f64(secs));
                stop.store(true, Ordering::Relaxed);
                let mut lat = Vec::new();
                let mut bytes = 0;
                for h in handles {
                    let (l, b) = h.join().unwrap();
                    lat.extend(l);
                    bytes += b;
                }
                let el = t0.elapsed().as_secs_f64();
                lat.sort_by(f64::total_cmp);
                println!(
                    "{mode:>7} {:>8} {n:>9} {:>8.0} {:>8.2} {:>8.2} {:>8.2}",
                    size / 1024,
                    bytes as f64 / el / 1e6,
                    pct(&lat, 0.5),
                    pct(&lat, 0.9),
                    pct(&lat, 0.99)
                );
            }
        }
    }
    unsafe { libc::munmap(map as *mut libc::c_void, len) };
}
