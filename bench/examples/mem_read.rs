//! How fast the CPU cores read a working set of a given size, repeatedly:
//! decode's question (plans/supra.md, S6). A 65M model's token reads
//! 36-43 MB, near the iQOO 13's 2 × 12 MB L2 + system cache, so the read
//! rate of a 32-48 MB set read again and again may differ from DRAM's.
//!
//!   mem_read [cores=2-7] [sizes_mb=4,8,16,24,32,40,48,64,256]
//!
//! For each size and each thread count 1..=cores, the cores read their
//! contiguous share with 8 NEON accumulators (`membench::read_sum`), 7
//! warm-up passes then the median of 21; GB/s of the whole set.

use aether::membench::read_sum;
use aether::pool::ThreadPool;
use std::hint::black_box;
use std::time::Instant;

fn cores(s: &str) -> Vec<usize> {
    let (a, b) = s.split_once('-').unwrap_or((s, s));
    (a.parse().unwrap()..=b.parse().unwrap()).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let all = cores(args.get(1).map(String::as_str).unwrap_or("2-7"));
    let sizes: Vec<usize> = args.get(2).map(String::as_str).unwrap_or("4,8,16,24,32,40,48,64,256").split(',').map(|s| s.parse().unwrap()).collect();
    println!("cores {all:?}; GB/s (median of 21 passes after 7)");
    print!("{:>6}", "MB");
    for t in 1..=all.len() {
        print!("{:>8}", format!("{t}t"));
    }
    println!();
    for &mb in &sizes {
        let data: Vec<f32> = (0..mb * 262_144).map(|i| (i % 7) as f32).collect();
        print!("{mb:>6}");
        for t in 1..=all.len() {
            let pool = ThreadPool::new(&all[..t]).unwrap();
            let share = data.len().div_ceil(t);
            let pass = || {
                pool.run(&|i, _| {
                    let s = &data[(i * share).min(data.len())..((i + 1) * share).min(data.len())];
                    black_box(read_sum(black_box(s)));
                })
            };
            for _ in 0..7 {
                pass();
            }
            let mut times: Vec<f64> = (0..21)
                .map(|_| {
                    let t0 = Instant::now();
                    pass();
                    t0.elapsed().as_secs_f64()
                })
                .collect();
            times.sort_by(f64::total_cmp);
            print!("{:>8.1}", (mb as f64 * 1048576.0) / times[10] / 1e9);
        }
        println!();
    }
}
