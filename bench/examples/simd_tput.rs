//! Vector-pipe throughput of the instructions the 1-bit decode kernel is
//! made of (plans/one-bit.md, B10): independent `sdot`, independent
//! `cmtst`, and the kernel's 1:1 mix, in unrolled `asm!` loops with no loads
//! and no dependency chains shorter than eight. Run under
//! `simpleperf stat -e cpu-cycles:u,instructions:u` pinned to one core;
//! the instructions per cycle are the pipe throughput.
//!
//!   taskset 04 simpleperf stat -e cpu-cycles:u,instructions:u -- ./simd_tput sdot|cmtst|mix|and [iters]

#[cfg(target_arch = "aarch64")]
fn main() {
    use std::arch::asm;
    let args: Vec<String> = std::env::args().collect();
    let what = args.get(1).map(String::as_str).unwrap_or("sdot");
    let iters: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(500_000_000);
    let t = std::time::Instant::now();
    // SAFETY: register-only instructions on clobbered vector registers.
    unsafe {
        match what {
            // 8 independent accumulators, 8 sdot per iteration.
            "sdot" => asm!(
                ".arch_extension dotprod", "movi v0.16b, #1", "movi v1.16b, #2",
                "2:",
                "sdot v16.4s, v0.16b, v1.16b", "sdot v17.4s, v0.16b, v1.16b",
                "sdot v18.4s, v0.16b, v1.16b", "sdot v19.4s, v0.16b, v1.16b",
                "sdot v20.4s, v0.16b, v1.16b", "sdot v21.4s, v0.16b, v1.16b",
                "sdot v22.4s, v0.16b, v1.16b", "sdot v23.4s, v0.16b, v1.16b",
                "subs {n}, {n}, #1", "b.ne 2b",
                n = inout(reg) iters => _, out("v0") _, out("v1") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            ),
            "cmtst" => asm!(
                ".arch_extension dotprod", "movi v0.16b, #1", "movi v1.16b, #2",
                "2:",
                "cmtst v16.16b, v0.16b, v1.16b", "cmtst v17.16b, v0.16b, v1.16b",
                "cmtst v18.16b, v0.16b, v1.16b", "cmtst v19.16b, v0.16b, v1.16b",
                "cmtst v20.16b, v0.16b, v1.16b", "cmtst v21.16b, v0.16b, v1.16b",
                "cmtst v22.16b, v0.16b, v1.16b", "cmtst v23.16b, v0.16b, v1.16b",
                "subs {n}, {n}, #1", "b.ne 2b",
                n = inout(reg) iters => _, out("v0") _, out("v1") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            ),
            "and" => asm!(
                ".arch_extension dotprod", "movi v0.16b, #1", "movi v1.16b, #2",
                "2:",
                "and v16.16b, v0.16b, v1.16b", "and v17.16b, v0.16b, v1.16b",
                "and v18.16b, v0.16b, v1.16b", "and v19.16b, v0.16b, v1.16b",
                "and v20.16b, v0.16b, v1.16b", "and v21.16b, v0.16b, v1.16b",
                "and v22.16b, v0.16b, v1.16b", "and v23.16b, v0.16b, v1.16b",
                "subs {n}, {n}, #1", "b.ne 2b",
                n = inout(reg) iters => _, out("v0") _, out("v1") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            ),
            // The kernel's pattern: a cmtst feeding an sdot, four pairs in
            // flight per half-iteration, eight accumulators.
            "mix" => asm!(
                ".arch_extension dotprod", "movi v0.16b, #1", "movi v1.16b, #2",
                "2:",
                "cmtst v8.16b, v0.16b, v1.16b", "cmtst v9.16b, v0.16b, v1.16b",
                "cmtst v10.16b, v0.16b, v1.16b", "cmtst v11.16b, v0.16b, v1.16b",
                "sdot v16.4s, v8.16b, v1.16b", "sdot v17.4s, v9.16b, v1.16b",
                "sdot v18.4s, v10.16b, v1.16b", "sdot v19.4s, v11.16b, v1.16b",
                "cmtst v12.16b, v0.16b, v1.16b", "cmtst v13.16b, v0.16b, v1.16b",
                "cmtst v14.16b, v0.16b, v1.16b", "cmtst v15.16b, v0.16b, v1.16b",
                "sdot v20.4s, v12.16b, v1.16b", "sdot v21.4s, v13.16b, v1.16b",
                "sdot v22.4s, v14.16b, v1.16b", "sdot v23.4s, v15.16b, v1.16b",
                "subs {n}, {n}, #1", "b.ne 2b",
                n = inout(reg) iters => _, out("v0") _, out("v1") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            ),
            other => panic!("unknown test {other}"),
        }
    }
    let per = if what == "mix" { 16 } else { 8 };
    let s = t.elapsed().as_secs_f64();
    println!("{what}: {iters} iterations × {per} vector ops in {s:.3} s = {:.2} G vector ops/s", (iters * per) as f64 / s / 1e9);
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    eprintln!("simd_tput measures AArch64 vector pipes");
}
