//! LFM3-DFlash2 step 1 (plans/lfm3-dflash2.md): what a pass of about 35
//! tokens costs on HMX over LFM3-1.7B's shapes, products only. Random
//! Q4_0 blocks; each shape's time is multiplied by how often it occurs.
//!
//!     cargo run --release --target aarch64-linux-android --features hexagon -p aether-bench --example dsp_direct

use aether::kernels::hexagon::Dsp;
use aether::quant::BlockQ4_0;

fn main() {
    let dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
    let d = Dsp::open(&dir).unwrap_or_else(|e| panic!("{e}"));
    println!("HVX units {}", d.hvx_units().unwrap());
    let mut seed = 1u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // (name, rows, cols, how many in the model). The output layer is timed
    // on an eighth of its 128,000 rows.
    let shapes = [
        ("conv in", 6144, 2048, 13.0),
        ("conv out / o", 2048, 2048, 24.0),
        ("q/k/v", 3072, 2048, 11.0),
        ("gate/up", 15360, 2048, 24.0),
        ("down", 2048, 7680, 24.0),
        ("output / 8", 16000, 2048, 8.0),
    ];
    // (heading, op, tokens, threads, kernel); op 9 is today's product.
    let cases = [
        ("now 32t", 9, 32, 6u32, 0u32),
        ("arith old", 0, 32, 5, 0),
        ("arith lut", 0, 32, 5, 1),
        ("arith lut1", 0, 32, 1, 1),
        ("dma only", 2, 32, 5, 1),
        ("dma+lut", 1, 32, 5, 1),
        ("new old-k", 3, 32, 6, 0),
        ("new 1t", 3, 1, 6, 1),
        ("new 32t", 3, 32, 6, 1),
        ("new 35t", 3, 35, 6, 1),
        ("new 64t", 3, 64, 6, 1),
        ("new 35t/5", 3, 35, 5, 1),
    ];
    let mut total = [0.0f64; 12];
    println!("{:>14} {}", "us (median)", cases.map(|c| format!("{:>10}", c.0)).join(" "));
    for (name, rows, cols, count) in shapes {
        let nb = cols / 32;
        let blocks: Vec<BlockQ4_0> = (0..rows * nb)
            .map(|_| {
                let (a, b) = (next(), next());
                BlockQ4_0 { d: 0x1400 + (a >> 50) as u16 % 0x400, qs: std::array::from_fn(|i| (if i < 8 { a >> (8 * i) } else { b >> (8 * (i - 8)) }) as u8) }
            })
            .collect();
        let w = d.q4_0_matrix(&blocks, rows).unwrap();
        let mut x = d.shared(4 * 64 * cols).unwrap();
        x.as_mut_slice::<f32>().iter_mut().for_each(|v| *v = (next() % 2000) as f32 / 1000.0 - 1.0);
        let mut out = d.shared(4 * 64 * rows.div_ceil(32) * 32).unwrap();
        // The new product must give today's bits (which are checked against numpy).
        for tokens in [1, 32, 35, 64] {
            d.hmx_gemm(&w, &x, &mut out, tokens, 6).unwrap();
            let n = tokens * rows.div_ceil(32) * 32;
            let want: Vec<u32> = out.as_mut_slice::<u32>()[..n].to_vec();
            for kernel in [0, 1] {
                out.as_mut_slice::<u32>()[..n].fill(0x7fc0_0000);
                d.hmx_direct(3, &w, &x, &mut out, tokens, 6, kernel).unwrap();
                let bad = out.as_mut_slice::<u32>()[..n].iter().zip(&want).filter(|(a, b)| a != b).count();
                assert!(bad == 0, "{name}, {tokens} tokens, kernel {kernel}: {bad} of {n} outputs differ");
            }
        }
        let mut line = String::new();
        for (i, (_, op, tokens, threads, kernel)) in cases.into_iter().enumerate() {
            let mut run =
                || if op == 9 { d.hmx_gemm(&w, &x, &mut out, tokens, threads) } else { d.hmx_direct(op, &w, &x, &mut out, tokens, threads, kernel) }.unwrap();
            run();
            let mut us: Vec<u64> = (0..9).map(|_| run()).collect();
            us.sort();
            total[i] += count * us[4] as f64;
            line += &format!(" {:>10}", us[4]);
        }
        println!("{name:>14}{line}");
    }
    println!("{:>14}{}", "model, ms", total.map(|t| format!(" {:>10.1}", t / 1e3)).concat());
}
