//! What one pass of a few tokens costs on HMX over LFM3-1.7B's shapes,
//! products only, by weight format (plans/lfm3-dflash2.md, S1 and S2).
//! Zero weights; each shape's time is multiplied by how often it occurs.
//!
//!     cargo run --release --target aarch64-linux-android --features hexagon -p aether-bench --example dsp_direct

use aether::kernels::hexagon::{Dsp, DspFormat};

fn main() {
    let dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
    let d = Dsp::open(&dir).unwrap_or_else(|e| panic!("{e}"));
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
    let tokens = [1usize, 16, 32, 35, 64, 128];
    for fmt in [DspFormat::Q4_0, DspFormat::Q4_K, DspFormat::Q6_K, DspFormat::Q8_0, DspFormat::Q5_0] {
        let mut total = [0.0f64; 6];
        println!("{:>14}{}", format!("{fmt:?}, us"), tokens.map(|t| format!(" {:>7}", format!("{t}t"))).concat());
        for (name, rows, cols, count) in shapes {
            let nb = cols / 32;
            // Zero weights: the kernels' time does not depend on the values.
            let w = d.shared(fmt.bytes(rows, nb)).unwrap();
            let mut x = d.shared(4 * 128 * cols).unwrap();
            x.as_mut_slice::<f32>().fill(0.5);
            let out = d.shared(4 * 128 * rows.div_ceil(32) * 32).unwrap();
            let mut line = String::new();
            for (i, &n) in tokens.iter().enumerate() {
                let run = || d.hmx_product(&w, 0, fmt, rows, nb, &x, 0, &out, 0, n, 6).unwrap();
                run();
                let mut us: Vec<u64> = (0..7).map(|_| run()).collect();
                us.sort();
                total[i] += count * us[3] as f64;
                line += &format!(" {:>7}", us[3]);
            }
            println!("{name:>14}{line}");
        }
        println!("{:>14}{}", "model, ms", total.map(|t| format!(" {:>7.1}", t / 1e3)).concat());
    }
}
