//! The GPU products of Gemma 4 E2B in every variant the engine can pick
//! from, at the model's own shapes: the numbers that set
//! `Gpu::qx_gemv_t_split` (decode) and the prompt's int8 product
//! (`GemmaGpu`'s `gemm-stream` / `gemm-tile16`). Plan:
//! plans/gemma4-perf-unlock.md, G4, G6 and G7.
//!
//!   cargo run --release --target aarch64-linux-android --features vulkan --example vk_gemma_tune -- [TOKENS]
//!
//! GPU timestamps around back-to-back dispatches on synthetic weights (a
//! kernel's time does not depend on the codes), after a warm-up. Each pass
//! goes through all the variants of a shape, five passes forward and
//! backward in turn, and the median is printed, so a clock that drifts
//! touches them alike. `*` marks what the engine uses by default.

use aether::aligned::AlignedBuf;
use aether::kernels::vulkan::{Buffer, Gpu, Kernel, MatQ4_0T, MatQT};
use aether::weight::{Format, Weight};

/// One variant of a shape: its label, kernel, pushes and workgroups.
struct Variant {
    name: String,
    kernel: Kernel,
    push: Vec<u8>,
    groups: [u32; 3],
}

/// The median seconds a dispatch of each variant.
fn time(gpu: &Gpu, vs: &[Variant], bufs: &[&Buffer; 4]) -> Vec<f64> {
    let run = |v: &Variant, reps: u32| gpu.run(&v.kernel, bufs, &v.push, v.groups, reps).unwrap_or_else(|e| panic!("{}: {e}", v.name));
    // About 4 ms a measurement.
    let reps: Vec<u32> = vs.iter().map(|v| ((4e-3 / run(v, 4)) as u32).clamp(1, 200)).collect();
    let mut t = vec![Vec::new(); vs.len()];
    for pass in 0..6 {
        for i in 0..vs.len() {
            let i = if pass % 2 == 0 { i } else { vs.len() - 1 - i };
            let s = run(&vs[i], reps[i]) / f64::from(reps[i]);
            if pass > 0 {
                t[i].push(s);
            }
        }
    }
    t.iter_mut()
        .map(|t| {
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        })
        .collect()
}

fn weights(rows: usize, cols: usize, f: Format) -> Weight {
    let mut w = AlignedBuf::zeros(rows * cols);
    for (i, v) in w.iter_mut().enumerate() {
        *v = ((i * 7 % 13) as f32 - 6.0) * 0.01;
    }
    Weight::from(w).convert(cols, f)
}

fn main() {
    let t: usize = std::env::args().nth(1).map_or(256, |v| v.parse().unwrap());
    let gpu = Gpu::new().unwrap_or_else(|e| panic!("{e}"));
    let quant = gpu.quant_xp_kernel(false).unwrap();
    println!("# {}", gpu.info.name);
    // x quantized once for `tokens` rows: what every product here reads.
    let acts = |cols: usize, tokens: usize| {
        let mut x = gpu.buffer(tokens * cols * 4).unwrap();
        for (j, v) in x.as_mut_slice::<f32>().iter_mut().enumerate() {
            *v = ((j % 7) as f32 - 3.0) * 0.1;
        }
        let xp = gpu.buffer(Gpu::f16t_pad(tokens) * cols / 32 * 48).unwrap();
        gpu.quant_x(&quant, &x, cols / 32, tokens, &xp, 1).unwrap();
        xp
    };

    println!("decode,format,matrix,rows,cols,wg,ks,us,GB/s");
    let shapes = [
        (6144usize, 1536usize, "gate or up"),
        (1536, 6144, "down"),
        (2048, 1536, "q sliding"),
        (4096, 1536, "q full"),
        (1536, 2048, "o sliding"),
        (256, 1536, "k or v"),
    ];
    for (f, fname) in [(Format::Q4_0, "Q4_0"), (Format::Q4_K_M, "Q4_K"), (Format::Q5_0, "Q5_0")] {
        for (rows, cols, what) in shapes {
            let m = MatQT::new_paired(&gpu, &weights(rows, cols, f), rows).unwrap();
            let (xp, out) = (acts(cols, 1), gpu.buffer(rows * 4).unwrap());
            let used = Gpu::qx_gemv_t_split(rows);
            let mut splits = vec![used];
            for split in [(64, 1), (32, 2), (32, 4), (16, 4), (16, 8), (32, 8), (16, 16), (8, 16)] {
                // No fewer than one whole group of rows, no split already in.
                if !splits.contains(&split) && 4 * split.0 as usize <= rows {
                    splits.push(split);
                }
            }
            let vs: Vec<Variant> = splits
                .iter()
                .map(|&split| {
                    let (push, groups) = Gpu::qx_gemv_t_dispatch(rows, cols / 32, split.0);
                    Variant { name: format!("{},{}", split.0, split.1), kernel: gpu.qx_gemv_t_q8_kernel(m.ty, split).unwrap(), push, groups }
                })
                .collect();
            let bytes = (m.q.size + m.s.size) as f64;
            for (i, (v, s)) in vs.iter().zip(time(&gpu, &vs, &[&m.q, &m.s, &xp, &out])).enumerate() {
                println!("decode,{fname},{what},{rows},{cols},{}{},{:.1},{:.1}", v.name, if i == 0 { "*" } else { "" }, s * 1e6, bytes / s / 1e9);
            }
        }
    }

    println!("prompt,tokens,matrix,rows,cols,variant,ms,GFLOP/s");
    for (rows, cols, what) in [(12288usize, 1536usize, "gate + up"), (1536, 6144, "down"), (2048, 1536, "q"), (1536, 2048, "o")] {
        let w = weights(rows, cols, Format::Q4_0);
        let Weight::Q4_0(blocks) = &w else { unreachable!() };
        let m = MatQ4_0T::new(&gpu, blocks, rows).unwrap();
        // 16 tokens a thread write whole tiles: room for the padded rows.
        let (xp, out) = (acts(cols, t.div_ceil(16) * 16), gpu.buffer(t.div_ceil(16) * 16 * rows * 4).unwrap());
        let push: Vec<u8> = [rows as u32, (cols / 32) as u32, t as u32, Gpu::f16t_pad(t) as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let v = |name: &str, kernel: Kernel, nt: usize| Variant { name: name.into(), kernel, push: push.clone(), groups: Gpu::gemm_q8_groups(rows, t, nt) };
        let vs = [
            v("default*", gpu.q4_0_gemm_q8_kernel(false).unwrap(), 8),
            v("tile8", gpu.q4_0_gemm_q8_t_kernel(false, 8).unwrap(), 8),
            v("stream", gpu.q4_0_gemm_q8_t_kernel(true, 8).unwrap(), 8),
            v("tile16", gpu.q4_0_gemm_q8_t_kernel(false, 16).unwrap(), 16),
            v("stream+tile16", gpu.q4_0_gemm_q8_t_kernel(true, 16).unwrap(), 16),
        ];
        let flops = 2.0 * (rows * cols * t) as f64;
        for (v, s) in vs.iter().zip(time(&gpu, &vs, &[&m.q, &m.d, &xp, &out])) {
            println!("prompt,{t},{what},{rows},{cols},{},{:.3},{:.0}", v.name, s * 1e3, flops / s / 1e9);
        }
    }
}
