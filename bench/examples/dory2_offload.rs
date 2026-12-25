//! Dory2's prompt products on the GPU or the DSP (plans/dory2.md): each
//! distinct matrix of the file (shape and format) timed on real weights,
//! then summed over the products a prompt of 1, 2 or 4 loops runs. The
//! device's own time, and the wall time of the call from the CPU.
//!
//!   dory2_offload MODEL.gguf gpu|dsp|dspx4 [TOKENS ...]
//!
//! `dspx4` has the DSP read the CPU's own blocks of four rows instead of its
//! layout. `dsp` also maps shared buffers up to the weights' size, to see whether
//! they fit the DSP's address space.

use aether::model::transformer::dory2::{Body, Down};
use aether::weight::Weight;
#[cfg(any(feature = "vulkan", feature = "hexagon"))]
use std::time::Instant;

struct Product<'a> {
    name: &'static str,
    w: &'a Weight,
    rows: usize,
    cols: usize,
    /// How many of them the input and output blocks run, and one loop.
    once: usize,
    looped: usize,
}

#[cfg(any(feature = "vulkan", feature = "hexagon"))]
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Counts one more use of `w` (`cols` wide, of layer `l`).
fn add<'a>(all: &mut Vec<Product<'a>>, name: &'static str, w: &'a Weight, cols: usize, l: usize) {
    let rows = match w {
        Weight::Q4_K(b) => b.len() * 256 / cols,
        Weight::Q6_K(b) => b.len() * 256 / cols,
        _ => panic!("{name}: {}", w.format_name()),
    };
    let same = all.iter().position(|p| (p.name, p.rows, p.cols, p.w.format_name()) == (name, rows, cols, w.format_name()));
    let i = same.unwrap_or_else(|| {
        all.push(Product { name, w, rows, cols, once: 0, looped: 0 });
        all.len() - 1
    });
    if (14..38).contains(&l) { all[i].looped += 1 } else { all[i].once += 1 }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let tokens: Vec<usize> = args[3..].iter().map(|a| a.parse().unwrap()).collect();
    let (c, w, _g) = aether::model::gguf::load_loops(&args[1], 512, Some(1)).unwrap();
    let m = w.looped.as_ref().expect("a dory2 GGUF");
    let mut all: Vec<Product> = Vec::new();
    for (l, layer) in m.layers.iter().enumerate() {
        match &layer.body {
            Body::Attention(a) => {
                add(&mut all, "attn q", &a.wq, c.dim, l);
                add(&mut all, "attn k", a.wk.as_ref().unwrap(), c.dim, l);
                add(&mut all, "attn v", a.wv.as_ref().unwrap(), c.dim, l);
                add(&mut all, "attn out", &a.wo, c.n_heads * c.head_dim, l);
            }
            Body::Gdp(p) => {
                for (name, w) in [("gdp q", &p.q), ("gdp k", &p.k), ("gdp v", &p.v), ("gdp z", &p.z), ("gdp a", &p.a), ("gdp b", &p.b)] {
                    add(&mut all, name, w, c.dim, l);
                }
                add(&mut all, "gdp out", &p.out, c.delta.value_dim(), l);
            }
            Body::Mlp { up, down } => {
                add(&mut all, "up", up, c.dim, l);
                let Down::Rows(d) = down else { unreachable!() };
                add(&mut all, "down", d, c.hidden_dim, l);
            }
        }
        if let Some((b, a)) = &layer.adapter {
            add(&mut all, "adapter B", b, c.dim, l);
            add(&mut all, "adapter A", a, 256, l);
        }
    }
    // Not counted: the state update's 3072 x 3072, one a loop, and the classifier.
    let gmac = |k: usize| all.iter().map(|p| ((p.once + k * p.looped) * p.rows * p.cols) as f64).sum::<f64>() / 1e9;
    println!("{} distinct products; GMAC a token at 1, 2, 4 loops: {:.2} {:.2} {:.2}", all.len(), gmac(1), gmac(2), gmac(4));
    run(&args[2], &all, &tokens);
}

#[allow(unused_variables)]
fn run(device: &str, all: &[Product], tokens: &[usize]) {
    #[allow(unused_mut, clippy::type_complexity)]
    let mut time: Option<Box<dyn FnMut(&Product, usize) -> (f64, f64)>> = None;
    #[cfg(feature = "vulkan")]
    if device == "gpu" {
        use aether::kernels::vulkan::{Gpu, MatQT};
        let gpu: &'static Gpu = Box::leak(Box::new(Gpu::new().unwrap()));
        println!("{}, int8 products", gpu.info.name);
        let q = gpu.quant_xp_kernel(false).unwrap();
        time = Some(Box::new(move |p, t| {
            let m = MatQT::new_paired(gpu, p.w, p.rows).unwrap();
            let k = gpu.qx_gemm_q8_kernel(m.ty, false).unwrap();
            let npad = Gpu::f16t_pad(t);
            let mut x = gpu.buffer(4 * t * p.cols).unwrap();
            x.as_mut_slice::<f32>().iter_mut().enumerate().for_each(|(i, v)| *v = ((i * 7919 % 2001) as f32 - 1000.0) / 1000.0);
            let xq = gpu.buffer(npad * m.nb * 48).unwrap();
            let out = gpu.buffer(4 * t * p.rows).unwrap();
            let (qb, mb) = (q.bind(gpu, &[&x, &xq]).unwrap(), k.bind(gpu, &[&m.q, &m.s, &xq, &out]).unwrap());
            let cmds = gpu
                .record_timed(|r| {
                    Gpu::record_quant_x(r, &qb, p.cols, t);
                    r.barrier();
                    Gpu::record_qx_gemm_h(r, &mb, &m, t, 0);
                    r.barrier();
                    r.stamp();
                })
                .unwrap();
            let runs: Vec<(f64, f64)> = (0..9)
                .map(|_| {
                    let t0 = Instant::now();
                    gpu.submit(&cmds, true).unwrap();
                    let wall = t0.elapsed().as_secs_f64();
                    let s = gpu.stamps(&cmds).unwrap();
                    (s[s.len() - 1] - s[0], wall)
                })
                .collect();
            (median(runs[2..].iter().map(|r| r.0).collect()), median(runs[2..].iter().map(|r| r.1).collect()))
        }));
    }
    #[cfg(feature = "hexagon")]
    if device == "dsp" || device == "dspx4" {
        let blocks = device == "dspx4";
        use aether::kernels::hexagon::{Dsp, DspFormat, repack_qx};
        use aether::quant::{repack_q4_k, repack_q6_k};
        let dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
        let d: &'static Dsp = Box::leak(Box::new(Dsp::open(&dir).unwrap()));
        println!("Hexagon, HMX fp16 products{}", if blocks { ", the CPU's blocks" } else { "" });
        if !blocks {
            let mut held = Vec::new();
            for _ in 0..16 {
                match d.shared(256 << 20) {
                    Ok(b) => held.push(b),
                    Err(e) => {
                        println!("mapping stopped: {e}");
                        break;
                    }
                }
            }
            println!("mapped at once: {} MB", held.len() * 256);
        }
        time = Some(Box::new(move |p, t| {
            let nb = p.cols / 32;
            let x4 = blocks.then(|| match p.w {
                Weight::Q4_K(b) => Weight::Q4_Kx4(aether::weight::Store::Owned(repack_q4_k(b, p.rows))),
                Weight::Q6_K(b) => Weight::Q6_Kx4(aether::weight::Store::Owned(repack_q6_k(b, p.rows))),
                _ => unreachable!(),
            });
            let f = x4.as_ref().map_or_else(|| DspFormat::of(p.w), DspFormat::in_place).unwrap();
            let mut w = d.shared(f.bytes(p.rows, nb)).unwrap();
            match &x4 {
                Some(Weight::Q4_Kx4(b)) => w.as_mut_slice()[..b.len()].copy_from_slice(b),
                Some(Weight::Q6_Kx4(b)) => w.as_mut_slice()[..b.len()].copy_from_slice(b),
                _ => repack_qx(p.w, p.rows, w.as_mut_slice()),
            }
            d.sync(&w, w.len()).unwrap();
            let mut x = d.shared(4 * t * p.cols).unwrap();
            x.as_mut_slice::<f32>().iter_mut().enumerate().for_each(|(i, v)| *v = ((i * 7919 % 2001) as f32 - 1000.0) / 1000.0);
            let out = d.shared(4 * t * p.rows.div_ceil(32) * 32).unwrap();
            let runs: Vec<(f64, f64)> = (0..9)
                .map(|_| {
                    let t0 = Instant::now();
                    let us = d.hmx_product(&w, 0, f, p.rows, nb, &x, 0, &out, 0, t, 6).unwrap();
                    (us as f64 / 1e6, t0.elapsed().as_secs_f64())
                })
                .collect();
            (median(runs[2..].iter().map(|r| r.0).collect()), median(runs[2..].iter().map(|r| r.1).collect()))
        }));
    }
    let mut time = time.expect("gpu or dsp, in a build with it");
    for &t in tokens {
        println!("{t} tokens: product, rows x cols, format, runs once + a loop, ms on the device, ms from the CPU, GMAC/s");
        let mut sum = [[0f64; 2]; 3];
        for p in all {
            let (dev, wall) = time(p, t);
            println!(
                "  {:9} {:5} x {:5} {:5} {:2} + {:2} {:8.3} {:8.3} {:7.0}",
                p.name,
                p.rows,
                p.cols,
                p.w.format_name(),
                p.once,
                p.looped,
                dev * 1e3,
                wall * 1e3,
                (p.rows * p.cols * t) as f64 / dev / 1e9
            );
            for (s, k) in sum.iter_mut().zip([1, 2, 4]) {
                let n = (p.once + k * p.looped) as f64;
                s[0] += n * dev;
                s[1] += n * wall;
            }
        }
        for (s, k) in sum.iter().zip([1, 2, 4]) {
            println!(
                "  {k} loops, products only: device {:.0} ms = {:.0} tok/s; called one by one {:.0} ms = {:.0} tok/s",
                s[0] * 1e3,
                t as f64 / s[0],
                s[1] * 1e3,
                t as f64 / s[1]
            );
        }
    }
}
