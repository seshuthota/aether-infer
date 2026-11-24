//! P6's two read questions, measured on the GPU's own buffers: how long the
//! KV cache's handover copy takes, and how fast the CPU reads a weight
//! buffer the GPU wrote, in the memory type the engine uses today
//! (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT) against the HOST_CACHED
//! type, with ordinary heap memory as the reference.
//!
//!   p6_host_read [MB=256] [cores=2-7]
//!
//! Per memory type, the median of 7 runs of:
//! - `handover`: one thread copies 42 MiB (Gemma 4 E2B's KV at 2048
//!   tokens) out of the buffer into a heap Vec;
//! - `stream`: the cores read their contiguous share of MB with 8 NEON
//!   accumulators (`membench::read_sum`), decode's access pattern on the
//!   CPU's own row-major weights;
//! - `T-layout`: the same bytes read the way a CPU GEMV over `MatQ4_0T`
//!   would (rows 1536: each 32-value piece is 4 planes of `rows4` words; a
//!   thread owns 256 rows and reads its 1 KiB of every plane in turn).
//!
//! The buffers are filled by the GPU (a copy from a CPU-written buffer),
//! so the CPU reads lines the GPU wrote last, as it would after a prompt.

use aether::kernels::vulkan::{Gpu, Kernel};
use aether::membench::read_sum;
use aether::pool::ThreadPool;
use ash::vk::MemoryPropertyFlags as M;
use std::hint::black_box;
use std::time::Instant;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The median seconds of 7 runs of `f`, after one untimed.
fn time(mut f: impl FnMut()) -> f64 {
    f();
    median(
        (0..7)
            .map(|_| {
                let t = Instant::now();
                f();
                t.elapsed().as_secs_f64()
            })
            .collect(),
    )
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mb: usize = args.next().map_or(256, |v| v.parse().unwrap());
    let cores: Vec<usize> = args
        .next()
        .and_then(|a| a.strip_prefix("cores=").map(str::to_string))
        .map(|r| {
            let (a, b) = r.split_once('-').unwrap();
            (a.parse().unwrap()..=b.parse().unwrap()).collect()
        })
        .unwrap_or_else(|| (2..=7).collect());
    let pool = ThreadPool::new(&cores).unwrap();
    let threads = pool.threads();
    let bytes = mb << 20;
    let n = bytes / 4;
    let handover = 42 << 20;
    let rows4 = 1536;
    let slice = rows4 / threads;
    let planes = n / rows4;
    let gpu = Gpu::new().unwrap();
    let (_, copy_spv) = aether::kernels::vulkan::bandwidth_spirv();
    let copy = Kernel::new(&gpu, copy_spv, 2, 4).unwrap();
    let mut src = gpu.buffer(bytes).unwrap();
    for (i, v) in src.as_mut_slice::<f32>().iter_mut().enumerate() {
        *v = (i % 1000) as f32 * 1e-3;
    }
    println!("# {} | {mb} MiB, {threads} threads on cores {cores:?}, handover 42 MiB, T-layout {slice} rows a thread of {rows4}", gpu.info.name);
    println!("{:10} {:>5} | {:>18} | {:>14} | {:>14}", "memory", "type", "handover ms (GB/s)", "stream GB/s", "T-layout GB/s");
    let kinds =
        [("coherent", M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT), ("cached", M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED)];
    let mut dst = vec![0f32; handover / 4];
    for (name, flags) in kinds {
        let buf = match gpu.buffer_with(bytes, flags) {
            Ok(b) => b,
            Err(e) => {
                println!("{name:10} no such memory type: {e}");
                continue;
            }
        };
        // The GPU writes the buffer last.
        let gt = gpu.run(&copy, &[&src, &buf], &((n / 4) as u32).to_le_bytes(), [1024, 1, 1], 1).unwrap();
        assert!(buf.as_slice::<f32>()[n - 1] == src.as_slice::<f32>()[n - 1], "the GPU's copy did not land");
        let data = buf.as_slice::<f32>();
        let h = time(|| {
            dst.copy_from_slice(&data[..handover / 4]);
            black_box(&dst);
        });
        let s = time(|| {
            pool.run(&|i, nt| {
                let share = n / nt;
                black_box(read_sum(&data[i * share..(i + 1) * share]));
            })
        });
        let t = time(|| {
            pool.run(&|i, _| {
                let mut acc = 0f32;
                for p in 0..planes {
                    let at = p * rows4 + i * slice;
                    acc += read_sum(&data[at..at + slice]);
                }
                black_box(acc);
            })
        });
        let gb = |b: usize, s: f64| b as f64 / s / 1e9;
        println!(
            "{name:10} {:>5} | {:8.2} ({:5.1})    | {:14.1} | {:14.1}   (GPU fill {:.1} GB/s)",
            buf.mem_type,
            h * 1e3,
            gb(handover, h),
            gb(bytes, s),
            gb(planes * rows4 * 4, t),
            gb(2 * bytes, gt)
        );
    }
    // Heap memory, the CPU's own weights' kind, as the reference.
    let heap: Vec<f32> = src.as_slice::<f32>().to_vec();
    let h = time(|| {
        dst.copy_from_slice(&heap[..handover / 4]);
        black_box(&dst);
    });
    let s = time(|| {
        pool.run(&|i, nt| {
            let share = n / nt;
            black_box(read_sum(&heap[i * share..(i + 1) * share]));
        })
    });
    let t = time(|| {
        pool.run(&|i, _| {
            let mut acc = 0f32;
            for p in 0..planes {
                let at = p * rows4 + i * slice;
                acc += read_sum(&heap[at..at + slice]);
            }
            black_box(acc);
        })
    });
    let gb = |b: usize, s: f64| b as f64 / s / 1e9;
    println!("{:10} {:>5} | {:8.2} ({:5.1})    | {:14.1} | {:14.1}", "heap", "-", h * 1e3, gb(handover, h), gb(bytes, s), gb(planes * rows4 * 4, t));
}
