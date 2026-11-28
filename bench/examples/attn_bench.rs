//! Decode attention at Supra2.5's shape (plans/supra.md, S7): one layer's
//! 10 heads of 64 (no grouping) over `n` cached positions, as decode's
//! flash-decoding runs them on one thread: items of (head, 64-position
//! chunk) through `attention_group_part`, then the merge. f32 and f16
//! caches; ns per head per position, against the arithmetic (per position
//! and head: 64 multiply-adds for the score, 64 for the value sum).
//!
//!   cargo run --release --target aarch64-linux-android -p aether-bench --example attn_bench -- --cores 7 --n 320

#[cfg(target_arch = "aarch64")]
mod imp {
    use aether::bench::bench;
    use aether::kernels::kv::{F16Row, KvRow};
    use aether::kernels::neon::{attention_group_part, merge_parts_with};
    use aether::sys::affinity;
    use std::hint::black_box;

    const HS: usize = 64;
    const HEADS: usize = 10;
    const CHUNK: usize = 64;

    /// One layer: every (head, chunk) item, then each head's merge.
    fn layer<R: KvRow>(n: usize, q: &[f32], keys: impl Fn(usize, usize) -> R, values: impl Fn(usize, usize) -> R, parts: &mut [f32], out: &mut [f32]) -> f32 {
        let (nc, per) = (n.div_ceil(CHUNK), HS + 2);
        let mut scores = [0.0f32; CHUNK];
        for h in 0..HEADS {
            for ch in 0..nc {
                let (t0, len) = (ch * CHUNK, CHUNK.min(n - ch * CHUNK));
                let part = &mut parts[(h * nc + ch) * per..(h * nc + ch + 1) * per];
                attention_group_part(part, &q[h * HS..(h + 1) * HS], HS, |t| keys(t0 + t, h), |t| values(t0 + t, h), len, &mut scores);
            }
            let parts = &parts[..];
            merge_parts_with(&mut out[h * HS..(h + 1) * HS], nc, |ch| {
                let p = &parts[(h * nc + ch) * per..(h * nc + ch + 1) * per];
                (&p[..HS], p[HS], p[HS + 1])
            });
        }
        out[0]
    }

    pub fn main() {
        let (mut cores, mut n) = (vec![7], 320);
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            match flag.as_str() {
                "--cores" => cores = affinity::parse_cpu_list(&it.next().expect("--cores LIST")).unwrap(),
                "--n" => n = it.next().expect("--n N").parse().unwrap(),
                other => panic!("unknown flag {other}"),
            }
        }
        affinity::pin_current_thread(&cores).unwrap();
        let kv = HEADS * HS;
        let mut st = 1u64;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        };
        let k32: Vec<f32> = (0..n * kv).map(|_| rnd()).collect();
        let v32: Vec<f32> = (0..n * kv).map(|_| rnd()).collect();
        let q: Vec<f32> = (0..kv).map(|_| rnd()).collect();
        let (mut k16, mut v16) = (vec![0u16; n * kv], vec![0u16; n * kv]);
        aether::kernels::kv::f32_to_f16(&mut k16, &k32);
        aether::kernels::kv::f32_to_f16(&mut v16, &v32);
        let mut parts = vec![0.0f32; HEADS * n.div_ceil(CHUNK) * (HS + 2)];
        let mut out = vec![0.0f32; kv];
        println!("decode attention, {HEADS} heads of {HS}, {n} positions, core {cores:?}");
        let report = |name: &str, s: aether::bench::Stats| {
            println!("  {name} warm: {:.1} us a layer, {:.2} ns per head-position (min {:.1} us)", s.median / 1e3, s.median / (HEADS * n) as f64, s.min / 1e3);
        };
        // Cold: 48 MB read between layers, as decode streams the other layers'
        // weights before it comes back to this one's cache.
        let evict: Vec<u64> = vec![1; 6 << 20];
        let cold = |name: &str, f: &mut dyn FnMut() -> f32| {
            let mut ts = Vec::new();
            for _ in 0..200 {
                black_box(evict.iter().fold(0u64, |a, &b| a.wrapping_add(b)));
                let t = std::time::Instant::now();
                black_box(f());
                ts.push(t.elapsed().as_nanos() as f64);
            }
            ts.sort_by(f64::total_cmp);
            println!("  {name} cold: {:.1} us a layer, {:.2} ns per head-position", ts[100] / 1e3, ts[100] / (HEADS * n) as f64);
        };
        let r = |t: usize, h: usize| t * kv + h * HS..t * kv + (h + 1) * HS;
        let s = bench(20, 400, || black_box(layer(n, &q, |t, h| &k32[r(t, h)], |t, h| &v32[r(t, h)], &mut parts, &mut out)));
        report("f32", s);
        cold("f32", &mut || layer(n, &q, |t, h| &k32[r(t, h)], |t, h| &v32[r(t, h)], &mut parts, &mut out));
        let s = bench(20, 400, || black_box(layer(n, &q, |t, h| F16Row(&k16[r(t, h)]), |t, h| F16Row(&v16[r(t, h)]), &mut parts, &mut out)));
        report("f16", s);
        cold("f16", &mut || layer(n, &q, |t, h| F16Row(&k16[r(t, h)]), |t, h| F16Row(&v16[r(t, h)]), &mut parts, &mut out));
    }
}

#[cfg(target_arch = "aarch64")]
fn main() {
    imp::main()
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    eprintln!("attn_bench measures the NEON kernels: run it on the phone (aarch64)");
}
