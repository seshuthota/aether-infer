//! LFM3-VL's vision encoder with its matrix products on the Hexagon DSP's
//! matrix unit (HMX, `dsp/hmx.c`'s `hmx_product`): the blocks' matrices
//! repacked once into one shared buffer, the activations in another, and
//! each product a call on them; the norms, the rotary embedding, the
//! attention and the 3 × 3 convolution stay on the CPU, as do the patch
//! embedding and the merger. The products are about two thirds of the
//! CPU's encoder (1.0–1.3 s of 1.5–1.9 s for a 1024-patch image on the
//! phone, 2026-11-26).

use std::collections::HashMap;

use super::Lfm3Tower;
use crate::image::Patches;
use crate::kernels::hexagon::{Dsp, DspFormat, Shared, repack_qx};
use crate::model::vision::{Tower, Vision};
use crate::pool::ThreadPool;
use crate::weight::Weight;

/// DSP threads for the products (one drives HMX, the rest dequantize).
const THREADS: u32 = 6;

pub(crate) struct VisionDsp {
    weights: Shared,
    /// Each matrix by its address: byte offset, format, rows, blocks a row.
    at: HashMap<usize, (usize, DspFormat, usize, usize)>,
    /// The activations, grown to the largest image seen.
    scratch: Option<Shared>,
}

// SAFETY: as `DspSession`'s: the shared buffers are rpcmem memory mapped
// into the whole process, owned here and used through `&mut self`.
unsafe impl Send for VisionDsp {}

impl VisionDsp {
    /// The tower's matrices into the DSP's layout. Every one must be in a
    /// format HMX takes (an F16 or F32 mmproj is refused).
    pub(crate) fn new(dsp: &Dsp, v: &Vision) -> Result<VisionDsp, String> {
        let t = tower(v)?;
        let mut at = HashMap::new();
        let mut bytes = 0usize;
        let mut place = Vec::new();
        for (w, rows, cols) in t.matrices() {
            let fmt = DspFormat::of(w)
                .filter(|f| DspFormat::on_hmx(*f as u32))
                .ok_or_else(|| format!("the vision encoder's {} matrices do not run on HMX", w.format_name()))?;
            if !cols.is_multiple_of(32) {
                return Err(format!("a matrix of {cols} columns"));
            }
            let nb = cols / 32;
            at.insert(w as *const Weight as usize, (bytes, fmt, rows, nb));
            place.push((bytes, w, rows));
            bytes += fmt.bytes(rows, nb).div_ceil(128) * 128;
        }
        let mut weights = dsp.shared(bytes)?;
        let out = weights.as_mut_slice::<u8>();
        for (off, w, rows) in place {
            repack_qx(w, rows, &mut out[off..]);
        }
        Ok(VisionDsp { weights, at, scratch: None })
    }

    /// One image's LM embeddings, as [`Vision::encode`].
    pub(crate) fn encode(&mut self, dsp: &Dsp, v: &Vision, p: &Patches, pool: Option<&ThreadPool>) -> Result<Vec<f32>, String> {
        self.encode_traced(dsp, v, p, pool, &mut |_, _| {})
    }

    pub(crate) fn encode_traced(
        &mut self,
        dsp: &Dsp,
        v: &Vision,
        p: &Patches,
        pool: Option<&ThreadPool>,
        tap: &mut dyn FnMut(&str, &[f32]),
    ) -> Result<Vec<f32>, String> {
        let t = tower(v)?;
        let len = t.scratch_len(p.pos.len());
        if self.scratch.as_ref().is_none_or(|s| s.as_slice::<f32>().len() < len) {
            self.scratch = None;
            self.scratch = Some(dsp.shared(4 * len)?);
        }
        let scratch = self.scratch.as_mut().expect("made above");
        let base = scratch.as_mut_slice::<f32>().as_mut_ptr();
        // SAFETY: the buffer's memory (rpcmem, not owned by the `Shared`
        // value) as floats; `Shared` itself is only read below for its fd
        // and length, and nothing else touches the memory during the run.
        let slab = unsafe { std::slice::from_raw_parts_mut(base, len) };
        let scratch = &*scratch;
        let (weights, at) = (&self.weights, &self.at);
        let offset = |q: *const f32| -> usize {
            let (a, b) = (q as usize, base as usize);
            assert!(a >= b && a < b + 4 * len, "an activation outside the shared buffer");
            a - b
        };
        let mut product = |out: &mut [f32], x: &[f32], w: &Weight, n: usize| -> Result<(), String> {
            let &(w_off, fmt, rows, nb) = at.get(&(w as *const Weight as usize)).ok_or("a matrix the DSP does not hold")?;
            assert!(x.len() >= n * nb * 32 && out.len() >= n * rows && rows.is_multiple_of(32));
            dsp.hmx_product(weights, w_off, fmt, rows, nb, scratch, offset(x.as_ptr()), scratch, offset(out.as_ptr()), n, THREADS)?;
            Ok(())
        };
        let mut run = |x: &mut [f32], tap: &mut dyn FnMut(&str, &[f32])| t.run_with(x, p, pool, tap, slab, &mut product);
        v.encode_with(p, pool, tap, Some(&mut run))
    }
}

fn tower(v: &Vision) -> Result<&Lfm3Tower, String> {
    match &v.tower {
        Tower::Lfm3(t) => Ok(t),
        _ => Err("the DSP's vision encoder runs LFM3-VL's tower only".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::safetensors::SafeTensors;
    use crate::image::{Image, patches};
    use crate::testutil::{golden, host_golden, max_errors, optional_golden, rms_rel};

    fn get(st: &SafeTensors, name: &str) -> Vec<f32> {
        let t = st.get(name).unwrap();
        let mut out = vec![0f32; t.numel()];
        t.to_f32(&mut out);
        out
    }

    /// M4: the encoder with its products on HMX (Q8_0 mmproj, fp16
    /// activations and weights in the products) against transformers' f32
    /// rows on the four reference images, beside the CPU encoder on the
    /// same file (whose products quantize the activations to 8 bits).
    /// Held to the CPU's RMS error on the projector. Phone only (the mmproj
    /// is `testdata/lfm3-vl/mmproj-LFM3-VL-2B-Q8_0.gguf` there, a link to
    /// hostdata's on the PC).
    #[test]
    fn lfm3_vl_vision_dsp_matches_transformers() {
        let Some(refp) = golden("lfm3-vl/ref.safetensors") else { return };
        let Some(mm) = optional_golden("lfm3-vl/mmproj-LFM3-VL-2B-Q8_0.gguf").or_else(|| host_golden("lfm3-vl/gguf/mmproj-LFM3-VL-2B-Q8_0.gguf")) else {
            return;
        };
        let dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
        let dsp = match Dsp::open(&dir) {
            Ok(d) => d,
            Err(e) => {
                assert!(!cfg!(target_os = "android"), "{e}");
                return;
            }
        };
        let v = Vision::load(&mm, 256).unwrap();
        let t0 = std::time::Instant::now();
        let mut vd = VisionDsp::new(&dsp, &v).unwrap();
        println!("made the DSP encoder in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        let st = SafeTensors::open(refp).unwrap();
        let cores: Vec<usize> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)).collect();
        let pool = ThreadPool::new(&cores).unwrap();
        for i in 0..4 {
            let t = st.get(&format!("img{i}.rgb")).unwrap();
            let img = Image::new(t.shape[1], t.shape[0], get(&st, &format!("img{i}.rgb")).iter().map(|&x| x as u8).collect()).unwrap();
            let p = patches(&img, &v.geometry).unwrap();
            let key = |name: &str| if name == "embed" { format!("img{i}.patch") } else { format!("img{i}.{name}") };
            let t0 = std::time::Instant::now();
            let cpu = v.encode(&p, Some(&pool));
            let t1 = std::time::Instant::now();
            let mut taps = Vec::new();
            let ours =
                vd.encode_traced(&dsp, &v, &p, Some(&pool), &mut |name, x| taps.push((name.to_string(), max_errors(x, &get(&st, &key(name))).1))).unwrap();
            let t2 = std::time::Instant::now();
            let ours2 = vd.encode(&dsp, &v, &p, Some(&pool)).unwrap();
            let t3 = std::time::Instant::now();
            let want = get(&st, &format!("img{i}.proj"));
            let (dsp_rms, cpu_rms) = (rms_rel(&ours, &want), rms_rel(&cpu, &want));
            let worst = taps.iter().fold(0f32, |m, (_, e)| m.max(*e));
            println!(
                "image {i}: {} patches; against transformers: DSP worst block {worst:.2e}, projector RMS {dsp_rms:.2e}; CPU projector RMS {cpu_rms:.2e}; CPU {:.0} ms, DSP {:.0} ms (traced), {:.0} ms",
                p.pos.len(),
                (t1 - t0).as_secs_f64() * 1e3,
                (t2 - t1).as_secs_f64() * 1e3,
                (t3 - t2).as_secs_f64() * 1e3
            );
            if i == 0 {
                println!("  DSP blocks: {}", taps.iter().map(|(n, e)| format!("{n} {e:.1e}")).collect::<Vec<_>>().join(", "));
            }
            assert_eq!(ours, ours2, "image {i}: two runs differ");
            assert_eq!(taps.len(), 15, "the embedding and 14 blocks");
            assert!(dsp_rms < 1.5 * cpu_rms.max(1e-2), "image {i}: DSP projector RMS error {dsp_rms:.2e} against the CPU's {cpu_rms:.2e}");
        }
    }
}
