//! LFM3-VL's vision encoder with its matrix products on the Hexagon DSP's
//! matrix unit (HMX, `dsp/hmx.c`'s `hmx_product`): the blocks' matrices
//! repacked once into one shared buffer, the activations in another, and
//! each product a call on them; for large images the attention's two
//! products too ([`Attention`]). The norms, the rotary embedding, the
//! softmax and the 3 × 3 convolution stay on the CPU, as do the patch
//! embedding and the merger. The products are about two thirds of the
//! CPU's encoder (1.0–1.3 s of 1.5–1.9 s for a 1024-patch image on the
//! phone, 2026-11-26).

use std::collections::HashMap;

use super::{Attend, Lfm3Tower};
use crate::image::Patches;
use crate::kernels::hexagon::{Dsp, DspFormat, Shared, repack_qx};
// The NEON softmax and quantizer on the phone (the scalar softmax took
// 11–15 ms of a layer's attention there, NEON 3–4); the portable ones on a
// host build with the DSP (the simulator's tests).
#[cfg(target_arch = "aarch64")]
use crate::kernels::neon::softmax;
#[cfg(target_arch = "aarch64")]
use crate::kernels::neon_quant::quantize_q8_0;
#[cfg(not(target_arch = "aarch64"))]
use crate::kernels::softmax;
use crate::model::vision::{Tower, Vision};
use crate::pool::{ThreadPool, par_chunks_mut};
use crate::quant::BlockQ8_0;
#[cfg(not(target_arch = "aarch64"))]
use crate::quant::quantize_q8_0;
use crate::weight::{Store, Weight};

/// DSP threads for the products (one drives HMX, the rest dequantize).
const THREADS: u32 = 6;

/// Images of at least this many patches take their attention on HMX
/// ([`Attention`]); smaller ones on the CPU. On the phone (2026-11-27) HMX
/// attention took a 1024-patch image from 536–552 ms to 438–452, left 512
/// patches even (197–200 against 198) and made 256 slower (123 against
/// 104): the per-head work around the products does not shrink with n².
const HMX_ATTENTION_FROM: usize = 768;

pub(crate) struct VisionDsp {
    weights: Shared,
    /// Each matrix by its address: byte offset, format, rows, blocks a row.
    at: HashMap<usize, (usize, DspFormat, usize, usize)>,
    /// The activations, grown to the largest image seen.
    scratch: Option<Shared>,
    /// The attention's operands (see [`Attention`]), grown likewise.
    attn: Option<Shared>,
    /// Attention on HMX for images of [`HMX_ATTENTION_FROM`] patches or
    /// more (else on the CPU): on by default, off for A/B.
    pub(crate) hmx_attention: bool,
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
        Ok(VisionDsp { weights, at, scratch: None, attn: None, hmx_attention: true })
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
        let lay = Attention::new(t, p.pos.len());
        if self.attn.as_ref().is_none_or(|s| s.as_slice::<u8>().len() < lay.bytes) {
            self.attn = None;
            self.attn = Some(dsp.shared(lay.bytes)?);
        }
        let attn = self.attn.as_mut().expect("made above");
        let mut attend = lay.attend(dsp, attn, pool);
        let (weights, at, hmx_attention) = (&self.weights, &self.at, self.hmx_attention);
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
        let mut run = |x: &mut [f32], tap: &mut dyn FnMut(&str, &[f32])| {
            t.run_with(x, p, pool, tap, slab, &mut product, if hmx_attention && p.pos.len() >= HMX_ATTENTION_FROM { Some(&mut *attend) } else { None })
        };
        v.encode_with(p, pool, tap, Some(&mut run))
    }
}

/// The tower's attention on HMX, one key-value head at a time, for its
/// `group` query heads together (`group · n` rows):
///
/// 1. S = Q Kᵀ: Q's rows (scaled by 1/√hs, exact for hs = 64) as the
///    activations, K (`n32` rows, Q8_0) as the weights;
/// 2. P = softmax(S) on the CPU, in place, the padding columns zero;
/// 3. Oᵀ = Vᵀ Pᵀ: P (Q8_0) as the weights and Vᵀ's `hs` rows as the
///    activations. The other way round (P as the activations) streamed P's
///    f32 rows through one DSP thread and took twice S's time; as weights
///    P is a quarter of the bytes, dequantized by every thread.
///
/// Byte offsets into one shared buffer: K, P's weights, Q, S, Vᵀ, Oᵀ.
struct Attention {
    heads: usize,
    kv_heads: usize,
    hs: usize,
    n: usize,
    n32: usize,
    k: usize,
    pw: usize,
    q: usize,
    s: usize,
    vt: usize,
    ot: usize,
    bytes: usize,
}

impl Attention {
    fn new(t: &Lfm3Tower, n: usize) -> Attention {
        let (heads, kv_heads, hs) = (t.heads(), t.kv_heads(), t.head_size());
        let (group, n32) = (heads / kv_heads, n.div_ceil(32) * 32);
        let rows32 = (group * n).div_ceil(32) * 32;
        let a = |b: usize| b.div_ceil(128) * 128;
        let k = 0;
        let pw = k + a(DspFormat::Q8_0.bytes(n32, hs / 32));
        let q = pw + a(DspFormat::Q8_0.bytes(group * n, n32 / 32));
        let s = q + a(4 * group * n * hs);
        let vt = s + a(4 * group * n * n32);
        let ot = vt + a(4 * hs * n32);
        let bytes = ot + a(4 * hs * rows32);
        Attention { heads, kv_heads, hs, n, n32, k, pw, q, s, vt, ot, bytes }
    }

    fn attend<'a>(self, dsp: &'a Dsp, buf: &'a mut Shared, pool: Option<&'a ThreadPool>) -> Box<Attend<'a>> {
        let Attention { heads, kv_heads, hs, n, n32, k, pw, q, s, vt, ot, .. } = self;
        let (group, dim, kvd) = (heads / kv_heads, heads * hs, kv_heads * hs);
        let (rows, stride) = (group * n, (group * n).div_ceil(32) * 32);
        let mut kf = vec![0f32; n32 * hs];
        let mut kb = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; n32 * hs / 32];
        let mut pb = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; rows * n32 / 32];
        let scale = 1.0 / (hs as f32).sqrt();
        Box::new(move |att: &mut [f32], qs: &[f32], ks: &[f32], vs: &[f32], m: usize| {
            assert_eq!(m, n, "the attention laid out for {n} rows");
            for kv in 0..kv_heads {
                par_chunks_mut(pool, &mut kf[..n * hs], hs, &|j, row| row.copy_from_slice(&ks[j * kvd + kv * hs..][..hs]));
                quantize_q8_0(&kf, &mut kb);
                let kw = Weight::Q8_0(Store::Owned(std::mem::take(&mut kb)));
                repack_qx(&kw, n32, &mut buf.as_mut_slice::<u8>()[k..]);
                if let Weight::Q8_0(Store::Owned(b)) = kw {
                    kb = b;
                }
                {
                    let f = buf.as_mut_slice::<f32>();
                    par_chunks_mut(pool, &mut f[q / 4..][..rows * hs], hs, &|r, row| {
                        let (g, i) = (r / n, r % n);
                        for (o, v) in row.iter_mut().zip(&qs[i * dim + (kv * group + g) * hs..][..hs]) {
                            *o = v * scale;
                        }
                    });
                    par_chunks_mut(pool, &mut f[vt / 4..][..hs * n32], n32, &|c, row| {
                        for (j, v) in row[..n].iter_mut().enumerate() {
                            *v = vs[j * kvd + kv * hs + c];
                        }
                    });
                }
                dsp.hmx_product_with(buf, k, DspFormat::Q8_0, n32, hs / 32, buf, q, buf, s, rows, THREADS, true)?;
                {
                    let f = buf.as_mut_slice::<f32>();
                    let sm = &mut f[s / 4..][..rows * n32];
                    par_chunks_mut(pool, sm, n32, &|_, row| {
                        let (live, pad) = row.split_at_mut(n);
                        softmax(live);
                        pad.fill(0.0);
                    });
                    let sm = &*sm;
                    par_chunks_mut(pool, &mut pb, n32 / 32, &|r, blocks| quantize_q8_0(&sm[r * n32..(r + 1) * n32], blocks));
                }
                let pq = Weight::Q8_0(Store::Owned(std::mem::take(&mut pb)));
                repack_qx(&pq, rows, &mut buf.as_mut_slice::<u8>()[pw..]);
                if let Weight::Q8_0(Store::Owned(b)) = pq {
                    pb = b;
                }
                dsp.hmx_product_with(buf, pw, DspFormat::Q8_0, rows, n32 / 32, buf, vt, buf, ot, hs, THREADS, true)?;
                let om = &buf.as_slice::<f32>()[ot / 4..][..hs * stride];
                par_chunks_mut(pool, att, dim, &|i, row| {
                    for g in 0..group {
                        let hd = kv * group + g;
                        for (c, o) in row[hd * hs..(hd + 1) * hs].iter_mut().enumerate() {
                            *o = om[c * stride + g * n + i];
                        }
                    }
                });
            }
            Ok(())
        })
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
            vd.hmx_attention = false;
            let cpu_att = vd.encode(&dsp, &v, &p, Some(&pool)).unwrap();
            let t4 = std::time::Instant::now();
            vd.hmx_attention = true;
            let _ = vd.encode(&dsp, &v, &p, Some(&pool)).unwrap();
            let t5 = std::time::Instant::now();
            let want = get(&st, &format!("img{i}.proj"));
            let (dsp_rms, cpu_rms) = (rms_rel(&ours, &want), rms_rel(&cpu, &want));
            let worst = taps.iter().fold(0f32, |m, (_, e)| m.max(*e));
            println!(
                "image {i}: {} patches; against transformers: DSP worst block {worst:.2e}, projector RMS {dsp_rms:.2e}; CPU projector RMS {cpu_rms:.2e}; CPU {:.0} ms, DSP {:.0} ms (traced), {:.0} ms, {:.0} ms; with the CPU's attention {:.0} ms, its RMS {:.2e}",
                p.pos.len(),
                (t1 - t0).as_secs_f64() * 1e3,
                (t2 - t1).as_secs_f64() * 1e3,
                (t3 - t2).as_secs_f64() * 1e3,
                (t5 - t4).as_secs_f64() * 1e3,
                (t4 - t3).as_secs_f64() * 1e3,
                rms_rel(&cpu_att, &want)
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
