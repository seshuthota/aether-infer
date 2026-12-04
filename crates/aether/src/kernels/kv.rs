//! The KV cache's element formats as the attention kernels read them
//! (`plans/kv-cache.md`): a cached key or value row is f32 or f16, and the
//! kernels take it through [`KvRow`], which widens f16 to f32 as it loads.
//! Every f16 value is exact in f32, so an f16 row reads as the f32 row it
//! was rounded to; an f32 row loads exactly as before, bit for bit.
//!
//! The store is [`f32_to_f16`]: round to nearest, ties to even, as numpy's
//! `astype(float16)` and llama.cpp's f16 cache.
//!
//! A Q8_0 row ([`Q8Row`]) is llama.cpp's `-ctk q8_0` / `-ctv q8_0` cache:
//! blocks of 32 int8 with one f16 scale, stored by
//! [`crate::quant::quantize_q8_0`]. It loads as `q · d` in f32, which is
//! exact (8 bits times 11), so a Q8_0 row reads as the f32 row
//! [`crate::quant::dequantize_q8_0`] gives, bit for bit.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::quant::{BlockQ8_0, QK, f16_to_f32};

/// One key or value row of one K/V head, as the attention kernels read it.
pub trait KvRow: Copy {
    /// Elements in the row.
    fn len(self) -> usize;
    fn is_empty(self) -> bool {
        self.len() == 0
    }
    /// Element `i`, as f32.
    fn at(self, i: usize) -> f32;
    /// Elements `i..i + 4`, as f32.
    ///
    /// # Safety
    /// `i + 4 <= self.len()`.
    #[cfg(target_arch = "aarch64")]
    unsafe fn load4(self, i: usize) -> float32x4_t;
    /// Asks for the row's cache lines ahead of use (no effect on results).
    /// Decode reads each layer's cached rows back from DRAM, 128 or 256
    /// bytes of every K/V row: a stride the hardware prefetcher does not
    /// follow, so on the phone the attention kernels waited on memory about
    /// as long as they computed (plans/supra.md, S7).
    #[cfg(target_arch = "aarch64")]
    fn prefetch(self);
    /// Elements `i..i + 8`, as f32.
    ///
    /// # Safety
    /// `i + 8 <= self.len()`, and the CPU has AVX2 and F16C
    /// ([`super::x86::has_avx2`]).
    #[cfg(target_arch = "x86_64")]
    unsafe fn load8(self, i: usize) -> __m256;
}

impl KvRow for &[f32] {
    #[inline(always)]
    fn len(self) -> usize {
        <[f32]>::len(self)
    }
    #[inline(always)]
    fn at(self, i: usize) -> f32 {
        self[i]
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load4(self, i: usize) -> float32x4_t {
        // SAFETY: i + 4 <= len (the caller's contract).
        unsafe { vld1q_f32(self.as_ptr().add(i)) }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn prefetch(self) {
        prefetch_bytes(self.as_ptr().cast(), 4 * <[f32]>::len(self));
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load8(self, i: usize) -> __m256 {
        // SAFETY: i + 8 <= len and AVX is present (the caller's contract).
        unsafe { _mm256_loadu_ps(self.as_ptr().add(i)) }
    }
}

/// `prfm pldl1keep` on each 64-byte line of `len` bytes at `p`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn prefetch_bytes(p: *const u8, len: usize) {
    let mut o = 0;
    while o < len {
        // SAFETY: a prefetch is a hint: it never faults and changes no
        // architectural state, whatever the address.
        unsafe { std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p.wrapping_add(o), options(nostack, preserves_flags, readonly)) };
        o += 64;
    }
}

/// A row of f16 values (IEEE half, raw bits).
#[derive(Clone, Copy)]
pub struct F16Row<'a>(pub &'a [u16]);

impl KvRow for F16Row<'_> {
    #[inline(always)]
    fn len(self) -> usize {
        self.0.len()
    }
    #[inline(always)]
    fn at(self, i: usize) -> f32 {
        f16_to_f32(self.0[i])
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load4(self, i: usize) -> float32x4_t {
        let r: float32x4_t;
        // SAFETY: i + 4 <= len (the caller's contract); `fcvtl` is base
        // ARMv8 NEON and touches no memory.
        unsafe {
            let h = vld1_u16(self.0.as_ptr().add(i));
            std::arch::asm!("fcvtl {0:v}.4s, {1:v}.4h", out(vreg) r, in(vreg) h, options(pure, nomem, nostack));
        }
        r
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn prefetch(self) {
        prefetch_bytes(self.0.as_ptr().cast(), 2 * self.0.len());
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load8(self, i: usize) -> __m256 {
        // SAFETY: i + 8 <= len and F16C is present (the caller's contract).
        unsafe { cvt8(self.0.as_ptr().add(i)) }
    }
}

/// A row of Q8_0 blocks (32 elements each).
#[derive(Clone, Copy)]
pub struct Q8Row<'a>(pub &'a [BlockQ8_0]);

impl KvRow for Q8Row<'_> {
    #[inline(always)]
    fn len(self) -> usize {
        self.0.len() * QK
    }
    #[inline(always)]
    fn at(self, i: usize) -> f32 {
        let b = &self.0[i / QK];
        b.qs[i % QK] as f32 * f16_to_f32(b.d)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load4(self, i: usize) -> float32x4_t {
        // SAFETY: i + 4 <= len (the caller's contract), and the kernels
        // load at multiples of 4, so the 4 bytes lie in one block; the
        // scale's `fcvtl` is base ARMv8 NEON and touches no memory.
        unsafe {
            let b = self.0.get_unchecked(i / QK);
            let w = std::ptr::read_unaligned(b.qs.as_ptr().add(i % QK).cast::<u32>());
            let q = vmovl_s16(vget_low_s16(vmovl_s8(vreinterpret_s8_u32(vdup_n_u32(w)))));
            let d: float32x4_t;
            std::arch::asm!("fcvtl {0:v}.4s, {1:v}.4h", out(vreg) d, in(vreg) vdup_n_u16(b.d), options(pure, nomem, nostack));
            vmulq_f32(vcvtq_f32_s32(q), d)
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn prefetch(self) {
        prefetch_bytes(self.0.as_ptr().cast(), std::mem::size_of_val(self.0));
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load8(self, i: usize) -> __m256 {
        // SAFETY: i + 8 <= len and AVX2 is present (the caller's contract);
        // the kernels load at multiples of 8, so the 8 bytes lie in one block.
        unsafe { q8_load8(self.0.get_unchecked(i / QK), i % QK) }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn q8_load8(b: &BlockQ8_0, o: usize) -> __m256 {
    // SAFETY: o + 8 <= 32 (the caller's contract).
    unsafe {
        let q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(b.qs.as_ptr().add(o).cast())));
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(b.d as i32)));
        _mm256_mul_ps(q, _mm256_set1_ps(d))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn cvt8(p: *const u16) -> __m256 {
    // SAFETY: p holds 8 halves (the caller's contract).
    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(p.cast())) }
}

/// f32 → f16 bits for a row: round to nearest, ties to even; out of range
/// to ±infinity. NEON `fcvtn` on the phone, F16C on x86, else
/// [`crate::quant::f32_to_f16`], which is the same rounding.
pub fn f32_to_f16(dst: &mut [u16], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    let done = {
        let n4 = src.len() / 4 * 4;
        for (d, s) in dst[..n4].as_chunks_mut::<4>().0.iter_mut().zip(src[..n4].as_chunks::<4>().0) {
            // SAFETY: four floats in, four halves out; `fcvtn` is base ARMv8
            // NEON and rounds as FPCR says (nearest-even, Rust's default).
            unsafe {
                let r: uint16x4_t;
                std::arch::asm!("fcvtn {0:v}.4h, {1:v}.4s", out(vreg) r, in(vreg) vld1q_f32(s.as_ptr()), options(pure, nomem, nostack));
                vst1_u16(d.as_mut_ptr(), r);
            }
        }
        n4
    };
    #[cfg(target_arch = "x86_64")]
    let done = if super::x86::has_avx2() {
        let n8 = src.len() / 8 * 8;
        // SAFETY: F16C checked by `has_avx2`; lengths equal and n8 <= len.
        unsafe { store8(&mut dst[..n8], &src[..n8]) };
        n8
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let done = 0;
    for (d, &s) in dst[done..].iter_mut().zip(&src[done..]) {
        *d = crate::quant::f32_to_f16(s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn store8(dst: &mut [u16], src: &[f32]) {
    for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        // SAFETY: eight floats in, eight halves out.
        unsafe {
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(s.as_ptr()));
            _mm_storeu_si128(d.as_mut_ptr().cast(), h);
        }
    }
}

/// f16 bits → f32 for a row (exact).
pub fn f16_to_f32_row(dst: &mut [f32], src: &[u16]) {
    assert_eq!(dst.len(), src.len());
    let row = F16Row(src);
    #[cfg(target_arch = "aarch64")]
    let done = {
        let n4 = src.len() / 4 * 4;
        for i in (0..n4).step_by(4) {
            // SAFETY: i + 4 <= n4 <= len for both.
            unsafe { vst1q_f32(dst.as_mut_ptr().add(i), row.load4(i)) };
        }
        n4
    };
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0;
    for (i, d) in dst.iter_mut().enumerate().skip(done) {
        *d = row.at(i);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{read_npy, testdata};

    /// The store and load against numpy's `astype(float16)`
    /// (`tools/gen_kernels.py`, `f16kv_<n>`): every stored bit pattern equal,
    /// and the load gives numpy's float16 → float32 exactly. The inputs
    /// include half-ulp ties both ways, subnormals, overflow, −0 and lengths
    /// around the vector widths.
    #[test]
    fn f16_store_and_load_match_numpy() {
        let root = testdata().join("kernels");
        let mut dirs: Vec<_> = match std::fs::read_dir(&root) {
            Ok(d) => d.flatten().map(|e| e.path()).filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("f16kv_")).collect(),
            Err(_) => return eprintln!("skipping: {} missing; run tools/gen_kernels.py", root.display()),
        };
        dirs.sort();
        assert!(dirs.len() >= 5, "only {} f16kv cases", dirs.len());
        for dir in &dirs {
            let (_, x) = read_npy(&dir.join("x.npy"));
            let (_, bits) = read_npy(&dir.join("bits.npy"));
            let (_, back) = read_npy(&dir.join("back.npy"));
            let mut h = vec![0u16; x.len()];
            f32_to_f16(&mut h, &x);
            for i in 0..x.len() {
                assert_eq!(h[i], bits[i] as u16, "{}: x[{i}] = {:e} ({:#010x})", dir.display(), x[i], x[i].to_bits());
            }
            let mut y = vec![0.0f32; x.len()];
            f16_to_f32_row(&mut y, &h);
            for i in 0..x.len() {
                assert_eq!(y[i].to_bits(), back[i].to_bits(), "{}: load of {:#06x}", dir.display(), h[i]);
            }
        }
        println!("f16 store/load: {} cases vs numpy, bit for bit", dirs.len());
    }
}
