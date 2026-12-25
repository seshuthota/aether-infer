//! A weight matrix in one of the storage formats the kernels understand.
//!
//! The model never looks inside: it hands a `Weight` to `kernels::linear*`,
//! which picks the kernel for the format. Shapes are implied by the call
//! (`rows = out.len()`, `cols = x.len()`), as for plain f32 matrices.

use crate::aligned::AlignedBuf;
use crate::format::mmap::Mmap;
use crate::quant::{
    self, BlockIq1S, BlockQ1_0, BlockQ1_0t, BlockQ2_0, BlockQ2_0t, BlockQ4_0, BlockQ4_0x4, BlockQ4_K, BlockQ4_Kx4, BlockQ5_0, BlockQ5_0x4, BlockQ5_K,
    BlockQ6_K, BlockQ6_Kx4, BlockQ8_0, BlockQ8_0x4, QK, QK_K, QK1, QK1S, QK2,
};
use std::marker::PhantomData;
use std::ops::Deref;
use std::sync::Arc;

/// `len` values of type `T` inside a memory-mapped file, used in place.
/// Holds a reference to the mapping so it stays alive as long as any view.
pub struct Mapped<T> {
    map: Arc<Mmap>,
    offset: usize,
    len: usize,
    _t: PhantomData<T>,
}

// SAFETY: the mapping is read-only; a Mapped only ever hands out `&[T]`.
unsafe impl<T: Sync> Send for Mapped<T> {}
unsafe impl<T: Sync> Sync for Mapped<T> {}

impl<T: Copy> Mapped<T> {
    /// A view of `len` values at byte `offset`. Fails if the range runs past
    /// the file or the address is not aligned for `T` (a misaligned `&[T]`
    /// would be undefined behaviour).
    pub fn new(map: Arc<Mmap>, offset: usize, len: usize) -> std::io::Result<Mapped<T>> {
        let bytes = len * std::mem::size_of::<T>();
        let bad = |m: String| std::io::Error::new(std::io::ErrorKind::InvalidData, m);
        if offset + bytes > map.len() {
            return Err(bad(format!("tensor at {offset} (+{bytes} B) beyond the file")));
        }
        if !(map.as_bytes().as_ptr() as usize + offset).is_multiple_of(std::mem::align_of::<T>()) {
            return Err(bad(format!("tensor at {offset} is not aligned for its type")));
        }
        Ok(Mapped { map, offset, len, _t: PhantomData })
    }
}

impl<T> Mapped<T> {
    /// Drops this view's pages from memory (see [`Mmap::release`]); they
    /// are read from the file again if touched.
    pub fn release(&self) {
        self.map.release(self.offset, self.len * std::mem::size_of::<T>());
    }

    /// [`Mapped::release`] for one byte range of the view, for a loader that
    /// copies in chunks and can drop each chunk's source behind it.
    pub fn release_range(&self, offset: usize, len: usize) {
        self.map.release(self.offset + offset, len);
    }
}

impl<T> Deref for Mapped<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: `new` checked bounds and alignment; T is a plain-old-data
        // type (f32 or a block of integers) for which any bytes are valid;
        // the mapping lives as long as `self.map`.
        unsafe { std::slice::from_raw_parts(self.map.as_bytes().as_ptr().add(self.offset) as *const T, self.len) }
    }
}

/// Values inside memory that something else owns and keeps for us, as a
/// buffer the DSP reads too.
pub struct Kept<T> {
    ptr: *const T,
    len: usize,
    _owner: Arc<dyn std::any::Any + Send + Sync>,
}

// SAFETY: only read, for as long as the owner lives.
unsafe impl<T: Sync> Send for Kept<T> {}
// SAFETY: as above.
unsafe impl<T: Sync> Sync for Kept<T> {}

impl<T> Kept<T> {
    /// # Safety
    /// `ptr` is `len` valid values, aligned, that stay in place unchanged
    /// while `owner` lives.
    pub unsafe fn new(owner: Arc<dyn std::any::Any + Send + Sync>, ptr: *const T, len: usize) -> Kept<T> {
        Kept { ptr, len, _owner: owner }
    }
}

impl<T> Deref for Kept<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: `new`'s contract.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// Values owned in memory, or used in place from a mapped file or another
/// owner's memory.
pub enum Store<T> {
    Owned(Vec<T>),
    Mapped(Mapped<T>),
    Kept(Kept<T>),
}

impl<T> Store<T> {
    /// Frees the file pages of a mapped store once its values have been
    /// copied elsewhere; an owned store is freed when dropped anyway.
    fn release(&self) {
        if let Store::Mapped(m) = self {
            m.release();
        }
    }
}

impl<T> Deref for Store<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match self {
            Store::Owned(v) => v,
            Store::Mapped(m) => m,
            Store::Kept(k) => k,
        }
    }
}

/// f32 values: a 64-byte-aligned owned buffer, or used in place.
pub enum Floats {
    Buf(AlignedBuf),
    Mapped(Mapped<f32>),
}

impl Deref for Floats {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match self {
            Floats::Buf(b) => b,
            Floats::Mapped(m) => m,
        }
    }
}

/// bf16 bits as the f32 they stand for (exact).
pub fn widen_bf16(out: &mut [f32], b: &[u16]) {
    assert_eq!(out.len(), b.len());
    for (o, &b) in out.iter_mut().zip(b) {
        *o = f32::from_bits((b as u32) << 16);
    }
}

pub enum Weight {
    F32(Floats),
    /// f32 values that are all bf16 (the high half of an f32), row-major:
    /// made by [`Weight::repack`]. The kernels widen them and compute what
    /// the F32 matrix gives, bit for bit, from half the bytes.
    BF16(Vec<u16>),
    /// Row-major blocks: row `i` is blocks `i·cols/32 .. (i+1)·cols/32`.
    Q8_0(Store<BlockQ8_0>),
    Q4_0(Store<BlockQ4_0>),
    Q5_0(Store<BlockQ5_0>),
    /// K-quants (read from GGUF, or made by [`Weight::convert_k`]): row `i` is blocks `i·cols/256 ..
    /// (i+1)·cols/256`.
    #[allow(non_camel_case_types)] // ggml's names
    Q4_K(Store<BlockQ4_K>),
    #[allow(non_camel_case_types)]
    Q6_K(Store<BlockQ6_K>),
    /// 1 bit a weight (read from GGUF): row `i` is blocks `i·cols/128 ..
    /// (i+1)·cols/128`.
    Q1_0(Store<BlockQ1_0>),
    /// [`Weight::Q1_0`] repacked with its 8×16 bit matrix transposed
    /// ([`BlockQ1_0t`]) at load, for the `cmtst`-only decode kernels. Same
    /// bytes and row layout.
    Q1_0t(Vec<BlockQ1_0t>),
    /// 2 bits a weight (read from GGUF): row `i` is blocks `i·cols/64 ..
    /// (i+1)·cols/64`.
    Q2_0(Store<BlockQ2_0>),
    /// [`Weight::Q2_0`] with its codes regrouped ([`BlockQ2_0t`]) at load,
    /// for kernels that unpack with `and` / `ushr` instead of `tbl`. Same
    /// bytes and row layout.
    Q2_0t(Vec<BlockQ2_0t>),
    /// 1.5625 bits a weight (read from GGUF): row `i` is blocks
    /// `i·cols/256 .. (i+1)·cols/256`. No repacked variant: the scalar
    /// reference kernel reads the file layout (a NEON kernel would come
    /// with a transposed copy, as Q1_0's did).
    #[allow(non_camel_case_types)] // ggml's name
    IQ1_S(Store<BlockIq1S>),
    /// Q8_0 rows repacked four at a time ([`BlockQ8_0x4`]) for the `smmla`
    /// kernels: group `g` (rows 4g..4g+4) is blocks `g·cols/32 ..
    /// (g+1)·cols/32`.
    Q8_0x4(Vec<BlockQ8_0x4>),
    /// Q4_0 rows repacked four at a time ([`BlockQ4_0x4`]).
    Q4_0x4(Vec<BlockQ4_0x4>),
    /// Q5_0 rows repacked four at a time ([`BlockQ5_0x4`]).
    Q5_0x4(Vec<BlockQ5_0x4>),
    /// Q4_K / Q6_K rows repacked four at a time ([`BlockQ4_Kx4`] /
    /// [`BlockQ6_Kx4`]) for the lane-per-row `sdot` kernels.
    #[allow(non_camel_case_types)]
    Q4_Kx4(Store<BlockQ4_Kx4>),
    #[allow(non_camel_case_types)]
    Q6_Kx4(Store<BlockQ6_Kx4>),
}

/// A table only ever read one row at a time (Gemma 4's per-layer embedding
/// table, 1.3–1.6 GB): it stays in the mapped file and is never repacked,
/// converted or widened, so only the rows looked up are paged in.
pub enum Rows {
    Q4_0(Mapped<BlockQ4_0>),
    Q8_0(Mapped<BlockQ8_0>),
    #[allow(non_camel_case_types)] // ggml's names
    Q4_K(Mapped<BlockQ4_K>),
    #[allow(non_camel_case_types)]
    Q5_K(Mapped<BlockQ5_K>),
    /// K-quant files keep some tables at Q6_K (Gemma 4's per-layer
    /// embedding in a Q4_K_M).
    #[allow(non_camel_case_types)]
    Q6_K(Mapped<BlockQ6_K>),
    /// bf16 bits (the top half of an f32).
    BF16(Mapped<u16>),
    /// IEEE half bits (an F16 mmproj's tables).
    F16(Mapped<u16>),
    F32(Mapped<f32>),
}

impl Rows {
    /// Row `i` (of `out.len()` columns) as f32.
    pub fn row_f32(&self, i: usize, out: &mut [f32]) {
        let cols = out.len();
        match self {
            Rows::Q4_0(b) => quant::dequantize_q4_0(&b[i * cols / QK..(i + 1) * cols / QK], out),
            Rows::Q8_0(b) => quant::dequantize_q8_0(&b[i * cols / QK..(i + 1) * cols / QK], out),
            Rows::Q4_K(b) => quant::dequantize_q4_k(&b[i * cols / QK_K..(i + 1) * cols / QK_K], out),
            Rows::Q5_K(b) => quant::dequantize_q5_k(&b[i * cols / QK_K..(i + 1) * cols / QK_K], out),
            Rows::Q6_K(b) => quant::dequantize_q6_k(&b[i * cols / QK_K..(i + 1) * cols / QK_K], out),
            Rows::BF16(b) => {
                for (o, &h) in out.iter_mut().zip(&b[i * cols..(i + 1) * cols]) {
                    *o = f32::from_bits((h as u32) << 16);
                }
            }
            Rows::F16(b) => {
                for (o, &h) in out.iter_mut().zip(&b[i * cols..(i + 1) * cols]) {
                    *o = crate::format::safetensors::f16_to_f32(h);
                }
            }
            Rows::F32(f) => out.copy_from_slice(&f[i * cols..(i + 1) * cols]),
        }
    }

    pub fn format_name(&self) -> &'static str {
        match self {
            Rows::Q4_0(_) => "q4_0",
            Rows::Q8_0(_) => "q8_0",
            Rows::Q4_K(_) => "q4_k",
            Rows::Q5_K(_) => "q5_k",
            Rows::Q6_K(_) => "q6_k",
            Rows::BF16(_) => "bf16",
            Rows::F16(_) => "f16",
            Rows::F32(_) => "f32",
        }
    }
}

impl From<AlignedBuf> for Weight {
    fn from(b: AlignedBuf) -> Weight {
        Weight::F32(Floats::Buf(b))
    }
}

/// Quantizes the rows of `f` (each `cols` long) into `out` with `q(row,
/// blocks)`, rows spread over the machine's cores: the searching quantizers
/// cost far more than the plain ones, and a whole model goes through them
/// at load time. Each row's bytes do not depend on how rows are split.
fn by_rows<B: Send>(f: &[f32], cols: usize, out: &mut [B], q: impl Fn(&[f32], &mut [B]) + Sync) {
    if f.is_empty() {
        return;
    }
    let per_row = out.len() / (f.len() / cols);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let rows_each = (f.len() / cols).div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (rows, blocks) in f.chunks(rows_each * cols).zip(out.chunks_mut(rows_each * per_row)) {
            let q = &q;
            s.spawn(move || {
                for (row, b) in rows.chunks_exact(cols).zip(blocks.chunks_exact_mut(per_row)) {
                    q(row, b);
                }
            });
        }
    });
}

/// Storage formats a model can be converted to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    F32,
    Q8_0,
    Q4_0,
    Q5_0,
    /// llama.cpp's Q4_K_M mix: Q4_K matrices, Q6_K for the classifier and
    /// some layers' attn_v / ffn_down (`Weights::convert`). A single matrix
    /// converted to it is Q4_K.
    #[allow(non_camel_case_types)] // llama.cpp's name
    Q4_K_M,
}

impl Format {
    pub fn parse(s: &str) -> Option<Format> {
        match s.to_ascii_lowercase().as_str() {
            "f32" => Some(Format::F32),
            "q8_0" => Some(Format::Q8_0),
            "q4_0" => Some(Format::Q4_0),
            "q5_0" => Some(Format::Q5_0),
            "q4_k_m" => Some(Format::Q4_K_M),
            _ => None,
        }
    }
}

impl Weight {
    /// Drops a mapped matrix's file pages from memory once its values live
    /// elsewhere (a GPU buffer); touching it again reads them from the file.
    /// Owned and repacked matrices are left as they are.
    pub fn release(&self) {
        match self {
            Weight::Q8_0(s) => s.release(),
            Weight::Q4_0(s) => s.release(),
            Weight::Q5_0(s) => s.release(),
            Weight::Q4_K(s) => s.release(),
            Weight::Q6_K(s) => s.release(),
            _ => {}
        }
    }

    /// The format, `None` for those only read from files (K-quants).
    pub fn format(&self) -> Option<Format> {
        Some(match self {
            Weight::F32(_) | Weight::BF16(_) => Format::F32,
            Weight::Q8_0(_) | Weight::Q8_0x4(_) => Format::Q8_0,
            Weight::Q4_0(_) | Weight::Q4_0x4(_) => Format::Q4_0,
            Weight::Q5_0(_) | Weight::Q5_0x4(_) => Format::Q5_0,
            Weight::Q4_K(_)
            | Weight::Q6_K(_)
            | Weight::Q4_Kx4(_)
            | Weight::Q6_Kx4(_)
            | Weight::Q1_0(_)
            | Weight::Q1_0t(_)
            | Weight::Q2_0(_)
            | Weight::Q2_0t(_)
            | Weight::IQ1_S(_) => return None,
        })
    }

    /// "row-major", or "4 rows interleaved" for the repacked variants.
    pub fn layout(&self) -> &'static str {
        match self {
            Weight::Q8_0x4(_) | Weight::Q4_0x4(_) | Weight::Q5_0x4(_) | Weight::Q4_Kx4(_) | Weight::Q6_Kx4(_) => "4 rows interleaved",
            _ => "row-major",
        }
    }

    /// "f32", "bf16", "q8_0", "q4_0", "q5_0", "q4_k", "q6_k", "q1_0", "q2_0" or
    /// "iq1_s".
    pub fn format_name(&self) -> &'static str {
        match self {
            Weight::F32(_) => "f32",
            Weight::BF16(_) => "bf16",
            Weight::Q8_0(_) | Weight::Q8_0x4(_) => "q8_0",
            Weight::Q4_0(_) | Weight::Q4_0x4(_) => "q4_0",
            Weight::Q5_0(_) | Weight::Q5_0x4(_) => "q5_0",
            Weight::Q4_K(_) | Weight::Q4_Kx4(_) => "q4_k",
            Weight::Q6_K(_) | Weight::Q6_Kx4(_) => "q6_k",
            Weight::Q1_0(_) | Weight::Q1_0t(_) => "q1_0",
            Weight::Q2_0(_) | Weight::Q2_0t(_) => "q2_0",
            Weight::IQ1_S(_) => "iq1_s",
        }
    }

    /// Bytes of storage: what decode has to stream per use.
    pub fn bytes(&self) -> usize {
        match self {
            Weight::F32(b) => b.len() * 4,
            Weight::BF16(b) => b.len() * 2,
            Weight::Q8_0(b) => std::mem::size_of_val::<[BlockQ8_0]>(b),
            Weight::Q4_0(b) => std::mem::size_of_val::<[BlockQ4_0]>(b),
            Weight::Q5_0(b) => std::mem::size_of_val::<[BlockQ5_0]>(b),
            Weight::Q4_K(b) => std::mem::size_of_val::<[BlockQ4_K]>(b),
            Weight::Q6_K(b) => std::mem::size_of_val::<[BlockQ6_K]>(b),
            Weight::Q1_0(b) => std::mem::size_of_val::<[BlockQ1_0]>(b),
            Weight::Q1_0t(b) => std::mem::size_of_val::<[BlockQ1_0t]>(b),
            Weight::Q2_0(b) => std::mem::size_of_val::<[BlockQ2_0]>(b),
            Weight::Q2_0t(b) => std::mem::size_of_val::<[BlockQ2_0t]>(b),
            Weight::IQ1_S(b) => std::mem::size_of_val::<[BlockIq1S]>(b),
            Weight::Q8_0x4(b) => std::mem::size_of_val::<[BlockQ8_0x4]>(b),
            Weight::Q4_0x4(b) => std::mem::size_of_val::<[BlockQ4_0x4]>(b),
            Weight::Q5_0x4(b) => std::mem::size_of_val::<[BlockQ5_0x4]>(b),
            Weight::Q4_Kx4(b) => std::mem::size_of_val::<[BlockQ4_Kx4]>(b),
            Weight::Q6_Kx4(b) => std::mem::size_of_val::<[BlockQ6_Kx4]>(b),
        }
    }

    /// Converts an f32 matrix with rows of `cols` floats to `format`.
    /// Rows must be a whole number of 32-weight blocks to be quantized; any
    /// other matrix stays f32.
    pub fn convert(self, cols: usize, format: Format) -> Weight {
        self.convert_weighted(cols, format, None)
    }

    /// [`Weight::convert`] with an importance per column (`qw`, from an
    /// importance matrix): Q4_0 and Q5_0 then search each block's scale for
    /// the smallest weighted error, as `llama-quantize --imatrix` does.
    /// Q8_0 ignores it, as llama.cpp's does.
    pub fn convert_weighted(self, cols: usize, format: Format, qw: Option<&[f32]>) -> Weight {
        let Weight::F32(f) = self else { return self };
        if format == Format::F32 || !cols.is_multiple_of(QK) {
            return Weight::F32(f);
        }
        if let Some(qw) = qw {
            assert_eq!(qw.len(), cols, "one importance per column");
        }
        match format {
            Format::Q8_0 => {
                let mut b = vec![BlockQ8_0 { d: 0, qs: [0; QK] }; f.len() / QK];
                by_rows(&f, cols, &mut b, quant::quantize_q8_0);
                Weight::Q8_0(Store::Owned(b))
            }
            Format::Q4_0 => {
                let mut b = vec![BlockQ4_0 { d: 0, qs: [0; QK / 2] }; f.len() / QK];
                by_rows(&f, cols, &mut b, |row, out| quant::quantize_q4_0_row(row, qw, out));
                Weight::Q4_0(Store::Owned(b))
            }
            Format::Q5_0 => {
                let mut b = vec![BlockQ5_0 { d: 0, qh: [0; 4], qs: [0; QK / 2] }; f.len() / QK];
                by_rows(&f, cols, &mut b, |row, out| quant::quantize_q5_0_row(row, qw, out));
                Weight::Q5_0(Store::Owned(b))
            }
            Format::Q4_K_M => Weight::F32(f).convert_k(cols, false, qw),
            Format::F32 => unreachable!(),
        }
    }

    /// An f32 matrix as a K-quant, Q6_K if `six` else Q4_K, with an
    /// optional importance per column; rows that are not a whole number of
    /// 256-weight blocks fall back as llama.cpp's do (Q6_K to Q8_0, Q4_K to
    /// Q5_0), and rows that are not a whole number of 32 stay f32.
    pub fn convert_k(self, cols: usize, six: bool, qw: Option<&[f32]>) -> Weight {
        let Weight::F32(f) = self else { return self };
        if !cols.is_multiple_of(QK_K) {
            return Weight::F32(f).convert_weighted(cols, if six { Format::Q8_0 } else { Format::Q5_0 }, qw);
        }
        if let Some(qw) = qw {
            assert_eq!(qw.len(), cols, "one importance per column");
        }
        let n = f.len() / QK_K;
        if six {
            let mut b = vec![BlockQ6_K { ql: [0; QK_K / 2], qh: [0; QK_K / 4], scales: [0; QK_K / 16], d: 0 }; n];
            by_rows(&f, cols, &mut b, |row, out| quant::quantize_q6_k_row(row, qw, out));
            Weight::Q6_K(Store::Owned(b))
        } else {
            let mut b = vec![BlockQ4_K { d: 0, dmin: 0, scales: [0; 12], qs: [0; QK_K / 2] }; n];
            by_rows(&f, cols, &mut b, |row, out| quant::quantize_q4_k_row(row, qw, out));
            Weight::Q4_K(Store::Owned(b))
        }
    }

    /// Repacks quantized rows of `cols` columns four at a time, for the
    /// lane-per-row `sdot` / `smmla` kernels, when the row count is a
    /// multiple of 4. Anything else comes back unchanged. The repacked copy
    /// lives on the heap; a mapped original's pages are released, so the
    /// process does not hold both. An f32 matrix whose values are all bf16
    /// (a file's bf16 tensor widened by the loader, or stored as F32 by its
    /// converter) becomes [`Weight::BF16`].
    pub fn repack(self, cols: usize) -> Weight {
        let rows = |blocks: usize| blocks / (cols / QK);
        let krows = |blocks: usize| blocks / (cols / QK_K);
        match self {
            Weight::F32(f) if f.iter().all(|v| v.to_bits() & 0xffff == 0) => {
                let w = Weight::BF16(f.iter().map(|v| (v.to_bits() >> 16) as u16).collect());
                if let Floats::Mapped(m) = &f {
                    m.release();
                }
                w
            }
            Weight::Q4_K(b) if cols.is_multiple_of(QK_K) && krows(b.len()).is_multiple_of(4) => {
                let w = Weight::Q4_Kx4(Store::Owned(quant::repack_q4_k(&b, krows(b.len()))));
                b.release();
                w
            }
            Weight::Q6_K(b) if cols.is_multiple_of(QK_K) && krows(b.len()).is_multiple_of(4) => {
                let w = Weight::Q6_Kx4(Store::Owned(quant::repack_q6_k(&b, krows(b.len()))));
                b.release();
                w
            }
            Weight::Q1_0(b) => {
                // Copy a chunk at a time and drop the source pages behind
                // it: the transient holds at most one chunk, not a second
                // whole tensor.
                const CHUNK: usize = 1 << 16;
                let size = std::mem::size_of::<BlockQ1_0>();
                let mut out = Vec::with_capacity(b.len());
                let mut done = 0;
                while done < b.len() {
                    let end = (done + CHUNK).min(b.len());
                    quant::repack_q1_0_into(&b[done..end], &mut out);
                    if let Store::Mapped(m) = &b {
                        m.release_range(done * size, (end - done) * size);
                    }
                    done = end;
                }
                Weight::Q1_0t(out)
            }
            Weight::Q2_0(b) => {
                // As Q1_0: a chunk at a time, the source pages dropped
                // behind it.
                const CHUNK: usize = 1 << 16;
                let size = std::mem::size_of::<BlockQ2_0>();
                let mut out = Vec::with_capacity(b.len());
                let mut done = 0;
                while done < b.len() {
                    let end = (done + CHUNK).min(b.len());
                    quant::repack_q2_0_into(&b[done..end], &mut out);
                    if let Store::Mapped(m) = &b {
                        m.release_range(done * size, (end - done) * size);
                    }
                    done = end;
                }
                Weight::Q2_0t(out)
            }
            Weight::Q8_0(b) if rows(b.len()).is_multiple_of(4) => {
                let w = Weight::Q8_0x4(quant::repack_q8_0(&b, rows(b.len())));
                b.release();
                w
            }
            Weight::Q4_0(b) if rows(b.len()).is_multiple_of(4) => {
                let w = Weight::Q4_0x4(quant::repack_q4_0(&b, rows(b.len())));
                b.release();
                w
            }
            Weight::Q5_0(b) if rows(b.len()).is_multiple_of(4) => {
                let w = Weight::Q5_0x4(quant::repack_q5_0(&b, rows(b.len())));
                b.release();
                w
            }
            w => w,
        }
    }

    /// Row `i` (of `out.len()` columns) as f32: an embedding lookup.
    pub fn row_f32(&self, i: usize, out: &mut [f32]) {
        let cols = out.len();
        match self {
            Weight::F32(f) => out.copy_from_slice(&f[i * cols..(i + 1) * cols]),
            Weight::BF16(b) => widen_bf16(out, &b[i * cols..(i + 1) * cols]),
            Weight::Q8_0(b) => quant::dequantize_q8_0(&b[i * cols / QK..(i + 1) * cols / QK], out),
            Weight::Q4_0(b) => quant::dequantize_q4_0(&b[i * cols / QK..(i + 1) * cols / QK], out),
            Weight::Q5_0(b) => quant::dequantize_q5_0(&b[i * cols / QK..(i + 1) * cols / QK], out),
            Weight::Q4_K(b) => quant::dequantize_q4_k(&b[i * cols / QK_K..(i + 1) * cols / QK_K], out),
            Weight::Q6_K(b) => quant::dequantize_q6_k(&b[i * cols / QK_K..(i + 1) * cols / QK_K], out),
            Weight::Q1_0(b) => quant::dequantize_q1_0(&b[i * cols / QK1..(i + 1) * cols / QK1], out),
            Weight::Q1_0t(b) => quant::dequantize_q1_0t(&b[i * cols / QK1..(i + 1) * cols / QK1], out),
            Weight::Q2_0(b) => quant::dequantize_q2_0(&b[i * cols / QK2..(i + 1) * cols / QK2], out),
            Weight::Q2_0t(b) => quant::dequantize_q2_0t(&b[i * cols / QK2..(i + 1) * cols / QK2], out),
            Weight::IQ1_S(b) => quant::dequantize_iq1_s(&b[i * cols / QK1S..(i + 1) * cols / QK1S], out),
            Weight::Q8_0x4(b) => quant::dequantize_q8_0x4(&b[i / 4 * cols / QK..(i / 4 + 1) * cols / QK], i % 4, out),
            Weight::Q4_0x4(b) => quant::dequantize_q4_0x4(&b[i / 4 * cols / QK..(i / 4 + 1) * cols / QK], i % 4, out),
            Weight::Q5_0x4(b) => quant::dequantize_q5_0x4(&b[i / 4 * cols / QK..(i / 4 + 1) * cols / QK], i % 4, out),
            Weight::Q4_Kx4(b) => quant::dequantize_q4_kx4(&b[i / 4 * cols / QK_K..(i / 4 + 1) * cols / QK_K], i % 4, out),
            Weight::Q6_Kx4(b) => quant::dequantize_q6_kx4(&b[i / 4 * cols / QK_K..(i / 4 + 1) * cols / QK_K], i % 4, out),
        }
    }
}
