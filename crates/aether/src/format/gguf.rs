//! GGUF, llama.cpp's model file format (version 3).
//!
//! ```text
//! u32 magic "GGUF" | u32 version | u64 tensor_count | u64 metadata_count
//! metadata_count × { string key | u32 type | value }
//! tensor_count   × { string name | u32 n_dims | u64 dims[n_dims] | u32 ggml_type | u64 offset }
//! padding to `general.alignment` (default 32)
//! tensor data: each tensor at data_start + offset (offsets are aligned too)
//! ```
//!
//! Strings are `u64 length` + UTF-8 bytes. Metadata values are typed: the
//! integer and float widths, bool, string, or an array (`u32 element type`,
//! `u64 count`, elements). Dimensions are listed **fastest-varying first**:
//! a weight with 896 columns and 4864 rows has `dims = [896, 4864]` — the
//! reverse of the `[rows, cols]` shape PyTorch would print.
//!
//! The file is memory-mapped; tensor data is handed out as byte ranges of
//! the mapping, so quantized weights are used in place without copying.
//! [`Writer`] writes the same format (used by [`super::quantize`]).

use super::mmap::Mmap;
use std::io::{self, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

/// A metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U64(v) => Some(v),
            Value::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F64(v) => Some(v),
            Value::U64(v) => Some(v as f64),
            Value::I64(v) => Some(v as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self { Some(s) } else { None }
    }

    pub fn as_bool(&self) -> Option<bool> {
        if let Value::Bool(v) = self { Some(*v) } else { None }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        if let Value::Arr(a) = self { Some(a) } else { None }
    }
}

/// ggml tensor types this engine reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4_0,
    Q5_0,
    #[allow(non_camel_case_types)] // ggml's names
    Q4_K,
    #[allow(non_camel_case_types)]
    Q5_K,
    #[allow(non_camel_case_types)]
    Q6_K,
    /// 1 bit a weight, 128 to a block ([`crate::quant::BlockQ1_0`]).
    Q1_0,
    /// 2 bits a weight, 64 to a block ([`crate::quant::BlockQ2_0`]).
    Q2_0,
    /// 1.5625 bits a weight, 256 to a block ([`crate::quant::BlockIq1S`]).
    #[allow(non_camel_case_types)] // ggml's name
    IQ1_S,
    /// Any other type, by its ggml id (refused when its data is requested).
    Other(u32),
}

impl GgmlType {
    fn from_id(id: u32) -> GgmlType {
        match id {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            6 => GgmlType::Q5_0,
            12 => GgmlType::Q4_K,
            13 => GgmlType::Q5_K,
            14 => GgmlType::Q6_K,
            8 => GgmlType::Q8_0,
            30 => GgmlType::BF16,
            19 => GgmlType::IQ1_S,
            41 => GgmlType::Q1_0,
            42 => GgmlType::Q2_0,
            other => GgmlType::Other(other),
        }
    }

    /// ggml's id for the type, as stored in the file.
    pub fn id(self) -> u32 {
        match self {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4_0 => 2,
            GgmlType::Q5_0 => 6,
            GgmlType::Q8_0 => 8,
            GgmlType::Q4_K => 12,
            GgmlType::Q5_K => 13,
            GgmlType::Q6_K => 14,
            GgmlType::BF16 => 30,
            GgmlType::IQ1_S => 19,
            GgmlType::Q1_0 => 41,
            GgmlType::Q2_0 => 42,
            GgmlType::Other(id) => id,
        }
    }

    /// Bytes for `n` elements (n a multiple of the block size for blocks).
    pub fn bytes(self, n: usize) -> Option<usize> {
        match self {
            GgmlType::F32 => Some(n * 4),
            GgmlType::F16 | GgmlType::BF16 => Some(n * 2),
            GgmlType::Q8_0 => Some(n / 32 * 34),
            GgmlType::Q4_0 => Some(n / 32 * 18),
            GgmlType::Q5_0 => Some(n / 32 * 22),
            GgmlType::Q4_K => Some(n / 256 * 144),
            GgmlType::Q5_K => Some(n / 256 * 176),
            GgmlType::Q6_K => Some(n / 256 * 210),
            GgmlType::IQ1_S => Some(n / 256 * 50),
            GgmlType::Q1_0 => Some(n / 128 * 18),
            GgmlType::Q2_0 => Some(n / 64 * 18),
            GgmlType::Other(_) => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// Fastest-varying first: `dims[0]` is the row length (columns).
    pub dims: Vec<usize>,
    pub ty: GgmlType,
    /// Absolute byte offset of the data in the file.
    pub offset: usize,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.dims.iter().product()
    }
}

pub struct Gguf {
    pub map: Arc<Mmap>,
    pub version: u32,
    pub metadata: Vec<(String, Value)>,
    /// Where each metadata entry's type and value lie in the file, so a
    /// [`Writer`] can copy it byte for byte (`Value` does not keep the
    /// integer width).
    pub metadata_bytes: Vec<Range<usize>>,
    pub tensors: Vec<TensorInfo>,
}

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Little-endian reader over the mapped header.
struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> io::Result<&[u8]> {
        let s = self.b.get(self.at..self.at + n).ok_or_else(|| bad(format!("file ends at byte {} inside the header", self.at)))?;
        self.at += n;
        Ok(s)
    }

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()? as usize;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|e| bad(format!("string is not UTF-8: {e}")))
    }

    fn value(&mut self, ty: u32) -> io::Result<Value> {
        let b = |r: &mut Self, n| r.take(n).map(|s| s.to_vec());
        Ok(match ty {
            0 => Value::U64(b(self, 1)?[0] as u64),
            1 => Value::I64(b(self, 1)?[0] as i8 as i64),
            2 => Value::U64(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u64),
            3 => Value::I64(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            4 => Value::U64(self.u32()? as u64),
            5 => Value::I64(self.u32()? as i32 as i64),
            6 => Value::F64(f32::from_bits(self.u32()?) as f64),
            7 => Value::Bool(b(self, 1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let (et, n) = (self.u32()?, self.u64()? as usize);
                Value::Arr((0..n).map(|_| self.value(et)).collect::<io::Result<_>>()?)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            other => return Err(bad(format!("unknown metadata type {other}"))),
        })
    }
}

impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Gguf> {
        let map = Arc::new(Mmap::open(path.as_ref())?);
        let mut r = Reader { b: map.as_bytes(), at: 0 };
        if r.take(4)? != b"GGUF" {
            return Err(bad(format!("{}: not a GGUF file", path.as_ref().display())));
        }
        let version = r.u32()?;
        if version != 3 {
            return Err(bad(format!("GGUF version {version} (only 3 is supported)")));
        }
        let (n_tensors, n_kv) = (r.u64()? as usize, r.u64()? as usize);
        let (mut metadata, mut metadata_bytes) = (Vec::with_capacity(n_kv), Vec::with_capacity(n_kv));
        for _ in 0..n_kv {
            let key = r.string()?;
            let start = r.at;
            let ty = r.u32()?;
            metadata.push((key, r.value(ty)?));
            metadata_bytes.push(start..r.at);
        }
        let mut infos = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            let dims = (0..n_dims).map(|_| r.u64().map(|d| d as usize)).collect::<io::Result<Vec<_>>>()?;
            let ty = GgmlType::from_id(r.u32()?);
            let offset = r.u64()? as usize;
            infos.push((name, dims, ty, offset));
        }
        let mut g = Gguf { map: map.clone(), version, metadata, metadata_bytes, tensors: Vec::new() };
        let align = g.get("general.alignment").and_then(Value::as_u64).unwrap_or(32) as usize;
        let data_start = r.at.div_ceil(align) * align;
        for (name, dims, ty, offset) in infos {
            let info = TensorInfo { name, dims, ty, offset: data_start + offset };
            if let Some(n) = info.ty.bytes(info.numel())
                && info.offset + n > map.len()
            {
                return Err(bad(format!("{}: data runs past the end of the file", info.name)));
            }
            g.tensors.push(info);
        }
        // Q2_0 changed layout once: PrismML also ships an older group-128
        // Q2_0 / PQ2_0 (a scale per 128 weights) under type 42. GGUF stores
        // no per-tensor size, so the span to the next tensor (or EOF) is the
        // only way to see it; a legacy file reads as the wrong weights.
        let mut starts: Vec<usize> = g.tensors.iter().map(|t| t.offset).collect();
        starts.sort_unstable();
        for t in g.tensors.iter().filter(|t| t.ty == GgmlType::Q2_0) {
            let expected = t.ty.bytes(t.numel()).unwrap().div_ceil(align) * align;
            let next = starts.partition_point(|&s| s <= t.offset);
            let end = starts.get(next).copied().unwrap_or(map.len());
            let gap = end - t.offset;
            if gap < expected || (next < starts.len() && gap != expected) {
                return Err(bad(format!(
                    "{}: Q2_0 spans {gap} bytes, expected {expected} for the 64-weight block layout; \
                     PrismML's legacy group-128 Q2_0 / PQ2_0 layout is not supported",
                    t.name
                )));
            }
        }
        Ok(g)
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// The raw bytes of a tensor's data.
    pub fn data(&self, t: &TensorInfo) -> io::Result<&[u8]> {
        let n = t.ty.bytes(t.numel()).ok_or_else(|| bad(format!("{}: unsupported tensor type {:?}", t.name, t.ty)))?;
        Ok(&self.map.as_bytes()[t.offset..t.offset + n])
    }
}

/// A GGUF file to write: metadata entries in order, then tensor infos,
/// then the data, each tensor's start aligned (`general.alignment`,
/// default 32) and padded with zeros, as ggml's `gguf_write_to_file` and
/// `llama-quantize` lay it out.
#[derive(Default)]
pub struct Writer {
    /// Key, then the entry's type id and value as stored in the file.
    metadata: Vec<(String, Vec<u8>)>,
    tensors: Vec<(String, Vec<usize>, GgmlType)>,
}

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

impl Writer {
    /// A writer that starts with `g`'s metadata, copied byte for byte.
    pub fn with_metadata_of(g: &Gguf) -> Writer {
        let bytes = g.map.as_bytes();
        let metadata = g.metadata.iter().zip(&g.metadata_bytes).map(|((k, _), r)| (k.clone(), bytes[r.clone()].to_vec())).collect();
        Writer { metadata, tensors: Vec::new() }
    }

    /// Sets `key` to an encoded type id + value. An existing entry is
    /// removed first, so the key moves to the end, as ggml's `gguf_set_val_*`
    /// does (and so `llama-quantize`'s output orders its keys).
    fn set(&mut self, key: &str, entry: Vec<u8>) {
        self.remove(key);
        self.metadata.push((key.to_string(), entry));
    }

    pub fn set_u32(&mut self, key: &str, v: u32) {
        let mut b = 4u32.to_le_bytes().to_vec();
        b.extend(v.to_le_bytes());
        self.set(key, b);
    }

    pub fn set_str(&mut self, key: &str, v: &str) {
        let mut b = 8u32.to_le_bytes().to_vec();
        put_str(&mut b, v);
        self.set(key, b);
    }

    /// An array of strings (type 9, element type 8).
    pub fn set_str_array(&mut self, key: &str, v: &[String]) {
        let mut b = 9u32.to_le_bytes().to_vec();
        b.extend(8u32.to_le_bytes());
        b.extend((v.len() as u64).to_le_bytes());
        v.iter().for_each(|s| put_str(&mut b, s));
        self.set(key, b);
    }

    pub fn remove(&mut self, key: &str) {
        self.metadata.retain(|(k, _)| k != key);
    }

    /// Adds a tensor; `dims` fastest-varying first, as in [`TensorInfo`].
    /// Its data comes from the callback of [`Writer::write`], in the order
    /// tensors were added.
    pub fn add_tensor(&mut self, name: &str, dims: &[usize], ty: GgmlType) {
        self.tensors.push((name.to_string(), dims.to_vec(), ty));
    }

    /// Writes the file. `data(i)` returns tensor `i`'s bytes, which must be
    /// exactly as many as its type and dimensions take.
    pub fn write(&self, out: &mut impl Write, mut data: impl FnMut(usize) -> io::Result<Vec<u8>>) -> io::Result<()> {
        let align =
            self.metadata.iter().find(|(k, _)| k == "general.alignment").map(|(_, e)| u32::from_le_bytes(e[4..8].try_into().unwrap()) as usize).unwrap_or(32);
        let pad = |n: usize| n.div_ceil(align) * align;
        let mut head = b"GGUF".to_vec();
        head.extend(3u32.to_le_bytes());
        head.extend((self.tensors.len() as u64).to_le_bytes());
        head.extend((self.metadata.len() as u64).to_le_bytes());
        for (k, e) in &self.metadata {
            put_str(&mut head, k);
            head.extend(e);
        }
        let mut sizes = Vec::with_capacity(self.tensors.len());
        let mut offset = 0;
        for (name, dims, ty) in &self.tensors {
            let n = ty.bytes(dims.iter().product()).ok_or_else(|| bad(format!("{name}: cannot write type {ty:?}")))?;
            put_str(&mut head, name);
            head.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|&d| head.extend((d as u64).to_le_bytes()));
            head.extend(ty.id().to_le_bytes());
            head.extend((offset as u64).to_le_bytes());
            sizes.push(n);
            offset += pad(n);
        }
        head.resize(pad(head.len()), 0);
        out.write_all(&head)?;
        for (i, &n) in sizes.iter().enumerate() {
            let mut d = data(i)?;
            if d.len() != n {
                return Err(bad(format!("{}: {} bytes of data, its type and shape take {n}", self.tensors[i].0, d.len())));
            }
            d.resize(pad(n), 0);
            out.write_all(&d)?;
        }
        out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// llama.cpp's own conversion of SmolLM2 (convert_hf_to_gguf.py, then
    /// llama-quantize --pure Q8_0).
    #[test]
    fn reads_llama_cpp_files() {
        let Some(p) = crate::testutil::golden("gguf/smollm2-135m-q8_0.gguf") else { return };
        let g = Gguf::open(p).unwrap();
        assert_eq!(g.get("general.architecture").and_then(Value::as_str), Some("llama"));
        assert_eq!(g.get("llama.embedding_length").and_then(Value::as_u64), Some(576));
        assert_eq!(g.get("tokenizer.ggml.tokens").and_then(Value::as_array).map(|a| a.len()), Some(49152));
        let q = g.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!((q.ty, &q.dims[..]), (GgmlType::Q8_0, &[576, 576][..]));
        let ffn = g.tensor("blk.0.ffn_down.weight").unwrap();
        assert_eq!(ffn.dims, [1536, 576]); // [cols, rows]: down maps 1536 → 576
        assert_eq!(g.data(q).unwrap().len(), 576 * 576 / 32 * 34);
    }

    /// The AtomicChat AD-IQ1_S file of the Inkling 2 Mini go/no-go
    /// (plans/one-bit.md, B7): every tensor's span is a whole number of its
    /// type's blocks, so the header and the IQ1_S / Q2_0 mixed layout load
    /// (the architecture itself is not implemented). Header only: the
    /// mapping is lazy.
    #[test]
    fn inkling_2_mini_ad_iq1_s_header() {
        let Some(p) = crate::testutil::host_golden("inkling/Inkling-2-Mini-AD-IQ1_S.gguf") else { return };
        let g = Gguf::open(p).unwrap();
        assert_eq!(g.get("general.architecture").and_then(Value::as_str), Some("inkling2_loop"));
        assert_eq!(g.get("inkling2_loop.block_count").and_then(Value::as_u64), Some(24));
        assert_eq!(g.get("inkling2_loop.expert_count").and_then(Value::as_u64), Some(128));
        assert_eq!(g.tensors.len(), 704);
        let t = |name: &str| g.tensor(name).unwrap_or_else(|| panic!("no {name}"));
        assert_eq!((t("blk.0.ffn_gate_up_exps.weight").ty, t("blk.0.ffn_down_exps.weight").ty), (GgmlType::IQ1_S, GgmlType::Q2_0));
        assert_eq!((t("token_embd.weight").ty, t("output.weight").ty), (GgmlType::Q4_K, GgmlType::Q6_K));
        // 128 experts of 2304×2304 IQ1_S weights: 50 bytes a 256.
        assert_eq!(g.data(t("blk.0.ffn_gate_up_exps.weight")).unwrap().len(), 128 * 2304 * 2304 / 256 * 50);
    }

    /// PrismML's older group-128 Q2_0 / PQ2_0 files use type 42 with a
    /// different block size; the span check must refuse them instead of
    /// reading 18-byte blocks out of a 17-byte-per-64 layout.
    #[test]
    fn legacy_q2_0_layout_is_refused() {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(2u64.to_le_bytes()); // two tensors
        b.extend(0u64.to_le_bytes()); // no metadata
        let mut tensor = |name: &str, dims: &[usize], ty: u32, offset: u64| {
            put_str(&mut b, name);
            b.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|&d| b.extend((d as u64).to_le_bytes()));
            b.extend(ty.to_le_bytes());
            b.extend(offset.to_le_bytes());
        };
        // 100 blocks: 1800 bytes (aligned 1824) in the 64-weight layout,
        // 1700 (aligned 1728) in the legacy 128-weight one.
        tensor("w", &[6400], 42, 0);
        tensor("x", &[1], 0, 1728);
        let head = b.len().div_ceil(32) * 32;
        b.resize(head, 0);
        b.resize(head + 4096, 0);
        let path = std::env::temp_dir().join(format!("aether-legacy-q2_0-{}.gguf", std::process::id()));
        std::fs::write(&path, &b).unwrap();
        let err = match Gguf::open(&path) {
            Ok(_) => panic!("the legacy layout was accepted"),
            Err(e) => e.to_string(),
        };
        let _ = std::fs::remove_file(&path);
        assert!(err.contains("legacy group-128"), "{err}");
    }
}
