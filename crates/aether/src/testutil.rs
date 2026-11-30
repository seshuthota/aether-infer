//! Test-only helpers: finding golden files and reading reference dumps.

use std::collections::HashMap;
use std::path::PathBuf;

/// The `testdata/` directory. On the phone the cargo runner syncs it next
/// to the test binary and says where in `AETHER_TESTDATA`; on the host it is
/// the repo's own `testdata/`.
pub fn testdata() -> PathBuf {
    match std::env::var_os("AETHER_TESTDATA") {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join("testdata"),
    }
}

/// `testdata/<rel>` if it exists. Tests that need large regenerated goldens
/// call this and skip (with a message) when they are missing, instead of
/// failing on a fresh checkout.
///
/// CI sets `AETHER_REQUIRED_GOLDENS` to the testdata it fetched (the paths'
/// comma-separated prefixes, or `all`), which turns a missing golden under
/// them into a failure: the job cannot pass by checking nothing. A check
/// that is extra to the test's subject uses [`optional_golden`] instead, so
/// the job does not depend on a model it did not fetch.
pub fn golden(rel: &str) -> Option<PathBuf> {
    let p = testdata().join(rel);
    if p.exists() {
        Some(p)
    } else if required(rel) {
        panic!("{} is missing and AETHER_REQUIRED_GOLDENS names it (generate it with tools/)", p.display());
    } else {
        eprintln!("SKIP: {} missing (see tools/ to regenerate)", p.display());
        None
    }
}

/// `testdata/<rel>` if it exists, never a failure: for a check that is extra
/// to what the test is about, and may be skipped even under
/// `AETHER_REQUIRED_GOLDENS`.
pub fn optional_golden(rel: &str) -> Option<PathBuf> {
    let p = testdata().join(rel);
    if p.exists() {
        Some(p)
    } else {
        eprintln!("SKIP: {} missing (optional; see tools/)", p.display());
        None
    }
}

fn required(rel: &str) -> bool {
    let Ok(list) = std::env::var("AETHER_REQUIRED_GOLDENS") else { return false };
    list.split(',').map(str::trim).any(|path| path == "all" || (!path.is_empty() && rel.starts_with(path)))
}

/// `hostdata/<rel>` if it exists: large reference files that only host
/// tests use (f32 GGUF conversions), kept out of `testdata/` so the cargo
/// runner does not copy them to the phone.
/// A 16 kHz mono 16-bit PCM WAV's samples in [-1, 1) (the duplex clips).
pub fn wav16(path: &std::path::Path) -> Vec<f32> {
    let b = std::fs::read(path).unwrap();
    assert_eq!(&b[..4], b"RIFF", "{}", path.display());
    assert_eq!(&b[8..12], b"WAVE", "{}", path.display());
    let (mut at, mut fmt, mut data) = (12, None, None);
    while at + 8 <= b.len() {
        let id = &b[at..at + 4];
        let n = u32::from_le_bytes(b[at + 4..at + 8].try_into().unwrap()) as usize;
        let q = at + 8;
        match id {
            b"fmt " => {
                let ch = u16::from_le_bytes(b[q + 2..q + 4].try_into().unwrap());
                let rate = u32::from_le_bytes(b[q + 4..q + 8].try_into().unwrap());
                let bits = u16::from_le_bytes(b[q + 14..q + 16].try_into().unwrap());
                fmt = Some((ch, rate, bits));
            }
            b"data" => data = Some(&b[q..q + n]),
            _ => {}
        }
        at = q + n + (n & 1);
    }
    assert_eq!(fmt, Some((1, 16000, 16)), "{}", path.display());
    data.unwrap().chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect()
}

pub fn host_golden(rel: &str) -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join("hostdata").join(rel);
    if p.exists() && std::env::var_os("AETHER_TESTDATA").is_none() {
        Some(p)
    } else {
        eprintln!("SKIP: host-only {} not available here", p.display());
        None
    }
}

/// RMS of `ours − want` over the RMS of `want`: steadier than the
/// largest error, which the 8-bit drift makes depend on the order of each
/// sum (f32 keys and values in the GPU's attention moved LFM3-VL image 1's
/// from 8.4e-2 to 1.4e-1).
#[cfg(any(feature = "vulkan", feature = "hexagon"))]
pub fn rms_rel(ours: &[f32], want: &[f32]) -> f32 {
    assert_eq!(ours.len(), want.len());
    let e: f64 = ours.iter().zip(want).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
    let w: f64 = want.iter().map(|&b| (b as f64).powi(2)).sum();
    (e / w).sqrt() as f32
}

/// Key of one activation record: (name, layer or -1, position).
pub type Key = (String, i32, usize);

/// Reads a dump written by the patched llama2.c (`tools/llama2c-dump.patch`):
/// records of `u32 name_len, name, i32 layer, i32 pos, u32 n, n × f32`.
/// Returns the records keyed by (name, layer, pos), plus the keys in file
/// order.
pub fn read_dump(path: &std::path::Path) -> (HashMap<Key, Vec<f32>>, Vec<Key>) {
    let b = std::fs::read(path).unwrap();
    let mut at = 0;
    let u32_at = |at: &mut usize| {
        let v = u32::from_le_bytes(b[*at..*at + 4].try_into().unwrap());
        *at += 4;
        v
    };
    let (mut map, mut order) = (HashMap::new(), Vec::new());
    while at < b.len() {
        let len = u32_at(&mut at) as usize;
        let name = String::from_utf8(b[at..at + len].to_vec()).unwrap();
        at += len;
        let layer = u32_at(&mut at) as i32;
        let pos = u32_at(&mut at) as usize;
        let n = u32_at(&mut at) as usize;
        let data = b[at..at + 4 * n].as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        at += 4 * n;
        let key = (name, layer, pos);
        order.push(key.clone());
        map.insert(key, data);
    }
    (map, order)
}

/// Largest absolute difference between two vectors, and that difference
/// relative to the reference's largest magnitude.
///
/// Relative to the vector's scale rather than element by element: an
/// element that happens to be near zero would otherwise turn a harmless
/// 1e-9 difference into a huge "relative error".
pub fn max_errors(ours: &[f32], reference: &[f32]) -> (f32, f32) {
    assert_eq!(ours.len(), reference.len());
    let (mut scale, mut abs) = (0.0f32, 0.0f32);
    for (&a, &r) in ours.iter().zip(reference) {
        // `f32::max` ignores NaN on either side, which would let a buffer
        // the kernel never wrote (NaN-filled) pass as an exact match.
        if a.is_nan() || r.is_nan() {
            return (f32::NAN, f32::NAN);
        }
        scale = scale.max(r.abs());
        abs = abs.max((a - r).abs());
    }
    (abs, if scale > 0.0 { abs / scale } else { abs })
}

/// Reads a little-endian float32, C-order `.npy` file (numpy's own format:
/// magic `\x93NUMPY`, version, header length, a Python-dict header with
/// `descr`, `fortran_order` and `shape`, then the raw data). Returns the
/// shape and the flat data.
pub fn read_npy(path: &std::path::Path) -> (Vec<usize>, Vec<f32>) {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&b[..6], b"\x93NUMPY", "{}: not an .npy file", path.display());
    let (header_len, start) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
        _ => (u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize, 12),
    };
    let header = std::str::from_utf8(&b[start..start + header_len]).unwrap();
    assert!(header.contains("'descr': '<f4'"), "{}: only little-endian f32 supported: {header}", path.display());
    assert!(header.contains("'fortran_order': False"), "{}: only C order supported", path.display());
    let shape_txt = header.split("'shape': (").nth(1).unwrap().split(')').next().unwrap();
    let shape: Vec<usize> = shape_txt.split(',').map(str::trim).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
    let data: Vec<f32> = b[start + header_len..].as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
    assert_eq!(data.len(), shape.iter().product::<usize>(), "{}: size does not match shape", path.display());
    (shape, data)
}
