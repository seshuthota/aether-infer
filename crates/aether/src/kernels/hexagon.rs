//! The Hexagon DSP (cDSP, the phone's NPU) through FastRPC (`--features
//! hexagon`). Our DSP library is `dsp/aether_dsp.c`, built by build.rs and
//! embedded here; the calls it offers are `dsp/aether_dsp.idl`.
//!
//! How a call reaches the DSP: the system library `libcdsprpc.so` (loaded
//! with `dlopen`, as ash loads `libvulkan.so`) opens a session on the cDSP,
//! which loads our `.so` from a directory in `ADSP_LIBRARY_PATH`. Each call
//! is `remote_handle64_invoke(handle, scalars, args)`: `scalars` packs the
//! method number and how many buffers go in and out, `args` points to those
//! buffers. The kernel driver copies (or maps) them across, the DSP's
//! generated skel unpacks them and calls our C function. Packing the
//! arguments is what `qaic`'s CPU-side stub would do; we do it here.
//!
//! Unsigned code: the session is marked as running an unsigned module
//! (`DSPRPC_CONTROL_UNSIGNED_MODULE`) before it opens, so our library needs
//! no signature. It then runs in an "unsigned protection domain", which
//! this phone allows (llama.cpp's NPU backend runs the same way).

use std::ffi::{CString, c_char, c_int, c_void};
use std::path::Path;
use std::sync::OnceLock;

use crate::quant::{BlockQ4_0, BlockQ8_0, QK, f16_to_f32};
use crate::weight::Weight;

pub type Result<T> = std::result::Result<T, String>;

/// Our DSP library, built for Hexagon v79 by build.rs.
pub static DSP_LIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/libaether_dsp.so"));

/// From the SDK's remote.h.
const CDSP_DOMAIN_ID: c_int = 3;
const DSPRPC_CONTROL_UNSIGNED_MODULE: u32 = 2;
/// `handle_control_req_id`'s.
const DSPRPC_CONTROL_LATENCY: u32 = 1;
const FASTRPC_MAP_FD: c_int = 2;
// rpcmem.h: the system heap, CPU-cached, not registered with FastRPC by
// rpcmem itself (we map it with fastrpc_mmap).
const RPCMEM_HEAP_ID_SYSTEM: c_int = 25;
const RPCMEM_FLAGS: u32 = 1 | 0x4000_0000;
const URI: &str = "file:///libaether_dsp.so?aether_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";

/// remote.h's `remote_arg` as a buffer (the union's other members are not
/// used): 16 bytes on a 64-bit CPU.
#[repr(C)]
struct Arg {
    pv: *mut c_void,
    len: usize,
}

/// remote.h's `REMOTE_SCALARS_MAKEX(0, method, n_in, n_out, 0, 0)`.
const fn scalars(method: u32, n_in: u32, n_out: u32) -> u32 {
    (method & 0x1f) << 24 | (n_in & 0xff) << 16 | (n_out & 0xff) << 8
}

/// Method numbers: 0 and 1 are open and close, then the IDL's order.
const PING: u32 = 2;
const ADD: u32 = 3;
const ADD_SHARED: u32 = 4;
const READ_BW: u32 = 5;
const HVX_UNITS: u32 = 6;
const REFRESH: u32 = 7;
const Q4_0_GEMV: u32 = 8;
const MODEL_LOAD: u32 = 9;
const MODEL_DECODE: u32 = 10;
const MATH_TEST: u32 = 11;
const HMX_GEMM: u32 = 12;
const MODEL_PREFILL: u32 = 13;
const MODEL_FEW: u32 = 14;
const GEMMA_LOAD: u32 = 15;
const GEMMA_PASS: u32 = 16;
const HMX_PRODUCT: u32 = 17;
const POWER: u32 = 18;
const DFLASH_LOAD: u32 = 19;
const DFLASH_PASS: u32 = 20;

/// Held by the tests that load a model on the DSP: the DSP keeps one model
/// (dsp/model.c's static), which tests running at once would overwrite.
#[cfg(test)]
pub(crate) static MODEL_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The most tokens of one [`Dsp::model_few`] (dsp/q4_0_hvx.h's `MAX_FEW`).
pub const MAX_FEW: usize = 8;

/// The functions of `libcdsprpc.so` we use (remote.h, rpcmem.h).
struct Rpc {
    control: unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int,
    open: unsafe extern "C" fn(*const c_char, *mut u64) -> c_int,
    invoke: unsafe extern "C" fn(u64, u32, *mut Arg) -> c_int,
    close: unsafe extern "C" fn(u64) -> c_int,
    handle_control: unsafe extern "C" fn(u64, u32, *mut c_void, u32) -> c_int,
    alloc: unsafe extern "C" fn(c_int, u32, usize) -> *mut c_void,
    to_fd: unsafe extern "C" fn(*mut c_void) -> c_int,
    free: unsafe extern "C" fn(*mut c_void),
    mmap: unsafe extern "C" fn(c_int, c_int, *mut c_void, c_int, usize, c_int) -> c_int,
    munmap: unsafe extern "C" fn(c_int, c_int, *mut c_void, usize) -> c_int,
}

/// Loads `libcdsprpc.so` once, with our library's directory first in
/// `ADSP_LIBRARY_PATH` (read when the library loads).
fn rpc(dir: &Path) -> Result<&'static Rpc> {
    static RPC: OnceLock<Result<Rpc>> = OnceLock::new();
    RPC.get_or_init(|| {
        // The loader's search path; entries are separated by ';'.
        let old = std::env::var("ADSP_LIBRARY_PATH").unwrap_or_else(|_| "/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp".into());
        // SAFETY: set once, before libcdsprpc.so (the only reader) loads;
        // callers open the DSP before starting threads that read the
        // environment.
        unsafe { std::env::set_var("ADSP_LIBRARY_PATH", format!("{};{old}", dir.display())) };
        // SAFETY: loading the system's FastRPC library; its initialisers
        // only set up its own state. It is never unloaded: its threads
        // (the listener that serves the DSP's file reads) outlive a
        // session, and unloading under them crashes the process.
        let lib = unsafe { libc::dlopen(c"libcdsprpc.so".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if lib.is_null() {
            return Err("dlopen libcdsprpc.so failed (no FastRPC on this device?)".into());
        }
        let sym = |name: &std::ffi::CStr| {
            // SAFETY: `lib` is a live handle from dlopen.
            let p = unsafe { libc::dlsym(lib, name.as_ptr()) };
            if p.is_null() { Err(format!("libcdsprpc.so has no {name:?}")) } else { Ok(p) }
        };
        // SAFETY (all): the symbols have these C signatures (remote.h,
        // rpcmem.h).
        unsafe {
            Ok(Rpc {
                control: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int>(sym(c"remote_session_control")?),
                open: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_char, *mut u64) -> c_int>(sym(c"remote_handle64_open")?),
                invoke: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u64, u32, *mut Arg) -> c_int>(sym(c"remote_handle64_invoke")?),
                close: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u64) -> c_int>(sym(c"remote_handle64_close")?),
                handle_control: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u64, u32, *mut c_void, u32) -> c_int>(sym(c"remote_handle64_control")?),
                alloc: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(c_int, u32, usize) -> *mut c_void>(sym(c"rpcmem_alloc2")?),
                to_fd: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void) -> c_int>(sym(c"rpcmem_to_fd")?),
                free: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void)>(sym(c"rpcmem_free")?),
                mmap: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(c_int, c_int, *mut c_void, c_int, usize, c_int) -> c_int>(sym(c"fastrpc_mmap")?),
                munmap: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(c_int, c_int, *mut c_void, usize) -> c_int>(sym(c"fastrpc_munmap")?),
            })
        }
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// An open session on the cDSP with our library loaded.
pub struct Dsp {
    rpc: &'static Rpc,
    handle: u64,
}

impl Dsp {
    /// Writes our library into `dir` (which must be on a file system the
    /// FastRPC loader can read, e.g. /data/local/tmp/… or an app's files
    /// directory), puts `dir` first in `ADSP_LIBRARY_PATH`, and opens it on
    /// the cDSP as an unsigned module.
    pub fn open(dir: &Path) -> Result<Dsp> {
        std::fs::write(dir.join("libaether_dsp.so"), DSP_LIB).map_err(|e| format!("write the DSP library to {}: {e}", dir.display()))?;
        let rpc = rpc(dir)?;
        // remote.h's `struct remote_rpc_control_unsigned_module`.
        let mut unsigned = [CDSP_DOMAIN_ID, 1];
        // SAFETY: the request and its 8-byte struct match remote.h.
        let err = unsafe { (rpc.control)(DSPRPC_CONTROL_UNSIGNED_MODULE, unsigned.as_mut_ptr().cast(), 8) };
        if err != 0 {
            return Err(format!("remote_session_control(unsigned module): 0x{err:x}"));
        }
        let uri = CString::new(URI).unwrap();
        let mut handle = 0u64;
        // SAFETY: a NUL-terminated URI and a place for the handle.
        let err = unsafe { (rpc.open)(uri.as_ptr(), &mut handle) };
        if err != 0 {
            return Err(format!("remote_handle64_open({URI}): 0x{err:x}"));
        }
        let dsp = Dsp { rpc, handle };
        if let Some(mode) = std::env::var("AETHER_DSP_POWER").ok().and_then(|v| v.parse().ok()) {
            dsp.power(mode)?;
        }
        if let Some((mode, us)) =
            std::env::var("AETHER_DSP_LATENCY").ok().and_then(|v| v.split_once(':').and_then(|(m, u)| Some((m.parse().ok()?, u.parse().ok()?))))
        {
            dsp.latency(mode, us)?;
        }
        Ok(dsp)
    }

    /// One call: `ins` are copied to the DSP, `outs` back from it.
    fn call(&self, method: u32, ins: &[&[u8]], outs: &mut [&mut [u8]]) -> Result<()> {
        let mut args: Vec<Arg> = ins.iter().map(|b| Arg { pv: b.as_ptr() as *mut c_void, len: b.len() }).collect();
        args.extend(outs.iter_mut().map(|b| Arg { pv: b.as_mut_ptr().cast(), len: b.len() }));
        // SAFETY: every Arg points to a live buffer of its length; the DSP
        // writes only into the output ones, which we borrow mutably.
        let err = unsafe { (self.rpc.invoke)(self.handle, scalars(method, ins.len() as u32, outs.len() as u32), args.as_mut_ptr()) };
        if err != 0 { Err(format!("DSP method {method}: 0x{err:x}")) } else { Ok(()) }
    }

    /// x + 1, computed on the DSP: one round trip.
    /// The DSP's clock vote: 0 (as opened) core and bus at their highest
    /// corner and no sleep; 1 the same, sleep allowed between calls; 2 DCVS
    /// free from the lowest corner, sleep allowed; 3-6 one fixed corner,
    /// sleep allowed: nominal, SVS+, SVS, nominal+. `AETHER_DSP_POWER` sets it at [`Dsp::open`].
    pub fn power(&self, mode: u32) -> Result<()> {
        self.call(POWER, &[&mode.to_le_bytes()], &mut [])
    }

    /// How the CPU waits for a call's end (remote.h's
    /// `remote_rpc_latency_flags`): 0 as the system has it; 1 without the
    /// CPU's deep sleep states, `us` the wake-up it may take; 2 woken for
    /// the predicted end; 3 polling for up to `us` (at most 10000), then as
    /// 1. `AETHER_DSP_LATENCY` (mode:us) sets it at [`Dsp::open`].
    pub fn latency(&self, mode: u32, us: u32) -> Result<()> {
        let mut v = [mode, us];
        // SAFETY: the request and its 8-byte struct match remote.h.
        let err = unsafe { (self.rpc.handle_control)(self.handle, DSPRPC_CONTROL_LATENCY, v.as_mut_ptr().cast(), 8) };
        if err != 0 { Err(format!("remote_handle64_control(latency {mode}, {us}): 0x{err:x}")) } else { Ok(()) }
    }

    pub fn ping(&self, x: u32) -> Result<u32> {
        let mut y = [0u8; 4];
        self.call(PING, &[&x.to_le_bytes()], &mut [&mut y])?;
        Ok(u32::from_le_bytes(y))
    }

    /// c = a + b on the DSP's vector unit (HVX).
    pub fn add(&self, a: &[f32], b: &[f32], c: &mut [f32]) -> Result<()> {
        assert!(a.len() == b.len() && a.len() == c.len());
        // The scalar arguments travel in one buffer: the three lengths.
        let n = (a.len() as u32).to_le_bytes();
        let lens: Vec<u8> = [n, n, n].concat();
        let bytes = |x: &[f32]| unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), 4 * x.len()) };
        // SAFETY: c's bytes, borrowed mutably for the call.
        let cb = unsafe { std::slice::from_raw_parts_mut(c.as_mut_ptr().cast::<u8>(), 4 * c.len()) };
        self.call(ADD, &[&lens, bytes(a), bytes(b)], &mut [cb])
    }

    /// Memory the CPU and the DSP both see: `bytes` (rounded up to 4 KB)
    /// from rpcmem, mapped into the DSP once.
    pub fn shared(&self, bytes: usize) -> Result<Shared> {
        let len = bytes.div_ceil(4096) * 4096;
        // SAFETY: rpcmem_alloc2 returns a fresh mapping of `len` bytes or
        // null.
        let ptr = unsafe { (self.rpc.alloc)(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAGS, len) };
        if ptr.is_null() {
            return Err(format!("rpcmem_alloc2({len}) failed"));
        }
        // SAFETY: ptr came from rpcmem_alloc2.
        let fd = unsafe { (self.rpc.to_fd)(ptr) };
        // SAFETY: the buffer and its fd are live and `len` long.
        let err = unsafe { (self.rpc.mmap)(CDSP_DOMAIN_ID, fd, ptr, 0, len, FASTRPC_MAP_FD) };
        if fd < 0 || err != 0 {
            // SAFETY: not mapped, not used again.
            unsafe { (self.rpc.free)(ptr) };
            return Err(format!("fastrpc_mmap(fd {fd}, {len}): 0x{err:x}"));
        }
        Ok(Shared { rpc: self.rpc, ptr: ptr.cast(), len, fd })
    }

    /// c = a + b on the DSP, in shared buffers (n floats each): only the
    /// three file descriptors and n travel with the call.
    pub fn add_shared(&self, a: &Shared, b: &Shared, c: &mut Shared, n: usize) -> Result<()> {
        assert!(4 * n <= a.len.min(b.len).min(c.len));
        self.call(ADD_SHARED, &[&words(&[a.fd as u32, b.fd as u32, c.fd as u32, n as u32])], &mut [])
    }

    /// Reads `bytes` of `buf` `reps` times on `threads` DSP threads with
    /// HVX loads; returns the DSP's own time for it in microseconds and a
    /// checksum (wrapping sum of the 32-bit words read, every rep). With
    /// `prefetch`, the threads prefetch 16 KB ahead into the L2.
    pub fn read_bw(&self, buf: &Shared, bytes: usize, threads: u32, reps: u32, prefetch: bool) -> Result<(u64, u32)> {
        assert!(bytes <= buf.len);
        let mut out = [0u8; 16];
        self.call(READ_BW, &[&words(&[buf.fd as u32, bytes as u32, threads, reps, prefetch as u32])], &mut [&mut out])?;
        Ok((u64::from_le_bytes(out[..8].try_into().unwrap()), u32::from_le_bytes(out[8..12].try_into().unwrap())))
    }

    /// A Q4_0 matrix (`rows` rows of `blocks.len() / rows` blocks) in
    /// shared memory, in the DSP kernel's layout: groups of 32 rows (the
    /// last padded with zeros); per group and block, four 128-byte vectors
    /// whose 32-bit lane j holds 4 quant bytes of row j (vector k: bytes
    /// 4k..4k+3 of the block), and after every two blocks a vector of their
    /// fp16 scales (dsp/qx_hvx.h).
    pub fn q4_0_matrix(&self, blocks: &[BlockQ4_0], rows: usize) -> Result<DspMatQ4_0> {
        assert!(rows > 0 && blocks.len().is_multiple_of(rows));
        let nb = blocks.len() / rows;
        let mut buf = self.shared(q4_0_bytes(rows, nb))?;
        repack_q4_0(blocks, rows, buf.as_mut_slice::<u8>());
        self.call(REFRESH, &[&words(&[buf.fd as u32, q4_0_bytes(rows, nb) as u32])], &mut [])?;
        Ok(DspMatQ4_0 { buf, rows, nb })
    }

    /// Writes back and drops the DSP's cached lines of `buf`'s first
    /// `bytes`, so the CPU reads what the DSP wrote (and the DSP, later,
    /// what the CPU writes).
    pub fn sync(&self, buf: &Shared, bytes: usize) -> Result<()> {
        assert!(bytes <= buf.len, "{bytes} bytes of a {}-byte buffer", buf.len);
        self.call(REFRESH, &[&words(&[buf.fd as u32, bytes as u32])], &mut [])
    }

    /// Room for an activation of `nb` Q8_0 blocks ([`Dsp::q4_0_gemv`]).
    pub fn q8_0_vector(&self, nb: usize) -> Result<Shared> {
        self.shared(40 * nb)
    }

    /// out = W x on `threads` DSP threads, x already quantized to Q8_0;
    /// `xbuf` from [`Dsp::q8_0_vector`], `out` at least `rows` rounded up
    /// to 32 floats. `fetch`: how each DSP thread gets its next rows
    /// ([`Fetch`]). Returns the DSP's own time in microseconds.
    pub fn q4_0_gemv(&self, w: &DspMatQ4_0, x: &[BlockQ8_0], xbuf: &mut Shared, out: &mut Shared, threads: u32, fetch: Fetch) -> Result<u64> {
        let nb = w.nb;
        assert!(x.len() == nb && xbuf.len >= 40 * nb && out.len >= 4 * w.rows.div_ceil(32) * 32);
        q8_0_layout(x, xbuf.as_mut_slice::<u8>());
        let mut t = [0u8; 8];
        self.call(Q4_0_GEMV, &[&words(&[w.buf.fd as u32, xbuf.fd as u32, out.fd as u32, w.rows as u32, nb as u32, threads, fetch as u32])], &mut [&mut t])?;
        Ok(u64::from_le_bytes(t))
    }

    /// Hands the DSP a model (dsp/model.c's `desc` layout; built by
    /// `model::dsp::DspModel`).
    pub fn model_load(&self, desc: &[u32]) -> Result<()> {
        self.call(MODEL_LOAD, &[&(desc.len() as u32).to_le_bytes(), &words(desc)], &mut [])
    }

    /// One decode step of the loaded model at `pos` on `threads` DSP
    /// threads: the greedy next token and the DSP's time in microseconds.
    /// Bit k of `dma`: product k (q/k/v, wo, gate/up, down, classifier)
    /// fetches its weights by DMA into VTCM ([`Fetch::Dma`]), else by
    /// `l2fetch`.
    pub fn model_decode(&self, pos: u32, threads: u32, dma: u32) -> Result<(u32, u64)> {
        let mut out = [0u8; 16];
        self.call(MODEL_DECODE, &[&words(&[pos, threads, dma])], &mut [&mut out])?;
        Ok((u32::from_le_bytes(out[..4].try_into().unwrap()), u64::from_le_bytes(out[8..].try_into().unwrap())))
    }

    /// A prefill of the loaded model: `n` tokens at positions `pos`.. (their
    /// embeddings and RoPE tables in rows 0..n of the state), the products
    /// on HMX. With `all`, every token's logits, else the last token's.
    /// Returns the greedy token after the last and the DSP's time in
    /// microseconds.
    pub fn model_prefill(&self, pos: u32, n: u32, threads: u32, all: bool) -> Result<(u32, u64)> {
        let mut out = [0u8; 16];
        self.call(MODEL_PREFILL, &[&words(&[pos, n, threads, all as u32])], &mut [&mut out])?;
        Ok((u32::from_le_bytes(out[..4].try_into().unwrap()), u64::from_le_bytes(out[8..].try_into().unwrap())))
    }

    /// A pass of `n` (at most [`MAX_FEW`]) tokens at positions `pos`.. (rows
    /// 0..n of the state, as for [`Dsp::model_prefill`]) with every
    /// token's logits, the products on HVX with each group of weights read
    /// once for all n tokens. Returns the DSP's time in microseconds.
    pub fn model_few(&self, pos: u32, n: u32, threads: u32) -> Result<u64> {
        let mut t = [0u8; 8];
        self.call(MODEL_FEW, &[&words(&[pos, n, threads])], &mut [&mut t])?;
        Ok(u64::from_le_bytes(t))
    }

    /// Hands the DSP a Gemma 4 model (dsp/gemma.c's `desc` layout; built
    /// by `model::dsp::DspModel`). It is held beside [`Dsp::model_load`]'s.
    pub fn gemma_load(&self, desc: &[u32]) -> Result<()> {
        self.call(GEMMA_LOAD, &[&(desc.len() as u32).to_le_bytes(), &words(desc)], &mut [])
    }

    /// A pass of `n` tokens at positions `pos`.. through the loaded Gemma
    /// model (rows 0..n of its state written by the CPU). `flags`:
    /// dsp/gemma.c's `PASS_` bits (HMX products, every token's logits,
    /// streamed attention); `dma` as [`Dsp::model_decode`]'s. Returns the
    /// greedy token after the last (unless every token's logits were made)
    /// and the DSP's time in microseconds.
    pub fn gemma_pass(&self, pos: u32, n: u32, threads: u32, flags: u32, dma: u32) -> Result<(u32, u64)> {
        let mut out = [0u8; 16];
        self.call(GEMMA_PASS, &[&words(&[pos, n, threads, flags, dma])], &mut [&mut out])?;
        Ok((u32::from_le_bytes(out[..4].try_into().unwrap()), u64::from_le_bytes(out[8..].try_into().unwrap())))
    }

    /// Hands the DSP a DFlash2 drafter (dsp/dflash.c's `desc` layout; built
    /// by `model::dsp::DspDrafter`) for the target [`Dsp::gemma_load`] holds.
    pub fn dflash_load(&self, desc: &[u32]) -> Result<()> {
        self.call(DFLASH_LOAD, &[&(desc.len() as u32).to_le_bytes(), &words(desc)], &mut [])
    }

    /// A pass of the loaded drafter: the first `n` tokens of the target's
    /// last pass as context at positions `pos`.., then (bit 0 of `flags`)
    /// the block after them. Returns the DSP's time in microseconds.
    pub fn dflash_pass(&self, pos: u32, n: u32, threads: u32, flags: u32) -> Result<u64> {
        let mut t = [0u8; 8];
        self.call(DFLASH_PASS, &[&words(&[pos, n, threads, flags])], &mut [&mut t])?;
        Ok(u64::from_le_bytes(t))
    }

    /// The decode step's vector math on the DSP (dsp/model.c), for tests:
    /// e^a (op 0) or silu(a)·b (op 1), lengths a multiple of 32.
    pub fn math_test(&self, op: u32, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        assert!(a.len() == b.len() && a.len().is_multiple_of(32));
        let n = a.len() as u32;
        let mut y = vec![0f32; a.len()];
        let bytes = |x: &[f32]| unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), 4 * x.len()) };
        // SAFETY: y's bytes, borrowed mutably for the call.
        let yb = unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<u8>(), 4 * y.len()) };
        self.call(MATH_TEST, &[&words(&[op, n, n, n]), bytes(a), bytes(b)], &mut [yb])?;
        Ok(y)
    }

    /// out = X Wᵀ on the DSP's matrix unit (HMX), for `tokens` rows of X
    /// (each `w.nb` · 32 f32) in `x`; `out` gets `tokens` rows of
    /// `w.rows` rounded up to 32 floats. X and W are rounded to fp16 for
    /// the products. Thread 0 drives HMX while the others dequantize the
    /// weights. Returns the DSP's own time in microseconds.
    pub fn hmx_gemm(&self, w: &DspMatQ4_0, x: &Shared, out: &mut Shared, tokens: usize, threads: u32) -> Result<u64> {
        let stride = w.rows.div_ceil(32) * 32;
        assert!(x.len >= tokens * w.nb * 128 && out.len >= tokens * stride * 4);
        let mut t = [0u8; 8];
        self.call(HMX_GEMM, &[&words(&[w.buf.fd as u32, x.fd as u32, out.fd as u32, w.rows as u32, w.nb as u32, tokens as u32, threads])], &mut [&mut t])?;
        Ok(u64::from_le_bytes(t))
    }

    /// out = X Wᵀ on HMX (dsp/hmx.c's `hmx_product`) for `tokens` rows of
    /// X, any number of them: W is `rows` rows of `nb` blocks in format
    /// `fmt` ([`repack_qx`]'s layout, one HMX takes) at byte `w_off` of `w`; X is `tokens`
    /// rows of `nb` · 32 f32 at byte `x_off` of `x`; out gets `tokens` rows
    /// of `rows` rounded up to 32 f32 at byte `out_off` of `out` (offsets
    /// 128-byte aligned). X and W are rounded to fp16 for the products.
    /// Returns the DSP's own time in microseconds.
    #[allow(clippy::too_many_arguments)]
    pub fn hmx_product(
        &self,
        w: &Shared,
        w_off: usize,
        fmt: DspFormat,
        rows: usize,
        nb: usize,
        x: &Shared,
        x_off: usize,
        out: &Shared,
        out_off: usize,
        tokens: usize,
        threads: u32,
    ) -> Result<u64> {
        self.hmx_product_with(w, w_off, fmt, rows, nb, x, x_off, out, out_off, tokens, threads, false)
    }

    /// [`Dsp::hmx_product`] with weights the CPU has just written (an
    /// attention's K and Vᵀ): the DSP drops its cached copy of them first.
    #[allow(clippy::too_many_arguments)]
    pub fn hmx_product_with(
        &self,
        w: &Shared,
        w_off: usize,
        fmt: DspFormat,
        rows: usize,
        nb: usize,
        x: &Shared,
        x_off: usize,
        out: &Shared,
        out_off: usize,
        tokens: usize,
        threads: u32,
        fresh: bool,
    ) -> Result<u64> {
        let stride = rows.div_ceil(32) * 32;
        let w_bytes = fmt.bytes(rows, nb);
        assert!(w_off + w_bytes <= w.len, "the weights beyond their buffer");
        assert!(x_off + tokens * nb * 128 <= x.len && out_off + tokens * stride * 4 <= out.len, "the activations beyond their buffers");
        let a =
            [w.fd as u32, w_off as u32, fmt as u32, rows as u32, nb as u32, x.fd as u32, x_off as u32, out.fd as u32, out_off as u32, tokens as u32, threads];
        let a: &[u32] = &if fresh { [&a[..], &[w_bytes as u32]].concat() } else { a.to_vec() };
        let mut t = [0u8; 8];
        self.call(HMX_PRODUCT, &[&(a.len() as u32).to_le_bytes(), &words(a)], &mut [&mut t])?;
        Ok(u64::from_le_bytes(t))
    }

    /// The number of 128-byte HVX contexts on the DSP.
    pub fn hvx_units(&self) -> Result<u32> {
        let mut out = [0u8; 4];
        self.call(HVX_UNITS, &[], &mut [&mut out])?;
        Ok(u32::from_le_bytes(out))
    }
}

/// Writes `rows` rows of Q4_0 `blocks` in the DSP kernel's layout
/// ([`Dsp::q4_0_matrix`]) into `out` (at least [`q4_0_bytes`] long).
pub fn repack_q4_0(blocks: &[BlockQ4_0], rows: usize, out: &mut [u8]) {
    repack_pairs(DspFormat::Q4_0, blocks, rows, out, |blk, q| {
        q.iter_mut().enumerate().for_each(|(k, q)| *q = word(&blk.qs, k));
        blk.d
    });
}

/// Q8_0 blocks in the layout the DSP's Q4_0 products read (40 bytes a
/// block, into `out`): the int8 values, then the f32 scales, then each
/// block's sum of values.
pub fn q8_0_layout(x: &[BlockQ8_0], out: &mut [u8]) {
    let nb = x.len();
    for (i, blk) in x.iter().enumerate() {
        for (k, &q) in blk.qs.iter().enumerate() {
            out[QK * i + k] = q as u8;
        }
        out[32 * nb + 4 * i..][..4].copy_from_slice(&f16_to_f32(blk.d).to_le_bytes());
        let sum: i32 = blk.qs.iter().map(|&q| q as i32).sum();
        out[36 * nb + 4 * i..][..4].copy_from_slice(&sum.to_le_bytes());
    }
}

/// Bytes of a Q4_0 matrix in the DSP kernel's layout.
pub fn q4_0_bytes(rows: usize, nb: usize) -> usize {
    DspFormat::Q4_0.bytes(rows, nb)
}

/// The weight formats of the DSP's products (dsp/qx_hvx.h's `F_` enum).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(non_camel_case_types)] // ggml's names
pub enum DspFormat {
    Q4_0 = 0,
    Q5_0 = 1,
    Q8_0 = 2,
    Q4_K = 3,
    Q6_K = 4,
    /// The CPU's own repacked blocks of four rows, in place: products on
    /// HMX only ([`Dsp::hmx_product`]), of a multiple of 32 rows.
    Q4_Kx4 = 5,
    Q6_Kx4 = 6,
    /// A matrix by column (`kernels::columns`) of a multiple of 128 rows and
    /// 256 columns, likewise.
    Columns = 7,
}

impl DspFormat {
    /// The DSP format of a weight, if it has one.
    pub fn of(w: &Weight) -> Option<DspFormat> {
        match w {
            Weight::Q4_0(_) => Some(DspFormat::Q4_0),
            Weight::Q5_0(_) => Some(DspFormat::Q5_0),
            Weight::Q8_0(_) => Some(DspFormat::Q8_0),
            Weight::Q4_K(_) => Some(DspFormat::Q4_K),
            Weight::Q6_K(_) => Some(DspFormat::Q6_K),
            _ => None,
        }
    }

    /// The format of a weight that [`Dsp::hmx_product`] can read as the CPU
    /// has it.
    pub fn in_place(w: &Weight) -> Option<DspFormat> {
        match w {
            Weight::Q4_Kx4(_) => Some(DspFormat::Q4_Kx4),
            Weight::Q6_Kx4(_) => Some(DspFormat::Q6_Kx4),
            _ => None,
        }
    }

    /// Whether it is a K-quant, whose scales are per GGUF block of 8
    /// pieces (dsp/qx_hvx.h's `is_k`).
    fn is_k(self) -> bool {
        matches!(self, DspFormat::Q4_K | DspFormat::Q6_K)
    }

    /// Vectors of 128 bytes per 32-row group of `nb` 32-value pieces
    /// (dsp/qx_hvx.h's `group_vectors`): each piece's quants, and the
    /// scales, one vector per two pieces or five per block.
    pub fn group_vectors(self, nb: usize) -> usize {
        nb * [4, 5, 8, 4, 8][self as usize] + if self.is_k() { nb.div_ceil(8) * 5 } else { nb.div_ceil(2) }
    }

    /// Bytes of a matrix of `rows` rows of `nb` pieces in its DSP layout.
    pub fn bytes(self, rows: usize, nb: usize) -> usize {
        rows.div_ceil(32)
            * match self {
                // The CPU's blocks, eight bands of four rows; and columns.
                DspFormat::Q4_Kx4 => nb * 592,
                DspFormat::Q6_Kx4 => nb * 840,
                DspFormat::Columns => nb * 1040,
                _ => self.group_vectors(nb) * 128,
            }
    }

    /// Whether a descriptor format has an HMX tile dequantizer. The five
    /// formats do (`dsp/hmx_tiles.h`).
    pub fn on_hmx(fmt: u32) -> bool {
        fmt <= DspFormat::Q6_K as u32
    }
}

/// Bytes 4k .. 4k + 4: slot k's word.
fn word(b: &[u8], k: usize) -> [u8; 4] {
    b[4 * k..4 * k + 4].try_into().unwrap()
}

/// Writes a matrix of `rows` rows of `nb` pieces in the DSP's layout of
/// 32-row groups (dsp/qx_hvx.h), a chunk of up to `span` pieces at a time:
/// `chunk(row, b, words)` gives row's 4-byte word in each vector of the
/// chunk that starts at piece b. Rows past the last of a group are zeros.
fn repack_chunks(fmt: DspFormat, rows: usize, nb: usize, span: usize, out: &mut [u8], chunk: impl Fn(usize, usize, &mut [[u8; 4]]) + Sync) {
    // Each group of 32 rows is one contiguous run of chunks: the groups go
    // to the cores in turn (a 1.4 GB model took 20 s on one phone core),
    // each chunk built in a local buffer and written once.
    let group = fmt.group_vectors(nb) * 128;
    let groups = rows.div_ceil(32);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(groups).max(1);
    let chunks = std::sync::Mutex::new(out[..groups * group].chunks_mut(group).enumerate());
    let work = || {
        let most = fmt.group_vectors(span);
        let (mut tile, mut words) = (vec![0u8; most * 128], vec![[0u8; 4]; most]);
        loop {
            let next = chunks.lock().unwrap().next();
            let Some((g, mut out)) = next else { break };
            for b in (0..nb).step_by(span) {
                let v = fmt.group_vectors(span.min(nb - b));
                let (words, tile) = (&mut words[..v], &mut tile[..v * 128]);
                for j in 0..32 {
                    words.fill([0; 4]);
                    if 32 * g + j < rows {
                        chunk(32 * g + j, b, words);
                    }
                    for (v, w) in words.iter().enumerate() {
                        tile[128 * v + 4 * j..][..4].copy_from_slice(w);
                    }
                }
                let (to, rest) = out.split_at_mut(tile.len());
                to.copy_from_slice(tile);
                out = rest;
            }
        }
    };
    std::thread::scope(|s| {
        for _ in 1..threads {
            s.spawn(work);
        }
        work();
    });
}

/// [`repack_chunks`] for the formats whose blocks are one piece with one
/// fp16 scale: `piece(block, words)` writes a row's words of its quant
/// vectors and returns the scale's bits. Two pieces' quants, then their
/// scales in one vector.
fn repack_pairs<B: Sync>(fmt: DspFormat, blocks: &[B], rows: usize, out: &mut [u8], piece: impl Fn(&B, &mut [[u8; 4]]) -> u16 + Sync) {
    let nb = blocks.len() / rows;
    repack_chunks(fmt, rows, nb, 2, out, |r, b, words| {
        let (scales, quants) = words.split_last_mut().unwrap();
        let m = 2.min(nb - b);
        let v = quants.len() / m;
        for (i, q) in quants.chunks_exact_mut(v).enumerate() {
            scales[2 * i..][..2].copy_from_slice(&piece(&blocks[r * nb + b + i], q).to_le_bytes());
        }
    });
}

/// Writes `rows` rows of weight `w` (Q4_0, Q5_0, Q8_0, Q4_K or Q6_K) in
/// the DSP's layout of its format (dsp/qx_hvx.h) into `out` (at least
/// [`DspFormat::bytes`] long). The scales keep the file's precision: fp16
/// ones as they are, the K-quants' d and dmin beside their integer scales.
pub fn repack_qx(w: &Weight, rows: usize, out: &mut [u8]) {
    match w {
        Weight::Q4_0(b) => repack_q4_0(b, rows, out),
        Weight::Q5_0(blocks) => repack_pairs(DspFormat::Q5_0, blocks, rows, out, |blk, words| {
            let qh = u32::from_le_bytes(blk.qh);
            // Bit 8i + k: the fifth bit of slot k's byte i, value 4k + i.
            let mut hb = 0u32;
            for k in 0..8 {
                for i in 0..4 {
                    hb |= (qh >> (4 * k + i) & 1) << (8 * i + k);
                }
            }
            for (k, o) in words[..4].iter_mut().enumerate() {
                *o = word(&blk.qs, k);
            }
            words[4] = hb.to_le_bytes();
            blk.d
        }),
        Weight::Q8_0(blocks) => repack_pairs(DspFormat::Q8_0, blocks, rows, out, |blk, words| {
            // Values + 128 as unsigned bytes (dsp/qx_hvx.h).
            let q: [u8; 32] = blk.qs.map(|v| (v as u8) ^ 0x80);
            words.iter_mut().enumerate().for_each(|(k, o)| *o = word(&q, k));
            blk.d
        }),
        Weight::Q4_K(blocks) => {
            let nb = blocks.len() * 8 / rows;
            repack_chunks(DspFormat::Q4_K, rows, nb, 8, out, |r, b, words| {
                let blk = &blocks[(r * nb + b) / 8];
                let (d, m) = (blk.d.to_le_bytes(), blk.dmin.to_le_bytes());
                words[0] = [d[0], d[1], m[0], m[1]];
                for j in 0..8 {
                    let (sc, m) = crate::quant::q4_k_scale_min(&blk.scales, j);
                    words[1 + j / 2][2 * (j % 2)..][..2].copy_from_slice(&[sc, m]);
                    // Values 32j .. 32j + 32 (crate::quant::q4_k_values's
                    // order), without decoding the rest of the block.
                    let q = |i: usize| (blk.qs[32 * (j / 2) + i] >> (4 * (j % 2))) & 0x0F;
                    // Byte i: value i in the low nibble, value i + 16 in the high.
                    let nib: [u8; 16] = std::array::from_fn(|i| q(i) | q(i + 16) << 4);
                    words[5 + 4 * j..][..4].iter_mut().enumerate().for_each(|(k, o)| *o = word(&nib, k));
                }
            });
        }
        Weight::Q6_K(blocks) => {
            let nb = blocks.len() * 8 / rows;
            repack_chunks(DspFormat::Q6_K, rows, nb, 8, out, |r, b, words| {
                let blk = &blocks[(r * nb + b) / 8];
                words[0][..2].copy_from_slice(&blk.d.to_le_bytes());
                for j in 0..8 {
                    let s = [blk.scales[2 * j] as u8, blk.scales[2 * j + 1] as u8];
                    words[1 + j / 2][2 * (j % 2)..][..2].copy_from_slice(&s);
                    // Values 32j .. 32j + 32 (crate::quant::q6_k_values's
                    // order), without decoding the rest of the block.
                    let (n, k) = (j / 4, j % 4);
                    let q: [u8; 32] = std::array::from_fn(|l| {
                        let lo = (blk.ql[64 * n + l + 32 * (k % 2)] >> (4 * (k / 2))) & 0x0F;
                        let hi = (blk.qh[32 * n + l] >> (2 * k)) & 3;
                        ((lo | (hi << 4)) as i8 - 32) as u8
                    });
                    words[5 + 8 * j..][..8].iter_mut().enumerate().for_each(|(k, o)| *o = word(&q, k));
                }
            });
        }
        _ => panic!("{} has no DSP layout", w.format_name()),
    }
}

/// u32 scalars as the bytes of one argument buffer.
fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A Q4_0 matrix in the DSP's layout ([`Dsp::q4_0_matrix`]).
pub struct DspMatQ4_0 {
    buf: Shared,
    pub rows: usize,
    pub nb: usize,
}

impl DspMatQ4_0 {
    /// Bytes the kernel reads per product.
    pub fn bytes(&self) -> usize {
        q4_0_bytes(self.rows, self.nb)
    }
}

/// How the DSP's matrix product gets its weights from DRAM (dsp/dsp.h).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fetch {
    /// Plain vector loads.
    None = 0,
    /// `l2fetch` of the next two row groups into the L2 while two are
    /// computed.
    L2 = 1,
    /// DMA of the next two row groups into the thread's slot in VTCM.
    Dma = 2,
}

/// A buffer the CPU and the DSP share ([`Dsp::shared`]).
pub struct Shared {
    rpc: &'static Rpc,
    ptr: *mut u8,
    len: usize,
    fd: c_int,
}

impl Shared {
    /// The buffer's file descriptor: how the DSP finds it.
    pub fn fd(&self) -> u32 {
        self.fd as u32
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_slice<T: Copy>(&self) -> &[T] {
        // SAFETY: `len` bytes, page-aligned; T is plain data.
        unsafe { std::slice::from_raw_parts(self.ptr.cast(), self.len / size_of::<T>()) }
    }
    pub fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        // SAFETY: as above, borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast(), self.len / size_of::<T>()) }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: mapped by us, not used after this.
        unsafe {
            (self.rpc.munmap)(CDSP_DOMAIN_ID, self.fd, self.ptr.cast(), self.len);
            (self.rpc.free)(self.ptr.cast());
        }
    }
}

impl Drop for Dsp {
    fn drop(&mut self) {
        // SAFETY: the handle is ours and not used after this.
        unsafe { (self.rpc.close)(self.handle) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A program of dsp/sim/ built with the Hexagon SDK's clang, to run on
    /// its simulator on the PC: `run(args)` returns its output. None where
    /// there is no SDK (or on the phone). hexagon-sim wants
    /// libncurses.so.5 / libtinfo.so.5; where only .so.6 exist, links to
    /// them go in the build directory.
    #[cfg(not(target_os = "android"))]
    fn sim_program(name: &str) -> Option<impl Fn(&[&str]) -> String> {
        use std::path::PathBuf;
        use std::process::Command;
        let sdk =
            std::env::var("HEXAGON_SDK_ROOT").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap()).join(".hexagon-sdk/6.4.0.2"));
        let bin = sdk.join("tools/HEXAGON_Tools/19.0.04/Tools/bin");
        if !bin.join("hexagon-sim").exists() {
            return None;
        }
        let dir = std::env::temp_dir().join(format!("aether-sim-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join(name);
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("dsp/sim/{name}.c"));
        let st = Command::new(bin.join("hexagon-clang"))
            .args(["-O2", "-mv79", "-mhvx", "-mhvx-length=128B", "-mhmx", "-Wall", "-Werror"])
            .arg(format!("-I{}", sdk.join("incs/stddef").display()))
            .arg(&src)
            .arg("-o")
            .arg(&exe)
            .arg("-lhexagon")
            .status()
            .unwrap();
        assert!(st.success(), "hexagon-clang failed on {}", src.display());
        for lib in ["libncurses", "libtinfo"] {
            let six = Path::new("/usr/lib/x86_64-linux-gnu").join(format!("{lib}.so.6"));
            if six.exists() {
                let _ = std::os::unix::fs::symlink(six, dir.join(format!("{lib}.so.5")));
            }
        }
        Some(move |args: &[&str]| {
            let out = Command::new(bin.join("hexagon-sim"))
                .arg("-mv79")
                .arg(&exe)
                .arg("--")
                .args(args)
                .env("LD_LIBRARY_PATH", &dir)
                .current_dir(&dir)
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout).into_owned();
            assert!(out.status.success() && text.contains("ok\n"), "{name} on the simulator: {text}{}", String::from_utf8_lossy(&out.stderr));
            text
        })
    }

    /// The DSP's products for 1 to 8 tokens at once (`qx_rows_n_on`,
    /// dsp/qx_hvx.h) in every format, run on the Hexagon simulator: the
    /// goldens' llama.cpp bytes in our layout ([`repack_qx`]) and each
    /// token's x quantized by our Q8_0 quantizer (llama.cpp's bytes),
    /// against dequant(X_q8_0) @ dequant(W)ᵀ in float64 (`out_<fmt>_b`),
    /// 1 (by `qx_pair_rows`, two groups at once), 3 and 8 tokens a call.
    #[cfg(not(target_os = "android"))]
    #[test]
    fn sim_qx_rows_n_matches_reference() {
        use crate::weight::Store;
        let (Some(root), Some(root_k)) = (crate::testutil::golden("quant_batch"), crate::testutil::golden("quant_k")) else { return };
        let Some(run) = sim_program("rows_n") else { return };
        let dir_out = std::env::temp_dir().join(format!("aether-sim-{}-rows_n", std::process::id()));
        let check = |dir: &Path, name: &str, w: Weight, rows: usize| {
            let (xs, xv) = crate::testutil::read_npy(&dir.join("x.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join(format!("out_{name}_b.npy")));
            let (tokens, cols) = (xs[0], xs[1]);
            let (nb, fmt) = (cols / QK, DspFormat::of(&w).unwrap());
            let mut wb = vec![0u8; fmt.bytes(rows, nb)];
            repack_qx(&w, rows, &mut wb);
            let mut x = vec![0u8; tokens * 40 * nb];
            for (t, row) in xv.chunks_exact(cols).enumerate() {
                let mut q = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; nb];
                crate::quant::quantize_q8_0(row, &mut q);
                q8_0_layout(&q, &mut x[t * 40 * nb..(t + 1) * 40 * nb]);
            }
            let (wp, xp, op) = (dir_out.join("w.bin"), dir_out.join("x.bin"), dir_out.join("out.bin"));
            std::fs::write(&wp, &wb).unwrap();
            std::fs::write(&xp, &x).unwrap();
            for per in [1, 3, 8] {
                run(&[
                    wp.to_str().unwrap(),
                    xp.to_str().unwrap(),
                    op.to_str().unwrap(),
                    &rows.to_string(),
                    &nb.to_string(),
                    &tokens.to_string(),
                    &per.to_string(),
                    &(fmt as u32).to_string(),
                ]);
                let got: Vec<f32> = std::fs::read(&op).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
                let (_, rel) = crate::testutil::max_errors(&got, &want);
                assert!(rel < 1e-6 * (cols as f32).sqrt().max(4.0), "{} {name}, {per} tokens a call: rel {rel:.2e}", dir.display());
            }
        };
        let dirs = |r: &Path| std::fs::read_dir(r).unwrap().map(|e| e.unwrap().path()).collect::<Vec<_>>();
        let mut cases = 0;
        for dir in dirs(&root) {
            let (ws, _) = crate::testutil::read_npy(&dir.join("w.npy"));
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            check(&dir, "q4_0", Weight::Q4_0(Store::Owned(crate::quant::blocks_from_bytes(&bytes("q4_0")))), ws[0]);
            check(&dir, "q5_0", Weight::Q5_0(Store::Owned(crate::quant::blocks_from_bytes(&bytes("q5_0")))), ws[0]);
            check(&dir, "q8_0", Weight::Q8_0(Store::Owned(crate::quant::blocks_from_bytes(&bytes("q8_0")))), ws[0]);
            cases += 1;
        }
        for dir in dirs(&root_k) {
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            let (ds, _) = crate::testutil::read_npy(&dir.join("deq_q4_k.npy"));
            check(&dir, "q4_k", Weight::Q4_K(Store::Owned(crate::quant::blocks_from_bytes(&bytes("q4_k")))), ds[0]);
            check(&dir, "q6_k", Weight::Q6_K(Store::Owned(crate::quant::blocks_from_bytes(&bytes("q6_k")))), ds[0]);
            cases += 1;
        }
        let _ = std::fs::remove_dir_all(&dir_out);
        assert!(cases >= 20, "only {cases} golden cases");
    }

    /// The K/V cache's f16 store and load (`dsp/f16_hvx.h`) against numpy
    /// `astype(float16)`: the stored bits, the scalar store used for one
    /// element, and the lane order of the load (element i comes back in
    /// lane i). Includes values on a half-ulp boundary. HVX stores −0 as
    /// +0; numpy keeps the sign, and that one lane is checked on its own.
    #[cfg(not(target_os = "android"))]
    #[test]
    fn sim_f16_kv_convert_matches_numpy() {
        let Some(run) = sim_program("f16cvt") else { return };
        let py = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/.venv/bin/python");
        assert!(py.exists(), "numpy venv is missing at {}", py.display());
        let mut vals = vec![
            0.0f32,
            1.0,
            -1.0,
            0.5,
            -0.5,
            0.1,
            -0.1,
            std::f32::consts::PI,
            100.0,
            -100.0,
            65504.0,
            65520.0,
            -65504.0,
            -65520.0,
            1.0 + 2f32.powi(-11),
            1.0 + 3.0 * 2f32.powi(-11),
            -(1.0 + 2f32.powi(-11)),
            -(1.0 + 3.0 * 2f32.powi(-11)),
            2f32.powi(-25),
            3.0 * 2f32.powi(-25),
            1e-8,
            -1e-8,
        ];
        // −0 is the known miss. It sits at a fixed lane so the rest of the
        // vector still has to match numpy bit for bit.
        let neg0 = vals.len();
        vals.push(-0.0);
        for i in 0..200 {
            vals.push(((i * 17) % 50) as f32 - 25.0 + (i as f32) * 0.013);
        }
        let n = vals.len().div_ceil(64) * 64;
        vals.resize(n, 0.0);
        let dir = std::env::temp_dir().join(format!("aether-sim-{}-f16cvt", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (inp, outp, want_h, want_f) = (dir.join("in.bin"), dir.join("out.bin"), dir.join("h.bin"), dir.join("f.bin"));
        std::fs::write(&inp, vals.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        let script = "import numpy as np, sys\nx = np.fromfile(sys.argv[1], dtype='<f4')\nh = x.astype(np.float16)\nh.view(np.uint16).tofile(sys.argv[2])\nh.astype(np.float32).tofile(sys.argv[3])\n";
        let st =
            std::process::Command::new(&py).args(["-c", script, inp.to_str().unwrap(), want_h.to_str().unwrap(), want_f.to_str().unwrap()]).status().unwrap();
        assert!(st.success(), "numpy f16 reference failed");
        run(&[inp.to_str().unwrap(), outp.to_str().unwrap(), &n.to_string()]);
        let raw = std::fs::read(&outp).unwrap();
        let (vec_b, rest) = raw.split_at(n * 2);
        let (sca_b, back_b) = rest.split_at(n * 2);
        let u16s = |b: &[u8]| b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>();
        let f32s = |b: &[u8]| b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<_>>();
        let (got_v, got_s, got_back) = (u16s(vec_b), u16s(sca_b), f32s(back_b));
        let (want, want_back) = (u16s(&std::fs::read(&want_h).unwrap()), f32s(&std::fs::read(&want_f).unwrap()));
        assert_eq!(want[neg0], 0x8000, "numpy should keep the sign of −0");
        for i in 0..n {
            let (wv, wb) = if i == neg0 { (0u16, 0.0f32) } else { (want[i], want_back[i]) };
            assert_eq!(got_v[i], wv, "vector store lane {i}: input {}", vals[i]);
            assert_eq!(got_s[i], wv, "scalar store lane {i}: input {}", vals[i]);
            assert_eq!(got_back[i].to_bits(), wb.to_bits(), "load lane {i}: input {}", vals[i]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Gemma 4's element-wise steps on HVX (`dsp/gemma_hvx.h`, plan step
    /// C3) on the Hexagon simulator, against the numpy goldens of
    /// tools/gen_kernels.py that the CPU's and GPU's kernels pass: GELU-tanh
    /// × up, soft-cap 30, RMSNorm without gain per head (head sizes 256 and
    /// 512; the DSP's heads are whole vectors), q/k norm with gain + RoPE on
    /// the first pairs + q × √hs and v's plain norm, and the post-norm add
    /// with a scale. Bounds as the CPU's: 1e-6 of the largest value for the
    /// element-wise steps, 1e-5 for the norms (their sums run in another
    /// order).
    #[cfg(not(target_os = "android"))]
    #[test]
    fn sim_gemma_elementwise_matches_numpy() {
        let Some(root) = crate::testutil::golden("kernels") else { return };
        let Some(run) = sim_program("gemma_ew") else { return };
        let dir = std::env::temp_dir().join(format!("aether-sim-{}-gemma_ew", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let arr = |d: &Path, n: &str| crate::testutil::read_npy(&d.join(format!("{n}.npy"))).1;
        // Rows of n floats, each padded with zeros to whole vectors.
        let padded = |v: &[f32], n: usize| -> Vec<u8> {
            v.chunks(n).flat_map(|r| r.iter().copied().chain(std::iter::repeat_n(0.0, n.div_ceil(32) * 32 - n))).flat_map(f32::to_le_bytes).collect()
        };
        let unpad = |b: &[u8], n: usize| -> Vec<f32> {
            let f: Vec<f32> = b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            f.chunks(n.div_ceil(32) * 32).flat_map(|r| r[..n].to_vec()).collect()
        };
        let file = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).unwrap();
            p.to_str().unwrap().to_string()
        };
        let out = dir.join("out.bin");
        let o = out.to_str().unwrap().to_string();
        let cases = |prefix: &str| {
            let mut v: Vec<_> =
                std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().path()).filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with(prefix)).collect();
            v.sort();
            v
        };
        let mut n_cases = 0;
        let mut check = |d: &Path, got: &[f32], want: &[f32], bound: f32| {
            let (_, rel) = crate::testutil::max_errors(got, want);
            assert!(rel < bound, "{}: rel {rel:.2e}", d.display());
            n_cases += 1;
        };
        for d in cases("gelu_") {
            let (g, u, want) = (arr(&d, "gate"), arr(&d, "up"), arr(&d, "out"));
            let n = g.len();
            run(&["gelu", &file("g.bin", &padded(&g, n)), &file("u.bin", &padded(&u, n)), &o, &n.to_string()]);
            check(&d, &unpad(&std::fs::read(&out).unwrap(), n), &want, 1e-6);
        }
        for d in cases("softcap_") {
            let (x, want) = (arr(&d, "x"), arr(&d, "out"));
            let n = x.len();
            run(&["softcap", &file("x.bin", &padded(&x, n)), &o, &n.to_string(), "30"]);
            check(&d, &unpad(&std::fs::read(&out).unwrap(), n), &want, 1e-6);
        }
        for d in cases("plainnorm_") {
            let name = d.file_name().unwrap().to_str().unwrap().to_string();
            let hs: usize = name.rsplit('x').next().unwrap().parse().unwrap();
            if !hs.is_multiple_of(32) {
                continue;
            }
            let (x, want) = (arr(&d, "x"), arr(&d, "out"));
            run(&["norm", &file("x.bin", &padded(&x, hs)), &o, &(x.len() / hs).to_string(), &hs.to_string(), "1e-6"]);
            check(&d, &unpad(&std::fs::read(&out).unwrap(), hs), &want, 1e-5);
        }
        for d in cases("qknorm_") {
            let name = d.file_name().unwrap().to_str().unwrap().to_string();
            let mut it = name.trim_start_matches("qknorm_").split('_');
            let (hs, pairs): (usize, usize) = (it.next().unwrap().parse().unwrap(), it.next().unwrap().parse().unwrap());
            let q = arr(&d, "q");
            let nq = q.len() / hs;
            let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let args = [
                file("q.bin", &bytes(&q)),
                file("k.bin", &bytes(&arr(&d, "k"))),
                file("v.bin", &bytes(&arr(&d, "v"))),
                file("qn.bin", &bytes(&arr(&d, "qn"))),
                file("kn.bin", &bytes(&arr(&d, "kn"))),
                file("rot.bin", &bytes(&arr(&d, "rot"))),
            ];
            let mut a: Vec<&str> = vec!["qknorm"];
            a.extend(args.iter().map(|s| s.as_str()));
            let (nq_s, hs_s, pairs_s) = (nq.to_string(), hs.to_string(), pairs.to_string());
            a.extend([o.as_str(), &nq_s, &hs_s, &pairs_s, "1e-6"]);
            run(&a);
            let got: Vec<f32> = std::fs::read(&out).unwrap().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            check(&d, &got[..nq * hs], &arr(&d, "q_out"), 1e-5);
            check(&d, &got[nq * hs..(nq + 1) * hs], &arr(&d, "k_out"), 1e-5);
            check(&d, &got[(nq + 1) * hs..], &arr(&d, "v_out"), 1e-5);
        }
        for d in cases("normadd_") {
            let (x, t, w, want) = (arr(&d, "x"), arr(&d, "t"), arr(&d, "w"), arr(&d, "out"));
            let (n, scale) = (w.len(), arr(&d, "scale")[0]);
            run(&[
                "normadd",
                &file("x.bin", &padded(&x, n)),
                &file("t.bin", &padded(&t, n)),
                &file("w.bin", &padded(&w, n)),
                &o,
                &(x.len() / n).to_string(),
                &n.to_string(),
                &scale.to_string(),
                "1e-6",
            ]);
            check(&d, &unpad(&std::fs::read(&out).unwrap(), n), &want, 1e-5);
        }
        // The same step as six threads share it in decode, with the next
        // norm: the reference has that one as Q8_0 (codes and f32 scales),
        // so it must lie within half a step of them, and a little for the
        // scales' rounding.
        for d in cases("normaddq_") {
            let (x, t, w, g, want) = (arr(&d, "x"), arr(&d, "t"), arr(&d, "w"), arr(&d, "g"), arr(&d, "out"));
            let (n, scale) = (w.len(), arr(&d, "scale")[0]);
            run(&[
                "normpart",
                &file("x.bin", &padded(&x, n)),
                &file("t.bin", &padded(&t, n)),
                &file("w.bin", &padded(&w, n)),
                &file("g.bin", &padded(&g, n)),
                &o,
                &(x.len() / n).to_string(),
                &n.to_string(),
                &scale.to_string(),
                "1e-6",
                "6",
            ]);
            let got = unpad(&std::fs::read(&out).unwrap(), n);
            let parts: Vec<&[f32]> = got.chunks_exact(x.len()).collect();
            check(&d, parts[0], &want, 1e-5);
            assert!(parts[0] == parts[1] && parts[2] == parts[3], "{}: the in-place or separate form differs", d.display());
            let (qn, dn) = (arr(&d, "qn"), arr(&d, "dn"));
            for (i, v) in parts[2].iter().enumerate() {
                let step = dn[i / 32];
                assert!((v - qn[i] * step).abs() <= 0.6 * step, "{}: next norm at {i}: {v}, want {} x {step}", d.display(), qn[i]);
            }
        }
        for d in cases("plefinish_") {
            let (p, t, g, want) = (arr(&d, "p"), arr(&d, "t"), arr(&d, "g"), arr(&d, "out"));
            let n = g.len();
            run(&[
                "plefinish",
                &file("p.bin", &padded(&p, n)),
                &file("t.bin", &padded(&t, n)),
                &file("g.bin", &padded(&g, n)),
                &o,
                &(p.len() / n).to_string(),
                &n.to_string(),
                &arr(&d, "cs")[0].to_string(),
                "1e-6",
            ]);
            check(&d, &unpad(&std::fs::read(&out).unwrap(), n), &want, 1e-5);
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert!(n_cases >= 42, "only {n_cases} cases");
    }

    /// A prompt's attention on HMX (dsp/hmx_attn.h) on the simulator's
    /// matrix unit, against the numpy goldens the HVX attention is held to
    /// (`sim_gemma_attention_matches_numpy`): causal and sliding-window, head
    /// sizes 64 to 512, several K/V heads, up to 1100 positions. On one hardware
    /// thread and (every third case) on four, all the simulator has HVX for.
    #[cfg(not(target_os = "android"))]
    #[test]
    fn sim_hmx_attention_matches_numpy() {
        let Some(root) = crate::testutil::golden("kernels") else { return };
        let Some(run) = sim_program("hmx_attn") else { return };
        let dir = std::env::temp_dir().join(format!("aether-sim-{}-hmx_attn", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // (name, case dir, [heads, kv heads, head size, first position, tokens, positions, window])
        let mut cases = Vec::new();
        let mut dirs: Vec<_> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().path()).collect();
        dirs.sort();
        for d in dirs {
            let name = d.file_name().unwrap().to_str().unwrap().to_string();
            let (rest, windowed) = match (name.strip_prefix("attention_causal_"), name.strip_prefix("gemma_window_")) {
                (Some(r), _) => (r, false),
                (_, Some(r)) => (r, true),
                _ => continue,
            };
            let (shape, tail) = rest.split_once("_p").unwrap();
            let (tail, w) = if windowed { tail.split_once("_w").unwrap() } else { (tail, "0") };
            let (pos0, nt) = tail.split_once("_t").unwrap();
            let s: Vec<usize> = shape.split('x').map(|s| s.parse().unwrap()).collect();
            let (pos0, nt, w): (usize, usize, usize) = (pos0.parse().unwrap(), nt.parse().unwrap(), w.parse().unwrap());
            if s[2] % 64 == 0 && pos0 + nt <= 1100 {
                cases.push((name, d, [s[0], s[1], s[2], pos0, nt, pos0 + nt, w]));
            }
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let worst = std::sync::Mutex::new((0.0f32, String::new()));
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some((name, d, [nh, nkv, hs, pos0, nt, npos, window])) = cases.get(i) else { break };
                        let sub = dir.join(name);
                        std::fs::create_dir_all(&sub).unwrap();
                        let arr = |n: &str| crate::testutil::read_npy(&d.join(format!("{n}.npy"))).1;
                        let file = |n: &str, v: &[f32]| {
                            let p = sub.join(n);
                            std::fs::write(&p, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                            p.to_str().unwrap().to_string()
                        };
                        let (v, want) = (arr("v"), arr("out"));
                        let vmax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                        let out = sub.join("out.bin");
                        let mut args = vec![file("q.bin", &arr("q")), file("k.bin", &arr("k")), file("v.bin", &v), out.to_str().unwrap().to_string()];
                        args.extend([nt, nh, nkv, hs, pos0, npos, window].map(|x| x.to_string()));
                        args.push(if i % 3 == 0 { "4" } else { "1" }.to_string());
                        run(&args.iter().map(String::as_str).collect::<Vec<_>>());
                        let got: Vec<f32> = std::fs::read(&out).unwrap().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                        let (abs, _) = crate::testutil::max_errors(&got, &want);
                        assert!(abs <= 4.0 * 2f32.powi(-11) * vmax, "{name}: abs {abs:.2e}, {:.2e} of max |v|", abs / vmax);
                        let mut w = worst.lock().unwrap();
                        if abs / vmax > w.0 {
                            *w = (abs / vmax, name.clone());
                        }
                    }
                });
            }
        });
        let _ = std::fs::remove_dir_all(&dir);
        let (windows, big) = (cases.iter().filter(|c| c.2[6] > 0).count(), cases.iter().filter(|c| c.2[2] >= 256).count());
        let (worst, at) = worst.into_inner().unwrap();
        println!(
            "HMX attention on the simulator: {} cases ({windows} windowed, {big} at head size 256 / 512), worst {worst:.2e} of max |v| ({at})",
            cases.len()
        );
        assert!(cases.len() >= 10 && windows >= 2 && big >= 4, "only {} cases", cases.len());
    }

    /// LFM3's short convolution and output gate on HVX (dsp/gemma_hvx.h),
    /// against the numpy goldens: the goldens' u as B⊙x (B = u, C = x = 1),
    /// the taps transposed to [tap][channel], the state carried, and the
    /// gate on the 64/128-wide cases.
    #[cfg(not(target_os = "android"))]
    #[test]
    fn sim_lfm3_conv_matches_numpy() {
        let Some(root) = crate::testutil::golden("kernels") else { return };
        let Some(run) = sim_program("gemma_conv") else { return };
        let dir = std::env::temp_dir().join(format!("aether-sim-{}-gemma_conv", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let arr = |d: &Path, n: &str| crate::testutil::read_npy(&d.join(format!("{n}.npy"))).1;
        let file = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).unwrap();
            p.to_str().unwrap().to_string()
        };
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let out = dir.join("out.bin");
        let state_out = dir.join("state_out.bin");
        let (o, so) = (out.to_str().unwrap().to_string(), state_out.to_str().unwrap().to_string());
        let run_cmd = |args: &[&str]| {
            run(args);
        };
        let cases = |prefix: &str| {
            let mut v: Vec<_> =
                std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().path()).filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with(prefix)).collect();
            v.sort();
            v
        };
        let mut n_cases = 0;
        for d in cases("shortconv_") {
            let name = d.file_name().unwrap().to_str().unwrap().to_string();
            let f: Vec<usize> =
                name["shortconv_d".len()..].split('_').enumerate().map(|(i, x)| if i == 0 { x.parse().unwrap() } else { x[1..].parse().unwrap() }).collect();
            let (dim, width, t) = (f[0], f[1], f[2]);
            if !dim.is_multiple_of(32) {
                continue;
            }
            let (u, w, state, want, end) = (arr(&d, "u"), arr(&d, "weight"), arr(&d, "state"), arr(&d, "out"), arr(&d, "state_out"));
            // B = u, C = x = 1, interleaved per token.
            let mut x = vec![0.0f32; t * 3 * dim];
            for i in 0..t {
                x[i * 3 * dim..i * 3 * dim + dim].copy_from_slice(&u[i * dim..(i + 1) * dim]);
                x[i * 3 * dim + dim..(i + 1) * 3 * dim].fill(1.0);
            }
            let mut taps = vec![0.0f32; width * dim];
            for ch in 0..dim {
                for k in 0..width {
                    taps[k * dim + ch] = w[ch * width + k];
                }
            }
            run_cmd(&[
                "conv",
                &file("u.bin", &bytes(&x)),
                &file("taps.bin", &bytes(&taps)),
                &file("state.bin", &bytes(&state)),
                &o,
                &so,
                &t.to_string(),
                &dim.to_string(),
                &width.to_string(),
            ]);
            let got: Vec<f32> = std::fs::read(&out).unwrap().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            let got_state: Vec<f32> = std::fs::read(&state_out).unwrap().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            let (_, rel) = crate::testutil::max_errors(&got, &want);
            assert!(rel < 1e-5, "{name}: out rel {rel:.2e}");
            let (_, rel) = crate::testutil::max_errors(&got_state, &end);
            assert!(rel < 1e-5, "{name}: state rel {rel:.2e}");
            n_cases += 1;
        }
        for d in cases("gate_") {
            let name = d.file_name().unwrap().to_str().unwrap().to_string();
            let f: Vec<usize> = name["gate_".len()..].split('x').map(|x| x.parse().unwrap()).collect();
            let (heads, hs) = (f[0], f[1]);
            if !hs.is_multiple_of(32) {
                continue;
            }
            let (x, g, want) = (arr(&d, "x"), arr(&d, "gates"), arr(&d, "out"));
            run_cmd(&["gate", &file("x.bin", &bytes(&x)), &file("g.bin", &bytes(&g)), &o, &heads.to_string(), &hs.to_string()]);
            let got: Vec<f32> = std::fs::read(&out).unwrap().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            let (_, rel) = crate::testutil::max_errors(&got, &want);
            assert!(rel < 1e-6, "{name}: gate rel {rel:.2e}");
            n_cases += 1;
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert!(n_cases >= 10, "only {n_cases} cases");
    }

    /// Gemma 4's attention on HVX (`dsp/gemma_attn.h`, what dsp/gemma.c
    /// runs) on the Hexagon simulator against the numpy goldens of
    /// tools/gen_kernels.py: the causal cases with head sizes 64 to 512
    /// (eight query heads on one K/V head at 256 and 512) and the
    /// sliding-window cases (`window_attention_<hs>_n<n>_p<pos>_w<w>`, one
    /// head at `pos` seeing `pos − w + 1 ..= pos`). Each case both ways the
    /// DSP reads its f16 cache: from DDR, and by blocks of 64 positions and
    /// of the block size the phone uses (256, or 128 at head size 512),
    /// partials merged. The bound is the GPU's for its f16 prompt shaders:
    /// 4 · 2⁻¹¹ of the largest |v|, since keys and values are f16 here.
    #[cfg(not(target_os = "android"))]
    #[test]
    fn sim_gemma_attention_matches_numpy() {
        let Some(root) = crate::testutil::golden("kernels") else { return };
        let Some(run) = sim_program("gemma_attn") else { return };
        let dir = std::env::temp_dir().join(format!("aether-sim-{}-gemma_attn", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut dirs: Vec<_> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().path()).collect();
        dirs.sort();
        // (name, case dir, (heads, kv heads, head size, first position, tokens, positions, window))
        let mut cases = Vec::new();
        for d in &dirs {
            let name = d.file_name().unwrap().to_str().unwrap().to_string();
            let case = if let Some(rest) = name.strip_prefix("attention_causal_") {
                let (shape, tail) = rest.split_once("_p").unwrap();
                let (pos0, nt) = tail.split_once("_t").unwrap();
                let s: Vec<usize> = shape.split('x').map(|s| s.parse().unwrap()).collect();
                let (pos0, nt): (usize, usize) = (pos0.parse().unwrap(), nt.parse().unwrap());
                (s[0], s[1], s[2], pos0, nt, pos0 + nt, 0)
            } else if let Some(rest) = name.strip_prefix("window_attention_") {
                let f: Vec<&str> = rest.split('_').collect();
                (1, 1, f[0].parse().unwrap(), f[2][1..].parse().unwrap(), 1, f[1][1..].parse().unwrap(), f[3][1..].parse().unwrap())
            } else {
                continue;
            };
            // Whole f16 vectors only; the longest contexts are left to the
            // phone (the simulator takes minutes over them).
            if case.2 % 64 == 0 && case.5 <= 1100 {
                cases.push((name, d.clone(), case));
            }
        }
        // One simulator per case takes 3-30 s; run several at once.
        let next = std::sync::atomic::AtomicUsize::new(0);
        let worst = std::sync::Mutex::new(0.0f32);
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some((name, d, (nh, nkv, hs, pos0, nt, npos, window))) = cases.get(i) else { break };
                        let sub = dir.join(name);
                        std::fs::create_dir_all(&sub).unwrap();
                        let file = |n: &str, v: &[f32]| {
                            let p = sub.join(n);
                            std::fs::write(&p, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                            p.to_str().unwrap().to_string()
                        };
                        let arr = |n: &str| crate::testutil::read_npy(&d.join(format!("{n}.npy"))).1;
                        let (q, k, v, want) = (arr("q"), arr("k"), arr("v"), arr("out"));
                        let vmax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                        let (qf, kf, vf) = (file("q.bin", &q), file("k.bin", &k), file("v.bin", &v));
                        let out = sub.join("out.bin");
                        let o = out.to_str().unwrap();
                        for block in [64, if *hs >= 512 { 128 } else { 256 }] {
                            let a = [*nt, *nh, *nkv, *hs, *pos0, *npos, *window, block].map(|x| x.to_string());
                            let mut args = vec![qf.as_str(), kf.as_str(), vf.as_str(), o];
                            args.extend(a.iter().map(String::as_str));
                            run(&args);
                            let got: Vec<f32> = std::fs::read(&out).unwrap().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                            let n = nt * nh * hs;
                            for (path, part) in [("DDR", &got[..n]), ("blocks", &got[n..])] {
                                let (abs, _) = crate::testutil::max_errors(part, &want);
                                assert!(abs <= 4.0 * 2f32.powi(-11) * vmax, "{name}, {path}, block {block}: abs {abs:.2e}, {:.2e} of max |v|", abs / vmax);
                                let mut w = worst.lock().unwrap();
                                *w = w.max(abs / vmax);
                            }
                        }
                    }
                });
            }
        });
        let tested = cases.len();
        let windows = cases.iter().filter(|c| c.2.6 > 0).count();
        let big = cases.iter().filter(|c| c.2.2 >= 256).count();
        let worst = worst.into_inner().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        println!("gemma attention on the simulator: {tested} cases ({windows} windowed, {big} at head size 256 / 512), worst {worst:.2e} of max |v|");
        assert!(tested >= 40 && windows >= 16 && big >= 10, "only {tested} cases, {windows} windowed, {big} large");
    }

    /// HMX weight tiles (`dsp/hmx_tiles.h`) for Q4_0, Q5_0, Q8_0, Q4_K and
    /// Q6_K against llama.cpp's gguf-py dequantizer, cast to float16 with
    /// numpy. The simulator does not run HMX; this checks the tiles the
    /// matrix unit would multiply. Relative tolerance is 2e-3, about two
    /// float16 ulps: the tile rounds the scale to float16 and then
    /// multiplies, and gguf-py rounds the f32 product once.
    #[cfg(not(target_os = "android"))]
    #[test]
    fn sim_hmx_weight_tiles_match_gguf() {
        use crate::weight::Weight;
        let (Some(root), Some(root_k)) = (crate::testutil::golden("quant_batch"), crate::testutil::golden("quant_k")) else { return };
        let Some(run) = sim_program("hmx_tiles") else { return };
        let py = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/.venv/bin/python");
        let home = std::env::var("HOME").unwrap();
        let gguf_py = std::path::PathBuf::from(&home).join("llama.cpp/gguf-py");
        assert!(py.exists(), "numpy venv is missing at {}", py.display());
        assert!(gguf_py.join("gguf/quants.py").exists(), "gguf-py is missing at {}", gguf_py.display());
        let dir_out = std::env::temp_dir().join(format!("aether-sim-{}-hmx_tiles", std::process::id()));
        std::fs::create_dir_all(&dir_out).unwrap();
        let script = "import sys\nsys.path.insert(0, sys.argv[1])\nimport numpy as np\nfrom gguf import GGMLQuantizationType as T\nfrom gguf.quants import dequantize\ntyp = {'q4_0': T.Q4_0, 'q5_0': T.Q5_0, 'q8_0': T.Q8_0, 'q4_k': T.Q4_K, 'q6_k': T.Q6_K}[sys.argv[2]]\nrows, cols = int(sys.argv[3]), int(sys.argv[4])\nraw = np.fromfile(sys.argv[5], dtype=np.uint8).reshape(rows, -1)\nwd = dequantize(raw, typ)\nassert wd.shape == (rows, cols), (wd.shape, rows, cols)\nwd.astype(np.float16).view(np.uint16).tofile(sys.argv[6])\n";
        let check = |dir: &Path, name: &str, w: Weight, rows_full: usize, cols: usize, in_place: bool| {
            // Two groups is enough to see the lane order; a short matrix
            // still contributes its tail rows.
            let rows = rows_full.min(64);
            let nb = cols / QK;
            let (fmt, wb) = if in_place {
                as_cpu_blocks(&w, rows, nb)
            } else {
                let fmt = DspFormat::of(&w).unwrap();
                let mut wb = vec![0u8; fmt.bytes(rows, nb)];
                repack_qx(&w, rows, &mut wb);
                (fmt, wb)
            };
            let (wp, tp, hp, bp) = (
                dir_out.join(format!("{name}.w")),
                dir_out.join(format!("{name}.tiles")),
                dir_out.join(format!("{name}.f16")),
                dir_out.join(format!("{name}.bin")),
            );
            std::fs::write(&wp, &wb).unwrap();
            // The ggml bytes are row-major, so the first `rows` rows are a prefix.
            let all = std::fs::read(dir.join(format!("w_{name}.bin"))).unwrap();
            std::fs::write(&bp, &all[..all.len() / rows_full * rows]).unwrap();
            let st = std::process::Command::new(&py)
                .args(["-c", script, gguf_py.to_str().unwrap(), name, &rows.to_string(), &cols.to_string(), bp.to_str().unwrap(), hp.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(st.status.success(), "gguf-py {name}: {}", String::from_utf8_lossy(&st.stderr));
            let groups = rows.div_ceil(32);
            run(&[wp.to_str().unwrap(), tp.to_str().unwrap(), &groups.to_string(), &nb.to_string(), &(fmt as u32).to_string()]);
            let raw = std::fs::read(&tp).unwrap();
            let tiles: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            let want: Vec<u16> = std::fs::read(&hp).unwrap().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            assert_eq!(want.len(), rows * cols);
            let mut worst = (0.0f32, 0usize, 0usize, 0.0f32, 0.0f32);
            for g in 0..groups {
                for b in 0..nb {
                    for i in 0..16 {
                        for n in 0..32 {
                            let row = 32 * g + n;
                            if row >= rows {
                                continue;
                            }
                            let base = ((g * nb + b) * 16 + i) * 64;
                            for (half, col) in [(0, 32 * b + 2 * i), (1, 32 * b + 2 * i + 1)] {
                                if col >= cols {
                                    continue;
                                }
                                let got = crate::quant::f16_to_f32(tiles[base + 2 * n + half]);
                                let reference = crate::quant::f16_to_f32(want[row * cols + col]);
                                let rel = (got - reference).abs() / reference.abs().max(1e-6);
                                if rel > worst.0 {
                                    worst = (rel, row, col, got, reference);
                                }
                            }
                        }
                    }
                }
            }
            assert!(
                worst.0 < 2e-3,
                "{} {name}: relative {:.3e} at row {} col {} got {} ref {} (bound 2e-3)",
                dir.display(),
                worst.0,
                worst.1,
                worst.2,
                worst.3,
                worst.4
            );
        };
        let mut cases = 0;
        for dir in std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().path()) {
            let (ws, _) = crate::testutil::read_npy(&dir.join("w.npy"));
            let bytes = |n: &str| {
                let all = std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
                let rows = ws[0].min(64);
                all[..all.len() / ws[0] * rows].to_vec()
            };
            let cols = ws[1];
            check(&dir, "q4_0", Weight::Q4_0(crate::weight::Store::Owned(crate::quant::blocks_from_bytes(&bytes("q4_0")))), ws[0], cols, false);
            check(&dir, "q5_0", Weight::Q5_0(crate::weight::Store::Owned(crate::quant::blocks_from_bytes(&bytes("q5_0")))), ws[0], cols, false);
            check(&dir, "q8_0", Weight::Q8_0(crate::weight::Store::Owned(crate::quant::blocks_from_bytes(&bytes("q8_0")))), ws[0], cols, false);
            cases += 1;
        }
        for dir in std::fs::read_dir(&root_k).unwrap().map(|e| e.unwrap().path()) {
            let (ds, _) = crate::testutil::read_npy(&dir.join("deq_q4_k.npy"));
            let bytes = |n: &str| {
                let all = std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
                let rows = ds[0].min(64);
                all[..all.len() / ds[0] * rows].to_vec()
            };
            let cols = ds[1];
            for in_place in [false, true] {
                check(&dir, "q4_k", Weight::Q4_K(crate::weight::Store::Owned(crate::quant::blocks_from_bytes(&bytes("q4_k")))), ds[0], cols, in_place);
            }
            for in_place in [false, true] {
                check(&dir, "q6_k", Weight::Q6_K(crate::weight::Store::Owned(crate::quant::blocks_from_bytes(&bytes("q6_k")))), ds[0], cols, in_place);
            }
            cases += 1;
        }
        let _ = std::fs::remove_dir_all(&dir_out);
        assert!(cases >= 10, "only {cases} golden cases");
    }

    /// A K-quant weight as the CPU repacks it (four rows interleaved), with
    /// rows of zeros up to a multiple of 32: its format and bytes.
    fn as_cpu_blocks(w: &Weight, rows: usize, nb: usize) -> (DspFormat, Vec<u8>) {
        fn bytes<T>(v: &[T]) -> Vec<u8> {
            // SAFETY: the blocks are plain bytes without padding.
            unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }.to_vec()
        }
        fn padded<T: Copy>(b: &[T], n: usize) -> Vec<T> {
            // SAFETY: all-zero bytes are a block (of zeros).
            b.iter().copied().chain(std::iter::repeat_n(unsafe { std::mem::zeroed() }, n - b.len())).collect()
        }
        let full = rows.next_multiple_of(32);
        match w {
            Weight::Q4_K(b) => (DspFormat::Q4_Kx4, bytes(&crate::quant::repack_q4_k(&padded(&b[..rows * nb / 8], full * nb / 8), full))),
            Weight::Q6_K(b) => (DspFormat::Q6_Kx4, bytes(&crate::quant::repack_q6_k(&padded(&b[..rows * nb / 8], full * nb / 8), full))),
            _ => unreachable!(),
        }
    }

    fn dsp() -> Option<Dsp> {
        let dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
        match Dsp::open(&dir) {
            Ok(d) => Some(d),
            Err(e) => {
                assert!(!cfg!(target_os = "android"), "{e}");
                None
            }
        }
    }

    /// Our library loads on the cDSP and answers.
    #[test]
    fn dsp_answers_a_ping() {
        let Some(d) = dsp() else { return };
        assert_eq!(d.ping(41).unwrap(), 42);
    }

    /// Buffers in shared memory: the DSP reads what the CPU wrote, and the
    /// CPU reads what the DSP wrote, with no copies or cache flushes.
    #[test]
    fn dsp_adds_shared_buffers() {
        let Some(d) = dsp() else { return };
        let n = 100_000;
        let (mut a, mut b, mut c) = (d.shared(4 * n).unwrap(), d.shared(4 * n).unwrap(), d.shared(4 * n).unwrap());
        for round in 0..3 {
            for i in 0..n {
                a.as_mut_slice::<f32>()[i] = (i * (round + 1)) as f32;
                b.as_mut_slice::<f32>()[i] = 0.25;
            }
            d.add_shared(&a, &b, &mut c, n).unwrap();
            let c = &c.as_slice::<f32>()[..n];
            let bad = c.iter().enumerate().position(|(i, &v)| v != (i * (round + 1)) as f32 + 0.25);
            assert!(bad.is_none(), "round {round}: c[{0}] = {1}", bad.unwrap(), c[bad.unwrap()]);
        }
    }

    /// The DSP's read loop reads every word: its checksum equals the sum of
    /// the words, once per rep.
    #[test]
    fn dsp_reads_every_word() {
        let Some(d) = dsp() else { return };
        let bytes = 1 << 20;
        let mut buf = d.shared(bytes).unwrap();
        for (i, w) in buf.as_mut_slice::<u32>().iter_mut().enumerate() {
            *w = (i as u32).wrapping_mul(2_654_435_761);
        }
        let sum = buf.as_slice::<u32>().iter().fold(0u32, |s, &w| s.wrapping_add(w));
        for threads in [1, 2, 4] {
            for prefetch in [false, true] {
                let (_, check) = d.read_bw(&buf, bytes, threads, 3, prefetch).unwrap();
                assert_eq!(check, sum.wrapping_mul(3), "{threads} threads, prefetch {prefetch}");
            }
        }
    }

    /// Plan step C0 (plans/gemma4-close.md): Gemma 4's device weights are
    /// ~1.5 GB against Qwen's ~0.4 GB, and the DSP's address space is 32
    /// bits. Two shared buffers mapped at once, as `model_load` needs them:
    /// 1.6 GB of weights and 192 MB of state. The DSP reads every word of
    /// both (`read_bw`), and its checksum must equal the CPU's. Prints the
    /// read bandwidth over the big one. Ignored by default (it allocates
    /// 1.8 GB): `cargo test --release --target aarch64-linux-android
    /// --features hexagon --lib dsp_maps_gemma_sized_buffers -- --ignored`.
    #[test]
    #[ignore]
    fn dsp_maps_gemma_sized_buffers() {
        let Some(d) = dsp() else { return };
        let sizes = [1600usize << 20, 192 << 20];
        let mut bufs = Vec::new();
        for &bytes in &sizes {
            let mut b = d.shared(bytes).unwrap_or_else(|e| panic!("allocating and mapping {} MB: {e}", bytes >> 20));
            for (i, w) in b.as_mut_slice::<u32>().iter_mut().enumerate() {
                *w = (i as u32).wrapping_mul(2_654_435_761);
            }
            bufs.push(b);
        }
        for (b, &bytes) in bufs.iter().zip(&sizes) {
            let sum = b.as_slice::<u32>()[..bytes / 4].iter().fold(0u32, |s, &w| s.wrapping_add(w));
            let (us, check) = d.read_bw(b, bytes, 4, 1, true).unwrap_or_else(|e| panic!("the DSP reading {} MB: {e}", bytes >> 20));
            assert_eq!(check, sum, "{} MB: the DSP read other words than the CPU wrote", bytes >> 20);
            println!("{} MB mapped and read on the DSP: {:.1} GB/s", bytes >> 20, bytes as f64 / us as f64 / 1e3);
        }
    }

    /// The decode step's vector e^x and SwiGLU (dsp/model.c: a series
    /// and Newton steps of our own) against the standard library's exp in
    /// f64, over the range the model uses them in.
    #[test]
    fn dsp_vector_exp_and_swiglu_match_libm() {
        let Some(d) = dsp() else { return };
        let n = 32 * 1024;
        let x: Vec<f32> = (0..n).map(|i| -80.0 + 90.0 * i as f32 / n as f32).collect();
        let u: Vec<f32> = (0..n).map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0).collect();
        let worst = |got: &[f32], want: &dyn Fn(usize) -> f64| {
            (0..n).map(|i| ((got[i] as f64 - want(i)).abs() / want(i).abs().max(1e-30), i)).fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a })
        };
        let e = d.math_test(0, &x, &u).unwrap();
        let (err, i) = worst(&e, &|i| (x[i] as f64).exp());
        assert!(err < 1e-6, "e^{}: {} against {} (relative error {err:.2e})", x[i], e[i], (x[i] as f64).exp());
        let g: Vec<f32> = x.iter().map(|&v| v * 0.9 + 9.0).collect(); // -63 .. 18
        let y = d.math_test(1, &g, &u).unwrap();
        let silu = |i: usize| g[i] as f64 / (1.0 + (-g[i] as f64).exp()) * u[i] as f64;
        let (err, i) = worst(&y, &silu);
        assert!(err < 2e-6 || silu(i).abs() < 1e-30, "silu({}) * {}: {} against {} (relative error {err:.2e})", g[i], u[i], y[i], silu(i));
    }

    /// [`Dsp::hmx_product`] in every HMX format against numpy's dequant(W)
    /// @ X (the goldens' `out_<fmt>_a`): the weights, X and out at
    /// offsets into their buffers, and X's rows repeated to 1000 tokens,
    /// past one run of what fits VTCM at the widest inputs (768 tokens at
    /// nb 64), so the runs are checked to join.
    ///
    /// The bound is fp16's per output: X and W are rounded to 11-bit
    /// mantissas, so an output's error scales with Σ|x·w| (from the
    /// goldens' weights: `w.npy`, or `deq_<fmt>.npy` for the K-quants),
    /// not with the output, which can cancel to a few hundredths of that
    /// sum (quant_k_1x256_t1's Q4_K: 0.187 against 49).
    #[test]
    fn dsp_hmx_product_matches_reference() {
        use crate::weight::Store;
        let (Some(root), Some(root_k)) = (crate::testutil::golden("quant_batch"), crate::testutil::golden("quant_k")) else { return };
        let Some(d) = dsp() else { return };
        let dirs = |r: &Path| std::fs::read_dir(r).unwrap().map(|e| e.unwrap().path()).collect::<Vec<_>>();
        let mut cases = 0;
        let mut check = |dir: &Path, name: &str, w: Weight, rows: usize, want_file: &str, scale_file: &str, in_place: bool| {
            let (xs, xv) = crate::testutil::read_npy(&dir.join("x.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join(want_file));
            let (_, wf) = crate::testutil::read_npy(&dir.join(scale_file));
            let (t0, cols) = (xs[0], xs[1]);
            let nb = cols / QK;
            let (fmt, blocks) = if in_place { as_cpu_blocks(&w, rows, nb) } else { (DspFormat::of(&w).unwrap(), vec![]) };
            let mut wb = d.shared(128 + fmt.bytes(rows, nb)).unwrap();
            let bytes = &mut wb.as_mut_slice::<u8>()[128..];
            if in_place {
                bytes[..blocks.len()].copy_from_slice(&blocks)
            } else {
                repack_qx(&w, rows, bytes)
            }
            d.sync(&wb, wb.len()).unwrap();
            let tokens = 1000;
            let mut x = d.shared(256 + tokens * cols * 4).unwrap();
            for t in 0..tokens {
                x.as_mut_slice::<f32>()[64 + t * cols..][..cols].copy_from_slice(&xv[(t % t0) * cols..][..cols]);
            }
            let stride = rows.div_ceil(32) * 32;
            let mut out = d.shared(128 + tokens * stride * 4).unwrap();
            out.as_mut_slice::<f32>().fill(f32::NAN);
            let full = if in_place { rows.next_multiple_of(32) } else { rows };
            d.hmx_product(&wb, 128, fmt, full, nb, &x, 256, &out, 128, tokens, 6).unwrap_or_else(|e| panic!("{} {name}: {e}", dir.display()));
            let got: Vec<f32> = (0..tokens).flat_map(|t| out.as_slice::<f32>()[32 + t * stride..][..rows].to_vec()).collect();
            let want: Vec<f32> = (0..tokens).flat_map(|t| want[(t % t0) * rows..][..rows].to_vec()).collect();
            // Σ|x·w| per (token, row) of the golden's t0 tokens.
            let sums: Vec<f32> = (0..t0 * rows)
                .map(|i| {
                    let (t, r) = (i / rows, i % rows);
                    xv[t * cols..][..cols].iter().zip(&wf[r * cols..][..cols]).map(|(a, b)| (a * b).abs()).sum()
                })
                .collect();
            let mut worst = (0.0f32, 0usize);
            for (i, (g, r)) in got.iter().zip(&want).enumerate() {
                let e = if g.is_nan() { f32::INFINITY } else { (g - r).abs() / sums[i % (t0 * rows)] };
                if e > worst.0 {
                    worst = (e, i);
                }
            }
            let (e, i) = worst;
            assert!(e < 3.0 * 2f32.powi(-11), "{} {name}: output {i}: {} against {}, {e:.2e} of sum |x·w|", dir.display(), got[i], want[i]);
            cases += 1;
        };
        for dir in dirs(&root) {
            let (ws, _) = crate::testutil::read_npy(&dir.join("w.npy"));
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            check(&dir, "q4_0", Weight::Q4_0(Store::Owned(crate::quant::blocks_from_bytes(&bytes("q4_0")))), ws[0], "out_q4_0_a.npy", "w.npy", false);
            check(&dir, "q5_0", Weight::Q5_0(Store::Owned(crate::quant::blocks_from_bytes(&bytes("q5_0")))), ws[0], "out_q5_0_a.npy", "w.npy", false);
            check(&dir, "q8_0", Weight::Q8_0(Store::Owned(crate::quant::blocks_from_bytes(&bytes("q8_0")))), ws[0], "out_q8_0_a.npy", "w.npy", false);
        }
        for dir in dirs(&root_k) {
            let bytes = |n: &str| std::fs::read(dir.join(format!("w_{n}.bin"))).unwrap();
            let (ds, _) = crate::testutil::read_npy(&dir.join("deq_q4_k.npy"));
            for in_place in [false, true] {
                check(
                    &dir,
                    "q4_k",
                    Weight::Q4_K(Store::Owned(crate::quant::blocks_from_bytes(&bytes("q4_k")))),
                    ds[0],
                    "out_q4_k_a.npy",
                    "deq_q4_k.npy",
                    in_place,
                );
            }
            for in_place in [false, true] {
                check(
                    &dir,
                    "q6_k",
                    Weight::Q6_K(Store::Owned(crate::quant::blocks_from_bytes(&bytes("q6_k")))),
                    ds[0],
                    "out_q6_k_a.npy",
                    "deq_q6_k.npy",
                    in_place,
                );
            }
        }
        assert!(cases >= 40, "only {cases} golden cases");
    }

    /// The product of a matrix by column against numpy's: dequant(W) @ X of
    /// the K-quant goldens, W beside itself until it is wider than what the
    /// DSP takes at once, and under rows of zeros up to 128. The bound adds
    /// the int8 rounding of the columns, half a step for every weight, to
    /// fp16's.
    #[test]
    fn dsp_columns_product_matches_reference() {
        use crate::kernels::columns::Columns;
        let Some(root) = crate::testutil::golden("quant_k") else { return };
        let Some(d) = dsp() else { return };
        let mut cases = 0;
        for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
            let read = |n: &str| crate::testutil::read_npy(&dir.join(n));
            let ((xs, x1), (ws, w1), (_, want)) = (read("x.npy"), read("deq_q6_k.npy"), read("out_q6_k_a.npy"));
            let (t0, rows, cols) = (xs[0], ws[0], ws[1]);
            for times in [1, 4096 / cols + 1] {
                let (full, wide, tokens) = (rows.next_multiple_of(128), cols * times, 300);
                let c = Columns::new(full, wide, &|r, o| o.iter_mut().enumerate().for_each(|(j, v)| *v = if r < rows { w1[r * cols + j % cols] } else { 0.0 }));
                let nb = wide / QK;
                assert_eq!(c.bytes(), DspFormat::Columns.bytes(full, nb));
                let mut w = d.shared(128 + c.bytes()).unwrap();
                c.write(&mut w.as_mut_slice::<u8>()[128..]);
                d.sync(&w, w.len()).unwrap();
                let mut x = d.shared(4 * tokens * wide).unwrap();
                x.as_mut_slice::<f32>()[..tokens * wide].iter_mut().enumerate().for_each(|(i, v)| *v = x1[i / wide % t0 * cols + i % wide % cols]);
                let mut out = d.shared(4 * tokens * full).unwrap();
                out.as_mut_slice::<f32>().fill(f32::NAN);
                d.hmx_product(&w, 128, DspFormat::Columns, full, nb, &x, 0, &out, 0, tokens, 6).unwrap();
                let out = out.as_slice::<f32>();
                let mut worst = 0f32;
                for t in 0..t0 {
                    let xr = &x1[t * cols..][..cols];
                    for r in 0..rows {
                        let wr = &w1[r * cols..][..cols];
                        let bound: f32 = xr
                            .chunks(256)
                            .zip(wr.chunks(256))
                            .map(|(x, w)| {
                                let step = w.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.0;
                                x.iter().zip(w).map(|(x, w)| x.abs() * (0.5 * step + 3.0 * 2f32.powi(-11) * w.abs().max(step))).sum::<f32>()
                            })
                            .sum::<f32>()
                            * times as f32;
                        for tt in (t..tokens).step_by(t0) {
                            let (got, want) = (out[tt * full + r], want[t * rows + r] * times as f32);
                            worst = worst.max((got - want).abs() / bound);
                            assert!((got - want).abs() <= bound, "{} x{times} token {tt} row {r}: {got} against {want}, bound {bound}", dir.display());
                        }
                    }
                }
                println!("{} x{times}: worst {worst:.2} of the bound", dir.display());
                cases += 1;
            }
        }
        assert!(cases >= 10, "only {cases} golden cases");
    }

    /// The matrix unit's product on llama.cpp's Q4_0 bytes against
    /// X @ dequant(W)ᵀ in float64 (`out_q4_0_a`, the batch goldens: odd
    /// row and token counts, so tiles have tails). X and W go through fp16
    /// (11-bit mantissas), so the bound is fp16's: 2⁻¹¹ for each factor
    /// and the result, against the largest output.
    #[test]
    fn dsp_hmx_gemm_matches_reference() {
        let Some(root) = crate::testutil::golden("quant_batch") else { return };
        let Some(d) = dsp() else { return };
        let mut cases = 0;
        for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
            cases += 1;
            let (ws, _) = crate::testutil::read_npy(&dir.join("w.npy"));
            let (xs, xv) = crate::testutil::read_npy(&dir.join("x.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join("out_q4_0_a.npy"));
            let bytes = std::fs::read(dir.join("w_q4_0.bin")).unwrap();
            let blocks: Vec<BlockQ4_0> =
                bytes.as_chunks::<18>().0.iter().map(|c| BlockQ4_0 { d: u16::from_le_bytes([c[0], c[1]]), qs: c[2..].try_into().unwrap() }).collect();
            let (rows, tokens) = (ws[0], xs[0]);
            let w = d.q4_0_matrix(&blocks, rows).unwrap();
            let mut x = d.shared(xv.len() * 4).unwrap();
            x.as_mut_slice::<f32>()[..xv.len()].copy_from_slice(&xv);
            let stride = rows.div_ceil(32) * 32;
            let mut out = d.shared(tokens * stride * 4).unwrap();
            // One thread doing both in turn, and the pipeline.
            for threads in [1, 2, 6] {
                out.as_mut_slice::<f32>().fill(f32::NAN);
                d.hmx_gemm(&w, &x, &mut out, tokens, threads).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
                let got: Vec<f32> = (0..tokens).flat_map(|t| out.as_slice::<f32>()[t * stride..][..rows].to_vec()).collect();
                let (_, rel) = crate::testutil::max_errors(&got, &want);
                assert!(
                    rel < 3.0 * 2f32.powi(-11),
                    "{}, {threads} threads: rel {rel:.2e}; first outputs {:?} against {:?}",
                    dir.display(),
                    &got[..4.min(got.len())],
                    &want[..4.min(want.len())]
                );
            }
        }
        assert!(cases >= 11, "only {cases} golden cases");
    }

    /// The DSP's Q4_0 x Q8_0 product on llama.cpp's bytes (the weights
    /// and x as llama.cpp quantizes them) against dequant(x) . dequant(W)
    /// in float64 (`out_q4_0_b`, tools/gen_quant.py), on 1 and 5 threads.
    #[test]
    fn dsp_q4_0_gemv_matches_reference() {
        let Some(d) = dsp() else { return };
        let Some(root) = crate::testutil::golden("quant") else { return };
        let mut cases = 0;
        for dir in std::fs::read_dir(root).unwrap().map(|e| e.unwrap().path()) {
            cases += 1;
            let (ws, _) = crate::testutil::read_npy(&dir.join("w.npy"));
            let (_, want) = crate::testutil::read_npy(&dir.join("out_q4_0_b.npy"));
            let bytes = std::fs::read(dir.join("w_q4_0.bin")).unwrap();
            let blocks: Vec<BlockQ4_0> =
                bytes.as_chunks::<18>().0.iter().map(|c| BlockQ4_0 { d: u16::from_le_bytes([c[0], c[1]]), qs: c[2..].try_into().unwrap() }).collect();
            let bytes = std::fs::read(dir.join("x_q8_0.bin")).unwrap();
            let x: Vec<BlockQ8_0> = bytes
                .as_chunks::<34>()
                .0
                .iter()
                .map(|c| BlockQ8_0 { d: u16::from_le_bytes([c[0], c[1]]), qs: c[2..].iter().map(|&b| b as i8).collect::<Vec<_>>().try_into().unwrap() })
                .collect();
            let w = d.q4_0_matrix(&blocks, ws[0]).unwrap();
            let mut xbuf = d.q8_0_vector(w.nb).unwrap();
            let mut out = d.shared(4 * ws[0].div_ceil(32) * 32).unwrap();
            for (threads, fetch) in [(1, Fetch::None), (5, Fetch::None), (5, Fetch::L2), (1, Fetch::Dma), (6, Fetch::Dma)] {
                out.as_mut_slice::<f32>().fill(f32::NAN);
                d.q4_0_gemv(&w, &x, &mut xbuf, &mut out, threads, fetch).unwrap();
                let (_, rel) = crate::testutil::max_errors(&out.as_slice::<f32>()[..ws[0]], &want);
                assert!(rel < 1e-6 * (ws[1] as f32).sqrt().max(4.0), "{} on {threads} threads ({fetch:?}): rel {rel:.2e}", dir.display());
            }
        }
        assert!(cases >= 12, "only {cases} golden cases");
    }

    /// HVX float adds are IEEE single precision: exactly a + b, for lengths
    /// with and without a tail past the last whole vector.
    #[test]
    fn dsp_adds_arrays_with_hvx() {
        let Some(d) = dsp() else { return };
        for n in [1, 31, 32, 1000, 4096] {
            let a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin() * 1e3).collect();
            let b: Vec<f32> = (0..n).map(|i| (i as f32 * 1.3).cos()).collect();
            let mut c = vec![0.0; n];
            d.add(&a, &b, &mut c).unwrap();
            for i in 0..n {
                assert_eq!(c[i].to_bits(), (a[i] + b[i]).to_bits(), "n {n}, i {i}");
            }
        }
    }
}
