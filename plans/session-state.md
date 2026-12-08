# Plan: a session's state saved to a file and restored

Written 2026-12-08 on `main` (5bda804). Not started. The idea comes from
MiniMax's MFlashKV (github.com/MiniMax-AI/MFlashKV, 2026-12): paused
sessions keep their KV on flash and come back on demand, with storage laid
out in the unit the cache already uses. Its GPU-driven NVMe transport and
its sparse-attention model changes do not apply to a phone (no user-space
storage queues, no edge model with trained block-sparse attention); this
plan takes only the part that does.

## Why

Today every `Session` starts empty. A session keeps its cache between turns
(`Session::history`, the prefix reuse in `generate` / `chat`), but only for
as long as the process lives. On a phone that is short: Android kills a
background app, the user comes back to a chat hours later, an app re-runs
the same long system prompt on every launch. Each of those pays a whole
prefill again, and prefill is the most expensive thing the engine does.

Measured on the iQOO 13 (`../Aether/results/kvflash-check/`, 2026-12-08):

| | 2048 tokens | 8192 tokens |
| --- | --- | --- |
| prefill, LFM3-1.7B Q4_K_M, CPU | 15.2 s | 103.6 s |
| prefill, same, GPU | 26.6 s | 119.3 s |
| the KV cache, f32 / f16 | 48 / 24 MiB | 192 / 96 MiB |
| reading it back (direct I/O, 2.0-2.2 GB/s) | about 25 ms (f32) | about 100 ms (f32) |
| writing it (direct I/O + fsync, 1.0-1.1 GB/s) | about 50 ms (f32) | about 200 ms (f32) |

A restore should be 600-1000x faster than the prefill it replaces, and
cost a small fraction of its energy (to be measured: the check's power
samples were lost, see its report). The 32768-token CPU prefill did not
finish in 32 minutes on a throttled phone; its cache is 768 MiB in f32.

## What a session's state is

The whole of it, or a restored session will not continue as the original
would have:

1. **The tokens** (`Session::history`) and the media spans among them
   (`Session::images`: position, length, the image's or clip's hash), so
   the next `chat` reuses the restored prefix exactly as it would have
   reused a live one.
2. **The attention KV cache**, positions `0..n` of every layer that keeps
   one (`cache_off` / `cache_rows` in `transformer.rs`; layers that read
   another layer's cache keep none). Append-only: a position's row never
   changes once written.
3. **The running state**, which a KV cache alone does not rebuild and which
   only moves forward (`Engine::can_rewind` is false when a model has it):
   - LFM3's conv layers: the last 6 `u` rows each (`conv_state`; 13 layers
     x 6 x 2048 x 4 B = 624 KiB for LFM3-1.7B);
   - sliding-window layers: the ring (LFM3: 5 layers x 256 positions;
     Gemma 3 / Gemma 4: their windows);
   - Qwen3.5's Gated DeltaNet layers: the `[heads, k_dim, v_dim]` state and
     its conv rows (`delta_state`, `delta_conv`; about 1 MB a layer).
4. Not the sampler: `GenerateOptions` carries the seed and settings per
   call, so the caller already owns them.

Items 2 and 3 already cross between devices: the GPU's and the DSP's
prompt hands its cache and conv states to a CPU copy
(`GemmaGpu::download_cache`, `dsp.rs`, landing through
`Transformer::put_kv_range` / `put_conv_state`). Save and restore reuse
those paths instead of inventing new ones.

## Design

**API** (`api.rs`, then the C ABI and the AAR):

```rust
impl Session {
    /// Writes the session's state (tokens, cache, running state) to `path`,
    /// atomically: a temporary file in the same directory, fsync, rename.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<SavedState, Error>;
    /// Replaces this session's state with the one in `path`. Refuses a file
    /// saved from another model, quantization, KV format or backend kind.
    pub fn restore(&mut self, path: impl AsRef<Path>) -> Result<SavedState, Error>;
}
/// What a save or restore moved: positions, bytes, the time it took.
pub struct SavedState { pub positions: usize, pub bytes: u64, pub seconds: f64 }
```

C ABI: `aether_session_save(session, path)`, `aether_session_restore(session,
path)`; the AAR's `Session.save(File)` / `Session.restore(File)`. The app
owns where the file lives and when it is deleted (engine, not product).

**When.** A `Session` between calls is always at a turn boundary, so a save
never captures a half-run pass. Typical uses an app gets: save when it is
paused (`onPause`), restore when the chat is reopened; save once after a
long system prompt and restore it as the start of every new chat.

**File layout** (version 1). Everything starts on a 4 KiB boundary, so each
section is whole pages and can be read with direct I/O in one sequential
pass (MFlashKV's rule: the storage unit is the cache's unit):

| section | contents |
| --- | --- |
| header (4 KiB) | magic `AETS`, version, the model's identity (a hash of the GGUF's metadata and tensor table, and its size), architecture, backend kind, KV format, positions `n`, section offsets and lengths, a checksum per section |
| tokens | `n` u32 tokens, then the media spans |
| running state | conv rows, sliding rings, DeltaNet states, in the engine's own order |
| KV | block-major: blocks of `B` positions, each holding every layer's K then V rows for those positions, padded to 4 KiB |

Block-major KV is what makes step S4 possible: a block, once full, never
changes, so it can be appended to the file as the session runs and a save
at pause writes only the last partial block and the running state.

**Integrity.** The file comes from disk and an app can be killed while it is
written: the header is checked field by field against the model and its
sizes before anything is read into the cache, each section's checksum is
checked, and a failed restore leaves the session empty (as after `clear`),
never half-restored.

**Not in version 1:** restoring on a different backend kind than the one
that saved (a GPU session's f16 cache into a CPU f32 cache works
numerically but is not bit-identical; later, as an explicit conversion),
the duplex session (`DuplexSession`, two streams and a depth decoder of its
own), the draft model's cache (the drafter re-prefills; it is small).

## Steps, each with its own check

- **S0. Format and CPU save / restore.** The file layout, `Session::save` /
  `restore` for `Engine::Cpu` with the f32, f16 and q8_0 caches.
  Check, on the host: for Qwen2.5 0.5B (attention only), LFM3-1.7B (conv +
  sliding), Gemma 3 (sliding), Qwen3.5 (DeltaNet): chat two turns, save,
  drop the session, open a new one, restore, chat a third turn; the third
  turn's tokens and logits are **bit-identical** to a session that never
  stopped. A corrupted or truncated file, a file from another model or KV
  format: refused with a clear error, the session left empty.
- **S1. GPU and DSP sessions.** Save through the existing download path
  (`download_cache`, the DSP's handover); restore through a new upload
  (the reverse: `load_kv` exists on the llama path, the LFM3 / Gemma GPU
  path needs its conv and ring upload). Hybrid sessions (GPU prompt, CPU
  decode) save from whichever copy holds the current state. Check: the
  same bit-identity, per backend, on the PC's GPU and on the phone.
- **S2. C ABI and AAR.** `aether_session_save` / `restore`, the Kotlin
  methods, a test in the AAR's instrumentation tests.
- **S3. Phone measurements** (`../Aether/results/session-state/`): save and
  restore time at 2048 / 8192 / 32768 tokens, f32 and f16, CPU and GPU;
  energy with the duplex bench's meter (`aether-cli/src/duplex/power.rs`,
  through `batteryproperties`, which the check's own sampler misread); the
  time to first token of a restored chat against a re-prefilled one, cold
  (file not in the page cache) and warm. Screen awake, on battery, each leg
  from a cool start.
- **S4. Incremental write-back** (only if S3 shows the save at pause is too
  slow or writes too much): append each full KV block as the session runs,
  in the background, so a save writes only the tail. Measures: save time
  and bytes written per save at 8192 tokens. Flash wear is the reason to
  care: rewriting a 192 MiB file on every pause is avoidable.

## Open questions

- Direct I/O on the phone: `O_DIRECT` needs aligned buffers and sizes
  (toybox dd refused 64 KiB direct reads in the check); the cache's
  `AlignedBuf` is page-aligned, so the plan reads straight into it. If
  direct I/O is refused on some file system, fall back to buffered reads.
- Whether to keep one file per session or let the app pass any `Write` /
  `Read` (an in-memory variant, encryption by the app). Version 1: a path,
  since direct I/O needs a file; a `Read`/`Write` variant can follow.
- The model identity hash must be cheap to compute at load (not a hash of
  1 GB of weights): the GGUF's metadata and tensor table, which change with
  any requantization.
