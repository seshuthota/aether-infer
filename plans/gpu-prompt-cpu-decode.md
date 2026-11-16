# P6 design: GPU prompt, CPU decode (Gemma 4, and LFM3 where it applies)

**Status (2026-11-15): P6a is built.** The user chose the new `Backend`
variant, P6a only (GPU prompt at position 0; later turns on the CPU),
`release_uploaded` part of P6, and the rest of the recommendations in §6
(uniform models refused, the GPU's logits for the first token, lookup/draft
refused, the proposed names). Mechanism: `8d01b29` (the cache handover and
the two model proofs); surface: `b02646d` (`Backend::GpuWithCpuDecode`,
`aether_open_gpu_cpu_decode`, `Aether.openGpuCpuDecode`, `--cpu-decode`);
docs `a589af4`; review fixes `d580120` (the C fallback only in a build
without vulkan, `eval`'s GPU first pass, and the ring-wrap proof). The two
proofs compare every handed-over KV row and LFM3 conv state with the GPU's
buffer at the CPU ring slot (exact), then 16 decode steps against a CPU
prompt (greedy up to near-ties); a 900-token prompt in a 1024 context
checks the sliding rings' wrap on a real model. Phone numbers are next; the
measurements behind the decisions are in
`../Aether/results/prompt-speed/p6-numbers-2026-11-15.md`.

**Original status: design for approval.** The plan makes this an API + C ABI
+ AAR change and says to stop for a decision
(`plans/prompt-speed.md:296–311`, rule at `plans/prompt-speed.md:129–130`).
The decisions the user must make are at the end, §6.

Written against `main` at `c0e8cbe` (the prompt-speed branch's P1-P3 code
plus the review fixes), for `plans/prompt-speed.md` §P6 and §7.

---

## 0. The ask in one page

Aether's CPU decodes Gemma 4 E2B at 34.5 tok/s and its Adreno at 18.3
(`plans/prompt-speed.md:298–299`); section 2's target is "CPU decode after a GPU
prompt = CPU decode today" (`plans/prompt-speed.md:97`). Today the GPU session
has no way to give its prompt back to a CPU decoder: `GpuSession::prefill` can
only go the *other* way — a CPU prompt whose cache is pushed to the GPU
(`crates/aether/src/session.rs:715–740`), and `GpuNet::load_kv` refuses Gemma 4
outright (`crates/aether/src/model/gpu.rs:1292–1302`).

What makes the reverse possible, and cheap, is an accident of the current code:

1. **Every Vulkan buffer is already mapped for the CPU** — `Gpu::buffer` asks
   for `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` and asserts HOST_VISIBLE
   (`crates/aether/src/kernels/vulkan.rs:236–241`, `:248–250`), and each
   `Buffer` keeps the pointer (`crates/aether/src/kernels/vulkan.rs:400–417`).
   The KV cache is made from `zeros()` → `f32buf` → `gpu.buffer()`
   (`crates/aether/src/model/gpu/gemma.rs:258–263`, `:347`).
2. **`Gpu::submit` waits on the fence** (`crates/aether/src/kernels/vulkan.rs:726–740`),
   so when `forward_batch` returns the cache is complete and coherent.

So the handover is a plain CPU `memcpy` out of the mapped cache. No staging
buffer, no `vkCmdCopyBuffer`, no extra synchronisation. At 2048 tokens it moves
**42.0 MiB** for Gemma 4 E2B and **58.6 MiB** for LFM3 (§1.6), measured at
**1.93 / 2.7 ms** (`p6_host_read`, §2.3), against a 5.1 s prompt at the
400 tok/s target (`plans/prompt-speed.md:95`) — 0.04 % of time to first token.

Costs that are not small, and that the user must accept:

* **A second set of weights in host memory** — on the phone the CPU
  `Transformer` repacks every quantized matrix into a private copy and releases
  the mapping (`crates/aether/src/weight.rs:386–390`, `:73–77`; repacking is
  aarch64-only and needs `smmla` + `dot4`, `crates/aether/src/kernels/mod.rs:470–475`).
  Measured on the phone (2026-11-15, `p6_mem`, results in
  `../Aether/results/prompt-speed/p6-numbers-2026-11-15.md`): the CPU model's
  private pages are **1.1 GB at load** and **1.5 GB after 32 decode steps** for
  Gemma 4 E2B Q4_0, 1.1 GB for LFM3 QAD-Q4_0 (the 1.3 GB PLE table and the
  embedding stay mapped, not repacked). Both models peak at **4.6 GB PSS** for
  Gemma 4 (3.3 GB with `release_uploaded`) and 3.3 GB for LFM3 (2.3 GB
  released) — not the 6.2 GB this section estimated before the measurement.
* **Load time**: that repack is a full pass over the file.
* **A new turning point in the API surface** (a `Backend` variant, a C symbol,
  a Kotlin method), which is the thing this document exists to decide.

Recommendation in one line: **`Backend::GpuWithCpuDecode { cores }`**, a new
`Backend` variant mirroring `GpuWithCpuPrompt`, a new C symbol
`aether_open_gpu_cpu_decode`, a new `Aether.openGpuCpuDecode` in the AAR, the
handover implemented only in `GemmaGpu` (which is both Gemma 4 and LFM3), GPU
prompt only from position 0, everything after that on the CPU (§3.2, §3.7).

---

## 1. What must be handed over

### 1.1 The KV caches: 15 of 35 layers for Gemma 4, 11 of 24 for LFM3

Only layers that *own* a cache have bytes. Gemma 4 E2B is 35 layers of which
15 own one (0–14) and 20 read layer 13 (sliding) or 14 (full)
(`crates/aether/src/model/gguf.rs:191–211`, asserted in
`crates/aether/src/model/gguf.rs:537–552`). LFM3 1.7B is 24 layers: 13 short
convolutions (no cache at all), 11 attention layers, all owning
(`crates/aether/src/model/gguf.rs:418–440`).

| | Gemma 4 E2B | LFM3 1.7B |
| --- | --- | --- |
| layers / attention layers | 35 / 35 | 24 / 11 |
| owning caches | **15** (0–14) | **11** (2,4,…,22) |
| read another's | 20 (15–34) | 0 |
| head size | 256 sliding, 512 full | 128 |
| q heads / KV heads | 8 / 1 | 16 / 4 |
| `kv_dim_of(l)` | 256 / 512 | 512 |
| window | 512 | 256 on 5 layers, none on 6 |
| conv state | none | 13 × 6 × dim f32 |

A layer that reads another's cache has `cache_rows[l] == 0` on the CPU too
(`crates/aether/src/model/transformer.rs:1058–1075`), and the GPU allocates
nothing for it (`crates/aether/src/model/gpu/gemma.rs:334–346`), so the copy
loop skips it on both sides. This is also why the two caches cannot be one
`memcpy`: the owning layers are the same set in the same order, but their row
counts differ (§1.2).

### 1.2 The GPU layout (float offsets, f32)

```
K (and V), buffer `kc` (`vc`):   cache_off[l] + pos * kv_dim_of(l) + h * hs
                                 h < n_kv_heads, hs = head_dim_of(l)
```

* `cache_off[l]` is the running sum over owning layers in layer order
  (`crates/aether/src/model/gpu/gemma.rs:334–346`); shared layers' `Attn::cache_off`
  is then overwritten with their source's (`:341–345`, field at `:73`).
* K and V are **two separate `Buffer`s**, contiguous across layers
  (`crates/aether/src/model/gpu/gemma.rs:347`).
* The store is the last lines of `qkv_norm.comp`:
  `dst = layer_off + (pos + t) * kv_dim + h * hs`, `kc[dst+i] = head[i]`
  (`crates/aether/shaders/qkv_norm.comp:79–84`), where `head[]` is **after**
  per-head RMSNorm (q and k with gain, v without when `vnorm`) and **after**
  RoPE on q and k (`crates/aether/shaders/qkv_norm.comp:40–74`). So the handed
  over K is post-norm, post-RoPE; V is post-v-norm; nothing else is applied
  later. The CPU stores the same quantities in the same order
  (`crates/aether/src/model/transformer.rs:1302–1314`).
* f32: the buffers are `f32buf`/`zeros` (`crates/aether/src/model/gpu/gemma.rs:258–263`),
  four bytes a float, read back with `Buffer::as_slice::<f32>`
  (`crates/aether/src/kernels/vulkan.rs:412–416`).
* Positions are **absolute** and every owning layer keeps the full `seq_len`
  rows, sliding layers included — "the window is a start position, not a ring"
  (`crates/aether/src/model/gpu/gemma.rs:28–29`, `:330–332`).

### 1.3 The CPU layout (float offsets, f32)

```
K (and V), `key_cache`/`value_cache`:  cache_off[l] + (pos % cache_rows[l]) * kv_dim_of(l)
```

* `cache_rows[l]` is `seq_len` for a full layer, `window + PREFILL_CHUNK` (i.e.
  768 for Gemma 4, 512 for LFM3) for a sliding one, 0 for a non-owner
  (`crates/aether/src/model/transformer.rs:1064–1075`, `PREFILL_CHUNK = 256` at
  `:908`).
* Sliding layers are a **ring**: the store is
  `slot = layer_off + (pos % ring) * kv_dim` (`crates/aether/src/model/transformer.rs:1332–1335`),
  read back through the ring at `:1253–1277`.
* Full layers are an absolute array: `at = pos * kv_dim` into
  `key_cache[layer_off..]` (`crates/aether/src/model/transformer.rs:1271–1283`).

So the handover is **a gather with `min(n, cache_rows[l])` rows per layer**, and
a ring destination that wraps at most once ⇒ **≤ 2 `memcpy`s per layer per
buffer**. At 2048 into a 768-slot ring, rows 1280..2047 land in slots 512..767
then 0..511: the source is one contiguous run, the destination two.

### 1.4 The conv state (LFM3 only)

* GPU: `_conv_state`, `[6*dim]` f32 per conv layer at
  `Conv::state_off = conv_off[l]` (`crates/aether/src/model/gpu/gemma.rs:349–358`,
  `:542`, dispatched at `:814`).
* CPU: `conv_state`, `[6*dim]` per conv layer at `conv_off[l]`
  (`crates/aether/src/model/transformer.rs:929–931`, `:1106–1108`).
* **The two are byte-identical in meaning**: six rows of `dim` f32, row 0 the
  oldest, holding `u = B ⊙ x`. GPU: `short_conv.comp:29–39` (`s[5] = ut`, written
  back in that order); CPU: `kernels::short_conv_step` shifts down and puts the
  new `u` in row 5 (`crates/aether/src/kernels/mod.rs:193–207`), called with
  `b * x` (`crates/aether/src/model/transformer.rs:552–563`).
* So a straight `memcpy` of `6 * dim * 4` bytes per conv layer, 13 layers:
  **638,976 B at 2048** (§1.6).

### 1.5 The position, and the RNG

**Position**: nothing to hand over beyond the integer `n` (the number of
positions fed). Neither side stores a position — `Transformer::forward(token,
pos)` takes it (`crates/aether/src/model/transformer.rs:1180–1186`), `GemmaGpu`
writes it into its push constants each pass (`crates/aether/src/model/gpu/gemma.rs:942–943`),
and the API already tracks it: `Session::history` holds the tokens the cache
holds (`crates/aether/src/api.rs:1408–1412`), and `prefill(tokens, start)`
knows `n = start + tokens.len()` (`crates/aether/src/api.rs:2231`). After the
handover, `n` is the position of the CPU's next `forward`.

**Sampler / RNG**: also nothing. Sampling never runs on a device — the GPU
returns logits and the API samples (`crates/aether/src/api.rs:2262–2276`); the
GPU's own `greedy()` argmax is an optimisation for *GPU* decode
(`crates/aether/src/api.rs:2254`, `crates/aether/src/model/gpu/gemma.rs:967–969`).
The RNG is a `u64` inside `Sampler` (`crates/aether/src/model/sampler.rs:91`),
created once per `generate` (`crates/aether/src/api.rs:2139`) and advanced only
at `pick`. No draw happens during a prompt, so the sampler state after a GPU
prompt equals the state after a CPU prompt, byte for byte. Penalties see the
whole prompt in both cases because `plain` calls `sampler.accept(t)` for every
prompt token before the loop (`crates/aether/src/api.rs:2222–2224`).

One caveat that *is* a real decision: the GPU's `best` buffer (the argmax,
`crates/aether/src/model/gpu/gemma.rs:191`) must not be used after the
handover — `Engine::has_device_argmax` has to return false for this mode
(`crates/aether/src/api.rs:2589–2591`), or `plain` calls `s.model.greedy()` and
the session repeats the prompt's last argmax forever (`crates/aether/src/api.rs:2254`,
`crates/aether/src/api.rs:2569–2572`).

### 1.6 What is *not* handed over

* The residual stream (`x`/`xb`): the next decode step embeds its own token.
* The per-layer inputs (`ple_in`): the GPU's copy is per batch
  (`crates/aether/src/model/gpu/gemma.rs:291–299`) and decode computes them per
  token on the CPU anyway (`crates/aether/src/model/gpu/gemma.rs:914–937`,
  `crates/aether/src/model/transformer.rs:1233–1237`).
* The RoPE tables: per token, written by `set_token` from
  `kernels::scalar::rotations_div` on the CPU in both paths
  (`crates/aether/src/model/gpu/gemma.rs:929–937`).
* `logits_all` (`Options::all_logits`, `crates/aether/src/model/gpu.rs:307–309`):
  perplexity only, `batch × vocab` = 256 MiB at 256 × 262144, and off by default.
* The conv rollback snapshots on the CPU (`conv_snap`,
  `crates/aether/src/model/transformer.rs:933`, `:1109`): they are per-position
  history the GPU does not keep — see §4.4.

### 1.7 Byte counts, with the arithmetic

Context = 2048 is what the app opens (`android/app/src/main/java/dev/aether/chat/MainActivity.kt:262`)
and 4096 is the layout the plan and tests use
(`plans/gemma4-close.md:73–79`, `crates/aether/src/model/gpu/gemma.rs:1074–1090`).

**Gemma 4 E2B** — 12 sliding owners × `kv_dim` 256, 3 full owners × `kv_dim` 512:

```
GPU cache, one buffer, 4096 positions:
 12 × 4096 × 256 × 4 =  50,331,648 B   (48 MiB)
  3 × 4096 × 512 × 4 =  25,165,824 B   (24 MiB)
                        -----------
                        75,497,472 B   (72 MiB)     K + V = 144 MiB
CPU cache, one buffer (the ring the copy must fill):
 12 ×  768 × 256 × 4 =   9,437,184 B   ( 9 MiB)
  3 × 4096 × 512 × 4 =  25,165,824 B   (24 MiB)
                        -----------
                        34,603,008 B   (33 MiB)     K + V =  66 MiB
Handover at n = 2048, one buffer (min(n, rows) per layer):
 12 ×  768 × 256 × 4 =   9,437,184 B   ( 9 MiB)     768 = 512 window + 256 chunk
  3 × 2048 × 512 × 4 =  12,582,912 B   (12 MiB)
                        -----------
                        22,020,096 B   (21 MiB)     K + V =  44,040,192 B (42 MiB)
```

The ring trim is what saves the other 30 MiB: copying 2048 positions of every
owning layer would be 36 MiB a buffer (72 MiB both).

**LFM3 1.7B** — 5 sliding owners (512 rows) and 6 full owners, all `kv_dim` 512:

```
GPU cache, one buffer, 4096 positions:
 11 × 4096 × 512 × 4 =  92,274,688 B   (88 MiB)     K + V = 176 MiB
CPU cache, one buffer:
  5 ×  512 × 512 × 4 =   5,242,880 B   ( 5 MiB)
  6 × 4096 × 512 × 4 =  25,165,824 B   (24 MiB)
                        -----------
                        30,408,704 B   (29 MiB)     K + V =  58 MiB
Handover at n = 2048, one buffer:
  5 ×  512 × 512 × 4 =   5,242,880 B   ( 5 MiB)
  6 × 2048 × 512 × 4 =  25,165,824 B   (24 MiB)
                        -----------
                        30,408,704 B   (29 MiB)     K + V =  58 MiB
Conv state: 13 × 6 × 2048 × 4 =   638,976 B       total 58.6 MiB (61,456,384 B)
```

Cross-check: the GPU cache at 4096 is 151 MB K+V for Gemma 4 and 185 MB for
LFM3, the same numbers as `plans/gemma4-close.md:73–79` and
`plans/lfm3-devices.md:101–105`. If the numbers here and there ever disagree,
one of the two is stale.

The CPU-side allocations the copy fills (66 MiB / 106 MiB K+V) exist whether or
not the GPU prompt runs: `Transformer::on` sizes them at open
(`crates/aether/src/model/transformer.rs:1058–1075`). LFM3 also allocates
`conv_snap` = 13 × 6 × 2048 × 33 × 4 = 21.1 MB (`:1109`).

---

## 2. The copy mechanism

### 2.1 GPU→host readback, with nothing to read back from

Both caches are in memory that is host-visible and coherent, mapped for the
lifetime of the buffer (§0). There is therefore **no readback step**: no
`vkCmdCopyBuffer`, no staging buffer, no second fence, no `vkMapMemory`. The
CPU reads `kc.as_slice::<f32>()` (`crates/aether/src/kernels/vulkan.rs:412–416`)
after `forward_batch` returns — which is after the last `submit` waited on its
fence (`crates/aether/src/kernels/vulkan.rs:737`).

One choice inside that: the cache is currently allocated with the *plain*
coherent type (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`,
`crates/aether/src/kernels/vulkan.rs:240–241`), not the `HOST_CACHED` type the
logits use (`crates/aether/src/model/gpu/gemma.rs:321–329`). Uncached CPU reads
of a UMA allocation can be several times slower than cached ones, and the
comment at `crates/aether/src/kernels/vulkan.rs:245–247` says Adreno offers the
cached type and that the GPU then has to snoop. Proposal: an
`Options::cpu_cache: bool` (`crates/aether/src/model/gpu.rs:300–343`) that makes
`:347` use the `cached()` helper instead of `zeros()`, so the A/B is one flag.
The old GPU-decode mode keeps the current type.

### 2.2 The gather, per layer, synchronous

Whole-cache `memcpy` is impossible in general (different row counts per layer,
§1.3) and unnecessary (two runs per layer). One pass at the end of the prompt,
synchronously, because the first decode step needs every row:

```
for l in owners:                          # ascending, same order on both sides
    kv   = config.kv_dim_of(l)
    rows = min(n, cpu.cache_place(l).1)   # 768 / 512, or n for a full layer
    src  = cache_off[l] + (n - rows) * kv # the same offsets in kc and vc
    cpu.put_kv_range(l, n, &kc[src .. src + rows * kv], &vc[src .. src + rows * kv])
for l in conv layers (LFM3):
    cpu.put_conv_state(l, &conv_state[state_off .. state_off + 6 * dim])
```

Cost: for Gemma 4, 15 layers × 2 buffers × ≤ 2 `memcpy`s = ≤ 60 calls of 1–4 MiB;
the data is contiguous on both sides except at the ring wrap. Per-layer is the
right granularity because it is exactly how the two layouts are indexed; there
is nothing to gain from one big copy (there is no single big copy available) and
nothing to overlap it with (the next thing that runs needs the cache).

### 2.3 Cost at 2048

| | bytes moved | traffic (r+w) | at 44.7 GB/s | at 20 GB/s | uncached, 5 GB/s |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 E2B | 42.0 MiB | 88.1 MB | 2.0 ms | 4.4 ms | 17.6 ms |
| LFM3 1.7B | 58.6 MiB | 122.9 MB | 2.7 ms | 6.1 ms | 24.6 ms |

The rate is **measured** (2026-11-15, `p6_host_read`, results in
`../Aether/results/prompt-speed/p6-numbers-2026-11-15.md`): **22.8 GB/s**,
1.93 ms for Gemma 4's 42 MiB (2.7 ms for LFM3's 58.6 MiB), against the CPU
streaming its own mirrored weights' 44.7 GB/s for QAD-Q4_0
(`plans/kquant-decode.md:19–20`) and ~53 GB/s for LFM3 Q4_K_M
(`plans/gemma4.md:59–60`). `HOST_CACHED` is no faster (22.8 GB/s), so the
cache keeps its memory type; heap is 20.9–21.8 GB/s, the same order. The
copy is 0.04 % of a 5.1 s prompt either way.

For comparison, the thing it replaces: the CPU prompt at 2048 is 88 tok/s
(`plans/prompt-speed.md:98`) = 23.3 s, and the GPU prompt today is 173 tok/s
(`plans/prompt-speed.md:382`) = 11.8 s. At the section 2 target of 400 tok/s
(`plans/prompt-speed.md:95`) the prompt is 5.12 s, so TTFT = 5.12 s + copy ≈
5.13 s against the 5.5 s target (`plans/prompt-speed.md:96`).

### 2.4 First token

`prefill` returns the last prompt token's logits from the GPU pass
(`crates/aether/src/model/gpu/gemma.rs:1051–1055`), and `plain` samples the
first token from them (`crates/aether/src/api.rs:2231`, `:2262–2266`). Those
logits are the GPU's, computed with int8 activations and Q4_0 weights, so the
first token is *not* bit-equal to the CPU prompt's. Two options:

* **(a) Keep the GPU's logits** (recommended). Zero extra cost; the difference
  is the same rounding the GPU prompt already has, and §4's test allows it.
* **(b) Re-run the last prompt token on the CPU** at `pos = n-1`
  (`crates/aether/src/model/transformer.rs:1180–1186`): +1 decode step (29 ms at
  34.5 tok/s) for logits computed by the CPU over the GPU's cache, and it
  rewrites that one cache row with CPU values. It does **not** make the token
  equal to a CPU prompt's (rows 0..n-1 still differ), so it buys ~nothing for
  0.6 % of TTFT. Keep it in the back pocket.

---

## 3. The API

### 3.1 The three options the plan lists

| | (1) new `Backend` variant | (2) an option on `Gpu` | (3) automatic |
| --- | --- | --- | --- |
| Rust shape | `GpuWithCpuDecode { cores }` | `LoadOptions`/`Options` flag, or `Backend::Gpu { … }` | none: decided in `prefill` |
| Who pays the second weight copy | only the caller who asks | only the caller who asks | **every** `Backend::Gpu` caller |
| C ABI | new symbol | new symbol anyway (the flag must be set at open) | none |
| Can the app say no | yes | yes | no |
| Honesty of `prompt_on_cpu` | stays false, correct | `Backend::Gpu` stops meaning "GPU" | `prompt_on_cpu` and PSS both surprise |
| Code to touch | 1 enum arm, 1 ctor, 1 C fn, 1 Kotlin fn | same + a public struct field | every GPU session |

(2) does not avoid the ABI change (the CPU model and its cores must exist
before `Model::load` returns, and a C function takes arguments, not structs —
`crates/aether-capi/include/aether.h:99`). It only adds a second way to express
the same thing, and it makes `Backend::Gpu` a lie. (3) is disqualifying on
memory alone: it forces +2.8 GB on every Gemma 4 GPU user, including the app
that today runs at 3.41 GB PSS (`plans/gemma4-close.md:39`), and there is no way
for a caller to opt out. It also cannot be "automatic on `aether_open_gpu`'s
`cores`", because that would silently change what an app that already passes
*core*s gets (`crates/aether-capi/src/lib.rs:746–757` — "the app always passes
cores", `plans/gemma4-close.md:45`).

### 3.2 Recommendation

**A new `Backend` variant**, the exact mirror of the existing one:

```rust
pub enum Backend {
    Cpu { cores: Option<Vec<usize>> },
    Gpu,
    GpuWithCpuPrompt { cores: Vec<usize> },   // prompt CPU, decode GPU  (exists)
    GpuWithCpuDecode { cores: Vec<usize> },   // prompt GPU, decode CPU  (new)
    Dsp { dir: Option<PathBuf>, threads: u32 },
}
```

Rationale: it is one variant, it is discoverable next to the one it mirrors, it
keeps `Backend::Gpu` meaning what it says, it lets the C ABI and the AAR add a
symbol instead of changing one, and it gives CI one concrete configuration to
test. The CLI flag then mirrors `--cpu-prompt` (`crates/aether-cli/src/args.rs:97–98`,
`:176`).

Guard: accept it only for the per-layer GPU path (`!config.uniform()`, i.e.
`GpuNet::Gemma` — `crates/aether/src/model/gpu.rs:1220–1236`) and return
`Unsupported` for the uniform path with the reason ("the CPU's prompt is faster
for this model: 973 against 267 tok/s", `docs/benchmarks.md:10–12`). That is the
same kind of refusal `open_hybrid_or_gpu` already makes in the other direction
(`crates/aether/src/session.rs:688–697`). It is a policy, so it is decision #3.

### 3.3 C ABI

New symbol, because a C function cannot grow a parameter: an app compiled
against the 4-argument `aether_open_gpu` would leave x4 undefined
(`crates/aether-capi/include/aether.h:99`).

```c
/* Loads for the GPU prompt and the CPU decode: the prompt batched on the
 * GPU, its KV cache (and LFM3's conv states) copied to a CPU copy of the
 * model on `cores`, which then decodes. Twice the weights in memory.
 * A CPU session when the build has no vulkan feature. A Vulkan build with
 * no usable GPU, or a uniform model, fails with AETHER_ERR_LOAD. */
int aether_open_gpu_cpu_decode(const char *path, const char *cores,
                               uint32_t max_seq, AetherSession **out);
```

* `aether_prompt_on_cpu` stays **0** for these sessions
  (`crates/aether-capi/src/lib.rs:889–903`); the doc comment must say "decode
  is on the CPU" so nobody reads it as "everything is on the GPU".
* `aether_eval` needs no signature change; it must route through the new
  dispatch (§3.6).
* Fall back to a CPU session on `cores` **only when the build has no
  `vulkan` feature** — `Some(Backend::Cpu { cores })` behind
  `cfg(not(feature = "vulkan"))`. A Vulkan build must not fall back: the
  uniform-model refusal is also `Unsupported`, and falling back on it would
  silently switch a Qwen/SmolLM2/Llama session to the CPU, which the API and
  the header promise to refuse. A Vulkan build with no usable GPU fails with
  `AETHER_ERR_LOAD`, as `aether_open_gpu` does; the caller can open a CPU
  session itself. (The first version of this design said "or no usable GPU",
  which the C ABI never implemented: `Gpu::new` fails with `Load`, not
  `Unsupported`.)

### 3.4 AAR / Kotlin

```kotlin
/** Loads for the GPU prompt and the CPU decode … twice the memory of [openGpu]. */
fun openGpuCpuDecode(path: String, cores: String, maxSeq: Int) =
    Aether(nativeOpenGpuCpuDecode(path.toByteArray(), cores.toByteArray(), maxSeq))
```

next to `openGpu` (`android/aether/src/main/java/dev/aether/Aether.kt:289`), the
JNI function next to `nativeOpenGpu` (`android/aether/src/main/cpp/aether_jni.c:60–75`),
and `@JvmStatic private external fun nativeOpenGpuCpuDecode(...)` next to
`nativeOpen` (`android/aether/src/main/java/dev/aether/Aether.kt:298–300`).
`promptOnCpu`'s KDoc (`:196–203`) gains "is false here too; [decodeOnCpu] says
where decode is". A `val decodeOnCpu: Boolean` is worth adding — the app's
status line prints the backend and would otherwise say "GPU"
(`android/app/src/main/java/dev/aether/chat/MainActivity.kt:179`) while decoding
on the CPU. That needs one `aether_decode_on_cpu(s)` in the C ABI; or the app
can read a new field it already knows, since it chose the backend.

### 3.5 Backward compatibility

* Rust: adding an enum variant breaks downstream exhaustive `match`es;
  `Backend` is not `#[non_exhaustive]` (`crates/aether/src/api.rs:199`). The
  changelog already states the Rust API is 0.x and "may change between minor
  versions" (`CHANGELOG.md:3–6`), so this is a minor-version note, not a break
  of the stable surface.
* C ABI: purely additive (new symbol, new header line, new `docs/c-api.md`
  row). Nothing existing changes meaning.
* AAR: additive (new static method, new JNI entry). Old apps see no change.
* A dropped session still returns its engine to `Model`'s idle slot
  (`crates/aether/src/api.rs:1456–1465`), so the second `session()` on the same
  model keeps both copies alive — no change needed there.

### 3.6 The exact places that change

| File:line | Change |
| --- | --- |
| `crates/aether/src/api.rs:199–214` | the new `Backend` variant + its doc |
| `crates/aether/src/api.rs:2627–2636` | `load_engine` arm → `gpu(path, opts, Mode::CpuDecode)` |
| `crates/aether/src/api.rs:2638–2650` | `gpu()` takes a mode instead of `Option<&[usize]>` |
| `crates/aether/src/session.rs:632–646` | `GpuSession` gains `decode: Option<Transformer>` (and its doc) |
| `crates/aether/src/session.rs:676–713` | new `open_prompt_gpu`, copying the two-`gguf::load` shape of `open_hybrid_or_gpu` — two loads are required, not just tidy: `GemmaGpu::with` rewrites the PLE formats in place (`crates/aether/src/model/gpu/gemma.rs:225–228`) |
| `crates/aether/src/session.rs:715–740` | `prefill`: `start == 0` → GPU chunks then handover; else the CPU (`cpu.forward_batch`) |
| `crates/aether/src/session.rs:780–782` | `hybrid()` stays `cpu.is_some()`; the new mode is **not** hybrid |
| `crates/aether/src/api.rs:2552–2561` | `Engine::prefill` unchanged *if* the logic lives in `GpuSession::prefill` |
| `crates/aether/src/api.rs:2564–2584` | `Engine::step` → CPU `forward` when `decode.is_some()` |
| `crates/aether/src/api.rs:2589–2591` | `has_device_argmax` false for the new mode (otherwise a stale `best`) |
| `crates/aether/src/api.rs:1630–1642` | `Session::eval`'s dispatch: the same two branches as `prefill`/`step` |
| `crates/aether/src/api.rs:2536–2543` | `Engine::batch` reports the GPU's 256 for the first pass |
| `crates/aether/src/api.rs:2325–2338` | `speculative` must refuse `lookup`/draft here (§4.4) |
| `crates/aether/src/api.rs:2773–2786` | `summary()` gains a "CPU decode: N cores" line |
| `crates/aether/src/model/gpu/gemma.rs:188`, `:620`, `:664` | promote `kc`/`vc` out of `_keep` into named fields (`_kc`, `_vc`) — today they are only kept alive by the `keep` vector |
| `crates/aether/src/model/gpu/gemma.rs:321–347` | `Options::cpu_cache` → `cached()` for `kc`/`vc` |
| `crates/aether/src/model/gpu/gemma.rs` (new method) | `download_cache(&self, cpu: &mut Transformer, n: usize)` |
| `crates/aether/src/model/gpu.rs:1292–1302` | `GpuNet::download_cache`; `Uniform` → `Err` (the guard in §3.2) |
| `crates/aether/src/model/transformer.rs:1169–1178` | new `cache_place`, `put_kv_range`, `put_conv_state` next to `conv_state`/`kv_cache` |
| `crates/aether/src/model/transformer.rs:1152–1170` | conv rollback after a handover (§4.4) |
| `crates/aether-capi/src/lib.rs:731–760` | the new `aether_open_gpu_cpu_decode` |
| `crates/aether-capi/include/aether.h:88–99` | the declaration + comment |
| `docs/c-api.md:35–40` | the calls table row |
| `docs/backends.md:5–11` | a `GpuWithCpuDecode` row; the GPU section's "What runs there" |
| `crates/aether-cli/src/args.rs:97–98`, `:176`, `:203`; `main.rs:261–264`; usage in `bench.rs:39`, `run.rs:52`, `serve.rs:88` | `--cpu-decode` |
| `android/aether/src/main/java/dev/aether/Aether.kt:196–203`, `:289`, `:298`; `.../cpp/aether_jni.c:60–75` | `openGpuCpuDecode`, `decodeOnCpu` |
| `android/app/src/main/java/dev/aether/chat/MainActivity.kt:155–180`, `:264` | a fourth spinner entry |
| `CHANGELOG.md:9` | the Unreleased entry, with the memory note |

Sketch of the two new edges (for size, not as code to paste):

```rust
// crates/aether/src/model/transformer.rs — the CPU's side of the layout
pub fn cache_place(&self, layer: usize) -> Option<(usize, usize, usize)>; // (off, rows, kv)
pub fn put_kv_range(&mut self, layer: usize, n: usize, keys: &[f32], values: &[f32]);
pub fn put_conv_state(&mut self, layer: usize, state: &[f32]);

// crates/aether/src/model/gpu/gemma.rs — the GPU's side
pub fn download_cache(&self, cpu: &mut Transformer, n: usize) -> Result<()>;
```

`put_kv_range` takes the *whole* per-layer slice (its row for position `p` at
`p * kv`) and knows the ring, so the arithmetic lives next to the code that
reads it (`crates/aether/src/model/transformer.rs:1253–1277`); `download_cache`
knows `cache_off`/`kv_dim`/`state_off` and never does modulo.

### 3.7 Behaviour over turns (the cache-coherence rule)

The CPU cache is the live one after the handover; the GPU's is a snapshot of
0..n. Therefore:

* `prefill(start == 0)`: GPU (chunked by `batch()`, `crates/aether/src/session.rs:729–733`
  is the shape), then handover.
* `prefill(start > 0)`: **the CPU**, because that cache holds the decode's
  positions. New turns therefore run at CPU prompt speed.
* `forget_from(start)` + a restart at 0 (`crates/aether/src/api.rs:1470–1473`,
  `:2220–2221`) re-runs the GPU prompt and re-hands the cache: correct, and the
  stale CPU rows are either rewritten or unreachable.

That second bullet is the reason for **P6b** (optional): before a GPU prompt at
`start > 0`, *upload* the CPU cache back to the GPU (the same gather inverted;
`GpuModel::load_kv` at `crates/aether/src/model/gpu.rs:1196–1207` is the
existing precedent for a CPU→GPU cache push). It is safe because a sliding
layer's GPU rows older than `pos - window + 1` are never read (the window is a
start position in both prompt and decode shaders,
`crates/aether/src/model/gpu/gemma.rs:753–790`) — so a ring that holds 768 of
4096 rows is enough to restore every readable row. Cost: one more copy of §1.7
per turn boundary, 2–4 ms. Without it, a 512-token second turn costs 3.9 s
(131 tok/s on the CPU, `plans/prompt-speed.md:18`) instead of 2.2 s (232 tok/s on
the GPU after P3, `plans/prompt-speed.md:382`).

---

## 4. Accuracy and correctness

### 4.1 What must match, and what cannot

**Must match** (otherwise the state is wrong, not just rounded):

* the set of layers copied and their order (§1.1);
* `kv_dim_of(l)` and the head-major position of each head inside a row
  (§1.2/§1.3);
* the ring slot: `pos % cache_rows[l]`, with `n - rows .. n` filled (§1.3);
* conv rows oldest-first, holding `B ⊙ x` (§1.4);
* `n` as the CPU's next position (§1.5).

**Will not match, bit for bit**: the f32 values. The GPU prompt runs Q4_0
weights with 8-bit activations through `q4_0_gemm_q8`/`qx_gemm`
(`crates/aether/src/model/gpu/gemma.rs:310–320`, `:17–19`) and sums in another
order, so its K/V rows differ from the CPU's by the same rounding its logits do:
4.3e-2 of the largest logit on LFM3 Q4_0's prompt
(`crates/aether/src/model/gpu/gemma.rs:1145–1167`), i.e. not a near-tie, a
different number. RoPE, positions, and the norms are identical by construction:
the GPU's tables come from the CPU (`:929–937`), and `qkv_norm.comp:40–84` does
what `transformer.rs:1302–1314` does, in the same order.

So the mode's contract is: *the tokens are the CPU's plain-greedy tokens up to
near-ties, and the cache is the correct state, with the prompt pass's rounding
in it*. That is the same contract the GPU decode already has with the CPU
(`docs/backends.md:34–37`), and the same one the plan states for P6
(`plans/prompt-speed.md:309–311`).

### 4.2 The layout test (no GPU, the arithmetic one)

`model/transformer.rs` tests, a new `device_cache_lands_in_the_ring`:

* build a `Transformer` for a config with one full and one sliding owner plus a
  shared layer (the Gemma 4 shape, or `Config` by hand);
* feed a device-shaped array where row `p` is `[p, p+1, …]`;
* assert, for the full layer, `key_cache[off + p*kv] == device[p*kv]`;
* for the sliding layer, only rows `n-rows..n` were copied, at `p % rows`, the
  rest still zero;
* the shared layer's `cache_place` is `None`;
* run it twice with `n < rows` and `n > rows` (the wrap): 0..2048 into 768 slots
  is the case that gets written wrong;
* the conv variant: 13 × 6 × dim, oldest first.

This is the test that catches the off-by-one, and it needs no phone, no GPU and
no golden.

### 4.3 The proof test (the plan's check)

Two tests in `model/gpu/gemma.rs`, modelled on the existing CPU-vs-GPU prompt
tests (`:1145–1167`, `:1188–1205`):

1. **`gemma4_gpu_prompt_cpu_decode`** — `testdata/gguf/gemma-4-E2B-it-Q4_0.gguf`,
   loaded twice: `GemmaGpu` with `Options { cpu_cache: true, .. }` and a CPU
   `Transformer` on `Format::Q4_0` (the app's own configuration, not F32).
   `forward_batch(&ids, 0)` on the 30-token golden prompt
   (`hostdata/gemma4/ref.safetensors`'s `short_ids`, used at
   `crates/aether/src/model/gguf.rs:584–632`), `download_cache(&mut cpu, ids.len())`,
   then 16 greedy tokens through `cpu.forward(next, pos)`. Compare with
   `greedy_ids` from the same golden (the `gemma4_matches_transformers` check at
   `crates/aether/src/model/gguf.rs:626–631`) **and** with a CPU-prompt run of
   the same ids.
2. **`lfm3_gpu_prompt_cpu_decode`** — `LFM3-1.7B-QAD-Q4_0.gguf` the same way,
   which exercises the 13 conv states; golden `lfm3/ref.safetensors`'s
   `greedy_ids` (`crates/aether/src/model/gguf.rs:521–526`).

Fork rule, the repo's existing convention: when the two texts differ at token
`d`, look up the other token's logit **in the same logits vector** and require
`(l[ours] − l[theirs]) / max|l| < 2e-2` — `crates/aether/src/session.rs:1199–1209`,
the same rule the DSP and lookup tests use.

A third, optional assertion bounds the cache itself: for each layer,
`max|k_gpu − k_cpu| / max|k_cpu|` after a GPU prompt and after a CPU prompt,
printed and asserted below a bound measured once (a wrong layer or offset gives
≥ 0.5; the arithmetic gives ~1e-3..1e-2). Print it in the first run, then freeze
the number in the assert — the pattern the plan already uses for KL
(`plans/prompt-speed.md:344–348`).

An API-level test (needs Vulkan, `optional_golden`-gated like
`gpu_generation_and_reuse`, `crates/aether/src/api.rs:3515–3556`):
`gpu_prompt_cpu_decode_matches_the_cpu` — `Model::load` with the new backend and
with `Backend::Cpu`, `generate(temperature 0, max_tokens 16)` on the golden
prompt, texts equal up to the gap rule, `Stats.prefill_tokens` equal, and a
second turn reusing the cache (`stats.reused_tokens > 0`).

### 4.4 The conv rollback hole (LFM3), and lookup

`Transformer::restore_conv` restores from `conv_snap`, the last 33 states per
conv layer (`crates/aether/src/model/transformer.rs:1152–1170`, filled at
`:563–565`, `:592–599`). After a handover only the *current* state exists, so
`conv_snap` is zeroed garbage. Anything that rolls back — prompt lookup, a
draft model — would corrupt the conv state silently.

Also: `Session::run` routes `lookup`/draft through `speculative`
(`crates/aether/src/api.rs:2317–2338`), and for `Engine::Gpu` that calls
`GpuSession::generate_lookup` — the **GPU decode loop**
(`crates/aether/src/session.rs:791–880`); in this mode it would ignore the CPU
decoder entirely.

Decision: refuse `GenerateOptions::lookup > 0` and `LoadOptions::draft` for this
backend (`ErrorKind::Unsupported`, as `Model::load` already does for a draft on a
non-CPU backend at `crates/aether/src/api.rs:323–325`). The alternative — filling
`conv_snap` by re-running the last 33 prompt tokens on the CPU at handover — is
0.3–1 s at 2048 for LFM3's 13 conv layers, for an opt-in feature.

---

## 5. Risks and open questions

**R1 — memory (the big one).** +2.8 GB (Gemma 4 Q4_0) / +1.05 GB (LFM3
QAD-Q4_0) of private, repacked weights (`crates/aether/src/weight.rs:386–390`,
`:73–77`) on top of the GPU session's memory: 3.41 GB measured for Gemma 4
(`plans/gemma4-close.md:39`) ⇒ ~6.2 GB peak; LFM3's GPU PSS is unmeasured, and
its CPU copy is a quarter the size. These are file-size derivations, not
measurements: **measure peak RSS first**, before committing to the shape. Levers,
in order of payoff:
(a) release the GPU-side mapped matrix pages after upload — `GemmaGpu` keeps the
whole `Weights` (`crates/aether/src/model/gpu/gemma.rs:170`) but only reads the
token embedding (`:919`) and the PLE table (`:1012`) after `with()`, so
`Store::release()` (`crates/aether/src/weight.rs:73–77`) on the rest would drop
~1.3 GB of file pages; (b) refuse on devices below some RAM; (c) the lazy
alternative — finish the prompt, drop the GPU session, open a CPU one and load
the cache into it — trades peak memory for a second cold load of the 2.8 GB file
inside TTFT, and for a new API step; not attractive against a 5.5 s target.

**R2 — load time.** The CPU repack is a full pass over 2.8 GB. Unmeasured here;
it is on the `Model::load` path an app calls when it opens a chat. Measure it
next to the P6 numbers; the app already loads off the UI thread
(`android/app/src/main/java/dev/aether/chat/MainActivity.kt:162–176`).

**R3 — the copy rate is unmeasured** (§2.3). Any of 2–25 ms is 0.05–0.5 % of
TTFT, so this is a measurement to record, not a risk to the design. `HOST_CACHED`
for `kc`/`vc` may also slow the GPU's own writes (snooping,
`crates/aether/src/kernels/vulkan.rs:245–247`), so A/B both.

**R4 — the ring gather** (§4.2). This is the one place a plausible-looking
implementation is silently wrong for exactly the sliding layers, which are 12 of
Gemma 4's 15 and 5 of LFM3's 11. The wrap case (`n > rows`) is the one to test.

**R5 — a stale device argmax** (§1.5). `Engine::has_device_argmax` must be
false; otherwise the first reply token repeats forever. Cheap to get wrong, high
consequence, one line to fix.

**R6 — `lookup`/draft** (§4.4): silently reads the wrong engine today.

**R7 — turn boundaries** (§3.7): without P6b, turn 2+ uses the CPU prompt
(3.9 s instead of 2.2 s for 512 new tokens); with it, one more copy and one more
invariant (the upload must cover `window` rows).

**R8 — it is only worth shipping after P4/P5.** At P3's 173 tok/s
(`plans/prompt-speed.md:382`) the GPU prompt at 2048 is 11.8 s — still 2× better
than the CPU's 23.3 s, but far from the 5.5 s target (`plans/prompt-speed.md:96`).
P6's numbers must be taken on the P5 build or later, or they will read as a
failure of P6.

**R9 — perplexity path.** `Options::all_logits` (`crates/aether/src/model/gpu.rs:307–309`)
is not used by this mode and must stay off (256 MiB). `vk_gemma`'s PPL/KL is
unaffected because the GPU prompt is unchanged — assert that, since "unchanged"
is the cheapest thing to break.

**R10 — audio/vision.** A CPU-only path in `plain` already refuses images and
audio on non-CPU engines (`crates/aether/src/api.rs:2234–2236`). This mode *has*
a CPU model, so chat-with-images could plausibly run there; do not enable it in
P6 — the mmproj encoder and the prompt would then be on different sessions.

---

## 6. Decisions the user must make

1. **The surface.** New `Backend::GpuWithCpuDecode { cores }` + `aether_open_gpu_cpu_decode`
   + `Aether.openGpuCpuDecode` (recommended), or an option on `LoadOptions`, or
   automatic on every GPU session. This is the plan's stop-and-ask
   (`plans/prompt-speed.md:305–308`).
2. **The scope of the first commit.** P6a = GPU prompt only at position 0, all
   later work on the CPU (smaller, no new invariant). P6b = also upload the CPU
   cache back before each new turn's GPU prompt (2–4 ms a turn; keeps every turn
   fast). Recommend P6a now, P6b as its own commit if the numbers ask for it.
3. **The model guard.** Refuse uniform models (`GpuNet::Uniform`: Qwen, SmolLM2,
   Llama) with `Unsupported`, since their CPU prompt is 3.6× the GPU's
   (`docs/benchmarks.md:10–12`), or allow them and document it?
4. **The first token.** The GPU's logits (recommended, 0 ms) or a CPU re-step of
   the last prompt token (+29 ms, §2.4)?
5. **The memory ceiling.** Measured: both models peak at 4.6 GB PSS for
   Gemma 4, 3.3 GB with the "release the GPU's mapped matrix pages"
   optimisation (R1a); LFM3 3.3 / 2.3 GB (`p6-numbers-2026-11-15.md`). Ship
   with the copy and make R1a part of P6 (recommended — it is cheap and drops
   1.4 GB of charged PSS), leave R1a out, or gate by device RAM?
6. **`lookup` / draft models.** Refuse them on this backend (recommended, §4.4),
   or re-run the last 33 prompt tokens on the CPU to fill `conv_snap`
   (0.3–1 s for LFM3, nothing for Gemma 4 which has no conv layers)?
7. **The `HOST_CACHED` cache** (§2.1): **answered by measurement** — 22.8 GB/s
   in both types, so keep the current memory type. The copy is 1.93 ms, not a
   decision point.
8. **Naming.** `GpuWithCpuDecode` / `aether_open_gpu_cpu_decode` /
   `openGpuCpuDecode`, and the CLI flag `--cpu-decode` (mirroring
   `--cpu-prompt`). Say if you want different names before the C ABI is set,
   because the symbol is the expensive thing to change later.

After the answers: one commit for the mechanism + layout test + the two GPU
tests, one for the API/C ABI/AAR surface, one for the docs and the phone
numbers, per the branch's one-step-one-commit rule
(`plans/prompt-speed.md:114–116`).

---

## Appendix A: the call flow as it would run

```
Session::generate                       api.rs:1668
  run → plain                           api.rs:2130, :2210
    sampler = sampler(...)              api.rs:2139   (RNG lives here; never on a device)
    start  = reusable(...)              api.rs:2220   (0 for a fresh prompt)
    logits = Engine::prefill            api.rs:2231
      GpuSession::prefill               session.rs:715
        start == 0 and decode.is_some()
          GpuNet::forward_batch, chunks of batch()=256    gemma.rs:995
            ... 36 submit+fence per chunk                 gemma.rs:1018, :1038
          GemmaGpu::download_cache(n)                     new
            for owning layers: put_kv_range(l, n, ...)   new
            for conv layers:   put_conv_state(l, ...)    new
        else: Transformer::forward_batch(tokens, start)  transformer.rs (CPU)
    loop: sampler.pick(logits)          api.rs:2266
          Engine::step                  api.rs:2564
            GpuSession → Transformer::forward(token, pos)   transformer.rs:1180
```

## Appendix B: numbers to quote in the commit message and the docs

| | Gemma 4 E2B Q4_0 | LFM3 1.7B QAD-Q4_0 |
| --- | --- | --- |
| owning caches | 15 of 35 | 11 of 24 |
| GPU cache, K+V, seq_len 2048 | 72 MiB | 88 MiB |
| CPU cache, K+V, seq_len 2048 | 42 MiB | 58 MiB |
| handed over at n = 2048 | 42.0 MiB | 58.6 MiB (incl. 0.6 MiB conv) |
| same at seq_len 4096: GPU / CPU | 144 / 66 MiB | 176 / 106 MiB |
| copy time at 2048 (2–20 GB/s) | 2.0–4.4 ms | 2.7–6.1 ms |
| GPU prompt at 2048, P3 / target | 11.8 s / 5.12 s | (measure) |
| CPU prompt at 2048 | 23.3 s (88 tok/s) | (measure) |
| decode, CPU vs GPU | 34.5 vs 18.3 tok/s | 26.1 vs 20.2 tok/s (other sessions) |
| extra host weights | +2.8 GB | +1.05 GB |

Decode numbers: `plans/prompt-speed.md:298`, `plans/kquant-decode.md:8`,
`plans/prompt-speed.md:380`. Prompt numbers: `plans/prompt-speed.md:95–98`,
`:382`.
