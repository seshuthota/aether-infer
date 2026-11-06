# C API

`crates/aether-capi` builds `libaether.so` (a cdylib) with the header
`crates/aether-capi/include/aether.h`. It is the surface meant to stay
stable (semver from 1.0); the Android app reaches the engine through it.

```
cargo build --release -p aether-capi [--features vulkan,hexagon]
cc -O2 -Icrates/aether-capi/include app.c -Ltarget/release -laether
```

## Rules

- Every function returns a code: `AETHER_OK` (0), `AETHER_ERR_ARGUMENT`,
  `AETHER_ERR_LOAD`, `AETHER_ERR_PANIC` (a bug) or `AETHER_ERR_BACKEND`
  (the GPU or DSP failed while running). `aether_last_error()` gives the
  message for the calling thread. Nothing aborts the caller: a Rust panic is
  caught at the boundary and turned into `AETHER_ERR_PANIC`.
- An `AetherSession *` is opaque; free it once with `aether_close`. Do not
  use one session from two threads at the same time.
- Strings in are NUL-terminated UTF-8 and only read during the call. Text
  out is bytes: a piece passed to the callback can end inside a multi-byte
  character, and the next piece completes it.
- Output buffers follow one rule: the size always comes back in `*n_…`, the
  data only if `cap` is large enough (else `AETHER_ERR_ARGUMENT`; call again
  with a bigger buffer).

## Calls

| Call | What |
| --- | --- |
| `aether_version()` | the library version, e.g. `"0.1.0"` |
| `aether_open(path, cores, max_seq, &s)` | load on the CPU (`cores` e.g. `"2-7"`, or NULL) |
| `aether_open_gpu(path, cores, max_seq, &s)` | load for the GPU; with `cores`, prompts on the CPU |
| `aether_open_dsp(path, dir, max_seq, &s)` | load for the Hexagon DSP (`dir`: writable) |
| `aether_generate(s, prompt, chat, temperature, top_p, max_tokens, seed, cb, user, &stats)` | generate and stream the reply |
| `aether_set_lookup(s, k, ngram)` | prompt lookup decoding for later `aether_generate` calls |
| `aether_prompt_on_cpu(s)` | 1 if prompts run on the CPU |
| `aether_vocab_size(s)` | the length of the logits |
| `aether_tokenize(s, text, tokens, cap, &n)` | text to token ids |
| `aether_detokenize(s, tokens, n, buf, cap, &n_bytes)` | token ids to bytes |
| `aether_eval(s, tokens, n, pos, logits, cap)` | one pass; the last token's logits |
| `aether_last_error()` | the last error's message on this thread |
| `aether_close(s)` | free the session |

`aether_eval` runs positions in order: `pos` may not skip past the
positions already run, and LFM3 and Gemma 4 (conv layers, sliding windows)
cannot step back except to 0. `aether_generate` starts over at 0.

## Examples

- `crates/aether-capi/examples/c/smoke.c`: open, generate, print the stats.
- `crates/aether-capi/examples/c/logits.c`: a greedy loop of one's own with
  `aether_tokenize`, `aether_eval` and `aether_detokenize`.
- `android/aether/`: the Android library (AAR): `dev.aether.Aether` in Kotlin and its JNI shim, `src/main/cpp/aether_jni.c`.
