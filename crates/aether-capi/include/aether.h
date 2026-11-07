/* Aether: a from-scratch LLM inference engine. C interface.
 *
 * Load a model, stream generated text through a callback, close it. Or, for
 * a sampling loop of your own: tokenize, eval (logits of the last token),
 * pick the next token, eval it, and detokenize.
 * Every function returns an error code (AETHER_OK = 0) instead of crashing;
 * aether_last_error() describes the last failure on the calling thread.
 * A session must not be used from two threads at the same time.
 */
#ifndef AETHER_H
#define AETHER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AETHER_OK          0
#define AETHER_ERR_ARGUMENT 1  /* null / non-UTF-8 argument, prompt too long */
#define AETHER_ERR_LOAD    2   /* model file missing or unreadable */
#define AETHER_ERR_PANIC   3   /* internal error (a bug); see aether_last_error */
#define AETHER_ERR_BACKEND 4   /* the GPU or the DSP failed while running */

/* The library's version, e.g. "0.1.0" (a static string). */
const char *aether_version(void);

typedef struct AetherSession AetherSession;

typedef struct {
    uint32_t prefill_tokens;
    double prefill_ms;
    uint32_t decode_tokens;
    double decode_ms;
} AetherStats;

/* Receives `len` bytes of UTF-8 text (a piece may end inside a multi-byte
 * character; the next piece completes it). Return non-zero to continue,
 * 0 to stop. */
typedef int (*AetherTokenCallback)(const uint8_t *bytes, size_t len, void *user);

/* Loads a .gguf file, Hugging Face checkpoint directory or llama2.c .bin.
 * cores: e.g. "2-7" (one thread per listed core), or NULL / "" for one
 * thread. max_seq: longest prompt + reply in tokens. */
int aether_open(const char *path, const char *cores, uint32_t max_seq, AetherSession **out);

/* Loads a Q4_0 or Q4_K_M .gguf for decoding on the GPU (Vulkan). cores as in
 * aether_open: if given, a second copy of the model on those CPU cores runs
 * each prompt as one batch and hands its KV cache to the GPU (the CPU runs
 * prompts faster than the GPU on the phone; twice the memory); NULL / ""
 * runs the prompt on the GPU, batched as well. Gemma 4 runs its prompt on
 * the GPU even with cores (aether_prompt_on_cpu tells which). Fails with
 * AETHER_ERR_LOAD if the library was built
 * without the vulkan feature, there is no usable GPU, or a matrix is in a
 * format the GPU does not read (other than Q4_0, Q5_0, Q8_0, Q4_K, Q6_K). */
int aether_open_gpu(const char *path, const char *cores, uint32_t max_seq, AetherSession **out);

/* Loads a --pure Q4_0 .gguf (or a Q4_K_M one) for the Hexagon DSP: prompts
 * in batches on its matrix unit (HMX; for Q4_K_M, 8 tokens a call on the
 * vector units), then one DSP call per token. dir: a writable directory
 * the DSP library is written to and loaded from (an app's files directory).
 * Fails with AETHER_ERR_LOAD if the library was built without the hexagon
 * feature, the DSP cannot be opened, or a matrix is in another format
 * (Q4_0, Q5_0, Q8_0, Q4_K and Q6_K work). */
int aether_open_dsp(const char *path, const char *dir, uint32_t max_seq, AetherSession **out);

/* Generates a reply. chat != 0 uses the loaded model's chat template;
 * temperature 0 = greedy; seed 0 is taken as 1. The prompt plus max_tokens
 * must fit max_seq (AETHER_ERR_ARGUMENT otherwise). stats may be NULL. */
int aether_generate(AetherSession *session, const char *prompt, int chat,
                    float temperature, float top_p, uint32_t max_tokens, uint64_t seed,
                    AetherTokenCallback on_text, void *user, AetherStats *stats);

/* Keeps a reasoning span (LFM3's and Gemma 4's ` thinking` … `</think>`)
 * out of aether_generate's callback. Off by default. */
int aether_set_hide_think(AetherSession *session, int hide);

/* The chat template's reasoning switch: 0 renders the prompt without a
 * reasoning span (LFM3 then answers directly), 1 with one, -1 the family's
 * default (the initial state). Changes the prompt, not just the callback. */
int aether_set_thinking(AetherSession *session, int thinking);

/* Prompt lookup decoding for later aether_generate calls: up to k draft
 * tokens copied from the last earlier match of the last `ngram` tokens,
 * checked in one batched pass. Faster when the reply repeats the prompt
 * (code edits, quoting). k = 0 turns it off; ngram >= 1 (2 is a good default).
 * The GPU and the DSP check up to 7 drafts per pass. */
int aether_set_lookup(AetherSession *session, uint32_t k, uint32_t ngram);

/* 1 if the session's prompts run on the CPU (aether_open, or aether_open_gpu
 * with cores for a model that takes a CPU prompt), 0 if on the GPU or the
 * DSP, AETHER_ERR_ARGUMENT for NULL. */
int aether_prompt_on_cpu(const AetherSession *session);

/* Tokens in the vocabulary: the floats aether_eval writes (0 for NULL). */
uint32_t aether_vocab_size(const AetherSession *session);

/* The token ids of text (with the start token the model family adds).
 * *n_tokens always receives the count; the ids are written only if cap is
 * at least that, else AETHER_ERR_ARGUMENT (call again with a larger buffer). */
int aether_tokenize(AetherSession *session, const char *text, uint32_t *tokens, size_t cap, size_t *n_tokens);

/* The UTF-8 bytes of n tokens (not NUL-terminated); sizes as in
 * aether_tokenize. An id outside the vocabulary is AETHER_ERR_ARGUMENT. */
int aether_detokenize(AetherSession *session, const uint32_t *tokens, size_t n, uint8_t *buf, size_t cap, size_t *n_bytes);

/* Runs n tokens from position pos in one pass and writes the last token's
 * logits (aether_vocab_size floats; cap must hold them). Positions go in
 * order: pos may not skip past the positions already run, and LFM3 and
 * Gemma 4 (conv layers, sliding windows) cannot step back except to 0. On
 * the GPU and the DSP, n is at most their batch. aether_generate starts
 * over at 0. */
int aether_eval(AetherSession *session, const uint32_t *tokens, size_t n, uint32_t pos, float *logits, size_t cap);

/* Message for the last error on this thread; valid until the next call. */
const char *aether_last_error(void);

/* Frees a session (NULL allowed). */
void aether_close(AetherSession *session);

#ifdef __cplusplus
}
#endif
#endif
