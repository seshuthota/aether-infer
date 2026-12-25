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
#define AETHER_ERR_ARGUMENT 1  /* null / non-UTF-8 / malformed argument */
#define AETHER_ERR_LOAD    2   /* model file missing, unreadable or malformed */
#define AETHER_ERR_PANIC   3   /* internal error (a bug); see aether_last_error */
#define AETHER_ERR_BACKEND 4   /* the GPU or the DSP failed while running */
#define AETHER_ERR_UNSUPPORTED 5 /* this build, phone or backend cannot do it (no vulkan /
                                  * hexagon feature, no usable GPU or DSP, a model with no
                                  * path on that backend, a request this model has no part
                                  * for); another backend may (before 2026-11-28: AETHER_ERR_LOAD) */
#define AETHER_ERR_CONTEXT 6   /* the prompt or conversation + max_tokens does not fit the
                                * context (before 2026-11-28: AETHER_ERR_ARGUMENT) */

/* Roles of an AetherMessage. */
#define AETHER_ROLE_SYSTEM    0
#define AETHER_ROLE_USER      1
#define AETHER_ROLE_ASSISTANT 2

/* Why a reply ended (AetherStatsV2.finish). */
#define AETHER_FINISH_LENGTH    0  /* max_tokens, or the end of the context */
#define AETHER_FINISH_EOG       1  /* the model's end-of-turn / end-of-text token */
#define AETHER_FINISH_STOP      2  /* a stop string */
#define AETHER_FINISH_CANCELLED 3  /* the callback returned 0 */
#define AETHER_FINISH_TOOL_CALLS 4 /* the model called tools (aether_chat_json) */

/* KV cache element formats (aether_open_kv). */
#define AETHER_KV_F32 0
#define AETHER_KV_F16 1  /* half the cache's memory and bytes read per token */
#define AETHER_KV_Q8_0 2 /* about a quarter of f32's (34 bytes per 32 elements);
                            head sizes multiples of 32, else AETHER_ERR_UNSUPPORTED */

/* The library's version, e.g. "0.1.0" (a static string). */
const char *aether_version(void);

typedef struct AetherSession AetherSession;

typedef struct {
    uint32_t prefill_tokens;
    double prefill_ms;
    uint32_t decode_tokens;
    double decode_ms;
} AetherStats;

/* One message of a conversation: role is an AETHER_ROLE_*, content
 * NUL-terminated UTF-8 (only read during the call). */
typedef struct {
    int role;
    const char *content;
} AetherMessage;

/* The full stats of a call. Set size = sizeof(AetherStatsV2) before passing
 * it: fields are only ever added at the end, and only the first `size`
 * bytes are written, so a caller built against an older header keeps
 * working. */
typedef struct {
    size_t size;
    uint32_t prefill_tokens;   /* prompt tokens run in this call */
    double prefill_ms;
    uint32_t decode_tokens;
    double decode_ms;
    uint32_t reused_tokens;    /* prompt tokens taken from the KV cache instead */
    uint32_t reply_tokens;     /* reply tokens, an end token not counted */
    int finish;                /* an AETHER_FINISH_* */
    uint32_t dropped;          /* AETHER_DROPPED_* bits: sampling dropped for lookup */
    uint32_t draft_passes;     /* checking passes with lookup or a draft model */
    uint32_t drafted;          /* tokens proposed; accepted: the model agreed */
    uint32_t accepted;
} AetherStatsV2;

/* Sampling a call dropped (AetherStatsV2.dropped): prompt lookup checks
 * drafts against the plain distribution. */
#define AETHER_DROPPED_MIN_P     1
#define AETHER_DROPPED_PENALTIES 2

/* Everything one aether_chat_opts / aether_chat_json_opts call samples with;
 * nothing is kept in the session. Fill it with aether_options_default, then
 * change fields. Fields are only ever added at the end: size (set by
 * aether_options_default) says how many bytes the caller has, the rest take
 * the defaults. */
typedef struct {
    size_t size;
    uint32_t max_tokens;       /* default 256 */
    uint64_t seed;             /* 0 (default): from the clock */
    float temperature;         /* negative (default): the model family's */
    float top_p;               /* negative (default): the family's, and its top-k */
    int top_k;                 /* -1 (default): as top_p says; 0 off */
    float min_p;               /* 0 (default) off */
    float repeat_penalty;      /* 1 (default) off */
    uint32_t repeat_last_n;    /* default 64 */
    uint32_t lookup;           /* prompt lookup's draft tokens; 0 (default) off */
    uint32_t lookup_ngram;     /* default 2, at least 1 */
    int thinking;              /* -1 (default) the family's, 0 off, 1 on */
    int hide_think;            /* non-zero: a reasoning span is kept out of on_text */
    uint32_t draft_k;          /* draft tokens per pass with a draft model; 0 (default) off */
} AetherOptions;

/* Reports reading a prompt: done of total new tokens (the tokens the KV cache
 * already held are not counted). Return non-zero to continue, 0 to stop. */
typedef int (*AetherProgressCallback)(size_t done, size_t total, void *user);

/* Receives `len` bytes of UTF-8 text (a piece may end inside a multi-byte
 * character; the next piece completes it). Return non-zero to continue,
 * 0 to stop. */
typedef int (*AetherTokenCallback)(const uint8_t *bytes, size_t len, void *user);

/* Loads a .gguf file, Hugging Face checkpoint directory or llama2.c .bin.
 * cores: e.g. "2-7" (one thread per listed core), or NULL / "" for one
 * thread. max_seq: longest prompt + reply in tokens. */
int aether_open(const char *path, const char *cores, uint32_t max_seq, AetherSession **out);

/* aether_open with the KV cache's element format: AETHER_KV_F32,
 * AETHER_KV_F16 or AETHER_KV_Q8_0 (anything else is AETHER_ERR_ARGUMENT). */
int aether_open_kv(const char *path, const char *cores, uint32_t max_seq, int kv_cache, AetherSession **out);

/* aether_open_kv for a mixture-of-experts model (MiniCPM5) whose routed
 * experts are read from the file through a cache of expert_cache_bytes:
 * the model runs in less memory than its file, with the same output.
 * 0 keeps every expert mapped. A model without experts ignores it; a budget
 * below one token's experts (about 33 MB for MiniCPM5) is AETHER_ERR_ARGUMENT.
 * expert_pack: NULL, or the model's expert pack (aether_pack_experts) to read
 * them from instead, one read an expert; a pack of another file is
 * AETHER_ERR_LOAD. expert_predictor: NULL, or a trained predictor of the
 * experts (MiniCPM5: OpenBMB's expert_prefetch_predictor.safetensors) to
 * choose what the cache reads ahead, same output; one of another model is
 * AETHER_ERR_LOAD, one without an expert cache AETHER_ERR_ARGUMENT.
 * AETHER_EXPERT_IO in the environment sets the reading threads (default 4). */
int aether_open_experts(const char *path, const char *cores, uint32_t max_seq, int kv_cache, uint64_t expert_cache_bytes,
                        const char *expert_pack, const char *expert_predictor, AetherSession **out);

/* aether_open_kv for a looped model (Dory2), running its shared middle layers
 * loops times a token: 1 to 4, 0 for the file's own count. More loops answer
 * better and cost more time and KV cache per token. A count the model does not
 * take, or any but 0 for a model without loops, is AETHER_ERR_LOAD. */
int aether_open_loops(const char *path, const char *cores, uint32_t max_seq, int kv_cache, uint32_t loops, AetherSession **out);

/* aether_open_loops with the prompts' matrix products on the Hexagon DSP: a
 * Dory2 session on cores whose prompts of 32 tokens or more, later turns'
 * too, run about four times as fast, over the same one copy of the weights.
 * dir as in aether_open_dsp. AETHER_ERR_UNSUPPORTED without the hexagon
 * feature or a usable DSP: open it with aether_open_loops then. A model
 * without loops takes only loops 0, and opens as aether_open_dsp_cpu_decode
 * does. */
int aether_open_loops_dsp(const char *path, const char *dir, const char *cores, uint32_t max_seq, int kv_cache, uint32_t loops,
                          AetherSession **out);

/* The loops per token of a looped model (Dory2); 0 for a model without loops. */
int aether_loops(const AetherSession *session);

/* Runs a looped model with this many loops per token from now on (1 to 4 for
 * Dory2.0-4B), without loading it again. A count other than aether_loops
 * empties the KV cache, so the next prompt is read whole; the same one changes
 * nothing. A count the model does not take, or a model without loops, is an
 * error and changes nothing. Not during a call on the session. */
int aether_set_loops(AetherSession *session, uint32_t loops);

/* Writes the expert pack of the MoE model at path to out_path, for aether_open_experts' expert_pack: the
 * experts with each one's matrices side by side, so a cache miss is one read (8.2 GB for MiniCPM5 Q4_K_M; once,
 * offline or at install). AETHER_ERR_ARGUMENT for a model without experts, AETHER_ERR_LOAD on a read or write
 * failure. */
int aether_pack_experts(const char *path, const char *out_path);

/* What the expert cache did since the model was loaded. */
typedef struct {
    uint64_t hits;       /* experts a token needed that were in the cache */
    uint64_t misses;     /* experts read when a token needed them */
    uint64_t prefetched; /* experts read ahead for the next layer */
    uint64_t bytes_read; /* bytes read from the model file */
    uint64_t cancelled;  /* read-ahead dropped before its read: the layer chose others */
    uint64_t wait_ns;    /* nanoseconds spent waiting for experts to arrive */
    uint64_t skipped;    /* chosen experts left unused on a miss (opt-in AETHER_EXPERT_SKIP) */
} AetherExpertStats;

/* Fills out; AETHER_ERR_ARGUMENT for a session without an expert cache. */
int aether_expert_cache_stats(const AetherSession *session, AetherExpertStats *out);

/* aether_open with a vision encoder: mmproj is llama.cpp's mmproj GGUF of
 * the model, for aether_decide_images (Intern-Decision, e.g.
 * mmproj-Intern-Decision-0.8B-f16.gguf) or aether_chat_vision (LFM3-VL,
 * mmproj-LFM3-VL-2B-F16.gguf or -Q8_0). image_max_tokens: the most tokens
 * one image becomes, each 32 x 32 pixels (larger images are scaled down);
 * 0 means the default, 256. On the CPU; aether_open_media_gpu and
 * aether_open_media_dsp open LFM3-VL and LFM3-Audio on the others. */
int aether_open_vision(const char *path, const char *mmproj, const char *cores, uint32_t max_seq, uint32_t image_max_tokens,
                       AetherSession **out);

/* Loads a Q4_0 or Q4_K_M .gguf for decoding on the GPU (Vulkan). cores as in
 * aether_open: if given, a second copy of the model on those CPU cores runs
 * each prompt as one batch and hands its KV cache to the GPU (the CPU runs
 * prompts faster than the GPU on the phone; twice the memory); NULL / ""
 * runs the prompt on the GPU, batched as well. Gemma 4 runs its prompt on
 * the GPU even with cores (aether_prompt_on_cpu tells which). Fails with
 * AETHER_ERR_UNSUPPORTED if the library was built without the vulkan
 * feature, there is no usable GPU, the model has no GPU path (Qwen3,
 * Qwen3.5), or a matrix is in a format the GPU does not read (other than
 * Q4_0, Q5_0, Q8_0, Q4_K, Q6_K): aether_open may still run it. */
int aether_open_gpu(const char *path, const char *cores, uint32_t max_seq, AetherSession **out);

/* Loads for the GPU prompt and the CPU decode: the prompt batched on the
 * GPU, its KV cache (and LFM3's conv states) copied into a CPU copy of the
 * model on cores, which then decodes. Later turns prompt on the CPU.
 * aether_prompt_on_cpu stays 0; aether_decode_on_cpu is 1. Twice the
 * weights in memory (the GPU's mapped pages are released after the upload).
 * Gemma 4 and LFM3 only; a uniform model (Qwen, SmolLM2, Llama) returns
 * AETHER_ERR_UNSUPPORTED. A build without vulkan falls back to a CPU
 * session on cores; a Vulkan build with no usable GPU fails with
 * AETHER_ERR_UNSUPPORTED, as aether_open_gpu does, and so does a format
 * the GPU does not read. */
int aether_open_gpu_cpu_decode(const char *path, const char *cores, uint32_t max_seq, AetherSession **out);

/* Loads a --pure Q4_0 .gguf (or a Q4_K_M one) for the Hexagon DSP: prompts
 * in batches on its matrix unit (HMX; for Q4_K_M, 8 tokens a call on the
 * vector units), then one DSP call per token. dir: a writable directory
 * the DSP library is written to and loaded from (an app's files directory).
 * Fails with AETHER_ERR_UNSUPPORTED if the library was built without the
 * hexagon feature, the DSP cannot be opened (no FastRPC, or a phone that
 * refuses unsigned modules), the model has no DSP path, or a matrix is in
 * another format (Q4_0, Q5_0, Q8_0, Q4_K and Q6_K work). */
int aether_open_dsp(const char *path, const char *dir, uint32_t max_seq, AetherSession **out);

/* aether_open_dsp with an LFM3 DFlash2 drafter (draft: a dflash GGUF, e.g.
 * LFM3-1.7B-DFlash2-Q4_0.gguf): both run on the DSP. Drafting is off until
 * aether_set_draft or AetherOptions.draft_k turns it on. */
int aether_open_dsp_draft(const char *path, const char *draft, const char *dir, uint32_t max_seq, AetherSession **out);

/* aether_open_dsp for the DSP's prompt and the CPU's decode: the prompt on
 * the DSP, its KV cache (and LFM3's conv states) copied to a CPU copy of
 * the model on cores (e.g. "2-7"), which decodes; later turns prompt on the
 * CPU. LFM3 and Gemma 4; a uniform model (Qwen, SmolLM2, Llama) fails with
 * AETHER_ERR_UNSUPPORTED, as does a build without hexagon. Twice the weights in
 * memory. Dory2 as well: a session of aether_open_loops at the default count
 * whose prompts of 32 tokens or more, later turns' too, have their matrix
 * products on the DSP, over one copy of the weights; aether_set_loops works
 * on it. */
int aether_open_dsp_cpu_decode(const char *path, const char *dir, const char *cores, uint32_t max_seq, AetherSession **out);

/* Generates a reply. chat != 0 uses the loaded model's chat template;
 * temperature 0 = greedy; seed 0 is taken as 1. A negative temperature or
 * top_p takes the model family's own (a negative top_p its top-k too;
 * otherwise top-k is off). The prompt plus max_tokens must fit max_seq
 * (AETHER_ERR_CONTEXT otherwise). stats may be NULL; aether_last_stats
 * has the rest. */
int aether_generate(AetherSession *session, const char *prompt, int chat,
                    float temperature, float top_p, uint32_t max_tokens, uint64_t seed,
                    AetherTokenCallback on_text, void *user, AetherStats *stats);

/* Generates the assistant's next message of the conversation msgs[0..n],
 * rendered in the model family's chat template (with aether_set_thinking's
 * switch), streamed as aether_generate does; sampling as there. The session
 * keeps its KV cache between calls, so the same conversation sent again
 * with the reply and a new user message appended runs only its new tokens
 * (stats->reused_tokens). The rendered conversation plus max_tokens must fit
 * max_seq (aether_chat_prompt_len; AETHER_ERR_CONTEXT otherwise); a model
 * without a chat template (llama2.c) is AETHER_ERR_UNSUPPORTED. stats may be NULL;
 * else set stats->size. */
int aether_chat(AetherSession *session, const AetherMessage *msgs, size_t n,
                float temperature, float top_p, uint32_t max_tokens, uint64_t seed,
                AetherTokenCallback on_text, void *user, AetherStatsV2 *stats);

/* The tokens msgs[0..n] take in the chat template, as aether_chat would run
 * them now: check *len + max_tokens against aether_n_ctx before a turn, and
 * drop old turns when it does not fit. */
int aether_chat_prompt_len(AetherSession *session, const AetherMessage *msgs, size_t n, size_t *len);

/* Whether the session's model renders tools for aether_chat_json (LFM3,
 * Qwen2.5, Qwen3, Qwen3.5, Dory2, Llama 3, Gemma 4): 1 or 0. docs/tools.md. */
int aether_has_tools(const AetherSession *session);

/* aether_chat with the conversation and tools as JSON, for tool calling.
 * messages is OpenAI's "messages" array (text only: system, user,
 * assistant with "tool_calls", tool with "tool_call_id"); tools is OpenAI's
 * "tools" array, or NULL for none. The reply's text streams to on_text
 * without the call markup; *reply receives the reply as an OpenAI assistant
 * message, {"role": "assistant", "content": ..., "tool_calls": [{"id":
 * "call_0", "type": "function", "function": {"name": ..., "arguments":
 * "<JSON>"}}]}, to append to messages before the tools' results (role
 * "tool", "tool_call_id" the call's id). *reply is owned by the session,
 * valid until the next aether_chat_json or aether_close. A reply with calls
 * finishes with AETHER_FINISH_TOOL_CALLS. Malformed JSON, or a conversation
 * the template refuses (Llama 3: two calls in one message), is
 * AETHER_ERR_ARGUMENT; tools for a model without them AETHER_ERR_UNSUPPORTED. */
int aether_chat_json(AetherSession *session, const char *messages, const char *tools,
                     float temperature, float top_p, uint32_t max_tokens, uint64_t seed,
                     AetherTokenCallback on_text, void *user, AetherStatsV2 *stats,
                     const char **reply);

/* The defaults of AetherOptions (size included). */
void aether_options_default(AetherOptions *out);

/* aether_chat with every setting in opts: aether_set_sampling, _lookup,
 * _thinking and _hide_think do not apply. on_prompt (NULL: none) is told of
 * the prompt's reading, before the first chunk and after each (256 new
 * tokens on the CPU; a first prompt handed from the GPU or DSP to the CPU,
 * or one with images or clips, in one step). on_prompt returning 0 stops:
 * the call returns AETHER_OK with AETHER_FINISH_CANCELLED and no reply, and
 * the cache keeps the chunks read for the next call to reuse. With lookup,
 * min-p and the penalty are dropped (stats->dropped), not refused. A turn
 * past the context is AETHER_ERR_CONTEXT. */
int aether_chat_opts(AetherSession *session, const AetherMessage *msgs, size_t n, const AetherOptions *opts,
                     AetherTokenCallback on_text, AetherProgressCallback on_prompt, void *user, AetherStatsV2 *stats);

/* aether_chat_json with every setting in opts and on_prompt, as
 * aether_chat_opts. */
int aether_chat_json_opts(AetherSession *session, const char *messages, const char *tools, const AetherOptions *opts,
                          AetherTokenCallback on_text, AetherProgressCallback on_prompt, void *user,
                          AetherStatsV2 *stats, const char **reply);

/* The full stats of the session's last aether_generate or aether_chat (zeros
 * before the first). stats->size must be set. */
int aether_last_stats(const AetherSession *session, AetherStatsV2 *stats);

/* The context the session was opened with (max_seq); 0 for NULL. */
uint32_t aether_n_ctx(const AetherSession *session);

/* Keeps a reasoning span (LFM3's and Gemma 4's ` thinking` … `</think>`)
 * out of aether_generate's callback. Off by default. */
int aether_set_hide_think(AetherSession *session, int hide);

/* The chat template's reasoning switch: 0 renders the prompt without a
 * reasoning span (LFM3 then answers directly), 1 with one, -1 the family's
 * default (the initial state). Changes the prompt, not just the callback. */
int aether_set_thinking(AetherSession *session, int thinking);

/* Sampling beyond the calls' temperature and top_p, for later calls: top_k
 * (-1: as top_p says, 0: off), min_p (0..1, 0 off) and llama.cpp's
 * repetition penalty (repeat_penalty > 0, 1 off, over the last
 * repeat_last_n tokens, prompt included). With prompt lookup, min-p and the
 * penalty are dropped (AetherStatsV2.dropped). */
int aether_set_sampling(AetherSession *session, int top_k, float min_p, float repeat_penalty, uint32_t repeat_last_n);

/* Prompt lookup decoding for later aether_generate calls: up to k draft
 * tokens copied from the last earlier match of the last `ngram` tokens,
 * checked in one batched pass. Faster when the reply repeats the prompt
 * (code edits, quoting). k = 0 turns it off; ngram >= 1 (2 is a good default).
 * The GPU and the DSP check up to 7 drafts per pass. */
int aether_set_lookup(AetherSession *session, uint32_t k, uint32_t ngram);

/* Turns draft-model decoding on for later calls with a session opened by
 * aether_open_dsp_draft: up to k draft tokens a pass (0 turns it off).
 * AETHER_ERR_UNSUPPORTED without a draft model; AetherOptions.draft_k on a
 * call overrides the session's setting. */
int aether_set_draft(AetherSession *session, uint32_t k);

/* 1 if the session's prompts run on the CPU (aether_open, or aether_open_gpu
 * with cores for a model that takes a CPU prompt), 0 if on the GPU or the
 * DSP, AETHER_ERR_ARGUMENT for NULL. */
int aether_prompt_on_cpu(const AetherSession *session);

/* 1 if the session decodes on the CPU behind a GPU or DSP prompt
 * (aether_open_gpu_cpu_decode, aether_open_dsp_cpu_decode), 0 otherwise,
 * AETHER_ERR_ARGUMENT for NULL. */
int aether_decode_on_cpu(const AetherSession *session);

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

/* Answers a decision request (decision models only, e.g. Intern-Decision):
 * request is JSON, {"state": ..., "questions": {"name": {"type": "choice" |
 * "score" | "noul", "instructions": "...", "criteria": ...}, ...}} with 1 to
 * 16 questions. *json receives the answers as JSON (each option's
 * probability, the decision, noul's p(yes), score's expected level), owned
 * by the session and valid until the next aether_decide or aether_close.
 * One forward pass from position 0, CPU sessions only. A malformed request
 * is AETHER_ERR_ARGUMENT; a model that is not a decision model, or a GPU or
 * DSP session, AETHER_ERR_UNSUPPORTED. */
int aether_decide(AetherSession *session, const char *request, const char **json);

/* One decoded image: width x height pixels, RGB, 8 bits a channel,
 * row-major (3 * width * height bytes). */
typedef struct {
    uint32_t width;
    uint32_t height;
    const uint8_t *rgb;
} AetherImage;

/* aether_decide with images (a session from aether_open_vision): images[0]
 * .. images[n-1] become "Picture 1" .. "Picture n" of the request, at most
 * 8. A request's own "images" list, if any, must name as many. The pixels
 * are copied during the call. A session without a vision encoder is
 * AETHER_ERR_UNSUPPORTED; a bad image AETHER_ERR_ARGUMENT. */
int aether_decide_images(AetherSession *session, const char *request, const AetherImage *images, size_t n, const char **json);

/* One message of a conversation with pictures, for aether_chat_vision: as
 * AetherMessage, plus images[0..n_images] (NULL when n_images is 0), which
 * go before its text. Only user messages take images. */
typedef struct {
    int role;
    const char *content;
    const AetherImage *images;
    size_t n_images;
} AetherVisionMessage;

/* aether_chat with images, for an LFM3-VL session from aether_open_vision.
 * The pixels are copied during the call. Each image is scaled to the
 * session's image_max_tokens and encoded when its tokens run; a next turn
 * that keeps the same pictures does not encode them again. A session
 * without an LFM3-VL vision encoder (or a GPU or DSP one) is
 * AETHER_ERR_UNSUPPORTED; a bad image AETHER_ERR_ARGUMENT. */
int aether_chat_vision(AetherSession *session, const AetherVisionMessage *msgs, size_t n,
                       float temperature, float top_p, uint32_t max_tokens, uint64_t seed,
                       AetherTokenCallback on_text, void *user, AetherStatsV2 *stats);

/* aether_chat_prompt_len for aether_chat_vision's messages, the images'
 * tokens included. */
int aether_chat_vision_prompt_len(AetherSession *session, const AetherVisionMessage *msgs, size_t n, size_t *len);

/* aether_open with LFM3-Audio's audio mmproj (e.g.
 * mmproj-LFM3-Audio-2B-Q8_0.gguf): its chats take audio
 * (aether_chat_audio), and aether_transcriber_from_session transcribes on
 * its weights. On the CPU; aether_open_media_gpu and aether_open_media_dsp
 * for the others. */
int aether_open_audio(const char *path, const char *mmproj, const char *cores, uint32_t max_seq, AetherSession **out);

/* aether_open_vision / aether_open_audio on the GPU, for LFM3-VL and
 * LFM3-Audio (mmproj says which): the LM's prompt runs on the GPU with the
 * images' or clips' rows in it, and so do LFM3-VL's vision encoder and
 * LFM3-Audio's audio encoder (where the GPU has int8 dot products; else
 * they run on the CPU). cores NULL or "": decode on the GPU too; given:
 * decode on a CPU copy of the model on those cores (as
 * aether_open_gpu_cpu_decode, twice the weights in memory).
 * image_max_tokens as in aether_open_vision. Fails with
 * AETHER_ERR_UNSUPPORTED without the vulkan feature or a usable GPU. */
int aether_open_media_gpu(const char *path, const char *mmproj, const char *cores, uint32_t max_seq, uint32_t image_max_tokens,
                          AetherSession **out);

/* The same on the Hexagon DSP: the LM's prompt and decode on the DSP (as
 * aether_open_dsp, dir the same), the encoders on the CPU's cores. Fails
 * with AETHER_ERR_UNSUPPORTED without the hexagon feature or the DSP. */
int aether_open_media_dsp(const char *path, const char *mmproj, const char *dir, uint32_t max_seq, uint32_t image_max_tokens,
                          AetherSession **out);

/* aether_open_media_dsp with the decode on a CPU copy of the model on
 * cores, as aether_open_dsp_cpu_decode: the image's or clip's prompt on the
 * DSP, the reply (and LFM3-Audio's speech steps) on the CPU. */
int aether_open_media_dsp_cpu_decode(const char *path, const char *mmproj, const char *dir, const char *cores, uint32_t max_seq,
                                     uint32_t image_max_tokens, AetherSession **out);

/* aether_open_vision / aether_open_audio with LFM3-VL's vision encoder and
 * LFM3-Audio's audio encoder on the GPU and the LM on the CPU (dir NULL: on
 * cores) or the Hexagon DSP (dir given, as aether_open_media_dsp; cores
 * unused). On the phone the encoders are about twice as fast on the GPU,
 * the LM faster on the CPU or the DSP. Fails with AETHER_ERR_UNSUPPORTED
 * without the vulkan feature or a GPU with int8 dot products. */
int aether_open_media_encoders_gpu(const char *path, const char *mmproj, const char *cores, const char *dir, uint32_t max_seq,
                                   uint32_t image_max_tokens, AetherSession **out);

/* One clip of mono PCM: n samples in [-1, 1] at rate Hz. */
typedef struct {
    const float *samples;
    size_t n;
    uint32_t rate;
} AetherAudio;

/* One message of a conversation with audio, for aether_chat_audio: as
 * AetherMessage, plus audio[0..n_audio] (NULL when n_audio is 0), which go
 * before its text. Only user messages take audio. */
typedef struct {
    int role;
    const char *content;
    const AetherAudio *audio;
    size_t n_audio;
} AetherAudioMessage;

/* aether_chat with audio, for an LFM3-Audio session from aether_open_audio.
 * Clips are 16 kHz (resample first) and copied during the call; each is
 * encoded when its tokens run, and a next turn that keeps the same clips
 * does not encode them again. LFM3-Audio's model card prompts: a system
 * message "Perform ASR in English." transcribes a clip; "Translate the
 * following speech from French to English in text form." translates it.
 * A session without an audio encoder is AETHER_ERR_UNSUPPORTED; a bad clip or
 * another rate AETHER_ERR_ARGUMENT. */
int aether_chat_audio(AetherSession *session, const AetherAudioMessage *msgs, size_t n,
                      float temperature, float top_p, uint32_t max_tokens, uint64_t seed,
                      AetherTokenCallback on_text, void *user, AetherStatsV2 *stats);

/* aether_chat_prompt_len for aether_chat_audio's messages, the clips'
 * tokens included. */
int aether_chat_audio_prompt_len(AetherSession *session, const AetherAudioMessage *msgs, size_t n, size_t *len);

/* Speech to text (Whisper, Moonshine Streaming, LFM3-Audio). An opaque
 * handle of its own: Whisper and Moonshine have no sessions or KV cache. */
typedef struct AetherTranscriber AetherTranscriber;

/* Loads a Whisper checkpoint directory (config.json, generation_config.json,
 * model.safetensors, tokenizer.json) on the CPU. cores as for aether_open
 * (NULL or "" for every core). */
int aether_transcriber_open(const char *dir, const char *cores, AetherTranscriber **out);

/* aether_transcriber_open with Whisper's encoder on the GPU (its matrices
 * as Q8_0); the decoder runs on every CPU core. Fails with
 * AETHER_ERR_UNSUPPORTED for Moonshine, without the vulkan feature, or
 * without a GPU with int8 dot products. */
int aether_transcriber_open_gpu(const char *dir, AetherTranscriber **out);

/* A transcriber on the weights of an LFM3-Audio session (from
 * aether_open_audio), shared: it may outlive the session, and each
 * transcription runs in a KV cache of its own. language takes the model
 * card's 18 codes; translation into English needs the language. A session
 * without an audio encoder is AETHER_ERR_UNSUPPORTED. */
int aether_transcriber_from_session(AetherSession *session, AetherTranscriber **out);

/* Transcribes n samples of mono PCM in [-1, 1] at rate Hz (16000: resample
 * first). language: "en", "de", ... or NULL / "" to detect it; translate
 * non-zero translates into English. *json receives {"text", "language",
 * "segments": [{"start", "end", "text"}], "elapsed_ms"} (times in seconds),
 * owned by the handle and valid until the next aether_transcribe or
 * aether_transcriber_close. A wrong rate, an unknown language or no samples
 * is AETHER_ERR_ARGUMENT. One call at a time per handle. */
int aether_transcribe(AetherTranscriber *t, const float *samples, size_t n, uint32_t rate, const char *language, int translate, const char **json);

/* Frees a transcriber (NULL allowed). */
void aether_transcriber_close(AetherTranscriber *t);

/* Text to speech (Qwen3-TTS 12 Hz CustomVoice): preset voices, 24 kHz mono. */
typedef struct AetherSynthesizer AetherSynthesizer;

/* Receives n samples of 24 kHz mono PCM in [-1, 1], valid during the call.
 * Return non-zero to go on, 0 to stop. */
typedef int (*AetherAudioCallback)(const float *samples, size_t n, void *user);

/* Loads a Qwen3-TTS model on the CPU: the GGUF made by aether quantize (what
 * an app ships; format and imatrix NULL), or a checkpoint directory (with its
 * speech_tokenizer/). cores as for aether_open (NULL or "" for every core).
 * For a directory, format is the talker's and code predictor's weights,
 * quantized at load time: "f32" (NULL or ""), "q8_0", "q5_0", "q4_0" or
 * "q4_k_m"; imatrix (NULL or "" for none) an importance matrix to quantize
 * them with (aether imatrix -m DIR). */
int aether_synthesizer_open(const char *dir, const char *cores, const char *format, const char *imatrix, AetherSynthesizer **out);

/* *json receives {"voices": [...], "languages": [...], "sample_rate":
 * 24000}, owned by the handle and valid until the next call on it. */
int aether_synthesizer_info(AetherSynthesizer *s, const char **json);

/* Speaks text (UTF-8), streaming the audio through on_audio as it is made
 * (the first chunk after 80 ms of speech, then 320 ms at a time). voice:
 * one of the info's voices, or NULL / "" for the first; language: a name or
 * ISO 639-1 code ("en"), or NULL / "" to let the model tell; temperature < 0
 * is the model's default (0.9), 0 greedy; seed 0 takes one from the clock.
 * The callback returning 0 stops it (still AETHER_OK). Empty text, an
 * unknown voice or language is AETHER_ERR_ARGUMENT. One call at a time per
 * handle. */
int aether_speak(AetherSynthesizer *s, const char *text, const char *voice, const char *language, float temperature, uint64_t seed,
                 AetherAudioCallback on_audio, void *user);

/* A synthesizer on the weights of an LFM3-Audio session (aether_open_audio,
 * its mmproj with the speech generator), shared: it may outlive the
 * session. Voices "female" and "male"; the model card's 19 languages
 * (NULL: American English); temperature < 0 in aether_speak is the card's
 * 1.0. A session that does not speak is AETHER_ERR_UNSUPPORTED. */
int aether_synthesizer_from_session(AetherSession *session, AetherSynthesizer **out);

/* A reply in text and speech from an LFM3-Audio session: the model card's
 * voice chat, text and speech interleaved. on_text gets the text's pieces,
 * on_audio the speech (24 kHz mono) as it is made, both with user; either
 * returning 0 stops it (still AETHER_OK). Without a system message the
 * card's ("Respond with interleaved text and audio.") is added. temperature
 * (< 0: greedy, the card's), top_p, seed and aether_set_sampling sample the
 * text; the speech is sampled as the card says. max_tokens caps text tokens
 * and 80 ms frames together. The session's cache is replaced. stats may be
 * NULL. */
int aether_chat_speech(AetherSession *session, const AetherAudioMessage *msgs, size_t n,
                       float temperature, float top_p, uint32_t max_tokens, uint64_t seed,
                       AetherTokenCallback on_text, AetherAudioCallback on_audio, void *user, AetherStatsV2 *stats);

/* Frees a synthesizer (NULL allowed). */
void aether_synthesizer_close(AetherSynthesizer *s);


/* ---- Full-duplex voice (LFM3-Audio; plans/lfm3-duplex.md) ----
 *
 * 16 kHz mono in, 24 kHz out, one 80 ms step at a time, on the CPU. The
 * model is MAdel121/LFM3-Audio-2B-Full-Duplex with its LoRA merged and the
 * reference's sidecar (duplex.json, next to earhead.safetensors): the
 * weights, the clips and the ear head are that release's, which is
 * non-commercial. An app loads the user's own files; nothing here is
 * bundled. */

typedef struct AetherDuplex AetherDuplex;

/* What aether_duplex_open runs with. Fill it with
 * aether_duplex_options_default, then change fields; size says how many
 * bytes the caller has (fields are only added at the end). */
typedef struct {
    size_t size;
    uint32_t context;       /* conversation tokens; 0: 4096 (about 2.7 min) */
    int kv_cache;           /* AETHER_KV_F32 (0), AETHER_KV_F16 (1) or AETHER_KV_Q8_0 (2) */
    const char *cores;      /* as aether_open's; NULL / "" one unpinned thread */
    int64_t seed;           /* -1 (default): the sidecar's (the reference's 0, a seed) */
    float start_over;       /* an answer opens above this p_start; < 0: the sidecar's */
    float end_over;         /* a frame ends the speech at this r; < 0: the sidecar's */
    float bc_gain;          /* a murmur's gain; < 0: the sidecar's */
    float text_penalty;     /* the text sampler's repetition penalty; < 0: the sidecar's */
    int speech_top_k;       /* -1: the sidecar's; 0 the argmax (the reference's test input) */
    int backchannels;       /* -1 (default) the sidecar's (on), 0 off, 1 on */
    int device;             /* AETHER_DUPLEX_AUTO (default) / _CPU / _GPU / _DSP */
    const char *dsp_dir;    /* _DSP: a writable directory, as aether_open_dsp's dir */
} AetherDuplexOptions;

/* Where the LM's steps run (AetherDuplexOptions.device). AUTO: the GPU where
 * this build and phone open it, else the CPU. On the GPU and the DSP, cores
 * and kv_cache are unused (their own f32 cache; the ear and the speech run
 * on all the CPU's cores). On the iQOO 13 the GPU is the fastest and the
 * least energy a frame (plans/lfm3-duplex.md L8). */
#define AETHER_DUPLEX_AUTO 0
#define AETHER_DUPLEX_CPU 1
#define AETHER_DUPLEX_GPU 2
#define AETHER_DUPLEX_DSP 3

/* Fills out with the defaults. */
void aether_duplex_options_default(AetherDuplexOptions *out);

/* One event of a step, as a JSON object, with the audio's samples when there
 * are any (pcm at 24 kHz mono, n_pcm of them; NULL and 0 otherwise):
 *
 *   {"type":"listening","frame":F,"p_start":P,"p_audio_start":A,"p_bc":B,
 *    "started":x,"backchannel":x}
 *   {"type":"audio","samples":N}          the step's speech or murmur frame
 *   {"type":"text","token":T}             a reply token
 *   {"type":"turn_start","frame":F,"backchannel":x}
 *   {"type":"turn_end","start":S,"end":E|null,"backchannel":x,
 *    "by_itself":x,"r":R}                 r and end null when there is none
 *
 * event is only valid during the call. Return non-zero to continue, 0 to
 * stop the conversation (later pushes do nothing). */
typedef int (*AetherDuplexCallback)(const char *event, const float *pcm, size_t n_pcm, void *user);

/* Opens a conversation on an LFM3-Audio GGUF (with its audio mmproj and the
 * sidecar). opts NULL: the defaults (the GPU where it opens, else the
 * CPU: opts.device). One conversation per handle, one call at a time. A model without the speech generator or a
 * sidecar without a prompt is AETHER_ERR_UNSUPPORTED / AETHER_ERR_LOAD. */
int aether_duplex_open(const char *model, const char *mmproj, const char *sidecar,
                       const AetherDuplexOptions *opts, AetherDuplex **out);

/* Feeds n samples of 16 kHz mono PCM in [-1, 1] and hands every event of the
 * 80 ms steps they complete to cb, in order. Any number of samples a push;
 * the session buffers its rows. Once the conversation is over
 * (aether_duplex_done) a push does nothing. */
int aether_duplex_push(AetherDuplex *d, const float *samples, size_t n,
                       AetherDuplexCallback cb, void *user);

/* The end of the audio: the codec's held-back tail, the turns still open,
 * and nothing after. Idempotent; the events go to cb. */
int aether_duplex_finish(AetherDuplex *d, AetherDuplexCallback cb, void *user);

/* The frame index of the next step (the reference's seq.k): after a run,
 * the conversation's length in 80 ms frames. 0 for NULL. */
uint32_t aether_duplex_frame(const AetherDuplex *d);

/* 1 when the conversation is over (the model closed the turn, the context
 * is full but its last 256 positions, or the callback returned 0), else 0
 * (also for NULL). Call aether_duplex_finish then for the tail and the open
 * turns; a longer conversation needs a larger context. */
int aether_duplex_done(const AetherDuplex *d);

/* Why the conversation is over (aether_duplex_done): RUNNING (it is not),
 * CLOSED (the model closed the turn), FULL (the context, but its last 256
 * positions) or STOPPED (the callback returned 0). RUNNING for NULL. */
#define AETHER_DUPLEX_RUNNING 0
#define AETHER_DUPLEX_CLOSED 1
#define AETHER_DUPLEX_FULL 2
#define AETHER_DUPLEX_STOPPED 3
int aether_duplex_ended(const AetherDuplex *d);

/* The LM positions used so far (about 25 a second) and the positions the
 * conversation may use; it ends at the second less 256, so together they
 * give the time left. 0 for NULL. Not during another call on d. */
uint32_t aether_duplex_positions(const AetherDuplex *d);
uint32_t aether_duplex_context(const AetherDuplex *d);

/* Where the LM's steps run: AETHER_DUPLEX_CPU, _GPU or _DSP (what AUTO
 * chose). 0 for NULL. */
int aether_duplex_device(const AetherDuplex *d);

/* A turn's tokens as text (the speech markers and the turn's end tokens
 * dropped, UTF-8 bytes), as the CLI's --json writes it. *n_bytes is the
 * length; buf of cap bytes receives it (cap smaller is AETHER_ERR_ARGUMENT). */
int aether_duplex_detokenize(AetherDuplex *d, const uint32_t *tokens, size_t n,
                             char *buf, size_t cap, size_t *n_bytes);

/* Frees a conversation (NULL allowed). */
void aether_duplex_close(AetherDuplex *d);

/* Message for the last error on this thread; valid until the next call. */
const char *aether_last_error(void);

/* Code (an AETHER_ERR_*) of the last failed call on this thread, the one
 * aether_last_error describes; AETHER_OK if none failed yet. */
int aether_last_error_code(void);

/* Frees a session (NULL allowed). */
void aether_close(AetherSession *session);

#ifdef __cplusplus
}
#endif
#endif
