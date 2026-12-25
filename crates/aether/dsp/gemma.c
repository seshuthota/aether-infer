// Gemma 4 on the DSP (plans/gemma4-close.md, part C): the forward pass of
// src/model/transformer.rs for a model with per-layer shapes, shared KV
// and per-layer embeddings, in one call per pass (`gemma_pass`) of n tokens.
//
// It is a separate path from model.c, so that the verified uniform path
// (Qwen, SmolLM2, Llama) stays as it is. The pieces are model.c's: the
// weights in one shared buffer in our layouts of qx_hvx.h (C0 measured
// that Gemma's 1.6 GB maps at once), activations quantized to Q8_0 before
// each HVX product, products on HMX for a prompt (hmx.c), the K/V cache
// in f16 (keys transposed). What is Gemma's own:
//
// - every layer has its own head size (256 / 512), q / K/V / FFN widths,
//   RoPE table (θ and rotated pairs), window and cache: layers 15-34 read
//   layer 13 or 14's cache and store nothing (the CPU puts the source's
//   offsets in their entries);
// - q and k get an RMSNorm with a gain per head, v one without, before
//   RoPE; q is then × √hs, so attention's 1/√hs gives Gemma's scale of 1;
// - sliding layers keep a full-length cache, and attention starts at
//   max(0, pos − window + 1) (no ring);
// - the mixer, the FFN and the per-layer block each end with a post-norm
//   before their residual add, and the layer's output is scaled;
// - GELU (tanh) in the FFN and the per-layer block, the logits soft-capped.
//
// The CPU writes per token the embedding row (× √dim), its row of the
// per-layer table (1.3 GB, which the DSP never sees; PASS_PLE: the DSP
// makes the per-layer inputs of it, else they come made) and one
// RoPE table per distinct (head size, θ). Element-wise steps are
// dsp/gemma_hvx.h, attention dsp/gemma_attn.h; both run on hexagon-sim
// against numpy (src/kernels/hexagon.rs).
//
// One pass, three ways to run its products: one token on HVX with each
// product's weights by DMA or l2fetch (decode), up to MAX_FEW tokens on
// HVX with the weights read once for all (the few-token pass), or up to
// `batch` tokens on HMX (a prompt). The steps between are the same code.

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "AEEStdErr.h"
#include "HAP_perf.h"
#include "aether_dsp.h"
#include "dsp.h"
#include "f16_hvx.h"
#include "gemma_attn.h"
#include "gemma_hvx.h"
#include "hmx_attn.h"
#include "hvx_hexagon_protos.h"
#include "qurt_barrier.h"
#include "qx_hvx.h"
#include "vmath_hvx.h"

// desc[], in order (src/model/dsp/gemma.rs builds it; a host test checks
// that the two orders agree). Offsets are bytes into the weights (W) or
// state (S) buffer, all 128-byte aligned; strides are in floats.
enum {
    G_DIM,
    G_LAYERS,
    G_HEADS,
    G_KV_HEADS,
    G_VOCAB,
    G_SEQ_LEN,
    G_PLE_DIM,
    G_EPS,    // f32 bits
    G_CAP,    // logit soft-cap, f32 bits; 0: none
    G_FLAGS,  // bit 0: v gets an RMSNorm without gain
    G_W_FD,
    G_S_FD,
    G_W_BYTES,
    G_S_BYTES,
    G_BATCH,  // the most tokens of a pass on HMX
    G_FINAL_NORM,  // W
    G_CLS,         // W
    G_CLS_FMT,
    G_X,       // S: rows of dim, the residual
    G_XB,      // S: rows of dim, a norm's output
    G_TMP,     // S: rows of dim, a product's output before its post-norm
    G_XQ,      // S: MAX_FEW rows of Q8_0, XQ_STRIDE bytes apart
    G_QKV,     // S: rows of QKV_STRIDE: q, then k and v when the layer owns them
    G_ATT,     // S: rows of ATT_STRIDE (the widest q)
    G_HB,      // S: rows of HB_STRIDE: gate at 0, up at the layer's hidden
    G_PG,      // S: rows of ple_dim
    G_PLE_IN,  // S: rows of layers · ple_dim, written by the CPU: the per-layer inputs, or (PASS_PLE) the table's rows
    G_LOGITS,  // S: rows of vocab
    G_ROT,     // S: rows of ROT_STRIDE floats, (sin, cos) pairs
    G_SCORES,  // S: MAX_THREADS rows of KV_STRIDE floats
    G_PROF,    // S: N_GSTAGES u64 of qtimer ticks
    G_XQ_STRIDE,
    G_QKV_STRIDE,
    G_ATT_STRIDE,
    G_HB_STRIDE,
    G_ROT_STRIDE,
    G_KV_STRIDE,  // positions per key row of the cache (S of gemma_attn.h)
    G_CONV,       // S: the conv layers' state, 6 · dim floats each (and with KEEP, 6 + KEEP rows of dim after it)
    G_KEEP,       // a pass of up to this many tokens can be rolled back in the conv layers (PASS_FROM); 0: none
    G_FEATS,      // S: rows of dim per tapped layer: the residual after each, a drafter's input
    G_TAPS_LO,    // the tapped layers, bit l for layer l
    G_TAPS_HI,
    G_BEST,       // S: KEEP u32: with KEEP, every row's argmax after a pass with all logits
    G_PLE_OUT,    // S: rows of layers · ple_dim, the per-layer inputs made here
    G_PLE_PROJ,   // W: the per-layer projection, layers · ple_dim rows of dim
    G_PLE_FMT,    // its format; N_FORMATS or more: not here (no PASS_PLE)
    G_PLE_NORM,   // W: its gain, ple_dim floats
    G_LAYER0,
};
// Per layer, from G_LAYER0 on.
enum {
    GL_HS,
    GL_Q_DIM,
    GL_KV_DIM,
    GL_HIDDEN,
    GL_OWN,        // computes and stores its K/V
    GL_WINDOW,     // 0: none
    GL_ROT_OFF,    // its table's first pair in a token's ROT row
    GL_PAIRS,      // pairs rotated (the rest of the head is not)
    GL_QSCALE,     // f32 bits: q's factor after RoPE
    GL_OUT_SCALE,  // f32 bits: the layer output's factor
    GL_KC,         // S: the keys this layer reads (its own or its source's)
    GL_VC,         // S: the values
    GL_KIND,       // 0: attention, 1: short convolution
    GL_WIDTH,      // conv taps
    GL_CONV_STATE, // S: this layer's 6 · dim state floats
    GL_TAPS,       // W: the conv taps, f32
    GL_QKV,        // attention: q, k, v; conv: in_proj (three runs)
    GL_GATE = GL_QKV + 9,  // offset, format, rows: LFM3's output gate (0 rows without)
    GL_WO = GL_GATE + 3,   // offset, format
    GL_GU = GL_WO + 2,   // two runs: gate, up
    GL_DOWN = GL_GU + 6,
    GL_INP_GATE = GL_DOWN + 2,
    GL_PROJ = GL_INP_GATE + 2,
    GL_ATTN_NORM = GL_PROJ + 2,  // W, f32 gains from here on
    GL_POST_ATTN,
    GL_FFN_NORM,
    GL_POST_FFN,
    GL_Q_NORM,
    GL_K_NORM,  // unused when shared
    GL_POST_PLE,
    GL_N,
};

#define G_MAX_LAYERS 64
// gemma_pass's flags.
#define PASS_HMX 1u     // products on HMX (a prompt of up to G_BATCH tokens)
#define PASS_ALL 2u     // every token's logits, else the last's (and its argmax)
#define PASS_BEST 8u    // with PASS_ALL and KEEP: the CPU reads every token's argmax, not the logits
#define PASS_STREAM 4u  // long contexts' attention by blocks in VTCM
#define PASS_PLE 16u    // per-layer inputs made here from the table's rows
#define PASS_HATTN 32u  // a prompt's attention on HMX too (hmx_attn.h)
#define PASS_ROWS 64u   // decode's norms and quantizing on one thread (the A/B of splitting them)
// Bits 8 up: k + 1 to start the conv layers from their state after the
// first k tokens of the pass before (the rest were rejected drafts); 0
// from the state it left. The KV cache needs nothing: it has no ring, and
// the rejected positions are written again.
#define PASS_FROM(flags) ((flags) >> 8)

// Stages thread 0 times; the CPU's names are GEMMA_STAGES in dsp.rs.
enum {
    S_QKV,
    S_CONV,
    S_POST,
    S_ATTEND,
    S_WO,
    S_ADD_ATTN,
    S_GATE_UP,
    S_GELU,
    S_DOWN,
    S_ADD_FFN,
    S_PLE_GATE,
    S_PLE_GELU,
    S_PLE_PROJ,
    S_ADD_PLE,
    S_CLS,
    S_CAP,
    S_ARGMAX,
    S_START,
    S_PLE_IN,
    N_GSTAGES
};

// Positions per streamed K/V block, and the shortest context that streams
// (model.c's measured threshold). A block of K and V is 2 · hs · B halves:
// 256 KB at head size 256, the same at 512 with half the positions.
#define G_STREAM_AT 256
// The fewest tokens of a prompt pass whose attention goes to HMX.
#define G_HATTN_AT 16
static inline uint32 attn_block(uint32 hs) { return hs > 256 ? 128 : 256; }

struct grun {
    const HVX_Vector *w;
    uint32 fmt, rows;
};

struct glayer {
    uint32 hs, q_dim, kv_dim, hid, own, window, rot_off, pairs;
    uint32 kind, width, conv_state;
    float qscale, out_scale;
    uint16 *kc, *vc;
    struct grun qkv[3], gate, wo, gu[2], down, inp_gate, proj;
    const float *taps;
    const float *attn_norm, *post_attn, *ffn_norm, *post_ffn, *q_norm, *k_norm, *post_ple;
};

static struct gemma {
    int loaded;
    uint32 dim, layers, heads, kv_heads, vocab, seq_len, pd, batch, v_norm, swiglu;
    float eps, cap;
    uint32 xq_stride, qkv_stride, att_stride, hb_stride, rot_stride, S, conv, keep, ntaps;
    uint64 taps;
    int w_fd, s_fd;
    char *w, *s;
    float *x, *xb, *tmp, *qkv, *att, *hb, *pg, *ple_in, *ple_out, *logits, *rot, *scores, *feats;
    char *xq;
    uint64 *prof;
    const float *final_norm, *ple_norm;
    struct grun cls, ple_proj;  // ple_proj: 0 rows without one
    struct glayer l[G_MAX_LAYERS];
    // Every run's format has an HMX tile dequantizer.
    int hmx;
    // The widest product input in blocks of 32 (what HMX must fit).
    uint32 max_nb;
    // Streamed attention's partials: MAX_FEW tokens × kv_heads × blocks,
    // `per` floats each (group · hs_max outputs, then (max, sum) per query
    // head). NULL: every layer reads from DDR.
    float *part;
    uint32 per, blocks;
    uint32 *best;
    float *x2;  // one token's residual: decode writes the next one beside it
    float rs[HA_ROWS];  // hmx_attn.h's row factors
} G;

static int g_runs(struct grun *r, const uint32 *d, uint32 n, uint32 rows, uint32 nb) {
    uint32 sum = 0;
    for (uint32 i = 0; i < n; i++, d += 3) {
        r[i] = (struct grun) {(const HVX_Vector *) (G.w + d[0]), d[1], d[2]};
        if (r[i].fmt >= N_FORMATS || r[i].rows % 32) return 0;
        if (r[i].rows && r[i].fmt > F_Q6_K) G.hmx = 0;
        sum += r[i].rows;
    }
    if (nb > G.max_nb) G.max_nb = nb;
    return sum == rows;
}

static void g_release(void) {
    if (!G.loaded) return;
    release(G.w_fd);
    release(G.s_fd);
    free(G.part);
    free(G.x2);
    G.part = G.x2 = NULL;
    G.loaded = 0;
}

int gemma_lend(struct gemma_lent *l) {
    if (!G.loaded) return 0;
    *l = (struct gemma_lent) {G.feats, G.dim, G.ntaps, G.keep, G.vocab, G.cls.w, G.cls.fmt, G.hmx};
    return 1;
}

AEEResult aether_dsp_gemma_load(remote_handle64 h, const uint32 *d, int n) {
    (void) h;
    g_release();
    if (n < G_LAYER0 || d[G_LAYERS] > G_MAX_LAYERS || n != G_LAYER0 + (int) d[G_LAYERS] * GL_N) return AEE_EBADPARM;
    G.dim = d[G_DIM], G.layers = d[G_LAYERS], G.heads = d[G_HEADS], G.kv_heads = d[G_KV_HEADS], G.vocab = d[G_VOCAB];
    G.seq_len = d[G_SEQ_LEN], G.pd = d[G_PLE_DIM], G.batch = d[G_BATCH];
    G.v_norm = d[G_FLAGS] & 1, G.swiglu = (d[G_FLAGS] >> 1) & 1;
    memcpy(&G.eps, &d[G_EPS], 4);
    memcpy(&G.cap, &d[G_CAP], 4);
    G.xq_stride = d[G_XQ_STRIDE], G.qkv_stride = d[G_QKV_STRIDE], G.att_stride = d[G_ATT_STRIDE];
    G.hb_stride = d[G_HB_STRIDE], G.rot_stride = d[G_ROT_STRIDE], G.S = d[G_KV_STRIDE];
    G.keep = d[G_KEEP], G.taps = (uint64) d[G_TAPS_HI] << 32 | d[G_TAPS_LO], G.ntaps = __builtin_popcountll(G.taps);
    if (!G.dim || G.dim % 32 || G.pd % 32 || G.vocab % 32 || !G.kv_heads || G.heads % G.kv_heads || G.heads / G.kv_heads > 16 || !G.batch ||
        G.S < (G.seq_len + 63) / 64 * 64 || G.S % 64 || G.qkv_stride % 32 || G.att_stride % 32 || G.hb_stride % 32 || G.rot_stride % 32)
        return AEE_EBADPARM;
    G.w_fd = d[G_W_FD], G.s_fd = d[G_S_FD];
    G.w = mapped(G.w_fd), G.s = mapped(G.s_fd);
    if (!G.w || !G.s) {
        if (G.w) release(G.w_fd);
        if (G.s) release(G.s_fd);
        return AEE_EBADPARM;
    }
    uint32 s_bytes = d[G_S_BYTES];
    if (d[G_FEATS] + (uint64) 4 * G.ntaps * G.dim * G.keep > s_bytes || (G.ntaps && !G.keep)) {
        release(G.w_fd);
        release(G.s_fd);
        return AEE_EBADPARM;
    }
    cpu_wrote(G.w, d[G_W_BYTES]);
    cpu_will_write(G.s, s_bytes);
    char *s = G.s, *w = G.w;
    G.x = (float *) (s + d[G_X]), G.xb = (float *) (s + d[G_XB]), G.tmp = (float *) (s + d[G_TMP]), G.xq = s + d[G_XQ];
    G.qkv = (float *) (s + d[G_QKV]), G.att = (float *) (s + d[G_ATT]), G.hb = (float *) (s + d[G_HB]), G.pg = (float *) (s + d[G_PG]);
    G.ple_in = (float *) (s + d[G_PLE_IN]), G.logits = (float *) (s + d[G_LOGITS]), G.rot = (float *) (s + d[G_ROT]);
    G.scores = (float *) (s + d[G_SCORES]), G.prof = (uint64 *) (s + d[G_PROF]);
    G.feats = (float *) (s + d[G_FEATS]), G.best = (uint32 *) (s + d[G_BEST]);
    G.final_norm = (const float *) (w + d[G_FINAL_NORM]);
    G.ple_out = (float *) (s + d[G_PLE_OUT]), G.ple_norm = (const float *) (w + d[G_PLE_NORM]);
    G.hmx = 1, G.max_nb = 0;
    uint32 cls[3] = {d[G_CLS], d[G_CLS_FMT], G.vocab};
    int ok = g_runs(&G.cls, cls, 1, G.vocab, G.dim / 32);
    G.ple_proj.rows = 0;
    if (G.pd && d[G_PLE_FMT] < N_FORMATS) {
        uint32 pp[3] = {d[G_PLE_PROJ], d[G_PLE_FMT], G.layers * G.pd};
        ok = ok && g_runs(&G.ple_proj, pp, 1, G.layers * G.pd, G.dim / 32);
    }
    uint32 hs_max = 0;
    for (uint32 l = 0; ok && l < G.layers; l++) {
        const uint32 *o = d + G_LAYER0 + l * GL_N;
        struct glayer *L = &G.l[l];
        L->hs = o[GL_HS], L->q_dim = o[GL_Q_DIM], L->kv_dim = o[GL_KV_DIM], L->hid = o[GL_HIDDEN], L->own = o[GL_OWN];
        L->window = o[GL_WINDOW], L->rot_off = o[GL_ROT_OFF], L->pairs = o[GL_PAIRS];
        L->kind = o[GL_KIND], L->width = o[GL_WIDTH], L->conv_state = o[GL_CONV_STATE];
        L->taps = (const float *) (w + o[GL_TAPS]);
        memcpy(&L->qscale, &o[GL_QSCALE], 4);
        memcpy(&L->out_scale, &o[GL_OUT_SCALE], 4);
        uint32 wo[3] = {o[GL_WO], o[GL_WO + 1], G.dim}, down[3] = {o[GL_DOWN], o[GL_DOWN + 1], G.dim};
        uint32 ig[3] = {o[GL_INP_GATE], o[GL_INP_GATE + 1], G.pd}, pj[3] = {o[GL_PROJ], o[GL_PROJ + 1], G.dim};
        if (L->kind == 0) {
            // Whole f16 vectors a head (a value row starts on a vector, and
            // the attention output is whole Q8_0 blocks); the attention's
            // value loop takes up to 512.
            ok = L->hs && L->hs % 64 == 0 && L->hs <= 512 && L->q_dim == G.heads * L->hs && L->kv_dim == G.kv_heads * L->hs && L->hid && L->hid % 32 == 0;
            ok = ok && L->q_dim <= G.att_stride && L->q_dim + 2 * L->kv_dim + o[GL_GATE + 2] <= G.qkv_stride && 2 * L->hid <= G.hb_stride;
            ok = ok && 2 * (L->rot_off + L->hs / 2) <= G.rot_stride && L->pairs <= L->hs / 2 && o[GL_KC] < s_bytes && o[GL_VC] < s_bytes;
            if (!ok) break;
            L->kc = (uint16 *) (s + o[GL_KC]), L->vc = (uint16 *) (s + o[GL_VC]);
            uint32 kvr = L->own ? L->kv_dim : 0;
            ok = g_runs(L->qkv, o + GL_QKV, 3, L->q_dim + 2 * kvr, G.dim / 32);
            ok = ok && g_runs(&L->gate, o + GL_GATE, 1, o[GL_GATE + 2], G.dim / 32);
            ok = ok && g_runs(&L->wo, wo, 1, G.dim, L->q_dim / 32);
        } else {
            // A short convolution: in_proj in the qkv slot, out_proj in wo.
            ok = L->width >= 1 && L->width <= 7 && !L->q_dim && !L->kv_dim && !L->own && L->hid && L->hid % 32 == 0;
            ok = ok && 3 * G.dim <= G.qkv_stride && G.dim <= G.att_stride && 2 * L->hid <= G.hb_stride;
            ok = ok && L->conv_state < s_bytes / 4 && L->conv_state + (G.keep ? 12 + G.keep : 6) * G.dim <= s_bytes / 4;
            if (!ok) break;
            L->kc = L->vc = NULL;
            ok = g_runs(L->qkv, o + GL_QKV, 3, 3 * G.dim, G.dim / 32);
            ok = ok && g_runs(&L->gate, o + GL_GATE, 1, 0, G.dim / 32);
            ok = ok && g_runs(&L->wo, wo, 1, G.dim, G.dim / 32);
        }
        ok = ok && g_runs(L->gu, o + GL_GU, 2, 2 * L->hid, G.dim / 32);
        ok = ok && g_runs(&L->down, down, 1, G.dim, L->hid / 32);
        if (G.pd) ok = ok && g_runs(&L->inp_gate, ig, 1, G.pd, G.dim / 32) && g_runs(&L->proj, pj, 1, G.dim, G.pd / 32);
        const float *f[7];
        for (uint32 i = 0; i < 7; i++) f[i] = (const float *) (w + o[GL_ATTN_NORM + i]);
        L->attn_norm = f[0], L->post_attn = f[1], L->ffn_norm = f[2], L->post_ffn = f[3], L->q_norm = f[4], L->k_norm = f[5], L->post_ple = f[6];
        if (L->hs > hs_max) hs_max = L->hs;
    }
    // Every product's input fits a row of Q8_0.
    ok = ok && G.xq_stride >= 40 * G.max_nb;
    if (!ok) {
        release(G.w_fd);
        release(G.s_fd);
        return AEE_EBADPARM;
    }
    vtcm_get(&(uint32) {0});
    // Partials for streamed attention, enough blocks of the smallest size
    // for the whole context. Without them every layer reads from DDR.
    uint32 g = G.heads / G.kv_heads;
    G.per = (g * hs_max + 2 * g + 31u) & ~31u;
    G.blocks = (G.seq_len + 127) / 128;
    G.part = memalign(128, (size_t) MAX_FEW * G.kv_heads * G.blocks * G.per * sizeof(float));
    G.x2 = memalign(128, (size_t) G.dim * 4);
    if (!G.x2) {
        G.loaded = 1;
        g_release();
        return AEE_ENOMEMORY;
    }
    G.loaded = 1;
    return AEE_SUCCESS;
}

struct gstep {
    uint32 pos, n, threads, flags, dma, next;
    uint64 t0;
    qurt_barrier_t bar;
    float best[MAX_THREADS];
    uint32 at[MAX_THREADS];
    int err;
    char *vtcm;
    volatile int hmx;  // thread 0 holds HMX (hmx_begin) for the whole pass
};

// Thread t's share [*b0, *b1) of row i's nb items, when n rows of nb items
// are split evenly over T threads.
static inline void row_span(uint32 n, uint32 nb, uint32 i, uint32 t, uint32 T, uint32 *b0, uint32 *b1) {
    uint32 a = n * nb * t / T, z = n * nb * (t + 1) / T, r0 = i * nb, r1 = r0 + nb;
    uint32 lo = a > r0 ? a : r0, hi = z < r1 ? z : r1;
    *b0 = lo - r0, *b1 = hi > lo ? hi - r0 : lo - r0;
}

// Where thread t of T starts in n items.
static inline uint32 gspan(uint32 n, uint32 t, uint32 T) { return n * t / T; }

static inline char *xq_row(uint32 i) { return G.xq + (size_t) i * G.xq_stride; }

// o = rmsnorm(x) ⊙ w over n floats, quantized into xq when it is not NULL.
static void norm_to(float *o, const float *x, const float *w, uint32 n, char *xq) {
    rmsnorm_hvx(o, x, w, n, G.eps);
    if (xq) quantize_q8_0(o, n / 32, 0, n / 32, xq);
}

// Thread t's share of norm_to for decode's one token.
static void norm_to_part(float *o, const float *x, const float *w, uint32 n, uint32 t, uint32 T) {
    const uint32 b0 = gspan(n / 32, t, T), b1 = gspan(n / 32, t + 1, T);
    rmsnorm_part(o, x, w, n, G.eps, b0, b1);
    quantize_q8_0(o, n / 32, b0, b1, xq_row(0));
}

// Thread t's share of a residual add in decode: x + w ⊙ norm(tmp), times
// scale, and with `next` its norm by that gain into xb, quantized. The
// other threads read all of the old x for that norm, so the new one goes
// to *xn and the two change places (on every thread alike).
static void x_step(float **x, float **xn, const float *w, float scale, const float *next, uint32 t, uint32 T) {
    const uint32 nb = G.dim / 32, b0 = gspan(nb, t, T), b1 = gspan(nb, t + 1, T);
    if (!next) {
        norm_add_part(*x, NULL, *x, G.tmp, w, NULL, G.dim, scale, G.eps, b0, b1);
        return;
    }
    norm_add_part(*xn, G.xb, *x, G.tmp, w, next, G.dim, scale, G.eps, b0, b1);
    quantize_q8_0(G.xb, nb, b0, b1, xq_row(0));
    float *old = *x;
    *x = *xn, *xn = old;
}

// The product of the runs (up to nr, each its rows of the output one after
// another) into out (rows `os` floats apart), for the pass's tokens: on
// HVX from their Q8_0 in xq (written before), or on HMX from x (rows `xs`
// floats apart, nb blocks). Bit k of the step's dma: by DMA in decode.
static void g_product(struct gstep *st, const struct grun *r, uint32 nr, const float *x, uint32 xs, uint32 nb, float *out, uint32 os, uint32 k, uint32 t) {
    const uint32 T = st->threads, n = st->n;
    if (st->flags & PASS_HMX) {
        // Every thread packs its share of x's tiles, once for all the runs.
        struct hmx_product p = {.nb = nb, .x = x, .x_stride = xs, .tokens = n, .vtcm = st->vtcm};
        hmx_pack(&p, t, T);
        qurt_barrier_wait(&st->bar);
    }
    for (uint32 i = 0; i < nr && r[i].rows; out += r[i].rows, i++) {
        uint32 groups = r[i].rows / 32, g0 = pair_split(groups, t, T), g1 = pair_split(groups, t + 1, T);
        if (st->flags & PASS_HMX) {
            struct hmx_product p = {r[i].w, r[i].rows, nb, x, xs, n, out, os, 0, st->vtcm, r[i].fmt, 0, 1, 1};
            int e = hmx_rows(&p, t, T, &st->bar);
            if (e && !st->err) st->err = e;
        } else if (n == 1) {
            qx_rows(r[i].fmt, r[i].w, xq_row(0), nb, (HVX_Vector *) out, g0, g1, st->dma >> k & 1 ? FETCH_DMA : FETCH_L2, 0, t);
        } else {
            const char *xs8[MAX_FEW];
            for (uint32 j = 0; j < n; j++) xs8[j] = xq_row(j);
            qx_rows_n(r[i].fmt, r[i].w, xs8, n, nb, (HVX_Vector *) out, os / 32, g0, g1, FETCH_DMA, 0, t);
        }
    }
}

// The step after q/k/v for (token i, head) items: q heads normed, rotated
// and scaled in place; k and v heads normed (k rotated) and stored in the
// cache at the token's position.
static void post_item(const struct glayer *L, uint32 pos, uint32 i, uint32 hd) {
    const uint32 hs = L->hs, S = G.S;
    float *row = G.qkv + (size_t) i * G.qkv_stride;
    const float *rot = G.rot + (size_t) i * G.rot_stride + 2 * L->rot_off;
    if (hd < G.heads) {
        head_norm_rope(row + hd * hs, L->q_norm, hs, L->pairs, rot, L->qscale, G.eps);
    } else if (hd < G.heads + G.kv_heads) {
        uint32 kvh = hd - G.heads;
        float *k = row + L->q_dim + kvh * hs;
        head_norm_rope(k, L->k_norm, hs, L->pairs, rot, 1.0f, G.eps);
        // Element e of K/V head kvh at kc[(kvh · hs + e) · S + pos] (see
        // gemma_attn.h). The scalar convert is the vector one, so a later
        // load reads these bits back.
        uint16 *kc = L->kc + (size_t) kvh * hs * S + pos;
        for (uint32 e = 0; e < hs; e++) kc[(size_t) e * S] = f32_to_f16_bits(k[e]);
    } else {
        uint32 kvh = hd - G.heads - G.kv_heads;
        float *v = row + L->q_dim + L->kv_dim + kvh * hs;
        if (G.v_norm) rmsnorm_hvx(v, v, NULL, hs, G.eps);
        HVX_Vector *dst = (HVX_Vector *) (L->vc + (size_t) pos * L->kv_dim + kvh * hs);
        const HVX_Vector *src = (const HVX_Vector *) v;
        for (uint32 j = 0; j < hs / 64; j++) dst[j] = f32_to_hf(src[2 * j], src[2 * j + 1]);
    }
}

static inline struct attn_geo geo(const struct glayer *L) { return (struct attn_geo) {L->kc, L->vc, L->hs, L->kv_dim, G.S}; }

// Whether a token whose context is npos positions streams its attention in
// this layer. Every thread gets the same answer: it depends only on the
// layer, npos, the thread count and the VTCM size.
static int g_stream(const struct gstep *st, const struct glayer *L, uint32 npos) {
    if (!(st->flags & PASS_STREAM) || !G.part || npos < G_STREAM_AT) return 0;
    if ((uint64) G.S * 2 > 0xffffffu || (uint64) L->kv_dim * 2 > 0xffffffu) return 0;
    uint32 bytes = 0;
    char *v = vtcm_get(&bytes);
    uint32 slot = 2u * L->hs * attn_block(L->hs) * 2u;
    return v && bytes / slot >= st->threads;
}

// Token i of the pass from DDR: this thread's query heads. Not inlined
// (nor attend_stream): each holds 4 KB of accumulators, and a thread's
// stack is 16 KB (aether_dsp.c).
static void __attribute__((noinline)) attend_one_ddr(const struct gstep *st, const struct glayer *L, uint32 i, uint32 t) {
    const uint32 pos = st->pos + i, hs = L->hs, T = st->threads, g = G.heads / G.kv_heads;
    struct attn_geo ge = geo(L);
    const float *q = G.qkv + (size_t) i * G.qkv_stride;
    float *out = G.att + (size_t) i * G.att_stride;
    for (uint32 h = gspan(G.heads, t, T); h < gspan(G.heads, t + 1, T); h++)
        attend_ddr(&ge, h / g, window_lo(pos, L->window), pos, q + h * hs, out + h * hs, G.scores + (size_t) t * G.S);
}

// Tokens [i0, i1) of the pass by blocks of B positions in VTCM. A piece of
// work is (K/V head, block, part of its query heads): parts split the
// group's heads when there are fewer blocks than threads (one K/V head,
// a window of 512: two or three blocks). A block is copied once per piece
// at the length the last token needs; each token scores the positions it
// sees in it. Blocks stay at absolute multiples of B, so a token gets the
// same partials as a decode step at its position. Both barriers are the
// pass's: every thread enters.
static void __attribute__((noinline)) attend_stream(struct gstep *st, const struct glayer *L, uint32 i0, uint32 i1, uint32 t) {
    const uint32 hs = L->hs, B = attn_block(hs), T = st->threads, g = G.heads / G.kv_heads, pos = st->pos;
    const uint32 npos = pos + i1, b_first = window_lo(pos + i0, L->window) / B, nbl = (npos - 1) / B - b_first + 1;
    uint32 parts = (T + G.kv_heads * nbl - 1) / (G.kv_heads * nbl);
    if (parts > g) parts = g;
    if (!parts) parts = 1;
    const uint32 items = G.kv_heads * nbl * parts, k_bytes = hs * B * 2, slot = 2 * k_bytes;
    uint32 bytes = 0;
    char *vtcm = vtcm_get(&bytes);
    const uint32 bufs = bytes / slot / T >= 2 ? 2 : 1;
    float scores[256] __attribute__((aligned(128)));
    void *pend[2] = {NULL, NULL};
    const uint32 mine0 = gspan(items, t, T), mine1 = gspan(items, t + 1, T);
#define PIECE(p, kvh, b, part)                     \
    uint32 kvh = (p) / (nbl * parts);              \
    uint32 b = b_first + (p) % (nbl * parts) / parts; \
    uint32 part = (p) % parts
    // Keys then values of piece p into slot s, as long as the last token needs.
#define ISSUE(p, s)                                                                                                         \
    do {                                                                                                                    \
        PIECE(p, kvh_, b_, part_);                                                                                          \
        (void) part_;                                                                                                       \
        uint32 t0_ = b_ * B, len_ = npos - t0_ < B ? npos - t0_ : B, kpos_ = (len_ + 63u) & ~63u;                           \
        char *dst_ = vtcm + ((size_t) t * bufs + (s)) * slot;                                                               \
        dma_copy_2d(t, dst_, L->kc + (size_t) kvh_ * hs * G.S + t0_, kpos_ * 2, G.S * 2, kpos_ * 2, hs);                    \
        pend[s] = dma_copy_2d(t, dst_ + k_bytes, L->vc + (size_t) t0_ * L->kv_dim + kvh_ * hs, hs * 2, L->kv_dim * 2, hs * 2, len_); \
    } while (0)
    if (mine0 < mine1) ISSUE(mine0, 0);
    for (uint32 p = mine0; p < mine1; p++) {
        uint32 s = (p - mine0) % bufs;
        if (bufs > 1 && p + 1 < mine1) ISSUE(p + 1, (s + 1) % bufs);
        dma_wait_copy(pend[s]);
        PIECE(p, kvh, b, part);
        const uint32 t0 = b * B, kstride = ((npos - t0 < B ? npos - t0 : B) + 63u) & ~63u;
        const char *base = vtcm + ((size_t) t * bufs + s) * slot;
        for (uint32 i = i0; i < i1; i++) {
            uint32 np = pos + i + 1, lo = window_lo(pos + i, L->window);
            if (np <= t0 || lo >= t0 + B) continue;
            uint32 len = np - t0 < B ? np - t0 : B, skip = lo > t0 ? lo - t0 : 0, kp = (len + 63u) & ~63u;
            float *pt = G.part + (((size_t) (i % MAX_FEW) * G.kv_heads + kvh) * G.blocks + b) * G.per;
            const float *q = G.qkv + (size_t) i * G.qkv_stride + kvh * g * hs;
            for (uint32 lh = g * part / parts; lh < g * (part + 1) / parts; lh++)
                attn_block_head(q + lh * hs, hs, (const uint16 *) base, kstride, kp, (const uint16 *) (base + k_bytes), skip, len, pt + lh * hs, &pt[g * hs + 2 * lh],
                    &pt[g * hs + 2 * lh + 1], scores);
        }
        if (bufs == 1 && p + 1 < mine1) ISSUE(p + 1, 0);
    }
#undef ISSUE
#undef PIECE
    // Every partial is written. This thread's query heads for each token,
    // merged in that token's block order; then wait again so the next pass
    // may reuse the partials.
    qurt_barrier_wait(&st->bar);
    for (uint32 h = gspan(G.heads, t, T); h < gspan(G.heads, t + 1, T); h++) {
        uint32 kvh = h / g, lh = h % g;
        for (uint32 i = i0; i < i1; i++) {
            uint32 b0 = window_lo(pos + i, L->window) / B, b1 = (pos + i) / B;
            const float *p0 = G.part + (((size_t) (i % MAX_FEW) * G.kv_heads + kvh) * G.blocks + b0) * G.per;
            attn_merge(G.att + (size_t) i * G.att_stride + h * hs, hs, p0 + lh * hs, G.per, g * hs + 2 * lh - lh * hs, b1 - b0 + 1);
        }
    }
    qurt_barrier_wait(&st->bar);
}

static void g_wait(void *bar) { qurt_barrier_wait(bar); }

// The pass's attention on HMX, HA_ROWS query rows of a K/V head at a time;
// 0 where the pass does not take it (every thread gets the same answer).
static int attend_hmx(struct gstep *st, const struct glayer *L, uint32 t) {
    const uint32 g = G.heads / G.kv_heads, per = HA_ROWS / g, hs = L->hs;
    if (!st->hmx || !(st->flags & PASS_HATTN) || st->n < G_HATTN_AT) return 0;
    // The longest a call gets: a window of any length starts 63 early.
    uint32 len = st->pos + st->n;
    if (L->window && len > L->window + per) len = L->window + per;
    if (!hattn_fits(per * g, (len + 127) / 64 * 64, hs)) return 0;
    for (uint32 kvh = 0; kvh < G.kv_heads; kvh++)
        for (uint32 i = 0; i < st->n; i += per) {
            struct hattn a = {L->kc + (size_t) kvh * hs * G.S, L->vc + kvh * hs, hs, L->kv_dim, G.S, G.qkv + (size_t) i * G.qkv_stride + kvh * g * hs,
                G.att + (size_t) i * G.att_stride + kvh * g * hs, G.qkv_stride, G.att_stride, g, st->n - i < per ? st->n - i : per, st->pos + i, L->window,
                st->vtcm, G.rs, g_wait, &st->bar};
            hattn_run(&a, t, st->threads);
        }
    return 1;
}

// Every token of the pass, as model.c's attend_pass: a token under the
// stream threshold reads from DDR; the rest share one copy of each block,
// MAX_FEW at a time, when all of them stream, else each streams alone.
// The choices depend only on positions and the layer, so every thread
// takes the same barriers.
static void attend_all(struct gstep *st, const struct glayer *L, uint32 t) {
    if (attend_hmx(st, L, t)) return;
    for (uint32 base = 0; base < st->n; base += MAX_FEW) {
        uint32 i1 = base + MAX_FEW < st->n ? base + MAX_FEW : st->n, i = base;
        for (; i < i1 && !g_stream(st, L, st->pos + i + 1); i++) attend_one_ddr(st, L, i, t);
        int share = i < i1;
        for (uint32 j = i; j < i1; j++) share = share && g_stream(st, L, st->pos + j + 1);
        if (share)
            attend_stream(st, L, i, i1, t);
        else
            for (uint32 j = i; j < i1; j++) {
                if (g_stream(st, L, st->pos + j + 1))
                    attend_stream(st, L, j, j + 1, t);
                else
                    attend_one_ddr(st, L, j, t);
            }
    }
}

// The argmax of the vocab logits lg (model.c's): each thread over its run,
// then thread 0 over theirs, the first of equal logits.
static void g_argmax(struct gstep *st, const float *lg, uint32 t) {
    const uint32 T = st->threads;
    uint32 b = G.vocab * t / T;
    for (uint32 i = b + 1; i < G.vocab * (t + 1) / T; i++)
        if (lg[i] > lg[b]) b = i;
    st->best[t] = lg[b], st->at[t] = b;
    qurt_barrier_wait(&st->bar);
    if (t == 0) {
        uint32 w = 0;
        for (uint32 u = 1; u < T; u++)
            if (st->best[u] > st->best[w]) w = u;
        st->next = st->at[w];
    }
}

static void gemma_thread(void *arg, uint32 t) {
    struct gstep *st = arg;
    const uint32 dim = G.dim, n = st->n, T = st->threads, pd = G.pd;
    const int hvx = !(st->flags & PASS_HMX);
    qurt_barrier_t *bar = &st->bar;
    uint64 last = HAP_perf_get_qtimer_count();
    if (t == 0) G.prof[S_START] += last - st->t0;
    // HMX once for the pass; a pass without it stops before any product.
    if (!hvx) {
        if (t == 0) {
            st->err = hmx_begin(st->vtcm);
            st->hmx = !st->err;
        }
        qurt_barrier_wait(bar);
        if (!st->hmx) return;
    }
#define WAIT(p)                                       \
    do {                                              \
        qurt_barrier_wait(bar);                       \
        if (t == 0) {                                 \
            uint64 now = HAP_perf_get_qtimer_count(); \
            G.prof[p] += now - last;                  \
            last = now;                               \
        }                                             \
    } while (0)
    // Row-wise steps take whole tokens, a run of them per thread. One token
    // (decode) is split by blocks instead: ONE(n) declares this thread's
    // share b0 .. b1 of n floats. Its norms' sums are short (48 vectors),
    // so every thread makes them whole rather than wait for the others'.
    const int one = hvx && n == 1 && !(st->flags & PASS_ROWS);
    float *x = G.x, *xn = G.x2;
#define ONE(n) const uint32 b0 = gspan((n) / 32, t, T), b1 = gspan((n) / 32, t + 1, T)
#define ROWS for (uint32 i = gspan(n, t, T); i < gspan(n, t + 1, T); i++)
#define XQ(i) (hvx ? xq_row(i) : NULL)
#define ROW(buf, stride, i) ((buf) + (size_t) (i) * (stride))
    // The per-layer inputs: the projection of x, then each layer's slice
    // of each token (norm, the table's row) split over the threads.
    const float *ple_in = G.ple_in;
    if (st->flags & PASS_PLE) {
        const uint32 row = G.layers * pd;
        if (one) {
            ONE(dim);
            quantize_q8_0(x, dim / 32, b0, b1, xq_row(0));
        } else if (hvx) {
            ROWS quantize_q8_0(ROW(G.x, dim, i), dim / 32, 0, dim / 32, xq_row(i));
        }
        qurt_barrier_wait(bar);
        g_product(st, &G.ple_proj, 1, G.x, dim, dim / 32, G.ple_out, row, 2, t);
        qurt_barrier_wait(bar);
        const float cs = 1.0f / sqrtf((float) dim);
        for (uint32 k = gspan(n * G.layers, t, T); k < gspan(n * G.layers, t + 1, T); k++) {
            float *o = G.ple_out + (size_t) k * pd;
            ple_finish_hvx(o, o, G.ple_in + (size_t) k * pd, G.ple_norm, pd, cs, G.eps);
        }
        ple_in = G.ple_out;
        WAIT(S_PLE_IN);
    }
    // The first layer's norm.
    if (one)
        norm_to_part(G.xb, x, G.l[0].attn_norm, dim, t, T);
    else
        ROWS norm_to(ROW(G.xb, dim, i), ROW(G.x, dim, i), G.l[0].attn_norm, dim, XQ(i));
    qurt_barrier_wait(bar);
    for (uint32 l = 0; l < G.layers; l++) {
        const struct glayer *L = &G.l[l];
        const uint32 hs = L->hs, hid = L->hid;
        g_product(st, L->qkv, 3, G.xb, dim, dim / 32, G.qkv, G.qkv_stride, 0, t);
        WAIT(S_QKV);
        if (L->kind) {
            float *state = (float *) (G.s + 4 * (size_t) L->conv_state), *hist = G.keep ? state + 6 * dim : NULL;
            const uint32 from = PASS_FROM(st->flags);
            short_conv_range(G.qkv, L->taps, state, from ? hist + (size_t) (from - 1) * dim : state, hist, dim, L->width, n, G.att, gspan(dim / 32, t, T),
                gspan(dim / 32, t + 1, T), st->pos == 0);
            WAIT(S_CONV);
            if (one) {
                ONE(dim);
                quantize_q8_0(G.att, dim / 32, b0, b1, xq_row(0));
            } else if (hvx) {
                ROWS quantize_q8_0(ROW(G.att, G.att_stride, i), dim / 32, 0, dim / 32, xq_row(i));
            }
            WAIT(S_ATTEND);
        } else {
            // The output gate reads the same normed input as q/k/v; its
            // rows follow v in the qkv slot (a 32-row HMX tile).
            if (L->gate.rows) g_product(st, &L->gate, 1, G.xb, dim, dim / 32, G.qkv + L->q_dim + 2 * L->kv_dim, G.qkv_stride, 2, t);
            const uint32 heads = G.heads + (L->own ? 2 * G.kv_heads : 0);
            for (uint32 k = gspan(n * heads, t, T); k < gspan(n * heads, t + 1, T); k++) post_item(L, st->pos + k / heads, k / heads, k % heads);
            WAIT(S_POST);
            // This thread's query heads of every token, then quantized for wo.
            attend_all(st, L, t);
            // The gate on this thread's own heads: attend_all wrote them,
            // and another thread's heads may still be in flight (they are
            // gated, then quantized, by that thread).
            if (L->gate.rows) {
                const uint32 h0 = gspan(G.heads, t, T), h1 = gspan(G.heads, t + 1, T);
                for (uint32 i = 0; i < n && h0 < h1; i++)
                    gate_heads_hvx(ROW(G.att, G.att_stride, i) + h0 * hs, ROW(G.qkv, G.qkv_stride, i) + L->q_dim + 2 * L->kv_dim + h0, h1 - h0, hs);
            }
            if (hvx)
                for (uint32 i = 0; i < n; i++) quantize_q8_0(ROW(G.att, G.att_stride, i), L->q_dim / 32, gspan(G.heads, t, T) * hs / 32, gspan(G.heads, t + 1, T) * hs / 32, xq_row(i));
            WAIT(S_ATTEND);
        }
        g_product(st, &L->wo, 1, G.att, G.att_stride, L->kind ? dim / 32 : L->q_dim / 32, G.tmp, dim, 1, t);
        WAIT(S_WO);
        // x += post_attn ⊙ norm(wo · att), then the FFN's norm.
        if (one) {
            x_step(&x, &xn, L->post_attn, 1.0f, L->ffn_norm, t, T);
        } else ROWS {
            norm_add(ROW(G.x, dim, i), ROW(G.tmp, dim, i), L->post_attn, dim, 1.0f, G.eps);
            norm_to(ROW(G.xb, dim, i), ROW(G.x, dim, i), L->ffn_norm, dim, XQ(i));
        }
        WAIT(S_ADD_ATTN);
        g_product(st, L->gu, 2, G.xb, dim, dim / 32, G.hb, G.hb_stride, 2, t);
        WAIT(S_GATE_UP);
        // gelu(gate) · up into the gate half, a run of blocks of every token.
        for (uint32 i = 0; i < n; i++) {
            uint32 b0, b1;
            row_span(n, hid / 32, i, t, T, &b0, &b1);
            float *row = ROW(G.hb, G.hb_stride, i);
            HVX_Vector *gv = (HVX_Vector *) row;
            if (G.swiglu) {
                for (uint32 b = b0; b < b1; b++) gv[b] = silu_mul(gv[b], gv[b + hid / 32]);
            } else {
                for (uint32 b = b0; b < b1; b++) gv[b] = gelu_mul(gv[b], gv[b + hid / 32]);
            }
            if (hvx && b0 < b1) quantize_q8_0(row, hid / 32, b0, b1, xq_row(i));
        }
        WAIT(S_GELU);
        g_product(st, &L->down, 1, G.hb, G.hb_stride, hid / 32, G.tmp, dim, 3, t);
        WAIT(S_DOWN);
        // x += post_ffn ⊙ norm(down · h), quantized for the next product.
        if (one) {
            x_step(&x, &xn, L->post_ffn, 1.0f, NULL, t, T);
            ONE(dim);
            quantize_q8_0(x, dim / 32, b0, b1, xq_row(0));
        } else ROWS {
            norm_add(ROW(G.x, dim, i), ROW(G.tmp, dim, i), L->post_ffn, dim, 1.0f, G.eps);
            if (hvx) quantize_q8_0(ROW(G.x, dim, i), dim / 32, 0, dim / 32, xq_row(i));
        }
        WAIT(S_ADD_FFN);
        if (pd) {
            // Gemma 4's per-layer block.
            g_product(st, &L->inp_gate, 1, G.x, dim, dim / 32, G.pg, pd, 2, t);
            WAIT(S_PLE_GATE);
            // gelu(inp_gate · x) ⊙ this layer's per-layer input.
            if (one) {
                ONE(pd);
                gelu_rows(G.pg + 32 * b0, ple_in + l * pd + 32 * b0, 32 * (b1 - b0));
                quantize_q8_0(G.pg, pd / 32, b0, b1, xq_row(0));
            } else ROWS {
                float *pg = ROW(G.pg, pd, i);
                gelu_rows(pg, ROW(ple_in, G.layers * pd, i) + l * pd, pd);
                if (hvx) quantize_q8_0(pg, pd / 32, 0, pd / 32, xq_row(i));
            }
            WAIT(S_PLE_GELU);
            g_product(st, &L->proj, 1, G.pg, pd, pd / 32, G.tmp, dim, 3, t);
            WAIT(S_PLE_PROJ);
            // x = (x + post_ple ⊙ norm(proj · g)) · out_scale, then the next
            // layer's norm (or, after the last layer, the final norm below).
            if (one) {
                x_step(&x, &xn, L->post_ple, L->out_scale, l + 1 < G.layers ? G.l[l + 1].attn_norm : NULL, t, T);
            } else ROWS {
                norm_add(ROW(G.x, dim, i), ROW(G.tmp, dim, i), L->post_ple, dim, L->out_scale, G.eps);
                if (l + 1 < G.layers) norm_to(ROW(G.xb, dim, i), ROW(G.x, dim, i), G.l[l + 1].attn_norm, dim, XQ(i));
            }
        } else if (one) {
            // No per-layer block (LFM3): the next layer's norm directly.
            if (l + 1 < G.layers) norm_to_part(G.xb, x, G.l[l + 1].attn_norm, dim, t, T);
        } else {
            ROWS if (l + 1 < G.layers) norm_to(ROW(G.xb, dim, i), ROW(G.x, dim, i), G.l[l + 1].attn_norm, dim, XQ(i));
        }
        if (G.taps >> l & 1) {
            const uint32 k = __builtin_popcountll(G.taps & (((uint64) 1 << l) - 1));
            if (one) {
                // The residual is in x or its twin, this thread's share done.
                ONE(dim);
                HVX_Vector *to = (HVX_Vector *) (G.feats + k * dim);
                for (uint32 v = b0; v < b1; v++) to[v] = ((const HVX_Vector *) x)[v];
            } else ROWS {
                const HVX_Vector *from = (const HVX_Vector *) ROW(G.x, dim, i);
                HVX_Vector *to = (HVX_Vector *) (ROW(G.feats, G.ntaps * dim, i) + k * dim);
                for (uint32 v = 0; v < dim / 32; v++) to[v] = from[v];
            }
        }
        WAIT(S_ADD_PLE);
    }
    // The final norm and the classifier: every token's logits, or the last
    // token's (decode, a prompt without them) into row 0, on HVX.
    const int all = st->flags & PASS_ALL;
    float *lg = G.logits;
    if (all) {
        if (one)
            norm_to_part(G.xb, x, G.final_norm, dim, t, T);
        else
            ROWS norm_to(ROW(G.xb, dim, i), ROW(G.x, dim, i), G.final_norm, dim, XQ(i));
        qurt_barrier_wait(bar);
        g_product(st, &G.cls, 1, G.xb, dim, dim / 32, G.logits, G.vocab, 4, t);
        lg = ROW(G.logits, G.vocab, n - 1);
    } else {
        if (one)
            norm_to_part(G.xb, x, G.final_norm, dim, t, T);
        else if (t == 0)
            norm_to(G.xb, ROW(G.x, dim, n - 1), G.final_norm, dim, xq_row(0));
        qurt_barrier_wait(bar);
        uint32 groups = G.vocab / 32;
        qx_rows(G.cls.fmt, G.cls.w, xq_row(0), dim / 32, (HVX_Vector *) G.logits, pair_split(groups, t, T), pair_split(groups, t + 1, T),
            st->dma >> 4 & 1 ? FETCH_DMA : FETCH_L2, 0, t);
    }
    WAIT(S_CLS);
    if (G.cap > 0.0f) {
        uint32 rows = all ? n : 1;
        for (uint32 i = 0; i < rows; i++) {
            uint32 b0, b1;
            row_span(rows, G.vocab / 32, i, t, T, &b0, &b1);
            if (b0 < b1) softcap_rows(ROW(G.logits, G.vocab, i) + 32 * b0, 32 * (b1 - b0), G.cap);
        }
    }
    WAIT(S_CAP);
    if (all && G.keep) {
        // Every row's: what the drafts are checked against.
        float val;
        ROWS top_hvx(ROW(G.logits, G.vocab, i), G.vocab, 1, &G.best[i], &val);
        qurt_barrier_wait(bar);
        if (t == 0) st->next = G.best[n - 1];
    } else {
        g_argmax(st, lg, t);
    }
    if (t == 0) G.prof[S_ARGMAX] += HAP_perf_get_qtimer_count() - last;
    if (t == 0 && st->hmx) hmx_end();
#undef WAIT
#undef ONE
#undef ROWS
#undef XQ
#undef ROW
}

AEEResult aether_dsp_gemma_pass(remote_handle64 h, uint32 pos, uint32 n, uint32 threads, uint32 flags, uint32 dma, uint32 *next, uint64 *us) {
    (void) h;
    const int hmx = flags & PASS_HMX;
    if (!G.loaded || !n || pos + n > G.seq_len || threads < 1 || threads > MAX_THREADS) return AEE_EBADPARM;
    if (hmx ? !G.hmx || n > G.batch || !hmx_fits(G.max_nb, n) : n > MAX_FEW) return AEE_EBADPARM;
    if (G.keep ? n > G.keep || PASS_FROM(flags) > G.keep + 1 : PASS_FROM(flags) != 0) return AEE_EBADPARM;
    if ((flags & PASS_BEST) && !(G.keep && (flags & PASS_ALL))) return AEE_EBADPARM;
    if ((flags & PASS_PLE) && !G.ple_proj.rows) return AEE_EBADPARM;
    char *vtcm = NULL;
    if (hmx) {
        uint32 bytes = 0;
        vtcm = vtcm_get(&bytes);
        if (!vtcm || bytes < (8u << 20)) return AEE_ENOMEMORY;
    }
    // The CPU wrote the tokens' embeddings, per-layer inputs and RoPE tables.
    cpu_wrote(G.x, 4 * n * G.dim);
    cpu_wrote(G.ple_in, 4 * n * G.layers * G.pd);
    cpu_wrote(G.rot, 4 * n * G.rot_stride);
    cpu_wrote(G.prof, 8 * N_GSTAGES);
    dsp_busy();
    dma_gen++;
    struct gstep st = {pos, n, threads, flags, dma, 0, HAP_perf_get_qtimer_count()};
    st.vtcm = vtcm;
    qurt_barrier_init(&st.bar, threads);
    int err = run_threads(threads, gemma_thread, &st, us);
    dsp_free();
    qurt_barrier_destroy(&st.bar);
    if (!err) err = st.err;
    if (!(flags & PASS_BEST)) cpu_reads(G.logits, 4 * ((flags & PASS_ALL) ? n : 1) * G.vocab);
    // The final norm's rows (every token's, or the last one's in row 0):
    // the hidden state LFM3-Audio's depth decoder reads.
    cpu_reads(G.xb, 4 * ((flags & PASS_ALL) ? n : 1) * G.dim);
    if (G.ntaps) cpu_reads(G.feats, 4 * n * G.ntaps * G.dim);
    if (G.keep) cpu_reads(G.best, 4 * n);
    cpu_reads(G.prof, 8 * N_GSTAGES);
    cpu_will_write(G.x, 4 * n * G.dim);
    *next = st.next;
    return err;
}
