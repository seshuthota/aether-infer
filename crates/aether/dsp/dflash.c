// A DFlash2 drafter on the DSP (plans/lfm3-dflash2.md, S5): the pass of
// src/model/dflash.rs in one call, beside the target that dsp/gemma.c
// holds. The target's tapped rows (the drafter's context features) and its
// output layer are read where they already are (gemma_lend), so per draft
// the CPU writes one embedding row and reads the block's best tokens.
//
// A pass takes the `n` tokens the target has just run and kept (rows 0 ..
// of its tapped rows) into every layer's K/V cache, and with DF_DRAFT runs
// the block that follows them: the anchor and block - 1 mask tokens. Both
// share each layer's K/V product: HMX works on tiles of 32 tokens, so the
// context's rows ride with the block's.
//
// Attention inside the block has no causal mask, so the block's own K and V
// go into the cache behind the context and every row attends to all of it.
// The next pass writes over them.
//
// Every matrix product runs on HMX (hmx.c). The selector's walk over the
// candidates is the CPU's.

#include <math.h>
#include <string.h>

#include "AEEStdErr.h"
#include "HAP_perf.h"
#include "aether_dsp.h"
#include "dsp.h"
#include "f16_hvx.h"
#include "gemma_attn.h"
#include "gemma_hvx.h"
#include "hvx_hexagon_protos.h"
#include "hmx_tiles.h"
#include "qurt_barrier.h"
#include "qx_hvx.h"
#include "vmath_hvx.h"

// desc[], in order (src/model/dsp/drafter.rs builds it; a host test checks
// that the two orders agree). Offsets are bytes into the weights (W) or
// state (S) buffer, all 128-byte aligned.
enum {
    D_DIM,
    D_LAYERS,
    D_HEADS,
    D_KV_HEADS,
    D_HS,
    D_FFN,
    D_BLOCK,
    D_GROUP,
    D_RANK,
    D_TOP_K,
    D_HEAD,  // W: the drafter's own output layer, its first HEAD_ROWS tokens
    D_HEAD_FMT,  // N_FORMATS: the target's own is read instead
    D_HEAD_ROWS,
    D_TAPS,   // the target layers read
    D_MAX_N,  // the most context rows of a pass
    D_SEQ,    // positions of the cache
    D_KV_STRIDE,  // positions per key row (S of gemma_attn.h)
    D_EPS,        // f32 bits
    D_W_FD,
    D_S_FD,
    D_W_BYTES,
    D_S_BYTES,
    D_FC,  // W
    D_FC_FMT,
    D_SEL,  // W: the selector's gates, RANK rows
    D_SEL_FMT,
    D_CTX_NORM,  // W, f32
    D_OUT_NORM,  // W, f32
    D_EMB,       // S: the anchor's embedding, then the mask token's (CPU)
    D_ROT,       // S: SEQ rows of HS floats, (sin, cos) pairs (CPU, once)
    D_X,         // S: BLOCK rows of dim, the residual
    D_XB,        // S: BLOCK rows of dim, a norm's output
    D_XC,        // S: BLOCK rows of dim, a convolution's output, then MAX_N of context
    D_TMP,       // S: rows of dim, a product's output
    D_DYN,       // S: BLOCK rows of 4 · dim / GROUP, a convolution's coefficients
    D_QKV,       // S: BLOCK + MAX_N rows: q, k, v
    D_ATT,       // S: BLOCK rows of q's width
    D_HB,        // S: BLOCK rows: gate, up
    D_LOGITS,    // S: BLOCK - 1 rows of HEAD_ROWS
    D_SCORES,    // S: 2 · MAX_THREADS rows of KV_STRIDE floats
    D_CANDS,     // S: BLOCK - 1 rows of TOP_K u32 (read by the CPU)
    D_CAND_LOGITS,  // S: their logits
    D_GATES,        // S: BLOCK - 1 rows of RANK
    D_PROF,         // S: N_DSTAGES u64 of qtimer ticks
    D_LAYER0,
};
// Per layer, from D_LAYER0 on: matrices as (offset, format), then f32
// vectors, all in W but the caches.
enum {
    DL_ATTN_CONV,
    DL_Q = DL_ATTN_CONV + 2,
    DL_K = DL_Q + 2,
    DL_V = DL_K + 2,
    DL_WO = DL_V + 2,
    DL_FFN_CONV = DL_WO + 2,
    DL_GATE = DL_FFN_CONV + 2,
    DL_UP = DL_GATE + 2,
    DL_DOWN = DL_UP + 2,
    DL_ATTN_BASE = DL_DOWN + 2,
    DL_FFN_BASE,
    DL_ATTN_NORM,
    DL_FFN_NORM,
    DL_Q_NORM,
    DL_K_NORM,
    DL_KC,  // S: the layer's keys (laid out as gemma_attn.h says)
    DL_VC,  // S: its values
    DL_N,
};

// dflash_pass's flags.
#define DF_DRAFT 1u  // run the block after the context's rows
#define DF_DDR 2u    // attention on HVX whatever the length: the HMX one's reference

#define D_MAX_LAYERS 16
#define D_MAX_K 32
#define MAX_QUERIES 1024

// Stages thread 0 times; the CPU's names are DRAFT_STAGES in drafter.rs.
enum {
    DS_START,
    DS_CONTEXT,
    DS_NORM,
    DS_CONV_PROJ,
    DS_CONV,
    DS_QKV,
    DS_POST,
    DS_ATTEND,
    DS_WO,
    DS_GATE_UP,
    DS_SILU,
    DS_DOWN,
    DS_HEAD,
    DS_TOP,
    DS_GATES,
    N_DSTAGES
};

struct dmat {
    const HVX_Vector *w;
    uint32 fmt;
};

struct dlayer {
    struct dmat attn_conv, q, k, v, wo, ffn_conv, gate, up, down;
    // [before / after, tap, dim]
    const float *attn_base, *ffn_base;
    const float *attn_norm, *ffn_norm, *q_norm, *k_norm;
    uint16 *kc, *vc;
};

static struct dflash {
    int loaded, w_fd, s_fd;
    uint32 dim, layers, heads, kv_heads, hs, ffn, block, group, rank, top_k, taps, max_n, seq, S;
    // Widths of a row of q, of k (and v), of qkv, of dyn; the output
    // layer's rows.
    uint32 qd, kvd, qkv_stride, dyn_stride, vocab;
    float eps;
    char *w, *s;
    struct dmat fc, sel, head;
    int own_head;
    const float *ctx_norm, *out_norm;
    float *emb, *rot, *x, *xb, *xc, *tmp, *dyn, *qkv, *att, *hb, *logits, *scores, *cand_logits, *gates;
    uint32 *cands;
    uint64 *prof;
    struct dlayer l[D_MAX_LAYERS];
} F;

static void d_release(void) {
    if (!F.loaded) return;
    release(F.w_fd);
    release(F.s_fd);
    F.loaded = 0;
}

static struct dmat d_mat(const uint32 *d, int *ok) {
    if (d[1] > F_Q6_K) *ok = 0;  // no HMX tiles
    return (struct dmat) {(const HVX_Vector *) (F.w + d[0]), d[1]};
}

AEEResult aether_dsp_dflash_load(remote_handle64 h, const uint32 *d, int n) {
    (void) h;
    d_release();
    struct gemma_lent g;
    if (n < D_LAYER0 || d[D_LAYERS] > D_MAX_LAYERS || n != D_LAYER0 + (int) d[D_LAYERS] * DL_N || !gemma_lend(&g)) return AEE_EBADPARM;
    F.dim = d[D_DIM], F.layers = d[D_LAYERS], F.heads = d[D_HEADS], F.kv_heads = d[D_KV_HEADS], F.hs = d[D_HS], F.ffn = d[D_FFN];
    F.block = d[D_BLOCK], F.group = d[D_GROUP], F.rank = d[D_RANK], F.top_k = d[D_TOP_K], F.taps = d[D_TAPS], F.max_n = d[D_MAX_N];
    F.seq = d[D_SEQ], F.S = d[D_KV_STRIDE], F.vocab = d[D_HEAD_ROWS];
    F.own_head = d[D_HEAD_FMT] < N_FORMATS;
    memcpy(&F.eps, &d[D_EPS], 4);
    F.qd = F.heads * F.hs, F.kvd = F.kv_heads * F.hs, F.qkv_stride = F.qd + 2 * F.kvd;
    int ok = F.dim && F.dim % 32 == 0 && F.dim == g.dim && F.taps == g.ntaps && F.max_n <= g.keep && g.hmx;
    // Two groups of channels a vector (d_convolve); whole f16 vectors a head.
    ok = ok && F.group == 16 && F.hs && F.hs % 64 == 0 && F.hs <= 512 && F.kv_heads && F.heads % F.kv_heads == 0;
    ok = ok && F.ffn && F.ffn % 32 == 0 && F.block >= 2 && F.rank && F.rank % 32 == 0 && F.top_k && F.top_k <= D_MAX_K && F.max_n;
    ok = ok && F.block * F.heads <= MAX_QUERIES && F.S % 64 == 0 && F.S >= F.seq && F.vocab >= F.top_k && F.vocab % 32 == 0 && F.vocab <= g.vocab;
    if (!ok) return AEE_EBADPARM;
    F.dyn_stride = 4 * (F.dim / F.group);
    ok = F.dyn_stride % 32 == 0 && hmx_fits(F.taps * F.dim / 32, F.max_n) && hmx_fits(F.dim / 32, F.block + F.max_n) && hmx_fits(F.ffn / 32, F.block) &&
         hmx_fits(F.qd / 32, F.block);
    if (!ok) return AEE_EBADPARM;
    F.w_fd = d[D_W_FD], F.s_fd = d[D_S_FD];
    F.w = mapped(F.w_fd), F.s = mapped(F.s_fd);
    if (!F.w || !F.s) {
        if (F.w) release(F.w_fd);
        if (F.s) release(F.s_fd);
        return AEE_EBADPARM;
    }
    cpu_wrote(F.w, d[D_W_BYTES]);
    cpu_will_write(F.s, d[D_S_BYTES]);
    char *w = F.w, *s = F.s;
    F.fc = d_mat(d + D_FC, &ok), F.sel = d_mat(d + D_SEL, &ok);
    if (F.own_head) F.head = d_mat(d + D_HEAD, &ok);
    F.ctx_norm = (const float *) (w + d[D_CTX_NORM]), F.out_norm = (const float *) (w + d[D_OUT_NORM]);
    F.emb = (float *) (s + d[D_EMB]), F.rot = (float *) (s + d[D_ROT]), F.x = (float *) (s + d[D_X]), F.xb = (float *) (s + d[D_XB]);
    F.xc = (float *) (s + d[D_XC]), F.tmp = (float *) (s + d[D_TMP]), F.dyn = (float *) (s + d[D_DYN]), F.qkv = (float *) (s + d[D_QKV]);
    F.att = (float *) (s + d[D_ATT]), F.hb = (float *) (s + d[D_HB]), F.logits = (float *) (s + d[D_LOGITS]), F.scores = (float *) (s + d[D_SCORES]);
    F.cands = (uint32 *) (s + d[D_CANDS]), F.cand_logits = (float *) (s + d[D_CAND_LOGITS]), F.gates = (float *) (s + d[D_GATES]);
    F.prof = (uint64 *) (s + d[D_PROF]);
    for (uint32 l = 0; l < F.layers; l++) {
        const uint32 *o = d + D_LAYER0 + l * DL_N;
        struct dlayer *L = &F.l[l];
        L->attn_conv = d_mat(o + DL_ATTN_CONV, &ok), L->ffn_conv = d_mat(o + DL_FFN_CONV, &ok);
        L->q = d_mat(o + DL_Q, &ok), L->k = d_mat(o + DL_K, &ok), L->v = d_mat(o + DL_V, &ok), L->wo = d_mat(o + DL_WO, &ok);
        L->gate = d_mat(o + DL_GATE, &ok), L->up = d_mat(o + DL_UP, &ok), L->down = d_mat(o + DL_DOWN, &ok);
        L->attn_base = (const float *) (w + o[DL_ATTN_BASE]), L->ffn_base = (const float *) (w + o[DL_FFN_BASE]);
        L->attn_norm = (const float *) (w + o[DL_ATTN_NORM]), L->ffn_norm = (const float *) (w + o[DL_FFN_NORM]);
        L->q_norm = (const float *) (w + o[DL_Q_NORM]), L->k_norm = (const float *) (w + o[DL_K_NORM]);
        L->kc = (uint16 *) (s + o[DL_KC]), L->vc = (uint16 *) (s + o[DL_VC]);
        ok = ok && o[DL_KC] < d[D_S_BYTES] && o[DL_VC] < d[D_S_BYTES];
    }
    F.loaded = 1;
    if (!ok) {
        d_release();
        return AEE_EBADPARM;
    }
    vtcm_get(&(uint32) {0});
    return AEE_SUCCESS;
}

struct dstep {
    uint32 pos, n, threads, flags;
    uint64 t0;
    qurt_barrier_t bar;
    struct gemma_lent g;
    int err;
    char *vtcm;
};

static inline uint32 dspan(uint32 n, uint32 t, uint32 T) { return n * t / T; }

// out = X Wᵀ on HMX for `rows` rows of W; every thread enters.
static void d_product(struct dstep *st, struct dmat m, uint32 rows, const float *x, uint32 xs, uint32 nb, uint32 tokens, float *out, uint32 os, uint32 t) {
    struct hmx_product p = {m.w, rows, nb, x, xs, tokens, out, os, 0, st->vtcm, m.fmt, 0};
    int e = hmx_rows(&p, t, st->threads, &st->bar);
    if (e && !st->err) st->err = e;
}

// Two matrices of the same input whose outputs are one after another: one
// product if they lie back to back in one format.
static void d_pair(struct dstep *st, struct dmat a, struct dmat b, uint32 rows, const float *x, uint32 xs, uint32 nb, uint32 tokens, float *out, uint32 os, uint32 t) {
    const uint32 vectors = rows / 32 * nb * piece_vectors(a.fmt);
    if (a.fmt == b.fmt && b.w == a.w + vectors) {
        d_product(st, a, 2 * rows, x, xs, nb, tokens, out, os, t);
    } else {
        d_product(st, a, rows, x, xs, nb, tokens, out, os, t);
        d_product(st, b, rows, x, xs, nb, tokens, out + rows, os, t);
    }
}

// Side 0 (before the sublayer) or 1 (after it) of the block's convolution,
// channel vectors v0 .. v1: out[i] = Σ_tap (base[side][tap] + dyn[i][side]
// [tap][channel / 16]) x[i - tap], the taps not reaching before the block;
// added to what is in out with `add`.
static void d_convolve(float *out, const float *x, const float *base, uint32 side, uint32 v0, uint32 v1, int add) {
    const uint32 dim = F.dim, groups = dim / F.group;
    const HVX_VectorPred low = Q6_Q_vsetq_R(64);
    for (uint32 i = 0; i < F.block; i++) {
        const float *d0 = F.dyn + (size_t) i * F.dyn_stride + 2 * side * groups, *d1 = d0 + groups;
        const HVX_Vector *b0 = (const HVX_Vector *) (base + 2 * side * dim), *b1 = (const HVX_Vector *) (base + (2 * side + 1) * dim);
        const HVX_Vector *x0 = (const HVX_Vector *) (x + (size_t) i * dim), *x1 = i ? x0 - dim / 32 : NULL;
        HVX_Vector *o = (HVX_Vector *) (out + (size_t) i * dim);
        for (uint32 v = v0; v < v1; v++) {
            HVX_Vector c = Q6_V_vmux_QVV(low, splat_f(d0[2 * v]), splat_f(d0[2 * v + 1]));
            HVX_Vector y = VMUL(VADD(b0[v], c), x0[v]);
            if (x1) {
                c = Q6_V_vmux_QVV(low, splat_f(d1[2 * v]), splat_f(d1[2 * v + 1]));
                y = VADD(y, VMUL(VADD(b1[v], c), x1[v]));
            }
            o[v] = add ? VADD(o[v], y) : y;
        }
    }
}

// Item k of the step after q/k/v: the block's query heads (with a draft),
// then every row's K heads, then its V heads, head by head so that one
// thread mostly fills one head's cache. Row r < block is the block's, the
// rest are the context's, which lie before it in the cache.
static void d_post(const struct dstep *st, const struct dlayer *L, uint32 k) {
    const uint32 hs = F.hs, draft = st->flags & DF_DRAFT, queries = draft ? F.block * F.heads : 0, r0 = draft ? 0 : F.block, rows = F.block + st->n - r0;
    if (k < queries) {
        const uint32 r = k / F.heads, hd = k % F.heads;
        head_norm_rope(F.qkv + (size_t) r * F.qkv_stride + hd * hs, L->q_norm, hs, hs / 2, F.rot + (size_t) (st->pos + st->n + r) * hs, 1.0f, F.eps);
        return;
    }
    k -= queries;
    const uint32 kvh = k / rows % F.kv_heads, r = r0 + k % rows, at = r < F.block ? st->pos + st->n + r : st->pos + r - F.block;
    float *row = F.qkv + (size_t) r * F.qkv_stride + F.qd + kvh * hs;
    if (k < rows * F.kv_heads) {
        head_norm_rope(row, L->k_norm, hs, hs / 2, F.rot + (size_t) at * hs, 1.0f, F.eps);
        uint16 half[512] __attribute__((aligned(128)));
        for (uint32 j = 0; j < hs / 64; j++) ((HVX_Vector *) half)[j] = f32_to_hf(((HVX_Vector *) row)[2 * j], ((HVX_Vector *) row)[2 * j + 1]);
        uint16 *kc = L->kc + (size_t) kvh * hs * F.S + at;
        for (uint32 e = 0; e < hs; e++) kc[(size_t) e * F.S] = half[e];
    } else {
        const HVX_Vector *v = (const HVX_Vector *) (row + F.kvd);
        HVX_Vector *dst = (HVX_Vector *) (L->vc + (size_t) at * F.kvd + kvh * hs);
        for (uint32 j = 0; j < hs / 64; j++) dst[j] = f32_to_hf(v[2 * j], v[2 * j + 1]);
    }
}

// The block's attention on HMX. Every row sees the context and the whole
// block, so the queries of a K/V head (`group`) all score the same
// positions: S = Q Kᵀ and, after the softmax, O = P V are two matrix
// products in fp16 tiles (hmx.c), Q and P as activations, Kᵀ and V as
// weights. The cache's layouts make the tiles with one shuffle: element e
// of 64 positions is a vector of the transposed keys, and element pairs e,
// e + 1 of a position share a weight tile's 32-bit lane; so do positions p,
// p + 1 of an element of V. S's tiles become P's in place.
//
// Thread 0 drives HMX; the others make V's tiles meanwhile, and all share
// the rest. K/V heads go through as many at a time as fit VTCM.
#define T_BYTES 2048u
#define AT_P (512u << 10)   // Q's tiles lie before, P's up to the bank's end
#define AT_K (4u << 20)
#define AT_V ((4u << 20) + (1536u << 10))
#define KV_MAX (1536u << 10)
#define AT_O ((7u << 20) + 8192)

// K/V heads at once for npos positions, 0 if one does not fit.
static uint32 d_heads_fit(uint32 npos) {
    const uint32 group = F.block * F.heads / F.kv_heads, rt = (group + 31) / 32, nb = (npos + 63) / 64 * 2, ne = F.hs / 32;
    for (uint32 n = F.kv_heads; n; n = n / 2)
        if (n * nb * ne * T_BYTES <= KV_MAX && n * rt * nb * T_BYTES <= AT_K - AT_P && n * rt * ne * T_BYTES <= AT_P && AT_O + n * rt * ne * T_BYTES <= 8u << 20) return n;
    return 0;
}

static inline void split_pair(HVX_Vector h, HVX_Vector *a, HVX_Vector *b) {
    HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(h, Q6_Vh_vsplat_R(0x3c00));
    *a = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)), *b = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p));
}

static float d_sums[MAX_QUERIES];

static void __attribute__((noinline)) d_attend_hmx(struct dstep *st, const struct dlayer *L, uint32 at_once, uint32 t) {
    const uint32 T = st->threads, hs = F.hs, each = F.heads / F.kv_heads, group = F.block * each, rt = (group + 31) / 32, ne = hs / 32;
    const uint32 npos = st->pos + st->n + F.block, nb = (npos + 63) / 64 * 2, wk = T > 1 ? T - 1 : 1, me = T > 1 ? t - 1 : 0;
    const HVX_Vector scale = splat_f(1.0f / sqrtf((float) hs));
    char *vt = st->vtcm;
#define QUERY(h, g) (F.qkv + (size_t) ((g) / each) * F.qkv_stride + ((h) * each + (g) % each) * hs)
#define TILE_AT(at, i) ((HVX_Vector *) (vt + (at)) + (size_t) (i) * 16)
    for (uint32 h0 = 0; h0 < F.kv_heads; h0 += at_once) {
        const uint32 nh = F.kv_heads - h0 < at_once ? F.kv_heads - h0 : at_once;
        // Q / √hs, a pair of queries at a time.
        const uint32 pairs = rt * 16;
        for (uint32 i = dspan(nh * pairs, t, T); i < dspan(nh * pairs, t + 1, T); i++) {
            const uint32 h = i / pairs, g = i % pairs * 2;
            for (uint32 e = 0; e < ne; e++) {
                HVX_Vector a = g < group ? VMUL(scale, ((const HVX_Vector *) QUERY(h0 + h, g))[e]) : Q6_V_vzero();
                HVX_Vector b = g + 1 < group ? VMUL(scale, ((const HVX_Vector *) QUERY(h0 + h, g + 1))[e]) : Q6_V_vzero();
                TILE_AT(0, (h * rt + g / 32) * ne + e)[g % 32 / 2] = to_f16_pairs(a, b);
            }
        }
        // Kᵀ: tile (positions 32b .., elements 32e ..), the e's of a b together.
        for (uint32 i = dspan(nh * hs / 2, t, T); i < dspan(nh * hs / 2, t + 1, T); i++) {
            const uint32 h = i / (hs / 2), e = i % (hs / 2) * 2;
            const HVX_Vector *k0 = (const HVX_Vector *) (L->kc + ((size_t) (h0 + h) * hs + e) * F.S), *k1 = k0 + F.S / 64;
            attn_l2fetch_2d(k0 + F.S / 64 * 4, 2 * F.S, 64 * nb, 2);
            HVX_Vector *w = TILE_AT(AT_K, h * nb * ne + e / 32) + e % 32 / 2;
            for (uint32 b = 0; b < nb; b += 2, w += 2 * ne * 16) {
                HVX_VectorPair p = Q6_W_vshuff_VVR(k1[b / 2], k0[b / 2], -2);
                w[0] = Q6_V_lo_W(p), w[ne * 16] = Q6_V_hi_W(p);
            }
        }
        qurt_barrier_wait(&st->bar);
        int open = 0;
        if (t == 0) {
            int e = hmx_open(vt);
            open = !e;
            if (e && !st->err) st->err = e;
            for (uint32 i = 0; open && i < nh * rt * nb; i++) {
                const uint32 h = i / (rt * nb), r = i / nb % rt, b = i % nb;
                hmx_tile_sum(TILE_AT(0, (h * rt + r) * ne), TILE_AT(AT_K, (h * nb + b) * ne), ne, TILE_AT(AT_P, i));
            }
        }
        // V: tile (elements 32e .., positions 32b ..), the b's of an e together.
        if (T == 1 || t > 0)
            for (uint32 i = dspan(nh * nb * 16, me, wk); i < dspan(nh * nb * 16, me + 1, wk); i++) {
                const uint32 h = i / (nb * 16), p = i % (nb * 16) * 2;
                const HVX_Vector *v0 = (const HVX_Vector *) (L->vc + (size_t) p * F.kvd + (h0 + h) * hs), *v1 = v0 + F.kvd / 64;
                if (p % 32 == 0) attn_l2fetch_2d(v0 + F.kvd / 64 * 32, 2 * F.kvd, 2 * hs, 32);
                for (uint32 e = 0; e < ne; e += 2) {
                    HVX_VectorPair x = Q6_W_vshuff_VVR(v1[e / 2], v0[e / 2], -2);
                    TILE_AT(AT_V, (h * ne + e) * nb + p / 32)[p % 32 / 2] = Q6_V_lo_W(x);
                    TILE_AT(AT_V, (h * ne + e + 1) * nb + p / 32)[p % 32 / 2] = Q6_V_hi_W(x);
                }
            }
        qurt_barrier_wait(&st->bar);
        // The softmax's numerators, a pair of queries at a time.
        float *a = F.scores + (size_t) 2 * t * F.S, *b = a + F.S;
        for (uint32 i = dspan(nh * pairs, t, T); i < dspan(nh * pairs, t + 1, T); i++) {
            const uint32 h = i / pairs, g = i % pairs * 2;
            if (g >= group) continue;
            HVX_Vector *s = TILE_AT(AT_P, (h * rt + g / 32) * nb) + g % 32 / 2, *av = (HVX_Vector *) a, *bv = (HVX_Vector *) b;
            for (uint32 j = 0; j < nb; j++) split_pair(s[j * 16], &av[j], &bv[j]);
            float mx, *sum = d_sums + (h0 + h) * group + g;
            sum[0] = attn_exp(av, a, nb, 0, npos, &mx);
            const float other = attn_exp(bv, b, nb, 0, npos, &mx);
            if (g + 1 < group) sum[1] = other;
            for (uint32 j = 0; j < nb; j++) s[j * 16] = to_f16_pairs(av[j], bv[j]);
        }
        qurt_barrier_wait(&st->bar);
        if (t == 0 && open) {
            for (uint32 i = 0; i < nh * rt * ne; i++) {
                const uint32 h = i / (rt * ne), r = i / ne % rt, e = i % ne;
                hmx_tile_sum(TILE_AT(AT_P, (h * rt + r) * nb), TILE_AT(AT_V, (h * ne + e) * nb), nb, TILE_AT(AT_O, i));
            }
            hmx_close();
        }
        qurt_barrier_wait(&st->bar);
        for (uint32 i = dspan(nh * pairs, t, T); i < dspan(nh * pairs, t + 1, T); i++) {
            const uint32 h = i / pairs, g = i % pairs * 2;
            for (uint32 e = 0; e < ne && g < group; e++) {
                HVX_Vector o[2];
                split_pair(TILE_AT(AT_O, (h * rt + g / 32) * ne + e)[g % 32 / 2], &o[0], &o[1]);
                for (uint32 q = g; q < g + 2 && q < group; q++)
                    ((HVX_Vector *) (F.att + (size_t) (q / each) * F.qd + ((h0 + h) * each + q % each) * hs))[e] = VMUL(o[q - g], splat_f(1.0f / d_sums[(h0 + h) * group + q]));
            }
        }
        qurt_barrier_wait(&st->bar);
    }
#undef TILE_AT
#undef QUERY
}

// The same from the cache in DDR on HVX, for a context whose tiles do not
// fit: this thread's query heads. The rows of one K/V head follow each
// other, so a thread finds its keys and values in L2 after the first.
static void __attribute__((noinline)) d_attend_ddr(const struct dstep *st, const struct dlayer *L, uint32 t) {
    const uint32 T = st->threads, B = F.block, hs = F.hs, per = F.heads / F.kv_heads;
    const struct attn_geo ge = {L->kc, L->vc, hs, F.kvd, F.S};
    for (uint32 k = dspan(B * F.heads, t, T); k < dspan(B * F.heads, t + 1, T); k++) {
        const uint32 kvh = k / (B * per), r = k / per % B, hd = kvh * per + k % per;
        attend_ddr(&ge, kvh, 0, st->pos + st->n + B - 1, F.qkv + (size_t) r * F.qkv_stride + hd * hs, F.att + (size_t) r * F.qd + hd * hs, F.scores + (size_t) 2 * t * F.S);
    }
}

static void dflash_thread(void *arg, uint32 t) {
    struct dstep *st = arg;
    const uint32 T = st->threads, dim = F.dim, B = F.block, n = st->n, nb = dim / 32, ffn = F.ffn, draft = st->flags & DF_DRAFT;
    const uint32 v0 = dspan(nb, t, T), v1 = dspan(nb, t + 1, T);
    const uint32 at_once = st->flags & DF_DDR ? 0 : d_heads_fit(st->pos + n + B);
    qurt_barrier_t *bar = &st->bar;
    uint64 last = HAP_perf_get_qtimer_count();
    if (t == 0) F.prof[DS_START] += last - st->t0;
#define WAIT(p)                                       \
    do {                                              \
        qurt_barrier_wait(bar);                       \
        if (t == 0) {                                 \
            uint64 now = HAP_perf_get_qtimer_count(); \
            F.prof[p] += now - last;                  \
            last = now;                               \
        }                                             \
    } while (0)
#define ROWS(n) for (uint32 i = dspan(n, t, T); i < dspan(n, t + 1, T); i++)
#define ROW(buf, stride, i) ((buf) + (size_t) (i) * (stride))
    // The context's rows, behind the block's in xc, where they stay for
    // every layer's K/V product.
    float *ctx = ROW(F.xc, dim, B);
    if (n) {
        d_product(st, F.fc, dim, st->g.feats, F.taps * dim, F.taps * nb, n, ctx, dim, t);
        ROWS(n) rmsnorm_hvx(ROW(ctx, dim, i), ROW(ctx, dim, i), F.ctx_norm, dim, F.eps);
    }
    if (draft) ROWS(B) memcpy(ROW(F.x, dim, i), F.emb + (i ? dim : 0), 4 * dim);
    WAIT(DS_CONTEXT);
    for (uint32 l = 0; l < F.layers; l++) {
        const struct dlayer *L = &F.l[l];
        if (draft) {
            ROWS(B) rmsnorm_hvx(ROW(F.xb, dim, i), ROW(F.x, dim, i), L->attn_norm, dim, F.eps);
            WAIT(DS_NORM);
            d_product(st, L->attn_conv, F.dyn_stride, F.xb, dim, nb, B, F.dyn, F.dyn_stride, t);
            WAIT(DS_CONV_PROJ);
            d_convolve(F.xc, F.xb, L->attn_base, 0, v0, v1, 0);
            WAIT(DS_CONV);
            d_product(st, L->q, F.qd, F.xc, dim, nb, B, F.qkv, F.qkv_stride, t);
            d_pair(st, L->k, L->v, F.kvd, F.xc, dim, nb, B + n, F.qkv + F.qd, F.qkv_stride, t);
        } else {
            d_pair(st, L->k, L->v, F.kvd, ctx, dim, nb, n, ROW(F.qkv, F.qkv_stride, B) + F.qd, F.qkv_stride, t);
        }
        WAIT(DS_QKV);
        const uint32 items = (draft ? B * F.heads : 0) + 2 * F.kv_heads * (n + (draft ? B : 0));
        for (uint32 k = dspan(items, t, T); k < dspan(items, t + 1, T); k++) d_post(st, L, k);
        WAIT(DS_POST);
        if (!draft) continue;
        if (at_once)
            d_attend_hmx(st, L, at_once, t);
        else
            d_attend_ddr(st, L, t);
        WAIT(DS_ATTEND);
        d_product(st, L->wo, dim, F.att, F.qd, F.qd / 32, B, F.tmp, dim, t);
        WAIT(DS_WO);
        d_convolve(F.x, F.tmp, L->attn_base, 1, v0, v1, 1);
        WAIT(DS_CONV);
        ROWS(B) rmsnorm_hvx(ROW(F.xb, dim, i), ROW(F.x, dim, i), L->ffn_norm, dim, F.eps);
        WAIT(DS_NORM);
        d_product(st, L->ffn_conv, F.dyn_stride, F.xb, dim, nb, B, F.dyn, F.dyn_stride, t);
        WAIT(DS_CONV_PROJ);
        d_convolve(F.xc, F.xb, L->ffn_base, 0, v0, v1, 0);
        WAIT(DS_CONV);
        d_pair(st, L->gate, L->up, ffn, F.xc, dim, nb, B, F.hb, 2 * ffn, t);
        WAIT(DS_GATE_UP);
        for (uint32 i = 0; i < B; i++) {
            HVX_Vector *gv = (HVX_Vector *) ROW(F.hb, 2 * ffn, i);
            for (uint32 v = dspan(ffn / 32, t, T); v < dspan(ffn / 32, t + 1, T); v++) gv[v] = silu_mul(gv[v], gv[v + ffn / 32]);
        }
        WAIT(DS_SILU);
        d_product(st, L->down, dim, F.hb, 2 * ffn, ffn / 32, B, F.tmp, dim, t);
        WAIT(DS_DOWN);
        d_convolve(F.x, F.tmp, L->ffn_base, 1, v0, v1, 1);
        WAIT(DS_CONV);
    }
    if (draft) {
        // Rows 1 .. are the drafts; the anchor's own row predicts nothing.
        ROWS(B - 1) rmsnorm_hvx(ROW(F.xb, dim, i), ROW(F.x, dim, i + 1), F.out_norm, dim, F.eps);
        WAIT(DS_NORM);
        d_product(st, F.own_head ? F.head : (struct dmat) {st->g.cls, st->g.cls_fmt}, F.vocab, F.xb, dim, nb, B - 1, F.logits, F.vocab, t);
        WAIT(DS_HEAD);
        ROWS(B - 1) top_hvx(ROW(F.logits, F.vocab, i), F.vocab, F.top_k, ROW(F.cands, F.top_k, i), ROW(F.cand_logits, F.top_k, i));
        WAIT(DS_TOP);
        d_product(st, F.sel, F.rank, F.xb, dim, nb, B - 1, F.gates, F.rank, t);
        WAIT(DS_GATES);
    }
#undef WAIT
#undef ROWS
#undef ROW
}

AEEResult aether_dsp_dflash_pass(remote_handle64 h, uint32 pos, uint32 n, uint32 threads, uint32 flags, uint64 *us) {
    (void) h;
    struct dstep st = {pos, n, threads, flags, HAP_perf_get_qtimer_count()};
    const uint32 draft = flags & DF_DRAFT;
    if (!F.loaded || (!n && !draft) || n > F.max_n || pos > F.seq || pos + n + (draft ? F.block : 0) > F.seq || threads < 1 || threads > MAX_THREADS) return AEE_EBADPARM;
    // The target may have been loaded again since.
    if (!gemma_lend(&st.g) || st.g.dim != F.dim || st.g.ntaps != F.taps || st.g.vocab < F.vocab || st.g.keep < F.max_n || !st.g.hmx) return AEE_EBADPARM;
    uint32 bytes = 0;
    st.vtcm = vtcm_get(&bytes);
    if (!st.vtcm || bytes < (8u << 20)) return AEE_ENOMEMORY;
    cpu_wrote(F.emb, 8 * F.dim);
    cpu_wrote(F.prof, 8 * N_DSTAGES);
    dsp_busy();
    dma_gen++;
    qurt_barrier_init(&st.bar, threads);
    int err = run_threads(threads, dflash_thread, &st, us);
    dsp_free();
    qurt_barrier_destroy(&st.bar);
    if (!err) err = st.err;
    cpu_reads(F.cands, 4 * (F.block - 1) * F.top_k);
    cpu_reads(F.cand_logits, 4 * (F.block - 1) * F.top_k);
    cpu_reads(F.gates, 4 * (F.block - 1) * F.rank);
    cpu_reads(F.prof, 8 * N_DSTAGES);
    return err;
}
