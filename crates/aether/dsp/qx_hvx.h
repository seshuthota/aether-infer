// The products of the formats the DSP takes on HVX: Q4_0, Q5_0, Q8_0,
// Q4_K and Q6_K weights times Q8_0 activations (dsp.h's layout), for one
// token or up to MAX_FEW. Inline, like q4_0_hvx.h, so the simulator tests
// in dsp/sim/ can run them on the PC.
//
// Every format is laid out in groups of 32 rows, and per group each
// 32-value piece of the rows as whole vectors, word j of every vector for
// row j (written by the CPU, `repack_qx` in src/kernels/hexagon.rs). Slot
// k of a piece is four values: 4k .. 4k+3 for k < 4, 16 + 4(k-4) .. for
// k >= 4, the values one vrmpy takes with the activation's word k. The
// quants of a piece:
//
//   Q4_0  4 nibble vectors (byte i of slot k's word: low nibble slot k,
//         high nibble slot k+4, as Q4_0's own qs); value q - 8        4
//   Q5_0  Q4_0's nibbles, one vector of fifth bits (bit 8i + k of row
//         j's word: byte i of slot k); value q + 16h - 16             5
//   Q8_0  8 vectors of values + 128 as uint8 (vector k: slot k; there
//         is no vrmpy of signed bytes by a scalar)                    8
//   Q4_K  nibbles; value d·scale·q - dmin·min                         4
//   Q6_K  8 vectors of int8 values q - 32; the activation's word is
//         splatted for the signed vector by vector vrmpy              8
//
// Reading the weights is what a token costs, so the scales stay as small
// as the file's. They go with the quants of a chunk of pieces:
//
//   Q4_0, Q5_0, Q8_0  2 pieces (the last of an odd row: 1), their quants,
//         then one vector of fp16 scales: word j has the first piece's in
//         its low half, the second's in the high one
//   Q4_K  8 pieces (one GGUF block): a vector of fp16 d (low half) and
//         dmin (high); 4 vectors of bytes, word j of vector i being
//         scale, min of piece 2i, then of 2i + 1; then the quants
//   Q6_K  8 pieces: a vector of fp16 d (low half); 4 vectors of int8
//         scales, word j of vector i being those of values 0..15 and
//         16..31 of piece 2i, then of 2i + 1; then the quants
//
// d·scale and dmin·min are exact in f32 (11 bits by 8), so the products
// are those of scales stored multiplied out.
#ifndef AETHER_QX_HVX_H
#define AETHER_QX_HVX_H

#include "f16_hvx.h"
#include "q4_0_hvx.h"

enum { F_Q4_0, F_Q5_0, F_Q8_0, F_Q4_K, F_Q6_K, N_FORMATS };
// The CPU's own blocks of four rows (BlockQ4_Kx4, BlockQ6_Kx4 of quant.rs),
// and its matrices by column (columns.rs), which only hmx.c's products take
// (hmx_tiles.h).
enum { F_Q4_KX4 = N_FORMATS, F_Q6_KX4, F_COLUMNS, N_PRODUCT_FORMATS };

// Vectors of a piece's quants, and before them in a chunk of Q4_K / Q6_K.
static inline uint32 quant_vectors(uint32 fmt) { return fmt == F_Q4_0 || fmt == F_Q4_K ? 4 : fmt == F_Q5_0 ? 5 : 8; }
#define K_HEAD 5
static inline int is_k(uint32 fmt) { return fmt == F_Q4_K || fmt == F_Q6_K; }
// Pieces of a whole chunk.
static inline uint32 chunk_pieces(uint32 fmt) { return is_k(fmt) ? 8 : 2; }
// Vectors of a chunk of m pieces, and of a group of nb.
static inline uint32 chunk_vectors(uint32 fmt, uint32 m) { return m * quant_vectors(fmt) + (is_k(fmt) ? K_HEAD : 1); }
static inline uint32 group_vectors(uint32 fmt, uint32 nb) {
    return nb * quant_vectors(fmt) + (is_k(fmt) ? (nb + 7) / 8 * K_HEAD : (nb + 1) / 2);
}

// The fifth bits of slot k as 16 (or 0) in each byte, from the bits
// vector hb: bit 8i + k of a word moved to bit 8i + 4.
static inline HVX_Vector bit4(HVX_Vector hb, int k) {
    HVX_Vector s = k <= 4 ? Q6_Vw_vasl_VwR(hb, 4 - k) : Q6_Vuw_vlsr_VuwR(hb, k - 4);
    return Q6_V_vand_VV(s, Q6_V_vsplat_R(0x10101010));
}

// The quants of piece j of the chunk (of m pieces) at w.
static inline const HVX_Vector *piece_quants(uint32 fmt, const HVX_Vector *w, uint32 j) { return w + (is_k(fmt) ? K_HEAD : 0) + j * quant_vectors(fmt); }

// Byte i of each lane as f32, unsigned or signed.
static inline HVX_Vector byte_f32(HVX_Vector v, uint32 i, int is_signed) {
    HVX_Vector t = Q6_Vw_vasl_VwR(v, 24 - 8 * i);
    return Q6_Vsf_equals_Vw(is_signed ? Q6_Vw_vasr_VwR(t, 24) : Q6_Vuw_vlsr_VuwR(t, 24));
}

// A chunk's fp16 vector as f32: both pieces' scales, or d and dmin.
struct chunk_d {
    HVX_Vector a, b;
};
static inline struct chunk_d chunk_scales(uint32 fmt, const HVX_Vector *w, uint32 m) {
    struct chunk_d d;
    hf_even_odd(w[is_k(fmt) ? 0 : m * quant_vectors(fmt)], &d.a, &d.b);
    return d;
}

// Piece j's f32 scales: one in *s0 (Q4_0, Q5_0, Q8_0), d·scale and
// dmin·min (Q4_K), d·scale of values 0..15 and of 16..31 (Q6_K).
static inline void piece_scales(uint32 fmt, const HVX_Vector *w, struct chunk_d d, uint32 j, HVX_Vector *s0, HVX_Vector *s1) {
    if (!is_k(fmt)) {
        *s0 = *s1 = j ? d.b : d.a;
        return;
    }
    const int sg = fmt == F_Q6_K;
    HVX_Vector s = w[1 + j / 2];
    *s0 = Q6_Vsf_vmpy_VsfVsf(byte_f32(s, 2 * (j % 2), sg), d.a);
    *s1 = Q6_Vsf_vmpy_VsfVsf(byte_f32(s, 2 * (j % 2) + 1, sg), sg ? d.a : d.b);
}

// A piece's eight slots as bytes for the vrmpy.
static inline void piece_slots(uint32 fmt, const HVX_Vector *q, HVX_Vector *v) {
    const HVX_Vector low = Q6_Vb_vsplat_R(0x0f);
#pragma unroll
    for (int k = 0; k < 4; k++) {
        if (quant_vectors(fmt) == 8) {
            v[k] = q[k], v[4 + k] = q[4 + k];
            continue;
        }
        v[k] = Q6_V_vand_VV(q[k], low);
        v[4 + k] = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(q[k], 4), low);
        if (fmt == F_Q5_0) v[k] = Q6_V_vor_VV(v[k], bit4(q[4], k)), v[4 + k] = Q6_V_vor_VV(v[4 + k], bit4(q[4], 4 + k));
    }
}

// acc + one token's product with a piece: its slots v and scales s0, s1,
// the activation block's words xq, sum xs and scale xd.
static inline HVX_Vector piece_acc(uint32 fmt, HVX_Vector acc, const HVX_Vector *v, HVX_Vector s0, HVX_Vector s1, const int32 *xq, int32 xs, float xd) {
    const int32 off = fmt == F_Q4_0 ? -8 : fmt == F_Q5_0 ? -16 : fmt == F_Q8_0 ? -128 : 0;
    const HVX_Vector d = splat_f(xd);
    // Slots 0..3 and 4..7 in separate sums: two dependency chains.
    HVX_Vector t0 = Q6_V_vsplat_R(off * xs), t1 = Q6_V_vzero(), r;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        if (fmt == F_Q6_K) {
            t0 = Q6_Vw_vrmpyacc_VwVbVb(t0, v[k], Q6_V_vsplat_R(xq[k]));
            t1 = Q6_Vw_vrmpyacc_VwVbVb(t1, v[4 + k], Q6_V_vsplat_R(xq[4 + k]));
        } else {
            t0 = Q6_Vw_vrmpyacc_VwVubRb(t0, v[k], xq[k]);
            t1 = Q6_Vw_vrmpyacc_VwVubRb(t1, v[4 + k], xq[4 + k]);
        }
    }
    if (!is_k(fmt)) return block_acc(acc, Q6_Vw_vadd_VwVw(t0, t1), s0, d);
    if (fmt == F_Q4_K) {
        // xd (d·scale·Σ q x - dmin·min·Σ x)
        HVX_Vector m = Q6_Vsf_vmpy_VsfVsf(s1, Q6_Vsf_equals_Vw(Q6_V_vsplat_R(xs)));
        r = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(t0, t1)), s0), m);
    } else {
        r = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(t0), s0), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(t1), s1));
    }
    return Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(r, d));
}

// One token's activation block b: its int8 words, scale and sum.
#define X_WORDS(x, b) ((const int32 *) (x) + 8 * (b))
#define X_D(x, nb, b) (((const float *) ((x) + 32 * (nb)))[b])
#define X_SUM(x, nb, b) (((const int32 *) ((x) + 36 * (nb)))[b])

static inline void put_sums(HVX_Vector *o, HVX_Vector a, int accumulate) { *o = accumulate ? Q6_Vsf_vadd_VsfVsf(*o, a) : a; }

// A chunk of m pieces from piece b on, of two groups (at w and v), for
// one token: the pieces of the two in turn, so the vector unit has
// independent work while each vrmpy's result is still on its way, and x
// is read once for both. `fmt` and m are constants where these are
// called, so each format's loop has only its own code.
static inline void pair_chunk(uint32 fmt, uint32 m, const HVX_Vector *w, const HVX_Vector *v, const char *x, uint32 nb, uint32 b, HVX_Vector *a) {
    const struct chunk_d dw = chunk_scales(fmt, w, m), dv = chunk_scales(fmt, v, m);
#pragma unroll
    for (uint32 j = 0; j < m; j++) {
        HVX_Vector s[8], t[8], s0, s1, t0, t1;
        piece_slots(fmt, piece_quants(fmt, w, j), s);
        piece_slots(fmt, piece_quants(fmt, v, j), t);
        piece_scales(fmt, w, dw, j, &s0, &s1);
        piece_scales(fmt, v, dv, j, &t0, &t1);
        a[0] = piece_acc(fmt, a[0], s, s0, s1, X_WORDS(x, b + j), X_SUM(x, nb, b + j), X_D(x, nb, b + j));
        a[1] = piece_acc(fmt, a[1], t, t0, t1, X_WORDS(x, b + j), X_SUM(x, nb, b + j), X_D(x, nb, b + j));
    }
}

// Two groups (w, then the next right after it) times one token's x into
// out[0] and out[1], added to what is there with `accumulate`.
static inline void pair_rows_fmt(uint32 fmt, const HVX_Vector *w, const char *x, uint32 nb, HVX_Vector *out, int accumulate) {
    const uint32 m = chunk_pieces(fmt), cv = chunk_vectors(fmt, m);
    const HVX_Vector *v = w + group_vectors(fmt, nb);
    HVX_Vector a[2] = {Q6_V_vzero(), Q6_V_vzero()};
    uint32 b = 0;
    for (; b + m <= nb; b += m, w += cv, v += cv) pair_chunk(fmt, m, w, v, x, nb, b, a);
    if (!is_k(fmt) && b < nb) pair_chunk(fmt, 1, w, v, x, nb, b, a);
    put_sums(out, a[0], accumulate);
    put_sums(out + 1, a[1], accumulate);
}

// Up to this many tokens in one call of the few-token products.
#define MAX_FEW 8

// One group (w) times n tokens' x[t] into out[t · ostride] (vectors). Each
// piece is taken apart once and used for every token: where reading the
// weights is the cost, n tokens cost about one.
static inline void few_chunk(uint32 fmt, uint32 m, const HVX_Vector *w, const char *const *x, uint32 n, uint32 nb, uint32 b, HVX_Vector *acc) {
    const struct chunk_d d = chunk_scales(fmt, w, m);
    for (uint32 j = 0; j < m; j++) {
        HVX_Vector s[8], s0, s1;
        piece_slots(fmt, piece_quants(fmt, w, j), s);
        piece_scales(fmt, w, d, j, &s0, &s1);
        for (uint32 t = 0; t < n; t++) acc[t] = piece_acc(fmt, acc[t], s, s0, s1, X_WORDS(x[t], b + j), X_SUM(x[t], nb, b + j), X_D(x[t], nb, b + j));
    }
}

static inline void group_rows_n(uint32 fmt, const HVX_Vector *w, const char *const *x, uint32 n, uint32 nb, HVX_Vector *out, uint32 ostride, int accumulate) {
    const uint32 m = chunk_pieces(fmt), cv = chunk_vectors(fmt, m);
    HVX_Vector acc[MAX_FEW];
    for (uint32 t = 0; t < n; t++) acc[t] = Q6_V_vzero();
    uint32 b = 0;
    for (; b + m <= nb; b += m, w += cv) few_chunk(fmt, m, w, x, n, nb, b, acc);
    if (!is_k(fmt) && b < nb) few_chunk(fmt, 1, w, x, n, nb, b, acc);
    for (uint32 t = 0; t < n; t++) put_sums(out + (size_t) t * ostride, acc[t], accumulate);
}

#undef X_WORDS
#undef X_D
#undef X_SUM

static inline void qx_pair_rows(uint32 fmt, const HVX_Vector *w, const char *x, uint32 nb, HVX_Vector *out, int accumulate) {
    switch (fmt) {
        case F_Q4_0: pair_rows_fmt(F_Q4_0, w, x, nb, out, accumulate); break;
        case F_Q5_0: pair_rows_fmt(F_Q5_0, w, x, nb, out, accumulate); break;
        case F_Q8_0: pair_rows_fmt(F_Q8_0, w, x, nb, out, accumulate); break;
        case F_Q4_K: pair_rows_fmt(F_Q4_K, w, x, nb, out, accumulate); break;
        default: pair_rows_fmt(F_Q6_K, w, x, nb, out, accumulate); break;
    }
}

// Groups g0 .. g1 of W (format fmt) times n (at most MAX_FEW) tokens' x:
// token t's group g into out[t · ostride + g], the next group l2fetched
// while one is computed.
static inline void qx_rows_n_on(uint32 fmt, const HVX_Vector *wall, const char *const *x, uint32 n, uint32 nb, HVX_Vector *out, uint32 ostride, uint32 g0, uint32 g1, int accumulate) {
    const uint32 gv = group_vectors(fmt, nb);
    for (uint32 g = g0; g < g1; g++) {
        const HVX_Vector *w = wall + (size_t) g * gv;
        if (g + 1 < g1) prefetch(w + gv, gv * 128);
        switch (fmt) {
            case F_Q4_0: group_rows_n(F_Q4_0, w, x, n, nb, out + g, ostride, accumulate); break;
            case F_Q5_0: group_rows_n(F_Q5_0, w, x, n, nb, out + g, ostride, accumulate); break;
            case F_Q8_0: group_rows_n(F_Q8_0, w, x, n, nb, out + g, ostride, accumulate); break;
            case F_Q4_K: group_rows_n(F_Q4_K, w, x, n, nb, out + g, ostride, accumulate); break;
            default: group_rows_n(F_Q6_K, w, x, n, nb, out + g, ostride, accumulate); break;
        }
    }
}

#endif
