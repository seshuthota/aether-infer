// Gemma 4's attention on HVX (plans/gemma4-close.md, C2): head sizes 64
// to 512 (whole f16 vectors), a sliding window as a first position, and
// the f16 cache of dsp/model.c (keys transposed, values position-major).
// Inline functions on one layer's cache, so dsp/gemma.c and the simulator
// program dsp/sim/gemma_attn.c run the same code; the second checks them
// against the numpy goldens of tools/gen_kernels.py
// (sim_gemma_attention_matches_numpy in src/kernels/hexagon.rs).
//
// Two ways to read the cache, as in dsp/model.c:
// - attend_ddr: one query head reads its K/V head's rows from DDR (with
//   l2fetch), for a short context;
// - attn_block_head + attn_merge: a block of positions copied into VTCM
//   (by DMA in gemma.c, by memcpy in the simulator), each query head's
//   unnormalised partial (Σ e^(s−m)·v, m, Σ e^(s−m)) per block, then the
//   partials merged in block order.
// Scores are scaled by 1/√hs; Gemma's scale of 1 is folded into q (× √hs).
//
// Lanes of the score vectors outside the positions a token sees (before
// the window, after the token) are set to −inf before the max and to 0
// after the exponential, so they add nothing anywhere.
#ifndef AETHER_GEMMA_ATTN_H
#define AETHER_GEMMA_ATTN_H

#include <math.h>

#include "f16_hvx.h"
#include "vmath_hvx.h"

// One layer's cache as attention reads it.
struct attn_geo {
    // Keys, f16, transposed: element e of K/V head h at position p is at
    // kt[(h · hs + e) · S + p].
    const uint16 *kt;
    // Values, f16, position-major: vc[p · kv_dim + h · hs + e].
    const uint16 *vc;
    uint32 hs, kv_dim, S;
};

// The first position a token at `pos` sees; window 0 is the whole prefix.
static inline uint32 window_lo(uint32 pos, uint32 window) {
    return window && pos + 1 > window ? pos + 1 - window : 0;
}

// Ask L2 for `height` rows of `width` bytes, `stride` bytes apart (as
// model.c's l2fetch_2d: a stride l2fetch cannot hold is left to the loads).
static inline void attn_l2fetch_2d(const void *p, uint32 stride, uint32 width, uint32 height) {
    if (!height || !width || width > stride || stride > 0xffffu) return;
    if (height > 0xffffu) height = 0xffffu;
    Q6_l2fetch_AP((void *) p, (uint64) stride << 32 | (uint64) width << 16 | height);
}

// Scores of the query qh (hs floats) against keys k (element e of position
// u at k[e · ks + u]) for the 64-position chunks j0 .. j1 − 1, times
// `scale`, into av: two f32 vectors per chunk, chunk j0 first. With
// `fetch`, four chunks ahead are asked of L2 (keys in DDR).
static inline void attn_scores(const float *qh, uint32 hs, const uint16 *k, uint32 ks, uint32 j0, uint32 j1, float scale, HVX_Vector *av, int fetch) {
    HVX_Vector vs = splat_f(scale);
    for (uint32 j = j0; j < j1; j++) {
        if (fetch && j + 4 < j1) attn_l2fetch_2d(k + 64 * (j + 4), ks * 2, 128, hs);
        // Even and odd elements apart, and the convert's even and odd
        // positions apart: four chains, added once the rows are done.
        HVX_Vector e0 = Q6_V_vzero(), e1 = Q6_V_vzero(), o0 = Q6_V_vzero(), o1 = Q6_V_vzero();
        const uint16 *col = k + 64 * j;
        for (uint32 e = 0; e < hs; e += 2) {
            HVX_Vector ae, ao, be, bo;
            hf_even_odd(*(const HVX_Vector *) (col + (size_t) e * ks), &ae, &ao);
            hf_even_odd(*(const HVX_Vector *) (col + (size_t) (e + 1) * ks), &be, &bo);
            HVX_Vector qe = splat_f(qh[e]), qo = splat_f(qh[e + 1]);
            e0 = VADD(e0, VMUL(qe, ae));
            o0 = VADD(o0, VMUL(qo, be));
            e1 = VADD(e1, VMUL(qe, ao));
            o1 = VADD(o1, VMUL(qo, bo));
        }
        HVX_Vector lo, hi;
        even_odd_to_halves(VADD(e0, o0), VADD(e1, o1), &lo, &hi);
        av[2 * (j - j0)] = VMUL(lo, vs);
        av[2 * (j - j0) + 1] = VMUL(hi, vs);
    }
}

// The softmax's numerator over n score vectors (a: the same memory as
// floats): lanes u0 .. u1 − 1 are the positions seen, every other lane
// ends as 0. Leaves e^(s − max) in place; returns their sum, and the max
// in *mx.
static inline float attn_exp(HVX_Vector *av, float *a, uint32 n, uint32 u0, uint32 u1, float *mx) {
    for (uint32 u = 0; u < u0; u++) a[u] = -INFINITY;
    for (uint32 u = u1; u < 32 * n; u++) a[u] = -INFINITY;
    HVX_Vector vm = av[0];
    for (uint32 j = 1; j < n; j++) vm = Q6_Vsf_vfmax_VsfVsf(vm, av[j]);
    float max = vmax_lanes(vm);
    HVX_Vector vmax = splat_f(max);
    // vexp clamps at −80: a masked lane would be e^−80, not 0.
    for (uint32 j = 0; j < n; j++) av[j] = vexp(VSUB(av[j], vmax));
    for (uint32 u = 0; u < u0; u++) a[u] = 0.0f;
    for (uint32 u = u1; u < 32 * n; u++) a[u] = 0.0f;
    HVX_Vector vs = Q6_V_vzero();
    for (uint32 j = 0; j < n; j++) vs = VADD(vs, av[j]);
    *mx = max;
    return vsum(vs);
}

// out[0 .. hs) = Σ a[u] · v[u · vs ..], u in u0 .. u1 − 1, the value rows
// f16 (vs halves apart, each row's first element on a vector). In parts
// of 256 elements (eight vectors a chain), four chains of positions. With
// `fetch`, value rows 128 positions ahead are asked of L2 (values in DDR).
static inline void attn_values(const float *a, const uint16 *v, uint32 vs, uint32 hs, uint32 u0, uint32 u1, float *out, int fetch) {
    HVX_Vector *o = (HVX_Vector *) out;
    for (uint32 c = 0; c < hs; c += 256) {
        const uint32 nv = (hs - c < 256 ? hs - c : 256) / 64;
        HVX_Vector acc[4][8];
        for (uint32 k = 0; k < 4; k++)
            for (uint32 i = 0; i < 2 * nv; i++) acc[k][i] = Q6_V_vzero();
        uint32 u = u0;
        for (; u + 4 <= u1; u += 4) {
            if (fetch && c == 0 && ((u - u0) & 31) == 0 && u + 128 < u1) {
                uint32 room = u1 - (u + 128);
                attn_l2fetch_2d(v + (size_t) (u + 128) * vs, vs * 2, hs * 2, room < 32 ? room : 32);
            }
            for (uint32 k = 0; k < 4; k++) {
                const uint16 *row = v + (size_t) (u + k) * vs + c;
                HVX_Vector p = splat_f(a[u + k]);
                for (uint32 i = 0; i < nv; i++) {
                    HVX_Vector ev, od;
                    hf_even_odd(*(const HVX_Vector *) (row + i * 64), &ev, &od);
                    acc[k][2 * i] = VADD(acc[k][2 * i], VMUL(p, ev));
                    acc[k][2 * i + 1] = VADD(acc[k][2 * i + 1], VMUL(p, od));
                }
            }
        }
        for (; u < u1; u++) {
            const uint16 *row = v + (size_t) u * vs + c;
            HVX_Vector p = splat_f(a[u]);
            for (uint32 i = 0; i < nv; i++) {
                HVX_Vector ev, od;
                hf_even_odd(*(const HVX_Vector *) (row + i * 64), &ev, &od);
                acc[0][2 * i] = VADD(acc[0][2 * i], VMUL(p, ev));
                acc[0][2 * i + 1] = VADD(acc[0][2 * i + 1], VMUL(p, od));
            }
        }
        for (uint32 i = 0; i < nv; i++) {
            HVX_Vector ev = VADD(VADD(acc[0][2 * i], acc[1][2 * i]), VADD(acc[2][2 * i], acc[3][2 * i]));
            HVX_Vector od = VADD(VADD(acc[0][2 * i + 1], acc[1][2 * i + 1]), VADD(acc[2][2 * i + 1], acc[3][2 * i + 1]));
            even_odd_to_halves(ev, od, &o[c / 32 + 2 * i], &o[c / 32 + 2 * i + 1]);
        }
    }
}

// Query head qh of K/V head kvh, for a token at `pos` seeing lo ..= pos,
// read from the cache in DDR, into out (hs floats). a: scratch of
// 64 · (pos / 64 − lo / 64 + 1) floats, on a vector.
static inline void attend_ddr(const struct attn_geo *g, uint32 kvh, uint32 lo, uint32 pos, const float *qh, float *out, float *a) {
    const uint32 hs = g->hs, j0 = lo / 64, j1 = pos / 64 + 1, base = 64 * j0;
    const uint16 *kt = g->kt + (size_t) kvh * hs * g->S, *vc = g->vc + kvh * hs;
    HVX_Vector *av = (HVX_Vector *) a;
    attn_scores(qh, hs, kt, g->S, j0, j1, 1.0f / sqrtf((float) hs), av, 1);
    float mx, sum = attn_exp(av, a, 2 * (j1 - j0), lo - base, pos + 1 - base, &mx);
    attn_values(a, vc + (size_t) base * g->kv_dim, g->kv_dim, hs, lo - base, pos + 1 - base, out, 1);
    HVX_Vector inv = splat_f(1.0f / sum), *o = (HVX_Vector *) out;
    for (uint32 i = 0; i < hs / 32; i++) o[i] = VMUL(o[i], inv);
}

// One query head over one block in VTCM: keys k (element e of position u
// at k[e · kstride + u]), values v (position u's hs halves at v + u · hs).
// Positions skip .. len − 1 are the ones this token sees; the first kpos
// keys (len rounded up to 64) are scored. Writes Σ e^(s−m)·v (unnormalised)
// into acc, and m, Σ e^(s−m) into *mx, *sum. a: scratch of kpos floats.
static inline void attn_block_head(const float *qh, uint32 hs, const uint16 *k, uint32 kstride, uint32 kpos, const uint16 *v, uint32 skip, uint32 len, float *acc,
    float *mx, float *sum, float *a) {
    HVX_Vector *av = (HVX_Vector *) a;
    attn_scores(qh, hs, k, kstride, 0, kpos / 64, 1.0f / sqrtf((float) hs), av, 0);
    *sum = attn_exp(av, a, kpos / 32, skip, len, mx);
    attn_values(a, v, hs, hs, skip, len, acc, 0);
}

// out (hs floats) from nb block partials of one query head, in block
// order: partial b's acc at p + b · stride, its (m, sum) at
// p + b · stride + ms. With M the largest m,
// out = Σ e^(m_b−M)·acc_b / Σ e^(m_b−M)·sum_b (merged one block at a time).
static inline void attn_merge(float *out, uint32 hs, const float *p, uint32 stride, uint32 ms, uint32 nb) {
    HVX_Vector *o = (HVX_Vector *) out;
    const HVX_Vector *a0 = (const HVX_Vector *) p;
    float m = p[ms], sum = p[ms + 1];
    for (uint32 i = 0; i < hs / 32; i++) o[i] = a0[i];
    for (uint32 b = 1; b < nb; b++) {
        const float *pb = p + (size_t) b * stride;
        float mb = pb[ms], lb = pb[ms + 1], m2 = fmaxf(m, mb), sa = expf(m - m2), sb = expf(mb - m2);
        const HVX_Vector *ab = (const HVX_Vector *) pb;
        HVX_Vector va = splat_f(sa), vb = splat_f(sb);
        for (uint32 i = 0; i < hs / 32; i++) o[i] = VADD(VMUL(va, o[i]), VMUL(vb, ab[i]));
        m = m2;
        sum = sa * sum + sb * lb;
    }
    HVX_Vector inv = splat_f(1.0f / sum);
    for (uint32 i = 0; i < hs / 32; i++) o[i] = VMUL(o[i], inv);
}

#endif
