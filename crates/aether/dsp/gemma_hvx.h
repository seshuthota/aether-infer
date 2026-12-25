// Gemma 4's element-wise steps on HVX (plans/gemma4-close.md, C3), as
// inline functions: included by model.c and by dsp/sim/gemma_ew.c, which
// runs them on the PC with the SDK's hexagon-sim against the numpy
// goldens of tools/gen_kernels.py (sim_gemma_elementwise_matches_numpy in
// src/kernels/hexagon.rs). Lengths are whole vectors (32 floats) unless
// a function says otherwise; pointers to vectors are 128-byte aligned.
#ifndef AETHER_GEMMA_HVX_H
#define AETHER_GEMMA_HVX_H

#include <math.h>

#include "vmath_hvx.h"

#define NV(n) (((n) + 31) / 32)

// GELU (tanh approximation) of g, times u: 0.5 g (1 + tanh z) u with
// z = √(2/π) (g + 0.044715 g³). 0.5 (1 + tanh z) = σ(2z) = 1 / (1 + e^-2z),
// the identity the CPU's NEON kernel uses, here on vexp and vrecip. The
// denominator is at least 1 and, with vexp's clamp at 80, below 1e35,
// which vrecip covers.
static inline HVX_Vector gelu_mul(HVX_Vector g, HVX_Vector u) {
    HVX_Vector g3 = VMUL(VMUL(g, g), g);
    HVX_Vector z2 = VMUL(splat_f(2.0f * 0.7978845608f), VADD(g, VMUL(splat_f(0.044715f), g3)));
    HVX_Vector s = vrecip(VADD(splat_f(1.0f), vexp(Q6_Vsf_vfneg_Vsf(z2))));
    return VMUL(VMUL(g, s), u);
}

// SiLU (swish) of g, times u, for LFM3's FFN: g / (1 + e^-g) · u.
static inline HVX_Vector silu_mul(HVX_Vector g, HVX_Vector u) {
    return VMUL(VMUL(g, vrecip(VADD(splat_f(1.0f), vexp(Q6_Vsf_vfneg_Vsf(g))))), u);
}

// g[i] = silu(g[i]) u[i] for n floats.
static inline void silu_rows(float *g, const float *u, uint32 n) {
    HVX_Vector *gv = (HVX_Vector *) g;
    const HVX_Vector *uv = (const HVX_Vector *) u;
    for (uint32 i = 0; i < NV(n); i++) gv[i] = silu_mul(gv[i], uv[i]);
}

// g[i] = gelu(g[i]) u[i] for n floats.
static inline void gelu_rows(float *g, const float *u, uint32 n) {
    HVX_Vector *gv = (HVX_Vector *) g;
    const HVX_Vector *uv = (const HVX_Vector *) u;
    for (uint32 i = 0; i < NV(n); i++) gv[i] = gelu_mul(gv[i], uv[i]);
}

// cap · tanh(x / cap). On |y| (y = x / cap): tanh |y| = (1 − e) / (1 + e)
// with e = e^-2|y| in (0, 1], so the reciprocal's argument stays in
// [1, 2] and nothing overflows; then x's sign goes back on.
static inline HVX_Vector softcap_v(HVX_Vector x, float cap) {
    HVX_Vector sign = Q6_V_vand_VV(x, Q6_V_vsplat_R(0x80000000));
    HVX_Vector a = Q6_V_vand_VV(VMUL(x, splat_f(1.0f / cap)), Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector e = vexp(VMUL(a, splat_f(-2.0f)));
    HVX_Vector t = VMUL(VSUB(splat_f(1.0f), e), vrecip(VADD(splat_f(1.0f), e)));
    return Q6_V_vor_VV(VMUL(t, splat_f(cap)), sign);
}

static inline void softcap_rows(float *x, uint32 n, float cap) {
    HVX_Vector *v = (HVX_Vector *) x;
    for (uint32 i = 0; i < NV(n); i++) v[i] = softcap_v(v[i], cap);
}

// 1 / √(mean(x²) + eps) over n floats (the padding adds zeros).
static inline float rms_inv(const float *x, uint32 n, float eps) {
    const HVX_Vector *v = (const HVX_Vector *) x;
    HVX_Vector acc = Q6_V_vzero();
    for (uint32 i = 0; i < NV(n); i++) acc = VADD(acc, VMUL(v[i], v[i]));
    return 1.0f / sqrtf(vsum(acc) / n + eps);
}

// o = x / rms(x), times w where w is not NULL (o may be x).
static inline void rmsnorm_hvx(float *o, const float *x, const float *w, uint32 n, float eps) {
    HVX_Vector inv = splat_f(rms_inv(x, n, eps));
    const HVX_Vector *xv = (const HVX_Vector *) x, *wv = (const HVX_Vector *) w;
    HVX_Vector *ov = (HVX_Vector *) o;
    for (uint32 i = 0; i < NV(n); i++) ov[i] = w ? VMUL(wv[i], VMUL(xv[i], inv)) : VMUL(xv[i], inv);
}

// One head of q, k or v after its product (hs floats), in
// place: RMSNorm with gain w (none when NULL: v), then RoPE on its first
// `pairs` pairs (i, i + hs / 2) by rot (sin, cos per pair), then × scale
// (q's √hs, for Gemma's attention scale of 1; else 1). pairs 0: no RoPE.
static inline void head_norm_rope(float *x, const float *w, uint32 hs, uint32 pairs, const float *rot, float scale, float eps) {
    rmsnorm_hvx(x, x, w, hs, eps);
    uint32 half = hs / 2;
    for (uint32 i = 0; i < pairs; i++) {
        float s = rot[2 * i], c = rot[2 * i + 1], a = x[i], b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
    if (scale != 1.0f) {
        HVX_Vector sv = splat_f(scale), *v = (HVX_Vector *) x;
        for (uint32 i = 0; i < NV(hs); i++) v[i] = VMUL(v[i], sv);
    }
}

// x = (x + w ⊙ rmsnorm(t)) · scale over n floats: Gemma's post-norm and
// residual add (scale is the per-layer output scale after the PLE block,
// else 1).
static inline void norm_add(float *x, const float *t, const float *w, uint32 n, float scale, float eps) {
    HVX_Vector inv = splat_f(rms_inv(t, n, eps)), sv = splat_f(scale);
    HVX_Vector *xv = (HVX_Vector *) x;
    const HVX_Vector *tv = (const HVX_Vector *) t, *wv = (const HVX_Vector *) w;
    for (uint32 i = 0; i < NV(n); i++) xv[i] = VMUL(VADD(xv[i], VMUL(wv[i], VMUL(tv[i], inv))), sv);
}

// Vectors v0 .. v1 of o = x / rms(x), times w: one thread's share of
// rmsnorm_hvx (every thread sums all of x, so none waits for another).
static inline void rmsnorm_part(float *o, const float *x, const float *w, uint32 n, float eps, uint32 v0, uint32 v1) {
    HVX_Vector inv = splat_f(rms_inv(x, n, eps));
    const HVX_Vector *xv = (const HVX_Vector *) x, *wv = (const HVX_Vector *) w;
    HVX_Vector *ov = (HVX_Vector *) o;
    for (uint32 i = v0; i < v1; i++) ov[i] = VMUL(wv[i], VMUL(xv[i], inv));
}

// One thread's share, vectors v0 .. v1, of norm_add into xn, and of the
// rmsnorm_hvx of its result, with gain g, into o (NULL: none). The second
// norm needs the sum over all of the new x: every thread computes all of
// it and writes only its own, so xn may be x only where o is NULL (the
// others still read the old one).
static inline void norm_add_part(float *xn, float *o, const float *x, const float *t, const float *w, const float *g, uint32 n, float scale, float eps, uint32 v0, uint32 v1) {
    HVX_Vector inv = splat_f(rms_inv(t, n, eps)), sv = splat_f(scale), acc = Q6_V_vzero();
    HVX_Vector *nv = (HVX_Vector *) xn, *ov = (HVX_Vector *) o;
    const HVX_Vector *xv = (const HVX_Vector *) x, *tv = (const HVX_Vector *) t, *wv = (const HVX_Vector *) w, *gv = (const HVX_Vector *) g;
    for (uint32 i = o ? 0 : v0; i < (o ? NV(n) : v1); i++) {
        HVX_Vector v = VMUL(VADD(xv[i], VMUL(wv[i], VMUL(tv[i], inv))), sv);
        if (i >= v0 && i < v1) nv[i] = v;
        acc = VADD(acc, VMUL(v, v));
    }
    if (!o) return;
    inv = splat_f(1.0f / sqrtf(vsum(acc) / n + eps));
    for (uint32 i = v0; i < v1; i++) ov[i] = VMUL(gv[i], VMUL(nv[i], inv));
}

// One layer's slice of Gemma 4's per-layer inputs (n = ple_dim floats):
// o = (g ⊙ rmsnorm(p · cs) + t · √n) / √2, with p the projection's output,
// cs = 1/√dim, t the token's table row and g the shared gain (the CPU's
// ple_finish, src/model/transformer.rs).
static inline void ple_finish_hvx(float *o, const float *p, const float *t, const float *g, uint32 n, float cs, float eps) {
    const HVX_Vector *pv = (const HVX_Vector *) p, *tv = (const HVX_Vector *) t, *gv = (const HVX_Vector *) g;
    HVX_Vector *ov = (HVX_Vector *) o, c = splat_f(cs), acc = Q6_V_vzero();
    for (uint32 i = 0; i < NV(n); i++) {
        HVX_Vector v = VMUL(pv[i], c);
        acc = VADD(acc, VMUL(v, v));
    }
    const float r = 0.70710678118654752f;
    HVX_Vector inv = splat_f(cs * r / sqrtf(vsum(acc) / n + eps)), s = splat_f(sqrtf((float) n) * r);
    for (uint32 i = 0; i < NV(n); i++) ov[i] = VADD(VMUL(gv[i], VMUL(pv[i], inv)), VMUL(tv[i], s));
}

#endif

// One vector group of LFM3's short convolution over n tokens: `u` holds
// the in_proj rows B, C, x per token (`3 · dim`), `taps` is transposed to
// [tap][channel], `state` is the same channel group's six rows. `zero`
// clears the state first (a pass starting at position 0). The pass starts
// from the six rows at `from` (`state`, or rows of `hist`), and leaves the
// state after its last token in `state`. `hist`, if not NULL, gets the six
// rows it started from and every token's new row after them, so the state
// after k of its tokens is hist's rows k .. k + 5.
static inline void short_conv_range(const float *u, const float *taps, float *state, const float *from, float *hist, uint32 dim, uint32 width, uint32 n, float *out,
    uint32 g0, uint32 g1, int zero) {
    for (uint32 g = g0; g < g1; g++) {
        HVX_Vector s[6];
        for (uint32 k = 0; k < 6; k++) s[k] = zero ? Q6_V_vzero() : *(const HVX_Vector *) (from + k * dim + 32 * g);
        // All six are read: `from` may be rows of `hist`.
        if (hist)
            for (uint32 k = 0; k < 6; k++) *(HVX_Vector *) (hist + k * dim + 32 * g) = s[k];
        for (uint32 i = 0; i < n; i++) {
            const float *row = u + (size_t) i * 3 * dim + 32 * g;
            HVX_Vector b = *(const HVX_Vector *) row, c = *(const HVX_Vector *) (row + dim), x = *(const HVX_Vector *) (row + 2 * dim);
            HVX_Vector ut = VMUL(b, x), y = Q6_V_vzero();
            for (uint32 k = 0; k + 1 < width; k++) y = VADD(y, VMUL(s[k], *(const HVX_Vector *) (taps + k * dim + 32 * g)));
            y = VADD(y, VMUL(ut, *(const HVX_Vector *) (taps + (width - 1) * dim + 32 * g)));
            for (uint32 k = 0; k < 5; k++) s[k] = s[k + 1];
            s[5] = ut;
            if (hist) *(HVX_Vector *) (hist + (size_t) (6 + i) * dim + 32 * g) = ut;
            *(HVX_Vector *) (out + (size_t) i * dim + 32 * g) = VMUL(c, y);
        }
        for (uint32 k = 0; k < 6; k++) *(HVX_Vector *) (state + k * dim + 32 * g) = s[k];
    }
}

// LFM3's output gate on one token: head h times sigmoid(gate[h]).
static inline void gate_heads_hvx(float *att, const float *g, uint32 heads, uint32 hs) {
    for (uint32 h = 0; h < heads; h++) {
        HVX_Vector s = splat_f(1.0f / (1.0f + expf(-g[h])));
        for (uint32 v = 0; v < hs / 32; v++) {
            HVX_Vector *p = (HVX_Vector *) (att + h * hs + 32 * v);
            *p = VMUL(*p, s);
        }
    }
}

// The k largest of n floats (whole vectors), best first, the first of
// equals first. Not inlined: the threads' stacks are small.
static void __attribute__((noinline, unused)) top_hvx(const float *v, uint32 n, uint32 k, uint32 *at, float *val) {
    for (uint32 i = 0; i < k; i++) at[i] = i, val[i] = -INFINITY;
    for (uint32 b = 0; b < n; b += 512) {
        const uint32 e = b + 512 < n ? b + 512 : n;
        const HVX_Vector *vv = (const HVX_Vector *) (v + b);
        HVX_Vector m = vv[0];
        for (uint32 j = 1; j < (e - b) / 32; j++) m = Q6_Vsf_vfmax_VsfVsf(m, vv[j]);
        if (!(vmax_lanes(m) > val[k - 1])) continue;
        for (uint32 i = b; i < e; i++) {
            const float x = v[i];
            if (!(x > val[k - 1])) continue;
            uint32 j = k - 1;
            for (; j > 0 && val[j - 1] < x; j--) val[j] = val[j - 1], at[j] = at[j - 1];
            val[j] = x, at[j] = i;
        }
    }
}
