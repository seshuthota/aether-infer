// A prompt's attention on HMX (plans/gemma4-perf-unlock.md, D3): the
// scores S = Q Kᵀ of up to HA_ROWS query rows against every position they
// see, a masked softmax on HVX, then O = P V, for one K/V head of
// gemma_attn.h's f16 cache. Inline functions, so dsp/gemma.c and the
// simulator program dsp/sim/hmx_attn.c run the same code.
//
// Both products are hmx.c's (read its tile layouts first): an output tile
// has an activation tile's layout, so HMX writes S into VTCM as the tiles
// the softmax turns into P in place and the second product streams. The
// weights are the cache itself, its f16 rows interleaved in pairs:
// - Kᵀ (element e in, position out): the keys are stored transposed, so a
//   vector of element e's and one of e + 1's, shuffled, are two tiles'
//   vectors (64 positions);
// - V (position in, element out): likewise two positions' value rows.
//
// S is in fp16, softmax's numerator e^(s − max) ≤ 1 too; a row whose sum
// is large is scaled by a power of two so that O stays in fp16's range,
// and the exact 1/Σ multiplies O on its way out in f32.
#ifndef AETHER_HMX_ATTN_H
#define AETHER_HMX_ATTN_H

#include "gemma_attn.h"
#include "hmx_hexagon_protos.h"
#include "hmx_tiles.h"

// Query rows (token, head) a call takes.
#define HA_ROWS 256
#define HA_TILE 2048u
#define HA_DEEP 32u
// VTCM, as hmx.c: the activations (Q, then S / P) in the first 4 MB bank,
// the weights' two buffers in the second, then one output tile.
#define HA_S_AT (256u << 10)
#define HA_S_MAX ((4u << 20) - HA_S_AT)
#define HA_W_AT (4u << 20)
#define HA_W_BUF (1536u << 10)
#define HA_OUT_AT (7u << 20)

struct hattn {
    const uint16 *kt;  // this K/V head's keys: element e of position p at kt[e · S + p]
    const uint16 *vc;  // its values: position p's row at vc + p · kv_dim
    uint32 hs, kv_dim, S;
    const float *q;  // token i's query head h at q + i · q_stride + h · hs
    float *out;      // and its output at out + i · out_stride + h · hs
    uint32 q_stride, out_stride;
    uint32 g, n, pos, window;  // query heads, tokens (g · n ≤ HA_ROWS), the first token's position
    char *vtcm;
    float *rs;  // HA_ROWS floats: each row's last factor
    void (*wait)(void *);  // the threads' barrier (not called with one)
    void *bar;
};

static inline uint32 ha_first(const struct hattn *p) { return window_lo(p->pos, p->window) & ~63u; }
// Positions scored, whole vectors of 64.
static inline uint32 ha_len(const struct hattn *p) { return ((p->pos + p->n + 63u) & ~63u) - ha_first(p); }

// Whether a call of `rows` query rows over `len` positions fits VTCM.
static inline int hattn_fits(uint32 rows, uint32 len, uint32 hs) {
    return rows <= HA_ROWS && hs <= 512 && ((rows + 31u) & ~31u) * len * 2u <= HA_S_MAX && len * 128u <= HA_W_BUF;
}

// Query row r (or NULL past the last).
static inline const float *ha_query(const struct hattn *p, uint32 r) {
    return r < p->g * p->n ? p->q + (size_t) (r / p->g) * p->q_stride + (r % p->g) * p->hs : NULL;
}

// Row pairs a0 .. a1 of Q / √hs into activation tiles.
static inline void ha_pack_q(const struct hattn *p, uint32 a0, uint32 a1) {
    const uint32 nb = p->hs / 32;
    HVX_Vector *a = (HVX_Vector *) p->vtcm, s = splat_f(1.0f / sqrtf((float) p->hs)), z = Q6_V_vzero();
    for (uint32 k = a0; k < a1; k++) {
        const HVX_Vector *x = (const HVX_Vector *) ha_query(p, 2 * k), *y = (const HVX_Vector *) ha_query(p, 2 * k + 1);
        for (uint32 b = 0; b < nb; b++) a[((k / 16) * nb + b) * 16 + k % 16] = to_f16_pairs(x ? VMUL(x[b], s) : z, y ? VMUL(y[b], s) : z);
    }
}

// Tile b of unit u's two tile columns: lo (outputs 64u .. + 31) and hi.
// Keys: u the 64 positions from ha_first + 64u, b the elements 32b ..;
// values: u the elements 64u .., b the 32 positions from ha_first + 32b
// (zeros past the last token's, where the cache may end).
static inline void ha_weight_tile(const struct hattn *p, int values, uint32 u, uint32 b, HVX_Vector *lo, HVX_Vector *hi) {
    const uint32 p0 = ha_first(p), end = p->pos + p->n, stride = values ? p->kv_dim : p->S;
    const uint16 *src = values ? p->vc + (size_t) (p0 + 32 * b) * stride + 64 * u : p->kt + (size_t) (32 * b) * stride + p0 + 64 * u;
    for (uint32 i = 0; i < 16; i++) {
        HVX_Vector x = Q6_V_vzero(), y = x;
        if (!values || p0 + 32 * b + 2 * i < end) x = *(const HVX_Vector *) (src + (size_t) (2 * i) * stride);
        if (!values || p0 + 32 * b + 2 * i + 1 < end) y = *(const HVX_Vector *) (src + (size_t) (2 * i + 1) * stride);
        HVX_VectorPair w = Q6_W_vshuff_VVR(y, x, -2);
        lo[i] = Q6_V_lo_W(w), hi[i] = Q6_V_hi_W(w);
    }
}

// One output tile: row tile at `a` times column tile at `w`, nb deep.
static inline void ha_tile(const HVX_Vector *a, const HVX_Vector *w, uint32 nb, HVX_Vector *o) {
    Q6_mxclracc_hf();
    for (uint32 k = 0; k < nb; k += HA_DEEP) {
        uint32 lim = (nb - k < HA_DEEP ? nb - k : HA_DEEP) * HA_TILE - 1;
        asm volatile("{ activation.hf = mxmem(%0, %1):deep\n weight.hf = mxmem(%2, %3) }" : : "r"(a + (size_t) k * 16), "r"(lim), "r"(w + (size_t) k * 16), "r"(lim) : "memory");
    }
    asm volatile("mxmem(%0, %1):after.hf = acc" : : "r"(o), "r"(0) : "memory");
}

// HMX on units u0 .. u1, whose tiles are at wt: S's tiles in VTCM, or
// (values) O's, out as f32 times each row's factor.
static inline void ha_gemm(const struct hattn *p, int values, const HVX_Vector *wt, uint32 u0, uint32 u1) {
    const uint32 rows = p->g * p->n, nt = ha_len(p) / 32, nb = values ? nt : p->hs / 32;
    HVX_Vector *s = (HVX_Vector *) (p->vtcm + HA_S_AT), *o = (HVX_Vector *) (p->vtcm + HA_OUT_AT);
    const HVX_Vector *a = values ? s : (const HVX_Vector *) p->vtcm;
    for (uint32 c = 2 * u0; c < 2 * u1; c++, wt += (size_t) nb * 16)
        for (uint32 r = 0; r < (rows + 31) / 32; r++) {
            if (!values) {
                ha_tile(a + (size_t) r * nb * 16, wt, nb, s + ((size_t) r * nt + c) * 16);
                continue;
            }
            ha_tile(a + (size_t) r * nb * 16, wt, nb, o);
            for (uint32 i = 0; i < 16; i++) {
                HVX_Vector v[2];
                hf_even_odd(o[i], &v[0], &v[1]);
                for (uint32 e = 0; e < 2 && 32 * r + 2 * i + e < rows; e++) {
                    uint32 row = 32 * r + 2 * i + e;
                    float *dst = p->out + (size_t) (row / p->g) * p->out_stride + (row % p->g) * p->hs + 32 * c;
                    *(HVX_Vector *) dst = VMUL(v[e], splat_f(p->rs[row]));
                }
            }
        }
}

// One product's pipeline over chunks of units, as hmx_rows: in step s the
// workers (threads 1 ..) make chunk s's weight tiles while thread 0 runs
// HMX on chunk s − 1. Every thread enters; all are done when it returns.
static inline void ha_product(const struct hattn *p, int values, uint32 t, uint32 T) {
    const uint32 len = ha_len(p), units = values ? p->hs / 64 : len / 64, nb = values ? len / 32 : p->hs / 32;
    const uint32 workers = T > 1 ? T - 1 : 1, wk = T > 1 ? t - 1 : 0, stride = (values ? p->kv_dim : p->S) * 2;
    uint32 chunk = HA_W_BUF / (2 * nb * HA_TILE);
    if (chunk > (units + 3) / 4) chunk = (units + 3) / 4;
    const uint32 chunks = (units + chunk - 1) / chunk;
    for (uint32 s = 0; s <= chunks; s++) {
        if ((T == 1 || t > 0) && s < chunks) {
            // Items: tile b of unit u, units in order.
            const uint32 u0 = s * chunk, nu = units - u0 < chunk ? units - u0 : chunk, items = nu * nb;
            HVX_Vector *wt = (HVX_Vector *) (p->vtcm + HA_W_AT + (s % 2) * HA_W_BUF);
            const uint32 k1 = items * (wk + 1) / workers;
            for (uint32 k = items * wk / workers; k < k1; k++) {
                uint32 u = k / nb, b = k % nb;
                // The rows four tiles ahead into L2 (within the cache).
                if (b + 4 < nb && k + 4 < k1 && (!values || ha_first(p) + 32 * (b + 5) <= p->pos + p->n)) {
                    const uint16 *a = values ? p->vc + (size_t) (ha_first(p) + 32 * (b + 4)) * p->kv_dim + 64 * (u0 + u) : p->kt + (size_t) (32 * (b + 4)) * p->S + ha_first(p) + 64 * (u0 + u);
                    attn_l2fetch_2d(a, stride, 128, 32);
                }
                HVX_Vector *lo = wt + ((size_t) (2 * u) * nb + b) * 16;
                ha_weight_tile(p, values, u0 + u, b, lo, lo + (size_t) nb * 16);
            }
        }
        if (t == 0 && s > 0) {
            uint32 u0 = (s - 1) * chunk, u1 = u0 + chunk < units ? u0 + chunk : units;
            ha_gemm(p, values, (const HVX_Vector *) (p->vtcm + HA_W_AT + ((s - 1) % 2) * HA_W_BUF), u0, u1);
        }
        if (T > 1) p->wait(p->bar);
    }
}

// v where lane + base is in u0 .. u1 − 1, else `other`.
static inline HVX_Vector ha_mask(HVX_Vector v, HVX_Vector other, uint32 base, uint32 u0, uint32 u1) {
    if (u0 <= base && u1 >= base + 32) return v;
    if (u1 <= base || u0 >= base + 32) return other;
    uint32 a = u0 > base ? u0 - base : 0, z = u1 < base + 32 ? u1 - base : 32;
    // vsetq2: 128 bytes are all of them; vsetq: 0 are none.
    v = Q6_V_vmux_QVV(Q6_Q_vsetq2_R(4 * z), v, other);
    return Q6_V_vmux_QVV(Q6_Q_vsetq_R(4 * a), other, v);
}

// Row pair k of S into P in place: each row's softmax over the positions
// its token sees, up to a factor left in rs.
static inline void ha_softmax(const struct hattn *p, uint32 k) {
    const uint32 nt = ha_len(p) / 32, p0 = ha_first(p), rows = p->g * p->n;
    HVX_Vector *s = (HVX_Vector *) (p->vtcm + HA_S_AT) + (size_t) (k / 16) * nt * 16 + k % 16;
    const HVX_Vector inf = splat_f(-INFINITY), zero = Q6_V_vzero();
    uint32 u0[2] = {0, 0}, u1[2] = {0, 0};
    for (uint32 e = 0; e < 2; e++)
        if (2 * k + e < rows) {
            uint32 at = p->pos + (2 * k + e) / p->g;
            u0[e] = window_lo(at, p->window) - p0, u1[e] = at + 1 - p0;
        }
    HVX_Vector m[2] = {inf, inf}, sum[2] = {zero, zero}, v[2];
    for (uint32 b = 0; b < nt; b++) {
        hf_even_odd(s[(size_t) b * 16], &v[0], &v[1]);
        for (uint32 e = 0; e < 2; e++) m[e] = Q6_Vsf_vfmax_VsfVsf(m[e], ha_mask(v[e], inf, 32 * b, u0[e], u1[e]));
    }
    for (uint32 e = 0; e < 2; e++) m[e] = splat_f(u1[e] ? vmax_lanes(m[e]) : 0.0f);
    for (uint32 b = 0; b < nt; b++) {
        hf_even_odd(s[(size_t) b * 16], &v[0], &v[1]);
        for (uint32 e = 0; e < 2; e++) {
            v[e] = ha_mask(vexp(VSUB(v[e], m[e])), zero, 32 * b, u0[e], u1[e]);
            sum[e] = VADD(sum[e], v[e]);
        }
        s[(size_t) b * 16] = Q6_Vhf_vcvt_VsfVsf(v[0], v[1]);
    }
    // 2^-j per row once its sum passes 64: an exponent step of fp16.
    uint32 f[2] = {0x3c00, 0x3c00};
    for (uint32 e = 0; e < 2 && 2 * k + e < rows; e++) {
        float t = vsum(sum[e]), c = 1.0f;
        while (t * c > 64.0f) c *= 0.5f, f[e] -= 0x400;
        p->rs[2 * k + e] = 1.0f / (t * c);
    }
    if (f[0] != 0x3c00 || f[1] != 0x3c00) {
        HVX_Vector fv = Q6_V_vsplat_R(f[1] << 16 | f[0]);
        for (uint32 b = 0; b < nt; b++) s[(size_t) b * 16] = Q6_Vhf_vmpy_VhfVhf(s[(size_t) b * 16], fv);
    }
}

// The whole of it on thread t of T, HMX held by thread 0 with output
// scales of 1 (hmx_begin). Every thread enters; all are done on return.
static inline void hattn_run(const struct hattn *p, uint32 t, uint32 T) {
    const uint32 pairs = (p->g * p->n + 31) / 32 * 16;
    ha_pack_q(p, pairs * t / T, pairs * (t + 1) / T);
    ha_product(p, 0, t, T);
    for (uint32 k = pairs * t / T; k < pairs * (t + 1) / T; k++) ha_softmax(p, k);
    if (T > 1) p->wait(p->bar);
    ha_product(p, 1, t, T);
}

#endif
