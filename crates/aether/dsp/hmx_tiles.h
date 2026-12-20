// Dequantize one 32-row group into HMX weight tiles. The tile layout is
// hmx.c's: 16 HVX vectors, vector i holds inputs 2i and 2i+1, and lane n
// is output row n (one fp16 pair). Every format uses the same layout, so
// the matrix unit does not care which quantizer the weights came from.
//
// The bytes are our repacked groups (dsp/qx_hvx.h). Q4_0's path is the
// one hmx.c used to inline: nibbles, subtract 8, times the row's scale.
// Q5_0 adds the fifth bit and subtracts 16. Q8_0 subtracts 128 from the
// stored byte. Q4_K's nibbles are the code q itself, and the tile holds
// q·(d·scale) − (dmin·min). Q6_K's bytes are the signed code q−32, times d·scale of
// inputs 0..15 or 16..31.
#ifndef AETHER_HMX_TILES_H
#define AETHER_HMX_TILES_H

#include "qx_hvx.h"

// f32 vectors a (the even input of a pair) and b (the odd one) as one
// fp16 vector. A scale used for both inputs of a lane passes the same
// vector twice.
static inline HVX_Vector to_f16_pairs(HVX_Vector a, HVX_Vector b) {
    HVX_Vector z = Q6_V_vzero();
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(b, z), Q6_Vqf32_vadd_VsfVsf(a, z)));
}

// The two halfwords of each lane (low input, high input) times the row's
// f32 scale, minus `offset` when `has_offset` is set, then rounded to
// fp16. Doing the multiply in f32 matters for Q4_K: the scale and the
// offset are large and nearly cancel, and an f16 multiply flushes the
// difference to zero.
static inline HVX_Vector pair_f32(HVX_Vector p, HVX_Vector scale, HVX_Vector offset, int has_offset) {
    HVX_Vector lo = Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(p, 16), 16));
    HVX_Vector hi = Q6_Vsf_equals_Vw(Q6_Vw_vasr_VwR(p, 16));
    lo = Q6_Vsf_vmpy_VsfVsf(lo, scale);
    hi = Q6_Vsf_vmpy_VsfVsf(hi, scale);
    if (has_offset) {
        lo = Q6_Vsf_vsub_VsfVsf(lo, offset);
        hi = Q6_Vsf_vsub_VsfVsf(hi, offset);
    }
    return to_f16_pairs(lo, hi);
}

// A slot's four bytes per lane as two vectors of halfwords: bytes 0, 1
// (inputs 4k and 4k+1 of slot k) and bytes 2, 3. `extend` sign-extends
// each byte, for Q6_K's int8 codes.
static inline void halves(HVX_Vector q, int extend, HVX_Vector *p01, HVX_Vector *p23) {
    const HVX_Vector b0 = Q6_V_vsplat_R(0xff), b1 = Q6_V_vsplat_R(0xff0000);
    *p01 = Q6_V_vor_VV(Q6_V_vand_VV(q, b0), Q6_V_vand_VV(Q6_Vw_vasl_VwR(q, 8), b1));
    *p23 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(q, 16), b0), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(q, 8), b1));
    if (extend) {
        *p01 = Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(*p01, 8), 8);
        *p23 = Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(*p23, 8), 8);
    }
}

// A slot into its two tile vectors: (byte - bias) · scale in fp16, `bias`
// being 8, 16 or 128.
static inline void tile_pair(HVX_Vector q, HVX_Vector scale, int bias, HVX_Vector *t0, HVX_Vector *t1) {
    HVX_Vector p01, p23, off = Q6_Vh_vsplat_R(bias);
    halves(q, 0, &p01, &p23);
    *t0 = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_Vh_vsub_VhVh(p01, off)), scale);
    *t1 = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_Vh_vsub_VhVh(p23, off)), scale);
}

// The low or the high halves of each lane's fp16 pair, in both halves.
static inline HVX_Vector both_halves(HVX_Vector h, int high) {
    HVX_Vector lo = Q6_V_vand_VV(h, Q6_V_vsplat_R(0xffff)), hi = Q6_Vuw_vlsr_VuwR(h, 16);
    return high ? Q6_V_vor_VV(hi, Q6_Vw_vasl_VwR(hi, 16)) : Q6_V_vor_VV(lo, Q6_Vw_vasl_VwR(lo, 16));
}

// A group (w: its chunks of pieces, qx_hvx.h) of nb pieces into nb tiles.
static inline void hmx_weight_tiles(HVX_Vector *t, const HVX_Vector *w, uint32 nb, uint32 fmt) {
    const uint32 span = chunk_pieces(fmt);
    for (uint32 c = 0; c < nb; c += span) {
        const uint32 m = nb - c < span ? nb - c : span;
        const struct chunk_d d = chunk_scales(fmt, w, m);
        for (uint32 j = 0; j < m; j++, t += 16) {
            HVX_Vector q[8], s0, s1;
            piece_slots(fmt, piece_quants(fmt, w, j), q);
            if (!is_k(fmt)) {
                // The fp16 scale as the file has it.
                s0 = both_halves(w[m * quant_vectors(fmt)], j);
                const int bias = fmt == F_Q4_0 ? 8 : fmt == F_Q5_0 ? 16 : 128;
                for (int k = 0; k < 8; k++) tile_pair(q[k], s0, bias, &t[2 * k], &t[2 * k + 1]);
                continue;
            }
            piece_scales(fmt, w, d, j, &s0, &s1);
            for (int k = 0; k < 8; k++) {
                HVX_Vector p01, p23;
                halves(q[k], fmt == F_Q6_K, &p01, &p23);
                // Q6_K: values 0..15 (slots 0..3) and 16..31 have their own.
                HVX_Vector s = fmt == F_Q6_K && k >= 4 ? s1 : s0;
                t[2 * k] = pair_f32(p01, s, s1, fmt == F_Q4_K);
                t[2 * k + 1] = pair_f32(p23, s, s1, fmt == F_Q4_K);
            }
        }
        w += chunk_vectors(fmt, m);
    }
}

#endif
