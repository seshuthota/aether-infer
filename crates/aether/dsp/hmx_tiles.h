// Dequantize one 32-row group into HMX weight tiles. The tile layout is
// hmx.c's: 16 HVX vectors, vector i holds inputs 2i and 2i+1, and lane n
// is output row n (one fp16 pair). Every format uses the same layout, so
// the matrix unit does not care which quantizer the weights came from.
//
// The bytes are our repacked groups (dsp/qx_hvx.h). Q4_0's path is
// a table lookup from the nibble to fp16 (nibble - 8), times the row's scale.
// Q5_0 adds the fifth bit and subtracts 16. Q8_0 subtracts 128 from the
// stored byte. Q4_K's nibbles are the code q itself, and the f32 vectors
// are already d·scale and dmin·min, so the tile holds q·(d·scale) −
// (dmin·min). Q6_K's bytes are the signed code q−32, times d·scale of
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

// One quant vector's four bytes per lane into the two tile vectors of
// that slot: bytes 0, 1 are inputs 4k and 4k+1, bytes 2, 3 are 4k+2 and
// 4k+3. `bias` is subtracted before the f16 scale (8, 16, 128 or 0).
// `extend` sign-extends each byte, for Q6_K's int8 codes.
static inline void tile_pair(HVX_Vector q, HVX_Vector scale, int bias, int extend, HVX_Vector *t0, HVX_Vector *t1) {
    const HVX_Vector b0 = Q6_V_vsplat_R(0xff), b1 = Q6_V_vsplat_R(0xff0000);
    HVX_Vector p01 = Q6_V_vor_VV(Q6_V_vand_VV(q, b0), Q6_V_vand_VV(Q6_Vw_vasl_VwR(q, 8), b1));
    HVX_Vector p23 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(q, 16), b0), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(q, 8), b1));
    if (extend) {
        p01 = Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(p01, 8), 8);
        p23 = Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(p23, 8), 8);
    }
    HVX_Vector off = Q6_Vh_vsplat_R(bias);
    *t0 = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_Vh_vsub_VhVh(p01, off)), scale);
    *t1 = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_Vh_vsub_VhVh(p23, off)), scale);
}

// The fp16 values of nibble - 8 for vlut16's table 0: entry i in the even
// halfword of word i (both halfwords, and both halves of the vector, here).
static inline HVX_Vector nibble_lut(void) {
    static const uint16 f[16] = {0xc800, 0xc700, 0xc600, 0xc500, 0xc400, 0xc200, 0xc000, 0xbc00, 0, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700};
    uint32 w[32] __attribute__((aligned(128)));
    for (int i = 0; i < 32; i++) w[i] = (uint32) f[i % 16] << 16 | f[i % 16];
    return *(HVX_Vector *) w;
}

// The two tile vectors of the slot whose nibbles are the low four bits of
// q's bytes (the lookup ignores the others). Even bytes land in the pair's
// low vector, odd ones in the high; vshuffoe pairs bytes 0, 1 and 2, 3.
static inline void lut_pair(HVX_Vector q, HVX_Vector lut, HVX_Vector scale, HVX_Vector *t) {
    HVX_VectorPair v = Q6_Wh_vlut16_VbVhR_nomatch(q, lut, 0);
    v = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(v), Q6_V_lo_W(v));
    t[0] = Q6_Vhf_vmpy_VhfVhf(Q6_V_lo_W(v), scale);
    t[1] = Q6_Vhf_vmpy_VhfVhf(Q6_V_hi_W(v), scale);
}

// The same for a slot of int8 values. The conversion puts bytes 0, 1 of
// every lane in the pair's low vector and bytes 2, 3 in the high one.
static inline void byte_pair(HVX_Vector q, HVX_Vector scale, HVX_Vector *t) {
    HVX_VectorPair v = Q6_Whf_vcvt_Vb(q);
    t[0] = Q6_Vhf_vmpy_VhfVhf(Q6_V_lo_W(v), scale);
    t[1] = Q6_Vhf_vmpy_VhfVhf(Q6_V_hi_W(v), scale);
}

// Group g's nb blocks, `piece_vectors(fmt)` vectors each, into nb tiles.
static inline void hmx_weight_tiles(HVX_Vector *t, const HVX_Vector *w, uint32 nb, uint32 fmt) {
    const HVX_Vector nib = Q6_Vb_vsplat_R(0x0f), lut = nibble_lut();
    for (uint32 b = 0; b < nb; b++, t += 16) {
        if (fmt == F_Q8_0) {
            HVX_Vector s = to_f16_pairs(w[8], w[8]);
            const HVX_Vector sign = Q6_Vb_vsplat_R(0x80);  // - 128, as int8
            for (int k = 0; k < 8; k++) byte_pair(Q6_V_vxor_VV(w[k], sign), s, &t[2 * k]);
            w += 9;
        } else if (fmt == F_Q6_K) {
            // The bytes are the signed codes q − 32. The product is made in
            // f32 and rounded once: with the scale rounded to fp16 first
            // (byte_pair) it was up to 1e-3 off, and LFM3 Q4_K_M's logits
            // left the CPU's by more than api.rs's DSP-to-CPU test allows.
            const HVX_Vector b0 = Q6_V_vsplat_R(0xff), b1 = Q6_V_vsplat_R(0xff0000);
            for (int k = 0; k < 8; k++) {
                HVX_Vector q = w[k];
                HVX_Vector p01 = Q6_V_vor_VV(Q6_V_vand_VV(q, b0), Q6_V_vand_VV(Q6_Vw_vasl_VwR(q, 8), b1));
                HVX_Vector p23 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(q, 16), b0), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(q, 8), b1));
                p01 = Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(p01, 8), 8);
                p23 = Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(p23, 8), 8);
                HVX_Vector s = k < 4 ? w[8] : w[9];
                t[2 * k] = pair_f32(p01, s, s, 0);
                t[2 * k + 1] = pair_f32(p23, s, s, 0);
            }
            w += 10;
        } else if (fmt == F_Q4_K) {
            const HVX_Vector b0 = Q6_V_vsplat_R(0xff), b1 = Q6_V_vsplat_R(0xff0000);
            for (int k = 0; k < 4; k++)
                for (int h = 0; h < 2; h++) {
                    HVX_Vector q = Q6_V_vand_VV(h ? Q6_Vuh_vlsr_VuhR(w[k], 4) : w[k], nib);
                    HVX_Vector p01 = Q6_V_vor_VV(Q6_V_vand_VV(q, b0), Q6_V_vand_VV(Q6_Vw_vasl_VwR(q, 8), b1));
                    HVX_Vector p23 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(q, 16), b0), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(q, 8), b1));
                    t[8 * h + 2 * k] = pair_f32(p01, w[4], w[5], 1);
                    t[8 * h + 2 * k + 1] = pair_f32(p23, w[4], w[5], 1);
                }
            w += 6;
        } else if (fmt == F_Q5_0) {
            HVX_Vector s = to_f16_pairs(w[5], w[5]);
            for (int k = 0; k < 4; k++)
                for (int h = 0; h < 2; h++) {
                    int slot = h ? 4 + k : k;
                    HVX_Vector q = Q6_V_vor_VV(Q6_V_vand_VV(h ? Q6_Vuh_vlsr_VuhR(w[k], 4) : w[k], nib), bit4(w[4], slot));
                    tile_pair(q, s, 16, 0, &t[8 * h + 2 * k], &t[8 * h + 2 * k + 1]);
                }
            w += 6;
        } else {
            // Q4_0. Quant vector k's lane holds bytes 4k..4k+3; the low
            // nibbles are inputs 4k..4k+3 and the high nibbles the same
            // 16 on.
            HVX_Vector s = to_f16_pairs(w[4], w[4]);
            for (int k = 0; k < 4; k++) {
                lut_pair(w[k], lut, s, &t[2 * k]);
                lut_pair(Q6_Vuh_vlsr_VuhR(w[k], 4), lut, s, &t[2 * k + 8]);
            }
            w += 5;
        }
    }
}

// Bytes of a 32-row group per 32 inputs. For the CPU's blocks (F_Q4_KX4,
// F_Q6_KX4) that is an average: eight blocks of four rows make 256 inputs.
static inline uint32 piece_bytes(uint32 fmt) { return fmt == F_Q4_KX4 ? 592 : fmt == F_Q6_KX4 ? 840 : piece_vectors(fmt) * 128; }

// Eight vectors of eight 16-byte pieces, transposed.
static inline void transpose_16(HVX_Vector *v) {
    for (int s = 0; s < 3; s++) {
        HVX_Vector o[8];
        for (int i = 0; i < 4; i++) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(v[i + 4], v[i], -16);
            o[2 * i] = Q6_V_lo_W(p), o[2 * i + 1] = Q6_V_hi_W(p);
        }
        for (int i = 0; i < 8; i++) v[i] = o[i];
    }
}

// The 128 bytes at p of each of eight blocks `stride` apart, transposed:
// v[i] has bytes 16i .. 16i + 15 of every block, four per row.
static inline void rows_16(HVX_Vector *v, const char *p, size_t stride) {
    for (int i = 0; i < 8; i++) v[i] = *(const HVX_UVector *) (p + i * stride);
    transpose_16(v);
}

// v's words are fp16 bits (the high halves zero), as f32. By integers, as
// a K-quant's d is often subnormal in fp16.
static inline HVX_Vector f16_word_sf(HVX_Vector v) {
    HVX_Vector sign = Q6_Vw_vasl_VwR(Q6_V_vand_VV(v, Q6_V_vsplat_R(0x8000)), 16), m = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7fff));
    HVX_Vector normal = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(m, 13), Q6_V_vsplat_R(112 << 23));
    HVX_Vector small = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(m), Q6_V_vsplat_R(0x33800000));  // 2^-24
    return Q6_V_vor_VV(sign, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(m, Q6_V_vsplat_R(0x3ff)), normal, small));
}

// v is a transposed piece of 16 bytes a block, byte 4j + r for sub-block j
// of row r: o[j] gets sub-block j's as words, one lane a row.
static inline void sub_blocks(HVX_Vector v, int is_signed, HVX_Vector *o) {
    HVX_Vector a[4], b[4];
    if (is_signed) {
        HVX_VectorPair h = Q6_Wh_vunpack_Vb(v), l0 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(h)), l1 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(h));
        a[0] = Q6_V_lo_W(l0), a[1] = Q6_V_hi_W(l0), a[2] = Q6_V_lo_W(l1), a[3] = Q6_V_hi_W(l1);
    } else {
        HVX_VectorPair h = Q6_Wuh_vunpack_Vub(v), l0 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(h)), l1 = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(h));
        a[0] = Q6_V_lo_W(l0), a[1] = Q6_V_hi_W(l0), a[2] = Q6_V_lo_W(l1), a[3] = Q6_V_hi_W(l1);
    }
    // Pieces of 16 bytes (four rows): vector q has blocks 2q and 2q + 1,
    // sub-blocks 0 .. 3 of each. Three shuffles bring each sub-block's
    // eight together, in the blocks' order.
    for (int s = 0; s < 3; s++) {
        for (int i = 0; i < 2; i++) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(a[i + 2], a[i], -16);
            b[2 * i] = Q6_V_lo_W(p), b[2 * i + 1] = Q6_V_hi_W(p);
        }
        for (int i = 0; i < 4; i++) a[i] = b[i];
    }
    for (int j = 0; j < 4; j++) o[j] = Q6_Vsf_equals_Vw(a[j]);
}

// A slot's four codes a lane (uint8, or int8 if is_signed) into its two
// tile vectors: code · scale, less offset.
static inline void code_pairs(HVX_Vector q, int is_signed, HVX_Vector scale, HVX_Vector offset, int has_offset, HVX_Vector *t) {
    // Bytes 0, 2 and 1, 3 of each lane as halfwords, then 0, 1 and 2, 3.
    HVX_Vector e, o;
    if (is_signed) {
        e = Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(q, 8), 8), o = Q6_Vh_vasr_VhR(q, 8);
    } else {
        e = Q6_V_vand_VV(q, Q6_Vh_vsplat_R(0xff)), o = Q6_Vuh_vlsr_VuhR(q, 8);
    }
    HVX_VectorPair p = Q6_Wh_vshuffoe_VhVh(o, e);
    t[0] = pair_f32(Q6_V_lo_W(p), scale, offset, has_offset);
    t[1] = pair_f32(Q6_V_hi_W(p), scale, offset, has_offset);
}

// 32 rows by 256 inputs in the CPU's blocks into eight tiles: w is the
// first of eight blocks (four rows each) `stride` bytes apart.
static inline void hmx_block_tiles(HVX_Vector *t, const char *w, size_t stride, uint32 fmt) {
    const HVX_Vector nib = Q6_Vb_vsplat_R(0x0f), zero = Q6_V_vzero();
    HVX_Vector v[8], sc[16];
    if (fmt == F_Q4_KX4) {
        HVX_Vector mn[8];
        rows_16(v, w, stride);
        // v[0]: d and dmin of four rows, a block; then scales and mins.
        HVX_VectorPair dw = Q6_Wuw_vunpack_Vuh(v[0]);
        dw = Q6_W_vdeal_VVR(Q6_V_hi_W(dw), Q6_V_lo_W(dw), -16);
        HVX_Vector d = f16_word_sf(Q6_V_lo_W(dw)), dmin = f16_word_sf(Q6_V_hi_W(dw));
        sub_blocks(v[1], 0, sc), sub_blocks(v[2], 0, sc + 4);
        sub_blocks(v[3], 0, mn), sub_blocks(v[4], 0, mn + 4);
        for (int c = 0; c < 4; c++, t += 32) {
            rows_16(v, w + 80 + 128 * c, stride);
            HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(d, sc[2 * c]), s1 = Q6_Vsf_vmpy_VsfVsf(d, sc[2 * c + 1]);
            HVX_Vector m0 = Q6_Vsf_vmpy_VsfVsf(dmin, mn[2 * c]), m1 = Q6_Vsf_vmpy_VsfVsf(dmin, mn[2 * c + 1]);
            for (int k = 0; k < 8; k++) {
                code_pairs(Q6_V_vand_VV(v[k], nib), 0, s0, m0, 1, &t[2 * k]);
                code_pairs(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v[k], 4), nib), 0, s1, m1, 1, &t[16 + 2 * k]);
            }
        }
        return;
    }
    uint64 ds[16] __attribute__((aligned(128)));
    for (int i = 0; i < 8; i++) ds[i] = *(const uint64 *) (w + i * stride);
    HVX_Vector d = f16_word_sf(Q6_V_lo_W(Q6_Wuw_vunpack_Vuh(*(HVX_Vector *) ds)));
    rows_16(v, w + 8, stride);
    for (int i = 0; i < 4; i++) sub_blocks(v[i], 1, sc + 4 * i);
    for (int i = 0; i < 16; i++) sc[i] = Q6_Vsf_vmpy_VsfVsf(d, sc[i]);
    const HVX_Vector two = Q6_Vb_vsplat_R(0x30), bias = Q6_Vb_vsplat_R(32);
    for (int n = 0; n < 2; n++) {
        HVX_Vector h[8];
        rows_16(h, w + 584 + 128 * n, stride);
        for (int m = 0; m < 2; m++) {
            // The low four bits of tiles m (low nibbles) and m + 2 (high).
            rows_16(v, w + 72 + 256 * n + 128 * m, stride);
            const int j = 4 * n + m;
            for (int k = 0; k < 8; k++) {
                HVX_Vector hi0 = m ? Q6_Vh_vasl_VhR(h[k], 2) : Q6_Vh_vasl_VhR(h[k], 4), hi1 = m ? Q6_Vuh_vlsr_VuhR(h[k], 2) : h[k];
                HVX_Vector q0 = Q6_V_vor_VV(Q6_V_vand_VV(v[k], nib), Q6_V_vand_VV(hi0, two));
                HVX_Vector q1 = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v[k], 4), nib), Q6_V_vand_VV(hi1, two));
                code_pairs(Q6_Vb_vsub_VbVb(q0, bias), 1, sc[2 * j + k / 4], zero, 0, &t[16 * j + 2 * k]);
                code_pairs(Q6_Vb_vsub_VbVb(q1, bias), 1, sc[2 * j + 4 + k / 4], zero, 0, &t[16 * (j + 2) + 2 * k]);
            }
        }
    }
}

// Tiles from .. to of a run of groups of nb tiles at w, in any product
// format; t is tile `from`'s place. For the CPU's blocks from and to are
// multiples of eight.
static inline void hmx_expand(HVX_Vector *t, const char *w, uint32 from, uint32 to, uint32 nb, uint32 fmt) {
    const uint32 pb = piece_bytes(fmt);
    if (fmt < N_FORMATS) {
        hmx_weight_tiles(t, (const HVX_Vector *) (w + (size_t) from * pb), to - from, fmt);
        return;
    }
    const size_t band = nb / 8 * pb;  // four rows: nb / 8 blocks of pb bytes
    for (uint32 i = from; i < to; i += 8, t += 8 * 16) hmx_block_tiles(t, w + i / nb * band * 8 + i % nb / 8 * pb, band, fmt);
}

// Pieces from .. to of 128 rows held by column (F_COLUMNS: int8, a column
// is one vector) into the tiles of their four groups, each nb tiles long
// from t on. w is piece 0's first column; the scales are f32, four vectors
// (a group each) a run of eight pieces, s being run 0's.
static inline void hmx_column_tiles(HVX_Vector *t, const HVX_Vector *w, const HVX_Vector *s, uint32 from, uint32 to, uint32 nb) {
    HVX_Vector f[4];
    for (uint32 b = from; b < to; b++) {
        if (b == from || b % 8 == 0)
            for (int g = 0; g < 4; g++) f[g] = to_f16_pairs(s[b / 8 * 4 + g], s[b / 8 * 4 + g]);
        const HVX_Vector *c = w + (size_t) b * 32;
        HVX_Vector *o = t + (size_t) b * 16;
        for (int i = 0; i < 16; i++) {
            // Two inputs' bytes a row, then rows r and r + 32 in one lane,
            // which byte_pair takes apart.
            HVX_VectorPair p = Q6_W_vshuff_VVR(c[2 * i + 1], c[2 * i], -1);
            HVX_VectorPair a = Q6_Whf_vcvt_Vb(Q6_Vh_vshuff_Vh(Q6_V_lo_W(p))), z = Q6_Whf_vcvt_Vb(Q6_Vh_vshuff_Vh(Q6_V_hi_W(p)));
            o[i] = Q6_Vhf_vmpy_VhfVhf(Q6_V_lo_W(a), f[0]);
            o[i + (size_t) nb * 16] = Q6_Vhf_vmpy_VhfVhf(Q6_V_hi_W(a), f[1]);
            o[i + (size_t) nb * 32] = Q6_Vhf_vmpy_VhfVhf(Q6_V_lo_W(z), f[2]);
            o[i + (size_t) nb * 48] = Q6_Vhf_vmpy_VhfVhf(Q6_V_hi_W(z), f[3]);
        }
    }
}

#endif
