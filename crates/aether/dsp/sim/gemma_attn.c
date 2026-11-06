// Runs Gemma 4's attention (dsp/gemma_attn.h) on the Hexagon simulator for
// sim_gemma_attention_matches_numpy (src/kernels/hexagon.rs), both ways
// dsp/gemma.c reads the cache: from DDR (attend_ddr) and by blocks of B
// positions copied out of it (attn_block_head + attn_merge; here memcpy
// does what the DMA does on the phone, into the same packed layout).
//
//   gemma_attn Q K V OUT nt nh nkv hs pos0 npos window B
//
// Q: nt tokens × nh heads × hs f32 (token i at position pos0 + i); K, V:
// npos positions × nkv heads × hs f32, stored here as dsp/gemma.c's f16
// cache. window 0: every earlier position. OUT: the DDR path's nt × nh × hs
// outputs, then the block path's.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../gemma_attn.h"

static float *load(const char *path, uint32 floats) {
    float *p = memalign(128, (size_t) floats * 4 + 128);
    FILE *f = fopen(path, "rb");
    if (!p || !f || fread(p, 4, floats, f) != floats) {
        printf("cannot read %u floats of %s\n", (unsigned) floats, path);
        exit(1);
    }
    fclose(f);
    return p;
}

static void *zalloc(size_t bytes) {
    void *p = memalign(128, bytes);
    if (!p) {
        printf("out of memory\n");
        exit(1);
    }
    memset(p, 0, bytes);
    return p;
}

int main(int argc, char **argv) {
    if (argc != 13) {
        printf("usage: see the head of dsp/sim/gemma_attn.c\n");
        return 1;
    }
    uint32 nt = atoi(argv[5]), nh = atoi(argv[6]), nkv = atoi(argv[7]), hs = atoi(argv[8]);
    uint32 pos0 = atoi(argv[9]), npos = atoi(argv[10]), window = atoi(argv[11]), B = atoi(argv[12]);
    uint32 kv = nkv * hs, grp = nh / nkv;
    if (hs % 64 || hs > 512 || B % 64 || !B || pos0 + nt > npos || nh % nkv) {
        printf("bad shape\n");
        return 1;
    }
    float *q = load(argv[1], nt * nh * hs), *k = load(argv[2], npos * kv), *v = load(argv[3], npos * kv);
    // The cache as gemma.c keeps it, with the same stride rule.
    uint32 S = (npos + 63) / 64 * 64;
    if ((S & (S - 1)) == 0) S += 64;
    uint16 *kt = zalloc((size_t) kv * S * 2), *vc = zalloc((size_t) npos * kv * 2);
    for (uint32 p = 0; p < npos; p++)
        for (uint32 e = 0; e < kv; e++) {
            kt[(size_t) e * S + p] = f32_to_f16_bits(k[(size_t) p * kv + e]);
            vc[(size_t) p * kv + e] = f32_to_f16_bits(v[(size_t) p * kv + e]);
        }
    struct attn_geo g = {kt, vc, hs, kv, S};
    float *out = zalloc((size_t) 2 * nt * nh * hs * 4), *a = zalloc((size_t) S * 4);
    // One block: keys then values, packed as gemma.c's DMA packs them.
    uint16 *kb = zalloc((size_t) hs * B * 2), *vb = zalloc((size_t) hs * B * 2);
    uint32 per = (hs + 2 + 31) / 32 * 32, nblk = (npos + B - 1) / B;
    float *part = zalloc((size_t) nblk * per * 4);
    for (uint32 i = 0; i < nt; i++) {
        uint32 pos = pos0 + i, lo = window_lo(pos, window);
        for (uint32 h = 0; h < nh; h++) {
            const float *qh = q + ((size_t) i * nh + h) * hs;
            uint32 kvh = h / grp;
            attend_ddr(&g, kvh, lo, pos, qh, out + ((size_t) i * nh + h) * hs, a);
            uint32 b0 = lo / B, b1 = pos / B;
            for (uint32 b = b0; b <= b1; b++) {
                uint32 t0 = b * B, len = pos + 1 - t0 < B ? pos + 1 - t0 : B, kpos = (len + 63) / 64 * 64;
                uint32 skip = lo > t0 ? lo - t0 : 0;
                for (uint32 e = 0; e < hs; e++) memcpy(kb + (size_t) e * kpos, kt + ((size_t) kvh * hs + e) * S + t0, kpos * 2);
                for (uint32 u = 0; u < len; u++) memcpy(vb + (size_t) u * hs, vc + (size_t) (t0 + u) * kv + kvh * hs, hs * 2);
                float *pb = part + (size_t) (b - b0) * per;
                attn_block_head(qh, hs, kb, kpos, kpos, vb, skip, len, pb, &pb[hs], &pb[hs + 1], a);
            }
            attn_merge(out + ((size_t) (nt + i) * nh + h) * hs, hs, part, per, hs, b1 - b0 + 1);
        }
    }
    FILE *f = fopen(argv[4], "wb");
    if (!f || fwrite(out, 4, (size_t) 2 * nt * nh * hs, f) != (size_t) 2 * nt * nh * hs) {
        printf("cannot write %s\n", argv[4]);
        return 1;
    }
    fclose(f);
    printf("ok\n");
    return 0;
}
