// Runs LFM3's short convolution and output gate (dsp/gemma_hvx.h) on the
// Hexagon simulator for sim_lfm3_conv_matches_numpy.
//
//   gemma_conv conv U TAPS STATE OUT STATE_OUT n dim width
//       U: n tokens × B, C, x (3 · dim); TAPS: [tap][channel]; STATE: 6 · dim
//   gemma_conv gate X G OUT heads hs
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../gemma_hvx.h"

static float *load(const char *path, uint32 floats) {
    float *p = memalign(128, (size_t) floats * 4);
    FILE *f = fopen(path, "rb");
    if (!p || !f || fread(p, 4, floats, f) != floats) {
        printf("cannot read %u floats of %s\n", (unsigned) floats, path);
        exit(1);
    }
    fclose(f);
    return p;
}

static void save(const char *path, const float *p, uint32 floats) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 4, floats, f) != floats) {
        printf("cannot write %s\n", path);
        exit(1);
    }
    fclose(f);
}

int main(int argc, char **argv) {
    const char *op = argc > 1 ? argv[1] : "";
    if (!strcmp(op, "conv") && argc == 10) {
        uint32 n = atoi(argv[7]), dim = atoi(argv[8]), width = atoi(argv[9]);
        float *u = load(argv[2], n * 3 * dim), *taps = load(argv[3], width * dim);
        float *state = load(argv[4], 6 * dim), *out = memalign(128, (size_t) n * dim * 4);
        short_conv_range(u, taps, state, state, NULL, dim, width, n, out, 0, dim / 32, 0);
        save(argv[5], out, n * dim);
        save(argv[6], state, 6 * dim);
    } else if (!strcmp(op, "gate") && argc == 7) {
        uint32 heads = atoi(argv[5]), hs = atoi(argv[6]);
        float *x = load(argv[2], heads * hs), *g = load(argv[3], heads);
        gate_heads_hvx(x, g, heads, hs);
        save(argv[4], x, heads * hs);
    } else {
        printf("usage: see the head of dsp/sim/gemma_conv.c\n");
        return 1;
    }
    printf("ok\n");
    return 0;
}
