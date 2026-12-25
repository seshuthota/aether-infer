// Dequantizes weight groups into HMX fp16 tiles on the simulator.
// The host test sim_hmx_weight_tiles_match_gguf compares them with
// llama.cpp's gguf-py dequantizer, cast to float16.
//
//   hmx_tiles W OUT groups nb fmt
//
// W is `groups` groups of `nb` pieces in qx_hvx.h's layout, or in the CPU's
// blocks. OUT is
// groups·nb tiles: 16 vectors of 64 f16 each, vector i then lane order.
#include <stdio.h>
#include <stdlib.h>

#include "../hmx_tiles.h"

static void *load(const char *path, size_t bytes) {
    void *p = memalign(128, bytes);
    FILE *f = fopen(path, "rb");
    if (!p || !f || fread(p, 1, bytes, f) != bytes) {
        printf("cannot read %zu bytes of %s\n", bytes, path);
        exit(1);
    }
    fclose(f);
    return p;
}

int main(int argc, char **argv) {
    if (argc != 6) {
        printf("usage: hmx_tiles W OUT groups nb fmt\n");
        return 1;
    }
    uint32 groups = atoi(argv[3]), nb = atoi(argv[4]), fmt = atoi(argv[5]);
    if (!groups || !nb || fmt >= F_COLUMNS || (fmt >= N_FORMATS && nb % 8)) return 1;
    const char *w = load(argv[1], (size_t) groups * group_bytes(fmt, nb));
    HVX_Vector *out = memalign(128, (size_t) groups * nb * 16 * 128);
    // In two parts, as two workers would.
    const uint32 span = unit_pieces(fmt), mid = unit_start(fmt, nb, groups * ((nb + span - 1) / span) / 2);
    hmx_expand(out, w, 0, mid, nb, fmt);
    hmx_expand(out + (size_t) mid * 16, w, mid, groups * nb, nb, fmt);
    FILE *f = fopen(argv[2], "wb");
    if (!f || fwrite(out, 2, (size_t) groups * nb * 16 * 64, f) != (size_t) groups * nb * 16 * 64) return 1;
    fclose(f);
    printf("ok\n");
    return 0;
}
