// The few-token HMX product (plans/lfm3-dflash2.md, step 1): as hmx.c's
// hmx_rows, but the raw weights come into VTCM by DMA and are expanded from
// there. Q4_0 only while it is an experiment (bench/examples/dsp_direct.rs).

#include "AEEStdErr.h"
#include "HAP_compute_res.h"
#include "qurt_barrier.h"
#include "aether_dsp.h"
#include "dsp.h"
#include "hmx_hexagon_protos.h"
#include "hvx_hexagon_protos.h"
#include "hmx_tiles.h"

#define PV 5  // vectors of a Q4_0 piece

// hmx_weight_tiles for Q4_0 with one table lookup from a nibble to the fp16
// value of (nibble - 8). The lookup reads only a byte's low four bits, so
// the nibbles need no mask. Even bytes land in the pair's low vector, odd
// ones in the high; vshuffoe pairs bytes 0, 1 and bytes 2, 3 of each lane.
static inline void tiles_lut(HVX_Vector *restrict t, const HVX_Vector *restrict w, uint32 nb, HVX_Vector lut) {
    for (uint32 b = 0; b < nb; b++, t += 16, w += PV) {
        HVX_Vector s = to_f16_pairs(w[4], w[4]);
        for (int k = 0; k < 4; k++) {
            HVX_VectorPair l = Q6_Wh_vlut16_VbVhR_nomatch(w[k], lut, 0);
            HVX_VectorPair h = Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vuh_vlsr_VuhR(w[k], 4), lut, 0);
            l = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(l), Q6_V_lo_W(l));
            h = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(h), Q6_V_lo_W(h));
            t[2 * k] = Q6_Vhf_vmpy_VhfVhf(Q6_V_lo_W(l), s);
            t[2 * k + 1] = Q6_Vhf_vmpy_VhfVhf(Q6_V_hi_W(l), s);
            t[2 * k + 8] = Q6_Vhf_vmpy_VhfVhf(Q6_V_lo_W(h), s);
            t[2 * k + 9] = Q6_Vhf_vmpy_VhfVhf(Q6_V_hi_W(h), s);
        }
    }
}

static HVX_Vector nibble_lut(void) {
    static const uint16 f[16] = {0xc800, 0xc700, 0xc600, 0xc500, 0xc400, 0xc200, 0xc000, 0xbc00, 0, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700};
    uint32 w[32] __attribute__((aligned(128)));
    for (int i = 0; i < 32; i++) w[i] = (uint32) f[i % 16] << 16 | f[i % 16];
    return *(HVX_Vector *) w;
}

struct job {
    const HVX_Vector *w;
    const float *x;
    float *out;
    uint32 rows, nb, tokens, threads, kernel, op;
    char *v;
    int err;
    qurt_barrier_t bar;
};

static inline void expand(const struct job *j, HVX_Vector *t, const HVX_Vector *w, HVX_Vector lut) {
    if (j->kernel)
        tiles_lut(t, w, j->nb, lut);
    else
        hmx_weight_tiles(t, w, j->nb, F_Q4_0);
}

// VTCM as in hmx.c, plus the raw weights' two buffers in the megabyte
// between the activations and the tiles.
#define RAW_AT (3u << 20)
#define RAW_BUF (480u << 10)
#define W_AT (4u << 20)
#define W_BUF (1536u << 10)

// Timing only: op 0, every group from one raw copy already in VTCM (the
// arithmetic alone); op 1, every group DMA'd in first; op 2, the DMA alone.
static void expand_thread(void *arg, uint32 t) {
    struct job *j = arg;
    const uint32 nb = j->nb, groups = (j->rows + 31) / 32, gb = nb * PV * 128;
    const uint32 g0 = groups * t / j->threads, g1 = groups * (t + 1) / j->threads;
    const HVX_Vector lut = nibble_lut();
    // Per thread two raw slots and one tile slot (nb <= 240).
    char *raw = j->v + (size_t) t * 2 * gb;
    HVX_Vector *wt = (HVX_Vector *) (j->v + W_AT + (size_t) t * nb * 2048);
    if (j->op == 0) {
        for (uint32 b = 0; b < nb * PV; b++) ((HVX_Vector *) raw)[b] = j->w[b];
        for (uint32 g = g0; g < g1; g++) expand(j, wt, (const HVX_Vector *) raw, lut);
        return;
    }
    void *d[2] = {0, 0};
    for (uint32 i = 0; i < 2 && g0 + i < g1; i++) d[i] = dma_copy_1d(t, raw + i * gb, j->w + (size_t) (g0 + i) * nb * PV, gb);
    for (uint32 g = g0; g < g1; g++) {
        uint32 s = (g - g0) % 2;
        dma_wait_copy(d[s]);
        if (j->op == 1) expand(j, wt, (const HVX_Vector *) (raw + s * gb), lut);
        if (g + 2 < g1) d[s] = dma_copy_1d(t, raw + s * gb, j->w + (size_t) (g + 2) * nb * PV, gb);
    }
}

// The whole product: hmx_rows' pipeline of chunks, with each worker's share
// of the next chunk on its way into VTCM while it expands this one.
static void gemm_thread(void *arg, uint32 t) {
    struct job *j = arg;
    const uint32 nb = j->nb, groups = (j->rows + 31) / 32, workers = j->threads - 1, gb = nb * PV * 128;
    uint32 chunk = W_BUF / (nb * 2048);
    if (chunk > (groups + 5) / 6) chunk = (groups + 5) / 6;
    if (chunk > workers) chunk -= chunk % workers;
    const uint32 chunks = (groups + chunk - 1) / chunk;
    const HVX_Vector lut = nibble_lut();
    struct hmx_product p = {j->w, j->rows, nb, j->x, nb * 32, j->tokens, j->out, (j->rows + 31) / 32 * 32, 0, j->v, F_Q4_0};
    if (t == 0) j->err = hmx_begin(&p);
    void *d[2] = {0, 0};
#define SHARE(s, from, to)                                                        \
    uint32 c##from = (s) * chunk, n##from = groups - c##from < chunk ? groups - c##from : chunk; \
    uint32 from = n##from * (t - 1) / workers, to = n##from * t / workers
#define FETCH(s)                                                                  \
    do {                                                                          \
        SHARE(s, a, b);                                                           \
        d[(s) % 2] = a < b ? dma_copy_1d(t, j->v + RAW_AT + ((s) % 2) * RAW_BUF + (size_t) a * gb, j->w + (size_t) (ca + a) * nb * PV, (b - a) * gb) : 0; \
    } while (0)
    if (t) FETCH(0);
    for (uint32 s = 0; s <= chunks; s++) {
        if (t && s < chunks) {
            if (s + 1 < chunks) FETCH(s + 1);
            SHARE(s, a, b);
            if (d[s % 2]) dma_wait_copy(d[s % 2]);
            const HVX_Vector *raw = (const HVX_Vector *) (j->v + RAW_AT + (s % 2) * RAW_BUF);
            HVX_Vector *wt = (HVX_Vector *) (j->v + W_AT + (s % 2) * W_BUF);
            for (uint32 g = a; g < b; g++) expand(j, wt + (size_t) g * nb * 16, raw + (size_t) g * nb * PV, lut);
        }
        if (!t && !j->err && s) {
            uint32 g0 = (s - 1) * chunk, g1 = g0 + chunk < groups ? g0 + chunk : groups;
            hmx_groups(&p, (const HVX_Vector *) (j->v + W_AT + ((s - 1) % 2) * W_BUF), g0, g1);
        }
        qurt_barrier_wait(&j->bar);
    }
    if (!t && !j->err) hmx_end();
}

// a = {op, w_fd, x_fd, out_fd, rows, nb, tokens, threads, kernel}; op 0-2
// as expand_thread's, 3 the product. kernel 0: hmx_tiles.h's, 1: the lookup.
AEEResult aether_dsp_hmx_direct(remote_handle64 h, const uint32 *a, int an, uint64 *us) {
    (void) h;
    if (an != 9) return AEE_EBADPARM;
    uint32 bytes = 0;
    char *v = vtcm_get(&bytes);
    if (!v || bytes < (8u << 20)) return AEE_ENOMEMORY;
    struct job j = {.op = a[0], .rows = a[4], .nb = a[5], .tokens = a[6], .threads = a[7], .kernel = a[8], .v = v};
    if (!j.rows || j.op > 3 || j.threads < (j.op == 3 ? 2 : 1) || j.threads > 6 || j.nb > 240 || !hmx_fits(j.nb, j.tokens)) return AEE_EBADPARM;
    const uint32 stride = (j.rows + 31) / 32 * 32;
    j.w = mapped((int) a[1]), j.x = mapped((int) a[2]), j.out = mapped((int) a[3]);
    int err = AEE_EBADPARM;
    if (j.w && j.x && j.out) {
        cpu_wrote(j.x, j.tokens * j.nb * 128);
        dsp_busy();
        dma_gen++;
        qurt_barrier_init(&j.bar, j.threads);
        err = run_threads(j.threads, j.op == 3 ? gemm_thread : expand_thread, &j, us);
        qurt_barrier_destroy(&j.bar);
        dsp_free();
        if (!err) err = j.err;
        if (j.op == 3) cpu_reads(j.out, j.tokens * stride * 4);
    }
    if (j.w) release((int) a[1]);
    if (j.x) release((int) a[2]);
    if (j.out) release((int) a[3]);
    return err;
}
