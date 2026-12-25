// Matrix-matrix products on HMX, the DSP's matrix unit, for the prompt
// (many tokens at once). HMX multiplies 32 x 32 tiles of fp16 held in
// VTCM and adds into its own accumulator: one instruction pair streams a
// row of activation tiles and a column of weight tiles through it, another
// writes the 32 x 32 result out as fp16.
//
// The tiles (2 KB, 16 HVX vectors each):
// - activation, 32 tokens x 32 inputs: vector j holds tokens 2j and 2j + 1,
//   their values for input c at fp16 elements 2c and 2c + 1;
// - weight, 32 inputs x 32 outputs: vector i holds inputs 2i and 2i + 1,
//   for output n at fp16 elements 2n and 2n + 1 (one 32-bit lane);
// - the result, 32 tokens x 32 outputs, laid out as an activation tile.
// (As llama.cpp's backend lays them out; HMX is not in the SDK's docs.)
//
// The weights come in our 32-row groups (qx_hvx.h). Lane j of a group is
// row j, which is output j of a weight tile, so a block becomes a tile
// without shuffling across lanes. Q4_0, Q5_0, Q8_0, Q4_K and Q6_K all
// land in the same fp16 tiles (hmx_tiles.h). So do the CPU's blocks of four
// rows (F_Q4_KX4, F_Q6_KX4), eight of them to a group.

#include <string.h>

#include "AEEStdErr.h"
#include "HAP_compute_res.h"
#include "HAP_perf.h"
#include "qurt_barrier.h"
#include "aether_dsp.h"
#include "dsp.h"
#include "hmx_hexagon_protos.h"
#include "hvx_hexagon_protos.h"
#include "hmx_tiles.h"

#define TILE 2048  // bytes
// The most tiles one streamed load takes: longer streams gave wrong sums.
#define DEEP 32

// Where things go in VTCM. HMX's streamed loads must not cross the 4 MB
// boundary between VTCM's two banks, so the activations have the first
// bank and the weights the second.
#define A_AT 0
#define A_MAX (3u << 20)
// The weights' two buffers: one filled while HMX reads the other.
#define W_AT (4u << 20)
#define W_BUF (1536u << 10)
#define OUT_AT (7u << 20)
#define SCALES_AT HMX_SCALES_AT  // OUT_AT + TILE

// The raw weights' two buffers (one filled by DMA while the other is
// expanded) share what the activations leave of the first bank: at least
// 1 MB, 3 MB for a pass of up to 64 tokens over 240 blocks.
#define RAW_END (4u << 20)

// Rows r0 .. r1 (even) of X (`tokens` of nb * 32 floats, `stride` floats
// apart) into activation tiles, tile (r, b) for tokens 32r.. and inputs
// 32b..; past `tokens`, zeros.
static void activations(HVX_Vector *a, const float *x, uint32 stride, uint32 nb, uint32 tokens, uint32 r0, uint32 r1) {
    for (uint32 r = r0; r < r1; r += 2)
        for (uint32 b = 0; b < nb; b++) {
            HVX_Vector v0 = r < tokens ? *(const HVX_Vector *) (x + (size_t) r * stride + b * 32) : Q6_V_vzero();
            HVX_Vector v1 = r + 1 < tokens ? *(const HVX_Vector *) (x + (size_t) (r + 1) * stride + b * 32) : Q6_V_vzero();
            a[((r / 32) * nb + b) * 16 + (r % 32) / 2] = to_f16_pairs(v0, v1);
        }
}

// One result tile o: the sum over nb activation tiles a times nb weight
// tiles wt, streamed through (":deep"), DEEP at a time.
void hmx_tile_sum(const HVX_Vector *a, const HVX_Vector *wt, uint32 nb, HVX_Vector *o) {
    Q6_mxclracc_hf();
    for (uint32 k = 0; k < nb; k += DEEP) {
        uint32 lim = (nb - k < DEEP ? nb - k : DEEP) * TILE - 1;
        asm volatile("{ activation.hf = mxmem(%0, %1):deep\n weight.hf = mxmem(%2, %3) }" : : "r"(a + (size_t) k * 16), "r"(lim), "r"(wt + (size_t) k * 16), "r"(lim) : "memory");
    }
    asm volatile("mxmem(%0, %1):after.hf = acc" : : "r"(o), "r"(0) : "memory");
}

void hmx_pack(const struct hmx_product *p, uint32 t, uint32 T) {
    const uint32 pairs = (p->tokens + 31) / 32 * 16;
    activations((HVX_Vector *) (p->vtcm + A_AT), p->x, p->x_stride, p->nb, p->tokens, 2 * (pairs * t / T), 2 * (pairs * (t + 1) / T));
}

int hmx_begin(char *vtcm) {
    // Output scales: each column's 32-bit word is its scale (low half,
    // fp16 1.0) and a bias (high half, 0), then zeros.
    HVX_Vector *sc = (HVX_Vector *) (vtcm + SCALES_AT);
    sc[0] = Q6_V_vsplat_R(0x3c00), sc[1] = Q6_V_vzero();
    if (HAP_compute_res_hmx_lock(vtcm_ctx)) return AEE_EFAILED;
    asm volatile("bias = mxmem2(%0)" : : "r"(sc) : "memory");
    return AEE_SUCCESS;
}

void hmx_end(void) { HAP_compute_res_hmx_unlock(vtcm_ctx); }

// HMX on the groups g0 .. g1 whose weight tiles are in wt: for each and
// each row of 32 tokens, the sum over all nb tiles, into out as f32.
static void gemm_groups(const struct hmx_product *p, const HVX_Vector *wt, uint32 g0, uint32 g1) {
    const uint32 nb = p->nb, rt = (p->tokens + 31) / 32;
    const HVX_Vector *a = (const HVX_Vector *) (p->vtcm + A_AT);
    HVX_Vector *o = (HVX_Vector *) (p->vtcm + OUT_AT);
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
    for (uint32 g = g0; g < g1; g++, wt += nb * 16)
        for (uint32 r = 0; r < rt; r++) {
            // A row of activation tiles and the group's column of weight tiles.
            hmx_tile_sum(a + (size_t) r * nb * 16, wt, nb, o);
            // The result tile to f32 rows: vector i has tokens 2i, 2i + 1
            // interleaved; multiplying by 1.0 into qf32 pairs splits them.
            for (uint32 i = 0; i < 16; i++) {
                uint32 tok = 32 * r + 2 * i;
                HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(o[i], one);
                for (uint32 e = 0; e < 2 && tok + e < p->tokens; e++) {
                    HVX_Vector *dst = (HVX_Vector *) (p->out + (size_t) (tok + e) * p->out_stride + 32 * g);
                    HVX_Vector v = Q6_Vsf_equals_Vqf32(e ? Q6_V_hi_W(pr) : Q6_V_lo_W(pr));
                    *dst = p->accumulate ? Q6_Vsf_vadd_VsfVsf(*dst, v) : v;
                }
            }
        }
}

// The copies that bring a worker's raw bytes: at most three.
struct fetched {
    void *d[3];
};

// Starts copying the bytes of tiles from .. to of the groups at src to the
// same place after dst. In our layout they are one run. In the CPU's blocks
// a part of a group is a strip of each of its eight rows of blocks; whole
// groups are one run again.
static void fetch(struct fetched *f, uint32 t, char *dst, const char *src, uint32 from, uint32 to, uint32 nb, uint32 fmt, int cached) {
    f->d[0] = f->d[1] = f->d[2] = 0;
    if (from >= to) return;
    if (fmt < N_FORMATS) {
        const size_t at = bytes_before(fmt, nb, from);
        f->d[0] = dma_copy_1d(t, dst + at, src + at, bytes_before(fmt, nb, to) - at, cached);
        return;
    }
    const uint32 pb = block_bytes(fmt);
    const uint32 band = nb / 8 * pb;
    for (int i = 0; i < 3 && from < to; i++) {
        uint32 end = (from / nb + 1) * nb;
        const uint32 at = from / nb * nb * pb + from % nb / 8 * pb;
        if (from % nb == 0 && to >= end) {
            end = to / nb * nb;
            f->d[i] = dma_copy_1d(t, dst + at, src + at, (end - from) * pb, cached);
        } else {
            if (end > to) end = to;
            f->d[i] = dma_copy_2d_from(t, dst + at, src + at, band, band, (end - from) / 8 * pb, 8, cached);
        }
        from = end;
    }
}

// A pipeline over chunks of row groups: in step s the workers (threads
// 1..) expand chunk s from its raw bytes in VTCM into one weight buffer,
// with chunk s + 1 on its way in by DMA, while thread 0 runs HMX on chunk
// s - 1 in the other. With one thread, thread 0 does all of it in turn.
// The DMA is what makes this fast: with l2fetch instead, the workers
// waited on DRAM (LFM3-1.7B's products: 332 ms a pass against 36).
int hmx_rows(const struct hmx_product *p, uint32 t, uint32 T, qurt_barrier_t *bar) {
    char *v = p->vtcm;
    const uint32 nb = p->nb, groups = (p->rows + 31) / 32, gb = group_bytes(p->fmt, nb);
    const uint32 span = unit_pieces(p->fmt), units = (nb + span - 1) / span;  // of a group
    const uint32 workers = T > 1 ? T - 1 : 1, wk = T > 1 ? t - 1 : 0;
    const uint32 raw_at = (p->tokens + 31) / 32 * nb * TILE, raw_buf = (RAW_END - raw_at) / 2 & ~127u;
    // As many groups as fit both kinds of buffer, but no more than a sixth
    // of them (so the pipeline fills soon).
    uint32 chunk = W_BUF / (nb * TILE);
    if (chunk > raw_buf / gb) chunk = raw_buf / gb;
    if (chunk > (groups + 5) / 6) chunk = (groups + 5) / 6;
    // A group's raw bytes do not fit (nb > 409 of the widest format):
    // expanded from where they are.
    const int in_place = !chunk;
    if (in_place) chunk = 1;
    const uint32 chunks = (groups + chunk - 1) / chunk;
    const int drive = t == 0, expand = T == 1 || t > 0;
    int locked = 0, err = 0;
    struct fetched dma[2] = {{{0}}};
    // Worker wk's tiles of chunk s, from .. to (each starting a unit), counted from the chunk's first.
    uint32 from = 0, to = 0;
#define SHARE(s)                                                                                \
    do {                                                                                        \
        uint32 c0 = (s) * chunk, n = groups - c0 < chunk ? groups - c0 : chunk;                 \
        from = unit_start(p->fmt, nb, n * units * wk / workers);                                \
        to = unit_start(p->fmt, nb, n * units * (wk + 1) / workers);                            \
    } while (0)
#define RAW(s) (v + raw_at + ((s) % 2) * raw_buf)
#define SRC(s) ((const char *) p->w + (size_t) (s) * chunk * gb)
#define FETCH(s)                                                                            \
    do {                                                                                    \
        SHARE(s);                                                                           \
        if (!in_place) fetch(&dma[(s) % 2], t, RAW(s), SRC(s), from, to, nb, p->fmt, p->fresh); \
    } while (0)
    if (expand) FETCH(0);
    if (drive) {
        if (!p->packed) hmx_pack(p, 0, 1);
        if (!p->held) err = hmx_begin(v);
        locked = !err;
    }
    for (uint32 s = 0; s <= chunks; s++) {
        if (expand && s < chunks) {
            if (s + 1 < chunks) FETCH(s + 1);
            SHARE(s);
            for (int i = 0; i < 3; i++)
                if (dma[s % 2].d[i]) dma_wait_copy(dma[s % 2].d[i]);
            HVX_Vector *wt = (HVX_Vector *) (v + W_AT + (s % 2) * W_BUF);
            hmx_expand(wt + (size_t) from * 16, in_place ? SRC(s) : RAW(s), from, to, nb, p->fmt);
        }
        if (drive && locked && s > 0) {
            uint32 g0 = (s - 1) * chunk, g1 = g0 + chunk < groups ? g0 + chunk : groups;
            gemm_groups(p, (const HVX_Vector *) (v + W_AT + ((s - 1) % 2) * W_BUF), g0, g1);
        }
        if (T > 1) qurt_barrier_wait(bar);
    }
#undef FETCH
#undef SRC
#undef RAW
#undef SHARE
    if (locked && !p->held) hmx_end();
    return err;
}

// A matrix by column (F_COLUMNS): 128 rows are one run of columns, a whole
// matrix of which is too long to bring in at once. So the product goes over
// COLUMN_NB pieces of the inputs at a time, adding up, and the activations
// in VTCM are only those.
#define COLUMN_NB 128
// Each worker's scales of the chunk it expands and of the next.
#define COLUMN_SCALES(wk, s) ((8u << 20) - (((wk) * 2 + (s) % 2) + 1) * (COLUMN_NB / 8 * 512))

struct columns {
    const char *scales;             // of the first run of inputs
    uint32 w_stride, scale_stride;  // bytes from 128 rows to the next
};

// hmx_rows for a product over p->nb pieces of such a matrix: a chunk is 128
// rows, and the workers share out its pieces.
static int hmx_column_rows(const struct hmx_product *p, const struct columns *c, uint32 t, uint32 T, qurt_barrier_t *bar) {
    char *v = p->vtcm;
    const uint32 nb = p->nb, chunks = p->rows / 128;
    const uint32 workers = T > 1 ? T - 1 : 1, wk = T > 1 ? t - 1 : 0;
    const uint32 raw_at = (p->tokens + 31) / 32 * nb * TILE, raw_buf = nb * 4096;
    const int drive = t == 0, expand = T == 1 || t > 0;
    const uint32 from = nb * wk / workers, to = nb * (wk + 1) / workers, run0 = from / 8, runs = (to + 7) / 8 - run0;
    int locked = 0, err = 0;
    void *dma[2][2] = {{0}};
    for (uint32 s = 0; s <= chunks; s++) {
        // Chunk s, and before the first, chunk 0.
        for (uint32 n = s ? s + 1 : 0; expand && from < to && n <= s + 1 && n < chunks; n++) {
            dma[n % 2][0] = dma_copy_1d(t, v + raw_at + n % 2 * raw_buf + from * 4096, (const char *) p->w + (size_t) n * c->w_stride + from * 4096, (to - from) * 4096, 0);
            dma[n % 2][1] = dma_copy_1d(t, v + COLUMN_SCALES(wk, n) + run0 * 512, c->scales + (size_t) n * c->scale_stride + run0 * 512, runs * 512, 0);
        }
        if (drive && s == 0) {
            hmx_pack(p, 0, 1);
            err = hmx_begin(v);
            locked = !err;
        }
        if (expand && from < to && s < chunks) {
            dma_wait_copy(dma[s % 2][0]), dma_wait_copy(dma[s % 2][1]);
            hmx_column_tiles((HVX_Vector *) (v + W_AT + s % 2 * W_BUF), (const HVX_Vector *) (v + raw_at + s % 2 * raw_buf), (const HVX_Vector *) (v + COLUMN_SCALES(wk, s)), from, to, nb);
        }
        if (drive && locked && s > 0) gemm_groups(p, (const HVX_Vector *) (v + W_AT + (s - 1) % 2 * W_BUF), 4 * (s - 1), 4 * s);
        if (T > 1) qurt_barrier_wait(bar);
    }
    if (locked) hmx_end();
    return err;
}

int hmx_fits(uint32 nb, uint32 tokens) {
    return tokens && nb && (size_t) (tokens + 31) / 32 * nb * TILE <= A_MAX && (size_t) nb * TILE <= W_BUF;
}

struct gemm_job {
    struct hmx_product p;
    uint32 threads;
    qurt_barrier_t bar;
    int err;
    struct columns c;
};

static void gemm_thread(void *arg, uint32 t) {
    struct gemm_job *j = arg;
    int err = j->p.fmt == F_COLUMNS ? hmx_column_rows(&j->p, &j->c, t, j->threads, &j->bar) : hmx_rows(&j->p, t, j->threads, &j->bar);
    if (err) j->err = err;
}

AEEResult aether_dsp_hmx_gemm(remote_handle64 h, int w_fd, int x_fd, int out_fd, uint32 rows, uint32 nb, uint32 tokens, uint32 threads, uint64 *us) {
    (void) h;
    uint32 bytes = 0;
    char *v = vtcm_get(&bytes);
    if (!v || bytes < (8u << 20)) return AEE_ENOMEMORY;
    if (!hmx_fits(nb, tokens) || threads < 1 || threads > MAX_THREADS) return AEE_EBADPARM;
    const HVX_Vector *w = mapped(w_fd);
    float *x = mapped(x_fd), *out = mapped(out_fd);
    int err = AEE_EBADPARM;
    if (w && x && out) {
        uint32 stride = (rows + 31) / 32 * 32;
        cpu_wrote(x, tokens * nb * 128);
        struct gemm_job j = {{w, rows, nb, x, nb * 32, tokens, out, stride, 0, v, F_Q4_0, 0}, threads};
        qurt_barrier_init(&j.bar, threads);
        dsp_busy();
        dma_gen++;
        err = run_threads(threads, gemm_thread, &j, us);
        dsp_free();
        qurt_barrier_destroy(&j.bar);
        if (!err) err = j.err;
        cpu_reads(out, tokens * stride * 4);
    }
    if (w) release(w_fd);
    if (x) release(x_fd);
    if (out) release(out_fd);
    return err;
}

// out = X Wᵀ for `tokens` rows of X (nb * 32 floats each), any number of
// them: the tokens go through in runs that fit VTCM (each run dequantizes
// the weights again). W in any HMX format, in our 32-row groups; out rows
// are `rows` rounded up to 32 floats. The buffers are shared ones at byte
// offsets (128-byte aligned): a vision or audio encoder's products, its
// weights and activations in one buffer each. An optional twelfth word is
// the bytes of W the CPU wrote since W was last read here (attention's K
// and Vᵀ, rewritten every call): those lines are dropped from the cache
// first. Without it W is taken as unchanged (a model's weights).
AEEResult aether_dsp_hmx_product(remote_handle64 h, const uint32 *a, int an, uint64 *us) {
    (void) h;
    if (an != 11 && an != 12) return AEE_EBADPARM;
    const uint32 w_fresh = an == 12 ? a[11] : 0;
    const int w_fd = (int) a[0], x_fd = (int) a[5], out_fd = (int) a[7];
    const uint32 w_off = a[1], fmt = a[2], rows = a[3], nb = a[4], x_off = a[6], out_off = a[8], tokens = a[9], threads = a[10];
    if (!tokens || !rows || fmt >= N_PRODUCT_FORMATS || (fmt >= N_FORMATS && (rows % (fmt == F_COLUMNS ? 128 : 32) || nb % 8)) || threads < 1 || threads > MAX_THREADS || (w_off | x_off | out_off) % 128) return AEE_EBADPARM;
    // The most tokens of one run: whole tiles of 32 that fit the
    // activations' space.
    const uint32 part = fmt == F_COLUMNS && nb > COLUMN_NB ? COLUMN_NB : nb;
    uint32 run = 32;
    while (run + 32 <= tokens + 31 && hmx_fits(part, run + 32)) run += 32;
    if (!hmx_fits(part, run)) return AEE_EBADPARM;
    uint32 bytes = 0;
    char *v = vtcm_get(&bytes);
    if (!v || bytes < (8u << 20)) return AEE_ENOMEMORY;
    char *w = mapped(w_fd), *x = mapped(x_fd), *out = mapped(out_fd);
    int err = AEE_EBADPARM;
    *us = 0;
    if (w && x && out) {
        const uint32 stride = (rows + 31) / 32 * 32;
        float *xs = (float *) (x + x_off), *os = (float *) (out + out_off);
        if (w_fresh) cpu_wrote(w + w_off, w_fresh);
        cpu_wrote(xs, tokens * nb * 128);
        cpu_wrote(os, tokens * stride * 4);
        dsp_busy();
        err = 0;
        for (uint32 t0 = 0; t0 < tokens && !err; t0 += run) {
            uint32 n = tokens - t0 < run ? tokens - t0 : run;
            // Once over all inputs, but for a matrix by column.
            for (uint32 b0 = 0; b0 < nb && !err; b0 += part) {
                const uint32 m = nb - b0 < part ? nb - b0 : part;
                const char *wp = w + w_off + (fmt == F_COLUMNS ? (size_t) b0 * 4096 : 0);
                struct gemm_job j = {{(const HVX_Vector *) wp, rows, m, xs + (size_t) t0 * nb * 32 + b0 * 32, nb * 32, n, os + (size_t) t0 * stride, stride, b0 > 0, v, fmt, w_fresh != 0}, threads};
                // The scales are behind all the columns.
                j.c = (struct columns) {w + w_off + (size_t) rows * nb * 32 + b0 / 8 * 512, nb * 4096, nb / 8 * 512};
                dma_gen++;  // each run has new threads
                qurt_barrier_init(&j.bar, threads);
                uint64 t = 0;
                err = run_threads(threads, gemm_thread, &j, &t);
                qurt_barrier_destroy(&j.bar);
                if (!err) err = j.err;
                *us += t;
            }
        }
        dsp_free();
        cpu_reads(os, tokens * stride * 4);
    }
    if (w) release(w_fd);
    if (x) release(x_fd);
    if (out) release(out_fd);
    return err;
}
