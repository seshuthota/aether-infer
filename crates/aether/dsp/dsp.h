// What dsp/aether_dsp.c and dsp/model.c share: shared buffers, cache
// maintenance, DSP threads, and the Q4_0 x Q8_0 matrix-vector product.
#ifndef AETHER_DSP_H
#define AETHER_DSP_H

#include "AEEStdDef.h"
#include "hexagon_types.h"
#include "qurt_barrier.h"

// The DSP's address of a shared buffer by its fd (a reference that
// release() drops), or NULL.
void *mapped(int fd);
void release(int fd);

// The DSP's data cache is write-back and does not see the CPU's writes:
// drop stale lines before reading what the CPU wrote, write back what the
// CPU will read, and both for what each side writes in turn.
void cpu_wrote(const void *p, uint32 bytes);
void cpu_reads(const void *p, uint32 bytes);
void cpu_will_write(const void *p, uint32 bytes);

#define MAX_THREADS 8

// Runs fn(arg, t) on `threads` new DSP threads (t = 0 .. threads - 1) and
// waits for all; *us is the time from their common start to the last one's
// end. Returns 0 or an AEE error.
int run_threads(uint32 threads, void (*fn)(void *arg, uint32 t), void *arg, uint64 *us);

// Rows 32 * g0 .. 32 * g1 of W x for W Q4_0 in our layout of 32-row groups
// (see aether_dsp.c) and x quantized to Q8_0, `nb` blocks: the int8 values
// (32 per block), then the blocks' f32 scales, then the i32 sums of each
// block's values, 40 bytes per block. out[g] is group g's 32 results
// (added to what is there with `accumulate`), on thread t.
void q4_0_rows(const HVX_Vector *w, const char *xq, uint32 nb, HVX_Vector *out, uint32 g0, uint32 g1, int fetch, int accumulate, uint32 t);

// As q4_0_rows for a matrix in format fmt (dsp/qx_hvx.h's F_ enum, its
// layout there), two groups at a time.
void qx_rows(uint32 fmt, const HVX_Vector *w, const char *xq, uint32 nb, HVX_Vector *out, uint32 g0, uint32 g1, int fetch, int accumulate, uint32 t);
// The same for n (at most MAX_FEW) tokens' xs[i]: token i's group g into
// out[i · ostride + g] (any format, Q4_0 too).
void qx_rows_n(uint32 fmt, const HVX_Vector *w, const char *const *xs, uint32 n, uint32 nb, HVX_Vector *out, uint32 ostride, uint32 g0, uint32 g1, int fetch, int accumulate, uint32 t);

// Blocks b0 .. b1 of x (nb blocks in all) to Q8_0 in q4_0_rows's layout,
// as llama.cpp's quantize_row_q8_0_ref does (model.c).
void quantize_q8_0(const float *x, uint32 nb, uint32 b0, uint32 b1, char *xq);

// How q4_0_rows gets the weights: plain loads, l2fetch of the next two
// groups into the L2 while two are computed, or DMA of the next two into
// thread t's two slots in VTCM (falling back to l2fetch where they do not
// fit).
enum { FETCH_NONE, FETCH_L2, FETCH_DMA };

// Counted up at the start of every call that uses DMA (threads are new
// in each call, so their DMA chains start afresh).
extern uint32 dma_gen;

// 2D copy on thread t's DMA queue: `nrows` rows of `row_size` bytes, from
// `src` with `src_stride` to `dst` with `dst_stride` (all three in bytes).
// The source is read through L2, so stores this DSP just did (the KV
// cache) are visible; the destination bypasses L2 (it is VTCM). `row_size`
// and both strides must fit in 24 bits, `nrows` in 16, and `row_size` must
// not exceed either stride. The pointer is for `dma_wait_copy`.
void *dma_copy_2d(uint32 t, void *dst, const void *src, uint32 dst_stride, uint32 src_stride, uint32 row_size, uint32 nrows);
void *dma_copy_2d_from(uint32 t, void *dst, const void *src, uint32 dst_stride, uint32 src_stride, uint32 row_size, uint32 nrows, int cached);
void dma_wait_copy(void *desc);
// The same for one run of bytes (under 16 MB): through L2 if `cached`, else
// around it (weights: nothing on this DSP writes them).
void *dma_copy_1d(uint32 t, void *dst, const void *src, uint32 bytes, int cached);

// VTCM (all of it, held once asked for) and its size, or NULL. Only the
// calling thread may ask, before it starts workers; q4_0_rows uses what
// was got, and falls back to l2fetch without it.
char *vtcm_get(uint32 *bytes);
// The resource context it was got with (for HAP_compute_res_hmx_lock).
extern unsigned int vtcm_ctx;
// Held for the whole of a call that uses VTCM, the DMA rings (dma_gen) or
// HMX: calls run at once on their own FastRPC threads (the tests do), and
// would overwrite each other's data there.
void dsp_busy(void);
void dsp_free(void);

// out = X Wᵀ on HMX (hmx.c): W `rows` rows of nb blocks in our layout of
// format `fmt` (qx_hvx.h's F_ enum; each dequantizes to the same fp16
// tiles), X `tokens` rows of nb * 32 f32 (`x_stride` floats apart), out
// `tokens` rows `out_stride` floats apart (whole groups of 32 written;
// added to what is there with `accumulate`). X and W are rounded to fp16.
struct hmx_product {
    const HVX_Vector *w;
    uint32 rows, nb;
    const float *x;
    uint32 x_stride, tokens;
    float *out;
    uint32 out_stride;
    int accumulate;
    char *vtcm;  // from vtcm_get, 8 MB
    uint32 fmt;
    int fresh;  // the CPU has just written W: its DMA goes through L2
    int held;    // between hmx_begin and hmx_end (else it locks HMX itself)
    int packed;  // X's tiles are in VTCM already (hmx_pack on every thread)
};
// HMX for several products in a row on the calling thread (thread 0 of
// them): the lock and the output scales once. Returns 0 or an AEE error.
int hmx_begin(char *vtcm);
void hmx_end(void);
// Thread t's share of X into VTCM's activation tiles, for every product of
// this X until the next pack (p's x, x_stride, nb, tokens and vtcm). A
// barrier must follow before hmx_rows with `packed`.
void hmx_pack(const struct hmx_product *p, uint32 t, uint32 T);
// Whether X fits VTCM (up to ~320 tokens at nb 152) and a group's tiles a buffer.
int hmx_fits(uint32 nb, uint32 tokens);
// Called by all T threads at once (t = 0 .. T - 1, sharing `bar`), which
// have all finished when it returns. Returns 0 or an AEE error (thread 0).
// It uses each thread's DMA queue: the call counts dma_gen up first.
int hmx_rows(const struct hmx_product *p, uint32 t, uint32 T, qurt_barrier_t *bar);

// For a caller that lays out its own tiles (hmx.c describes them), between
// hmx_begin (whose output scales take 256 bytes at HMX_SCALES_AT) and
// hmx_end: one result tile, the sum over nb activation tiles times nb
// weight tiles. Streamed tiles must not cross the 4 MB boundary of VTCM.
#define HMX_SCALES_AT ((7u << 20) + 2048)
void hmx_tile_sum(const HVX_Vector *a, const HVX_Vector *wt, uint32 nb, HVX_Vector *o);

// What the model held by gemma.c lends a drafter (dflash.c): its last
// pass's tapped rows (ntaps · dim floats a token, up to `keep` tokens) and
// its output layer. Returns 0 when no model is loaded.
struct gemma_lent {
    const float *feats;
    uint32 dim, ntaps, keep, vocab;
    const HVX_Vector *cls;
    uint32 cls_fmt;
    int hmx;  // every matrix has HMX tiles
};
int gemma_lend(struct gemma_lent *l);

// Where thread t of `threads` starts in `groups` row groups: an even
// group, so groups pair up.
static inline uint32 pair_split(uint32 groups, uint32 t, uint32 threads) {
    return t == threads ? groups : (groups / 2 * t / threads) * 2;
}

#endif
