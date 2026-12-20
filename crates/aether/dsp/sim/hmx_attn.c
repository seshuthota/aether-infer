// Runs a prompt's attention on HMX (dsp/hmx_attn.h) on the Hexagon
// simulator, which has the matrix unit and VTCM, for
// sim_hmx_attention_matches_numpy (src/kernels/hexagon.rs).
//
//   hmx_attn Q K V OUT nt nh nkv hs pos0 npos window T
//
// The arguments are dsp/sim/gemma_attn.c's; OUT: nt × nh × hs outputs; T:
// hardware threads (at most 4: the simulator has HVX for no more), 0
// driving HMX (as dsp/gemma.c's).
#include <hexagon_standalone.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../hmx_attn.h"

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

// The simulated core's 8 MB of VTCM, mapped one to one, and HMX on.
static char *vtcm_on(void) {
    uint32 cfg, page;
    asm volatile("%0 = cfgbase" : "=r"(cfg));
    asm volatile("%0 = memw_phys(%1, %2)" : "=r"(page) : "r"(0x38), "r"(cfg << 5));
    char *v = (char *) (page << 16);
    for (uint32 at = 0; at < 8u << 20; at += 1u << 20) add_translation(v + at, v + at, 6);
    uint32 ssr;
    asm volatile("%0 = ssr" : "=r"(ssr));
    ssr |= 1u << 26;
    asm volatile("ssr = %0\n isync" : : "r"(ssr));
    HVX_Vector *sc = (HVX_Vector *) (v + HA_OUT_AT + HA_TILE);
    sc[0] = Q6_V_vsplat_R(0x3c00), sc[1] = Q6_V_vzero();
    asm volatile("bias = mxmem2(%0)" : : "r"(sc) : "memory");
    return v;
}

// The threads' barrier: spinning, on a generation count.
static struct {
    uint32 T, in, gen;
} bar;

static void bar_wait(void *b) {
    (void) b;
    uint32 gen = __atomic_load_n(&bar.gen, __ATOMIC_SEQ_CST);
    if (__atomic_add_fetch(&bar.in, 1, __ATOMIC_SEQ_CST) == bar.T) {
        __atomic_store_n(&bar.in, 0, __ATOMIC_SEQ_CST);
        __atomic_add_fetch(&bar.gen, 1, __ATOMIC_SEQ_CST);
        return;
    }
    while (__atomic_load_n(&bar.gen, __ATOMIC_SEQ_CST) == gen) asm volatile("pause(#8)");
}

static struct hattn job;
static void worker(void *t) {
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    hattn_run(&job, (uint32) t, bar.T);
    SIM_RELEASE_HVX;
}

int main(int argc, char **argv) {
    if (argc != 13) {
        printf("usage: see the head of dsp/sim/hmx_attn.c\n");
        return 1;
    }
    uint32 nt = atoi(argv[5]), nh = atoi(argv[6]), nkv = atoi(argv[7]), hs = atoi(argv[8]);
    uint32 pos0 = atoi(argv[9]), npos = atoi(argv[10]), window = atoi(argv[11]), T = atoi(argv[12]);
    uint32 kv = nkv * hs, grp = nh / nkv;
    if (hs % 64 || hs > 512 || pos0 + nt > npos || nh % nkv || T < 1 || T > 4) {
        printf("bad shape\n");
        return 1;
    }
    float *q = load(argv[1], nt * nh * hs), *k = load(argv[2], npos * kv), *v = load(argv[3], npos * kv);
    uint32 S = (npos + 63) / 64 * 64;
    if ((S & (S - 1)) == 0) S += 64;
    // Everything the softmax must mask is set high first.
    uint16 *kt = memalign(128, (size_t) kv * S * 2), *vc = memalign(128, (size_t) npos * kv * 2);
    for (size_t i = 0; i < (size_t) kv * S; i++) kt[i] = 0x5640;
    for (uint32 p = 0; p < npos; p++)
        for (uint32 e = 0; e < kv; e++) {
            kt[(size_t) e * S + p] = f32_to_f16_bits(k[(size_t) p * kv + e]);
            vc[(size_t) p * kv + e] = f32_to_f16_bits(v[(size_t) p * kv + e]);
        }
    float *out = memalign(128, (size_t) nt * nh * hs * 4);
    char *vtcm = vtcm_on();
    static float rs[HA_ROWS];
    static char stacks[4][16384] __attribute__((aligned(128)));
    bar.T = T;
    const uint32 per = HA_ROWS / grp;
    for (uint32 kvh = 0; kvh < nkv; kvh++)
        for (uint32 i = 0; i < nt; i += per) {
            uint32 n = nt - i < per ? nt - i : per;
            job = (struct hattn) {kt + (size_t) kvh * hs * S, vc + kvh * hs, hs, kv, S, q + ((size_t) i * nh + kvh * grp) * hs,
                out + ((size_t) i * nh + kvh * grp) * hs, nh * hs, nh * hs, grp, n, pos0 + i, window, vtcm, rs, bar_wait, NULL};
            if (!hattn_fits(grp * n, ha_len(&job), hs)) {
                printf("does not fit\n");
                return 1;
            }
            for (uint32 t = 1; t < T; t++) thread_create(worker, stacks[t] + sizeof(stacks[t]) - 128, t, (void *) t);
            hattn_run(&job, 0, T);
            for (uint32 t = 1; t < T; t++) thread_join(1 << t);
        }
    FILE *f = fopen(argv[4], "wb");
    if (!f || fwrite(out, 4, (size_t) nt * nh * hs, f) != (size_t) nt * nh * hs) {
        printf("cannot write %s\n", argv[4]);
        return 1;
    }
    fclose(f);
    printf("ok\n");
    return 0;
}
