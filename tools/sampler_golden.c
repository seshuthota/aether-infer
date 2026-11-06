// Sampler goldens from llama.cpp's own samplers: the repetition / frequency /
// presence penalties and min-p applied to fixed logits, for
// crates/aether/src/model/sampler.rs to match.
//
//   cc -O1 -I$LLAMA/include -I$LLAMA/ggml/include tools/sampler_golden.c \
//      -L$LLAMA/build/bin -lllama -Wl,-rpath,$LLAMA/build/bin -o /tmp/sampler_golden
//   /tmp/sampler_golden > testdata/sampler/llamacpp.txt
//
// Per case, four lines:
//   case <last_n> <repeat> <freq> <present> <min_p>
//   history <ids accepted, oldest first>
//   logits <the input, one per token>
//   out <the logits after the chain; "x" for a token min-p removed>
// The chain is penalties then min-p (min_keep 1), llama.cpp's order.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "llama.h"

#define N_VOCAB 64

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static float next_logit(void) {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    uint32_t u = (uint32_t) ((rng * 0x2545F4914F6CDD1Dull) >> 32);
    return ((float) (u >> 8) / 16777216.0f) * 12.0f - 6.0f;  // [-6, 6)
}

static void run(int last_n, float repeat, float freq, float present, float min_p, const int * hist, int n_hist) {
    float logits[N_VOCAB];
    for (int i = 0; i < N_VOCAB; i++) logits[i] = next_logit();
    // One token at exactly 0, to cover the `logit <= 0` branch's edge.
    logits[7] = 0.0f;

    llama_token_data data[N_VOCAB];
    for (int i = 0; i < N_VOCAB; i++) data[i] = (llama_token_data) { i, logits[i], 0.0f };
    llama_token_data_array cur = { data, N_VOCAB, -1, false };

    struct llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_penalties(N_VOCAB, last_n, repeat, freq, present));
    llama_sampler_chain_add(chain, llama_sampler_init_min_p(min_p, 1));
    for (int i = 0; i < n_hist; i++) llama_sampler_accept(chain, hist[i]);
    llama_sampler_apply(chain, &cur);

    printf("case %d %.9g %.9g %.9g %.9g\nhistory", last_n, repeat, freq, present, min_p);
    for (int i = 0; i < n_hist; i++) printf(" %d", hist[i]);
    printf("\nlogits");
    for (int i = 0; i < N_VOCAB; i++) printf(" %.9g", logits[i]);
    printf("\nout");
    for (int i = 0; i < N_VOCAB; i++) {
        int kept = -1;
        for (size_t j = 0; j < cur.size; j++)
            if (cur.data[j].id == i) kept = (int) j;
        if (kept < 0) printf(" x");
        else printf(" %.9g", cur.data[kept].logit);
    }
    printf("\n");
    llama_sampler_free(chain);
}

int main(void) {
    // Repeats inside and outside a window of 8; token 7 (logit 0) repeated.
    static const int hist[] = { 3, 7, 7, 12, 3, 40, 3, 63, 0, 12, 12, 12, 7, 5, 9, 3 };
    int n = sizeof hist / sizeof hist[0];
    run(64, 1.3f, 0.0f, 0.0f, 0.0f, hist, n);   // repetition only
    run(64, 1.0f, 0.25f, 0.0f, 0.0f, hist, n);  // frequency only
    run(64, 1.0f, 0.0f, 0.6f, 0.0f, hist, n);   // presence only
    run(8, 1.1f, 0.1f, 0.4f, 0.0f, hist, n);    // all three, last 8 only
    run(64, 1.0f, 0.0f, 0.0f, 0.05f, hist, n);  // min-p only
    run(64, 1.0f, 0.0f, 0.0f, 0.3f, hist, 0);   // min-p, no history
    run(16, 1.5f, 0.3f, 0.2f, 0.1f, hist, n);   // penalties, then min-p
    run(0, 1.5f, 0.3f, 0.2f, 0.0f, hist, n);    // last_n 0: penalties off
    return 0;
}
