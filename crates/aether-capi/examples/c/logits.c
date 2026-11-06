/* A greedy loop of your own through the low-level calls: tokenize, eval,
 * argmax, eval the new token, detokenize. The same text as aether_generate
 * at temperature 0 (for llama2.c's stories15M, llama2.c's own greedy run).
 *   cc -O2 -Iinclude examples/c/logits.c -Ltarget/release -laether -o logits
 *   LD_LIBRARY_PATH=target/release ./logits MODEL "prompt" [n_new] */
#include <stdio.h>
#include <stdlib.h>
#include "aether.h"

static int fail(const char *what, AetherSession *s) {
    fprintf(stderr, "%s: %s\n", what, aether_last_error());
    aether_close(s);
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL PROMPT [N_NEW]\n", argv[0]); return 2; }
    int n_new = argc > 3 ? atoi(argv[3]) : 32;
    AetherSession *s = NULL;
    if (aether_open(argv[1], NULL, 512, &s) != AETHER_OK) return fail("open", NULL);
    printf("aether %s\n", aether_version());

    size_t n = 0;
    aether_tokenize(s, argv[2], NULL, 0, &n); /* asks for the count */
    uint32_t *ids = malloc((n + n_new) * sizeof *ids);
    if (aether_tokenize(s, argv[2], ids, n, &n) != AETHER_OK) return fail("tokenize", s);

    uint32_t vocab = aether_vocab_size(s);
    float *logits = malloc(vocab * sizeof *logits);
    if (aether_eval(s, ids, n, 0, logits, vocab) != AETHER_OK) return fail("eval", s);
    size_t len = n;
    for (int i = 0; i < n_new; i++) {
        uint32_t best = 0;
        for (uint32_t t = 1; t < vocab; t++)
            if (logits[t] > logits[best]) best = t;
        ids[len++] = best;
        if (aether_eval(s, &best, 1, (uint32_t)(len - 1), logits, vocab) != AETHER_OK) return fail("eval", s);
    }

    size_t bytes = 0;
    aether_detokenize(s, ids, len, NULL, 0, &bytes);
    uint8_t *text = malloc(bytes);
    if (aether_detokenize(s, ids, len, text, bytes, &bytes) != AETHER_OK) return fail("detokenize", s);
    fwrite(text, 1, bytes, stdout);
    printf("\n");
    free(text); free(logits); free(ids);
    aether_close(s);
    return 0;
}
