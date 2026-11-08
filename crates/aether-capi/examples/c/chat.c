/* A two-turn chat through crates/aether-capi/include/aether.h, as a chat app runs one:
 * check the conversation's length, send it, append the reply and the next
 * user message, send it again; the second turn reuses the first's cache.
 *   cc -O2 -Iinclude examples/c/chat.c -Ltarget/release -laether -o chat
 *   LD_LIBRARY_PATH=target/release ./chat MODEL.gguf [cores] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "aether.h"

#define MAX_SEQ 1024
#define MAX_TOKENS 64

struct reply {
    char *text;
    size_t len;
};

static int collect(const uint8_t *bytes, size_t len, void *user) {
    struct reply *r = user;
    char *t = realloc(r->text, r->len + len + 1);
    if (!t) return 0;
    memcpy(t + r->len, bytes, len);
    r->text = t;
    r->len += len;
    t[r->len] = 0;
    fwrite(bytes, 1, len, stdout);
    fflush(stdout);
    return 1;
}

static const char *finish_name(int finish) {
    switch (finish) {
    case AETHER_FINISH_EOG: return "end of turn";
    case AETHER_FINISH_STOP: return "stop string";
    case AETHER_FINISH_CANCELLED: return "cancelled";
    default: return "length";
    }
}

/* One turn: the length check, the reply, its stats. */
static int turn(AetherSession *s, const AetherMessage *msgs, size_t n, struct reply *r) {
    size_t len = 0;
    if (aether_chat_prompt_len(s, msgs, n, &len) != AETHER_OK) return 1;
    if (len + MAX_TOKENS > aether_n_ctx(s)) {
        fprintf(stderr, "the conversation (%zu tokens) no longer fits; drop old turns\n", len);
        return 1;
    }
    AetherStatsV2 st = {.size = sizeof st};
    if (aether_chat(s, msgs, n, 0.0f, 0.9f, MAX_TOKENS, 1, collect, r, &st) != AETHER_OK) return 1;
    printf("\n[%zu prompt tokens: %u reused, %u run in %.1f ms; %u reply tokens; ended by %s]\n", len, st.reused_tokens,
           st.prefill_tokens, st.prefill_ms, st.reply_tokens, finish_name(st.finish));
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s MODEL.gguf [CORES]\n", argv[0]); return 2; }
    AetherSession *s = NULL;
    if (aether_open(argv[1], argc > 2 ? argv[2] : NULL, MAX_SEQ, &s) != AETHER_OK) {
        fprintf(stderr, "open: %s\n", aether_last_error());
        return 1;
    }
    struct reply first = {0}, second = {0};
    AetherMessage msgs[3] = {{AETHER_ROLE_USER, "Name a colour."}};
    int code = turn(s, msgs, 1, &first);
    if (code == 0) {
        msgs[1] = (AetherMessage){AETHER_ROLE_ASSISTANT, first.text ? first.text : ""};
        msgs[2] = (AetherMessage){AETHER_ROLE_USER, "Another one."};
        code = turn(s, msgs, 3, &second);
    }
    if (code != 0) fprintf(stderr, "chat: %s\n", aether_last_error());
    free(first.text);
    free(second.text);
    aether_close(s);
    return code;
}
