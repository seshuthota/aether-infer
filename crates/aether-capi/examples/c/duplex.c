/* Pushes a 16 kHz mono WAV through aether_duplex_* exactly as an app would, and prints
 * the turns as the CLI's --json writes them (crates/aether-capi/include/aether.h):
 *   cc -O2 -Iinclude examples/c/duplex.c -Ltarget/release -laether -o duplex
 *   LD_LIBRARY_PATH=target/release ./duplex MODEL MMPROJ SIDECAR IN.wav [CORES] [auto|cpu|gpu|dsp:DIR]
 * The model, the sidecar and the clip are the reference's non-commercial duplex release
 * (docs/duplex.md); this is a smoke test of the ABI, not a shipped program. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "aether.h"

static uint16_t u16le(const unsigned char *b) { return (uint16_t)(b[0] | (b[1] << 8)); }
static uint32_t u32le(const unsigned char *b) { return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24); }

/* The data chunk of a mono 16-bit PCM WAV at 16 kHz, as floats in [-1, 1]. */
static float *read_wav(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long len = ftell(f);
    rewind(f);
    unsigned char *b = malloc((size_t)len);
    if (!b || fread(b, 1, (size_t)len, f) != (size_t)len) { free(b); fclose(f); return NULL; }
    fclose(f);
    if (len < 12 || memcmp(b, "RIFF", 4) || memcmp(b + 8, "WAVE", 4)) {
        fprintf(stderr, "%s: not a WAV file\n", path);
        free(b);
        return NULL;
    }
    const unsigned char *data = NULL;
    size_t dlen = 0, at = 12;
    unsigned channels = 0, bits = 0;
    uint32_t rate = 0;
    while (at + 8 <= (size_t)len) {
        const unsigned char *id = b + at, *body = b + at + 8;
        uint32_t size = u32le(b + at + 4);
        if (!memcmp(id, "fmt ", 4)) {
            channels = u16le(body + 2);
            rate = u32le(body + 4);
            bits = u16le(body + 14);
        } else if (!memcmp(id, "data", 4)) {
            data = body;
            dlen = size;
        }
        at += 8 + size + (size & 1);
    }
    if (!data || channels != 1 || rate != 16000 || bits != 16) {
        fprintf(stderr, "%s: %u channels, %u Hz, %u bits; 16 kHz mono 16-bit\n", path, channels, rate, bits);
        free(b);
        return NULL;
    }
    size_t count = dlen / 2;
    float *x = malloc(count * sizeof(float));
    for (size_t i = 0; x && i < count; i++) x[i] = (int16_t)u16le(data + 2 * i) / 32768.0f;
    free(b);
    *n = count;
    return x;
}

/* The number after `"key":` in an event, 0 for null or a missing key. */
static int number(const char *json, const char *key, double *out) {
    char pat[32];
    snprintf(pat, sizeof pat, "\"%s\":", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    if (!strncmp(p, "null", 4)) return 0;
    *out = strtod(p, NULL);
    return 1;
}

static struct {
    int open;
    unsigned start;
    unsigned long samples;
    unsigned tokens[8192];
    size_t n_tokens;
} answer;

static int on_event(const char *event, const float *pcm, size_t n, void *user) {
    (void)pcm;
    AetherDuplex *d = user;
    double v;
    if (strstr(event, "\"type\":\"text\"")) {
        if (answer.open && number(event, "token", &v) && answer.n_tokens < sizeof answer.tokens / sizeof answer.tokens[0]) {
            answer.tokens[answer.n_tokens++] = (unsigned)v;
        }
    } else if (strstr(event, "\"type\":\"audio\"")) {
        if (answer.open) answer.samples += n;
    } else if (strstr(event, "\"type\":\"turn_start\"")) {
        if (!strstr(event, "\"backchannel\":true") && number(event, "frame", &v)) {
            answer.open = 1;
            answer.start = (unsigned)v;
            answer.samples = 0;
            answer.n_tokens = 0;
        }
    } else if (strstr(event, "\"type\":\"turn_end\"")) {
        if (!strstr(event, "\"backchannel\":true") && answer.open) {
            unsigned frames = (unsigned)((answer.samples + 1919) / 1920);
            double end = answer.start + frames;
            number(event, "end", &end);
            size_t need = 0;
            aether_duplex_detokenize(d, answer.tokens, answer.n_tokens, NULL, 0, &need);
            char *text = calloc(need + 1, 1);
            if (text && aether_duplex_detokenize(d, answer.tokens, answer.n_tokens, text, need, &need) != AETHER_OK) {
                fprintf(stderr, "detokenize: %s\n", aether_last_error());
            }
            printf("turn %.2f-%.2f s, %u frames: %s\n", answer.start * 0.08, end * 0.08, frames, text ? text : "");
            free(text);
            answer.open = 0;
        }
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s MODEL MMPROJ SIDECAR IN.wav [CORES] [auto|cpu|gpu|dsp:DIR]\n", argv[0]);
        return 2;
    }
    size_t n = 0;
    float *samples = read_wav(argv[4], &n);
    if (!samples) return 1;
    AetherDuplexOptions o;
    aether_duplex_options_default(&o);
    o.context = 8192;
    o.kv_cache = AETHER_KV_F16;
    o.cores = argc > 5 ? argv[5] : NULL;
    const char *dev = argc > 6 ? argv[6] : "auto";
    if (!strcmp(dev, "cpu")) o.device = AETHER_DUPLEX_CPU;
    else if (!strcmp(dev, "gpu")) o.device = AETHER_DUPLEX_GPU;
    else if (!strncmp(dev, "dsp:", 4)) { o.device = AETHER_DUPLEX_DSP; o.dsp_dir = dev + 4; }
    else if (strcmp(dev, "auto")) { fprintf(stderr, "device %s: auto, cpu, gpu or dsp:DIR\n", dev); free(samples); return 2; }
    AetherDuplex *d = NULL;
    if (aether_duplex_open(argv[1], argv[2], argv[3], &o, &d) != AETHER_OK) {
        fprintf(stderr, "open: %s\n", aether_last_error());
        free(samples);
        return 1;
    }
    for (size_t at = 0; at < n; at += 1280) {
        size_t take = n - at < 1280 ? n - at : 1280;
        if (aether_duplex_push(d, samples + at, take, on_event, d) != AETHER_OK) {
            fprintf(stderr, "push: %s\n", aether_last_error());
            aether_duplex_close(d);
            free(samples);
            return 1;
        }
    }
    if (aether_duplex_finish(d, on_event, d) != AETHER_OK) {
        fprintf(stderr, "finish: %s\n", aether_last_error());
    }
    static const char *ended[] = {"audio ended", "closed by the model", "context full", "stopped"};
    int why = aether_duplex_ended(d);
    static const char *devices[] = {"?", "cpu", "gpu", "dsp"};
    int on = aether_duplex_device(d);
    printf("frames %u, positions %u of %u, %s, on the %s\n", aether_duplex_frame(d), aether_duplex_positions(d), aether_duplex_context(d),
           why >= 0 && why <= 3 ? ended[why] : "?", on >= 1 && on <= 3 ? devices[on] : "?");
    aether_duplex_close(d);
    free(samples);
    return 0;
}
