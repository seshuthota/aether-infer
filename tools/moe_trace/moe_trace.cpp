// plans/minicpm5-moe.md M0a: the routing trace of a MoE model, from llama.cpp.
//
// Runs a chat through llama.cpp (the reference, not our engine) and records,
// for every token the model processes (prompt and generated), each MoE
// layer's chosen experts (`ffn_moe_topk-<l>`) and each layer's hidden state
// before its FFN norm (`ffn_inp-<l>`, as f16), through the eval callback.
// The analysis is offline (tools/moe_trace/analyze.py).
//
// Build (against a build of the local llama.cpp source at b12902 or later,
// which knows `minicpm5_moe`; here `build-b12902/`, LLAMA_CPP=~/llama.cpp):
//   g++ -O2 -std=c++17 -Wno-deprecated-declarations tools/moe_trace/moe_trace.cpp \
//       -I$LLAMA_CPP/include -I$LLAMA_CPP/ggml/include \
//       -L$LLAMA_CPP/build-b12902/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA_CPP/build-b12902/bin \
//       -o hostdata/minicpm5/moe_trace
//
// Input: a chat file of segments written by tools/moe_trace/chats.py, in
// little-endian u32: n_segments, then per segment n_tokens and the ids.
// Segment 0 is the first prompt; each later one is the next user turn. After
// every segment the model generates (seeded sampling) until an end-of-generation
// token or `max_gen`; if it stops at `max_gen`, `im_end` is appended (fed) before
// the next segment, as the chat template would close the turn.
//
//   moe_trace MODEL CHAT.bin OUT_DIR MAX_GEN SEED IM_END_ID [THREADS]
//
// Output in OUT_DIR: tokens.i32 [N], phase.u8 [N] (0 prompt, 1 generated, 2
// the appended im_end), topk.u8 [N, n_layer, k] (255 for dense layers),
// hid.f16 [N, n_layer, n_embd], meta.json, text.txt.

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Trace {
    int n_layer = 0, n_embd = 0, k = 0;
    // per layer, appended in token order within one llama_decode call
    std::vector<std::vector<uint8_t>> topk;   // [tokens * k]
    std::vector<std::vector<ggml_fp16_t>> hid;  // [tokens * n_embd]
    std::vector<uint8_t> buf;
};

static bool starts(const char * s, const char * p) { return strncmp(s, p, strlen(p)) == 0; }

// MOE_TRACE_DUMP="ffn_out-0,attn_norm-1,...": those tensors, every token's
// row as f32, appended to OUT_DIR/<name>.f32 (for comparing an engine's
// intermediate values with llama.cpp's).
static std::string g_dump_dir;
static bool want_dump(const char * name) {
    const char * list = getenv("MOE_TRACE_DUMP");
    if (!list) return false;
    const std::string l = std::string(",") + list + ",";
    return l.find(std::string(",") + name + ",") != std::string::npos;
}

static void dump(struct ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32) { fprintf(stderr, "dump %s: type %d, not f32\n", t->name, t->type); return; }
    std::vector<uint8_t> b(ggml_nbytes(t));
    ggml_backend_tensor_get(t, b.data(), 0, b.size());
    FILE * f = fopen((g_dump_dir + "/" + t->name + ".f32").c_str(), "ab");
    if (ggml_is_contiguous(t)) {
        fwrite(b.data(), 4, ggml_nelements(t), f);
    } else {
        for (int64_t j = 0; j < t->ne[1]; j++) fwrite(b.data() + j * t->nb[1], 4, t->ne[0], f);
    }
    fclose(f);
}

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    auto * tr = (Trace *) ud;
    const char * name = t->name;
    const bool want_topk = starts(name, "ffn_moe_topk-");
    const bool want_hid = starts(name, "ffn_inp-");
    const bool want_d = want_dump(name);
    if (ask) return want_topk || want_hid || want_d;
    if (want_d) dump(t);
    if (!want_topk && !want_hid) return true;
    const int il = atoi(strchr(name, '-') + 1);
    const size_t nb = ggml_nbytes(t);
    tr->buf.resize(nb);
    ggml_backend_tensor_get(t, tr->buf.data(), 0, nb);
    const int64_t n_tok = t->ne[1];
    if (want_topk) {
        if (t->type != GGML_TYPE_I32 || t->ne[0] != tr->k) {
            fprintf(stderr, "unexpected %s: type %d ne0 %lld\n", name, t->type, (long long) t->ne[0]);
            exit(1);
        }
        for (int64_t j = 0; j < n_tok; j++) {
            for (int e = 0; e < tr->k; e++) {
                int32_t v;
                memcpy(&v, tr->buf.data() + j * t->nb[1] + e * t->nb[0], 4);
                tr->topk[il].push_back((uint8_t) v);
            }
        }
    } else {
        if (t->type != GGML_TYPE_F32 || t->ne[0] != tr->n_embd) {
            fprintf(stderr, "unexpected %s: type %d ne0 %lld\n", name, t->type, (long long) t->ne[0]);
            exit(1);
        }
        auto & h = tr->hid[il];
        const size_t at = h.size();
        h.resize(at + n_tok * tr->n_embd);
        for (int64_t j = 0; j < n_tok; j++) {
            ggml_fp32_to_fp16_row((const float *) (tr->buf.data() + j * t->nb[1]), h.data() + at + j * tr->n_embd, tr->n_embd);
        }
    }
    return true;
}

static std::vector<std::vector<int32_t>> read_chat(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    uint32_t n;
    std::vector<std::vector<int32_t>> segs;
    if (fread(&n, 4, 1, f) != 1) exit(1);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t m;
        if (fread(&m, 4, 1, f) != 1) exit(1);
        std::vector<int32_t> s(m);
        if (fread(s.data(), 4, m, f) != m) exit(1);
        segs.push_back(s);
    }
    fclose(f);
    return segs;
}

int main(int argc, char ** argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s MODEL CHAT.bin OUT_DIR MAX_GEN SEED IM_END_ID [THREADS]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const auto segs = read_chat(argv[2]);
    const std::string out = argv[3];
    g_dump_dir = out;
    const int max_gen = atoi(argv[4]);
    const uint32_t seed = (uint32_t) atoi(argv[5]);
    const llama_token im_end = atoi(argv[6]);
    const int threads = argc > 7 ? atoi(argv[7]) : 8;

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);

    Trace tr;
    tr.n_layer = llama_model_n_layer(model);
    tr.n_embd = llama_model_n_embd(model);
    tr.k = 16;
    tr.topk.resize(tr.n_layer);
    tr.hid.resize(tr.n_layer);

    size_t total = 0;
    for (auto & s : segs) total += s.size() + max_gen + 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (total + 64);
    cp.n_batch = 256;
    cp.n_ubatch = 256;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &tr;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;

    auto sp = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sp);
    // generation_config.json: temperature 1.0, top_p 0.95
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.95f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(1.0f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));

    std::vector<int32_t> tokens;
    std::vector<uint8_t> phase;
    std::string text;
    int pos = 0;
    llama_batch batch = llama_batch_init(256, 0, 1);

    // feeds `ids` (all outputs on, so the last layer's rows are not dropped)
    auto feed = [&](const std::vector<int32_t> & ids, uint8_t ph) {
        for (size_t i = 0; i < ids.size(); i += 256) {
            batch.n_tokens = 0;
            for (size_t j = i; j < ids.size() && j < i + 256; j++) {
                const int b = batch.n_tokens++;
                batch.token[b] = ids[j];
                batch.pos[b] = pos++;
                batch.n_seq_id[b] = 1;
                batch.seq_id[b][0] = 0;
                batch.logits[b] = 1;
                tokens.push_back(ids[j]);
                phase.push_back(ph);
            }
            if (llama_decode(ctx, batch)) { fprintf(stderr, "decode failed\n"); exit(1); }
        }
    };
    auto piece = [&](llama_token t) {
        char b[256];
        const int n = llama_token_to_piece(vocab, t, b, sizeof b, 0, true);
        return n > 0 ? std::string(b, n) : std::string();
    };

    for (size_t si = 0; si < segs.size(); si++) {
        for (auto t : segs[si]) text += piece(t);
        feed(segs[si], 0);
        llama_token last = -1;
        for (int g = 0; g < max_gen; g++) {
            const llama_token t = llama_sampler_sample(smpl, ctx, -1);
            text += piece(t);
            last = t;
            feed({t}, 1);
            if (llama_vocab_is_eog(vocab, t)) break;
        }
        if (last < 0 || !llama_vocab_is_eog(vocab, last)) {
            text += piece(im_end);
            feed({im_end}, 2);
        }
        fprintf(stderr, "segment %zu: %zu tokens so far\n", si, tokens.size());
    }

    // checks: every layer saw every token
    const size_t N = tokens.size();
    for (int l = 0; l < tr.n_layer; l++) {
        if (tr.hid[l].size() != N * tr.n_embd) {
            fprintf(stderr, "layer %d: %zu hidden rows for %zu tokens\n", l, tr.hid[l].size() / tr.n_embd, N);
            return 1;
        }
        if (!tr.topk[l].empty() && tr.topk[l].size() != N * tr.k) {
            fprintf(stderr, "layer %d: %zu topk rows for %zu tokens\n", l, tr.topk[l].size() / tr.k, N);
            return 1;
        }
    }

    auto wr = [&](const std::string & name, const void * p, size_t n) {
        FILE * f = fopen((out + "/" + name).c_str(), "wb");
        if (!f || fwrite(p, 1, n, f) != n) { perror(name.c_str()); exit(1); }
        fclose(f);
    };
    wr("tokens.i32", tokens.data(), N * 4);
    wr("phase.u8", phase.data(), N);
    std::vector<uint8_t> topk(N * tr.n_layer * tr.k, 255);
    std::vector<ggml_fp16_t> hid(N * tr.n_layer * tr.n_embd);
    for (size_t i = 0; i < N; i++) {
        for (int l = 0; l < tr.n_layer; l++) {
            if (!tr.topk[l].empty()) memcpy(&topk[(i * tr.n_layer + l) * tr.k], &tr.topk[l][i * tr.k], tr.k);
            memcpy(&hid[(i * tr.n_layer + l) * tr.n_embd], &tr.hid[l][i * tr.n_embd], tr.n_embd * 2);
        }
    }
    wr("topk.u8", topk.data(), topk.size());
    wr("hid.f16", hid.data(), hid.size() * 2);
    wr("text.txt", text.data(), text.size());
    char meta[256];
    const int n = snprintf(meta, sizeof meta, "{\"n_tokens\": %zu, \"n_layer\": %d, \"n_embd\": %d, \"k\": %d, \"max_gen\": %d, \"seed\": %u}\n", N,
                           tr.n_layer, tr.n_embd, tr.k, max_gen, seed);
    wr("meta.json", meta, n);

    llama_perf_context_print(ctx);
    llama_batch_free(batch);
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
