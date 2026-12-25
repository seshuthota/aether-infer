/* JNI shim: exposes crates/aether-capi/include/aether.h to dev.aether.Aether.
 *
 * Strings arrive as byte[] of UTF-8 (Kotlin's String.toByteArray()), not
 * jstring: JNI's GetStringUTFChars gives "modified UTF-8", which encodes
 * emoji and NUL differently from the real UTF-8 the engine expects.
 * Errors become a dev.aether.AetherException (an IOException) carrying
 * aether_last_error() and aether_last_error_code(). */
#include <jni.h>
#include <stdlib.h>
#include <string.h>
#include "aether.h"

/* A NUL-terminated copy of a byte[] (caller frees), or NULL for null. */
static char *cstr(JNIEnv *env, jbyteArray a) {
    if (!a) return NULL;
    jsize n = (*env)->GetArrayLength(env, a);
    char *s = malloc((size_t)n + 1);
    (*env)->GetByteArrayRegion(env, a, 0, n, (jbyte *)s);
    s[n] = 0;
    return s;
}

/* A dev.aether.AetherException with the failure's code (an IOException). */
static void throw_error(JNIEnv *env) {
    jclass c = (*env)->FindClass(env, "dev/aether/AetherException");
    jmethodID init = c ? (*env)->GetMethodID(env, c, "<init>", "(ILjava/lang/String;)V") : NULL;
    jstring msg = init ? (*env)->NewStringUTF(env, aether_last_error()) : NULL;
    jobject e = msg ? (*env)->NewObject(env, c, init, (jint)aether_last_error_code(), msg) : NULL;
    if (e) {
        (*env)->Throw(env, (jthrowable)e);
        return;
    }
    /* The class missing (a minified app without the AAR's rules): the old IOException. */
    (*env)->ExceptionClear(env);
    (*env)->ThrowNew(env, (*env)->FindClass(env, "java/io/IOException"), aether_last_error());
}

JNIEXPORT jlong JNICALL
Java_dev_aether_Aether_nativeOpen(JNIEnv *env, jclass cls, jbyteArray path, jbyteArray cores, jint max_seq, jint kv_cache) {
    (void)cls;
    char *p = cstr(env, path), *c = cstr(env, cores);
    AetherSession *s = NULL;
    /* kv_cache < 0: the library's default format. */
    int code = kv_cache < 0 ? aether_open(p, c, (uint32_t)max_seq, &s) : aether_open_kv(p, c, (uint32_t)max_seq, kv_cache, &s);
    free(p);
    free(c);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)s;
}

/* aether_open_loops: nativeOpen for a looped model (Dory2), loops 1 to 4 or 0 for the file's own count. */
JNIEXPORT jlong JNICALL
Java_dev_aether_Aether_nativeOpenLoops(JNIEnv *env, jclass cls, jbyteArray path, jbyteArray cores, jint max_seq, jint kv_cache, jint loops) {
    (void)cls;
    char *p = cstr(env, path), *c = cstr(env, cores);
    AetherSession *s = NULL;
    int code = aether_open_loops(p, c, (uint32_t)max_seq, kv_cache, (uint32_t)loops, &s);
    free(p);
    free(c);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)s;
}

/* aether_open_loops_dsp: the same with the prompts' products on the DSP. */
JNIEXPORT jlong JNICALL
Java_dev_aether_Aether_nativeOpenLoopsDsp(JNIEnv *env, jclass cls, jbyteArray path, jbyteArray dir, jbyteArray cores, jint max_seq,
                                          jint kv_cache, jint loops) {
    (void)cls;
    char *p = cstr(env, path), *d = cstr(env, dir), *c = cstr(env, cores);
    AetherSession *s = NULL;
    int code = aether_open_loops_dsp(p, d, c, (uint32_t)max_seq, kv_cache, (uint32_t)loops, &s);
    free(p);
    free(d);
    free(c);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)s;
}

/* aether_loops: a looped model's loops a token, 0 for a model without loops. */
JNIEXPORT jint JNICALL
Java_dev_aether_Aether_nativeLoops(JNIEnv *env, jclass cls, jlong handle) {
    (void)cls;
    int loops = aether_loops((const AetherSession *)(intptr_t)handle);
    if (loops < 0) throw_error(env);
    return loops;
}

JNIEXPORT void JNICALL
Java_dev_aether_Aether_nativeSetLoops(JNIEnv *env, jclass cls, jlong handle, jint loops) {
    (void)cls;
    if (aether_set_loops((AetherSession *)(intptr_t)handle, (uint32_t)loops) != AETHER_OK) throw_error(env);
}

JNIEXPORT jlong JNICALL
Java_dev_aether_Aether_nativeOpenExperts(JNIEnv *env, jclass cls, jbyteArray path, jbyteArray cores, jint max_seq, jint kv_cache,
                                         jlong expert_cache_bytes, jbyteArray expert_pack, jbyteArray expert_predictor) {
    (void)cls;
    char *p = cstr(env, path), *c = cstr(env, cores), *k = cstr(env, expert_pack), *r = cstr(env, expert_predictor);
    AetherSession *s = NULL;
    int code = aether_open_experts(p, c, (uint32_t)max_seq, kv_cache, (uint64_t)expert_cache_bytes, k, r, &s);
    free(p);
    free(c);
    free(k);
    free(r);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)s;
}

JNIEXPORT void JNICALL
Java_dev_aether_Aether_nativePackExperts(JNIEnv *env, jclass cls, jbyteArray model, jbyteArray out) {
    (void)cls;
    char *m = cstr(env, model), *o = cstr(env, out);
    int code = aether_pack_experts(m, o);
    free(m);
    free(o);
    if (code != AETHER_OK) throw_error(env);
}

/* The expert cache's counts as a long[7] (hits, misses, prefetched, bytes read, cancelled,
 * wait ns, skipped), or null for a session without one. */
JNIEXPORT jlongArray JNICALL
Java_dev_aether_Aether_nativeExpertCacheStats(JNIEnv *env, jclass cls, jlong handle) {
    (void)cls;
    AetherExpertStats x;
    if (aether_expert_cache_stats((const AetherSession *)(intptr_t)handle, &x) != AETHER_OK) return NULL;
    jlong v[7] = {(jlong)x.hits, (jlong)x.misses, (jlong)x.prefetched, (jlong)x.bytes_read, (jlong)x.cancelled, (jlong)x.wait_ns, (jlong)x.skipped};
    jlongArray out = (*env)->NewLongArray(env, 7);
    if (out) (*env)->SetLongArrayRegion(env, out, 0, 7, v);
    return out;
}

JNIEXPORT jlong JNICALL
Java_dev_aether_Aether_nativeOpenVision(JNIEnv *env, jclass cls, jbyteArray path, jbyteArray mmproj, jbyteArray cores, jint max_seq,
                                        jint image_max_tokens) {
    (void)cls;
    char *p = cstr(env, path), *m = cstr(env, mmproj), *c = cstr(env, cores);
    AetherSession *s = NULL;
    int code = aether_open_vision(p, m, c, (uint32_t)max_seq, (uint32_t)image_max_tokens, &s);
    free(p);
    free(m);
    free(c);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)s;
}

JNIEXPORT jlong JNICALL
Java_dev_aether_Aether_nativeOpenGpu(JNIEnv *env, jclass cls, jbyteArray path, jbyteArray cores, jint max_seq) {
    (void)cls;
    char *p = cstr(env, path), *c = cstr(env, cores);
    AetherSession *s = NULL;
    int code = aether_open_gpu(p, c, (uint32_t)max_seq, &s);
    free(p);
    free(c);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)s;
}

JNIEXPORT jlong JNICALL
Java_dev_aether_Aether_nativeOpenGpuCpuDecode(JNIEnv *env, jclass cls, jbyteArray path, jbyteArray cores, jint max_seq) {
    (void)cls;
    char *p = cstr(env, path), *c = cstr(env, cores);
    AetherSession *s = NULL;
    int code = aether_open_gpu_cpu_decode(p, c, (uint32_t)max_seq, &s);
    free(p);
    free(c);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)s;
}

JNIEXPORT jlong JNICALL
Java_dev_aether_Aether_nativeOpenDsp(JNIEnv *env, jclass cls, jbyteArray path, jbyteArray dir, jint max_seq) {
    (void)cls;
    char *p = cstr(env, path), *d = cstr(env, dir);
    AetherSession *s = NULL;
    int code = aether_open_dsp(p, d, (uint32_t)max_seq, &s);
    free(p);
    free(d);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)s;
}

JNIEXPORT jlong JNICALL
Java_dev_aether_Aether_nativeOpenDspDraft(JNIEnv *env, jclass cls, jbyteArray path, jbyteArray draft, jbyteArray dir, jint max_seq) {
    (void)cls;
    char *p = cstr(env, path), *f = cstr(env, draft), *d = cstr(env, dir);
    AetherSession *s = NULL;
    int code = aether_open_dsp_draft(p, f, d, (uint32_t)max_seq, &s);
    free(p);
    free(f);
    free(d);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)s;
}

JNIEXPORT jlong JNICALL
Java_dev_aether_Aether_nativeOpenDspCpuDecode(JNIEnv *env, jclass cls, jbyteArray path, jbyteArray dir, jbyteArray cores, jint max_seq) {
    (void)cls;
    char *p = cstr(env, path), *d = cstr(env, dir), *c = cstr(env, cores);
    AetherSession *s = NULL;
    int code = aether_open_dsp_cpu_decode(p, d, c, (uint32_t)max_seq, &s);
    free(p);
    free(d);
    free(c);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)s;
}

/* cores "" (an empty array): the decode on the DSP; else on a CPU copy. */
JNIEXPORT jlong JNICALL
Java_dev_aether_Aether_nativeOpenMediaDsp(JNIEnv *env, jclass cls, jbyteArray path, jbyteArray mmproj, jbyteArray dir, jbyteArray cores,
                                          jint max_seq, jint image_max_tokens) {
    (void)cls;
    char *p = cstr(env, path), *m = cstr(env, mmproj), *d = cstr(env, dir), *c = cstr(env, cores);
    AetherSession *s = NULL;
    int code = c[0] ? aether_open_media_dsp_cpu_decode(p, m, d, c, (uint32_t)max_seq, (uint32_t)image_max_tokens, &s)
                    : aether_open_media_dsp(p, m, d, (uint32_t)max_seq, (uint32_t)image_max_tokens, &s);
    free(p);
    free(m);
    free(d);
    free(c);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)s;
}

/* What on_text needs to call back into Kotlin. The engine calls on_text on
 * the thread that called aether_generate, so `env` stays valid. */
struct callback {
    JNIEnv *env;
    jobject target;
    jmethodID on_text;
    jobject prompt_target; /* an Aether.OnPrompt, or NULL */
    jmethodID on_prompt;
};

static int on_prompt(size_t done, size_t total, void *user) {
    struct callback *cb = user;
    JNIEnv *env = cb->env;
    jboolean go = (*env)->CallBooleanMethod(env, cb->prompt_target, cb->on_prompt, (jint)done, (jint)total);
    /* A Kotlin exception stops reading; it is rethrown on return. */
    return !(*env)->ExceptionCheck(env) && go;
}

/* on_text and, if prompt_target is given, on_prompt for one call. */
static struct callback callbacks(JNIEnv *env, jobject target, jobject prompt_target) {
    struct callback cb = {env, target, (*env)->GetMethodID(env, (*env)->GetObjectClass(env, target), "onText", "([B)Z"), prompt_target, NULL};
    if (prompt_target) cb.on_prompt = (*env)->GetMethodID(env, (*env)->GetObjectClass(env, prompt_target), "onPrompt", "(II)Z");
    return cb;
}

/* ChatOptions as Kotlin passes it: floats {temperature, top_p, min_p,
 * repeat_penalty}, ints {max_tokens, top_k, repeat_last_n, lookup,
 * lookup_ngram, thinking, hide_think, draft_k}, the seed. */
static AetherOptions chat_options(JNIEnv *env, jfloatArray floats, jintArray ints, jlong seed) {
    AetherOptions o;
    aether_options_default(&o);
    jfloat f[4];
    jint i[8];
    (*env)->GetFloatArrayRegion(env, floats, 0, 4, f);
    (*env)->GetIntArrayRegion(env, ints, 0, 8, i);
    o.temperature = f[0];
    o.top_p = f[1];
    o.min_p = f[2];
    o.repeat_penalty = f[3];
    o.max_tokens = (uint32_t)i[0];
    o.top_k = i[1];
    o.repeat_last_n = (uint32_t)i[2];
    o.lookup = (uint32_t)i[3];
    o.lookup_ngram = (uint32_t)i[4];
    o.thinking = i[5];
    o.hide_think = i[6];
    o.draft_k = (uint32_t)i[7];
    o.seed = (uint64_t)seed;
    return o;
}

static int on_text(const uint8_t *bytes, size_t len, void *user) {
    struct callback *cb = user;
    JNIEnv *env = cb->env;
    if (len == 0) return 1;
    jbyteArray a = (*env)->NewByteArray(env, (jsize)len);
    (*env)->SetByteArrayRegion(env, a, 0, (jsize)len, (const jbyte *)bytes);
    jboolean go = (*env)->CallBooleanMethod(env, cb->target, cb->on_text, a);
    (*env)->DeleteLocalRef(env, a);
    /* A Kotlin exception stops generation; it is rethrown on return. */
    return !(*env)->ExceptionCheck(env) && go;
}

/* The full stats of the session's last call as Kotlin reads them:
 * {prefill tokens, prefill ms, decode tokens, decode ms, reused tokens,
 * reply tokens, finish, dropped, draft passes, drafted, accepted}. */
static jdoubleArray stats_array(JNIEnv *env, AetherSession *s) {
    AetherStatsV2 st = {.size = sizeof st};
    if (aether_last_stats(s, &st) != AETHER_OK) {
        throw_error(env);
        return NULL;
    }
    jdouble v[11] = {st.prefill_tokens, st.prefill_ms,    st.decode_tokens, st.decode_ms,
                     st.reused_tokens,  st.reply_tokens, st.finish,        st.dropped,
                     st.draft_passes,   st.drafted,      st.accepted};
    jdoubleArray out = (*env)->NewDoubleArray(env, 11);
    (*env)->SetDoubleArrayRegion(env, out, 0, 11, v);
    return out;
}

/* A conversation from Kotlin (roles, and contents as UTF-8 byte[]) as
 * AetherMessages; free_messages frees it. NULL if out of memory. */
static AetherMessage *messages(JNIEnv *env, jintArray roles, jobjectArray contents, jsize *n) {
    *n = (*env)->GetArrayLength(env, roles);
    AetherMessage *m = calloc((size_t)*n + 1, sizeof *m);
    if (!m) return NULL;
    jint *r = (*env)->GetIntArrayElements(env, roles, NULL);
    for (jsize i = 0; i < *n; i++) {
        jbyteArray c = (jbyteArray)(*env)->GetObjectArrayElement(env, contents, i);
        m[i].role = r[i];
        m[i].content = cstr(env, c);
        (*env)->DeleteLocalRef(env, c);
    }
    (*env)->ReleaseIntArrayElements(env, roles, r, JNI_ABORT);
    return m;
}

static void free_messages(AetherMessage *m, jsize n) {
    for (jsize i = 0; i < n; i++) free((char *)m[i].content);
    free(m);
}

/* Returns the stats as stats_array does. */
JNIEXPORT jdoubleArray JNICALL
Java_dev_aether_Aether_nativeGenerate(JNIEnv *env, jclass cls, jlong handle, jbyteArray prompt, jboolean chat,
                                           jfloat temperature, jfloat top_p, jint max_tokens, jlong seed, jobject target) {
    (void)cls;
    struct callback cb = callbacks(env, target, NULL);
    char *p = cstr(env, prompt);
    int code = aether_generate((AetherSession *)(intptr_t)handle, p, chat, temperature, top_p, (uint32_t)max_tokens,
                               (uint64_t)seed, on_text, &cb, NULL);
    free(p);
    if ((*env)->ExceptionCheck(env)) return NULL;
    if (code != AETHER_OK) {
        throw_error(env);
        return NULL;
    }
    return stats_array(env, (AetherSession *)(intptr_t)handle);
}

/* aether_chat; returns the stats as stats_array does. */
JNIEXPORT jdoubleArray JNICALL
Java_dev_aether_Aether_nativeChat(JNIEnv *env, jclass cls, jlong handle, jintArray roles, jobjectArray contents,
                                  jfloat temperature, jfloat top_p, jint max_tokens, jlong seed, jobject target) {
    (void)cls;
    struct callback cb = callbacks(env, target, NULL);
    jsize n;
    AetherMessage *m = messages(env, roles, contents, &n);
    if (!m) {
        (*env)->ThrowNew(env, (*env)->FindClass(env, "java/lang/OutOfMemoryError"), "messages");
        return NULL;
    }
    AetherSession *s = (AetherSession *)(intptr_t)handle;
    int code = aether_chat(s, m, (size_t)n, temperature, top_p, (uint32_t)max_tokens, (uint64_t)seed, on_text, &cb, NULL);
    free_messages(m, n);
    if ((*env)->ExceptionCheck(env)) return NULL;
    if (code != AETHER_OK) {
        throw_error(env);
        return NULL;
    }
    return stats_array(env, s);
}

/* aether_chat_opts; returns the stats as stats_array does. */
JNIEXPORT jdoubleArray JNICALL
Java_dev_aether_Aether_nativeChatOpts(JNIEnv *env, jclass cls, jlong handle, jintArray roles, jobjectArray contents, jfloatArray floats,
                                      jintArray ints, jlong seed, jobject prompt_target, jobject target) {
    (void)cls;
    struct callback cb = callbacks(env, target, prompt_target);
    AetherOptions o = chat_options(env, floats, ints, seed);
    jsize n;
    AetherMessage *m = messages(env, roles, contents, &n);
    if (!m) {
        (*env)->ThrowNew(env, (*env)->FindClass(env, "java/lang/OutOfMemoryError"), "messages");
        return NULL;
    }
    AetherSession *s = (AetherSession *)(intptr_t)handle;
    int code = aether_chat_opts(s, m, (size_t)n, &o, on_text, prompt_target ? on_prompt : NULL, &cb, NULL);
    free_messages(m, n);
    if ((*env)->ExceptionCheck(env)) return NULL;
    if (code != AETHER_OK) {
        throw_error(env);
        return NULL;
    }
    return stats_array(env, s);
}

/* aether_chat_json_opts; the reply as nativeChatJson's, the stats as stats_array does. */
JNIEXPORT jdoubleArray JNICALL
Java_dev_aether_Aether_nativeChatJsonOpts(JNIEnv *env, jclass cls, jlong handle, jbyteArray messages, jbyteArray tools, jfloatArray floats,
                                          jintArray ints, jlong seed, jobject prompt_target, jobject target, jobjectArray reply) {
    (void)cls;
    struct callback cb = callbacks(env, target, prompt_target);
    AetherOptions o = chat_options(env, floats, ints, seed);
    char *m = cstr(env, messages), *t = cstr(env, tools);
    AetherSession *s = (AetherSession *)(intptr_t)handle;
    const char *json = NULL;
    int code = aether_chat_json_opts(s, m, t, &o, on_text, prompt_target ? on_prompt : NULL, &cb, NULL, &json);
    free(m);
    free(t);
    if ((*env)->ExceptionCheck(env)) return NULL;
    if (code != AETHER_OK) {
        throw_error(env);
        return NULL;
    }
    jsize len = (jsize)strlen(json);
    jbyteArray out = (*env)->NewByteArray(env, len);
    (*env)->SetByteArrayRegion(env, out, 0, len, (const jbyte *)json);
    (*env)->SetObjectArrayElement(env, reply, 0, out);
    return stats_array(env, s);
}

JNIEXPORT jboolean JNICALL
Java_dev_aether_Aether_nativeHasTools(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    return aether_has_tools((AetherSession *)(intptr_t)handle) ? JNI_TRUE : JNI_FALSE;
}

/* aether_chat_json; the reply's JSON goes to reply[0] as UTF-8, the stats
 * are returned as stats_array does. */
JNIEXPORT jdoubleArray JNICALL
Java_dev_aether_Aether_nativeChatJson(JNIEnv *env, jclass cls, jlong handle, jbyteArray messages, jbyteArray tools,
                                      jfloat temperature, jfloat top_p, jint max_tokens, jlong seed, jobject target,
                                      jobjectArray reply) {
    (void)cls;
    struct callback cb = callbacks(env, target, NULL);
    char *m = cstr(env, messages), *t = cstr(env, tools);
    AetherSession *s = (AetherSession *)(intptr_t)handle;
    const char *json = NULL;
    int code = aether_chat_json(s, m, t, temperature, top_p, (uint32_t)max_tokens, (uint64_t)seed, on_text, &cb, NULL, &json);
    free(m);
    free(t);
    if ((*env)->ExceptionCheck(env)) return NULL;
    if (code != AETHER_OK) {
        throw_error(env);
        return NULL;
    }
    jsize n = (jsize)strlen(json);
    jbyteArray out = (*env)->NewByteArray(env, n);
    (*env)->SetByteArrayRegion(env, out, 0, n, (const jbyte *)json);
    (*env)->SetObjectArrayElement(env, reply, 0, out);
    return stats_array(env, s);
}

JNIEXPORT jint JNICALL
Java_dev_aether_Aether_nativeChatPromptLen(JNIEnv *env, jclass cls, jlong handle, jintArray roles, jobjectArray contents) {
    (void)cls;
    jsize n;
    AetherMessage *m = messages(env, roles, contents, &n);
    if (!m) {
        (*env)->ThrowNew(env, (*env)->FindClass(env, "java/lang/OutOfMemoryError"), "messages");
        return 0;
    }
    size_t len = 0;
    int code = aether_chat_prompt_len((AetherSession *)(intptr_t)handle, m, (size_t)n, &len);
    free_messages(m, n);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jint)len;
}

/* A conversation with pictures from Kotlin: the messages as messages()
 * reads them, counts[i] images for message i, and every image's width,
 * height and pixels, one after another in rgb. vision_free releases it. */
struct vision {
    AetherMessage *plain;
    AetherVisionMessage *m;
    AetherImage *images;
    jsize n;
    jint *counts, *w, *h;
    jbyte *px;
    jintArray counts_a, widths_a, heights_a;
    jbyteArray rgb_a;
};

static void vision_free(JNIEnv *env, struct vision *v) {
    if (v->plain) free_messages(v->plain, v->n);
    free(v->m);
    free(v->images);
    if (v->px) (*env)->ReleaseByteArrayElements(env, v->rgb_a, v->px, JNI_ABORT);
    if (v->h) (*env)->ReleaseIntArrayElements(env, v->heights_a, v->h, JNI_ABORT);
    if (v->w) (*env)->ReleaseIntArrayElements(env, v->widths_a, v->w, JNI_ABORT);
    if (v->counts) (*env)->ReleaseIntArrayElements(env, v->counts_a, v->counts, JNI_ABORT);
}

/* Fills v; on failure throws (IllegalArgumentException for sizes that do
 * not match, OutOfMemoryError) and returns 0 after freeing what it took. */
static int vision_messages(JNIEnv *env, jintArray roles, jobjectArray contents, jintArray counts, jintArray widths, jintArray heights,
                           jbyteArray rgb, struct vision *v) {
    *v = (struct vision){.counts_a = counts, .widths_a = widths, .heights_a = heights, .rgb_a = rgb};
    v->plain = messages(env, roles, contents, &v->n);
    jsize k = (*env)->GetArrayLength(env, widths);
    v->m = calloc((size_t)v->n + 1, sizeof *v->m);
    v->images = calloc((size_t)k + 1, sizeof *v->images);
    if (!v->plain || !v->m || !v->images) {
        vision_free(env, v);
        (*env)->ThrowNew(env, (*env)->FindClass(env, "java/lang/OutOfMemoryError"), "messages");
        return 0;
    }
    v->counts = (*env)->GetIntArrayElements(env, counts, NULL);
    v->w = (*env)->GetIntArrayElements(env, widths, NULL);
    v->h = (*env)->GetIntArrayElements(env, heights, NULL);
    v->px = (*env)->GetByteArrayElements(env, rgb, NULL);
    jsize total = (*env)->GetArrayLength(env, rgb);
    int ok = (*env)->GetArrayLength(env, counts) == v->n && (*env)->GetArrayLength(env, heights) == k;
    size_t off = 0;
    for (jsize j = 0; ok && j < k; j++) {
        size_t len = (size_t)v->w[j] * (size_t)v->h[j] * 3;
        if (v->w[j] <= 0 || v->h[j] <= 0 || off + len > (size_t)total) {
            ok = 0;
            break;
        }
        v->images[j] = (AetherImage){(uint32_t)v->w[j], (uint32_t)v->h[j], (const uint8_t *)v->px + off};
        off += len;
    }
    jsize first = 0;
    for (jsize i = 0; ok && i < v->n; i++) {
        if (v->counts[i] < 0 || first + v->counts[i] > k) {
            ok = 0;
            break;
        }
        v->m[i] = (AetherVisionMessage){v->plain[i].role, v->plain[i].content, v->counts[i] ? v->images + first : NULL, (size_t)v->counts[i]};
        first += v->counts[i];
    }
    if (!ok || first != k) {
        vision_free(env, v);
        (*env)->ThrowNew(env, (*env)->FindClass(env, "java/lang/IllegalArgumentException"), "the images' sizes do not match their pixels");
        return 0;
    }
    return 1;
}

/* aether_chat_vision; returns the stats as stats_array does. */
JNIEXPORT jdoubleArray JNICALL
Java_dev_aether_Aether_nativeChatVision(JNIEnv *env, jclass cls, jlong handle, jintArray roles, jobjectArray contents, jintArray counts,
                                        jintArray widths, jintArray heights, jbyteArray rgb, jfloat temperature, jfloat top_p,
                                        jint max_tokens, jlong seed, jobject target) {
    (void)cls;
    struct callback cb = callbacks(env, target, NULL);
    struct vision v;
    if (!vision_messages(env, roles, contents, counts, widths, heights, rgb, &v)) return NULL;
    AetherSession *s = (AetherSession *)(intptr_t)handle;
    int code = aether_chat_vision(s, v.m, (size_t)v.n, temperature, top_p, (uint32_t)max_tokens, (uint64_t)seed, on_text, &cb, NULL);
    vision_free(env, &v);
    if ((*env)->ExceptionCheck(env)) return NULL;
    if (code != AETHER_OK) {
        throw_error(env);
        return NULL;
    }
    return stats_array(env, s);
}

JNIEXPORT jint JNICALL
Java_dev_aether_Aether_nativeChatVisionPromptLen(JNIEnv *env, jclass cls, jlong handle, jintArray roles, jobjectArray contents,
                                                 jintArray counts, jintArray widths, jintArray heights, jbyteArray rgb) {
    (void)cls;
    struct vision v;
    if (!vision_messages(env, roles, contents, counts, widths, heights, rgb, &v)) return 0;
    size_t len = 0;
    int code = aether_chat_vision_prompt_len((AetherSession *)(intptr_t)handle, v.m, (size_t)v.n, &len);
    vision_free(env, &v);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jint)len;
}

/* aether_open_audio. */
JNIEXPORT jlong JNICALL
Java_dev_aether_Aether_nativeOpenAudio(JNIEnv *env, jclass cls, jbyteArray path, jbyteArray mmproj, jbyteArray cores, jint max_seq) {
    (void)cls;
    char *p = cstr(env, path), *m = cstr(env, mmproj), *c = cstr(env, cores);
    AetherSession *s = NULL;
    int code = aether_open_audio(p, m, c, (uint32_t)max_seq, &s);
    free(p);
    free(m);
    free(c);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)s;
}

/* A conversation with audio from Kotlin: the messages as messages() reads
 * them, counts[i] clips for message i, and every clip's rate, length and
 * samples, one after another in samples. clips_free releases it. */
struct clips {
    AetherMessage *plain;
    AetherAudioMessage *m;
    AetherAudio *audio;
    jsize n;
    jint *counts, *rates, *lengths;
    jfloat *pcm;
    jintArray counts_a, rates_a, lengths_a;
    jfloatArray samples_a;
};

static void clips_free(JNIEnv *env, struct clips *v) {
    if (v->plain) free_messages(v->plain, v->n);
    free(v->m);
    free(v->audio);
    if (v->pcm) (*env)->ReleaseFloatArrayElements(env, v->samples_a, v->pcm, JNI_ABORT);
    if (v->lengths) (*env)->ReleaseIntArrayElements(env, v->lengths_a, v->lengths, JNI_ABORT);
    if (v->rates) (*env)->ReleaseIntArrayElements(env, v->rates_a, v->rates, JNI_ABORT);
    if (v->counts) (*env)->ReleaseIntArrayElements(env, v->counts_a, v->counts, JNI_ABORT);
}

/* Fills v; on failure throws (IllegalArgumentException for lengths that do
 * not match, OutOfMemoryError) and returns 0 after freeing what it took. */
static int audio_messages(JNIEnv *env, jintArray roles, jobjectArray contents, jintArray counts, jintArray rates, jintArray lengths,
                          jfloatArray samples, struct clips *v) {
    *v = (struct clips){.counts_a = counts, .rates_a = rates, .lengths_a = lengths, .samples_a = samples};
    v->plain = messages(env, roles, contents, &v->n);
    jsize k = (*env)->GetArrayLength(env, lengths);
    v->m = calloc((size_t)v->n + 1, sizeof *v->m);
    v->audio = calloc((size_t)k + 1, sizeof *v->audio);
    if (!v->plain || !v->m || !v->audio) {
        clips_free(env, v);
        (*env)->ThrowNew(env, (*env)->FindClass(env, "java/lang/OutOfMemoryError"), "messages");
        return 0;
    }
    v->counts = (*env)->GetIntArrayElements(env, counts, NULL);
    v->rates = (*env)->GetIntArrayElements(env, rates, NULL);
    v->lengths = (*env)->GetIntArrayElements(env, lengths, NULL);
    v->pcm = (*env)->GetFloatArrayElements(env, samples, NULL);
    jsize total = (*env)->GetArrayLength(env, samples);
    int ok = (*env)->GetArrayLength(env, counts) == v->n && (*env)->GetArrayLength(env, rates) == k;
    size_t off = 0;
    for (jsize j = 0; ok && j < k; j++) {
        if (v->lengths[j] <= 0 || v->rates[j] <= 0 || off + (size_t)v->lengths[j] > (size_t)total) {
            ok = 0;
            break;
        }
        v->audio[j] = (AetherAudio){(const float *)v->pcm + off, (size_t)v->lengths[j], (uint32_t)v->rates[j]};
        off += (size_t)v->lengths[j];
    }
    jsize first = 0;
    for (jsize i = 0; ok && i < v->n; i++) {
        if (v->counts[i] < 0 || first + v->counts[i] > k) {
            ok = 0;
            break;
        }
        v->m[i] = (AetherAudioMessage){v->plain[i].role, v->plain[i].content, v->counts[i] ? v->audio + first : NULL, (size_t)v->counts[i]};
        first += v->counts[i];
    }
    if (!ok || first != k) {
        clips_free(env, v);
        (*env)->ThrowNew(env, (*env)->FindClass(env, "java/lang/IllegalArgumentException"), "the clips' lengths do not match their samples");
        return 0;
    }
    return 1;
}

/* aether_chat_audio; returns the stats as stats_array does. */
JNIEXPORT jdoubleArray JNICALL
Java_dev_aether_Aether_nativeChatAudio(JNIEnv *env, jclass cls, jlong handle, jintArray roles, jobjectArray contents, jintArray counts,
                                       jintArray rates, jintArray lengths, jfloatArray samples, jfloat temperature, jfloat top_p,
                                       jint max_tokens, jlong seed, jobject target) {
    (void)cls;
    struct callback cb = callbacks(env, target, NULL);
    struct clips v;
    if (!audio_messages(env, roles, contents, counts, rates, lengths, samples, &v)) return NULL;
    AetherSession *s = (AetherSession *)(intptr_t)handle;
    int code = aether_chat_audio(s, v.m, (size_t)v.n, temperature, top_p, (uint32_t)max_tokens, (uint64_t)seed, on_text, &cb, NULL);
    clips_free(env, &v);
    if ((*env)->ExceptionCheck(env)) return NULL;
    if (code != AETHER_OK) {
        throw_error(env);
        return NULL;
    }
    return stats_array(env, s);
}

JNIEXPORT jint JNICALL
Java_dev_aether_Aether_nativeChatAudioPromptLen(JNIEnv *env, jclass cls, jlong handle, jintArray roles, jobjectArray contents,
                                                jintArray counts, jintArray rates, jintArray lengths, jfloatArray samples) {
    (void)cls;
    struct clips v;
    if (!audio_messages(env, roles, contents, counts, rates, lengths, samples, &v)) return 0;
    size_t len = 0;
    int code = aether_chat_audio_prompt_len((AetherSession *)(intptr_t)handle, v.m, (size_t)v.n, &len);
    clips_free(env, &v);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jint)len;
}

JNIEXPORT jint JNICALL
Java_dev_aether_Aether_nativeContext(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    return (jint)aether_n_ctx((const AetherSession *)(intptr_t)handle);
}

JNIEXPORT void JNICALL
Java_dev_aether_Aether_nativeSetHideThink(JNIEnv *env, jclass cls, jlong handle, jboolean hide) {
    (void)env;
    (void)cls;
    if (aether_set_hide_think((AetherSession *)(intptr_t)handle, hide) != AETHER_OK) throw_error(env);
}

JNIEXPORT void JNICALL
Java_dev_aether_Aether_nativeSetThinking(JNIEnv *env, jclass cls, jlong handle, jint thinking) {
    (void)env;
    (void)cls;
    if (aether_set_thinking((AetherSession *)(intptr_t)handle, thinking) != AETHER_OK) throw_error(env);
}

JNIEXPORT void JNICALL
Java_dev_aether_Aether_nativeSetSampling(JNIEnv *env, jclass cls, jlong handle, jint top_k, jfloat min_p, jfloat repeat_penalty,
                                         jint repeat_last_n) {
    (void)cls;
    if (aether_set_sampling((AetherSession *)(intptr_t)handle, top_k, min_p, repeat_penalty, (uint32_t)repeat_last_n) != AETHER_OK)
        throw_error(env);
}

JNIEXPORT void JNICALL
Java_dev_aether_Aether_nativeSetLookup(JNIEnv *env, jclass cls, jlong handle, jint k, jint ngram) {
    (void)cls;
    if (aether_set_lookup((AetherSession *)(intptr_t)handle, (uint32_t)k, (uint32_t)ngram) != AETHER_OK) throw_error(env);
}

JNIEXPORT void JNICALL
Java_dev_aether_Aether_nativeSetDraft(JNIEnv *env, jclass cls, jlong handle, jint k) {
    (void)cls;
    if (aether_set_draft((AetherSession *)(intptr_t)handle, (uint32_t)k) != AETHER_OK) throw_error(env);
}

JNIEXPORT jboolean JNICALL
Java_dev_aether_Aether_nativePromptOnCpu(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    return aether_prompt_on_cpu((const AetherSession *)(intptr_t)handle) == 1;
}

JNIEXPORT jboolean JNICALL
Java_dev_aether_Aether_nativeDecodeOnCpu(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    return aether_decode_on_cpu((const AetherSession *)(intptr_t)handle) == 1;
}

/* aether_decide: the request's JSON in, the answer's JSON out (UTF-8
 * bytes, copied before the session's buffer is reused). */
JNIEXPORT jbyteArray JNICALL
Java_dev_aether_Aether_nativeDecide(JNIEnv *env, jclass cls, jlong handle, jbyteArray request) {
    (void)cls;
    char *r = cstr(env, request);
    const char *json = NULL;
    int code = aether_decide((AetherSession *)(intptr_t)handle, r, &json);
    free(r);
    if (code != AETHER_OK) {
        throw_error(env);
        return NULL;
    }
    jsize n = (jsize)strlen(json);
    jbyteArray out = (*env)->NewByteArray(env, n);
    if (out) (*env)->SetByteArrayRegion(env, out, 0, n, (const jbyte *)json);
    return out;
}

/* aether_decide_images: the images arrive as one byte[] of RGB pixels, one
 * image after another, with their widths and heights. */
JNIEXPORT jbyteArray JNICALL
Java_dev_aether_Aether_nativeDecideImages(JNIEnv *env, jclass cls, jlong handle, jbyteArray request, jintArray widths, jintArray heights,
                                          jbyteArray rgb) {
    (void)cls;
    jsize n = (*env)->GetArrayLength(env, widths);
    if (n != (*env)->GetArrayLength(env, heights)) {
        jclass c = (*env)->FindClass(env, "java/lang/IllegalArgumentException");
        (*env)->ThrowNew(env, c, "widths and heights differ in length");
        return NULL;
    }
    jint *w = (*env)->GetIntArrayElements(env, widths, NULL);
    jint *h = (*env)->GetIntArrayElements(env, heights, NULL);
    jsize total = (*env)->GetArrayLength(env, rgb);
    jbyte *px = (*env)->GetByteArrayElements(env, rgb, NULL);
    AetherImage *images = calloc(n > 0 ? (size_t)n : 1, sizeof(AetherImage));
    size_t off = 0;
    int ok = 1;
    for (jsize k = 0; k < n; k++) {
        size_t len = (size_t)w[k] * (size_t)h[k] * 3;
        if (w[k] <= 0 || h[k] <= 0 || off + len > (size_t)total) {
            ok = 0;
            break;
        }
        images[k] = (AetherImage){(uint32_t)w[k], (uint32_t)h[k], (const uint8_t *)px + off};
        off += len;
    }
    char *r = cstr(env, request);
    const char *json = NULL;
    int code = ok ? aether_decide_images((AetherSession *)(intptr_t)handle, r, images, (size_t)n, &json) : AETHER_ERR_ARGUMENT;
    free(r);
    free(images);
    (*env)->ReleaseByteArrayElements(env, rgb, px, JNI_ABORT);
    (*env)->ReleaseIntArrayElements(env, heights, h, JNI_ABORT);
    (*env)->ReleaseIntArrayElements(env, widths, w, JNI_ABORT);
    if (!ok) {
        jclass c = (*env)->FindClass(env, "java/lang/IllegalArgumentException");
        (*env)->ThrowNew(env, c, "an image's size does not match its pixels");
        return NULL;
    }
    if (code != AETHER_OK) {
        throw_error(env);
        return NULL;
    }
    jsize len = (jsize)strlen(json);
    jbyteArray out = (*env)->NewByteArray(env, len);
    if (out) (*env)->SetByteArrayRegion(env, out, 0, len, (const jbyte *)json);
    return out;
}

JNIEXPORT void JNICALL
Java_dev_aether_Aether_nativeClose(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    aether_close((AetherSession *)(intptr_t)handle);
}

/* Speech to text: dev.aether.Transcriber. */

JNIEXPORT jlong JNICALL
Java_dev_aether_Transcriber_nativeOpen(JNIEnv *env, jclass cls, jbyteArray dir, jbyteArray cores) {
    (void)cls;
    char *d = cstr(env, dir), *c = cstr(env, cores);
    AetherTranscriber *t = NULL;
    int code = aether_transcriber_open(d, c, &t);
    free(d);
    free(c);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)t;
}

/* aether_transcriber_from_session: LFM3-Audio on a session's weights. */
JNIEXPORT jlong JNICALL
Java_dev_aether_Transcriber_nativeFromSession(JNIEnv *env, jclass cls, jlong session) {
    (void)cls;
    AetherTranscriber *t = NULL;
    if (aether_transcriber_from_session((AetherSession *)(intptr_t)session, &t) != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)t;
}

/* aether_transcribe: float[] samples in, the transcript's JSON out (UTF-8
 * bytes, copied before the handle's buffer is reused). */
JNIEXPORT jbyteArray JNICALL
Java_dev_aether_Transcriber_nativeTranscribe(JNIEnv *env, jclass cls, jlong handle, jfloatArray samples, jint rate, jbyteArray language,
                                             jboolean translate) {
    (void)cls;
    jsize n = (*env)->GetArrayLength(env, samples);
    jfloat *s = (*env)->GetFloatArrayElements(env, samples, NULL);
    char *l = cstr(env, language);
    const char *json = NULL;
    int code = aether_transcribe((AetherTranscriber *)(intptr_t)handle, (const float *)s, (size_t)n, (uint32_t)rate, l, translate ? 1 : 0, &json);
    free(l);
    (*env)->ReleaseFloatArrayElements(env, samples, s, JNI_ABORT);
    if (code != AETHER_OK) {
        throw_error(env);
        return NULL;
    }
    jsize len = (jsize)strlen(json);
    jbyteArray out = (*env)->NewByteArray(env, len);
    if (out) (*env)->SetByteArrayRegion(env, out, 0, len, (const jbyte *)json);
    return out;
}

JNIEXPORT void JNICALL
Java_dev_aether_Transcriber_nativeClose(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    aether_transcriber_close((AetherTranscriber *)(intptr_t)handle);
}

/* Qwen3-TTS: dev.aether.Synthesizer. */

JNIEXPORT jlong JNICALL
Java_dev_aether_Synthesizer_nativeOpen(JNIEnv *env, jclass cls, jbyteArray dir, jbyteArray cores, jbyteArray format, jbyteArray imatrix) {
    (void)cls;
    char *d = cstr(env, dir), *c = cstr(env, cores), *f = cstr(env, format), *im = cstr(env, imatrix);
    AetherSynthesizer *s = NULL;
    int code = aether_synthesizer_open(d, c, f, im, &s);
    free(d);
    free(c);
    free(f);
    free(im);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)s;
}

/* aether_synthesizer_info's JSON as UTF-8 bytes. */
JNIEXPORT jbyteArray JNICALL
Java_dev_aether_Synthesizer_nativeInfo(JNIEnv *env, jclass cls, jlong handle) {
    (void)cls;
    const char *json = NULL;
    if (aether_synthesizer_info((AetherSynthesizer *)(intptr_t)handle, &json) != AETHER_OK) {
        throw_error(env);
        return NULL;
    }
    jsize len = (jsize)strlen(json);
    jbyteArray out = (*env)->NewByteArray(env, len);
    if (out) (*env)->SetByteArrayRegion(env, out, 0, len, (const jbyte *)json);
    return out;
}

/* What on_audio needs to call back into Kotlin; called on the thread that
 * called aether_speak. */
struct audio_callback {
    JNIEnv *env;
    jobject target;
    jmethodID on_audio;
};

static int on_audio(const float *samples, size_t n, void *user) {
    struct audio_callback *cb = user;
    JNIEnv *env = cb->env;
    if (n == 0) return 1;
    jfloatArray a = (*env)->NewFloatArray(env, (jsize)n);
    if (!a) return 0;
    (*env)->SetFloatArrayRegion(env, a, 0, (jsize)n, samples);
    jboolean go = (*env)->CallBooleanMethod(env, cb->target, cb->on_audio, a);
    (*env)->DeleteLocalRef(env, a);
    /* A Kotlin exception stops synthesis; it is rethrown on return. */
    return !(*env)->ExceptionCheck(env) && go;
}

JNIEXPORT void JNICALL
Java_dev_aether_Synthesizer_nativeSpeak(JNIEnv *env, jclass cls, jlong handle, jbyteArray text, jbyteArray voice, jbyteArray language, jfloat temperature,
                                        jlong seed, jobject target) {
    (void)cls;
    char *t = cstr(env, text), *v = cstr(env, voice), *l = cstr(env, language);
    jclass tc = (*env)->GetObjectClass(env, target);
    struct audio_callback cb = {env, target, (*env)->GetMethodID(env, tc, "onAudio", "([F)Z")};
    int code = aether_speak((AetherSynthesizer *)(intptr_t)handle, t, v, l, temperature, (uint64_t)seed, on_audio, &cb);
    free(t);
    free(v);
    free(l);
    if (code != AETHER_OK && !(*env)->ExceptionCheck(env)) throw_error(env);
}

/* aether_synthesizer_from_session: LFM3-Audio on a session's weights. */
JNIEXPORT jlong JNICALL
Java_dev_aether_Synthesizer_nativeFromSession(JNIEnv *env, jclass cls, jlong session) {
    (void)cls;
    AetherSynthesizer *s = NULL;
    if (aether_synthesizer_from_session((AetherSession *)(intptr_t)session, &s) != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    return (jlong)(intptr_t)s;
}

/* Both callbacks of aether_chat_speech behind its one user pointer. */
struct speech_callbacks {
    struct callback text;
    struct audio_callback audio;
};

static int speech_text(const uint8_t *bytes, size_t len, void *user) {
    return on_text(bytes, len, &((struct speech_callbacks *)user)->text);
}

static int speech_audio(const float *samples, size_t n, void *user) {
    return on_audio(samples, n, &((struct speech_callbacks *)user)->audio);
}

/* aether_chat_speech; the messages as nativeChatAudio takes them; returns
 * the stats as stats_array does. */
JNIEXPORT jdoubleArray JNICALL
Java_dev_aether_Aether_nativeChatSpeech(JNIEnv *env, jclass cls, jlong handle, jintArray roles, jobjectArray contents, jintArray counts,
                                        jintArray rates, jintArray lengths, jfloatArray samples, jfloat temperature, jfloat top_p,
                                        jint max_tokens, jlong seed, jobject text_target, jobject audio_target) {
    (void)cls;
    struct speech_callbacks cb = {
        callbacks(env, text_target, NULL),
        {env, audio_target, (*env)->GetMethodID(env, (*env)->GetObjectClass(env, audio_target), "onAudio", "([F)Z")},
    };
    struct clips v;
    if (!audio_messages(env, roles, contents, counts, rates, lengths, samples, &v)) return NULL;
    AetherSession *s = (AetherSession *)(intptr_t)handle;
    int code = aether_chat_speech(s, v.m, (size_t)v.n, temperature, top_p, (uint32_t)max_tokens, (uint64_t)seed, speech_text, speech_audio, &cb, NULL);
    clips_free(env, &v);
    if ((*env)->ExceptionCheck(env)) return NULL;
    if (code != AETHER_OK) {
        throw_error(env);
        return NULL;
    }
    return stats_array(env, s);
}

JNIEXPORT void JNICALL
Java_dev_aether_Synthesizer_nativeClose(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    aether_synthesizer_close((AetherSynthesizer *)(intptr_t)handle);
}

/* Full duplex: dev.aether.Duplex. */

typedef struct {
    AetherDuplex *d;
    JavaVM *vm;
    jobject listener;   /* global ref */
    jmethodID on_event; /* void onDuplexEvent(String, float[]) */
} DuplexHandle;

/* aether_duplex_push's callback: the Java listener gets the event's JSON and,
 * for audio, the samples. The Kotlin engine thread is a Java thread, so the
 * attach path is only a safety net. A Java exception (the listener threw, or
 * an allocation failed) stops the conversation: no JNI call is legal with
 * one pending, so the callback returns 0 and the exception reaches the
 * caller of nativePush / nativeFinish. */
static int duplex_event(const char *json, const float *pcm, size_t n, void *user) {
    DuplexHandle *h = (DuplexHandle *)user;
    JNIEnv *env = NULL;
    int attached = 0;
    if ((*h->vm)->GetEnv(h->vm, (void **)&env, JNI_VERSION_1_6) == JNI_EDETACHED) {
        if ((*h->vm)->AttachCurrentThread(h->vm, &env, NULL) != JNI_OK) return 0;
        attached = 1;
    }
    if ((*env)->ExceptionCheck(env)) return 0;
    int go = 1;
    jstring e = (*env)->NewStringUTF(env, json);
    jfloatArray a = NULL;
    if (e && pcm && n > 0) {
        a = (*env)->NewFloatArray(env, (jsize)n);
        if (a) (*env)->SetFloatArrayRegion(env, a, 0, (jsize)n, pcm);
    }
    if (e && !(*env)->ExceptionCheck(env)) (*env)->CallVoidMethod(env, h->listener, h->on_event, e, a);
    if ((*env)->ExceptionCheck(env)) {
        go = 0;
        /* A thread attached here has no Java caller to receive it. */
        if (attached) (*env)->ExceptionClear(env);
    }
    if (e) (*env)->DeleteLocalRef(env, e);
    if (a) (*env)->DeleteLocalRef(env, a);
    if (attached) (*h->vm)->DetachCurrentThread(h->vm);
    return go;
}

JNIEXPORT jlong JNICALL
Java_dev_aether_Duplex_nativeOpen(JNIEnv *env, jclass cls, jbyteArray model, jbyteArray mmproj, jbyteArray sidecar, jint context,
                                  jint kv_cache, jbyteArray cores, jlong seed, jfloat start_over, jfloat end_over, jfloat bc_gain,
                                  jfloat text_penalty, jint speech_top_k, jint backchannels, jint device, jbyteArray dsp_dir,
                                  jobject listener) {
    (void)cls;
    if (!listener) {
        (*env)->ThrowNew(env, (*env)->FindClass(env, "java/io/IOException"), "duplex: no listener");
        return 0;
    }
    char *m = cstr(env, model), *p = cstr(env, mmproj), *s = cstr(env, sidecar), *c = cstr(env, cores), *dd = cstr(env, dsp_dir);
    AetherDuplexOptions o;
    aether_duplex_options_default(&o);
    o.context = (uint32_t)context;
    o.kv_cache = kv_cache;
    o.cores = c;
    o.seed = seed;
    o.start_over = start_over;
    o.end_over = end_over;
    o.bc_gain = bc_gain;
    o.text_penalty = text_penalty;
    o.speech_top_k = speech_top_k;
    o.backchannels = backchannels;
    o.device = device;
    o.dsp_dir = dd;
    AetherDuplex *d = NULL;
    int code = aether_duplex_open(m, p, s, &o, &d);
    free(m);
    free(p);
    free(s);
    free(c);
    free(dd);
    if (code != AETHER_OK) {
        throw_error(env);
        return 0;
    }
    DuplexHandle *h = calloc(1, sizeof(*h));
    if (!h) {
        aether_duplex_close(d);
        (*env)->ThrowNew(env, (*env)->FindClass(env, "java/lang/OutOfMemoryError"), "duplex handle");
        return 0;
    }
    h->d = d;
    if ((*env)->GetJavaVM(env, &h->vm) != JNI_OK || !(h->listener = (*env)->NewGlobalRef(env, listener))) {
        aether_duplex_close(d);
        free(h);
        (*env)->ThrowNew(env, (*env)->FindClass(env, "java/io/IOException"), "duplex: no Java VM or listener");
        return 0;
    }
    jclass lc = (*env)->GetObjectClass(env, listener);
    h->on_event = (*env)->GetMethodID(env, lc, "onDuplexEvent", "(Ljava/lang/String;[F)V");
    (*env)->DeleteLocalRef(env, lc);
    if (!h->on_event) {
        /* GetMethodID left a NoSuchMethodError pending: Kotlin sees it
         * rather than a zero handle. */
        aether_duplex_close(d);
        (*env)->DeleteGlobalRef(env, h->listener);
        free(h);
        return 0;
    }
    return (jlong)(intptr_t)h;
}

JNIEXPORT void JNICALL
Java_dev_aether_Duplex_nativePush(JNIEnv *env, jclass cls, jlong handle, jfloatArray samples) {
    (void)cls;
    DuplexHandle *h = (DuplexHandle *)(intptr_t)handle;
    jsize n = (*env)->GetArrayLength(env, samples);
    jfloat *s = (*env)->GetFloatArrayElements(env, samples, NULL);
    if (!s) return; /* OutOfMemoryError pending */
    int code = aether_duplex_push(h->d, (const float *)s, (size_t)n, duplex_event, h);
    (*env)->ReleaseFloatArrayElements(env, samples, s, JNI_ABORT);
    /* The listener's own exception, if it threw, is already pending. */
    if (code != AETHER_OK && !(*env)->ExceptionCheck(env)) throw_error(env);
}

JNIEXPORT void JNICALL
Java_dev_aether_Duplex_nativeFinish(JNIEnv *env, jclass cls, jlong handle) {
    (void)cls;
    DuplexHandle *h = (DuplexHandle *)(intptr_t)handle;
    if (aether_duplex_finish(h->d, duplex_event, h) != AETHER_OK && !(*env)->ExceptionCheck(env)) throw_error(env);
}

JNIEXPORT jint JNICALL
Java_dev_aether_Duplex_nativeFrame(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    return (jint)aether_duplex_frame(((DuplexHandle *)(intptr_t)handle)->d);
}

JNIEXPORT jboolean JNICALL
Java_dev_aether_Duplex_nativeDone(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    return aether_duplex_done(((DuplexHandle *)(intptr_t)handle)->d) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL
Java_dev_aether_Duplex_nativeEnded(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    return (jint)aether_duplex_ended(((DuplexHandle *)(intptr_t)handle)->d);
}

JNIEXPORT jint JNICALL
Java_dev_aether_Duplex_nativePositions(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    return (jint)aether_duplex_positions(((DuplexHandle *)(intptr_t)handle)->d);
}

JNIEXPORT jint JNICALL
Java_dev_aether_Duplex_nativeDevice(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    return (jint)aether_duplex_device(((DuplexHandle *)(intptr_t)handle)->d);
}

JNIEXPORT jint JNICALL
Java_dev_aether_Duplex_nativeContext(JNIEnv *env, jclass cls, jlong handle) {
    (void)env;
    (void)cls;
    return (jint)aether_duplex_context(((DuplexHandle *)(intptr_t)handle)->d);
}

/* The turn's text as UTF-8 bytes (Kotlin decodes them; real UTF-8, unlike
 * JNI's modified UTF-8). */
JNIEXPORT jbyteArray JNICALL
Java_dev_aether_Duplex_nativeDetokenize(JNIEnv *env, jclass cls, jlong handle, jintArray tokens, jint n) {
    (void)cls;
    DuplexHandle *h = (DuplexHandle *)(intptr_t)handle;
    jint *t = n > 0 ? (*env)->GetIntArrayElements(env, tokens, NULL) : NULL;
    size_t need = 0;
    int code = aether_duplex_detokenize(h->d, (const uint32_t *)t, (size_t)n, NULL, 0, &need);
    jbyteArray out = NULL;
    if (tokens != NULL && n > 0 && t == NULL) code = AETHER_ERR_ARGUMENT;
    if (code == AETHER_OK || code == AETHER_ERR_ARGUMENT) {
        out = (*env)->NewByteArray(env, (jsize)need);
        if (out && need > 0) {
            char *buf = malloc(need);
            code = buf ? aether_duplex_detokenize(h->d, (const uint32_t *)t, (size_t)n, buf, need, &need) : AETHER_ERR_PANIC;
            if (code == AETHER_OK) (*env)->SetByteArrayRegion(env, out, 0, (jsize)need, (const jbyte *)buf);
            free(buf);
        }
    }
    if (t) (*env)->ReleaseIntArrayElements(env, tokens, t, JNI_ABORT);
    if (code != AETHER_OK) {
        if (out) (*env)->DeleteLocalRef(env, out);
        throw_error(env);
        return NULL;
    }
    return out;
}

JNIEXPORT void JNICALL
Java_dev_aether_Duplex_nativeClose(JNIEnv *env, jclass cls, jlong handle) {
    (void)cls;
    DuplexHandle *h = (DuplexHandle *)(intptr_t)handle;
    aether_duplex_close(h->d);
    if (h->listener) (*env)->DeleteGlobalRef(env, h->listener);
    free(h);
}
