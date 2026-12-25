package dev.aether

import java.nio.ByteBuffer
import java.nio.CharBuffer
import java.nio.charset.CodingErrorAction

/** The element format of a CPU session's KV cache (ordinals are the C ABI's AETHER_KV_*). */
enum class KvCache {
    /** 4 bytes an element. */
    F32,

    /** 2 bytes an element: half the cache's memory and the bytes attention reads per token. */
    F16,

    /** 34 bytes per 32 elements (int8 and a scale), about a quarter of [F32]'s; head sizes multiples of 32. */
    Q8_0,
}

/**
 * A loaded model: the engine's C interface (crates/aether-capi/include/aether.h)
 * through the JNI shim in src/main/cpp/aether_jni.c. Use one instance from one thread
 * at a time; the engine pins the thread that opens it to the fastest core,
 * so open and generate on the same thread.
 */
class Aether private constructor(internal var handle: Long) : AutoCloseable {
    /** Receives raw UTF-8 bytes; return false to stop generating. */
    fun interface OnText {
        fun onText(bytes: ByteArray): Boolean
    }

    /** Who wrote a [Message]. The ordinals are the C ABI's `AETHER_ROLE_*`. */
    enum class Role { SYSTEM, USER, ASSISTANT }

    /**
     * One message of a conversation for [chat]: its text, and the pictures it shows
     * ([images], user messages only, before the text; they need an LFM3-VL session from
     * [openVision]) or the clips it holds ([audio], user messages only, before the text;
     * they need an LFM3-Audio session from [openAudio]).
     */
    data class Message(val role: Role, val content: String, val images: List<Image> = emptyList(), val audio: List<Audio> = emptyList())

    /** Mono PCM for [chat]: [samples] in [-1, 1] at [rate] Hz (LFM3-Audio takes 16000: resample first). */
    class Audio(val samples: FloatArray, val rate: Int = 16000) {
        init {
            require(samples.isNotEmpty() && rate > 0) { "a clip needs samples and a positive rate" }
        }
    }

    /** Why a reply ended. The ordinals are the C ABI's `AETHER_FINISH_*`. */
    enum class Finish {
        /** maxTokens, or the end of the context: the reply was cut off. */
        LENGTH,
        /** The model ended its turn. */
        END_OF_TURN,
        /** A stop string. */
        STOP,
        /** [OnText] returned false. */
        CANCELLED,
        /** The model called tools ([chatJson]). */
        TOOL_CALLS,
        /**
         * A reason this version of the Kotlin layer does not know (a newer native library);
         * check [Stats.replyTokens] rather than assume the reply was cut off. A `when` over
         * [Finish] should keep an `else` branch: new reasons may be added.
         */
        UNKNOWN,
    }

    /**
     * What one [generate] or [chat] call did. [reusedTokens]: prompt tokens taken from the
     * KV cache of the call before instead of run again (the next turn of a chat reuses the
     * turns before it); [replyTokens]: tokens of the reply, an end token not counted.
     */
    class Stats(
        val prefillTokens: Int, val prefillMs: Double, val decodeTokens: Int, val decodeMs: Double,
        val reusedTokens: Int = 0, val replyTokens: Int = 0, val finish: Finish = Finish.LENGTH,
        /** Sampling the call dropped: with [ChatOptions.lookup], min-p and the penalty. */
        val dropped: Set<Dropped> = emptySet(),
        /** Speculative decoding counts: checking passes, tokens proposed and accepted (lookup or draft). */
        val draftPasses: Int = 0, val drafted: Int = 0, val accepted: Int = 0,
    )

    /**
     * What a session's expert cache ([openExperts]) did since the model was opened: experts a
     * token needed that were in memory ([hits]) or had to be read ([misses]), the next layer's
     * read ahead ([prefetched]; [cancelled]: dropped unread, the layer chose others), bytes read
     * from flash, the time decode waited for experts, and experts left unused on a miss
     * ([skipped]: only with the opt-in skip, which changes the output).
     */
    data class ExpertCacheStats(
        val hits: Long, val misses: Long, val prefetched: Long, val bytesRead: Long,
        val cancelled: Long, val waitMs: Double, val skipped: Long,
    )

    /** A sampling setting a call dropped ([Stats.dropped]): lookup checks drafts against the plain distribution. */
    enum class Dropped { MIN_P, PENALTY }

    /**
     * Everything one [chat] or [chatJson] call with options samples with; nothing is kept in the
     * session (the setters [setLookup], [setSampling], [setThinking] and [setHideThink] do not
     * apply to these calls). A null field takes the model family's default.
     */
    data class ChatOptions(
        val maxTokens: Int = 256,
        /** Null: from the clock. */
        val seed: Long? = null,
        val temperature: Float? = null,
        /** Null: the family's top-p, and its top-k when [topK] is null too. */
        val topP: Float? = null,
        /** Null: as [topP] says (the family's with a null topP, else off); 0 off. */
        val topK: Int? = null,
        /** 0 off. Dropped with [lookup] ([Stats.dropped]). */
        val minP: Float = 0f,
        /** llama.cpp's repetition penalty over the last [repeatLastN] tokens; 1 off. Dropped with [lookup]. */
        val repeatPenalty: Float = 1f,
        val repeatLastN: Int = 64,
        /** Prompt lookup: draft tokens per step (0 off), matched on the last [lookupNgram] tokens. */
        val lookup: Int = 0,
        val lookupNgram: Int = 2,
        /** The template's reasoning switch; null: the family's default. */
        val thinking: Boolean? = null,
        /** Keep a reasoning span out of onText. */
        val hideThink: Boolean = false,
        /** Draft tokens per pass with a draft model loaded by [openDspDraft]; 0 (default) is off. */
        val draftK: Int = 0,
    ) {
        internal fun floats() = floatArrayOf(temperature ?: -1f, topP ?: -1f, minP, repeatPenalty)
        internal fun ints() = intArrayOf(
            maxTokens, topK ?: -1, repeatLastN, lookup, lookupNgram,
            when (thinking) { null -> -1; false -> 0; true -> 1 }, if (hideThink) 1 else 0, draftK,
        )
    }

    /**
     * Reading the prompt: [done] of [total] new tokens (the tokens the KV cache already holds
     * are not counted, so a follow-up turn starts at 0). Return false to stop.
     */
    fun interface OnPrompt {
        fun onPrompt(done: Int, total: Int): Boolean
    }

    /**
     * Generates a reply to [prompt]; [chat] uses the model's chat template (one user turn).
     * A negative [temperature] or [topP] takes the model family's own (with [topP], its top-k too).
     */
    fun generate(prompt: String, chat: Boolean, temperature: Float, topP: Float, maxTokens: Int, seed: Long, onText: OnText): Stats {
        check(handle != 0L) { "session is closed" }
        return stats(nativeGenerate(handle, prompt.toByteArray(), chat, temperature, topP, maxTokens, seed, onText))
    }

    /**
     * Generates the assistant's next message of a conversation, rendered in the model
     * family's chat template (with [setThinking]'s switch), and streams it as [generate] does.
     * The session keeps its KV cache, so the same conversation sent again with the reply and a
     * new user message appended runs only its new tokens ([Stats.reusedTokens]). The
     * conversation plus [maxTokens] must fit the context ([promptLength], [contextLength]).
     * Messages with [Message.images] need an LFM3-VL session from [openVision] on the CPU:
     * each picture is scaled to the session's token cap and encoded when its tokens run,
     * not again in a next turn that keeps it. Messages with [Message.audio] need an
     * LFM3-Audio session from [openAudio], and its prompts: a system message
     * "Perform ASR in English." transcribes a clip ([Transcriber.fromSession] does that for you).
     */
    fun chat(messages: List<Message>, temperature: Float, topP: Float, maxTokens: Int, seed: Long, onText: OnText): Stats {
        check(handle != 0L) { "session is closed" }
        val (roles, contents) = encode(messages)
        if (messages.any { it.audio.isNotEmpty() }) {
            val c = Clips(messages)
            return stats(nativeChatAudio(handle, roles, contents, c.counts, c.rates, c.lengths, c.samples, temperature, topP, maxTokens, seed, onText))
        }
        if (messages.all { it.images.isEmpty() }) {
            return stats(nativeChat(handle, roles, contents, temperature, topP, maxTokens, seed, onText))
        }
        val p = Pixels(messages)
        return stats(nativeChatVision(handle, roles, contents, p.counts, p.widths, p.heights, p.rgb, temperature, topP, maxTokens, seed, onText))
    }

    /**
     * [chat] with every setting in [options] and [onPrompt] (may be null) told of the prompt's
     * reading: before the first chunk and after each (256 new tokens on the CPU; on a session
     * whose first prompt goes from the GPU or DSP to the CPU, that first prompt in one step).
     * [onPrompt] returning false stops: the call returns [Finish.CANCELLED] with no reply (it
     * does not throw), and the cache keeps the chunks read, so the next call reuses them. With
     * [ChatOptions.lookup], min-p and the penalty are dropped ([Stats.dropped]). A turn past
     * the context throws [AetherException] of kind [AetherException.Kind.CONTEXT_FULL].
     * Text messages only for now: images and clips go through the other [chat].
     */
    fun chat(messages: List<Message>, options: ChatOptions, onPrompt: OnPrompt?, onText: OnText): Stats {
        check(handle != 0L) { "session is closed" }
        require(messages.all { it.images.isEmpty() && it.audio.isEmpty() }) { "chat with ChatOptions takes text messages; images and audio go through chat(messages, temperature, ...)" }
        val (roles, contents) = encode(messages)
        return stats(nativeChatOpts(handle, roles, contents, options.floats(), options.ints(), options.seed ?: 0L, onPrompt, onText))
    }

    /** [chatJson] with every setting in [options] and [onPrompt], as [chat] with options. */
    fun chatJson(messages: String, tools: String?, options: ChatOptions, onPrompt: OnPrompt?, onText: OnText): JsonReply {
        check(handle != 0L) { "session is closed" }
        val reply = arrayOfNulls<ByteArray>(1)
        val st = stats(nativeChatJsonOpts(handle, messages.toByteArray(), tools?.toByteArray(), options.floats(), options.ints(), options.seed ?: 0L, onPrompt, onText, reply))
        return JsonReply(st, String(reply[0] ?: ByteArray(0)))
    }

    /** Whether the model renders tools for [chatJson] (LFM3, Qwen2.5, Qwen3, Qwen3.5, Dory2, Llama 3, Gemma 4). */
    fun hasTools(): Boolean {
        check(handle != 0L) { "session is closed" }
        return nativeHasTools(handle)
    }

    /** A [chatJson] reply: its [stats], and the reply as an OpenAI assistant message in JSON ([message]). */
    class JsonReply(val stats: Stats, val message: String)

    /**
     * [chat] with the conversation and tools as JSON, for tool calling (docs/tools.md):
     * [messages] is OpenAI's `messages` array (text only: system, user, assistant with
     * `tool_calls`, tool with `tool_call_id`), [tools] OpenAI's `tools` array or null.
     * [onText] gets the reply's text without the call markup. A reply that calls tools has
     * [Finish.TOOL_CALLS], and its [JsonReply.message] carries `tool_calls` (ids `call_0`, …,
     * `arguments` a JSON string): append it to the messages, then a `tool` message per result,
     * and chat again.
     */
    fun chatJson(messages: String, tools: String?, temperature: Float, topP: Float, maxTokens: Int, seed: Long, onText: OnText): JsonReply {
        check(handle != 0L) { "session is closed" }
        val reply = arrayOfNulls<ByteArray>(1)
        val st = stats(nativeChatJson(handle, messages.toByteArray(), tools?.toByteArray(), temperature, topP, maxTokens, seed, onText, reply))
        return JsonReply(st, String(reply[0] ?: ByteArray(0)))
    }

    /**
     * A reply in text and speech from an LFM3-Audio session ([openAudio], its mmproj with the
     * speech generator): the model card's voice chat, text and speech interleaved. [onText]
     * gets the text's pieces, [onAudio] the speech (24 kHz) as it is made; either returning
     * false stops it. Without a system message the card's is added. [temperature] (< 0:
     * greedy), [topP] and [seed] sample the text, the speech as the card says; [maxTokens]
     * caps text tokens and 80 ms frames together. The session's cache is replaced.
     */
    fun chatSpeech(
        messages: List<Message>, temperature: Float, topP: Float, maxTokens: Int, seed: Long, onText: OnText, onAudio: Synthesizer.OnAudio,
    ): Stats {
        check(handle != 0L) { "session is closed" }
        val (roles, contents) = encode(messages)
        val c = Clips(messages)
        return stats(nativeChatSpeech(handle, roles, contents, c.counts, c.rates, c.lengths, c.samples, temperature, topP, maxTokens, seed, onText, onAudio))
    }

    /** The tokens [messages] take in the chat template, as [chat] would run them now (images and audio included). */
    fun promptLength(messages: List<Message>): Int {
        check(handle != 0L) { "session is closed" }
        val (roles, contents) = encode(messages)
        if (messages.any { it.audio.isNotEmpty() }) {
            val c = Clips(messages)
            return nativeChatAudioPromptLen(handle, roles, contents, c.counts, c.rates, c.lengths, c.samples)
        }
        if (messages.all { it.images.isEmpty() }) return nativeChatPromptLen(handle, roles, contents)
        val p = Pixels(messages)
        return nativeChatVisionPromptLen(handle, roles, contents, p.counts, p.widths, p.heights, p.rgb)
    }

    /** Every message's images for the JNI shim: counts per message, then sizes and pixels in order. */
    private class Pixels(messages: List<Message>) {
        val counts = IntArray(messages.size) { messages[it].images.size }
        private val all = messages.flatMap { it.images }
        val widths = IntArray(all.size) { all[it].width }
        val heights = IntArray(all.size) { all[it].height }
        val rgb = joined(all)
    }

    /** Every message's clips for the JNI shim: counts per message, then rates, lengths and samples in order. */
    private class Clips(messages: List<Message>) {
        val counts = IntArray(messages.size) { messages[it].audio.size }
        private val all = messages.flatMap { it.audio }
        val rates = IntArray(all.size) { all[it].rate }
        val lengths = IntArray(all.size) { all[it].samples.size }
        val samples = FloatArray(lengths.sum()).also { out ->
            var at = 0
            for (a in all) {
                a.samples.copyInto(out, at)
                at += a.samples.size
            }
        }
    }

    /** The context the session was opened with (maxSeq): prompt plus reply, in tokens. */
    val contextLength: Int
        get() {
            check(handle != 0L) { "session is closed" }
            return nativeContext(handle)
        }

    private fun encode(messages: List<Message>) =
        IntArray(messages.size) { messages[it].role.ordinal } to Array(messages.size) { messages[it].content.toByteArray() }

    private fun stats(s: DoubleArray): Stats {
        val dropped = s.getOrElse(7) { 0.0 }.toInt()
        val set = buildSet {
            if (dropped and 1 != 0) add(Dropped.MIN_P)
            if (dropped and 2 != 0) add(Dropped.PENALTY)
        }
        return Stats(
            s[0].toInt(), s[1], s[2].toInt(), s[3], s[4].toInt(), s[5].toInt(), finishOf(s[6].toInt()), set,
            s.getOrElse(8) { 0.0 }.toInt(), s.getOrElse(9) { 0.0 }.toInt(), s.getOrElse(10) { 0.0 }.toInt(),
        )
    }

    /** The C ABI's `AETHER_FINISH_*` code; [Finish.UNKNOWN] for one this layer does not know. */
    private fun finishOf(code: Int) = Finish.entries.getOrNull(code)?.takeIf { it != Finish.UNKNOWN } ?: Finish.UNKNOWN

    /**
     * Prompt lookup decoding for later [generate] calls: up to [k] draft
     * tokens copied from earlier text, checked in one batched pass. Faster
     * when the reply repeats the prompt; [k] = 0 turns it off.
     */
    fun setLookup(k: Int, ngram: Int = 2) {
        check(handle != 0L) { "session is closed" }
        nativeSetLookup(handle, k, ngram)
    }

    /**
     * Draft-model decoding for later [generate] and [chat] calls with a
     * session from [openDspDraft]: up to [k] draft tokens a pass, 0 turns it
     * off (the default). DFlash2 drafts a block of 15; [ChatOptions.draftK]
     * sets it per call, overriding this.
     */
    fun setDraft(k: Int) {
        check(handle != 0L) { "session is closed" }
        require(k >= 0) { "draft k must be >= 0" }
        nativeSetDraft(handle, k)
    }

    /**
     * Sampling beyond [chat]'s temperature and top-p, for later calls: [topK] (-1: as top-p
     * says, 0: off), [minP] (0..1, 0 off) and the repetition penalty ([repeatPenalty] > 0, 1
     * off, over the last [repeatLastN] tokens). Min-p and the penalty cannot be combined with
     * [setLookup].
     */
    fun setSampling(topK: Int = -1, minP: Float = 0f, repeatPenalty: Float = 1f, repeatLastN: Int = 64) {
        check(handle != 0L) { "session is closed" }
        nativeSetSampling(handle, topK, minP, repeatPenalty, repeatLastN)
    }

    /** Keeps a ` thinking` … `</think>` span out of [generate]'s callback. */
    fun setHideThink(hide: Boolean) {
        check(handle != 0L) { "session is closed" }
        nativeSetHideThink(handle, hide)
    }

    /** The chat template's reasoning switch: null = the family's default. */
    fun setThinking(thinking: Boolean?) {
        check(handle != 0L) { "session is closed" }
        nativeSetThinking(handle, if (thinking == null) -1 else if (thinking) 1 else 0)
    }

    /** A looped model's (Dory2, [openLoops]) loops a token; 0 for a model without loops. */
    val loops: Int
        get() {
            check(handle != 0L) { "session is closed" }
            return nativeLoops(handle)
        }

    /**
     * Runs a looped model with [loops] loops a token from now on (1 to 4 for Dory2.0-4B),
     * without loading it again. Another count than [Aether.loops] empties the KV cache, so the
     * next prompt is read whole; the same one changes nothing. A count the model does not take,
     * or a model without loops, throws and changes nothing. Not while a reply is generated.
     */
    fun setLoops(loops: Int) {
        check(handle != 0L) { "session is closed" }
        nativeSetLoops(handle, loops)
    }

    /** The expert cache's counts ([openExperts]); null for a session without one. */
    fun expertCacheStats(): ExpertCacheStats? {
        check(handle != 0L) { "session is closed" }
        val v = nativeExpertCacheStats(handle) ?: return null
        return ExpertCacheStats(v[0], v[1], v[2], v[3], v[4], v[5] / 1e6, v[6])
    }

    /**
     * Whether prompts run on the CPU: a CPU session, or a GPU one opened with cores for a
     * model that takes a CPU prompt (not Gemma 4: its GPU prompt runs on the GPU).
     */
    val promptOnCpu: Boolean
        get() {
            check(handle != 0L) { "session is closed" }
            return nativePromptOnCpu(handle)
        }

    /**
     * Whether decode runs on the CPU behind a GPU or DSP prompt ([openGpuCpuDecode],
     * [openDspCpuDecode]): false everywhere else. [promptOnCpu] stays false there.
     */
    val decodeOnCpu: Boolean
        get() {
            check(handle != 0L) { "session is closed" }
            return nativeDecodeOnCpu(handle)
        }

    /**
     * Answers a decision request with a decision model (Intern-Decision): [request] is
     * JSON with a `state` and up to 16 `questions` of type `choice`, `score` or `noul`;
     * the result is JSON with every option's calibrated probability and the decision per
     * question (docs/decision.md). One forward pass, no generated text; CPU sessions only.
     * A malformed request, or a model that is not a decision model, throws IOException.
     */
    fun decide(request: String): String {
        check(handle != 0L) { "session is closed" }
        return String(nativeDecide(handle, request.toByteArray()), Charsets.UTF_8)
    }

    /**
     * [decide] with images (a session from [openVision]): they become "Picture 1",
     * "Picture 2", … of the request, at most 8. If the request names its images in
     * `"images"`, the count must match. Each image is scaled to fit the session's token cap.
     */
    fun decide(request: String, images: List<Image>): String {
        check(handle != 0L) { "session is closed" }
        val rgb = joined(images)
        val widths = IntArray(images.size) { images[it].width }
        val heights = IntArray(images.size) { images[it].height }
        return String(nativeDecideImages(handle, request.toByteArray(), widths, heights, rgb), Charsets.UTF_8)
    }

    /** Decoded pixels for [decide] and [chat]: [width] × [height], RGB, 3 bytes a pixel, row by row. */
    class Image(val width: Int, val height: Int, val rgb: ByteArray) {
        init {
            require(width > 0 && height > 0 && rgb.size == width * height * 3) { "$width x $height RGB needs ${width * height * 3} bytes, not ${rgb.size}" }
        }

        companion object {
            /** A Bitmap's pixels, alpha dropped. */
            fun of(bitmap: android.graphics.Bitmap): Image {
                val (w, h) = bitmap.width to bitmap.height
                val argb = IntArray(w * h)
                bitmap.getPixels(argb, 0, w, 0, 0, w, h)
                val rgb = ByteArray(w * h * 3)
                for (i in argb.indices) {
                    val p = argb[i]
                    rgb[3 * i] = (p shr 16).toByte()
                    rgb[3 * i + 1] = (p shr 8).toByte()
                    rgb[3 * i + 2] = p.toByte()
                }
                return Image(w, h, rgb)
            }
        }
    }

    override fun close() {
        nativeClose(handle)
        handle = 0
    }

    companion object {
        init {
            System.loadLibrary("aether_jni")
        }

        /** Loads a .gguf file; [cores] like "2-7" (one thread per core). */
        fun open(path: String, cores: String, maxSeq: Int) = Aether(nativeOpen(path.toByteArray(), cores.toByteArray(), maxSeq, -1))

        /** [open] with the KV cache's element format ([KvCache.F16]: half the cache's memory). */
        fun open(path: String, cores: String, maxSeq: Int, kvCache: KvCache) =
            Aether(nativeOpen(path.toByteArray(), cores.toByteArray(), maxSeq, kvCache.ordinal))

        /**
         * [open] for a looped model (Dory2.0-4B), which runs its shared middle layers [loops]
         * times a token: 1 to 4, or 0 for the file's own count (4; NVIDIA recommends 2). More
         * loops answer better and slower, with more memory; [setLoops] changes it later. A count the model does not take, or
         * any but 0 for a model without loops, throws. CPU.
         */
        fun openLoops(path: String, cores: String, maxSeq: Int, loops: Int, kvCache: KvCache = KvCache.F32) =
            Aether(nativeOpenLoops(path.toByteArray(), cores.toByteArray(), maxSeq, kvCache.ordinal, loops))

        /**
         * [openLoops] with the prompts' matrix products on the DSP: prompts of 32 tokens or more,
         * later turns' too, run about four times as fast, for the same memory. [dir] as in
         * [openDsp]. Throws where the DSP cannot be used: open with [openLoops] then.
         */
        fun openLoopsDsp(path: String, dir: String, cores: String, maxSeq: Int, loops: Int, kvCache: KvCache = KvCache.F32) =
            Aether(nativeOpenLoopsDsp(path.toByteArray(), dir.toByteArray(), cores.toByteArray(), maxSeq, kvCache.ordinal, loops))

        /**
         * [open] for a mixture-of-experts model (MiniCPM5-15B-A2.5B) with its routed experts read
         * from flash through a cache of [expertCacheMb] MB instead of all mapped: the model then
         * needs about that much memory plus its other weights (~1 GB), with the same output.
         * [expertPack]: the model's expert pack ([packExperts]) to read them from, one read an
         * expert (about 20 % faster decode on the iQOO 13), or null for the model file. On the
         * iQOO 13 (cores "2-7", from the pack): 12.3 tok/s at 2000 MB, 16.0 at 3000. A budget
         * below one token's experts (~33 MB) or a pack of another file throws. [expertPredictor]:
         * a trained predictor of the experts (MiniCPM5: OpenBMB's
         * `MiniCPM5-15B-A2_5B-expert_prefetch_predictor.safetensors`, 35 MB) to choose what the
         * cache reads ahead, same output; one of another model throws.
         */
        fun openExperts(
            path: String, cores: String, maxSeq: Int, expertCacheMb: Int, expertPack: String? = null, kvCache: KvCache = KvCache.F32,
            expertPredictor: String? = null,
        ) = Aether(
            nativeOpenExperts(
                path.toByteArray(), cores.toByteArray(), maxSeq, kvCache.ordinal, expertCacheMb.toLong() shl 20, expertPack?.toByteArray(),
                expertPredictor?.toByteArray(),
            ),
        )

        /**
         * Writes the expert pack of the mixture-of-experts model at [model] to [out], for
         * [openExperts]: the same expert bytes with each expert's matrices side by side (8.2 GB
         * for MiniCPM5 Q4_K_M; about 15 s on the iQOO 13). Once, at install or first launch, on
         * a background thread. Throws for a model without experts or a failed write.
         */
        fun packExperts(model: String, out: String) = nativePackExperts(model.toByteArray(), out.toByteArray())

        /**
         * [open] with a vision encoder ([mmproj], llama.cpp's mmproj GGUF): Intern-Decision's
         * (mmproj-Intern-Decision-0.8B-f16.gguf) for [decide] with images, LFM3-VL's
         * (mmproj-LFM3-VL-2B-F16.gguf or -Q8_0) for [chat] with [Message.images].
         * [imageMaxTokens]: the most tokens one image becomes, each 32 × 32
         * pixels (0: the default, 256). CPU.
         */
        fun openVision(path: String, mmproj: String, cores: String, maxSeq: Int, imageMaxTokens: Int = 0) =
            Aether(nativeOpenVision(path.toByteArray(), mmproj.toByteArray(), cores.toByteArray(), maxSeq, imageMaxTokens))

        /**
         * [open] with LFM3-Audio's audio encoder ([mmproj], e.g. mmproj-LFM3-Audio-2B-Q8_0.gguf)
         * for [chat] with [Message.audio] and [Transcriber.fromSession]. CPU.
         */
        fun openAudio(path: String, mmproj: String, cores: String, maxSeq: Int) =
            Aether(nativeOpenAudio(path.toByteArray(), mmproj.toByteArray(), cores.toByteArray(), maxSeq))

        /**
         * [openVision] / [openAudio] (LFM3-VL or LFM3-Audio, [mmproj] says which) with the LM's
         * prompt on the Hexagon DSP, the images' or clips' rows in it; LFM3-VL's vision encoder
         * runs on the DSP's matrix unit too. [dir] as in [openDsp]. With [cores] (like "2-7")
         * decode runs on a CPU copy of the model on those cores ([openDspCpuDecode]; on the
         * phone the fastest image chat, twice the memory); with "" on the DSP.
         */
        fun openMediaDsp(path: String, mmproj: String, dir: String, cores: String, maxSeq: Int, imageMaxTokens: Int = 0) =
            Aether(nativeOpenMediaDsp(path.toByteArray(), mmproj.toByteArray(), dir.toByteArray(), cores.toByteArray(), maxSeq, imageMaxTokens))

        /**
         * Loads a Q4_0 or Q4_K_M .gguf to decode on the GPU (Vulkan). With [cores] (like "2-7"),
         * a CPU copy of the model runs each prompt in one batch; with "" the GPU runs the
         * prompt, batched as well. Gemma 4 runs its prompt on the GPU either way
         * ([promptOnCpu] tells which).
         */
        fun openGpu(path: String, cores: String, maxSeq: Int) = Aether(nativeOpenGpu(path.toByteArray(), cores.toByteArray(), maxSeq))

        /**
         * Loads for the GPU prompt and the CPU decode: the prompt batched on the GPU, its KV
         * cache (and LFM3's conv states) copied into a CPU copy of the model on [cores],
         * which then decodes. Later turns prompt on the CPU. Gemma 4 and LFM3 only. Twice
         * the memory of [openGpu] ([decodeOnCpu] tells where decode runs).
         */
        fun openGpuCpuDecode(path: String, cores: String, maxSeq: Int) =
            Aether(nativeOpenGpuCpuDecode(path.toByteArray(), cores.toByteArray(), maxSeq))

        /**
         * Loads a --pure Q4_0 .gguf for the Hexagon DSP: the prompt on its matrix unit, then
         * one DSP call per token. [dir] is a writable directory the DSP's code is written to
         * and loaded from (the app's files directory).
         */
        fun openDsp(path: String, dir: String, maxSeq: Int) = Aether(nativeOpenDsp(path.toByteArray(), dir.toByteArray(), maxSeq))

        /**
         * [openDsp] with an LFM3 DFlash2 drafter ([draft], a `dflash`-architecture GGUF
         * such as LFM3-1.7B-DFlash2-Q4_0.gguf): both the target and the drafter run on the
         * DSP. Drafting is off until [setDraft] or [ChatOptions.draftK] turns it on (15 is
         * the drafter's block). The target must be LFM3 in a format the DSP takes (Q4_0 or
         * Q4_K_M); Q4_0 pays most.
         */
        fun openDspDraft(path: String, draft: String, dir: String, maxSeq: Int) =
            Aether(nativeOpenDspDraft(path.toByteArray(), draft.toByteArray(), dir.toByteArray(), maxSeq))

        /**
         * [openDsp] for the DSP's prompt and the CPU's decode: the prompt on the DSP, its KV
         * cache (and LFM3's conv states) copied into a CPU copy of the model on [cores], which
         * then decodes. LFM3 and Gemma 4, in twice the memory of [openDsp]; and Dory2
         * over one copy of the weights, where every prompt of 32 tokens or more uses the DSP.
         */
        fun openDspCpuDecode(path: String, dir: String, cores: String, maxSeq: Int) =
            Aether(nativeOpenDspCpuDecode(path.toByteArray(), dir.toByteArray(), cores.toByteArray(), maxSeq))

        @JvmStatic private external fun nativeOpen(path: ByteArray, cores: ByteArray, maxSeq: Int, kvCache: Int): Long

        @JvmStatic private external fun nativeOpenLoops(path: ByteArray, cores: ByteArray, maxSeq: Int, kvCache: Int, loops: Int): Long
        @JvmStatic private external fun nativeOpenLoopsDsp(
            path: ByteArray, dir: ByteArray, cores: ByteArray, maxSeq: Int, kvCache: Int, loops: Int,
        ): Long

        @JvmStatic private external fun nativeLoops(handle: Long): Int

        @JvmStatic private external fun nativeSetLoops(handle: Long, loops: Int)

        @JvmStatic private external fun nativeOpenExperts(
            path: ByteArray, cores: ByteArray, maxSeq: Int, kvCache: Int, expertCacheBytes: Long, expertPack: ByteArray?,
            expertPredictor: ByteArray?,
        ): Long

        @JvmStatic private external fun nativePackExperts(model: ByteArray, out: ByteArray)

        @JvmStatic private external fun nativeExpertCacheStats(handle: Long): LongArray?

        @JvmStatic private external fun nativeOpenVision(path: ByteArray, mmproj: ByteArray, cores: ByteArray, maxSeq: Int, imageMaxTokens: Int): Long

        @JvmStatic private external fun nativeOpenAudio(path: ByteArray, mmproj: ByteArray, cores: ByteArray, maxSeq: Int): Long

        @JvmStatic private external fun nativeChatAudio(
            handle: Long, roles: IntArray, contents: Array<ByteArray>, counts: IntArray, rates: IntArray, lengths: IntArray, samples: FloatArray,
            temperature: Float, topP: Float, maxTokens: Int, seed: Long, onText: OnText,
        ): DoubleArray

        @JvmStatic private external fun nativeChatSpeech(
            handle: Long, roles: IntArray, contents: Array<ByteArray>, counts: IntArray, rates: IntArray, lengths: IntArray, samples: FloatArray,
            temperature: Float, topP: Float, maxTokens: Int, seed: Long, onText: OnText, onAudio: Synthesizer.OnAudio,
        ): DoubleArray

        @JvmStatic private external fun nativeChatAudioPromptLen(
            handle: Long, roles: IntArray, contents: Array<ByteArray>, counts: IntArray, rates: IntArray, lengths: IntArray, samples: FloatArray,
        ): Int

        @JvmStatic private external fun nativeOpenGpu(path: ByteArray, cores: ByteArray, maxSeq: Int): Long

        @JvmStatic private external fun nativeOpenGpuCpuDecode(path: ByteArray, cores: ByteArray, maxSeq: Int): Long

        @JvmStatic private external fun nativeOpenDsp(path: ByteArray, dir: ByteArray, maxSeq: Int): Long

        @JvmStatic private external fun nativeOpenDspDraft(path: ByteArray, draft: ByteArray, dir: ByteArray, maxSeq: Int): Long

        @JvmStatic private external fun nativeOpenDspCpuDecode(path: ByteArray, dir: ByteArray, cores: ByteArray, maxSeq: Int): Long

        @JvmStatic private external fun nativeOpenMediaDsp(
            path: ByteArray, mmproj: ByteArray, dir: ByteArray, cores: ByteArray, maxSeq: Int, imageMaxTokens: Int,
        ): Long

        @JvmStatic private external fun nativeGenerate(
            handle: Long, prompt: ByteArray, chat: Boolean, temperature: Float, topP: Float,
            maxTokens: Int, seed: Long, onText: OnText,
        ): DoubleArray

        @JvmStatic private external fun nativeChat(
            handle: Long, roles: IntArray, contents: Array<ByteArray>, temperature: Float, topP: Float,
            maxTokens: Int, seed: Long, onText: OnText,
        ): DoubleArray

        @JvmStatic private external fun nativeChatPromptLen(handle: Long, roles: IntArray, contents: Array<ByteArray>): Int

        @JvmStatic private external fun nativeChatOpts(
            handle: Long, roles: IntArray, contents: Array<ByteArray>, floats: FloatArray, ints: IntArray, seed: Long, onPrompt: OnPrompt?, onText: OnText,
        ): DoubleArray

        @JvmStatic private external fun nativeChatJsonOpts(
            handle: Long, messages: ByteArray, tools: ByteArray?, floats: FloatArray, ints: IntArray, seed: Long, onPrompt: OnPrompt?, onText: OnText,
            reply: Array<ByteArray?>,
        ): DoubleArray

        @JvmStatic private external fun nativeHasTools(handle: Long): Boolean

        @JvmStatic private external fun nativeChatJson(
            handle: Long, messages: ByteArray, tools: ByteArray?, temperature: Float, topP: Float,
            maxTokens: Int, seed: Long, onText: OnText, reply: Array<ByteArray?>,
        ): DoubleArray

        @JvmStatic private external fun nativeChatVision(
            handle: Long, roles: IntArray, contents: Array<ByteArray>, counts: IntArray, widths: IntArray, heights: IntArray, rgb: ByteArray,
            temperature: Float, topP: Float, maxTokens: Int, seed: Long, onText: OnText,
        ): DoubleArray

        @JvmStatic private external fun nativeChatVisionPromptLen(
            handle: Long, roles: IntArray, contents: Array<ByteArray>, counts: IntArray, widths: IntArray, heights: IntArray, rgb: ByteArray,
        ): Int

        /** The images' pixels one after another. */
        private fun joined(images: List<Image>): ByteArray {
            val rgb = ByteArray(images.sumOf { it.rgb.size })
            var off = 0
            for (im in images) {
                im.rgb.copyInto(rgb, off)
                off += im.rgb.size
            }
            return rgb
        }

        @JvmStatic private external fun nativeContext(handle: Long): Int

        @JvmStatic private external fun nativeSetLookup(handle: Long, k: Int, ngram: Int)

        @JvmStatic private external fun nativeSetDraft(handle: Long, k: Int)

        @JvmStatic private external fun nativeSetSampling(handle: Long, topK: Int, minP: Float, repeatPenalty: Float, repeatLastN: Int)

        @JvmStatic private external fun nativeSetHideThink(handle: Long, hide: Boolean)

        @JvmStatic private external fun nativeSetThinking(handle: Long, thinking: Int)

        @JvmStatic private external fun nativePromptOnCpu(handle: Long): Boolean

        @JvmStatic private external fun nativeDecodeOnCpu(handle: Long): Boolean

        @JvmStatic private external fun nativeDecide(handle: Long, request: ByteArray): ByteArray

        @JvmStatic private external fun nativeDecideImages(handle: Long, request: ByteArray, widths: IntArray, heights: IntArray, rgb: ByteArray): ByteArray

        @JvmStatic private external fun nativeClose(handle: Long)
    }
}

/**
 * Turns pieces of UTF-8 into text. A piece can end in the middle of a
 * character (one emoji can span several tokens); those bytes wait here
 * until the next piece completes them.
 */
class Utf8Stream {
    private val decoder = Charsets.UTF_8.newDecoder()
        .onMalformedInput(CodingErrorAction.REPLACE)
        .onUnmappableCharacter(CodingErrorAction.REPLACE)
    private var pending = ByteArray(0)

    fun feed(bytes: ByteArray): String {
        val input = ByteBuffer.wrap(pending + bytes)
        val out = CharBuffer.allocate(input.remaining())
        decoder.decode(input, out, false)
        pending = ByteArray(input.remaining()).also { input.get(it) }
        return out.flip().toString()
    }
}
