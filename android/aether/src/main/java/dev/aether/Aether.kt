package dev.aether

import java.nio.ByteBuffer
import java.nio.CharBuffer
import java.nio.charset.CodingErrorAction

/**
 * A loaded model: the engine's C interface (crates/aether-capi/include/aether.h)
 * through the JNI shim in src/main/cpp/aether_jni.c. Use one instance from one thread
 * at a time; the engine pins the thread that opens it to the fastest core,
 * so open and generate on the same thread.
 */
class Aether private constructor(private var handle: Long) : AutoCloseable {
    /** Receives raw UTF-8 bytes; return false to stop generating. */
    fun interface OnText {
        fun onText(bytes: ByteArray): Boolean
    }

    class Stats(val prefillTokens: Int, val prefillMs: Double, val decodeTokens: Int, val decodeMs: Double)

    /** Generates a reply to [prompt]; [chat] uses the model's chat template. */
    fun generate(prompt: String, chat: Boolean, temperature: Float, topP: Float, maxTokens: Int, seed: Long, onText: OnText): Stats {
        check(handle != 0L) { "session is closed" }
        val s = nativeGenerate(handle, prompt.toByteArray(), chat, temperature, topP, maxTokens, seed, onText)
        return Stats(s[0].toInt(), s[1], s[2].toInt(), s[3])
    }

    /**
     * Prompt lookup decoding for later [generate] calls: up to [k] draft
     * tokens copied from earlier text, checked in one batched pass. Faster
     * when the reply repeats the prompt; [k] = 0 turns it off.
     */
    fun setLookup(k: Int, ngram: Int = 2) {
        check(handle != 0L) { "session is closed" }
        nativeSetLookup(handle, k, ngram)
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

    /**
     * Whether prompts run on the CPU: a CPU session, or a GPU one opened with cores for a
     * model that takes a CPU prompt (not Gemma 4: its GPU prompt runs on the GPU).
     */
    val promptOnCpu: Boolean
        get() {
            check(handle != 0L) { "session is closed" }
            return nativePromptOnCpu(handle)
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
        fun open(path: String, cores: String, maxSeq: Int) = Aether(nativeOpen(path.toByteArray(), cores.toByteArray(), maxSeq))

        /**
         * Loads a Q4_0 or Q4_K_M .gguf to decode on the GPU (Vulkan). With [cores] (like "2-7"),
         * a CPU copy of the model runs each prompt in one batch; with "" the GPU runs the
         * prompt, batched as well. Gemma 4 runs its prompt on the GPU either way
         * ([promptOnCpu] tells which).
         */
        fun openGpu(path: String, cores: String, maxSeq: Int) = Aether(nativeOpenGpu(path.toByteArray(), cores.toByteArray(), maxSeq))

        /**
         * Loads a --pure Q4_0 .gguf for the Hexagon DSP: the prompt on its matrix unit, then
         * one DSP call per token. [dir] is a writable directory the DSP's code is written to
         * and loaded from (the app's files directory).
         */
        fun openDsp(path: String, dir: String, maxSeq: Int) = Aether(nativeOpenDsp(path.toByteArray(), dir.toByteArray(), maxSeq))

        @JvmStatic private external fun nativeOpen(path: ByteArray, cores: ByteArray, maxSeq: Int): Long

        @JvmStatic private external fun nativeOpenGpu(path: ByteArray, cores: ByteArray, maxSeq: Int): Long

        @JvmStatic private external fun nativeOpenDsp(path: ByteArray, dir: ByteArray, maxSeq: Int): Long

        @JvmStatic private external fun nativeGenerate(
            handle: Long, prompt: ByteArray, chat: Boolean, temperature: Float, topP: Float,
            maxTokens: Int, seed: Long, onText: OnText,
        ): DoubleArray

        @JvmStatic private external fun nativeSetLookup(handle: Long, k: Int, ngram: Int)

        @JvmStatic private external fun nativeSetHideThink(handle: Long, hide: Boolean)

        @JvmStatic private external fun nativeSetThinking(handle: Long, thinking: Int)

        @JvmStatic private external fun nativePromptOnCpu(handle: Long): Boolean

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
