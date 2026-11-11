package dev.aether

/**
 * Speech to text with Whisper (docs/speech.md): a Hugging Face checkpoint directory
 * (openai/whisper-tiny, -base, -small: config.json, generation_config.json,
 * model.safetensors, tokenizer.json) on the CPU, through the C interface's
 * `aether_transcriber_*`. One call at a time per instance.
 */
class Transcriber private constructor(private var handle: Long) : AutoCloseable {
    /**
     * Transcribes mono PCM [samples] in [-1, 1] at [rate] Hz (16000: resample first).
     * [language]: "en", "de", … or null to detect it from the first 30 seconds;
     * [translate] translates into English. The result is JSON:
     * `{"text", "language", "segments": [{"start", "end", "text"}], "elapsed_ms"}`,
     * times in seconds. A wrong rate, an unknown language or no samples throws IOException.
     */
    fun transcribe(samples: FloatArray, rate: Int = 16000, language: String? = null, translate: Boolean = false): String {
        check(handle != 0L) { "transcriber is closed" }
        return String(nativeTranscribe(handle, samples, rate, language?.toByteArray(), translate), Charsets.UTF_8)
    }

    override fun close() {
        nativeClose(handle)
        handle = 0
    }

    companion object {
        init {
            System.loadLibrary("aether_jni")
        }

        /** Loads a Whisper checkpoint directory; [cores] like "2-7", or "" for every core. */
        fun open(dir: String, cores: String = "") = Transcriber(nativeOpen(dir.toByteArray(), cores.toByteArray()))

        @JvmStatic private external fun nativeOpen(dir: ByteArray, cores: ByteArray): Long

        @JvmStatic private external fun nativeTranscribe(handle: Long, samples: FloatArray, rate: Int, language: ByteArray?, translate: Boolean): ByteArray

        @JvmStatic private external fun nativeClose(handle: Long)
    }
}
