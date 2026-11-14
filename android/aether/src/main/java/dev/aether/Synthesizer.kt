package dev.aether

/**
 * Text to speech (docs/text-to-speech.md) with Qwen3-TTS 12 Hz 0.6B CustomVoice ([open]: the
 * GGUF `aether quantize` makes from its checkpoint, what an app ships, or the
 * Hugging Face checkpoint directory itself), or with LFM3-Audio on the weights of a
 * session ([fromSession]), on the CPU, through the C interface's `aether_synthesizer_*`
 * and `aether_speak`. The audio is 24 kHz mono f32 in [-1, 1]. One call at a time per
 * instance.
 */
class Synthesizer private constructor(private var handle: Long) : AutoCloseable {
    /** Receives audio as it is made; returning false stops synthesis. */
    fun interface OnAudio {
        fun onAudio(samples: FloatArray): Boolean
    }

    /** `{"voices": [...], "languages": [...], "sample_rate": 24000}`. */
    fun info(): String {
        check(handle != 0L) { "synthesizer is closed" }
        return String(nativeInfo(handle), Charsets.UTF_8)
    }

    /**
     * Speaks [text], streaming the samples through [onAudio] (the first chunk after
     * one 80 ms frame, then 320 ms at a time; play them with an AudioTrack at 24000 Hz,
     * ENCODING_PCM_FLOAT). [voice]: one of the info's voices, or null for the first;
     * [language]: a name or ISO code ("en"), or null to let the model tell;
     * [temperature] < 0 is the model's default (Qwen3-TTS 0.9, LFM3-Audio 1.0), 0 greedy; [seed] 0 takes one from
     * the clock. Empty text or an unknown voice or language throws IOException.
     */
    fun speak(text: String, voice: String? = null, language: String? = null, temperature: Float = -1f, seed: Long = 0, onAudio: OnAudio) {
        check(handle != 0L) { "synthesizer is closed" }
        nativeSpeak(handle, text.toByteArray(), voice?.toByteArray(), language?.toByteArray(), temperature, seed, onAudio)
    }

    override fun close() {
        nativeClose(handle)
        handle = 0
    }

    companion object {
        init {
            System.loadLibrary("aether_jni")
        }

        /** The sample rate of the audio [speak] makes. */
        const val SAMPLE_RATE = 24000

        /**
         * Loads a Qwen3-TTS model: a GGUF from `aether quantize` (leave [format] and
         * [imatrix] at their defaults) or a checkpoint directory; [cores] like "2-7", or ""
         * for every core. For a directory, [format] quantizes the talker and code predictor
         * at load time ("f32", "q8_0", "q5_0", "q4_0" or "q4_k_m"), [imatrix] an importance
         * matrix file to quantize them with ("" for none).
         */
        fun open(dir: String, cores: String = "", format: String = "f32", imatrix: String = "") =
            Synthesizer(nativeOpen(dir.toByteArray(), cores.toByteArray(), format.toByteArray(), imatrix.toByteArray()))

        /**
         * A synthesizer on an LFM3-Audio session's weights (from [Aether.openAudio], its
         * mmproj with the speech generator), shared: it may outlive the session. Voices
         * "female" and "male"; the model card's languages (null: American English).
         */
        fun fromSession(session: Aether): Synthesizer {
            check(session.handle != 0L) { "session is closed" }
            return Synthesizer(nativeFromSession(session.handle))
        }

        @JvmStatic private external fun nativeOpen(dir: ByteArray, cores: ByteArray, format: ByteArray, imatrix: ByteArray): Long

        @JvmStatic private external fun nativeFromSession(session: Long): Long

        @JvmStatic private external fun nativeInfo(handle: Long): ByteArray

        @JvmStatic private external fun nativeSpeak(
            handle: Long, text: ByteArray, voice: ByteArray?, language: ByteArray?, temperature: Float, seed: Long, onAudio: OnAudio,
        )

        @JvmStatic private external fun nativeClose(handle: Long)
    }
}
