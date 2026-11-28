package dev.aether

import java.io.IOException

/**
 * A failure of the engine, with the C ABI's code (`AETHER_ERR_*`) and its [kind]. It is an
 * [IOException], so code that catches those keeps working; catch this to tell a backend that
 * cannot run a model ([Kind.UNSUPPORTED]: try another) from a bad file ([Kind.LOAD]: another
 * backend fails the same way) or a turn that does not fit ([Kind.CONTEXT_FULL]).
 */
class AetherException(val code: Int, message: String) : IOException(message) {
    enum class Kind {
        /** A bad argument: a null or malformed value, an impossible request. */
        ARGUMENT,

        /** The model file is missing, unreadable or malformed. */
        LOAD,

        /** An internal error (a bug in the engine). */
        INTERNAL,

        /** The GPU or the DSP failed while running. */
        BACKEND,

        /**
         * This build, phone or backend cannot do it: no usable GPU or DSP (a locked phone
         * refuses the DSP's unsigned module), a model with no path on that backend, or a
         * request this model has no part for. Another backend may.
         */
        UNSUPPORTED,

        /** The prompt or conversation plus maxTokens does not fit the context. */
        CONTEXT_FULL,

        /** A code this version of the Kotlin layer does not know (a newer native library). */
        UNKNOWN,
    }

    val kind: Kind
        get() = when (code) {
            1 -> Kind.ARGUMENT
            2 -> Kind.LOAD
            3 -> Kind.INTERNAL
            4 -> Kind.BACKEND
            5 -> Kind.UNSUPPORTED
            6 -> Kind.CONTEXT_FULL
            else -> Kind.UNKNOWN
        }

    override fun toString() = "AetherException($kind, code $code): $message"
}
