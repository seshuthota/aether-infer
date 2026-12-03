package dev.aether

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import org.json.JSONObject
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * A full-duplex voice conversation on LFM3-Audio: 16 kHz mono in, 24 kHz out, one 80 ms
 * step at a time, on the CPU (`plans/lfm3-duplex.md`; the C ABI's `aether_duplex_*`).
 *
 * The weights, the sidecar and the ear head are MAdel121/LFM3-Audio-2B-Full-Duplex's
 * non-commercial duplex release: an app loads the user's own files and bundles none.
 *
 * Two ways to run it:
 * - [push] feeds 16 kHz samples from the caller's thread (a file, an instrumented test);
 *   [finish] flushes the codec's tail and closes what is open.
 * - [start] opens the microphone ([AudioRecord], `VOICE_COMMUNICATION`) and the speaker
 *   ([AudioTrack], 24 kHz) and runs the loop on three threads: the microphone fills a
 *   ring, the engine calls [push] as each 80 ms row of input is complete, and the audio
 *   goes to the speaker's own thread. [stop] ends it.
 *
 * Events are delivered to [listener] on the thread that called [push] (the engine thread
 * under [start]). Headphones only: there is no echo cancellation, so a speaker feeds the
 * model its own voice.
 */
class Duplex private constructor(@Volatile private var handle: Long) : AutoCloseable {
    /** What a step produced; one per event, in order (see [aether.h](crates/aether-capi/include/aether.h)). */
    interface Listener {
        /** A listening step's readings: `p_start` (an answer opens above the bar), the model's own `p_audio_start`, and the murmur reading after its gates. */
        fun onListening(frame: Int, pStart: Float, pAudioStart: Float, pBc: Float, started: Boolean, backchannel: Boolean) {}

        /** One token of a reply; collect a turn's and [detokenize] them at its end. */
        fun onText(token: Int) {}

        /** A turn (an answer, or a murmur when [backchannel]) opened at this frame. */
        fun onTurnStart(frame: Int, backchannel: Boolean) {}

        /**
         * A turn closed. [end] is where it ended (`null`: the audio ran out or a text
         * token closed it — [done] tells them apart), [byItself] whether the model ended
         * it, and [r] the stop reading that did (`NaN` otherwise). A backchannel's text
         * is empty.
         */
        fun onTurnEnd(start: Int, end: Int?, backchannel: Boolean, byItself: Boolean, r: Float) {}

        /** 24 kHz mono speech: a frame of a turn or a murmur's row, already at its gain. */
        fun onAudio(samples: FloatArray) {}
    }

    /** The KV cache's element format (the C ABI's `AETHER_KV_*`). */
    enum class KvCache { F32, F16 }

    /** Receives the steps' events; set it before [push] or [start]. */
    var listener: Listener? = null

    /** Steps heard but dropped by [start]'s microphone ring, and frames dropped by its speaker queue. */
    val droppedMicBlocks: Long get() = micDropped.get()
    val droppedAudioBlocks: Long get() = audioDropped.get()

    /** The speaker's underruns, as [AudioTrack.getUnderrunCount] reports at [stop]. */
    var speakerUnderruns: Int = 0
        private set

    /** Feeds 16 kHz mono samples in [-1, 1] (any number) and delivers the steps they complete. */
    fun push(samples: FloatArray) {
        check(handle != 0L) { "the conversation is closed" }
        nativePush(handle, samples)
    }

    /** The end of the audio: the held-back tail and the open turns. Idempotent. */
    fun finish() {
        check(handle != 0L) { "the conversation is closed" }
        nativeFinish(handle)
    }

    /** The next step's frame (the reference's `seq.k`): after a run, the conversation's length in 80 ms frames. */
    fun frame(): Int {
        check(handle != 0L) { "the conversation is closed" }
        return nativeFrame(handle)
    }

    /**
     * Whether the conversation is over: the model closed the turn, the context is full but its
     * last 256 positions (a longer talk needs a larger `context`), or the listener stopped it.
     */
    fun done(): Boolean = handle == 0L || nativeDone(handle)

    /** A turn's tokens as text, the speech markers dropped (the CLI's `--json`). */
    fun detokenize(tokens: IntArray): String {
        check(handle != 0L) { "the conversation is closed" }
        return String(nativeDetokenize(handle, tokens, tokens.size), Charsets.UTF_8)
    }

    // ---------------------------------------------------------------- live audio

    private val running = AtomicBoolean(false)
    private val micQueue = ArrayBlockingQueue<FloatArray>(64)
    private val audioQueue = ArrayBlockingQueue<FloatArray>(64)
    private val micDropped = AtomicLong()
    private val audioDropped = AtomicLong()
    private val failure = AtomicReference<Throwable?>(null)
    private var mic: AudioRecord? = null
    private var track: AudioTrack? = null
    private var threads: List<Thread> = emptyList()
    private var engineThread: Thread? = null

    /** [start] ran: the conversation is finished when its loop ends, so it cannot start again. */
    private var started = false

    /**
     * Starts the microphone, the engine and the speaker. Needs the `RECORD_AUDIO`
     * permission (granted); throws [IllegalStateException] if the phone has no 16 kHz
     * input or 24 kHz output. Headphones only.
     */
    fun start() {
        check(handle != 0L) { "the conversation is closed" }
        check(!started) { "a conversation starts once: open a new one" }
        check(running.compareAndSet(false, true)) { "already running" }
        val inMin = AudioRecord.getMinBufferSize(IN_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT)
        val record = AudioRecord(
            MediaRecorder.AudioSource.VOICE_COMMUNICATION,
            IN_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_FLOAT,
            maxOf(inMin, BLOCK * 4),
        )
        if (record.state != AudioRecord.STATE_INITIALIZED) {
            record.release()
            running.set(false)
            throw IllegalStateException("AudioRecord: no 16 kHz VOICE_COMMUNICATION input (RECORD_AUDIO granted?)")
        }
        val outMin = AudioTrack.getMinBufferSize(OUT_RATE, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_FLOAT)
        val speaker = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                    .setSampleRate(OUT_RATE)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build(),
            )
            .setTransferMode(AudioTrack.MODE_STREAM)
            .setBufferSizeInBytes(maxOf(outMin, FRAME * 4 * 4))
            .build()
        if (speaker.state != AudioTrack.STATE_INITIALIZED) {
            speaker.release()
            record.release()
            running.set(false)
            throw IllegalStateException("AudioTrack: no 24 kHz output")
        }
        mic = record
        track = speaker
        started = true
        record.startRecording()
        speaker.play()
        val engine = Thread({ engineLoop() }, "aether-duplex-engine")
        engineThread = engine
        threads = listOf(
            Thread({ micLoop(record) }, "aether-duplex-mic").apply { start() },
            engine.apply { start() },
            Thread({ speakerLoop(speaker) }, "aether-duplex-speaker").apply { start() },
        )
    }

    /**
     * Stops [start]'s threads and releases the devices; the conversation is [finish]ed
     * (its tail and open turns delivered) and can be read afterwards. A failure in a
     * thread is thrown here. Not from the [listener] (the engine thread): it waits for
     * that thread.
     */
    fun stop() {
        check(Thread.currentThread() !== engineThread) { "stop() from the listener would wait for itself" }
        running.set(false)
        if (mic == null && track == null && threads.isEmpty()) return
        try {
            mic?.stop()
        } catch (_: IllegalStateException) {
        }
        offerLast(micQueue, END)
        // The engine thread is inside the native handle until it returns: wait for it
        // however long a step takes, so close() never frees the handle under it.
        engineThread?.let { joinFully(it) }
        engineThread = null
        // The other two touch only the devices; a stalled speaker must not hang stop().
        runCatching { track?.pause() }
        runCatching { track?.flush() }
        threads.forEach { runCatching { it.join(2_000) } }
        mic?.release()
        track?.release()
        mic = null
        track = null
        threads = emptyList()
        failure.get()?.let { throw it }
    }

    override fun close() {
        try {
            stop()
        } finally {
            if (handle != 0L) {
                nativeClose(handle)
                handle = 0
            }
        }
    }

    private fun joinFully(t: Thread) {
        var interrupted = false
        while (t.isAlive) {
            try {
                t.join()
            } catch (_: InterruptedException) {
                interrupted = true
            }
        }
        if (interrupted) Thread.currentThread().interrupt()
    }

    private fun micLoop(record: AudioRecord) {
        val block = FloatArray(BLOCK)
        while (running.get()) {
            val n = record.read(block, 0, block.size, AudioRecord.READ_BLOCKING)
            if (!running.get()) break
            if (n == 0) continue
            if (n < 0) {
                // ERROR_DEAD_OBJECT (the input went away), ERROR_INVALID_OPERATION, ...:
                // retrying spins a core. End the conversation and report it at stop().
                failure.compareAndSet(null, IllegalStateException("AudioRecord.read failed: $n"))
                running.set(false)
                offerLast(micQueue, END)
                break
            }
            val chunk = if (n == block.size) block.copyOf() else block.copyOf(n)
            micDropped.addAndGet(offerLast(micQueue, chunk))
        }
    }

    private fun engineLoop() {
        try {
            while (running.get()) {
                val chunk = micQueue.poll(100, TimeUnit.MILLISECONDS) ?: continue
                if (chunk.isEmpty()) break
                push(chunk)
                if (done()) break
            }
        } catch (t: Throwable) {
            failure.compareAndSet(null, t)
        } finally {
            // The tail and the open turns, after a failure too, so the listener sees every
            // turn closed (after the listener's own exception the conversation is stopped
            // and this delivers nothing).
            try {
                finish()
            } catch (t: Throwable) {
                failure.compareAndSet(null, t)
            }
            running.set(false)
            // The speaker must see the end even when its queue is full.
            offerLast(audioQueue, END)
        }
    }

    private fun speakerLoop(speaker: AudioTrack) {
        try {
            while (true) {
                val chunk = audioQueue.take()
                if (chunk.isEmpty()) break
                speaker.write(chunk, 0, chunk.size, AudioTrack.WRITE_BLOCKING)
            }
            speakerUnderruns = speaker.underrunCount
        } catch (t: Throwable) {
            failure.compareAndSet(null, t)
        }
    }

    /** Called by the JNI shim on the engine thread. */
    @Suppress("unused")
    private fun onDuplexEvent(event: String, pcm: FloatArray?) {
        val o = JSONObject(event)
        when (o.getString("type")) {
            "audio" -> pcm?.let {
                if (running.get()) audioDropped.addAndGet(offerLast(audioQueue, it))
                listener?.onAudio(it)
            }
            "text" -> listener?.onText(o.getInt("token"))
            "turn_start" -> listener?.onTurnStart(o.getInt("frame"), o.getBoolean("backchannel"))
            "turn_end" -> listener?.onTurnEnd(
                o.getInt("start"),
                if (o.isNull("end")) null else o.getInt("end"),
                o.getBoolean("backchannel"),
                o.getBoolean("by_itself"),
                number(o, "r"),
            )
            "listening" -> listener?.onListening(
                o.getInt("frame"),
                number(o, "p_start"),
                number(o, "p_audio_start"),
                number(o, "p_bc"),
                o.getBoolean("started"),
                o.getBoolean("backchannel"),
            )
        }
    }

    /** Queues [item], dropping the oldest entries until it fits; returns how many were dropped. */
    private fun offerLast(queue: ArrayBlockingQueue<FloatArray>, item: FloatArray): Long {
        var dropped = 0L
        while (!queue.offer(item)) {
            if (queue.poll() != null) dropped++
        }
        return dropped
    }

    private fun number(o: JSONObject, key: String): Float = if (o.isNull(key)) Float.NaN else o.getDouble(key).toFloat()

    companion object {
        init {
            System.loadLibrary("aether_jni")
        }

        private const val IN_RATE = 16_000
        private const val OUT_RATE = 24_000

        /** 80 ms at 16 kHz. */
        private const val BLOCK = 1_280

        /** 80 ms at 24 kHz. */
        private const val FRAME = 1_920
        private val END = FloatArray(0)

        /**
         * Opens a conversation on an LFM3-Audio GGUF ([model]) with its audio mmproj and the
         * reference's sidecar (`sidecar`: duplex.json, next to earhead.safetensors). [cores]
         * as in [Aether.open] ("" one unpinned thread; "0-7" one per core on an 8-core
         * phone). The rest default to the CLI's: the sidecar's thresholds and samplers, a
         * 4096-token context (about 2.7 minutes) and the f32 KV cache.
         */
        fun open(
            model: String,
            mmproj: String,
            sidecar: String,
            cores: String = "",
            context: Int = 4096,
            kvCache: KvCache = KvCache.F32,
            seed: Long = -1,
            startOver: Float = -1f,
            endOver: Float = -1f,
            bcGain: Float = -1f,
            textPenalty: Float = -1f,
            speechTopK: Int = -1,
            backchannels: Boolean = true,
        ): Duplex {
            // The shim keeps the object for its callback, so it needs it before
            // the handle exists.
            val duplex = Duplex(0)
            duplex.handle = nativeOpen(
                model.toByteArray(),
                mmproj.toByteArray(),
                sidecar.toByteArray(),
                context,
                kvCache.ordinal,
                cores.toByteArray(),
                seed,
                startOver,
                endOver,
                bcGain,
                textPenalty,
                speechTopK,
                if (backchannels) 1 else 0,
                duplex,
            )
            return duplex
        }

        @JvmStatic
        private external fun nativeOpen(
            model: ByteArray,
            mmproj: ByteArray,
            sidecar: ByteArray,
            context: Int,
            kvCache: Int,
            cores: ByteArray,
            seed: Long,
            startOver: Float,
            endOver: Float,
            bcGain: Float,
            textPenalty: Float,
            speechTopK: Int,
            backchannels: Int,
            listener: Any?,
        ): Long

        @JvmStatic
        private external fun nativePush(handle: Long, samples: FloatArray)
        @JvmStatic
        private external fun nativeFinish(handle: Long)
        @JvmStatic
        private external fun nativeFrame(handle: Long): Int
        @JvmStatic
        private external fun nativeDone(handle: Long): Boolean
        @JvmStatic
        private external fun nativeDetokenize(handle: Long, tokens: IntArray, n: Int): ByteArray
        @JvmStatic
        private external fun nativeClose(handle: Long)
    }
}
