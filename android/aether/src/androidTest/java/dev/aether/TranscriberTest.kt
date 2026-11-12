package dev.aether

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * The AAR's [Transcriber] on the phone, against the same clip and transcript
 * as `aether transcribe` (scripts/adb-run.sh pushes testdata to
 * /data/local/tmp/aether, so run the phone suite first). Skips when that data
 * is not there.
 */
@RunWith(AndroidJUnit4::class)
class TranscriberTest {
    private val root = File("/data/local/tmp/aether")

    /** Mono 16-bit PCM from a WAV file, the `data` chunk as f32 in [-1, 1]. */
    private fun wav(file: File): FloatArray {
        val b = file.readBytes()
        var p = 12
        while (p + 8 <= b.size) {
            val id = String(b, p, 4, Charsets.US_ASCII)
            val n = ByteBuffer.wrap(b, p + 4, 4).order(ByteOrder.LITTLE_ENDIAN).int
            if (id == "data") {
                val s = ByteBuffer.wrap(b, p + 8, n).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                return FloatArray(s.remaining()) { s.get(it) / 32768f }
            }
            p += 8 + n + (n and 1)
        }
        error("no data chunk in ${file.path}")
    }

    @Test
    fun transcribesJfkLikeTheCli() {
        val dir = File(root, "testdata/models/whisper-base")
        assumeTrue("$dir missing; run cargo test --target aarch64-linux-android first", dir.isDirectory)
        val samples = wav(File(root, "testdata/audio/jfk.wav"))
        assertTrue("jfk.wav: ${samples.size} samples", samples.size in 175000..177000)

        Transcriber.open(dir.path, "0-5").use {
            val j = JSONObject(it.transcribe(samples, 16000, "en", false))
            assertEquals("en", j.getString("language"))
            assertEquals(
                "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.",
                j.getString("text").trim(),
            )
            assertTrue(j.getDouble("elapsed_ms") >= 0.0)
            assertEquals(1, j.getJSONArray("segments").length())
        }
    }

    /** Moonshine Streaming picks the model up through `Transcriber` too. */
    @Test
    fun transcribesJfkWithMoonshineLikeTheCli() {
        val dir = File(root, "testdata/models/moonshine-streaming-tiny")
        assumeTrue("$dir missing; run cargo test --target aarch64-linux-android first", dir.isDirectory)
        val samples = wav(File(root, "testdata/audio/jfk.wav"))

        Transcriber.open(dir.path, "0-5").use {
            val j = JSONObject(it.transcribe(samples, 16000, "en", false))
            assertEquals("en", j.getString("language"))
            assertEquals(
                "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.",
                j.getString("text").trim(),
            )
            assertEquals(1, j.getJSONArray("segments").length())
        }
    }
}
