package dev.aether

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.IOException

/**
 * The AAR's [Synthesizer] on the phone. The checkpoint (2.5 GB with the codec) is not
 * in testdata/, so push it by hand first:
 *
 *     adb push hostdata/Qwen3-TTS-12Hz-0.6B-CustomVoice /data/local/tmp/aether/
 *
 * Skips when it is not there. The waveform itself is checked against the reference
 * on the PC (crates/aether/src/model/qwen3tts.rs); this checks the binding.
 */
@RunWith(AndroidJUnit4::class)
class SynthesizerTest {
    private val dir = File("/data/local/tmp/aether/Qwen3-TTS-12Hz-0.6B-CustomVoice")

    @Test
    fun speaksThroughTheBinding() {
        assumeTrue("$dir missing; adb push it first", File(dir, "speech_tokenizer").isDirectory)
        Synthesizer.open(dir.path, "0-5").use { tts ->
            val info = JSONObject(tts.info())
            assertEquals(Synthesizer.SAMPLE_RATE, info.getInt("sample_rate"))
            assertEquals(9, info.getJSONArray("voices").length())

            // Greedy, so two runs agree; the first chunk is one frame (80 ms).
            val chunks = mutableListOf<FloatArray>()
            tts.speak("Hello from the phone.", "ryan", "en", 0f, 1) { chunks.add(it); true }
            assertEquals(1920, chunks[0].size)
            val total = chunks.sumOf { it.size }
            assertTrue("$total samples", total in 24000..24000 * 6)
            assertTrue(chunks.all { c -> c.all { it in -1f..1f } })

            var again = 0
            tts.speak("Hello from the phone.", "ryan", "en", 0f, 1) { again += it.size; true }
            assertEquals(total, again)

            // Stopping after the first chunk.
            var calls = 0
            tts.speak("A longer sentence that would take a few seconds to say.", "serena", "en", 0.9f, 7) { calls++; false }
            assertEquals(1, calls)

            try {
                tts.speak("x", "alloy") { true }
                fail("an unknown voice must throw")
            } catch (e: IOException) {
                assertTrue(e.message!!, e.message!!.contains("alloy"))
            }
        }
    }
}
