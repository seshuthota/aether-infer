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
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * The AAR's [Aether.chat] with a clip and [Transcriber.fromSession] on the phone
 * (LFM3-Audio, plans/next-six.md T2), with the files an app ships and JFK's clip, pushed
 * by hand first:
 *
 *     adb push hostdata/lfm3-audio/gguf/LFM3-Audio-2B-Q4_K_M.gguf \
 *         hostdata/lfm3-audio/gguf/mmproj-LFM3-Audio-2B-Q8_0.gguf testdata/audio/jfk.wav /data/local/tmp/aether/
 *
 * Skips when they are not there. The model is checked against transformers on the PC
 * (crates/aether/src/model/lfm3_audio.rs); this checks the binding: samples in, the
 * reference's transcript out, the prompt length, the transcriber and the synthesizer on
 * the same weights, an interleaved reply, the refusals.
 *
 * Three short tests rather than one: the iQOO 13's vendor freezer freezes an instrumentation
 * process about 10 s after it starts, so each runs in its own process
 * (`am instrument -e class dev.aether.AudioChatTest#hearsAClip ...`).
 */
@RunWith(AndroidJUnit4::class)
class AudioChatTest {
    private val dir = File("/data/local/tmp/aether")
    private val model = File(dir, "LFM3-Audio-2B-Q4_K_M.gguf")
    private val mmproj = File(dir, "mmproj-LFM3-Audio-2B-Q8_0.gguf")
    private val jfk = File(dir, "jfk.wav")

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

    private fun files() = assumeTrue("$model, $mmproj or $jfk missing; adb push them first", model.isFile && mmproj.isFile && jfk.isFile)

    private val want = "ask not what your country can do for you"

    @Test
    fun hearsAClip() {
        files()
        val clip = Aether.Audio(wav(jfk))
        Aether.openAudio(model.path, mmproj.path, "2-7", 1024).use { s ->
            val ask = listOf(Aether.Message(Aether.Role.SYSTEM, "Perform ASR in English."), Aether.Message(Aether.Role.USER, "", audio = listOf(clip)))
            // HF's prompt: 138 audio tokens and the text.
            assertEquals(158, s.promptLength(ask))
            val out = StringBuilder()
            val st = s.chat(ask, 0f, 1f, 64, 1) { out.append(String(it, Charsets.UTF_8)); true }
            assertTrue(out.toString(), out.contains(want))
            assertEquals(158, st.prefillTokens)

            Transcriber.fromSession(s).use { t ->
                val j = JSONObject(t.transcribe(clip.samples, 16000, "en"))
                assertTrue(j.toString(), j.getString("text").contains(want))
                assertEquals("en", j.getString("language"))
            }
        }
    }

    @Test
    fun speaks() {
        files()
        Aether.openAudio(model.path, mmproj.path, "2-7", 1024).use { s ->
            // Speech out: TTS on the session's weights, and an interleaved reply.
            Synthesizer.fromSession(s).use { tts ->
                var n = 0
                tts.speak("Hello there.", voice = "male", seed = 7) { n += it.size; true }
                assertTrue("$n samples", n > Synthesizer.SAMPLE_RATE / 2 && n % 1920 == 0)
            }
            val text = StringBuilder()
            var samples = 0
            val q = listOf(Aether.Message(Aether.Role.USER, "What is the capital of France?"))
            val sp = s.chatSpeech(q, -1f, 1f, 400, 5, { text.append(String(it, Charsets.UTF_8)); true }, { samples += it.size; true })
            assertTrue(text.toString(), text.startsWith("The capital of France is Paris"))
            assertTrue("$samples samples", samples > Synthesizer.SAMPLE_RATE)
            assertEquals(Aether.Finish.END_OF_TURN, sp.finish)
        }
    }

    @Test
    fun refusesWhatItCannotHear() {
        files()
        val clip = Aether.Audio(wav(jfk))
        Aether.openAudio(model.path, mmproj.path, "2-7", 256).use { s ->
            try {
                s.chat(listOf(Aether.Message(Aether.Role.USER, "", audio = listOf(Aether.Audio(clip.samples, 44100)))), 0f, 1f, 4, 1) { true }
                fail("44.1 kHz must throw")
            } catch (e: IOException) {
                assertTrue(e.message!!, e.message!!.contains("16 kHz"))
            }
        }
        // A session without the audio encoder refuses clips.
        Aether.open(model.path, "2-7", 256).use { s ->
            try {
                s.promptLength(listOf(Aether.Message(Aether.Role.USER, "x", audio = listOf(clip))))
                fail("a session without an audio encoder must throw")
            } catch (e: IOException) {
                assertTrue(e.message!!, e.message!!.contains("audio encoder"))
            }
        }
    }
}
