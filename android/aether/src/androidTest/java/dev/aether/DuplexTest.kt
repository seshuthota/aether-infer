package dev.aether

import android.content.Intent
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * The AAR's [Duplex] on the phone, pushing the same clip as the CLI and giving its turn
 * list (`plans/lfm3-duplex.md`, D8). The files come from `scripts/duplex-phone.sh` (the
 * deployment files, the sidecar and the clip) plus the CLI's own `q1-cli.json` for the
 * same files and options (`aether duplex ... --json q1-cli.json`):
 *
 *     adb push LFM3-Duplex-2B-Q4_0.gguf mmproj-LFM3-Duplex-Q8_0.gguf duplex.json \
 *         earhead.safetensors q1.wav q1-cli.json /data/local/tmp/aether/duplex/
 *
 * Skips when they are not there. The model and the clip are the reference's
 * non-commercial duplex release: they live in hostdata/ and are never in the AAR.
 */
@RunWith(AndroidJUnit4::class)
class DuplexTest {
    private val dir = File("/data/local/tmp/aether/duplex")
    private val model = File(dir, "LFM3-Duplex-2B-Q4_0.gguf")
    private val mmproj = File(dir, "mmproj-LFM3-Duplex-Q8_0.gguf")
    private val sidecar = File(dir, "duplex.json")
    private val head = File(dir, "earhead.safetensors")
    private val clip = File(dir, "q1.wav")
    private val cli = File(dir, "q1-cli.json")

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

    private class Turn(val start: Int, val backchannel: Boolean) {
        var end: Int? = null
        var byItself = false
        var r = Float.NaN
        val tokens = ArrayList<Int>()
        var samples = 0
    }

    /** One conversation over the clip: the turns, the listening readings, and the open session after [Duplex.finish]. */
    private data class Talk(val duplex: Duplex, val turns: List<Turn>, val listening: Int)

    /** Pushes the clip in 80 ms blocks through a conversation on [device], then calls [check] before closing it. */
    private fun talk(device: Duplex.Device, check: (Talk) -> Unit) {
        val files = listOf(model, mmproj, sidecar, head, clip, cli)
        assumeTrue("${files.joinToString()} missing; adb push them first", files.all { it.isFile })
        val samples = wav(clip)
        // A resumed activity keeps the vendor freezer off this process (see
        // DuplexTestActivity).
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val intent = Intent(instrumentation.targetContext, DuplexTestActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        val visible = instrumentation.startActivitySync(intent)
        Thread.sleep(500)
        val turns = ArrayList<Turn>()
        var answer: Turn? = null
        var listening = 0
        val duplex = try {
            Duplex.open(model.path, mmproj.path, sidecar.path, cores = "0-7", context = 8192, kvCache = Duplex.KvCache.F16, device = device)
        } catch (e: Throwable) {
            visible.finish()
            throw e
        }
        duplex.listener = object : Duplex.Listener {
            override fun onListening(frame: Int, pStart: Float, pAudioStart: Float, pBc: Float, started: Boolean, backchannel: Boolean) {
                listening++
            }

            override fun onText(token: Int) {
                answer?.tokens?.add(token)
            }

            override fun onTurnStart(frame: Int, backchannel: Boolean) {
                val t = Turn(frame, backchannel)
                turns.add(t)
                if (!backchannel) answer = t
            }

            override fun onTurnEnd(start: Int, end: Int?, backchannel: Boolean, byItself: Boolean, r: Float) {
                turns.lastOrNull { it.start == start && it.end == null }?.let {
                    it.end = end
                    it.byItself = byItself
                    it.r = r
                }
                // A murmur ending as an answer opens must not close the answer.
                if (answer?.backchannel == backchannel) answer = null
            }

            override fun onAudio(samples: FloatArray) {
                answer?.let { it.samples += samples.size }
            }
        }
        try {
            var at = 0
            while (at < samples.size) {
                val end = minOf(at + 1_280, samples.size)
                duplex.push(samples.copyOfRange(at, end))
                at = end
            }
            duplex.finish()
            check(Talk(duplex, turns, listening))
        } finally {
            duplex.close()
            visible.finish()
        }
    }

    @Test
    fun theTurnsMatchTheCli() = talk(Duplex.Device.CPU) { (duplex, turns, listening) ->
        val want = JSONObject(cli.readText())
        assertEquals(Duplex.Device.CPU, duplex.device)
        assertEquals("the session's next frame (the CLI's `frames`)", want.getInt("frames"), duplex.frame())
        assertFalse("the clip ends, the model does not close the turn", duplex.done())
        val rows = want.getJSONArray("turns")
        val answers = turns.filter { !it.backchannel }
        assertEquals("turns", rows.length(), answers.size)
        for (i in 0 until rows.length()) {
            val row = rows.getJSONObject(i)
            val t = answers[i]
            assertEquals("turn $i start_s", row.getDouble("start_s"), t.start * 0.08, 0.005)
            assertEquals("turn $i speech_frames", row.getInt("speech_frames"), (t.samples + 1_919) / 1_920)
            assertEquals("turn $i ended_by_itself", row.getBoolean("ended_by_itself"), t.end != null)
            assertEquals("turn $i text", row.getString("text"), duplex.detokenize(t.tokens.toIntArray()).trim())
        }
        // The live C ABI reads every row; the offline CLI hears its last one but does not read it.
        assertEquals("listening readings", want.getJSONArray("listening").length() + 1, listening)
        assertTrue("a turn is missing", answers.isNotEmpty())
        // DE3: the room left. Every step feeds at least two rows (the user's and a
        // frame), so the positions pass twice the steps and stay inside the context.
        assertEquals("contextLength", 8192, duplex.contextLength)
        assertTrue("positions ${duplex.positions} for ${duplex.frame()} frames", duplex.positions > 2 * (duplex.frame() - 1))
        assertTrue("positions ${duplex.positions} inside the context", duplex.positions < duplex.contextLength - 256)
    }

    /**
     * [Duplex.Device.AUTO] opens on the GPU here, and the GPU answers as the CPU does: the
     * first answer at the same frame with the same text. Its speech's length is the
     * sampler's (the CPU's own spread over seeds was 57-68 frames on this clip,
     * `results/lfm3-duplex/phone-2026-12-06-gpu-output.md`), so it is not compared.
     */
    @Test
    fun theGpuAnswersAsTheCpu() = talk(Duplex.Device.AUTO) { (duplex, turns, listening) ->
        assumeTrue("AUTO chose ${duplex.device}: no GPU in this build or phone", duplex.device == Duplex.Device.GPU)
        val want = JSONObject(cli.readText()).getJSONArray("turns").getJSONObject(0)
        val first = turns.first { !it.backchannel }
        assertEquals("start_s", want.getDouble("start_s"), first.start * 0.08, 0.005)
        assertEquals("text", want.getString("text"), duplex.detokenize(first.tokens.toIntArray()).trim())
        assertTrue("no listening readings", listening > 0)
    }
}
