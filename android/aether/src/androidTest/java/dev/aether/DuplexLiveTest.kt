package dev.aether

import android.content.Intent
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * The AAR's live loop on the phone: [Duplex.start] opens the microphone (16 kHz,
 * `VOICE_COMMUNICATION`) and the speaker (24 kHz), the engine steps on the microphone's
 * rows, and [Duplex.stop] closes both. The files are the D8 ones
 * (`scripts/duplex-phone.sh` pushes them); `RECORD_AUDIO` must be granted
 * (`adb shell pm grant dev.aether.test android.permission.RECORD_AUDIO`). Talk into the
 * phone during the run to hear the model; the test only checks that the loop runs and
 * steps, not the turn-taking (that is a listener's call).
 */
@RunWith(AndroidJUnit4::class)
class DuplexLiveTest {
    private val dir = File("/data/local/tmp/aether/duplex")
    private val model = File(dir, "LFM3-Duplex-2B-Q4_0.gguf")
    private val mmproj = File(dir, "mmproj-LFM3-Duplex-Q8_0.gguf")
    private val sidecar = File(dir, "duplex.json")
    private val head = File(dir, "earhead.safetensors")

    @Test
    fun theMicrophoneAndTheSpeakerRun() {
        assumeTrue("${model.path} missing; adb push the duplex files first", listOf(model, mmproj, sidecar, head).all { it.isFile })
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val intent = Intent(instrumentation.targetContext, DuplexTestActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        val visible = instrumentation.startActivitySync(intent)
        val duplex = Duplex.open(model.path, mmproj.path, sidecar.path, cores = "0-7", context = 8192, kvCache = Duplex.KvCache.F16)
        var listening = 0
        var inputBlocks = 0
        var inputSamples = 0L
        val ended = java.util.concurrent.CopyOnWriteArrayList<Pair<Duplex.EndReason, Throwable?>>()
        duplex.listener = object : Duplex.Listener {
            override fun onListening(frame: Int, pStart: Float, pAudioStart: Float, pBc: Float, started: Boolean, backchannel: Boolean) {
                listening++
            }

            override fun onInput(samples: FloatArray) {
                inputBlocks++
                inputSamples += samples.size
            }

            override fun onEnded(reason: Duplex.EndReason, error: Throwable?) {
                ended.add(reason to error)
            }
        }
        try {
            assertEquals("contextLength", 8192, duplex.contextLength)
            val before = duplex.positions
            duplex.start()
            Thread.sleep(8_000)
            val during = duplex.liveStats
            duplex.stop()
            val stats = duplex.liveStats
            val frames = duplex.frame()
            assertTrue("the engine stepped: $frames frames, $listening listening steps", frames > 20 && listening > 20)
            // DE1: one end, after stop(), with no error.
            assertEquals("one onEnded", 1, ended.size)
            assertEquals("the reason", Duplex.EndReason.STOPPED, ended[0].first)
            assertNull("no error", ended[0].second)
            // DE2: the microphone's 80 ms blocks reached the listener, about 8 s of them.
            assertTrue("$inputBlocks input blocks", inputBlocks > 20 && inputSamples == inputBlocks * 1_280L)
            // DE3: two rows or more a step.
            assertTrue("positions ${duplex.positions} from $before over $frames frames", duplex.positions - before >= 2 * (frames - 2))
            // DE4: the steps counted are the frames stepped (the first push completes none).
            assertEquals("steps", (frames - 1).toLong(), stats.steps)
            assertTrue("late ${stats.lateSteps} of ${stats.steps}", stats.lateSteps <= stats.steps && stats.maxStepMs > 0.0)
            assertTrue("live stats grow: $during then $stats", during.steps in 1..stats.steps)
            android.util.Log.i("DuplexLiveTest", "on the ${duplex.device}: frames $frames, positions ${duplex.positions}/${duplex.contextLength}, $stats")
        } finally {
            duplex.close()
            visible.finish()
        }
    }
}
