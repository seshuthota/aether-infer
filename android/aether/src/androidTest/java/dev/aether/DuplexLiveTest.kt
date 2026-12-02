package dev.aether

import android.content.Intent
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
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
        duplex.listener = object : Duplex.Listener {
            override fun onListening(frame: Int, pStart: Float, pAudioStart: Float, pBc: Float, started: Boolean, backchannel: Boolean) {
                listening++
            }
        }
        try {
            duplex.start()
            Thread.sleep(8_000)
            duplex.stop()
            assertTrue("the engine stepped: ${duplex.frame()} frames, $listening listening steps", duplex.frame() > 20 && listening > 20)
        } finally {
            duplex.close()
            visible.finish()
        }
    }
}
