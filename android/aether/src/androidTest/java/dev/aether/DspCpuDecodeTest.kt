package dev.aether

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * [Aether.openDspCpuDecode] on the phone (plans/multimodal-devices.md, M4): LFM3-1.7B
 * Q4_K_M, pushed by hand first (`adb push testdata/gguf/LFM3-1.7B-Q4_K_M.gguf
 * /data/local/tmp/aether/`); skips when it is not there. The hand-off itself is checked
 * against a CPU session in crates/aether/src/api.rs (`dsp_prompt_cpu_decode_matches_the_cpu`);
 * this checks the binding: an app process opens the DSP (its code written to the app's
 * files directory), the prompt runs there and decode on the CPU.
 *
 * Run on its own (`am instrument -e class dev.aether.DspCpuDecodeTest ...`): the iQOO 13's
 * vendor freezer freezes an instrumentation process about 10 s after it starts.
 */
@RunWith(AndroidJUnit4::class)
class DspCpuDecodeTest {
    private val model = File("/data/local/tmp/aether/LFM3-1.7B-Q4_K_M.gguf")

    @Test
    fun promptsOnTheDspAndDecodesOnTheCpu() {
        assumeTrue("$model missing; adb push it first", model.isFile)
        val dir = InstrumentationRegistry.getInstrumentation().targetContext.filesDir.path
        Aether.openDspCpuDecode(model.path, dir, "2-7", 256).use { s ->
            assertTrue(s.decodeOnCpu)
            assertFalse(s.promptOnCpu)
            val out = StringBuilder()
            val st = s.generate("Once upon a time", false, 0f, 1f, 8, 1) {
                out.append(String(it, Charsets.UTF_8)); true
            }
            assertTrue("decode ${st.decodeTokens} out '$out'", st.decodeTokens > 0 && out.isNotEmpty())
        }
    }
}
