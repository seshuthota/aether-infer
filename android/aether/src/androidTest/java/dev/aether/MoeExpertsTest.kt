package dev.aether

import android.content.Intent
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * The AAR's mixture-of-experts options on the phone (plans/minicpm5-moe.md): MiniCPM5 opened
 * with its experts read through a 1.5 GB cache ([Aether.openExperts]), from the model file and
 * from its expert pack, both pushed or made by hand first:
 *
 *     adb push hostdata/minicpm5/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf /data/local/tmp/aether/
 *     adb shell /data/local/tmp/aether/aether pack-experts -m /data/local/tmp/aether/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
 *         -o /data/local/tmp/aether/MiniCPM5-15B-A2.5B-Q4_K_M.experts
 *
 * Skips when they are not there. The cache's exactness and the model's accuracy are checked by
 * the engine's tests and against llama.cpp; this checks the binding: both open and answer, the
 * same answer, the cache's counts come back, and a pack of another file is refused.
 */
@RunWith(AndroidJUnit4::class)
class MoeExpertsTest {
    private val dir = File("/data/local/tmp/aether")
    private val model = File(dir, "MiniCPM5-15B-A2.5B-Q4_K_M.gguf")
    private val pack = File(dir, "MiniCPM5-15B-A2.5B-Q4_K_M.experts")

    /** Runs [body] with an activity resumed: it keeps the vendor freezer off this process (see [DuplexTestActivity]). */
    private fun <T> visible(body: () -> T): T {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val intent = Intent(instrumentation.targetContext, DuplexTestActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        val activity = instrumentation.startActivitySync(intent)
        Thread.sleep(500)
        try {
            return body()
        } finally {
            activity.finish()
        }
    }

    private fun answer(pack: String?): Pair<String, Aether.ExpertCacheStats?> {
        val out = StringBuilder()
        Aether.openExperts(model.path, "2-7", 512, 1500, pack).use { s ->
            s.setThinking(false)
            val ask = listOf(Aether.Message(Aether.Role.USER, "What is the capital of France? Answer in one word."))
            val st = s.chat(ask, 0f, 1f, 16, 1) { out.append(String(it, Charsets.UTF_8)); true }
            assertTrue(st.decodeTokens > 0)
            return out.toString() to s.expertCacheStats()
        }
    }

    @Test
    fun answersTheSameFromTheFileAndThePack() {
        assumeTrue("$model or $pack missing; push and pack them first", model.isFile && pack.isFile)
        val (fromFile, fileStats) = visible { answer(null) }
        val (fromPack, packStats) = visible { answer(pack.path) }
        assertTrue(fromFile, fromFile.contains("Paris"))
        assertEquals(fromFile, fromPack)
        assertNotNull(fileStats)
        assertTrue("$fileStats", fileStats!!.misses > 0 && fileStats.bytesRead > 0)
        assertTrue("$packStats", packStats!!.misses > 0 && packStats.bytesRead > 0)
    }

    @Test
    fun aPackOfAnotherFileIsRefused() {
        assumeTrue("$model missing; push it first", model.isFile)
        try {
            // The model file itself is no expert pack.
            visible { Aether.openExperts(model.path, "2-7", 512, 1500, model.path).close() }
            fail("the model file opened as its own expert pack")
        } catch (e: AetherException) {
            assertTrue(e.message ?: "", (e.message ?: "").contains("expert pack"))
        }
    }
}
