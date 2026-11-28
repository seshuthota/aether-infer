package dev.aether

import android.graphics.BitmapFactory
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.IOException

/**
 * The AAR's [Aether.chat] with a picture on the phone (LFM3-VL), with the files an app
 * ships and the V0 icon (plans/next-six.md, T1), pushed by hand first:
 *
 *     adb push hostdata/lfm3-vl/gguf/LFM3-VL-2B-Q4_K_M.gguf hostdata/lfm3-vl/gguf/mmproj-LFM3-VL-2B-Q8_0.gguf \
 *         testdata/lfm3-vl/images/icon.png /data/local/tmp/aether/
 *
 * Skips when they are not there. The model is checked against transformers on the PC
 * (crates/aether/src/model/vision_lfm3.rs); this checks the binding: a Bitmap in, the
 * reference's answer out, the prompt length, the next turn's reuse, the refusals.
 *
 * Two short tests rather than one: the iQOO 13's vendor freezer freezes an instrumentation
 * process about 10 s after it starts, so each runs in its own process
 * (`am instrument -e class dev.aether.VisionChatTest#chatsAboutABitmap ...`).
 */
@RunWith(AndroidJUnit4::class)
class VisionChatTest {
    private val dir = File("/data/local/tmp/aether")
    private val model = File(dir, "LFM3-VL-2B-Q4_K_M.gguf")
    private val mmproj = File(dir, "mmproj-LFM3-VL-2B-Q8_0.gguf")
    private val icon = File(dir, "icon.png")

    private fun files() = assumeTrue("$model, $mmproj or $icon missing; adb push them first", model.isFile && mmproj.isFile && icon.isFile)

    /**
     * [Aether.openMediaDsp] with CPU decode: the prompt (and the vision encoder) on the
     * DSP, the reply on the CPU; the same answer as transformers' (and as [chatsAboutABitmap]).
     */
    @Test
    fun chatsOnTheDsp() {
        files()
        val image = Aether.Image.of(BitmapFactory.decodeFile(icon.path))
        val files = InstrumentationRegistry.getInstrumentation().targetContext.filesDir.path
        Aether.openMediaDsp(model.path, mmproj.path, files, "2-7", 1024).use { s ->
            assertTrue(s.decodeOnCpu)
            s.setThinking(false)
            val ask = listOf(Aether.Message(Aether.Role.USER, "Describe the image in one sentence.", listOf(image)))
            assertEquals(84, s.promptLength(ask))
            val out = StringBuilder()
            val st = s.chat(ask, 0f, 1f, 32, 1) { out.append(String(it, Charsets.UTF_8)); true }
            assertTrue(out.toString(), out.startsWith("The image shows a red circle with a white cross"))
            assertEquals(84, st.prefillTokens)
        }
    }

    @Test
    fun chatsAboutABitmap() {
        files()
        val image = Aether.Image.of(BitmapFactory.decodeFile(icon.path))
        assertEquals(40, image.width)
        Aether.openVision(model.path, mmproj.path, "2-7", 1024).use { s ->
            s.setThinking(false)
            val ask = listOf(Aether.Message(Aether.Role.USER, "Describe the image in one sentence.", listOf(image)))
            // HF's prompt: 64 image tokens and the text.
            assertEquals(84, s.promptLength(ask))
            val out = StringBuilder()
            val st = s.chat(ask, 0f, 1f, 32, 1) { out.append(String(it, Charsets.UTF_8)); true }
            // transformers' greedy answer (testdata/lfm3-vl/prompts.json) starts so.
            assertTrue(out.toString(), out.startsWith("The image shows a red circle with a white cross"))
            assertEquals(84, st.prefillTokens)

            val next = ask + listOf(Aether.Message(Aether.Role.ASSISTANT, out.toString()), Aether.Message(Aether.Role.USER, "What colour is the circle?"))
            val reply = StringBuilder()
            val st2 = s.chat(next, 0f, 1f, 16, 1) { reply.append(String(it, Charsets.UTF_8)); true }
            assertTrue("reused ${st2.reusedTokens}", st2.reusedTokens > 64)
            assertTrue(reply.toString(), reply.toString().lowercase().contains("red"))
        }
    }

    @Test
    fun refusesPicturesItCannotTake() {
        files()
        val image = Aether.Image.of(BitmapFactory.decodeFile(icon.path))
        Aether.openVision(model.path, mmproj.path, "2-7", 256).use { s ->
            try {
                s.chat(listOf(Aether.Message(Aether.Role.ASSISTANT, "x", listOf(image))), 0f, 1f, 4, 1) { true }
                fail("pictures in an assistant message must throw")
            } catch (e: IOException) {
                assertTrue(e.message!!, e.message!!.contains("user messages"))
            }
        }
        // A session without the vision encoder refuses pictures.
        Aether.open(model.path, "2-7", 256).use { s ->
            try {
                s.promptLength(listOf(Aether.Message(Aether.Role.USER, "x", listOf(image))))
                fail("a session without a vision encoder must throw")
            } catch (e: IOException) {
                assertTrue(e.message!!, e.message!!.contains("vision encoder"))
                assertEquals(AetherException.Kind.UNSUPPORTED, (e as AetherException).kind)
            }
        }
    }
}
