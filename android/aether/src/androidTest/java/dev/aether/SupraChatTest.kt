package dev.aether

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * Supra2.5-Pro-Instruct through the AAR (plans/supra.md, S4): the fixed Q4_K_M GGUF (a Q5_0
 * mix), pushed by hand first (`adb push testdata/gguf/Supra2.5-65M-fixed.Q4_K_M.gguf
 * /data/local/tmp/aether/`); skips when it is not there. The model, tokenizer and template
 * are checked against transformers and llama.cpp on the PC (model/hf.rs, model/gguf.rs,
 * tokenizer/bytelevel.rs, chat.rs); this checks a two-turn chat in an app process: the
 * turn ends at `<|im_end|>` and the second turn reuses the first's cache.
 */
@RunWith(AndroidJUnit4::class)
class SupraChatTest {
    private val model = File("/data/local/tmp/aether/Supra2.5-65M-fixed.Q4_K_M.gguf")

    @Test
    fun chatsTwoTurns() {
        assumeTrue("$model missing; adb push it first", model.isFile)
        Aether.open(model.path, "2-7", 512).use { s ->
            val first = StringBuilder()
            val history = mutableListOf(Aether.Message(Aether.Role.USER, "What is the capital of France?"))
            val a = s.chat(history, 0f, 1f, 96, 1) { first.append(String(it, Charsets.UTF_8)); true }
            assertEquals(first.toString(), Aether.Finish.END_OF_TURN, a.finish)
            assertTrue(first.toString(), first.contains("Paris"))

            history += Aether.Message(Aether.Role.ASSISTANT, first.toString())
            history += Aether.Message(Aether.Role.USER, "And of Japan?")
            val second = StringBuilder()
            val b = s.chat(history, 0f, 1f, 96, 1) { second.append(String(it, Charsets.UTF_8)); true }
            assertTrue("reused ${b.reusedTokens} of ${a.prefillTokens + a.replyTokens}", b.reusedTokens >= a.prefillTokens)
            assertTrue("second turn: '$second'", b.replyTokens > 0 && second.isNotEmpty())
        }
    }

    /**
     * Errors an app can act on (AetherException's kind): a turn that does not fit the
     * 512-token context, and the GPU, which has no path for Qwen3 (it said "layer 0 has no
     * post-attention norm" before), where the CPU runs the model.
     */
    @Test
    fun refusesWithKinds() {
        assumeTrue("$model missing; adb push it first", model.isFile)
        Aether.open(model.path, "2-7", 512).use { s ->
            try {
                s.chat(listOf(Aether.Message(Aether.Role.USER, "Hello")), 0f, 1f, 512, 1) { true }
                fail("a turn past the context must throw")
            } catch (e: AetherException) {
                assertEquals(e.toString(), AetherException.Kind.CONTEXT_FULL, e.kind)
            }
        }
        try {
            Aether.openGpu(model.path, "2-7", 512).close()
            fail("the GPU has no Qwen3 path")
        } catch (e: AetherException) {
            assertEquals(e.toString(), AetherException.Kind.UNSUPPORTED, e.kind)
            assertTrue(e.toString(), e.message!!.contains("CPU"))
        }
    }
}
