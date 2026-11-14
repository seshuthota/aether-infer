package dev.aether

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * The AAR's [KvCache] on the phone (plans/kv-cache.md, C2), with a Qwen2.5 0.5B Q4_0 GGUF
 * pushed by hand first:
 *
 *     adb push qwen-instruct-q4_0.gguf /data/local/tmp/aether/
 *
 * Skips when it is not there. The f16 cache's accuracy is checked against llama.cpp on the PC
 * (C3); this checks the binding: both formats open, answer and keep their cache across turns.
 */
@RunWith(AndroidJUnit4::class)
class KvCacheTest {
    private val model = File("/data/local/tmp/aether/qwen-instruct-q4_0.gguf")

    private fun answer(kv: KvCache): String {
        val out = StringBuilder()
        Aether.open(model.path, "2-7", 512, kv).use { s ->
            val ask = listOf(Aether.Message(Aether.Role.USER, "What is the capital of France? Answer in one word."))
            val st = s.chat(ask, 0f, 1f, 8, 1) { out.append(String(it, Charsets.UTF_8)); true }
            assertTrue(st.decodeTokens > 0)
            // The next turn reuses the cache in either format.
            val next = ask + listOf(Aether.Message(Aether.Role.ASSISTANT, out.toString()), Aether.Message(Aether.Role.USER, "And of Italy?"))
            val st2 = s.chat(next, 0f, 1f, 8, 1) { true }
            assertTrue("reused ${st2.reusedTokens} of a ${st.prefillTokens}-token prompt", st2.reusedTokens >= st.prefillTokens)
        }
        return out.toString()
    }

    @Test
    fun bothFormatsAnswer() {
        assumeTrue("$model missing; adb push it first", model.isFile)
        val f32 = answer(KvCache.F32)
        assertTrue(f32, f32.contains("Paris"))
        val f16 = answer(KvCache.F16)
        assertTrue(f16, f16.contains("Paris"))
    }
}
