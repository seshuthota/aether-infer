package dev.aether

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.IOException

/**
 * The AAR's [Aether.chatJson] on the phone (plans/tool-calling.md, T6) with LFM3-1.7B
 * Q4_K_M, pushed by hand first (`adb push testdata/gguf/LFM3-1.7B-Q4_K_M.gguf
 * /data/local/tmp/aether/`); skips when it is not there. The calls are checked against
 * llama-server on the PC (crates/aether/src/api.rs, crates/aether-capi's
 * c_abi_chat_json_tools); this checks the binding: JSON in, the call and the reply JSON out,
 * the result sent back, the refusals.
 *
 * Separate short tests: the iQOO 13's vendor freezer freezes an instrumentation process
 * about 10 s after it starts, so each runs in its own process
 * (`am instrument -e class dev.aether.ToolChatTest#callsATool ...`).
 */
@RunWith(AndroidJUnit4::class)
class ToolChatTest {
    private val model = File("/data/local/tmp/aether/LFM3-1.7B-Q4_K_M.gguf")
    private val weather = """{"type": "function", "function": {"name": "get_weather", "description": "The current weather in a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}"""

    private val search = """{"type": "function", "function": {"name": "search", "description": "Search the web.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "description": "How many results"}}, "required": ["query"]}}}"""

    private fun file() = assumeTrue("$model missing; adb push it first", model.isFile)

    @Test
    fun callsATool() {
        file()
        Aether.open(model.path, "2-7", 1024).use { s ->
            assertTrue(s.hasTools())
            s.setThinking(false)
            val out = StringBuilder()
            val r = s.chatJson("""[{"role": "user", "content": "What's the weather like in Paris right now?"}]""", "[$weather, $search]", 0f, 1f, 64, 1) {
                out.append(String(it, Charsets.UTF_8)); true
            }
            // llama-server's call for this request (testdata/lfm3/tool_replies.json, "one call").
            assertEquals(Aether.Finish.TOOL_CALLS, r.stats.finish)
            assertEquals("", out.toString())
            assertEquals(
                """{"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}""",
                r.message,
            )
        }
    }

    @Test
    fun answersFromAResult() {
        file()
        Aether.open(model.path, "2-7", 1024).use { s ->
            s.setThinking(false)
            val call = """{"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}"""
            val result = """{"role": "tool", "content": "{\"temperature\": 21, \"unit\": \"celsius\", \"sky\": \"clear\"}", "tool_call_id": "call_0"}"""
            val out = StringBuilder()
            val r = s.chatJson("""[{"role": "user", "content": "What's the weather in Paris?"}, $call, $result]""", "[$weather]", 0f, 1f, 64, 1) {
                out.append(String(it, Charsets.UTF_8)); true
            }
            // llama-server's: "The current weather in Paris is 21°C with clear skies."
            assertEquals(Aether.Finish.END_OF_TURN, r.stats.finish)
            assertTrue(out.toString(), out.contains("21"))
            try {
                s.chatJson("""[{"role": "user"""", null, 0f, 1f, 4, 1) { true }
                fail("bad JSON must throw")
            } catch (e: IOException) {
                assertTrue(e.message!!, e.message!!.contains("messages"))
                assertEquals(AetherException.Kind.ARGUMENT, (e as AetherException).kind)
            }
        }
    }
}
