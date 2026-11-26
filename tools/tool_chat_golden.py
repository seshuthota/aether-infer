"""Tool-calling chat goldens: the text transformers' apply_chat_template
renders for conversations with tools, calls and results, from a model's own
template (plans/tool-calling.md, T1).

    tools/.venv/bin/python -I tools/tool_chat_golden.py hostdata/LFM3-1.7B testdata/lfm3/tool_chat.json
    tools/.venv/bin/python -I tools/tool_chat_golden.py hostdata/Qwen3-0.6B testdata/qwen3-0.6b/tool_chat.json
    tools/.venv/bin/python -I tools/tool_chat_golden.py hostdata/Qwen3.5-2B testdata/qwen35/tool_chat.json
    tools/.venv/bin/python -I tools/tool_chat_golden.py hostdata/Qwen3-0.6B testdata/qwen2.5-0.5b/tool_chat.json testdata/gguf/qwen2.5-0.5b-q4_0.gguf

With a GGUF after the output path, its `tokenizer.chat_template` is the
template (rendered by transformers through the given tokenizer: the
rendering does not depend on the vocabulary).

The output is a JSON list of cases: name, messages (role, content,
tool_calls [{id, name, arguments}], tool_call_id), tools (as given to the
template), thinking, and the rendered text.
"""

import json
import sys

from transformers import AutoTokenizer

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "The city, e.g. Zürich or 東京"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}
# A bare function object, keys in an unusual order.
SEARCH = {
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}},
    "name": "search",
    "description": "Search the web.\nReturns titles and links.",
}
DEFERRED = {"type": "function", "function": {"name": "send_email", "description": "Send an email.", "defer_loading": True, "parameters": {}}}
NOARGS = {"type": "function", "function": {"name": "get_time", "description": "The time now.", "parameters": {"type": "object", "properties": {}}}}


def call(id, name, args):
    return {"id": id, "name": name, "arguments": args}


def user(text):
    return {"role": "user", "content": text}


def system(text):
    return {"role": "system", "content": text}


def assistant(text, calls=None):
    m = {"role": "assistant", "content": text}
    if calls:
        m["tool_calls"] = calls
    return m


def tool(id, text):
    m = {"role": "tool", "content": text}
    if id is not None:
        m["tool_call_id"] = id
    return m


WEIRD = {"city": "Zürich", "days": 3, "ratio": 0.25, "tiny": 1e-05, "exact": True, "maybe": None, "nested": {"a": [1, 2.5, "x"], "b": {}}, "note": "two\nlines \"quoted\""}

CASES = [
    ("tools only", [user("What's the weather in Paris?")], [WEATHER, SEARCH], True),
    ("system and tools", [system("You are a helpful assistant."), user("Find me a recipe.")], [WEATHER, SEARCH], False),
    ("a call and its result", [user("Weather in Paris?"), assistant("", [call("c1", "get_weather", {"city": "Paris"})]), tool("c1", '{"temp": 21, "sky": "clear"}')], [WEATHER], True),
    (
        "two calls and two results",
        [
            user("Weather in Paris and Oslo?"),
            assistant("I'll check both.", [call("a", "get_weather", {"city": "Paris"}), call("b", "get_weather", {"city": "Oslo", "unit": "celsius"})]),
            tool("a", "21 C"),
            tool("b", "4 C"),
        ],
        [WEATHER],
        False,
    ),
    (
        "one call's results in two messages",
        [user("Search twice."), assistant("", [call("s", "search", {"query": "rust"})]), tool("s", "first page"), tool("s", "second page")],
        [SEARCH],
        True,
    ),
    ("odd arguments", [user("Go."), assistant("", [call("w", "get_weather", WEIRD), call("t", "get_time", {})]), tool("w", "ok"), tool("t", "")], [WEATHER, NOARGS], True),
    (
        "reasoning before an earlier call",
        [
            user("Weather?"),
            assistant("<think>The user wants weather.</think>Let me check.", [call("c", "get_weather", {"city": "Rome"})]),
            tool("c", "sunny"),
            assistant("It is sunny in Rome."),
            user("And tomorrow?"),
        ],
        [WEATHER],
        True,
    ),
    ("a deferred tool", [user("Mail Bob.")], [WEATHER, DEFERRED], True),
    ("a raw tool response", [user("x"), assistant("", [call(None, "search", {"query": "y"})]), tool(None, "<tool_response>\nalready wrapped\n</tool_response>")], [SEARCH], False),
    ("results without ids", [user("x"), assistant("", [call(None, "search", {"query": "y"})]), tool(None, "one"), tool(None, "two")], [SEARCH], True),
    ("a call, no tools given", [user("x"), assistant("", [call("k", "search", {"query": "y"})]), tool("k", "found")], [], True),
]


def hf_message(m):
    out = {"role": m["role"], "content": m["content"]}
    if "tool_calls" in m:
        out["tool_calls"] = [{**({"id": c["id"]} if c["id"] else {}), "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in m["tool_calls"]]
    if "tool_call_id" in m:
        out["tool_call_id"] = m["tool_call_id"]
    return out


def main():
    tok = AutoTokenizer.from_pretrained(sys.argv[1])
    if len(sys.argv) > 3:
        import gguf

        field = gguf.GGUFReader(sys.argv[3]).fields["tokenizer.chat_template"]
        tok.chat_template = bytes(field.parts[field.data[0]]).decode()
    out = []
    for name, messages, tools, thinking in CASES:
        text = tok.apply_chat_template(
            [hf_message(m) for m in messages], tools=tools or None, add_generation_prompt=True, tokenize=False, enable_thinking=thinking
        )
        out.append({"name": name, "messages": messages, "tools": tools, "thinking": thinking, "text": text})
    with open(sys.argv[2], "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"{len(out)} cases")


if __name__ == "__main__":
    main()
