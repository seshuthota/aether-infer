"""Tool-call reply goldens from llama.cpp's server (the external reference
for what a reply's calls parse to; plans/tool-calling.md, T2): greedy chats
with tools, each run fresh, their text, calls and finish reason.

    llama-server -m LFM3-1.7B-Q4_K_M.gguf --jinja --port 8091 -c 4096 &
    tools/.venv/bin/python -I tools/tool_reply_golden.py http://localhost:8091 testdata/lfm3/tool_replies.json

Each case: messages (tools/tool_chat_golden.py's form), tools, thinking,
and llama-server's reply: content, tool_calls [{name, arguments}] (the
arguments parsed), finish_reason.
"""

import json
import sys
import urllib.request

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "The city"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"],
        },
    },
}
SEARCH = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the web.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "description": "How many results"}}, "required": ["query"]},
    },
}
ALARM = {
    "type": "function",
    "function": {
        "name": "set_alarm",
        "description": "Set an alarm on the phone.",
        "parameters": {"type": "object", "properties": {"hour": {"type": "integer"}, "minute": {"type": "integer"}, "label": {"type": "string"}, "repeat": {"type": "boolean"}}, "required": ["hour", "minute"]},
    },
}


def user(t):
    return {"role": "user", "content": t}


CASES = [
    ("one call", [user("What's the weather like in Paris right now?")], [WEATHER, SEARCH], False),
    ("two cities", [user("What's the weather in Paris and in Oslo? Check both.")], [WEATHER], False),
    ("no call needed", [user("What is 2 + 2? Answer with the number.")], [WEATHER], False),
    ("integer arguments", [user("Search the web for the best books about Rust, give me 3 results.")], [SEARCH], False),
    ("alarm", [user("Wake me up at 6:45 tomorrow, label it gym, every day.")], [ALARM, WEATHER], False),
    (
        "answer from a result",
        [
            user("What's the weather in Paris?"),
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "get_weather", "arguments": {"city": "Paris"}}]},
            {"role": "tool", "content": '{"temperature": 21, "unit": "celsius", "sky": "clear"}', "tool_call_id": "c1"},
        ],
        [WEATHER],
        False,
    ),
    ("thinking on", [user("What's the weather in Tokyo?")], [WEATHER], True),
]


def openai_message(m):
    out = {"role": m["role"], "content": m["content"]}
    if "tool_calls" in m:
        out["tool_calls"] = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in m["tool_calls"]]
    if "tool_call_id" in m:
        out["tool_call_id"] = m["tool_call_id"]
    return out


def main():
    url, out_path = sys.argv[1], sys.argv[2]
    out = []
    for name, messages, tools, thinking in CASES:
        body = {
            "messages": [openai_message(m) for m in messages],
            "tools": tools,
            "temperature": 0,
            "max_tokens": 400,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": thinking},
        }
        req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req))
        choice = r["choices"][0]
        msg = choice["message"]
        calls = [{"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])} for c in msg.get("tool_calls") or []]
        out.append(
            {
                "name": name,
                "messages": messages,
                "tools": tools,
                "thinking": thinking,
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or "",
                "tool_calls": calls,
                "finish_reason": choice["finish_reason"],
            }
        )
        print(f"{name}: {choice['finish_reason']}, {calls}, {(msg.get('content') or '')[:60]!r}")
    with open(out_path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
