"""aether serve's tool calls against llama-server's (plans/tool-calling.md,
T3): tools/tool_reply_golden.py's cases sent to both, aether's plain and
streamed; the calls, the content (reasoning apart) and the finish compared.

    llama-server -m LFM3-1.7B-Q4_K_M.gguf --jinja --port 8091 -c 4096 &
    aether serve -m LFM3-1.7B-Q4_K_M.gguf --port 8092 -c 2048 &
    tools/.venv/bin/python -I tools/serve_tools_check.py http://localhost:8092 http://localhost:8091 [testdata/qwen3-1.7b/tool_replies.json]

With the model's reply goldens (tools/tool_reply_golden.py), a text equal
to transformers' (`hf_content`, where it and llama.cpp's differ) passes too.
"""

import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tool_reply_golden as g

def post(url, body):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req)

def plain(url, body):
    r = json.load(post(url, body)); c = r["choices"][0]; m = c["message"]
    calls = [(k["function"]["name"], json.loads(k["function"]["arguments"]), k["id"][:5], k["type"]) for k in m.get("tool_calls") or []]
    return unthink(m.get("content") or ""), [(n, a) for n, a, _, _ in calls], c["finish_reason"], calls

def stream(url, body):
    body = dict(body, stream=True); content = ""; calls = {}; finish = None
    for line in post(url, body):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        ch = json.loads(line[6:])["choices"]
        if not ch: continue
        d = ch[0].get("delta", {}); finish = ch[0].get("finish_reason") or finish
        content += d.get("content") or ""
        for k in d.get("tool_calls") or []:
            e = calls.setdefault(k["index"], ["", ""])
            f = k.get("function", {}); e[0] += f.get("name") or ""; e[1] += f.get("arguments") or ""
    return unthink(content), [(n, json.loads(a)) for n, a in calls.values()], finish

def unthink(t):
    # aether serve keeps reasoning in content (docs/serve.md); llama-server splits it out.
    return t.split("</think>")[-1].strip()

hf = {}
if len(sys.argv) > 3:
    hf = {c["name"]: c["hf_content"].strip() for c in json.load(open(sys.argv[3])) if "hf_content" in c}

bad = 0
for name, messages, tools, thinking in g.CASES:
    kwargs = {"enable_thinking": thinking, "date_string": "26 Jul 2024"}  # Llama 3's date: the engine's fixed one
    body = {"messages": [g.openai_message(m) for m in messages], "tools": tools, "temperature": 0, "max_tokens": 400, "cache_prompt": False, "chat_template_kwargs": kwargs}
    try:
        ref = plain(sys.argv[2], body)[:3]
    except urllib.error.HTTPError as e:
        # llama-server could not parse the model's reply: no reference.
        print("skip", name, e.read().decode()[:80])
        continue
    ours = plain(sys.argv[1], body)
    ours_s = stream(sys.argv[1], body)
    texts = {ref[0], hf.get(name)}
    ok = all(o[0] in texts and o[1:3] == ref[1:3] for o in (ours, ours_s))
    bad += not ok
    print(("ok  " if ok else "DIFF"), name, ref, "| ours:", ours[3], "| stream:", ours_s if not ok else "same")
print("bad", bad)
sys.exit(1 if bad else 0)
