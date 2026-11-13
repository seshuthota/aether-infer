"""LFM3-VL V6 (plans/next-six.md, T1): the V0 images through llama.cpp.

llama.cpp's mtmd is the second reference. llama-mtmd-cli has no switch for
the template's reasoning, so this asks llama-server (the same mtmd code)
with chat_template_kwargs enable_thinking false, greedy, 32 tokens, and
compares each answer with the HF greedy text of the V0 dump.

  llama-server -m LFM3-VL-2B-Q8_0.gguf --mmproj mmproj-LFM3-VL-2B-F16.gguf --port 8093 -c 2048 --jinja &
  python3 tools/llamacpp_lfm3_vl.py http://127.0.0.1:8093 testdata/lfm3-vl out.json

Where an answer leaves HF's, tools/hf_gap_lfm3_vl.py gives HF's top-two gap
at that step.
"""
import base64, json, sys, urllib.request
base, data = sys.argv[1], sys.argv[2]
prompts = {p["name"]: p for p in json.load(open(f"{data}/prompts.json"))}
out = {}
for name in ["scene", "chart", "strip", "icon"]:
    url = "data:image/png;base64," + base64.b64encode(open(f"{data}/images/{name}.png", "rb").read()).decode()
    body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Describe the image in one sentence."}]}],
            "temperature": 0, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
    r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})))
    text = r["choices"][0]["message"]["content"]
    want = prompts[name]["greedy_text"]
    out[name] = {"text": text, "prompt_tokens": r["usage"]["prompt_tokens"], "hf_prefix": want.startswith(text)}
    print(f"{name}: prompt {r['usage']['prompt_tokens']} (HF {len(prompts[name]['ids'])}), HF prefix {want.startswith(text)}\n  {text!r}")
json.dump(out, open(sys.argv[3], "w"), indent=1)
