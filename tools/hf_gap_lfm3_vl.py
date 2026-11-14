"""HF's top-two logit gap where another engine's LFM3-VL answer leaves HF's
greedy (plans/next-six.md, T1 V6): HF f32, teacher-forced on its own greedy
tokens up to the first difference.

  tools/.venv/bin/python -I tools/hf_gap_lfm3_vl.py hostdata/lfm3-vl/hf testdata/lfm3-vl out.json chart scene

`out.json` is tools/llamacpp_lfm3_vl.py's output.
"""
import json, sys, torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
d, data, llama = sys.argv[1], sys.argv[2], sys.argv[3]
proc = AutoProcessor.from_pretrained(d, trust_remote_code=True, local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(d, dtype=torch.float32, trust_remote_code=True, local_files_only=True, attn_implementation="eager").eval()
p = {x["name"]: x for x in json.load(open(f"{data}/prompts.json"))}
for name in sys.argv[4:]:
    img = Image.open(f"{data}/images/{name}.png").convert("RGB")
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the image in one sentence."}]}]
    text = proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    inp = proc(text=text, images=[img], return_tensors="pt")
    theirs = proc.tokenizer.encode(json.load(open(llama))[name]["text"], add_special_tokens=False)
    hf = p[name]["greedy"]
    k = next(i for i, (a, b) in enumerate(zip(hf, theirs)) if a != b)
    ids = torch.cat([inp["input_ids"], torch.tensor([hf[:k]])], 1)
    with torch.no_grad():
        lg = model(input_ids=ids, pixel_values=inp["pixel_values"], image_grid_thw=inp["image_grid_thw"], attention_mask=torch.ones_like(ids)).logits[0, -1]
    print(f"{name}: step {k}: HF {proc.tokenizer.decode([hf[k]])!r} {lg[hf[k]].item():.4f}, llama.cpp {proc.tokenizer.decode([theirs[k]])!r} {lg[theirs[k]].item():.4f}, gap {lg[hf[k]].item() - lg[theirs[k]].item():.4f}")
