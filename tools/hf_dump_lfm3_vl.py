"""HF LFM3-VL reference data for V0-V5 (plans/next-six.md, T1).

    tools/.venv/bin/python -I tools/hf_dump_lfm3_vl.py \
        hostdata/lfm3-vl/hf testdata/lfm3-vl

Loads LiquidAI/LFM3-VL-2B (revision 23387be) with its remote code in float32
on the CPU, eager attention, and runs four generated images through the
processor, the vision tower, the projector and the language model. Writes:

- `images/*.png`: the four inputs (a 512x512 scene, a 512x512 chart, a
  1024x128 1:8 strip, a 40x40 icon), drawn deterministically here.
- `ref.safetensors`, per image `i`:
  - `img{i}.rgb` (the 8-bit pixels as f32, [h, w, 3]) and `img{i}.grid` ([t, h, w] patches);
  - `img{i}.pixels`: the processor's `pixel_values` ([patches, 1536], f32);
  - `img{i}.patch`: the patchifier + embedding_norm output ([patches, 1024]);
  - `img{i}.blk{l}`: every vision layer's output (l = 0..13);
  - `img{i}.proj`: the projector's rows ([patches / 4, 2048]);
  - `img{i}.ids` (the chat template's prompt ids), `img{i}.logits` (the
    last position, full vocabulary) and `img{i}.greedy` (32 greedy ids).
- `prompts.json`: per image the rendered prompt, its ids, and the decoded
  greedy text.

The processor keeps the checkpoint's own pixel bounds (shortest_edge
65536, longest_edge 16777216); the four images all come out at 256 image
tokens or fewer, so the engine's default `image_max_tokens` 256 is not
binding. `enable_thinking` is false: a direct answer is what V4 compares.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors.numpy import save_file
from transformers import AutoModelForImageTextToText, AutoProcessor

NEW = 32
REVISION = "23387beda43c60310348e83e25f78f33c3140d3a"


def scenes(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    h = w = 512
    yy, xx = np.mgrid[0:h, 0:w]
    top = np.array([80, 140, 220], dtype=np.float32)
    bottom = np.array([230, 215, 190], dtype=np.float32)
    t = (yy / (h - 1))[..., None]
    sky = (top * (1 - t) + bottom * t).astype(np.uint8)
    photo = Image.fromarray(sky)
    d = ImageDraw.Draw(photo)
    d.ellipse((360, 40, 450, 130), fill=(250, 220, 110))  # sun
    d.polygon([(0, 330), (150, 190), (300, 330)], fill=(70, 110, 70))  # hill
    d.polygon([(180, 330), (360, 150), (512, 330)], fill=(45, 80, 60))
    d.rectangle((0, 330, 512, 512), fill=(35, 90, 140))  # water
    for y in range(350, 500, 24):
        d.line((20, y, 492, y), fill=(90, 150, 200), width=3)
    d.rectangle((40, 360, 120, 430), fill=(160, 60, 50))  # roof
    d.polygon([(30, 360), (80, 320), (130, 360)], fill=(90, 40, 30))
    photo.save(out / "scene.png")

    chart = Image.new("RGB", (512, 512), (250, 250, 248))
    d = ImageDraw.Draw(chart)
    d.line((70, 440, 470, 440), fill=(40, 40, 40), width=4)
    d.line((70, 60, 70, 440), fill=(40, 40, 40), width=4)
    bars = [(120, 140), (180, 210), (240, 330), (300, 240), (360, 380)]
    colors = [(90, 130, 220), (230, 140, 80), (100, 180, 120), (200, 90, 160), (120, 120, 120)]
    for (x, height), color in zip(bars, colors):
        d.rectangle((x, 440 - height, x + 44, 440), fill=color)
    for y in range(120, 441, 80):
        d.line((64, y, 470, y), fill=(220, 220, 220), width=1)
    chart.save(out / "chart.png")

    strip = Image.new("RGB", (1024, 128))
    px = strip.load()
    for x in range(1024):
        for y in range(128):
            px[x, y] = (x * 255 // 1023, y * 255 // 127, (x * 3 + y * 5) % 256)
    d = ImageDraw.Draw(strip)
    d.line((0, 0, 1023, 127), fill=(255, 255, 255), width=3)
    strip.save(out / "strip.png")

    icon = Image.new("RGB", (40, 40), (30, 60, 200))
    d = ImageDraw.Draw(icon)
    d.ellipse((4, 4, 36, 36), fill=(220, 40, 40))
    d.rectangle((18, 9, 22, 31), fill=(255, 255, 255))
    d.rectangle((9, 18, 31, 22), fill=(255, 255, 255))
    icon.save(out / "icon.png")
    return [("scene", photo), ("chart", chart), ("strip", strip), ("icon", icon)]


def main() -> None:
    model_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    images = scenes(out / "images")

    proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.float32, trust_remote_code=True, local_files_only=True, attn_implementation="eager"
    ).eval()
    vision = model.model.vision_tower
    projector = model.model.multi_modal_projector

    acts = {}
    prompts = []
    for i, (name, image) in enumerate(images):
        taps = {}

        def hook(layer):
            def f(_m, _i, output):
                t = output[0] if isinstance(output, tuple) else output
                taps[f"img{i}.blk{layer}"] = t.detach().float().numpy().copy()
            return f

        handles = [layer.register_forward_hook(hook(l)) for l, layer in enumerate(vision.layers)]
        message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the image in one sentence."}]}]
        text = proc.apply_chat_template(message, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        inputs = proc(text=text, images=[image], return_tensors="pt")
        with torch.no_grad():
            patch = vision.embedding_norm(vision.patchifier(inputs["pixel_values"].float()))
            out_vision = vision(inputs["pixel_values"], grid_thw=inputs["image_grid_thw"], output_hidden_states=True)
            proj = projector(out_vision.last_hidden_state)
            out_lm = model(**inputs, use_cache=False)
            logits = out_lm.logits[0, -1].float().numpy()
            greedy = model.generate(
                **inputs, max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False,
                repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
            )[0].tolist()
        for h in handles:
            h.remove()

        acts[f"img{i}.rgb"] = np.asarray(image, dtype=np.uint8).astype(np.float32)  # f32: the engine reads float tensors
        acts[f"img{i}.grid"] = inputs["image_grid_thw"][0].numpy().astype(np.float32)
        acts[f"img{i}.pixels"] = inputs["pixel_values"].float().numpy()
        acts[f"img{i}.patch"] = patch.float().numpy()
        acts.update(taps)
        acts[f"img{i}.proj"] = proj.float().numpy()
        acts[f"img{i}.ids"] = inputs["input_ids"][0].numpy().astype(np.float32)
        acts[f"img{i}.logits"] = logits
        acts[f"img{i}.greedy"] = np.array(greedy[len(inputs["input_ids"][0]) :], dtype=np.float32)

        prompt_ids = inputs["input_ids"][0].tolist()
        gen = greedy[len(prompt_ids) :]
        prompts.append({"name": name, "text": text, "ids": prompt_ids, "greedy": gen, "greedy_text": proc.tokenizer.decode(gen, skip_special_tokens=True)})
        print(f"{name}: {tuple(inputs['image_grid_thw'][0].tolist())} grid, {inputs['pixel_values'].shape[0]} patches, {len(prompt_ids)} prompt ids, greedy {proc.tokenizer.decode(gen, skip_special_tokens=True)!r}")

    save_file({k: np.ascontiguousarray(v) for k, v in acts.items()}, str(out / "ref.safetensors"))
    (out / "prompts.json").write_text(json.dumps(prompts, indent=1) + "\n")
    print(f"wrote {out / 'ref.safetensors'} ({(out / 'ref.safetensors').stat().st_size / 1e6:.1f} MB), pin {REVISION}")


if __name__ == "__main__":
    main()
