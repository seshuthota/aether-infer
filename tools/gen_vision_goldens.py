"""Image goldens for Intern-Decision-0.8B (plans/new-architectures.md, C1-C5).

    tools/.venv/bin/python -I tools/gen_vision_goldens.py \
        hostdata/Intern-Decision-0.8B testdata/decision

Writes into OUT:

- `images/*.png`: a few synthetic images, drawn here (deterministic): text,
  flat shapes, noise, an image small enough to be scaled up and one large
  enough to be capped, odd aspect ratios.
- `vision.safetensors`: per image `i`, from transformers (f32, CPU):
  `img{i}.rgb` (the decoded pixels, [h, w, 3]), `img{i}.grid` ([t, h, w] in
  patches), `img{i}.pixels` (the processor's `pixel_values`, first temporal
  copy: [patches, 3 · 16 · 16]), `img{i}.embed` (patch embedding + learned
  positions, the first block's input), `img{i}.blk{l}` (block outputs, l in
  0, 5, 11) and `img{i}.merged` (the merger's output, the LM's image
  embeddings). Everything as f32, pixels included (exact).
- `intern-decision-0.8b-images.jsonl`: decision requests with images, one
  line each: the request, its images as indices into `vision.safetensors`
  (`rgb`), the token ids and M-RoPE positions (t, h, w) of the prompt, the
  rows read, the images' patch grids, and the checkpoint's own `DecisionEngine.predict` response
  (`inference.py`, f32, CPU, eager attention).

The processor's pixel budget is set to the engine's default cap: at most 256
image tokens (`longest_edge` 256 · 32² pixels; `shortest_edge` stays the
checkpoint's 65536). Images under the cap are processed as the checkpoint's
own settings would.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors.numpy import save_file

MAX_TOKENS = 256
MAX_PIXELS = MAX_TOKENS * 32 * 32
BLOCKS = (0, 5, 11)


def font(size):
    return ImageFont.load_default(size=size)


def draw_images(out):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    imgs = {}

    im = Image.new("RGB", (360, 480), "white")
    d = ImageDraw.Draw(im)
    d.text((40, 30), "RECEIPT", fill="black", font=font(40))
    for i, (item, price) in enumerate([("Coffee", "3.50"), ("Bagel", "2.25"), ("Juice", "1.50")]):
        d.text((40, 120 + 50 * i), item, fill="black", font=font(28))
        d.text((250, 120 + 50 * i), price, fill="black", font=font(28))
    d.line((40, 290, 320, 290), fill="black", width=3)
    d.text((40, 310), "TOTAL", fill="black", font=font(32))
    d.text((240, 310), "7.25", fill="black", font=font(32))
    d.text((40, 400), "PAID BY CARD", fill=(40, 40, 40), font=font(24))
    imgs["receipt"] = im

    im = Image.new("RGB", (200, 150), (30, 60, 200))
    ImageDraw.Draw(im).ellipse((60, 35, 140, 115), fill=(220, 20, 20))
    imgs["red_circle"] = im  # 150 × 200: scaled up to the minimum pixel count

    im = Image.new("RGB", (640, 96), (250, 210, 0))
    ImageDraw.Draw(im).text((30, 15), "SALE 50% OFF", fill="black", font=font(60))
    imgs["banner"] = im  # wide

    base = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    im = Image.fromarray(base // 4 + 120)
    d = ImageDraw.Draw(im)
    d.rectangle((100, 100, 500, 400), fill=(20, 160, 40))
    d.polygon([(800, 600), (1100, 150), (1200, 650)], fill=(240, 240, 240))
    d.text((520, 300), "DANGER", fill=(200, 0, 0), font=font(90))
    imgs["large"] = im  # 720 × 1280: above the cap

    for name, im in imgs.items():
        im.save(out / f"{name}.png")
    return list(imgs)


def requests():
    return [
        {"images": ["images/receipt.png"], "state": "A customer sent this photo with their refund request.",
         "questions": {
             "is_receipt": {"type": "noul", "instructions": "Is the picture a receipt?"},
             "total": {"type": "choice", "instructions": "What total does the picture show?",
                       "criteria": {"3.50": "", "7.25": "", "12.00": ""}}}},
        {"images": ["images/red_circle.png"], "state": {"task": "describe the shape"},
         "questions": {
             "color": {"type": "choice", "instructions": "Color of the shape?", "criteria": {"red": "", "green": "", "blue": ""}},
             "shape": {"type": "choice", "instructions": "Which shape is in the picture?", "criteria": {"circle": "", "square": "", "triangle": ""}},
             "background": {"type": "choice", "instructions": "Background color?", "criteria": {"red": "", "green": "", "blue": ""}}}},
        {"images": ["images/banner.png"], "state": "Shop window advert.",
         "questions": {"discount": {"type": "score", "instructions": "How large is the advertised discount?",
                                    "criteria": {"10": "10 percent", "50": "50 percent", "90": "90 percent"}}}},
        {"images": ["images/large.png"], "state": "A site photo.",
         "questions": {"warning": {"type": "noul", "instructions": "Does the picture contain a warning word?"},
                       "green": {"type": "noul", "instructions": "Is there a green rectangle?"}}},
        {"images": ["images/receipt.png", "images/red_circle.png"], "state": "Two attachments.",
         "questions": {"payment": {"type": "choice", "instructions": "Which picture is a payment record?",
                                   "criteria": {"picture 1": "the first picture", "picture 2": "the second picture"}}}},
    ]


def load_inference(ckpt):
    spec = importlib.util.spec_from_file_location("intern_decision_inference", ckpt / "inference.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ckpt, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    names = draw_images(out / "images")
    inference = load_inference(ckpt)
    engine = inference.DecisionEngine(ckpt, device="cpu", dtype="float32", attn_implementation="eager", media_root=str(out.resolve()))
    backend = engine.backend
    ip = backend.processor.image_processor
    ip.size = type(ip.size)(shortest_edge=ip.size.shortest_edge, longest_edge=MAX_PIXELS) if not isinstance(ip.size, dict) else {**ip.size, "longest_edge": MAX_PIXELS}
    model = backend.model.eval()
    visual = model.model.visual

    tensors = {}
    for i, name in enumerate(names):
        rgb = np.asarray(Image.open(out / "images" / f"{name}.png").convert("RGB"))
        batch = ip(images=[Image.fromarray(rgb)], return_tensors="pt")
        pv, grid = batch["pixel_values"], batch["image_grid_thw"]
        n = pv.shape[0]
        first = pv.view(n, 3, 2, 16 * 16)[:, :, 0, :].reshape(n, 3 * 256)
        taps = {}
        hooks = [visual.blocks[0].register_forward_pre_hook(lambda m, a: taps.__setitem__("embed", a[0].detach().clone()))]
        for l in BLOCKS:
            hooks.append(visual.blocks[l].register_forward_hook(lambda m, a, o, l=l: taps.__setitem__(f"blk{l}", o.detach().clone())))
        with torch.inference_mode():
            merged = visual(pv, grid_thw=grid).pooler_output
        for h in hooks:
            h.remove()
        tensors[f"img{i}.rgb"] = rgb.astype(np.float32)
        tensors[f"img{i}.grid"] = grid[0].numpy().astype(np.float32)
        tensors[f"img{i}.pixels"] = first.numpy().astype(np.float32)
        tensors[f"img{i}.merged"] = merged.numpy().astype(np.float32)
        for k, v in taps.items():
            tensors[f"img{i}.{k}"] = v.numpy().astype(np.float32)
        print(f"{name}: {rgb.shape[1]}x{rgb.shape[0]} -> grid {grid[0].tolist()}, {merged.shape[0]} tokens")
    save_file(tensors, str(out / "vision.safetensors"))

    with open(out / "intern-decision-0.8b-images.jsonl", "w") as f:
        for req in requests():
            row = inference.validate_request(req)
            compiled, batch, read = backend.encode(row)
            ids = batch["input_ids"]
            pos, _ = model.model.get_rope_index(ids, batch["mm_token_type_ids"], image_grid_thw=batch["image_grid_thw"])
            result = engine.predict(req)
            rgb = [names.index(Path(i).stem) for i in req["images"]]
            line = {"request": req, "rgb": rgb, "ids": ids[0].tolist(), "positions": pos[:, 0, :].tolist(), "read": read.tolist(),
                    "grids": batch["image_grid_thw"].tolist(), "predict": result}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            print({k: a["decision"] for k, a in result["answers"].items()}, result["usage"]["input_tokens"], "tokens")


main()
