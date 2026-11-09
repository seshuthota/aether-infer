# Decision models

A decision model gives typed answers, not text. A request holds a
*state* (any JSON value: a message, a record, a list) and up to 16 named
*questions*. Each answer has a calibrated probability for every option,
from **one forward pass over the prompt** with no generated tokens. On a
phone, that costs one prompt pass instead of a prompt pass plus a reply.

Supported: **Intern-Decision** (InternLM, Apache-2.0), fine-tunes of
Qwen3.5 (Gated DeltaNet + attention hybrid). The 0.8B is the one tested;
the 2B and 4B carry the same format. Text and **images** (with the model's
vision encoder, below). The CPU runs decision requests; the GPU and the DSP
refuse them (`Unsupported`).

```
tools/fetch_models.sh decision      # Intern-Decision-0.8B, converted to GGUF (F32, Q8_0, Q4_K_M)
                                    # and its vision encoder, mmproj-Intern-Decision-0.8B-f16.gguf
```

## A request

```json
{"state": "The customer was charged twice and asks for the extra payment back.",
 "questions": {
   "team":    {"type": "choice", "instructions": "Which team should handle this request?",
               "criteria": {"billing": "Payments and refunds", "delivery": "Shipping and delivery"}},
   "urgency": {"type": "score", "instructions": "Rate the priority.",
               "criteria": ["Low", "Medium", "High"]},
   "refund_requested": {"type": "noul", "instructions": "Is the customer asking for a refund?"}}}
```

| Type | `criteria` | The answer adds |
| --- | --- | --- |
| `choice` | `{"option": "description", ...}`, 1 to 62 options | `choice`: the most likely option |
| `score` | `["level 0", "level 1", ...]` (levels 0, 1, …) or `{"1": "...", "2.5": "..."}` (number keys) | `score`: the expected level, Σ level · p; `legend` |
| `noul` | none, or `{"yes": "...", "no": "..."}` to describe the two sides | `noul`: p(yes) |

`instructions` is optional. Questions are answered in the order the request
gives them. The key order of `state` and `criteria` is kept, because it is
part of the prompt.

## The answer

```json
{"answers": {
   "team": {"type": "choice", "probabilities": {"billing": 0.9356, "delivery": 0.0644},
            "confidence": 0.9356, "choice": "billing", "source": "local", "decision": "billing"},
   "urgency": {"type": "score", "probabilities": {"0": 0.1497, "1": 0.4121, "2": 0.4382},
               "confidence": 0.4382, "score": 1.2884,
               "legend": {"0": "Low", "1": "Medium", "2": "High"}, "source": "local", "decision": "2"},
   "refund_requested": {"type": "noul", "probabilities": {"no": 0.4622, "yes": 0.5378},
              "confidence": 0.5378, "noul": 0.5378, "source": "local", "decision": "yes"}},
 "usage": {"input_tokens": 276, "output_tokens": 3, "decision_count": 3},
 "timing": {"inference_ms": 412.0},
 "calibration": {"method": "temperature-scaling", "temperature": 2.747760550703},
 "model": "Intern-Decision-0.8B", "backend": "aether"}
```

The numbers above are the model's reference `DecisionEngine.predict`
(`inference.py`) for this request; the timing is only an example. The
response has its shape and key order (`backend` names the engine). On the
21 test requests, `predict` agrees with the transformers goldens to 1.2e-6
and the engine's F32 run with them to 5.3e-6 (`tools/check_decision_engine.py`). The
probabilities are temperature-calibrated with the checkpoint's own
temperature (2.7478 for the 0.8B). They are softer than a raw softmax: read
`confidence` as a calibrated probability, not as a margin. A tie goes to the
smaller option name.

## How to call it

| From | Call |
| --- | --- |
| CLI | `aether decide -m Intern-Decision-0.8B-Q8_0.gguf -f request.json` (or `-r JSON`, or standard input) |
| Server | `aether serve -m …` then `POST /v1/decide` with the request as the body |
| Rust | `session.decide(request_json)?` → `aether::Decision` (`answers`, `to_json()`) |
| C | `aether_decide(session, request, &json)`; `json` stays valid until the next call |
| Android | `Aether.decide(request: String): String` |

## Images

The model reads pictures with its own vision encoder, which llama.cpp's
converter writes as a separate file (`--mmproj`): load it with the model,
then give the images with the request. They lead the user turn as
"Picture 1", "Picture 2", … (at most 8), so a question can name them.

```json
{"images": ["receipt.png"],
 "state": "A customer sent this photo with their refund request.",
 "questions": {
   "is_receipt": {"type": "noul", "instructions": "Is the picture a receipt?"},
   "total": {"type": "choice", "instructions": "What total does the picture show?",
             "criteria": {"3.50": "", "7.25": "", "12.00": ""}}}}
```

| From | Call |
| --- | --- |
| CLI | `aether decide -m … --mmproj mmproj-Intern-Decision-0.8B-f16.gguf -f request.json` opens the files `"images"` names, relative to the request file; or `--image FILE` (repeat) |
| Server | `aether serve -m … --mmproj …`; `"images"` holds **data URLs** (`data:image/png;base64,…`): the server opens no files a request names |
| Rust | `LoadOptions { mmproj: Some(path), .. }`, then `session.decide_images(request, &[aether::Image::new(w, h, rgb)?])` |
| C | `aether_open_vision(path, mmproj, cores, max_seq, image_max_tokens, &s)`, then `aether_decide_images(s, request, images, n, &json)` with `AetherImage {width, height, rgb}` |
| Android | `Aether.openVision(path, mmproj, cores, maxSeq)`, then `decide(request, listOf(Aether.Image.of(bitmap)))` |

The library takes **decoded RGB pixels**, not files: the CLI and the server
decode PNG, JPEG and WebP; an app passes a `Bitmap`'s pixels. If the request
also names its images in `"images"` (the reference takes file paths there),
the counts must match.

Each image is resized so both sides are multiples of 32 pixels: up to at
least 256 × 256 pixels, down to at most **256 tokens** (each token is a
32 × 32 block: 262 144 pixels). The checkpoint's processor allows up to
16 M pixels (16 384 tokens), far too many for a phone; raise the cap with
`--image-max-tokens` / `LoadOptions::image_max_tokens`. An image under the
cap is processed exactly as the reference does.

The prompt grows by the image's tokens: a 360 × 480 receipt is 165 tokens,
a 1280 × 720 photo at the cap 252.

A malformed request is an `InvalidInput` error (HTTP 400) whose message
names the problem: no `state`, 0 or more than 16 questions, an unknown
`type`, 0 or more than 62 options, a `score` key that is not a number, or
the reserved `<decision>` text in the request.

## How it works

1. Each question's options get the symbols `A…Z a…z 0…9`, in order.
2. The prompt is the model's chat template. The user turn holds the state
   (as Python's `json.dumps(indent=2)` writes it) and one schema line per
   question and per option. The assistant turn is **already written**: a
   JSON object with one `<decision>` marker token per question.
3. One forward pass. The classifier runs only on the token **before** each
   marker, not on the whole prompt.
4. For each question, a softmax over its own symbols' logits divided by the
   temperature.

The prompt is checked byte for byte against the HF chat template, and the
probabilities against transformers on 21 requests
(`tools/gen_decision_goldens.py`, `testdata/decision/`): every question
type, 1 to 62 options, 16 questions, Unicode, nested states, and a state
longer than one prefill chunk.

With images (`tools/gen_vision_goldens.py`):

1. Resize (Qwen's `smart_resize`, then torchvision's antialiased bicubic on
   8-bit pixels, in fixed point), normalize to [-1, 1], cut into 16 × 16
   patches, each 2 × 2 block of patches adjacent. Equal to the processor's
   `pixel_values` on every pixel of the test images (scaled up, scaled
   down, wide).
2. The encoder (a 12-block ViT with 2D rotary positions and a learned
   position table resampled to the image, then a merger of each 2 × 2
   block into one LM token): against transformers to 1.2e-4 (relative, at
   the merged tokens).
3. Each image's placeholder becomes its tokens. Text positions count on;
   an image's tokens get (time, row, column) positions, which the LM's
   multimodal RoPE turns by in interleaved sections. The token ids and all
   three position rows equal the processor's and `get_rope_index`'s.
4. The same one pass, reading the token before each marker.
