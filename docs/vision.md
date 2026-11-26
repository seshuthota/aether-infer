# Images in chat (LFM3-VL)

LFM3-VL-2B answers questions about pictures: a conversation's user messages
carry images, and the model replies in text. Aether runs its vision encoder
and its language model on the CPU, from llama.cpp's files: the model GGUF
and its `mmproj` GGUF.

(Qwen3.5's vision encoder, for Intern-Decision, answers typed decision
requests instead: [decision.md](decision.md).)

## What an app ships

From [`LiquidAI/LFM3-VL-2B-GGUF`](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF)
(licence: LFM Open License v1.0):

| File | Size |
| --- | --- |
| `LFM3-VL-2B-Q4_K_M.gguf` | 1,099,627,808 B |
| `LFM3-VL-2B-Q8_0.gguf` | 1,846,238,496 B |
| `mmproj-LFM3-VL-2B-Q8_0.gguf` | 203,031,872 B |
| `mmproj-LFM3-VL-2B-F16.gguf` | 378,996,032 B |

So about 1.3 GB (Q4_K_M + the Q8_0 mmproj) to 2.2 GB (Q8_0 + F16). The
library takes decoded RGB pixels; decoding PNG or JPEG is the app's (on
Android, `BitmapFactory` and `Aether.Image.of(bitmap)`).

## How an image becomes tokens

An image is scaled (bicubic, antialiased, as the checkpoint's processor) so
both sides are multiples of 32 pixels, with at least 65,536 pixels and at
most `image_max_tokens` × 1024 (default 256 tokens, a 512 × 512 picture).
Each 32 × 32 block is one token of the prompt, so a 512 × 512 picture is
256 tokens and a 40 × 40 icon (scaled up to 256 × 256) is 64. Larger
`image_max_tokens` keeps more detail and costs prompt time and context.

In the prompt each image is `<|vision_start|>`, its tokens, `<|vision_end|>`,
before the message's text, as the model's chat template writes it.

## The CLI

```
aether run -m LFM3-VL-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-VL-2B-Q8_0.gguf \
    --image photo.jpg -p "What is in the picture?" --reasoning-budget 0
```

`--image` may be repeated; images put the prompt in the chat template.
`--image-max-tokens N` sets the cap.

## Rust

```rust
use aether::{GenerateOptions, Image, LoadOptions, Message, Model};

let opts = LoadOptions { mmproj: Some("mmproj-LFM3-VL-2B-Q8_0.gguf".into()), ..Default::default() };
let model = Model::load("LFM3-VL-2B-Q4_K_M.gguf", &opts)?;
let mut session = model.session()?;
let photo = Image::new(width, height, rgb)?; // RGB, 3 bytes a pixel, row by row
let messages = vec![Message::user_with_images("What is in the picture?", vec![photo])];
let gen = GenerateOptions { thinking: Some(false), ..Default::default() };
session.chat(&messages, &gen, |piece| { print!("{}", String::from_utf8_lossy(piece)); true })?;
```

`Session::chat_prompt_len` counts the images' tokens. Send the whole
conversation each turn, as for text: the session remembers which picture
sits where in its KV cache, so a next turn that keeps the same pictures
runs only its new tokens and does not encode them again; a changed picture
runs again from its first token (from 0 on LFM3, whose conv layers cannot
step back).

## C and Kotlin

C: open with `aether_open_vision(path, mmproj, cores, max_seq,
image_max_tokens, &s)`, then `aether_chat_vision` with
`AetherVisionMessage { role, content, images, n_images }`, and
`aether_chat_vision_prompt_len` ([c-api.md](c-api.md)).

Kotlin (`android/aether`):

```kotlin
Aether.openVision(model, mmproj, "2-7", 2048).use { s ->
    s.setThinking(false)
    val ask = listOf(Aether.Message(Aether.Role.USER, "What is in the picture?", listOf(Aether.Image.of(bitmap))))
    s.chat(ask, 0f, 1f, 256, 1) { bytes -> print(String(bytes)); true }
}
```

## The server

`aether serve -m LFM3-VL-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-VL-2B-Q8_0.gguf`
takes OpenAI's `image_url` content parts in `/v1/chat/completions`, as data
URLs (`data:image/png;base64,...`; PNG, JPEG or WebP). The server fetches no
remote URLs (a 400). A message's images go before its text, whatever the
order of its parts ([serve.md](serve.md)).

## On the phone

iQOO 13 (SM8750), 6 threads on cores 2–7, `LFM3-VL-2B-Q4_K_M.gguf` and
`mmproj-LFM3-VL-2B-Q8_0.gguf`, on the charger, SoC 46–62 °C, the mean of
three runs. The prompt is the image and "Describe the image in one
sentence."; its time includes encoding the image. The encode time is that
time minus a text prompt of the same length (`aether bench`: 104–115
tokens a second).

| Image | Tokens (cap) | Prompt | Of it, the image's encoding | Decode | Peak RSS |
| --- | --- | --- | --- | --- | --- |
| 512×512 scene | 256 (256) | 3.65 s | about 1.2 s | 45 tok/s | 1.55 GB |
| 512×512 chart | 256 (256) | 3.80 s | about 1.4 s | 44 tok/s | 1.55 GB |
| 1024×128 strip | 128 (256) | 1.81 s | about 0.5 s | 44 tok/s | 1.54 GB |
| 512×512 scene | 64 (64) | 0.96 s | about 0.15 s | 46 tok/s | 1.53 GB |
| 40×40 icon | 64 (256) | 1.10 s | about 0.3 s | 43 tok/s | 1.53 GB |

Without an image the same model takes 1.32 GB and decodes at 43–44 tokens
a second: an image costs its prompt time and about 0.2 GB, not decode
speed. `--image-max-tokens 64` makes a photo's prompt about 4× faster,
for less detail. The model load (about 1 s from a warm page cache) is not
counted.

## Limits

- LFM3-VL's chat runs on every backend: on the GPU (`Backend::Gpu`,
  `GpuWithCpuDecode`) the vision encoder runs there too (int8 products;
  1.4 s for a 1024-patch image on the PC's Intel GPU, against about 15 s
  on its CPU); on the DSP its matrix products run on HMX (and, from 768
  patches, its attention), the rest on the CPU's cores. On the phone the
  fastest image chat is the DSP's prompt with the CPU's decode
  (`DspWithCpuDecode`, `-dev dsp --cpu-decode`; C
  `aether_open_media_dsp_cpu_decode`; Android `Aether.openMediaDsp` with
  cores): a 1024-patch image and 63 reply tokens in 2.85–2.96 s against
  the CPU's 3.95–4.0, for about 1 GB more memory (`backends.md`).
  `LoadOptions::encoders_on_gpu` (`--mmproj-gpu`; C:
  `aether_open_media_encoders_gpu`) runs the encoder on the GPU beside an
  LM on the CPU or the DSP. Intern-Decision's
  images (`decide_images`) are CPU only.
- Images in user messages only; not with prompt lookup or a draft model.
- No video (the model's `<|video|>`), and one vision model family for
  chat: LFM3-VL.

## How it was checked

Against transformers (the checkpoint's own code, f32) on four drawn images
(a scene, a chart, a 1:8 strip, a 40 × 40 icon): the pixels equal exactly;
every encoder layer and the projector within 2.3e-5 of the largest value;
with the checkpoint's weights (bf16) the prompt's last logits within 3e-6
and 32 greedy tokens the same on all four. With the published Q8_0 + F16
files, three of four answers are the same and the fourth leaves at a
near-tie (the top two logits 0.28 apart in transformers), where llama.cpp's
answer leaves it the same way. Raw numbers: the learning repo's
`results/next-six/t1-lfm3-vl/`.
