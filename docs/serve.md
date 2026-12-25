# `aether serve`: an OpenAI-compatible server

`aether serve` answers the OpenAI API, shaped as `llama-server` answers it,
so a client written for either (the `openai` Python package, LangChain,
Open WebUI, editor plugins, `curl` scripts) works by changing its base URL.
It takes `llama-server`'s flags where they mean the same thing.

```
aether serve -m qwen2.5-0.5b-q4_0.gguf --port 8080
curl http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"Why is the sky blue?"}]}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(model="any", messages=[{"role": "user", "content": "Hi"}])
print(r.choices[0].message.content)
```

## Endpoints

| Endpoint | What it takes |
| --- | --- |
| `POST /v1/chat/completions` | `messages` (system / developer, user, assistant (with `tool_calls`), tool (with `tool_call_id`); text, or a list of text parts and, with an LFM3-VL `--mmproj`, `image_url` parts as data URLs: [vision.md](vision.md); with an LFM3-Audio `--mmproj`, `input_audio` parts, base64 16 kHz WAV: [speech.md](speech.md)), `stream`, `stream_options.include_usage`, `max_tokens` / `max_completion_tokens` / `n_predict`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `repeat_last_n`, `chat_template_kwargs.enable_thinking`, `cache_prompt` (`false`: run the whole prompt fresh), `tools` and `tool_choice` (`auto` or `none`; LFM3, Qwen2.5, Qwen3, Qwen3.5, Dory2, Llama 3.2, Gemma 4: [Tool calls](#tool-calls)) |
| `POST /v1/completions` | `prompt` (a string), and the same parameters |
| `GET /v1/models` | The one loaded model (its name: `-a`, else the file's) |
| `GET /health` | `{"status":"ok"}`; the server listens once the model is loaded |
| `POST /tokenize` | `content`, `add_special`, `with_pieces` |
| `POST /detokenize` | `tokens` |
| `POST /v1/decide` | a decision request (decision models only; [decision.md](decision.md)); the answer's JSON. With `--mmproj`, its `"images"` are data URLs |
| `POST /v1/audio/transcriptions` | with `--whisper DIR`, or an LFM3-Audio model with its `--mmproj` (the model transcribes): OpenAI's multipart form, `file` (a 16 kHz WAV), `language`, `response_format` (`json`, `text`, `verbose_json`, `srt`, `vtt`); [speech.md](speech.md) |
| `POST /v1/audio/translations` | the same, translated into English (LFM3-Audio needs `language`, the spoken one) |
| `POST /v1/audio/speech` | with `--tts MODEL` (the GGUF `aether quantize` makes, or a checkpoint directory), or an LFM3-Audio model with its `--mmproj` (voices `female` and `male`): OpenAI's JSON, `input`, `voice` (the model's: `ryan`, `serena`, …), `response_format` (`wav`, or `pcm`: 24 kHz 16-bit mono, streamed as it is made); Aether's `language`, `seed` (-1 or none: random), `temperature`, `top_k`, `top_p`, `repetition_penalty`, `max_seconds`; one request at a time, `--queue` more may wait (then 503); [text-to-speech.md](text-to-speech.md) |

The `/v1` prefix is optional, as in `llama-server`. Responses carry
`usage` (with `prompt_tokens_details.cached_tokens`: the prompt tokens the
slot's KV cache already held) and `llama-server`'s `timings`. A stream is
server-sent events: for a chat, a first chunk with the role, one chunk per
piece of text, a chunk with the `finish_reason` and the timings, with
`stream_options.include_usage` a chunk with the usage and no choices, and
`data: [DONE]`.

Unknown request fields are ignored. Known fields that are not supported
yet are a 400 that names them, so a client never gets silently different
output: `n` > 1, `best_of`, `functions`, `tools` for a model whose template has none yet, `tool_choice` other than `auto` / `none`, `response_format` other
than text, `logprobs` / `top_logprobs`, `echo`, `suffix`; also content parts
other than text, images and audio (files), audio other than a 16 kHz WAV, images given as remote
URLs (the server fetches nothing: send a data URL). The `model` field is not
checked: there is one model.

Sampling a request does not set comes from the server's flags (`--temp`,
`--top-k`, ...), and when those are not given from the model family's
defaults, as `aether run` does. `llama-server`'s defaults differ (0.8 /
40 / 0.95 / min-p 0.05): pass them as flags to match it. A request's
`seed` 0 is a fixed seed; no seed (or -1) is a seed from the clock.

## Flags

```
-m, --model PATH        GGUF file, Hugging Face directory or llama2.c .bin
-a, --alias NAME        the model's name in the API
--host ADDR             default 127.0.0.1; 0.0.0.0 listens on every interface
--port N                default 8080
--api-key KEY           require Authorization: Bearer KEY (a comma list for several)
--api-key-file FILE     the keys, one per line
-np, --parallel N       slots: conversations served at once (default 1)
-c, --ctx-size N        positions of each slot's KV cache (default 4096; 0 = the model's own)
-ctk, -ctv T            the KV cache's format on the CPU: f32, f16 or q8_0 (one for both)
--mmproj FILE           a vision encoder: /v1/chat/completions (LFM3-VL) or /v1/decide
                        (Intern-Decision) then takes images; or LFM3-Audio's audio
                        mmproj: the audio endpoints run on the model itself
--image-max-tokens N    the most tokens one image becomes (default 256)
-n, --n-predict N       a request's default max_tokens (default -1: until the context is full)
-t, -C, --cores         the CPU cores, as for aether run
-ngl, -dev, --cpu-prompt  the GPU (Vulkan builds) or the DSP; -np 1 there
--temp, --top-k, --top-p, --min-p, -s, --repeat-penalty, --repeat-last-n,
--presence-penalty, --frequency-penalty, --reasoning-budget   request defaults
--queue N               requests that may wait for a slot (default 64; then 503)
```

`aether serve --help` lists them all, and the `llama-server` flags that are
accepted and ignored with a warning (`-cb`, `-kvu`, `--jinja`,
`--chat-template`, `-fa`, ...). Any other unknown flag is an error.

The server binds to `127.0.0.1` unless `--host` says otherwise. With an
API key, `/health` and `/v1/models` stay open, as in `llama-server`.

## Docker

The `Dockerfile` at the repository root builds a CPU-only image (the Vulkan
and Hexagon builds need a GPU, a DSP and their SDKs at build time). It runs
as an unprivileged user, listens on 8080, and serves the models mounted at
`/models`:

```
docker build -t aether .
docker run --rm -v "$PWD/testdata/gguf:/models:ro" -p 8080:8080 aether \
  -m /models/smollm2-360m-instruct-q8_0.gguf
curl http://127.0.0.1:8080/v1/models
```

The entrypoint is `aether serve --host 0.0.0.0`; the arguments after the
image are `aether serve`'s (`-m`, `-t`, `-np`, ...). It has to keep
`--host 0.0.0.0`: the container's `127.0.0.1` is not reachable from
outside. The image is `linux/amd64` and 118 MB (slim Debian and a stripped
binary); `linux/arm64` has not been built here (no QEMU).
`scripts/ci-local.sh --docker` builds the image and runs it; nothing
publishes it.

## Slots, cores and the KV cache

The model is loaded once. Each of the `-np` slots is a thread with a
session of its own: its own KV cache of `-c` positions (so `-np 4 -c 4096`
holds four caches, as `llama-server`'s unified cache of the same size
lets four conversations reach 4096 each). On the CPU, the cores (`-t`, `-C`
or `--cores`) are dealt out among the slots, fastest first, so slots that
generate at the same time do not spin on the same cores: with `-t 8 -np 4`
each slot runs on two. One conversation at a time is fastest with `-np 1`,
which gives it every core; more slots trade that speed for serving
several users at once. (There is no batching across slots yet: each slot
runs its own forward passes.)

A request goes to the free slot whose last conversation shares the longest
start with it, so the next turn of a chat reuses that slot's KV cache and
runs only the new messages (`cached_tokens` in the usage). LFM3 and Gemma 4
carry a running state besides the KV cache, and reuse a prompt only when it
continues the cache exactly.

When every slot is busy a request waits; past `--queue` waiting requests
the server answers 503. A client that disconnects during a stream stops
its generation.

The GPU and the DSP hold one model state on the device, so they serve one
slot (`-np 1`).

## Tool calls

With `tools`, the model's template renders them into the prompt (LFM3,
Qwen2.5, Qwen3, Qwen3.5, Dory2, Llama 3.2 and Gemma 4, each in its own format,
`plans/tool-calling.md`). The
model's calls are taken out of the text as it streams: a reply that calls
tools has `"finish_reason": "tool_calls"` and `message.tool_calls` (ids
`call_…`, `arguments` a JSON string), and a stream sends them as one
`delta.tool_calls` chunk before the finish. Send the results back as
`tool` messages after the assistant message with its `tool_calls`. Text
before the first call stays `content`; a call inside the reasoning span,
or markup that does not parse as a call, is text. Checked against
`llama-server` on the same GGUF (LFM3-1.7B Q4_K_M, Qwen3-1.7B Q8_0 and
Llama 3.2-3B Q8_0, greedy): the same calls, arguments, content and finish
for one call, two calls, integer and boolean arguments, an answer from a
result and reasoning on, plain and streamed (reasoning compared apart: it
stays in `content`, below). Through the library, Qwen3.5-2B and Gemma 4
E2B give llama-server's replies too.

Llama 3.2's template takes one call per assistant message (a request with
two is refused, as the template refuses it), puts the tools in the first
user message, and writes the date it was trained with (26 Jul 2024).

## Not here yet

- `logprobs`, JSON mode / grammars, forcing a tool call (`tool_choice`
  `required` or a named function), embeddings,
  `n` > 1 (plan `release-and-llamacpp-compat.md`, section 4.1).
- The model's own Jinja chat template: the templates are the family's own,
  checked against Hugging Face's `apply_chat_template` (ChatML for Qwen2.5
  and SmolLM2, LFM3, Gemma 4). A llama2.c model has no template, so only
  `/v1/completions` serves it.
- Reasoning text is part of `content` (`llama-server` can split it into
  `reasoning_content`); `"chat_template_kwargs": {"enable_thinking": false}`
  turns reasoning off for LFM3 and Gemma 4.
- `/metrics`, `/slots`, the web UI, `/infill`, `/embeddings`, `/rerank`.
- Audio other than a 16 kHz WAV (OpenAI takes mp3, m4a, …: convert with
  ffmpeg first), a `prompt`, a `temperature` other than 0 (both a 400),
  `timestamp_granularities` (segments only; no word times), and
  `verbose_json`'s language as a name (it is the code, `en`). The speech
  model runs on the slots' cores, one transcription at a time.
- Speech in formats other than `wav` and `pcm` (OpenAI's default is mp3),
  OpenAI's voice names (`alloy`, …: a 400 naming ours), `speed` other than
  1 and `instructions` (both a 400), and server-sent events
  (`stream_format: "sse"`). The synthesizer runs on the slots' cores, one
  request at a time.

## Checking it against llama-server

`tools/serve_check.py` runs the checks of the plan's section 4.4 through the
official `openai` package and raw HTTP, against both servers on the same
GGUF, greedy: the text, the JSON keys of responses and stream chunks, a
multi-turn chat's cache reuse, N clients at once against one at a time, and
the errors.

```
aether serve -m M.gguf --port 8091 -np 4 -t 8 &
llama-server -m M.gguf --port 8090 -c 4096 -t 8 &
python3 tools/serve_check.py --aether http://127.0.0.1:8091 --llama http://127.0.0.1:8090
```

Greedy text matches `llama-server`'s until the two engines meet a near-tie
between two tokens (arithmetic that differs in the last bits picks
differently there), as with `aether run` against `llama-completion`
([Moving from llama.cpp](llama-cpp-migration.md)). The server's text is
`aether run`'s for the same prompt and cache state.

The cache state counts too. A prompt whose start the slot already holds
runs only its new part, and a reused prompt's last token runs as a decode
step instead of inside one batched prefill; the two differ in the last
bits (seen on the PC's GPU and on the phone's CPU). Greedy decoding at a
near-tie can then pick another token, so the same request twice in a row
(the second reusing the whole prompt) can answer differently from a fresh
one; each is repeatable for its cache state. `llama-server` reuses its
cache the same way. `"cache_prompt": false` in a request (as
`llama-server` takes it) runs the whole prompt fresh, the same whatever ran
before; the check sends it with every compared request.

On the phone (iQOO 13, 2026-11-06) the check passed on the CPU with four
slots, on the Adreno and on the DSP, against `llama-server` running on the
phone; the logs are in the journal repository
(`results/release/p5-serve/`).

## Checked with Open WebUI v0.13.3 on 2026-11-13

Open WebUI (`ghcr.io/open-webui/open-webui:v0.13.3`) in Docker, its
OpenAI connection pointed at `aether serve` (Qwen2.5-0.5B Q4_0, `-np 2
-t 8`, with `--whisper` and `--tts`). Two settings are needed:

- **Turn the model's built-in tools off** (Admin Panel > Settings > Models
  > the model > Builtin Tools, all categories off). v0.13.3 sends a
  `tools` array for them in every chat request, and Aether answers 400 for
  `tools` on a model whose template has none (Gemma 3, SmolLM2) by design (an unsupported field is named, never silently
  dropped). With them off, chat works; on a model with tools, they would
  reach the prompt.
- Nothing else: the model list, the system prompt and the audio endpoints
  are taken from the OpenAI connection.

| Check | Result |
| --- | --- |
| Model list | `qwen2.5-0.5b-q4_0.gguf` listed |
| Streamed chat | first text after 2.7 s; the reply arrived in deltas over the websocket, the server at 7.96 cores |
| Stop mid-reply | stopped after 65 characters; the text did not grow afterwards and `aether serve` dropped to idle (a direct client disconnect tested separately drops to 0.0 cores within 2 s) |
| Regenerate | the message's ↻ opens a menu; **Try Again** runs the prompt again and the reply changes |
| System prompt | "You are a pirate …" reached the model (`params.system` in the chat; it answered "Hello, mate!") |
| Two chats at once (`-np 2`) | both answered; 401 and 104 characters |
| Title generation | titles generated ("Hello", "COLORS", …) |
| Text to speech | `/v1/audio/speech` through Open WebUI: 200, 18,668 bytes of MP3 (it transcodes Aether's 24 kHz WAV before playing) |
| Speech to text | **fails**: Open WebUI converts the uploaded WAV to MP3 before calling `/v1/audio/transcriptions`, and Aether accepts a 16 kHz WAV only (`Error transcribing chunk: not a WAV file`). See the open item below |
| An image in a chat | not checked in Open WebUI yet; the same request through the `openai` package passes `tools/serve_vision_check.py` (T1) |

Open item from this check: Open WebUI's speech-to-text cannot use
`aether serve --whisper` until Aether decodes MP3 (or Open WebUI keeps the
original WAV). Aether's endpoint documents WAV only; an MP3 decoder is a
new dependency and a new decision, not made here.

