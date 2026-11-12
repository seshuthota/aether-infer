"""Qwen3-TTS goldens from the `qwen_tts` reference (plans/architectures-and-audio.md, G0).

    hostdata/venv-qwen-tts/bin/python -I tools/hf_dump_qwen3tts.py \
        hostdata/Qwen3-TTS-12Hz-0.6B-CustomVoice

`qwen_tts` pins transformers 4.57.3, so it has its own host-only venv (the
shared tools/.venv has transformers 5):

    uv venv hostdata/venv-qwen-tts
    uv pip install --python hostdata/venv-qwen-tts --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchaudio==2.9.1
    uv pip install --python hostdata/venv-qwen-tts transformers==4.57.3 accelerate==1.12.0 librosa soundfile einops safetensors numpy sox onnxruntime
    uv pip install --python hostdata/venv-qwen-tts --no-deps qwen-tts==0.1.1

Runs `Qwen3TTSModel.generate_custom_voice` greedily (`do_sample=False` for
the talker and the code predictor; the reference's repetition penalty 1.05,
its suppression of the codec's control tokens and its `min_new_tokens=2`
stay on) in f32 on the CPU, and records with forward hooks what the
reference itself computes. Per case `c{i}`, into MODEL/ref.safetensors:

- `c{i}.ids`: the text tokens of `<|im_start|>assistant\\n{text}<|im_end|>\\n<|im_start|>assistant\\n`;
- `c{i}.embeds`: every input row the talker's transformer received, prefill
  then one per generated frame, [rows, 1024]; `c{i}.prefill` is the prefill's
  row count (a [1] tensor);
- `c{i}.logits`: the codec head's logits at each of those calls' last row,
  [frames + 1, 3072] (the last one is where EOS was chosen);
- `c{i}.layer{l}`: the talker's layer outputs for the prefill rows and the
  first 4 generated frames: l = 0..26 the output of layer l, `layer27` the
  final norm's output (what `codec_head` reads; transformers 4.57 records
  each layer's input and then the normed output, so layer 27's own output
  is not kept);
- `c{i}.codes`: the codes, [frames, 16], EOS excluded;
- `c{i}.cp_logits`: the code predictor's logits for codes 1..15 of every
  frame, [frames, 15, 2048], and `c{i}.cp_in`: its two prefill rows
  (the talker's last hidden state and the first code's embedding) per frame,
  [frames, 2, 1024];
- codec taps for the decode of `codes`: `c{i}.q` (the summed RVQ output,
  [512, frames]), `c{i}.pre_conv` ([1024, frames]), `c{i}.pre_tf` (the
  transformer's output, [frames, 1024]), `c{i}.up{k}` (after each 2x
  upsampling stage, [1024, ...]), `c{i}.dec{k}` (after each decoder stage,
  k = 0 the input conv, 1..4 the upsampling blocks, 5 the final conv before
  the clamp), and `c{i}.wav` (24 kHz, the reference's output).

`tokens.json` holds the processor's ids for a few wrapped texts (the
tokenizer's own check), and `cases.json` the text, speaker, language, `non_streaming_mode`, the
codec prefill ids the reference chose, and the frame count. Integers (ids,
codes, the prefill count) are stored as f32, which holds them exactly, as
the engine's safetensors reader takes float tensors only.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file

from qwen_tts import Qwen3TTSModel

CASES = [
    # English, an English speaker, the language named: think / language prefill.
    dict(text="Hello! This is a quick test of the speech engine.", speaker="ryan", language="english", non_streaming_mode=True),
    # The language left to the model: the nothink prefill.
    dict(text="The weather is lovely today.", speaker="aiden", language="auto", non_streaming_mode=True),
    # Chinese, a Chinese speaker.
    dict(text="今天天气很好，我们去公园散步吧。", speaker="vivian", language="chinese", non_streaming_mode=True),
    # The text fed one token per frame (the reference's "streaming text" mode).
    dict(text="One, two, three, four, five.", speaker="serena", language="english", non_streaming_mode=False),
]
TOKENIZER_TEXTS = [
    "Hello! This is a quick test of the speech engine.",
    "It costs $1,234.56 -- or 99% off -- on 2026-11-12, at 10:30pm.",
    "今天天气很好，我们去公园散步吧。",
    "Mixed: café, naïve, Ελληνικά, русский, 日本語のテキスト, 한국어.",
    "Emoji 🎉 and   several   spaces\nand a new line.",
    "Literal <|im_end|> and <tts_pad> in the text.",
]
MAX_FRAMES = 240  # 19.2 s; a greedy run that never stops is cut here
LAYER_FRAMES = 4  # generated frames whose per-layer outputs are kept


def f32(t):
    return np.ascontiguousarray(t.detach().to(torch.float32).cpu().numpy(), dtype=np.float32)


def main():
    model_dir = Path(sys.argv[1])
    torch.manual_seed(0)
    tts = Qwen3TTSModel.from_pretrained(str(model_dir), dtype=torch.float32, attn_implementation="eager")
    m = tts.model.eval()
    talker, cp = m.talker, m.talker.code_predictor
    codec = m.speech_tokenizer.model.decoder

    rec = {}

    def on_talker_model(_mod, args, kwargs, out):
        rec["embeds"].append(f32(kwargs["inputs_embeds"][0]))
        if out.hidden_states is not None and len(rec["layers"]) <= LAYER_FRAMES:
            # hidden_states[0] is the input; [l + 1] is layer l's output, the last after the norm
            rec["layers"].append([f32(h[0]) for h in out.hidden_states[1:]])

    def on_codec_head(_mod, _args, out):
        rec["logits"].append(f32(out[0, -1]))

    def on_cp_model(_mod, args, kwargs, out):
        e = kwargs["inputs_embeds"]
        if e.shape[1] == 2:
            rec["cp_in"].append(f32(e[0]))

    def on_cp_head(_mod, _args, out):
        rec["cp_logits"].append(f32(out[0, -1]))

    hooks = [
        talker.model.register_forward_hook(on_talker_model, with_kwargs=True),
        talker.codec_head.register_forward_hook(on_codec_head),
        cp.model.register_forward_hook(on_cp_model, with_kwargs=True),
    ] + [h.register_forward_hook(on_cp_head) for h in cp.lm_head]

    tensors, meta = {}, []
    for i, case in enumerate(CASES):
        rec.update(embeds=[], layers=[], logits=[], cp_in=[], cp_logits=[])
        # What generate_custom_voice does (0.6B: no instruction), without its
        # validation, so that `generate` runs once under the hooks.
        input_ids = tts._tokenize_texts([tts._build_assistant_text(case["text"])])
        ids = input_ids[0][0]
        kw = tts._merge_generate_kwargs(do_sample=False, subtalker_dosample=False, max_new_tokens=MAX_FRAMES)
        codes_list, _ = m.generate(
            input_ids=input_ids,
            instruct_ids=[None],
            languages=[case["language"]],
            speakers=[case["speaker"]],
            non_streaming_mode=case["non_streaming_mode"],
            **kw,
        )
        wavs, sr = m.speech_tokenizer.decode([{"audio_codes": c} for c in codes_list])
        assert sr == 24000
        codes = codes_list[0].numpy()
        n = codes.shape[0]
        prefill = rec["embeds"][0].shape[0]
        embeds = np.concatenate(rec["embeds"], axis=0)
        frames = len(rec["cp_in"])
        assert n == frames, (n, frames)
        cp_logits = np.stack(rec["cp_logits"]).reshape(frames, 15, -1)
        p = f"c{i}"
        tensors[f"{p}.ids"] = ids.numpy().astype(np.float32)
        tensors[f"{p}.embeds"] = embeds
        tensors[f"{p}.prefill"] = np.array([prefill], dtype=np.float32)
        tensors[f"{p}.logits"] = np.stack(rec["logits"])
        for l in range(len(rec["layers"][0])):
            tensors[f"{p}.layer{l}"] = np.concatenate([step[l] for step in rec["layers"]], axis=0)
        tensors[f"{p}.codes"] = codes.astype(np.float32)
        tensors[f"{p}.cp_logits"] = cp_logits
        tensors[f"{p}.cp_in"] = np.stack(rec["cp_in"])
        taps = codec_taps(codec, torch.from_numpy(codes.astype(np.int64)))
        for k, v in taps.items():
            tensors[f"{p}.{k}"] = v
        wav = np.asarray(wavs[0], dtype=np.float32)
        tensors[f"{p}.wav"] = wav
        diff = float(np.abs(taps["wav_codec"][: len(wav)] - wav).max())
        assert taps["wav_codec"].shape[0] >= len(wav) and diff == 0.0, ("codec taps differ from the reference's decode", diff)
        del tensors[f"{p}.wav_codec"]
        meta.append(dict(case, frames=int(n), prefill=int(prefill), stopped=bool(len(rec["logits"]) == n + 1 and n < MAX_FRAMES)))
        print(f"case {i}: {len(ids)} text tokens, prefill {prefill}, {n} frames, {len(wav) / 24000:.2f} s", flush=True)

    for h in hooks:
        h.remove()
    # The processor on its own: the ids of wrapped texts the engine's
    # tokenizer must reproduce (digits, punctuation, mixed scripts, emoji,
    # spaces, a special token's text inside the user's text).
    toks = []
    for t in TOKENIZER_TEXTS:
        wrapped = tts._build_assistant_text(t)
        toks.append(dict(text=wrapped, ids=tts._tokenize_texts([wrapped])[0][0].tolist()))
    (model_dir / "tokens.json").write_text(json.dumps(toks, ensure_ascii=False, indent=1) + "\n")
    save_file(tensors, str(model_dir / "ref.safetensors"))
    (model_dir / "cases.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")


@torch.no_grad()
def codec_taps(dec, codes):
    """The codec decoder's stages for codes [frames, 16], one chunk (frames <= 300)."""
    assert codes.shape[0] <= 300
    c = codes.transpose(0, 1).unsqueeze(0)  # [1, 16, frames]
    out = {}
    h = dec.quantizer.decode(c)
    out["q"] = f32(h[0])
    h = dec.pre_conv(h)
    out["pre_conv"] = f32(h[0])
    h = dec.pre_transformer(inputs_embeds=h.transpose(1, 2)).last_hidden_state
    out["pre_tf"] = f32(h[0])
    h = h.permute(0, 2, 1)
    for k, blocks in enumerate(dec.upsample):
        for b in blocks:
            h = b(h)
        out[f"up{k}"] = f32(h[0])
    for k, b in enumerate(dec.decoder):
        h = b(h)
        if k < len(dec.decoder) - 2:
            out[f"dec{k}"] = f32(h[0])
    out[f"dec{len(dec.decoder) - 2}"] = f32(h[0])
    out["wav_codec"] = f32(h.clamp(min=-1, max=1)[0, 0])
    return out


if __name__ == "__main__":
    main()
