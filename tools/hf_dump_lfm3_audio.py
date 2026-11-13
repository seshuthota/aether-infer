"""LFM3-Audio-2B goldens from the checkpoint's own remote code (plans/next-six.md, T2 H0).

    tools/.venv/bin/python -I tools/hf_dump_lfm3_audio.py \
        hostdata/lfm3-audio/hf hostdata/lfm3-audio/clips testdata/lfm3-audio [asr|tts|mixed|all]

MODEL is `LiquidAI/LFM3-Audio-2B` at revision 2d6c1f99c129b3ef07a8d168bc0ff08e2bdb93f1
(fetched with its remote code and `audio_tokenizer/`). CLIPS holds 16 kHz mono WAV files:
`jfk.wav` and `librispeech-1.wav` (from testdata/audio), `zh.wav` and `fr.wav` (spoken by
Qwen3-TTS through `aether speak`, resampled with ffmpeg). Everything runs in f32 on the CPU
with eager attention. Writes into OUT:

- `asr.safetensors`, per clip `i` (`Perform ASR in <language>.`, the README's prompt):
  - `clip{i}.samples` (f32 PCM), `clip{i}.features` ([128, frames], the processor's);
  - `clip{i}.down`: the downsampler's output, [tokens, 768];
  - `clip{i}.enc{l}`: each encoder layer's output, [tokens, 768]; `clip{i}.enc_out`
    after the final norm;
  - `clip{i}.proj`: the projector's rows, [tokens, 2048];
  - `clip{i}.ids`: the prompt ids; `clip{i}.logits`: the logits of the prompt's last
    position; `clip{i}.greedy`: greedy `generate` (text only, `suppress_mixed`,
    `suppress_audio_out`), the generated ids.
- `tts.safetensors`, per prompt `i` (`Perform TTS in <language> using a <gender> voice.`,
  the assistant turn prefilled with `<|audio_start|>`), speech greedy (`audio_temperature`
  0) with the repetition penalty 1.1 over 4096 frames:
  - `tts{i}.ids`: the prompt ids;
  - `tts{i}.hidden`: the LM's last hidden state before each frame, [frames, 2048];
  - `tts{i}.order`: each frame's MaskGIT order (`torch.randperm`, seeded), [frames, 12];
  - `tts{i}.codes`: each frame's codes, [frames, 12] (the end-of-audio frame last, if the
    model ended);
  - `tts{i}.pass{p}`: the depth decoder's logits of pass p for the first `DEPTH_FRAMES`
    frames, [frames, 12, 2017], with `tts{i}.masked{p}` and `tts{i}.known{p}` (its
    `masked` and `codes` inputs);
  - the codec on the frames before end of audio: `tts{i}.fsq` (`quantizer.decode`, [frames,
    256]), `tts{i}.emb` (`from_quantizer`, [frames, 512]), `tts{i}.dec_lfm` (the decoder's
    LFM3 output, [6 · frames, 512]), `tts{i}.spec` (`lin`, [6 · frames, 1282]),
    `tts{i}.wave` (24 kHz samples).
- `mixed.safetensors`, per prompt `i` (`Respond with interleaved text and audio.`, prefill
  `<|mixed_start|>`), text greedy, speech greedy: `mixed{i}.ids`, `mixed{i}.order`, `mixed{i}.hidden`
  (the LM's state before each frame),
  `mixed{i}.sequence` (generated slots: text ids and 125032 per speech frame), `mixed{i}.codes`.
- `meta.json`: the prompts, the texts, the shapes.

Integers are stored as f32 (all below 2^24).
"""

import json
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file
from transformers import AutoModelForMultimodalLM, AutoProcessor

REVISION = "2d6c1f99c129b3ef07a8d168bc0ff08e2bdb93f1"
CLIPS = [("jfk", "English"), ("librispeech-1", "English"), ("zh", "Chinese"), ("fr", "French")]
TTS = [
    ("American English", "female", "The quick brown fox jumps over the lazy dog."),
    ("American English", "male", "Please call me back after three o'clock."),
    ("Chinese", "female", "今天天气很好。"),
]
MIXED = ["What is the capital of France?", "Tell me one fact about the moon."]
TTS_FRAMES = 120
MIXED_SLOTS = 96
DEPTH_FRAMES = 6


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), path
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return (pcm.astype(np.float32) / 32768.0).astype(np.float32)


def f32(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


class Recorder:
    """Records each MaskGIT order (`torch.randperm` inside `sample_audio_frame`) and each depth-decoder pass."""

    def __init__(self, model):
        self.model = model
        self.orders, self.passes, self.hidden = [], [], []
        self._randperm = torch.randperm
        dd = model.model.depth_decoder
        self._forward = dd.forward
        rec = self

        def randperm(n, *a, **k):
            p = rec._randperm(n, *a, **k)
            rec.orders.append(p.clone())
            return p

        def forward(hidden_states, codes, masked):
            out = rec._forward(hidden_states, codes, masked)
            if len(rec.passes) == 0 or len(rec.passes[-1]) == 3:
                rec.passes.append([])
                rec.hidden.append(hidden_states.detach().clone().reshape(-1))
            rec.passes[-1].append((codes.detach().clone(), masked.detach().clone(), out.detach().clone()))
            return out

        self.randperm, self.forward = randperm, forward

    def __enter__(self):
        torch.randperm = self.randperm
        self.model.model.depth_decoder.forward = self.forward
        return self

    def __exit__(self, *a):
        torch.randperm = self._randperm
        self.model.model.depth_decoder.forward = self._forward


def dump_asr(model, proc, clips_dir, out, meta):
    tensors = {}
    enc = model.model.audio_encoder
    meta["asr"] = []
    for i, (name, lang) in enumerate(CLIPS):
        samples = read_wav(clips_dir / f"{name}.wav")
        conv = [
            {"role": "system", "content": f"Perform ASR in {lang}."},
            {"role": "user", "content": [{"type": "audio", "audio": samples}]},
        ]
        inputs = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", sampling_rate=16000)
        taps = {}
        hooks = [enc.downsample.register_forward_hook(lambda m, a, o: taps.__setitem__("down", o[0].T.clone()))]
        for l, layer in enumerate(enc.lfm.layers):
            hooks.append(layer.register_forward_hook(lambda m, a, o, l=l: taps.__setitem__(f"enc{l}", (o[0] if isinstance(o, tuple) else o)[0].clone())))
        hooks.append(enc.register_forward_hook(lambda m, a, o: taps.__setitem__("enc_out", o[0][0].clone())))
        hooks.append(model.model.audio_projector.register_forward_hook(lambda m, a, o: taps.__setitem__("proj", o.clone())))
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1]
        for h in hooks:
            h.remove()
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=160, suppress_mixed=True, suppress_audio_out=True, return_dict_in_generate=True)
        ids = inputs["input_ids"][0]
        greedy = gen.sequences[0, ids.shape[0] :]
        text = proc.decode(greedy, skip_special_tokens=True)
        p = f"clip{i}"
        tensors[f"{p}.samples"] = f32(samples)
        tensors[f"{p}.features"] = f32(inputs["input_features"][0])
        for k, v in taps.items():
            tensors[f"{p}.{k}"] = f32(v)
        tensors[f"{p}.ids"] = f32(ids)
        tensors[f"{p}.logits"] = f32(logits)
        tensors[f"{p}.greedy"] = f32(greedy)
        meta["asr"].append({"clip": name, "language": lang, "samples": len(samples), "frames": int(inputs["input_features"].shape[-1]), "tokens": int(taps["proj"].shape[0]), "prompt": len(ids), "text": text})
        print(f"asr {name}: {len(samples)} samples, {taps['proj'].shape[0]} audio tokens, {len(ids)} prompt ids: {text!r}", flush=True)
    save_file(tensors, str(out / "asr.safetensors"))


def codec_stages(codec, codes, prefix, tensors):
    """The codec's decode of `codes` ([frames, 12]) with each stage recorded."""
    taps = {}
    dec = codec.decoder
    hooks = [
        codec.from_quantizer.register_forward_hook(lambda m, a, o: taps.__setitem__("emb", o[0].clone())),
        codec.quantizer.project_out.register_forward_hook(lambda m, a, o: taps.__setitem__("fsq", o[0].clone())),
        dec.lfm.register_forward_hook(lambda m, a, o: taps.__setitem__("dec_lfm", o.last_hidden_state[0].clone())),
        dec.lin.register_forward_hook(lambda m, a, o: taps.__setitem__("spec", o[0].clone())),
    ]
    with torch.no_grad():
        wave_ = codec.decode(codes.T[None]).audio_values[0]
    for h in hooks:
        h.remove()
    for k, v in taps.items():
        tensors[f"{prefix}.{k}"] = f32(v)
    tensors[f"{prefix}.wave"] = f32(wave_)
    return wave_


def generate_recorded(model, inputs, seed, **kw):
    torch.manual_seed(seed)
    with Recorder(model) as rec, torch.no_grad():
        gen = model.generate(**inputs, return_dict_in_generate=True, return_audio_eos=True, **kw)
    return gen, rec


def dump_tts(model, proc, codec, out, meta):
    tensors = {}
    eos = model.config.audio_eos_code
    meta["tts"] = []
    for i, (lang, gender, text) in enumerate(TTS):
        conv = [
            {"role": "system", "content": f"Perform TTS in {lang} using a {gender} voice."},
            {"role": "user", "content": text},
            {"role": "assistant", "content": "<|audio_start|>"},
        ]
        inputs = proc.apply_chat_template(conv, continue_final_message=True, tokenize=True, return_dict=True, return_tensors="pt")
        gen, rec = generate_recorded(
            model, inputs, i, max_new_tokens=TTS_FRAMES, audio_temperature=0.0, audio_repetition_penalty=1.1, audio_repetition_window=4096
        )
        n = int(gen.audio_lengths[0])
        codes = gen.audio_codes[0, :, :n].T  # [frames, 12]
        ended = bool((codes[-1] == eos).all())
        p = f"tts{i}"
        tensors[f"{p}.ids"] = f32(inputs["input_ids"][0])
        tensors[f"{p}.hidden"] = f32(torch.stack(rec.hidden))
        tensors[f"{p}.order"] = f32(torch.stack(rec.orders))
        tensors[f"{p}.codes"] = f32(codes)
        for q in range(3):
            tensors[f"{p}.pass{q}"] = f32(torch.cat([rec.passes[f][q][2] for f in range(min(DEPTH_FRAMES, len(rec.passes)))]))
            tensors[f"{p}.masked{q}"] = f32(torch.cat([rec.passes[f][q][1] for f in range(min(DEPTH_FRAMES, len(rec.passes)))]))
            tensors[f"{p}.known{q}"] = f32(torch.cat([rec.passes[f][q][0] for f in range(min(DEPTH_FRAMES, len(rec.passes)))]))
        speech = codes[:-1] if ended else codes
        wave_ = codec_stages(codec, speech, p, tensors)
        meta["tts"].append({"language": lang, "gender": gender, "text": text, "prompt": int(inputs["input_ids"].shape[1]), "frames": n, "ended": ended, "samples": int(wave_.shape[0])})
        print(f"tts {i}: {n} frames (ended: {ended}), {wave_.shape[0]} samples", flush=True)
        with wave.open(str(out / f"tts{i}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes((np.clip(wave_.numpy(), -1, 1) * 32767).round().astype("<i2").tobytes())
    save_file(tensors, str(out / "tts.safetensors"))


def dump_mixed(model, proc, codec, out, meta):
    tensors = {}
    meta["mixed"] = []
    for i, question in enumerate(MIXED):
        conv = [
            {"role": "system", "content": "Respond with interleaved text and audio."},
            {"role": "user", "content": question},
            {"role": "assistant", "content": "<|mixed_start|>"},
        ]
        inputs = proc.apply_chat_template(conv, continue_final_message=True, tokenize=True, return_dict=True, return_tensors="pt")
        gen, rec = generate_recorded(
            model, inputs, 100 + i, max_new_tokens=MIXED_SLOTS, audio_temperature=0.0, audio_repetition_penalty=1.1, audio_repetition_window=4096
        )
        ids = inputs["input_ids"][0]
        seq = gen.sequences[0, ids.shape[0] : int(gen.sequence_lengths[0])]
        n = int(gen.audio_lengths[0])
        codes = gen.audio_codes[0, :, :n].T
        p = f"mixed{i}"
        tensors[f"{p}.ids"] = f32(ids)
        tensors[f"{p}.order"] = f32(torch.stack(rec.orders))
        tensors[f"{p}.hidden"] = f32(torch.stack(rec.hidden))
        tensors[f"{p}.sequence"] = f32(seq)
        tensors[f"{p}.codes"] = f32(codes)
        text = proc.decode([t for t in seq.tolist() if t != model.config.audio_out_token_id], skip_special_tokens=True)
        meta["mixed"].append({"question": question, "prompt": len(ids), "slots": len(seq), "frames": n, "text": text})
        print(f"mixed {i}: {len(seq)} slots, {n} frames: {text!r}", flush=True)
    save_file(tensors, str(out / "mixed.safetensors"))


def main():
    model_dir, clips_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    what = sys.argv[4] if len(sys.argv) > 4 else "all"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.float32, attn_implementation="eager").eval()
    codec = proc.audio_tokenizer.float().eval()
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta["revision"] = REVISION
    if what in ("asr", "all"):
        dump_asr(model, proc, clips_dir, out, meta)
    if what in ("tts", "all"):
        dump_tts(model, proc, codec, out, meta)
    if what in ("mixed", "all"):
        dump_mixed(model, proc, codec, out, meta)
    meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
