"""Whisper goldens from transformers (plans/architectures-and-audio.md, F0).

    tools/.venv/bin/python -I tools/hf_dump_whisper.py \
        testdata/models/whisper-tiny testdata/audio testdata/whisper-tiny
    tools/.venv/bin/python -I tools/hf_dump_whisper.py \
        hostdata/whisper-small testdata/audio hostdata/whisper-small reduced

The optional fourth argument `reduced` (used for small, whose dump lives in
hostdata and is not committed) leaves out the per-block encoder and decoder
taps and keeps the encoder's output, the logits, the tokens and the
segments: enough for `check_encoder`, `check_decoder` and `check_timestamps`.

Reads the 16 kHz mono WAV clips of AUDIO (tools/fetch_models.sh whisper) and
adds three synthetic ones, drawn here (deterministic): a 440 Hz tone, white
noise and near-silence. Writes into OUT, from transformers in f32 on the CPU:

- `ref.safetensors`, per clip `i`:
  - `clip{i}.samples`: the f32 PCM the processor was given;
  - `clip{i}.features`: the processor's `input_features`, [mel bins, 3000];
  - `clip{i}.embed`: the first encoder block's input (the conv stem plus the
    position table), [1500, d];
  - `clip{i}.enc{l}`: every encoder block's output, the last one after the
    encoder's final LayerNorm (transformers records it so); `clip{i}.enc_out`:
    the encoder's output (equal to the last `enc{l}`);
  and for the speech clips only:
  - `clip{i}.ids`: the decoder's tokens under greedy `generate` (language
    English, task transcribe, no timestamps), from `<|startoftranscript|>`
    through `<|endoftext|>`;
  - `clip{i}.dec{l}`: every decoder block's output for those tokens as input
    (teacher forced, all but the last), [T, d], the last one after the
    decoder's final LayerNorm;
  - `clip{i}.logits`: the logits at each of those positions, [T, vocab],
    before the generation rules (suppressed tokens) are applied;
  - `clip{i}.lang`: the language token `generate` detects when it is given
    no language.
- `transcripts.json`: per clip its name, whether it is speech, the tokens
  and the text (`skip_special_tokens`), and the tokens `generate` gives
  with timestamps (`timestamp_ids`, English: the generated tokens alone, as
  it returns them, without the prompt or `<|endoftext|>`).
- `long.json` (and `long.samples`, `long.features` in `ref.safetensors`):
  the speech clips twice over with a second of silence after each, through
  the processor's long-form settings (`truncation=False`,
  `padding="longest"`: the whole clip's features) and `generate`'s
  sequential long-form decoding with timestamps, for English and with the
  language detected: each segment's start, end and tokens, and the text.

Everything is stored as f32 (token ids included: they are below 2^24).
"""

import json
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), path
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return (pcm.astype(np.float32) / 32768.0).astype(np.float32)


def synthetic():
    rng = np.random.default_rng(0)
    t = np.arange(16000 * 2, dtype=np.float64) / 16000
    return {
        "tone": (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32),
        "noise": (0.1 * rng.standard_normal(16000 * 5)).astype(np.float32),
        "quiet": (1e-4 * rng.standard_normal(16000 * 3)).astype(np.float32),
    }


def main():
    model_dir, audio_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    reduced = len(sys.argv) > 4 and sys.argv[4] == "reduced"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    processor = WhisperProcessor.from_pretrained(model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.float32).eval()

    clips = [(p.stem, read_wav(p), True) for p in sorted(audio_dir.glob("*.wav"))]
    clips += [(name, x, False) for name, x in synthetic().items()]

    tensors, meta = {}, []
    # C order: the encoder's hidden states keep the conv stem's transposed
    # strides, and safetensors writes an array's buffer as it lies.
    f32 = lambda t: np.ascontiguousarray(t.detach().to(torch.float32).numpy(), dtype=np.float32)
    for i, (name, samples, speech) in enumerate(clips):
        feats = processor.feature_extractor(samples, sampling_rate=16000, return_tensors="pt").input_features
        tensors[f"clip{i}.samples"] = samples
        tensors[f"clip{i}.features"] = f32(feats[0])
        with torch.no_grad():
            enc = model.model.encoder(feats, output_hidden_states=True)
        if not reduced:
            tensors[f"clip{i}.embed"] = f32(enc.hidden_states[0][0])
            for l, h in enumerate(enc.hidden_states[1:]):
                tensors[f"clip{i}.enc{l}"] = f32(h[0])
        tensors[f"clip{i}.enc_out"] = f32(enc.last_hidden_state[0])
        entry = {"name": name, "speech": speech, "samples": len(samples)}
        if speech:
            with torch.no_grad():
                # As a dictionary the sequence keeps its prompt (start of
                # transcript, language, task, no timestamps); the plain
                # return value drops it.
                kw = dict(task="transcribe", return_timestamps=False, do_sample=False, num_beams=1, return_dict_in_generate=True)
                ids = model.generate(feats, language="en", **kw)["sequences"][0]
                auto = model.generate(feats, **kw)["sequences"][0]
            ids = ids.tolist()
            if ids[-1] != model.generation_config.eos_token_id:
                ids.append(model.generation_config.eos_token_id)
            with torch.no_grad():
                dec = model.model.decoder(input_ids=torch.tensor([ids[:-1]]), encoder_hidden_states=enc.last_hidden_state, output_hidden_states=True)
                logits = model.proj_out(dec.last_hidden_state)
            if not reduced:
                for l, h in enumerate(dec.hidden_states[1:]):
                    tensors[f"clip{i}.dec{l}"] = f32(h[0])
            tensors[f"clip{i}.ids"] = np.array(ids, dtype=np.float32)
            tensors[f"clip{i}.logits"] = f32(logits[0])
            tensors[f"clip{i}.lang"] = np.array([auto.tolist()[1]], dtype=np.float32)
            with torch.no_grad():
                ts = model.generate(feats, language="en", **{**kw, "return_timestamps": True})["sequences"][0].tolist()
            entry["ids"] = ids
            entry["timestamp_ids"] = ts
            entry["text"] = processor.tokenizer.decode(ids, skip_special_tokens=True)
            entry["language_token"] = processor.tokenizer.convert_ids_to_tokens(auto.tolist()[1])
            print(f"{name}: {len(ids)} tokens, {entry['language_token']}: {entry['text']!r}")
        meta.append(entry)

    # Long-form: the speech clips twice over, a second of silence after
    # each (~85 s, three or more windows), through the processor's long-form
    # settings (the whole clip's features, no 30-second cut) and generate's
    # sequential decoding with timestamps.
    gap = np.zeros(16000, dtype=np.float32)
    long = np.concatenate([np.concatenate([x, gap]) for _, x, speech in clips * 2 if speech]).astype(np.float32)
    inp = processor.feature_extractor(long, sampling_rate=16000, return_tensors="pt", truncation=False, padding="longest", return_attention_mask=True)
    tensors["long.samples"] = long
    tensors["long.features"] = f32(inp.input_features[0])
    long_meta = {"samples": len(long), "frames": int(inp.input_features.shape[-1])}
    for key, lang in [("en", "en"), ("auto", None)]:
        with torch.no_grad():
            res = model.generate(
                inp.input_features,
                attention_mask=inp.attention_mask,
                language=lang,
                task="transcribe",
                return_timestamps=True,
                return_segments=True,
                do_sample=False,
                num_beams=1,
            )
        segs = [{"start": float(s["start"]), "end": float(s["end"]), "tokens": s["tokens"].tolist()} for s in res["segments"][0]]
        text = processor.batch_decode(res["sequences"], skip_special_tokens=True)[0]
        long_meta[key] = {"segments": segs, "text": text}
        print(f"long ({key}): {len(segs)} segments: {text[:120]!r}...")
    (out / "long.json").write_text(json.dumps(long_meta, indent=1, ensure_ascii=False) + "\n")

    save_file(tensors, str(out / "ref.safetensors"))
    (out / "transcripts.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out}/ref.safetensors ({len(tensors)} tensors), transcripts.json and long.json")


if __name__ == "__main__":
    main()
