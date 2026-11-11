"""Whisper goldens from transformers (plans/architectures-and-audio.md, F0).

    tools/.venv/bin/python -I tools/hf_dump_whisper.py \
        testdata/models/whisper-tiny testdata/audio testdata/whisper-tiny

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
  and the text (`skip_special_tokens`).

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
            for l, h in enumerate(dec.hidden_states[1:]):
                tensors[f"clip{i}.dec{l}"] = f32(h[0])
            tensors[f"clip{i}.ids"] = np.array(ids, dtype=np.float32)
            tensors[f"clip{i}.logits"] = f32(logits[0])
            tensors[f"clip{i}.lang"] = np.array([auto.tolist()[1]], dtype=np.float32)
            entry["ids"] = ids
            entry["text"] = processor.tokenizer.decode(ids, skip_special_tokens=True)
            entry["language_token"] = processor.tokenizer.convert_ids_to_tokens(auto.tolist()[1])
            print(f"{name}: {len(ids)} tokens, {entry['language_token']}: {entry['text']!r}")
        meta.append(entry)

    save_file(tensors, str(out / "ref.safetensors"))
    (out / "transcripts.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out}/ref.safetensors ({len(tensors)} tensors) and transcripts.json")


if __name__ == "__main__":
    main()
