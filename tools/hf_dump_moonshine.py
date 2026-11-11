"""Moonshine Streaming goldens from transformers (plans/architectures-and-audio.md, F6).

    tools/.venv/bin/python -I tools/hf_dump_moonshine.py \
        testdata/models/moonshine-streaming-tiny testdata/audio testdata/moonshine-streaming-tiny

Reads the 16 kHz mono WAV clips of AUDIO and, per clip, writes into OUT from
transformers in f32 on the CPU:

- `clip{i}.samples`: the f32 PCM;
- `clip{i}.embed`: the frontend's output (CMVN, asinh compression, the
  80-sample linear, and the two causal stride-2 convolutions), [frames, 320];
- `clip{i}.enc{l}`: every encoder layer's output, [frames, 320], and
  `clip{i}.enc_out`: the encoder's output after the final norm;
- `clip{i}.adapter`: `enc_out` plus the learned position embedding (the
  decoder's `pos_emb`), which is what the decoder cross-attends to;
- `clip{i}.ids`: the greedy tokens (`generate` with `max_new_tokens=64`,
  the `decoder_start_token_id` included), `clip{i}.logits`: the logits at
  each of those positions teacher-forced on `ids[:-1]`, and `clip{i}.dec{l}`
  every decoder layer's output for those positions;
- `transcripts.json`: the text, and for the prefixes at 1, 2, 4 and 8 s
  (when the clip is that long) the tokens and text of the model run on that
  prefix, for the streaming variant's chunk-by-chunk check; and `odd`, the
  tokens and text of the first 3 s + 37 samples, a length that is not a
  whole number of 80-sample frames (the processor pads it and masks the
  partial frame).

Only the English clips are used; librispeech-4 is Spanish and Moonshine is
English-only.
"""

import json
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file
from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), path
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return (pcm.astype(np.float32) / 32768.0).astype(np.float32)


def main():
    model_dir, audio_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(model_dir)
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.float32).eval()

    clips = [(p.stem, read_wav(p)) for p in sorted(audio_dir.glob("*.wav")) if p.stem != "librispeech-4"]
    tensors, meta = {}, []
    f32 = lambda t: np.ascontiguousarray(t.detach().to(torch.float32).numpy(), dtype=np.float32)

    for i, (name, samples) in enumerate(clips):
        inp = processor(samples, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            emb, _ = model.model.encoder.embedder(inp.input_values, padding_mask=inp.attention_mask)
            enc = model.model.encoder(input_values=inp.input_values, attention_mask=inp.attention_mask, output_hidden_states=True)
            # The decoder adds the position embedding to encoder_hidden_states
            # in place; copy the encoder's output first, and store the taps
            # before that call (hidden_states[-1] is the same tensor).
            enc_out = enc.last_hidden_state.clone()
            ids = model.generate(**inp, max_new_tokens=64)[0].tolist()
            pos = model.model.decoder.pos_emb(torch.arange(enc_out.shape[1]))
            adapter = model.model.decoder.proj(enc_out + pos)
            dec = model.model.decoder(input_ids=torch.tensor([ids[:-1]]), encoder_hidden_states=enc_out.clone(), output_hidden_states=True)
            logits = model.proj_out(dec.last_hidden_state)

        tensors[f"clip{i}.samples"] = samples
        tensors[f"clip{i}.embed"] = f32(emb[0])
        for l, h in enumerate(enc.hidden_states[1:]):
            tensors[f"clip{i}.enc{l}"] = f32(h[0])
        tensors[f"clip{i}.enc_out"] = f32(enc_out[0])
        tensors[f"clip{i}.adapter"] = f32(adapter[0])
        tensors[f"clip{i}.ids"] = np.array(ids, dtype=np.float32)
        tensors[f"clip{i}.logits"] = f32(logits[0])
        for l, h in enumerate(dec.hidden_states[1:]):
            tensors[f"clip{i}.dec{l}"] = f32(h[0])

        entry = {"name": name, "samples": int(len(samples)), "ids": ids}
        entry["text"] = processor.decode(torch.tensor(ids), skip_special_tokens=True)
        prefixes = []
        for secs in (1, 2, 4, 8):
            n = secs * 16000
            if n >= len(samples):
                continue
            pin = processor(samples[:n], sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                pids = model.generate(**pin, max_new_tokens=64)[0].tolist()
            prefixes.append({"seconds": secs, "ids": pids, "text": processor.decode(torch.tensor(pids), skip_special_tokens=True)})
        entry["prefixes"] = prefixes
        n = 3 * 16000 + 37
        if n < len(samples):
            pin = processor(samples[:n], sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                pids = model.generate(**pin, max_new_tokens=64)[0].tolist()
            entry["odd"] = {"samples": n, "ids": pids, "text": processor.decode(torch.tensor(pids), skip_special_tokens=True)}
        meta.append(entry)
        print(f"{name}: {len(ids)} tokens, {len(emb[0])} frames: {entry['text']!r}")

    save_file(tensors, str(out / "ref.safetensors"))
    (out / "transcripts.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out}/ref.safetensors ({len(tensors)} tensors) and transcripts.json")


if __name__ == "__main__":
    main()
