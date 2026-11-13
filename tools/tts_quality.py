"""Intelligibility of sampled speech (Qwen3-TTS, LFM3-Audio): the reference's against the engine's.

Sampled audio cannot equal the reference's (a different random generator), so
quality is measured the way TTS papers do: transcribe each clip with an ASR
model (Whisper small, through transformers) and count errors against the
text: characters for Chinese, letters with the spaces removed for English (so
that "riverbank" and "river bank", "3" and "three" agree).

1. The reference's clips (`qwen_tts`, its own default sampling, f32 CPU):

    hostdata/venv-qwen-tts/bin/python -I tools/tts_quality.py ref MODEL_DIR OUT/ref

2. The engine's (any format), with the same texts, voices and seeds:

    tools/tts_quality.py list | while IFS=$'\\t' read -r name voice lang seed text; do
        aether speak -m MODEL_DIR -q q8_0 --voice "$voice" -l "$lang" -s "$seed" -p "$text" -o OUT/q8_0/$name.wav
    done

3. The scores (the shared tools/.venv: transformers 5):

    tools/.venv/bin/python -I tools/tts_quality.py score hostdata/whisper-small OUT/ref OUT/f32 OUT/q8_0

LFM3-Audio (plans/next-six.md, T2 H8) takes the same texts and seeds, each voice
as its gender and each language as the model card names it; its reference runs
in the shared tools/.venv (the checkpoint's remote code, f32 CPU, the card's
sampling: audio temperature 1.0, top-k 128, repetition penalty 1.1 over 4096
frames):

    tools/.venv/bin/python -I tools/tts_quality.py ref-lfm3 hostdata/lfm3-audio/hf OUT/ref
    tools/tts_quality.py list-lfm3 | while IFS=$'\\t' read -r name voice lang seed text; do
        aether speak -m LFM3-Audio-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-Audio-2B-Q8_0.gguf \\
            --voice "$voice" -l "$lang" -s "$seed" -p "$text" -o OUT/q4_k_m/$name.wav
    done
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

TEXTS = [
    ("en0", "ryan", "english", "Hello! This is a quick test of the speech engine."),
    ("en1", "serena", "english", "The quick brown fox jumps over the lazy dog near the river bank."),
    ("en2", "aiden", "english", "Please remember to bring your umbrella, because it might rain this afternoon."),
    ("en3", "dylan", "english", "Our meeting has been moved to Thursday at three o'clock in the main conference room."),
    ("en4", "eric", "english", "She sells sea shells by the sea shore, and the shells she sells are surely sea shells."),
    ("en5", "ryan", "english", "Turn left at the second traffic light, then continue straight for about two kilometers."),
    ("zh0", "vivian", "chinese", "今天天气很好，我们去公园散步吧。"),
    ("zh1", "uncle_fu", "chinese", "请在下午三点之前把报告发给我，谢谢。"),
]
SEEDS = [1, 2, 3]
# LFM3-Audio's voices are genders; its languages the model card's names.
GENDER = {"ryan": "male", "serena": "female", "aiden": "male", "dylan": "male", "eric": "male", "vivian": "female", "uncle_fu": "male"}
LFM3_LANGUAGE = {"english": "American English", "chinese": "Chinese"}


def cases():
    for name, voice, lang, text in TEXTS:
        for seed in SEEDS:
            yield f"{name}-s{seed}", voice, lang, seed, text


def ref(model_dir, out):
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    out.mkdir(parents=True, exist_ok=True)
    tts = Qwen3TTSModel.from_pretrained(str(model_dir), dtype=torch.float32, attn_implementation="eager")
    for name, voice, lang, seed, text in cases():
        torch.manual_seed(seed)
        wavs, sr = tts.generate_custom_voice(text=text, speaker=voice, language=lang)
        sf.write(out / f"{name}.wav", np.asarray(wavs[0], dtype=np.float32), sr, subtype="PCM_16")
        print(name, f"{len(wavs[0]) / sr:.2f} s", flush=True)


def ref_lfm3(model_dir, out):
    import wave

    import numpy as np
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    out.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(str(model_dir), trust_remote_code=True, dtype=torch.float32, attn_implementation="eager").eval()
    codec = proc.audio_tokenizer.float().eval()
    eos = model.config.audio_eos_code
    for name, voice, lang, seed, text in cases():
        conv = [
            {"role": "system", "content": f"Perform TTS in {LFM3_LANGUAGE[lang]} using a {GENDER[voice]} voice."},
            {"role": "user", "content": text},
            {"role": "assistant", "content": "<|audio_start|>"},
        ]
        inputs = proc.apply_chat_template(conv, continue_final_message=True, tokenize=True, return_dict=True, return_tensors="pt")
        torch.manual_seed(seed)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=1024,
                audio_temperature=1.0,
                audio_top_k=128,
                audio_repetition_penalty=1.1,
                audio_repetition_window=4096,
                return_dict_in_generate=True,
            )
            n = int(gen.audio_lengths[0])
            codes = gen.audio_codes[:1, :, :n]
            if n and bool((codes[0, :, -1] == eos).all()):
                codes = codes[:, :, :-1]
            wav = codec.decode(codes).audio_values[0].float().numpy().reshape(-1)
        with wave.open(str(out / f"{name}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes((np.clip(wav, -1, 1) * 32767).round().astype("<i2").tobytes())
        print(name, f"{len(wav) / 24000:.2f} s ({n} frames)", flush=True)


def norm(text, lang):
    text = unicodedata.normalize("NFKC", text).lower()
    if lang == "chinese":
        # Characters, punctuation dropped; Whisper may write traditional
        # forms, so a few common ones are mapped back.
        trad = str.maketrans("氣們請報給謝點後還這個說時會來為發見園", "气们请报给谢点后还这个说时会来为发见园")
        return [c for c in text.translate(trad) if re.match(r"\w", c)]
    # English is compared letter by letter with the spaces gone, so that
    # "riverbank" and "river bank" agree; Whisper writes small numbers as
    # digits, the texts as words.
    digits = {"2": "two", "3": "three", "4": "four", "5": "five"}
    words = [digits.get(w, w) for w in re.findall(r"[a-z0-9]+", text.replace("'", ""))]
    return list("".join(words))


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def score(whisper_dir, dirs):
    import wave

    import numpy as np
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    proc = WhisperProcessor.from_pretrained(whisper_dir)
    model = WhisperForConditionalGeneration.from_pretrained(whisper_dir).eval()
    langs = {"english": "en", "chinese": "zh"}
    table = {}
    for d in dirs:
        errs, total, rows = {"english": 0, "chinese": 0}, {"english": 0, "chinese": 0}, []
        for name, voice, lang, seed, text in cases():
            path = Path(d) / f"{name}.wav"
            with wave.open(str(path)) as w:
                assert w.getsampwidth() == 2 and w.getnchannels() == 1, path
                sr = w.getframerate()
                audio = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
            # 24 kHz to 16 kHz for Whisper: linear interpolation is enough for ASR.
            n = int(len(audio) * 16000 / sr)
            audio16 = np.interp(np.arange(n) * sr / 16000, np.arange(len(audio)), audio).astype(np.float32)
            feats = proc(audio16, sampling_rate=16000, return_tensors="pt").input_features
            with torch.no_grad():
                ids = model.generate(feats, language=langs[lang], task="transcribe")
            heard = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
            want, got = norm(text, lang), norm(heard, lang)
            e = distance(want, got)
            errs[lang] += e
            total[lang] += len(want)
            rows.append(dict(name=name, seconds=round(len(audio) / sr, 2), heard=heard, errors=e, units=len(want)))
        table[d] = dict(cer_en=errs["english"] / total["english"], cer_zh=errs["chinese"] / total["chinese"], clips=rows)
        print(f"{d}: English letter error rate {table[d]['cer_en']:.4f}, Chinese CER {table[d]['cer_zh']:.4f}", flush=True)
        for r in rows:
            if r["errors"]:
                print(f"    {r['name']} ({r['seconds']} s, {r['errors']} errors): {r['heard']}")
    print(json.dumps(table, ensure_ascii=False, indent=1), file=open(Path(dirs[0]).parent / "scores.json", "w"))


def main():
    mode = sys.argv[1]
    if mode == "list":
        for c in cases():
            print("\t".join(str(x) for x in c))
    elif mode == "list-lfm3":
        for name, voice, lang, seed, text in cases():
            print("\t".join(str(x) for x in (name, GENDER[voice], LFM3_LANGUAGE[lang].lower(), seed, text)))
    elif mode == "ref-lfm3":
        ref_lfm3(Path(sys.argv[2]), Path(sys.argv[3]))
    elif mode == "ref":
        ref(Path(sys.argv[2]), Path(sys.argv[3]))
    elif mode == "score":
        score(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
