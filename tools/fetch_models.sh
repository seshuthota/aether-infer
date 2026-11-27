#!/usr/bin/env bash
# Downloads the models and data the tests and benchmarks use, and makes the
# GGUF files with llama.cpp's own tools (so both engines read the same bytes).
# Files that already exist are skipped, so it is safe to re-run.
#
#   tools/fetch_models.sh [stories15m|smollm2-135m|smollm2-360m|smollm2-instruct|qwen2.5|lfm3|decision|llama32|qwen3|supra|qwen35chat|gemma3|whisper|moonshine|qwen3tts|gguf|wikitext|all]
#
# Fetch only what the phase being worked on needs: the full set is ~14 GB.
#
#   stories15m     testdata/models/stories15M/       ~60 MB  (llama2.c, Phase 2)
#   smollm2-135m   testdata/models/SmolLM2-135M/     ~270 MB (Phase 5)
#   smollm2-360m   testdata/models/SmolLM2-360M/     ~720 MB (Phase 5)
#   qwen2.5        testdata/models/Qwen2.5-0.5B-Instruct/ ~1 GB (Phase 7)
#   lfm3           testdata/models/LFM3-1.7B/ and the official GGUF
#                  quantizations in testdata/gguf/ (~4 GB); the BF16 file
#                  goes to hostdata/gguf/ (host-only, ~3.5 GB)
#   gguf           f32 GGUFs in hostdata/gguf/ (host-only, ~2.5 GB) and
#                  Q8_0 / Q4_0 / Q5_0 GGUFs in testdata/gguf/ (`llama-quantize
#                  --pure`) plus llama.cpp's usual Q4_K_M mix, for SmolLM2-135M
#                  and Qwen2.5 (Phases 6-7)
#   smollm2-instruct  SmolLM2-360M-Instruct's tokenizer in
#                  testdata/models/SmolLM2-360M-Instruct/ and its official
#                  Q8_0 GGUF in testdata/gguf/ (~390 MB): the chat template
#   decision       Intern-Decision-0.8B (plans/new-architectures.md, A0): the
#                  HF checkpoint in hostdata/Intern-Decision-0.8B/ (~1.8 GB,
#                  host-only), its tokenizer and config in
#                  testdata/models/Intern-Decision-0.8B/, and GGUFs made
#                  with llama.cpp's converter: F32 in hostdata/gguf/,
#                  Q8_0 / Q4_K_M in testdata/gguf/
#   wikitext       testdata/wikitext/wikitext-2-raw/wiki.test.raw (perplexity)
#   llama32        Llama 3.2 1B Instruct (plans/architectures-and-audio.md,
#                  part D): unsloth's ungated copy of the HF checkpoint
#                  (host-only model.safetensors, ~2.5 GB; tokenizer and
#                  config also in testdata/models/) and its Q8_0 GGUF
#                  (~1.3 GB), plus the 3B's Q8_0 GGUF (~3.4 GB; the 3B uses
#                  the same tokenizer). License: Llama 3.2 Community License.
#   qwen3          Qwen3 dense 0.6B and 1.7B (plans/architectures-and-audio.md,
#                  D5): the HF checkpoints (host-only weights, ~1.5 GB and
#                  ~3.4 GB) with tokenizer and config also in
#                  testdata/models/, and the official Q8_0 GGUFs in
#                  testdata/gguf/ (~0.7 GB and ~1.9 GB). License: Apache 2.0.
#   qwen35chat     Qwen3.5-2B (plans/architectures-and-audio.md, D6): the HF
#                  checkpoint (~4 GB, host-only) and our f32 / Q8_0 GGUFs
#                  (~8 GB host-only, ~2.4 GB in testdata/gguf/). Apache 2.0.
#   gemma3         Gemma 3 270M and 1B Instruct (plans/architectures-and-audio.md,
#                  E1): unsloth's ungated copies of the HF checkpoints
#                  (host-only weights, ~0.5 GB and ~2 GB) with tokenizer and
#                  config also in testdata/models/, and the official Q8_0
#                  GGUFs in testdata/gguf/ (~0.3 GB and ~1 GB). License: Gemma
#                  Terms of Use.
#   whisper        Whisper tiny, base and small (plans/architectures-and-audio.md,
#                  F0): the HF checkpoints (tiny ~150 MB and base ~290 MB in
#                  testdata/models/, small ~970 MB host-only) and five 16 kHz
#                  clips in testdata/audio/ (needs ffmpeg). License: MIT; the
#                  clips are public domain (jfk) and CC BY 4.0 (LibriSpeech).
#   moonshine      Moonshine Streaming tiny and small (plans/architectures-and-audio.md,
#                  F6): the HF checkpoints, MIT, English (tiny ~140 MB in
#                  testdata/models/, small ~500 MB host-only). It is not a
#                  log-mel model: the frontend is time-domain (50 Hz), then a
#                  sliding-window encoder, an adapter and a RoPE decoder.
#   qwen3tts       Qwen3-TTS-12Hz-0.6B-CustomVoice (plans/architectures-and-audio.md,
#                  G0), Apache 2.0: its config and tokenizer files in
#                  testdata/models/Qwen3-TTS-12Hz-0.6B-CustomVoice/, the whole
#                  checkpoint with the 12 Hz speech tokenizer (codec) host-only
#                  in hostdata/ (~2.5 GB)
#   supra          Supra2.5-Pro-Instruct (plans/supra.md), a 65M Qwen3,
#                  Apache 2.0: the f32 checkpoint (~270 MB, host-only), its
#                  tokenizer and config in testdata/models/, the published
#                  F16 / Q8_0 / Q4_K_M GGUFs and our re-labelled copies
#                  (`-fixed`, tools/supra_gguf.py; ~0.5 GB in all), and a
#                  llama-quantize --pure Q4_0 of the fixed F16
#   imatrix        hostdata/imatrix/ (host-only, ~1.3 GB; needs gguf and
#                  wikitext): llama-imatrix importance matrices on the second
#                  half of wiki.test.raw (perplexity scores the first chunks),
#                  and llama-quantize --imatrix output (--pure Q4_0 / Q5_0,
#                  Q4_K_M) for SmolLM2-135M and Qwen2.5 (L.2)
#
# Needs: curl, unzip; for gguf also tools/.venv (tools/requirements.txt) and a
# host build of llama.cpp (LLAMA_CPP, default ~/llama.cpp, tools in build/bin;
# LLAMA_BIN overrides that directory). Build it with -DBUILD_SHARED_LIBS=OFF if
# LD_LIBRARY_PATH may point at another llama.cpp's libraries.
set -euo pipefail
cd "$(dirname "$0")/.."

LLAMA_CPP=${LLAMA_CPP:-$HOME/llama.cpp}
LLAMA_BIN=${LLAMA_BIN:-$LLAMA_CPP/build/bin}
HF=https://huggingface.co

# fetch URL FILE: download URL to FILE unless FILE exists (via a .part file,
# so an interrupted download is not mistaken for a finished one).
fetch() {
  [ -f "$2" ] && return
  mkdir -p "$(dirname "$2")"
  echo "fetch $2"
  curl -sSfL -o "$2.part" "$1" && mv "$2.part" "$2"
}

# hf_model REPO DIR FILES...: files of a Hugging Face model repo.
hf_model() {
  local repo=$1 dir=$2; shift 2
  for f in "$@"; do fetch "$HF/$repo/resolve/main/$f" "$dir/$f"; done
}

HF_FILES=(config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt model.safetensors)

stories15m() {
  fetch "$HF/karpathy/tinyllamas/resolve/main/stories15M.bin" testdata/models/stories15M/stories15M.bin
  fetch https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin testdata/models/stories15M/tokenizer.bin
}
smollm2_135m() { hf_model HuggingFaceTB/SmolLM2-135M testdata/models/SmolLM2-135M "${HF_FILES[@]}" special_tokens_map.json; }
smollm2_360m() { hf_model HuggingFaceTB/SmolLM2-360M testdata/models/SmolLM2-360M "${HF_FILES[@]}" special_tokens_map.json; }
# SmolLM2-360M-Instruct: the base checkpoints above have no chat template.
# Revisions pinned 2026-11-08 (the GGUF's is the Android app's catalog's).
SMOL_INSTRUCT_REV=a10cc1512eabd3dde888204e902eca88bddb4951
SMOL_INSTRUCT_GGUF_REV=593b5a2e04c8f3e4ee880263f93e0bd2901ad47f
smollm2_instruct() {
  local d=testdata/models/SmolLM2-360M-Instruct
  for f in tokenizer.json tokenizer_config.json special_tokens_map.json; do
    fetch "$HF/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/$SMOL_INSTRUCT_REV/$f" "$d/$f"
  done
  fetch "$HF/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/$SMOL_INSTRUCT_GGUF_REV/smollm2-360m-instruct-q8_0.gguf" \
    testdata/gguf/smollm2-360m-instruct-q8_0.gguf
}
qwen25() { hf_model Qwen/Qwen2.5-0.5B-Instruct testdata/models/Qwen2.5-0.5B-Instruct "${HF_FILES[@]}"; }

# LFM3 (plans/lfm3.md, A0): the official GGUFs, not a local quantization.
# Revisions pinned 2026-11-03; the BF16 reference is host-only.
LFM3_REV=ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7
LFM3_GGUF_REV=bad5729bba61d076fff20d2548e62526665af215
lfm3() {
  local d=testdata/models/LFM3-1.7B g=LiquidAI/LFM3-1.7B-GGUF
  for f in config.json generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json chat_template.jinja; do
    fetch "$HF/LiquidAI/LFM3-1.7B/resolve/$LFM3_REV/$f" "$d/$f"
  done
  for f in Q4_K_M Q8_0 QAD-Q4_0; do
    fetch "$HF/$g/resolve/$LFM3_GGUF_REV/LFM3-1.7B-$f.gguf" "testdata/gguf/LFM3-1.7B-$f.gguf"
  done
  fetch "$HF/$g/resolve/$LFM3_GGUF_REV/LFM3-1.7B-BF16.gguf" hostdata/gguf/LFM3-1.7B-BF16.gguf
}

# Llama 3.2 1B Instruct (plans/architectures-and-audio.md, D1). Meta's
# checkpoints are gated; these are unsloth's ungated copies of the same
# weights. Revisions pinned 2026-11-09. The HF checkpoint is host-only (the
# reference dump and the f32 runs); the tokenizer and config go to
# testdata/models/ for the tokenizer and chat tests on the phone.
LLAMA32_REV=5a8abab4a5d6f164389b1079fb721cfab8d7126c
LLAMA32_GGUF_REV=b69aef112e9f895e6f98d7ae0949f72ff09aa401
LLAMA32_3B_GGUF_REV=e7d0997e49c9cb00d88b4c1a6a16aa894b0bbc31
llama32() {
  local d=testdata/models/Llama-3.2-1B-Instruct h=hostdata/Llama-3.2-1B-Instruct
  for f in config.json generation_config.json special_tokens_map.json tokenizer.json tokenizer_config.json chat_template.jinja; do
    fetch "$HF/unsloth/Llama-3.2-1B-Instruct/resolve/$LLAMA32_REV/$f" "$d/$f"
  done
  fetch "$HF/unsloth/Llama-3.2-1B-Instruct/resolve/$LLAMA32_REV/model.safetensors" "$h/model.safetensors"
  fetch "$HF/unsloth/Llama-3.2-1B-Instruct-GGUF/resolve/$LLAMA32_GGUF_REV/Llama-3.2-1B-Instruct-Q8_0.gguf" testdata/gguf/Llama-3.2-1B-Instruct-Q8_0.gguf
  fetch "$HF/unsloth/Llama-3.2-3B-Instruct-GGUF/resolve/$LLAMA32_3B_GGUF_REV/Llama-3.2-3B-Instruct-Q8_0.gguf" testdata/gguf/Llama-3.2-3B-Instruct-Q8_0.gguf
  # The f16 file is our own conversion (checked against the torch reference
  # in f16), so it needs the checkpoint's config and tokenizer beside the
  # weights the converter reads.
  local f16=testdata/gguf/Llama-3.2-1B-Instruct-f16.gguf
  if [ ! -f "$f16" ]; then
    echo "convert $f16"
    for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json generation_config.json; do
      [ -f "$h/$f" ] || cp "$d/$f" "$h/$f"
    done
    tools/.venv/bin/python "$LLAMA_CPP/convert_hf_to_gguf.py" "$h" --outtype f16 --outfile "$f16"
  fi
}

# Qwen3 dense (plans/architectures-and-audio.md, D5): Apache 2.0. Revisions
# pinned 2026-11-10. The 1.7B checkpoint is sharded (the loader follows
# model.safetensors.index.json). The HF weights are host-only (the reference
# dump); the tokenizer and config go to testdata/models/ for the phone tests.
QWEN3_06_REV=c1899de289a04d12100db370d81485cdf75e47ca
QWEN3_06_GGUF_REV=23749fefcc72300e3a2ad315e1317431b06b590a
QWEN3_17_REV=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
QWEN3_17_GGUF_REV=90862c4b9d2787eaed51d12237eafdfe7c5f6077
qwen3() {
  # The host directory is a complete checkpoint directory: transformers
  # loads it for the reference dump.
  local small=(config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt)
  for f in "${small[@]}"; do
    fetch "$HF/Qwen/Qwen3-0.6B/resolve/$QWEN3_06_REV/$f" "testdata/models/Qwen3-0.6B/$f"
    [ -f hostdata/Qwen3-0.6B/$f ] || cp "testdata/models/Qwen3-0.6B/$f" "hostdata/Qwen3-0.6B/$f"
  done
  fetch "$HF/Qwen/Qwen3-0.6B/resolve/$QWEN3_06_REV/model.safetensors" hostdata/Qwen3-0.6B/model.safetensors
  fetch "$HF/Qwen/Qwen3-0.6B-GGUF/resolve/$QWEN3_06_GGUF_REV/Qwen3-0.6B-Q8_0.gguf" testdata/gguf/Qwen3-0.6B-Q8_0.gguf
  # Our own f32 conversion (host-only): the GGUF path checked against the HF
  # reference with no quantization in between.
  local f32=hostdata/gguf/Qwen3-0.6B-f32.gguf
  if [ ! -f "$f32" ]; then
    echo "convert $f32"
    tools/.venv/bin/python "$LLAMA_CPP/convert_hf_to_gguf.py" hostdata/Qwen3-0.6B --outtype f32 --outfile "$f32"
  fi
  for f in "${small[@]}"; do
    fetch "$HF/Qwen/Qwen3-1.7B/resolve/$QWEN3_17_REV/$f" "testdata/models/Qwen3-1.7B/$f"
    [ -f hostdata/Qwen3-1.7B/$f ] || cp "testdata/models/Qwen3-1.7B/$f" "hostdata/Qwen3-1.7B/$f"
  done
  for f in model-00001-of-00002.safetensors model-00002-of-00002.safetensors model.safetensors.index.json; do
    fetch "$HF/Qwen/Qwen3-1.7B/resolve/$QWEN3_17_REV/$f" "hostdata/Qwen3-1.7B/$f"
  done
  fetch "$HF/Qwen/Qwen3-1.7B-GGUF/resolve/$QWEN3_17_GGUF_REV/Qwen3-1.7B-Q8_0.gguf" testdata/gguf/Qwen3-1.7B-Q8_0.gguf
}

# Supra2.5-Pro-Instruct (plans/supra.md). Revision pinned 2026-11-27. The
# published GGUFs name their pre-tokenizer `default` (llama.cpp's converter
# does not know it and now refuses it); supra_gguf.py names it `qwen35` and
# embeds the tokenizer.json, which Aether reads in place of the name.
SUPRA_REV=78901d93df038d77d4253c48bdaffe8276e38879
supra() {
  local repo="$HF/SupraLabs/Supra2.5-Pro-Instruct/resolve/$SUPRA_REV"
  for f in config.json generation_config.json tokenizer.json tokenizer_config.json chat_template.jinja; do
    fetch "$repo/$f" "testdata/models/Supra2.5-Pro-Instruct/$f"
    [ -f hostdata/Supra2.5-Pro-Instruct/$f ] || { mkdir -p hostdata/Supra2.5-Pro-Instruct; cp "testdata/models/Supra2.5-Pro-Instruct/$f" "hostdata/Supra2.5-Pro-Instruct/$f"; }
  done
  fetch "$repo/model.safetensors" hostdata/Supra2.5-Pro-Instruct/model.safetensors
  for q in F16 Q8_0 Q4_K_M; do
    fetch "$repo/Supra2.5-65M.$q.gguf" "testdata/gguf/Supra2.5-65M.$q.gguf"
    local fixed="testdata/gguf/Supra2.5-65M-fixed.$q.gguf"
    [ -f "$fixed" ] || PYTHONPATH="$LLAMA_CPP/gguf-py" tools/.venv/bin/python -I tools/supra_gguf.py \
      testdata/models/Supra2.5-Pro-Instruct/tokenizer.json "testdata/gguf/Supra2.5-65M.$q.gguf" "$fixed"
  done
  local q4=testdata/gguf/Supra2.5-65M-fixed.Q4_0.gguf
  [ -f "$q4" ] || "$LLAMA_BIN/llama-quantize" --pure testdata/gguf/Supra2.5-65M-fixed.F16.gguf "$q4" Q4_0
}

# Whisper tiny, base and small (plans/architectures-and-audio.md, F0): the
# multilingual checkpoints, MIT. Revisions pinned 2026-11-11. tiny and base
# are small enough for testdata/ (the phone tests load them); small's weights
# are host-only. The clips: whisper.cpp's jfk.wav (a public-domain speech,
# 11 s) and four LibriSpeech utterances (CC BY 4.0) from a Hugging Face test
# repository, decoded to 16 kHz mono 16-bit WAV with ffmpeg so the tools and
# the engine read the same samples.
WHISPER_TINY_REV=169d4a4341b33bc18d8881c4b69c2e104e1cc0af
WHISPER_BASE_REV=e37978b90ca9030d5170a5c07aadb050351a65bb
WHISPER_SMALL_REV=973afd24965f72e36ca33b3055d56a652f456b4d
WHISPER_CPP_REV=d2c6f05a46dacf663e357bcf0ed40f542a72825d
ASR_DUMMY_REV=8d141c84e3f84c54cd7bbaa851d24edd0f559734
# Moonshine Streaming (plans/architectures-and-audio.md, F6): MIT, English.
# Revisions pinned 2026-11-11; tiny is small enough for testdata/, small's
# weights are host-only.
MOONSHINE_TINY_REV=f8e9dfd8c562c257c151a907b7b7f2fe8ff8511a
MOONSHINE_SMALL_REV=2c036506f23a09c18df5a50057599ba6d9280999
moonshine() {
  local files=(README.md config.json generation_config.json preprocessor_config.json processor_config.json special_tokens_map.json tokenizer.json tokenizer_config.json)
  local name rev
  for name in tiny small; do
    case $name in tiny) rev=$MOONSHINE_TINY_REV ;; small) rev=$MOONSHINE_SMALL_REV ;; esac
    for f in "${files[@]}"; do fetch "$HF/moonshine-ai/moonshine-streaming-$name/resolve/$rev/$f" "testdata/models/moonshine-streaming-$name/$f"; done
    if [ $name = small ]; then
      mkdir -p hostdata/moonshine-streaming-small
      for f in "${files[@]}"; do [ -f hostdata/moonshine-streaming-small/$f ] || cp "testdata/models/moonshine-streaming-$name/$f" "hostdata/moonshine-streaming-small/$f"; done
      fetch "$HF/moonshine-ai/moonshine-streaming-$name/resolve/$rev/model.safetensors" hostdata/moonshine-streaming-small/model.safetensors
    else
      fetch "$HF/moonshine-ai/moonshine-streaming-$name/resolve/$rev/model.safetensors" "testdata/models/moonshine-streaming-$name/model.safetensors"
    fi
  done
}
QWEN3TTS_CV_REV=85e237c12c027371202489a0ec509ded67b5e4b5
qwen3tts() {
  local name=Qwen3-TTS-12Hz-0.6B-CustomVoice
  local small=(README.md config.json generation_config.json preprocessor_config.json tokenizer_config.json vocab.json merges.txt
    speech_tokenizer/config.json speech_tokenizer/configuration.json speech_tokenizer/preprocessor_config.json)
  local f
  for f in "${small[@]}"; do
    fetch "$HF/Qwen/$name/resolve/$QWEN3TTS_CV_REV/$f" "testdata/models/$name/$f"
    mkdir -p "$(dirname "hostdata/$name/$f")"
    [ -f "hostdata/$name/$f" ] || cp "testdata/models/$name/$f" "hostdata/$name/$f"
  done
  fetch "$HF/Qwen/$name/resolve/$QWEN3TTS_CV_REV/model.safetensors" "hostdata/$name/model.safetensors"
  fetch "$HF/Qwen/$name/resolve/$QWEN3TTS_CV_REV/speech_tokenizer/model.safetensors" "hostdata/$name/speech_tokenizer/model.safetensors"
}
whisper() {
  local small=(config.json generation_config.json preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt added_tokens.json special_tokens_map.json normalizer.json)
  local name rev
  for name in tiny base small; do
    case $name in tiny) rev=$WHISPER_TINY_REV ;; base) rev=$WHISPER_BASE_REV ;; small) rev=$WHISPER_SMALL_REV ;; esac
    for f in "${small[@]}"; do fetch "$HF/openai/whisper-$name/resolve/$rev/$f" "testdata/models/whisper-$name/$f"; done
    if [ $name = small ]; then
      mkdir -p hostdata/whisper-small
      for f in "${small[@]}"; do [ -f hostdata/whisper-small/$f ] || cp "testdata/models/whisper-small/$f" "hostdata/whisper-small/$f"; done
      fetch "$HF/openai/whisper-small/resolve/$rev/model.safetensors" hostdata/whisper-small/model.safetensors
    else
      fetch "$HF/openai/whisper-$name/resolve/$rev/model.safetensors" "testdata/models/whisper-$name/model.safetensors"
    fi
  done
  local a=testdata/audio
  fetch "https://raw.githubusercontent.com/ggml-org/whisper.cpp/$WHISPER_CPP_REV/samples/jfk.wav" $a/jfk.wav
  for n in 1 2 3 4; do
    if [ ! -f $a/librispeech-$n.wav ]; then
      fetch "$HF/datasets/Narsil/asr_dummy/resolve/$ASR_DUMMY_REV/$n.flac" $a/src/$n.flac
      ffmpeg -nostdin -loglevel error -y -i $a/src/$n.flac -ac 1 -ar 16000 -c:a pcm_s16le $a/librispeech-$n.wav
    fi
  done
}


# Qwen3.5 chat models (plans/architectures-and-audio.md, D6): Qwen3.5-2B, the
# text side of the vision-language checkpoint. Apache 2.0; revision pinned
# 2026-11-10. Its f32 GGUF is our own conversion (host-only), the reference
# dump's source; the Q8_0 file is llama-quantize's for the llama.cpp
# comparison.
QWEN35_2B_REV=15852e8c16360a2fea060d615a32b45270f8a8fc
qwen35chat() {
  local h=hostdata/Qwen3.5-2B t=testdata/models/Qwen3.5-2B
  local small=(config.json chat_template.jinja preprocessor_config.json video_preprocessor_config.json
    tokenizer.json tokenizer_config.json vocab.json merges.txt)
  mkdir -p "$h" "$t"
  for f in "${small[@]}"; do
    fetch "$HF/Qwen/Qwen3.5-2B/resolve/$QWEN35_2B_REV/$f" "$h/$f"
    [ -f "$t/$f" ] || cp "$h/$f" "$t/$f"
  done
  for f in model.safetensors-00001-of-00001.safetensors model.safetensors.index.json; do
    fetch "$HF/Qwen/Qwen3.5-2B/resolve/$QWEN35_2B_REV/$f" "$h/$f"
  done
  local f32=hostdata/gguf/Qwen3.5-2B-f32.gguf
  if [ ! -f "$f32" ]; then
    echo "convert $f32"
    tools/.venv/bin/python "$LLAMA_CPP/convert_hf_to_gguf.py" "$h" --outtype f32 --outfile "$f32"
  fi
  local q8=testdata/gguf/Qwen3.5-2B-q8_0.gguf
  [ -f "$q8" ] || { echo "quantize $q8"; "$LLAMA_BIN/llama-quantize" "$f32" "$q8" Q8_0; }
}

# Intern-Decision-0.8B (plans/new-architectures.md, A0): a Qwen3.5-0.8B
# fine-tune. Revision pinned 2026-11-08. The GGUFs are our own conversion
# (the community ones are checked against them, not trusted).
IDEC_REV=42457fafd13d10d0b0d9be46cb30a23caa409994
# Gemma 3 270M and 1B Instruct (plans/architectures-and-audio.md, E1).
# Google's checkpoints are gated; unsloth's copies are ungated and hold the
# same weights. Revisions pinned 2026-11-10.
GEMMA3_270_REV=23cf460f6bb16954176b3ddcc8d4f250501458a9
GEMMA3_270_GGUF_REV=c90975dbd40c0c7b275fefaae758c3415c906238
GEMMA3_1B_REV=5b11413a10db4e486ef16a20101fd028f8f2499c
GEMMA3_1B_GGUF_REV=f0b45be0aac41bd6a100a4b5734cad5f67255bfb
gemma3() {
  # The host directory is a complete checkpoint directory: transformers
  # loads it for the reference dump.
  local small=(added_tokens.json chat_template.jinja config.json generation_config.json special_tokens_map.json tokenizer.json tokenizer.model tokenizer_config.json)
  for f in "${small[@]}"; do
    fetch "$HF/unsloth/gemma-3-270m-it/resolve/$GEMMA3_270_REV/$f" "testdata/models/Gemma-3-270M-it/$f"
    [ -f hostdata/Gemma-3-270M-it/$f ] || { mkdir -p hostdata/Gemma-3-270M-it; cp "testdata/models/Gemma-3-270M-it/$f" "hostdata/Gemma-3-270M-it/$f"; }
  done
  fetch "$HF/unsloth/gemma-3-270m-it/resolve/$GEMMA3_270_REV/model.safetensors" hostdata/Gemma-3-270M-it/model.safetensors
  fetch "$HF/unsloth/gemma-3-270m-it-GGUF/resolve/$GEMMA3_270_GGUF_REV/gemma-3-270m-it-Q8_0.gguf" testdata/gguf/Gemma-3-270M-it-Q8_0.gguf
  local f32=hostdata/gguf/Gemma-3-270M-it-f32.gguf
  if [ ! -f "$f32" ]; then
    echo "convert $f32"
    tools/.venv/bin/python "$LLAMA_CPP/convert_hf_to_gguf.py" hostdata/Gemma-3-270M-it --outtype f32 --outfile "$f32"
  fi
  for f in "${small[@]}"; do
    fetch "$HF/unsloth/gemma-3-1b-it/resolve/$GEMMA3_1B_REV/$f" "testdata/models/Gemma-3-1B-it/$f"
    [ -f hostdata/Gemma-3-1B-it/$f ] || { mkdir -p hostdata/Gemma-3-1B-it; cp "testdata/models/Gemma-3-1B-it/$f" "hostdata/Gemma-3-1B-it/$f"; }
  done
  fetch "$HF/unsloth/gemma-3-1b-it/resolve/$GEMMA3_1B_REV/model.safetensors" hostdata/Gemma-3-1B-it/model.safetensors
  fetch "$HF/unsloth/gemma-3-1b-it-GGUF/resolve/$GEMMA3_1B_GGUF_REV/gemma-3-1b-it-Q8_0.gguf" testdata/gguf/Gemma-3-1B-it-Q8_0.gguf
  local f32b=hostdata/gguf/Gemma-3-1B-it-f32.gguf
  if [ ! -f "$f32b" ]; then
    echo "convert $f32b"
    tools/.venv/bin/python "$LLAMA_CPP/convert_hf_to_gguf.py" hostdata/Gemma-3-1B-it --outtype f32 --outfile "$f32b"
  fi
}

decision() {
  local h=hostdata/Intern-Decision-0.8B t=testdata/models/Intern-Decision-0.8B r=internlm/Intern-Decision-0.8B
  local small=(config.json added_tokens.json chat_template.jinja special_tokens_map.json tokenizer.json tokenizer_config.json
    vocab.json merges.txt preprocessor_config.json video_preprocessor_config.json inference.py LICENSE LICENSE-QWEN)
  for f in "${small[@]}" model.safetensors.index.json model-language-0001-save_rank0.safetensors \
    model-projector-0001-save_rank0.safetensors model-vision-0001-save_rank0.safetensors; do
    fetch "$HF/$r/resolve/$IDEC_REV/$f" "$h/$f"
  done
  for f in "${small[@]}"; do [ -f "$t/$f" ] || { mkdir -p "$t"; cp "$h/$f" "$t/$f"; }; done
  local f32=hostdata/gguf/Intern-Decision-0.8B-f32.gguf
  mkdir -p hostdata/gguf testdata/gguf
  if [ ! -f "$f32" ]; then
    echo "convert $f32"
    tools/.venv/bin/python "$LLAMA_CPP/convert_hf_to_gguf.py" "$h" --outtype f32 --outfile "$f32"
  fi
  # The vision encoder (Part C): F16 for use, F32 (host-only) for the checks.
  local mm=testdata/gguf/mmproj-Intern-Decision-0.8B-f16.gguf mm32=hostdata/gguf/mmproj-Intern-Decision-0.8B-f32.gguf
  if [ ! -f "$mm" ]; then
    echo "convert $mm"
    tools/.venv/bin/python "$LLAMA_CPP/convert_hf_to_gguf.py" "$h" --mmproj --outtype f16 --outfile "$mm"
  fi
  if [ ! -f "$mm32" ]; then
    echo "convert $mm32"
    tools/.venv/bin/python "$LLAMA_CPP/convert_hf_to_gguf.py" "$h" --mmproj --outtype f32 --outfile "$mm32"
  fi
  for q in Q8_0 Q4_K_M; do
    local out=testdata/gguf/Intern-Decision-0.8B-${q,,}.gguf
    [ -f "$out" ] || { echo "quantize $out"; "$LLAMA_BIN/llama-quantize" "$f32" "$out" "$q"; }
  done
}

# gguf_of HF_DIR NAME: NAME-f32.gguf (host-only), NAME-{q8_0,q4_0,q5_0}.gguf
# and NAME-q4_k_m.gguf.
gguf_of() {
  local src=$1 name=$2 f32=hostdata/gguf/$2-f32.gguf
  mkdir -p hostdata/gguf testdata/gguf
  if [ ! -f "$f32" ]; then
    echo "convert $f32"
    tools/.venv/bin/python "$LLAMA_CPP/convert_hf_to_gguf.py" "$src" --outtype f32 --outfile "$f32"
  fi
  for q in q8_0 q4_0 q5_0; do
    local out=testdata/gguf/$name-$q.gguf
    [ -f "$out" ] && continue
    echo "quantize $out"
    # --pure: every matrix in this format, the embedding included (no
    # mixed K-quant choices), which is what our in-memory -q does too.
    "$LLAMA_BIN/llama-quantize" --pure "$f32" "$out" "${q^^}"
  done
  # The mix llama.cpp picks per matrix (on these models mostly Q5_0, with
  # Q4_K / Q6_K where rows are a multiple of 256).
  local out=testdata/gguf/$name-q4_k_m.gguf
  [ -f "$out" ] || { echo "quantize $out"; "$LLAMA_BIN/llama-quantize" "$f32" "$out" Q4_K_M; }
}
gguf() {
  smollm2_135m; qwen25
  gguf_of testdata/models/SmolLM2-135M smollm2-135m
  gguf_of testdata/models/Qwen2.5-0.5B-Instruct qwen2.5-0.5b
  # 16-bit files for the loader's f16 / bf16 path (host-only; the f16 one is
  # checked against `tools/hf_dump.py … testdata/qwen2.5-0.5b-f16 f16`).
  for t in bf16 f16; do
    local out=hostdata/gguf/qwen2.5-0.5b-$t.gguf
    [ -f "$out" ] || tools/.venv/bin/python "$LLAMA_CPP/convert_hf_to_gguf.py" testdata/models/Qwen2.5-0.5B-Instruct --outtype $t --outfile "$out"
  done
}

wikitext() {
  local out=testdata/wikitext/wikitext-2-raw/wiki.test.raw
  [ -f "$out" ] && return
  # The same archive llama.cpp's scripts/get-wikitext-2.sh uses.
  fetch "$HF/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip" testdata/wikitext/wikitext-2-raw-v1.zip
  unzip -q -o testdata/wikitext/wikitext-2-raw-v1.zip -d testdata/wikitext
  rm testdata/wikitext/wikitext-2-raw-v1.zip
}

# imatrix_of NAME: NAME.imatrix.gguf (100 chunks of 512),
# NAME-10.imatrix.gguf (10 chunks, for the collection test) and
# NAME-{q4_0,q5_0,q4_k_m}-im.gguf.
imatrix_of() {
  local m=$1 d=hostdata/imatrix f32=hostdata/gguf/$1-f32.gguf
  mkdir -p $d
  if [ ! -f $d/calib.txt ]; then
    local w=testdata/wikitext/wikitext-2-raw/wiki.test.raw
    tail -n +$(( $(wc -l < $w) / 2 )) $w > $d/calib.txt
  fi
  for n in 100 10; do
    local out=$d/$m.imatrix.gguf
    [ $n = 10 ] && out=$d/$m-10.imatrix.gguf
    [ -f $out ] || { echo "imatrix $out"; "$LLAMA_BIN/llama-imatrix" -m $f32 -f $d/calib.txt -o $out --chunks $n -c 512 > $out.log 2>&1; }
  done
  for q in q4_0 q5_0; do
    local out=$d/$m-$q-im.gguf
    [ -f $out ] || { echo "quantize $out"; "$LLAMA_BIN/llama-quantize" --pure --imatrix $d/$m.imatrix.gguf $f32 $out "${q^^}" > $out.log 2>&1; }
  done
  local out=$d/$m-q4_k_m-im.gguf
  [ -f $out ] || { echo "quantize $out"; "$LLAMA_BIN/llama-quantize" --imatrix $d/$m.imatrix.gguf $f32 $out Q4_K_M > $out.log 2>&1; }
}
imatrix() {
  imatrix_of smollm2-135m
  imatrix_of qwen2.5-0.5b
}

case "${1:-all}" in
  stories15m) stories15m ;;
  smollm2-135m) smollm2_135m ;;
  smollm2-360m) smollm2_360m ;;
  smollm2-instruct) smollm2_instruct ;;
  qwen2.5) qwen25 ;;
  lfm3) lfm3 ;;
  decision) decision ;;
  gguf) gguf ;;
  wikitext) wikitext ;;
  llama32) llama32 ;;
  qwen3) qwen3 ;;
  supra) supra ;;
  qwen35chat) qwen35chat ;;
  gemma3) gemma3 ;;
  whisper) whisper ;;
  moonshine) moonshine ;;
  qwen3tts) qwen3tts ;;
  imatrix) imatrix ;;
  all) stories15m; smollm2_135m; smollm2_360m; smollm2_instruct; qwen25; lfm3; gguf; wikitext ;;
  *) sed -n 2,34p "$0"; exit 1 ;;
esac
