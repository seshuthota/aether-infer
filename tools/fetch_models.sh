#!/usr/bin/env bash
# Downloads the models and data the tests and benchmarks use, and makes the
# GGUF files with llama.cpp's own tools (so both engines read the same bytes).
# Files that already exist are skipped, so it is safe to re-run.
#
#   tools/fetch_models.sh [stories15m|smollm2-135m|smollm2-360m|smollm2-instruct|qwen2.5|lfm3|decision|llama32|gguf|wikitext|all]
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

# Intern-Decision-0.8B (plans/new-architectures.md, A0): a Qwen3.5-0.8B
# fine-tune. Revision pinned 2026-11-08. The GGUFs are our own conversion
# (the community ones are checked against them, not trusted).
IDEC_REV=42457fafd13d10d0b0d9be46cb30a23caa409994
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
  imatrix) imatrix ;;
  all) stories15m; smollm2_135m; smollm2_360m; smollm2_instruct; qwen25; lfm3; gguf; wikitext ;;
  *) sed -n 2,34p "$0"; exit 1 ;;
esac
