#!/bin/sh
# Greedy text with repetition / frequency / presence penalties from
# llama.cpp's llama-completion (which counts the prompt's tokens too, as
# Session::generate does), for crates/aether/src/api.rs to match.
#
#   tools/penalty_text_golden.sh LLAMA_BIN_DIR
#
# Writes testdata/sampler/penalty_text_*.txt: line 1 the settings
# (last_n repeat frequency presence), then the 24 generated tokens' text.
set -eu
bin=$1
model=testdata/gguf/smollm2-135m-q8_0.gguf
prompt="The cat sat on the mat. The cat sat on the"
run() {
    out=testdata/sampler/penalty_text_$1.txt
    printf '%s %s %s %s\n' "$2" "$3" "$4" "$5" > "$out"
    "$bin/llama-completion" -m "$model" -p "$prompt" -n 24 --temp 0 --repeat-last-n "$2" --repeat-penalty "$3" \
        --frequency-penalty "$4" --presence-penalty "$5" -no-cnv --no-warmup -t 4 --no-display-prompt 2>/dev/null >> "$out"
}
run repeat 64 1.5 0 0
run freq 32 1.0 0.5 0.3
run all 16 1.2 0.2 0.4
