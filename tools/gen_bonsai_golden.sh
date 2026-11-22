#!/usr/bin/env bash
# Bonsai 1.7B Q1_0's greedy continuation, recorded from llama.cpp
# (d02b4c0d6): llama-completion generates the text, llama-tokenize gives the
# prompt's and the continuation's token ids. The test
# `model::gguf::tests::bonsai_q1_0_matches_llama` reads this file.
#
#   tools/gen_bonsai_golden.sh [MODEL] [OUT] [TOKENS]
set -euo pipefail
cd "$(dirname "$0")/.."

llama=${LLAMA_BIN:-$HOME/llama.cpp/build/bin}
model=${1:-hostdata/bonsai/Bonsai-1.7B-Q1_0.gguf}
out=${2:-testdata/bonsai/q1_0_1.7b_greedy.txt}
n=${3:-16}
prompt="The capital of France is"
completion=$("$llama/llama-completion" -m "$model" -p "$prompt" -n "$n" --temp 0 --no-conversation 2>/dev/null |
    sed -n "/^$prompt/,\$p" | sed "s/^$prompt//")
[ -n "$completion" ] || { echo "no completion from llama-completion" >&2; exit 1; }

ids() { "$llama/llama-tokenize" -m "$model" -p "$1" --ids 2>/dev/null | tr -d '[]' | tr -s ',' ' ' | sed 's/^ *//;s/ *$//'; }
prompt_ids=$(ids "$prompt")
all_ids=$(ids "$prompt$completion")
completion_ids=$(printf '%s\n' "$all_ids" | awk -v n="$(printf '%s\n' "$prompt_ids" | wc -w)" '{for (i = n + 1; i <= NF; i++) printf "%s%s", (i > n + 1 ? " " : ""), $i}')

mkdir -p "$(dirname "$out")"
{
    echo "prompt=$prompt"
    echo "prompt_ids=$prompt_ids"
    echo "completion_ids=$completion_ids"
    echo "completion=$completion"
} >"$out"
echo "$out"
