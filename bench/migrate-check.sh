#!/usr/bin/env bash
# The migration check of docs/llama-cpp-migration.md: the llama.cpp command
# lines of that table and their aether forms, run on the same GGUF, compared.
#
#   LLAMA=~/llama.cpp/build/bin AETHER=target/release/aether \
#     bench/migrate-check.sh model-q4_0.gguf [model-f32.gguf] [wiki.test.raw]
#
#   1. run:        llama-completion -no-cnv --temp 0 and aether run --temp 0
#                  on a few prompts: the generated text, equal or where it
#                  first differs (a near-tie can go either way between two
#                  engines; reported, not a failure).
#   2. perplexity: llama-perplexity and aether perplexity, -c 512 --chunks 8:
#                  both estimates printed (they agree to about 0.1 %, not
#                  exactly: the two engines' arithmetic differs).
#   3. quantize:   with an f32 GGUF, llama-quantize and aether quantize --pure
#                  Q4_0 and Q4_K_M: the files must be equal, byte for byte.
#   4. bench:      llama-bench and aether bench, -p 64 -n 16 -r 2: the same
#                  rows, through bench/compare.py.
#
# Settings: LLAMA (the directory of llama.cpp's binaries), AETHER (the aether
# binary), THREADS (default 4), N (tokens per prompt, default 32).
# Exits non-zero if a quantized file differs.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'
  exit 2
fi
: "${LLAMA:?set LLAMA to the directory of the llama.cpp binaries}"
: "${AETHER:?set AETHER to the aether binary}"
model=$1
f32=${2:-}
text=${3:-}
THREADS=${THREADS:-4}
N=${N:-32}
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
fails=0
diverged=0

echo "== run: greedy text, $N tokens, $(basename "$model")"
prompts=("The capital of France is" "Once upon a time" "def fibonacci(n):" "The three primary colors are")
for p in "${prompts[@]}"; do
  "$LLAMA/llama-completion" -m "$model" -p "$p" -n "$N" --temp 0 -t "$THREADS" -no-cnv </dev/null 2>/dev/null >"$tmp/llama.txt" || true
  "$AETHER" run -m "$model" -p "$p" -n "$N" --temp 0 -t "$THREADS" 2>/dev/null >"$tmp/aether.txt"
  # llama.cpp may end with "[end of text]" or blank lines; compare the text.
  norm() { sed 's/ *\[end of text\]$//' "$1" | sed -e :a -e '/^\n*$/{$d;N;ba' -e '}'; }
  l=$(norm "$tmp/llama.txt")
  a=$(norm "$tmp/aether.txt")
  if [[ $l == "$a" ]]; then
    echo "  same:     $p"
  else
    # Where the texts part: two engines' arithmetic differs in the last
    # bits, so greedy decoding can take the other branch at a near-tie.
    k=0
    while [[ ${l:k:1} == "${a:k:1}" ]]; do k=$((k + 1)); done
    echo "  diverges: $p (the first $k of ${#l} characters equal)"
    echo "    llama.cpp: ...${l:k:60}"
    echo "    aether:    ...${a:k:60}"
    diverged=$((diverged + 1))
  fi
done

if [[ -n $text ]]; then
  echo "== perplexity: -c 512 --chunks 8"
  l=$("$LLAMA/llama-perplexity" -m "$model" -f "$text" -c 512 --chunks 8 -t "$THREADS" 2>&1 | grep -o 'Final estimate.*' || true)
  a=$("$AETHER" perplexity -m "$model" -f "$text" -c 512 --chunks 8 -t "$THREADS" 2>/dev/null | grep -o 'Final estimate.*')
  echo "  llama.cpp: $l"
  echo "  aether:    $a"
fi

if [[ -n $f32 ]]; then
  echo "== quantize: $(basename "$f32")"
  for spec in "--pure Q4_0" "Q4_K_M" "Q8_0"; do
    type=${spec##* }
    flags=${spec% "$type"}
    [[ $flags == "$spec" ]] && flags=
    # shellcheck disable=SC2086
    "$LLAMA/llama-quantize" $flags "$f32" "$tmp/l.gguf" "$type" >/dev/null 2>&1
    # shellcheck disable=SC2086
    "$AETHER" quantize $flags "$f32" "$tmp/a.gguf" "$type" >/dev/null 2>&1
    if cmp -s "$tmp/l.gguf" "$tmp/a.gguf"; then
      echo "  byte-equal: $spec"
    else
      echo "  DIFFER:     $spec"
      fails=$((fails + 1))
    fi
  done
fi

echo "== bench: -p 64 -n 16 -r 2 -t $THREADS"
"$LLAMA/llama-bench" -m "$model" -p 64 -n 16 -r 2 -t "$THREADS" -o json >"$tmp/l.json" 2>/dev/null
"$AETHER" bench -m "$model" -p 64 -n 16 -r 2 -t "$THREADS" -o json >"$tmp/a.json" 2>/dev/null
python3 "$here/compare.py" "llama.cpp:$tmp/l.json" "aether:$tmp/a.json" | sed 's/^/  /'

echo "greedy texts: $((${#prompts[@]} - diverged)) of ${#prompts[@]} equal"
if ((fails)); then
  echo "$fails quantized file(s) differ"
  exit 1
fi
