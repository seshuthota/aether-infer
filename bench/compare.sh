#!/usr/bin/env bash
# Runs llama-bench and aether bench on the same GGUF files, by the method of
# docs/benchmarks.md: two rounds in opposite engine order, -r repetitions
# each, a cool-down before every run, JSON kept, then one Markdown table
# (bench/compare.py).
#
#   LLAMA_BENCH=~/llama.cpp/build/bin/llama-bench AETHER=target/release/aether \
#     bench/compare.sh results/compare-$(date +%F) model-a.gguf model-b.gguf
#
# On a phone, give the commands as adb runs them and the models as paths on
# the phone (the binaries and files pushed there first):
#
#   LLAMA_BENCH="adb shell LD_LIBRARY_PATH=/data/local/tmp/llama /data/local/tmp/llama/llama-bench" \
#   AETHER="adb shell /data/local/tmp/aether/aether" \
#   TEMP_CMD="adb shell 'cat /sys/class/thermal/thermal_zone*/temp'" \
#   ARGS="-p 64,256,512 -n 128 -d 0,512,2048 -t 6" LLAMA_ARGS="-C 0xfc" AETHER_ARGS="-C 0xfc" \
#     bench/compare.sh results/compare-iqoo13 /data/local/tmp/qwen2.5-0.5b-q4_0.gguf
#
# Settings (environment):
#   LLAMA_BENCH   the llama-bench command (required)
#   AETHER        the aether command (required; "aether bench" is run)
#   ARGS          flags for both engines (default: -p 64,256,512 -n 128 -d 0,512 -r 5)
#   LLAMA_ARGS    flags for llama-bench only (its backend: -ngl, -dev, its --cpu-mask)
#   AETHER_ARGS   flags for aether bench only (-ngl, -dev, -C)
#   TEMP_CMD      prints temperatures in millidegrees, one per line; run
#                 with eval, so quote a glob meant for the phone
#                 (default: this machine's /sys/class/thermal zones)
#   COOL_C        wait until the hottest zone is below this (default 40)
#   ROUNDS        rounds, each in the opposite order to the one before (default 2)
#
# Writes OUT/round<N>-<engine>-<model>.json, OUT/conditions.txt and
# OUT/table.md.
set -euo pipefail

if [[ $# -lt 2 ]]; then
  sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'
  exit 2
fi
: "${LLAMA_BENCH:?set LLAMA_BENCH to the llama-bench command}"
: "${AETHER:?set AETHER to the aether command}"
out=$1
shift
ARGS=${ARGS:--p 64,256,512 -n 128 -d 0,512 -r 5}
LLAMA_ARGS=${LLAMA_ARGS:-}
AETHER_ARGS=${AETHER_ARGS:-}
TEMP_CMD=${TEMP_CMD:-cat /sys/class/thermal/thermal_zone*/temp}
COOL_C=${COOL_C:-40}
ROUNDS=${ROUNDS:-2}
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"

hottest() {
  # The hottest zone in degrees; zones that do not answer are skipped.
  eval "$TEMP_CMD" 2>/dev/null | awk '$1 ~ /^-?[0-9]+$/ && $1 > m { m = $1 } END { printf "%d", m / 1000 }'
}

cool() {
  local t
  t=$(hottest)
  while ((t >= COOL_C)); do
    echo "  cooling: ${t} °C, waiting for < ${COOL_C} °C" >&2
    sleep 15
    t=$(hottest)
  done
  echo "$t"
}

{
  echo "date: $(date -u +%FT%TZ)"
  echo "host: $(uname -a)"
  echo "llama-bench: $LLAMA_BENCH $LLAMA_ARGS"
  echo "aether: $AETHER bench $AETHER_ARGS"
  echo "args: $ARGS"
  echo "rounds: $ROUNDS, cooled below $COOL_C °C before each run"
  for m in "$@"; do echo "model: $m"; done
} >"$out/conditions.txt"

files=()
for ((round = 1; round <= ROUNDS; round++)); do
  if ((round % 2)); then order=(llama.cpp aether); else order=(aether llama.cpp); fi
  for model in "$@"; do
    name=$(basename "$model" .gguf)
    for engine in "${order[@]}"; do
      t=$(cool)
      f="$out/round$round-$engine-$name.json"
      echo "round $round, $engine, $name (start ${t} °C)" | tee -a "$out/conditions.txt" >&2
      # The commands are words on purpose (an adb prefix splits into words).
      # shellcheck disable=SC2086
      if [[ $engine == llama.cpp ]]; then
        $LLAMA_BENCH -m "$model" $ARGS $LLAMA_ARGS -o json >"$f"
      else
        $AETHER bench -m "$model" $ARGS $AETHER_ARGS -o json >"$f"
      fi
      echo "  end ${t} -> $(hottest) °C" >>"$out/conditions.txt"
      files+=("$engine:$f")
    done
  done
done

python3 "$here/compare.py" "${files[@]}" | tee "$out/table.md"
