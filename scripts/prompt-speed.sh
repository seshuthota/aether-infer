#!/usr/bin/env bash
# Section 6 of plans/prompt-speed.md in one script: Gemma 4 E2B Q4_0 prompt
# and decode speed for Aether's CPU, GPU, GPU prompt + CPU decode and DSP,
# llama.cpp's CPU and LiteRT-LM's CPU and GPU, in one result file with every
# run's conditions.
#
#   scripts/prompt-speed.sh OUT.txt [MODEL.gguf]
#
# MODEL is the path on the phone (default the Q4_0 Gemma 4 in
# /data/local/tmp/aether/gemma4). LiteRT-LM's own model and its p128.txt …
# p2048.txt prompts are expected in $LITERT (/data/local/tmp/litert), with
# $LITERT/litert_lm_main; Aether is built here (vulkan,hexagon) and pushed,
# llama.cpp's llama-bench is expected in $REMOTE. Each run starts below
# COOL_C (45 °C) on the hottest CPU zone; temperatures, battery and the
# lowest clock caps seen are written around it.
#
# SKIP_BUILD=1 reuses the aether binary already on the phone. PROMPTS,
# GEN and REPS are the bench lists, with CORES as the core list and MASK
# the matching taskset mask for the other engines. The screen is kept awake
# (a key event every minute) and the stay-on setting put back afterwards.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:?output file}; mkdir -p "$(dirname "$OUT")"
REMOTE=/data/local/tmp/aether
LITERT=${LITERT:-/data/local/tmp/litert}
MODEL=${2:-$REMOTE/gemma4/gemma-4-E2B-it-Q4_0.gguf}
COOL_C=${COOL_C:-45}
PROMPTS=${PROMPTS:-128,512,1024,2048}
GEN=${GEN:-64}
REPS=${REPS:-3}
CORES=${CORES:-2-7}
MASK=${MASK:-fc}
BIN=$REMOTE/aether-prompt-speed

# One phone: the lock covers every adb call here (a bare `adb` with several
# devices needs ANDROID_SERIAL, as the other scripts do).
exec 9>/tmp/aether-phone.lock; flock 9
STAYON=$(adb shell settings get global stay_on_while_plugged_in | tr -d '\r')

# The plan's cooling sensor (section 3: thermal_zone0); the CPU zones are
# hotter and spikier, logged with the clock caps only.
temp() { adb shell cat /sys/class/thermal/thermal_zone0/temp | tr -d '\r'; }
hot() {
  adb shell 'for z in /sys/class/thermal/thermal_zone*; do case $(cat $z/type 2>/dev/null) in cpu*) cat $z/temp 2>/dev/null;; esac; done' | tr -d '\r' | sort -n | tail -1
}
wait_cool() {
  while [ "$(temp)" -ge $((COOL_C * 1000)) ]; do sleep 20; done
}
conditions() {
  echo "# $(date -Iseconds), commit $(git rev-parse --short HEAD)$(git diff-index --quiet HEAD -- || echo '+uncommitted'), start $(temp) m°C (zone0), hottest CPU $(hot) m°C, screen $(adb shell dumpsys power | sed -n 's/.*mWakefulness=\([A-Za-z]*\).*/\1/p' | head -1)"
  adb shell dumpsys battery | grep -E 'AC powered|USB powered|Wireless powered|status:|level:' | sed 's/^ */# /' | tr -d '\r'
}
CAPS=$REMOTE/prompt-speed-caps.txt
start_caps() {
  local f=/sys/devices/system/cpu/cpu
  adb shell "rm -f $CAPS $CAPS.stop; setsid sh -c 'while [ ! -e $CAPS.stop ]; do echo \$(cat ${f}2/cpufreq/scaling_max_freq ${f}6/cpufreq/scaling_max_freq) >> $CAPS; sleep 0.5; done' </dev/null >/dev/null 2>&1 &"
}
caps_seen() {
  local low end h
  low=$(adb shell "touch $CAPS.stop; sleep 0.6; n=\$(wc -l < $CAPS 2>/dev/null); if [ \"\${n:-0}\" -eq 0 ]; then echo unavailable; else sort -n -k1,1 $CAPS | head -1 | cut -d' ' -f1; sort -n -k2,2 $CAPS | head -1 | cut -d' ' -f2; fi" | tr -d '\r')
  if [ "$(echo "$low" | head -1)" = unavailable ]; then echo "# clock caps: unavailable (the sampler failed)"; return; fi
  end=$(temp)
  h=$(hot)
  echo "$low" | tr '\n' ' ' | awk -v end="$end" -v hot="$h" '{printf "# lowest clock caps: perf %d MHz, prime %d MHz; end %s m°C (zone0), hottest CPU %s m°C\n", $1 / 1000, $2 / 1000, end, hot}'
}
run() { # label, command...
  local label=$1; shift
  wait_cool
  adb shell input keyevent KEYCODE_WAKEUP
  start_caps
  {
    echo "## $label"
    conditions
    "$@" 2>&1 | tr -d '\r' || echo "# $label failed"
    caps_seen
    echo
  } | tee -a "$OUT"
}

if [ -z "${SKIP_BUILD:-}" ]; then
  cargo build -q --release --target aarch64-linux-android --features "vulkan hexagon" -p aether-cli
  adb push target/aarch64-linux-android/release/aether "$BIN" >/dev/null
fi

{
  echo "# prompt-speed $(date -Iseconds): Gemma 4 E2B Q4_0 prompt and decode speed, $(adb shell getprop ro.product.model | tr -d '\r')"
  echo "# model $MODEL; aether $(git rev-parse --short HEAD)$(git diff-index --quiet HEAD -- || echo '+uncommitted'); prompts $PROMPTS; decode $GEN tokens; $REPS repetitions"
  echo "# aether cores $CORES; llama-bench and LiteRT taskset $MASK (6 threads)"
} > "$OUT"

# Keep the screen on: screen-off lowers the vendor's clock caps.
adb shell svc power stayon true
( while :; do sleep 60; adb shell taskset 1 input keyevent KEYCODE_SHIFT_LEFT >/dev/null 2>&1; done ) >/dev/null 2>&1 &
KEEPALIVE=$!
restore_stayon() {
  if [ "$STAYON" = null ]; then adb shell settings delete global stay_on_while_plugged_in >/dev/null 2>&1 || true
  else adb shell settings put global stay_on_while_plugged_in "$STAYON" >/dev/null 2>&1 || true; fi
}
trap 'kill $KEEPALIVE 2>/dev/null; restore_stayon' EXIT

aether() { adb shell "cd $REMOTE && ./aether-prompt-speed bench -m $MODEL $1 -p $PROMPTS -n $GEN -r $REPS"; }
llama() { adb shell "cd $REMOTE && taskset $MASK ./llama-bench -m $MODEL -t 6 -p $PROMPTS -n $GEN -r $REPS"; }
litert() { # backend, prompt file
  adb shell "cd $LITERT && LD_LIBRARY_PATH=. toybox time -v taskset $MASK ./litert_lm_main --backend=$1 --model_path=model.litertlm --benchmark --input_prompt_file=$2 --benchmark_decode_tokens=$GEN --max_num_tokens=4096 --async=false --num_cpu_threads=6 --cache_dir=$LITERT/cache 2>&1" |
    grep -E 'Init Total|Time to first|Prefill Turn|Prefill Speed|Decode Turn|Decode Speed|Max RSS|rror|ailed' || true
}

# One short run first: the vendor's caps sit low after an idle spell, and the
# first timed run would otherwise measure them ramping up.
run "aether CPU warm-up (not timed)" adb shell "cd $REMOTE && ./aether-prompt-speed bench -m $MODEL -dev cpu --cores $CORES -p 128 -n 0 -r 1" || true

run "aether CPU Q4_0" aether "-dev cpu --cores $CORES"
run "aether DSP Q4_0" aether "-dev dsp --cores $CORES"
run "aether GPU Q4_0" aether "-dev gpu --cores $CORES"
run "aether GPU prompt + CPU decode Q4_0" aether "-dev gpu --cpu-decode --cores $CORES"
run "llama.cpp CPU Q4_0" llama

for b in cpu gpu; do
  for n in ${PROMPTS//,/ }; do
    run "LiteRT-LM $b p$n" litert "$b" "p$n.txt"
  done
done
