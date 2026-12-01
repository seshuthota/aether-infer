#!/bin/bash
# D6: the duplex bench on the phone (plans/lfm3-duplex.md). Pushes the CLI,
# the quantized model, its mmproj, the sidecar and the ear head, runs
# `aether duplex --bench` with the screen held on, and prints the thermal
# zone and battery before and after.
#
#   scripts/duplex-phone.sh [DEPTHS] [STEPS]
#
# The results go next to the bench's JSON: ../Aether/results/lfm3-duplex/.
set -euo pipefail
cd "$(dirname "$0")/.."

TARGET=aarch64-linux-android
DEPTHS=${1:-0,2000,6000}
STEPS=${2:-100}
EXTRA=${EXTRA:-}          # e.g. EXTRA="-t 8"
CLIP=${CLIP:-testdata/lfm3-duplex/clips/q1.wav}   # end to end after the bench
GGUF=${GGUF:-hostdata/lfm3-duplex/gguf/LFM3-Duplex-2B-Q4_K_M.gguf}
MMPROJ=${MMPROJ:-hostdata/lfm3-duplex/gguf/mmproj-LFM3-Duplex-F32.gguf}
SIDECAR_DIR=${SIDECAR_DIR:-hostdata/lfm3-duplex/gguf}
REMOTE=/data/local/tmp/aether/duplex
OUT=../Aether/results/lfm3-duplex
STAMP=$(date +%Y-%m-%d-%H%M)

adb get-state >/dev/null || { echo "duplex-phone: no phone (adb get-state)" >&2; exit 1; }

cargo build --release --target "$TARGET" -p aether-cli
adb shell "mkdir -p $REMOTE"
adb push "target/$TARGET/release/aether" "$REMOTE/aether" >/dev/null
for f in "$GGUF" "$MMPROJ" "$SIDECAR_DIR/duplex.json" "$SIDECAR_DIR/earhead.safetensors" "$CLIP"; do
  adb push --sync "$f" "$REMOTE/$(basename "$f")" >/dev/null
done

# The screen on: with it off the vendor lowers the clock caps.
adb shell input keyevent KEYCODE_WAKEUP
( while :; do sleep 60; adb shell taskset 8 input keyevent KEYCODE_SHIFT_LEFT >/dev/null 2>&1; done ) >/dev/null 2>&1 &
KEEP=$!
trap 'kill $KEEP 2>/dev/null' EXIT

# The CPU's zone and the battery's, from the kernel's own zone names.
zone() {
  adb shell 'for z in /sys/class/thermal/thermal_zone*; do t=$(cat $z/type 2>/dev/null); case "$t" in cpu-0-4-0|battery) echo -n "$t $(cat $z/temp 2>/dev/null) "; esac; done' | tr -d '\r'
}
caps() { adb shell 'for c in 7 6 0; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_max_freq; done' | tr '\n' ' ' | tr -d '\r'; }
battery() { adb shell dumpsys battery | grep -E 'level:|status:' | tr '\n' ' ' | tr -s ' ' | tr -d '\r'; }

mkdir -p "$OUT"
BEFORE=$(zone)
{
  echo "# duplex bench on the phone, $(date -Is), aether-infer $(git rev-parse --short HEAD)"
  echo "# before: ${BEFORE} (type mC), caps $(caps) kHz, $(battery)"
  echo "# model $(basename "$GGUF"), mmproj $(basename "$MMPROJ"), depths $DEPTHS, $STEPS runs, flags '$EXTRA'"
  adb shell "cd $REMOTE && ./aether duplex --bench -m $(basename "$GGUF") --mmproj $(basename "$MMPROJ") --duplex duplex.json --depths $DEPTHS --steps $STEPS $EXTRA --json bench.json"
  echo "# end to end: $(basename "$CLIP")"
  adb shell "cd $REMOTE && ./aether duplex -m $(basename "$GGUF") --mmproj $(basename "$MMPROJ") --duplex duplex.json -f $(basename "$CLIP") -o out.wav --json out.json $EXTRA" 2>&1 | tail -1
  echo "# after: $(zone) (type mC)"
} | tee "$OUT/phone-$STAMP.txt"
adb shell "cat $REMOTE/bench.json" > "$OUT/phone-$STAMP.json"
echo "duplex-phone: wrote $OUT/phone-$STAMP.txt and .json"
