#!/usr/bin/env bash
# Runs the AAR's Duplex instrumented test on the phone (plans/lfm3-duplex.md,
# D8) and compares it with the CLI's own turn list. The model, the mmproj, the
# sidecar, the ear head and q1.wav must already be in
# /data/local/tmp/aether/duplex (scripts/duplex-phone.sh pushes them).
#
#   scripts/duplex-android-test.sh            use q1-cli.json if it is there, else run the CLI
#   scripts/duplex-android-test.sh --cli      re-run the CLI oracle first
#   scripts/duplex-android-test.sh --timeout N  seconds to wait for the test (default 300)
#   scripts/duplex-android-test.sh --install    reinstall the test APK (slow over a weak adb link)
#
# The phone's vendor freezer pauses a backgrounded instrumentation process
# (the audio tests' note in the AAR: about 10 s after it starts), so the test
# is launched detached (a dropped adb link must not lose the result), the
# cached-apps freezer is turned off, and the screen is kept on. A wireless
# link that keeps dropping shows up as "no output" here; reconnect and read
# the file by hand: adb shell cat /data/local/tmp/duplex-result.txt
set -euo pipefail
cd "$(dirname "$0")/.."

dir=/data/local/tmp/aether/duplex
apk=android/aether/build/outputs/apk/androidTest/debug/aether-debug-androidTest.apk
out=/data/local/tmp/duplex-result.txt
timeout=300
cli=0 install=0
while [ $# -gt 0 ]; do
    case "$1" in
        --cli) cli=1 ;;
        --install) install=1 ;;
        --timeout) timeout=$2; shift ;;
        -*) sed -n '2,20p' "$0"; exit 2 ;;
        *) sed -n '2,20p' "$0"; exit 2 ;;
    esac
    shift
done

# The mDNS port changes when wireless debugging is toggled; connect through it.
port=$(adb mdns services 2>/dev/null | awk '/_adb-tls-connect/{print $3; exit}')
[ -n "$port" ] && timeout 20 adb connect "$port" >/dev/null 2>&1 || true

# Wireless debugging lists the phone twice (its mDNS name and its IP): pick
# one serial. A weak link must not hang the script: every call is timed.
serial=$(adb devices | awk '$2 == "device" { print $1; exit }')
if [ -z "$serial" ]; then
    echo "the phone is not on adb; connect it (USB, or wireless debugging) first" >&2
    exit 2
fi
adbq() { timeout 20 adb -s "$serial" "$@"; }
if ! adbq shell true >/dev/null 2>&1; then
    echo "$serial is listed but not answering; reconnect it" >&2
    exit 2
fi
[ -f "$apk" ] || { echo "$apk is missing: (cd android && ./gradlew :aether:assembleDebugAndroidTest)" >&2; exit 2; }
adbq shell "[ -f $dir/duplex.json ] && [ -f $dir/q1.wav ]" || {
    echo "$dir needs the deployment files and q1.wav (scripts/duplex-phone.sh)" >&2
    exit 2
}

adbq shell "settings put global cached_apps_freezer disabled" >/dev/null 2>&1 || true
adbq shell "input keyevent KEYCODE_WAKEUP; settings put system screen_off_timeout 1800000" >/dev/null 2>&1 || true

if [ "$cli" = 1 ] || ! adbq shell "[ -f $dir/q1-cli.json ]"; then
    echo "running the CLI's oracle on q1 (the AAR's test compares with it)"
    adbq shell "cd $dir && ./aether duplex -m LFM3-Duplex-2B-Q4_0.gguf --mmproj mmproj-LFM3-Duplex-Q8_0.gguf \
        --duplex duplex.json -f q1.wav -o q1-cli.wav --json q1-cli.json -c 8192 -t 8 -ctk f16 -ctv f16"
fi

if [ "$install" = 1 ] || ! adbq shell "pm list instrumentation" 2>/dev/null | grep -q dev.aether.test; then
    echo "installing $apk"
    adbq install -r "$apk" >/dev/null
fi

# Detached: the test runs on the phone even if adb drops, and its result is
# in $out when it is done.
adbq shell "rm -f $out; nohup sh -c 'am instrument -w -e class dev.aether.DuplexTest \
    dev.aether.test/androidx.test.runner.AndroidJUnitRunner > $out 2>&1' >/dev/null 2>&1 &" >/dev/null

waited=0
while [ "$waited" -lt "$timeout" ]; do
    sleep 5
    waited=$((waited + 5))
    port=$(adb mdns services 2>/dev/null | awk '/_adb-tls-connect/{print $3; exit}')
    [ -n "$port" ] && timeout 20 adb connect "$port" >/dev/null 2>&1 || true
    text=$(adbq shell "cat $out 2>/dev/null" 2>/dev/null || true)
    case "$text" in
        *"OK ("* | *"FAILURES"* | *"INSTRUMENTATION_CODE"*) break ;;
    esac
done

mkdir -p ../Aether/results/lfm3-duplex
day=$(date +%F)
adbq pull "$out" ../Aether/results/lfm3-duplex/phone-$day-duplex-test.txt >/dev/null 2>&1 || true
adbq pull "$dir/q1-cli.json" ../Aether/results/lfm3-duplex/phone-$day-q1-cli.json >/dev/null 2>&1 || true
echo "$text" | tail -40
case "$text" in
    *"OK ("*) echo "D8: the AAR's Duplex gives the CLI's turn list"; exit 0 ;;
    *"FAILURES"*) echo "D8: the test failed (see above and the pulled file)" >&2; exit 1 ;;
    *) echo "D8: no result after ${timeout}s (frozen process or adb link?); read /data/local/tmp/duplex-result.txt later" >&2; exit 1 ;;
esac
