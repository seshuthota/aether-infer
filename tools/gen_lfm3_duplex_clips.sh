#!/bin/bash
# The duplex test clips (plans/lfm3-duplex.md, D0): three two-sided conversations,
# a user voice from Qwen3-TTS plus silence, 16 kHz mono s16 WAV.
#
#   target/release/aether speak ... + ffmpeg  ->  testdata/lfm3-duplex/clips/*.wav
#
# The user's voice is ours (Qwen3-TTS, Apache 2.0); the model's side is made by the
# engine. Each clip is deterministic given the TTS: the same text, voice and seed.
set -e
cd "$(dirname "$0")/.."
AETHER=target/release/aether
TTS=hostdata/qwen3-tts-0.6b-q4_k_m.gguf
OUT=testdata/lfm3-duplex/clips
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT"

say() { # text out
  [ -f "$2" ] || "$AETHER" speak -m "$TTS" -p "$1" --voice serena -l en -s 7 -o "$2" >/dev/null 2>&1
}

# every phrase at 24 kHz, the gaps as silence, then one resample to 16 kHz
build() { # out:silence_ms...
  local out=$1; shift
  local args=() n=0
  for spec in "$@"; do
    local wav=${spec%%:*} ms=${spec##*:}
    if [ "$wav" = "gap" ]; then
      ffmpeg -v error -y -f lavfi -i "anullsrc=r=24000:cl=mono" -t "$(python3 -c "print($ms/1000)")" -ar 24000 -ac 1 "$TMP/g$n.wav"
      args+=("$TMP/g$n.wav")
    else
      args+=("$wav")
    fi
    n=$((n+1))
  done
  ffmpeg -v error -y $(for f in "${args[@]}"; do printf -- '-i %q ' "$f"; done) \
    -filter_complex "$(for i in $(seq 0 $((n-1))); do printf '[%d:a]' $i; done)concat=n=$n:v=0:a=1[a]" \
    -map '[a]' -ar 16000 -ac 1 -c:a pcm_s16le "$out"
  echo "$(basename "$out"): $(ffprobe -v error -show_entries format=duration -of csv=p=0 "$out") s"
}

say "Hey, quick question. What's the capital of Australia?" "$TMP/q1.wav"
say "So, um, I've been thinking about the trip." "$TMP/l1.wav"
say "You know, the one we talked about last week." "$TMP/l2.wav"
say "I think we should go to the coast." "$TMP/l3.wav"
say "Maybe next Friday, if the weather is good. What do you think?" "$TMP/l4.wav"
say "Can you tell me, um, how far away the moon is?" "$TMP/b1.wav"
say "Actually, wait, hold on." "$TMP/b2.wav"
say "I meant the sun, not the moon." "$TMP/b3.wav"

build "$OUT/q1.wav" "$TMP/q1.wav":0 gap:6000
build "$OUT/long-pauses.wav" "$TMP/l1.wav":0 gap:1000 "$TMP/l2.wav":0 gap:1200 "$TMP/l3.wav":0 gap:900 "$TMP/l4.wav":0 gap:3000
build "$OUT/barge-in.wav" "$TMP/b1.wav":0 gap:4000 "$TMP/b2.wav":0 gap:1000 "$TMP/b3.wav":0 gap:3000

# The ear head never crosses its line (0.51) on the synthetic voice; it does on real
# speech, at the pause between two sentences. Two LibriSpeech clips and a 0.5 s pause
# (testdata/audio, from `tools/fetch_models.sh whisper`).
if [ ! -f "$OUT/monologue.wav" ]; then
  ffmpeg -v error -y -i testdata/audio/librispeech-3.wav -i testdata/audio/librispeech-4.wav \
    -filter_complex "[0:a]apad=pad_dur=0.5[a0];[a0][1:a]concat=n=2:v=0:a=1,apad=pad_dur=1.0[a]" \
    -map "[a]" -ar 16000 -ac 1 -c:a pcm_s16le "$OUT/monologue.wav"
  echo "monologue.wav: $(ffprobe -v error -show_entries format=duration -of csv=p=0 "$OUT/monologue.wav") s"
fi
