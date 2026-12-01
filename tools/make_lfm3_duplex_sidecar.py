"""The duplex sidecar: `duplex.json` and `earhead.safetensors` for
`model/lfm3_duplex.rs` (plans/lfm3-duplex.md, D3 and D4).

    LFM3_WEIGHTS=hostdata/lfm3-audio/hf \
    tools/.venv/bin/python -I tools/make_lfm3_duplex_sidecar.py \
        hostdata/lfm3-duplex hostdata/lfm3-duplex/gguf/duplex.json

Everything in it is the reference's own: the thresholds and windows from
`duplex/conversation.py`, `duplex/runtime.py` and `eval/demo.py`'s champion,
the speech settings from the base's `generation_config.json` (through
`runtime.shipped_speech`), the quiet frames from `clips/silence-pool.json`,
the approved clips from `clips/pool-tight.json` in the champion's order, and
the ear head's line and gates from the `.pt` (read with `weights_only=True`).

`duplex.json` is a few kilobytes of integers; `earhead.safetensors` next to it
is the head's weights (1.4 MB), the `.pt`'s state dict under the same names.
Both go in `hostdata/`, which is gitignored: the weights and the clips they
play are non-commercial, and must never reach the AAR, a release or a fetch
default.

The champion's clips are `voice_chat_mmhmm_22`, `voice_chat_mmhmm_07`,
`voice_chat_yeah_00` (`eval/demo.py`'s `APPROVED_IDS`, played `played % 3`).
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file

REPO = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path("hostdata/lfm3-duplex")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "gguf" / "duplex.json"
# The reference's modules read their weights directory (the chat template)
# from this variable at import time.
os.environ.setdefault("LFM3_WEIGHTS", "hostdata/lfm3-audio/hf")
sys.path.insert(0, str(REPO))

from duplex import conversation as CV  # noqa: E402
from duplex import loader as LD  # noqa: E402
from duplex import runtime as RT  # noqa: E402
from eval import demo as DM  # noqa: E402

# The prompt: the chat template's turn up to an open assistant turn in
# listening mode, from the tokenizer the reference uses. The ids are dumped,
# not rebuilt in Rust, so a tokenizer update shows up here and not silently
# in the engine.
from transformers import AutoTokenizer  # noqa: E402

WEIGHTS = Path(os.environ.get("LFM3_WEIGHTS", "hostdata/lfm3-audio/hf"))
tokenizer = AutoTokenizer.from_pretrained(WEIGHTS, trust_remote_code=True)
prompt = LD.open_turn_ids(tokenizer)

line = None
head = {}
pt = REPO / "earhead" / "head-isolated-v4.pt"
blob = torch.load(pt, map_location="cpu", weights_only=True)
head = {
    "sha256": __import__("hashlib").sha256(pt.read_bytes()).hexdigest(),
    "line": float(blob["line"]),
    "isolate_kv": bool(blob.get("isolate_kv", False)),
    "min_voiced_frames": int(blob.get("min_voiced_frames", 0)),
    "pc0_speech_sign": float(blob.get("pc0_speech_sign", 0.0)),
    "voiced_over": float(blob.get("voiced_over", 0.0)),
    "voiced_window": int(blob.get("voiced_window", 61)),
    "quiet_reset_tokens": int(blob.get("quiet_reset_tokens", 0)),
    "recent_rms_min": float(blob.get("recent_rms_min", 0.0)),
    "rms_window": int(blob.get("rms_window", 5)),
}

silence = json.loads((REPO / "clips" / "silence-pool.json").read_text())["frames"]
clips = DM.approved_clips()
ids = list(DM.APPROVED_TIGHT[1])
speech = RT.shipped_speech()

sidecar = {
    "version": 1,
    "offset": DM.OFFSET,
    "start_over": CV.START_OVER,
    "end_over": CV.END_OVER,
    "bc_over": CV.BC_OVER,
    "bc_gain": DM.CHAMPION_BC_GAIN,
    "bc_refractory": 31,
    "text_penalty": DM.CHAMPION_TEXT_REP_PENALTY,
    "text_window": RT.TEXT_WINDOW,
    "speech": {
        "temperature": speech.temperature,
        "top_k": speech.top_k,
        "penalty": speech.repetition_penalty,
        "window": speech.repetition_window,
    },
    "prompt": prompt,
    "earhead": head,
    "silence": silence,
    "clips": [{"id": i, "codes": np.asarray(c, dtype=int).tolist()} for i, c in zip(ids, clips)],
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(sidecar, indent=1, ensure_ascii=False))

# the head's weights, as safetensors next to the sidecar (the line and gates
# are in duplex.json); the state dict's names are kept
weights = {k: v.detach().float().cpu().contiguous().numpy() for k, v in blob["state"].items()}
save_file(weights, str(OUT.parent / "earhead.safetensors"))
print(f"{OUT.parent / 'earhead.safetensors'}: {len(weights)} tensors, {sum(v.size for v in weights.values())} values")
print(f"{OUT}: {len(silence)} quiet frames, {len(clips)} clips {ids}, {len(prompt)} prompt ids, "
      f"line {head['line']}, start {CV.START_OVER} end {CV.END_OVER} bc {CV.BC_OVER}, speech {speech}")
