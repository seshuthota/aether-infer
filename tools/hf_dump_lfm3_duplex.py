"""LFM3-Audio-2B full-duplex goldens from the duplex repo's own runtime (plans/lfm3-duplex.md, D0).

    tools/.venv/bin/python -I tools/hf_dump_lfm3_duplex.py \
        hostdata/lfm3-audio/hf hostdata/lfm3-duplex testdata/lfm3-duplex/clips testdata/lfm3-duplex \
        [champion|greedy|no-head|bc-lowline|bc-overlap|no-adapter|bc-forced ...]

The reference is `MAdel121/LFM3-Audio-2B-Full-Duplex`'s own Python (duplex/*.py,
eval/demo.py) at 6e1cdbcc1bc68c8173c5d90be188c267320197b8, run unmodified: each
clip goes through `eval.demo`'s `cmd_run` (`--champion`, f32 CPU, one thread) and
this script only wraps the functions it reads. Not one line of the reference is
reimplemented here; `merged.safetensors` holds rows of the `peft`
`merge_and_unload()` result for D1 to check its GGUF merge against.

The venv needs torch 2.15+cpu, transformers 5.22.1, peft 0.21.2, safetensors,
numpy, scipy, soundfile and soxr (`uv pip install --python tools/.venv
peft==0.21.2 scipy soundfile soxr` adds the last four to the existing venv).
`-I` keeps a stray PYTHONPATH out; LFM3_WEIGHTS points the repo's loader at BASE.

Writes, per variant and clip, `OUT/<variant>/<clip>.safetensors` with:

- `prompt` (the prefix ids), `mel.whole`, `mel.stream`, `mel.calls`;
- `ear.rows` [tokens, 2048], `ear.j`, `ear.samples`, `ear.rms` (the ear rows the
  LM received, in order, and the per-step chunk RMS the head's gates read);
- per LM call: `call.kind` (1 listen, 2 frame, 3 text), `call.rows`,
  `call.hidden` [calls, 2048], and the rows fed: `row.kind` (0 prefix, 1 user,
  2 own, 3 text), `row.value` (the ear token j, or the text token, -1 for a
  frame), `row.codes` [rows, 12] (an own frame's codes);
- `listen.k`, `listen.codes`, `listen.p_start`, `listen.p_audio_start`,
  `listen.head_p` (the ear head's reading), `listen.head_rows` (the rows it saw,
  <= 96), `listen.token`, `listen.hidden`;
- per own frame: `frame.k`, `frame.r`, `frame.codes` (what went out, the all-2016
  end frame included), `frame.sampled` (the draw before the end rule, -1 when
  none), `frame.ended`, `frame.hidden` [frames, 2048], `frame.order` (the
  MaskGIT order, -1 when no draw), `frame.p_eos` [frames, 12];
- the first `DEPTH_FRAMES` drawn frames' three depth-decoder passes:
  `pass{p}.logits` [n, 12, 2017], `pass{p}.known`, `pass{p}.masked`,
  `pass{p}.frame`;
- `forced.k`, `forced.codes`, `forced.ended` (backchannel frames forced into
  the KV by the no-head rule) and `text.k`, `text.token`, `text.hidden`;
- the codec: `codec.kind` (0 voice, 1 overlay), `codec.k`, `codec.close`,
  `codec.codes`, `codec.stream`, `codec.audio` and `codec.offset`, one row per
  decoded frame and one per `finalize` flush (the 480 samples a close releases).

and `OUT/<variant>/<clip>.wav|json`, demo.py's own outputs. The script asserts,
on the same run, that the recorded per-frame codec audio (voice and overlay),
placed at each turn's start frame and rescaled by `bc_gain` for backchannels,
rebuilds `two_sided`'s stereo mix (<= 1e-5), that the written WAV is
that mix rounded to int16, that the JSON's turn and step rows are the recorded
ones, and that the recorded `p_start` is the JSON's.

The variants: `champion` (adapter, ear head, clips, text penalty 1.12),
`greedy` (the same with audio top-k 1: a deterministic argmax per codebook, as
`_sample` reads it), `no-head` (the model's own `<|audio_start|>` rule and its
own sampled backchannel frames), `no-adapter` (the champion's settings on the
untouched base, D1's "loader unchanged" reference) and two test inputs:

- `bc-lowline`: the champion with the ear head's line at 0.35, to reach the
  KV-isolated overlay (the checkpoint's 0.51 is never crossed on the clips).
- `bc-overlap`: audio top-k 1, the line at 0.0 and the head's gates off, the
  start bar at 0.02. q1's first three listening steps then read `p_start`
  0.0063, 0.0005, 0.0486 and `p_bc` 0.116, 0.090, 0.070: a murmur at the
  first, the answer at the third, both inside the six-frame clip. It is the
  only way found to reach "an answer starts while an overlay plays" (no
  natural clip does).

- `bc-forced`: no ear head, the champion's clips, the model's own
  `<|audio_start|>` reading against a line of 0.0 and audio top-k 1. Every
  listening step that does not answer opens a backchannel whose clip rows and
  end frame are forced into the KV: the head-less clip path, which no natural
  setting reaches (the model's reading never passes 0.5 on the clips).

All three are test inputs, not settings we ship: their JSON records the line
(and `bc-overlap`'s gates and top-k) they ran with.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

VARIANTS = ("champion", "greedy", "no-head", "bc-lowline", "bc-overlap", "no-adapter", "bc-forced")
DEPTH_FRAMES = 6          # drawn frames whose three MaskGIT passes are kept
FRAME_SAMPLES = 1920
LOWLINE = 0.35


def f32(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


class Tap:
    def __init__(self):
        self.on = False
        self.parts = None
        self.model = None
        self.turn = None
        self.stereo = None
        self.tokenizer = None
        self.prefix = None
        self.reset()

    def reset(self):
        self.calls = []
        self.ear, self.mel = [], []
        self.frames, self.forced, self.texts, self.starts = [], [], [], []
        self.listens, self.heads, self.codec, self.events = [], [], [], []
        self.depth, self.orders = [], []
        self.puts, self.here, self.value = [], "prefix", -1
        self.call_kind = 0
        self.codec_kind, self.last_listen_k = 1, None


T = Tap()


def install(ref, demo):
    """Wrap the reference's functions; each wrapper records under T when T.on."""
    CV, RT, DE, Q, BH, LD = ref

    def tag(kind, value=-1):
        old = (T.here, T.value)
        T.here, T.value = kind, value
        return old

    def untag(old):
        T.here, T.value = old

    o_put, o_hidden, o_read = RT.Backbone.put, RT.Backbone.hidden, RT.Session._read

    def put(self, embeds):
        if T.on:
            T.puts.append((T.here, T.value, int(embeds.shape[1])))
        return o_put(self, embeds)

    def hidden(self):
        out = o_hidden(self)
        if T.on:
            T.calls.append(dict(kind=T.call_kind, puts=list(T.puts), hidden=f32(out)))
            T.puts.clear()
        return out

    def read(self):
        out = o_read(self)
        self._last_hidden = f32(out)
        return out

    RT.Backbone.put, RT.Backbone.hidden, RT.Session._read = put, hidden, read

    o_hear, o_feed, o_text = RT.Session._hear, RT.Session._feed_frame, RT.Session._put_text

    def hear(self):
        j = Q.user_token(self.seq.k, self.seq.offset)
        old = tag("user", int(j))
        try:
            out = o_hear(self)
        finally:
            untag(old)
        if T.on and T.ear:
            T.ear[-1]["k"] = self.seq.k
        return out

    def feed(self, codes):
        old = tag("own", [int(c) for c in codes.tolist()])
        try:
            return o_feed(self, codes)
        finally:
            untag(old)

    def put_text(self, token):
        old = tag("text", int(token))
        try:
            return o_text(self, token)
        finally:
            untag(old)

    RT.Session._hear, RT.Session._feed_frame, RT.Session._put_text = hear, feed, put_text

    o_listen, o_own, o_forced = RT.Session.listen, RT.Session._own, RT.Session.forced_frame

    def listen(self, silence):
        k = self.seq.k
        T.last_listen_k = k
        old = tag("own", [int(c) for c in silence])
        try:
            out = o_listen(self, silence)
        finally:
            untag(old)
        if T.on:
            T.listens.append(dict(k=k, codes=[int(c) for c in silence]))
        return out

    def own(self):
        T.call_kind = 2
        step = o_own(self)
        if T.on:
            if step.audio is not None and T.codec:
                T.codec[-1]["k"] = step.frame
            d = step.decision
            T.frames.append(dict(k=step.frame, hidden=self._last_hidden, r=float(d.r), codes=[int(c) for c in d.codes.tolist()],
                                 sampled=[int(c) for c in d.sampled.tolist()], p_eos=f32(d.p_eos), ended=bool(d.ended),
                                 forced=False))
        return step

    def forced_frame(self, codes):
        T.call_kind = 2
        step = o_forced(self, codes)
        if T.on:
            if step.audio is not None and T.codec:
                T.codec[-1]["k"] = step.frame
            d = step.decision
            T.forced.append(dict(k=step.frame, codes=[int(c) for c in d.codes.tolist()], ended=bool(d.ended)))
        return step

    o_text_slot = RT.Session.text_slot

    def text_slot(self):
        T.call_kind = 3
        token = o_text_slot(self)
        if T.on:
            T.texts.append(dict(k=self.seq.k, token=int(token), hidden=self._last_hidden))
        return token

    o_reply, o_bc, o_turn, o_voice = RT.Session.open_reply, RT.Session.open_backchannel, RT.Session.next_turn, RT.Session._voice

    def open_reply(self):
        if T.on:
            T.events.append(dict(what="reply", k=self.seq.k))
        return o_reply(self)

    def open_backchannel(self):
        if T.on:
            T.events.append(dict(what="backchannel", k=self.seq.k))
        return o_bc(self)

    def next_turn(self, *a, **k):
        if T.on:
            T.events.append(dict(what="next_turn", k=self.seq.k))
        return o_turn(self, *a, **k)

    def voice(self, frame):
        old = T.codec_kind
        T.codec_kind = 0
        try:
            return o_voice(self, frame)
        finally:
            T.codec_kind = old

    RT.Session.listen, RT.Session._own, RT.Session.forced_frame = listen, own, forced_frame
    RT.Session.text_slot, RT.Session.open_reply, RT.Session.open_backchannel = text_slot, open_reply, open_backchannel
    RT.Session.next_turn, RT.Session._voice = next_turn, voice

    o_upto = RT.EarStream.upto

    def upto(self, j):
        out = o_upto(self, j)
        if T.on:
            T.ear.append(dict(j=int(j), rows=f32(out), samples=int(self.samples),
                              rms=float(self.chunk_rms[-1]) if self.chunk_rms else 0.0, k=None))
        return out

    RT.EarStream.upto = upto

    o_cf, o_cc = RT.CodecStream.frame, RT.CodecStream.close

    def cf(self, codes):
        out = o_cf(self, codes)
        if T.on:
            T.codec.append(dict(kind=T.codec_kind, codes=[int(c) for c in codes.reshape(-1).tolist()],
                                audio=f32(out), k=T.last_listen_k if T.codec_kind else None, stream=id(self), close=False))
        return out

    def cc(self):
        out = o_cc(self)
        if T.on:
            T.codec.append(dict(kind=T.codec_kind, codes=None, audio=f32(out), k=None, stream=id(self), close=True))
        return out

    RT.CodecStream.frame, RT.CodecStream.close = cf, cc

    o_start = CV.start_readings

    def start_readings(s):
        T.call_kind = 1
        token, p, p_bc = o_start(s)
        if T.on:
            T.starts.append(dict(k=T.last_listen_k, token=int(token), p_start=float(p), p_audio_start=float(p_bc),
                                 hidden=s._last_hidden))
        return token, p, p_bc

    CV.start_readings = start_readings

    o_converse = CV.converse

    def converse(*a, **k):
        out = o_converse(*a, **k)
        T.turn = out
        return out

    CV.converse = converse

    o_probability = BH.Head.probability

    def probability(self, rows):
        p = o_probability(self, rows)
        if T.on:
            T.heads.append(dict(rows=len(rows), p=float(p)))
        return p

    BH.Head.probability = probability

    o_randperm = torch.randperm

    def randperm(*a, **k):
        p = o_randperm(*a, **k)
        if T.on:
            T.orders.append([int(v) for v in p.tolist()])
        return p

    torch.randperm = randperm

    def attach_mel(parts):
        fe = parts.fe
        orig = fe.stream

        def stream(raw, cache=None, is_final=False, sampling_rate=None):
            feats, cache = orig(raw, cache, is_final, sampling_rate)
            if T.on:
                T.mel.append(dict(n_in=int(len(raw)), feat=f32(feats["input_features"][0]), final=bool(is_final)))
            return feats, cache

        fe.stream = stream
        T.parts = parts
        return parts

    o_parts = LD.load_ear_parts
    LD.load_ear_parts = lambda *a, **k: attach_mel(o_parts(*a, **k))

    models, merged = {}, {}

    def patch_depth(model):
        dd = model.model.depth_decoder
        orig = dd.forward

        def forward(hidden_states, codes, masked):
            out = orig(hidden_states, codes, masked)
            if T.on:
                T.depth.append(dict(codes=f32(codes)[0], masked=f32(masked)[0], logits=f32(out)[0]))
            return out

        dd.forward = forward
        merged.update(snapshot_merged(model))
        T.model = model

    o_load = LD.load_model

    def load_model(precision=LD.FLOAT32, adapter=None, device="mps", weights_dir=None):
        key = (precision, None if adapter is None else str(adapter), device, None if weights_dir is None else str(weights_dir))
        if key not in models:
            model, tokenizer = o_load(precision, adapter, device, weights_dir)
            patch_depth(model)
            models[key] = (model, tokenizer)
        return models[key]

    LD.load_model = load_model

    o_two = demo.two_sided

    def two_sided(user, turns, decode, frames, bc_gain=1.0):
        out = o_two(user, turns, decode, frames, bc_gain)
        T.stereo = np.asarray(out, dtype=np.float32)
        return out

    demo.two_sided = two_sided
    T.merged = merged


def snapshot_merged(model):
    """Rows of three merged tensors, for D1 to check its GGUF merge against peft's."""
    params = dict(model.named_parameters())
    want = {
        "language_model.layers.2.self_attn.q_proj.weight": [0, 1, 1024],
        "language_model.layers.0.conv.in_proj.weight": [0, 1, 3, -1],
        "depth_decoder.model.layers.0.self_attn.k_proj.weight": None,
    }
    out, names = {}, {}
    for suffix, rows in want.items():
        name = next(n for n in params if n.endswith(suffix))
        w = params[name].detach().float().cpu().numpy()
        out["merged." + suffix] = f32(w if rows is None else w[rows])
        out["merged." + suffix + ".shape"] = f32(w.shape)
        names["merged." + suffix] = name
    T.merged_names = names
    return out


BC_FORCED_OVER = 0.0


def variant_setup(name, ref, demo):
    """Per-variant switches, all through the reference's own entry points."""
    CV, RT, DE, Q, BH, LD = ref
    ns = dict(champion=True, adapter=None, bc_gain=0.5, bc_refractory=31, bc_clips="none",
              bc_head="none" if name == "no-head" else None, text_repetition_penalty=None)
    if name == "no-adapter":
        ns["adapter"] = "none"
    undo = []
    if name == "bc-forced":
        # No ear head but the champion's clips: a backchannel's frames are
        # the clip's, forced into the KV (`Session.forced_frame`), at bc_gain.
        ns["bc_head"] = "none"
        ns["bc_over"] = BC_FORCED_OVER
    if name in ("greedy", "bc-overlap", "bc-forced"):
        orig = RT.shipped_speech

        def speech():
            s = orig()
            return RT.Speech(s.temperature, 1, s.repetition_penalty, s.repetition_window)

        RT.shipped_speech = speech
        undo.append(lambda: setattr(RT, "shipped_speech", orig))
    if name == "no-head":
        old = demo.CHAMPION_BC_CLIPS
        demo.CHAMPION_BC_CLIPS = "none"
        undo.append(lambda: setattr(demo, "CHAMPION_BC_CLIPS", old))
    if name in ("bc-lowline", "bc-overlap"):
        orig_head = demo.bc_head_of

        def bc_head_of(path, clips):
            head, log = orig_head(path, clips)
            if head is None:
                return head, log
            if name == "bc-lowline":
                head.line = LOWLINE
                log = dict(log, line=LOWLINE, line_note="test-only; the checkpoint's line is 0.51")
            else:
                # Force the "answer starts while an overlay plays" branch: any
                # net reading starts a murmur at the first listening step, and
                # the 0.02 start bar waits for the third (q1: 0.0063, 0.0005,
                # 0.0486), inside the six-frame clip. The gates are off so the
                # murmur is not muted.
                head.line = 0.0
                head.min_voiced_frames = 0
                head.pc0_speech_sign = 0.0
                head.recent_rms_min = 0.0
                head.quiet_reset_tokens = 0
                log = dict(
                    log, line=0.0, min_voiced_frames=0, pc0_speech_sign=0.0,
                    recent_rms_min=0.0, quiet_reset_tokens=0, speech_top_k=1,
                    line_note="test-only; forces the overlay/start overlap on q1",
                )
            return head, log

        demo.bc_head_of = bc_head_of
        undo.append(lambda: setattr(demo, "bc_head_of", orig_head))
    if name == "bc-overlap":
        ns["start_over"] = 0.02
    return ns, undo


def run_one(demo, clip, out_dir, ns_kw, seed=0):
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in (".wav", ".json"):
        (out_dir / (clip.stem + suffix)).unlink(missing_ok=True)
    T.reset()
    T.on = False
    kw = dict(wav_in=clip, user=None, out=out_dir, name=clip.stem, device="cpu", mode="r_rule", bar=None,
              start_over=None, bc_over=None, seed=seed, seconds=None, transcribe=False)
    kw.update(ns_kw)
    ns = argparse.Namespace(**kw)
    t0 = time.time()
    T.on = True
    try:
        demo.cmd_run(ns)
    finally:
        T.on = False
    return time.time() - t0


def collect(clip, out_dir, label):
    """Turn one run's taps into tensors, and check them against demo.py's own output."""
    import soundfile as sf
    from scipy.signal import resample_poly
    from duplex import decide as DE
    from eval import demo as DM

    result = T.turn
    if result is None:
        raise SystemExit(f"{label}: no result recorded")

    frames = T.frames
    pos = 0
    drawn = []
    for f in frames:
        n = 1 if f["sampled"][0] == DE.NOT_SAMPLED else 3
        f["depth"] = T.depth[pos:pos + n]
        f["order"] = T.orders.pop(0) if n == 3 else None
        if n == 3:
            drawn.append(f)
        pos += n
    if pos != len(T.depth):
        raise SystemExit(f"{label}: {pos} depth passes grouped, {len(T.depth)} recorded")
    if T.orders:
        raise SystemExit(f"{label}: {len(T.orders)} randperm draws left over")
    if len(T.starts) not in (len(T.listens), len(T.listens) - 1):
        raise SystemExit(f"{label}: {len(T.starts)} start readings for {len(T.listens)} listening steps")
    if T.heads and len(T.heads) != len(T.starts):
        raise SystemExit(f"{label}: {len(T.heads)} head readings for {len(T.starts)} start readings")

    user = sf.read(str(clip), dtype="float32", always_2d=True)[0].mean(1)
    t = {}
    t["prompt"] = f32(T.prefix)
    whole = T.parts.fe(np.asarray(user, dtype=np.float32))
    t["mel.whole"] = f32(whole["input_features"][0])
    t["mel.stream"] = f32(np.concatenate([m["feat"] for m in T.mel], axis=1)) if T.mel else f32(np.zeros((128, 0)))
    t["mel.calls"] = f32([[m["n_in"], m["feat"].shape[1]] for m in T.mel])
    t["ear.rows"] = f32(np.concatenate([e["rows"] for e in T.ear])) if T.ear else f32(np.zeros((0, 2048)))
    t["ear.j"] = f32([e["j"] for e in T.ear])
    t["ear.samples"] = f32([e["samples"] for e in T.ear])
    t["ear.rms"] = f32([e["rms"] for e in T.ear])
    t["ear.k"] = f32([e["k"] if e["k"] is not None else -1 for e in T.ear])

    rowkind, rowval, rowcodes, offs, hidden, kinds, rows = [], [], [], [0], [], [], []
    for c in T.calls:
        for kind, value, n in c["puts"]:
            for _ in range(n):
                rowkind.append({"prefix": 0, "user": 1, "own": 2, "text": 3, "?": 4}[kind])
                if kind == "own":
                    rowval.append(-1)
                    rowcodes.append(value)
                else:
                    rowval.append(value if kind != "prefix" else -1)
                    rowcodes.append([0] * 12)
        offs.append(len(rowkind))
        hidden.append(c["hidden"])
        kinds.append(c["kind"])
        rows.append(sum(p[2] for p in c["puts"]))
    t["call.kind"] = f32(kinds)
    t["call.rows"] = f32(rows)
    t["call.hidden"] = f32(np.stack(hidden)) if hidden else f32(np.zeros((0, 2048)))
    t["row.offset"] = f32(offs)
    t["row.kind"] = f32(rowkind)
    t["row.value"] = f32(rowval)
    t["row.codes"] = f32(np.asarray(rowcodes).reshape(-1, 12)) if rowcodes else f32(np.zeros((0, 12)))

    t["listen.k"] = f32([x["k"] for x in T.listens])
    t["listen.codes"] = f32([x["codes"] for x in T.listens])
    t["listen.p_start"] = f32([x["p_start"] for x in T.starts])
    t["listen.p_audio_start"] = f32([x["p_audio_start"] for x in T.starts])
    t["listen.token"] = f32([x["token"] for x in T.starts])
    t["listen.hidden"] = f32(np.stack([x["hidden"] for x in T.starts])) if T.starts else f32(np.zeros((0, 2048)))
    if T.heads:
        t["listen.head_p"] = f32([x["p"] for x in T.heads])
        t["listen.head_rows"] = f32([x["rows"] for x in T.heads])

    t["frame.k"] = f32([f["k"] for f in frames])
    t["frame.r"] = f32([f["r"] for f in frames])
    t["frame.ended"] = f32([f["ended"] for f in frames])
    t["frame.codes"] = f32([f["codes"] for f in frames]) if frames else f32(np.zeros((0, 12)))
    t["frame.sampled"] = f32([f["sampled"] for f in frames]) if frames else f32(np.zeros((0, 12)))
    t["frame.p_eos"] = f32(np.stack([f["p_eos"] for f in frames])) if frames else f32(np.zeros((0, 12)))
    t["frame.hidden"] = f32(np.stack([f["hidden"] for f in frames])) if frames else f32(np.zeros((0, 2048)))
    t["frame.order"] = f32([f["order"] if f["order"] is not None else [-1] * 12 for f in frames]) if frames else f32(np.zeros((0, 12)))
    t["forced.k"] = f32([x["k"] for x in T.forced])
    t["forced.codes"] = f32([x["codes"] for x in T.forced]) if T.forced else f32(np.zeros((0, 12)))
    t["forced.ended"] = f32([x["ended"] for x in T.forced])

    for p in range(3):
        keep = [f for f in drawn if len(f["depth"]) > p][:DEPTH_FRAMES]
        t[f"pass{p}.logits"] = f32(np.stack([f["depth"][p]["logits"] for f in keep])) if keep else f32(np.zeros((0, 12, 2017)))
        t[f"pass{p}.known"] = f32(np.stack([f["depth"][p]["codes"] for f in keep])) if keep else f32(np.zeros((0, 12)))
        t[f"pass{p}.masked"] = f32(np.stack([f["depth"][p]["masked"] for f in keep])) if keep else f32(np.zeros((0, 12)))
        t[f"pass{p}.frame"] = f32([f["k"] for f in keep])

    t["text.k"] = f32([x["k"] for x in T.texts])
    t["text.token"] = f32([x["token"] for x in T.texts])
    t["text.hidden"] = f32(np.stack([x["hidden"] for x in T.texts])) if T.texts else f32(np.zeros((0, 2048)))

    # demo.py runs without a codec (`Session(codec=None)`); the frames are streamed here,
    # through the reference's own CodecStream, one fresh stream per turn as two_sided decodes them
    from duplex import runtime as RT
    turns = list(result.turns) + list(result.backchannels)
    rows = []
    for ti, turn in enumerate(turns):
        st = RT.CodecStream(T.codec_module)
        kind = 0 if getattr(turn, "kind", DM.CV.REPLY) == DM.CV.REPLY else 1
        for i, row in enumerate(turn.codes):
            codes = torch.as_tensor(np.asarray(row, dtype=np.int64))
            rows.append(dict(turn=ti, kind=kind, k=turn.start_frame + i, codes=[int(v) for v in codes.tolist()],
                             audio=f32(st.frame(codes)), close=False))
        rows.append(dict(turn=ti, kind=kind, k=-1, codes=None, audio=f32(st.close()), close=True))
    codec_audio, codec_off = [], [0]
    for c in rows:
        codec_audio.append(c["audio"])
        codec_off.append(codec_off[-1] + c["audio"].shape[0])
    t["codec.turn"] = f32([c["turn"] for c in rows])
    t["codec.kind"] = f32([c["kind"] for c in rows])
    t["codec.close"] = f32([1 if c["close"] else 0 for c in rows])
    t["codec.k"] = f32([c["k"] for c in rows])
    t["codec.codes"] = f32([c["codes"] if c["codes"] is not None else [-1] * 12 for c in rows]) if rows else f32(np.zeros((0, 12)))
    t["codec.offset"] = f32(codec_off)
    t["codec.audio"] = f32(np.concatenate(codec_audio)) if codec_audio else f32(np.zeros(0))

    # The check: the taps rebuild demo.py's own stereo mix, WAV and JSON rows.
    last = DM.last_frame(len(user))
    n = last * FRAME_SAMPLES
    up = resample_poly(np.asarray(user, dtype=np.float32), 3, 2).astype(np.float32)[:n]
    rebuilt = np.zeros((n, 2), dtype=np.float32)
    rebuilt[:len(up), 0] = up
    for ti, turn in enumerate(turns):
        wav = np.concatenate([c["audio"] for c in rows if c["turn"] == ti])
        if wav.shape[0] != len(turn.codes) * FRAME_SAMPLES:
            raise SystemExit(f"{label}: turn {ti} streamed {wav.shape[0]} samples for {len(turn.codes)} frames")
        a = turn.start_frame * FRAME_SAMPLES
        wav = wav[:max(0, n - a)]
        gain = 1.0 if getattr(turn, "kind", DM.CV.REPLY) == DM.CV.REPLY else 0.5
        rebuilt[a:a + len(wav), 1] += wav * gain
    diff = float(np.abs(rebuilt - T.stereo).max())
    if diff > 1e-5:
        raise SystemExit(f"{label}: the streamed codec rebuilds the stereo mix to {diff:.2e}, not 1e-5")
    written = sf.read(str(out_dir / (clip.stem + ".wav")), dtype="float32", always_2d=True)[0]
    quant = float(np.abs(written - T.stereo).max())
    if quant > 1.0 / 32767 + 1e-7:
        raise SystemExit(f"{label}: the WAV differs from the mix by {quant:.2e}")

    log = json.loads((out_dir / (clip.stem + ".json")).read_text())
    decode = lambda toks: T.tokenizer.decode(toks, skip_special_tokens=True).strip()
    if DM.turn_rows(result.turns, decode) != log["turns"]:
        raise SystemExit(f"{label}: the JSON's turns are not the recorded ones")
    if DM.turn_rows(result.backchannels, lambda t: "") != log["backchannels"]:
        raise SystemExit(f"{label}: the JSON's backchannels are not the recorded ones")
    head = log["bc_head"] is not None
    if DM.listening_rows(result.listens, head) != log["listening"]:
        raise SystemExit(f"{label}: the JSON's listening rows are not the recorded ones")
    if len(log["listening"]) != len(T.starts):
        raise SystemExit(f"{label}: {len(T.starts)} start readings, {len(log['listening'])} JSON rows")
    for row, st in zip(log["listening"], T.starts):
        if row["t"] != round(st["k"] * 0.08, 2):
            raise SystemExit(f"{label}: step {st['k']} is the JSON's t={row['t']}")
        if abs(row["p_start"] - st["p_start"]) > 1e-6:
            raise SystemExit(f"{label}: step {st['k']} reads p_start {st['p_start']!r}, the JSON {row['p_start']!r}")
        if head and abs(row.get("p_audio_start", 0.0) - st["p_audio_start"]) > 1e-6:
            raise SystemExit(f"{label}: step {st['k']} reads p_audio_start {st['p_audio_start']!r}, the JSON {row.get('p_audio_start')!r}")

    checks = dict(taps_stereo=diff, wav_quant=quant, steps=last)
    return t, log, checks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base")
    ap.add_argument("duplex")
    ap.add_argument("clips")
    ap.add_argument("out")
    ap.add_argument("variants", nargs="*", default=list(VARIANTS))
    a = ap.parse_args()
    base, dup, clips, out = Path(a.base).resolve(), Path(a.duplex).resolve(), Path(a.clips).resolve(), Path(a.out).resolve()
    variants = [v for v in a.variants if v in VARIANTS]
    if not variants:
        raise SystemExit(f"pick from {VARIANTS}")

    os.environ["LFM3_WEIGHTS"] = str(base)
    sys.path.insert(0, str(dup))
    from duplex import bc_head, conversation, decide, loader, runtime, sequence
    from transformers import AutoProcessor
    from eval import demo
    from safetensors.numpy import save_file

    ref = (conversation, runtime, decide, sequence, bc_head, loader)
    install(ref, demo)
    torch.set_grad_enabled(False)

    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.setdefault("runs", {})

    proc = AutoProcessor.from_pretrained(str(base), trust_remote_code=True)
    tok = proc.tokenizer
    T.tokenizer = tok
    T.codec_module = proc.audio_tokenizer.float().eval()
    prefix_ids = loader.open_turn_ids(tok)
    T.prefix = prefix_ids
    meta["prefix"] = dict(ids=prefix_ids, text=tok.decode(prefix_ids), system=sequence.VOICE_CHAT,
                          chat_template_sha256=hashlib.sha256((base / "chat_template.jinja").read_bytes()).hexdigest())
    meta["placeholder_ids"] = [int(x) for x in tok.convert_tokens_to_ids(["<|audio|>", "<|audio_out|>"])]
    meta["maskgit_schedule"] = [4, 4, 4]
    meta["special_ids"] = {k: int(tok.convert_tokens_to_ids(k)) for k in
                           ("<|startoftext|>", "<|im_start|>", "<|im_end|>", "<|audio|>", "<|audio_out|>", "<|mixed_start|>",
                            "<|audio_start|>", "<|text_end|>", "<|endoftext|>")}
    # a downloaded pickle: read it once under the weights-only loader before the
    # reference's own loader (which needs the blob) touches it
    weights_only = torch.load(Path(dup) / "earhead" / "head-isolated-v4.pt", map_location="cpu", weights_only=True)
    meta["earhead_weights_only_keys"] = sorted(weights_only)
    head = bc_head.load(Path(dup) / "earhead" / "head-isolated-v4.pt")
    meta["earhead"] = dict(path="earhead/head-isolated-v4.pt", sha256=head.sha256, line=head.line,
                           min_voiced_frames=head.min_voiced_frames, pc0_speech_sign=head.pc0_speech_sign,
                           recent_rms_min=head.recent_rms_min, isolate_kv=head.isolate_kv, voiced_over=head.voiced_over,
                           voiced_window=head.voiced_window, quiet_reset_tokens=head.quiet_reset_tokens, rms_window=head.rms_window,
                           field=bc_head.FIELD, components=bc_head.COMPONENTS, width=bc_head.WIDTH, dilations=list(bc_head.DILATIONS))
    meta["silence"] = dict(frames=len(loader.load_silence_pool()))
    meta["versions"] = dict(torch=torch.__version__, transformers=__import__("transformers").__version__,
                            peft=__import__("peft").__version__)
    meta["clips"] = {}
    for c in sorted(Path(clips).glob("*.wav")):
        meta["clips"][c.stem] = dict(sha256=hashlib.sha256(c.read_bytes()).hexdigest())
    meta["duplex_commit"] = "6e1cdbcc1bc68c8173c5d90be188c267320197b8"
    meta["base_weights_sha256"] = "9abe5e402f163296e0988f94ad67f65dab61c723e260fea9374109b3775e28f7"

    clip_paths = sorted(Path(clips).glob("*.wav"))
    for variant in variants:
        ns_kw, undo = variant_setup(variant, ref, demo)
        meta["runs"][variant] = {}
        try:
            for clip in clip_paths:
                took = run_one(demo, clip, out / variant, dict(ns_kw))
                t, log, checks = collect(clip, out / variant, f"{variant}/{clip.stem}")
                save_file(t, str(out / variant / (clip.stem + ".safetensors")))
                meta["runs"][variant][clip.stem] = dict(
                    seconds=round(took, 1), checks=checks,
                    demo={k: log[k] for k in ("turns", "backchannels", "listening", "ended", "bar", "start_over", "bc_over",
                                              "bc_head", "bc_clips", "bc_gain", "text_repetition_penalty", "seed")},
                    counts=dict(calls=int(len(t["call.kind"])), frames=int(len(t["frame.k"])), listens=int(len(t["listen.k"])),
                                text=int(len(t["text.k"])), codec=int(len(t["codec.kind"])), ear=int(len(t["ear.j"]))))
                meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False))
                print(f"{variant} {clip.stem}: {took:.1f} s, taps {checks['taps_stereo']:.1e}, "
                      f"{int(len(t['listen.k']))} listens, {int(len(t['frame.k']))} frames, {int(len(t['text.k']))} text", flush=True)
        finally:
            for u in undo:
                u()
    if T.merged:
        save_file({k: f32(v) for k, v in T.merged.items()}, str(out / "merged.safetensors"))
        meta["merged_names"] = getattr(T, "merged_names", {})
        meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
