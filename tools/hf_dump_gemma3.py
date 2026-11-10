"""HF Gemma 3 reference logits and layer taps (plans/architectures-and-audio.md E2).

    tools/.venv/bin/python -I tools/hf_dump_gemma3.py \
        hostdata/Gemma-3-1B-it hostdata/gemma3-1b/ref.safetensors

Runs transformers' own `Gemma3TextModel` in float32 on the CPU (eager
attention). The checkpoint is bf16, so widening it to f32 is exact. The
embedding is scaled by its own `normalizer` (√hidden_size) inside the model;
logits are the tied embedding's, with `final_logit_softcapping` applied when
the config has one (Gemma 3 does not).

Saves, for a short prompt: every layer's output (`L{l}.layer_out`) and all
logits; for a 600-token wikitext prompt (past the 512 sliding window): logits
at positions around the window edge and at the end; and a 16-token greedy
continuation of the short prompt (full forward passes, no cache).
"""

import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save_file
from transformers import AutoConfig
from transformers.models.gemma3.modeling_gemma3 import Gemma3TextModel
from tokenizers import Tokenizer

NEW = 16
BOS = 2
PRE = "model."


def main() -> None:
    model_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    short_text = "The capital of France is Paris. The capital of Japan is Tokyo. Once upon a time, in a small village by the sea, there lived"
    short_ids = [BOS] + tok.encode(short_text, add_special_tokens=False).ids
    long_text = Path("testdata/wikitext/wikitext-2-raw/wiki.test.raw").read_text(encoding="utf-8")
    long_ids = [BOS] + tok.encode(long_text[:20000], add_special_tokens=False).ids[:599]
    assert len(long_ids) == 600, len(long_ids)

    cfg = AutoConfig.from_pretrained(model_dir)
    cfg._attn_implementation = "eager"
    model = Gemma3TextModel(cfg).float().eval()

    # One tensor at a time into the model's own (f32) parameters, so the
    # weights are never held twice.
    f = safe_open(str(model_dir / "model.safetensors"), "pt")
    own = model.state_dict(keep_vars=True)
    loaded = set()
    for k in f.keys():
        name = k[len(PRE):]
        if k.startswith(PRE) and name in own:
            own[name].data.copy_(f.get_tensor(k))
            loaded.add(name)
    missing = sorted(set(own) - loaded)
    assert missing == [], missing
    emb = model.embed_tokens.weight  # [vocab, hidden] f32

    taps = {}
    for l, layer in enumerate(model.layers):
        layer.register_forward_hook(lambda _m, _i, o, l=l: taps.__setitem__(f"L{l}.layer_out", o[0].numpy().copy()))

    def logits(ids):
        h = model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
        cap = cfg.final_logit_softcapping
        out = h @ emb.T
        return torch.tanh(out / cap) * cap if cap else out

    acts = {}
    short_logits = logits(short_ids).numpy()
    acts.update(taps)
    acts["short_ids"] = np.array(short_ids)
    acts["short_logits"] = short_logits

    positions = np.array([0, 1, 510, 511, 512, 513, 514, 598, 599])
    acts["long_ids"] = np.array(long_ids)
    acts["long_positions"] = positions
    acts["long_logits"] = logits(long_ids)[positions].numpy()

    ids = list(short_ids)
    for _ in range(NEW):
        ids.append(int(logits(ids)[-1].argmax()))
    acts["greedy_ids"] = np.array(ids)

    save_file({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in acts.items()}, str(out))
    print(f"short {len(short_ids)} tokens, long {len(long_ids)}, greedy {NEW}: {tok.decode(ids[len(short_ids):])!r}")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
