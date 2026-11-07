"""HF Qwen3.5 reference logits and layer taps (plans/new-architectures.md, A0).

    tools/.venv/bin/python -I tools/hf_dump_qwen35.py \
        hostdata/Intern-Decision-0.8B hostdata/qwen35/ref.safetensors

Runs transformers' `qwen3_5` in float32 on the CPU with eager attention (the
Gated DeltaNet layers use the library's PyTorch fallbacks: the chunked rule
for a prompt, the recurrent rule for a cached decode step). Saves:

- a short prompt's full logits, every layer's residual output (`L{l}.resid`)
  and, for layer 0 (a DeltaNet layer) and layer 3 (full attention), the
  mixer's output before the residual add (`L{l}.mixer`);
- layer 0's DeltaNet internals for the short prompt: q/k/v after the conv
  and SiLU (`L0.q`, `L0.k`, `L0.v`), the decay `L0.g` and `L0.beta`, the
  core output before the gated norm (`L0.core`);
- a long prompt's logits at positions on both sides of 64-token chunk
  edges (the chunked rule's block size);
- a greedy continuation, which runs the recurrent rule one token at a time.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5 import modeling_qwen3_5 as m

NEW = 16
LONG = 1100


def main() -> None:
    model_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32, local_files_only=True, attn_implementation="eager"
    ).eval()
    lm = model.model.language_model

    short_text = "The capital of France is Paris. The capital of Japan is Tokyo. Once upon a time, in a small village by the sea, there lived"
    short_ids = tok.encode(short_text, add_special_tokens=False)
    long_text = Path("testdata/wikitext/wikitext-2-raw/wiki.test.raw").read_text(encoding="utf-8")
    long_ids = tok.encode(long_text, add_special_tokens=False)[:LONG]
    assert len(long_ids) == LONG, len(long_ids)

    acts = {}
    taps = {}

    def resid(l):
        def f(_m, _i, output):
            t = output[0] if isinstance(output, tuple) else output
            taps[f"L{l}.resid"] = t[0].detach().float().numpy().copy()
        return f

    def mixer(l):
        def f(_m, _i, output):
            t = output[0] if isinstance(output, tuple) else output
            taps[f"L{l}.mixer"] = t[0].detach().float().numpy().copy()
        return f

    # Layer 0's DeltaNet internals: wrap the chunked rule to see its inputs
    # (q/k/v after conv + SiLU, before the in-kernel L2 norm) and output.
    chunk_rule = m.torch_chunk_gated_delta_rule

    def spy(query, key, value, g, beta, **kw):
        out_, state = chunk_rule(query, key, value, g=g, beta=beta, **kw)
        if "L0.q" not in taps:
            taps["L0.q"] = query[0].detach().float().numpy().reshape(query.shape[1], -1).copy()
            taps["L0.k"] = key[0].detach().float().numpy().reshape(key.shape[1], -1).copy()
            taps["L0.v"] = value[0].detach().float().numpy().reshape(value.shape[1], -1).copy()
            taps["L0.g"] = g[0].detach().float().numpy().copy()
            taps["L0.beta"] = beta[0].detach().float().numpy().copy()
            taps["L0.core"] = out_[0].detach().float().numpy().reshape(out_.shape[1], -1).copy()
        return out_, state

    handles = [layer.register_forward_hook(resid(l)) for l, layer in enumerate(lm.layers)]
    handles.append(lm.layers[0].linear_attn.register_forward_hook(mixer(0)))
    handles.append(lm.layers[3].self_attn.register_forward_hook(mixer(3)))
    m.torch_chunk_gated_delta_rule = spy
    layer0 = lm.layers[0].linear_attn
    saved = getattr(layer0, "chunk_gated_delta_rule", None)
    if saved is not None:
        layer0.chunk_gated_delta_rule = spy

    with torch.no_grad():
        short_logits = model(input_ids=torch.tensor([short_ids]), use_cache=False).logits[0].float().numpy()
    acts.update(taps)
    for h in handles:
        h.remove()
    m.torch_chunk_gated_delta_rule = chunk_rule
    if saved is not None:
        layer0.chunk_gated_delta_rule = saved
    assert "L0.core" in acts, "the DeltaNet spy did not run (is a kernel from the hub in use?)"

    with torch.no_grad():
        positions = np.array([0, 1, 62, 63, 64, 65, 127, 128, 511, 512, 1000, LONG - 1], dtype=np.int64)
        long_logits = model(input_ids=torch.tensor([long_ids]), use_cache=False).logits[0, positions].float().numpy()
        greedy = model.generate(
            input_ids=torch.tensor([short_ids]), max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False,
            repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
        )[0].tolist()

    acts["short_ids"] = np.array(short_ids, dtype=np.float32)
    acts["short_logits"] = short_logits
    acts["long_ids"] = np.array(long_ids, dtype=np.float32)
    acts["long_positions"] = positions.astype(np.float32)
    acts["long_logits"] = long_logits
    acts["greedy_ids"] = np.array(greedy, dtype=np.float32)
    save_file({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in acts.items()}, str(out))
    print(f"short {len(short_ids)} tokens, long {len(long_ids)}, greedy {NEW}: {tok.decode(greedy[len(short_ids):])!r}")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
