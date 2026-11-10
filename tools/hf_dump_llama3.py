"""HF Llama 3.2 reference logits, layer taps and tokenizer corpus
(plans/architectures-and-audio.md, D1-D3).

    tools/.venv/bin/python -I tools/hf_dump_llama3.py \
        hostdata/Llama-3.2-1B-Instruct testdata/llama3.2-1b [f16]

Runs transformers' `llama` in float32 on the CPU (bf16 weights widened
exactly, as the engine does) with memory-efficient attention, which is what
makes the 8448-token prompt below fit. The checkpoint's `rope_scaling`
(`llama3` type) is the reference for the engine's scaled RoPE.

Writes to the output directory:

  ref.safetensors   short ids, full logits and every layer's residual
                    (`L{l}.resid`, as `hf_dump.py` names the last tap), the
                    8448-token prompt, its logits at positions on both sides
                    of the 8192-token scaling boundary, and a greedy
                    continuation;
  corpus.txt / encoded.txt / decoded.txt
                    the tokenizer corpus of `hf_dump.py`, encoded with
                    `add_special_tokens=False`: the BOS the post-processor
                    adds is the session's business, as it is for llama2.c.

With `f16` the matrices (every parameter of 2 or more dimensions) are
rounded to float16 first, as `convert_hf_to_gguf.py --outtype f16` stores
them, and the file is `ref-f16.safetensors`: the reference for the f16 GGUF.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

NEW = 16
LONG = 8448
POSITIONS = [0, 1, 8000, 8191, 8192, 8193, 8400, LONG - 1]

sys.path.insert(0, str(Path(__file__).parent))
from gen_tokenizer_corpus import CASES, PIECES  # noqa: E402


def main() -> None:
    model_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="sdpa").eval()
    f16 = sys.argv[3:] == ["f16"]
    if f16:
        with torch.no_grad():
            for p in model.parameters():
                if p.dim() >= 2:
                    p.copy_(p.half().float())

    short_text = "The capital of France is Paris. Once upon a time, in a small village by the sea, there lived"
    short_ids = tok.encode(short_text, add_special_tokens=False).ids
    long_text = Path("testdata/wikitext/wikitext-2-raw/wiki.test.raw").read_text(encoding="utf-8")
    long_ids = tok.encode(long_text, add_special_tokens=False).ids[:LONG]
    assert len(long_ids) == LONG, len(long_ids)

    with torch.no_grad():
        greedy = model.generate(
            input_ids=torch.tensor([short_ids]), max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False,
            repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
        )[0].tolist()

    acts = {}
    taps = {}

    def resid(l):
        def f(_m, _i, output):
            t = output[0] if isinstance(output, tuple) else output
            taps[f"L{l}.resid"] = t[0].detach().float().numpy().copy()
        return f

    handles = [layer.register_forward_hook(resid(l)) for l, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        short_logits = model(input_ids=torch.tensor([short_ids]), use_cache=False).logits[0].float().numpy()
    acts.update(taps)
    for h in handles:
        h.remove()

    with torch.no_grad():
        positions = np.array(POSITIONS, dtype=np.int64)
        long_logits = model(input_ids=torch.tensor([long_ids]), use_cache=False).logits[0, positions].float().numpy()

    acts["short_ids"] = np.array(short_ids, dtype=np.float32)
    acts["short_logits"] = short_logits
    acts["long_ids"] = np.array(long_ids, dtype=np.float32)
    acts["long_positions"] = positions.astype(np.float32)
    acts["long_logits"] = long_logits
    acts["greedy_ids"] = np.array(greedy, dtype=np.float32)
    name = "ref-f16.safetensors" if f16 else "ref.safetensors"
    save_file({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in acts.items()}, str(out / name))
    print(f"short {len(short_ids)} tokens, long {len(long_ids)}, greedy {NEW}: {tok.decode(greedy[len(short_ids):])!r}")

    # The tokenizer corpus of hf_dump.py, without the BOS the post-processor
    # prepends.
    rng = np.random.default_rng(5)
    extra = [
        "def f(x):\n    return x**2  # square\n\n\tif x  >= 10:",
        "<|start_header_id|>user<|end_header_id|>\n\nWhat is 2+2?<|eot_id|>",
        "<|begin_of_text|>Hello<|eot_id|><|end_of_text|>",
        "   leading and trailing spaces   ",
        "numbers 0 12 345 6789 3.14159 1,000,000 ½ ² Ⅻ ٣",
        "MiXeD CaSe, ALLCAPS, and contractions: I'm, you're, they've, we'll, he'd, it's, don't",
        "URL https://example.com/a?b=c&d=e#f and email a.b@c.de",
        "Tabs\tand\r\nWindows newlines line sep",
        "Ελληνικά, русский, עברית, العربية, हिन्दी, ไทย, 한국어",
        "combining: é ä ñ; zwj 👨‍💻; flags 🇮🇳🇯🇵",
    ]
    cases = list(CASES) + extra
    for _ in range(400):
        cases.append("".join(rng.choice(PIECES + [" ", "\n", "x", "Ω", "1", "<|eot_id|>"]) for _ in range(rng.integers(1, 25))))
    enc = [tok.encode(s, add_special_tokens=False).ids for s in cases]
    (out / "corpus.txt").write_text("\x1e".join(cases), encoding="utf-8")
    (out / "encoded.txt").write_text("\n".join(" ".join(map(str, e)) for e in enc) + "\n")
    (out / "decoded.txt").write_text("\x1e".join(tok.decode(e, skip_special_tokens=False) for e in enc), encoding="utf-8")
    print(f"{len(cases)} tokenizer strings")


if __name__ == "__main__":
    main()
