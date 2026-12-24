"""Goldens for Dory2 (crates/aether/src/model/transformer/dory2.rs, chat.rs).

    tools/.venv/bin/python -I tools/gen_dory2_golden.py MODEL.gguf FLA_NAIVE.py OUT_DIR

- OUT_DIR/chat_multiturn.jsonl: the GGUF's own chat template run by Jinja, as
  transformers' apply_chat_template sets Jinja up, over the conversations of
  chat_multiturn_golden.py, thinking off and on; ids by tokenizer.json (the
  `tokenizers` library) in OUT_DIR.
- OUT_DIR/gdp.json: flash-linear-attention's reference
  `naive_recurrent_gated_delta_product` (fla/ops/gated_delta_product/naive.py)
  over random inputs: 5 tokens, 3 updates each, one head of 8 x 4.
"""

import importlib.util
import json
import sys
from pathlib import Path

import torch
from gguf import GGUFReader
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def module(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def chat(model, out):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    template = env.from_string(GGUFReader(model).fields["tokenizer.chat_template"].contents())
    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    convs = module(Path(__file__).parent / "chat_multiturn_golden.py").CONVERSATIONS
    with open(out / "chat_multiturn.jsonl", "w") as f:
        for conv in convs:
            for think in (False, True):
                text = template.render(messages=conv, add_generation_prompt=True, enable_thinking=think)
                ids = tok.encode(text, add_special_tokens=False).ids
                f.write(json.dumps({"messages": conv, "thinking": think, "text": text, "ids": ids}, ensure_ascii=False) + "\n")


def gdp(fla, out):
    torch.manual_seed(0)
    t, n, kd, vd = 5, 3, 8, 4
    unit = lambda x: x / x.norm(dim=-1, keepdim=True)
    q, k = unit(torch.randn(1, t, 1, kd)), unit(torch.randn(1, t * n, 1, kd))
    v, g, beta = torch.randn(1, t * n, 1, vd), -torch.rand(1, t, 1), torch.rand(1, t * n, 1)
    scale = kd**-0.5
    o, h = module(fla).naive_recurrent_gated_delta_product(q, k, v, g, beta, scale, num_householder=n)
    flat = lambda x: x.flatten().tolist()
    data = {"q": flat(q * scale), "k": flat(k), "v": flat(v), "decay": flat(g.exp()), "beta": flat(beta), "out": flat(o), "state": flat(h)}
    (out / "gdp.json").write_text(json.dumps(data))


if __name__ == "__main__":
    out = Path(sys.argv[3])
    chat(sys.argv[1], out)
    gdp(sys.argv[2], out)
