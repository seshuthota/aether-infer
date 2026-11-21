"""YaRN rotary-frequency goldens from Hugging Face transformers
(`modeling_rope_utils`'s "yarn" initializer, the one Qwen3 checkpoints with
`rope_scaling.rope_type = "yarn"` use):

    tools/.venv/bin/python -I tools/gen_yarn.py [testdata/rope]

Writes `yarn_<head_dim>_<theta>_<factor>_<orig>.npy`: the head's
`inv_freq` (head_dim / 2 values, f32) followed by the attention factor that
cos and sin are multiplied by. Cases: Bonsai's Qwen3 files (128, 1e6, 4,
8192) and a smaller-theta one.
"""

import sys
from pathlib import Path

import numpy as np
from transformers import PretrainedConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

CASES = [(128, 1_000_000.0, 4.0, 8192), (64, 10_000.0, 8.0, 2048)]


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "testdata/rope")
    root.mkdir(parents=True, exist_ok=True)
    for head_dim, theta, factor, orig in CASES:
        c = PretrainedConfig()
        c.head_dim, c.hidden_size, c.num_attention_heads = head_dim, head_dim * 4, 4
        c.max_position_embeddings, c.partial_rotary_factor = int(orig * factor), 1.0
        c.rope_theta = theta
        c.rope_scaling = {"rope_type": "yarn", "factor": factor, "original_max_position_embeddings": orig}
        c.rope_parameters = dict(c.rope_scaling, rope_theta=theta)
        inv, att = ROPE_INIT_FUNCTIONS["yarn"](c, "cpu")
        out = np.concatenate([inv.double().numpy(), [att]]).astype(np.float32)
        path = root / f"yarn_{head_dim}_{int(theta)}_{int(factor)}_{orig}.npy"
        np.save(path, out)
        print(path)


if __name__ == "__main__":
    main()
