"""Goldens for the 2-bit Q2_0 format (PrismML's ternary Bonsai models), from
llama.cpp's gguf-py (`gguf.quants.Q2_0` / `Q8_0`):

    tools/.venv/bin/python -I tools/gen_q2_0.py [~/llama.cpp/gguf-py] [testdata/quant_q2_0]

Per case directory `q2_0_{rows}x{cols}_t{tokens}`:

  w_q2_0.bin      the weights as Q2_0 blocks (18 bytes: f16 d, 16 bytes of
                  four 2-bit codes), row-major, from gguf-py's quantizer
  deq_q2_0.npy    [rows, cols] gguf-py's dequantization of them
  x.npy           [t, cols] the activations (f32)
  out.npy         [t, rows] dequant(Q8_0(x)) @ deq_q2_0ᵀ in float64, cast to
                  f32: what a Q2_0 × Q8_0 integer product must give (Q8_0
                  is the activation type llama.cpp pairs with Q2_0)

The quantizer cannot produce code 3 (it scales by the largest absolute
weight, so round(x/d) + 1 stays in 0..=2), but the format has it: the first
block's first byte is overwritten with codes 0, 1, 2, 3 before gguf-py
dequantizes it, so every kernel case also checks +2d.
"""

import sys
from pathlib import Path

gguf_py = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "llama.cpp/gguf-py")
sys.path.insert(0, str(gguf_py))

import numpy as np  # noqa: E402
from gguf import GGMLQuantizationType as T  # noqa: E402
from gguf import quants  # noqa: E402

CASES = [(1, 64, 1), (5, 128, 1), (17, 2048, 3), (8, 6144, 2), (64, 1024, 5), (12, 512, 9)]

# Bits 0..1 = code 0, 2..3 = 1, 4..5 = 2, 6..7 = 3: weights 0..3 of the
# first block decode to -d, 0, +d, +2d.
CODE_THREE = 0xE4


def main():
    root = Path(sys.argv[2] if len(sys.argv) > 2 else "testdata/quant_q2_0")
    rng = np.random.default_rng(20261123)
    for rows, cols, t in CASES:
        case = root / f"q2_0_{rows}x{cols}_t{t}"
        case.mkdir(parents=True, exist_ok=True)
        # Weights in -d..d, so gguf-py's codes are 0, 1 or 2; the first byte
        # is replaced with 0, 1, 2, 3 below.
        w = (rng.standard_normal((rows, cols)) * rng.uniform(0.01, 0.2, (rows, 1))).astype(np.float32)
        w[rng.random((rows, cols)) < 0.01] = 0.0
        wq = quants.quantize(w, T.Q2_0).copy()
        wq[0, 2] = CODE_THREE
        wd = quants.dequantize(wq, T.Q2_0)
        x = (rng.standard_normal((t, cols)) * 2.0).astype(np.float32)
        xd = quants.dequantize(quants.quantize(x, T.Q8_0), T.Q8_0).astype(np.float64)
        (case / "w_q2_0.bin").write_bytes(wq.tobytes())
        np.save(case / "deq_q2_0.npy", wd.astype(np.float32))
        np.save(case / "x.npy", x)
        np.save(case / "out.npy", (xd @ wd.astype(np.float64).T).astype(np.float32))
        print(case)


if __name__ == "__main__":
    main()
