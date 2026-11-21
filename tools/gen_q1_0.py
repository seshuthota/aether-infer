"""Goldens for the 1-bit Q1_0 format (PrismML's Bonsai models), from
llama.cpp's gguf-py (`gguf.quants.Q1_0` / `Q8_0`):

    tools/.venv/bin/python -I tools/gen_q1_0.py [~/llama.cpp/gguf-py] [testdata/quant_q1_0]

Per case directory `q1_0_{rows}x{cols}_t{tokens}`:

  w_q1_0.bin      the weights as Q1_0 blocks (18 bytes: f16 d, 16 bytes of
                  sign bits), row-major, from gguf-py's quantizer
  deq_q1_0.npy    [rows, cols] gguf-py's dequantization of them
  x.npy           [t, cols] the activations (f32)
  out.npy         [t, rows] dequant(Q8_0(x)) @ deq_q1_0ᵀ in float64, cast to
                  f32: what a Q1_0 × Q8_0 integer product must give (Q8_0
                  is the activation type llama.cpp pairs with Q1_0)
"""

import sys
from pathlib import Path

gguf_py = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "llama.cpp/gguf-py")
sys.path.insert(0, str(gguf_py))

import numpy as np  # noqa: E402
from gguf import GGMLQuantizationType as T  # noqa: E402
from gguf import quants  # noqa: E402

CASES = [(1, 128, 1), (5, 256, 1), (17, 2048, 3), (8, 6144, 2), (64, 1024, 5), (12, 512, 9)]


def main():
    root = Path(sys.argv[2] if len(sys.argv) > 2 else "testdata/quant_q1_0")
    rng = np.random.default_rng(20261122)
    for rows, cols, t in CASES:
        case = root / f"q1_0_{rows}x{cols}_t{t}"
        case.mkdir(parents=True, exist_ok=True)
        # Weights with a varying scale per row, some exact zeros (bit set:
        # gguf-py maps x >= 0 to +d).
        w = (rng.standard_normal((rows, cols)) * rng.uniform(0.01, 0.2, (rows, 1))).astype(np.float32)
        w[rng.random((rows, cols)) < 0.01] = 0.0
        wq = quants.quantize(w, T.Q1_0)
        wd = quants.dequantize(wq, T.Q1_0)
        x = (rng.standard_normal((t, cols)) * 2.0).astype(np.float32)
        xd = quants.dequantize(quants.quantize(x, T.Q8_0), T.Q8_0).astype(np.float64)
        (case / "w_q1_0.bin").write_bytes(wq.tobytes())
        np.save(case / "deq_q1_0.npy", wd.astype(np.float32))
        np.save(case / "x.npy", x)
        np.save(case / "out.npy", (xd @ wd.astype(np.float64).T).astype(np.float32))
        print(case)


if __name__ == "__main__":
    main()
