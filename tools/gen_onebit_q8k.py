"""Q8_K goldens for the Q1_0 and Q2_0 cases in `testdata/quant_q1_0` and
`testdata/quant_q2_0` (written by `gen_q1_0.py` / `gen_q2_0.py`): the
1-bit and ternary decode can take Q8_K activations (one f32 scale per 256
values) instead of Q8_0, so its integer sums run over a whole weight block.
The activation goes through llama.cpp's own `quantize_row_q8_K_ref` from
ggml-base, called through ctypes as `gen_q8k.py` does:

    tools/.venv/bin/python -I tools/gen_onebit_q8k.py \\
        ~/llama.cpp/build/bin/libggml-base.so testdata

Per case directory whose column count is a multiple of 256:

  x_q8_k.bin     x quantized to Q8_K, row by row (292-byte blocks: f32 d,
                 256 int8 qs, 16 int16 bsums)
  out_k.npy      [t, rows]: dequant(X_q8_K) @ deq_w.T in float64, cast to
                 f32, with deq_w gguf-py's dequantization (deq_q1_0.npy /
                 deq_q2_0.npy)
"""

import ctypes
import sys
from pathlib import Path

import numpy as np

Q8K = np.dtype([("d", "<f4"), ("qs", "i1", (256,)), ("bsums", "<i2", (16,))], align=False)


def main():
    lib = ctypes.CDLL(sys.argv[1] if len(sys.argv) > 1 else str(Path.home() / "llama.cpp/build/bin/libggml-base.so"))
    root = Path(sys.argv[2] if len(sys.argv) > 2 else "testdata")
    f = lib.quantize_row_q8_K_ref
    f.restype = None
    f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    assert Q8K.itemsize == 292, Q8K.itemsize

    for sub, deq in [("quant_q1_0", "deq_q1_0.npy"), ("quant_q2_0", "deq_q2_0.npy")]:
        for case in sorted((root / sub).iterdir()):
            x = np.ascontiguousarray(np.load(case / "x.npy"), dtype=np.float32)
            t, n = x.shape
            if n % 256:
                continue
            blocks = np.zeros(t * n // 256 * Q8K.itemsize, np.uint8)
            f(x.ctypes.data, blocks.ctypes.data, t * n)
            (case / "x_q8_k.bin").write_bytes(blocks.tobytes())
            q = blocks.view(Q8K)
            xd = (q["d"][:, None].astype(np.float64) * q["qs"].astype(np.float64)).reshape(t, n)
            wd = np.load(case / deq).astype(np.float64)
            np.save(case / "out_k.npy", (xd @ wd.T).astype(np.float32))
            print(case)


if __name__ == "__main__":
    main()
