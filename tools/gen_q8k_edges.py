"""Q8_K edge cases for the activation quantizer (`testdata/q8k_edges`).

Activations a vector quantizer could round differently from llama.cpp's
`quantize_row_q8_K_ref` (from ggml-base, called through ctypes as
`gen_q8k.py` calls it), one 256-value block each:

  - the largest magnitude twice, with both signs (which one sets the scale);
  - an all-zero block;
  - values that land exactly halfway between two levels (ties to even);
  - tiny and large magnitudes, a single non-zero value, negative maxima;
  - random blocks.

    tools/.venv/bin/python -I tools/gen_q8k_edges.py \\
        ~/llama.cpp/build/bin/libggml-base.so testdata/q8k_edges

Writes x.npy ([blocks, 256] f32) and x_q8_k.bin (292-byte blocks: f32 d,
256 int8 qs, 16 int16 bsums; the buffer zeroed first, so an all-zero block's
bsums are zero).
"""

import ctypes
import sys
from pathlib import Path

import numpy as np

Q8K = np.dtype([("d", "<f4"), ("qs", "i1", (256,)), ("bsums", "<i2", (16,))], align=False)


def blocks():
    rng = np.random.default_rng(20261210)
    out = []
    b = rng.normal(size=256).astype(np.float32)
    b[10], b[200] = 3.0, -3.0  # tie: +max first
    out.append(b)
    b = rng.normal(size=256).astype(np.float32)
    b[10], b[200] = -3.0, 3.0  # tie: -max first
    out.append(b)
    out.append(np.zeros(256, np.float32))
    # max 127 -> scale exactly -1 or 1: k + 0.5 lands halfway between levels.
    b = (np.arange(256, dtype=np.float32) % 254 - 126.5).astype(np.float32)
    b[0] = 127.0
    out.append(b)
    b = -b
    out.append(b)
    out.append((rng.normal(size=256) * 1e-30).astype(np.float32))
    out.append((rng.normal(size=256) * 1e30).astype(np.float32))
    b = np.zeros(256, np.float32)
    b[77] = -0.25
    out.append(b)
    b = -np.abs(rng.normal(size=256)).astype(np.float32)
    out.append(b)
    for _ in range(8):
        out.append((rng.normal(size=256) * rng.uniform(0.01, 50)).astype(np.float32))
    return np.stack(out)


def main():
    lib = ctypes.CDLL(sys.argv[1] if len(sys.argv) > 1 else str(Path.home() / "llama.cpp/build/bin/libggml-base.so"))
    root = Path(sys.argv[2] if len(sys.argv) > 2 else "testdata/q8k_edges")
    f = lib.quantize_row_q8_K_ref
    f.restype = None
    f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    assert Q8K.itemsize == 292, Q8K.itemsize
    x = np.ascontiguousarray(blocks(), dtype=np.float32)
    out = np.zeros(x.size // 256 * Q8K.itemsize, np.uint8)
    f(x.ctypes.data, out.ctypes.data, x.size)
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "x.npy", x)
    (root / "x_q8_k.bin").write_bytes(out.tobytes())
    print(root, x.shape)


if __name__ == "__main__":
    main()
