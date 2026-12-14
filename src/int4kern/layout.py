"""Host-side layout helpers for the GPU kernels, testable on CPU.

Both GPU kernels consume the *same bytes* as the CPU kernel:

* CUDA (csrc/cuda/w4a16_gemv.cu) reinterprets each packed row as little-endian
  uint32 words; code for column ``8*j + i`` is ``(word[j] >> (4*i)) & 0xF``.
* Triton (int4kern/triton_kernels.py) loads bytes; column ``c`` is
  ``(byte[c // 2] >> ((c % 2) * 4)) & 0xF``.

The functions below re-implement exactly that index/bit arithmetic in NumPy so
tests can verify the layout contract without a GPU.
"""

from __future__ import annotations

import numpy as np

from .quant import QuantizedWeight

NIBBLES_PER_WORD = 8


def to_cuda_layout(qw: QuantizedWeight) -> dict[str, np.ndarray]:
    """Arrays in the form the CUDA launcher expects (no copies of the codes)."""
    n, k = qw.shape
    if k % 32 != 0:
        raise ValueError("CUDA kernel needs k % 32 == 0 (one uint4 load = 32 codes)")
    packed = np.ascontiguousarray(qw.packed)
    return {
        "qweight": packed.view("<u4").reshape(n, k // NIBBLES_PER_WORD),
        "scales": np.ascontiguousarray(qw.scales, dtype=np.float16),
        "zeros": None if qw.zeros is None else np.ascontiguousarray(qw.zeros),
    }


def cuda_unpack(qweight_u32: np.ndarray) -> np.ndarray:
    """Mirror of the CUDA inner loop: shift/mask each nibble out of a uint32."""
    words = np.asarray(qweight_u32, dtype=np.uint32)
    n, nw = words.shape
    codes = np.empty((n, nw, NIBBLES_PER_WORD), dtype=np.uint8)
    for i in range(NIBBLES_PER_WORD):
        codes[:, :, i] = (words >> np.uint32(4 * i)) & np.uint32(0xF)
    return codes.reshape(n, nw * NIBBLES_PER_WORD)


def triton_unpack(packed_u8: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Mirror of the Triton kernel's address/shift arithmetic for columns ``cols``."""
    packed = np.asarray(packed_u8, dtype=np.uint8)
    cols = np.asarray(cols)
    b = packed[:, cols // 2]
    return (b >> ((cols % 2) * 4).astype(np.uint8)) & np.uint8(0xF)
