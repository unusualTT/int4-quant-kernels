"""NumPy reference implementation: group-wise INT4 quantization and packing.

This module is the ground truth that the C++, CUDA and Triton kernels are
tested against. See docs/FORMAT.md for the storage layout.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VALID_GROUP_SIZES = (32, 64, 128)
SYMMETRIC_ZERO = 8
_FP16_TINY = float(np.finfo(np.float16).tiny)
_FP16_MAX = float(np.finfo(np.float16).max)


@dataclass(frozen=True)
class QuantizedWeight:
    """INT4 weights for a matrix of shape (n, k) = (out_features, in_features)."""

    packed: np.ndarray  # uint8 [n, k // 2], low nibble = even column
    scales: np.ndarray  # float16 [n, k // group_size]
    zeros: np.ndarray | None  # uint8 [n, k // group_size]; None => symmetric
    group_size: int

    @property
    def shape(self) -> tuple[int, int]:
        n, half_k = self.packed.shape
        return n, 2 * half_k

    @property
    def symmetric(self) -> bool:
        return self.zeros is None

    @property
    def nbytes(self) -> int:
        """Total storage: packed codes + scales (+ zero-points)."""
        extra = 0 if self.zeros is None else self.zeros.nbytes
        return self.packed.nbytes + self.scales.nbytes + extra

    def zeros_or_default(self) -> np.ndarray:
        if self.zeros is not None:
            return self.zeros
        return np.full(self.scales.shape, SYMMETRIC_ZERO, dtype=np.uint8)


def check_shape(n: int, k: int, group_size: int) -> None:
    if group_size not in VALID_GROUP_SIZES:
        raise ValueError(f"group_size must be one of {VALID_GROUP_SIZES}, got {group_size}")
    if n <= 0 or k <= 0:
        raise ValueError(f"matrix dimensions must be positive, got ({n}, {k})")
    if k % group_size != 0:
        raise ValueError(
            f"in_features k={k} must be a multiple of group_size={group_size}; "
            "pad the input dimension before quantizing"
        )


def pack_int4(q: np.ndarray) -> np.ndarray:
    """Pack uint8 codes in [0, 15] of shape (n, k) into (n, k // 2) bytes."""
    q = np.asarray(q)
    if q.ndim != 2 or q.shape[1] % 2 != 0:
        raise ValueError(f"expected a 2-D array with an even number of columns, got {q.shape}")
    if q.size and int(q.max()) > 15:
        raise ValueError("codes must be in [0, 15]")
    q = q.astype(np.uint8)
    return (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)


def unpack_int4(packed: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pack_int4`."""
    packed = np.asarray(packed, dtype=np.uint8)
    n, half_k = packed.shape
    out = np.empty((n, 2 * half_k), dtype=np.uint8)
    out[:, 0::2] = packed & 0x0F
    out[:, 1::2] = packed >> 4
    return out


def quantize(w: np.ndarray, group_size: int = 128, symmetric: bool = False) -> QuantizedWeight:
    """Quantize a float matrix (n, k) to group-wise INT4 along k.

    Asymmetric: s = (max - min) / 15, z = clip(round(-min / s), 0, 15),
                q = clip(round(w / s) + z, 0, 15).  The range always includes 0.
    Symmetric:  s = max|w| / 7, q = clip(round(w / s), -8, 7) + 8 (z = 8 implicit).
    Scales are rounded to float16 *before* computing codes so that the stored
    scale is exactly the one used for quantization. Rounding is half-to-even.
    """
    w = np.asarray(w)
    if w.ndim != 2:
        raise ValueError(f"expected a 2-D weight matrix, got shape {w.shape}")
    n, k = w.shape
    check_shape(n, k, group_size)
    wg = w.astype(np.float32).reshape(n, k // group_size, group_size)
    if not np.isfinite(wg).all():
        raise ValueError("weights contain NaN or Inf")

    if symmetric:
        scale = np.abs(wg).max(axis=-1) / 7.0
    else:
        wmin = np.minimum(wg.min(axis=-1), 0.0)
        wmax = np.maximum(wg.max(axis=-1), 0.0)
        scale = (wmax - wmin) / 15.0
    scales = np.clip(scale, _FP16_TINY, _FP16_MAX).astype(np.float16)
    s = scales.astype(np.float32)[..., None]

    if symmetric:
        q = np.clip(np.round(wg / s), -8, 7) + SYMMETRIC_ZERO
        zeros = None
    else:
        z = np.clip(np.round(-wmin / s[..., 0]), 0, 15)
        q = np.clip(np.round(wg / s) + z[..., None], 0, 15)
        zeros = z.astype(np.uint8)

    packed = pack_int4(q.astype(np.uint8).reshape(n, k))
    return QuantizedWeight(packed=packed, scales=scales, zeros=zeros, group_size=group_size)


def dequantize_ref(qw: QuantizedWeight) -> np.ndarray:
    """Reference dequantization: w = (q - z) * s, computed in float32."""
    n, k = qw.shape
    g = qw.group_size
    q = unpack_int4(qw.packed).astype(np.float32).reshape(n, k // g, g)
    z = qw.zeros_or_default().astype(np.float32)[..., None]
    s = qw.scales.astype(np.float32)[..., None]
    return ((q - z) * s).reshape(n, k)


def gemm_ref(qw: QuantizedWeight, x: np.ndarray) -> np.ndarray:
    """Reference y = x @ W^T for x of shape (k,) or (m, k)."""
    return np.asarray(x, dtype=np.float32) @ dequantize_ref(qw).T
