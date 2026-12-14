"""Dispatch to the native C++ library (via ctypes) with a NumPy fallback.

The shared library is looked up in this order:
  1. the path in the ``INT4KERN_LIB`` environment variable,
  2. ``libint4kern.so`` / ``.dylib`` next to this file (copied there by CMake).
Set ``INT4KERN_DISABLE_NATIVE=1`` to force the NumPy fallback.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

from .quant import QuantizedWeight, check_shape, dequantize_ref, gemm_ref

ISA_SCALAR = 0
ISA_AVX2 = 1
_ERRORS = {1: "null pointer", 2: "invalid shape", 3: "invalid group size", 4: "ISA unavailable"}

_u8p = ctypes.POINTER(ctypes.c_uint8)
_u16p = ctypes.POINTER(ctypes.c_uint16)
_f32p = ctypes.POINTER(ctypes.c_float)
_i64 = ctypes.c_int64


def _load() -> ctypes.CDLL | None:
    if os.environ.get("INT4KERN_DISABLE_NATIVE") == "1":
        return None
    candidates = []
    if env := os.environ.get("INT4KERN_LIB"):
        candidates.append(Path(env))
    here = Path(__file__).resolve().parent
    candidates += [here / "libint4kern.so", here / "libint4kern.dylib"]
    for path in candidates:
        if path.is_file():
            lib = ctypes.CDLL(str(path))
            break
    else:
        return None
    common = [_u8p, _u16p, _u8p, _i64, _i64, _i64]
    lib.int4k_dequantize.argtypes = [*common, _f32p]
    lib.int4k_gemv.argtypes = [*common, _f32p, _f32p]
    lib.int4k_gemm.argtypes = [*common, _f32p, _i64, _f32p]
    for name in ("int4k_version", "int4k_isa_best", "int4k_isa_get", "int4k_isa_set",
                 "int4k_num_threads", "int4k_dequantize", "int4k_gemv", "int4k_gemm"):
        getattr(lib, name).restype = ctypes.c_int
    lib.int4k_isa_set.argtypes = [ctypes.c_int]
    return lib


_lib = _load()


def native_available() -> bool:
    return _lib is not None


def backend() -> str:
    """Human-readable name of the active backend."""
    if _lib is None:
        return "numpy"
    isa = "avx2" if _lib.int4k_isa_get() == ISA_AVX2 else "scalar"
    return f"native-{isa} ({_lib.int4k_num_threads()} threads)"


def set_isa(isa: int) -> None:
    """Force the native ISA (ISA_SCALAR or ISA_AVX2); mainly for testing."""
    _check(_require().int4k_isa_set(isa))


def best_isa() -> int:
    return _require().int4k_isa_best()


def _require() -> ctypes.CDLL:
    if _lib is None:
        raise RuntimeError(
            "native library not built; run `cmake -S . -B build && cmake --build build`"
        )
    return _lib


def _check(rc: int) -> None:
    if rc != 0:
        raise ValueError(f"int4kern native error {rc}: {_ERRORS.get(rc, 'unknown')}")


def _ptr(a: np.ndarray, ctype):
    return a.ctypes.data_as(ctypes.POINTER(ctype))


def _weight_args(qw: QuantizedWeight):
    n, k = qw.shape
    check_shape(n, k, qw.group_size)
    packed = np.ascontiguousarray(qw.packed, dtype=np.uint8)
    scales = np.ascontiguousarray(qw.scales, dtype=np.float16).view(np.uint16)
    if scales.shape != (n, k // qw.group_size):
        raise ValueError(f"scales shape {scales.shape} does not match weights")
    zeros = None if qw.zeros is None else np.ascontiguousarray(qw.zeros, dtype=np.uint8)
    keep = (packed, scales, zeros)  # keep arrays alive for the duration of the call
    args = (_ptr(packed, ctypes.c_uint8), _ptr(scales, ctypes.c_uint16),
            None if zeros is None else _ptr(zeros, ctypes.c_uint8), n, k, qw.group_size)
    return keep, args


def dequantize(qw: QuantizedWeight, use_native: bool = True) -> np.ndarray:
    """Dequantize to float32 (n, k). Bitwise identical to :func:`dequantize_ref`."""
    if not (use_native and _lib is not None):
        return dequantize_ref(qw)
    keep, args = _weight_args(qw)
    out = np.empty(qw.shape, dtype=np.float32)
    _check(_lib.int4k_dequantize(*args, _ptr(out, ctypes.c_float)))
    del keep
    return out


def gemm(qw: QuantizedWeight, x: np.ndarray, use_native: bool = True) -> np.ndarray:
    """y = x @ W^T with INT4 weights. ``x`` is (k,) (decode GEMV) or (m, k)."""
    x = np.asarray(x)
    n, k = qw.shape
    if x.shape[-1] != k or x.ndim not in (1, 2):
        raise ValueError(f"activation shape {x.shape} incompatible with weights {qw.shape}")
    if not (use_native and _lib is not None) or (x.ndim == 2 and x.shape[0] == 0):
        return gemm_ref(qw, x)
    xc = np.ascontiguousarray(x, dtype=np.float32)
    keep, args = _weight_args(qw)
    if xc.ndim == 1:
        y = np.empty(n, dtype=np.float32)
        _check(_lib.int4k_gemv(*args, _ptr(xc, ctypes.c_float), _ptr(y, ctypes.c_float)))
    else:
        y = np.empty((xc.shape[0], n), dtype=np.float32)
        _check(_lib.int4k_gemm(*args, _ptr(xc, ctypes.c_float), xc.shape[0],
                               _ptr(y, ctypes.c_float)))
    del keep
    return y


def gemv(qw: QuantizedWeight, x: np.ndarray, use_native: bool = True) -> np.ndarray:
    """Fused dequant-GEMV for batch-1 decode: y[n] = W[n, :] @ x."""
    if np.ndim(x) != 1:
        raise ValueError("gemv expects a 1-D activation vector")
    return gemm(qw, x, use_native=use_native)
