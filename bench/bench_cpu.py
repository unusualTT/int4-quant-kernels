"""CPU decode (batch-1 GEMV) benchmark for LLM-like layer shapes.

Compares:
  fp32 GEMV          : NumPy/BLAS  W_fp32 @ x
  dequant + GEMV     : NumPy reference dequantize, then BLAS GEMV (unfused)
  int4 fused GEMV    : native C++ kernel, dequantization fused into the dot product

"GB/s" is effective weight traffic: bytes of weight storage read per call / time.

Usage: PYTHONPATH=src python bench/bench_cpu.py [--group-size 128] [--reps 30]
"""

from __future__ import annotations

import argparse
import os
import platform
import time

import numpy as np

from int4kern import backend, dequantize_ref, gemv, native_available, quantize

# (in_features k, out_features n): attention proj, MLP up/gate, MLP down (7B-class).
SHAPES = [(4096, 4096), (4096, 11008), (11008, 4096)]


def bench(fn, reps: int) -> float:
    fn()  # warm-up
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)) * 1e3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--reps", type=int, default=30)
    args = ap.parse_args()
    if not native_available():
        raise SystemExit("native library not built; see README quickstart")

    print(f"CPU: {platform.processor() or platform.machine()}, {os.cpu_count()} logical cores")
    print(f"numpy {np.__version__}, backend {backend()}, group_size {args.group_size}, "
          f"asymmetric, median of {args.reps}")
    print()
    print("| shape (k -> n) | kernel | ms | weight bytes | eff. GB/s | speedup vs fp32 |")
    print("|---|---|---:|---:|---:|---:|")
    rng = np.random.default_rng(0)
    for k, n in SHAPES:
        w = rng.standard_normal((n, k)).astype(np.float32) * 0.02
        x = rng.standard_normal(k).astype(np.float32)
        qw = quantize(w, args.group_size)

        rows = [
            ("fp32 GEMV (NumPy)", lambda w=w, x=x: w @ x, w.nbytes),
            ("dequant + GEMV (NumPy)", lambda qw=qw, x=x: dequantize_ref(qw) @ x, qw.nbytes),
            ("int4 fused GEMV (C++)", lambda qw=qw, x=x: gemv(qw, x), qw.nbytes),
        ]
        base = None
        for name, fn, nbytes in rows:
            ms = bench(fn, args.reps)
            base = base or ms
            print(f"| {k} -> {n} | {name} | {ms:.3f} | {nbytes / 2**20:.1f} MiB | "
                  f"{nbytes / ms / 1e6:.1f} | {base / ms:.2f}x |")

    k, n = SHAPES[0]
    qw = quantize(np.zeros((n, k), np.float32), args.group_size)
    print()
    print(f"Weight storage for {k}x{n}: fp32 {4 * n * k / 2**20:.1f} MiB, "
          f"fp16 {2 * n * k / 2**20:.1f} MiB, int4 {qw.nbytes / 2**20:.2f} MiB "
          f"({2 * n * k / qw.nbytes:.2f}x vs fp16, {4 * n * k / qw.nbytes:.2f}x vs fp32)")


if __name__ == "__main__":
    main()
