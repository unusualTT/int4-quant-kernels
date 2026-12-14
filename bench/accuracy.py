"""Quantization accuracy on random and structured matrices.

Reports, per matrix family / group size / mode:
  weight rel. err : ||W_q - W||_F / ||W||_F
  output rel. err : ||W_q x - W x|| / ||W x||, averaged over 16 Gaussian inputs
  SQNR (dB)       : 20 log10(||W|| / ||W_q - W||)

Usage: PYTHONPATH=src python bench/accuracy.py
"""

from __future__ import annotations

import numpy as np

from int4kern import VALID_GROUP_SIZES, dequantize, quantize

N, K = 1024, 4096


def matrices(rng: np.random.Generator) -> dict[str, np.ndarray]:
    gauss = rng.standard_normal((N, K)).astype(np.float32) * 0.02
    # Heavy-tailed weights (Student-t, 3 dof), a common shape for trained layers.
    heavy = (rng.standard_t(3, (N, K)) * 0.02).astype(np.float32)
    # Gaussian with a few large-magnitude input channels ("outlier features").
    outlier = gauss.copy()
    cols = rng.choice(K, size=K // 100, replace=False)
    outlier[:, cols] *= 20.0
    # Low-rank structure plus noise.
    low_rank = (rng.standard_normal((N, 64)) @ rng.standard_normal((64, K)) * 0.0025
                + gauss * 0.25).astype(np.float32)
    return {"gaussian": gauss, "student-t (3)": heavy, "1% outlier cols": outlier,
            "low-rank + noise": low_rank}


def main() -> None:
    rng = np.random.default_rng(0)
    xs = rng.standard_normal((K, 16)).astype(np.float32)
    print(f"Matrix {N}x{K}; output error averaged over 16 random inputs")
    print()
    print("| matrix | group | mode | weight rel. err | output rel. err | SQNR (dB) |")
    print("|---|---:|---|---:|---:|---:|")
    for name, w in matrices(rng).items():
        y = w @ xs
        for g in VALID_GROUP_SIZES:
            for sym in (False, True):
                wq = dequantize(quantize(w, g, symmetric=sym))
                werr = np.linalg.norm(wq - w) / np.linalg.norm(w)
                yerr = np.mean(np.linalg.norm(wq @ xs - y, axis=0) / np.linalg.norm(y, axis=0))
                mode = "sym" if sym else "asym"
                print(f"| {name} | {g} | {mode} | {werr:.4f} | {yerr:.4f} | "
                      f"{-20 * np.log10(werr):.1f} |")


if __name__ == "__main__":
    main()
