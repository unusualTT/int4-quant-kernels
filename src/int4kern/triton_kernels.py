"""Triton W4A16 GEMV kernel (decode, batch 1). Optional: needs triton + a CUDA GPU.

NOT EXECUTED IN THIS REPOSITORY'S TESTS: development and CI machines have no
GPU. The host-side layout this kernel assumes is verified on CPU by
tests/test_layout.py via :func:`int4kern.layout.triton_unpack`.

Design: each program computes BLOCK_N output rows. It walks K in tiles of
BLOCK_K (= group size, so every tile has one scale/zero per row), loads the
packed bytes, extracts nibbles with shift/mask, applies (q - z) * s in fp32
registers and accumulates the dot product with the fp16 activation tile.
"""

from __future__ import annotations

try:  # pragma: no cover - exercised only where triton is installed
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:  # pragma: no cover

    @triton.jit
    def _w4a16_gemv_kernel(
        qweight_ptr,  # uint8 [N, K // 2]
        scales_ptr,  # fp16  [N, K // GROUP]
        zeros_ptr,  # uint8 [N, K // GROUP] (ignored if not HAS_ZEROS)
        x_ptr,  # fp16  [K]
        y_ptr,  # fp16  [N]
        N,
        K,
        GROUP: tl.constexpr,
        HAS_ZEROS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        n_groups = K // GROUP
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, K, GROUP):
            cols = k0 + tl.arange(0, GROUP)
            # Column c lives in byte c // 2; even columns in the low nibble.
            b = tl.load(
                qweight_ptr + rows[:, None] * (K // 2) + (cols[None, :] // 2),
                mask=rmask[:, None],
                other=0,
            )
            q = ((b >> ((cols[None, :] % 2) * 4)) & 0xF).to(tl.float32)
            g = k0 // GROUP
            s = tl.load(scales_ptr + rows * n_groups + g, mask=rmask, other=0.0).to(tl.float32)
            if HAS_ZEROS:
                z = tl.load(zeros_ptr + rows * n_groups + g, mask=rmask, other=0).to(tl.float32)
            else:
                z = tl.full((BLOCK_N,), 8.0, dtype=tl.float32)
            x = tl.load(x_ptr + cols).to(tl.float32)
            dot = tl.sum(q * x[None, :], axis=1) - z * tl.sum(x, axis=0)
            acc += s * dot
        tl.store(y_ptr + rows, acc.to(tl.float16), mask=rmask)


def w4a16_gemv(qweight, scales, zeros, x, group_size: int, block_n: int = 16):
    """Launch the Triton kernel on CUDA torch tensors; returns fp16 [N]."""
    if not HAS_TRITON:
        raise RuntimeError("triton is not installed")
    import torch  # local import: torch is optional for the package

    n, half_k = qweight.shape
    k = 2 * half_k
    if k % group_size != 0 or x.numel() != k:
        raise ValueError("shape mismatch between weights, group size and activation")
    if not (qweight.is_cuda and scales.is_cuda and x.is_cuda):
        raise ValueError("triton kernel expects CUDA tensors")
    y = torch.empty(n, dtype=torch.float16, device=x.device)
    grid = (triton.cdiv(n, block_n),)
    _w4a16_gemv_kernel[grid](
        qweight, scales, zeros if zeros is not None else scales, x, y, n, k,
        GROUP=group_size, HAS_ZEROS=zeros is not None, BLOCK_N=block_n,
    )
    return y
