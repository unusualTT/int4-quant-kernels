# INT4 weight format

A weight matrix `W` of shape `(n, k)` (out_features × in_features) is quantized group-wise along `k`.

| Field | dtype | Shape | Meaning |
|---|---|---|---|
| `packed` | uint8 | `(n, k/2)` | two 4-bit codes per byte; column `c` is `(byte[c//2] >> ((c%2)*4)) & 0xF` (low nibble first) |
| `scales` | float16 | `(n, k/group_size)` | one scale per group |
| `zeros` | uint8 | `(n, k/group_size)` | zero-point per group (asymmetric); absent for symmetric, where the zero-point is fixed at 8 |

Dequantization: `w[r, c] = (code[r, c] - zero[r, c // g]) * scale[r, c // g]`.

Valid group sizes: 32, 64, 128. `k` must be a multiple of the group size (and of 32 for the CUDA kernel, which reads each row as little-endian `uint32` words, 8 codes per word).
Rounding is half-to-even. The CPU, CUDA and Triton kernels all read the same bytes, and `int4kern.layout` checks that contract in NumPy, so no GPU is needed.
