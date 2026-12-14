# int4-quant-kernels

Group-wise INT4 weight quantization, plus fused dequantize-and-multiply (W4A16 GEMV) kernels for LLM inference:

- **C++ CPU kernel** (AVX2 with a scalar fallback, OpenMP) behind a small C ABI (`include/int4kern/int4kern.h`)
- **CUDA kernel** (`csrc/cuda/w4a16_gemv.cu`) and a **Triton kernel** (`src/int4kern/triton_kernels.py`), which read the same packed bytes
- **NumPy reference** for quantize, pack and dequantize, and an optional **PyTorch** `Linear` drop-in

The byte layout is specified in [docs/FORMAT.md](docs/FORMAT.md).

## Build and test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DINT4_WERROR=ON && cmake --build build -j
ctest --test-dir build
pip install -e .[dev] && pytest
```

`-DINT4_SANITIZE=ON` builds with ASan and UBSan. Status: ctest passes in both builds, all 96 pytest tests pass, and ruff reports no errors.

## Results (measured)

CPU GEMV, AVX2, 1 thread, group size 128, median of 15 runs (`python bench/bench_cpu.py`):

| Shape (k → n) | fp32 GEMV (BLAS) | int4 fused GEMV | NumPy dequant + GEMV |
|---|---:|---:|---:|
| 4096 → 4096 | baseline | 2.03 ms (3.6x faster) | ~83 ms |
| 4096 → 11008 | baseline | 12.9 ms (1.2x faster) | — |
| 11008 → 4096 | baseline | 4.34 ms (4.9x faster) | — |

- **Memory:** a 4096×4096 weight takes 8.4 MiB in INT4, which is 3.8x smaller than fp16 and 7.6x smaller than fp32.
- **Threads:** on this small VM, 4 OpenMP threads did not help; thread startup cost more than it saved. Set `OMP_NUM_THREADS=1` for single-token GEMV here.
- **GPU:** the CUDA and Triton kernels pass the layout-contract tests, but they were **not benchmarked**, because no GPU was available.

Accuracy: `python bench/accuracy.py` reports relative error and SNR for each group size, in both symmetric and asymmetric modes. Example: for a low-rank-plus-noise matrix at group 32, asymmetric, relative error is about 0.08 and SNR is 21.9 dB. Smaller groups lower the error; storing a zero-point per group (asymmetric) helps when the weights are skewed.

## License

MIT
