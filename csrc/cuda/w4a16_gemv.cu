// Fused INT4-weight / FP16-activation GEMV for batch-1 decode.
//
// NOT COMPILED OR EXECUTED IN THIS REPOSITORY'S CI: there is no GPU or nvcc on
// the development machine. Build with -DINT4_WITH_CUDA=ON. The packed layout it
// consumes is verified on CPU by tests/test_layout.py.
//
// Layout (docs/FORMAT.md): row r of the weight matrix is k/2 bytes, read here as
// k/8 little-endian uint32 words. Code for column 8*j + i is
// (word[j] >> (4*i)) & 0xF. Scales are fp16 [n, k/group]; zeros are uint8
// [n, k/group] or nullptr (symmetric, implicit zero-point 8).
//
// Mapping: one warp per output row; blockDim = (32, kRowsPerBlock).
// Each lane loads a uint4 (4 words = 32 codes = 16 bytes) per iteration, so a
// warp issues fully coalesced 512-byte loads. Because group >= 32 and
// group % 32 == 0, the 32 codes of one uint4 share a single scale/zero, which
// is applied once in registers. Lanes reduce with __shfl_xor_sync at the end.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kWarp = 32;
constexpr int kRowsPerBlock = 4;

template <int kGroup>
__global__ void __launch_bounds__(kWarp * kRowsPerBlock)
    w4a16_gemv_kernel(const uint32_t* __restrict__ qweight, const __half* __restrict__ scales,
                      const uint8_t* __restrict__ zeros, const __half* __restrict__ x,
                      __half* __restrict__ y, int n, int k) {
  static_assert(kGroup % 32 == 0, "group must be a multiple of 32");
  const int row = blockIdx.x * kRowsPerBlock + threadIdx.y;
  if (row >= n) return;  // uniform across the warp: all lanes share threadIdx.y

  const int lane = threadIdx.x;
  const int n_groups = k / kGroup;
  const uint4* wrow = reinterpret_cast<const uint4*>(qweight + static_cast<size_t>(row) * (k / 8));
  const __half2* x2 = reinterpret_cast<const __half2*>(x);

  float acc = 0.0f;
  for (int v = lane; v < k / 32; v += kWarp) {
    const uint4 packed = __ldg(wrow + v);
    const int col0 = v * 32;
    const int g = col0 / kGroup;
    const float s = __half2float(scales[static_cast<size_t>(row) * n_groups + g]);
    const float z = zeros ? static_cast<float>(zeros[static_cast<size_t>(row) * n_groups + g])
                          : 8.0f;
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    float part = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const float2 xv = __half22float2(__ldg(x2 + (col0 + 8 * j + i) / 2));
        const float q0 = static_cast<float>((words[j] >> (4 * i)) & 0xFu);
        const float q1 = static_cast<float>((words[j] >> (4 * (i + 1))) & 0xFu);
        part = fmaf(q0 - z, xv.x, part);
        part = fmaf(q1 - z, xv.y, part);
      }
    }
    acc = fmaf(s, part, acc);
  }

#pragma unroll
  for (int offset = kWarp / 2; offset > 0; offset >>= 1)
    acc += __shfl_xor_sync(0xffffffffu, acc, offset);
  if (lane == 0) y[row] = __float2half(acc);
}

template <int kGroup>
cudaError_t launch(const uint32_t* qweight, const __half* scales, const uint8_t* zeros,
                   const __half* x, __half* y, int n, int k, cudaStream_t stream) {
  const dim3 block(kWarp, kRowsPerBlock);
  const dim3 grid((n + kRowsPerBlock - 1) / kRowsPerBlock);
  w4a16_gemv_kernel<kGroup><<<grid, block, 0, stream>>>(qweight, scales, zeros, x, y, n, k);
  return cudaGetLastError();
}

}  // namespace

// Returns 0 on success, -1 on invalid arguments, or a cudaError_t value.
extern "C" int int4k_cuda_w4a16_gemv(const uint32_t* qweight, const __half* scales,
                                     const uint8_t* zeros, const __half* x, __half* y, int n,
                                     int k, int group_size, cudaStream_t stream) {
  if (!qweight || !scales || !x || !y || n <= 0 || k <= 0 || k % group_size != 0) return -1;
  // uint4 loads need 16-byte aligned rows: k/2 bytes per row with k % 32 == 0.
  if (reinterpret_cast<uintptr_t>(qweight) % 16 != 0) return -1;
  switch (group_size) {
    case 32: return static_cast<int>(launch<32>(qweight, scales, zeros, x, y, n, k, stream));
    case 64: return static_cast<int>(launch<64>(qweight, scales, zeros, x, y, n, k, stream));
    case 128: return static_cast<int>(launch<128>(qweight, scales, zeros, x, y, n, k, stream));
    default: return -1;
  }
}
