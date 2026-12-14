// Group-wise INT4 CPU kernels: dequantize, fused dequant-GEMV, and GEMM.
//
// Two code paths share one driver: a portable scalar path and an AVX2+FMA
// path compiled with __attribute__((target)) and selected at runtime, so the
// library runs on any x86-64 (or non-x86) CPU without special build flags.
#include "int4kern/int4kern.h"

#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#define INT4K_X86 1
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int kVersion = 100;  // 0.1.0

// Exact IEEE binary16 -> binary32 conversion (handles subnormals, inf, NaN).
inline float half_to_float(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {  // subnormal: renormalize
      exp = 113;  // 127 - 15 + 1
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      bits = sign | (exp << 23) | ((mant & 0x3ffu) << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112) << 23) | (mant << 13);
  }
  return std::bit_cast<float>(bits);
}

struct Weights {
  const uint8_t* packed;
  const uint16_t* scales;
  const uint8_t* zeros;  // nullptr => symmetric, zero-point 8
  int64_t n, k, group;

  int64_t groups() const { return k / group; }
  const uint8_t* row(int64_t r) const { return packed + r * (k / 2); }
  float scale(int64_t r, int64_t g) const { return half_to_float(scales[r * groups() + g]); }
  float zero(int64_t r, int64_t g) const {
    return zeros ? static_cast<float>(zeros[r * groups() + g]) : 8.0f;
  }
};

// ---------------------------------------------------------------- scalar ---

void dequant_row_scalar(const Weights& w, int64_t r, float* out) {
  const uint8_t* p = w.row(r);
  for (int64_t g = 0; g < w.groups(); ++g) {
    const float s = w.scale(r, g), z = w.zero(r, g);
    for (int64_t c = g * w.group; c < (g + 1) * w.group; c += 2) {
      const uint8_t b = p[c / 2];
      out[c] = (static_cast<float>(b & 0x0f) - z) * s;
      out[c + 1] = (static_cast<float>(b >> 4) - z) * s;
    }
  }
}

// sum_c W[r, c] x[c] = sum_g s_g * (sum_{c in g} q_c x_c - z_g * sum_{c in g} x_c)
float dot_row_scalar(const Weights& w, int64_t r, const float* x, const float* xsum) {
  const uint8_t* p = w.row(r);
  float acc = 0.0f;
  for (int64_t g = 0; g < w.groups(); ++g) {
    float d0 = 0.0f, d1 = 0.0f;
    for (int64_t c = g * w.group; c < (g + 1) * w.group; c += 2) {
      const uint8_t b = p[c / 2];
      d0 += static_cast<float>(b & 0x0f) * x[c];
      d1 += static_cast<float>(b >> 4) * x[c + 1];
    }
    acc += w.scale(r, g) * ((d0 + d1) - w.zero(r, g) * xsum[g]);
  }
  return acc;
}

float dot_f32_scalar(const float* a, const float* b, int64_t k) {
  float acc = 0.0f;
  for (int64_t i = 0; i < k; ++i) acc += a[i] * b[i];
  return acc;
}

// ------------------------------------------------------------------ AVX2 ---
#ifdef INT4K_X86

#define INT4K_AVX2 __attribute__((target("avx2,fma")))

// Unpack 16 packed bytes into 32 codes (in column order) as 4 x 8 floats.
INT4K_AVX2 inline void unpack32(const uint8_t* src, __m256 out[4]) {
  const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
  const __m128i mask = _mm_set1_epi8(0x0f);
  const __m128i lo = _mm_and_si128(v, mask);                     // even columns
  const __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);  // odd columns
  const __m128i e0 = _mm_unpacklo_epi8(lo, hi);                  // columns 0..15
  const __m128i e1 = _mm_unpackhi_epi8(lo, hi);                  // columns 16..31
  out[0] = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(e0));
  out[1] = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(e0, 8)));
  out[2] = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(e1));
  out[3] = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(e1, 8)));
}

INT4K_AVX2 inline float hsum(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

INT4K_AVX2 void dequant_row_avx2(const Weights& w, int64_t r, float* out) {
  const uint8_t* p = w.row(r);
  for (int64_t g = 0; g < w.groups(); ++g) {
    const __m256 vs = _mm256_set1_ps(w.scale(r, g));
    const __m256 vz = _mm256_set1_ps(w.zero(r, g));
    for (int64_t c = g * w.group; c < (g + 1) * w.group; c += 32) {
      __m256 q[4];
      unpack32(p + c / 2, q);
      for (int j = 0; j < 4; ++j) {
        // Separate sub and mul (no FMA) so results match the reference bitwise.
        _mm256_storeu_ps(out + c + 8 * j, _mm256_mul_ps(_mm256_sub_ps(q[j], vz), vs));
      }
    }
  }
}

INT4K_AVX2 float dot_row_avx2(const Weights& w, int64_t r, const float* x, const float* xsum) {
  const uint8_t* p = w.row(r);
  __m256 total = _mm256_setzero_ps();
  float correction = 0.0f;
  for (int64_t g = 0; g < w.groups(); ++g) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int64_t c = g * w.group; c < (g + 1) * w.group; c += 32) {
      __m256 q[4];
      unpack32(p + c / 2, q);
      a0 = _mm256_fmadd_ps(q[0], _mm256_loadu_ps(x + c), a0);
      a1 = _mm256_fmadd_ps(q[1], _mm256_loadu_ps(x + c + 8), a1);
      a0 = _mm256_fmadd_ps(q[2], _mm256_loadu_ps(x + c + 16), a0);
      a1 = _mm256_fmadd_ps(q[3], _mm256_loadu_ps(x + c + 24), a1);
    }
    const float s = w.scale(r, g);
    total = _mm256_fmadd_ps(_mm256_set1_ps(s), _mm256_add_ps(a0, a1), total);
    correction += s * w.zero(r, g) * xsum[g];
  }
  return hsum(total) - correction;
}

INT4K_AVX2 float dot_f32_avx2(const float* a, const float* b, int64_t k) {
  __m256 acc = _mm256_setzero_ps();
  int64_t i = 0;
  for (; i + 8 <= k; i += 8)
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
  float s = hsum(acc);
  for (; i < k; ++i) s += a[i] * b[i];
  return s;
}

bool cpu_has_avx2() {
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
#else
bool cpu_has_avx2() { return false; }
#endif

std::atomic<int> g_isa{cpu_has_avx2() ? INT4K_ISA_AVX2 : INT4K_ISA_SCALAR};

struct Kernels {
  void (*dequant_row)(const Weights&, int64_t, float*);
  float (*dot_row)(const Weights&, int64_t, const float*, const float*);
  float (*dot_f32)(const float*, const float*, int64_t);
};

Kernels select_kernels() {
#ifdef INT4K_X86
  if (g_isa.load() == INT4K_ISA_AVX2) return {dequant_row_avx2, dot_row_avx2, dot_f32_avx2};
#endif
  return {dequant_row_scalar, dot_row_scalar, dot_f32_scalar};
}

int validate(const uint8_t* packed, const uint16_t* scales, int64_t n, int64_t k,
             int64_t group) {
  if (!packed || !scales) return INT4K_ERR_NULL;
  if (group != 32 && group != 64 && group != 128) return INT4K_ERR_GROUP;
  if (n <= 0 || k <= 0 || k % group != 0) return INT4K_ERR_SHAPE;
  return INT4K_OK;
}

}  // namespace

extern "C" {

int int4k_version(void) { return kVersion; }
int int4k_isa_best(void) { return cpu_has_avx2() ? INT4K_ISA_AVX2 : INT4K_ISA_SCALAR; }
int int4k_isa_get(void) { return g_isa.load(); }

int int4k_isa_set(int isa) {
  if (isa != INT4K_ISA_SCALAR && isa != INT4K_ISA_AVX2) return INT4K_ERR_ISA;
  if (isa == INT4K_ISA_AVX2 && !cpu_has_avx2()) return INT4K_ERR_ISA;
  g_isa.store(isa);
  return INT4K_OK;
}

int int4k_num_threads(void) {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

int int4k_dequantize(const uint8_t* packed, const uint16_t* scales, const uint8_t* zeros,
                     int64_t n, int64_t k, int64_t group_size, float* out) {
  if (int rc = validate(packed, scales, n, k, group_size)) return rc;
  if (!out) return INT4K_ERR_NULL;
  const Weights w{packed, scales, zeros, n, k, group_size};
  const Kernels kern = select_kernels();
#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < n; ++r) kern.dequant_row(w, r, out + r * k);
  return INT4K_OK;
}

int int4k_gemv(const uint8_t* packed, const uint16_t* scales, const uint8_t* zeros,
               int64_t n, int64_t k, int64_t group_size, const float* x, float* y) {
  return int4k_gemm(packed, scales, zeros, n, k, group_size, x, 1, y);
}

int int4k_gemm(const uint8_t* packed, const uint16_t* scales, const uint8_t* zeros,
               int64_t n, int64_t k, int64_t group_size, const float* x, int64_t m,
               float* y) {
  if (int rc = validate(packed, scales, n, k, group_size)) return rc;
  if (!x || !y) return INT4K_ERR_NULL;
  if (m <= 0) return INT4K_ERR_SHAPE;
  const Weights w{packed, scales, zeros, n, k, group_size};
  const Kernels kern = select_kernels();

  if (m == 1) {
    // Decode path: fused dequant-dot per row; per-group activation sums are
    // shared by all rows and fold the zero-point out of the inner loop.
    std::vector<float> xsum(static_cast<size_t>(w.groups()));
    for (int64_t g = 0; g < w.groups(); ++g) {
      float s = 0.0f;
      for (int64_t c = 0; c < group_size; ++c) s += x[g * group_size + c];
      xsum[g] = s;
    }
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < n; ++r) y[r] = kern.dot_row(w, r, x, xsum.data());
    return INT4K_OK;
  }

  // Batched path: dequantize each weight row once into a thread-local buffer
  // and reuse it for all m activation rows.
#pragma omp parallel
  {
    std::vector<float> row(static_cast<size_t>(k));
#pragma omp for schedule(static)
    for (int64_t r = 0; r < n; ++r) {
      kern.dequant_row(w, r, row.data());
      for (int64_t i = 0; i < m; ++i) y[i * n + r] = kern.dot_f32(row.data(), x + i * k, k);
    }
  }
  return INT4K_OK;
}

}  // extern "C"
