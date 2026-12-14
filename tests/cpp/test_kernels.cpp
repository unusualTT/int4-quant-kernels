// Self-contained C++ tests for the int4kern C ABI (run via ctest).
#include "int4kern/int4kern.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__,      \
                   __LINE__, #cond);                                   \
      ++g_failures;                                                    \
    }                                                                  \
  } while (0)

struct Case {
  int64_t n, k, group;
  std::vector<uint8_t> q;        // unpacked codes [n, k]
  std::vector<uint8_t> packed;   // [n, k/2]
  std::vector<uint16_t> scales;  // fp16 bits [n, k/group]
  std::vector<uint8_t> zeros;    // [n, k/group]
  std::vector<float> scales_f;   // same scales as float
};

Case make_case(int64_t n, int64_t k, int64_t group, uint32_t seed) {
  std::mt19937 rng(seed);
  Case c{n, k, group, {}, {}, {}, {}, {}};
  c.q.resize(static_cast<size_t>(n * k));
  for (auto& v : c.q) v = static_cast<uint8_t>(rng() & 0xf);
  c.packed.resize(static_cast<size_t>(n * k / 2));
  for (int64_t i = 0; i < n * k / 2; ++i)
    c.packed[i] = static_cast<uint8_t>(c.q[2 * i] | (c.q[2 * i + 1] << 4));
  // fp16 scales 2^e * (1 + m/1024) built from bits so the float value is exact.
  const int64_t ng = n * k / group;
  for (int64_t i = 0; i < ng; ++i) {
    const uint16_t exp = static_cast<uint16_t>(8 + rng() % 8);  // 2^-7 .. 2^0
    const uint16_t mant = static_cast<uint16_t>(rng() & 0x3ff);
    c.scales.push_back(static_cast<uint16_t>((exp << 10) | mant));
    c.scales_f.push_back(std::ldexp(1.0f + mant / 1024.0f, exp - 15));
    c.zeros.push_back(static_cast<uint8_t>(rng() & 0xf));
  }
  return c;
}

float ref_weight(const Case& c, int64_t r, int64_t col, bool symmetric) {
  const int64_t g = r * (c.k / c.group) + col / c.group;
  const float z = symmetric ? 8.0f : static_cast<float>(c.zeros[g]);
  return (static_cast<float>(c.q[r * c.k + col]) - z) * c.scales_f[g];
}

void test_dequant_and_gemv(int isa, int64_t n, int64_t k, int64_t group, bool symmetric) {
  if (int4k_isa_set(isa) != INT4K_OK) return;  // ISA unavailable on this CPU
  Case c = make_case(n, k, group, static_cast<uint32_t>(n * 31 + k + group));
  const uint8_t* zeros = symmetric ? nullptr : c.zeros.data();

  std::vector<float> w(static_cast<size_t>(n * k));
  CHECK(int4k_dequantize(c.packed.data(), c.scales.data(), zeros, n, k, group, w.data()) ==
        INT4K_OK);
  bool exact = true;
  for (int64_t r = 0; r < n; ++r)
    for (int64_t col = 0; col < k; ++col) {
      const float expect = ref_weight(c, r, col, symmetric);
      exact &= std::memcmp(&w[r * k + col], &expect, sizeof(float)) == 0;
    }
  CHECK(exact);

  std::mt19937 rng(7);
  std::normal_distribution<float> dist;
  const int64_t m = 3;
  std::vector<float> x(static_cast<size_t>(m * k));
  for (auto& v : x) v = dist(rng);

  std::vector<float> y(static_cast<size_t>(n)), ym(static_cast<size_t>(m * n));
  CHECK(int4k_gemv(c.packed.data(), c.scales.data(), zeros, n, k, group, x.data(), y.data()) ==
        INT4K_OK);
  CHECK(int4k_gemm(c.packed.data(), c.scales.data(), zeros, n, k, group, x.data(), m,
                   ym.data()) == INT4K_OK);
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t r = 0; r < n; ++r) {
      double ref = 0.0, mag = 0.0;
      for (int64_t col = 0; col < k; ++col) {
        const double p = static_cast<double>(w[r * k + col]) * x[i * k + col];
        ref += p;
        mag += std::fabs(p);
      }
      const double tol = 1e-5 * mag + 1e-6;
      CHECK(std::fabs(ym[i * n + r] - ref) <= tol);
      if (i == 0) CHECK(std::fabs(y[r] - ref) <= tol);
    }
  }
}

void test_errors() {
  Case c = make_case(4, 64, 32, 1);
  std::vector<float> out(4 * 64), x(64), y(4);
  const uint8_t* p = c.packed.data();
  const uint16_t* s = c.scales.data();
  CHECK(int4k_dequantize(nullptr, s, nullptr, 4, 64, 32, out.data()) == INT4K_ERR_NULL);
  CHECK(int4k_dequantize(p, s, nullptr, 4, 64, 32, nullptr) == INT4K_ERR_NULL);
  CHECK(int4k_dequantize(p, s, nullptr, 4, 64, 48, out.data()) == INT4K_ERR_GROUP);
  CHECK(int4k_dequantize(p, s, nullptr, 4, 48, 32, out.data()) == INT4K_ERR_SHAPE);
  CHECK(int4k_dequantize(p, s, nullptr, 0, 64, 32, out.data()) == INT4K_ERR_SHAPE);
  CHECK(int4k_gemv(p, s, nullptr, 4, 64, 32, nullptr, y.data()) == INT4K_ERR_NULL);
  CHECK(int4k_gemm(p, s, nullptr, 4, 64, 32, x.data(), 0, y.data()) == INT4K_ERR_SHAPE);
  CHECK(int4k_isa_set(42) == INT4K_ERR_ISA);
}

void test_all_nibbles() {
  // One row with every code 0..15 in both nibble positions, scale 1.0, zero 0.
  int4k_isa_set(int4k_isa_best());
  std::vector<uint8_t> packed(16);
  for (int i = 0; i < 16; ++i) packed[i] = static_cast<uint8_t>(i | ((15 - i) << 4));
  const uint16_t one = 0x3c00;  // fp16 1.0
  const uint8_t zero = 0;
  std::vector<float> out(32);
  CHECK(int4k_dequantize(packed.data(), &one, &zero, 1, 32, 32, out.data()) == INT4K_OK);
  for (int i = 0; i < 16; ++i) {
    CHECK(out[2 * i] == static_cast<float>(i));
    CHECK(out[2 * i + 1] == static_cast<float>(15 - i));
  }
}

}  // namespace

int main() {
  std::printf("int4kern v%d, best ISA %d, threads %d\n", int4k_version(), int4k_isa_best(),
              int4k_num_threads());
  for (int isa : {INT4K_ISA_SCALAR, INT4K_ISA_AVX2})
    for (int64_t group : {32, 64, 128})
      for (bool sym : {false, true}) {
        test_dequant_and_gemv(isa, 7, 256, group, sym);
        test_dequant_and_gemv(isa, 33, 384, group, sym);
      }
  test_errors();
  test_all_nibbles();
  if (g_failures) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("all C++ tests passed\n");
  return 0;
}
