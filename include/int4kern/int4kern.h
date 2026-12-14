/*
 * int4kern: C ABI for group-wise INT4 weight-only (W4A16-style) CPU kernels.
 *
 * Weight layout (see docs/FORMAT.md):
 *   packed : uint8  [n, k/2]      two 4-bit codes per byte, low nibble = even column
 *   scales : uint16 [n, k/group]  IEEE fp16 bit patterns
 *   zeros  : uint8  [n, k/group]  one zero-point per group (0..15), or NULL for
 *                                 the symmetric format (implicit zero-point 8)
 *
 * Dequantized value: w[r, c] = (q[r, c] - z[r, c/group]) * s[r, c/group]
 *
 * All functions return INT4K_OK (0) on success or a positive error code.
 */
#ifndef INT4KERN_INT4KERN_H
#define INT4KERN_INT4KERN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
  INT4K_OK = 0,
  INT4K_ERR_NULL = 1,   /* a required pointer was NULL */
  INT4K_ERR_SHAPE = 2,  /* non-positive dimension or k not a multiple of group */
  INT4K_ERR_GROUP = 3,  /* group size not in {32, 64, 128} */
  INT4K_ERR_ISA = 4     /* requested ISA not supported on this CPU */
};

enum { INT4K_ISA_SCALAR = 0, INT4K_ISA_AVX2 = 1 };

int int4k_version(void);
/* Best ISA supported by the running CPU. */
int int4k_isa_best(void);
/* Currently selected ISA. */
int int4k_isa_get(void);
/* Force an ISA (used by tests to compare code paths). */
int int4k_isa_set(int isa);
/* Number of worker threads (1 when built without OpenMP). */
int int4k_num_threads(void);

/* out[n, k] = dequantized weights (float32). */
int int4k_dequantize(const uint8_t* packed, const uint16_t* scales, const uint8_t* zeros,
                     int64_t n, int64_t k, int64_t group_size, float* out);

/* y[n] = W[n, k] @ x[k], fused dequantization (no weight materialization). */
int int4k_gemv(const uint8_t* packed, const uint16_t* scales, const uint8_t* zeros,
               int64_t n, int64_t k, int64_t group_size, const float* x, float* y);

/* y[m, n] = x[m, k] @ W[n, k]^T. Dequantizes one weight row at a time. */
int int4k_gemm(const uint8_t* packed, const uint16_t* scales, const uint8_t* zeros,
               int64_t n, int64_t k, int64_t group_size, const float* x, int64_t m,
               float* y);

#ifdef __cplusplus
}
#endif

#endif /* INT4KERN_INT4KERN_H */
