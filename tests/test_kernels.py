import numpy as np
import pytest

from int4kern import QuantizedWeight, dequantize_ref, gemm_ref, kernels, quantize

pytestmark = pytest.mark.skipif(not kernels.native_available(),
                                reason="native library not built")

RNG = np.random.default_rng(1)
ISAS = [kernels.ISA_SCALAR, kernels.ISA_AVX2]


@pytest.fixture(params=ISAS, ids=["scalar", "avx2"])
def isa(request):
    if request.param > kernels.best_isa():
        pytest.skip("ISA not supported on this CPU")
    kernels.set_isa(request.param)
    yield request.param
    kernels.set_isa(kernels.best_isa())


def _gemm_tol(qw, x):
    # Error bound relative to sum_k |w_k x_k| (float32 accumulation).
    return 1e-5 * (np.abs(dequantize_ref(qw)) @ np.abs(x).T).T + 1e-6


@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("n,k", [(1, 128), (7, 256), (33, 384), (64, 1024)])
def test_dequant_bitwise_and_gemv(isa, group_size, symmetric, n, k):
    if k % group_size:
        pytest.skip("k not a multiple of group size")
    w = RNG.standard_normal((n, k)).astype(np.float32)
    qw = quantize(w, group_size, symmetric=symmetric)
    ref = dequantize_ref(qw)
    out = kernels.dequantize(qw)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out.view(np.uint32), ref.view(np.uint32))

    x = RNG.standard_normal(k).astype(np.float32)
    y = kernels.gemv(qw, x)
    exact = ref.astype(np.float64) @ x.astype(np.float64)
    assert np.all(np.abs(y - exact) <= _gemm_tol(qw, x))

    xm = RNG.standard_normal((5, k)).astype(np.float32)
    ym = kernels.gemm(qw, xm)
    assert ym.shape == (5, n)
    np.testing.assert_allclose(ym, gemm_ref(qw, xm), rtol=1e-4, atol=1e-4)


def test_all_fp16_scales_convert_exactly():
    # Code 9 with zero-point 8 dequantizes to exactly the scale: checks the
    # native fp16 -> fp32 conversion for all 65536 bit patterns.
    bits = np.arange(65536, dtype=np.uint16)
    scales = bits.view(np.float16).reshape(-1, 1)
    packed = np.full((65536, 16), 0x99, np.uint8)
    qw = QuantizedWeight(packed, scales, np.full((65536, 1), 8, np.uint8), 32)
    with np.errstate(invalid="ignore", over="ignore"):
        out = kernels.dequantize(qw)[:, 0]
    expect = scales[:, 0].astype(np.float32)
    nan = np.isnan(expect)
    assert np.array_equal(np.isnan(out), nan)
    np.testing.assert_array_equal(out[~nan].view(np.uint32), expect[~nan].view(np.uint32))


def test_native_rejects_bad_metadata():
    qw = quantize(RNG.standard_normal((4, 64)).astype(np.float32), 32)
    bad = QuantizedWeight(qw.packed, qw.scales[:, :1], qw.zeros, 32)
    with pytest.raises(ValueError):
        kernels.dequantize(bad)
    with pytest.raises(ValueError):
        kernels.gemv(qw, np.ones(63, np.float32))
    with pytest.raises(ValueError):
        kernels.gemv(qw, np.ones((2, 64), np.float32))


def test_numpy_fallback_matches_native():
    qw = quantize(RNG.standard_normal((16, 256)).astype(np.float32), 64)
    x = RNG.standard_normal((3, 256)).astype(np.float32)
    np.testing.assert_allclose(kernels.gemm(qw, x, use_native=False), kernels.gemm(qw, x),
                               rtol=1e-4, atol=1e-4)
    assert kernels.gemm(qw, np.zeros((0, 256), np.float32)).shape == (0, 16)


def test_non_contiguous_inputs():
    qw = quantize(RNG.standard_normal((8, 128)).astype(np.float32), 32)
    x = RNG.standard_normal((128, 2)).astype(np.float32)[:, 0]  # strided view
    np.testing.assert_allclose(kernels.gemv(qw, x), gemm_ref(qw, x), rtol=1e-4, atol=1e-4)
