import numpy as np
import pytest

from int4kern import (
    VALID_GROUP_SIZES,
    dequantize_ref,
    pack_int4,
    quantize,
    unpack_int4,
)

RNG = np.random.default_rng(0)


def test_pack_unpack_all_nibbles_exact():
    # Every (low, high) pair of codes: 16 x 16 = 256 combinations = every byte value.
    lo, hi = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    q = np.stack([lo.ravel(), hi.ravel()], axis=1).reshape(1, -1).astype(np.uint8)
    packed = pack_int4(q)
    assert packed.shape == (1, 256)
    assert sorted(packed.ravel().tolist()) == list(range(256))
    assert packed[0, 16 * 2 + 1] == 0x12  # (even=2, odd=1): low nibble = even column
    np.testing.assert_array_equal(unpack_int4(packed), q)


def test_pack_rejects_bad_input():
    with pytest.raises(ValueError):
        pack_int4(np.zeros((2, 3), np.uint8))
    with pytest.raises(ValueError):
        pack_int4(np.full((2, 4), 16, np.uint8))


@pytest.mark.parametrize("group_size", VALID_GROUP_SIZES)
@pytest.mark.parametrize("symmetric", [False, True])
def test_round_trip_error_bound(group_size, symmetric):
    w = RNG.standard_normal((64, 512)).astype(np.float32)
    qw = quantize(w, group_size=group_size, symmetric=symmetric)
    err = np.abs(dequantize_ref(qw) - w).reshape(64, -1, group_size)
    s = qw.scales.astype(np.float32)[..., None]
    # Round-to-nearest: |error| <= s/2 (small slack for the fp16 rounding of s,
    # which can push the group extremes slightly outside the representable range).
    bound = 0.5 * s * (1 + 1e-2) + 1e-6
    assert np.all(err <= bound)


def test_relative_error_decreases_with_group_size():
    w = RNG.standard_normal((128, 1024)).astype(np.float32)
    errs = []
    for g in VALID_GROUP_SIZES:
        dq = dequantize_ref(quantize(w, group_size=g))
        errs.append(np.linalg.norm(dq - w) / np.linalg.norm(w))
    assert errs[0] < errs[1] < errs[2] < 0.15


def test_asymmetric_handles_one_sided_groups_better():
    # All-positive weights: asymmetric uses all 16 levels, symmetric wastes half.
    w = RNG.uniform(0.0, 1.0, (32, 256)).astype(np.float32)
    e_asym = np.abs(dequantize_ref(quantize(w, 64, symmetric=False)) - w).mean()
    e_sym = np.abs(dequantize_ref(quantize(w, 64, symmetric=True)) - w).mean()
    assert e_asym < 0.6 * e_sym


def test_symmetric_layout():
    w = RNG.standard_normal((8, 128)).astype(np.float32)
    qw = quantize(w, 32, symmetric=True)
    assert qw.zeros is None and qw.symmetric
    q = unpack_int4(qw.packed).astype(np.int32) - 8
    assert q.min() >= -8 and q.max() <= 7
    # The largest-magnitude weight of each group maps to +-7.
    assert np.all(np.abs(q.reshape(8, 4, 32)).max(axis=-1) == 7)


def test_zero_is_exactly_representable():
    w = RNG.standard_normal((4, 64)).astype(np.float32)
    w[:, ::7] = 0.0
    for sym in (False, True):
        dq = dequantize_ref(quantize(w, 32, symmetric=sym))
        assert np.all(dq[:, ::7] == 0.0)


def test_constant_zero_group():
    w = np.zeros((2, 64), np.float32)
    np.testing.assert_array_equal(dequantize_ref(quantize(w, 32)), w)


@pytest.mark.parametrize("shape,g", [((4, 100), 32), ((4, 96), 64), ((4, 64), 48), ((0, 64), 32)])
def test_invalid_shapes_rejected(shape, g):
    with pytest.raises(ValueError):
        quantize(np.ones(shape, np.float32), group_size=g)


def test_rejects_non_finite_and_non_2d():
    w = np.ones((2, 64), np.float32)
    w[0, 3] = np.nan
    with pytest.raises(ValueError):
        quantize(w, 32)
    with pytest.raises(ValueError):
        quantize(np.ones(64, np.float32), 32)


def test_odd_number_of_rows_ok():
    w = RNG.standard_normal((7, 64)).astype(np.float32)
    assert quantize(w, 32).shape == (7, 64)


@pytest.mark.parametrize("group_size", VALID_GROUP_SIZES)
def test_memory_footprint(group_size):
    n, k = 256, 1024
    w = RNG.standard_normal((n, k)).astype(np.float32)
    asym = quantize(w, group_size)
    sym = quantize(w, group_size, symmetric=True)
    n_groups = n * k // group_size
    assert asym.packed.nbytes == n * k // 2
    assert sym.nbytes == n * k // 2 + 2 * n_groups  # fp16 scales
    assert asym.nbytes == n * k // 2 + 3 * n_groups  # + uint8 zeros
    ratio = w.astype(np.float16).nbytes / asym.nbytes
    assert ratio == pytest.approx(2.0 / (0.5 + 3.0 / group_size))  # 3.37x .. 3.82x
