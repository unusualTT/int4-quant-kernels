"""CPU-side checks of the packed layout consumed by the CUDA and Triton kernels.

The GPU kernels themselves cannot run here; these tests pin down the host-side
contract (byte order, nibble order, word reinterpretation, group indexing).
"""

import numpy as np
import pytest

from int4kern import quantize, unpack_int4
from int4kern.layout import cuda_unpack, to_cuda_layout, triton_unpack
from int4kern.triton_kernels import HAS_TRITON

RNG = np.random.default_rng(2)


@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_cuda_uint32_view_matches_reference(group_size):
    qw = quantize(RNG.standard_normal((5, 256)).astype(np.float32), group_size)
    lay = to_cuda_layout(qw)
    assert lay["qweight"].dtype == np.dtype("<u4") and lay["qweight"].shape == (5, 32)
    np.testing.assert_array_equal(cuda_unpack(lay["qweight"]), unpack_int4(qw.packed))
    # Shares memory with the packed bytes: no repacking needed for the GPU.
    assert np.shares_memory(lay["qweight"], qw.packed)


def test_cuda_word_nibble_order():
    # Columns 0..7 holding codes 1..8 must form the word 0x87654321.
    q = np.arange(1, 9, dtype=np.uint8).reshape(1, 8)
    from int4kern import pack_int4

    word = pack_int4(q).view("<u4")[0, 0]
    assert word == 0x87654321


def test_cuda_uint4_tile_shares_one_group():
    # One uint4 load covers 32 consecutive columns; for every supported group
    # size those columns must belong to a single group.
    for g in (32, 64, 128):
        cols = np.arange(0, 1024).reshape(-1, 32)
        assert np.all((cols // g).min(axis=1) == (cols // g).max(axis=1))


@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_triton_index_math_matches_reference(group_size):
    qw = quantize(RNG.standard_normal((9, 384)).astype(np.float32), group_size)
    ref = unpack_int4(qw.packed)
    for k0 in range(0, 384, group_size):  # same tiling as the kernel's K loop
        cols = k0 + np.arange(group_size)
        np.testing.assert_array_equal(triton_unpack(qw.packed, cols), ref[:, cols])


def test_triton_import_is_guarded():
    import int4kern.triton_kernels as tk

    assert isinstance(HAS_TRITON, bool)
    if not HAS_TRITON:
        with pytest.raises(RuntimeError):
            tk.w4a16_gemv(None, None, None, None, 32)
