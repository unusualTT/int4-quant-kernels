import numpy as np
import pytest

torch = pytest.importorskip("torch")

from int4kern import dequantize_ref  # noqa: E402
from int4kern.torch_module import QuantLinear  # noqa: E402


@pytest.mark.parametrize("group_size", [32, 128])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("batch_shape", [(1,), (3,), (2, 5)])
def test_quant_linear_matches_fp32_within_bounds(group_size, symmetric, batch_shape):
    torch.manual_seed(0)
    lin = torch.nn.Linear(512, 96, bias=True)
    qlin = QuantLinear.from_linear(lin, group_size=group_size, symmetric=symmetric)
    x = torch.randn(*batch_shape, 512)
    y_ref, y = lin(x).detach(), qlin(x)
    assert y.shape == y_ref.shape and y.dtype == torch.float32

    rel = (torch.linalg.norm(y - y_ref) / torch.linalg.norm(y_ref)).item()
    assert rel < 0.12  # INT4 quantization noise, not a kernel bug

    # Against the dequantized weights the result must be numerically exact.
    w_dq = torch.from_numpy(dequantize_ref(qlin.qweight()))
    y_dq = x @ w_dq.T + lin.bias.detach()
    torch.testing.assert_close(y, y_dq, rtol=1e-4, atol=1e-4)


def test_quant_linear_buffers_and_state_dict():
    lin = torch.nn.Linear(256, 64, bias=False)
    qlin = QuantLinear.from_linear(lin, group_size=64)
    sd = qlin.state_dict()
    assert sd["packed"].dtype == torch.uint8 and sd["packed"].shape == (64, 128)
    assert sd["scales"].dtype == torch.float16 and sd["scales"].shape == (64, 4)
    fp16_bytes = 256 * 64 * 2
    qbytes = sum(t.numel() * t.element_size() for t in sd.values())
    assert fp16_bytes / qbytes > 3.5
    assert "group_size=64" in repr(qlin)
    assert np.isfinite(qlin(torch.randn(256)).numpy()).all()
