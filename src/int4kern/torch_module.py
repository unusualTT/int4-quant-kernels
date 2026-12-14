"""``QuantLinear``: a drop-in INT4 replacement for ``torch.nn.Linear`` (CPU).

Weights are quantized once from an existing ``nn.Linear``; ``forward`` runs the
native fused kernel (or the NumPy reference if the library is not built).
Inference only: no autograd through the quantized weights.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import kernels
from .quant import QuantizedWeight, quantize


class QuantLinear(nn.Module):
    def __init__(self, qweight: QuantizedWeight, bias: torch.Tensor | None = None):
        super().__init__()
        self.out_features, self.in_features = qweight.shape
        self.group_size = qweight.group_size
        self.register_buffer("packed", torch.from_numpy(qweight.packed.copy()))
        self.register_buffer("scales", torch.from_numpy(qweight.scales.copy()))
        zeros = None if qweight.zeros is None else torch.from_numpy(qweight.zeros.copy())
        self.register_buffer("zeros", zeros)
        self.register_buffer("bias", None if bias is None else bias.detach().float().clone())

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 128,
                    symmetric: bool = False) -> QuantLinear:
        w = linear.weight.detach().float().cpu().numpy()
        return cls(quantize(w, group_size=group_size, symmetric=symmetric), linear.bias)

    def qweight(self) -> QuantizedWeight:
        return QuantizedWeight(
            packed=self.packed.numpy(),
            scales=self.scales.numpy(),
            zeros=None if self.zeros is None else self.zeros.numpy(),
            group_size=self.group_size,
        )

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type != "cpu":
            raise NotImplementedError("QuantLinear forward is implemented for CPU tensors only")
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features).to(torch.float32).contiguous().numpy()
        qw = self.qweight()
        y = kernels.gemv(qw, x2[0])[None] if x2.shape[0] == 1 else kernels.gemm(qw, x2)
        out = torch.from_numpy(np.ascontiguousarray(y))
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*lead, self.out_features).to(x.dtype)

    def extra_repr(self) -> str:
        mode = "symmetric" if self.zeros is None else "asymmetric"
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"group_size={self.group_size}, {mode}")
