"""PyPOTS-compatible RevIN for complete forecasting windows."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RevIN(nn.Module):
    def __init__(self, n_features: int, eps: float = 1e-9, affine: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(n_features))
            self.affine_bias = nn.Parameter(torch.zeros(n_features))

    def forward(self, x: Tensor, mode: str) -> Tensor:
        if mode == "norm":
            dimensions = tuple(range(1, x.ndim - 1))
            self.mean = x.mean(dim=dimensions, keepdim=True).detach()
            self.stdev = torch.sqrt(
                x.var(dim=dimensions, keepdim=True, unbiased=False) + self.eps
            ).detach()
            x = (x - self.mean) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x
        if mode == "denorm":
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps)
            return x * self.stdev + self.mean
        raise ValueError(f"Unsupported RevIN mode: {mode}")

