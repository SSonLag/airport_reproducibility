"""Reversible instance normalization used by the official TimeMixer model."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class Normalize(nn.Module):
    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        affine: bool = False,
        subtract_last: bool = False,
        non_norm: bool = False,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        self.non_norm = non_norm
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: Tensor, mode: str) -> Tensor:
        if self.non_norm:
            return x
        if mode == "norm":
            dimensions = tuple(range(1, x.ndim - 1))
            if self.subtract_last:
                self.reference = x[:, -1:, :].detach()
            else:
                self.reference = x.mean(dim=dimensions, keepdim=True).detach()
            self.stdev = torch.sqrt(
                x.var(dim=dimensions, keepdim=True, unbiased=False) + self.eps
            ).detach()
            x = (x - self.reference) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x
        if mode == "denorm":
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps**2)
            return x * self.stdev + self.reference
        raise ValueError(f"Unsupported normalization mode: {mode}")

