"""Multi-kernel 2D convolutions used by TimeMixer++ MCM."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class InceptionBlockV1(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_kernels: int = 6,
        stride=1,
    ) -> None:
        super().__init__()
        self.kernels = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=2 * index + 1,
                    padding=index,
                    stride=stride,
                )
                for index in range(num_kernels)
            ]
        )
        for layer in self.kernels:
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor) -> Tensor:
        return torch.stack([layer(x) for layer in self.kernels], dim=-1).mean(-1)


class InceptionTransBlockV1(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_kernels: int = 6,
        stride=1,
    ) -> None:
        super().__init__()
        self.kernels = nn.ModuleList(
            [
                nn.ConvTranspose2d(
                    in_channels,
                    out_channels,
                    kernel_size=2 * index + 1,
                    padding=index,
                    stride=stride,
                )
                for index in range(num_kernels)
            ]
        )
        for layer in self.kernels:
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor, output_size: torch.Size) -> Tensor:
        output = torch.stack([layer(x) for layer in self.kernels], dim=-1).mean(-1)
        target_size = tuple(output_size[-2:])
        if output.shape[-2:] != target_size:
            output = F.interpolate(
                output, size=target_size, mode="bilinear", align_corners=False
            )
        return output
