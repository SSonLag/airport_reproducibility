"""Series decomposition layers adapted from the official TimeMixer release."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class MovingAverage(nn.Module):
    """Centered moving average that preserves the temporal length."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("moving-average kernel_size must be a positive odd integer")
        self.kernel_size = kernel_size
        self.pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: Tensor) -> Tensor:
        padding = (self.kernel_size - 1) // 2
        front = x[:, :1].repeat(1, padding, 1)
        end = x[:, -1:].repeat(1, padding, 1)
        padded = torch.cat((front, x, end), dim=1)
        return self.pool(padded.transpose(1, 2)).transpose(1, 2)


class SeriesDecomposition(nn.Module):
    """Return seasonal/residual and moving-average trend components."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.moving_average = MovingAverage(kernel_size)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        trend = self.moving_average(x)
        return x - trend, trend


class DFTSeriesDecomposition(nn.Module):
    """Retain the strongest non-DC temporal frequencies as seasonality."""

    def __init__(self, top_k: int = 5) -> None:
        super().__init__()
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self.top_k = top_k

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        # The upstream code relies on an implicit FFT dimension. TimeMixer inputs
        # are [B, T, D], so making the intended temporal axis explicit avoids
        # decomposing the embedding dimension when d_model changes.
        spectrum = torch.fft.rfft(x, dim=1)
        amplitude = spectrum.abs()
        non_dc = amplitude[:, 1:, :]
        k = min(self.top_k, non_dc.shape[1])
        if k == 0:
            seasonal = torch.zeros_like(x)
            return seasonal, x
        threshold = torch.topk(non_dc, k, dim=1).values[:, -1:, :]
        keep = amplitude >= threshold
        keep[:, :1, :] = False
        seasonal = torch.fft.irfft(spectrum * keep, n=x.shape[1], dim=1)
        return seasonal, x - seasonal

