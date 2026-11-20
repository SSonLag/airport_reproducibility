"""MRTI, TID, MCM, and MRM layers adapted from PyPOTS TimeMixer++."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import ColAttention, RowAttention
from .inception import InceptionBlockV1, InceptionTransBlockV1


def FFT_for_Period(x: Tensor, k: int = 2) -> tuple[Tensor, Tensor, Tensor]:
    """Find the strongest non-DC periods and their per-sample amplitudes."""
    if x.ndim != 3:
        raise ValueError("FFT_for_Period expects [batch, time, features]")
    spectrum = torch.fft.rfft(x, dim=1)
    frequency = spectrum.abs().mean(dim=(0, 2))
    valid_frequency = frequency[1:]
    resolved_k = min(k, valid_frequency.numel())
    if resolved_k <= 0:
        raise ValueError("At least two time steps are required for period extraction.")
    epsilon = torch.finfo(valid_frequency.dtype).eps
    if valid_frequency.max() <= epsilon:
        # Constant spectra contain only tied zeros after DC removal. Select a
        # fixed low-frequency prefix instead of relying on backend-specific topk ties.
        top_index = torch.arange(
            1, resolved_k + 1, device=x.device, dtype=torch.long
        )
    else:
        top_index = (
            torch.argsort(valid_frequency, descending=True, stable=True)[:resolved_k]
            + 1
        )
    periods = torch.div(x.shape[1], top_index, rounding_mode="floor").clamp_min(1)
    weights = spectrum.abs().mean(dim=-1).index_select(1, top_index)
    return periods, weights, top_index


class MultiScaleSeasonCross(nn.Module):
    """Fine-to-coarse seasonal convolution (MCM)."""

    def __init__(
        self, d_model: int, d_ff: int, num_kernels: int, downsampling_window: int
    ) -> None:
        super().__init__()
        self.cross_conv_season = nn.Sequential(
            InceptionBlockV1(
                d_model,
                d_ff,
                num_kernels=num_kernels,
                stride=(downsampling_window, 1),
            ),
            nn.GELU(),
            InceptionBlockV1(d_ff, d_model, num_kernels=num_kernels),
        )

    def forward(self, seasons: list[Tensor]) -> list[Tensor]:
        batch, channels, _, _ = seasons[0].shape
        out_high = seasons[0]
        out_low = seasons[1]
        outputs = [out_high.permute(0, 2, 3, 1).reshape(batch, -1, channels)]
        for index in range(len(seasons) - 1):
            transferred = self.cross_conv_season(out_high)
            if transferred.shape[-2:] != out_low.shape[-2:]:
                transferred = F.interpolate(
                    transferred,
                    size=out_low.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            out_low = out_low + transferred
            out_high = out_low
            if index + 2 < len(seasons):
                out_low = seasons[index + 2]
            outputs.append(
                out_high.permute(0, 2, 3, 1).reshape(batch, -1, channels)
            )
        return outputs


class MultiScaleTrendCross(nn.Module):
    """Coarse-to-fine trend transposed convolution (MCM)."""

    def __init__(
        self, d_model: int, d_ff: int, num_kernels: int, downsampling_window: int
    ) -> None:
        super().__init__()
        self.cross_trans_conv = InceptionTransBlockV1(
            d_model,
            d_ff,
            num_kernels=num_kernels,
            stride=(downsampling_window, 1),
        )
        self.restore = nn.Sequential(
            nn.GELU(),
            InceptionBlockV1(d_ff, d_model, num_kernels=num_kernels),
        )

    def forward(self, trends: list[Tensor]) -> list[Tensor]:
        batch, channels, _, _ = trends[0].shape
        reversed_trends = list(reversed(trends))
        out_low = reversed_trends[0]
        out_high = reversed_trends[1]
        outputs = [out_low.permute(0, 2, 3, 1).reshape(batch, -1, channels)]
        for index in range(len(reversed_trends) - 1):
            restored = self.cross_trans_conv(out_low, output_size=out_high.size())
            out_high = out_high + self.restore(restored)
            out_low = out_high
            if index + 2 < len(reversed_trends):
                out_high = reversed_trends[index + 2]
            outputs.append(
                out_low.permute(0, 2, 3, 1).reshape(batch, -1, channels)
            )
        return list(reversed(outputs))


class MixerBlock(nn.Module):
    """One TimeMixer++ block containing MRTI, TID, MCM, and MRM."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        top_k: int,
        d_model: int,
        d_ff: int,
        num_kernels: int,
        downsampling_window: int,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.top_k = top_k
        self.layer_norm = nn.LayerNorm(d_model)
        self.row_attn_2d_trend = RowAttention(d_model, d_ff)
        self.col_attn_2d_season = ColAttention(d_model, d_ff)
        self.multi_scale_season_conv = MultiScaleSeasonCross(
            d_model, d_ff, num_kernels, downsampling_window
        )
        self.multi_scale_trend_conv = MultiScaleTrendCross(
            d_model, d_ff, num_kernels, downsampling_window
        )

    @staticmethod
    def time_imaging(x: Tensor, period: int) -> Tensor:
        batch, length, features = x.shape
        padded_length = ((length + period - 1) // period) * period
        if padded_length != length:
            padding = x.new_zeros(batch, padded_length - length, features)
            x = torch.cat((x, padding), dim=1)
        return x.reshape(
            batch, padded_length // period, period, features
        ).permute(0, 3, 1, 2).contiguous()

    def dual_axis_attn(self, image: Tensor) -> tuple[Tensor, Tensor]:
        trend = self.row_attn_2d_trend(image)
        season = self.col_attn_2d_season(image)
        return season, trend

    @staticmethod
    def multi_reso_mixing(period_weight: Tensor, x: Tensor, resolutions: Tensor) -> Tensor:
        weights = F.softmax(period_weight, dim=1)
        weights = weights[:, None, None, :]
        return torch.sum(resolutions * weights, dim=-1) + x

    def forward(self, inputs: list[Tensor]) -> list[Tensor]:
        lengths = [item.shape[1] for item in inputs]
        periods, period_weight, _ = FFT_for_Period(inputs[-1], self.top_k)
        resolution_outputs: list[list[Tensor]] = []
        for period_value in periods.tolist():
            period = int(period_value)
            seasons: list[Tensor] = []
            trends: list[Tensor] = []
            for item in inputs:
                season, trend = self.dual_axis_attn(self.time_imaging(item, period))
                seasons.append(season)
                trends.append(trend)
            mixed_seasons = self.multi_scale_season_conv(seasons)
            mixed_trends = self.multi_scale_trend_conv(trends)
            resolution_outputs.append(
                [
                    (season + trend)[:, :length]
                    for season, trend, length in zip(
                        mixed_seasons, mixed_trends, lengths
                    )
                ]
            )

        outputs = []
        for scale_index, original in enumerate(inputs):
            resolutions = torch.stack(
                [item[scale_index] for item in resolution_outputs], dim=-1
            )
            output = self.multi_reso_mixing(period_weight, original, resolutions)
            outputs.append(self.layer_norm(output))
        return outputs
