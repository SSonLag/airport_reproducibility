"""Statistical baselines corresponding to the upstream model collection."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn


class NaiveRepeat(nn.Module):
    """Repeat the final observation for every forecast step."""

    def __init__(self, pred_len: int) -> None:
        super().__init__()
        self.pred_len = pred_len

    def forward(
        self,
        x: Tensor,
        x_mark_enc: Tensor | None = None,
        x_dec: Tensor | None = None,
        x_mark_dec: Tensor | None = None,
    ) -> Tensor:
        del x_mark_enc, x_dec, x_mark_dec
        if x.ndim != 3:
            raise ValueError("NaiveRepeat expects [batch, time, channels].")
        return x[:, -1:, :].expand(-1, self.pred_len, -1)


class SeasonalNaive(nn.Module):
    """Repeat the most recent seasonal pattern over the forecast horizon."""

    def __init__(self, pred_len: int, season_length: int = 7) -> None:
        super().__init__()
        if pred_len <= 0 or season_length <= 0:
            raise ValueError("pred_len and season_length must be positive.")
        self.pred_len = pred_len
        self.season_length = season_length

    def forward(
        self,
        x: Tensor,
        x_mark_enc: Tensor | None = None,
        x_dec: Tensor | None = None,
        x_mark_dec: Tensor | None = None,
    ) -> Tensor:
        del x_mark_enc, x_dec, x_mark_dec
        if x.ndim != 3:
            raise ValueError("SeasonalNaive expects [batch, time, channels].")
        if x.shape[1] < self.season_length:
            raise ValueError(
                f"Input length {x.shape[1]} is shorter than season_length={self.season_length}."
            )
        pattern = x[:, -self.season_length :, :]
        repeats = (self.pred_len + self.season_length - 1) // self.season_length
        return pattern.repeat(1, repeats, 1)[:, : self.pred_len, :]


class Arima(nn.Module):
    """Per-window, per-channel auto-ARIMA baseline (CPU only and very slow)."""

    def __init__(self, pred_len: int, seasonal: bool = False, season_length: int = 7) -> None:
        super().__init__()
        self.pred_len = pred_len
        self.seasonal = seasonal
        self.season_length = season_length

    def forward(
        self,
        x: Tensor,
        x_mark_enc: Tensor | None = None,
        x_dec: Tensor | None = None,
        x_mark_dec: Tensor | None = None,
    ) -> Tensor:
        del x_mark_enc, x_dec, x_mark_dec
        try:
            import pmdarima as pm
        except ImportError as error:
            raise ImportError("Arima requires the optional 'pmdarima' package.") from error
        values = x.detach().cpu().numpy()
        result = np.empty((values.shape[0], self.pred_len, values.shape[2]), dtype=np.float32)
        for batch in range(values.shape[0]):
            for channel in range(values.shape[2]):
                model = pm.auto_arima(
                    values[batch, :, channel],
                    seasonal=self.seasonal,
                    m=self.season_length if self.seasonal else 1,
                )
                result[batch, :, channel] = model.predict(self.pred_len)
        return torch.as_tensor(result, device=x.device, dtype=x.dtype)


class SeasonalArima(Arima):
    def __init__(self, pred_len: int, season_length: int = 7) -> None:
        super().__init__(pred_len, seasonal=True, season_length=season_length)


class GBRT(nn.Module):
    """Fit a gradient-boosted time trend independently to each input series."""

    def __init__(self, seq_len: int, pred_len: int, random_state: int = 42) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.random_state = random_state

    def forward(
        self,
        x: Tensor,
        x_mark_enc: Tensor | None = None,
        x_dec: Tensor | None = None,
        x_mark_dec: Tensor | None = None,
    ) -> Tensor:
        del x_mark_enc, x_dec, x_mark_dec
        from sklearn.ensemble import GradientBoostingRegressor

        values = x.detach().cpu().numpy()
        train_time = np.arange(self.seq_len).reshape(-1, 1)
        future_time = np.arange(self.seq_len, self.seq_len + self.pred_len).reshape(-1, 1)
        result = np.empty((values.shape[0], self.pred_len, values.shape[2]), dtype=np.float32)
        for batch in range(values.shape[0]):
            for channel in range(values.shape[2]):
                model = GradientBoostingRegressor(random_state=self.random_state)
                model.fit(train_time, values[batch, :, channel])
                result[batch, :, channel] = model.predict(future_time)
        return torch.as_tensor(result, device=x.device, dtype=x.dtype)


Naive_repeat = NaiveRepeat
SArima = SeasonalArima

__all__ = [
    "Arima",
    "GBRT",
    "NaiveRepeat",
    "Naive_repeat",
    "SArima",
    "SeasonalArima",
    "SeasonalNaive",
]
