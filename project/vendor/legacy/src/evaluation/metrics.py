"""Evaluation metrics for airport traffic experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd


EPS = 1e-9


def inverse_standardize(
    values: np.ndarray,
    mean: pd.Series | np.ndarray,
    scale: pd.Series | np.ndarray,
) -> np.ndarray:
    """Restore channel-wise standardized forecasts to the original traffic scale."""
    values_arr = np.asarray(values, dtype=float)
    mean_arr = np.asarray(mean, dtype=float).reshape(-1)
    scale_arr = np.asarray(scale, dtype=float).reshape(-1)
    if values_arr.ndim < 1 or values_arr.shape[-1] != len(mean_arr):
        raise ValueError("The last values dimension must match the scaler channel count.")
    if mean_arr.shape != scale_arr.shape:
        raise ValueError("mean and scale must have the same shape.")
    if not np.isfinite(mean_arr).all() or not np.isfinite(scale_arr).all():
        raise ValueError("Scaler statistics must be finite.")
    if np.any(scale_arr <= 0):
        raise ValueError("Every scaler scale must be positive.")
    return values_arr * scale_arr + mean_arr


def regression_metrics(actual: pd.Series | np.ndarray, forecast: pd.Series | np.ndarray) -> dict[str, float]:
    actual_arr = np.asarray(actual, dtype=float)
    forecast_arr = np.asarray(forecast, dtype=float)
    mask = np.isfinite(actual_arr) & np.isfinite(forecast_arr)
    if not mask.any():
        return {
            "n": 0,
            "MSE": np.nan,
            "MAE": np.nan,
            "RMSE": np.nan,
            "WAPE": np.nan,
            "BIAS": np.nan,
        }
    actual_arr = actual_arr[mask]
    forecast_arr = forecast_arr[mask]
    err = forecast_arr - actual_arr
    denom = float(np.sum(np.abs(actual_arr)))
    return {
        "n": int(len(actual_arr)),
        "MSE": float(np.mean(err**2)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "WAPE": np.nan if denom <= EPS else float(np.sum(np.abs(err)) / denom),
        "BIAS": float(np.mean(err)),
    }


def grouped_regression_metrics(
    frame: pd.DataFrame,
    *,
    group_cols: list[str],
    actual_col: str,
    forecast_col: str,
) -> pd.DataFrame:
    rows = []
    for key, group in frame.groupby(group_cols, dropna=False):
        values = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, values))
        row.update(regression_metrics(group[actual_col], group[forecast_col]))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_forecasts(
    frame: pd.DataFrame,
    *,
    actual_col: str,
    forecast_cols: list[str],
    id_cols: dict[str, object] | None = None,
) -> pd.DataFrame:
    rows = []
    for forecast_col in forecast_cols:
        row = dict(id_cols or {})
        row["forecast_col"] = forecast_col
        row.update(regression_metrics(frame[actual_col], frame[forecast_col]))
        rows.append(row)
    return pd.DataFrame(rows)
