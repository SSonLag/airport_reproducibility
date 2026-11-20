"""Appendix B (9)-(14), doi:10.1016/j.jairtraman.2026.103091.

Every member of the requested level participates, including zero ratios.
The paper does not specify undefined-input handling: we propagate NaN rather
than silently changing the level membership or regularizing denominators.
"""
from __future__ import annotations

from typing import Iterable
import numpy as np


def metric_vector(actual: np.ndarray, forecast: np.ndarray) -> dict[str, np.ndarray]:
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    if actual.ndim != 2 or actual.shape != forecast.shape or not actual.shape[0]:
        raise ValueError("Average relative metrics require matching nonempty row-by-node arrays")
    error = forecast - actual
    percentage = np.divide(np.abs(error), np.abs(actual),
        out=np.full_like(error, np.nan), where=actual != 0)
    # The paper's factor 100 cancels in Rec/Base; keep fractional MAPE storage.
    return {"MAE": np.abs(error).mean(axis=0),
        "RMSE": np.sqrt(np.square(error).mean(axis=0)),
        "MAPE": percentage.mean(axis=0)}


def relative_ratios(candidate: np.ndarray, base: np.ndarray) -> np.ndarray:
    candidate, base = np.asarray(candidate, dtype=float), np.asarray(base, dtype=float)
    if candidate.shape != base.shape:
        raise ValueError("Candidate and Base metrics must have matching shapes")
    valid = np.isfinite(candidate) & (candidate >= 0) & np.isfinite(base) & (base > 0)
    with np.errstate(over="ignore", invalid="ignore"):
        return np.divide(candidate, base, out=np.full_like(candidate, np.nan), where=valid)


def geometric_mean(values: Iterable[float]) -> tuple[float, int, int]:
    """Return value, defined members, undefined members; never drop members."""
    array = np.asarray(list(values), dtype=float)
    valid = np.isfinite(array) & (array >= 0)
    used, undefined = int(valid.sum()), int((~valid).sum())
    if not array.size or undefined:
        return float("nan"), used, undefined
    if (array == 0).any():
        return 0.0, used, 0
    return float(np.exp(np.log(array).mean())), used, 0


def series_relative_geomean(actual: np.ndarray, base: np.ndarray,
    candidate: np.ndarray, metric: str) -> float:
    base_metrics, candidate_metrics = metric_vector(actual, base), metric_vector(actual, candidate)
    if metric not in base_metrics:
        raise ValueError(metric)
    return geometric_mean(relative_ratios(candidate_metrics[metric], base_metrics[metric]))[0]
