"""Phase-B pooled WAPE: a zero actual total is undefined, including 0/0."""
from __future__ import annotations

import numpy as np


def wape_ratio(error_total: float, actual_total: float) -> float:
    """Divide pooled sums; retain every observation and every positive denominator."""
    numerator, denominator = float(error_total), float(actual_total)
    if not np.isfinite(numerator) or not np.isfinite(denominator):
        raise ValueError("WAPE components must be finite")
    if denominator < 0:
        raise ValueError("WAPE actual total must be nonnegative")
    return float(numerator / denominator) if denominator > 0 else float("nan")


def wape_components(actual: np.ndarray, forecast: np.ndarray) -> tuple[float, float, float]:
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    if actual.shape != forecast.shape:
        raise ValueError("WAPE actual and forecast shapes must match")
    error = float(np.abs(forecast - actual).sum())
    denominator = float(np.abs(actual).sum())
    return error, denominator, wape_ratio(error, denominator)
