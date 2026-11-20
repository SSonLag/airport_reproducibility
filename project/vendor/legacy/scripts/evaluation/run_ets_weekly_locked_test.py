#!/usr/bin/env python3
"""Run a leakage-safe weekly ETS baseline on the common locked-test panel.

The baseline is ETS(A,N,A): additive error, no trend, and additive weekly
seasonality.  Global smoothing coefficients are selected only on 2022
validation origins.  Each forecast origin then initializes and updates its
states from the immediately preceding 364 observed days.
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WIDE = (
    PROJECT_ROOT
    / "data/processed/low_rank_mint_extension/full/airport/L364_T28/airport_traffic_wide.csv"
)
DEFAULT_REFERENCE = (
    PROJECT_ROOT
    / "outputs/forecasting/low_rank_mint_extension/full/dlinear/airport/seed_2021/oos_predictions.csv"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/forecasting/ets_weekly_locked_test"
DEFAULT_GRID = (0.01, 0.03, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide-input", type=Path, default=DEFAULT_WIDE)
    parser.add_argument("--reference-forecast", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--history-length", type=int, default=364)
    parser.add_argument("--horizon", type=int, default=28)
    parser.add_argument("--season-length", type=int, default=7)
    parser.add_argument("--validation-start", default="2022-01-01")
    parser.add_argument("--validation-end", default="2022-12-31")
    parser.add_argument("--validation-stride", type=int, default=7)
    parser.add_argument("--locked-test-start", default="2025-01-01")
    parser.add_argument("--locked-test-end", default="2026-03-31")
    return parser.parse_args()


def ets_additive_no_trend(
    histories: np.ndarray,
    *,
    horizon: int,
    season_length: int,
    alpha: float,
    gamma: float,
) -> np.ndarray:
    """Forecast a batch of series with ETS(A,N,A).

    ``histories`` has shape [origins, time, series].  Level and weekly
    seasonal states are initialized separately for every origin and series.
    """

    values = np.asarray(histories, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("histories must have shape [origins, time, series].")
    if values.shape[1] < 2 * season_length:
        raise ValueError("At least two full seasons are required.")
    if horizon < 1 or season_length < 1:
        raise ValueError("horizon and season_length must be positive.")
    if not 0.0 < alpha <= 1.0 or not 0.0 < gamma <= 1.0:
        raise ValueError("alpha and gamma must lie in (0, 1].")
    if not np.isfinite(values).all():
        raise ValueError("histories contain non-finite values.")

    first_season = values[:, :season_length, :]
    level = first_season.mean(axis=1)
    seasonals = first_season - level[:, None, :]

    for index in range(season_length, values.shape[1]):
        slot = index % season_length
        previous_seasonal = seasonals[:, slot, :].copy()
        observation = values[:, index, :]
        new_level = alpha * (observation - previous_seasonal) + (1.0 - alpha) * level
        seasonals[:, slot, :] = (
            gamma * (observation - new_level) + (1.0 - gamma) * previous_seasonal
        )
        level = new_level

    forecasts = np.empty(
        (values.shape[0], horizon, values.shape[2]),
        dtype=np.float64,
    )
    next_slot = values.shape[1] % season_length
    for lead_index in range(horizon):
        slot = (next_slot + lead_index) % season_length
        forecasts[:, lead_index, :] = level + seasonals[:, slot, :]
    return forecasts


def metrics(actual: np.ndarray, forecast: np.ndarray) -> dict[str, float]:
    error = np.asarray(forecast, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    denominator = float(np.abs(actual).sum())
    if denominator <= 0.0:
        raise ValueError("WAPE denominator must be positive.")
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "wape": float(np.abs(error).sum() / denominator),
    }


def load_wide(path: Path) -> tuple[pd.DatetimeIndex, list[str], np.ndarray]:
    frame = pd.read_csv(path, parse_dates=["date"])
    if frame["date"].duplicated().any():
        raise ValueError("Wide traffic input contains duplicate dates.")
    frame = frame.sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(frame.pop("date"))
    expected = pd.date_range(dates.min(), dates.max(), freq="D")
    if not dates.equals(expected):
        raise ValueError("Wide traffic input must be a complete daily panel.")
    values = frame.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0.0).any():
        raise ValueError("Traffic values must be finite and non-negative.")
    return dates, list(frame.columns), values


def build_windows(
    dates: pd.DatetimeIndex,
    values: np.ndarray,
    origins: pd.DatetimeIndex,
    *,
    history_length: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    date_to_index = pd.Series(np.arange(len(dates)), index=dates)
    histories = []
    actuals = []
    target_dates = []
    for origin in origins:
        if origin not in date_to_index.index:
            raise ValueError(f"Origin {origin.date()} is absent from the daily panel.")
        index = int(date_to_index.loc[origin])
        if index < history_length or index + horizon > len(values):
            raise ValueError(f"Origin {origin.date()} lacks a complete window.")
        histories.append(values[index - history_length : index])
        actuals.append(values[index : index + horizon])
        target_dates.append(dates[index : index + horizon].to_numpy())
    return np.stack(histories), np.stack(actuals), np.stack(target_dates)


def validation_origins(
    dates: pd.DatetimeIndex,
    *,
    start: str,
    end: str,
    horizon: int,
    stride: int,
) -> pd.DatetimeIndex:
    start_date = pd.Timestamp(start)
    last_origin = pd.Timestamp(end) - pd.Timedelta(days=horizon - 1)
    origins = pd.date_range(start_date, last_origin, freq=f"{stride}D")
    if not origins.isin(dates).all():
        raise ValueError("Validation origins are not fully covered by the daily panel.")
    return pd.DatetimeIndex(origins)


def locked_origins_from_reference(
    path: Path,
    *,
    start: str,
    end: str,
    horizon: int,
) -> tuple[pd.DatetimeIndex, pd.DataFrame]:
    reference = pd.read_csv(
        path,
        usecols=["origin_date", "target_date", "lead", "node_id", "actual"],
        parse_dates=["origin_date", "target_date"],
    )
    reference = reference.loc[
        reference["origin_date"].ge(pd.Timestamp(start))
        & reference["target_date"].le(pd.Timestamp(end))
    ].copy()
    coverage = reference.groupby("origin_date").agg(
        leads=("lead", "nunique"),
        maximum_target=("target_date", "max"),
    )
    complete = coverage.index[coverage["leads"].eq(horizon)]
    reference = reference.loc[reference["origin_date"].isin(complete)].copy()
    origins = pd.DatetimeIndex(reference["origin_date"].unique()).sort_values()
    return origins, reference


def prediction_frame(
    origins: pd.DatetimeIndex,
    target_dates: np.ndarray,
    airports: list[str],
    actual: np.ndarray,
    forecast: np.ndarray,
) -> pd.DataFrame:
    origin_count, horizon, airport_count = actual.shape
    return pd.DataFrame(
        {
            "model": "ets_ana_weekly",
            "seed": "deterministic",
            "hierarchy_level": "airport",
            "node_id": np.tile(np.asarray(airports), origin_count * horizon),
            "origin_date": np.repeat(origins.to_numpy(), horizon * airport_count),
            "target_date": np.repeat(target_dates[:, :, None], airport_count, axis=2).reshape(-1),
            "lead": np.tile(np.repeat(np.arange(1, horizon + 1), airport_count), origin_count),
            "actual": actual.reshape(-1),
            "forecast": forecast.reshape(-1),
        }
    )


def main() -> None:
    args = parse_args()
    if args.history_length < 2 * args.season_length:
        raise ValueError("history-length must contain at least two seasons.")
    if args.validation_stride < 1:
        raise ValueError("validation-stride must be positive.")

    dates, airports, values = load_wide(args.wide_input)
    val_origins = validation_origins(
        dates,
        start=args.validation_start,
        end=args.validation_end,
        horizon=args.horizon,
        stride=args.validation_stride,
    )
    val_history, val_actual, _ = build_windows(
        dates,
        values,
        val_origins,
        history_length=args.history_length,
        horizon=args.horizon,
    )

    grid_rows = []
    tuning_started = time.perf_counter()
    for alpha, gamma in product(DEFAULT_GRID, repeat=2):
        started = time.perf_counter()
        val_forecast = ets_additive_no_trend(
            val_history,
            horizon=args.horizon,
            season_length=args.season_length,
            alpha=alpha,
            gamma=gamma,
        )
        grid_rows.append(
            {
                "alpha": alpha,
                "gamma": gamma,
                **metrics(val_actual, val_forecast),
                "runtime_seconds": time.perf_counter() - started,
            }
        )
    tuning_seconds = time.perf_counter() - tuning_started
    grid = pd.DataFrame(grid_rows).sort_values(
        ["wape", "rmse", "mae", "alpha", "gamma"],
        ignore_index=True,
    )
    best = grid.iloc[0]

    test_origins, reference = locked_origins_from_reference(
        args.reference_forecast,
        start=args.locked_test_start,
        end=args.locked_test_end,
        horizon=args.horizon,
    )
    test_history, test_actual, test_dates = build_windows(
        dates,
        values,
        test_origins,
        history_length=args.history_length,
        horizon=args.horizon,
    )
    inference_started = time.perf_counter()
    test_forecast = ets_additive_no_trend(
        test_history,
        horizon=args.horizon,
        season_length=args.season_length,
        alpha=float(best["alpha"]),
        gamma=float(best["gamma"]),
    )
    inference_seconds = time.perf_counter() - inference_started
    predictions = prediction_frame(
        test_origins,
        test_dates,
        airports,
        test_actual,
        test_forecast,
    )

    key = ["origin_date", "target_date", "lead", "node_id"]
    audit = predictions[key + ["actual"]].merge(
        reference[key + ["actual"]],
        on=key,
        how="outer",
        suffixes=("_ets", "_reference"),
        indicator=True,
        validate="one_to_one",
    )
    if not audit["_merge"].eq("both").all():
        raise ValueError("ETS prediction keys do not match the locked-test reference.")
    maximum_actual_gap = float(
        np.max(np.abs(audit["actual_ets"] - audit["actual_reference"]))
    )
    if maximum_actual_gap > 1e-3:
        raise ValueError("ETS actual values do not match the reference panel.")
    if not np.isfinite(predictions["forecast"]).all():
        raise ValueError("ETS produced non-finite forecasts.")

    overall = metrics(test_actual, test_forecast)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_dir / "ets_locked_test_predictions.csv", index=False)
    grid.to_csv(args.output_dir / "validation_grid.csv", index=False)
    pd.DataFrame([overall]).to_csv(args.output_dir / "metrics.csv", index=False)
    summary = {
        "experiment": "weekly_ets_ana_locked_test",
        "model": "ETS(A,N,A)",
        "season_length": args.season_length,
        "history_length": args.history_length,
        "horizon": args.horizon,
        "validation": {
            "start": args.validation_start,
            "end": args.validation_end,
            "stride_days": args.validation_stride,
            "origins": int(len(val_origins)),
            "grid_size": int(len(grid)),
            "selected_alpha": float(best["alpha"]),
            "selected_gamma": float(best["gamma"]),
            "selected_wape": float(best["wape"]),
            "tuning_seconds": tuning_seconds,
        },
        "locked_test": {
            "configured_start": args.locked_test_start,
            "configured_end": args.locked_test_end,
            "first_origin": str(test_origins.min().date()),
            "last_origin": str(test_origins.max().date()),
            "origins": int(len(test_origins)),
            "airports": len(airports),
            "rows": int(len(predictions)),
            "inference_seconds": inference_seconds,
            **overall,
        },
        "audit": {
            "reference_forecast": str(args.reference_forecast),
            "key_match": True,
            "maximum_actual_gap": maximum_actual_gap,
            "finite_forecasts": True,
            "negative_forecast_count": int((predictions["forecast"] < 0.0).sum()),
        },
    }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
