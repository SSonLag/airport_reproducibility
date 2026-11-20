#!/usr/bin/env python3
"""Run a reproducible lightweight SPRINT imputation experiment.

The Logan ArcGIS snapshot is assessed for SPRINT tensor readiness. Because it
contains location-level aggregate observations rather than continuous
intraday series, the executable benchmark uses a traffic-shaped synthetic
``day × link × interval`` tensor and records that distinction in the outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.imputation.sprint import (  # noqa: E402
    SPRINTConfig,
    SPRINTImputer,
    generate_missing_mask,
)

UPSTREAM_REPOSITORY = "https://github.com/ashishbhaskar/SPRINT"
UPSTREAM_COMMIT = "0292c34a6e414eddb44490de6151807415fb6ac1"
DEFAULT_LOGAN_CSV = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "LOGAN_CITY_COUNCIL"
    / "traffic_counts"
    / "logan_city_council_traffic_counts_2026-07-29.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--links", type=int, default=50)
    parser.add_argument("--intervals", type=int, default=16)
    parser.add_argument(
        "--missing-type",
        choices=("RM", "NM", "BM", "MM", "MM2"),
        default="RM",
    )
    parser.add_argument("--missing-rate", type=float, default=0.1)
    parser.add_argument("--validation-rate", type=float, default=0.1)
    parser.add_argument("--ranks", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--hy1", type=float, nargs="+", default=[0.01])
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--block-window", type=int, default=6)
    parser.add_argument("--logan-csv", type=Path, default=DEFAULT_LOGAN_CSV)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs",
    )
    return parser.parse_args()


def synthetic_traffic_tensor(
    days: int,
    links: int,
    intervals: int,
    seed: int,
) -> np.ndarray:
    """Build a count tensor with day, road, and AM/PM peak structure."""

    if min(days, links, intervals) < 2:
        raise ValueError("Synthetic tensor dimensions must all be at least 2.")
    rng = np.random.default_rng(seed)
    time_grid = np.linspace(0.0, 1.0, intervals)
    morning = np.exp(-0.5 * ((time_grid - 0.27) / 0.10) ** 2)
    evening = np.exp(-0.5 * ((time_grid - 0.72) / 0.12) ** 2)
    midday = np.exp(-0.5 * ((time_grid - 0.50) / 0.25) ** 2)
    interval_factors = np.stack(
        [0.35 + morning, 0.35 + evening, 0.25 + midday],
        axis=1,
    )

    day_index = np.arange(days)
    weekday = (day_index % 7) < 5
    day_factors = np.stack(
        [
            0.85 + 0.25 * weekday,
            0.90 + 0.15 * np.sin(2 * np.pi * day_index / 7),
            0.80 + 0.20 * np.cos(2 * np.pi * day_index / max(days, 7)),
        ],
        axis=1,
    )
    link_scale = rng.lognormal(mean=0.0, sigma=0.35, size=(links, 1))
    link_mix = rng.uniform(0.55, 1.45, size=(links, 3))
    link_factors = link_scale * link_mix
    mean = 25.0 + 180.0 * np.einsum(
        "dr,lr,tr->dlt",
        day_factors,
        link_factors,
        interval_factors,
        optimize=True,
    )
    return rng.poisson(np.maximum(mean, 1.0)).astype(float)


def regression_metrics(
    truth: np.ndarray,
    estimate: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float | int]:
    actual = truth[mask]
    predicted = estimate[mask]
    difference = predicted - actual
    rmse = float(np.sqrt(np.mean(np.square(difference))))
    mae = float(np.mean(np.abs(difference)))
    nonzero = actual != 0
    mape = (
        float(np.mean(np.abs(difference[nonzero] / actual[nonzero])) * 100)
        if np.any(nonzero)
        else float("nan")
    )
    denominator = float(np.sum(np.square(actual - actual.mean())))
    r2 = (
        float(1.0 - np.sum(np.square(difference)) / denominator)
        if denominator > 0
        else float("nan")
    )
    geh_denominator = actual + predicted
    valid_geh = geh_denominator > 0
    geh = np.sqrt(
        2.0
        * np.square(difference[valid_geh])
        / geh_denominator[valid_geh]
    )
    return {
        "cells": int(mask.sum()),
        "rmse": rmse,
        "mae": mae,
        "mape_percent": mape,
        "r2": r2,
        "geh_below_5_percent": float(np.mean(geh < 5.0) * 100),
    }


def assess_logan_readiness(path: Path) -> dict[str, object]:
    """Assess whether the downloaded Logan snapshot can form a SPRINT tensor."""

    report: dict[str, object] = {
        "path": str(path),
        "exists": path.is_file(),
        "sprint_ready": False,
        "required_structure": ["day", "link", "intraday_interval", "traffic_count"],
    }
    if not path.is_file():
        report["reason"] = "The downloaded Logan CSV was not found."
        return report

    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    aadt_date = pd.to_datetime(frame.get("AADT_DATE"), errors="coerce", utc=True)
    rows_2022 = int((aadt_date.dt.year == 2022).sum())
    dates_2022 = int(aadt_date[aadt_date.dt.year == 2022].dt.date.nunique())
    available_aggregate_fields = [
        field
        for field in (
            "AADT",
            "AAWT",
            "VOL1",
            "VOL2",
            "AM_PEAK",
            "PM_PEAK",
            "SPEED_AVG",
        )
        if field in frame.columns
    ]
    report.update(
        {
            "records": int(len(frame)),
            "columns": int(len(frame.columns)),
            "rows_with_aadt_date_in_2022": rows_2022,
            "distinct_aadt_dates_in_2022": dates_2022,
            "available_aggregate_fields": available_aggregate_fields,
            "intraday_interval_column_present": False,
            "repeated_daily_link_panel_present": False,
            "reason": (
                "The ArcGIS layer contains one location/campaign aggregate row, "
                "not a continuous day × link × intraday-interval panel."
            ),
        }
    )
    return report


def json_ready(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def main() -> int:
    args = parse_args()
    shape = (args.days, args.links, args.intervals)
    if any(rank > min(shape) for rank in args.ranks):
        raise ValueError(
            f"Ranks {args.ranks} must not exceed the smallest dimension {min(shape)}."
        )
    prior_weights = tuple(
        np.linspace(0.6, 0.8, num=len(args.ranks)).round(6).tolist()
    )
    config = SPRINTConfig(
        ranks=tuple(args.ranks),
        max_iter=args.max_iter,
        hy1_values=tuple(args.hy1),
        prior_weights=prior_weights,
        validation_rate=args.validation_rate,
        batch_percentages=(50, 70, 100),
        learning_power=1.0,
        spline_smoothing=1e-5,
        eval_every=max(10, min(50, args.max_iter // 5)),
        random_state=args.seed,
    )

    complete = synthetic_traffic_tensor(*shape, seed=args.seed)
    if args.missing_type in {"MM", "MM2"}:
        component_count = 2 if args.missing_type == "MM" else 3
        missing_rate: float | tuple[float, ...] = tuple(
            args.missing_rate for _ in range(component_count)
        )
    else:
        missing_rate = args.missing_rate
    test_mask = generate_missing_mask(
        complete,
        args.missing_type,
        missing_rate,
        block_window=args.block_window,
        random_state=args.seed + 11,
    )
    corrupted = complete.copy()
    corrupted[test_mask] = np.nan

    started = time.perf_counter()
    result = SPRINTImputer(config).fit_transform(corrupted)
    runtime_seconds = time.perf_counter() - started
    test_metrics = regression_metrics(complete, result.imputed, test_mask)
    validation_metrics = regression_metrics(
        complete,
        result.reconstruction,
        result.validation_mask,
    )
    observed_unchanged = bool(
        np.array_equal(
            result.imputed[result.observed_mask],
            corrupted[result.observed_mask],
        )
    )

    output_root = args.output_root.resolve()
    table_dir = output_root / "tables" / "sprint_imputation"
    forecast_dir = output_root / "forecasting" / "sprint_imputation"
    report_dir = output_root / "reports" / "sprint_imputation"
    for directory in (table_dir, forecast_dir, report_dir):
        directory.mkdir(parents=True, exist_ok=True)

    readiness = assess_logan_readiness(args.logan_csv.resolve())
    summary = {
        "implementation": {
            "name": "SPRINT adapted CPU implementation",
            "upstream_repository": UPSTREAM_REPOSITORY,
            "upstream_commit": UPSTREAM_COMMIT,
        },
        "experiment": {
            "data": "traffic-shaped synthetic tensor",
            "shape": list(shape),
            "missing_type": args.missing_type,
            "requested_missing_rate": missing_rate,
            "realized_missing_rate": float(test_mask.mean()),
            "seed": args.seed,
            "runtime_seconds": runtime_seconds,
        },
        "config": {
            key: value
            for key, value in vars(config).items()
        },
        "selection": {
            "best_rank": result.best_rank,
            "best_hy1": result.best_hy1,
            "stage": result.stage,
            "validation_rmse": result.validation_rmse,
        },
        "test_metrics": test_metrics,
        "validation_metrics": validation_metrics,
        "checks": {
            "all_imputed_values_finite": bool(np.isfinite(result.imputed).all()),
            "all_imputed_values_nonnegative": bool((result.imputed >= 0).all()),
            "observed_values_unchanged": observed_unchanged,
        },
        "logan_readiness": readiness,
    }

    with (table_dir / "synthetic_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False, default=json_ready)
        file.write("\n")
    pd.DataFrame(result.history).to_csv(
        table_dir / "synthetic_validation_history.csv",
        index=False,
    )
    with (report_dir / "logan_readiness.json").open("w", encoding="utf-8") as file:
        json.dump(readiness, file, indent=2, ensure_ascii=False)
        file.write("\n")
    np.savez_compressed(
        forecast_dir / "synthetic_imputation.npz",
        complete=complete,
        corrupted=corrupted,
        imputed=result.imputed,
        reconstruction=result.reconstruction,
        test_mask=test_mask,
        validation_mask=result.validation_mask,
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False, default=json_ready))
    print(f"metrics: {table_dir / 'synthetic_metrics.json'}")
    print(f"tensor output: {forecast_dir / 'synthetic_imputation.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
