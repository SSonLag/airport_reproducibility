#!/usr/bin/env python3
"""Audit original-data base forecasts and reconcile Seasonal Naive / ETS.

This reviewer-completion experiment has two purposes:

1. Prove that the registered 71-Airport modelling panel is cell-for-cell
   identical to the annual EUROCONTROL source CSVs and recompute all eight base
   forecasters' locked-test metrics against those original traffic counts.
2. Build independent 103-node Seasonal Naive and ETS base forecasts, estimate
   OLS/WLS/MinT-Shrink projections only on 2023--2024 calibration errors, and
   evaluate them on the locked 2025--2026 test period.

ETS(A,N,A) smoothing coefficients are selected separately for each hierarchy
level using 2022 validation origins only.  This mirrors the independently
estimated upper- and bottom-level forecasts used by the main reconciliation
matrix while retaining the existing Airport ETS protocol exactly.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FULL_MATRIX_SCRIPT = (
    PROJECT_ROOT / "scripts" / "evaluation" / "run_full_forecast_reconciliation_matrix.py"
)
ETS_SCRIPT = PROJECT_ROOT / "scripts" / "evaluation" / "run_ets_weekly_locked_test.py"
DEFAULT_RAW_GLOB = str(
    PROJECT_ROOT
    / "data"
    / "raw"
    / "EUROCONTROL"
    / "airport_traffic"
    / "airport_traffic_*.csv"
)
DEFAULT_REFERENCE_WIDE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "low_rank_mint_extension"
    / "full"
    / "airport"
    / "L364_T28"
    / "airport_traffic_wide.csv"
)
DEFAULT_HIERARCHY_NODES = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "traffic"
    / "eurocontrol_ecac4"
    / "hierarchy_nodes_ecac4.csv"
)
DEFAULT_FORECAST_ROOT = (
    PROJECT_ROOT / "outputs" / "forecasting" / "low_rank_mint_extension" / "full"
)
DEFAULT_MAIN_MATRIX_DIR = (
    PROJECT_ROOT / "outputs" / "tables" / "full_forecast_reconciliation_matrix"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "tables" / "original_data_baseline_reconciliation"
)

LEARNED_MODELS = ("ridge", "xgboost", "lightgbm", "dlinear", "timemixer", "olinear")
DISPLAY_MODELS = {
    "seasonal_naive_7": "Seasonal Naive 7",
    "ets_ana_weekly": "ETS(A,N,A), weekly",
    "ridge": "Ridge",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "dlinear": "DLinear",
    "timemixer": "TimeMixer",
    "olinear": "OLinear",
}
RECONCILIATIONS = ("Base", "OLS", "WLS", "MinT-Shrink")
LEVELS = ("europe", "region", "state", "airport")
HORIZON_GROUPS = {
    "1-7": (1, 7),
    "8-14": (8, 14),
    "15-21": (15, 21),
    "22-28": (22, 28),
}


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-glob", default=DEFAULT_RAW_GLOB)
    parser.add_argument("--reference-wide", type=Path, default=DEFAULT_REFERENCE_WIDE)
    parser.add_argument("--hierarchy-nodes", type=Path, default=DEFAULT_HIERARCHY_NODES)
    parser.add_argument("--forecast-root", type=Path, default=DEFAULT_FORECAST_ROOT)
    parser.add_argument("--main-matrix-dir", type=Path, default=DEFAULT_MAIN_MATRIX_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--history-length", type=int, default=364)
    parser.add_argument("--horizon", type=int, default=28)
    parser.add_argument("--validation-stride", type=int, default=7)
    parser.add_argument("--benchmark-repeats", type=int, default=1)
    parser.add_argument("--target-condition-number", type=float, default=1e10)
    return parser.parse_args()


def metric_values(actual: np.ndarray, forecast: np.ndarray) -> dict[str, float]:
    actual_values = np.asarray(actual, dtype=np.float64)
    forecast_values = np.asarray(forecast, dtype=np.float64)
    error = forecast_values - actual_values
    denominator = float(np.abs(actual_values).sum())
    if denominator <= 0:
        raise ValueError("WAPE denominator must be positive.")
    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.square(error).mean())),
        "WAPE": float(np.abs(error).sum() / denominator),
    }


def load_original_panel(
    raw_glob: str,
    reference_wide_path: Path,
    hierarchy_nodes_path: Path,
) -> tuple[pd.DatetimeIndex, list[str], np.ndarray, pd.DataFrame, dict[str, Any]]:
    paths = [Path(path) for path in sorted(glob.glob(raw_glob))]
    if not paths:
        raise FileNotFoundError(f"No raw files match {raw_glob}")
    required = ["FLT_DATE", "APT_ICAO", "FLT_TOT_1"]
    raw_frames = [pd.read_csv(path, usecols=required, low_memory=False) for path in paths]
    raw = pd.concat(raw_frames, ignore_index=True)
    raw["FLT_DATE"] = pd.to_datetime(raw["FLT_DATE"], errors="coerce").dt.normalize()
    raw["APT_ICAO"] = raw["APT_ICAO"].astype(str).str.strip()
    raw["FLT_TOT_1"] = pd.to_numeric(raw["FLT_TOT_1"], errors="coerce")
    if raw[required].isna().any().any():
        raise ValueError("Original source contains missing required values.")

    reference = pd.read_csv(reference_wide_path, parse_dates=["date"])
    reference = reference.sort_values("date").reset_index(drop=True)
    airports = sorted(column for column in reference.columns if column != "date")
    selected = raw.loc[
        raw["APT_ICAO"].isin(airports)
        & raw["FLT_DATE"].between(reference["date"].min(), reference["date"].max())
    ].copy()
    selected_duplicate_count = int(selected.duplicated(["FLT_DATE", "APT_ICAO"]).sum())
    if selected_duplicate_count:
        raise ValueError("Selected original-data cohort contains duplicate date-Airport keys.")
    original_wide = (
        selected.pivot(index="FLT_DATE", columns="APT_ICAO", values="FLT_TOT_1")
        .sort_index()
        .reindex(columns=airports)
    )
    expected_dates = pd.date_range(reference["date"].min(), reference["date"].max(), freq="D")
    if not original_wide.index.equals(expected_dates) or original_wide.isna().any().any():
        raise ValueError("Selected original-data cohort is not a complete daily panel.")
    reference_values = reference.set_index("date").reindex(columns=airports).to_numpy(dtype=float)
    original_values = original_wide.to_numpy(dtype=float)
    maximum_gap = float(np.max(np.abs(original_values - reference_values)))
    unequal_cells = int(np.count_nonzero(original_values != reference_values))
    if maximum_gap != 0.0 or unequal_cells:
        raise ValueError("Original source and registered modelling panel differ.")

    nodes = pd.read_csv(hierarchy_nodes_path)
    mapping = (
        nodes.loc[
            nodes["level"].eq("airport") & nodes["APT_ICAO"].isin(airports),
            ["APT_ICAO", "country_standard", "ecac4_region"],
        ]
        .drop_duplicates("APT_ICAO")
        .rename(
            columns={
                "APT_ICAO": "airport",
                "country_standard": "state",
                "ecac4_region": "region",
            }
        )
        .set_index("airport")
        .reindex(airports)
        .reset_index()
    )
    if mapping[["state", "region"]].isna().any().any():
        raise ValueError("Hierarchy mapping is incomplete for the registered cohort.")
    audit = {
        "raw_files": len(paths),
        "raw_rows": int(len(raw)),
        "raw_unique_airports": int(raw["APT_ICAO"].nunique()),
        "raw_exact_duplicate_rows": int(raw.duplicated().sum()),
        "raw_duplicate_date_airport_rows": int(raw.duplicated(["FLT_DATE", "APT_ICAO"]).sum()),
        "selected_airports": len(airports),
        "selected_dates": len(original_wide),
        "selected_rows": int(original_wide.size),
        "selected_duplicate_date_airport_rows": selected_duplicate_count,
        "selected_missing_cells": int(original_wide.isna().sum().sum()),
        "date_start": str(original_wide.index.min().date()),
        "date_end": str(original_wide.index.max().date()),
        "maximum_abs_gap_original_vs_registered_panel": maximum_gap,
        "unequal_cells_original_vs_registered_panel": unequal_cells,
        "imputation_or_zero_fill_in_selected_cohort": False,
    }
    return original_wide.index, airports, original_values, mapping, audit


def build_windows(
    dates: pd.DatetimeIndex,
    values: np.ndarray,
    origins: pd.DatetimeIndex,
    *,
    history_length: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    positions = pd.Series(np.arange(len(dates)), index=dates)
    histories: list[np.ndarray] = []
    actuals: list[np.ndarray] = []
    index_rows: list[dict[str, Any]] = []
    for origin in origins:
        if origin not in positions.index:
            raise ValueError(f"Origin missing from original data: {origin.date()}")
        position = int(positions.loc[origin])
        if position < history_length or position + horizon > len(values):
            raise ValueError(f"Incomplete window for origin {origin.date()}")
        histories.append(values[position - history_length : position])
        actuals.append(values[position : position + horizon])
        for lead in range(1, horizon + 1):
            index_rows.append(
                {
                    "origin_date": origin,
                    "target_date": origin + pd.Timedelta(days=lead - 1),
                    "lead": lead,
                }
            )
    histories_array = np.stack(histories)
    actual_array = np.stack(actuals).reshape(len(origins) * horizon, values.shape[1])
    return histories_array, actual_array, pd.DataFrame(index_rows)


def seasonal_naive(histories: np.ndarray, horizon: int, season_length: int = 7) -> np.ndarray:
    if histories.shape[1] < season_length:
        raise ValueError("History is shorter than the seasonal period.")
    template = histories[:, -season_length:, :]
    repeats = int(np.ceil(horizon / season_length))
    return np.tile(template, (1, repeats, 1))[:, :horizon, :]


def tune_ets_by_level(
    ets_module: Any,
    histories: np.ndarray,
    actual: np.ndarray,
    level_slices: dict[str, slice],
    *,
    horizon: int,
) -> tuple[dict[str, tuple[float, float]], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    selected: dict[str, tuple[float, float]] = {}
    actual_3d = actual.reshape(histories.shape[0], horizon, actual.shape[1])
    for level, node_slice in level_slices.items():
        for alpha in ets_module.DEFAULT_GRID:
            for gamma in ets_module.DEFAULT_GRID:
                forecast = ets_module.ets_additive_no_trend(
                    histories[:, :, node_slice],
                    horizon=horizon,
                    season_length=7,
                    alpha=float(alpha),
                    gamma=float(gamma),
                )
                metrics = metric_values(actual_3d[:, :, node_slice], forecast)
                rows.append(
                    {
                        "Hierarchy Level": level.title(),
                        "Alpha": float(alpha),
                        "Gamma": float(gamma),
                        **metrics,
                    }
                )
        level_rows = [row for row in rows if row["Hierarchy Level"] == level.title()]
        best = min(level_rows, key=lambda row: (row["WAPE"], row["RMSE"], row["MAE"], row["Alpha"], row["Gamma"]))
        selected[level] = (float(best["Alpha"]), float(best["Gamma"]))
    grid = pd.DataFrame(rows).sort_values(
        ["Hierarchy Level", "WAPE", "RMSE", "MAE", "Alpha", "Gamma"],
        ignore_index=True,
    )
    grid["Selected"] = "__NO__"
    for level, (alpha, gamma) in selected.items():
        match = (
            grid["Hierarchy Level"].eq(level.title())
            & grid["Alpha"].eq(alpha)
            & grid["Gamma"].eq(gamma)
        )
        grid.loc[match, "Selected"] = "__YES__"
    return selected, grid


def ets_by_level(
    ets_module: Any,
    histories: np.ndarray,
    selected: dict[str, tuple[float, float]],
    level_slices: dict[str, slice],
    *,
    horizon: int,
) -> np.ndarray:
    forecast = np.empty((histories.shape[0], horizon, histories.shape[2]), dtype=float)
    for level, node_slice in level_slices.items():
        alpha, gamma = selected[level]
        forecast[:, :, node_slice] = ets_module.ets_additive_no_trend(
            histories[:, :, node_slice],
            horizon=horizon,
            season_length=7,
            alpha=alpha,
            gamma=gamma,
        )
    return forecast


def load_learned_airport_forecast(
    forecast_root: Path,
    model: str,
    sample_index: pd.DataFrame,
    airports: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    key = ["origin_date", "target_date", "lead", "node_id"]
    frames = []
    for seed in (2021, 2022, 2023):
        path = forecast_root / model / "airport" / f"seed_{seed}" / "oos_predictions.csv"
        frame = pd.read_csv(path, parse_dates=["origin_date", "target_date"])
        frames.append(frame[key + ["actual", "forecast"]].assign(seed=seed))
    ensemble = (
        pd.concat(frames, ignore_index=True)
        .groupby(key, as_index=False)
        .agg(actual=("actual", "first"), forecast=("forecast", "mean"))
    )
    wanted = sample_index.copy()
    wanted["_sample"] = np.arange(len(wanted))
    ensemble = ensemble.merge(wanted, on=["origin_date", "target_date", "lead"], how="inner")
    pivot_actual = ensemble.pivot(index="_sample", columns="node_id", values="actual")
    pivot_forecast = ensemble.pivot(index="_sample", columns="node_id", values="forecast")
    pivot_actual = pivot_actual.reindex(index=range(len(wanted)), columns=airports)
    pivot_forecast = pivot_forecast.reindex(index=range(len(wanted)), columns=airports)
    if pivot_actual.isna().any().any() or pivot_forecast.isna().any().any():
        raise ValueError(f"Incomplete stored Airport forecast for {model}.")
    return pivot_actual.to_numpy(dtype=float), pivot_forecast.to_numpy(dtype=float)


def base_metric_tables(
    model_forecasts: dict[str, np.ndarray],
    actual: np.ndarray,
    sample_index: pd.DataFrame,
    airports: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    overall_rows: list[dict[str, Any]] = []
    horizon_rows: list[dict[str, Any]] = []
    airport_rows: list[dict[str, Any]] = []
    origin_rows: list[dict[str, Any]] = []
    for model, forecast in model_forecasts.items():
        overall_rows.append({"Model": DISPLAY_MODELS[model], **metric_values(actual, forecast)})
        for group, (lead_start, lead_end) in HORIZON_GROUPS.items():
            selected = sample_index["lead"].between(lead_start, lead_end).to_numpy()
            horizon_rows.append(
                {
                    "Model": DISPLAY_MODELS[model],
                    "Horizon Group": group,
                    **metric_values(actual[selected], forecast[selected]),
                }
            )
        for position, airport in enumerate(airports):
            airport_rows.append(
                {
                    "Model": DISPLAY_MODELS[model],
                    "Airport": airport,
                    **metric_values(actual[:, position], forecast[:, position]),
                }
            )
        for origin in pd.DatetimeIndex(sample_index["origin_date"].drop_duplicates()):
            selected = sample_index["origin_date"].eq(origin).to_numpy()
            origin_rows.append(
                {
                    "Model": DISPLAY_MODELS[model],
                    "Origin Date": str(origin.date()),
                    **metric_values(actual[selected], forecast[selected]),
                }
            )
    overall = pd.DataFrame(overall_rows).sort_values("WAPE", ignore_index=True)
    overall.insert(1, "Rank", np.arange(1, len(overall) + 1))
    naive_wape = float(overall.loc[overall["Model"].eq("Seasonal Naive 7"), "WAPE"].iloc[0])
    overall["Relative Improvement vs Seasonal Naive"] = (naive_wape - overall["WAPE"]) / naive_wape
    return (
        overall,
        pd.DataFrame(horizon_rows),
        pd.DataFrame(airport_rows),
        pd.DataFrame(origin_rows),
    )


def evaluate_all_levels(
    actual: np.ndarray,
    forecast: np.ndarray,
    level_slices: dict[str, slice],
    summing_matrix: np.ndarray,
) -> dict[str, float]:
    result: dict[str, float] = {}
    for level, node_slice in level_slices.items():
        for metric, value in metric_values(actual[:, node_slice], forecast[:, node_slice]).items():
            result[f"{level.title()} {metric}"] = value
    for metric, value in metric_values(actual, forecast).items():
        result[f"Overall {metric}"] = value
    airport_slice = level_slices["airport"]
    coherent = forecast[:, airport_slice] @ summing_matrix.T
    gap = forecast - coherent
    result["Max Coherence Error"] = float(np.max(np.abs(gap)))
    result["Mean Coherence Error"] = float(np.mean(np.abs(gap)))
    return result


def reconcile_baseline(
    full_matrix_module: Any,
    base_calibration: np.ndarray,
    actual_calibration: np.ndarray,
    calibration_index: pd.DataFrame,
    base_test: np.ndarray,
    actual_test: np.ndarray,
    test_index: pd.DataFrame,
    summing_matrix: np.ndarray,
    level_slices: dict[str, slice],
    *,
    benchmark_repeats: int,
    target_condition_number: float,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    low_rank = full_matrix_module.LOW_RANK
    mint = full_matrix_module.MINT
    ols, _ = low_rank.reconcile_mint(summing_matrix, np.eye(summing_matrix.shape[0]))
    projections: dict[str, dict[str, np.ndarray]] = {}
    covariance_rows: list[pd.DataFrame] = []
    for group, (lead_start, lead_end) in HORIZON_GROUPS.items():
        selected = calibration_index["lead"].between(lead_start, lead_end).to_numpy()
        errors = actual_calibration[selected] - base_calibration[selected]
        built, covariance, _ = mint.build_methods(
            errors,
            summing_matrix,
            target_condition_number,
            benchmark_repeats,
            low_rank_ranks=(1,),
        )
        projections[group] = {
            "OLS": ols,
            "WLS": np.asarray(built["Diagonal WLS"]),
            "MinT-Shrink": np.asarray(built["MinT Shrink"]),
        }
        selected_covariance = covariance.loc[
            covariance["Method"].isin(["Diagonal WLS", "MinT Shrink"])
        ].copy()
        selected_covariance.insert(0, "Horizon Group", group)
        covariance_rows.append(selected_covariance)

    forecasts = {method: base_test.copy() for method in RECONCILIATIONS}
    for group, (lead_start, lead_end) in HORIZON_GROUPS.items():
        selected = test_index["lead"].between(lead_start, lead_end).to_numpy()
        for method in RECONCILIATIONS[1:]:
            forecasts[method][selected] = base_test[selected] @ projections[group][method].T
    return forecasts, pd.concat(covariance_rows, ignore_index=True)


def reconciliation_tables(
    baseline_forecasts: dict[str, dict[str, np.ndarray]],
    actual: np.ndarray,
    sample_index: pd.DataFrame,
    level_slices: dict[str, slice],
    summing_matrix: np.ndarray,
    airports: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, Any]] = []
    horizon_rows: list[dict[str, Any]] = []
    airport_rows: list[dict[str, Any]] = []
    origin_rows: list[dict[str, Any]] = []
    for model, methods in baseline_forecasts.items():
        base_wape = metric_values(actual[:, level_slices["airport"]], methods["Base"][:, level_slices["airport"]])["WAPE"]
        for method, forecast in methods.items():
            detail = evaluate_all_levels(actual, forecast, level_slices, summing_matrix)
            airport_wape = detail["Airport WAPE"]
            summary_rows.append(
                {
                    "Base Forecaster": DISPLAY_MODELS[model],
                    "Reconciliation": method,
                    **detail,
                    "Delta Airport WAPE vs Base": airport_wape - base_wape,
                    "Relative Improvement vs Base": (base_wape - airport_wape) / base_wape,
                }
            )
            for group, (lead_start, lead_end) in HORIZON_GROUPS.items():
                selected = sample_index["lead"].between(lead_start, lead_end).to_numpy()
                horizon_rows.append(
                    {
                        "Base Forecaster": DISPLAY_MODELS[model],
                        "Reconciliation": method,
                        "Horizon Group": group,
                        **metric_values(
                            actual[selected, level_slices["airport"]],
                            forecast[selected, level_slices["airport"]],
                        ),
                    }
                )
            for position, airport in enumerate(airports):
                column = level_slices["airport"].start + position
                airport_rows.append(
                    {
                        "Base Forecaster": DISPLAY_MODELS[model],
                        "Reconciliation": method,
                        "Airport": airport,
                        **metric_values(actual[:, column], forecast[:, column]),
                    }
                )
            for origin in pd.DatetimeIndex(sample_index["origin_date"].drop_duplicates()):
                selected = sample_index["origin_date"].eq(origin).to_numpy()
                origin_rows.append(
                    {
                        "Base Forecaster": DISPLAY_MODELS[model],
                        "Reconciliation": method,
                        "Origin Date": str(origin.date()),
                        **metric_values(
                            actual[selected, level_slices["airport"]],
                            forecast[selected, level_slices["airport"]],
                        ),
                    }
                )
    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(horizon_rows),
        pd.DataFrame(airport_rows),
        pd.DataFrame(origin_rows),
    )


def main() -> int:
    args = parse_args()
    if args.history_length < 14 or args.horizon != 28:
        raise ValueError("This registered experiment requires history >= 14 and horizon = 28.")
    full_matrix = load_module("original_data_full_matrix", FULL_MATRIX_SCRIPT)
    ets_module = load_module("original_data_ets", ETS_SCRIPT)

    dates, airports, bottom_values, mapping, raw_audit = load_original_panel(
        args.raw_glob,
        args.reference_wide,
        args.hierarchy_nodes,
    )
    summing_matrix, level_nodes, _ = full_matrix.EXT.build_summing_matrix(mapping, "full")
    level_slices = full_matrix.EXT.level_slices(level_nodes)
    all_values = bottom_values @ summing_matrix.T

    validation_origins = ets_module.validation_origins(
        dates,
        start="2022-01-01",
        end="2022-12-31",
        horizon=args.horizon,
        stride=args.validation_stride,
    )
    calibration_origins = full_matrix.DESIGN.purged_weekly_origins(
        full_matrix.DESIGN.PERIODS["covariance_calibration_targets"]
    )
    test_origins = full_matrix.DESIGN.purged_weekly_origins(
        full_matrix.DESIGN.PERIODS["locked_test_targets"]
    )
    validation_history, validation_actual, _ = build_windows(
        dates,
        all_values,
        validation_origins,
        history_length=args.history_length,
        horizon=args.horizon,
    )
    calibration_history, calibration_actual, calibration_index = build_windows(
        dates,
        all_values,
        calibration_origins,
        history_length=args.history_length,
        horizon=args.horizon,
    )
    test_history, test_actual, test_index = build_windows(
        dates,
        all_values,
        test_origins,
        history_length=args.history_length,
        horizon=args.horizon,
    )

    ets_parameters, ets_grid = tune_ets_by_level(
        ets_module,
        validation_history,
        validation_actual,
        level_slices,
        horizon=args.horizon,
    )
    baseline_calibration = {
        "seasonal_naive_7": seasonal_naive(calibration_history, args.horizon).reshape(
            len(calibration_index), all_values.shape[1]
        ),
        "ets_ana_weekly": ets_by_level(
            ets_module,
            calibration_history,
            ets_parameters,
            level_slices,
            horizon=args.horizon,
        ).reshape(len(calibration_index), all_values.shape[1]),
    }
    baseline_test = {
        "seasonal_naive_7": seasonal_naive(test_history, args.horizon).reshape(
            len(test_index), all_values.shape[1]
        ),
        "ets_ana_weekly": ets_by_level(
            ets_module,
            test_history,
            ets_parameters,
            level_slices,
            horizon=args.horizon,
        ).reshape(len(test_index), all_values.shape[1]),
    }

    raw_airport_actual = test_actual[:, level_slices["airport"]]
    model_forecasts = {
        model: baseline_test[model][:, level_slices["airport"]]
        for model in baseline_test
    }
    forecast_audits: list[dict[str, Any]] = []
    for model in LEARNED_MODELS:
        saved_actual, forecast = load_learned_airport_forecast(
            args.forecast_root,
            model,
            test_index,
            airports,
        )
        maximum_actual_gap = float(np.max(np.abs(saved_actual - raw_airport_actual)))
        if maximum_actual_gap > 1e-3:
            raise ValueError(f"{model} stored actual values differ from original data.")
        forecast_audits.append(
            {
                "Model": DISPLAY_MODELS[model],
                "Forecast Rows": int(forecast.size),
                "Original-data Actual Max Abs Gap": maximum_actual_gap,
                "Keys Complete": "__YES__",
            }
        )
        model_forecasts[model] = forecast
    for model in ("seasonal_naive_7", "ets_ana_weekly"):
        forecast_audits.append(
            {
                "Model": DISPLAY_MODELS[model],
                "Forecast Rows": int(model_forecasts[model].size),
                "Original-data Actual Max Abs Gap": 0.0,
                "Keys Complete": "__YES__",
            }
        )

    base_overall, base_horizon, base_airport, base_origin = base_metric_tables(
        model_forecasts,
        raw_airport_actual,
        test_index,
        airports,
    )

    reconciled: dict[str, dict[str, np.ndarray]] = {}
    covariance_frames: list[pd.DataFrame] = []
    for model in ("seasonal_naive_7", "ets_ana_weekly"):
        forecasts, covariance = reconcile_baseline(
            full_matrix,
            baseline_calibration[model],
            calibration_actual,
            calibration_index,
            baseline_test[model],
            test_actual,
            test_index,
            summing_matrix,
            level_slices,
            benchmark_repeats=args.benchmark_repeats,
            target_condition_number=args.target_condition_number,
        )
        reconciled[model] = forecasts
        covariance.insert(0, "Base Forecaster", DISPLAY_MODELS[model])
        covariance_frames.append(covariance)
    rec_summary, rec_horizon, rec_airport, rec_origin = reconciliation_tables(
        reconciled,
        test_actual,
        test_index,
        level_slices,
        summing_matrix,
        airports,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([raw_audit]).to_csv(args.output_dir / "original_data_panel_audit.csv", index=False)
    pd.DataFrame(forecast_audits).sort_values("Model").to_csv(
        args.output_dir / "original_data_forecast_key_audit.csv", index=False
    )
    base_overall.to_csv(args.output_dir / "original_data_base_metrics.csv", index=False)
    base_horizon.to_csv(args.output_dir / "original_data_base_metrics_by_horizon.csv", index=False)
    base_airport.to_csv(args.output_dir / "original_data_base_metrics_by_airport.csv", index=False)
    base_origin.to_csv(args.output_dir / "original_data_base_metrics_by_origin.csv", index=False)
    ets_grid.to_csv(args.output_dir / "ets_validation_grid_by_level.csv", index=False)
    rec_summary.to_csv(args.output_dir / "baseline_reconciliation_metrics.csv", index=False)
    rec_horizon.to_csv(args.output_dir / "baseline_reconciliation_metrics_by_horizon.csv", index=False)
    rec_airport.to_csv(args.output_dir / "baseline_reconciliation_metrics_by_airport.csv", index=False)
    rec_origin.to_csv(args.output_dir / "baseline_reconciliation_metrics_by_origin.csv", index=False)
    pd.concat(covariance_frames, ignore_index=True).to_csv(
        args.output_dir / "baseline_reconciliation_covariance_audit.csv", index=False
    )
    learned_summary = pd.read_csv(
        args.main_matrix_dir / "forecast_reconciliation_matrix.csv"
    ).loc[lambda frame: frame["Reconciliation"].isin(RECONCILIATIONS)]
    baseline_summary = rec_summary[
        ["Base Forecaster", "Reconciliation", "Airport MAE", "Airport RMSE", "Airport WAPE"]
    ].rename(
        columns={"Airport MAE": "MAE", "Airport RMSE": "RMSE", "Airport WAPE": "WAPE"}
    )
    standard_matrix = pd.concat([baseline_summary, learned_summary], ignore_index=True)
    standard_matrix["Reconciliation"] = pd.Categorical(
        standard_matrix["Reconciliation"], categories=RECONCILIATIONS, ordered=True
    )
    standard_matrix = standard_matrix.sort_values(
        ["Base Forecaster", "Reconciliation"], ignore_index=True
    )
    standard_matrix["Reconciliation"] = standard_matrix["Reconciliation"].astype(str)
    standard_matrix.to_csv(
        args.output_dir / "standard_reconciliation_matrix_8_forecasters.csv", index=False
    )

    learned_detail = pd.read_csv(
        args.main_matrix_dir / "forecast_reconciliation_metrics_detailed.csv"
    ).loc[lambda frame: frame["Reconciliation"].isin(RECONCILIATIONS)]
    combined_detail = pd.concat([rec_summary[learned_detail.columns], learned_detail], ignore_index=True)
    combined_detail["Reconciliation"] = pd.Categorical(
        combined_detail["Reconciliation"], categories=RECONCILIATIONS, ordered=True
    )
    combined_detail = combined_detail.sort_values(
        ["Base Forecaster", "Reconciliation"], ignore_index=True
    )
    combined_detail["Reconciliation"] = combined_detail["Reconciliation"].astype(str)
    combined_detail.to_csv(
        args.output_dir / "standard_reconciliation_metrics_detailed_8_forecasters.csv",
        index=False,
    )
    config = {
        "experiment": "original_data_baseline_reconciliation",
        "raw_glob": args.raw_glob,
        "reference_wide": str(args.reference_wide),
        "hierarchy_nodes": str(args.hierarchy_nodes),
        "forecast_root": str(args.forecast_root),
        "main_matrix_dir": str(args.main_matrix_dir),
        "history_length": args.history_length,
        "horizon": args.horizon,
        "validation_origins": len(validation_origins),
        "calibration_origins": len(calibration_origins),
        "locked_test_origins": len(test_origins),
        "periods": {name: asdict(period) for name, period in full_matrix.DESIGN.PERIODS.items()},
        "horizon_groups": HORIZON_GROUPS,
        "ets_parameters_by_level": {
            level: {"alpha": values[0], "gamma": values[1]}
            for level, values in ets_parameters.items()
        },
        "raw_audit": raw_audit,
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Original-data base metrics")
    print(base_overall.to_string(index=False))
    print("\nSeasonal Naive / ETS reconciliation metrics")
    print(
        rec_summary[
            [
                "Base Forecaster",
                "Reconciliation",
                "Airport MAE",
                "Airport RMSE",
                "Airport WAPE",
                "Delta Airport WAPE vs Base",
                "Max Coherence Error",
            ]
        ].to_string(index=False)
    )
    print(f"\noutputs={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
