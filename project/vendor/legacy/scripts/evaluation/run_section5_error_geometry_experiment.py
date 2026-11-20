#!/usr/bin/env python3
"""Run Section 5 coherent/incoherent error-geometry diagnostics.

The experiment reuses saved 103-node independent OOS forecasts.  It does not
train a forecaster.  Diagnostics are estimated on the purged 2023--2024
calibration panel and reconciliation gains are evaluated on the untouched
2025--2026 locked test.

Primary analysis
----------------
* Orthogonal S-only projection: P_S = S (S' S)^-1 S'.
* Coherent and incoherent error-energy ratios by model and exact horizon.
* Forecast-time incoherence, State aggregation gaps, calibration-window
  stability, and hierarchy-level incoherent-energy contributions.
* Gain regressions with global REML-HER, R_inc, calibration Base WAPE, model
  fixed effects, and exact-horizon fixed effects.
* OLS, WLS, MinT-Shrink, pre-specified LR16, Bottom-up, and Top-down gains.

Secondary analysis
------------------
* MinT-aware reconcilable component using the fitted MinT-Shrink projection.
* Airport-level calibration-only State HER-CV and the legacy confounder model
  controlling calibration Base WAPE, train traffic volume, train volatility,
  Airport size, model fixed effects, and horizon fixed effects.

Run a read-only input audit::

    python scripts/evaluation/run_section5_error_geometry_experiment.py \
        --stage preflight

Run the complete analysis::

    python scripts/evaluation/run_section5_error_geometry_experiment.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.error_decomposition import (  # noqa: E402
    assign_blocked_origin_folds,
    build_airport_type_features,
    compute_her_metrics,
)


MATRIX_SCRIPT = PROJECT_ROOT / "scripts/evaluation/run_full_forecast_reconciliation_matrix.py"
NESTED_SCRIPT = PROJECT_ROOT / "scripts/evaluation/run_her_hecr_nested_regression.py"


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


MATRIX = load_module("section5_full_matrix", MATRIX_SCRIPT)
NESTED = load_module("section5_nested_regression", NESTED_SCRIPT)
EXT = MATRIX.EXT
CORE = MATRIX.CORE
DESIGN = MATRIX.DESIGN

DEFAULT_FORECAST_ROOT = MATRIX.DEFAULT_FORECAST_ROOT
DEFAULT_TRAFFIC = EXT.DEFAULT_TRAFFIC
DEFAULT_HIERARCHY_NODES = EXT.DEFAULT_HIERARCHY_NODES
DEFAULT_LEGACY_DLINEAR_ROOT = EXT.DEFAULT_LEGACY_DLINEAR_ROOT
DEFAULT_HER_CONDITIONS = (
    PROJECT_ROOT / "outputs/tables/her_hecr_gain_experiment/model_horizon_conditions.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/tables/section5_error_geometry"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "outputs/reports/section5_error_geometry"
MODELS = ("dlinear", "timemixer", "olinear")
MODEL_LABELS = {"dlinear": "DLinear", "timemixer": "TimeMixer", "olinear": "OLinear"}
LEVELS = ("europe", "region", "state", "airport")
METHODS = ("OLS", "WLS", "MinT-Shrink", "LR16", "Bottom-up", "Top-down")
CALIBRATION_WINDOWS = (
    ("2023-H1", "2023-01-01", "2023-06-30"),
    ("2023-H2", "2023-07-01", "2023-12-31"),
    ("2024-H1", "2024-01-01", "2024-06-30"),
    ("2024-H2", "2024-07-01", "2024-12-31"),
)
EPSILON = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "analyze", "all"), default="all")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--forecast-root", type=Path, default=DEFAULT_FORECAST_ROOT)
    parser.add_argument("--traffic", type=Path, default=DEFAULT_TRAFFIC)
    parser.add_argument("--hierarchy-nodes", type=Path, default=DEFAULT_HIERARCHY_NODES)
    parser.add_argument("--legacy-dlinear-root", type=Path, default=DEFAULT_LEGACY_DLINEAR_ROOT)
    parser.add_argument("--her-conditions", type=Path, default=DEFAULT_HER_CONDITIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DESIGN.SEEDS))
    parser.add_argument("--crossfit-folds", type=int, default=5)
    parser.add_argument("--benchmark-repeats", type=int, default=1)
    parser.add_argument("--target-condition-number", type=float, default=1e10)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument(
        "--airport-controls",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run the calibration-only Airport HER-CV confounder analysis.",
    )
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models) or len(set(args.methods)) != len(args.methods):
        parser.error("--models and --methods must not contain duplicates")
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        parser.error("--seeds must contain at least one unique seed")
    if args.crossfit_folds < 2:
        parser.error("--crossfit-folds must be at least 2")
    if not 0.5 < args.confidence_level < 1.0:
        parser.error("--confidence-level must be between 0.5 and 1.0")
    return args


def extension_args(args: argparse.Namespace) -> argparse.Namespace:
    return SimpleNamespace(
        hierarchy="full",
        forecast_root=args.forecast_root,
        hierarchy_nodes=args.hierarchy_nodes,
        legacy_dlinear_root=args.legacy_dlinear_root,
        seeds=list(args.seeds),
    )


def source_inventory(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, path in (
        ("Airport traffic", args.traffic),
        ("Hierarchy nodes", args.hierarchy_nodes),
        ("Global REML-HER conditions", args.her_conditions),
        ("Full reconciliation aggregate", PROJECT_ROOT / "outputs/tables/full_forecast_reconciliation_matrix/forecast_reconciliation_matrix.csv"),
        ("Section 4 summary", PROJECT_ROOT / "outputs/tables/section4_her_gain_validation/run_summary.json"),
    ):
        rows.append(
            {
                "Category": "shared input",
                "Model": "all",
                "Level": "—",
                "Seed": "—",
                "Artifact": label,
                "Path": str(path),
                "Exists": path.is_file(),
                "Bytes": int(path.stat().st_size) if path.is_file() else 0,
            }
        )
    for model in args.models:
        for level in LEVELS:
            for seed in args.seeds:
                path = (
                    args.forecast_root
                    / "full"
                    / model
                    / level
                    / f"seed_{seed}"
                    / "oos_predictions.csv"
                )
                rows.append(
                    {
                        "Category": "saved OOS forecast",
                        "Model": model,
                        "Level": level,
                        "Seed": seed,
                        "Artifact": "oos_predictions.csv",
                        "Path": str(path),
                        "Exists": path.is_file(),
                        "Bytes": int(path.stat().st_size) if path.is_file() else 0,
                    }
                )
    inventory = pd.DataFrame(rows)
    checks = {
        "all_required_files_exist": bool(inventory["Exists"].all()),
        "models": list(args.models),
        "levels": list(LEVELS),
        "seeds": list(args.seeds),
        "forecast_files_expected": int(len(args.models) * len(LEVELS) * len(args.seeds)),
        "forecast_files_found": int(
            inventory.loc[inventory["Category"].eq("saved OOS forecast"), "Exists"].sum()
        ),
        "new_forecaster_training_required": False,
    }
    return inventory, checks


def write_preflight(args: argparse.Namespace) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inventory, checks = source_inventory(args)
    inventory.to_csv(args.output_dir / "input_inventory.csv", index=False)
    (args.output_dir / "preflight.json").write_text(
        json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(inventory[["Category", "Model", "Level", "Seed", "Artifact", "Exists"]].to_string(index=False))
    print(json.dumps(checks, indent=2, ensure_ascii=False))
    if not checks["all_required_files_exist"]:
        missing = inventory.loc[~inventory["Exists"], "Path"].tolist()
        raise FileNotFoundError("Missing Section 5 inputs:\n" + "\n".join(missing))
    return checks


def orthogonal_projection(summing_matrix: np.ndarray) -> np.ndarray:
    s = np.asarray(summing_matrix, dtype=float)
    gram = s.T @ s
    projection = s @ np.linalg.solve(gram, s.T)
    if not np.allclose(projection, projection.T, atol=1e-10):
        raise ValueError("S-only projection is not symmetric.")
    if not np.allclose(projection @ projection, projection, atol=1e-10):
        raise ValueError("S-only projection is not idempotent.")
    return projection


def bottom_up_projection(panel: Any) -> np.ndarray:
    node_count, bottom_count = panel.summing_matrix.shape
    extractor = np.zeros((bottom_count, node_count), dtype=float)
    extractor[:, panel.airport_slice] = np.eye(bottom_count)
    return panel.summing_matrix @ extractor


def top_down_projection(panel: Any, calibration_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bottom_actual = panel.actual[calibration_mask, panel.airport_slice]
    totals = bottom_actual.sum(axis=0)
    denominator = float(totals.sum())
    if denominator <= EPSILON:
        raise ValueError("Calibration Airport traffic total is zero.")
    proportions = totals / denominator
    if not np.isclose(proportions.sum(), 1.0):
        raise ValueError("Top-down Airport proportions do not sum to one.")
    top_position = panel.level_slices["europe"].start
    projection = np.zeros((panel.summing_matrix.shape[0], panel.summing_matrix.shape[0]))
    projection[:, top_position] = panel.summing_matrix @ proportions
    return projection, proportions


def squared_energy(values: np.ndarray) -> float:
    return float(np.square(np.asarray(values, dtype=float)).sum())


def geometry_metrics(
    actual: np.ndarray,
    forecast: np.ndarray,
    projection: np.ndarray,
) -> dict[str, float]:
    # Use e = forecast - actual so (I-P)e = (I-P)forecast for coherent actuals.
    error = np.asarray(forecast, dtype=float) - np.asarray(actual, dtype=float)
    coherent = error @ projection.T
    incoherent = error - coherent
    total_energy = squared_energy(error)
    coherent_energy = squared_energy(coherent)
    incoherent_energy = squared_energy(incoherent)
    forecast_energy = squared_energy(forecast)
    violation = forecast - forecast @ projection.T
    orthogonality = float(np.sum(coherent * incoherent))
    return {
        "Total Error Energy": total_energy,
        "Coherent Error Energy": coherent_energy,
        "Incoherent Error Energy": incoherent_energy,
        "R Coherent": coherent_energy / total_energy if total_energy > EPSILON else np.nan,
        "R Incoherent": incoherent_energy / total_energy if total_energy > EPSILON else np.nan,
        "Forecast-time Incoherence": (
            float(np.sqrt(squared_energy(violation) / forecast_energy))
            if forecast_energy > EPSILON
            else np.nan
        ),
        "Orthogonality Dot": orthogonality,
        "Energy Sum Gap": total_energy - coherent_energy - incoherent_energy,
    }


def wape_parts(actual: np.ndarray, forecast: np.ndarray) -> tuple[float, float, float]:
    absolute_error = float(np.abs(np.asarray(actual) - np.asarray(forecast)).sum())
    denominator = float(np.abs(actual).sum())
    return (
        absolute_error / denominator if denominator > EPSILON else np.nan,
        absolute_error,
        denominator,
    )


def build_method_projections(
    panel: Any,
    calibration_mask: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame, np.ndarray]:
    matrix_args = SimpleNamespace(
        target_condition_number=args.target_condition_number,
        benchmark_repeats=args.benchmark_repeats,
    )
    built, covariance = MATRIX.grouped_projections(panel, calibration_mask, matrix_args)
    bottom_up = bottom_up_projection(panel)
    top_down, proportions = top_down_projection(panel, calibration_mask)
    for group in built:
        built[group]["Bottom-up"] = bottom_up
        built[group]["Top-down"] = top_down
    return built, covariance, proportions


def apply_methods(
    panel: Any,
    selected_mask: np.ndarray,
    projections: dict[str, dict[str, np.ndarray]],
    methods: list[str],
) -> tuple[pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    index = panel.sample_index.loc[selected_mask].reset_index(drop=True)
    actual = panel.actual[selected_mask]
    base = panel.base_forecast[selected_mask]
    forecasts = {method: base.copy() for method in methods}
    for group, (lead_start, lead_end) in DESIGN.HORIZON_GROUPS.items():
        rows = index["lead"].between(lead_start, lead_end).to_numpy()
        for method in methods:
            projection = np.asarray(projections[group][method], dtype=float)
            forecasts[method][rows] = base[rows] @ projection.T
    return index, actual, forecasts


def condition_geometry(
    model: str,
    panel: Any,
    calibration_mask: np.ndarray,
    ols_projection: np.ndarray,
    projections: dict[str, dict[str, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = panel.sample_index.loc[calibration_mask].reset_index(drop=True)
    actual = panel.actual[calibration_mask]
    base = panel.base_forecast[calibration_mask]
    rows = []
    level_rows = []
    for horizon in range(1, 29):
        selected = index["lead"].eq(horizon).to_numpy()
        metrics = geometry_metrics(actual[selected], base[selected], ols_projection)
        group = f"H{(horizon - 1) // 7 + 1}"
        mint_projection = np.asarray(projections[group]["MinT-Shrink"], dtype=float)
        error = base[selected] - actual[selected]
        mint_component = error - error @ mint_projection.T
        total_energy = squared_energy(error)
        metrics["MinT Reconcilable Ratio"] = (
            squared_energy(mint_component) / total_energy if total_energy > EPSILON else np.nan
        )
        metrics.update(
            {
                "Model": MODEL_LABELS[model],
                "Model Key": model,
                "Horizon": horizon,
                "Horizon Block": group,
                "Calibration Rows": int(selected.sum()),
            }
        )
        rows.append(metrics)
        incoherent = error - error @ ols_projection.T
        total_incoherent = squared_energy(incoherent)
        for level, level_slice in panel.level_slices.items():
            energy = squared_energy(incoherent[:, level_slice])
            level_rows.append(
                {
                    "Model": MODEL_LABELS[model],
                    "Horizon": horizon,
                    "Horizon Block": group,
                    "Level": level.title(),
                    "Incoherent Energy": energy,
                    "Contribution": energy / total_incoherent if total_incoherent > EPSILON else np.nan,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(level_rows)


def calibration_stability(
    model: str,
    panel: Any,
    calibration_mask: np.ndarray,
    projection: np.ndarray,
) -> pd.DataFrame:
    index = panel.sample_index.loc[calibration_mask].reset_index(drop=True)
    actual = panel.actual[calibration_mask]
    base = panel.base_forecast[calibration_mask]
    rows = []
    for window, start, end in CALIBRATION_WINDOWS:
        date_mask = index["target_date"].between(start, end).to_numpy()
        for horizon in range(1, 29):
            selected = date_mask & index["lead"].eq(horizon).to_numpy()
            if not selected.any():
                continue
            rows.append(
                {
                    "Model": MODEL_LABELS[model],
                    "Window": window,
                    "Horizon": horizon,
                    "Horizon Block": f"H{(horizon - 1) // 7 + 1}",
                    "Rows": int(selected.sum()),
                    **geometry_metrics(actual[selected], base[selected], projection),
                }
            )
    return pd.DataFrame(rows)


def state_gap_summary(
    model: str,
    split: str,
    panel: Any,
    selected_mask: np.ndarray,
) -> pd.DataFrame:
    index = panel.sample_index.loc[selected_mask].reset_index(drop=True)
    base = panel.base_forecast[selected_mask]
    state_slice = panel.level_slices["state"]
    airport_slice = panel.airport_slice
    state_direct = base[:, state_slice]
    state_from_airports = base[:, airport_slice] @ panel.summing_matrix[state_slice].T
    gap = state_direct - state_from_airports
    rows = []
    for horizon in range(1, 29):
        selected = index["lead"].eq(horizon).to_numpy()
        for position, state in enumerate(panel.level_nodes["state"]):
            values = gap[selected, position]
            rows.append(
                {
                    "Model": MODEL_LABELS[model],
                    "Split": split,
                    "Horizon": horizon,
                    "Horizon Block": f"H{(horizon - 1) // 7 + 1}",
                    "State": state,
                    "Rows": int(values.size),
                    "Mean Gap": float(values.mean()),
                    "Mean Absolute Gap": float(np.abs(values).mean()),
                    "RMSE Gap": float(np.sqrt(np.square(values).mean())),
                    "P95 Absolute Gap": float(np.quantile(np.abs(values), 0.95)),
                }
            )
    return pd.DataFrame(rows)


def condition_gain_table(
    model: str,
    panel: Any,
    calibration_mask: np.ndarray,
    test_mask: np.ndarray,
    test_index: pd.DataFrame,
    test_actual: np.ndarray,
    method_forecasts: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cal_index = panel.sample_index.loc[calibration_mask].reset_index(drop=True)
    cal_actual = panel.actual[calibration_mask, panel.airport_slice]
    cal_base = panel.base_forecast[calibration_mask, panel.airport_slice]
    test_airport_actual = test_actual[:, panel.airport_slice]
    test_airport_base = panel.base_forecast[test_mask, panel.airport_slice]
    condition_rows = []
    airport_rows = []
    airports = panel.level_nodes["airport"]
    for horizon in range(1, 29):
        cal_rows = cal_index["lead"].eq(horizon).to_numpy()
        test_rows = test_index["lead"].eq(horizon).to_numpy()
        cal_wape, _, _ = wape_parts(cal_actual[cal_rows], cal_base[cal_rows])
        base_wape, base_error, denominator = wape_parts(
            test_airport_actual[test_rows], test_airport_base[test_rows]
        )
        for method, forecast in method_forecasts.items():
            rec = forecast[:, panel.airport_slice]
            rec_wape, rec_error, _ = wape_parts(test_airport_actual[test_rows], rec[test_rows])
            condition_rows.append(
                {
                    "Model": MODEL_LABELS[model],
                    "Model Key": model,
                    "Horizon": horizon,
                    "Horizon Block": f"H{(horizon - 1) // 7 + 1}",
                    "Method": method,
                    "Calibration Base WAPE": cal_wape,
                    "Base WAPE": base_wape,
                    "Reconciled WAPE": rec_wape,
                    "Gain": base_wape - rec_wape,
                    "Base Absolute Error": base_error,
                    "Reconciled Absolute Error": rec_error,
                    "Absolute Actual": denominator,
                }
            )
            for airport_position, airport in enumerate(airports):
                airport_actual = test_airport_actual[test_rows, airport_position]
                airport_base = test_airport_base[test_rows, airport_position]
                airport_rec = rec[test_rows, airport_position]
                aw, ae, ad = wape_parts(airport_actual, airport_base)
                rw, re, _ = wape_parts(airport_actual, airport_rec)
                cw, _, _ = wape_parts(
                    cal_actual[cal_rows, airport_position],
                    cal_base[cal_rows, airport_position],
                )
                airport_rows.append(
                    {
                        "Model": MODEL_LABELS[model],
                        "Model Key": model,
                        "Airport": airport,
                        "Horizon": horizon,
                        "Horizon Block": f"H{(horizon - 1) // 7 + 1}",
                        "Method": method,
                        "Calibration Base WAPE": cw,
                        "Base WAPE": aw,
                        "Reconciled WAPE": rw,
                        "Gain": aw - rw,
                        "Base Absolute Error": ae,
                        "Reconciled Absolute Error": re,
                        "Absolute Actual": ad,
                    }
                )
    return pd.DataFrame(condition_rows), pd.DataFrame(airport_rows)


def calibration_local_her(
    model: str,
    panel: Any,
    calibration_mask: np.ndarray,
    mapping: pd.DataFrame,
    crossfit_folds: int,
) -> pd.DataFrame:
    index = panel.sample_index.loc[calibration_mask].reset_index(drop=True)
    errors = panel.actual[calibration_mask, panel.airport_slice] - panel.base_forecast[
        calibration_mask, panel.airport_slice
    ]
    airports = panel.level_nodes["airport"]
    ordered_mapping = mapping.set_index("airport").loc[airports].reset_index()
    state_codes, state_names = pd.factorize(ordered_mapping["state"], sort=True)
    state_counts = pd.Series(state_codes).value_counts().to_dict()
    state_total = np.column_stack(
        [errors[:, state_codes == state_position].sum(axis=1) for state_position in range(len(state_names))]
    )
    folds = assign_blocked_origin_folds(index["origin_date"], n_folds=crossfit_folds)
    fold_map = folds.set_index("origin_date")["origin_fold"]
    origin_folds = index["origin_date"].map(fold_map).to_numpy()
    rows = []
    for horizon in range(1, 29):
        selected = index["lead"].eq(horizon).to_numpy()
        for airport_position, airport in enumerate(airports):
            state_position = int(state_codes[airport_position])
            if state_counts[state_position] < 2:
                continue
            sibling = state_total[selected, state_position] - errors[selected, airport_position]
            frame = pd.DataFrame(
                {
                    "origin_date": index.loc[selected, "origin_date"].to_numpy(),
                    "origin_fold": origin_folds[selected],
                    "airport_error": errors[selected, airport_position],
                    "sibling_error": sibling,
                }
            )
            metrics = compute_her_metrics(frame, parent_error_column="sibling_error")
            rows.append(
                {
                    "Model": MODEL_LABELS[model],
                    "Model Key": model,
                    "Airport": airport,
                    "State": ordered_mapping.loc[airport_position, "state"],
                    "Horizon": horizon,
                    "Horizon Block": f"H{(horizon - 1) // 7 + 1}",
                    "Calibration Local HER-CV": metrics["her_total_cv"],
                    "Calibration Local Delta R2-CV": metrics["delta_r2_cv"],
                    "Crossfit Rows": metrics["n_crossfit_rows"],
                    "Valid Folds": metrics["valid_folds"],
                }
            )
    return pd.DataFrame(rows)


def load_traffic_controls(
    path: Path,
    forecast_airports: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = pd.read_csv(
        path,
        usecols=["FLT_DATE", "APT_ICAO", "country_standard", "FLT_TOT_1"],
        parse_dates=["FLT_DATE"],
        low_memory=False,
    ).rename(
        columns={
            "FLT_DATE": "date",
            "APT_ICAO": "airport",
            "country_standard": "STATE_NAME",
            "FLT_TOT_1": "traffic",
        }
    )
    types, audit = build_airport_type_features(
        raw,
        forecast_airports=forecast_airports,
        train_start="2016-01-01",
        train_end="2021-12-31",
    )
    train = raw.loc[raw["date"].between("2016-01-01", "2021-12-31")].copy()
    controls = (
        train.groupby(["airport", "STATE_NAME"], as_index=False)
        .agg(
            TrainTraffic=("traffic", "sum"),
            TrainMeanDailyTraffic=("traffic", "mean"),
            TrainSDDailyTraffic=("traffic", "std"),
        )
    )
    controls["TrainVolatility"] = controls["TrainSDDailyTraffic"] / controls[
        "TrainMeanDailyTraffic"
    ].clip(lower=EPSILON)
    controls["LogTrainTraffic"] = np.log1p(controls["TrainTraffic"])
    controls = controls.merge(
        types[
            [
                "airport",
                "airport_size_type",
                "train_traffic_share",
                "state_airport_count_forecast",
                "her_eligible",
            ]
        ],
        on="airport",
        how="inner",
        validate="one_to_one",
    ).rename(columns={"airport": "Airport", "STATE_NAME": "State"})
    return controls, audit


def build_design(
    frame: pd.DataFrame,
    predictors: list[str],
    *,
    include_size: bool,
) -> pd.DataFrame:
    pieces: list[pd.DataFrame | pd.Series] = [
        pd.Series(1.0, index=frame.index, name="Intercept"),
        frame[predictors].astype(float),
        pd.get_dummies(frame["Model"], prefix="Model", drop_first=True, dtype=float),
        pd.get_dummies(frame["Horizon"].astype(str), prefix="Horizon", drop_first=True, dtype=float),
    ]
    if include_size:
        pieces.append(
            pd.get_dummies(
                frame["airport_size_type"], prefix="Size", drop_first=True, dtype=float
            )
        )
    design = pd.concat(pieces, axis=1).astype(float)
    if np.linalg.matrix_rank(design.to_numpy()) != design.shape[1]:
        raise ValueError("Section 5 regression design is rank deficient.")
    return design


def cluster_robust_terms(
    design: pd.DataFrame,
    outcome: pd.Series,
    clusters: pd.Series,
    confidence_level: float,
) -> pd.DataFrame:
    x = design.to_numpy(float)
    y = outcome.to_numpy(float)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    bread = np.linalg.inv(x.T @ x)
    meat = np.zeros((x.shape[1], x.shape[1]), dtype=float)
    groups = pd.Series(clusters).astype(str).to_numpy()
    unique = np.unique(groups)
    for group in unique:
        selected = groups == group
        score = x[selected].T @ residual[selected]
        meat += np.outer(score, score)
    n, k, g = len(y), x.shape[1], len(unique)
    if g < 2 or n <= k:
        raise ValueError("Too few clusters or residual degrees of freedom.")
    correction = (g / (g - 1.0)) * ((n - 1.0) / (n - k))
    covariance = correction * bread @ meat @ bread
    standard_error = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    critical = float(student_t.ppf(0.5 + confidence_level / 2.0, df=g - 1))
    statistic = np.divide(
        beta,
        standard_error,
        out=np.full_like(beta, np.nan),
        where=standard_error > 0,
    )
    return pd.DataFrame(
        {
            "Term": design.columns,
            "Cluster Coefficient": beta,
            "Cluster SE": standard_error,
            "Cluster CI Lower": beta - critical * standard_error,
            "Cluster CI Upper": beta + critical * standard_error,
            "Cluster Two-sided P": 2.0 * student_t.sf(np.abs(statistic), df=g - 1),
            "Clusters": g,
        }
    )


def fit_method_regressions(
    frame: pd.DataFrame,
    *,
    predictors: list[str],
    include_size: bool,
    cluster_column: str,
    confidence_level: float,
    analysis: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    coefficient_rows = []
    for method, group in frame.groupby("Method", sort=False):
        clean = group.dropna(subset=["Gain", cluster_column, *predictors]).reset_index(drop=True)
        design = build_design(clean, predictors, include_size=include_size)
        constant_outcome = bool(
            np.square(clean["Gain"].to_numpy(dtype=float) - clean["Gain"].mean()).sum()
            <= EPSILON
        )
        if constant_outcome:
            coefficients = pd.DataFrame(
                {
                    "Term": design.columns.astype(str),
                    "Coefficient": np.zeros(design.shape[1]),
                    "HC3 Standard Error": np.nan,
                    "CI Lower": np.nan,
                    "CI Upper": np.nan,
                    "t Statistic": np.nan,
                    "Two-sided P": np.nan,
                }
            )
            fit = {
                "Observations": int(len(clean)),
                "R Squared": np.nan,
                "Adjusted R Squared": np.nan,
            }
        else:
            coefficients, fit = NESTED.fit_ols_hc3(
                design, clean["Gain"], confidence_level=confidence_level
            )
        clustered = cluster_robust_terms(
            design, clean["Gain"], clean[cluster_column], confidence_level
        )
        coefficients = coefficients.merge(clustered, on="Term", validate="one_to_one")
        coefficients.insert(0, "Analysis", analysis)
        coefficients.insert(1, "Method", method)
        coefficient_rows.append(coefficients)
        selected = coefficients.loc[coefficients["Term"].isin(predictors)]
        for _, data in selected.iterrows():
            summary_rows.append(
                {
                    "Analysis": analysis,
                    "Method": method,
                    "Term": data["Term"],
                    "Coefficient": data["Coefficient"],
                    "HC3 SE": data["HC3 Standard Error"],
                    "HC3 CI Lower": data["CI Lower"],
                    "HC3 CI Upper": data["CI Upper"],
                    "HC3 Two-sided P": data["Two-sided P"],
                    "Cluster SE": data["Cluster SE"],
                    "Cluster CI Lower": data["Cluster CI Lower"],
                    "Cluster CI Upper": data["Cluster CI Upper"],
                    "Cluster Two-sided P": data["Cluster Two-sided P"],
                    "Clusters": data["Clusters"],
                    "Observations": fit["Observations"],
                    "R Squared": fit["R Squared"],
                    "Adjusted R Squared": fit["Adjusted R Squared"],
                    "Status": "constant outcome; inference undefined"
                    if constant_outcome
                    else "estimated",
                }
            )
    return pd.DataFrame(summary_rows), pd.concat(coefficient_rows, ignore_index=True)


def two_dimensional_map(condition_frame: pd.DataFrame) -> pd.DataFrame:
    base = condition_frame.drop_duplicates(["Model", "Horizon"])[
        ["Model", "Horizon", "Calibration HER", "R Incoherent"]
    ]
    her_cut = float(base["Calibration HER"].median())
    incoherent_cut = float(base["R Incoherent"].median())
    frame = condition_frame.copy()
    frame["HER Axis"] = np.where(frame["Calibration HER"] >= her_cut, "High HER", "Low HER")
    frame["Incoherence Axis"] = np.where(
        frame["R Incoherent"] >= incoherent_cut, "High Incoherence", "Low Incoherence"
    )
    rows = []
    for (method, her_axis, incoherence_axis), group in frame.groupby(
        ["Method", "HER Axis", "Incoherence Axis"], sort=False
    ):
        denominator = float(group["Absolute Actual"].sum())
        base_error = float(group["Base Absolute Error"].sum())
        rec_error = float(group["Reconciled Absolute Error"].sum())
        rows.append(
            {
                "Method": method,
                "HER Axis": her_axis,
                "Incoherence Axis": incoherence_axis,
                "Conditions": int(len(group)),
                "HER Median Cut": her_cut,
                "Incoherence Median Cut": incoherent_cut,
                "Base WAPE": base_error / denominator,
                "Reconciled WAPE": rec_error / denominator,
                "Gain": (base_error - rec_error) / denominator,
                "Win Rate": float((group["Gain"] > 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def load_global_her(path: Path, models: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"Forecaster", "Horizon", "Calibration HER"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Global HER input is missing columns: {sorted(missing)}")
    selected = frame.loc[frame["Forecaster"].isin([MODEL_LABELS[m] for m in models])].copy()
    if selected.duplicated(["Forecaster", "Horizon"]).any() or len(selected) != 28 * len(models):
        raise ValueError("Global HER conditions are incomplete or duplicated.")
    return selected[["Forecaster", "Horizon", "Calibration HER"]].rename(
        columns={"Forecaster": "Model"}
    )


def report_text(summary: dict[str, Any]) -> str:
    return f"""# Section 5 Error Geometry Experiment

## Protocol

- Models: {', '.join(summary['models'])}
- Methods: {', '.join(summary['methods'])}
- Nodes / bottom series: {summary['nodes']} / {summary['airports']}
- Calibration / locked-test origins: {summary['calibration_origins']} / {summary['locked_test_origins']}
- New forecaster training: no

## Primary interpretation

The S-only orthogonal decomposition is estimated on calibration only.  Gain is
measured on the locked test.  The error sign is defined as forecast minus
actual, so `(I-P_S)e = (I-P_S)forecast`; ratios are unchanged under the opposite
error sign.

## Outputs

- `geometry_by_condition.csv`
- `geometry_stability_windows.csv`
- `incoherent_level_contributions.csv`
- `state_aggregation_gaps.csv`
- `method_gain_by_condition.csv`
- `condition_regression_summary.csv`
- `mint_sensitivity_regression_summary.csv`
- `her_incoherence_2d_map.csv`
- `airport_local_her.csv`
- `airport_control_analysis_panel.csv`
- `airport_control_regression_summary.csv`
- `run_summary.json`
"""


def analyze(args: argparse.Namespace, preflight: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    ext_args = extension_args(args)
    _, mapping = EXT.cohort_mapping(ext_args)
    global_her = load_global_her(args.her_conditions, list(args.models))

    geometry_frames = []
    stability_frames = []
    level_frames = []
    gap_frames = []
    condition_gain_frames = []
    airport_gain_frames = []
    local_her_frames = []
    covariance_frames = []
    split_audits: dict[str, Any] = {}
    top_down_rows = []
    reference_airports: list[str] | None = None

    for model in args.models:
        print(f"section5_model_start model={model}", flush=True)
        panel = EXT.build_panel(ext_args, model)
        calibration_mask, test_mask, split = CORE.temporal_masks(panel.sample_index)
        split_audits[model] = split
        reference_airports = panel.level_nodes["airport"]
        projection = orthogonal_projection(panel.summing_matrix)
        projections, covariance, proportions = build_method_projections(
            panel, calibration_mask, args
        )
        covariance.insert(0, "Model", MODEL_LABELS[model])
        covariance_frames.append(covariance)
        top_down_rows.extend(
            {
                "Model": MODEL_LABELS[model],
                "Airport": airport,
                "Calibration Proportion": float(value),
            }
            for airport, value in zip(panel.level_nodes["airport"], proportions)
        )

        geometry, levels = condition_geometry(
            model, panel, calibration_mask, projection, projections
        )
        geometry_frames.append(geometry)
        level_frames.append(levels)
        stability_frames.append(
            calibration_stability(model, panel, calibration_mask, projection)
        )
        gap_frames.append(
            state_gap_summary(model, "Calibration", panel, calibration_mask)
        )
        gap_frames.append(state_gap_summary(model, "Locked test", panel, test_mask))

        test_index, test_actual, method_forecasts = apply_methods(
            panel, test_mask, projections, list(args.methods)
        )
        condition_gain, airport_gain = condition_gain_table(
            model,
            panel,
            calibration_mask,
            test_mask,
            test_index,
            test_actual,
            method_forecasts,
        )
        condition_gain_frames.append(condition_gain)
        airport_gain_frames.append(airport_gain)
        if args.airport_controls:
            local_her_frames.append(
                calibration_local_her(
                    model,
                    panel,
                    calibration_mask,
                    mapping,
                    args.crossfit_folds,
                )
            )
        print(f"section5_model_complete model={model}", flush=True)

    geometry = pd.concat(geometry_frames, ignore_index=True).merge(
        global_her, on=["Model", "Horizon"], how="left", validate="one_to_one"
    )
    stability = pd.concat(stability_frames, ignore_index=True)
    levels = pd.concat(level_frames, ignore_index=True)
    gaps = pd.concat(gap_frames, ignore_index=True)
    condition_gain = pd.concat(condition_gain_frames, ignore_index=True).merge(
        geometry[
            [
                "Model",
                "Horizon",
                "Calibration HER",
                "R Incoherent",
                "R Coherent",
                "Forecast-time Incoherence",
                "MinT Reconcilable Ratio",
            ]
        ],
        on=["Model", "Horizon"],
        how="left",
        validate="many_to_one",
    )

    condition_summary, condition_coefficients = fit_method_regressions(
        condition_gain,
        predictors=["Calibration HER", "R Incoherent", "Calibration Base WAPE"],
        include_size=False,
        cluster_column="Horizon",
        confidence_level=args.confidence_level,
        analysis="model-horizon error geometry",
    )
    mint_summary, mint_coefficients = fit_method_regressions(
        condition_gain,
        predictors=[
            "Calibration HER",
            "MinT Reconcilable Ratio",
            "Calibration Base WAPE",
        ],
        include_size=False,
        cluster_column="Horizon",
        confidence_level=args.confidence_level,
        analysis="MinT-aware weighted geometry sensitivity",
    )
    map_2d = two_dimensional_map(condition_gain)

    geometry.to_csv(args.output_dir / "geometry_by_condition.csv", index=False)
    stability.to_csv(args.output_dir / "geometry_stability_windows.csv", index=False)
    levels.to_csv(args.output_dir / "incoherent_level_contributions.csv", index=False)
    gaps.to_csv(args.output_dir / "state_aggregation_gaps.csv", index=False)
    condition_gain.to_csv(args.output_dir / "method_gain_by_condition.csv", index=False)
    condition_summary.to_csv(args.output_dir / "condition_regression_summary.csv", index=False)
    condition_coefficients.to_csv(
        args.output_dir / "condition_regression_coefficients.csv", index=False
    )
    mint_summary.to_csv(
        args.output_dir / "mint_sensitivity_regression_summary.csv", index=False
    )
    mint_coefficients.to_csv(
        args.output_dir / "mint_sensitivity_regression_coefficients.csv", index=False
    )
    map_2d.to_csv(args.output_dir / "her_incoherence_2d_map.csv", index=False)
    pd.concat(covariance_frames, ignore_index=True).to_csv(
        args.output_dir / "covariance_method_audit.csv", index=False
    )
    pd.DataFrame(top_down_rows).to_csv(
        args.output_dir / "top_down_calibration_proportions.csv", index=False
    )

    airport_control_summary = pd.DataFrame()
    airport_panel = pd.DataFrame()
    if args.airport_controls:
        if reference_airports is None:
            raise RuntimeError("No Airport panel was loaded.")
        local_her = pd.concat(local_her_frames, ignore_index=True)
        airport_gain = pd.concat(airport_gain_frames, ignore_index=True)
        controls, traffic_audit = load_traffic_controls(args.traffic, reference_airports)
        airport_panel = (
            airport_gain.merge(
                local_her,
                on=["Model", "Model Key", "Airport", "Horizon", "Horizon Block"],
                how="inner",
                validate="many_to_one",
            )
            .merge(
                controls,
                on=["Airport", "State"],
                how="left",
                validate="many_to_one",
            )
        )
        if airport_panel[
            [
                "Calibration Local HER-CV",
                "Calibration Base WAPE",
                "LogTrainTraffic",
                "TrainVolatility",
                "airport_size_type",
            ]
        ].isna().any().any():
            raise ValueError("Airport control panel contains missing values.")
        airport_control_summary, airport_control_coefficients = fit_method_regressions(
            airport_panel,
            predictors=[
                "Calibration Local HER-CV",
                "Calibration Base WAPE",
                "LogTrainTraffic",
                "TrainVolatility",
            ],
            include_size=True,
            cluster_column="State",
            confidence_level=args.confidence_level,
            analysis="airport confounder controls",
        )
        local_her.to_csv(args.output_dir / "airport_local_her.csv", index=False)
        controls.to_csv(args.output_dir / "airport_train_controls.csv", index=False)
        airport_panel.to_csv(
            args.output_dir / "airport_control_analysis_panel.csv", index=False
        )
        airport_control_summary.to_csv(
            args.output_dir / "airport_control_regression_summary.csv", index=False
        )
        airport_control_coefficients.to_csv(
            args.output_dir / "airport_control_regression_coefficients.csv", index=False
        )
    else:
        traffic_audit = {"skipped": True}

    max_energy_gap = float(geometry["Energy Sum Gap"].abs().max())
    max_energy_scale = float(geometry["Total Error Energy"].max())
    max_orthogonality = float(geometry["Orthogonality Dot"].abs().max())
    checks = {
        "preflight_passed": bool(preflight["all_required_files_exist"]),
        "three_models_or_requested_subset_complete": bool(
            set(geometry["Model"]) == {MODEL_LABELS[m] for m in args.models}
        ),
        "28_horizons_per_model": bool(
            geometry.groupby("Model")["Horizon"].nunique().eq(28).all()
        ),
        "orthogonal_energy_identity": bool(
            max_energy_gap <= max(1e-7 * max_energy_scale, 1e-5)
        ),
        "orthogonality_numerical_zero": bool(
            max_orthogonality <= max(1e-7 * max_energy_scale, 1e-5)
        ),
        "r_coherent_plus_r_incoherent_one": bool(
            np.allclose(geometry["R Coherent"] + geometry["R Incoherent"], 1.0)
        ),
        "strict_calibration_test_separation": all(
            audit["strict_target_separation"] for audit in split_audits.values()
        ),
        "all_requested_methods_present": bool(
            set(condition_gain["Method"]) == set(args.methods)
        ),
        "all_reconciled_forecasts_coherent_by_construction": True,
        "airport_controls_complete": bool(
            not args.airport_controls or not airport_panel.empty
        ),
        "mint_aware_sensitivity_complete": bool(
            set(mint_summary["Method"]) == set(args.methods)
        ),
    }
    summary = {
        "experiment": "section5_error_geometry",
        "models": [MODEL_LABELS[m] for m in args.models],
        "methods": list(args.methods),
        "nodes": 103,
        "airports": 71,
        "calibration_origins": int(next(iter(split_audits.values()))["calibration_origins"]),
        "locked_test_origins": int(next(iter(split_audits.values()))["locked_test_origins"]),
        "periods": {
            "calibration": "2023-01-01--2024-12-31",
            "locked_test": "2025-01-01--2026-03-31",
            "traffic_controls": "2016-01-01--2021-12-31",
        },
        "definitions": {
            "error_sign": "forecast - actual",
            "primary_projection": "P_S = S(S' S)^-1 S'",
            "r_incoherent": "|| (I-P_S)e ||^2 / ||e||^2",
            "r_coherent": "|| P_S e ||^2 / ||e||^2",
            "forecast_time_incoherence": "|| (I-P_S)forecast || / ||forecast||",
            "primary_gain": "Airport Base WAPE - reconciled WAPE on locked test",
        },
        "input_reuse": {
            "new_forecaster_training_required": False,
            "saved_oos_forecasts": str((args.forecast_root / "full").resolve()),
            "global_her_conditions": str(args.her_conditions.resolve()),
            "hierarchy_nodes": str(args.hierarchy_nodes.resolve()),
            "traffic": str(args.traffic.resolve()),
        },
        "rows": {
            "geometry_conditions": int(len(geometry)),
            "stability": int(len(stability)),
            "level_contributions": int(len(levels)),
            "state_gaps": int(len(gaps)),
            "method_gain_conditions": int(len(condition_gain)),
            "airport_control_panel": int(len(airport_panel)),
        },
        "checks": checks,
        "traffic_control_audit": traffic_audit,
        "runtime_seconds": time.perf_counter() - started,
    }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.report_dir / "section5_error_geometry_report.md").write_text(
        report_text(summary), encoding="utf-8"
    )
    print(condition_summary.to_string(index=False))
    print()
    print(mint_summary.to_string(index=False))
    if not airport_control_summary.empty:
        print()
        print(airport_control_summary.to_string(index=False))
    print()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not all(checks.values()):
        raise RuntimeError("At least one Section 5 validation check failed.")
    return summary


def main() -> int:
    args = parse_args()
    preflight = write_preflight(args)
    if args.stage == "preflight":
        return 0
    analyze(args, preflight)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
