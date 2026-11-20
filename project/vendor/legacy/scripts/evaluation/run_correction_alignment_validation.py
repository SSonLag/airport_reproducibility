#!/usr/bin/env python3
"""Validate whether reconciliation corrections align with forecast errors.

This is the follow-up experiment for Section 5.  It reuses the saved
103-node Europe/Region/State/Airport OOS forecasts and the reconciliation
builders already used by ``run_section5_error_geometry_experiment.py``.  It
does not train or update any forecasting model.

The script keeps calibration predictors and locked-test outcomes separate:

* calibration (2023--2024): correction/error inner product, cosine alignment,
  squared-error recoverable gain, WAPE-aligned gain, HER, and R_inc;
* locked test (2025--2026): method-specific Airport WAPE/RMSE gain;
* inference: model and exact-horizon fixed effects, horizon-clustered standard
  errors, plus a null-imposed wild cluster bootstrap over the 11 multi-Airport
  States;
* sensitivity: L2/RMSE versus L1/WAPE geometry and Europe/Region/State/Airport
  gain tables.

Only inspect required inputs::

    python scripts/evaluation/run_correction_alignment_validation.py \
        --stage preflight

Run the complete analysis later::

    python scripts/evaluation/run_correction_alignment_validation.py \
        --stage all --wild-bootstrap-reps 1999

The default methods are OLS, WLS, MinT-Shrink, LR16, and Top-down.  Bottom-up
is accepted as an optional diagnostic, but its Airport correction and gain are
identically zero by construction.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, t as student_t


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SECTION5_SCRIPT = (
    PROJECT_ROOT / "scripts/evaluation/run_section5_error_geometry_experiment.py"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/tables/correction_alignment_validation"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "outputs/reports/correction_alignment_validation"
DEFAULT_ALIGNMENT_METRICS = (
    "Inner Product per Cell",
    "Cosine Alignment",
    "L2 Recoverable Fraction",
    "Calibration WAPE Gain",
)
DEFAULT_METHODS = ("OLS", "WLS", "MinT-Shrink", "LR16", "Top-down")
CALIBRATION_WINDOWS = (
    ("2023-H1", "2023-01-01", "2023-06-30"),
    ("2023-H2", "2023-07-01", "2023-12-31"),
    ("2024-H1", "2024-01-01", "2024-06-30"),
    ("2024-H2", "2024-07-01", "2024-12-31"),
)
EPSILON = 1e-12


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


S5 = load_module("correction_alignment_section5", SECTION5_SCRIPT)
MODELS = S5.MODELS
MODEL_LABELS = S5.MODEL_LABELS
METHODS = S5.METHODS
LEVELS = S5.LEVELS
DESIGN = S5.DESIGN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "analyze", "all"), default="all")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(DEFAULT_METHODS))
    parser.add_argument("--forecast-root", type=Path, default=S5.DEFAULT_FORECAST_ROOT)
    parser.add_argument("--traffic", type=Path, default=S5.DEFAULT_TRAFFIC)
    parser.add_argument("--hierarchy-nodes", type=Path, default=S5.DEFAULT_HIERARCHY_NODES)
    parser.add_argument(
        "--legacy-dlinear-root", type=Path, default=S5.DEFAULT_LEGACY_DLINEAR_ROOT
    )
    parser.add_argument("--her-conditions", type=Path, default=S5.DEFAULT_HER_CONDITIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DESIGN.SEEDS))
    parser.add_argument("--crossfit-folds", type=int, default=5)
    parser.add_argument("--benchmark-repeats", type=int, default=1)
    parser.add_argument("--target-condition-number", type=float, default=1e10)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--wild-bootstrap-reps", type=int, default=999)
    parser.add_argument(
        "--wild-outcomes",
        choices=("wape", "rmse", "both"),
        default="wape",
        help="Outcome(s) receiving the expensive wild-cluster bootstrap.",
    )
    parser.add_argument("--random-seed", type=int, default=20260824)
    parser.add_argument(
        "--her-spec",
        choices=("global", "local", "both"),
        default="global",
        help="HER definition used in the Airport-level State-cluster sensitivity.",
    )
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("--models must not contain duplicates")
    if len(set(args.methods)) != len(args.methods):
        parser.error("--methods must not contain duplicates")
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        parser.error("--seeds must contain at least one unique seed")
    if args.crossfit_folds < 2:
        parser.error("--crossfit-folds must be at least 2")
    if args.wild_bootstrap_reps < 0:
        parser.error("--wild-bootstrap-reps must be non-negative")
    if not 0.5 < args.confidence_level < 1.0:
        parser.error("--confidence-level must be between 0.5 and 1.0")
    return args


def write_preflight(args: argparse.Namespace) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inventory, checks = S5.source_inventory(args)
    checks.update(
        {
            "experiment": "correction_alignment_validation",
            "new_forecaster_training_required": False,
            "requested_methods": list(args.methods),
            "section5_script_exists": SECTION5_SCRIPT.is_file(),
        }
    )
    checks["all_required_files_exist"] = bool(
        checks["all_required_files_exist"] and checks["section5_script_exists"]
    )
    inventory.to_csv(args.output_dir / "input_inventory.csv", index=False)
    (args.output_dir / "preflight.json").write_text(
        json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(inventory[["Category", "Model", "Level", "Seed", "Exists"]].to_string(index=False))
    print(json.dumps(checks, indent=2, ensure_ascii=False))
    if not checks["all_required_files_exist"]:
        missing = inventory.loc[~inventory["Exists"], "Path"].tolist()
        if not SECTION5_SCRIPT.is_file():
            missing.append(str(SECTION5_SCRIPT))
        raise FileNotFoundError("Missing correction-alignment inputs:\n" + "\n".join(missing))
    return checks


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if abs(denominator) > EPSILON else float("nan")


def correction_metrics(
    actual: np.ndarray,
    base: np.ndarray,
    reconciled: np.ndarray,
) -> dict[str, float | int]:
    """Summarize calibration alignment using e=base-actual and c=base-rec."""

    y = np.asarray(actual, dtype=float)
    base_values = np.asarray(base, dtype=float)
    rec_values = np.asarray(reconciled, dtype=float)
    error = base_values - y
    correction = base_values - rec_values
    rec_error = error - correction
    cells = int(error.size)
    inner = float(np.sum(error * correction))
    error_energy = float(np.square(error).sum())
    correction_energy = float(np.square(correction).sum())
    rec_error_energy = float(np.square(rec_error).sum())
    l2_recoverable = 2.0 * inner - correction_energy
    absolute_actual = float(np.abs(y).sum())
    base_absolute_error = float(np.abs(error).sum())
    rec_absolute_error = float(np.abs(rec_error).sum())
    base_rmse = float(np.sqrt(np.square(error).mean()))
    rec_rmse = float(np.sqrt(np.square(rec_error).mean()))
    denominator = float(np.sqrt(error_energy * correction_energy))
    return {
        "Cells": cells,
        "Inner Product": inner,
        "Inner Product per Cell": safe_ratio(inner, cells),
        "Cosine Alignment": safe_ratio(inner, denominator),
        "Error Energy": error_energy,
        "Correction Energy": correction_energy,
        "Correction Norm Ratio": safe_ratio(
            float(np.sqrt(correction_energy)), float(np.sqrt(error_energy))
        ),
        "L2 Recoverable Gain": l2_recoverable,
        "L2 Recoverable Gain per Cell": safe_ratio(l2_recoverable, cells),
        "L2 Recoverable Fraction": safe_ratio(l2_recoverable, error_energy),
        "Calibration Base RMSE": base_rmse,
        "Calibration Reconciled RMSE": rec_rmse,
        "Calibration RMSE Gain": base_rmse - rec_rmse,
        "Calibration Base WAPE": safe_ratio(base_absolute_error, absolute_actual),
        "Calibration Reconciled WAPE": safe_ratio(rec_absolute_error, absolute_actual),
        "Calibration WAPE Gain": safe_ratio(
            base_absolute_error - rec_absolute_error, absolute_actual
        ),
        "Squared Error Identity Gap": error_energy - rec_error_energy - l2_recoverable,
    }


def locked_test_metrics(
    actual: np.ndarray,
    base: np.ndarray,
    reconciled: np.ndarray,
) -> dict[str, float]:
    y = np.asarray(actual, dtype=float)
    base_values = np.asarray(base, dtype=float)
    rec_values = np.asarray(reconciled, dtype=float)
    denominator = float(np.abs(y).sum())
    base_abs = float(np.abs(base_values - y).sum())
    rec_abs = float(np.abs(rec_values - y).sum())
    base_rmse = float(np.sqrt(np.square(base_values - y).mean()))
    rec_rmse = float(np.sqrt(np.square(rec_values - y).mean()))
    return {
        "Locked Test Base WAPE": safe_ratio(base_abs, denominator),
        "Locked Test Reconciled WAPE": safe_ratio(rec_abs, denominator),
        "Locked Test WAPE Gain": safe_ratio(base_abs - rec_abs, denominator),
        "Locked Test Base RMSE": base_rmse,
        "Locked Test Reconciled RMSE": rec_rmse,
        "Locked Test RMSE Gain": base_rmse - rec_rmse,
    }


def hierarchy_level_rows(
    model: str,
    panel: Any,
    test_index: pd.DataFrame,
    test_actual: np.ndarray,
    test_base: np.ndarray,
    method_forecasts: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for horizon in range(1, 29):
        selected = test_index["lead"].eq(horizon).to_numpy()
        for method, forecast in method_forecasts.items():
            for level, level_slice in panel.level_slices.items():
                rows.append(
                    {
                        "Model": MODEL_LABELS[model],
                        "Model Key": model,
                        "Horizon": horizon,
                        "Horizon Block": f"H{(horizon - 1) // 7 + 1}",
                        "Method": method,
                        "Level": level.title(),
                        **locked_test_metrics(
                            test_actual[selected, level_slice],
                            test_base[selected, level_slice],
                            forecast[selected, level_slice],
                        ),
                    }
                )
    return rows


def window_alignment_rows(
    model: str,
    panel: Any,
    calibration_index: pd.DataFrame,
    calibration_actual: np.ndarray,
    calibration_base: np.ndarray,
    method_forecasts: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    airport_slice = panel.airport_slice
    for window, start, end in CALIBRATION_WINDOWS:
        in_window = calibration_index["target_date"].between(start, end).to_numpy()
        for horizon in range(1, 29):
            selected = in_window & calibration_index["lead"].eq(horizon).to_numpy()
            if not selected.any():
                continue
            for method, forecast in method_forecasts.items():
                rows.append(
                    {
                        "Model": MODEL_LABELS[model],
                        "Model Key": model,
                        "Window": window,
                        "Horizon": horizon,
                        "Horizon Block": f"H{(horizon - 1) // 7 + 1}",
                        "Method": method,
                        **correction_metrics(
                            calibration_actual[selected, airport_slice],
                            calibration_base[selected, airport_slice],
                            forecast[selected, airport_slice],
                        ),
                    }
                )
    return rows


def collect_model_results(
    args: argparse.Namespace,
    model: str,
    mapping: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    ext_args = S5.extension_args(args)
    panel = S5.EXT.build_panel(ext_args, model)
    calibration_mask, test_mask, split = S5.CORE.temporal_masks(panel.sample_index)
    ols_projection = S5.orthogonal_projection(panel.summing_matrix)
    projections, _, _ = S5.build_method_projections(panel, calibration_mask, args)

    cal_index, cal_actual, cal_forecasts = S5.apply_methods(
        panel, calibration_mask, projections, list(args.methods)
    )
    test_index, test_actual, test_forecasts = S5.apply_methods(
        panel, test_mask, projections, list(args.methods)
    )
    cal_base = panel.base_forecast[calibration_mask]
    test_base = panel.base_forecast[test_mask]
    airport_slice = panel.airport_slice
    airports = list(panel.level_nodes["airport"])
    airport_to_state = mapping.set_index("airport")["state"].to_dict()

    condition_rows: list[dict[str, Any]] = []
    airport_rows: list[dict[str, Any]] = []
    for horizon in range(1, 29):
        cal_rows = cal_index["lead"].eq(horizon).to_numpy()
        test_rows = test_index["lead"].eq(horizon).to_numpy()
        full_error = cal_base[cal_rows] - cal_actual[cal_rows]
        incoherent = full_error - full_error @ ols_projection.T
        for method in args.methods:
            cal_rec = cal_forecasts[method]
            test_rec = test_forecasts[method]
            condition_rows.append(
                {
                    "Model": MODEL_LABELS[model],
                    "Model Key": model,
                    "Horizon": horizon,
                    "Horizon Block": f"H{(horizon - 1) // 7 + 1}",
                    "Method": method,
                    **correction_metrics(
                        cal_actual[cal_rows, airport_slice],
                        cal_base[cal_rows, airport_slice],
                        cal_rec[cal_rows, airport_slice],
                    ),
                    **locked_test_metrics(
                        test_actual[test_rows, airport_slice],
                        test_base[test_rows, airport_slice],
                        test_rec[test_rows, airport_slice],
                    ),
                }
            )
            for position, airport in enumerate(airports):
                cal_error_airport = full_error[:, airport_slice][:, position]
                cal_incoherent_airport = incoherent[:, airport_slice][:, position]
                airport_rows.append(
                    {
                        "Model": MODEL_LABELS[model],
                        "Model Key": model,
                        "Airport": airport,
                        "State": airport_to_state[airport],
                        "Horizon": horizon,
                        "Horizon Block": f"H{(horizon - 1) // 7 + 1}",
                        "Method": method,
                        "Airport R Incoherent": safe_ratio(
                            float(np.square(cal_incoherent_airport).sum()),
                            float(np.square(cal_error_airport).sum()),
                        ),
                        **correction_metrics(
                            cal_actual[cal_rows, airport_slice][:, position],
                            cal_base[cal_rows, airport_slice][:, position],
                            cal_rec[cal_rows, airport_slice][:, position],
                        ),
                        **locked_test_metrics(
                            test_actual[test_rows, airport_slice][:, position],
                            test_base[test_rows, airport_slice][:, position],
                            test_rec[test_rows, airport_slice][:, position],
                        ),
                    }
                )

    geometry, _ = S5.condition_geometry(
        model, panel, calibration_mask, ols_projection, projections
    )
    local_her = S5.calibration_local_her(
        model, panel, calibration_mask, mapping, args.crossfit_folds
    )
    level_rows = hierarchy_level_rows(
        model, panel, test_index, test_actual, test_base, test_forecasts
    )
    windows = window_alignment_rows(
        model, panel, cal_index, cal_actual, cal_base, cal_forecasts
    )
    return (
        pd.DataFrame(condition_rows),
        pd.DataFrame(airport_rows),
        geometry,
        local_her,
        pd.DataFrame(level_rows),
        pd.DataFrame(windows),
        split,
    )


def correlation_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for method, group in frame.groupby("Method", sort=False):
        for outcome_column in ("Locked Test WAPE Gain", "Locked Test RMSE Gain"):
            for metric in DEFAULT_ALIGNMENT_METRICS:
                pair = group[[metric, outcome_column]].replace(
                    [np.inf, -np.inf], np.nan
                ).dropna()
                if len(pair) < 4 or pair[metric].nunique() < 2 or pair[outcome_column].nunique() < 2:
                    pearson = pearson_p = spearman = spearman_p = float("nan")
                else:
                    pearson, pearson_p = pearsonr(pair[metric], pair[outcome_column])
                    spearman, spearman_p = spearmanr(pair[metric], pair[outcome_column])
                rows.append(
                    {
                        "Method": method,
                        "Outcome": outcome_column,
                        "Alignment Metric": metric,
                        "Conditions": int(len(pair)),
                        "Pearson R": float(pearson),
                        "Pearson P": float(pearson_p),
                        "Spearman Rho": float(spearman),
                        "Spearman P": float(spearman_p),
                    }
                )
    return pd.DataFrame(rows)


def window_rank_stability(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (model, method), group in frame.groupby(["Model", "Method"], sort=False):
        for metric in DEFAULT_ALIGNMENT_METRICS:
            pivot = group.pivot(index="Horizon", columns="Window", values=metric)
            for left, right in combinations(pivot.columns, 2):
                pair = pivot[[left, right]].dropna()
                if len(pair) < 4 or pair[left].nunique() < 2 or pair[right].nunique() < 2:
                    rho = p_value = float("nan")
                else:
                    rho, p_value = spearmanr(pair[left], pair[right])
                rows.append(
                    {
                        "Model": model,
                        "Method": method,
                        "Alignment Metric": metric,
                        "Window A": left,
                        "Window B": right,
                        "Horizons": int(len(pair)),
                        "Spearman Rho": float(rho),
                        "Two-sided P": float(p_value),
                    }
                )
    return pd.DataFrame(rows)


def run_condition_regressions(
    frame: pd.DataFrame,
    confidence_level: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries: list[pd.DataFrame] = []
    coefficients: list[pd.DataFrame] = []
    for outcome in ("Locked Test WAPE Gain", "Locked Test RMSE Gain"):
        for alignment in DEFAULT_ALIGNMENT_METRICS:
            working = frame.copy()
            working["Gain"] = working[outcome]
            estimable = working.groupby("Method")[alignment].transform("nunique") > 1
            working = working.loc[estimable].copy()
            if working.empty:
                continue
            predictors = [
                "Calibration HER",
                "R Incoherent",
                alignment,
                "Calibration Base WAPE",
            ]
            summary, coefficient = S5.fit_method_regressions(
                working,
                predictors=predictors,
                include_size=False,
                cluster_column="Horizon",
                confidence_level=confidence_level,
                analysis="correction alignment joint OOS regression",
            )
            summary.insert(1, "Outcome", outcome)
            summary.insert(2, "Alignment Metric", alignment)
            coefficient.insert(1, "Outcome", outcome)
            coefficient.insert(2, "Alignment Metric", alignment)
            summaries.append(summary)
            coefficients.append(coefficient)
    return pd.concat(summaries, ignore_index=True), pd.concat(coefficients, ignore_index=True)


def standardized_fixed_effect_design(
    frame: pd.DataFrame,
    predictors: list[str],
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    pieces: list[pd.DataFrame | pd.Series] = [
        pd.Series(1.0, index=frame.index, name="Intercept")
    ]
    scaling: dict[str, tuple[float, float]] = {}
    for predictor in predictors:
        values = frame[predictor].astype(float)
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        if std <= EPSILON:
            raise ValueError(f"Predictor is constant: {predictor}")
        pieces.append(((values - mean) / std).rename(predictor))
        scaling[predictor] = (mean, std)
    pieces.extend(
        [
            pd.get_dummies(frame["Model"], prefix="Model", drop_first=True, dtype=float),
            pd.get_dummies(
                frame["Horizon"].astype(str), prefix="Horizon", drop_first=True, dtype=float
            ),
        ]
    )
    design = pd.concat(pieces, axis=1).astype(float)
    if np.linalg.matrix_rank(design.to_numpy()) != design.shape[1]:
        raise ValueError("Airport fixed-effect design is rank deficient.")
    return design, scaling


def cluster_standard_errors(
    design: np.ndarray,
    residual: np.ndarray,
    clusters: np.ndarray,
) -> np.ndarray:
    bread = np.linalg.pinv(design.T @ design)
    unique = np.unique(clusters)
    meat = np.zeros((design.shape[1], design.shape[1]), dtype=float)
    for cluster in unique:
        selected = clusters == cluster
        score = design[selected].T @ residual[selected]
        meat += np.outer(score, score)
    n, k, g = len(residual), design.shape[1], len(unique)
    if g < 3 or n <= k:
        raise ValueError("Too few clusters or residual degrees of freedom.")
    correction = (g / (g - 1.0)) * ((n - 1.0) / (n - k))
    covariance = correction * bread @ meat @ bread
    return np.sqrt(np.maximum(np.diag(covariance), 0.0))


def fit_airport_cluster_model(
    frame: pd.DataFrame,
    *,
    outcome: str,
    predictors: list[str],
    confidence_level: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    required = [outcome, "State", "Model", "Horizon", *predictors]
    clean = frame[required].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    state_sizes = clean.groupby("State").size()
    clean = clean.loc[clean["State"].isin(state_sizes.loc[state_sizes >= 2].index)].reset_index(
        drop=True
    )
    design_frame, scaling = standardized_fixed_effect_design(clean, predictors)
    design = design_frame.to_numpy(dtype=float)
    y = clean[outcome].to_numpy(dtype=float)
    clusters = clean["State"].astype(str).to_numpy()
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    fitted = design @ beta
    residual = y - fitted
    standard_error = cluster_standard_errors(design, residual, clusters)
    cluster_count = int(pd.Series(clusters).nunique())
    critical = float(student_t.ppf(0.5 + confidence_level / 2.0, cluster_count - 1))
    statistic = np.divide(
        beta, standard_error, out=np.full_like(beta, np.nan), where=standard_error > 0
    )
    coefficients = pd.DataFrame(
        {
            "Term": design_frame.columns,
            "Coefficient": beta,
            "State Cluster SE": standard_error,
            "Cluster CI Lower": beta - critical * standard_error,
            "Cluster CI Upper": beta + critical * standard_error,
            "Cluster Two-sided P": 2.0
            * student_t.sf(np.abs(statistic), df=cluster_count - 1),
            "States": cluster_count,
            "Observations": len(clean),
        }
    )
    context = {
        "clean": clean,
        "design_frame": design_frame,
        "design": design,
        "outcome": y,
        "clusters": clusters,
        "beta": beta,
        "fitted": fitted,
        "residual": residual,
        "standard_error": standard_error,
        "scaling": scaling,
    }
    return coefficients, context


def wild_cluster_bootstrap(
    frame: pd.DataFrame,
    *,
    outcome: str,
    predictors: list[str],
    target: str,
    confidence_level: float,
    repetitions: int,
    random_seed: int,
) -> dict[str, Any]:
    coefficients, context = fit_airport_cluster_model(
        frame, outcome=outcome, predictors=predictors, confidence_level=confidence_level
    )
    full_design_frame = context["design_frame"]
    full_design = context["design"]
    y = context["outcome"]
    clusters = context["clusters"]
    target_position = int(full_design_frame.columns.get_loc(target))
    observed_beta = float(context["beta"][target_position])
    observed_se = float(context["standard_error"][target_position])
    observed_t = safe_ratio(observed_beta, observed_se)

    restricted_predictors = [predictor for predictor in predictors if predictor != target]
    restricted_frame, _ = standardized_fixed_effect_design(context["clean"], restricted_predictors)
    restricted_design = restricted_frame.to_numpy(dtype=float)
    restricted_solver = np.linalg.pinv(restricted_design)
    full_solver = np.linalg.pinv(full_design)
    restricted_beta = restricted_solver @ y
    restricted_fitted = restricted_design @ restricted_beta
    restricted_residual = y - restricted_fitted
    unique_states = np.unique(clusters)
    rng = np.random.default_rng(random_seed)
    null_t: list[float] = []
    unrestricted_beta: list[float] = []
    for _ in range(repetitions):
        weights = dict(zip(unique_states, rng.choice((-1.0, 1.0), size=len(unique_states))))
        row_weights = np.asarray([weights[state] for state in clusters], dtype=float)

        y_null = restricted_fitted + restricted_residual * row_weights
        beta_null = full_solver @ y_null
        residual_null = y_null - full_design @ beta_null
        se_null = cluster_standard_errors(full_design, residual_null, clusters)
        t_null = safe_ratio(float(beta_null[target_position]), float(se_null[target_position]))
        if np.isfinite(t_null):
            null_t.append(t_null)

        y_unrestricted = context["fitted"] + context["residual"] * row_weights
        beta_unrestricted = full_solver @ y_unrestricted
        unrestricted_beta.append(float(beta_unrestricted[target_position]))

    if null_t:
        wild_p = (1.0 + np.sum(np.abs(null_t) >= abs(observed_t))) / (1.0 + len(null_t))
    else:
        wild_p = float("nan")
    if unrestricted_beta:
        alpha = 1.0 - confidence_level
        ci_low, ci_high = np.quantile(
            np.asarray(unrestricted_beta), [alpha / 2.0, 1.0 - alpha / 2.0]
        )
    else:
        ci_low = ci_high = float("nan")
    target_row = coefficients.loc[coefficients["Term"].eq(target)].iloc[0]
    return {
        "Term": target,
        "Coefficient": observed_beta,
        "State Cluster SE": observed_se,
        "Cluster t": observed_t,
        "Cluster Two-sided P": float(target_row["Cluster Two-sided P"]),
        "Wild Null-imposed P": float(wild_p),
        "Wild Percentile CI Lower": float(ci_low),
        "Wild Percentile CI Upper": float(ci_high),
        "Wild Repetitions Requested": int(repetitions),
        "Wild Repetitions Valid": int(len(null_t)),
        "States": int(pd.Series(clusters).nunique()),
        "Observations": int(len(y)),
    }


def run_airport_state_sensitivity(
    frame: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    coefficient_frames: list[pd.DataFrame] = []
    bootstrap_rows: list[dict[str, Any]] = []
    her_specs = []
    if args.her_spec in ("global", "both"):
        her_specs.append(("Global REML-HER", "Calibration HER"))
    if args.her_spec in ("local", "both"):
        her_specs.append(("Airport Local HER-CV", "Calibration Local HER-CV"))
    wild_outcomes = {
        "wape": {"Locked Test WAPE Gain"},
        "rmse": {"Locked Test RMSE Gain"},
        "both": {"Locked Test WAPE Gain", "Locked Test RMSE Gain"},
    }[args.wild_outcomes]
    for her_label, her_column in her_specs:
        for method, method_frame in frame.groupby("Method", sort=False):
            for outcome in ("Locked Test WAPE Gain", "Locked Test RMSE Gain"):
                for alignment in DEFAULT_ALIGNMENT_METRICS:
                    if method_frame[alignment].nunique(dropna=True) <= 1:
                        continue
                    predictors = [
                        her_column,
                        "Airport R Incoherent",
                        alignment,
                        "Calibration Base WAPE",
                    ]
                    coefficients, _ = fit_airport_cluster_model(
                        method_frame,
                        outcome=outcome,
                        predictors=predictors,
                        confidence_level=args.confidence_level,
                    )
                    coefficients.insert(0, "HER Specification", her_label)
                    coefficients.insert(1, "Method", method)
                    coefficients.insert(2, "Outcome", outcome)
                    coefficients.insert(3, "Alignment Metric", alignment)
                    coefficient_frames.append(coefficients)
                    if args.wild_bootstrap_reps > 0 and outcome in wild_outcomes:
                        bootstrap_rows.append(
                            {
                                "HER Specification": her_label,
                                "Method": method,
                                "Outcome": outcome,
                                "Alignment Metric": alignment,
                                **wild_cluster_bootstrap(
                                    method_frame,
                                    outcome=outcome,
                                    predictors=predictors,
                                    target=alignment,
                                    confidence_level=args.confidence_level,
                                    repetitions=args.wild_bootstrap_reps,
                                    random_seed=args.random_seed
                                    + len(bootstrap_rows) * 1009,
                                ),
                            }
                        )
    return pd.concat(coefficient_frames, ignore_index=True), pd.DataFrame(bootstrap_rows)


def report_text(summary: dict[str, Any]) -> str:
    return f"""# Correction Alignment Validation

## Protocol

- Models: {', '.join(summary['models'])}
- Methods: {', '.join(summary['methods'])}
- Calibration: {summary['periods']['calibration']}
- Locked test: {summary['periods']['locked_test']}
- Wild cluster bootstrap: {summary['wild_bootstrap_reps']} repetitions over 11 States
- New forecaster training: no

## Primary model

`Locked-test gain ~ calibration HER + calibration R_inc + calibration alignment
+ calibration Base WAPE + forecaster FE + exact-horizon FE`

The condition-level model uses horizon-clustered inference.  The Airport-level
sensitivity uses State-clustered inference and a null-imposed Rademacher wild
cluster bootstrap.  L2/RMSE and L1/WAPE outcomes are reported separately.

## Outputs

- `correction_alignment_by_condition.csv`
- `correction_alignment_by_airport.csv`
- `correction_alignment_by_window.csv`
- `alignment_window_rank_stability.csv`
- `gain_by_hierarchy_level.csv`
- `alignment_gain_correlations.csv`
- `joint_regression_summary.csv`
- `joint_regression_coefficients.csv`
- `airport_state_cluster_coefficients.csv`
- `airport_wild_cluster_bootstrap.csv`
- `run_summary.json`

## Interpretation rule

Alignment is useful as a prospective diagnostic only if a calibration-only
alignment measure has a consistent sign for locked-test gain after HER,
R_inc, base difficulty, model effects, and horizon effects are controlled.
The L2 identity is not treated as proof of WAPE improvement; the WAPE-aligned
calibration measure and locked-test WAPE outcome are reported separately.
"""


def analyze(args: argparse.Namespace, preflight: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    ext_args = S5.extension_args(args)
    _, mapping = S5.EXT.cohort_mapping(ext_args)
    global_her = S5.load_global_her(args.her_conditions, list(args.models))

    condition_frames: list[pd.DataFrame] = []
    airport_frames: list[pd.DataFrame] = []
    geometry_frames: list[pd.DataFrame] = []
    local_her_frames: list[pd.DataFrame] = []
    level_frames: list[pd.DataFrame] = []
    window_frames: list[pd.DataFrame] = []
    split_audits: dict[str, Any] = {}
    for model in args.models:
        print(f"correction_alignment_model_start model={model}", flush=True)
        (
            condition,
            airport,
            geometry,
            local_her,
            levels,
            windows,
            split,
        ) = collect_model_results(args, model, mapping)
        condition_frames.append(condition)
        airport_frames.append(airport)
        geometry_frames.append(geometry)
        local_her_frames.append(local_her)
        level_frames.append(levels)
        window_frames.append(windows)
        split_audits[model] = split
        print(f"correction_alignment_model_complete model={model}", flush=True)

    geometry = pd.concat(geometry_frames, ignore_index=True)[
        ["Model", "Horizon", "R Incoherent", "R Coherent"]
    ]
    condition = (
        pd.concat(condition_frames, ignore_index=True)
        .merge(global_her, on=["Model", "Horizon"], how="left", validate="many_to_one")
        .merge(geometry, on=["Model", "Horizon"], how="left", validate="many_to_one")
    )
    local_her = pd.concat(local_her_frames, ignore_index=True)
    airport = (
        pd.concat(airport_frames, ignore_index=True)
        .merge(global_her, on=["Model", "Horizon"], how="left", validate="many_to_one")
        .merge(
            local_her[
                [
                    "Model",
                    "Model Key",
                    "Airport",
                    "State",
                    "Horizon",
                    "Horizon Block",
                    "Calibration Local HER-CV",
                ]
            ],
            on=["Model", "Model Key", "Airport", "State", "Horizon", "Horizon Block"],
            how="inner",
            validate="many_to_one",
        )
    )
    levels = pd.concat(level_frames, ignore_index=True)
    windows = pd.concat(window_frames, ignore_index=True)

    correlations = correlation_summary(condition)
    stability = window_rank_stability(windows)
    joint_summary, joint_coefficients = run_condition_regressions(
        condition, args.confidence_level
    )
    airport_coefficients, wild_bootstrap = run_airport_state_sensitivity(airport, args)

    condition.to_csv(args.output_dir / "correction_alignment_by_condition.csv", index=False)
    airport.to_csv(args.output_dir / "correction_alignment_by_airport.csv", index=False)
    windows.to_csv(args.output_dir / "correction_alignment_by_window.csv", index=False)
    stability.to_csv(args.output_dir / "alignment_window_rank_stability.csv", index=False)
    levels.to_csv(args.output_dir / "gain_by_hierarchy_level.csv", index=False)
    correlations.to_csv(args.output_dir / "alignment_gain_correlations.csv", index=False)
    joint_summary.to_csv(args.output_dir / "joint_regression_summary.csv", index=False)
    joint_coefficients.to_csv(
        args.output_dir / "joint_regression_coefficients.csv", index=False
    )
    airport_coefficients.to_csv(
        args.output_dir / "airport_state_cluster_coefficients.csv", index=False
    )
    wild_bootstrap.to_csv(
        args.output_dir / "airport_wild_cluster_bootstrap.csv", index=False
    )

    identity_tolerance = float(condition["Squared Error Identity Gap"].abs().max())
    identity_scale = float(condition["Error Energy"].abs().max())
    expected_conditions = len(args.models) * 28 * len(args.methods)
    expected_levels = expected_conditions * len(LEVELS)
    checks = {
        "preflight_passed": bool(preflight["all_required_files_exist"]),
        "condition_panel_complete": len(condition) == expected_conditions,
        "all_requested_methods_present": set(condition["Method"]) == set(args.methods),
        "all_models_and_horizons_present": bool(
            condition.groupby("Model")["Horizon"].nunique().eq(28).all()
        ),
        "l2_identity_numerical_zero": identity_tolerance
        <= max(1e-8 * identity_scale, 1e-5),
        "eleven_state_sensitivity_panel": airport["State"].nunique() == 11,
        "hierarchy_level_gain_complete": len(levels) == expected_levels,
        "strict_calibration_test_separation": all(
            split["strict_target_separation"] for split in split_audits.values()
        ),
        "no_new_forecaster_training_required": True,
    }
    summary = {
        "experiment": "correction_alignment_validation",
        "models": [MODEL_LABELS[model] for model in args.models],
        "methods": list(args.methods),
        "periods": {
            "calibration": "2023-01-01--2024-12-31",
            "locked_test": "2025-01-01--2026-03-31",
        },
        "definitions": {
            "error": "base forecast - actual",
            "correction": "base forecast - reconciled forecast",
            "inner_product": "e_B' c_B",
            "cosine": "e_B'c_B / (||e_B|| ||c_B||)",
            "l2_recoverable_gain": "2 e_B'c_B - ||c_B||^2",
            "primary_regression": (
                "locked-test gain ~ calibration HER + R_inc + alignment + "
                "calibration Base WAPE + model FE + exact-horizon FE"
            ),
        },
        "wild_bootstrap_reps": args.wild_bootstrap_reps,
        "wild_bootstrap_outcomes": args.wild_outcomes,
        "airport_her_specification": args.her_spec,
        "rows": {
            "conditions": int(len(condition)),
            "airports": int(len(airport)),
            "windows": int(len(windows)),
            "hierarchy_levels": int(len(levels)),
            "joint_regression_terms": int(len(joint_summary)),
            "wild_bootstrap_results": int(len(wild_bootstrap)),
        },
        "checks": checks,
        "runtime_seconds": time.perf_counter() - started,
    }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.report_dir / "correction_alignment_validation_report.md").write_text(
        report_text(summary), encoding="utf-8"
    )
    print(joint_summary.to_string(index=False))
    if not wild_bootstrap.empty:
        print()
        print(wild_bootstrap.to_string(index=False))
    print()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not all(checks.values()):
        raise RuntimeError("At least one correction-alignment validation check failed.")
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
