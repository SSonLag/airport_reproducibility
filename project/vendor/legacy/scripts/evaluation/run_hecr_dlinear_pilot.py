#!/usr/bin/env python3
"""Run a leakage-safe HECR pilot across saved EUROCONTROL forecasts.

HECR (working name: Hierarchical Error Correction Regression) predicts each
Airport base-forecast error from the observable State--Airport disagreement

    d_s = state_base_s - sum_{i in s} airport_base_i
    actual_i - airport_base_i = alpha_i + beta_i d_s + epsilon_i.

Coefficients and MinT covariance are estimated separately per forecaster on the purged 2023--2024
calibration targets.  They are frozen before evaluation on the locked
2025--2026 test targets.  No forecasting model is retrained.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORE_SCRIPT = (
    PROJECT_ROOT
    / "scripts"
    / "evaluation"
    / "run_low_rank_mint_confirmatory_experiment.py"
)


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


CORE = load_module("hecr_confirmatory_core", CORE_SCRIPT)
DESIGN = CORE.DESIGN
LOW_RANK = CORE.LOW_RANK
MINT = CORE.MINT

METHOD_ORDER = ("Base", "Bias-only", "OLS", "MinT-Shrink", "HECR")
MODEL_CHOICES = ("dlinear", "timemixer", "olinear")
MODEL_LABELS = {
    "dlinear": "DLinear",
    "timemixer": "TimeMixer",
    "olinear": "OLinear",
}
DEFAULT_FORECAST_ROOT = (
    PROJECT_ROOT / "outputs" / "forecasting" / "low_rank_mint_extension"
)
DEFAULT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables" / "hecr_forecaster_pilot"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "outputs" / "reports" / "hecr_forecaster_pilot"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast-root", type=Path, default=DEFAULT_FORECAST_ROOT)
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_CHOICES,
        default=list(MODEL_CHOICES),
        help="Saved base forecasters to evaluate; default runs all three.",
    )
    parser.add_argument("--hierarchy-nodes", type=Path, default=DESIGN.DEFAULT_HIERARCHY_NODES)
    parser.add_argument("--legacy-dlinear-root", type=Path, default=DESIGN.DEFAULT_DLINEAR_ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DESIGN.SEEDS))
    parser.add_argument(
        "--hecr-scope",
        choices=("airport", "airport_horizon"),
        default="airport",
        help="Fit one coefficient per Airport (primary) or per Airport x H1-H4.",
    )
    parser.add_argument(
        "--run-horizon-sensitivity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also evaluate Airport x H1-H4 coefficients when primary scope is Airport.",
    )
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--bootstrap-block-origins", type=int, default=4)
    parser.add_argument("--bootstrap-seed", type=int, default=20260821)
    parser.add_argument(
        "--clip-nonnegative",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Optional sensitivity; disabled for the primary comparison.",
    )
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("--models contains duplicates")
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        parser.error("--seeds must contain at least one unique seed")
    if args.bootstrap_reps < 1 or args.bootstrap_block_origins < 1:
        parser.error("bootstrap settings must be positive")
    return args


def forecast_artifact_path(
    forecast_root: Path,
    model: str,
    level: str,
    seed: int,
) -> Path:
    candidates = (
        forecast_root / "full" / model / level / f"seed_{seed}" / "oos_predictions.csv",
        forecast_root / model / level / f"seed_{seed}" / "oos_predictions.csv",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Forecast artifact not found; checked:\n- " + "\n- ".join(str(path) for path in candidates)
    )


def load_ensemble_level(
    forecast_root: Path,
    model: str,
    level: str,
    seeds: list[int],
) -> tuple[pd.DataFrame, list[str]]:
    key = ["origin_date", "target_date", "lead", "node_id"]
    frames: list[pd.DataFrame] = []
    for seed in seeds:
        path = forecast_artifact_path(forecast_root, model, level, seed)
        frame = pd.read_csv(path, parse_dates=["origin_date", "target_date"])
        if frame.duplicated(key).any():
            raise ValueError(f"Duplicate forecast keys: {path}")
        if not frame["model"].astype(str).str.casefold().eq(model).all():
            raise ValueError(f"Model label mismatch: {path}")
        frames.append(frame[key + ["actual", "forecast"]].assign(seed=seed))
    reference = frames[0][key + ["actual"]].sort_values(key).reset_index(drop=True)
    for frame in frames[1:]:
        candidate = frame[key + ["actual"]].sort_values(key).reset_index(drop=True)
        if not reference[key].equals(candidate[key]):
            raise ValueError(f"{model}/{level} forecast keys differ across seeds.")
        if not np.allclose(reference["actual"], candidate["actual"], rtol=1e-9, atol=1e-3):
            raise ValueError(f"{model}/{level} actual values differ across seeds.")
    ensemble = (
        pd.concat(frames, ignore_index=True)
        .groupby(key, as_index=False)
        .agg(actual=("actual", "first"), forecast=("forecast", "mean"))
        .sort_values(key)
    )
    return ensemble, sorted(ensemble["node_id"].astype(str).unique())


def build_model_panel(args: argparse.Namespace, model: str) -> Any:
    """Build the same 27-State/71-Airport panel for any saved forecaster."""
    airport_frame, airports = load_ensemble_level(
        args.forecast_root, model, "airport", args.seeds
    )
    state_frame, states = load_ensemble_level(
        args.forecast_root, model, "state", args.seeds
    )
    _, mapping = CORE.cohort_mapping(args)
    mapping = mapping.loc[mapping["airport"].isin(airports), ["airport", "state"]]
    summing, membership, ordered_states, ordered_airports = LOW_RANK.build_summing_matrix(mapping)
    if states != ordered_states or airports != ordered_airports:
        raise ValueError(f"{model}: forecast nodes and hierarchy order differ.")
    sample_index = (
        airport_frame[["origin_date", "target_date", "lead"]]
        .drop_duplicates()
        .sort_values(["origin_date", "lead"])
        .reset_index(drop=True)
    )
    state_index = (
        state_frame[["origin_date", "target_date", "lead"]]
        .drop_duplicates()
        .sort_values(["origin_date", "lead"])
        .reset_index(drop=True)
    )
    if not sample_index.equals(state_index):
        raise ValueError(f"{model}: State and Airport OOS indexes differ.")
    airport_actual = CORE.matrix_from_long(airport_frame, sample_index, airports, "actual")
    airport_base = CORE.matrix_from_long(airport_frame, sample_index, airports, "forecast")
    saved_state_actual = CORE.matrix_from_long(state_frame, sample_index, states, "actual")
    state_base = CORE.matrix_from_long(state_frame, sample_index, states, "forecast")
    exact_state_actual = airport_actual @ membership.T
    actual_audit = CORE.validate_actual_hierarchy(saved_state_actual, exact_state_actual)
    actual = np.hstack([exact_state_actual, airport_actual])
    base = np.hstack([state_base, airport_base])
    incoherence = state_base - airport_base @ membership.T
    if np.allclose(incoherence, 0.0, rtol=1e-8, atol=1e-6):
        raise ValueError(f"{model}: independent base forecasts are already coherent.")
    state_lookup = mapping.set_index("airport").loc[airports, "state"].to_numpy()
    node_metadata = pd.concat(
        [
            pd.DataFrame(
                {
                    "node_id": [f"STATE::{state}" for state in states],
                    "node_type": "State",
                    "state": states,
                    "airport": pd.NA,
                }
            ),
            pd.DataFrame(
                {
                    "node_id": [f"AIRPORT::{airport}" for airport in airports],
                    "node_type": "Airport",
                    "state": state_lookup,
                    "airport": airports,
                }
            ),
        ],
        ignore_index=True,
    )
    node_metadata.insert(0, "node_position", np.arange(len(node_metadata)))
    return LOW_RANK.PilotPanel(
        sample_index=sample_index,
        node_metadata=node_metadata,
        summing_matrix=summing,
        membership_matrix=membership,
        actual=actual,
        base_forecast=base,
        airport_count=len(airports),
        state_count=len(states),
        audit={
            "model": model,
            "state_forecast_generation": f"independently trained State {MODEL_LABELS[model]}",
            "airport_forecast_generation": f"independently trained Airport {MODEL_LABELS[model]}",
            "seeds": list(args.seeds),
            **actual_audit,
            "evaluation_actual_hierarchy_max_abs_error": 0.0,
            "base_incoherence_mean_abs": float(np.mean(np.abs(incoherence))),
            "base_incoherence_max_abs": float(np.max(np.abs(incoherence))),
        },
    )


def horizon_groups(scope: str) -> dict[str, tuple[int, int]]:
    if scope == "airport":
        return {"H0_1-28": (1, 28)}
    if scope == "airport_horizon":
        return dict(DESIGN.HORIZON_GROUPS)
    raise ValueError(f"Unknown HECR scope: {scope}")


def airport_state_positions(panel: Any) -> np.ndarray:
    membership = np.asarray(panel.membership_matrix, dtype=float)
    if not np.allclose(membership.sum(axis=0), 1.0):
        raise ValueError("Each Airport must belong to exactly one State.")
    return membership.argmax(axis=0)


def fit_simple_regression(y: np.ndarray, x: np.ndarray) -> dict[str, float | int]:
    valid = np.isfinite(y) & np.isfinite(x)
    y = np.asarray(y[valid], dtype=float)
    x = np.asarray(x[valid], dtype=float)
    if len(y) < 3:
        raise ValueError("HECR needs at least three finite calibration observations.")
    x_mean = float(x.mean())
    y_mean = float(y.mean())
    centered_x = x - x_mean
    centered_y = y - y_mean
    x_ss = float(np.dot(centered_x, centered_x))
    beta = float(np.dot(centered_x, centered_y) / x_ss) if x_ss > 1e-12 else 0.0
    alpha = y_mean - beta * x_mean
    fitted = alpha + beta * x
    residual = y - fitted
    total_ss = float(np.dot(centered_y, centered_y))
    r_squared = (
        float(1.0 - np.dot(residual, residual) / total_ss)
        if total_ss > 1e-12
        else 0.0
    )
    return {
        "Observations": int(len(y)),
        "Alpha": alpha,
        "Beta": beta,
        "Calibration R2": r_squared,
        "Disagreement Mean": x_mean,
        "Disagreement Std": float(x.std(ddof=1)),
        "Airport Error Mean": y_mean,
        "Airport Error Std": float(y.std(ddof=1)),
        "Calibration Residual RMSE": float(np.sqrt(np.mean(np.square(residual)))),
    }


def fit_hecr_coefficients(
    panel: Any,
    calibration_mask: np.ndarray,
    *,
    scope: str,
) -> pd.DataFrame:
    """Fit HECR using calibration actuals and forecast-time disagreement only."""
    calibration_mask = np.asarray(calibration_mask, dtype=bool)
    if calibration_mask.shape != (len(panel.sample_index),):
        raise ValueError("Calibration mask shape does not match the panel.")
    state_count = int(panel.state_count)
    airport_actual = panel.actual[:, state_count:]
    airport_base = panel.base_forecast[:, state_count:]
    state_base = panel.base_forecast[:, :state_count]
    disagreement = state_base - airport_base @ panel.membership_matrix.T
    airport_error = airport_actual - airport_base
    state_positions = airport_state_positions(panel)
    airports = panel.node_metadata.iloc[state_count:]["airport"].astype(str).tolist()
    states = panel.node_metadata.iloc[:state_count]["state"].astype(str).tolist()
    rows: list[dict[str, Any]] = []
    for group, (lead_start, lead_end) in horizon_groups(scope).items():
        selected = calibration_mask & panel.sample_index["lead"].between(
            lead_start, lead_end
        ).to_numpy()
        if not selected.any():
            raise ValueError(f"Empty HECR calibration group: {group}")
        for airport_position, airport in enumerate(airports):
            state_position = int(state_positions[airport_position])
            regression = fit_simple_regression(
                airport_error[selected, airport_position],
                disagreement[selected, state_position],
            )
            rows.append(
                {
                    "Horizon Group": group,
                    "Lead Start": lead_start,
                    "Lead End": lead_end,
                    "Airport Position": airport_position,
                    "Airport": airport,
                    "State Position": state_position,
                    "State": states[state_position],
                    "State Airport Count": int(
                        panel.membership_matrix[state_position].sum()
                    ),
                    **regression,
                }
            )
    return pd.DataFrame(rows)


def apply_hecr(
    panel: Any,
    mask: np.ndarray,
    coefficients: pd.DataFrame,
    *,
    clip_nonnegative: bool,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
    """Apply frozen coefficients and aggregate corrected Airports to States."""
    mask = np.asarray(mask, dtype=bool)
    selected_index = panel.sample_index.loc[mask].reset_index(drop=True)
    base = panel.base_forecast[mask]
    state_count = int(panel.state_count)
    airport_base = base[:, state_count:]
    state_base = base[:, :state_count]
    disagreement = state_base - airport_base @ panel.membership_matrix.T
    correction = np.full_like(airport_base, np.nan, dtype=float)
    diagnostic_rows: list[dict[str, Any]] = []
    for row in coefficients.to_dict(orient="records"):
        selected = selected_index["lead"].between(
            int(row["Lead Start"]), int(row["Lead End"])
        ).to_numpy()
        airport_position = int(row["Airport Position"])
        state_position = int(row["State Position"])
        values = float(row["Alpha"]) + float(row["Beta"]) * disagreement[
            selected, state_position
        ]
        correction[selected, airport_position] = values
        diagnostic_rows.append(
            {
                "Horizon Group": row["Horizon Group"],
                "Airport": row["Airport"],
                "State": row["State"],
                "Rows": int(selected.sum()),
                "Test Disagreement Mean": float(disagreement[selected, state_position].mean()),
                "Test Disagreement Std": float(disagreement[selected, state_position].std(ddof=1)),
                "Correction Mean": float(values.mean()),
                "Correction Std": float(values.std(ddof=1)),
                "Correction Max Abs": float(np.max(np.abs(values))),
            }
        )
    if not np.isfinite(correction).all():
        raise ValueError("HECR did not assign every Airport test row exactly once.")
    corrected_airport = airport_base + correction
    negative_before_clip = int((corrected_airport < 0.0).sum())
    if clip_nonnegative:
        corrected_airport = np.maximum(corrected_airport, 0.0)
    corrected_state = corrected_airport @ panel.membership_matrix.T
    forecast = np.hstack([corrected_state, corrected_airport])
    coherent = corrected_airport @ panel.summing_matrix.T
    coherence_error = float(np.max(np.abs(forecast - coherent)))
    if coherence_error > 1e-8:
        raise RuntimeError(f"HECR coherence failure: {coherence_error}")
    audit = {
        "clip_nonnegative": clip_nonnegative,
        "negative_airport_forecasts_before_clip": negative_before_clip,
        "correction_mean": float(correction.mean()),
        "correction_std": float(correction.std(ddof=1)),
        "correction_max_abs": float(np.max(np.abs(correction))),
        "max_coherence_error": coherence_error,
    }
    return forecast, pd.DataFrame(diagnostic_rows), audit


def apply_bias_only(
    panel: Any,
    mask: np.ndarray,
    coefficients: pd.DataFrame,
    *,
    clip_nonnegative: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply calibration Airport mean errors without hierarchical disagreement."""
    mask = np.asarray(mask, dtype=bool)
    selected_index = panel.sample_index.loc[mask].reset_index(drop=True)
    base = panel.base_forecast[mask]
    state_count = int(panel.state_count)
    airport_base = base[:, state_count:]
    correction = np.full_like(airport_base, np.nan, dtype=float)
    for row in coefficients.to_dict(orient="records"):
        selected = selected_index["lead"].between(
            int(row["Lead Start"]), int(row["Lead End"])
        ).to_numpy()
        correction[selected, int(row["Airport Position"])] = float(
            row["Airport Error Mean"]
        )
    if not np.isfinite(correction).all():
        raise ValueError("Bias-only correction did not assign every Airport row.")
    corrected_airport = airport_base + correction
    negative_before_clip = int((corrected_airport < 0.0).sum())
    if clip_nonnegative:
        corrected_airport = np.maximum(corrected_airport, 0.0)
    corrected_state = corrected_airport @ panel.membership_matrix.T
    forecast = np.hstack([corrected_state, corrected_airport])
    return forecast, {
        "clip_nonnegative": clip_nonnegative,
        "negative_airport_forecasts_before_clip": negative_before_clip,
        "correction_mean": float(correction.mean()),
        "correction_std": float(correction.std(ddof=1)),
        "correction_max_abs": float(np.max(np.abs(correction))),
    }


def standard_forecasts(
    panel: Any,
    calibration_mask: np.ndarray,
    test_mask: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, Any]]:
    """Build Base, grouped OLS, and grouped MinT-Shrink test forecasts."""
    test_index = panel.sample_index.loc[test_mask].reset_index(drop=True)
    base = panel.base_forecast[test_mask]
    forecasts = {"Base": base.copy(), "OLS": base.copy(), "MinT-Shrink": base.copy()}
    ols, ols_audit = MINT._projection_from_covariance(
        np.eye(panel.actual.shape[1]), panel.summing_matrix
    )
    covariance_rows: list[dict[str, Any]] = []
    shrink_audits: dict[str, Any] = {}
    for group, (lead_start, lead_end) in DESIGN.HORIZON_GROUPS.items():
        calibration_rows = calibration_mask & panel.sample_index["lead"].between(
            lead_start, lead_end
        ).to_numpy()
        errors = panel.actual[calibration_rows] - panel.base_forecast[calibration_rows]
        covariance, shrink_audit = MINT.estimate_mint_shrink_covariance(errors)
        shrink, projection_audit = MINT._projection_from_covariance(
            covariance, panel.summing_matrix
        )
        test_rows = test_index["lead"].between(lead_start, lead_end).to_numpy()
        forecasts["OLS"][test_rows] = base[test_rows] @ ols.T
        forecasts["MinT-Shrink"][test_rows] = base[test_rows] @ shrink.T
        covariance_rows.append(
            {
                "Horizon Group": group,
                "Calibration Rows": int(calibration_rows.sum()),
                "Covariance Rank": int(np.linalg.matrix_rank(covariance)),
                "Condition Number": float(np.linalg.cond(covariance)),
                **shrink_audit,
                **projection_audit,
            }
        )
        shrink_audits[group] = shrink_audit
    return forecasts, pd.DataFrame(covariance_rows), {
        "ols_projection": ols_audit,
        "mint_shrink": shrink_audits,
    }


def evaluate_forecasts(
    panel: Any,
    actual: np.ndarray,
    forecasts: dict[str, np.ndarray],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for method in METHOD_ORDER:
        metrics = LOW_RANK.evaluate_forecasts(
            actual, forecasts[method], panel.state_count, panel.membership_matrix
        )
        rows.append(
            {
                "Method": method,
                "Airport MAE": metrics["airport_MAE"],
                "Airport RMSE": metrics["airport_RMSE"],
                "Airport WAPE": metrics["airport_WAPE"],
                "State MAE": metrics["state_MAE"],
                "State RMSE": metrics["state_RMSE"],
                "State WAPE": metrics["state_WAPE"],
                "Overall MAE": metrics["overall_MAE"],
                "Overall RMSE": metrics["overall_RMSE"],
                "Overall WAPE": metrics["overall_WAPE"],
                "Max Coherence Error": metrics["max_coherence_error"],
            }
        )
    summary = pd.DataFrame(rows)
    base = summary.loc[summary["Method"].eq("Base")].iloc[0]
    shrink = summary.loc[summary["Method"].eq("MinT-Shrink")].iloc[0]
    for scope in ("Airport", "State", "Overall"):
        summary[f"Delta {scope} WAPE vs Base"] = (
            summary[f"{scope} WAPE"] - float(base[f"{scope} WAPE"])
        )
        summary[f"Relative {scope} WAPE Improvement vs Base"] = (
            -summary[f"Delta {scope} WAPE vs Base"] / float(base[f"{scope} WAPE"])
        )
    summary["Delta Airport WAPE vs MinT-Shrink"] = (
        summary["Airport WAPE"] - float(shrink["Airport WAPE"])
    )
    return summary


def origin_method_metrics(
    panel: Any,
    test_mask: np.ndarray,
    actual: np.ndarray,
    forecasts: dict[str, np.ndarray],
) -> pd.DataFrame:
    selected_index = panel.sample_index.loc[test_mask].reset_index(drop=True)
    airport_columns = np.arange(panel.state_count, actual.shape[1])
    rows: list[pd.DataFrame] = []
    denominator = np.abs(actual[:, airport_columns]).sum(axis=1)
    for method, forecast in forecasts.items():
        frame = pd.DataFrame(
            {
                "origin_date": selected_index["origin_date"],
                "Method": method,
                "Absolute Error Numerator": np.abs(
                    forecast[:, airport_columns] - actual[:, airport_columns]
                ).sum(axis=1),
                "Absolute Actual Denominator": denominator,
            }
        )
        rows.append(
            frame.groupby(["origin_date", "Method"], as_index=False).sum()
        )
    result = pd.concat(rows, ignore_index=True)
    result["Airport WAPE"] = (
        result["Absolute Error Numerator"] / result["Absolute Actual Denominator"]
    )
    return result


def moving_block_bootstrap(
    origin_metrics: pd.DataFrame,
    *,
    repetitions: int,
    block_length: int,
    seed: int,
) -> pd.DataFrame:
    pivot_num = origin_metrics.pivot(
        index="origin_date", columns="Method", values="Absolute Error Numerator"
    ).sort_index()
    denominator = (
        origin_metrics.drop_duplicates("origin_date")
        .set_index("origin_date")["Absolute Actual Denominator"]
        .reindex(pivot_num.index)
        .to_numpy(dtype=float)
    )
    origins = len(pivot_num)
    if origins < block_length:
        raise ValueError("Bootstrap block exceeds locked-test origin count.")
    rng = np.random.default_rng(seed)
    blocks_needed = math.ceil(origins / block_length)
    sampled = np.empty((repetitions, origins), dtype=int)
    for repetition in range(repetitions):
        starts = rng.choice(np.arange(origins), size=blocks_needed, replace=True)
        sampled[repetition] = np.concatenate(
            [np.arange(start, start + block_length) % origins for start in starts]
        )[:origins]
    sampled_denominator = denominator[sampled].sum(axis=1)
    wape = {
        method: pivot_num[method].to_numpy(dtype=float)[sampled].sum(axis=1)
        / sampled_denominator
        for method in METHOD_ORDER
    }
    comparisons = [
        ("Bias-only", "Base"),
        ("OLS", "Base"),
        ("MinT-Shrink", "Base"),
        ("HECR", "Base"),
        ("HECR", "Bias-only"),
        ("HECR", "MinT-Shrink"),
    ]
    rows = []
    for method, reference in comparisons:
        delta = wape[method] - wape[reference]
        rows.append(
            {
                "Method": method,
                "Reference Method": reference,
                "Bootstrap Type": "paired circular moving-block by origin",
                "Bootstrap Repetitions": repetitions,
                "Block Length Origins": block_length,
                "Delta WAPE Mean": float(delta.mean()),
                "Delta WAPE Median": float(np.median(delta)),
                "Delta WAPE CI 2.5%": float(np.quantile(delta, 0.025)),
                "Delta WAPE CI 97.5%": float(np.quantile(delta, 0.975)),
                "Probability Delta Below Zero": float(np.mean(delta < 0.0)),
            }
        )
    return pd.DataFrame(rows)


def negative_transfer(origin_metrics: pd.DataFrame) -> pd.DataFrame:
    numerator = origin_metrics.pivot(
        index="origin_date", columns="Method", values="Absolute Error Numerator"
    )
    rows = []
    for method, reference in (
        ("Bias-only", "Base"),
        ("OLS", "Base"),
        ("MinT-Shrink", "Base"),
        ("HECR", "Base"),
        ("HECR", "Bias-only"),
        ("HECR", "MinT-Shrink"),
    ):
        delta = numerator[method] - numerator[reference]
        rows.append(
            {
                "Method": method,
                "Reference Method": reference,
                "Improved Origin Rate": float(np.mean(delta < 0.0)),
                "Negative Transfer Rate": float(np.mean(delta > 0.0)),
                "Median Absolute Error Numerator Delta": float(np.median(delta)),
                "Worst Origin Delta": float(delta.max()),
                "Worst Origin": str(pd.Timestamp(delta.idxmax()).date()),
            }
        )
    return pd.DataFrame(rows)


def multi_airport_state_summary(
    panel: Any,
    actual: np.ndarray,
    forecasts: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Evaluate only Airports whose State has at least two cohort Airports."""
    state_positions = airport_state_positions(panel)
    state_sizes = panel.membership_matrix.sum(axis=1).astype(int)
    selected_airports = np.flatnonzero(state_sizes[state_positions] >= 2)
    if len(selected_airports) == 0:
        raise ValueError("No Airports belong to a Multi-Airport State.")
    columns = panel.state_count + selected_airports
    rows = []
    for method in METHOD_ORDER:
        error = forecasts[method][:, columns] - actual[:, columns]
        denominator = float(np.abs(actual[:, columns]).sum())
        rows.append(
            {
                "Method": method,
                "Airport Count": int(len(selected_airports)),
                "State Count": int(len(np.unique(state_positions[selected_airports]))),
                "MAE": float(np.mean(np.abs(error))),
                "RMSE": float(np.sqrt(np.mean(np.square(error)))),
                "WAPE": float(np.abs(error).sum() / denominator),
            }
        )
    result = pd.DataFrame(rows)
    base_wape = float(result.loc[result["Method"].eq("Base"), "WAPE"].iloc[0])
    bias_wape = float(result.loc[result["Method"].eq("Bias-only"), "WAPE"].iloc[0])
    result["Delta WAPE vs Base"] = result["WAPE"] - base_wape
    result["Delta WAPE vs Bias-only"] = result["WAPE"] - bias_wape
    return result


def unit_method_metrics(
    panel: Any,
    actual: np.ndarray,
    forecasts: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Return Airport- and State-level transfer diagnostics for every method."""
    states = panel.node_metadata.iloc[: panel.state_count]["state"].astype(str).tolist()
    airports = panel.node_metadata.iloc[panel.state_count :]["airport"].astype(str).tolist()
    state_positions = airport_state_positions(panel)
    state_sizes = panel.membership_matrix.sum(axis=1).astype(int)
    records: list[dict[str, Any]] = []
    for level, names, offset in (
        ("State", states, 0),
        ("Airport", airports, panel.state_count),
    ):
        for position, name in enumerate(names):
            column = offset + position
            denominator = float(np.abs(actual[:, column]).sum())
            for method in METHOD_ORDER:
                error = forecasts[method][:, column] - actual[:, column]
                row = {
                    "Level": level,
                    "Unit": name,
                    "Method": method,
                    "MAE": float(np.mean(np.abs(error))),
                    "RMSE": float(np.sqrt(np.mean(np.square(error)))),
                    "WAPE": float(np.abs(error).sum() / denominator),
                }
                if level == "Airport":
                    state_position = int(state_positions[position])
                    row.update(
                        {
                            "State": states[state_position],
                            "State Airport Count": int(state_sizes[state_position]),
                        }
                    )
                else:
                    row.update(
                        {"State": name, "State Airport Count": int(state_sizes[position])}
                    )
                records.append(row)
    result = pd.DataFrame(records)
    base = result.loc[result["Method"].eq("Base"), ["Level", "Unit", "WAPE"]].rename(
        columns={"WAPE": "Base WAPE"}
    )
    bias = result.loc[
        result["Method"].eq("Bias-only"), ["Level", "Unit", "WAPE"]
    ].rename(columns={"WAPE": "Bias-only WAPE"})
    result = result.merge(base, on=["Level", "Unit"], validate="many_to_one")
    result = result.merge(bias, on=["Level", "Unit"], validate="many_to_one")
    result["Delta WAPE vs Base"] = result["WAPE"] - result["Base WAPE"]
    result["Delta WAPE vs Bias-only"] = result["WAPE"] - result["Bias-only WAPE"]
    return result


def coefficient_stability(
    panel: Any,
    calibration_mask: np.ndarray,
    *,
    scope: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare HECR coefficients fitted on the first and second calibration halves."""
    origins = pd.DatetimeIndex(
        panel.sample_index.loc[calibration_mask, "origin_date"].drop_duplicates().sort_values()
    )
    if len(origins) < 4:
        raise ValueError("Too few calibration origins for coefficient stability.")
    midpoint = len(origins) // 2
    first_mask = calibration_mask & panel.sample_index["origin_date"].isin(
        origins[:midpoint]
    ).to_numpy()
    second_mask = calibration_mask & panel.sample_index["origin_date"].isin(
        origins[midpoint:]
    ).to_numpy()
    keys = ["Horizon Group", "Airport", "State", "State Airport Count"]
    first = fit_hecr_coefficients(panel, first_mask, scope=scope)[
        keys + ["Alpha", "Beta", "Calibration R2"]
    ].rename(
        columns={
            "Alpha": "First Alpha",
            "Beta": "First Beta",
            "Calibration R2": "First Calibration R2",
        }
    )
    second = fit_hecr_coefficients(panel, second_mask, scope=scope)[
        keys + ["Alpha", "Beta", "Calibration R2"]
    ].rename(
        columns={
            "Alpha": "Second Alpha",
            "Beta": "Second Beta",
            "Calibration R2": "Second Calibration R2",
        }
    )
    detail = first.merge(second, on=keys, validate="one_to_one")
    detail["Beta Sign Stable"] = (
        np.sign(detail["First Beta"]) == np.sign(detail["Second Beta"])
    )
    detail["Beta Absolute Change"] = np.abs(
        detail["Second Beta"] - detail["First Beta"]
    )
    detail["Alpha Absolute Change"] = np.abs(
        detail["Second Alpha"] - detail["First Alpha"]
    )
    summary_rows = []
    for group, frame in detail.groupby("Horizon Group", sort=False):
        summary_rows.append(
            {
                "Horizon Group": group,
                "Coefficient Fits": int(len(frame)),
                "First Origin Start": str(origins[0].date()),
                "First Origin End": str(origins[midpoint - 1].date()),
                "Second Origin Start": str(origins[midpoint].date()),
                "Second Origin End": str(origins[-1].date()),
                "Beta Pearson Correlation": float(
                    frame["First Beta"].corr(frame["Second Beta"], method="pearson")
                ),
                "Beta Spearman Correlation": float(
                    frame["First Beta"].corr(frame["Second Beta"], method="spearman")
                ),
                "Beta Sign Stability Rate": float(frame["Beta Sign Stable"].mean()),
                "Median Beta Absolute Change": float(frame["Beta Absolute Change"].median()),
                "Alpha Pearson Correlation": float(
                    frame["First Alpha"].corr(frame["Second Alpha"], method="pearson")
                ),
                "Median Alpha Absolute Change": float(frame["Alpha Absolute Change"].median()),
            }
        )
    return detail, pd.DataFrame(summary_rows)


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_(empty)_"
    rendered = frame.copy()
    for column in rendered.select_dtypes(include=["number"]).columns:
        rendered[column] = rendered[column].map(lambda value: f"{value:.8g}")
    headers = list(rendered.columns)
    rows = [[str(value) for value in row] for row in rendered.itertuples(index=False, name=None)]
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    line = lambda values: "| " + " | ".join(
        value.ljust(width) for value, width in zip(values, widths)
    ) + " |"
    return "\n".join(
        [line(headers), "| " + " | ".join("-" * width for width in widths) + " |", *(line(row) for row in rows)]
    )


def report_text(
    args: argparse.Namespace,
    model: str,
    panel: Any,
    split: dict[str, Any],
    summary: pd.DataFrame,
    bootstrap: pd.DataFrame,
    coefficients: pd.DataFrame,
    hecr_audit: dict[str, Any],
    multi_airport: pd.DataFrame,
    stability: pd.DataFrame,
) -> str:
    coefficient_summary = pd.DataFrame(
        [
            {
                "Coefficient scope": args.hecr_scope,
                "Fits": len(coefficients),
                "Median beta": coefficients["Beta"].median(),
                "Median calibration R2": coefficients["Calibration R2"].median(),
                "Positive beta rate": (coefficients["Beta"] > 0).mean(),
            }
        ]
    )
    return f"""# HECR {MODEL_LABELS[model]} Real-data Pilot

## Protocol

- Hierarchy: {panel.state_count} State + {panel.airport_count} Airport
- Saved forecasts: independent {MODEL_LABELS[model]} State/Airport, seeds {args.seeds}
- Calibration: {DESIGN.PERIODS['covariance_calibration_targets'].start} to {DESIGN.PERIODS['covariance_calibration_targets'].end}
- Locked test: {DESIGN.PERIODS['locked_test_targets'].start} to {DESIGN.PERIODS['locked_test_targets'].end}
- Maximum calibration target: {split['maximum_calibration_target']}
- Minimum locked-test target: {split['minimum_locked_test_target']}
- HECR coefficient scope: {args.hecr_scope}
- Nonnegative clipping: {args.clip_nonnegative}

## Locked-test Results

{markdown_table(summary.round(8))}

## Paired Moving-block Bootstrap

{markdown_table(bootstrap.round(8))}

## HECR Signal Diagnostics

{markdown_table(coefficient_summary.round(8))}

- HECR correction maximum absolute size: {hecr_audit['correction_max_abs']:.6f}
- Negative Airport forecasts before optional clipping: {hecr_audit['negative_airport_forecasts_before_clip']}
- HECR maximum coherence error: {hecr_audit['max_coherence_error']:.3e}

## Multi-Airport State Sensitivity

{markdown_table(multi_airport.round(8))}

## Calibration-half Coefficient Stability

{markdown_table(stability.round(8))}

## Interpretation Guardrails

- HECR uses only forecast-time disagreement at test time; actual test errors are used only for evaluation.
- Airport-specific coefficients are estimated only on calibration targets and frozen before the locked test.
- This is a two-level State/Airport {MODEL_LABELS[model]} result, not evidence of general superiority across hierarchy depths.
- A favorable point estimate should be interpreted together with the paired block-bootstrap interval and negative-transfer rate.
"""


def run_model(args: argparse.Namespace, model: str) -> dict[str, Any]:
    started = time.perf_counter()
    panel = build_model_panel(args, model)
    calibration_mask, test_mask, split = CORE.temporal_masks(panel.sample_index)
    coefficients = fit_hecr_coefficients(
        panel, calibration_mask, scope=args.hecr_scope
    )
    forecasts, covariance, standard_audit = standard_forecasts(
        panel, calibration_mask, test_mask, args
    )
    hecr, hecr_diagnostics, hecr_audit = apply_hecr(
        panel,
        test_mask,
        coefficients,
        clip_nonnegative=args.clip_nonnegative,
    )
    bias_only, bias_audit = apply_bias_only(
        panel,
        test_mask,
        coefficients,
        clip_nonnegative=args.clip_nonnegative,
    )
    forecasts["Bias-only"] = bias_only
    forecasts["HECR"] = hecr
    actual = panel.actual[test_mask]
    summary = evaluate_forecasts(panel, actual, forecasts)
    origin_metrics = origin_method_metrics(
        panel, test_mask, actual, forecasts
    )
    bootstrap = moving_block_bootstrap(
        origin_metrics,
        repetitions=args.bootstrap_reps,
        block_length=args.bootstrap_block_origins,
        seed=args.bootstrap_seed,
    )
    transfer = negative_transfer(origin_metrics)
    multi_airport = multi_airport_state_summary(panel, actual, forecasts)
    unit_metrics = unit_method_metrics(panel, actual, forecasts)
    stability_detail, stability_summary = coefficient_stability(
        panel, calibration_mask, scope=args.hecr_scope
    )
    model_table_dir = args.table_dir / model
    model_report_dir = args.report_dir / model
    model_table_dir.mkdir(parents=True, exist_ok=True)
    model_report_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(model_table_dir / "summary_locked_test.csv", index=False)
    coefficients.to_csv(model_table_dir / "hecr_coefficients.csv", index=False)
    hecr_diagnostics.to_csv(model_table_dir / "hecr_test_diagnostics.csv", index=False)
    covariance.to_csv(model_table_dir / "mint_shrink_covariance_audit.csv", index=False)
    bootstrap.to_csv(model_table_dir / "bootstrap_wape_delta.csv", index=False)
    origin_metrics.to_csv(model_table_dir / "origin_method_metrics.csv", index=False)
    transfer.to_csv(model_table_dir / "negative_transfer.csv", index=False)
    multi_airport.to_csv(
        model_table_dir / "multi_airport_state_sensitivity.csv", index=False
    )
    unit_metrics.to_csv(model_table_dir / "unit_method_metrics.csv", index=False)
    stability_detail.to_csv(
        model_table_dir / "coefficient_stability_detail.csv", index=False
    )
    stability_summary.to_csv(
        model_table_dir / "coefficient_stability_summary.csv", index=False
    )
    horizon_sensitivity: dict[str, Any] | None = None
    if args.run_horizon_sensitivity and args.hecr_scope == "airport":
        horizon_coefficients = fit_hecr_coefficients(
            panel, calibration_mask, scope="airport_horizon"
        )
        horizon_hecr, horizon_diagnostics, horizon_audit = apply_hecr(
            panel,
            test_mask,
            horizon_coefficients,
            clip_nonnegative=args.clip_nonnegative,
        )
        horizon_bias, horizon_bias_audit = apply_bias_only(
            panel,
            test_mask,
            horizon_coefficients,
            clip_nonnegative=args.clip_nonnegative,
        )
        horizon_forecasts = {
            **forecasts,
            "Bias-only": horizon_bias,
            "HECR": horizon_hecr,
        }
        horizon_summary = evaluate_forecasts(panel, actual, horizon_forecasts)
        horizon_origin_metrics = origin_method_metrics(
            panel, test_mask, actual, horizon_forecasts
        )
        horizon_bootstrap = moving_block_bootstrap(
            horizon_origin_metrics,
            repetitions=args.bootstrap_reps,
            block_length=args.bootstrap_block_origins,
            seed=args.bootstrap_seed + 1000,
        )
        horizon_coefficients.to_csv(
            model_table_dir / "horizon_sensitivity_coefficients.csv", index=False
        )
        horizon_diagnostics.to_csv(
            model_table_dir / "horizon_sensitivity_diagnostics.csv", index=False
        )
        horizon_summary.to_csv(
            model_table_dir / "horizon_sensitivity_summary_locked_test.csv", index=False
        )
        horizon_bootstrap.to_csv(
            model_table_dir / "horizon_sensitivity_bootstrap_wape_delta.csv", index=False
        )
        horizon_sensitivity = {
            "hecr": horizon_audit,
            "bias_only": horizon_bias_audit,
        }
    config = {
        "experiment": "hecr_forecaster_real_data_pilot",
        "model": model,
        "method_name_status": "working title",
        "formula": {
            "disagreement": "state_base - sum(airport_base)",
            "target_error": "airport_actual - airport_base",
            "regression": "target_error = alpha_airport + beta_airport * disagreement_state + epsilon",
            "state_output": "sum(corrected_airport)",
        },
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "periods": {name: asdict(period) for name, period in DESIGN.PERIODS.items()},
        "split": split,
        "panel": panel.audit,
        "standard_methods": standard_audit,
        "bias_only": bias_audit,
        "hecr": hecr_audit,
        "horizon_sensitivity": horizon_sensitivity,
        "runtime_seconds": time.perf_counter() - started,
    }
    (model_table_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = report_text(
        args,
        model,
        panel,
        split,
        summary,
        bootstrap,
        coefficients,
        hecr_audit,
        multi_airport,
        stability_summary,
    )
    report_path = model_report_dir / f"hecr_{model}_pilot_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(summary.to_string(index=False), flush=True)
    print(f"Report: {report_path}", flush=True)
    return {
        "summary": summary,
        "coefficients": coefficients,
        "bootstrap": bootstrap,
        "negative_transfer": transfer,
        "multi_airport": multi_airport,
        "unit_metrics": unit_metrics,
        "stability": stability_summary,
        "split": split,
        "hecr_audit": hecr_audit,
        "report_path": report_path,
    }


def combined_report(summary: pd.DataFrame, bootstrap: pd.DataFrame) -> str:
    primary = bootstrap.loc[
        bootstrap["Method"].eq("HECR")
        & bootstrap["Reference Method"].isin(["Base", "Bias-only", "MinT-Shrink"])
    ]
    return f"""# HECR Multi-forecaster Pilot

## Locked-test Results

{markdown_table(summary.round(8))}

## Primary Paired Comparisons

{markdown_table(primary.round(8))}

## Scope

- Every forecaster uses the same 27-State/71-Airport cohort, calibration targets, locked test, method definitions, and moving-block bootstrap.
- HECR coefficients and MinT covariance are estimated independently for each base forecaster.
- The primary HECR specification is one alpha/beta pair per Airport pooled over H1-H28.
"""


def run(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    combined_summaries = []
    combined_bootstrap = []
    combined_multi_airport = []
    combined_stability = []
    for model in args.models:
        print(f"\nHECR model start: {MODEL_LABELS[model]}", flush=True)
        result = run_model(args, model)
        results[model] = result
        for key, target in (
            ("summary", combined_summaries),
            ("bootstrap", combined_bootstrap),
            ("multi_airport", combined_multi_airport),
            ("stability", combined_stability),
        ):
            frame = result[key].copy()
            frame.insert(0, "Base Forecaster", MODEL_LABELS[model])
            target.append(frame)
    args.table_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.concat(combined_summaries, ignore_index=True)
    bootstrap = pd.concat(combined_bootstrap, ignore_index=True)
    multi_airport = pd.concat(combined_multi_airport, ignore_index=True)
    stability = pd.concat(combined_stability, ignore_index=True)
    summary.to_csv(args.table_dir / "combined_summary_locked_test.csv", index=False)
    bootstrap.to_csv(args.table_dir / "combined_bootstrap_wape_delta.csv", index=False)
    multi_airport.to_csv(
        args.table_dir / "combined_multi_airport_state_sensitivity.csv", index=False
    )
    stability.to_csv(
        args.table_dir / "combined_coefficient_stability.csv", index=False
    )
    (args.report_dir / "hecr_forecaster_pilot_report.md").write_text(
        combined_report(summary, bootstrap), encoding="utf-8"
    )
    print(
        "\nCombined HECR summary\n" + summary.to_string(index=False),
        flush=True,
    )
    return results


def main() -> int:
    run(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
