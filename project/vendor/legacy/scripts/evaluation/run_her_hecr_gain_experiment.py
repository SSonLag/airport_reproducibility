#!/usr/bin/env python3
"""Test whether calibration HER predicts future locked-test HECR gain.

The analysis reuses the three saved State/Airport OOS forecast ensembles and
the frozen HECR protocol from experiment 1.  For each forecaster and exact
horizon, a nested Europe/Region/State covariance model is fitted by REML to
2023--2024 Airport base-forecast errors after removing Airport-specific means.
The resulting natural (not simulated or threshold-forced) HER is related to
2025--2026 HECR gain over Bias-only correction.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/eurocontrol-matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import spearmanr, t as student_t


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HECR_SCRIPT = PROJECT_ROOT / "scripts" / "evaluation" / "run_hecr_dlinear_pilot.py"
DEFAULT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables" / "her_hecr_gain_experiment"
DEFAULT_FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures" / "her_hecr_gain_experiment"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "outputs" / "reports" / "her_hecr_gain_experiment"
EPSILON = 1e-12


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


HECR = load_module("her_hecr_experiment_core", HECR_SCRIPT)
DESIGN = HECR.DESIGN
MODEL_LABELS = HECR.MODEL_LABELS
MODEL_CHOICES = HECR.MODEL_CHOICES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast-root", type=Path, default=HECR.DEFAULT_FORECAST_ROOT)
    parser.add_argument("--hierarchy-nodes", type=Path, default=DESIGN.DEFAULT_HIERARCHY_NODES)
    parser.add_argument("--legacy-dlinear-root", type=Path, default=DESIGN.DEFAULT_DLINEAR_ROOT)
    parser.add_argument("--models", nargs="+", choices=MODEL_CHOICES, default=list(MODEL_CHOICES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DESIGN.SEEDS))
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--bootstrap-reps", type=int, default=200)
    parser.add_argument("--bootstrap-block-origins", type=int, default=4)
    parser.add_argument("--bootstrap-seed", type=int, default=20260821)
    parser.add_argument(
        "--run-bootstrap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Refit calibration HER and HECR within paired origin-block resamples.",
    )
    parser.add_argument(
        "--clip-nonnegative",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    args = parser.parse_args()
    if not args.models or len(set(args.models)) != len(args.models):
        parser.error("--models must contain unique model names")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain unique seeds")
    if args.bootstrap_reps < 1 or args.bootstrap_block_origins < 1:
        parser.error("bootstrap settings must be positive")
    return args


def hierarchy_labels(args: argparse.Namespace, panel: Any) -> tuple[np.ndarray, np.ndarray]:
    _, mapping = HECR.CORE.cohort_mapping(args)
    airports = panel.node_metadata.iloc[panel.state_count :]["airport"].astype(str)
    ordered = mapping.set_index("airport").loc[airports]
    if ordered[["region", "state"]].isna().any().any():
        raise ValueError("Missing Region or State labels in the Airport hierarchy.")
    return ordered["region"].astype(str).to_numpy(), ordered["state"].astype(str).to_numpy()


def component_matrices(
    regions: np.ndarray,
    states: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    regions = np.asarray(regions, dtype=str)
    states = np.asarray(states, dtype=str)
    if regions.shape != states.shape or regions.ndim != 1:
        raise ValueError("Region and State labels must be aligned one-dimensional arrays.")
    n = len(states)
    return (
        np.ones((n, n), dtype=float),
        (regions[:, None] == regions[None, :]).astype(float),
        (states[:, None] == states[None, :]).astype(float),
        np.eye(n, dtype=float),
    )


def moment_initial_variances(
    sample_covariance: np.ndarray,
    regions: np.ndarray,
    states: np.ndarray,
) -> np.ndarray:
    n = len(states)
    diagonal = np.eye(n, dtype=bool)
    same_region = regions[:, None] == regions[None, :]
    same_state = states[:, None] == states[None, :]
    masks = [
        (~same_region) & (~diagonal),
        same_region & (~same_state) & (~diagonal),
        same_state & (~diagonal),
    ]
    means = [float(np.mean(sample_covariance[mask])) if mask.any() else 0.0 for mask in masks]
    total = max(float(np.mean(np.diag(sample_covariance))), EPSILON)
    europe = max(means[0], total * 1e-4)
    region = max(means[1] - europe, total * 1e-4)
    state = max(means[2] - europe - region, total * 1e-4)
    unique = max(total - europe - region - state, total * 1e-4)
    return np.asarray([europe, region, state, unique], dtype=float)


def estimate_reml_her(
    errors: np.ndarray,
    regions: np.ndarray,
    states: np.ndarray,
    *,
    initial_variances: np.ndarray | None = None,
) -> dict[str, float | int | bool | str]:
    """Fit a balanced multivariate nested covariance model by REML.

    Each origin is an independent replicate of the same Airport vector.  With
    an unrestricted Airport mean vector, centering every Airport across origins
    gives the REML scatter matrix and n_origins - 1 residual degrees of freedom.
    """
    values = np.asarray(errors, dtype=float)
    if values.ndim != 2 or values.shape[0] < 4 or values.shape[1] != len(states):
        raise ValueError("REML errors must be origins x Airports with at least four origins.")
    if not np.isfinite(values).all():
        raise ValueError("REML errors contain non-finite values.")
    centered = values - values.mean(axis=0, keepdims=True)
    degrees = values.shape[0] - 1
    sample_covariance = centered.T @ centered / degrees
    components = component_matrices(regions, states)
    scale = max(float(np.mean(np.diag(sample_covariance))), EPSILON)
    initial = (
        moment_initial_variances(sample_covariance, regions, states)
        if initial_variances is None
        else np.maximum(np.asarray(initial_variances, dtype=float), scale * 1e-8)
    )
    lower = np.log(scale * 1e-8)
    upper = np.log(scale * 1e3)

    def objective(log_variances: np.ndarray) -> float:
        variances = np.exp(log_variances)
        covariance = sum(value * matrix for value, matrix in zip(variances, components))
        try:
            factor = cho_factor(covariance, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e100
        log_determinant = 2.0 * float(np.log(np.diag(factor[0])).sum())
        trace_term = float(np.trace(cho_solve(factor, sample_covariance, check_finite=False)))
        return degrees * (log_determinant + trace_term)

    result = minimize(
        objective,
        np.log(initial),
        method="L-BFGS-B",
        bounds=[(lower, upper)] * 4,
        options={"maxiter": 250, "ftol": 1e-10},
    )
    variances = np.exp(result.x)
    total = float(variances.sum())
    hierarchical = float(variances[:3].sum())
    return {
        "Origin Count": int(values.shape[0]),
        "Airport Count": int(values.shape[1]),
        "Europe Variance": float(variances[0]),
        "Region Variance": float(variances[1]),
        "State Variance": float(variances[2]),
        "Unique Variance": float(variances[3]),
        "Total Variance": total,
        "HER Europe": float(variances[0] / total),
        "HER Region": float(variances[1] / total),
        "HER State": float(variances[2] / total),
        "Calibration HER": float(hierarchical / total),
        "IER": float(variances[3] / total),
        "REML Objective": float(result.fun),
        "REML Success": bool(result.success),
        "REML Message": str(result.message),
    }


def safe_wape(actual: np.ndarray, forecast: np.ndarray) -> tuple[float, float, float]:
    numerator = float(np.abs(actual - forecast).sum())
    denominator = float(np.abs(actual).sum())
    if denominator <= EPSILON:
        raise ValueError("WAPE denominator is zero.")
    return numerator / denominator, numerator, denominator


def horizon_block(lead: int) -> str:
    return f"H{(int(lead) - 1) // 7 + 1}"


def condition_rows(
    model: str,
    panel: Any,
    calibration_mask: np.ndarray,
    test_mask: np.ndarray,
    forecasts: dict[str, np.ndarray],
    regions: np.ndarray,
    states: np.ndarray,
) -> pd.DataFrame:
    calibration_index = panel.sample_index.loc[calibration_mask].reset_index(drop=True)
    test_index = panel.sample_index.loc[test_mask].reset_index(drop=True)
    airport_slice = slice(panel.state_count, panel.state_count + panel.airport_count)
    calibration_actual = panel.actual[calibration_mask, airport_slice]
    calibration_base = panel.base_forecast[calibration_mask, airport_slice]
    test_actual = panel.actual[test_mask, airport_slice]
    rows: list[dict[str, Any]] = []
    for lead in range(1, 29):
        calibration_rows = calibration_index["lead"].eq(lead).to_numpy()
        test_rows = test_index["lead"].eq(lead).to_numpy()
        her = estimate_reml_her(
            calibration_actual[calibration_rows] - calibration_base[calibration_rows],
            regions,
            states,
        )
        cal_wape, _, _ = safe_wape(
            calibration_actual[calibration_rows], calibration_base[calibration_rows]
        )
        metrics: dict[str, float] = {}
        for method in ("Base", "Bias-only", "MinT-Shrink", "HECR"):
            wape, numerator, denominator = safe_wape(
                test_actual[test_rows], forecasts[method][test_rows, airport_slice]
            )
            metrics[f"{method} WAPE"] = wape
            metrics[f"{method} Absolute Error"] = numerator
            metrics["Test Absolute Actual"] = denominator
        rows.append(
            {
                "Forecaster": MODEL_LABELS[model],
                "Model": model,
                "Horizon": lead,
                "Horizon Block": horizon_block(lead),
                "Calibration Base WAPE": cal_wape,
                **her,
                **metrics,
                "HECR Gain vs Bias-only": metrics["Bias-only WAPE"] - metrics["HECR WAPE"],
                "HECR Gain vs Base": metrics["Base WAPE"] - metrics["HECR WAPE"],
                "MinT-Shrink Gain vs Base": metrics["Base WAPE"] - metrics["MinT-Shrink WAPE"],
            }
        )
    return pd.DataFrame(rows)


def design_matrix(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    columns = [
        pd.Series(1.0, index=frame.index, name="Intercept"),
        frame["Calibration HER"].rename("Calibration HER"),
        frame["Calibration Base WAPE"].rename("Calibration Base WAPE"),
    ]
    if frame["Forecaster"].nunique() > 1:
        columns.append(
            pd.get_dummies(frame["Forecaster"], prefix="Forecaster", drop_first=True, dtype=float)
        )
    if frame["Horizon Block"].nunique() > 1:
        columns.append(
            pd.get_dummies(frame["Horizon Block"], prefix="Block", drop_first=True, dtype=float)
        )
    design = pd.concat(columns, axis=1)
    return design.to_numpy(dtype=float), design.columns.astype(str).tolist()


def fit_association(frame: pd.DataFrame, outcome: str) -> tuple[pd.DataFrame, dict[str, float | int]]:
    data = frame.dropna(subset=[outcome, "Calibration HER", "Calibration Base WAPE"]).copy()
    x, names = design_matrix(data)
    y = data[outcome].to_numpy(dtype=float)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    xtx_inv = np.linalg.pinv(x.T @ x)
    leverage = np.einsum("ij,jk,ik->i", x, xtx_inv, x)
    adjusted = residual / np.maximum(1.0 - leverage, 1e-8)
    meat = x.T @ (x * np.square(adjusted)[:, None])
    covariance = xtx_inv @ meat @ xtx_inv
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    degrees = max(len(y) - np.linalg.matrix_rank(x), 1)
    statistic = np.divide(beta, standard_errors, out=np.full_like(beta, np.nan), where=standard_errors > 0)
    p_two = 2.0 * student_t.sf(np.abs(statistic), df=degrees)
    table = pd.DataFrame(
        {
            "Outcome": outcome,
            "Term": names,
            "Coefficient": beta,
            "HC3 Standard Error": standard_errors,
            "t Statistic": statistic,
            "Two-sided P": p_two,
        }
    )
    slope = table.loc[table["Term"].eq("Calibration HER")].iloc[0]
    summary = {
        "Observations": int(len(y)),
        "Parameters": int(x.shape[1]),
        "HER Slope": float(slope["Coefficient"]),
        "HER Slope HC3 SE": float(slope["HC3 Standard Error"]),
        "HER Slope One-sided P (H1: slope > 0)": float(
            student_t.cdf(-float(slope["t Statistic"]), df=degrees)
        ),
        "R Squared": float(1.0 - np.square(residual).sum() / np.square(y - y.mean()).sum()),
    }
    return table, summary


def her_tertiles(conditions: pd.DataFrame) -> pd.DataFrame:
    frame = conditions.copy()
    labels = ["Low", "Medium", "High"]
    frame["HER Group"] = pd.qcut(frame["Calibration HER"], q=3, labels=labels)
    rows = []
    for group in labels:
        selected = frame.loc[frame["HER Group"].eq(group)]
        denominator = float(selected["Test Absolute Actual"].sum())
        bias_wape = float(selected["Bias-only Absolute Error"].sum() / denominator)
        hecr_wape = float(selected["HECR Absolute Error"].sum() / denominator)
        rows.append(
            {
                "HER Group": group,
                "Conditions": int(len(selected)),
                "HER Minimum": float(selected["Calibration HER"].min()),
                "Mean HER": float(selected["Calibration HER"].mean()),
                "HER Maximum": float(selected["Calibration HER"].max()),
                "Bias-only WAPE": bias_wape,
                "HECR WAPE": hecr_wape,
                "HECR Gain vs Bias-only": bias_wape - hecr_wape,
                "HECR Win Rate": float((selected["HECR Gain vs Bias-only"] > 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def forecaster_sensitivity(conditions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for forecaster, frame in conditions.groupby("Forecaster", sort=False):
        _, fit = fit_association(frame, "HECR Gain vs Bias-only")
        correlation = spearmanr(frame["Calibration HER"], frame["HECR Gain vs Bias-only"])
        rows.append(
            {
                "Forecaster": forecaster,
                **fit,
                "Raw Spearman": float(correlation.statistic),
                "Raw Spearman P": float(correlation.pvalue),
                "Positive Gain Conditions": int((frame["HECR Gain vs Bias-only"] > 0).sum()),
                "Conditions": int(len(frame)),
            }
        )
    return pd.DataFrame(rows)


def circular_block_origins(
    origins: pd.DatetimeIndex,
    *,
    block_length: int,
    rng: np.random.Generator,
) -> list[pd.Timestamp]:
    ordered = pd.DatetimeIndex(origins).unique().sort_values()
    sampled: list[pd.Timestamp] = []
    while len(sampled) < len(ordered):
        start = int(rng.integers(0, len(ordered)))
        for offset in range(block_length):
            sampled.append(pd.Timestamp(ordered[(start + offset) % len(ordered)]))
            if len(sampled) == len(ordered):
                break
    return sampled


def repeated_origin_positions(index: pd.DataFrame, sampled_origins: list[pd.Timestamp]) -> np.ndarray:
    positions = {
        pd.Timestamp(origin): np.flatnonzero(index["origin_date"].eq(origin).to_numpy())
        for origin in index["origin_date"].drop_duplicates()
    }
    return np.concatenate([positions[pd.Timestamp(origin)] for origin in sampled_origins])


def subset_panel(panel: Any, positions: np.ndarray) -> Any:
    return HECR.LOW_RANK.PilotPanel(
        sample_index=panel.sample_index.iloc[positions].reset_index(drop=True),
        node_metadata=panel.node_metadata.copy(),
        summing_matrix=panel.summing_matrix.copy(),
        membership_matrix=panel.membership_matrix.copy(),
        actual=panel.actual[positions].copy(),
        base_forecast=panel.base_forecast[positions].copy(),
        airport_count=panel.airport_count,
        state_count=panel.state_count,
        audit=dict(panel.audit),
    )


def bootstrap_slope(
    model_data: dict[str, dict[str, Any]],
    *,
    repetitions: int,
    block_length: int,
    seed: int,
    clip_nonnegative: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    first = next(iter(model_data.values()))
    calibration_origins = pd.DatetimeIndex(
        first["panel"].sample_index.loc[first["calibration_mask"], "origin_date"].unique()
    )
    test_origins = pd.DatetimeIndex(
        first["panel"].sample_index.loc[first["test_mask"], "origin_date"].unique()
    )
    replicate_rows: list[dict[str, Any]] = []
    for repetition in range(repetitions):
        sampled_calibration = circular_block_origins(
            calibration_origins, block_length=block_length, rng=rng
        )
        sampled_test = circular_block_origins(test_origins, block_length=block_length, rng=rng)
        conditions = []
        for model, item in model_data.items():
            panel = item["panel"]
            calibration_global = np.flatnonzero(item["calibration_mask"])
            calibration_index = panel.sample_index.iloc[calibration_global].reset_index(drop=True)
            calibration_relative = repeated_origin_positions(calibration_index, sampled_calibration)
            calibration_panel = subset_panel(panel, calibration_global[calibration_relative])
            coefficients = HECR.fit_hecr_coefficients(
                calibration_panel,
                np.ones(len(calibration_panel.sample_index), dtype=bool),
                scope="airport",
            )
            hecr, _, _ = HECR.apply_hecr(
                panel, item["test_mask"], coefficients, clip_nonnegative=clip_nonnegative
            )
            bias, _ = HECR.apply_bias_only(
                panel, item["test_mask"], coefficients, clip_nonnegative=clip_nonnegative
            )
            test_global = np.flatnonzero(item["test_mask"])
            test_index = panel.sample_index.iloc[test_global].reset_index(drop=True)
            test_relative = repeated_origin_positions(test_index, sampled_test)
            airport_slice = slice(panel.state_count, panel.state_count + panel.airport_count)
            calibration_airport_actual = calibration_panel.actual[:, airport_slice]
            calibration_airport_base = calibration_panel.base_forecast[:, airport_slice]
            test_actual = panel.actual[test_global, airport_slice][test_relative]
            test_hecr = hecr[:, airport_slice][test_relative]
            test_bias = bias[:, airport_slice][test_relative]
            sampled_calibration_index = calibration_panel.sample_index
            sampled_test_index = test_index.iloc[test_relative].reset_index(drop=True)
            for lead in range(1, 29):
                cal_rows = sampled_calibration_index["lead"].eq(lead).to_numpy()
                test_rows = sampled_test_index["lead"].eq(lead).to_numpy()
                her = estimate_reml_her(
                    calibration_airport_actual[cal_rows] - calibration_airport_base[cal_rows],
                    item["regions"],
                    item["states"],
                    initial_variances=item["point_variances"][lead],
                )["Calibration HER"]
                calibration_wape, _, _ = safe_wape(
                    calibration_airport_actual[cal_rows], calibration_airport_base[cal_rows]
                )
                bias_wape, _, _ = safe_wape(test_actual[test_rows], test_bias[test_rows])
                hecr_wape, _, _ = safe_wape(test_actual[test_rows], test_hecr[test_rows])
                conditions.append(
                    {
                        "Forecaster": MODEL_LABELS[model],
                        "Horizon Block": horizon_block(lead),
                        "Calibration HER": float(her),
                        "Calibration Base WAPE": calibration_wape,
                        "HECR Gain vs Bias-only": bias_wape - hecr_wape,
                    }
                )
        _, fit = fit_association(pd.DataFrame(conditions), "HECR Gain vs Bias-only")
        replicate_rows.append({"Bootstrap Replicate": repetition + 1, **fit})
    replicates = pd.DataFrame(replicate_rows)
    slopes = replicates["HER Slope"].to_numpy(dtype=float)
    summary = pd.DataFrame(
        [
            {
                "Bootstrap Type": "paired circular moving-block origins; calibration HER and HECR refit",
                "Bootstrap Repetitions": repetitions,
                "Block Length Origins": block_length,
                "HER Slope Mean": float(np.mean(slopes)),
                "HER Slope Median": float(np.median(slopes)),
                "HER Slope CI 2.5%": float(np.quantile(slopes, 0.025)),
                "HER Slope CI 97.5%": float(np.quantile(slopes, 0.975)),
                "Probability HER Slope Above Zero": float(np.mean(slopes > 0.0)),
            }
        ]
    )
    return replicates, summary


def plot_scatter(conditions: pd.DataFrame, path: Path) -> None:
    colors = {"DLinear": "#4c78a8", "TimeMixer": "#f58518", "OLinear": "#54a24b"}
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for forecaster, frame in conditions.groupby("Forecaster", sort=False):
        ax.scatter(
            frame["Calibration HER"],
            100.0 * frame["HECR Gain vs Bias-only"],
            label=forecaster,
            color=colors.get(forecaster),
            alpha=0.8,
            s=38,
        )
        if frame["Calibration HER"].nunique() > 1:
            coefficients = np.polyfit(frame["Calibration HER"], frame["HECR Gain vs Bias-only"], 1)
            x = np.linspace(frame["Calibration HER"].min(), frame["Calibration HER"].max(), 100)
            ax.plot(x, 100.0 * np.polyval(coefficients, x), color=colors.get(forecaster), linewidth=1.5)
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_xlabel("Calibration HER (REML variance ratio)")
    ax.set_ylabel("Locked-test HECR gain vs Bias-only (WAPE %p)")
    ax.set_title("Does calibration HER predict future HECR gain?")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_tertiles(tertiles: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    ax.bar(tertiles["HER Group"], 100.0 * tertiles["HECR Gain vs Bias-only"], color=["#9ecae9", "#6baed6", "#2171b5"])
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xlabel("Natural calibration HER tertile")
    ax.set_ylabel("Pooled HECR gain vs Bias-only (WAPE %p)")
    ax.set_title("HECR gain across observed HER groups")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_adjusted_association(conditions: pd.DataFrame, path: Path) -> None:
    """Plot the Frisch-Waugh-Lovell residual relationship for the primary model."""
    frame = conditions.copy()
    full_x, names = design_matrix(frame)
    her_position = names.index("Calibration HER")
    controls = np.delete(full_x, her_position, axis=1)
    her = frame["Calibration HER"].to_numpy(dtype=float)
    gain = frame["HECR Gain vs Bias-only"].to_numpy(dtype=float)
    her_residual = her - controls @ np.linalg.lstsq(controls, her, rcond=None)[0]
    gain_residual = gain - controls @ np.linalg.lstsq(controls, gain, rcond=None)[0]
    slope = float(np.dot(her_residual, gain_residual) / np.dot(her_residual, her_residual))
    x = np.linspace(her_residual.min(), her_residual.max(), 100)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.scatter(her_residual, 100.0 * gain_residual, color="#4c78a8", alpha=0.78, s=40)
    ax.plot(x, 100.0 * slope * x, color="#d62728", linewidth=2.0)
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax.axvline(0.0, color="black", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Calibration HER residual after primary controls")
    ax.set_ylabel("HECR gain residual after primary controls (WAPE %p)")
    ax.set_title(f"Adjusted HER–HECR gain relationship (slope={slope:.5f})")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_(empty)_"
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for values in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in values) + " |")
    return "\n".join(lines)


def report_text(
    conditions: pd.DataFrame,
    association_summary: pd.DataFrame,
    tertiles: pd.DataFrame,
    sensitivity: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
) -> str:
    compact = conditions[
        [
            "Forecaster",
            "Horizon",
            "Calibration HER",
            "Bias-only WAPE",
            "HECR WAPE",
            "HECR Gain vs Bias-only",
            "MinT-Shrink Gain vs Base",
        ]
    ]
    return f"""# HER → HECR Gain Real-data Experiment

## Purpose

Test whether naturally observed calibration HER predicts future locked-test HECR gain. No target HER values are forced and no simulation is run by this script.

## Primary specification

- Analysis unit: forecaster × exact horizon (up to 3 × 28 = 84 conditions)
- Diagnostic: 2023–2024 REML HER after Airport-specific mean removal
- Outcome: 2025–2026 Bias-only WAPE − HECR WAPE
- Controls: forecaster fixed effects, H1–H4 block effects, calibration Base WAPE
- HECR protocol: unchanged from experiment 1

## Association results

{markdown_table(association_summary.round(8))}

## Natural HER tertiles

{markdown_table(tertiles.round(8))}

## Forecaster sensitivity

{markdown_table(sensitivity.round(8))}

## Bootstrap slope

{markdown_table(bootstrap_summary.round(8))}

## Condition table

{markdown_table(compact.round(8))}

## Guardrails

- HER uses calibration errors only; locked-test errors enter only the gain outcome.
- Tertiles summarize the observed HER distribution and are not prespecified causal thresholds.
- A non-positive or uncertain HER slope does not invalidate experiment 1; it only weakens HER as a use-condition diagnostic for HECR.
"""


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    for directory in (args.table_dir, args.figure_dir, args.report_dir):
        directory.mkdir(parents=True, exist_ok=True)
    model_data: dict[str, dict[str, Any]] = {}
    condition_tables = []
    split_audit = None
    for model in args.models:
        print(f"HER–HECR condition build: {MODEL_LABELS[model]}", flush=True)
        panel = HECR.build_model_panel(args, model)
        calibration_mask, test_mask, split = HECR.CORE.temporal_masks(panel.sample_index)
        split_audit = split
        coefficients = HECR.fit_hecr_coefficients(panel, calibration_mask, scope="airport")
        forecasts, _, _ = HECR.standard_forecasts(panel, calibration_mask, test_mask, args)
        forecasts["HECR"], _, _ = HECR.apply_hecr(
            panel, test_mask, coefficients, clip_nonnegative=args.clip_nonnegative
        )
        forecasts["Bias-only"], _ = HECR.apply_bias_only(
            panel, test_mask, coefficients, clip_nonnegative=args.clip_nonnegative
        )
        regions, states = hierarchy_labels(args, panel)
        conditions = condition_rows(
            model, panel, calibration_mask, test_mask, forecasts, regions, states
        )
        condition_tables.append(conditions)
        point_variances = {
            int(row["Horizon"]): np.asarray(
                [row["Europe Variance"], row["Region Variance"], row["State Variance"], row["Unique Variance"]],
                dtype=float,
            )
            for row in conditions.to_dict(orient="records")
        }
        model_data[model] = {
            "panel": panel,
            "calibration_mask": calibration_mask,
            "test_mask": test_mask,
            "regions": regions,
            "states": states,
            "point_variances": point_variances,
        }
    condition_table = pd.concat(condition_tables, ignore_index=True)
    hecr_coefficients, hecr_fit = fit_association(condition_table, "HECR Gain vs Bias-only")
    mint_coefficients, mint_fit = fit_association(condition_table, "MinT-Shrink Gain vs Base")
    association_summary = pd.DataFrame(
        [
            {"Analysis": "Primary: HER → HECR gain vs Bias-only", **hecr_fit},
            {"Analysis": "Secondary: HER → MinT-Shrink gain vs Base", **mint_fit},
        ]
    )
    coefficient_table = pd.concat([hecr_coefficients, mint_coefficients], ignore_index=True)
    tertiles = her_tertiles(condition_table)
    sensitivity = forecaster_sensitivity(condition_table)
    bootstrap_replicates = pd.DataFrame()
    bootstrap_summary = pd.DataFrame()
    if args.run_bootstrap:
        print(f"Paired calibration/test block bootstrap: {args.bootstrap_reps} repetitions", flush=True)
        bootstrap_replicates, bootstrap_summary = bootstrap_slope(
            model_data,
            repetitions=args.bootstrap_reps,
            block_length=args.bootstrap_block_origins,
            seed=args.bootstrap_seed,
            clip_nonnegative=args.clip_nonnegative,
        )
    condition_table.to_csv(args.table_dir / "model_horizon_conditions.csv", index=False)
    coefficient_table.to_csv(args.table_dir / "association_coefficients.csv", index=False)
    association_summary.to_csv(args.table_dir / "association_summary.csv", index=False)
    tertiles.to_csv(args.table_dir / "natural_her_tertiles.csv", index=False)
    sensitivity.to_csv(args.table_dir / "forecaster_sensitivity.csv", index=False)
    bootstrap_replicates.to_csv(args.table_dir / "bootstrap_slope_replicates.csv", index=False)
    bootstrap_summary.to_csv(args.table_dir / "bootstrap_slope_summary.csv", index=False)
    plot_scatter(condition_table, args.figure_dir / "her_vs_hecr_gain.png")
    plot_adjusted_association(
        condition_table, args.figure_dir / "her_vs_hecr_gain_adjusted.png"
    )
    plot_tertiles(tertiles, args.figure_dir / "natural_her_tertiles.png")
    report = report_text(condition_table, association_summary, tertiles, sensitivity, bootstrap_summary)
    (args.report_dir / "her_hecr_gain_report.md").write_text(report, encoding="utf-8")
    config = {
        "experiment": "HER predicts future HECR gain",
        "simulation_included": False,
        "her_thresholds_forced": False,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "periods": {name: asdict(period) for name, period in DESIGN.PERIODS.items()},
        "split": split_audit,
        "runtime_seconds": time.perf_counter() - started,
    }
    (args.table_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nAssociation summary\n" + association_summary.to_string(index=False), flush=True)
    print("\nNatural HER tertiles\n" + tertiles.to_string(index=False), flush=True)
    print(f"Report: {args.report_dir / 'her_hecr_gain_report.md'}", flush=True)
    return {
        "conditions": condition_table,
        "association": association_summary,
        "tertiles": tertiles,
        "sensitivity": sensitivity,
        "bootstrap": bootstrap_summary,
    }


def main() -> int:
    run(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
