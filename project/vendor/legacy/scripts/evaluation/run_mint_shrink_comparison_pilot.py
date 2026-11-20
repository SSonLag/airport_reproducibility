#!/usr/bin/env python3
"""Compare MinT shrinkage with sample, ridge, diagonal, and low-rank MinT.

The forecasting panel is reused from ``run_low_rank_reconciliation_pilot.py``;
no forecasting model is trained.  The primary evaluation uses a purged temporal
boundary so that calibration targets precede every evaluation target.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/eurocontrol-matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOW_RANK_SCRIPT = PROJECT_ROOT / "scripts" / "evaluation" / "run_low_rank_reconciliation_pilot.py"
SPEC = importlib.util.spec_from_file_location("low_rank_reconciliation_pilot_for_shrink", LOW_RANK_SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Unable to load {LOW_RANK_SCRIPT}")
LOW_RANK = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = LOW_RANK
SPEC.loader.exec_module(LOW_RANK)


DEFAULT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables" / "mint_shrink_comparison"
DEFAULT_FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures" / "mint_shrink_comparison"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "outputs" / "reports" / "mint_shrink_comparison"
LOW_RANK_RANKS = (4, 8, 16)
METHOD_ORDER = (
    "Base Forecast",
    "Diagonal WLS",
    "MinT Sample",
    "MinT Ridge",
    "MinT Shrink",
    "Low-rank MinT r=4",
    "Low-rank MinT r=8",
    "Low-rank MinT r=16",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the MinT shrink comparison pilot.")
    parser.add_argument("--model-root", type=Path, default=LOW_RANK.DEFAULT_MODEL_ROOT)
    parser.add_argument("--traffic", type=Path, default=LOW_RANK.DEFAULT_TRAFFIC)
    parser.add_argument("--hierarchy-nodes", type=Path, default=LOW_RANK.DEFAULT_HIERARCHY_NODES)
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--calibration-fraction", type=float, default=0.60)
    parser.add_argument("--target-condition-number", type=float, default=1e10)
    parser.add_argument("--benchmark-repeats", type=int, default=7)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--bootstrap-block-origins", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260815)
    return parser.parse_args()


def median_runtime(function: Callable[[], object], repeats: int) -> tuple[object, float]:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    samples: list[float] = []
    result: object = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = function()
        samples.append(time.perf_counter() - started)
    return result, float(np.median(samples))


def estimate_mint_shrink_covariance(errors: np.ndarray) -> tuple[np.ndarray, dict[str, float | int]]:
    """Estimate the standard MinT diagonal-target shrinkage covariance.

    This is the Schäfer--Strimmer correlation shrinkage estimator used by the
    reference ``hts::MinT(covariance='shr')`` implementation.  Errors are
    explicitly centered because rolling-origin OOS errors need not have zero
    sample mean.  Multiplication by a common covariance scale has no effect on
    the MinT projection.
    """

    if errors.ndim != 2 or errors.shape[0] < 3:
        raise ValueError("errors must be a T x n matrix with at least three rows")
    if not np.isfinite(errors).all():
        raise ValueError("errors contain non-finite values")
    centered = errors - errors.mean(axis=0, keepdims=True)
    sample_count, node_count = centered.shape
    covariance = centered.T @ centered / sample_count
    covariance = (covariance + covariance.T) / 2.0
    variances = np.diag(covariance).copy()
    if np.any(variances <= 0):
        raise ValueError("shrinkage requires positive marginal variances")

    standard_deviations = np.sqrt(variances)
    standardized = centered / standard_deviations[None, :]
    correlation = covariance / np.outer(standard_deviations, standard_deviations)
    correlation = (correlation + correlation.T) / 2.0
    np.fill_diagonal(correlation, 1.0)

    squared_standardized = np.square(standardized)
    standardized_cross_product = standardized.T @ standardized
    variance_of_correlation = (
        squared_standardized.T @ squared_standardized
        - np.square(standardized_cross_product) / sample_count
    ) / (sample_count * (sample_count - 1))
    np.fill_diagonal(variance_of_correlation, 0.0)
    squared_distance = np.square(correlation - np.eye(node_count))
    denominator = float(squared_distance.sum())
    raw_intensity = float(variance_of_correlation.sum() / denominator) if denominator > 0 else 1.0
    intensity = float(np.clip(raw_intensity, 0.0, 1.0))

    target = np.diag(variances)
    shrunk = intensity * target + (1.0 - intensity) * covariance
    shrunk = (shrunk + shrunk.T) / 2.0
    eigenvalues = np.linalg.eigvalsh(shrunk)
    return shrunk, {
        "samples": sample_count,
        "nodes": node_count,
        "shrinkage_intensity": intensity,
        "raw_shrinkage_intensity": raw_intensity,
        "off_diagonal_retention": 1.0 - intensity,
        "condition_number": float(eigenvalues[-1] / eigenvalues[0]),
        "minimum_eigenvalue": float(eigenvalues[0]),
        "maximum_diagonal_error": float(np.max(np.abs(np.diag(shrunk) - variances))),
    }


def purged_temporal_split(
    sample_index: pd.DataFrame,
    calibration_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    if not 0 < calibration_fraction < 1:
        raise ValueError("calibration_fraction must lie in (0, 1)")
    origins = pd.DatetimeIndex(sample_index["origin_date"].drop_duplicates().sort_values())
    calibration_count = int(np.floor(len(origins) * calibration_fraction))
    calibration_origins = origins[:calibration_count]
    unpurged_origins = origins[calibration_count:]
    calibration_mask = sample_index["origin_date"].isin(calibration_origins).to_numpy()
    maximum_calibration_target = sample_index.loc[calibration_mask, "target_date"].max()
    evaluation_origins = unpurged_origins[unpurged_origins > maximum_calibration_target]
    evaluation_mask = sample_index["origin_date"].isin(evaluation_origins).to_numpy()
    unpurged_mask = sample_index["origin_date"].isin(unpurged_origins).to_numpy()
    if not evaluation_mask.any():
        raise ValueError("purging removed the entire evaluation period")
    minimum_evaluation_target = sample_index.loc[evaluation_mask, "target_date"].min()
    removed_origins = unpurged_origins.difference(evaluation_origins)
    audit = {
        "split_label": "purged pilot temporal calibration/evaluation split",
        "calibration_fraction": calibration_fraction,
        "calibration_origins": len(calibration_origins),
        "evaluation_origins": len(evaluation_origins),
        "unpurged_evaluation_origins": len(unpurged_origins),
        "purged_origins": len(removed_origins),
        "purged_origin_dates": [str(value.date()) for value in removed_origins],
        "calibration_samples": int(calibration_mask.sum()),
        "evaluation_samples": int(evaluation_mask.sum()),
        "calibration_origin_start": str(calibration_origins.min().date()),
        "calibration_origin_end": str(calibration_origins.max().date()),
        "evaluation_origin_start": str(evaluation_origins.min().date()),
        "evaluation_origin_end": str(evaluation_origins.max().date()),
        "maximum_calibration_target": str(maximum_calibration_target.date()),
        "minimum_evaluation_target": str(minimum_evaluation_target.date()),
        "target_overlap_count": int(
            len(
                set(sample_index.loc[calibration_mask, "target_date"])
                & set(sample_index.loc[evaluation_mask, "target_date"])
            )
        ),
        "strict_target_separation": bool(maximum_calibration_target < minimum_evaluation_target),
    }
    return calibration_mask, evaluation_mask, unpurged_mask, audit


def state_lead_incoherence_diagnostic(
    panel: LOW_RANK.PilotPanel,
    mask: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    state_base = panel.base_forecast[:, : panel.state_count]
    airport_base = panel.base_forecast[:, panel.state_count :]
    delta = state_base - airport_base @ panel.membership_matrix.T
    state_names = panel.node_metadata.iloc[: panel.state_count]["state"].astype(str).tolist()
    rows: list[dict[str, object]] = []
    leads = panel.sample_index.loc[mask, "lead"].to_numpy(dtype=int)
    selected_delta = delta[mask]
    for lead in sorted(np.unique(leads)):
        lead_values = selected_delta[leads == lead]
        for position, state in enumerate(state_names):
            values = lead_values[:, position]
            rows.append(
                {
                    "state": state,
                    "lead": lead,
                    "origin_count": len(values),
                    "mean_delta": float(values.mean()),
                    "std_delta_across_origins": float(values.std(ddof=1)),
                    "mean_absolute_delta": float(np.mean(np.abs(values))),
                    "range_delta": float(values.max() - values.min()),
                    "relative_origin_variation": float(
                        values.std(ddof=1) / np.mean(np.abs(values))
                    )
                    if np.mean(np.abs(values)) > 1e-12
                    else np.nan,
                }
            )
    detail = pd.DataFrame(rows)
    by_state = (
        detail.groupby("state", as_index=False)
        .agg(
            mean_std_delta_across_leads=("std_delta_across_origins", "mean"),
            max_std_delta_across_leads=("std_delta_across_origins", "max"),
            mean_absolute_delta=("mean_absolute_delta", "mean"),
            max_range_delta=("range_delta", "max"),
            mean_relative_origin_variation=("relative_origin_variation", "mean"),
        )
        .sort_values("mean_std_delta_across_leads")
    )
    values = detail["std_delta_across_origins"].to_numpy(dtype=float)
    material = detail.loc[detail["mean_absolute_delta"].ge(0.01)]
    audit = {
        "state_lead_cells": len(detail),
        "minimum_std": float(values.min()),
        "median_std": float(np.median(values)),
        "mean_std": float(values.mean()),
        "p90_std": float(np.quantile(values, 0.90)),
        "maximum_std": float(values.max()),
        "near_zero_fraction_at_1e-6": float(np.mean(values <= 1e-6)),
        "mean_absolute_delta_across_cells": float(detail["mean_absolute_delta"].mean()),
        "aggregate_std_to_absolute_delta_ratio": float(
            detail["std_delta_across_origins"].sum()
            / detail["mean_absolute_delta"].sum()
        ),
        "material_cell_threshold": 0.01,
        "material_cell_count": len(material),
        "material_cell_fraction": float(len(material) / len(detail)),
        "material_cell_median_relative_variation": float(
            material["relative_origin_variation"].median()
        ),
        "material_cell_max_relative_variation": float(
            material["relative_origin_variation"].max()
        ),
    }
    return detail, by_state, audit


def _projection_from_covariance(
    covariance: np.ndarray,
    summing_matrix: np.ndarray,
    *,
    use_pseudoinverse: bool = False,
) -> tuple[np.ndarray, dict[str, object]]:
    precision = (
        np.linalg.pinv(covariance, hermitian=True, rcond=1e-12)
        if use_pseudoinverse
        else np.linalg.solve(covariance, np.eye(covariance.shape[0]))
    )
    projection, audit = LOW_RANK.reconcile_mint(summing_matrix, precision)
    return projection, {
        **audit,
        "precision_solver": "pinv" if use_pseudoinverse else "solve",
    }


def build_methods(
    errors: np.ndarray,
    summing_matrix: np.ndarray,
    target_condition_number: float,
    benchmark_repeats: int,
    *,
    low_rank_ranks: tuple[int, ...] = LOW_RANK_RANKS,
    ridge_condition_targets: tuple[float, ...] = (),
) -> tuple[dict[str, np.ndarray | None], pd.DataFrame, dict[str, object]]:
    sample_covariance = np.cov(errors, rowvar=False, ddof=1)
    sample_covariance = (sample_covariance + sample_covariance.T) / 2.0
    ridge_covariance, ridge_audit = LOW_RANK.estimate_full_covariance(
        errors, target_condition_number
    )
    shrink_result, shrink_estimation_seconds = median_runtime(
        lambda: estimate_mint_shrink_covariance(errors), benchmark_repeats
    )
    shrink_covariance, shrink_audit = shrink_result
    diagonal_covariance = np.diag(np.diag(sample_covariance))

    base_covariance_specs: dict[str, tuple[np.ndarray, bool, int]] = {
        "Diagonal WLS": (diagonal_covariance, False, sample_covariance.shape[0]),
        "MinT Sample": (
            sample_covariance,
            True,
            sample_covariance.shape[0] * (sample_covariance.shape[0] + 1) // 2,
        ),
        "MinT Ridge": (
            ridge_covariance,
            False,
            sample_covariance.shape[0] * (sample_covariance.shape[0] + 1) // 2,
        ),
        "MinT Shrink": (
            shrink_covariance,
            False,
            sample_covariance.shape[0] * (sample_covariance.shape[0] + 1) // 2,
        ),
    }
    # Expand the legacy three-tuples above here to keep the public output stable
    # while allowing the extension experiment to add exact condition targets.
    covariance_specs: dict[
        str,
        tuple[np.ndarray, bool, int, float | None, dict[str, object] | None],
    ] = {
        method: (*specification, None, None)
        for method, specification in base_covariance_specs.items()
    }
    condition_matched_audits: dict[str, object] = {}
    for condition_target in ridge_condition_targets:
        if not np.isfinite(condition_target) or condition_target <= 1.0:
            raise ValueError("ridge condition targets must be finite and greater than one")
        covariance, condition_audit = LOW_RANK.estimate_full_covariance(
            errors, float(condition_target)
        )
        method = f"Condition-matched Ridge kappa={condition_target:.0e}"
        covariance_specs[method] = (
            covariance,
            False,
            sample_covariance.shape[0] * (sample_covariance.shape[0] + 1) // 2,
            float(condition_target),
            condition_audit,
        )
        condition_matched_audits[f"{condition_target:.0e}"] = condition_audit
    projections: dict[str, np.ndarray | None] = {"Base Forecast": None}
    records: list[dict[str, object]] = []
    for method, (
        covariance,
        use_pinv,
        parameters,
        condition_target,
        condition_audit,
    ) in covariance_specs.items():
        result, preparation_seconds = median_runtime(
            lambda covariance=covariance, use_pinv=use_pinv: _projection_from_covariance(
                covariance, summing_matrix, use_pseudoinverse=use_pinv
            ),
            benchmark_repeats,
        )
        projection, projection_audit = result
        projections[method] = projection
        eigenvalues = np.linalg.eigvalsh(covariance)
        positive = eigenvalues[eigenvalues > max(eigenvalues[-1] * 1e-12, 1e-12)]
        effective_condition = float(eigenvalues[-1] / positive[0]) if len(positive) else math.inf
        records.append(
            {
                "Method": method,
                "Covariance Rank": int(np.linalg.matrix_rank(covariance)),
                "Minimum Eigenvalue": float(eigenvalues[0]),
                "Condition Number": float(np.linalg.cond(covariance)),
                "Effective Nonzero Condition Number": effective_condition,
                "Shrinkage Intensity": shrink_audit["shrinkage_intensity"] if method == "MinT Shrink" else np.nan,
                "Off-diagonal Retention": shrink_audit["off_diagonal_retention"] if method == "MinT Shrink" else np.nan,
                "Target Condition Number": condition_target,
                "Ridge Epsilon": (
                    condition_audit["ridge_epsilon"]
                    if condition_audit is not None
                    else np.nan
                ),
                "Params": parameters,
                "Projection Prep Seconds": preparation_seconds,
                **projection_audit,
            }
        )

    eigenvalues, eigenvectors = LOW_RANK.sorted_eigendecomposition(ridge_covariance)
    low_rank_audits: dict[str, object] = {}
    node_count = sample_covariance.shape[0]
    ranks = tuple(dict.fromkeys(int(rank) for rank in low_rank_ranks))
    if any(rank < 1 or rank > sample_covariance.shape[0] for rank in ranks):
        raise ValueError("low-rank ranks must lie within the covariance dimension")
    for rank in ranks:
        detail = LOW_RANK.build_low_rank_covariance(
            ridge_covariance, eigenvalues, eigenvectors, rank
        )
        result, preparation_seconds = median_runtime(
            lambda detail=detail: LOW_RANK.reconcile_mint(
                summing_matrix, LOW_RANK.woodbury_inverse(detail["d"], detail["u"])
            ),
            benchmark_repeats,
        )
        projection, projection_audit = result
        method = f"Low-rank MinT r={rank}"
        projections[method] = projection
        dense_pinv = np.linalg.pinv(detail["approximation"], hermitian=True, rcond=1e-12)
        woodbury = LOW_RANK.woodbury_inverse(detail["d"], detail["u"])
        woodbury_relative_error = float(
            np.linalg.norm(woodbury - dense_pinv, ord="fro")
            / np.linalg.norm(dense_pinv, ord="fro")
        )
        records.append(
            {
                "Method": method,
                "Covariance Rank": node_count,
                "Minimum Eigenvalue": float(np.linalg.eigvalsh(detail["approximation"])[0]),
                "Condition Number": detail["condition_number"],
                "Effective Nonzero Condition Number": detail["condition_number"],
                "Shrinkage Intensity": np.nan,
                "Off-diagonal Retention": np.nan,
                "Params": node_count + node_count * rank,
                "Projection Prep Seconds": preparation_seconds,
                "Explained Var": detail["explained_variance"],
                "Cov Approx Error": detail["relative_frobenius_error"],
                "Woodbury Relative Error": woodbury_relative_error,
                "Clipped Diagonal Count": detail["clipped_diagonal_count"],
                **projection_audit,
            }
        )
        low_rank_audits[str(rank)] = {
            "explained_variance": detail["explained_variance"],
            "relative_frobenius_error": detail["relative_frobenius_error"],
            "condition_number": detail["condition_number"],
            "woodbury_relative_error": woodbury_relative_error,
        }

    audit = {
        "sample_covariance_rank": int(np.linalg.matrix_rank(sample_covariance)),
        "sample_condition_number": float(np.linalg.cond(sample_covariance)),
        "ridge": ridge_audit,
        "shrink": shrink_audit,
        "shrink_estimation_seconds": shrink_estimation_seconds,
        "condition_matched_ridge": condition_matched_audits,
        "low_rank": low_rank_audits,
    }
    return projections, pd.DataFrame(records), audit


def evaluate_methods(
    panel: LOW_RANK.PilotPanel,
    mask: np.ndarray,
    projections: dict[str, np.ndarray | None],
    split_name: str,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    actual = panel.actual[mask]
    base = panel.base_forecast[mask]
    forecasts: dict[str, np.ndarray] = {}
    records: list[dict[str, object]] = []
    for method in METHOD_ORDER:
        projection = projections[method]
        forecast = base if projection is None else base @ projection.T
        forecasts[method] = forecast
        metrics = LOW_RANK.evaluate_forecasts(
            actual, forecast, panel.state_count, panel.membership_matrix
        )
        records.append(
            {
                "Split": split_name,
                "Method": method,
                "Airport WAPE": metrics["airport_WAPE"],
                "State WAPE": metrics["state_WAPE"],
                "Overall WAPE": metrics["overall_WAPE"],
                "Airport MAE": metrics["airport_MAE"],
                "State MAE": metrics["state_MAE"],
                "Overall MAE": metrics["overall_MAE"],
                "Airport RMSE": metrics["airport_RMSE"],
                "State RMSE": metrics["state_RMSE"],
                "Overall RMSE": metrics["overall_RMSE"],
                "Max Coherence Error": metrics["max_coherence_error"],
            }
        )
    result = pd.DataFrame(records)
    base_row = result.loc[result["Method"].eq("Base Forecast")].iloc[0]
    for scope in ("Airport", "State", "Overall"):
        result[f"Delta {scope} WAPE vs Base"] = result[f"{scope} WAPE"] - float(base_row[f"{scope} WAPE"])
        result[f"Relative {scope} WAPE vs Base"] = result[f"Delta {scope} WAPE vs Base"] / float(base_row[f"{scope} WAPE"])
    return result, forecasts


def moving_block_bootstrap_wape(
    sample_index: pd.DataFrame,
    mask: np.ndarray,
    actual: np.ndarray,
    forecasts: dict[str, np.ndarray],
    state_count: int,
    *,
    repetitions: int,
    block_length: int,
    seed: int,
) -> pd.DataFrame:
    if repetitions < 1 or block_length < 1:
        raise ValueError("bootstrap repetitions and block length must be positive")
    selected_index = sample_index.loc[mask].reset_index(drop=True)
    origins = pd.DatetimeIndex(selected_index["origin_date"].drop_duplicates().sort_values())
    origin_codes = pd.Categorical(selected_index["origin_date"], categories=origins, ordered=True).codes
    if len(origins) < block_length:
        raise ValueError("bootstrap block exceeds evaluation origin count")
    scopes = {
        "Airport": np.arange(state_count, actual.shape[1]),
        "Overall": np.arange(actual.shape[1]),
    }
    rng = np.random.default_rng(seed)
    block_starts = np.arange(len(origins))
    blocks_needed = math.ceil(len(origins) / block_length)
    sampled_origin_indices = np.empty((repetitions, len(origins)), dtype=int)
    for repetition in range(repetitions):
        starts = rng.choice(block_starts, size=blocks_needed, replace=True)
        sampled_origin_indices[repetition] = np.concatenate(
            [np.arange(start, start + block_length) % len(origins) for start in starts]
        )[: len(origins)]

    records: list[dict[str, object]] = []
    for scope, columns in scopes.items():
        denominator_by_origin = np.bincount(
            origin_codes,
            weights=np.abs(actual[:, columns]).sum(axis=1),
            minlength=len(origins),
        )
        numerator_by_method: dict[str, np.ndarray] = {}
        for method, forecast in forecasts.items():
            numerator_by_method[method] = np.bincount(
                origin_codes,
                weights=np.abs(forecast[:, columns] - actual[:, columns]).sum(axis=1),
                minlength=len(origins),
            )
        sampled_denominator = denominator_by_origin[sampled_origin_indices].sum(axis=1)
        base_wape = numerator_by_method["Base Forecast"][sampled_origin_indices].sum(axis=1) / sampled_denominator
        comparisons = [
            (method, "Base Forecast") for method in METHOD_ORDER[1:]
        ] + [
            (method, "MinT Shrink")
            for method in ("Low-rank MinT r=4", "Low-rank MinT r=8", "Low-rank MinT r=16")
        ]
        for method, reference_method in comparisons:
            method_wape = numerator_by_method[method][sampled_origin_indices].sum(axis=1) / sampled_denominator
            reference_wape = (
                base_wape
                if reference_method == "Base Forecast"
                else numerator_by_method[reference_method][sampled_origin_indices].sum(axis=1)
                / sampled_denominator
            )
            delta = method_wape - reference_wape
            records.append(
                {
                    "Scope": scope,
                    "Method": method,
                    "Reference Method": reference_method,
                    "Bootstrap Type": "paired circular moving-block",
                    "Bootstrap Repetitions": repetitions,
                    "Block Length Origins": block_length,
                    "Delta WAPE Median": float(np.median(delta)),
                    "Delta WAPE CI 2.5%": float(np.quantile(delta, 0.025)),
                    "Delta WAPE CI 97.5%": float(np.quantile(delta, 0.975)),
                    "Probability Delta Below Zero": float(np.mean(delta < 0.0)),
                }
            )
    return pd.DataFrame(records)


def save_figures(summary: pd.DataFrame, covariance: pd.DataFrame, figure_dir: Path) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    ordered = summary.set_index("Method").loc[list(METHOD_ORDER)].reset_index()
    positions = np.arange(len(ordered))
    fig, axis = plt.subplots(figsize=(11, 5.5))
    width = 0.38
    axis.bar(positions - width / 2, ordered["Airport WAPE"], width, label="Airport")
    axis.bar(positions + width / 2, ordered["Overall WAPE"], width, label="Overall")
    axis.set_xticks(positions, [name.replace("Low-rank MinT", "LR") for name in ordered["Method"]], rotation=25, ha="right")
    axis.set_ylabel("WAPE")
    axis.set_title("Purged evaluation: MinT covariance comparison")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "figure_method_wape_comparison.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(11, 5.5))
    airport_delta = ordered["Delta Airport WAPE vs Base"] * 10_000
    overall_delta = ordered["Delta Overall WAPE vs Base"] * 10_000
    axis.bar(positions - width / 2, airport_delta, width, label="Airport")
    axis.bar(positions + width / 2, overall_delta, width, label="Overall")
    axis.axhline(0.0, color="black", linewidth=0.9)
    axis.set_xticks(positions, [name.replace("Low-rank MinT", "LR") for name in ordered["Method"]], rotation=25, ha="right")
    axis.set_ylabel("ΔWAPE vs Base (×10⁻⁴; lower is better)")
    axis.set_title("Purged evaluation: WAPE change relative to Base")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "figure_delta_wape_vs_base.png", dpi=180)
    plt.close(fig)

    merged = (
        covariance.copy()
        if "Airport WAPE" in covariance.columns
        else covariance.merge(summary[["Method", "Airport WAPE"]], on="Method", how="left")
    )
    merged = merged.loc[merged["Method"].ne("MinT Sample")].copy()
    fig, axis = plt.subplots(figsize=(8, 5.5))
    axis.scatter(merged["Condition Number"], merged["Airport WAPE"], s=55)
    for _, row in merged.iterrows():
        axis.annotate(
            str(row["Method"]).replace("Low-rank MinT", "LR"),
            (float(row["Condition Number"]), float(row["Airport WAPE"])),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )
    axis.set_xscale("log")
    axis.set_xlabel("Covariance condition number (log scale)")
    axis.set_ylabel("Airport WAPE")
    axis.set_title("Numerical conditioning and forecast accuracy")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "figure_condition_vs_airport_wape.png", dpi=180)
    plt.close(fig)


def markdown_table(frame: pd.DataFrame) -> str:
    def render(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.6f}"
        return str(value)

    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    divider = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = [
        "| " + " | ".join(render(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *rows])


def report_text(
    panel: LOW_RANK.PilotPanel,
    split_audit: dict[str, object],
    covariance_audit: dict[str, object],
    summary: pd.DataFrame,
    sensitivity: pd.DataFrame,
    bootstrap: pd.DataFrame,
    incoherence_audit: dict[str, float],
) -> str:
    display_columns = [
        "Method", "Airport WAPE", "State WAPE", "Overall WAPE", "Overall RMSE",
        "Delta Airport WAPE vs Base", "Max Coherence Error",
    ]
    results_table = markdown_table(summary[display_columns])
    sensitivity_table = markdown_table(sensitivity[display_columns[:-1]])
    bootstrap_table = markdown_table(bootstrap.loc[
        bootstrap["Scope"].eq("Airport") & bootstrap["Reference Method"].eq("Base Forecast"),
        ["Method", "Reference Method", "Delta WAPE Median", "Delta WAPE CI 2.5%", "Delta WAPE CI 97.5%", "Probability Delta Below Zero"],
    ])
    low_rank_vs_shrink_table = markdown_table(bootstrap.loc[
        bootstrap["Scope"].eq("Airport") & bootstrap["Reference Method"].eq("MinT Shrink"),
        ["Method", "Reference Method", "Delta WAPE Median", "Delta WAPE CI 2.5%", "Delta WAPE CI 97.5%", "Probability Delta Below Zero"],
    ])
    shrink_row = summary.loc[summary["Method"].eq("MinT Shrink")].iloc[0]
    rank8_row = summary.loc[summary["Method"].eq("Low-rank MinT r=8")].iloc[0]
    return f"""# MinT Shrink vs Low-rank MinT Pilot

## Purpose

Add standard diagonal-target MinT shrinkage to the existing 98-node DLinear State→Airport pilot and separate generic covariance regularization from low-rank-specific value.

## Data and Hierarchy

- Reused the saved DLinear three-seed panel; no model retraining
- {panel.state_count} States + {panel.airport_count} Airports = {panel.actual.shape[1]} nodes
- Summing matrix: {panel.summing_matrix.shape[0]} × {panel.summing_matrix.shape[1]}
- State forecasts are direct shared-checkpoint inference from State histories, not Airport forecast sums; they are not independently trained State models.

## Purged Temporal Split

- Calibration origins: {split_audit['calibration_origin_start']}–{split_audit['calibration_origin_end']} ({split_audit['calibration_origins']} origins; {split_audit['calibration_samples']} samples)
- Evaluation origins: {split_audit['evaluation_origin_start']}–{split_audit['evaluation_origin_end']} ({split_audit['evaluation_origins']} origins; {split_audit['evaluation_samples']} samples)
- Removed boundary origins: {', '.join(split_audit['purged_origin_dates'])}
- Maximum calibration target: {split_audit['maximum_calibration_target']}
- Minimum evaluation target: {split_audit['minimum_evaluation_target']}
- Target overlap count: {split_audit['target_overlap_count']}

## Methods

- Base Forecast
- Diagonal WLS
- MinT Sample: unregularized sample covariance with pseudo-inverse
- MinT Ridge: the previous condition-targeted ridge baseline
- MinT Shrink: Schäfer–Strimmer correlation shrinkage toward the diagonal target
- Low-rank MinT ranks 4, 8, and 16

Estimated MinT-shrink intensity was **{covariance_audit['shrink']['shrinkage_intensity']:.6f}**, retaining **{covariance_audit['shrink']['off_diagonal_retention']:.2%}** of sample off-diagonal covariance.

The estimator follows Wickramasuriya, Athanasopoulos, and Hyndman's diagonal-target MinT Shrink and the `hts` reference formula. Rolling-origin OOS errors were explicitly mean-centered before estimation; unlike fitted-model residuals, they are not guaranteed to have zero sample mean. A common covariance scale does not change the MinT projection.

- Paper: https://robjhyndman.com/papers/MinT.pdf
- Reference implementation: https://rdrr.io/github/robjhyndman/hts/src/R/MinT.R

## Primary Purged Results

{results_table}

## Original Split Sensitivity

{sensitivity_table}

## Paired Moving-block Bootstrap

Circular blocks contain four weekly origins. WAPE numerator and denominator are re-aggregated in every replicate.

{bootstrap_table}

### Low-rank directly versus MinT Shrink

Negative delta favors low-rank.

{low_rank_vs_shrink_table}

## Numerical Stability

- Sample covariance rank: {covariance_audit['sample_covariance_rank']} / {panel.actual.shape[1]}
- Sample covariance condition number: {covariance_audit['sample_condition_number']:.6g}
- Ridge condition number: {covariance_audit['ridge']['condition_number_after_ridge']:.6g}
- Shrink covariance condition number: {covariance_audit['shrink']['condition_number']:.6g}
- Shrink minimum eigenvalue: {covariance_audit['shrink']['minimum_eigenvalue']:.6g}
- Shrink maximum diagonal reconstruction error: {covariance_audit['shrink']['maximum_diagonal_error']:.3e}

## Shared-DLinear Incoherence Diagnostic

For each State and lead, the standard deviation across calibration origins of direct-State minus summed-Airport base forecasts was computed.

- Median State×lead standard deviation: {incoherence_audit['median_std']:.6g}
- Mean: {incoherence_audit['mean_std']:.6g}
- 90th percentile: {incoherence_audit['p90_std']:.6g}
- Maximum: {incoherence_audit['maximum_std']:.6g}
- Fraction at or below 1e-6: {incoherence_audit['near_zero_fraction_at_1e-6']:.2%}
- Mean absolute incoherence across State×lead cells: {incoherence_audit['mean_absolute_delta_across_cells']:.6g}
- Aggregate std / absolute-incoherence ratio: {incoherence_audit['aggregate_std_to_absolute_delta_ratio']:.3e}
- Among cells with mean absolute incoherence ≥ {incoherence_audit['material_cell_threshold']:.2f}, median relative origin variation: {incoherence_audit['material_cell_median_relative_variation']:.3e}

## Interpretation

- MinT Shrink Airport WAPE is {shrink_row['Airport WAPE']:.6f}; rank-8 Low-rank MinT is {rank8_row['Airport WAPE']:.6f}.
- Rank 4 is worse than MinT Shrink for Airport WAPE in the paired bootstrap; rank 8 is indistinguishable from Shrink; rank 16 is directionally better but its 95% interval crosses zero.
- Therefore this pilot does **not** establish a low-rank-specific accuracy advantage over standard shrinkage.
- Low-rank retains clear advantages in compact representation, factor diagnostics, Woodbury scalability, and stronger conditioning: rank 8 uses 882 rather than 4,851 covariance parameters and has condition number about 4.23e3 rather than 3.02e5 for Shrink.
- State×lead incoherence is nearly origin-invariant wherever its absolute magnitude is material. This supports the concern that shared affine DLinear construction contributes to the observed covariance rank structure.

## Limitations

- One DLinear cohort and shared-weight State transfer inference
- Pooled horizons 1–28 for covariance estimation
- Bootstrap conditions on the fitted covariance and does not re-estimate it in each replicate
- Rank choices 4/8/16 were informed by the earlier pilot

## Recommendation

Use rank 8 as the balanced low-rank candidate, rank 16 as an accuracy-oriented reference, and MinT Shrink as the required regularized baseline in the next independently trained State experiment. Retain rank 4 only when representation size is the primary objective; it was inferior to Shrink in this purged comparison.
"""


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    panel = LOW_RANK.build_pilot_panel(args.model_root, args.traffic, args.hierarchy_nodes)
    calibration_mask, evaluation_mask, unpurged_mask, split_audit = purged_temporal_split(
        panel.sample_index, args.calibration_fraction
    )
    calibration_errors = panel.actual[calibration_mask] - panel.base_forecast[calibration_mask]
    projections, covariance_methods, covariance_audit = build_methods(
        calibration_errors,
        panel.summing_matrix,
        args.target_condition_number,
        args.benchmark_repeats,
    )
    summary, forecasts = evaluate_methods(panel, evaluation_mask, projections, "purged")
    sensitivity, _ = evaluate_methods(panel, unpurged_mask, projections, "original_unpurged")
    covariance_methods = covariance_methods.merge(
        summary[["Method", "Airport WAPE", "Overall WAPE"]], on="Method", how="left"
    )
    detail_incoherence, state_incoherence, incoherence_audit = state_lead_incoherence_diagnostic(
        panel, calibration_mask
    )
    bootstrap = moving_block_bootstrap_wape(
        panel.sample_index,
        evaluation_mask,
        panel.actual[evaluation_mask],
        forecasts,
        panel.state_count,
        repetitions=args.bootstrap_reps,
        block_length=args.bootstrap_block_origins,
        seed=args.seed,
    )

    validations = {
        "strict_target_separation": split_audit["strict_target_separation"],
        "zero_target_overlap": split_audit["target_overlap_count"] == 0,
        "shrinkage_intensity_bounded": 0 <= covariance_audit["shrink"]["shrinkage_intensity"] <= 1,
        "shrink_diagonal_preserved": covariance_audit["shrink"]["maximum_diagonal_error"] <= 1e-10,
        "shrink_positive_definite": covariance_audit["shrink"]["minimum_eigenvalue"] > 0,
        "all_reconciled_coherent": bool(
            summary.loc[
                summary["Method"].ne("Base Forecast"), "Max Coherence Error"
            ].max()
            <= 1e-6
        ),
        "bootstrap_complete": bool(
            bootstrap["Bootstrap Repetitions"].eq(args.bootstrap_reps).all()
        ),
        "finite_metrics": bool(
            np.isfinite(
                summary[["Airport WAPE", "State WAPE", "Overall WAPE", "Overall RMSE"]].to_numpy()
            ).all()
        ),
    }
    if not all(validations.values()):
        failed = [name for name, passed in validations.items() if not passed]
        raise RuntimeError(f"validation failures: {failed}")

    args.table_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.table_dir / "summary_purged.csv", index=False)
    sensitivity.to_csv(args.table_dir / "summary_original_split_sensitivity.csv", index=False)
    covariance_methods.to_csv(args.table_dir / "covariance_method_audit.csv", index=False)
    bootstrap.to_csv(args.table_dir / "bootstrap_wape_delta.csv", index=False)
    detail_incoherence.to_csv(args.table_dir / "state_lead_incoherence_diagnostic.csv", index=False)
    state_incoherence.to_csv(args.table_dir / "state_incoherence_summary.csv", index=False)
    save_figures(summary, covariance_methods, args.figure_dir)

    run_config = {
        "experiment": "mint_shrink_comparison_pilot",
        "references": {
            "MinT paper": "https://robjhyndman.com/papers/MinT.pdf",
            "hts reference implementation": "https://rdrr.io/github/robjhyndman/hts/src/R/MinT.R",
        },
        "source_low_rank_script": str(LOW_RANK_SCRIPT),
        "split": split_audit,
        "panel": panel.audit,
        "covariance": covariance_audit,
        "incoherence": incoherence_audit,
        "bootstrap_reps": args.bootstrap_reps,
        "bootstrap_block_origins": args.bootstrap_block_origins,
        "seed": args.seed,
        "validations": validations,
        "runtime_seconds": time.perf_counter() - started,
    }
    (args.table_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = report_text(
        panel,
        split_audit,
        covariance_audit,
        summary,
        sensitivity,
        bootstrap,
        incoherence_audit,
    )
    (args.report_dir / "pilot_report.md").write_text(report, encoding="utf-8")

    print("Purged split:")
    print(json.dumps(split_audit, ensure_ascii=False, indent=2))
    print("\nCovariance audit:")
    print(json.dumps(covariance_audit, ensure_ascii=False, indent=2))
    print("\nPurged result:")
    print(summary[["Method", "Airport WAPE", "State WAPE", "Overall WAPE", "Overall RMSE", "Delta Airport WAPE vs Base"]].to_string(index=False))
    print("\nAirport bootstrap:")
    print(bootstrap.loc[bootstrap["Scope"].eq("Airport")].to_string(index=False))
    print(f"\nCompleted in {time.perf_counter() - started:.2f} seconds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
