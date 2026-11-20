#!/usr/bin/env python3
"""Detailed Phase-B mechanism, inference, and selective-policy analysis.

This script never trains a forecaster.  It rebuilds reconciliation forecasts
from the saved Phase-B OOS panels, fits reconciliation matrices only on the
registered 2023--2024 calibration residuals, and evaluates outcomes only on
the locked 2025--2026 test period.  Statistical-forecaster panels, including
SARIMA, are loaded from the Phase-B cache.

The primary analysis unit is forecaster x horizon x reconciliation method.
The resulting diagnostic panel combines level strength, shared-error and
incoherence geometry, method-specific correction alignment, covariance
reliability, and future locked-test outcomes.  The script also produces the
Friedman/Nemenyi replication requested by the reference study, moving-block
bootstrap intervals, forecaster-method interaction tests, and prospective
calibration-only selection-policy comparisons.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/phase_b_matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.covariance import LedoitWolf
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.average_relative import series_relative_geomean, geometric_mean
from src.evaluation.wape import wape_components, wape_ratio

from src.evaluation.reconciliation_selection import (
    WAPE_TIE_TOLERANCE, add_alignment_percentile, tied_actions, choose_sas, sas_eligible,
)

SUPPLEMENT_SCRIPT = (
    PROJECT_ROOT / "scripts" / "evaluation" / "run_prior_study_reconciliation_supplement.py"
)
DEFAULT_PHASE_DIR = PROJECT_ROOT / "outputs" / "tables" / "phase_b"
DEFAULT_OUTPUT_DIR = DEFAULT_PHASE_DIR / "detailed_analysis"
EPSILON = 1e-12


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SUP = load_module("phase_b_detailed_supplement", SUPPLEMENT_SCRIPT)
METHODS = tuple(method for method in SUP.METHODS if method != "Base")
ALL_METHODS = ("Base", *METHODS)
MODEL_KEYS = (
    "seasonal_naive_7",
    "seasonal_naive_364",
    "ets_ana_weekly",
    "sarima_auto_weekly",
    "ridge",
    "xgboost",
    "lightgbm",
    "linear",
    "nlinear",
    "dlinear",
    "olinear",
    "timemixer",
)
MODEL_FAMILY = {
    "Seasonal Naive 7": "Naive",
    "Seasonal Naive 364": "Naive",
    "ETS(A,N,A), weekly": "Statistical",
    "SARIMA(auto), weekly": "Statistical",
    "Ridge": "Linear/Regression",
    "XGBoost": "Boosting",
    "LightGBM": "Boosting",
    "Linear": "LTSF Linear",
    "NLinear": "LTSF Linear",
    "DLinear": "LTSF Linear",
    "OLinear": "LTSF Linear",
    "TimeMixer": "Deep multiscale",
}
METHOD_FAMILY = {
    "Bottom-Up": "Classical",
    "TDGSA": "Top-down",
    "TDGSF": "Top-down",
    "TDFP": "Top-down",
    "OLS": "Optimal",
    "WLS": "Optimal",
    "MinT-S": "Optimal",
    "NSeries": "Structural",
    "LR8": "Low-rank",
    "LR16": "Low-rank",
    "LR32": "Low-rank",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-dir", type=Path, default=DEFAULT_PHASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--models", nargs="+", choices=MODEL_KEYS, default=list(MODEL_KEYS))
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--interaction-bootstrap-reps", type=int, default=200)
    parser.add_argument("--block-length", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--target-condition-number", type=float, default=1e10)
    parser.add_argument("--benchmark-repeats", type=int, default=1)
    parser.add_argument("--tie-tolerance", type=float, default=WAPE_TIE_TOLERANCE)
    args = parser.parse_args()
    if args.bootstrap_reps < 100 or args.interaction_bootstrap_reps < 20:
        parser.error("bootstrap repetitions are too small for registered intervals")
    if not np.isfinite(args.tie_tolerance) or args.tie_tolerance < 0:
        parser.error("tie tolerance must be finite and non-negative")
    return args


def supplement_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        output_dir=args.output_dir,
        raw_glob=SUP.ORIGINAL.DEFAULT_RAW_GLOB,
        reference_wide=SUP.ORIGINAL.DEFAULT_REFERENCE_WIDE,
        hierarchy_nodes=SUP.ORIGINAL.DEFAULT_HIERARCHY_NODES,
        forecast_root=SUP.MATRIX.DEFAULT_FORECAST_ROOT,
        processed_root=SUP.MATRIX.DEFAULT_PROCESSED_ROOT,
        training_root=SUP.MATRIX.DEFAULT_TRAINING_ROOT,
        core_forecast_root=SUP.MATRIX.EXT.DEFAULT_CORE_FORECAST_ROOT,
        olinear_basis_root=SUP.MATRIX.DEFAULT_BASIS_ROOT,
        history_length=364,
        horizon=28,
        validation_stride=7,
        benchmark_repeats=args.benchmark_repeats,
        target_condition_number=args.target_condition_number,
        seeds=list(SUP.DESIGN.SEEDS),
        statistical_cache_dir=PROJECT_ROOT / "outputs" / "forecasting" / "phase_b_statistical",
        sarima_n_jobs=-1,
        sarima_max_p=2,
        sarima_max_q=2,
        sarima_max_P=1,
        sarima_max_Q=1,
        resume_statistical=True,
    )


def deterministic_seed(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def horizon_group(horizon: int) -> str:
    for group, (start, end) in SUP.DESIGN.HORIZON_GROUPS.items():
        if start <= horizon <= end:
            return group
    raise ValueError(horizon)


def moving_block_indices(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    blocks = int(np.ceil(n / block_length))
    starts = rng.integers(0, n, size=blocks)
    return np.concatenate(
        [np.mod(np.arange(start, start + block_length), n) for start in starts]
    )[:n]


def bootstrap_wape_gain(
    base_error: np.ndarray,
    candidate_error: np.ndarray,
    denominator: np.ndarray,
    repetitions: int,
    block_length: int,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    values = np.empty(repetitions, dtype=float)
    for repeat in range(repetitions):
        selected = moving_block_indices(len(base_error), block_length, rng)
        denom = denominator[selected].sum()
        values[repeat] = wape_ratio(
            base_error[selected].sum() - candidate_error[selected].sum(), denom
        )
    if not np.isfinite(values).all():
        return {key: np.nan for key in ("Bootstrap CI 90 Lower", "Bootstrap Median",
            "Bootstrap CI 90 Upper", "Bootstrap P Gain <= 0")}
    return {
        "Bootstrap CI 90 Lower": float(np.quantile(values, 0.05)),
        "Bootstrap Median": float(np.quantile(values, 0.50)),
        "Bootstrap CI 90 Upper": float(np.quantile(values, 0.95)),
        "Bootstrap P Gain <= 0": float((1 + np.count_nonzero(values <= 0)) / (repetitions + 1)),
    }


def nested_shared_error_ratio(panel: Any, airport_error: np.ndarray) -> dict[str, float]:
    """Nested-ANOVA shared-error energy ratio (a transparent HER analogue)."""
    centered = airport_error - airport_error.mean(axis=0, keepdims=True)
    s = np.asarray(panel.summing_matrix, dtype=float)
    region_positions = np.arange(panel.level_slices["region"].start, panel.level_slices["region"].stop)
    state_positions = np.arange(panel.level_slices["state"].start, panel.level_slices["state"].stop)
    # Columns of S already index the 71 bottom-level Airports; unlike its rows,
    # they are not positions in the 103-node all-level vector.
    region_membership = np.argmax(s[region_positions], axis=0)
    state_membership = np.argmax(s[state_positions], axis=0)

    europe = centered.mean(axis=1, keepdims=True)
    region_mean = np.zeros_like(centered)
    for group in np.unique(region_membership):
        selected = region_membership == group
        region_mean[:, selected] = centered[:, selected].mean(axis=1, keepdims=True)
    state_mean = np.zeros_like(centered)
    for group in np.unique(state_membership):
        selected = state_membership == group
        state_mean[:, selected] = centered[:, selected].mean(axis=1, keepdims=True)
    components = {
        "Europe Error Energy": europe.repeat(centered.shape[1], axis=1),
        "Region Error Energy": region_mean - europe,
        "State Error Energy": state_mean - region_mean,
        "Residual Error Energy": centered - state_mean,
    }
    energy = {name: float(np.square(value).sum()) for name, value in components.items()}
    total = sum(energy.values())
    shared = energy["Europe Error Energy"] + energy["Region Error Energy"] + energy["State Error Energy"]
    return {**energy, "ANOVA HER": shared / total if total > EPSILON else np.nan}


def incoherent_error_ratio(panel: Any, error: np.ndarray) -> float:
    s = np.asarray(panel.summing_matrix, dtype=float)
    projector = s @ np.linalg.pinv(s)
    residual = error - error @ projector.T
    denominator = float(np.square(error).sum())
    return float(np.square(residual).sum() / denominator) if denominator > EPSILON else np.nan


def covariance_diagnostics(errors: np.ndarray, years: np.ndarray) -> dict[str, float]:
    centered = errors - errors.mean(axis=0, keepdims=True)
    covariance = np.cov(centered, rowvar=False, ddof=1)
    eigenvalues = np.linalg.eigvalsh(covariance)
    positive = eigenvalues[eigenvalues > max(eigenvalues.max(), 1.0) * 1e-12]
    rank = int(len(positive))
    condition = float(positive.max() / positive.min()) if len(positive) else np.inf
    weights = positive / positive.sum() if positive.sum() > 0 else positive
    effective_rank = float(np.exp(-(weights * np.log(weights)).sum())) if len(weights) else 0.0
    diagonal = np.diag(np.diag(covariance))
    total_energy = float(np.square(covariance).sum())
    offdiag = float(np.square(covariance - diagonal).sum() / total_energy) if total_energy else 0.0
    shrinkage = float(LedoitWolf().fit(centered).shrinkage_)
    unique_years = sorted(np.unique(years))
    similarity = np.nan
    if len(unique_years) >= 2:
        covariances = []
        for year in unique_years[:2]:
            subset = centered[years == year]
            covariances.append(np.cov(subset, rowvar=False, ddof=1))
        left, right = covariances
        denom = np.linalg.norm(left) * np.linalg.norm(right)
        similarity = float(np.sum(left * right) / denom) if denom > EPSILON else np.nan
    return {
        "Covariance Samples": int(len(errors)),
        "Node Count": int(errors.shape[1]),
        "Covariance T/n": float(len(errors) / errors.shape[1]),
        "Covariance Rank": rank,
        "Covariance Condition Number Nonzero": condition,
        "Covariance Effective Rank": effective_rank,
        "Covariance Offdiag Fraction": offdiag,
        "Covariance Shrinkage Intensity": shrinkage,
        "Covariance 2023-2024 Similarity": similarity,
    }


def window_statistics(
    index: pd.DataFrame,
    actual: np.ndarray,
    base: np.ndarray,
    candidate: np.ndarray,
    airport_slice: slice,
) -> dict[str, float]:
    labels = index["target_date"].dt.year.astype(str) + "H" + np.where(
        index["target_date"].dt.month <= 6, "1", "2"
    )
    wape_gains: list[float] = []
    msess_values: list[float] = []
    cosines: list[float] = []
    for label in sorted(labels.unique()):
        selected = labels.eq(label).to_numpy()
        a = actual[selected, airport_slice]
        b = base[selected, airport_slice]
        f = candidate[selected, airport_slice]
        _, _, base_wape = wape_components(a, b)
        _, _, candidate_wape = wape_components(a, f)
        e = (b - a).ravel()
        correction = (b - f).ravel()
        e2 = float(e @ e)
        c2 = float(correction @ correction)
        dot = float(e @ correction)
        wape_gains.append(base_wape - candidate_wape)
        msess_values.append((2 * dot - c2) / e2 if e2 > EPSILON else np.nan)
        cosines.append(dot / np.sqrt(e2 * c2) if e2 > EPSILON and c2 > EPSILON else 0.0)
    wape_array = np.asarray(wape_gains)
    msess_array = np.asarray(msess_values)
    cosine_array = np.asarray(cosines)
    return {
        "Window Count": len(wape_array),
        "Positive WAPE Windows": int(np.count_nonzero(wape_array > 0)),
        "Valid WAPE Windows": int(np.isfinite(wape_array).sum()),
        "Window Mean WAPE Gain": float(np.mean(wape_array)),
        "Window Minimum WAPE Gain": float(np.min(wape_array)),
        "Positive MSESS Windows": int(np.count_nonzero(msess_array > 0)),
        "Window Mean MSESS": float(np.nanmean(msess_array)),
        "Window Minimum MSESS": float(np.nanmin(msess_array)),
        "Positive Cosine Windows": int(np.count_nonzero(cosine_array > 0)),
    }


def base_level_strength(panel: Any, actual: np.ndarray, base: np.ndarray) -> dict[str, float]:
    values: dict[str, float] = {}
    for level in ("Europe", "Region", "State", "Airport"):
        positions = SUP.level_positions(panel, level.lower())
        _, _, value = wape_components(actual[:, positions], base[:, positions])
        values[f"Calibration {level} WAPE"] = value
    aggregate = np.mean(
        [values["Calibration Europe WAPE"], values["Calibration Region WAPE"], values["Calibration State WAPE"]]
    )
    airport = values["Calibration Airport WAPE"]
    values["Calibration Aggregate Mean WAPE"] = float(aggregate)
    values["Level Strength Profile"] = float(np.log(aggregate / airport)) if airport > EPSILON else np.nan
    return values


def correction_alignment(actual: np.ndarray, base: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    e = (base - actual).ravel()
    correction = (base - candidate).ravel()
    e2 = float(e @ e)
    c2 = float(correction @ correction)
    dot = float(e @ correction)
    _, _, base_wape = wape_components(actual, base)
    _, _, candidate_wape = wape_components(actual, candidate)
    return {
        "Calibration MSESS": (2 * dot - c2) / e2 if e2 > EPSILON else np.nan,
        "Calibration Cosine Alignment": dot / np.sqrt(e2 * c2) if e2 > EPSILON and c2 > EPSILON else 0.0,
        "Calibration Correction Norm Ratio": np.sqrt(c2 / e2) if e2 > EPSILON else np.nan,
        "Calibration Airport WAPE Gain": base_wape - candidate_wape,
    }


def fixed_projections(hierarchy: dict[str, Any]) -> dict[str, np.ndarray]:
    tdgsa, tdgsf = SUP.historical_top_down_proportions(hierarchy)
    airport_slice = hierarchy["level_slices"]["airport"]
    top_position = hierarchy["level_slices"]["europe"].start
    nseries, _ = SUP.nseries_projection(hierarchy["summing_matrix"])
    return {
        "Bottom-Up": SUP.bottom_up_projection(hierarchy["summing_matrix"], airport_slice),
        "TDGSA": SUP.fixed_projection(hierarchy["summing_matrix"], tdgsa, top_position),
        "TDGSF": SUP.fixed_projection(hierarchy["summing_matrix"], tdgsf, top_position),
        "NSeries": nseries,
    }


def build_diagnostic_panel(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    run_args = supplement_args(args)
    hierarchy = SUP.load_original_hierarchy(run_args)
    fixed = fixed_projections(hierarchy)
    diagnostic_rows: list[dict[str, Any]] = []
    origin_rows: list[dict[str, Any]] = []

    for model_key in args.models:
        model = SUP.DISPLAY_MODELS[model_key]
        print(f"diagnostic_start model={model_key}", flush=True)
        panel, _ = SUP.build_panel(run_args, hierarchy, model_key)
        calibration_mask, test_mask, _ = SUP.MATRIX.CORE.temporal_masks(panel.sample_index)
        optimal, _ = SUP.grouped_optimal_projections(run_args, panel, calibration_mask)
        cal_index, cal_actual, cal_forecasts, _ = SUP.method_forecasts(
            run_args, panel, calibration_mask, optimal, fixed
        )
        test_index, test_actual, test_forecasts, _ = SUP.method_forecasts(
            run_args, panel, test_mask, optimal, fixed
        )

        for origin in pd.DatetimeIndex(test_index["origin_date"].drop_duplicates()):
            selected = test_index["origin_date"].eq(origin).to_numpy()
            actual_airport = test_actual[selected, panel.airport_slice]
            denominator = float(np.abs(actual_airport).sum())
            base_error = float(np.abs(test_forecasts["Base"][selected, panel.airport_slice] - actual_airport).sum())
            for method in ALL_METHODS:
                candidate_error = float(
                    np.abs(test_forecasts[method][selected, panel.airport_slice] - actual_airport).sum()
                )
                origin_rows.append(
                    {
                        "Base Forecaster": model,
                        "Forecaster Family": MODEL_FAMILY[model],
                        "Reconciliation": method,
                        "Origin Date": str(origin.date()),
                        "Base Absolute Error": base_error,
                        "Reconciled Absolute Error": candidate_error,
                        "Absolute Actual": denominator,
                        "Airport WAPE": wape_ratio(candidate_error, denominator),
                        "Airport WAPE Gain": wape_ratio(base_error - candidate_error, denominator),
                    }
                )

        for horizon in range(1, 29):
            cal_selected = cal_index["lead"].eq(horizon).to_numpy()
            test_selected = test_index["lead"].eq(horizon).to_numpy()
            ca = cal_actual[cal_selected]
            cb = cal_forecasts["Base"][cal_selected]
            ta = test_actual[test_selected]
            tb = test_forecasts["Base"][test_selected]
            base_airport_error = cb[:, panel.airport_slice] - ca[:, panel.airport_slice]
            shared = nested_shared_error_ratio(panel, base_airport_error)
            rinc = incoherent_error_ratio(panel, cb - ca)
            level_strength = base_level_strength(panel, ca, cb)
            group = horizon_group(horizon)
            group_rows = calibration_mask & panel.sample_index["lead"].between(
                *SUP.DESIGN.HORIZON_GROUPS[group]
            ).to_numpy()
            group_errors = panel.base_forecast[group_rows] - panel.actual[group_rows]
            group_years = panel.sample_index.loc[group_rows, "target_date"].dt.year.to_numpy()
            covariance = covariance_diagnostics(group_errors, group_years)
            base_airport_abs, test_airport_den, base_airport_wape = wape_components(
                ta[:, panel.airport_slice], tb[:, panel.airport_slice]
            )
            base_overall_abs, test_overall_den, base_overall_wape = wape_components(ta, tb)

            for method in METHODS:
                cf = cal_forecasts[method][cal_selected]
                tf = test_forecasts[method][test_selected]
                alignment = correction_alignment(
                    ca[:, panel.airport_slice], cb[:, panel.airport_slice], cf[:, panel.airport_slice]
                )
                windows = window_statistics(cal_index.loc[cal_selected].reset_index(drop=True), ca, cb, cf, panel.airport_slice)
                cal_origin_base = np.abs(cb[:, panel.airport_slice] - ca[:, panel.airport_slice]).sum(axis=1)
                cal_origin_candidate = np.abs(cf[:, panel.airport_slice] - ca[:, panel.airport_slice]).sum(axis=1)
                cal_origin_denom = np.abs(ca[:, panel.airport_slice]).sum(axis=1)
                bootstrap = bootstrap_wape_gain(
                    cal_origin_base,
                    cal_origin_candidate,
                    cal_origin_denom,
                    args.bootstrap_reps,
                    args.block_length,
                    deterministic_seed(args.seed, model, horizon, method, "calibration"),
                )
                candidate_airport_abs, _, candidate_airport_wape = wape_components(
                    ta[:, panel.airport_slice], tf[:, panel.airport_slice]
                )
                candidate_overall_abs, _, candidate_overall_wape = wape_components(ta, tf)
                row = {
                    "Model Key": model_key,
                    "Base Forecaster": model,
                    "Forecaster Family": MODEL_FAMILY[model],
                    "Horizon": horizon,
                    "Horizon Group": group,
                    "Reconciliation": method,
                    "Method Family": METHOD_FAMILY[method],
                    **shared,
                    "R Incoherent": rinc,
                    **level_strength,
                    **covariance,
                    **alignment,
                    **windows,
                    **bootstrap,
                    "Test Base Airport Absolute Error": base_airport_abs,
                    "Test Reconciled Airport Absolute Error": candidate_airport_abs,
                    "Test Airport Absolute Actual": test_airport_den,
                    "Test Base Airport WAPE": base_airport_wape,
                    "Future Airport WAPE": candidate_airport_wape,
                    "Future Airport WAPE Gain": base_airport_wape - candidate_airport_wape,
                    "Test Base Overall Absolute Error": base_overall_abs,
                    "Test Reconciled Overall Absolute Error": candidate_overall_abs,
                    "Test Overall Absolute Actual": test_overall_den,
                    "Test Base Overall WAPE": base_overall_wape,
                    "Future Overall WAPE": candidate_overall_wape,
                    "Future Overall WAPE Gain": base_overall_wape - candidate_overall_wape,
                    "Future AveRelMAE": series_relative_geomean(ta, tb, tf, "MAE"),
                    "Future AveRelRMSE": series_relative_geomean(ta, tb, tf, "RMSE"),
                    "Future AveRelMAPE": series_relative_geomean(ta, tb, tf, "MAPE"),
                }
                diagnostic_rows.append(row)
        print(f"diagnostic_complete model={model_key}", flush=True)
    return pd.DataFrame(diagnostic_rows), pd.DataFrame(origin_rows)


def holm_bootstrap_inference(
    origin: pd.DataFrame, repetitions: int, block_length: int, seed: int
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model, model_frame in origin.groupby("Base Forecaster", sort=False):
        base = model_frame.loc[model_frame["Reconciliation"].eq("Base")].sort_values("Origin Date")
        model_rows = []
        for method in METHODS:
            candidate = model_frame.loc[model_frame["Reconciliation"].eq(method)].sort_values("Origin Date")
            if not np.array_equal(base["Origin Date"].to_numpy(), candidate["Origin Date"].to_numpy()):
                raise RuntimeError(f"origin mismatch for {model}, {method}")
            result = bootstrap_wape_gain(
                base["Base Absolute Error"].to_numpy(),
                candidate["Reconciled Absolute Error"].to_numpy(),
                base["Absolute Actual"].to_numpy(),
                repetitions,
                block_length,
                deterministic_seed(seed, model, method, "test"),
            )
            model_rows.append({"Base Forecaster": model, "Reconciliation": method, **result})
        # The registered question is directional (does reconciliation improve
        # WAPE?), so use the one-sided moving-block probability.  Numerical
        # changes smaller than 1e-10 are treated as exact operational ties;
        # otherwise coherent inputs can create false discoveries at ~1e-15.
        pvalues = [
            1.0
            if abs(row["Bootstrap Median"]) <= 1e-10
            else row["Bootstrap P Gain <= 0"]
            for row in model_rows
        ]
        reject, adjusted, _, _ = multipletests(pvalues, alpha=0.05, method="holm")
        for row, raw, adj, decision in zip(model_rows, pvalues, adjusted, reject, strict=True):
            row["One-sided Bootstrap P"] = raw
            row["Holm Adjusted P"] = float(adj)
            row["Holm Significant 0.05"] = bool(decision)
        rows.extend(model_rows)
    return pd.DataFrame(rows)


def friedman_nemenyi(phase_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames = [
        pd.read_csv(phase_dir / "benchmark_fast" / "average_relative_accuracy_by_origin.csv"),
        pd.read_csv(phase_dir / "benchmark_sarima" / "average_relative_accuracy_by_origin.csv"),
    ]
    data = pd.concat(frames, ignore_index=True)
    data = data.loc[data["Level"].eq("Overall")]
    test_rows: list[dict[str, Any]] = []
    rank_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    for (model, metric), group in data.melt(
        id_vars=["Base Forecaster", "Reconciliation", "Origin Date", "Level"],
        value_vars=["AveRelMAE", "AveRelRMSE", "AveRelMAPE"],
        var_name="Metric",
        value_name="Value",
    ).groupby(["Base Forecaster", "Metric"], sort=False):
        pivot = group.pivot(index="Origin Date", columns="Reconciliation", values="Value").reindex(columns=ALL_METHODS).dropna()
        statistic, pvalue = stats.friedmanchisquare(*[pivot[column].to_numpy() for column in pivot])
        ranks = pivot.rank(axis=1, method="average", ascending=True).mean(axis=0)
        n, k = pivot.shape
        se = np.sqrt(k * (k + 1) / (6 * n))
        test_rows.append(
            {
                "Base Forecaster": model,
                "Metric": metric,
                "Origins": n,
                "Methods": k,
                "Friedman Chi-square": float(statistic),
                "Friedman P": float(pvalue),
                "Significant 0.10": bool(pvalue < 0.10),
                "Significant 0.05": bool(pvalue < 0.05),
            }
        )
        for method, rank in ranks.items():
            rank_rows.append({"Base Forecaster": model, "Metric": metric, "Reconciliation": method, "Average Rank": float(rank)})
        for left_index, left in enumerate(ALL_METHODS):
            for right in ALL_METHODS[left_index + 1 :]:
                difference = abs(ranks[left] - ranks[right])
                q_statistic = difference / se * np.sqrt(2)
                p_pair = float(stats.studentized_range.sf(q_statistic, k, np.inf))
                pair_rows.append(
                    {
                        "Base Forecaster": model,
                        "Metric": metric,
                        "Method A": left,
                        "Method B": right,
                        "Absolute Rank Difference": float(difference),
                        "Nemenyi P": p_pair,
                        "Significant 0.10": bool(p_pair < 0.10),
                        "Significant 0.05": bool(p_pair < 0.05),
                    }
                )
    return pd.DataFrame(test_rows), pd.DataFrame(rank_rows), pd.DataFrame(pair_rows)


def interaction_tests(panel: pd.DataFrame, bootstrap_reps: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = panel.rename(
        columns={
            "Base Forecaster": "forecaster",
            "Forecaster Family": "forecaster_family",
            "Reconciliation": "method",
            "Horizon": "horizon",
            "Future Airport WAPE Gain": "gain",
        }
    )
    rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    specifications = {
        "Forecaster × Method": ("forecaster", "C(forecaster)"),
        "Forecaster Family × Method": ("forecaster_family", "C(forecaster_family)"),
    }
    for label, (column, term) in specifications.items():
        reduced = ols(f"gain ~ {term} + C(method) + C(horizon)", data=work).fit()
        full = ols(f"gain ~ {term} * C(method) + C(horizon)", data=work).fit()
        comparison = anova_lm(reduced, full)
        interaction_term = f"{term}:C(method)"
        typed = anova_lm(full, typ=2)
        interaction_ss = float(typed.loc[interaction_term, "sum_sq"])
        residual_ss = float(typed.loc["Residual", "sum_sq"])
        partial_eta = interaction_ss / (interaction_ss + residual_ss)
        delta_r2 = float(full.rsquared - reduced.rsquared)
        rows.append(
            {
                "Interaction": label,
                "F": float(comparison.loc[1, "F"]),
                "df numerator": int(comparison.loc[1, "df_diff"]),
                "df denominator": int(full.df_resid),
                "P": float(comparison.loc[1, "Pr(>F)"]),
                "Partial Eta Squared": partial_eta,
                "Delta R-squared": delta_r2,
            }
        )
        rng = np.random.default_rng(deterministic_seed(seed, label, "interaction"))
        horizons = np.sort(work["horizon"].unique())
        boot_values = []
        for repeat in range(bootstrap_reps):
            sampled = rng.choice(horizons, size=len(horizons), replace=True)
            pieces = []
            for boot_horizon, source_horizon in enumerate(sampled):
                piece = work.loc[work["horizon"].eq(source_horizon)].copy()
                piece["boot_horizon"] = boot_horizon
                pieces.append(piece)
            boot = pd.concat(pieces, ignore_index=True)
            reduced_boot = ols(f"gain ~ {term} + C(method) + C(boot_horizon)", data=boot).fit()
            full_boot = ols(f"gain ~ {term} * C(method) + C(boot_horizon)", data=boot).fit()
            boot_values.append(float(full_boot.rsquared - reduced_boot.rsquared))
        bootstrap_rows.append(
            {
                "Interaction": label,
                "Observed Delta R-squared": delta_r2,
                "Horizon-cluster Bootstrap CI 90 Lower": float(np.quantile(boot_values, 0.05)),
                "Horizon-cluster Bootstrap Median": float(np.quantile(boot_values, 0.50)),
                "Horizon-cluster Bootstrap CI 90 Upper": float(np.quantile(boot_values, 0.95)),
                "Bootstrap Repetitions": bootstrap_reps,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(bootstrap_rows)


def correlation_hypotheses(panel: pd.DataFrame) -> pd.DataFrame:
    tests = [
        ("H2 BU: bottom strength -> overall gain", "Bottom-Up", "Level Strength Profile", "Future Overall WAPE Gain", 1),
        ("H2 TDGSA: aggregate strength -> airport gain", "TDGSA", "Level Strength Profile", "Future Airport WAPE Gain", -1),
        ("H2 TDGSF: aggregate strength -> airport gain", "TDGSF", "Level Strength Profile", "Future Airport WAPE Gain", -1),
        ("H2 TDFP: aggregate strength -> airport gain", "TDFP", "Level Strength Profile", "Future Airport WAPE Gain", -1),
        ("H3 MinT: HER -> future gain", "MinT-S", "ANOVA HER", "Future Overall WAPE Gain", 1),
        ("H3 MinT: covariance stability -> future gain", "MinT-S", "Covariance 2023-2024 Similarity", "Future Overall WAPE Gain", 1),
        ("H3 MinT: offdiag energy -> future gain", "MinT-S", "Covariance Offdiag Fraction", "Future Overall WAPE Gain", 1),
        ("H3 MinT: calibration alignment -> future gain", "MinT-S", "Calibration MSESS", "Future Overall WAPE Gain", 1),
    ]
    rows = []
    covariance_predictors = {
        "Covariance 2023-2024 Similarity",
        "Covariance Offdiag Fraction",
        "Covariance Shrinkage Intensity",
        "Covariance Effective Rank",
    }
    for hypothesis, method, predictor, outcome, direction in tests:
        columns = ["Base Forecaster", "Horizon Group", predictor, outcome]
        selected = panel.loc[panel["Reconciliation"].eq(method), columns].dropna()
        unit = "Forecaster × Horizon"
        if predictor in covariance_predictors:
            selected = (
                selected.groupby(["Base Forecaster", "Horizon Group"], as_index=False)
                .agg({predictor: "first", outcome: "mean"})
            )
            unit = "Forecaster × Horizon Group"
        x = direction * selected[predictor].to_numpy()
        y = selected[outcome].to_numpy()
        pearson = stats.pearsonr(x, y)
        spearman = stats.spearmanr(x, y)
        rows.append(
            {
                "Hypothesis": hypothesis,
                "Reconciliation": method,
                "Predictor": predictor,
                "Outcome": outcome,
                "Directional Transform": "x" if direction == 1 else "-x",
                "N": len(selected),
                "Analysis Unit": unit,
                "Pearson r": float(pearson.statistic),
                "Pearson P": float(pearson.pvalue),
                "Spearman rho": float(spearman.statistic),
                "Spearman P": float(spearman.pvalue),
            }
        )
    return pd.DataFrame(rows)


def add_policy_percentiles(panel: pd.DataFrame) -> pd.DataFrame:
    work = panel.copy()
    structural = work.drop_duplicates(["Base Forecaster", "Horizon"])[
        ["Base Forecaster", "Horizon", "ANOVA HER", "R Incoherent"]
    ].copy()
    structural["HER Percentile"] = structural["ANOVA HER"].rank(pct=True, method="average")
    structural["Incoherence Percentile"] = structural["R Incoherent"].rank(pct=True, method="average")
    work = work.merge(structural.drop(columns=["ANOVA HER", "R Incoherent"]), on=["Base Forecaster", "Horizon"], how="left")
    work = add_alignment_percentile(work, ["Base Forecaster", "Horizon"])
    return work


def select_policies(
    panel: pd.DataFrame, tolerance: float = WAPE_TIE_TOLERANCE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    denominator = panel["Test Airport Absolute Actual"].to_numpy(dtype=float)
    if not np.isfinite(denominator).all() or (denominator <= 0).any():
        raise ValueError("Undefined WAPE: all condition actual totals must be finite and positive; no conditions are dropped")
    work = add_policy_percentiles(panel)
    structural_q25 = float(work.drop_duplicates(["Base Forecaster", "Horizon"])["ANOVA HER"].quantile(0.25))
    epsilon = tolerance
    policy_names = ["Always Base", *[f"Always {method}" for method in METHODS], "CLES", "SAS", "C1 Two-stage", "I5 Joint score", "OMS"]
    decisions: list[dict[str, Any]] = []
    for (model, horizon), condition in work.groupby(["Base Forecaster", "Horizon"], sort=False):
        condition = condition.copy()
        selectors: dict[str, pd.Series | None] = {"Always Base": None}
        for method in METHODS:
            selectors[f"Always {method}"] = condition.loc[condition["Reconciliation"].eq(method)].iloc[0]
        def selected_row(method: str) -> pd.Series | None:
            if method == "Base":
                return None
            return condition.loc[condition["Reconciliation"].eq(method)].iloc[0]

        cles_method, _, _ = tied_actions(condition, "Calibration Airport WAPE Gain", epsilon)
        selectors["CLES"] = selected_row(cles_method)
        sas_method, _ = choose_sas(condition, epsilon)
        selectors["SAS"] = selected_row(sas_method)
        # Keep experimental C1 eligibility unchanged; it is not a CLES/SAS/OMS policy.
        sas = sas_eligible(condition, 0.0)
        c1 = sas.loc[(sas["ANOVA HER"] >= structural_q25) & (sas["R Incoherent"] > WAPE_TIE_TOLERANCE)]
        selectors["C1 Two-stage"] = c1.sort_values("Alignment Percentile", ascending=False).iloc[0] if not c1.empty else None
        condition["I5 Score"] = condition["WAPE Percentile"] * (
            0.5 + 0.5 * condition["HER Percentile"] * condition["Incoherence Percentile"]
        )
        i5 = condition.loc[condition["I5 Score"] >= 0.50]
        selectors["I5 Joint score"] = i5.sort_values("I5 Score", ascending=False).iloc[0] if not i5.empty else None
        oms_method, _, _ = tied_actions(condition, "Future Airport WAPE Gain", epsilon)
        selectors["OMS"] = selected_row(oms_method)

        base = condition.iloc[0]
        for policy in policy_names:
            chosen = selectors[policy]
            applied = chosen is not None
            decisions.append(
                {
                    "Policy": policy,
                    "Base Forecaster": model,
                    "Forecaster Family": base["Forecaster Family"],
                    "Horizon": horizon,
                    "Applied": applied,
                    "Selected Method": chosen["Reconciliation"] if applied else "Base",
                    "Base Absolute Error": base["Test Base Airport Absolute Error"],
                    "Policy Absolute Error": chosen["Test Reconciled Airport Absolute Error"] if applied else base["Test Base Airport Absolute Error"],
                    "Absolute Actual": base["Test Airport Absolute Actual"],
                    "Future Airport WAPE Gain": chosen["Future Airport WAPE Gain"] if applied else 0.0,
                    "Future AveRelMAE": chosen["Future AveRelMAE"] if applied else 1.0,
                    "Future AveRelRMSE": chosen["Future AveRelRMSE"] if applied else 1.0,
                    "Future AveRelMAPE": chosen["Future AveRelMAPE"] if applied else 1.0,
                }
            )
    decision_frame = pd.DataFrame(decisions)
    summaries: list[dict[str, Any]] = []
    distribution = (
        decision_frame.groupby(["Policy", "Selected Method"]).size().rename("Conditions").reset_index()
    )
    oracle = decision_frame.loc[decision_frame["Policy"].eq("OMS")].set_index(["Base Forecaster", "Horizon"])
    for policy, group in decision_frame.groupby("Policy", sort=False):
        base_total = group["Base Absolute Error"].sum()
        policy_total = group["Policy Absolute Error"].sum()
        actual_total = group["Absolute Actual"].sum()
        applied = group["Applied"]
        selected = group.loc[applied]
        oracle_aligned = oracle.loc[pd.MultiIndex.from_frame(group[["Base Forecaster", "Horizon"]])]
        oracle_gain = wape_ratio((
            group["Base Absolute Error"].to_numpy() - oracle_aligned["Policy Absolute Error"].to_numpy()
        ).sum(), actual_total)
        policy_gain = wape_ratio(base_total - policy_total, actual_total)
        summaries.append(
            {
                "Policy": policy,
                "Policy Airport WAPE": wape_ratio(policy_total, actual_total),
                "Policy Airport WAPE Gain": policy_gain,
                "Coverage": float(applied.mean()),
                "Conditional WAPE Gain": (
                    wape_ratio(selected["Base Absolute Error"].sum() - selected["Policy Absolute Error"].sum(), selected["Absolute Actual"].sum())
                    if len(selected) else 0.0
                ),
                "Negative-transfer Rate": float((selected["Future Airport WAPE Gain"] < 0).mean()) if len(selected) else 0.0,
                "Condition-geomean AveRelMAE": geometric_mean(group["Future AveRelMAE"])[0],
                "Condition-geomean AveRelRMSE": geometric_mean(group["Future AveRelRMSE"])[0],
                "Condition-geomean AveRelMAPE": geometric_mean(group["Future AveRelMAPE"])[0],
                "Oracle Regret": oracle_gain - policy_gain,
                "Conditions": len(group),
                "Applied Conditions": int(applied.sum()),
            }
        )
    summary = pd.DataFrame(summaries).sort_values("Policy Airport WAPE Gain", ascending=False)
    return decision_frame, summary, distribution


def performance_summaries(phase_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    matrix = pd.read_csv(phase_dir / "phase_b_matrix_long.csv")
    matrix["Forecaster Family"] = matrix["Base Forecaster"].map(MODEL_FAMILY)
    matrix["Method Family"] = matrix["Reconciliation"].map({"Base": "Reference", **METHOD_FAMILY})
    base_wape = matrix.loc[matrix["Reconciliation"].eq("Base")].set_index("Base Forecaster")["WAPE"]
    matrix["Airport WAPE Gain"] = matrix["Base Forecaster"].map(base_wape) - matrix["WAPE"]
    for metric in ["AveRelMAE", "AveRelRMSE", "AveRelMAPE"]:
        matrix[f"{metric} Gain"] = 1.0 - matrix[metric]
    for score in ["Airport WAPE Gain", "AveRelMAE Gain", "AveRelRMSE Gain", "AveRelMAPE Gain"]:
        matrix[f"Rank by {score}"] = matrix.groupby("Base Forecaster")[score].rank(ascending=False, method="min")
    reconciled = matrix.loc[~matrix["Reconciliation"].eq("Base")]
    best = reconciled.loc[reconciled.groupby("Base Forecaster")["Airport WAPE Gain"].idxmax()].copy()
    best["Material Airport Improvement"] = best["Airport WAPE Gain"] > 1e-10
    best["Airport Decision"] = np.where(
        best["Material Airport Improvement"],
        best["Reconciliation"],
        "Base (no material Airport gain)",
    )
    best = best.sort_values("Airport WAPE Gain", ascending=False)
    tie_aware = best.copy()
    tie_aware["Reconciliation"] = tie_aware["Airport Decision"]
    tie_aware["Method Family"] = np.where(
        tie_aware["Material Airport Improvement"],
        tie_aware["Method Family"],
        "Reference/tie",
    )
    wins = (
        tie_aware.groupby(["Reconciliation", "Method Family"]).size().rename("Forecaster Wins").reset_index().sort_values("Forecaster Wins", ascending=False)
    )
    return matrix, best, wins


def make_figures(
    output_dir: Path,
    performance: pd.DataFrame,
    diagnostic: pd.DataFrame,
    policy_summary: pd.DataFrame,
) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="talk")
    model_order = [SUP.DISPLAY_MODELS[key] for key in MODEL_KEYS if SUP.DISPLAY_MODELS[key] in performance["Base Forecaster"].unique()]

    for value, filename, title, center, vmin, vmax in [
        ("Airport WAPE Gain", "figure_a_forecaster_reconciliation_wape_gain.png", "Forecaster × Reconciliation: Airport WAPE gain (colour scale clipped; cell values exact)", 0.0, -0.015, 0.004),
        ("AveRelMAE Gain", "figure_b_forecaster_reconciliation_averelmae_gain.png", "Forecaster × Reconciliation: 1 − AveRelMAE (colour scale clipped; cell values exact)", 0.0, -0.25, 0.08),
    ]:
        pivot = performance.loc[~performance["Reconciliation"].eq("Base")].pivot(index="Base Forecaster", columns="Reconciliation", values=value).reindex(index=model_order, columns=METHODS)
        fig, ax = plt.subplots(figsize=(18, 9))
        sns.heatmap(
            pivot,
            cmap="RdBu_r",
            center=center,
            vmin=vmin,
            vmax=vmax,
            annot=True,
            fmt=".4f",
            linewidths=0.3,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Reconciliation")
        ax.set_ylabel("Base forecaster")
        fig.tight_layout()
        fig.savefig(figure_dir / filename, dpi=220)
        plt.close(fig)

    best_condition = diagnostic.loc[diagnostic.groupby(["Base Forecaster", "Horizon"])["Future Airport WAPE Gain"].idxmax()].copy()
    best_condition.loc[
        best_condition["Future Airport WAPE Gain"] <= 1e-10, "Method Family"
    ] = "Base/tie"
    fig, ax = plt.subplots(figsize=(14, 10))
    sns.scatterplot(
        data=best_condition,
        x="Level Strength Profile",
        y="ANOVA HER",
        hue="Method Family",
        size="R Incoherent",
        sizes=(30, 500),
        alpha=0.75,
        ax=ax,
    )
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.set_title("Figure C — Mechanism map (colour = future best method family)")
    fig.tight_layout()
    fig.savefig(figure_dir / "figure_c_mechanism_map.png", dpi=220)
    plt.close(fig)

    selective = policy_summary.loc[policy_summary["Policy"].isin(["CLES", "SAS", "C1 Two-stage", "I5 Joint score", "Always MinT-S", "Always Bottom-Up", "OMS"])]
    fig, ax = plt.subplots(figsize=(12, 8))
    norm = plt.Normalize(
        selective["Negative-transfer Rate"].min(),
        selective["Negative-transfer Rate"].max(),
    )
    cmap = plt.get_cmap("viridis_r")
    sizes = 100 + 220000 * selective["Conditional WAPE Gain"].clip(lower=0)
    plotted = ax.scatter(
        selective["Coverage"],
        selective["Policy Airport WAPE Gain"],
        c=selective["Negative-transfer Rate"],
        s=sizes,
        cmap=cmap,
        norm=norm,
        alpha=0.9,
        edgecolor="white",
        linewidth=0.8,
    )
    for _, row in selective.iterrows():
        ax.annotate(
            row["Policy"],
            (row["Coverage"], row["Policy Airport WAPE Gain"]),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=9,
        )
    colorbar = fig.colorbar(plotted, ax=ax, pad=0.02)
    colorbar.set_label("Negative-transfer rate")
    ax.set_xlim(0.48, 1.04)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Policy Airport WAPE gain")
    ax.set_title("Figure D — Accuracy–risk–coverage comparison")
    fig.tight_layout()
    fig.savefig(figure_dir / "figure_d_risk_coverage_frontier.png", dpi=220)
    plt.close(fig)


def fmt(value: float, digits: int = 4) -> str:
    return "NA" if not np.isfinite(value) else f"{value:.{digits}f}"


def write_report(
    args: argparse.Namespace,
    performance: pd.DataFrame,
    best: pd.DataFrame,
    wins: pd.DataFrame,
    interaction: pd.DataFrame,
    correlations: pd.DataFrame,
    friedman: pd.DataFrame,
    policy: pd.DataFrame,
) -> None:
    lines = [
        "# Phase-B detailed analysis report",
        "",
        "## Scope and data contract",
        "",
        f"- Forecasters: {performance['Base Forecaster'].nunique()} (TimeMixer++ excluded after the registered AMP/cuFFT failure).",
        f"- Reconciliation methods: {len(METHODS)} plus Base; complete aggregate cells: {len(performance)}.",
        "- Calibration: 2023-01-01 to 2024-12-31 OOS residuals only.",
        "- Locked test: 2025-01-01 to 2026-03-31 targets only.",
        "- No forecaster was trained or refit by this analysis.",
        "- HER in this file is a transparent nested-ANOVA shared-error energy ratio, not the earlier REML variance-component estimator; the distinction is intentional and must be retained in reporting.",
        "",
        "## H1 — Forecaster dependence",
        "",
        "Best reconciliation by locked-test Airport WAPE:",
        "",
        "| Forecaster | Best method | ΔWAPE | AveRelMAE |",
        "|---|---:|---:|---:|",
    ]
    for _, row in best.iterrows():
        lines.append(f"| {row['Base Forecaster']} | {row['Airport Decision']} | {fmt(row['Airport WAPE Gain'], 6)} | {fmt(row['AveRelMAE'])} |")
    lines.extend(["", "Method win counts:", "", "| Method | Family | Wins |", "|---|---|---:|"])
    for _, row in wins.iterrows():
        lines.append(f"| {row['Reconciliation']} | {row['Method Family']} | {int(row['Forecaster Wins'])} |")
    lines.extend(["", "Interaction tests:", "", "| Interaction | F | p | Partial η² | ΔR² |", "|---|---:|---:|---:|---:|"])
    for _, row in interaction.iterrows():
        lines.append(f"| {row['Interaction']} | {fmt(row['F'], 3)} | {fmt(row['P'], 6)} | {fmt(row['Partial Eta Squared'])} | {fmt(row['Delta R-squared'])} |")
    lines.extend(["", "## H2/H3 — Mechanism associations", "", "These are association tests, not causal estimates. The directional transform is shown explicitly. Covariance predictors are evaluated at their actual estimation unit (forecaster × 7-lead horizon group), rather than pretending that repeated lead-level copies are independent.", "", "| Hypothesis | Unit | N | Pearson r (p) | Spearman ρ (p) |", "|---|---|---:|---:|---:|"])
    for _, row in correlations.iterrows():
        lines.append(f"| {row['Hypothesis']} | {row['Analysis Unit']} | {int(row['N'])} | {fmt(row['Pearson r'])} ({fmt(row['Pearson P'], 5)}) | {fmt(row['Spearman rho'])} ({fmt(row['Spearman P'], 5)}) |")
    lines.extend(["", "## H4 — Calibration-only selective policy", "", "| Policy | ΔWAPE | Coverage | Conditional gain | Negative transfer | Oracle regret |", "|---|---:|---:|---:|---:|---:|"])
    for _, row in policy.head(18).iterrows():
        lines.append(f"| {row['Policy']} | {fmt(row['Policy Airport WAPE Gain'], 6)} | {fmt(row['Coverage'], 3)} | {fmt(row['Conditional WAPE Gain'], 6)} | {fmt(row['Negative-transfer Rate'], 3)} | {fmt(row['Oracle Regret'], 6)} |")
    significant_10 = int(friedman["Significant 0.10"].sum())
    significant_05 = int(friedman["Significant 0.05"].sum())
    lines.extend(
        [
            "",
            "## Secondary Friedman/Nemenyi replication",
            "",
            f"Across {len(friedman)} forecaster–metric omnibus tests, {significant_10} were significant at α=.10 and {significant_05} at α=.05.",
            "The origin-level tests use overlapping 28-day forecast paths; therefore they are secondary replication evidence. Moving-block bootstrap intervals are the preferred uncertainty summary for Airport WAPE.",
            "",
            "## Interpretation limits",
            "",
            "- TimeMixer++ is outside the estimand, not counted as a failed accuracy result.",
            "- Policy comparisons are retrospective locked-test evaluations of rules fixed from calibration diagnostics; an untouched future period or external airport cohort is still required for confirmatory claims.",
            "- Horizon-cluster bootstrap quantifies sensitivity across the 28 leads, but cannot create new independent forecasters.",
            "- Condition-geomean AveRel metrics in policy tables aggregate horizon-condition ratios and are not identical to recomputing one pooled per-series metric from raw policy forecasts.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "python scripts/evaluation/run_phase_b_detailed_analysis.py",
            "```",
        ]
    )
    (args.output_dir / "analysis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    performance, best, wins = performance_summaries(args.phase_dir)
    diagnostic, origin = build_diagnostic_panel(args)
    diagnostic.to_csv(args.output_dir / "diagnostic_panel_forecaster_horizon_method.csv", index=False)
    origin.to_csv(args.output_dir / "origin_level_airport_performance.csv", index=False)
    performance.to_csv(args.output_dir / "performance_matrix_enriched.csv", index=False)
    best.to_csv(args.output_dir / "best_reconciliation_by_forecaster.csv", index=False)
    wins.to_csv(args.output_dir / "method_win_counts.csv", index=False)

    bootstrap = holm_bootstrap_inference(origin, args.bootstrap_reps, args.block_length, args.seed)
    bootstrap.to_csv(args.output_dir / "moving_block_bootstrap_airport_wape.csv", index=False)
    friedman, ranks, nemenyi = friedman_nemenyi(args.phase_dir)
    friedman.to_csv(args.output_dir / "friedman_tests.csv", index=False)
    ranks.to_csv(args.output_dir / "nemenyi_average_ranks.csv", index=False)
    nemenyi.to_csv(args.output_dir / "nemenyi_pairwise.csv", index=False)
    interaction, interaction_bootstrap = interaction_tests(diagnostic, args.interaction_bootstrap_reps, args.seed)
    interaction.to_csv(args.output_dir / "forecaster_method_interaction.csv", index=False)
    interaction_bootstrap.to_csv(args.output_dir / "forecaster_method_interaction_horizon_bootstrap.csv", index=False)
    correlations = correlation_hypotheses(diagnostic)
    correlations.to_csv(args.output_dir / "mechanism_hypothesis_correlations.csv", index=False)
    decisions, policy_summary, distribution = select_policies(diagnostic, args.tie_tolerance)
    decisions.to_csv(args.output_dir / "selective_policy_decisions.csv", index=False)
    policy_summary.to_csv(args.output_dir / "selective_policy_summary.csv", index=False)
    distribution.to_csv(args.output_dir / "selective_policy_method_distribution.csv", index=False)
    make_figures(args.output_dir, performance, diagnostic, policy_summary)
    write_report(args, performance, best, wins, interaction, correlations, friedman, policy_summary)

    manifest = {
        "analysis": "phase_b_detailed_analysis",
        "created": pd.Timestamp.now(tz="Asia/Seoul").isoformat(),
        "forecasters": [SUP.DISPLAY_MODELS[key] for key in args.models],
        "forecaster_count": len(args.models),
        "reconciliation_methods": list(METHODS),
        "condition_rows": len(diagnostic),
        "expected_condition_rows": len(args.models) * 28 * len(METHODS),
        "origin_rows": len(origin),
        "bootstrap_repetitions": args.bootstrap_reps,
        "interaction_bootstrap_repetitions": args.interaction_bootstrap_reps,
        "block_length_origins": args.block_length,
        "tie_tolerance": args.tie_tolerance,
        "selector_implementation": "src.evaluation.reconciliation_selection",
        "time_mixer_pp": "excluded; AMP half-precision cuFFT does not support length 45",
        "training_performed": False,
        "statistical_cache_required": True,
        "outputs": sorted(path.name for path in args.output_dir.iterdir()),
    }
    if manifest["condition_rows"] != manifest["expected_condition_rows"]:
        raise RuntimeError(f"diagnostic coverage mismatch: {manifest}")
    (args.output_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
