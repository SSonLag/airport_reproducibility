#!/usr/bin/env python3
"""Run Phase 1 alignment-to-gain analysis across all multi-airport States."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/eurocontrol-matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alignment import (  # noqa: E402
    compute_forecast_gains,
    compute_multi_state_alignment_features,
    fit_state_fixed_effects_regression,
)
from src.hierarchy.ecac4_mapping import COUNTRY_STANDARDIZATION  # noqa: E402

DEFAULT_TRAFFIC = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "traffic"
    / "eurocontrol_ecac4"
    / "daily_airport_traffic_ecac4.csv"
)
DEFAULT_FORECASTS = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "2stage_dynamic_allocation_baseline"
    / "allocation_predictions.csv"
)
DEFAULT_TABLE_DIR = (
    PROJECT_ROOT / "outputs" / "tables" / "phase1_alignment_gain_multistate"
)
DEFAULT_FIGURE_DIR = (
    PROJECT_ROOT / "outputs" / "figures" / "phase1_alignment_gain_multistate"
)
TREE_MODELS = ("xgb", "lightgbm", "rf", "catboost")
ALL_MODELS = (*TREE_MODELS, "lstm")
ALIGNMENT_METRICS = (
    "pearson_loo_state",
    "alignment_r2_loo",
    "alignment_share_stability",
    "alignment_residual",
    "best_parent_lead_correlation",
)
ADJUSTED_CONTROLS = ("log_mean_traffic", "traffic_cv", "mean_share")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-start", default="2022-01-01")
    parser.add_argument("--train-end", default="2025-12-31")
    parser.add_argument("--test-start", default="2026-03-01")
    parser.add_argument("--test-end", default="2026-03-31")
    parser.add_argument("--coverage-threshold", type=float, default=0.9)
    parser.add_argument("--min-observations", type=int, default=30)
    parser.add_argument("--min-state-airports", type=int, default=2)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=20260729)
    parser.add_argument("--traffic-input", type=Path, default=DEFAULT_TRAFFIC)
    parser.add_argument("--forecast-input", type=Path, default=DEFAULT_FORECASTS)
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    return parser.parse_args()


def load_traffic(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0)
    required = {
        "FLT_DATE",
        "APT_ICAO",
        "APT_NAME",
        "country_standard",
        "FLT_TOT_1",
    }
    missing = sorted(required - set(header.columns))
    if missing:
        raise ValueError(f"Traffic input is missing columns: {missing}")
    frame = pd.read_csv(
        path,
        usecols=sorted(required),
        parse_dates=["FLT_DATE"],
        low_memory=False,
    )
    return frame.rename(
        columns={
            "FLT_DATE": "date",
            "APT_ICAO": "airport",
            "APT_NAME": "airport_name",
            "country_standard": "STATE_NAME",
            "FLT_TOT_1": "traffic",
        }
    )


def load_multistate_forecasts(
    path: Path,
    *,
    state_names: set[str],
    test_start: str,
    test_end: str,
) -> pd.DataFrame:
    usecols = [
        "FLT_DATE",
        "STATE_NAME",
        "APT_ICAO",
        "APT_NAME",
        "AIRPORT_TRAFFIC",
        "direct_airport_pred",
        "static_share_alloc_pred",
        "dynamic_alloc_pred",
        "oracle_parent_dynamic_share_pred",
        "window_strategy",
        "split_id",
        "model_name",
    ]
    selected = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=500_000):
        normalized_state = (
            chunk["STATE_NAME"]
            .map(COUNTRY_STANDARDIZATION)
            .fillna(chunk["STATE_NAME"])
        )
        mask = (
            normalized_state.isin(state_names)
            & chunk["window_strategy"].eq("simple_holdout")
            & chunk["model_name"].isin(ALL_MODELS)
        )
        if mask.any():
            part = chunk.loc[mask].copy()
            part["STATE_NAME"] = normalized_state.loc[mask].to_numpy()
            selected.append(part)
    if not selected:
        raise ValueError("No multi-State simple-holdout forecasts were found.")
    frame = pd.concat(selected, ignore_index=True)
    frame["FLT_DATE"] = pd.to_datetime(frame["FLT_DATE"], errors="raise")
    frame = frame.loc[
        frame["FLT_DATE"].between(
            pd.Timestamp(test_start),
            pd.Timestamp(test_end),
        )
    ].copy()
    if frame.empty:
        raise ValueError("No forecast rows in the requested test period.")
    return frame.rename(
        columns={
            "FLT_DATE": "date",
            "APT_ICAO": "airport",
            "APT_NAME": "airport_name",
            "AIRPORT_TRAFFIC": "actual",
            "direct_airport_pred": "direct_forecast",
        }
    )


def regression_tables(
    analysis: pd.DataFrame,
    *,
    bootstrap_reps: int,
    random_state: int,
) -> pd.DataFrame:
    rows = []
    for model_index, model_name in enumerate(TREE_MODELS):
        model_data = analysis.loc[analysis["model_name"].eq(model_name)].copy()
        for metric_index, metric in enumerate(ALIGNMENT_METRICS):
            for specification, controls in (
                ("unadjusted", []),
                ("adjusted", list(ADJUSTED_CONTROLS)),
            ):
                result = fit_state_fixed_effects_regression(
                    model_data,
                    outcome="gain_dynamic",
                    alignment=metric,
                    controls=controls,
                    bootstrap_reps=bootstrap_reps,
                    random_state=(
                        random_state
                        + model_index * 1009
                        + metric_index * 97
                        + (1 if specification == "adjusted" else 0)
                    ),
                )
                rows.append(
                    {
                        "model_name": model_name,
                        "specification": specification,
                        "estimator": "State fixed effects",
                        "standard_error": "State clustered",
                        **result,
                    }
                )
    return pd.DataFrame(rows)


def aggregate_model_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name, group in predictions.groupby("model_name", sort=True):
        pair = group[
            ["actual", "direct_forecast", "dynamic_alloc_pred"]
        ].dropna()
        denominator = float(pair["actual"].abs().sum())
        direct_wape = float(
            (pair["actual"] - pair["direct_forecast"]).abs().sum() / denominator
        )
        dynamic_wape = float(
            (pair["actual"] - pair["dynamic_alloc_pred"]).abs().sum()
            / denominator
        )
        rows.append(
            {
                "model_name": model_name,
                "n": int(len(pair)),
                "n_states": int(group["STATE_NAME"].nunique()),
                "n_airports": int(group["airport"].nunique()),
                "direct_wape": direct_wape,
                "dynamic_wape": dynamic_wape,
                "gain_dynamic": direct_wape - dynamic_wape,
            }
        )
    return pd.DataFrame(rows)


def state_model_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (state_name, model_name), group in predictions.groupby(
        ["STATE_NAME", "model_name"],
        sort=True,
    ):
        pair = group[
            ["actual", "direct_forecast", "dynamic_alloc_pred"]
        ].dropna()
        denominator = float(pair["actual"].abs().sum())
        if denominator <= 0:
            continue
        direct_wape = float(
            (pair["actual"] - pair["direct_forecast"]).abs().sum() / denominator
        )
        dynamic_wape = float(
            (pair["actual"] - pair["dynamic_alloc_pred"]).abs().sum()
            / denominator
        )
        rows.append(
            {
                "STATE_NAME": state_name,
                "model_name": model_name,
                "n": int(len(pair)),
                "n_airports": int(group["airport"].nunique()),
                "direct_wape": direct_wape,
                "dynamic_wape": dynamic_wape,
                "gain_dynamic": direct_wape - dynamic_wape,
            }
        )
    return pd.DataFrame(rows)


def alignment_quartiles(analysis: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name, group in analysis.groupby("model_name", sort=True):
        data = group.dropna(
            subset=["pearson_loo_state", "gain_dynamic"]
        ).copy()
        data["alignment_within_state"] = (
            data["pearson_loo_state"]
            - data.groupby("STATE_NAME")["pearson_loo_state"].transform("mean")
        )
        data["alignment_quartile"] = pd.qcut(
            data["alignment_within_state"],
            q=4,
            labels=["Q1", "Q2", "Q3", "Q4"],
            duplicates="drop",
        )
        summary = (
            data.groupby("alignment_quartile", observed=True)
            .agg(
                n_airports=("airport", "size"),
                n_states=("STATE_NAME", "nunique"),
                mean_within_state_alignment=("alignment_within_state", "mean"),
                mean_gain=("gain_dynamic", "mean"),
                median_gain=("gain_dynamic", "median"),
                dynamic_win_rate=("gain_dynamic", lambda values: (values > 0).mean()),
            )
            .reset_index()
        )
        summary.insert(0, "model_name", model_name)
        rows.append(summary)
    return pd.concat(rows, ignore_index=True)


def build_state_cohort_summary(
    cohort: pd.DataFrame,
    forecasts: pd.DataFrame,
    analysis: pd.DataFrame,
) -> pd.DataFrame:
    base = (
        cohort.groupby("STATE_NAME", sort=True)
        .agg(
            state_airports_total=("airport", "nunique"),
            alignment_eligible_airports=("eligible", "sum"),
            mean_coverage=("coverage_rate", "mean"),
            min_coverage=("coverage_rate", "min"),
        )
        .reset_index()
    )
    forecast_counts = (
        forecasts.groupby("STATE_NAME")["airport"]
        .nunique()
        .rename("forecast_airports")
    )
    analysis_counts = (
        analysis.groupby("STATE_NAME")["airport"]
        .nunique()
        .rename("analysis_airports")
    )
    base = base.merge(
        forecast_counts,
        on="STATE_NAME",
        how="left",
    ).merge(
        analysis_counts,
        on="STATE_NAME",
        how="left",
    )
    for column in ("forecast_airports", "analysis_airports"):
        base[column] = base[column].fillna(0).astype(int)
    base["inference_eligible"] = base["analysis_airports"] >= 2
    return base


def plot_within_state_scatter(analysis: pd.DataFrame, output: Path) -> None:
    data = analysis.loc[analysis["model_name"].eq("xgb")].dropna(
        subset=["pearson_loo_state", "gain_dynamic"]
    ).copy()
    data["alignment_within_state"] = (
        data["pearson_loo_state"]
        - data.groupby("STATE_NAME")["pearson_loo_state"].transform("mean")
    )
    data["gain_within_state"] = (
        data["gain_dynamic"]
        - data.groupby("STATE_NAME")["gain_dynamic"].transform("mean")
    )
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.scatter(
        data["alignment_within_state"],
        data["gain_within_state"],
        alpha=0.55,
        s=28,
        color="#4c78a8",
    )
    coefficients = np.polyfit(
        data["alignment_within_state"],
        data["gain_within_state"],
        1,
    )
    grid = np.linspace(
        data["alignment_within_state"].min(),
        data["alignment_within_state"].max(),
        100,
    )
    ax.plot(grid, coefficients[0] * grid + coefficients[1], color="#d62728")
    ax.axhline(0.0, color="black", linewidth=0.9, linestyle="--")
    ax.axvline(0.0, color="black", linewidth=0.7, linestyle=":")
    ax.set_xlabel("Leave-one-out alignment, centered within State")
    ax.set_ylabel("Dynamic gain, centered within State")
    ax.set_title("Multi-State Phase 1: within-State Alignment → Gain (XGBoost)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_state_gains(summary: pd.DataFrame, output: Path) -> None:
    data = summary.loc[summary["model_name"].eq("xgb")].sort_values(
        "gain_dynamic"
    )
    fig, ax = plt.subplots(figsize=(9.0, 7.0))
    colors = np.where(data["gain_dynamic"] > 0, "#59a14f", "#e15759")
    ax.barh(data["STATE_NAME"], data["gain_dynamic"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_xlabel("Direct WAPE − Dynamic WAPE")
    ax.set_ylabel("State")
    ax.set_title("XGBoost dynamic hierarchical gain by State")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_part_whole_sensitivity(alignment: pd.DataFrame, output: Path) -> None:
    data = alignment.loc[alignment["eligible"]].dropna(
        subset=["pearson_full_state", "pearson_loo_state"]
    )
    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    ax.scatter(
        data["pearson_full_state"],
        data["pearson_loo_state"],
        alpha=0.5,
        s=24,
        color="#59a14f",
    )
    lower = float(
        min(data["pearson_full_state"].min(), data["pearson_loo_state"].min())
    )
    ax.plot([lower, 1], [lower, 1], color="black", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Full State correlation")
    ax.set_ylabel("Leave-one-out State correlation")
    ax.set_title("Part–whole correlation sensitivity: 26 States")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def main() -> int:
    args = parse_args()
    args.table_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    traffic = load_traffic(args.traffic_input)
    alignment, cohort = compute_multi_state_alignment_features(
        traffic,
        train_start=args.train_start,
        train_end=args.train_end,
        coverage_threshold=args.coverage_threshold,
        min_observations=args.min_observations,
        min_state_airports=args.min_state_airports,
    )
    alignment_seconds = time.perf_counter() - started
    selected_states = set(cohort["STATE_NAME"].astype(str))

    forecast_started = time.perf_counter()
    forecasts = load_multistate_forecasts(
        args.forecast_input,
        state_names=selected_states,
        test_start=args.test_start,
        test_end=args.test_end,
    )
    gains = compute_forecast_gains(forecasts).rename(
        columns={"airport_name": "forecast_airport_name"}
    )
    forecast_seconds = time.perf_counter() - forecast_started

    eligible = alignment.loc[alignment["eligible"]].rename(
        columns={"airport_name": "alignment_airport_name"}
    )
    analysis = gains.merge(
        eligible,
        on=["STATE_NAME", "airport"],
        how="inner",
        validate="many_to_one",
    )
    if analysis.empty:
        raise ValueError("Alignment and forecast gain join produced no rows.")
    analysis_state_counts = analysis.groupby("STATE_NAME")["airport"].nunique()
    inference_states = set(
        analysis_state_counts.loc[analysis_state_counts >= 2].index
    )
    analysis = analysis.loc[
        analysis["STATE_NAME"].isin(inference_states)
    ].copy()
    state_cohort = build_state_cohort_summary(cohort, forecasts, analysis)

    inference_started = time.perf_counter()
    regressions = regression_tables(
        analysis,
        bootstrap_reps=args.bootstrap_reps,
        random_state=args.random_state,
    )
    quartiles = alignment_quartiles(analysis)
    aggregate = aggregate_model_summary(forecasts)
    by_state = state_model_summary(forecasts)
    inference_seconds = time.perf_counter() - inference_started

    alignment.to_csv(args.table_dir / "alignment_features.csv", index=False)
    cohort.to_csv(args.table_dir / "airport_cohort_summary.csv", index=False)
    state_cohort.to_csv(args.table_dir / "state_cohort_summary.csv", index=False)
    forecasts.to_csv(
        args.table_dir / "multistate_forecast_predictions.csv",
        index=False,
    )
    gains.to_csv(args.table_dir / "forecast_gain_by_airport.csv", index=False)
    analysis.to_csv(
        args.table_dir / "alignment_gain_analysis_panel.csv",
        index=False,
    )
    regressions.to_csv(args.table_dir / "regression_results.csv", index=False)
    quartiles.to_csv(args.table_dir / "quartile_summary.csv", index=False)
    aggregate.to_csv(args.table_dir / "aggregate_model_summary.csv", index=False)
    by_state.to_csv(args.table_dir / "state_model_summary.csv", index=False)

    plot_within_state_scatter(
        analysis,
        args.figure_dir / "within_state_alignment_gain_scatter_xgb.png",
    )
    plot_state_gains(
        by_state,
        args.figure_dir / "state_dynamic_gain_xgb.png",
    )
    plot_part_whole_sensitivity(
        alignment,
        args.figure_dir / "leave_one_out_sensitivity.png",
    )

    primary = regressions.loc[
        regressions["model_name"].eq("xgb")
        & regressions["specification"].eq("adjusted")
        & regressions["alignment_metric"].eq("pearson_loo_state")
    ].iloc[0]
    expected_days = (
        pd.Timestamp(args.train_end) - pd.Timestamp(args.train_start)
    ).days + 1
    state_total_check = (
        cohort.groupby("STATE_NAME")
        .agg(
            recorded=("airport", "nunique"),
            declared=("state_airport_count", "first"),
        )
    )
    checks = {
        "selected_26_multi_airport_states": int(cohort["STATE_NAME"].nunique())
        == 26,
        "selected_317_airports": int(cohort["airport"].nunique()) == 317,
        "state_totals_use_all_airports": bool(
            (state_total_check["recorded"] == state_total_check["declared"]).all()
        ),
        "alignment_is_train_only": pd.Timestamp(args.train_end)
        < pd.Timestamp(args.test_start),
        "coverage_expected_days_match": bool(
            (cohort["expected_days"] == expected_days).all()
        ),
        "at_least_20_inference_states": int(
            state_cohort["inference_eligible"].sum()
        )
        >= 20,
        "gain_pairs_are_nonempty": bool(
            (
                gains[["n_static_pair", "n_dynamic_pair", "n_oracle_pair"]]
                > 0
            ).all().all()
        ),
        "analysis_models_present": set(TREE_MODELS).issubset(
            set(analysis["model_name"])
        ),
        "state_clustered_regressions_finite": bool(
            np.isfinite(regressions["alignment_beta_standardized"]).all()
        ),
        "state_bootstrap_complete": bool(
            (
                regressions["bootstrap_reps_valid"]
                == regressions["bootstrap_reps_requested"]
            ).all()
        ),
        "research_output_uses_state_term": not any(
            "country" in column.lower()
            for frame in (
                alignment,
                cohort,
                gains,
                analysis,
                regressions,
                state_cohort,
            )
            for column in frame.columns
        ),
    }
    completed = time.perf_counter()
    validation = {
        "experiment": "phase1_alignment_gain_multistate",
        "train_period": [args.train_start, args.train_end],
        "test_period": [args.test_start, args.test_end],
        "coverage_threshold": args.coverage_threshold,
        "selected_states": int(cohort["STATE_NAME"].nunique()),
        "selected_airports": int(cohort["airport"].nunique()),
        "eligible_airports": int(cohort["eligible"].sum()),
        "forecast_states": int(forecasts["STATE_NAME"].nunique()),
        "forecast_airports": int(forecasts["airport"].nunique()),
        "inference_states": int(analysis["STATE_NAME"].nunique()),
        "analysis_airports": int(analysis["airport"].nunique()),
        "analysis_rows": int(len(analysis)),
        "bootstrap_reps": args.bootstrap_reps,
        "timing_seconds": {
            "alignment": alignment_seconds,
            "forecast_extract_and_gain": forecast_seconds,
            "inference": inference_seconds,
            "total": completed - started,
        },
        "primary_result": {
            key: json_default(value)
            if isinstance(value, (Path, np.generic))
            else value
            for key, value in primary.to_dict().items()
        },
        "checks": checks,
        "test_passed": all(checks.values()),
        "inference_scope": (
            "Within-State association with State fixed effects, "
            "State-clustered standard errors, and State bootstrap."
        ),
    }
    with (args.table_dir / "validation_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(validation, file, indent=2, ensure_ascii=False, default=json_default)
        file.write("\n")
    with (args.table_dir / "run_config.json").open("w", encoding="utf-8") as file:
        json.dump(vars(args), file, indent=2, ensure_ascii=False, default=json_default)
        file.write("\n")

    print(json.dumps(validation, indent=2, ensure_ascii=False, default=json_default))
    print("\nAggregate model summary:")
    print(aggregate.to_string(index=False))
    print(f"\nOutputs: {args.table_dir}")
    return 0 if validation["test_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
