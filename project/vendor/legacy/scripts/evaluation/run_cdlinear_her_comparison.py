#!/usr/bin/env python3
"""Compare DLinear and CDLinear HER from saved out-of-sample forecasts.

The script does not retrain either model.  It reads the matched prediction
artifacts, rebuilds errors as ``actual - forecast``, freezes a common airport
cohort, and estimates airport-level BER/HER/IER with blocked cross-fitting.
The primary comparison uses the mean forecast across seeds; seed-level results
are retained as a robustness check.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/eurocontrol-matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.error_decomposition import (  # noqa: E402
    assign_blocked_origin_folds,
    build_airport_type_features,
    build_leave_one_out_error_panel,
    compute_her_metrics,
    select_non_overlapping_origins,
)


DEFAULT_EXPERIMENT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "forecasting"
    / "CDLinear_airport_all_horizons"
    / "L364_T28"
)
DEFAULT_TRAFFIC = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "traffic"
    / "eurocontrol_ecac4"
    / "daily_airport_traffic_ecac4.csv"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "tables" / "cdlinear_her_comparison" / "L364_T28"
)
MODELS = ("dlinear", "cdlinear")
KEY = ["origin_date", "target_date", "lead", "airport"]
HORIZON_ORDER = ["H1_1-7", "H2_8-14", "H3_15-21", "H4_22-28"]
EPSILON = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    parser.add_argument("--traffic-input", type=Path, default=DEFAULT_TRAFFIC)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2021, 2022, 2023])
    parser.add_argument("--train-start", default="2016-01-01")
    parser.add_argument("--train-end", default="2022-12-31")
    parser.add_argument("--minimum-origin-gap-days", type=int, default=28)
    parser.add_argument("--crossfit-folds", type=int, default=5)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=20260819)
    parser.add_argument("--no-save-error-panel", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def load_traffic(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        usecols=["FLT_DATE", "APT_ICAO", "country_standard", "FLT_TOT_1"],
        parse_dates=["FLT_DATE"],
        low_memory=False,
    )
    return frame.rename(
        columns={
            "FLT_DATE": "date",
            "APT_ICAO": "airport",
            "country_standard": "STATE_NAME",
            "FLT_TOT_1": "traffic",
        }
    )


def prediction_path(experiment_dir: Path, model: str, seed: int) -> Path:
    return experiment_dir / model / f"seed_{seed}" / "test_predictions.csv"


def discover_selected_origins(
    experiment_dir: Path,
    seed: int,
    *,
    minimum_gap_days: int,
) -> tuple[pd.DatetimeIndex, int]:
    path = prediction_path(experiment_dir, MODELS[0], seed)
    origins = pd.read_csv(path, usecols=["origin_date"], parse_dates=["origin_date"])[
        "origin_date"
    ].drop_duplicates()
    selected = select_non_overlapping_origins(
        origins, minimum_gap_days=minimum_gap_days
    )
    return selected, int(origins.nunique())


def read_prediction_run(
    path: Path,
    *,
    expected_model: str,
    expected_seed: int,
    selected_origins: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, dict[str, object]]:
    required = ["model", "seed", *KEY, "actual", "forecast", "error"]
    frame = pd.read_csv(
        path,
        usecols=required,
        parse_dates=["origin_date", "target_date"],
        low_memory=False,
    )
    source_rows = len(frame)
    if set(frame["model"].astype(str).str.lower()) != {expected_model}:
        raise ValueError(f"Unexpected model label in {path}.")
    if set(pd.to_numeric(frame["seed"], errors="raise").astype(int)) != {
        expected_seed
    }:
        raise ValueError(f"Unexpected seed label in {path}.")
    if frame.duplicated(KEY).any():
        raise ValueError(f"Duplicate prediction keys in {path}.")
    source_error = pd.to_numeric(frame["error"], errors="raise").to_numpy(float)
    expected_error = (
        pd.to_numeric(frame["forecast"], errors="raise").to_numpy(float)
        - pd.to_numeric(frame["actual"], errors="raise").to_numpy(float)
    )
    sign_error_max_abs = float(np.max(np.abs(source_error - expected_error)))
    if sign_error_max_abs > 1e-6:
        raise ValueError(f"Saved error does not equal forecast - actual in {path}.")

    frame = frame.loc[frame["origin_date"].isin(selected_origins)].copy()
    if frame.empty:
        raise ValueError(f"No selected origins found in {path}.")
    frame = frame[KEY + ["actual", "forecast"]].rename(
        columns={"forecast": "direct_forecast"}
    )
    frame = frame.sort_values(KEY).reset_index(drop=True)
    audit = {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "model": expected_model,
        "seed": expected_seed,
        "source_rows": source_rows,
        "selected_rows": int(len(frame)),
        "selected_origins": int(frame["origin_date"].nunique()),
        "airports": int(frame["airport"].nunique()),
        "minimum_lead": int(frame["lead"].min()),
        "maximum_lead": int(frame["lead"].max()),
        "source_error_matches_forecast_minus_actual_max_abs": sign_error_max_abs,
    }
    return frame, audit


def load_estimators(
    experiment_dir: Path,
    seeds: list[int],
    selected_origins: pd.DatetimeIndex,
) -> tuple[list[pd.DataFrame], list[dict[str, object]], float]:
    estimators: list[pd.DataFrame] = []
    audits: list[dict[str, object]] = []
    reference_keys: pd.DataFrame | None = None
    reference_actual: np.ndarray | None = None
    max_actual_gap = 0.0

    for model in MODELS:
        seed_parts = []
        for seed in seeds:
            frame, audit = read_prediction_run(
                prediction_path(experiment_dir, model, seed),
                expected_model=model,
                expected_seed=seed,
                selected_origins=selected_origins,
            )
            if reference_keys is None:
                reference_keys = frame[KEY].copy()
                reference_actual = frame["actual"].to_numpy(float)
            elif not frame[KEY].equals(reference_keys):
                raise ValueError("Prediction keys differ across models or seeds.")
            assert reference_actual is not None
            actual_gap = float(
                np.max(np.abs(frame["actual"].to_numpy(float) - reference_actual))
            )
            max_actual_gap = max(max_actual_gap, actual_gap)
            if actual_gap > 1e-3:
                raise ValueError("Actual values differ across models or seeds.")

            tagged = frame.assign(model=model, seed_or_ensemble=f"seed_{seed}")
            estimators.append(tagged)
            seed_parts.append(frame.assign(source_seed=seed))
            audits.append(audit)

        ensemble = (
            pd.concat(seed_parts, ignore_index=True)
            .groupby(KEY, as_index=False)
            .agg(
                actual=("actual", "mean"),
                direct_forecast=("direct_forecast", "mean"),
                seed_count=("source_seed", "nunique"),
            )
            .sort_values(KEY)
            .reset_index(drop=True)
        )
        if not ensemble["seed_count"].eq(len(seeds)).all():
            raise ValueError(f"Incomplete seed ensemble for {model}.")
        estimators.append(
            ensemble.drop(columns="seed_count").assign(
                model=model, seed_or_ensemble="ensemble"
            )
        )
    return estimators, audits, max_actual_gap


def build_error_panels(
    estimators: list[pd.DataFrame],
    airport_types: pd.DataFrame,
    folds: pd.DataFrame,
) -> pd.DataFrame:
    parts = []
    for estimator in estimators:
        seed_or_ensemble = str(estimator["seed_or_ensemble"].iloc[0])
        panel = build_leave_one_out_error_panel(
            estimator.drop(columns="seed_or_ensemble"), airport_types
        )
        panel["seed_or_ensemble"] = seed_or_ensemble
        panel = panel.merge(
            folds, on="origin_date", how="left", validate="many_to_one"
        )
        if panel["origin_fold"].isna().any():
            raise ValueError("Some error rows have no cross-fitting fold.")
        parts.append(panel)
    return pd.concat(parts, ignore_index=True)


def add_error_energy(metrics: dict[str, float | int]) -> dict[str, float]:
    """Convert decomposition SSEs into comparable per-observation energies."""

    n_ols = int(metrics["n_error_rows"])
    n_cv = int(metrics["n_crossfit_rows"])
    result: dict[str, float] = {}
    for suffix, row_count, zero_key, intercept_key, hierarchy_key in [
        (
            "ols",
            n_ols,
            "ols_zero_sse",
            "ols_intercept_sse",
            "ols_hierarchy_sse",
        ),
        (
            "cv",
            n_cv,
            "crossfit_zero_sse",
            "crossfit_intercept_sse",
            "crossfit_hierarchy_sse",
        ),
    ]:
        if row_count <= 0:
            for name in ["total", "bias", "hierarchy", "idiosyncratic"]:
                result[f"{name}_error_energy_{suffix}"] = float("nan")
            continue
        zero = float(metrics[zero_key])
        intercept = float(metrics[intercept_key])
        hierarchy = float(metrics[hierarchy_key])
        result[f"total_error_energy_{suffix}"] = zero / row_count
        result[f"bias_error_energy_{suffix}"] = (zero - intercept) / row_count
        result[f"hierarchy_error_energy_{suffix}"] = (
            intercept - hierarchy
        ) / row_count
        result[f"idiosyncratic_error_energy_{suffix}"] = hierarchy / row_count
    return result


def compute_airport_her(error_panel: pd.DataFrame) -> pd.DataFrame:
    metadata_columns = [
        "STATE_NAME",
        "airport_size_type",
        "state_position_type",
        "state_composition_type",
        "state_airport_count_forecast",
        "train_traffic_share",
        "train_state_share",
    ]
    rows: list[dict[str, object]] = []
    for (model, estimator, airport), group in error_panel.groupby(
        ["model", "seed_or_ensemble", "airport"], sort=True
    ):
        scopes = [("overall", "H0_1-28", group)]
        scopes.extend(
            ("horizon", band, band_group)
            for band, band_group in group.groupby("horizon_band", sort=True)
        )
        metadata = {column: group[column].iloc[0] for column in metadata_columns}
        for scope, horizon_band, cell in scopes:
            metrics = compute_her_metrics(cell)
            rows.append(
                {
                    "model": model,
                    "seed_or_ensemble": estimator,
                    "airport": airport,
                    "scope": scope,
                    "horizon_band": horizon_band,
                    **metadata,
                    **metrics,
                    **add_error_energy(metrics),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["seed_or_ensemble", "scope", "horizon_band", "airport", "model"]
    ).reset_index(drop=True)


PAIR_METRICS = [
    "ber_total_cv",
    "her_total_cv",
    "ier_total_cv",
    "delta_r2_cv",
    "ber_total_ols",
    "her_total_ols",
    "ier_total_ols",
    "delta_r2_ols",
    "total_error_energy_cv",
    "bias_error_energy_cv",
    "hierarchy_error_energy_cv",
    "idiosyncratic_error_energy_cv",
    "total_error_energy_ols",
    "bias_error_energy_ols",
    "hierarchy_error_energy_ols",
    "idiosyncratic_error_energy_ols",
]


def safe_reduction(before: pd.Series, after: pd.Series) -> pd.Series:
    denominator = before.where(before.abs().gt(EPSILON))
    return (before - after) / denominator


def build_paired_comparison(her_table: pd.DataFrame) -> pd.DataFrame:
    keys = ["seed_or_ensemble", "airport", "scope", "horizon_band"]
    metadata = [
        "STATE_NAME",
        "airport_size_type",
        "state_position_type",
        "state_composition_type",
        "state_airport_count_forecast",
    ]
    dlinear = her_table.loc[
        her_table["model"].eq("dlinear"), keys + metadata + PAIR_METRICS
    ].copy()
    cdlinear = her_table.loc[
        her_table["model"].eq("cdlinear"), keys + PAIR_METRICS
    ].copy()
    dlinear = dlinear.rename(columns={name: f"dlinear_{name}" for name in PAIR_METRICS})
    cdlinear = cdlinear.rename(
        columns={name: f"cdlinear_{name}" for name in PAIR_METRICS}
    )
    paired = dlinear.merge(cdlinear, on=keys, how="outer", validate="one_to_one")
    if paired.filter(regex=r"^(dlinear|cdlinear)_").isna().any().any():
        raise ValueError("DLinear/CDLinear HER cells are not completely paired.")

    for metric in PAIR_METRICS:
        paired[f"delta_{metric}"] = (
            paired[f"cdlinear_{metric}"] - paired[f"dlinear_{metric}"]
        )
    paired["total_error_reduction_fraction_cv"] = safe_reduction(
        paired["dlinear_total_error_energy_cv"],
        paired["cdlinear_total_error_energy_cv"],
    )
    paired["idiosyncratic_error_reduction_fraction_cv"] = safe_reduction(
        paired["dlinear_idiosyncratic_error_energy_cv"],
        paired["cdlinear_idiosyncratic_error_energy_cv"],
    )
    her_delta = paired["delta_her_total_cv"]
    paired["her_direction"] = np.select(
        [her_delta.gt(0.0), her_delta.lt(0.0)],
        ["increased", "decreased"],
        default="unchanged",
    )
    return paired.sort_values(keys).reset_index(drop=True)


def summarize_models(her_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_columns = ["model", "seed_or_ensemble", "scope", "horizon_band"]
    for keys, group in her_table.groupby(group_columns, sort=True):
        cv_zero = float(group["crossfit_zero_sse"].sum())
        cv_intercept = float(group["crossfit_intercept_sse"].sum())
        cv_hierarchy = float(group["crossfit_hierarchy_sse"].sum())
        rows.append(
            {
                **dict(zip(group_columns, keys, strict=True)),
                "airports": int(group["airport"].nunique()),
                "states": int(group["STATE_NAME"].nunique()),
                "mean_her_total_cv": float(group["her_total_cv"].mean()),
                "median_her_total_cv": float(group["her_total_cv"].median()),
                "q25_her_total_cv": float(group["her_total_cv"].quantile(0.25)),
                "q75_her_total_cv": float(group["her_total_cv"].quantile(0.75)),
                "fraction_her_positive": float(group["her_total_cv"].gt(0).mean()),
                "pooled_her_total_cv": (
                    (cv_intercept - cv_hierarchy) / cv_zero
                    if cv_zero > EPSILON
                    else float("nan")
                ),
                "mean_total_error_energy_cv": float(
                    group["total_error_energy_cv"].mean()
                ),
                "mean_hierarchy_error_energy_cv": float(
                    group["hierarchy_error_energy_cv"].mean()
                ),
                "mean_idiosyncratic_error_energy_cv": float(
                    group["idiosyncratic_error_energy_cv"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_changes(paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_columns = ["seed_or_ensemble", "scope", "horizon_band"]
    for keys, group in paired.groupby(group_columns, sort=True):
        delta = group["delta_her_total_cv"]
        rows.append(
            {
                **dict(zip(group_columns, keys, strict=True)),
                "airports": int(group["airport"].nunique()),
                "states": int(group["STATE_NAME"].nunique()),
                "mean_delta_her_total_cv": float(delta.mean()),
                "median_delta_her_total_cv": float(delta.median()),
                "q25_delta_her_total_cv": float(delta.quantile(0.25)),
                "q75_delta_her_total_cv": float(delta.quantile(0.75)),
                "fraction_her_increased": float(delta.gt(0).mean()),
                "fraction_her_decreased": float(delta.lt(0).mean()),
                "mean_total_error_reduction_fraction_cv": float(
                    group["total_error_reduction_fraction_cv"].mean()
                ),
                "mean_idiosyncratic_error_reduction_fraction_cv": float(
                    group["idiosyncratic_error_reduction_fraction_cv"].mean()
                ),
                "mean_delta_hierarchy_error_energy_cv": float(
                    group["delta_hierarchy_error_energy_cv"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def state_cluster_bootstrap(
    paired: pd.DataFrame,
    *,
    bootstrap_reps: int,
    random_state: int,
) -> pd.DataFrame:
    primary = paired.loc[paired["seed_or_ensemble"].eq("ensemble")].copy()
    rng = np.random.default_rng(random_state)
    rows = []
    for (scope, band), group in primary.groupby(
        ["scope", "horizon_band"], sort=True
    ):
        blocks = {
            state: values["delta_her_total_cv"].dropna().to_numpy(float)
            for state, values in group.groupby("STATE_NAME", sort=True)
        }
        states = np.asarray(list(blocks), dtype=object)
        boot_mean = []
        boot_median = []
        for _ in range(bootstrap_reps):
            sampled_states = rng.choice(states, size=len(states), replace=True)
            sample = np.concatenate([blocks[state] for state in sampled_states])
            boot_mean.append(float(np.mean(sample)))
            boot_median.append(float(np.median(sample)))
        for statistic, estimate, samples in [
            ("mean", float(group["delta_her_total_cv"].mean()), boot_mean),
            ("median", float(group["delta_her_total_cv"].median()), boot_median),
        ]:
            low, high = np.quantile(samples, [0.025, 0.975])
            rows.append(
                {
                    "seed_or_ensemble": "ensemble",
                    "scope": scope,
                    "horizon_band": band,
                    "statistic": statistic,
                    "estimate_delta_her_total_cv": estimate,
                    "ci_2_5": float(low),
                    "ci_97_5": float(high),
                    "airports": int(group["airport"].nunique()),
                    "states": int(len(states)),
                    "bootstrap_reps": bootstrap_reps,
                }
            )
    return pd.DataFrame(rows)


def save_plots(paired: pd.DataFrame, model_summary: pd.DataFrame, output_dir: Path) -> None:
    primary = paired.loc[
        paired["seed_or_ensemble"].eq("ensemble")
        & paired["scope"].eq("overall")
    ]
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.scatter(
        primary["dlinear_her_total_cv"],
        primary["cdlinear_her_total_cv"],
        alpha=0.75,
        edgecolor="white",
        linewidth=0.4,
    )
    bounds = [
        float(
            min(
                primary["dlinear_her_total_cv"].min(),
                primary["cdlinear_her_total_cv"].min(),
            )
        ),
        float(
            max(
                primary["dlinear_her_total_cv"].max(),
                primary["cdlinear_her_total_cv"].max(),
            )
        ),
    ]
    ax.plot(bounds, bounds, linestyle="--", color="black", linewidth=1)
    ax.set_xlabel("DLinear HER-total-CV")
    ax.set_ylabel("CDLinear HER-total-CV")
    ax.set_title("Airport-level HER before and after CDLinear")
    fig.tight_layout()
    fig.savefig(output_dir / "dlinear_vs_cdlinear_her_scatter.png", dpi=180)
    plt.close(fig)

    horizon = paired.loc[
        paired["seed_or_ensemble"].eq("ensemble")
        & paired["scope"].eq("horizon")
    ]
    means = horizon.groupby("horizon_band")["delta_her_total_cv"].mean().reindex(
        HORIZON_ORDER
    )
    medians = horizon.groupby("horizon_band")["delta_her_total_cv"].median().reindex(
        HORIZON_ORDER
    )
    x = np.arange(len(HORIZON_ORDER))
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(x, means, marker="o", label="Mean airport delta")
    ax.plot(x, medians, marker="s", label="Median airport delta")
    ax.axhline(0.0, color="black", linewidth=1, linestyle="--")
    ax.set_xticks(x, ["1-7", "8-14", "15-21", "22-28"])
    ax.set_xlabel("Forecast lead (days)")
    ax.set_ylabel("CDLinear HER - DLinear HER")
    ax.set_title("HER change by forecast horizon")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "her_change_by_horizon.png", dpi=180)
    plt.close(fig)

    energy = model_summary.loc[
        model_summary["seed_or_ensemble"].eq("ensemble")
        & model_summary["scope"].eq("overall")
    ].set_index("model")
    columns = [
        "mean_total_error_energy_cv",
        "mean_hierarchy_error_energy_cv",
        "mean_idiosyncratic_error_energy_cv",
    ]
    labels = ["Total", "Hierarchy-explainable", "Idiosyncratic"]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.bar(x - width / 2, energy.loc["dlinear", columns], width, label="DLinear")
    ax.bar(x + width / 2, energy.loc["cdlinear", columns], width, label="CDLinear")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Cross-fitted error energy per observation")
    ax.set_title("Error decomposition energy before and after CDLinear")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "error_energy_comparison.png", dpi=180)
    plt.close(fig)


def json_ready(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def main() -> int:
    args = parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be unique.")
    if args.bootstrap_reps < 1:
        raise ValueError("bootstrap-reps must be positive.")

    selected_origins, source_origin_count = discover_selected_origins(
        args.experiment_dir,
        args.seeds[0],
        minimum_gap_days=args.minimum_origin_gap_days,
    )
    estimators, source_audits, max_actual_gap = load_estimators(
        args.experiment_dir, args.seeds, selected_origins
    )
    forecast_airports = sorted(estimators[0]["airport"].astype(str).unique())
    airport_types, type_audit = build_airport_type_features(
        load_traffic(args.traffic_input),
        forecast_airports=forecast_airports,
        train_start=args.train_start,
        train_end=args.train_end,
    )
    folds = assign_blocked_origin_folds(
        selected_origins, n_folds=args.crossfit_folds
    )
    error_panel = build_error_panels(estimators, airport_types, folds)
    her_table = compute_airport_her(error_panel)
    paired = build_paired_comparison(her_table)
    model_summary = summarize_models(her_table)
    change_summary = summarize_changes(paired)
    bootstrap = state_cluster_bootstrap(
        paired,
        bootstrap_reps=args.bootstrap_reps,
        random_state=args.random_state,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    airport_types.to_csv(args.output_dir / "airport_type_features.csv", index=False)
    folds.to_csv(args.output_dir / "crossfit_origin_folds.csv", index=False)
    her_table.to_csv(args.output_dir / "airport_her_by_model.csv", index=False)
    paired.to_csv(args.output_dir / "airport_her_change.csv", index=False)
    model_summary.to_csv(args.output_dir / "model_her_summary.csv", index=False)
    change_summary.to_csv(args.output_dir / "her_change_summary.csv", index=False)
    bootstrap.to_csv(
        args.output_dir / "her_change_state_bootstrap.csv", index=False
    )
    if not args.no_save_error_panel:
        error_panel.to_csv(
            args.output_dir / "error_panel.csv.gz", index=False, compression="gzip"
        )
    if not args.no_plots:
        save_plots(paired, model_summary, args.output_dir)

    ols_sum_error = float(
        np.nanmax(
            np.abs(
                her_table["ber_total_ols"]
                + her_table["her_total_ols"]
                + her_table["ier_total_ols"]
                - 1.0
            )
        )
    )
    cv_sum_error = float(
        np.nanmax(
            np.abs(
                her_table["ber_total_cv"]
                + her_table["her_total_cv"]
                + her_table["ier_total_cv"]
                - 1.0
            )
        )
    )
    primary = change_summary.loc[
        change_summary["seed_or_ensemble"].eq("ensemble")
        & change_summary["scope"].eq("overall")
    ].iloc[0]
    direction = (
        "increased"
        if primary["median_delta_her_total_cv"] > 0
        else "decreased"
        if primary["median_delta_her_total_cv"] < 0
        else "unchanged"
    )
    validation = {
        "source_origin_count": source_origin_count,
        "selected_non_overlapping_origins": int(len(selected_origins)),
        "selected_origin_minimum_gap_days": int(
            np.min(np.diff(selected_origins.to_numpy())).astype("timedelta64[D]").astype(int)
        ),
        "models": list(MODELS),
        "seeds": args.seeds,
        "forecast_airports": len(forecast_airports),
        "her_eligible_airports": int(
            airport_types.loc[airport_types["her_eligible"], "airport"].nunique()
        ),
        "her_eligible_states": int(
            airport_types.loc[
                airport_types["her_eligible"], "STATE_NAME"
            ].nunique()
        ),
        "actual_across_models_and_seeds_max_abs_gap": max_actual_gap,
        "paired_cells": int(len(paired)),
        "ber_her_ier_ols_sum_to_one_max_abs_error": ols_sum_error,
        "ber_her_ier_cv_sum_to_one_max_abs_error": cv_sum_error,
        "primary_median_delta_her_total_cv": float(
            primary["median_delta_her_total_cv"]
        ),
        "primary_her_direction": direction,
        "all_checks_passed": bool(
            max_actual_gap <= 1e-3
            and ols_sum_error <= 1e-8
            and cv_sum_error <= 1e-8
        ),
    }
    run_config = {
        "experiment_dir": args.experiment_dir,
        "traffic_input": args.traffic_input,
        "output_dir": args.output_dir,
        "models": MODELS,
        "seeds": args.seeds,
        "primary_estimator": "mean forecast across seeds",
        "error_sign": "actual_minus_forecast",
        "parent_error": "leave_one_out_state_sibling_error_sum",
        "train_start": args.train_start,
        "train_end": args.train_end,
        "minimum_origin_gap_days": args.minimum_origin_gap_days,
        "crossfit_folds": args.crossfit_folds,
        "bootstrap_reps": args.bootstrap_reps,
        "random_state": args.random_state,
        "source_files": source_audits,
        "airport_type_audit": type_audit,
    }
    (args.output_dir / "validation_summary.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2, default=json_ready) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2, default=json_ready) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(validation, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
