#!/usr/bin/env python3
"""Run the Recent-stable HER pilot from saved direct forecast predictions."""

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
from scipy.stats import chi2_contingency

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

DEFAULT_TRAFFIC = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "traffic"
    / "eurocontrol_ecac4"
    / "daily_airport_traffic_ecac4.csv"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "tables" / "hierarchy_explainable_error_pilot"
)
DEFAULT_FIGURE_DIR = (
    PROJECT_ROOT / "outputs" / "figures" / "hierarchy_explainable_error_pilot"
)
MODEL_DIRECTORIES = {
    "dlinear": (
        PROJECT_ROOT / "outputs" / "forecasting" / "LTSF_Linear_final" / "dlinear"
    ),
    "timemixer": (
        PROJECT_ROOT / "outputs" / "forecasting" / "timemixer_test" / "timemixer"
    ),
    "olinear": (
        PROJECT_ROOT / "outputs" / "forecasting" / "OLinear_fixed" / "olinear"
    ),
}
SEEDS = (2021, 2022, 2023)
TYPE_COLUMNS = {
    "airport_size_type": ["Minor", "Secondary", "Major"],
    "state_position_type": ["Peripheral", "Shared", "Dominant"],
    "state_composition_type": ["2-3 airport", "4+ multi-airport"],
}
TYPE_CONTRASTS = {
    "airport_size_type": [
        ("Major", "Minor"),
        ("Secondary", "Minor"),
    ],
    "state_position_type": [
        ("Dominant", "Peripheral"),
        ("Shared", "Peripheral"),
    ],
    "state_composition_type": [
        ("4+ multi-airport", "2-3 airport"),
    ],
}
HORIZON_ORDER = ["H1_1-7", "H2_8-14", "H3_15-21", "H4_22-28"]
PARENT_ERROR_COLUMNS = {
    "leave-one-out": "leave_one_out_state_error",
    "including-self": "state_error_including_self",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traffic-input", type=Path, default=DEFAULT_TRAFFIC)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--train-start", default="2016-01-01")
    parser.add_argument("--train-end", default="2020-12-31")
    parser.add_argument("--minimum-origin-gap-days", type=int, default=28)
    parser.add_argument("--crossfit-folds", type=int, default=5)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=20260729)
    parser.add_argument(
        "--parent-error-scope",
        choices=tuple(PARENT_ERROR_COLUMNS),
        default="leave-one-out",
        help=(
            "State error used as the hierarchy predictor. The default excludes "
            "the target airport; including-self is a mechanically endogenous "
            "sensitivity analysis."
        ),
    )
    return parser.parse_args()


def load_traffic(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        usecols=[
            "FLT_DATE",
            "APT_ICAO",
            "APT_NAME",
            "country_standard",
            "FLT_TOT_1",
        ],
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


def load_seed_ensemble(
    model_name: str,
    model_directory: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    key = ["origin_date", "target_date", "lead", "airport"]
    parts = []
    sign_errors = []
    row_counts = []
    for seed in SEEDS:
        path = model_directory / f"seed_{seed}" / "test_predictions.csv"
        frame = pd.read_csv(
            path,
            usecols=[
                "model",
                "seed",
                *key,
                "actual",
                "forecast",
                "error",
            ],
            parse_dates=["origin_date", "target_date"],
            low_memory=False,
        )
        if frame.duplicated(key).any():
            raise ValueError(f"Duplicate prediction keys in {path}.")
        sign_errors.append(
            float(
                np.nanmax(
                    np.abs(
                        frame["error"].to_numpy(dtype=float)
                        - (
                            frame["forecast"].to_numpy(dtype=float)
                            - frame["actual"].to_numpy(dtype=float)
                        )
                    )
                )
            )
        )
        row_counts.append(len(frame))
        parts.append(
            frame[key + ["actual", "forecast"]].assign(
                source_seed=seed,
            )
        )
    stacked = pd.concat(parts, ignore_index=True)
    actual_range = stacked.groupby(key)["actual"].agg(
        lambda values: float(values.max() - values.min())
    )
    max_actual_range = float(actual_range.max())
    if max_actual_range > 1e-3:
        raise ValueError(f"Actual values differ across seeds for {model_name}.")
    ensemble = (
        stacked.groupby(key, as_index=False)
        .agg(
            actual=("actual", "mean"),
            direct_forecast=("forecast", "mean"),
            seed_count=("source_seed", "nunique"),
        )
    )
    if not (ensemble["seed_count"] == len(SEEDS)).all():
        raise ValueError(f"Incomplete seed ensemble for {model_name}.")
    ensemble["model"] = model_name
    audit = {
        "model": model_name,
        "source_seed_rows": row_counts,
        "ensemble_rows": int(len(ensemble)),
        "airports": int(ensemble["airport"].nunique()),
        "origins": int(ensemble["origin_date"].nunique()),
        "minimum_lead": int(ensemble["lead"].min()),
        "maximum_lead": int(ensemble["lead"].max()),
        "source_error_matches_forecast_minus_actual_max_abs": max(sign_errors),
        "actual_across_seed_max_range": max_actual_range,
    }
    return ensemble, audit


def compute_airport_her_table(
    error_panel: pd.DataFrame,
    *,
    parent_error_column: str = "leave_one_out_state_error",
    parent_error_scope: str = "leave-one-out",
) -> pd.DataFrame:
    metadata_columns = [
        "STATE_NAME",
        "airport_size_type",
        "state_position_type",
        "state_composition_type",
        "train_traffic_share",
        "train_state_share",
        "state_airport_count_train_all",
        "state_airport_count_forecast",
    ]
    rows = []
    for (model, airport), group in error_panel.groupby(
        ["model", "airport"],
        sort=True,
    ):
        metadata = {
            column: group[column].iloc[0]
            for column in metadata_columns
        }
        rows.append(
            {
                "model": model,
                "airport": airport,
                "scope": "overall",
                "horizon_band": "H0_1-28",
                "regime": "Recent stable",
                "parent_error_scope": parent_error_scope,
                **metadata,
                **compute_her_metrics(
                    group,
                    parent_error_column=parent_error_column,
                ),
            }
        )
        for horizon_band, horizon_group in group.groupby(
            "horizon_band",
            sort=True,
        ):
            rows.append(
                {
                    "model": model,
                    "airport": airport,
                    "scope": "horizon",
                    "horizon_band": horizon_band,
                    "regime": "Recent stable",
                    "parent_error_scope": parent_error_scope,
                    **metadata,
                    **compute_her_metrics(
                        horizon_group,
                        parent_error_column=parent_error_column,
                    ),
                }
            )
    return pd.DataFrame(rows)


def state_bootstrap_group_estimate(
    frame: pd.DataFrame,
    *,
    value_column: str,
    statistic: str,
    bootstrap_reps: int,
    random_state: int,
) -> tuple[float, float, int]:
    states = frame["STATE_NAME"].dropna().unique()
    if len(states) < 2 or frame.empty:
        return float("nan"), float("nan"), 0
    blocks = {
        state: frame.loc[frame["STATE_NAME"].eq(state), value_column]
        .dropna()
        .to_numpy(dtype=float)
        for state in states
    }
    rng = np.random.default_rng(random_state)
    values = []
    for _ in range(bootstrap_reps):
        sampled = rng.choice(states, size=len(states), replace=True)
        sample = np.concatenate([blocks[state] for state in sampled])
        if len(sample) == 0:
            continue
        if statistic == "mean":
            values.append(float(np.mean(sample)))
        elif statistic == "median":
            values.append(float(np.median(sample)))
        else:
            raise ValueError(f"Unknown statistic: {statistic}")
    if not values:
        return float("nan"), float("nan"), 0
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high), len(values)


def summarize_types(
    her_table: pd.DataFrame,
    *,
    bootstrap_reps: int,
    random_state: int,
) -> pd.DataFrame:
    rows = []
    for (model, scope, horizon_band), cell in her_table.groupby(
        ["model", "scope", "horizon_band"],
        sort=True,
    ):
        for type_index, (type_column, categories) in enumerate(
            TYPE_COLUMNS.items()
        ):
            for category_index, category in enumerate(categories):
                group = cell.loc[cell[type_column].eq(category)].dropna(
                    subset=["her_total_cv"]
                )
                if group.empty:
                    continue
                median_low, median_high, valid = state_bootstrap_group_estimate(
                    group,
                    value_column="her_total_cv",
                    statistic="median",
                    bootstrap_reps=bootstrap_reps,
                    random_state=(
                        random_state
                        + type_index * 1009
                        + category_index * 97
                        + sum(ord(character) for character in model + horizon_band)
                    ),
                )
                rows.append(
                    {
                        "model": model,
                        "scope": scope,
                        "horizon_band": horizon_band,
                        "type_dimension": type_column,
                        "type_category": category,
                        "n_airports": int(len(group)),
                        "n_states": int(group["STATE_NAME"].nunique()),
                        "mean_her_total_cv": float(group["her_total_cv"].mean()),
                        "median_her_total_cv": float(
                            group["her_total_cv"].median()
                        ),
                        "q25_her_total_cv": float(
                            group["her_total_cv"].quantile(0.25)
                        ),
                        "q75_her_total_cv": float(
                            group["her_total_cv"].quantile(0.75)
                        ),
                        "positive_her_total_cv_rate": float(
                            (group["her_total_cv"] > 0).mean()
                        ),
                        "mean_delta_r2_cv": float(group["delta_r2_cv"].mean()),
                        "median_delta_r2_cv": float(
                            group["delta_r2_cv"].median()
                        ),
                        "mean_her_total_ols": float(
                            group["her_total_ols"].mean()
                        ),
                        "median_her_total_cv_bootstrap_ci_low": median_low,
                        "median_her_total_cv_bootstrap_ci_high": median_high,
                        "bootstrap_reps_valid": valid,
                    }
                )
    return pd.DataFrame(rows)


def bootstrap_type_contrasts(
    her_table: pd.DataFrame,
    *,
    bootstrap_reps: int,
    random_state: int,
) -> pd.DataFrame:
    overall = her_table.loc[her_table["scope"].eq("overall")]
    rows = []
    for model_index, (model, model_data) in enumerate(
        overall.groupby("model", sort=True)
    ):
        states = model_data["STATE_NAME"].unique()
        blocks = {
            state: model_data.loc[model_data["STATE_NAME"].eq(state)].copy()
            for state in states
        }
        for type_index, (type_column, contrasts) in enumerate(
            TYPE_CONTRASTS.items()
        ):
            for contrast_index, (left, right) in enumerate(contrasts):
                left_values = model_data.loc[
                    model_data[type_column].eq(left),
                    "her_total_cv",
                ].dropna()
                right_values = model_data.loc[
                    model_data[type_column].eq(right),
                    "her_total_cv",
                ].dropna()
                observed = (
                    float(left_values.mean() - right_values.mean())
                    if len(left_values) and len(right_values)
                    else float("nan")
                )
                rng = np.random.default_rng(
                    random_state
                    + model_index * 1009
                    + type_index * 97
                    + contrast_index
                )
                bootstrap = []
                for _ in range(bootstrap_reps):
                    sampled_states = rng.choice(
                        states,
                        size=len(states),
                        replace=True,
                    )
                    sample = pd.concat(
                        [blocks[state] for state in sampled_states],
                        ignore_index=True,
                    )
                    sample_left = sample.loc[
                        sample[type_column].eq(left),
                        "her_total_cv",
                    ].dropna()
                    sample_right = sample.loc[
                        sample[type_column].eq(right),
                        "her_total_cv",
                    ].dropna()
                    if len(sample_left) and len(sample_right):
                        bootstrap.append(
                            float(sample_left.mean() - sample_right.mean())
                        )
                if bootstrap:
                    low, high = np.quantile(bootstrap, [0.025, 0.975])
                    positive_probability = float(
                        np.mean(np.asarray(bootstrap) > 0)
                    )
                else:
                    low = high = positive_probability = float("nan")
                rows.append(
                    {
                        "model": model,
                        "type_dimension": type_column,
                        "left_category": left,
                        "right_category": right,
                        "contrast_mean_her_total_cv": observed,
                        "left_n": int(len(left_values)),
                        "right_n": int(len(right_values)),
                        "bootstrap_ci_low": float(low),
                        "bootstrap_ci_high": float(high),
                        "bootstrap_positive_probability": positive_probability,
                        "bootstrap_reps_valid": int(len(bootstrap)),
                    }
                )
    return pd.DataFrame(rows)


def type_cross_tables(airport_types: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = airport_types.loc[airport_types["her_eligible"]].copy()
    tables = []
    associations = []
    dimensions = list(TYPE_COLUMNS)
    for left_index, left in enumerate(dimensions):
        for right in dimensions[left_index + 1 :]:
            table = pd.crosstab(eligible[left], eligible[right], dropna=False)
            for left_value, row in table.iterrows():
                for right_value, count in row.items():
                    tables.append(
                        {
                            "left_dimension": left,
                            "left_category": left_value,
                            "right_dimension": right,
                            "right_category": right_value,
                            "airport_count": int(count),
                        }
                    )
            chi2, p_value, _, _ = chi2_contingency(table)
            n = table.to_numpy().sum()
            denominator = min(table.shape) - 1
            cramers_v = (
                float(np.sqrt((chi2 / n) / denominator))
                if n > 0 and denominator > 0
                else float("nan")
            )
            associations.append(
                {
                    "left_dimension": left,
                    "right_dimension": right,
                    "n_airports": int(n),
                    "chi2": float(chi2),
                    "p_value": float(p_value),
                    "cramers_v": cramers_v,
                }
            )
    return pd.DataFrame(tables), pd.DataFrame(associations)


def plot_her_distribution(her_table: pd.DataFrame, output: Path) -> None:
    overall = her_table.loc[her_table["scope"].eq("overall")]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    bins = np.linspace(
        float(overall["her_total_cv"].min()),
        float(overall["her_total_cv"].max()),
        30,
    )
    colors = {"dlinear": "#4c78a8", "timemixer": "#f28e2b", "olinear": "#59a14f"}
    for model, group in overall.groupby("model", sort=True):
        ax.hist(
            group["her_total_cv"],
            bins=bins,
            alpha=0.42,
            label=model,
            color=colors.get(model),
        )
    ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Cross-fitted total-error HER")
    ax.set_ylabel("Airport count")
    ax.set_title("Recent-stable HER pilot")
    ax.legend()
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_dlinear_types(her_table: pd.DataFrame, output: Path) -> None:
    data = her_table.loc[
        her_table["model"].eq("dlinear") & her_table["scope"].eq("overall")
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    for ax, (type_column, categories) in zip(axes, TYPE_COLUMNS.items(), strict=True):
        values = [
            data.loc[data[type_column].eq(category), "her_total_cv"].dropna()
            for category in categories
        ]
        present = [
            (category, value)
            for category, value in zip(categories, values, strict=True)
            if len(value)
        ]
        ax.boxplot(
            [value for _, value in present],
            tick_labels=[category for category, _ in present],
            showfliers=True,
        )
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        ax.set_title(type_column.replace("_", " "))
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Cross-fitted total-error HER")
    fig.suptitle("DLinear total-error HER by pre-specified airport type")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_horizon_her(her_table: pd.DataFrame, output: Path) -> None:
    horizon = her_table.loc[her_table["scope"].eq("horizon")]
    summary = (
        horizon.groupby(["model", "horizon_band"])["her_total_cv"]
        .median()
        .unstack("horizon_band")
        .reindex(columns=HORIZON_ORDER)
    )
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    for model, row in summary.iterrows():
        ax.plot(HORIZON_ORDER, row.to_numpy(), marker="o", label=model)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Horizon band")
    ax.set_ylabel("Median cross-fitted total-error HER")
    ax.set_title("Total-error HER by forecast horizon")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_dlinear_ols_components(her_table: pd.DataFrame, output: Path) -> None:
    """Plot the non-negative in-sample BER–HER–IER decomposition."""

    data = her_table.loc[
        her_table["model"].eq("dlinear") & her_table["scope"].eq("overall")
    ].sort_values("her_total_ols")
    positions = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    left = np.zeros(len(data))
    components = [
        ("ber_total_ols", "BER", "#bab0ac"),
        ("her_total_ols", "HER", "#4c78a8"),
        ("ier_total_ols", "IER", "#f28e2b"),
    ]
    for column, label, color in components:
        values = data[column].to_numpy(dtype=float)
        ax.bar(positions, values, bottom=left, label=label, color=color, width=0.86)
        left += values
    ax.set_xlabel("Airport, sorted by OLS HER")
    ax.set_ylabel("Share of raw error SSE")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("DLinear in-sample BER–HER–IER decomposition")
    ax.set_xticks([])
    ax.legend(ncol=3, loc="upper center")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(value))
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    traffic = load_traffic(args.traffic_input)
    ensemble_parts = []
    ensemble_audits = []
    for model_name, directory in MODEL_DIRECTORIES.items():
        ensemble, audit = load_seed_ensemble(model_name, directory)
        ensemble_parts.append(ensemble)
        ensemble_audits.append(audit)
    all_predictions = pd.concat(ensemble_parts, ignore_index=True)
    common_airports = set.intersection(
        *[
            set(part["airport"].astype(str).unique())
            for part in ensemble_parts
        ]
    )
    common_origins = set.intersection(
        *[
            set(pd.to_datetime(part["origin_date"]).unique())
            for part in ensemble_parts
        ]
    )
    selected_origins = select_non_overlapping_origins(
        common_origins,
        minimum_gap_days=args.minimum_origin_gap_days,
    )
    fold_table = assign_blocked_origin_folds(
        selected_origins,
        n_folds=args.crossfit_folds,
    )
    all_predictions = all_predictions.loc[
        all_predictions["airport"].isin(common_airports)
        & all_predictions["origin_date"].isin(selected_origins)
    ].copy()
    data_seconds = time.perf_counter() - started

    type_started = time.perf_counter()
    airport_types, type_audit = build_airport_type_features(
        traffic,
        forecast_airports=common_airports,
        train_start=args.train_start,
        train_end=args.train_end,
    )
    error_panel = build_leave_one_out_error_panel(
        all_predictions,
        airport_types,
    ).merge(
        fold_table,
        on="origin_date",
        how="left",
        validate="many_to_one",
    )
    parent_error_column = PARENT_ERROR_COLUMNS[args.parent_error_scope]
    error_panel["parent_error_scope"] = args.parent_error_scope
    error_panel["parent_error"] = error_panel[parent_error_column]
    type_seconds = time.perf_counter() - type_started

    analysis_started = time.perf_counter()
    her_table = compute_airport_her_table(
        error_panel,
        parent_error_column="parent_error",
        parent_error_scope=args.parent_error_scope,
    )
    type_summary = summarize_types(
        her_table,
        bootstrap_reps=args.bootstrap_reps,
        random_state=args.random_state,
    )
    contrasts = bootstrap_type_contrasts(
        her_table,
        bootstrap_reps=args.bootstrap_reps,
        random_state=args.random_state,
    )
    cross_table, associations = type_cross_tables(airport_types)
    model_summary = (
        her_table.loc[her_table["scope"].eq("overall")]
        .groupby("model", as_index=False)
        .agg(
            airports=("airport", "nunique"),
            states=("STATE_NAME", "nunique"),
            mean_ber_total_ols=("ber_total_ols", "mean"),
            median_ber_total_ols=("ber_total_ols", "median"),
            mean_her_total_ols=("her_total_ols", "mean"),
            median_her_total_ols=("her_total_ols", "median"),
            mean_ier_total_ols=("ier_total_ols", "mean"),
            median_ier_total_ols=("ier_total_ols", "median"),
            mean_ber_total_cv=("ber_total_cv", "mean"),
            median_ber_total_cv=("ber_total_cv", "median"),
            mean_her_total_cv=("her_total_cv", "mean"),
            median_her_total_cv=("her_total_cv", "median"),
            mean_ier_total_cv=("ier_total_cv", "mean"),
            median_ier_total_cv=("ier_total_cv", "median"),
            mean_delta_r2_cv=("delta_r2_cv", "mean"),
            median_delta_r2_cv=("delta_r2_cv", "median"),
            positive_her_total_cv_rate=(
                "her_total_cv",
                lambda values: (values > 0).mean(),
            ),
            negative_her_total_cv_rate=(
                "her_total_cv",
                lambda values: (values < 0).mean(),
            ),
        )
    )
    analysis_seconds = time.perf_counter() - analysis_started

    error_panel.to_csv(
        args.output_dir / "error_panel.csv.gz",
        index=False,
        compression="gzip",
    )
    airport_types.to_csv(args.output_dir / "airport_type_features.csv", index=False)
    fold_table.to_csv(args.output_dir / "crossfit_origin_folds.csv", index=False)
    her_table.to_csv(args.output_dir / "airport_her_summary.csv", index=False)
    type_summary.to_csv(args.output_dir / "her_by_airport_type.csv", index=False)
    contrasts.to_csv(args.output_dir / "airport_type_contrasts.csv", index=False)
    cross_table.to_csv(args.output_dir / "airport_type_cross_table.csv", index=False)
    associations.to_csv(
        args.output_dir / "airport_type_associations.csv",
        index=False,
    )
    model_summary.to_csv(args.output_dir / "model_her_summary.csv", index=False)

    plot_her_distribution(
        her_table,
        args.figure_dir / "her_total_cv_distribution.png",
    )
    plot_dlinear_types(
        her_table,
        args.figure_dir / "dlinear_her_total_by_airport_type.png",
    )
    plot_horizon_her(
        her_table,
        args.figure_dir / "her_total_cv_by_horizon.png",
    )
    plot_dlinear_ols_components(
        her_table,
        args.figure_dir / "dlinear_ber_her_ier_ols.png",
    )

    overall = her_table.loc[her_table["scope"].eq("overall")]
    origin_gaps = np.diff(selected_origins.to_numpy()).astype(
        "timedelta64[D]"
    ).astype(int)
    type_columns = set(TYPE_COLUMNS)
    checks = {
        "three_models_present": set(overall["model"])
        == set(MODEL_DIRECTORIES),
        "three_seed_ensembles": bool(
            (all_predictions["seed_count"] == len(SEEDS)).all()
        ),
        "source_error_sign_audited": all(
            audit["source_error_matches_forecast_minus_actual_max_abs"] < 1e-6
            for audit in ensemble_audits
        ),
        "new_error_is_actual_minus_forecast": bool(
            np.allclose(
                error_panel["airport_error"],
                error_panel["actual"] - error_panel["direct_forecast"],
            )
        ),
        "non_overlapping_origins": bool(
            len(origin_gaps) > 0
            and (origin_gaps >= args.minimum_origin_gap_days).all()
        ),
        "five_crossfit_folds": int(error_panel["origin_fold"].nunique())
        == args.crossfit_folds,
        "frozen_55_airport_11_state_cohort": int(
            error_panel["airport"].nunique()
        )
        == 55
        and int(error_panel["STATE_NAME"].nunique()) == 11,
        "leave_one_out_identity_holds": bool(
            np.allclose(
                error_panel["leave_one_out_state_error"],
                error_panel["state_error_including_self"]
                - error_panel["airport_error"],
            )
        ),
        "active_parent_error_matches_requested_scope": bool(
            np.allclose(
                error_panel["parent_error"],
                error_panel[parent_error_column],
            )
        ),
        "ols_components_in_unit_interval": bool(
            overall[
                ["ber_total_ols", "her_total_ols", "ier_total_ols"]
            ].apply(lambda values: values.between(-1e-10, 1 + 1e-10).all()).all()
        ),
        "ols_components_sum_to_one": bool(
            np.allclose(
                overall[
                    ["ber_total_ols", "her_total_ols", "ier_total_ols"]
                ].sum(axis=1),
                1.0,
            )
        ),
        "cv_components_sum_to_one": bool(
            np.allclose(
                overall[
                    ["ber_total_cv", "her_total_cv", "ier_total_cv"]
                ].sum(axis=1),
                1.0,
            )
        ),
        "cv_metrics_finite_and_unclipped": bool(
            np.isfinite(
                overall[
                    [
                        "ber_total_cv",
                        "her_total_cv",
                        "ier_total_cv",
                        "delta_r2_cv",
                    ]
                ]
            ).to_numpy().all()
        ),
        "conditional_and_total_her_are_distinct": bool(
            not np.allclose(
                overall["her_total_cv"],
                overall["delta_r2_cv"],
            )
        ),
        "requested_type_dimensions_only": type_columns
        == {
            "airport_size_type",
            "state_position_type",
            "state_composition_type",
        },
        "single_airport_states_excluded": bool(
            (error_panel["state_airport_count_forecast"] >= 2).all()
        ),
        "train_precedes_evaluation": pd.Timestamp(args.train_end)
        < error_panel["origin_date"].min(),
        "bootstrap_contrasts_complete": bool(
            (
                contrasts["bootstrap_reps_valid"] >= 0.9 * args.bootstrap_reps
            ).all()
        ),
        "research_output_uses_state_term": not any(
            "country" in column.lower()
            for frame in (
                airport_types,
                error_panel,
                her_table,
                type_summary,
                contrasts,
            )
            for column in frame.columns
        ),
    }
    completed = time.perf_counter()
    validation = {
        "experiment": (
            "hierarchy_explainable_error_pilot"
            if args.parent_error_scope == "leave-one-out"
            else "hierarchy_explainable_error_self_included_sensitivity"
        ),
        "parent_error_scope": args.parent_error_scope,
        "parent_error_column": parent_error_column,
        "primary_model": "dlinear",
        "robustness_models": ["timemixer", "olinear"],
        "train_period_for_airport_types": [args.train_start, args.train_end],
        "evaluation_regime": "Recent stable",
        "source_ensemble_audits": ensemble_audits,
        "type_audit": type_audit,
        "selected_origins": int(len(selected_origins)),
        "selected_origin_first": str(selected_origins.min().date()),
        "selected_origin_last": str(selected_origins.max().date()),
        "error_panel_rows": int(len(error_panel)),
        "her_summary_rows": int(len(her_table)),
        "bootstrap_reps": args.bootstrap_reps,
        "timing_seconds": {
            "prediction_loading_and_origin_selection": data_seconds,
            "type_and_error_panel": type_seconds,
            "her_and_bootstrap": analysis_seconds,
            "total": completed - started,
        },
        "model_summary": model_summary.to_dict(orient="records"),
        "checks": checks,
        "test_passed": all(checks.values()),
        "limitations": [
            "Recent-stable regime only.",
            "Balanced 71-airport source panel; HER requires siblings and retains 55 airports in 11 States.",
            "State-cluster count is small, so type contrasts are pilot evidence.",
            "Cross-fitted BER/HER/IER are signed generalization contributions and need not each lie in [0, 1].",
            *(
                [
                    "The including-self parent error contains the target airport "
                    "error and therefore creates mechanical part-whole "
                    "correlation; treat it only as a sensitivity upper bound."
                ]
                if args.parent_error_scope == "including-self"
                else []
            ),
        ],
    }
    with (args.output_dir / "validation_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(validation, file, indent=2, ensure_ascii=False, default=json_default)
        file.write("\n")
    with (args.output_dir / "run_config.json").open("w", encoding="utf-8") as file:
        json.dump(vars(args), file, indent=2, ensure_ascii=False, default=json_default)
        file.write("\n")

    print("Model error-decomposition summary:")
    print(model_summary.to_string(index=False))
    print("\nDLinear type summary (overall):")
    print(
        type_summary.loc[
            type_summary["model"].eq("dlinear")
            & type_summary["scope"].eq("overall")
        ].to_string(index=False)
    )
    print("\nValidation:")
    print(json.dumps(validation, indent=2, ensure_ascii=False, default=json_default))
    print(f"\nOutputs: {args.output_dir}")
    return 0 if validation["test_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
