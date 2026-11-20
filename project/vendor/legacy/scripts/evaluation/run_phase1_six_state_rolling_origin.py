#!/usr/bin/env python3
"""Run genuine non-overlapping rolling origins for six selected States."""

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

from scripts.evaluation.run_2stage_dynamic_allocation_baseline import (  # noqa: E402
    AIRPORT_CATEGORICAL_FEATURES,
    DATE_COL,
    PARENT_CATEGORICAL_FEATURES,
    add_state_traffic_and_share,
    build_parent_panel,
    build_share_panel,
    feature_columns,
    filter_common_period,
    fit_predict_panel,
    historical_share_for_split,
)
from src.alignment import (  # noqa: E402
    compute_airport_alignment_features,
    compute_forecast_gains,
    fit_state_fixed_effects_regression,
)
from src.data.io import load_nm_only_dataset  # noqa: E402
from src.features.dynamic_share_features import (  # noqa: E402
    allocate_airport_traffic,
    normalize_predicted_shares,
)
from src.hierarchy.ecac4_mapping import COUNTRY_STANDARDIZATION  # noqa: E402
from src.validation.window_splitters import (  # noqa: E402
    phase1_non_overlapping_rolling_splits,
)

DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "airport_traffic_nm_only.csv"
DEFAULT_SIMPLE_PREDICTIONS = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "phase1_alignment_gain_multistate"
    / "multistate_forecast_predictions.csv"
)
DEFAULT_SIMPLE_AIRPORT_GAINS = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "phase1_alignment_gain_multistate"
    / "forecast_gain_by_airport.csv"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "tables" / "phase1_rolling_origin_six_states"
)
DEFAULT_FIGURE_DIR = (
    PROJECT_ROOT / "outputs" / "figures" / "phase1_rolling_origin_six_states"
)
LOSS_STATES = ("Spain", "Germany", "Türkiye")
MODEL_NAME = "xgb"
METHOD_COLUMNS = {
    "static": "static_share_alloc_pred",
    "dynamic": "dynamic_alloc_pred",
    "oracle": "oracle_parent_dynamic_share_pred",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--simple-predictions",
        type=Path,
        default=DEFAULT_SIMPLE_PREDICTIONS,
    )
    parser.add_argument(
        "--simple-airport-gains",
        type=Path,
        default=DEFAULT_SIMPLE_AIRPORT_GAINS,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--coverage-threshold", type=float, default=0.9)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use reduced XGBoost settings for a smoke test.",
    )
    return parser.parse_args()


def normalize_state_names(values: pd.Series) -> pd.Series:
    return values.map(COUNTRY_STANDARDIZATION).fillna(values)


def wape(actual: pd.Series, forecast: pd.Series) -> float:
    pair = pd.concat([actual, forecast], axis=1).dropna()
    denominator = float(pair.iloc[:, 0].abs().sum())
    if denominator <= 0:
        return float("nan")
    return float((pair.iloc[:, 0] - pair.iloc[:, 1]).abs().sum() / denominator)


def summarize_group_gains(
    frame: pd.DataFrame,
    *,
    group_columns: list[str],
    actual_column: str,
    direct_column: str,
) -> pd.DataFrame:
    rows = []
    for key, group in frame.groupby(group_columns, sort=True, dropna=False):
        values = key if isinstance(key, tuple) else (key,)
        identifiers = dict(zip(group_columns, values, strict=True))
        for method, forecast_column in METHOD_COLUMNS.items():
            pair = group[
                [actual_column, direct_column, forecast_column]
            ].dropna()
            direct_wape = wape(pair[actual_column], pair[direct_column])
            hierarchical_wape = wape(pair[actual_column], pair[forecast_column])
            rows.append(
                {
                    **identifiers,
                    "hierarchical_method": method,
                    "n": int(len(pair)),
                    "actual_traffic": float(pair[actual_column].sum()),
                    "direct_wape": direct_wape,
                    "hierarchical_wape": hierarchical_wape,
                    "gain": direct_wape - hierarchical_wape,
                }
            )
    return pd.DataFrame(rows)


def prepare_simple_holdout_gain_cases(
    predictions_path: Path,
    airport_gains_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions = pd.read_csv(predictions_path, low_memory=False)
    state_results = summarize_group_gains(
        predictions,
        group_columns=["STATE_NAME", "model_name"],
        actual_column="actual",
        direct_column="direct_forecast",
    )
    state_cases = state_results.loc[state_results["gain"] > 0].copy()

    airport = pd.read_csv(airport_gains_path, low_memory=False)
    airport_parts = []
    for method in METHOD_COLUMNS:
        columns = [
            "STATE_NAME",
            "airport",
            "forecast_airport_name",
            "model_name",
            f"n_{method}_pair",
            f"direct_wape_for_{method}",
            f"{method}_wape",
            f"gain_{method}",
            f"relative_gain_{method}",
        ]
        part = airport[columns].rename(
            columns={
                f"n_{method}_pair": "n",
                f"direct_wape_for_{method}": "direct_wape",
                f"{method}_wape": "hierarchical_wape",
                f"gain_{method}": "gain",
                f"relative_gain_{method}": "relative_gain",
            }
        )
        part["hierarchical_method"] = method
        airport_parts.append(part)
    airport_long = pd.concat(airport_parts, ignore_index=True)
    airport_cases = airport_long.loc[airport_long["gain"] > 0].copy()

    summary = (
        pd.concat(
            [
                state_cases.assign(case_level="State"),
                airport_cases.assign(case_level="Airport"),
            ],
            ignore_index=True,
            sort=False,
        )
        .groupby(["case_level", "model_name", "hierarchical_method"])
        .agg(
            positive_cases=("gain", "size"),
            mean_gain=("gain", "mean"),
            median_gain=("gain", "median"),
        )
        .reset_index()
    )
    return state_cases, airport_cases, summary


def select_six_states(
    data: pd.DataFrame,
    simple_state_cases: pd.DataFrame,
    simple_predictions_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = data.loc[
        data[DATE_COL].between("2022-01-01", "2025-12-31")
    ].copy()
    traffic_rank = (
        train.groupby("STATE_NAME", as_index=False)
        .agg(
            train_total_traffic=("FLT_TOT_1", "sum"),
            train_airports=("APT_ICAO", "nunique"),
        )
        .sort_values("train_total_traffic", ascending=False)
    )
    original_xgb_dynamic_wins = simple_state_cases.loc[
        simple_state_cases["model_name"].eq(MODEL_NAME)
        & simple_state_cases["hierarchical_method"].eq("dynamic")
    ][["STATE_NAME", "gain"]].rename(columns={"gain": "simple_holdout_gain"})
    winner_rank = traffic_rank.merge(
        original_xgb_dynamic_wins,
        on="STATE_NAME",
        how="inner",
        validate="one_to_one",
    ).sort_values("train_total_traffic", ascending=False)
    top_three = winner_rank.head(3).copy()
    top_three["selection_group"] = "high_traffic_gain"

    losses = traffic_rank.loc[
        traffic_rank["STATE_NAME"].isin(LOSS_STATES)
    ].merge(
        simple_state_cases.loc[
            simple_state_cases["model_name"].eq(MODEL_NAME)
            & simple_state_cases["hierarchical_method"].eq("dynamic"),
            ["STATE_NAME", "gain"],
        ].rename(columns={"gain": "simple_holdout_gain"}),
        on="STATE_NAME",
        how="left",
    )
    original_state_results = summarize_group_gains(
        pd.read_csv(simple_predictions_path, low_memory=False),
        group_columns=["STATE_NAME", "model_name"],
        actual_column="actual",
        direct_column="direct_forecast",
    )
    original_losses = original_state_results.loc[
        original_state_results["model_name"].eq(MODEL_NAME)
        & original_state_results["hierarchical_method"].eq("dynamic")
        & original_state_results["STATE_NAME"].isin(LOSS_STATES),
        ["STATE_NAME", "gain"],
    ].rename(columns={"gain": "confirmed_simple_holdout_gain"})
    losses = losses.merge(original_losses, on="STATE_NAME", how="left")
    losses["simple_holdout_gain"] = losses["simple_holdout_gain"].fillna(
        losses["confirmed_simple_holdout_gain"]
    )
    losses = losses.drop(columns=["confirmed_simple_holdout_gain"])
    losses["selection_group"] = "requested_loss"

    selection = pd.concat([top_three, losses], ignore_index=True)
    selection["traffic_rank_within_winners"] = pd.NA
    selection.loc[
        selection["selection_group"].eq("high_traffic_gain"),
        "traffic_rank_within_winners",
    ] = np.arange(1, len(top_three) + 1)
    return selection, winner_rank


def fit_one_origin(
    *,
    parent_panel: pd.DataFrame,
    share_panel: pd.DataFrame,
    split,
    parent_features: list[str],
    share_features: list[str],
    direct_features: list[str],
    random_state: int,
    quick: bool,
) -> pd.DataFrame:
    parent_pred, _, _ = fit_predict_panel(
        panel=parent_panel,
        split=split,
        model_name=MODEL_NAME,
        target_col="STATE_TRAFFIC",
        numeric_cols=parent_features,
        categorical_cols=PARENT_CATEGORICAL_FEATURES,
        group_cols=["STATE_NAME"],
        lookback=28,
        random_state=random_state,
        quick=quick,
    )
    parent_predictions = parent_panel[
        ["STATE_NAME", DATE_COL, "STATE_TRAFFIC"]
    ].copy()
    parent_predictions["parent_pred"] = parent_pred.clip(lower=0.0)

    share_pred, _, share_test_mask = fit_predict_panel(
        panel=share_panel,
        split=split,
        model_name=MODEL_NAME,
        target_col="AIRPORT_SHARE",
        numeric_cols=share_features,
        categorical_cols=AIRPORT_CATEGORICAL_FEATURES,
        group_cols=["APT_ICAO"],
        lookback=28,
        random_state=random_state,
        quick=quick,
    )
    direct_pred, _, direct_test_mask = fit_predict_panel(
        panel=share_panel,
        split=split,
        model_name=MODEL_NAME,
        target_col="AIRPORT_TRAFFIC",
        numeric_cols=direct_features,
        categorical_cols=AIRPORT_CATEGORICAL_FEATURES,
        group_cols=["APT_ICAO"],
        lookback=28,
        random_state=random_state,
        quick=quick,
    )
    test_mask = share_test_mask | direct_test_mask
    result = share_panel.loc[test_mask].copy()
    result["share_pred"] = share_pred.loc[result.index]
    result["direct_forecast"] = direct_pred.loc[result.index].clip(lower=0.0)
    result = result.merge(
        parent_predictions,
        on=["STATE_NAME", DATE_COL],
        how="left",
        suffixes=("", "_parent"),
    )
    result = normalize_predicted_shares(
        result,
        raw_share_col="share_pred",
        output_col="normalized_share_pred",
    )
    result = allocate_airport_traffic(
        result,
        parent_pred_col="parent_pred",
        share_col="normalized_share_pred",
        output_col="dynamic_alloc_pred",
    )
    result = allocate_airport_traffic(
        result,
        parent_pred_col="STATE_TRAFFIC",
        share_col="normalized_share_pred",
        output_col="oracle_parent_dynamic_share_pred",
    )
    historical = historical_share_for_split(share_panel, split)
    result = result.merge(
        historical,
        on=["STATE_NAME", "APT_ICAO"],
        how="left",
    )
    result = normalize_predicted_shares(
        result,
        raw_share_col="static_share",
        output_col="normalized_static_share",
    )
    result = allocate_airport_traffic(
        result,
        parent_pred_col="parent_pred",
        share_col="normalized_static_share",
        output_col="static_share_alloc_pred",
    )
    result = result.rename(
        columns={
            "AIRPORT_TRAFFIC": "actual",
            "APT_ICAO": "airport",
            "APT_NAME": "airport_name",
        }
    )
    result["window_strategy"] = "phase1_rolling_origin"
    result["split_id"] = split.split_id
    result["model_name"] = MODEL_NAME
    return result


def rolling_alignment_panel(
    data: pd.DataFrame,
    predictions: pd.DataFrame,
    splits,
    *,
    coverage_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    alignment_input = data.rename(
        columns={
            DATE_COL: "date",
            "APT_ICAO": "airport",
            "APT_NAME": "airport_name",
            "FLT_TOT_1": "traffic",
        }
    )
    alignment_parts = []
    cohort_parts = []
    analysis_parts = []
    for split in splits:
        split_predictions = predictions.loc[
            predictions["split_id"].eq(split.split_id)
        ].copy()
        gains = compute_forecast_gains(split_predictions)
        gains["split_id"] = split.split_id
        gains["test_start"] = str(split.test_start.date())
        gains["test_end"] = str(split.test_end.date())
        for state_name in sorted(data["STATE_NAME"].unique()):
            alignment, cohort = compute_airport_alignment_features(
                alignment_input,
                state_name=str(state_name),
                train_start=str(split.train_start.date()),
                train_end=str(split.train_end.date()),
                coverage_threshold=coverage_threshold,
                min_observations=30,
            )
            alignment["split_id"] = split.split_id
            cohort["split_id"] = split.split_id
            alignment_parts.append(alignment)
            cohort_parts.append(cohort)
            eligible = alignment.loc[alignment["eligible"]].rename(
                columns={"airport_name": "alignment_airport_name"}
            )
            state_gains = gains.loc[gains["STATE_NAME"].eq(state_name)].rename(
                columns={"airport_name": "forecast_airport_name"}
            )
            joined = state_gains.merge(
                eligible,
                on=["STATE_NAME", "airport", "split_id"],
                how="inner",
                validate="many_to_one",
            )
            analysis_parts.append(joined)
    return (
        pd.concat(alignment_parts, ignore_index=True),
        pd.concat(cohort_parts, ignore_index=True),
        pd.concat(analysis_parts, ignore_index=True),
    )


def rolling_regressions(
    analysis: pd.DataFrame,
    *,
    bootstrap_reps: int,
    random_state: int,
) -> pd.DataFrame:
    rows = []
    base_controls = ["log_mean_traffic", "traffic_cv", "mean_share"]
    for index, split_id in enumerate(sorted(analysis["split_id"].unique())):
        result = fit_state_fixed_effects_regression(
            analysis.loc[analysis["split_id"].eq(split_id)],
            outcome="gain_dynamic",
            alignment="pearson_loo_state",
            controls=base_controls,
            bootstrap_reps=bootstrap_reps,
            random_state=random_state + index * 101,
        )
        rows.append({"scope": split_id, **result})

    pooled = analysis.copy()
    pooled["origin_R2"] = pooled["split_id"].eq("phase1_R2").astype(float)
    pooled["origin_R3"] = pooled["split_id"].eq("phase1_R3").astype(float)
    result = fit_state_fixed_effects_regression(
        pooled,
        outcome="gain_dynamic",
        alignment="pearson_loo_state",
        controls=[*base_controls, "origin_R2", "origin_R3"],
        bootstrap_reps=bootstrap_reps,
        random_state=random_state + 1009,
    )
    rows.append({"scope": "pooled_state_and_origin_fe", **result})
    return pd.DataFrame(rows)


def rolling_stability(state_results: pd.DataFrame) -> pd.DataFrame:
    dynamic = state_results.loc[
        state_results["hierarchical_method"].eq("dynamic")
    ].copy()
    return (
        dynamic.groupby(["STATE_NAME", "selection_group"], sort=True)
        .agg(
            origins=("split_id", "nunique"),
            positive_origins=("gain", lambda values: int((values > 0).sum())),
            mean_gain=("gain", "mean"),
            median_gain=("gain", "median"),
            min_gain=("gain", "min"),
            max_gain=("gain", "max"),
            mean_direct_wape=("direct_wape", "mean"),
            mean_dynamic_wape=("hierarchical_wape", "mean"),
        )
        .reset_index()
    )


def plot_gain_heatmap(state_results: pd.DataFrame, output: Path) -> None:
    dynamic = state_results.loc[
        state_results["hierarchical_method"].eq("dynamic")
    ]
    matrix = dynamic.pivot(
        index="STATE_NAME",
        columns="split_id",
        values="gain",
    )
    ordered = [
        "Norway",
        "Greece",
        "Netherlands",
        "Spain",
        "Germany",
        "Türkiye",
    ]
    matrix = matrix.reindex(ordered)
    limit = float(np.nanmax(np.abs(matrix.to_numpy())))
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    image = ax.imshow(
        matrix.to_numpy(),
        cmap="RdYlGn",
        vmin=-limit,
        vmax=limit,
        aspect="auto",
    )
    ax.set_xticks(range(len(matrix.columns)), matrix.columns)
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    for row in range(len(matrix.index)):
        for column in range(len(matrix.columns)):
            ax.text(
                column,
                row,
                f"{matrix.iloc[row, column]:.4f}",
                ha="center",
                va="center",
                fontsize=9,
            )
    ax.set_title("Dynamic hierarchical gain across rolling origins")
    ax.set_xlabel("Rolling origin")
    ax.set_ylabel("State")
    fig.colorbar(image, ax=ax, label="Direct WAPE − Dynamic WAPE")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_group_gain(state_results: pd.DataFrame, output: Path) -> None:
    dynamic = state_results.loc[
        state_results["hierarchical_method"].eq("dynamic")
    ]
    rows = []
    for (split_id, selection_group), group in dynamic.groupby(
        ["split_id", "selection_group"],
        sort=True,
    ):
        rows.append(
            {
                "split_id": split_id,
                "selection_group": selection_group,
                "gain": float(
                    np.average(
                        group["gain"],
                        weights=group["actual_traffic"],
                    )
                ),
            }
        )
    summary = pd.DataFrame(rows)
    pivot = summary.pivot(
        index="split_id",
        columns="selection_group",
        values="gain",
    )
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    pivot.plot(kind="bar", ax=ax, color=["#59a14f", "#e15759"])
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xlabel("Rolling origin")
    ax.set_ylabel("Traffic-weighted mean State gain")
    ax.set_title("Selected State groups across rolling origins")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.2)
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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    raw = load_nm_only_dataset(args.input)
    raw["STATE_NAME"] = normalize_state_names(raw["STATE_NAME"])
    simple_state_cases, simple_airport_cases, case_summary = (
        prepare_simple_holdout_gain_cases(
            args.simple_predictions,
            args.simple_airport_gains,
        )
    )
    selection, winner_rank = select_six_states(
        raw,
        simple_state_cases,
        args.simple_predictions,
    )
    selected_states = set(selection["STATE_NAME"])
    selected = raw.loc[raw["STATE_NAME"].isin(selected_states)].copy()
    selected = add_state_traffic_and_share(
        filter_common_period(
            selected,
            start_date="2022-01-01",
            end_date="2026-03-31",
        )
    )
    data_seconds = time.perf_counter() - started

    parent_panel = build_parent_panel(selected)
    share_panel = build_share_panel(selected)
    parent_features = feature_columns(
        parent_panel,
        target_cols=["STATE_TRAFFIC"],
        exclude_cols=[DATE_COL, "STATE_NAME"],
    )
    share_features = feature_columns(
        share_panel,
        target_cols=["AIRPORT_SHARE", "AIRPORT_TRAFFIC"],
        exclude_cols=[
            DATE_COL,
            "STATE_NAME",
            "APT_ICAO",
            "APT_NAME",
            "STATE_TRAFFIC",
        ],
    )
    direct_features = share_features.copy()
    splits = phase1_non_overlapping_rolling_splits()

    forecast_started = time.perf_counter()
    prediction_parts = []
    for index, split in enumerate(splits):
        print(
            f"Running {split.split_id}: "
            f"train={split.train_start.date()}..{split.train_end.date()} "
            f"test={split.test_start.date()}..{split.test_end.date()}"
        )
        prediction_parts.append(
            fit_one_origin(
                parent_panel=parent_panel,
                share_panel=share_panel,
                split=split,
                parent_features=parent_features,
                share_features=share_features,
                direct_features=direct_features,
                random_state=args.random_state + index,
                quick=args.quick,
            )
        )
    predictions = pd.concat(prediction_parts, ignore_index=True)
    predictions = predictions.merge(
        selection[["STATE_NAME", "selection_group"]],
        on="STATE_NAME",
        how="left",
        validate="many_to_one",
    )
    forecast_seconds = time.perf_counter() - forecast_started

    analysis_started = time.perf_counter()
    state_results = summarize_group_gains(
        predictions,
        group_columns=["split_id", "STATE_NAME", "selection_group"],
        actual_column="actual",
        direct_column="direct_forecast",
    )
    airport_gain_parts = []
    for split_id, group in predictions.groupby("split_id", sort=True):
        part = compute_forecast_gains(group)
        part["split_id"] = split_id
        airport_gain_parts.append(part)
    rolling_airport_gains = pd.concat(airport_gain_parts, ignore_index=True)
    alignment, cohort, alignment_gain = rolling_alignment_panel(
        selected,
        predictions,
        splits,
        coverage_threshold=args.coverage_threshold,
    )
    alignment_gain = alignment_gain.merge(
        selection[["STATE_NAME", "selection_group"]],
        on="STATE_NAME",
        how="left",
        validate="many_to_one",
    )
    regressions = rolling_regressions(
        alignment_gain,
        bootstrap_reps=args.bootstrap_reps,
        random_state=args.random_state,
    )
    stability = rolling_stability(state_results)
    analysis_seconds = time.perf_counter() - analysis_started

    split_table = pd.DataFrame([split.as_dict() for split in splits])
    simple_state_cases.to_csv(
        args.output_dir / "simple_holdout_state_gain_cases.csv",
        index=False,
    )
    simple_airport_cases.to_csv(
        args.output_dir / "simple_holdout_airport_gain_cases.csv",
        index=False,
    )
    case_summary.to_csv(
        args.output_dir / "simple_holdout_gain_case_summary.csv",
        index=False,
    )
    winner_rank.to_csv(
        args.output_dir / "xgb_dynamic_gain_states_traffic_rank.csv",
        index=False,
    )
    selection.to_csv(args.output_dir / "selected_states.csv", index=False)
    split_table.to_csv(args.output_dir / "rolling_origin_protocol.csv", index=False)
    predictions.to_csv(args.output_dir / "rolling_predictions.csv", index=False)
    state_results.to_csv(args.output_dir / "rolling_state_gains.csv", index=False)
    rolling_airport_gains.to_csv(
        args.output_dir / "rolling_airport_gains.csv",
        index=False,
    )
    stability.to_csv(
        args.output_dir / "rolling_state_stability.csv",
        index=False,
    )
    alignment.to_csv(
        args.output_dir / "rolling_alignment_features.csv",
        index=False,
    )
    cohort.to_csv(
        args.output_dir / "rolling_airport_cohort.csv",
        index=False,
    )
    alignment_gain.to_csv(
        args.output_dir / "rolling_alignment_gain_panel.csv",
        index=False,
    )
    regressions.to_csv(
        args.output_dir / "rolling_regression_results.csv",
        index=False,
    )

    plot_gain_heatmap(
        state_results,
        args.figure_dir / "rolling_dynamic_gain_heatmap.png",
    )
    plot_group_gain(
        state_results,
        args.figure_dir / "rolling_group_gain.png",
    )

    expected_high_traffic = {"Norway", "Greece", "Netherlands"}
    test_intervals = [
        pd.Interval(split.test_start, split.test_end, closed="both")
        for split in splits
    ]
    tests_do_not_overlap = all(
        not left.overlaps(right)
        for index, left in enumerate(test_intervals)
        for right in test_intervals[index + 1 :]
    )
    pooled = regressions.loc[
        regressions["scope"].eq("pooled_state_and_origin_fe")
    ].iloc[0]
    checks = {
        "selected_six_states": selected["STATE_NAME"].nunique() == 6,
        "selected_high_traffic_winners": set(
            selection.loc[
                selection["selection_group"].eq("high_traffic_gain"),
                "STATE_NAME",
            ]
        )
        == expected_high_traffic,
        "selected_requested_losses": set(
            selection.loc[
                selection["selection_group"].eq("requested_loss"),
                "STATE_NAME",
            ]
        )
        == set(LOSS_STATES),
        "three_non_overlapping_test_origins": len(splits) == 3
        and tests_do_not_overlap,
        "train_validation_test_ordered": all(
            split.train_end < split.valid_start
            and split.valid_end < split.test_start
            for split in splits
        ),
        "all_states_present_each_origin": bool(
            (
                state_results.loc[
                    state_results["hierarchical_method"].eq("dynamic")
                ]
                .groupby("split_id")["STATE_NAME"]
                .nunique()
                == 6
            ).all()
        ),
        "prediction_keys_unique": not predictions.duplicated(
            ["split_id", "STATE_NAME", "airport", DATE_COL, "model_name"]
        ).any(),
        "rolling_gains_finite": bool(np.isfinite(state_results["gain"]).all()),
        "alignment_gain_panel_nonempty": not alignment_gain.empty,
        "pooled_regression_finite": bool(
            np.isfinite(pooled["alignment_beta_standardized"])
        ),
        "state_bootstrap_complete": int(pooled["bootstrap_reps_valid"])
        == args.bootstrap_reps,
        "simple_gain_cases_nonempty": len(simple_state_cases) > 0
        and len(simple_airport_cases) > 0,
        "research_output_uses_state_term": not any(
            "country" in column.lower()
            for frame in (
                selection,
                predictions,
                state_results,
                stability,
                alignment_gain,
            )
            for column in frame.columns
        ),
    }
    completed = time.perf_counter()
    validation = {
        "experiment": "phase1_six_state_rolling_origin",
        "model_name": MODEL_NAME,
        "selected_states": selection[
            ["STATE_NAME", "selection_group", "train_total_traffic"]
        ].to_dict(orient="records"),
        "origins": split_table.to_dict(orient="records"),
        "forecast_rows": int(len(predictions)),
        "forecast_airports": int(predictions["airport"].nunique()),
        "alignment_gain_rows": int(len(alignment_gain)),
        "bootstrap_reps": args.bootstrap_reps,
        "quick": args.quick,
        "timing_seconds": {
            "data_and_selection": data_seconds,
            "forecast_training": forecast_seconds,
            "analysis": analysis_seconds,
            "total": completed - started,
        },
        "pooled_alignment_result": {
            key: json_default(value)
            if isinstance(value, (Path, np.generic))
            else value
            for key, value in pooled.to_dict().items()
        },
        "checks": checks,
        "test_passed": all(checks.values()),
        "forecast_protocol": (
            "Expanding train window with non-overlapping test periods; "
            "lag features use observations available before each prediction day."
        ),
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

    print("\nRolling State stability:")
    print(stability.to_string(index=False))
    print("\nValidation:")
    print(json.dumps(validation, indent=2, ensure_ascii=False, default=json_default))
    print(f"\nOutputs: {args.output_dir}")
    return 0 if validation["test_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
