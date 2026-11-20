#!/usr/bin/env python3
"""Summarize evidence that forecast errors contain hierarchical shared components.

This is a deterministic aggregation step over two already-completed experiments:

1. Airport-level, leave-one-out, temporally cross-fitted State HER diagnostics.
2. Europe/Region/State/unique REML variance components on the 2023--2024
   calibration panel for the three modern forecasters and all 28 horizons.

The two quantities answer complementary questions and are deliberately kept
separate in the outputs: the first supports Airport-level heterogeneity and
cross-model consistency, while the second identifies hierarchy-level shares.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AIRPORT_HER = (
    PROJECT_ROOT
    / "outputs/tables/hierarchy_explainable_error_pilot/airport_her_summary.csv"
)
DEFAULT_REML = (
    PROJECT_ROOT
    / "outputs/tables/her_hecr_gain_experiment/model_horizon_conditions.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/tables/shared_error_existence"
MODEL_ORDER = ("dlinear", "timemixer", "olinear")
MODEL_LABELS = {
    "dlinear": "DLinear",
    "timemixer": "TimeMixer",
    "olinear": "OLinear",
}
REML_COMPONENTS = ("HER Europe", "HER Region", "HER State", "Calibration HER", "IER")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--airport-her", type=Path, default=DEFAULT_AIRPORT_HER)
    parser.add_argument("--reml", type=Path, default=DEFAULT_REML)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260824)
    args = parser.parse_args()
    if args.bootstrap_reps < 100:
        parser.error("--bootstrap-reps must be at least 100")
    return args


def overall_airport_panel(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"model", "airport", "scope", "STATE_NAME", "her_total_cv"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Airport HER input is missing columns: {sorted(missing)}")
    panel = frame.loc[frame["scope"].eq("overall"), list(required)].copy()
    panel["model"] = panel["model"].astype(str).str.lower()
    panel = panel.loc[panel["model"].isin(MODEL_ORDER)].copy()
    if panel.duplicated(["model", "airport"]).any():
        raise ValueError("Airport HER input has duplicate model-Airport rows.")
    counts = panel.groupby("model")["airport"].nunique().reindex(MODEL_ORDER)
    if counts.isna().any() or counts.nunique() != 1:
        raise ValueError(f"Models do not share one Airport cohort: {counts.to_dict()}")
    airport_sets = [set(group["airport"]) for _, group in panel.groupby("model")]
    if any(values != airport_sets[0] for values in airport_sets[1:]):
        raise ValueError("Models have different Airport identities.")
    state_counts = panel.groupby("airport")["STATE_NAME"].nunique()
    if not state_counts.eq(1).all():
        raise ValueError("Airport-to-State mapping differs across models.")
    if not np.isfinite(panel["her_total_cv"]).all():
        raise ValueError("Airport HER values contain non-finite observations.")
    return panel


def airport_distribution(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        values = panel.loc[panel["model"].eq(model), "her_total_cv"].to_numpy(float)
        rows.append(
            {
                "Model": MODEL_LABELS[model],
                "Airports": int(values.size),
                "States": int(panel.loc[panel["model"].eq(model), "STATE_NAME"].nunique()),
                "Mean HER-CV": float(np.mean(values)),
                "SD HER-CV": float(np.std(values, ddof=1)),
                "Q1 HER-CV": float(np.quantile(values, 0.25)),
                "Median HER-CV": float(np.median(values)),
                "Q3 HER-CV": float(np.quantile(values, 0.75)),
                "Minimum HER-CV": float(np.min(values)),
                "Maximum HER-CV": float(np.max(values)),
                "Positive Airport Rate": float(np.mean(values > 0.0)),
            }
        )
    return pd.DataFrame(rows)


def state_cluster_bootstrap_correlations(
    pair: pd.DataFrame,
    x_column: str,
    y_column: str,
    *,
    reps: int,
    seed: int,
) -> tuple[tuple[float, float], tuple[float, float], int]:
    """Bootstrap Airport correlations by resampling State clusters."""
    rng = np.random.default_rng(seed)
    states = pair["STATE_NAME"].drop_duplicates().to_numpy()
    pearson_values: list[float] = []
    spearman_values: list[float] = []
    for _ in range(reps):
        sampled_states = rng.choice(states, size=len(states), replace=True)
        pieces = [pair.loc[pair["STATE_NAME"].eq(state)] for state in sampled_states]
        sample = pd.concat(pieces, ignore_index=True)
        if sample[x_column].nunique() < 2 or sample[y_column].nunique() < 2:
            continue
        pearson_values.append(float(pearsonr(sample[x_column], sample[y_column]).statistic))
        spearman_values.append(float(spearmanr(sample[x_column], sample[y_column]).statistic))
    if len(pearson_values) < reps * 0.95:
        raise ValueError("Too many degenerate State-cluster bootstrap samples.")
    pearson_ci = tuple(np.quantile(pearson_values, [0.025, 0.975]).astype(float))
    spearman_ci = tuple(np.quantile(spearman_values, [0.025, 0.975]).astype(float))
    return pearson_ci, spearman_ci, len(pearson_values)


def model_consistency(
    panel: pd.DataFrame,
    *,
    bootstrap_reps: int,
    bootstrap_seed: int,
) -> pd.DataFrame:
    values = panel.pivot(index="airport", columns="model", values="her_total_cv")
    states = panel.drop_duplicates("airport").set_index("airport")["STATE_NAME"]
    values = values.join(states).reset_index()
    rows = []
    for pair_index, (left, right) in enumerate(combinations(MODEL_ORDER, 2)):
        pair = values[["airport", "STATE_NAME", left, right]].dropna()
        pearson = pearsonr(pair[left], pair[right])
        spearman = spearmanr(pair[left], pair[right])
        pearson_ci, spearman_ci, valid_reps = state_cluster_bootstrap_correlations(
            pair,
            left,
            right,
            reps=bootstrap_reps,
            seed=bootstrap_seed + pair_index,
        )
        rows.append(
            {
                "Model A": MODEL_LABELS[left],
                "Model B": MODEL_LABELS[right],
                "Airports": int(len(pair)),
                "States": int(pair["STATE_NAME"].nunique()),
                "Pearson r": float(pearson.statistic),
                "Pearson p": float(pearson.pvalue),
                "Pearson Cluster-Bootstrap CI Low": pearson_ci[0],
                "Pearson Cluster-Bootstrap CI High": pearson_ci[1],
                "Spearman rho": float(spearman.statistic),
                "Spearman p": float(spearman.pvalue),
                "Spearman Cluster-Bootstrap CI Low": spearman_ci[0],
                "Spearman Cluster-Bootstrap CI High": spearman_ci[1],
                "Valid Bootstrap Reps": int(valid_reps),
            }
        )
    return pd.DataFrame(rows)


def validate_reml(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "Forecaster",
        "Horizon",
        "Horizon Block",
        "Europe Variance",
        "Region Variance",
        "State Variance",
        "Unique Variance",
        "Total Variance",
        "HER Europe",
        "HER Region",
        "HER State",
        "Calibration HER",
        "IER",
        "REML Success",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"REML input is missing columns: {sorted(missing)}")
    expected_labels = {MODEL_LABELS[model] for model in MODEL_ORDER}
    panel = frame.loc[frame["Forecaster"].isin(expected_labels)].copy()
    counts = panel.groupby("Forecaster")["Horizon"].nunique()
    if set(counts.index) != expected_labels or not counts.eq(28).all():
        raise ValueError(f"Expected 28 horizons for each forecaster: {counts.to_dict()}")
    if panel.duplicated(["Forecaster", "Horizon"]).any():
        raise ValueError("REML input has duplicate forecaster-horizon rows.")
    if not panel["REML Success"].astype(bool).all():
        raise ValueError("At least one REML fit did not converge.")
    if not np.isfinite(panel[list(REML_COMPONENTS)]).all().all():
        raise ValueError("REML ratios contain non-finite values.")
    component_gap = (
        panel["HER Europe"]
        + panel["HER Region"]
        + panel["HER State"]
        + panel["IER"]
        - 1.0
    ).abs().max()
    total_gap = (panel["Calibration HER"] + panel["IER"] - 1.0).abs().max()
    if component_gap > 1e-8 or total_gap > 1e-8:
        raise ValueError("REML component ratios do not sum to one.")
    return panel


def component_summary(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in (MODEL_LABELS[value] for value in MODEL_ORDER):
        group = panel.loc[panel["Forecaster"].eq(model)]
        row: dict[str, float | int | str] = {
            "Model": model,
            "Horizons": int(group["Horizon"].nunique()),
            "Successful REML Fits": int(group["REML Success"].sum()),
        }
        for column in REML_COMPONENTS:
            row[f"Mean {column}"] = float(group[column].mean())
            row[f"Q1 {column}"] = float(group[column].quantile(0.25))
            row[f"Median {column}"] = float(group[column].median())
            row[f"Q3 {column}"] = float(group[column].quantile(0.75))
        row["Positive Europe Horizons"] = int((group["Europe Variance"] > 0).sum())
        row["Positive Region Horizons"] = int((group["Region Variance"] > 0).sum())
        row["Positive State Horizons"] = int((group["State Variance"] > 0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def component_by_horizon_block(panel: pd.DataFrame) -> pd.DataFrame:
    result = (
        panel.groupby(["Forecaster", "Horizon Block"], sort=False)[list(REML_COMPONENTS)]
        .mean()
        .reset_index()
        .rename(columns={column: f"Mean {column}" for column in REML_COMPONENTS})
    )
    order = {label: index for index, label in enumerate(MODEL_LABELS.values())}
    result["_model_order"] = result["Forecaster"].map(order)
    result["_block_order"] = result["Horizon Block"].str.extract(r"(\d+)").astype(int)
    return result.sort_values(["_model_order", "_block_order"]).drop(
        columns=["_model_order", "_block_order"]
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    airport_source = pd.read_csv(args.airport_her)
    reml_source = pd.read_csv(args.reml)
    airport_panel = overall_airport_panel(airport_source)
    reml_panel = validate_reml(reml_source)

    distribution = airport_distribution(airport_panel)
    consistency = model_consistency(
        airport_panel,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed,
    )
    components = component_summary(reml_panel)
    components_by_block = component_by_horizon_block(reml_panel)

    distribution.to_csv(args.output_dir / "airport_her_distribution.csv", index=False)
    consistency.to_csv(args.output_dir / "model_her_consistency.csv", index=False)
    components.to_csv(args.output_dir / "hierarchy_component_summary.csv", index=False)
    components_by_block.to_csv(
        args.output_dir / "hierarchy_components_by_horizon_block.csv", index=False
    )

    summary = {
        "experiment": "shared_error_existence_summary",
        "airport_metric": "leave-one-out temporally cross-fitted State HER-CV",
        "hierarchy_metric": "Europe/Region/State REML variance ratios after Airport mean removal",
        "airport_source": str(args.airport_her.resolve()),
        "reml_source": str(args.reml.resolve()),
        "airport_models": distribution.to_dict(orient="records"),
        "model_consistency": consistency.to_dict(orient="records"),
        "hierarchy_components": components.to_dict(orient="records"),
        "checks": {
            "same_55_airport_cohort": bool(distribution["Airports"].eq(55).all()),
            "same_11_state_cohort": bool(distribution["States"].eq(11).all()),
            "all_model_correlations_positive": bool(
                (consistency["Pearson r"] > 0).all()
                and (consistency["Spearman rho"] > 0).all()
            ),
            "all_84_reml_fits_successful": bool(
                components["Successful REML Fits"].sum() == 84
            ),
            "all_hierarchy_components_positive_at_all_horizons": bool(
                components[
                    [
                        "Positive Europe Horizons",
                        "Positive Region Horizons",
                        "Positive State Horizons",
                    ]
                ].eq(28).all().all()
            ),
        },
    }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(distribution.to_string(index=False))
    print()
    print(consistency.to_string(index=False))
    print()
    print(components.to_string(index=False))
    print()
    print(json.dumps(summary["checks"], indent=2))


if __name__ == "__main__":
    main()
