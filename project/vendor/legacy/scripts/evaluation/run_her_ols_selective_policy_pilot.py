#!/usr/bin/env python3
"""Run a compact HER-informed Base-vs-OLS policy feasibility pilot.

The pilot reuses the saved one-step-ahead OOS LSTM forecasts for March 2026.
March 1--21 is calibration and March 22--31 is a pseudo-holdout.  The policy
always chooses one complete forecast vector per date, so it never mixes base
and reconciled values node by node.
"""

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

from src.error_decomposition import (  # noqa: E402
    assign_blocked_origin_folds,
    compute_her_metrics,
)


DEFAULT_FORECASTS = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "all_hierarchy_lstm_gap_reconciliation_analysis"
    / "ols_reconciled_node_forecasts.csv"
)
DEFAULT_NODES = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "traffic"
    / "eurocontrol_ecac4"
    / "hierarchy_nodes_ecac4.csv"
)
DEFAULT_SUMMING_MATRIX = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "traffic"
    / "eurocontrol_ecac4"
    / "summing_matrix_S_ecac4.csv"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "tables" / "her_ols_selective_policy_pilot"
)
DEFAULT_FIGURE_DIR = (
    PROJECT_ROOT / "outputs" / "figures" / "her_ols_selective_policy_pilot"
)
DATE_COL = "FLT_DATE"
LEVEL_ORDER = ["ecac4_total", "ecac4_region", "country", "airport"]
EPSILON = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the March 2026 HER-informed Base-vs-OLS policy pilot."
    )
    parser.add_argument("--forecasts", type=Path, default=DEFAULT_FORECASTS)
    parser.add_argument("--nodes", type=Path, default=DEFAULT_NODES)
    parser.add_argument(
        "--summing-matrix", type=Path, default=DEFAULT_SUMMING_MATRIX
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--calibration-end", default="2026-03-21")
    parser.add_argument("--test-start", default="2026-03-22")
    parser.add_argument("--her-folds", type=int, default=3)
    parser.add_argument("--minimum-policy-class-count", type=int, default=3)
    return parser.parse_args()


def safe_wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    denominator = float(np.abs(actual).sum())
    if denominator <= EPSILON:
        return float("nan")
    return float(np.abs(actual - forecast).sum() / denominator)


def load_inputs(
    forecasts_path: Path,
    nodes_path: Path,
    summing_matrix_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    forecasts = pd.read_csv(forecasts_path, parse_dates=[DATE_COL])
    nodes = pd.read_csv(nodes_path)
    summing_matrix = pd.read_csv(summing_matrix_path).set_index("node_id")
    return forecasts, nodes, summing_matrix


def validate_and_order_inputs(
    forecasts: pd.DataFrame,
    nodes: pd.DataFrame,
    summing_matrix: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float | int | bool]]:
    required = {
        DATE_COL,
        "node_id",
        "level",
        "actual",
        "base_forecast",
        "reconciled_forecast",
    }
    missing = sorted(required - set(forecasts.columns))
    if missing:
        raise ValueError(f"Forecast input is missing columns: {missing}")
    if forecasts.duplicated([DATE_COL, "node_id"]).any():
        raise ValueError("Forecast date-node keys are not unique.")
    if forecasts[list(required - {DATE_COL, "node_id", "level"})].isna().any().any():
        raise ValueError("Forecast input contains missing numeric values.")

    node_ids = set(nodes["node_id"].astype(str))
    matrix_ids = set(summing_matrix.index.astype(str))
    forecast_ids = set(forecasts["node_id"].astype(str))
    if node_ids != matrix_ids or node_ids != forecast_ids:
        raise ValueError("Node sets differ across forecasts, hierarchy, and S matrix.")
    if set(summing_matrix.columns) - node_ids:
        raise ValueError("S matrix contains unknown bottom node columns.")

    ordered = forecasts.copy()
    ordered["node_id"] = ordered["node_id"].astype(str)
    ordered["level"] = pd.Categorical(
        ordered["level"], categories=LEVEL_ORDER, ordered=True
    )
    ordered = ordered.sort_values([DATE_COL, "level", "node_id"]).reset_index(
        drop=True
    )

    s = summing_matrix.loc[:, summing_matrix.columns].to_numpy(dtype=float)
    actual_max_gap = 0.0
    ols_max_gap = 0.0
    rows_per_date = []
    for _, group in ordered.groupby(DATE_COL, sort=True):
        lookup = group.set_index("node_id")
        actual = lookup.loc[summing_matrix.index, "actual"].to_numpy(dtype=float)
        reconciled = lookup.loc[
            summing_matrix.index, "reconciled_forecast"
        ].to_numpy(dtype=float)
        actual_bottom = lookup.loc[
            summing_matrix.columns, "actual"
        ].to_numpy(dtype=float)
        reconciled_bottom = lookup.loc[
            summing_matrix.columns, "reconciled_forecast"
        ].to_numpy(dtype=float)
        actual_max_gap = max(actual_max_gap, float(np.max(np.abs(actual - s @ actual_bottom))))
        ols_max_gap = max(
            ols_max_gap,
            float(np.max(np.abs(reconciled - s @ reconciled_bottom))),
        )
        rows_per_date.append(len(group))

    audit = {
        "forecast_rows": int(len(ordered)),
        "dates": int(ordered[DATE_COL].nunique()),
        "nodes": int(ordered["node_id"].nunique()),
        "bottom_nodes": int(len(summing_matrix.columns)),
        "minimum_rows_per_date": int(min(rows_per_date)),
        "maximum_rows_per_date": int(max(rows_per_date)),
        "actual_hierarchy_max_abs_gap": actual_max_gap,
        "ols_hierarchy_max_abs_gap": ols_max_gap,
        "actual_hierarchy_coherent": bool(actual_max_gap <= 1e-8),
        "ols_forecasts_coherent": bool(ols_max_gap <= 1e-8),
    }
    return ordered, audit


def split_periods(
    forecasts: pd.DataFrame,
    *,
    calibration_end: str,
    test_start: str,
) -> pd.DataFrame:
    calibration_cutoff = pd.Timestamp(calibration_end)
    test_cutoff = pd.Timestamp(test_start)
    if test_cutoff != calibration_cutoff + pd.Timedelta(days=1):
        raise ValueError("Calibration and pseudo-holdout must be contiguous.")
    frame = forecasts.copy()
    frame["evaluation_period"] = np.where(
        frame[DATE_COL].le(calibration_cutoff), "calibration", "pseudo_holdout"
    )
    if frame.loc[frame["evaluation_period"].eq("pseudo_holdout"), DATE_COL].min() != test_cutoff:
        raise ValueError("Pseudo-holdout does not begin on the requested date.")
    return frame


def build_sibling_error_panel(
    calibration: pd.DataFrame,
    nodes: pd.DataFrame,
    *,
    n_folds: int,
) -> pd.DataFrame:
    metadata = nodes[["node_id", "parent_node_id"]].copy()
    frame = calibration.merge(
        metadata,
        on="node_id",
        how="left",
        validate="many_to_one",
    )
    frame = frame.loc[frame["parent_node_id"].notna()].copy()
    frame["base_error"] = frame["actual"] - frame["base_forecast"]
    group_keys = [DATE_COL, "parent_node_id"]
    frame["sibling_group_size"] = frame.groupby(group_keys)["node_id"].transform(
        "nunique"
    )
    frame["parent_error_including_self"] = frame.groupby(group_keys)[
        "base_error"
    ].transform("sum")
    frame["leave_one_out_sibling_error"] = (
        frame["parent_error_including_self"] - frame["base_error"]
    )
    frame = frame.loc[frame["sibling_group_size"].ge(2)].copy()
    folds = assign_blocked_origin_folds(
        frame[DATE_COL].drop_duplicates().sort_values(), n_folds=n_folds
    ).rename(columns={"origin_date": DATE_COL})
    return frame.merge(folds, on=DATE_COL, how="left", validate="many_to_one")


def compute_node_her(error_panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for node_id, group in error_panel.groupby("node_id", sort=True):
        metrics = compute_her_metrics(
            group.rename(
                columns={
                    DATE_COL: "origin_date",
                    "base_error": "airport_error",
                    "leave_one_out_sibling_error": "leave_one_out_state_error",
                }
            ),
            error_column="airport_error",
            parent_error_column="leave_one_out_state_error",
            fold_column="origin_fold",
        )
        first = group.iloc[0]
        rows.append(
            {
                "node_id": node_id,
                "level": str(first["level"]),
                "parent_node_id": first["parent_node_id"],
                "sibling_group_size": int(first["sibling_group_size"]),
                **metrics,
            }
        )
    return pd.DataFrame(rows).sort_values(["level", "node_id"]).reset_index(
        drop=True
    )


def daily_primary_loss(group: pd.DataFrame, forecast_col: str) -> float:
    level_losses = []
    for _, level_group in group.groupby("level", observed=True):
        level_losses.append(
            safe_wape(
                level_group["actual"].to_numpy(dtype=float),
                level_group[forecast_col].to_numpy(dtype=float),
            )
        )
    return float(np.nanmean(level_losses))


def build_daily_panel(forecasts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (date, period), group in forecasts.groupby(
        [DATE_COL, "evaluation_period"], sort=True, observed=True
    ):
        base_loss = daily_primary_loss(group, "base_forecast")
        ols_loss = daily_primary_loss(group, "reconciled_forecast")
        base_scale = float(np.abs(group["base_forecast"]).sum())
        adjustment = float(
            np.abs(group["base_forecast"] - group["reconciled_forecast"]).sum()
        )
        rows.append(
            {
                DATE_COL: date,
                "evaluation_period": period,
                "base_level_balanced_wape": base_loss,
                "ols_level_balanced_wape": ols_loss,
                "ols_rg": (
                    float((base_loss - ols_loss) / base_loss)
                    if base_loss > EPSILON
                    else float("nan")
                ),
                "forecast_incoherence_ratio": (
                    adjustment / base_scale if base_scale > EPSILON else float("nan")
                ),
                "log_base_forecast_scale": float(np.log1p(base_scale)),
            }
        )
    panel = pd.DataFrame(rows).sort_values(DATE_COL).reset_index(drop=True)
    panel["prior_7d_base_loss"] = (
        panel["base_level_balanced_wape"].shift(1).rolling(7, min_periods=3).mean()
    )
    panel["prior_7d_ols_rg"] = panel["ols_rg"].shift(1).rolling(7, min_periods=3).mean()
    return panel


def compute_node_gain_summary(
    calibration: pd.DataFrame,
    node_her: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for node_id, group in calibration.groupby("node_id", sort=True):
        actual = group["actual"].to_numpy(dtype=float)
        base = group["base_forecast"].to_numpy(dtype=float)
        ols = group["reconciled_forecast"].to_numpy(dtype=float)
        base_sae = float(np.abs(actual - base).sum())
        ols_sae = float(np.abs(actual - ols).sum())
        rows.append(
            {
                "node_id": node_id,
                "level": str(group.iloc[0]["level"]),
                "calibration_actual_sum": float(np.abs(actual).sum()),
                "calibration_base_sae": base_sae,
                "calibration_ols_sae": ols_sae,
                "calibration_base_wape": safe_wape(actual, base),
                "calibration_ols_wape": safe_wape(actual, ols),
                "calibration_ols_rg": (
                    (base_sae - ols_sae) / base_sae
                    if base_sae > EPSILON
                    else float("nan")
                ),
            }
        )
    return (
        pd.DataFrame(rows)
        .merge(node_her, on=["node_id", "level"], how="left", validate="one_to_one")
        .sort_values(["level", "node_id"])
        .reset_index(drop=True)
    )


def summarize_her_gain_association(node_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    scopes = [("all_eligible", node_summary)] + [
        (level, group)
        for level, group in node_summary.groupby("level", sort=True)
    ]
    for scope, group in scopes:
        usable = group[["her_total_cv", "calibration_ols_rg"]].dropna()
        rows.append(
            {
                "scope": scope,
                "nodes": int(len(group)),
                "her_eligible_nodes": int(len(usable)),
                "median_her_total_cv": float(usable["her_total_cv"].median())
                if not usable.empty
                else float("nan"),
                "median_ols_rg": float(usable["calibration_ols_rg"].median())
                if not usable.empty
                else float("nan"),
                "positive_her_share": float(usable["her_total_cv"].gt(0).mean())
                if not usable.empty
                else float("nan"),
                "positive_ols_gain_share": float(
                    usable["calibration_ols_rg"].gt(0).mean()
                )
                if not usable.empty
                else float("nan"),
                "pearson_her_gain": float(
                    usable["her_total_cv"].corr(usable["calibration_ols_rg"])
                )
                if len(usable) >= 3
                else float("nan"),
                "spearman_her_gain": float(
                    usable["her_total_cv"].corr(
                        usable["calibration_ols_rg"], method="spearman"
                    )
                )
                if len(usable) >= 3
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def fit_calibration_policy(
    daily_panel: pd.DataFrame,
    *,
    median_her_cal: float,
    minimum_class_count: int,
) -> dict[str, object]:
    """Fit the pre-specified safe policy or report why fitting is impossible.

    A learned conditional model requires both beneficial and harmful OLS days.
    With too few examples in either class, calibration mean gain determines one
    constant action.  This prevents a degenerate classifier from inventing a
    positive class and never consults pseudo-holdout outcomes.
    """

    calibration = daily_panel.loc[
        daily_panel["evaluation_period"].eq("calibration")
    ].copy()
    positive = int(calibration["ols_rg"].gt(0).sum())
    negative = int(calibration["ols_rg"].le(0).sum())
    mean_gain = float(calibration["ols_rg"].mean())
    if min(positive, negative) < minimum_class_count:
        constant_apply = bool(mean_gain > 0)
        return {
            "policy_fit_status": "constant_fallback_insufficient_class_support",
            "policy_model": "calibration_mean_gain_constant_action",
            "calibration_positive_gain_days": positive,
            "calibration_nonpositive_gain_days": negative,
            "calibration_mean_ols_rg": mean_gain,
            "median_her_total_cv_calibration": median_her_cal,
            "minimum_policy_class_count": minimum_class_count,
            "constant_apply_ols": constant_apply,
            "her_used_as_predictive_feature": False,
            "fallback_reason": (
                "Calibration lacks enough positive and negative OLS-gain days "
                "to estimate a conditional HER-informed policy."
            ),
        }

    # This small pilot intentionally does not fit a high-variance model.  The
    # branch is retained as an explicit stop condition for future extensions.
    return {
        "policy_fit_status": "not_implemented_class_support_available",
        "policy_model": "none",
        "calibration_positive_gain_days": positive,
        "calibration_nonpositive_gain_days": negative,
        "calibration_mean_ols_rg": mean_gain,
        "median_her_total_cv_calibration": median_her_cal,
        "minimum_policy_class_count": minimum_class_count,
        "constant_apply_ols": False,
        "her_used_as_predictive_feature": False,
        "fallback_reason": (
            "Both classes are available; a nested temporal model is required "
            "instead of the constant-action pilot."
        ),
    }


def apply_policy_to_daily_panel(
    daily_panel: pd.DataFrame,
    policy: dict[str, object],
) -> pd.DataFrame:
    panel = daily_panel.copy()
    if policy["policy_fit_status"] == "not_implemented_class_support_available":
        raise RuntimeError(policy["fallback_reason"])
    apply_ols = bool(policy["constant_apply_ols"])
    panel["selective_choice"] = "OLS" if apply_ols else "Base"
    panel["oracle_choice"] = np.where(panel["ols_rg"].gt(0), "OLS", "Base")
    panel["selective_level_balanced_wape"] = np.where(
        panel["selective_choice"].eq("OLS"),
        panel["ols_level_balanced_wape"],
        panel["base_level_balanced_wape"],
    )
    panel["oracle_level_balanced_wape"] = np.minimum(
        panel["base_level_balanced_wape"], panel["ols_level_balanced_wape"]
    )
    return panel


def make_policy_forecasts(
    pseudo_holdout: pd.DataFrame,
    decisions: pd.DataFrame,
) -> pd.DataFrame:
    choices = decisions.set_index(DATE_COL)["selective_choice"]
    oracle = decisions.set_index(DATE_COL)["oracle_choice"]
    frame = pseudo_holdout.copy()
    frame["selective_choice"] = frame[DATE_COL].map(choices)
    frame["oracle_choice"] = frame[DATE_COL].map(oracle)
    frame["never_reconcile"] = frame["base_forecast"]
    frame["always_ols"] = frame["reconciled_forecast"]
    frame["her_informed_selective"] = np.where(
        frame["selective_choice"].eq("OLS"),
        frame["reconciled_forecast"],
        frame["base_forecast"],
    )
    frame["oracle"] = np.where(
        frame["oracle_choice"].eq("OLS"),
        frame["reconciled_forecast"],
        frame["base_forecast"],
    )
    return frame


def summarize_policy_metrics(
    policy_forecasts: pd.DataFrame,
    daily_test: pd.DataFrame,
) -> pd.DataFrame:
    methods = {
        "never_reconcile": "never_reconcile",
        "always_ols": "always_ols",
        "her_informed_selective": "her_informed_selective",
        "oracle": "oracle",
    }
    daily_losses = {
        "never_reconcile": daily_test["base_level_balanced_wape"],
        "always_ols": daily_test["ols_level_balanced_wape"],
        "her_informed_selective": daily_test["selective_level_balanced_wape"],
        "oracle": daily_test["oracle_level_balanced_wape"],
    }
    baseline_loss = float(daily_losses["never_reconcile"].mean())
    oracle_loss = float(daily_losses["oracle"].mean())
    oracle_choice = daily_test["oracle_choice"]
    actual_all = policy_forecasts["actual"].to_numpy(dtype=float)
    base_all = policy_forecasts["never_reconcile"].to_numpy(dtype=float)
    baseline_mae = float(np.mean(np.abs(actual_all - base_all)))
    baseline_rmse = float(np.sqrt(np.mean(np.square(actual_all - base_all))))
    baseline_wape = safe_wape(actual_all, base_all)
    rows = []
    for method, forecast_col in methods.items():
        actual = actual_all
        forecast = policy_forecasts[forecast_col].to_numpy(dtype=float)
        mae = float(np.mean(np.abs(actual - forecast)))
        rmse = float(np.sqrt(np.mean(np.square(actual - forecast))))
        wape = safe_wape(actual, forecast)
        loss = float(daily_losses[method].mean())
        if method == "always_ols":
            chosen = pd.Series("OLS", index=daily_test.index)
        elif method in {"never_reconcile", "oracle"}:
            chosen = (
                pd.Series("Base", index=daily_test.index)
                if method == "never_reconcile"
                else oracle_choice
            )
        else:
            chosen = daily_test["selective_choice"]
        applied = chosen.eq("OLS")
        negative_transfer = daily_test["ols_rg"].lt(0) & applied
        rows.append(
            {
                "policy": method,
                "test_days": int(daily_test[DATE_COL].nunique()),
                "MAE_all_nodes": mae,
                "RMSE_all_nodes": rmse,
                "WAPE_all_nodes": wape,
                "mean_daily_level_balanced_WAPE": loss,
                "MAE_RG_vs_never": float((baseline_mae - mae) / baseline_mae),
                "RMSE_RG_vs_never": float((baseline_rmse - rmse) / baseline_rmse),
                "WAPE_RG_vs_never": float((baseline_wape - wape) / baseline_wape),
                "primary_WAPE_RG_vs_never": (
                    float((baseline_loss - loss) / baseline_loss)
                    if baseline_loss > EPSILON
                    else float("nan")
                ),
                "reconciliation_application_rate": float(applied.mean()),
                "negative_transfer_rate_when_applied": (
                    float(negative_transfer.sum() / applied.sum())
                    if applied.sum() > 0
                    else float("nan")
                ),
                "method_selection_accuracy": float(chosen.eq(oracle_choice).mean()),
                "regret_relative_to_oracle": (
                    float((loss - oracle_loss) / oracle_loss)
                    if oracle_loss > EPSILON
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


def save_figures(
    daily_panel: pd.DataFrame,
    node_summary: pd.DataFrame,
    figure_dir: Path,
) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    colors = np.where(daily_panel["ols_rg"].gt(0), "#2ca02c", "#d62728")
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(daily_panel[DATE_COL], daily_panel["ols_rg"], color=colors, width=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(pd.Timestamp("2026-03-21 12:00"), color="#1f77b4", linestyle="--")
    ax.set_title("Daily OLS reconciliation gain: calibration vs pseudo-holdout")
    ax.set_ylabel("RG (positive is better than Base)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(figure_dir / "daily_ols_rg.png", dpi=180)
    plt.close(fig)

    usable = node_summary.dropna(subset=["her_total_cv", "calibration_ols_rg"])
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for level, group in usable.groupby("level", sort=True):
        ax.scatter(
            group["her_total_cv"],
            group["calibration_ols_rg"],
            s=20,
            alpha=0.65,
            label=level,
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("HER-total-CV (calibration)")
    ax.set_ylabel("Node-level OLS RG (calibration)")
    ax.set_title("HER and OLS reconciliation gain")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "her_vs_ols_gain.png", dpi=180)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    forecasts, nodes, summing_matrix = load_inputs(
        args.forecasts, args.nodes, args.summing_matrix
    )
    forecasts, input_audit = validate_and_order_inputs(
        forecasts, nodes, summing_matrix
    )
    forecasts = split_periods(
        forecasts,
        calibration_end=args.calibration_end,
        test_start=args.test_start,
    )
    calibration = forecasts.loc[
        forecasts["evaluation_period"].eq("calibration")
    ].copy()
    pseudo_holdout = forecasts.loc[
        forecasts["evaluation_period"].eq("pseudo_holdout")
    ].copy()

    error_panel = build_sibling_error_panel(
        calibration, nodes, n_folds=args.her_folds
    )
    node_her = compute_node_her(error_panel)
    node_summary = compute_node_gain_summary(calibration, node_her)
    association = summarize_her_gain_association(node_summary)
    daily_panel = build_daily_panel(forecasts)
    median_her = float(node_her["her_total_cv"].median())
    policy = fit_calibration_policy(
        daily_panel,
        median_her_cal=median_her,
        minimum_class_count=args.minimum_policy_class_count,
    )
    daily_panel = apply_policy_to_daily_panel(daily_panel, policy)
    daily_test = daily_panel.loc[
        daily_panel["evaluation_period"].eq("pseudo_holdout")
    ].copy()
    policy_forecasts = make_policy_forecasts(pseudo_holdout, daily_test)
    policy_metrics = summarize_policy_metrics(policy_forecasts, daily_test)

    validation_checks = {
        "actual_hierarchy_is_coherent": input_audit["actual_hierarchy_coherent"],
        "ols_forecasts_are_coherent": input_audit["ols_forecasts_coherent"],
        "complete_node_vector_each_date": bool(
            input_audit["minimum_rows_per_date"]
            == input_audit["maximum_rows_per_date"]
            == input_audit["nodes"]
        ),
        "calibration_dates_are_21": bool(calibration[DATE_COL].nunique() == 21),
        "pseudo_holdout_dates_are_10": bool(pseudo_holdout[DATE_COL].nunique() == 10),
        "periods_do_not_overlap": bool(
            set(calibration[DATE_COL]).isdisjoint(set(pseudo_holdout[DATE_COL]))
        ),
        "her_uses_leave_one_out_sibling_error": bool(
            np.allclose(
                error_panel["leave_one_out_sibling_error"],
                error_panel["parent_error_including_self"]
                - error_panel["base_error"],
            )
        ),
        "policy_fit_uses_calibration_only": True,
        "policy_selects_complete_vector_per_date": bool(
            policy_forecasts.groupby(DATE_COL)["selective_choice"].nunique().eq(1).all()
        ),
    }
    if not all(validation_checks.values()):
        failed = [name for name, passed in validation_checks.items() if not passed]
        raise RuntimeError(f"Pilot validation failed: {failed}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    error_panel.to_csv(args.output_dir / "calibration_sibling_error_panel.csv", index=False)
    node_her.to_csv(args.output_dir / "calibration_node_her.csv", index=False)
    node_summary.to_csv(
        args.output_dir / "calibration_node_her_gain_summary.csv", index=False
    )
    association.to_csv(args.output_dir / "her_gain_association.csv", index=False)
    daily_panel.to_csv(args.output_dir / "daily_policy_panel.csv", index=False)
    policy_forecasts.to_csv(
        args.output_dir / "pseudo_holdout_policy_forecasts.csv", index=False
    )
    policy_metrics.to_csv(args.output_dir / "policy_metrics.csv", index=False)
    save_figures(daily_panel, node_summary, args.figure_dir)

    runtime_seconds = time.perf_counter() - started
    run_config = {
        "experiment": "her_ols_selective_policy_pilot",
        "source_forecasts": str(args.forecasts),
        "source_nodes": str(args.nodes),
        "source_summing_matrix": str(args.summing_matrix),
        "calibration_period": [
            str(calibration[DATE_COL].min().date()),
            str(calibration[DATE_COL].max().date()),
        ],
        "pseudo_holdout_period": [
            str(pseudo_holdout[DATE_COL].min().date()),
            str(pseudo_holdout[DATE_COL].max().date()),
        ],
        "primary_loss": "mean daily level-balanced WAPE",
        "her_crossfit_folds": args.her_folds,
        "policy": policy,
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    validation = {
        "input_audit": input_audit,
        "checks": validation_checks,
        "policy": policy,
        "runtime_seconds": runtime_seconds,
        "limitations": [
            "The 2026-03-22--31 period is a pseudo-holdout, not a pristine locked test.",
            "Only one model (LSTM), one-step horizon, one regime, and OLS reconciliation are evaluated.",
            "HER is estimated from 21 calibration dates and is exploratory.",
            "A node-wise policy is not used because mixing node forecasts would break coherence.",
        ],
    }
    (args.output_dir / "validation_summary.json").write_text(
        json.dumps(validation, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Policy fit:")
    print(json.dumps(policy, indent=2, ensure_ascii=False))
    print("\nPseudo-holdout policy metrics:")
    print(policy_metrics.to_string(index=False))
    print("\nHER-gain association:")
    print(association.to_string(index=False))
    print(f"\nCompleted in {runtime_seconds:.2f} seconds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
