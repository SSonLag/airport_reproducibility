#!/usr/bin/env python3
"""Phase-B Oracle upper-bound comparison (O1--O8).

This is a post-analysis script.  It does not train or refit any forecaster and
does not rebuild reconciliation forecasts.  It consumes the registered
forecaster x horizon x method diagnostic panel produced by
``run_phase_b_detailed_analysis.py`` and compares four policies on the same
336 forecaster-horizon conditions:

* OMS: test-outcome upper bound; never deployable.
* CLES: calibration Airport-WAPE winner, with Base included.
* SAS: positive/stable MSESS and WAPE evidence.
* Always MinT-S: unconditional reconciliation baseline.

Outputs cover policy gain, Oracle regret, exact and tie-aware action matches,
Base-vs-Reconcile confusion matrices, family matches, regret decomposition,
regret distributions, forecaster/horizon-block subgroups, and a paired
horizon-cluster bootstrap for the Oracle gap.

The practical tie rule is important: gains within 1e-10 of Base are treated
as operational ties and resolve to Base.  Strict canonical action matches and
OMS-equivalent (tie-aware) matches are both reported.
"""

from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/phase_b_oracle_matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "phase_b" / "detailed_analysis"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "phase_b" / "oracle_comparison"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.evaluation.wape import wape_ratio
from src.evaluation.reconciliation_selection import (
    ACTION_ORDER, METHOD_ORDER, WAPE_TIE_TOLERANCE,
    action_sort_key, tied_actions, add_alignment_percentile, choose_sas,
)

POLICY_ORDER = ("OMS", "CLES", "SAS", "Always MinT-S")
REFERENCE_GAINS = {
    "OMS": 0.002253863207374475,
    "CLES": 0.0010795203536140402,
    "SAS": 0.0010592742826436236,
    "Always MinT-S": 0.0004630794921468513,
}
REQUIRED_COLUMNS = {
    "Base Forecaster",
    "Forecaster Family",
    "Horizon",
    "Horizon Group",
    "Reconciliation",
    "Calibration MSESS",
    "Calibration Airport WAPE Gain",
    "Positive MSESS Windows",
    "Positive WAPE Windows",
    "Test Base Airport Absolute Error",
    "Test Reconciled Airport Absolute Error",
    "Test Airport Absolute Actual",
    "Future Airport WAPE Gain",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnostic-panel",
        type=Path,
        default=DEFAULT_INPUT_DIR / "diagnostic_panel_forecaster_horizon_method.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tie-tolerance", type=float, default=WAPE_TIE_TOLERANCE)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--reference-tolerance", type=float, default=5e-6)
    parser.add_argument(
        "--strict-reference-check",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail if the four aggregate policy gains drift from the registered Phase-B values.",
    )
    parser.add_argument(
        "--plots",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    if not np.isfinite(args.tie_tolerance) or args.tie_tolerance < 0:
        parser.error("--tie-tolerance must be finite and non-negative")
    if args.bootstrap_reps < 200:
        parser.error("--bootstrap-reps must be at least 200")
    if args.reference_tolerance <= 0:
        parser.error("--reference-tolerance must be positive")
    return args


def method_family(method: str) -> str:
    if method == "Base":
        return "Base"
    if method == "Bottom-Up":
        return "Bottom-Up"
    if method in {"TDGSA", "TDGSF", "TDFP"}:
        return "Top-down"
    if method in {"OLS", "WLS", "MinT-S", "NSeries"}:
        return "Optimal/variance-based"
    if method in {"LR8", "LR16", "LR32"}:
        return "Low-rank"
    raise ValueError(f"Unknown reconciliation method: {method}")


def validate_panel(panel: pd.DataFrame) -> dict[str, Any]:
    missing = sorted(REQUIRED_COLUMNS.difference(panel.columns))
    if missing:
        raise ValueError(f"Diagnostic panel is missing required columns: {missing}")
    keys = ["Base Forecaster", "Horizon", "Reconciliation"]
    duplicate_count = int(panel.duplicated(keys).sum())
    if duplicate_count:
        raise ValueError(f"Diagnostic panel has {duplicate_count} duplicate condition-method rows")
    methods = set(panel["Reconciliation"].astype(str))
    missing_methods = sorted(set(METHOD_ORDER).difference(methods))
    extra_methods = sorted(methods.difference(METHOD_ORDER))
    if missing_methods or extra_methods:
        raise ValueError(
            f"Method contract mismatch; missing={missing_methods}, extra={extra_methods}"
        )
    conditions = panel[["Base Forecaster", "Horizon"]].drop_duplicates()
    method_counts = panel.groupby(["Base Forecaster", "Horizon"])["Reconciliation"].nunique()
    if not method_counts.eq(len(METHOD_ORDER)).all():
        bad = method_counts.loc[~method_counts.eq(len(METHOD_ORDER))]
        raise ValueError(f"Incomplete method coverage:\n{bad.to_string()}")
    invariant_columns = [
        "Forecaster Family",
        "Horizon Group",
        "Test Base Airport Absolute Error",
        "Test Airport Absolute Actual",
    ]
    for column in invariant_columns:
        counts = panel.groupby(["Base Forecaster", "Horizon"])[column].nunique(dropna=False)
        if not counts.eq(1).all():
            raise ValueError(f"Condition-invariant column varies within condition: {column}")
    numerical = [
        "Calibration Airport WAPE Gain",
        "Test Base Airport Absolute Error",
        "Test Reconciled Airport Absolute Error",
        "Test Airport Absolute Actual",
        "Future Airport WAPE Gain",
    ]
    if not np.isfinite(panel[numerical].to_numpy(dtype=float)).all():
        raise ValueError("Diagnostic panel has non-finite required numerical values")
    # A zero Base SSE produces undefined MSESS; SAS rejects that candidate.
    # Undefined alignment must not block CLES or OMS, which use WAPE alone.
    if np.isinf(panel["Calibration MSESS"].to_numpy(dtype=float)).any():
        raise ValueError("Calibration MSESS must be finite or NaN")
    if (panel["Test Airport Absolute Actual"] <= 0).any():
        raise ValueError("All condition denominators must be positive")
    return {
        "rows": len(panel),
        "forecasters": int(panel["Base Forecaster"].nunique()),
        "horizons": int(panel["Horizon"].nunique()),
        "conditions": len(conditions),
        "methods": len(methods),
        "duplicate_condition_method_rows": duplicate_count,
    }


def method_row(condition: pd.DataFrame, method: str) -> pd.Series | None:
    if method == "Base":
        return None
    selected = condition.loc[condition["Reconciliation"].eq(method)]
    if len(selected) != 1:
        raise ValueError(f"Expected one row for method={method}, got {len(selected)}")
    return selected.iloc[0]


def policy_error(condition: pd.DataFrame, method: str) -> float:
    if method == "Base":
        return float(condition["Test Base Airport Absolute Error"].iloc[0])
    return float(method_row(condition, method)["Test Reconciled Airport Absolute Error"])


def policy_calibration_fields(condition: pd.DataFrame, method: str) -> tuple[float, float]:
    row = method_row(condition, method)
    if row is None:
        return 0.0, 0.0
    return float(row["Calibration Airport WAPE Gain"]), float(row["Calibration MSESS"])


def condition_regret(
    policy_error_value: float,
    oracle_error_value: float,
    denominator: float,
    tolerance: float,
) -> tuple[float, float]:
    difference = policy_error_value - oracle_error_value
    if difference <= denominator * tolerance:
        return 0.0, 0.0
    return float(difference), float(difference / denominator)


def build_decisions(panel: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    validate_panel(panel)
    rows: list[dict[str, Any]] = []
    grouped = panel.groupby(["Base Forecaster", "Horizon"], sort=False)
    for (forecaster, horizon), condition in grouped:
        condition = condition.sort_values(
            "Reconciliation",
            key=lambda values: values.map(action_sort_key),
        ).reset_index(drop=True)
        base_error = float(condition["Test Base Airport Absolute Error"].iloc[0])
        denominator = float(condition["Test Airport Absolute Actual"].iloc[0])
        family = str(condition["Forecaster Family"].iloc[0])
        horizon_block = str(condition["Horizon Group"].iloc[0])

        oracle_method, oracle_ties, oracle_gain = tied_actions(
            condition, "Future Airport WAPE Gain", tolerance
        )
        cles_method, calibration_ties, _ = tied_actions(
            condition, "Calibration Airport WAPE Gain", tolerance
        )
        sas_method, sas_score = choose_sas(condition, tolerance)
        selections = {
            "OMS": oracle_method,
            "CLES": cles_method,
            "SAS": sas_method,
            "Always MinT-S": "MinT-S",
        }
        oracle_error = policy_error(condition, oracle_method)
        oracle_families = tuple(sorted({method_family(action) for action in oracle_ties}))

        for policy in POLICY_ORDER:
            selected_method = selections[policy]
            selected_error = policy_error(condition, selected_method)
            calibration_gain, calibration_nam = policy_calibration_fields(
                condition, selected_method
            )
            regret_abs, regret_wape = condition_regret(
                selected_error, oracle_error, denominator, tolerance
            )
            selected_is_reconcile = selected_method != "Base"
            oracle_is_reconcile = oracle_method != "Base"
            tie_aware_match = selected_method in oracle_ties
            selected_family = method_family(selected_method)
            family_tie_match = selected_family in oracle_families
            if tie_aware_match:
                regret_type = "Exact/oracle-equivalent"
            elif not oracle_is_reconcile and selected_is_reconcile:
                regret_type = "False reconcile"
            elif oracle_is_reconcile and not selected_is_reconcile:
                regret_type = "Missed reconcile"
            elif oracle_is_reconcile and selected_is_reconcile:
                regret_type = "Wrong method"
            else:
                regret_type = "Exact/oracle-equivalent"
            future_gain = (base_error - selected_error) / denominator
            rows.append(
                {
                    "Policy": policy,
                    "Base Forecaster": forecaster,
                    "Forecaster Family": family,
                    "Horizon": int(horizon),
                    "Horizon Block": horizon_block,
                    "Selected Method": selected_method,
                    "Selected Family": selected_family,
                    "Applied": selected_is_reconcile,
                    "Selection Score": sas_score if policy == "SAS" else np.nan,
                    "Selected Calibration WAPE Gain": calibration_gain,
                    "Selected Calibration MSESS": calibration_nam,
                    "Base Absolute Error": base_error,
                    "Policy Absolute Error": selected_error,
                    "Absolute Actual": denominator,
                    "Policy Airport WAPE Gain": future_gain,
                    "Negative Transfer": bool(selected_is_reconcile and future_gain < -tolerance),
                    "Oracle Method": oracle_method,
                    "Oracle Family": method_family(oracle_method),
                    "OMS Acceptable Actions": "|".join(oracle_ties),
                    "OMS Acceptable Families": "|".join(oracle_families),
                    "OMS Airport WAPE Gain": oracle_gain,
                    "OMS Absolute Error": oracle_error,
                    "Exact Method Match": selected_method == oracle_method,
                    "OMS-equivalent Method Match": tie_aware_match,
                    "Exact Family Match": selected_family == method_family(oracle_method),
                    "OMS-equivalent Family Match": family_tie_match,
                    "OMS Reconcile": oracle_is_reconcile,
                    "Policy Reconcile": selected_is_reconcile,
                    "Regret Type": regret_type,
                    "Condition OMS Regret Absolute": regret_abs,
                    "Condition OMS Regret WAPE": regret_wape,
                    "Calibration Acceptable Actions": (
                        "|".join(calibration_ties) if policy == "CLES" else ""
                    ),
                }
            )
    decisions = pd.DataFrame(rows)
    expected = panel[["Base Forecaster", "Horizon"]].drop_duplicates().shape[0] * len(
        POLICY_ORDER
    )
    if len(decisions) != expected:
        raise RuntimeError(f"Decision coverage mismatch: {len(decisions)} != {expected}")
    return decisions


def safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else np.nan


def summarize_policy(group: pd.DataFrame) -> dict[str, Any]:
    base_total = float(group["Base Absolute Error"].sum())
    policy_total = float(group["Policy Absolute Error"].sum())
    oracle_total = float(group["OMS Absolute Error"].sum())
    actual_total = float(group["Absolute Actual"].sum())
    applied = group["Applied"]
    return {
        "Policy": str(group["Policy"].iloc[0]),
        "Conditions": len(group),
        "Applied Conditions": int(applied.sum()),
        "Coverage": float(applied.mean()),
        "Policy Airport WAPE": wape_ratio(policy_total, actual_total),
        "Policy Airport WAPE Gain": wape_ratio(base_total - policy_total, actual_total),
        "OMS Airport WAPE Gain": wape_ratio(base_total - oracle_total, actual_total),
        "OMS Regret": wape_ratio(group["Condition OMS Regret Absolute"].sum(), actual_total),
        "Exact Method Match Rate": float(group["Exact Method Match"].mean()),
        "OMS-equivalent Method Match Rate": float(
            group["OMS-equivalent Method Match"].mean()
        ),
        "Exact Family Match Rate": float(group["Exact Family Match"].mean()),
        "OMS-equivalent Family Match Rate": float(
            group["OMS-equivalent Family Match"].mean()
        ),
        "Base/Reconcile Accuracy": float(
            group["Policy Reconcile"].eq(group["OMS Reconcile"]).mean()
        ),
        "Negative-transfer Rate (Applied)": (
            float(group.loc[applied, "Negative Transfer"].mean()) if applied.any() else 0.0
        ),
        "Negative-transfer Conditions": int(group["Negative Transfer"].sum()),
    }


def policy_summary(decisions: pd.DataFrame) -> pd.DataFrame:
    rows = [summarize_policy(group) for _, group in decisions.groupby("Policy", sort=False)]
    result = pd.DataFrame(rows)
    result["Policy"] = pd.Categorical(result["Policy"], POLICY_ORDER, ordered=True)
    return result.sort_values("Policy").reset_index(drop=True)


def grouped_regret(decisions: pd.DataFrame, group_column: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (policy, subgroup), group in decisions.groupby(["Policy", group_column], sort=False):
        summary = summarize_policy(group)
        rows.append(
            {
                "Policy": policy,
                group_column: subgroup,
                **{key: value for key, value in summary.items() if key != "Policy"},
            }
        )
    return pd.DataFrame(rows)


def match_summary(decisions: pd.DataFrame, group_column: str) -> pd.DataFrame:
    columns = [
        "Exact Method Match",
        "OMS-equivalent Method Match",
        "Exact Family Match",
        "OMS-equivalent Family Match",
    ]
    return (
        decisions.groupby(["Policy", group_column], as_index=False)[columns]
        .mean()
        .rename(columns={column: f"{column} Rate" for column in columns})
    )


def confusion_metrics(group: pd.DataFrame) -> dict[str, Any]:
    truth = group["OMS Reconcile"].to_numpy(dtype=bool)
    predicted = group["Policy Reconcile"].to_numpy(dtype=bool)
    tp = int(np.count_nonzero(truth & predicted))
    fp = int(np.count_nonzero(~truth & predicted))
    tn = int(np.count_nonzero(~truth & ~predicted))
    fn = int(np.count_nonzero(truth & ~predicted))
    return {
        "TP Reconcile": tp,
        "FP False Reconcile": fp,
        "TN Keep Base": tn,
        "FN Missed Reconcile": fn,
        "Accuracy": safe_ratio(tp + tn, len(group)),
        "Precision Reconcile": safe_ratio(tp, tp + fp),
        "Recall Reconcile": safe_ratio(tp, tp + fn),
        "Specificity Keep Base": safe_ratio(tn, tn + fp),
        "F1 Reconcile": safe_ratio(2 * tp, 2 * tp + fp + fn),
    }


def confusion_tables(decisions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall_rows = []
    subgroup_rows = []
    for policy, group in decisions.groupby("Policy", sort=False):
        overall_rows.append({"Policy": policy, **confusion_metrics(group)})
        for forecaster, subgroup in group.groupby("Base Forecaster", sort=False):
            subgroup_rows.append(
                {
                    "Policy": policy,
                    "Base Forecaster": forecaster,
                    **confusion_metrics(subgroup),
                }
            )
    return pd.DataFrame(overall_rows), pd.DataFrame(subgroup_rows)


def family_match_table(decisions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for policy, group in decisions.groupby("Policy", sort=False):
        crosstab = pd.crosstab(group["Oracle Family"], group["Selected Family"])
        for oracle_family in sorted(group["Oracle Family"].unique()):
            total = int((group["Oracle Family"] == oracle_family).sum())
            exact = int(
                (
                    (group["Oracle Family"] == oracle_family)
                    & (group["Selected Family"] == oracle_family)
                ).sum()
            )
            rows.append(
                {
                    "Policy": policy,
                    "Oracle Family": oracle_family,
                    "Oracle Conditions": total,
                    "Exact Family Matches": exact,
                    "Conditional Family Match Rate": safe_ratio(exact, total),
                    "Selected Family Distribution": json.dumps(
                        crosstab.loc[oracle_family].to_dict() if oracle_family in crosstab.index else {},
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                }
            )
    return pd.DataFrame(rows)


def regret_decomposition(decisions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (policy, regret_type), group in decisions.groupby(["Policy", "Regret Type"], sort=False):
        policy_all = decisions.loc[decisions["Policy"].eq(policy)]
        total_actual = float(policy_all["Absolute Actual"].sum())
        absolute_regret = float(group["Condition OMS Regret Absolute"].sum())
        total_policy_regret = float(policy_all["Condition OMS Regret Absolute"].sum())
        rows.append(
            {
                "Policy": policy,
                "Regret Type": regret_type,
                "Conditions": len(group),
                "Condition Share": len(group) / len(policy_all),
                "Absolute Error Regret": absolute_regret,
                "Global WAPE Regret Contribution": absolute_regret / total_actual,
                "Share of Policy Regret": safe_ratio(absolute_regret, total_policy_regret),
            }
        )
    return pd.DataFrame(rows)


def regret_distribution(decisions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for policy, group in decisions.groupby("Policy", sort=False):
        values = group["Condition OMS Regret WAPE"].to_numpy(dtype=float)
        q95 = float(np.quantile(values, 0.95))
        worst_count = max(1, int(np.ceil(0.05 * len(values))))
        worst = np.sort(values)[-worst_count:]
        negative = group.loc[group["Negative Transfer"]]
        rows.append(
            {
                "Policy": policy,
                "Mean Condition Regret": float(values.mean()),
                "Median Condition Regret": float(np.median(values)),
                "Q75 Condition Regret": float(np.quantile(values, 0.75)),
                "Q90 Condition Regret": float(np.quantile(values, 0.90)),
                "Q95 Condition Regret": q95,
                "Worst 5% Mean Regret": float(worst.mean()) if len(worst) else 0.0,
                "Maximum Condition Regret": float(values.max()),
                "Zero/Practical-tie Regret Rate": float(np.mean(values == 0)),
                "Negative-transfer Conditions": len(negative),
                "Mean Regret in Negative-transfer Conditions": (
                    float(negative["Condition OMS Regret WAPE"].mean())
                    if len(negative)
                    else 0.0
                ),
            }
        )
    return pd.DataFrame(rows)


def horizon_cluster_bootstrap(
    decisions: pd.DataFrame,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    horizons = np.sort(decisions["Horizon"].unique())
    rows = []
    for policy, group in decisions.groupby("Policy", sort=False):
        indexed = {horizon: frame for horizon, frame in group.groupby("Horizon")}
        observed = float(
            group["Condition OMS Regret Absolute"].sum()
            / group["Absolute Actual"].sum()
        )
        samples = np.empty(repetitions, dtype=float)
        for repeat in range(repetitions):
            selected_horizons = rng.choice(horizons, size=len(horizons), replace=True)
            numerator = 0.0
            denominator = 0.0
            for horizon in selected_horizons:
                block = indexed[int(horizon)]
                numerator += float(block["Condition OMS Regret Absolute"].sum())
                denominator += float(block["Absolute Actual"].sum())
            samples[repeat] = numerator / denominator
        rows.append(
            {
                "Policy": policy,
                "Observed OMS Regret": observed,
                "Bootstrap Median": float(np.quantile(samples, 0.50)),
                "Bootstrap CI 90 Lower": float(np.quantile(samples, 0.05)),
                "Bootstrap CI 90 Upper": float(np.quantile(samples, 0.95)),
                "Bootstrap CI 95 Lower": float(np.quantile(samples, 0.025)),
                "Bootstrap CI 95 Upper": float(np.quantile(samples, 0.975)),
                "Horizon Clusters": len(horizons),
                "Bootstrap Repetitions": repetitions,
            }
        )
    return pd.DataFrame(rows)


def reference_audit(
    summary: pd.DataFrame,
    tolerance: float,
    strict: bool,
) -> pd.DataFrame:
    rows = []
    for policy, expected in REFERENCE_GAINS.items():
        selected = summary.loc[summary["Policy"].astype(str).eq(policy)]
        if len(selected) != 1:
            raise RuntimeError(f"Policy missing from summary: {policy}")
        actual = float(selected["Policy Airport WAPE Gain"].iloc[0])
        difference = actual - expected
        passed = abs(difference) <= tolerance
        rows.append(
            {
                "Policy": policy,
                "Registered Gain": expected,
                "Recomputed Gain": actual,
                "Difference": difference,
                "Tolerance": tolerance,
                "Pass": passed,
            }
        )
    audit = pd.DataFrame(rows)
    if strict and not audit["Pass"].all():
        raise RuntimeError(f"Registered policy gain check failed:\n{audit.to_string(index=False)}")
    return audit


def create_figures(
    output_dir: Path,
    summary: pd.DataFrame,
    regret_forecaster: pd.DataFrame,
    decomposition: pd.DataFrame,
    decisions: pd.DataFrame,
) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="talk")
    deployable = summary.loc[summary["Policy"].astype(str).ne("OMS")].copy()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    sns.barplot(
        data=summary,
        x="Policy",
        y="Policy Airport WAPE Gain",
        order=POLICY_ORDER,
        ax=axes[0],
        color="#4C78A8",
    )
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].set_title("Policy gain")
    sns.barplot(
        data=deployable,
        x="Policy",
        y="OMS Regret",
        order=POLICY_ORDER[1:],
        ax=axes[1],
        color="#F58518",
    )
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].set_title("Gap to Oracle")
    fig.tight_layout()
    fig.savefig(figure_dir / "figure_o1_policy_gain_and_oracle_regret.png", dpi=220)
    plt.close(fig)

    match_long = deployable.melt(
        id_vars="Policy",
        value_vars=[
            "Exact Method Match Rate",
            "Base/Reconcile Accuracy",
            "Exact Family Match Rate",
        ],
        var_name="Agreement Metric",
        value_name="Rate",
    )
    fig, ax = plt.subplots(figsize=(13, 7))
    sns.barplot(data=match_long, x="Policy", y="Rate", hue="Agreement Metric", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Oracle agreement: exact action, binary decision, and family")
    fig.tight_layout()
    fig.savefig(figure_dir / "figure_o2_oracle_agreement.png", dpi=220)
    plt.close(fig)

    heat = regret_forecaster.pivot(
        index="Base Forecaster", columns="Policy", values="OMS Regret"
    ).reindex(columns=POLICY_ORDER[1:])
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(heat, cmap="Reds", annot=True, fmt=".4f", linewidths=0.3, ax=ax)
    ax.set_title("Oracle regret by forecaster")
    fig.tight_layout()
    fig.savefig(figure_dir / "figure_o3_regret_by_forecaster.png", dpi=220)
    plt.close(fig)

    plotted = decomposition.loc[
        decomposition["Policy"].isin(POLICY_ORDER[1:])
        & ~decomposition["Regret Type"].eq("Exact/oracle-equivalent")
    ]
    stacked = plotted.pivot(
        index="Policy", columns="Regret Type", values="Global WAPE Regret Contribution"
    ).fillna(0).reindex(POLICY_ORDER[1:])
    fig, ax = plt.subplots(figsize=(11, 7))
    stacked.plot(kind="bar", stacked=True, ax=ax, colormap="Set2")
    ax.set_ylabel("Global WAPE regret contribution")
    ax.set_title("Oracle regret decomposition")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(figure_dir / "figure_o4_regret_decomposition.png", dpi=220)
    plt.close(fig)

    distribution = decisions.loc[decisions["Policy"].isin(POLICY_ORDER[1:])]
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.ecdfplot(
        data=distribution,
        x="Condition OMS Regret WAPE",
        hue="Policy",
        hue_order=POLICY_ORDER[1:],
        ax=ax,
    )
    ax.set_title("Condition-level Oracle regret distribution")
    fig.tight_layout()
    fig.savefig(figure_dir / "figure_o5_regret_ecdf.png", dpi=220)
    plt.close(fig)


def format_number(value: float, digits: int = 6) -> str:
    return "NA" if not np.isfinite(value) else f"{value:.{digits}f}"


def write_report(
    output_dir: Path,
    summary: pd.DataFrame,
    confusion: pd.DataFrame,
    decomposition: pd.DataFrame,
    distribution: pd.DataFrame,
    bootstrap: pd.DataFrame,
    tie_tolerance: float,
) -> None:
    lines = [
        "# Phase-B Oracle comparison report",
        "",
        "OMS is a test-informed analytical upper bound, not a deployable policy.",
        f"Practical ties within {tie_tolerance:.1e} WAPE gain resolve to Base.",
        "",
        "## O1/O2 — Policy gain and Oracle regret",
        "",
        "| Policy | Gain | Oracle regret | Coverage | Exact match | Base/Reconcile accuracy | Negative transfer |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['Policy']} | {format_number(row['Policy Airport WAPE Gain'])} | "
            f"{format_number(row['OMS Regret'])} | {format_number(row['Coverage'], 3)} | "
            f"{format_number(row['Exact Method Match Rate'], 3)} | "
            f"{format_number(row['Base/Reconcile Accuracy'], 3)} | "
            f"{format_number(row['Negative-transfer Rate (Applied)'], 3)} |"
        )
    lines.extend(
        [
            "",
            "## O4 — Base vs Reconcile confusion",
            "",
            "| Policy | TP | FP | TN | FN | Accuracy | Precision | Recall |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in confusion.iterrows():
        lines.append(
            f"| {row['Policy']} | {int(row['TP Reconcile'])} | "
            f"{int(row['FP False Reconcile'])} | {int(row['TN Keep Base'])} | "
            f"{int(row['FN Missed Reconcile'])} | {format_number(row['Accuracy'], 3)} | "
            f"{format_number(row['Precision Reconcile'], 3)} | "
            f"{format_number(row['Recall Reconcile'], 3)} |"
        )
    lines.extend(
        [
            "",
            "## O6 — Regret decomposition",
            "",
            "| Policy | Failure type | Conditions | WAPE contribution | Share of policy regret |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for _, row in decomposition.iterrows():
        if row["Regret Type"] == "Exact/oracle-equivalent":
            continue
        lines.append(
            f"| {row['Policy']} | {row['Regret Type']} | {int(row['Conditions'])} | "
            f"{format_number(row['Global WAPE Regret Contribution'])} | "
            f"{format_number(row['Share of Policy Regret'], 3)} |"
        )
    lines.extend(
        [
            "",
            "## O7 — Condition-level regret distribution",
            "",
            "| Policy | Median | Q90 | Q95 | Worst 5% mean | Maximum |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in distribution.iterrows():
        lines.append(
            f"| {row['Policy']} | {format_number(row['Median Condition Regret'])} | "
            f"{format_number(row['Q90 Condition Regret'])} | "
            f"{format_number(row['Q95 Condition Regret'])} | "
            f"{format_number(row['Worst 5% Mean Regret'])} | "
            f"{format_number(row['Maximum Condition Regret'])} |"
        )
    lines.extend(
        [
            "",
            "## O8 — Paired horizon-cluster bootstrap",
            "",
            "| Policy | Observed gap | 90% CI | 95% CI |",
            "|---|---:|---:|---:|",
        ]
    )
    for _, row in bootstrap.iterrows():
        lines.append(
            f"| {row['Policy']} | {format_number(row['Observed OMS Regret'])} | "
            f"[{format_number(row['Bootstrap CI 90 Lower'])}, {format_number(row['Bootstrap CI 90 Upper'])}] | "
            f"[{format_number(row['Bootstrap CI 95 Lower'])}, {format_number(row['Bootstrap CI 95 Upper'])}] |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "- OMS sees locked-test truth and is never deployable.",
            "- Exact canonical matches use deterministic tie-breaking; tie-aware matches are also reported.",
            "- Base-vs-Reconcile accuracy separates decision failure from method-choice failure.",
            "- Bootstrap intervals quantify the retrospective Oracle gap, not prospective deployable superiority.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "python scripts/evaluation/run_phase_b_oracle_comparison.py",
            "```",
        ]
    )
    (output_dir / "oracle_comparison_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def save_outputs(
    args: argparse.Namespace,
    panel_audit: dict[str, Any],
    decisions: pd.DataFrame,
) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = policy_summary(decisions)
    regret_forecaster = grouped_regret(decisions, "Base Forecaster")
    regret_horizon = grouped_regret(decisions, "Horizon Block")
    match_forecaster = match_summary(decisions, "Base Forecaster")
    match_horizon = match_summary(decisions, "Horizon Block")
    confusion, confusion_forecaster = confusion_tables(decisions)
    family = family_match_table(decisions)
    decomposition = regret_decomposition(decisions)
    distribution = regret_distribution(decisions)
    bootstrap = horizon_cluster_bootstrap(decisions, args.bootstrap_reps, args.seed)
    audit = reference_audit(
        summary,
        tolerance=args.reference_tolerance,
        strict=args.strict_reference_check,
    )

    outputs = {
        "oracle_condition_decisions.csv": decisions,
        "oracle_policy_summary.csv": summary,
        "oracle_regret_by_forecaster.csv": regret_forecaster,
        "oracle_regret_by_horizon_block.csv": regret_horizon,
        "oracle_match_by_forecaster.csv": match_forecaster,
        "oracle_match_by_horizon_block.csv": match_horizon,
        "oracle_base_reconcile_confusion.csv": confusion,
        "oracle_base_reconcile_confusion_by_forecaster.csv": confusion_forecaster,
        "oracle_family_match.csv": family,
        "oracle_regret_decomposition.csv": decomposition,
        "oracle_regret_distribution_summary.csv": distribution,
        "oracle_gap_horizon_cluster_bootstrap.csv": bootstrap,
        "oracle_reference_value_audit.csv": audit,
    }
    for filename, frame in outputs.items():
        frame.to_csv(args.output_dir / filename, index=False)
    write_report(
        args.output_dir,
        summary,
        confusion,
        decomposition,
        distribution,
        bootstrap,
        args.tie_tolerance,
    )
    if args.plots:
        create_figures(
            args.output_dir,
            summary,
            regret_forecaster,
            decomposition,
            decisions,
        )

    manifest = {
        "analysis": "phase_b_oracle_comparison",
        "notion_spec": "https://app.notion.com/p/Phase-B-07-Oracle-3cf1ae7d85118160bd86dafcf038a2c6",
        "diagnostic_panel": str(args.diagnostic_panel),
        "output_dir": str(args.output_dir),
        "training_performed": False,
        "forecast_reconciliation_rebuilt": False,
        "policies": list(POLICY_ORDER),
        "method_order": list(METHOD_ORDER),
        "method_family_contract": {
            method: method_family(method) for method in ACTION_ORDER
        },
        "tie_tolerance": args.tie_tolerance,
        "selector_implementation": "src.evaluation.reconciliation_selection",
        "tie_break": "Base first for practical ties; otherwise METHOD_ORDER",
        "bootstrap": {
            "type": "paired horizon-cluster bootstrap",
            "clusters": panel_audit["horizons"],
            "repetitions": args.bootstrap_reps,
            "seed": args.seed,
        },
        "coverage": panel_audit,
        "registered_gain_check_passed": bool(audit["Pass"].all()),
        "outputs": sorted([*outputs.keys(), "oracle_comparison_report.md"]),
    }
    if args.plots:
        manifest["figures"] = sorted(
            path.name for path in (args.output_dir / "figures").glob("*.png")
        )
    (args.output_dir / "oracle_comparison_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> int:
    args = parse_args()
    panel = pd.read_csv(args.diagnostic_panel)
    panel = panel.rename(columns={
        "Calibration NAM": "Calibration MSESS",
        "Positive NAM Windows": "Positive MSESS Windows",
        "Window Mean NAM": "Window Mean MSESS",
        "Window Minimum NAM": "Window Minimum MSESS",
    })
    panel_audit = validate_panel(panel)
    decisions = build_decisions(panel, args.tie_tolerance)
    manifest = save_outputs(args, panel_audit, decisions)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
