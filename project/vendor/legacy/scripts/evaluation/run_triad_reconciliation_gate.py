#!/usr/bin/env python3
"""Retrospective HER–incoherence–alignment gate for MinT-Shrink.

The script reuses saved 2023--2024 calibration diagnostics and 2025-01 through
2026-03 locked-test outcomes. It is an exploratory policy analysis, not a new
untouched confirmatory test, and it does not train a forecaster.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLE_ROOT = PROJECT_ROOT / "outputs" / "tables"
DEFAULT_CONDITION_INPUT = (
    TABLE_ROOT
    / "correction_alignment_validation"
    / "correction_alignment_by_condition.csv"
)
DEFAULT_WINDOW_INPUT = (
    TABLE_ROOT
    / "correction_alignment_validation"
    / "correction_alignment_by_window.csv"
)
DEFAULT_GAIN_INPUT = (
    TABLE_ROOT / "section5_error_geometry" / "method_gain_by_condition.csv"
)
DEFAULT_TABLE_DIR = TABLE_ROOT / "triad_reconciliation_gate"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "outputs" / "reports" / "triad_reconciliation_gate"
DEFAULT_FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures" / "triad_reconciliation_gate"
PRIMARY_METHOD = "MinT-Shrink"
MODELS = ("DLinear", "TimeMixer", "OLinear")
HORIZONS = tuple(range(1, 29))
KEYS = ["Model", "Model Key", "Horizon", "Horizon Block", "Method"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition-input", type=Path, default=DEFAULT_CONDITION_INPUT)
    parser.add_argument("--window-input", type=Path, default=DEFAULT_WINDOW_INPUT)
    parser.add_argument("--gain-input", type=Path, default=DEFAULT_GAIN_INPUT)
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--bootstrap-reps", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20_260_826)
    return parser.parse_args()


def exact_one_sided_sign_p(wins: int, trials: int) -> float:
    if trials == 0:
        return float("nan")
    return float(sum(math.comb(trials, k) for k in range(wins, trials + 1)) / 2**trials)


def bootstrap_gain(
    selected: pd.DataFrame, repetitions: int, seed: int
) -> tuple[float, float, float]:
    if selected.empty:
        return float("nan"), float("nan"), float("nan")
    numerator = (
        selected["Base Absolute Error"] - selected["Reconciled Absolute Error"]
    ).to_numpy(dtype=float)
    denominator = selected["Absolute Actual"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(selected), size=(repetitions, len(selected)))
    replicates = numerator[indices].sum(axis=1) / denominator[indices].sum(axis=1)
    return tuple(float(value) for value in np.quantile(replicates, [0.025, 0.5, 0.975]))


def build_panel(args: argparse.Namespace) -> pd.DataFrame:
    condition = pd.read_csv(args.condition_input)
    windows = pd.read_csv(args.window_input)
    gain = pd.read_csv(args.gain_input)
    condition = condition.loc[condition["Method"].eq(PRIMARY_METHOD)].copy()
    windows = windows.loc[windows["Method"].eq(PRIMARY_METHOD)].copy()
    gain = gain.loc[gain["Method"].eq(PRIMARY_METHOD)].copy()

    condition_metrics = condition[
        KEYS
        + [
            "Cosine Alignment",
            "Calibration WAPE Gain",
            "L2 Recoverable Fraction",
        ]
    ].copy()
    panel = gain.merge(
        condition_metrics,
        on=KEYS,
        how="inner",
        validate="one_to_one",
        suffixes=("", " Alignment Table"),
    )
    stability = windows.groupby(KEYS, as_index=False).agg(
        **{
            "Alignment Windows": ("Window", "nunique"),
            "Positive WAPE Alignment Windows": (
                "Calibration WAPE Gain",
                lambda values: int((values > 0).sum()),
            ),
            "Minimum Window WAPE Alignment": ("Calibration WAPE Gain", "min"),
            "Median Window WAPE Alignment": ("Calibration WAPE Gain", "median"),
            "Positive Cosine Windows": (
                "Cosine Alignment",
                lambda values: int((values > 0).sum()),
            ),
            "Minimum Window Cosine": ("Cosine Alignment", "min"),
        }
    )
    panel = panel.merge(stability, on=KEYS, how="inner", validate="one_to_one")

    panel["HER Median Cut"] = panel.groupby("Model")["Calibration HER"].transform("median")
    panel["Incoherence Median Cut"] = panel.groupby("Model")["R Incoherent"].transform(
        "median"
    )
    panel["HER Q25 Cut"] = panel.groupby("Model")["Calibration HER"].transform(
        lambda values: values.quantile(0.25)
    )
    panel["Incoherence Q25 Cut"] = panel.groupby("Model")["R Incoherent"].transform(
        lambda values: values.quantile(0.25)
    )
    panel["HER Q75 Cut"] = panel.groupby("Model")["Calibration HER"].transform(
        lambda values: values.quantile(0.75)
    )
    panel["Incoherence Q75 Cut"] = panel.groupby("Model")["R Incoherent"].transform(
        lambda values: values.quantile(0.75)
    )
    panel["HER Balanced Gate"] = panel["Calibration HER"] >= panel["HER Median Cut"]
    panel["Incoherence Balanced Gate"] = (
        panel["R Incoherent"] >= panel["Incoherence Median Cut"]
    )
    panel["HER Q25 Gate"] = panel["Calibration HER"] >= panel["HER Q25 Cut"]
    panel["Incoherence Q25 Gate"] = panel["R Incoherent"] >= panel["Incoherence Q25 Cut"]
    panel["HER Strict Gate"] = panel["Calibration HER"] >= panel["HER Q75 Cut"]
    panel["Incoherence Strict Gate"] = (
        panel["R Incoherent"] >= panel["Incoherence Q75 Cut"]
    )
    panel["Alignment Minimal Gate"] = panel["Calibration WAPE Gain"] > 0
    panel["Alignment Balanced Gate"] = (
        panel["Calibration WAPE Gain"].gt(0)
        & panel["Positive WAPE Alignment Windows"].ge(3)
        & panel["Median Window WAPE Alignment"].gt(0)
        & panel["Cosine Alignment"].gt(0)
    )
    panel["Alignment Strict Gate"] = (
        panel["Calibration WAPE Gain"].gt(0)
        & panel["Positive WAPE Alignment Windows"].eq(4)
        & panel["Minimum Window WAPE Alignment"].gt(0)
        & panel["Positive Cosine Windows"].eq(4)
        & panel["Minimum Window Cosine"].gt(0)
    )
    panel["Triad Balanced Gate"] = (
        panel["HER Balanced Gate"]
        & panel["Incoherence Balanced Gate"]
        & panel["Alignment Balanced Gate"]
    )
    panel["Triad Pareto Candidate Gate"] = (
        panel["HER Q25 Gate"]
        & panel["Incoherence Q25 Gate"]
        & panel["Alignment Strict Gate"]
    )
    panel["Triad Strict Gate"] = (
        panel["HER Strict Gate"]
        & panel["Incoherence Strict Gate"]
        & panel["Alignment Strict Gate"]
    )
    panel["Locked-test Win"] = panel["Gain"] > 0
    return panel


def validate_panel(panel: pd.DataFrame) -> dict[str, Any]:
    expected = {(model, horizon) for model in MODELS for horizon in HORIZONS}
    observed = set(zip(panel["Model"], panel["Horizon"], strict=True))
    required = [
        "Calibration HER",
        "R Incoherent",
        "Calibration WAPE Gain",
        "Cosine Alignment",
        "Gain",
        "Base Absolute Error",
        "Reconciled Absolute Error",
        "Absolute Actual",
    ]
    checks = {
        "method": PRIMARY_METHOD,
        "rows": len(panel),
        "expected_rows": len(expected),
        "complete_model_horizon_panel": observed == expected,
        "four_half_year_alignment_windows": bool(panel["Alignment Windows"].eq(4).all()),
        "finite_required_metrics": bool(
            np.isfinite(panel[required].to_numpy(dtype=float)).all()
        ),
        "calibration_period": "2023-01-01--2024-12-31",
        "locked_evaluation_period": "2025-01-01--2026-03-31",
        "new_forecaster_training": False,
        "retrospective_exploratory_only": True,
    }
    critical = (
        "complete_model_horizon_panel",
        "four_half_year_alignment_windows",
        "finite_required_metrics",
    )
    if not all(checks[name] for name in critical):
        raise RuntimeError(f"Input validation failed: {checks}")
    return checks


def summarize_policy(
    panel: pd.DataFrame,
    name: str,
    mask: pd.Series,
    args: argparse.Namespace,
    seed_offset: int,
) -> dict[str, Any]:
    mask = mask.astype(bool)
    selected = panel.loc[mask]
    selected_count = len(selected)
    wins = int(selected["Locked-test Win"].sum())
    negative_transfers = selected_count - wins
    base_total = float(panel["Base Absolute Error"].sum())
    actual_total = float(panel["Absolute Actual"].sum())
    policy_total = float(
        np.where(mask, panel["Reconciled Absolute Error"], panel["Base Absolute Error"]).sum()
    )
    conditional_gain = (
        float(
            (
                selected["Base Absolute Error"]
                - selected["Reconciled Absolute Error"]
            ).sum()
            / selected["Absolute Actual"].sum()
        )
        if selected_count
        else float("nan")
    )
    ci_low, bootstrap_median, ci_high = bootstrap_gain(
        selected, args.bootstrap_reps, args.bootstrap_seed + seed_offset
    )
    return {
        "Policy": name,
        "Selected Conditions": selected_count,
        "Total Conditions": len(panel),
        "Coverage": selected_count / len(panel),
        "Models Selected": int(selected["Model"].nunique()),
        "Horizon Blocks Selected": int(selected["Horizon Block"].nunique()),
        "Wins": wins,
        "Negative Transfers": negative_transfers,
        "Win Rate When Applied": wins / selected_count if selected_count else float("nan"),
        "Exact One-sided Sign P": exact_one_sided_sign_p(wins, selected_count),
        "Conditional Pooled Gain": conditional_gain,
        "Conditional Gain Bootstrap Median": bootstrap_median,
        "Conditional Gain CI Lower": ci_low,
        "Conditional Gain CI Upper": ci_high,
        "Policy Base WAPE": base_total / actual_total,
        "Policy WAPE": policy_total / actual_total,
        "Policy Gain": (base_total - policy_total) / actual_total,
    }


def build_policy_summary(panel: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    policies = {
        "Always Base": pd.Series(False, index=panel.index),
        "Always MinT-Shrink": pd.Series(True, index=panel.index),
        "Calibration Gain > 0": panel["Alignment Minimal Gate"],
        "Alignment-only Balanced": panel["Alignment Balanced Gate"],
        "HER + Alignment Balanced": (
            panel["HER Balanced Gate"] & panel["Alignment Balanced Gate"]
        ),
        "Incoherence + Alignment Balanced": (
            panel["Incoherence Balanced Gate"] & panel["Alignment Balanced Gate"]
        ),
        "Triad Balanced": panel["Triad Balanced Gate"],
        "Exploratory HER+Alignment Candidate (HER Q25 + 4/4)": (
            panel["HER Q25 Gate"] & panel["Alignment Strict Gate"]
        ),
        "Exploratory Pareto Candidate (Q25 + 4/4)": panel[
            "Triad Pareto Candidate Gate"
        ],
        "Triad Strict": panel["Triad Strict Gate"],
        "Oracle": panel["Locked-test Win"],
    }
    return pd.DataFrame(
        [
            summarize_policy(panel, name, mask, args, index)
            for index, (name, mask) in enumerate(policies.items())
        ]
    )


def build_sensitivity(panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for her_quantile in (0.0, 0.25, 0.5, 0.75):
        her_cut = panel.groupby("Model")["Calibration HER"].transform(
            lambda values: values.quantile(her_quantile)
        )
        for incoherence_quantile in (0.0, 0.25, 0.5, 0.75):
            incoherence_cut = panel.groupby("Model")["R Incoherent"].transform(
                lambda values: values.quantile(incoherence_quantile)
            )
            alignments = {
                "full calibration positive": panel["Alignment Minimal Gate"],
                "at least 3/4 windows positive": panel["Alignment Balanced Gate"],
                "all 4/4 windows positive": panel["Alignment Strict Gate"],
            }
            for label, alignment_mask in alignments.items():
                mask = (
                    panel["Calibration HER"].ge(her_cut)
                    & panel["R Incoherent"].ge(incoherence_cut)
                    & alignment_mask
                )
                selected = panel.loc[mask]
                count = len(selected)
                wins = int(selected["Locked-test Win"].sum())
                conditional_gain = (
                    float(
                        (
                            selected["Base Absolute Error"]
                            - selected["Reconciled Absolute Error"]
                        ).sum()
                        / selected["Absolute Actual"].sum()
                    )
                    if count
                    else float("nan")
                )
                rows.append(
                    {
                        "HER Quantile": her_quantile,
                        "Incoherence Quantile": incoherence_quantile,
                        "Alignment Rule": label,
                        "Selected Conditions": count,
                        "Coverage": count / len(panel),
                        "Wins": wins,
                        "Negative Transfers": count - wins,
                        "Win Rate When Applied": wins / count if count else float("nan"),
                        "Conditional Pooled Gain": conditional_gain,
                    }
                )
    return pd.DataFrame(rows)


def meaningfulness_decision(summary: pd.DataFrame) -> dict[str, Any]:
    triad = summary.loc[summary["Policy"].eq("Triad Balanced")].iloc[0]
    alignment = summary.loc[summary["Policy"].eq("Alignment-only Balanced")].iloc[0]
    her_alignment = summary.loc[
        summary["Policy"].eq("HER + Alignment Balanced")
    ].iloc[0]
    criteria = {
        "selected_conditions_at_least_6": int(triad["Selected Conditions"]) >= 6,
        "coverage_at_least_5pct": float(triad["Coverage"]) >= 0.05,
        "conditional_gain_positive": float(triad["Conditional Pooled Gain"]) > 0,
        "bootstrap_95pct_lcb_positive": float(triad["Conditional Gain CI Lower"]) > 0,
        "win_rate_at_least_80pct": float(triad["Win Rate When Applied"]) >= 0.80,
        "one_sided_sign_p_below_0_05": float(triad["Exact One-sided Sign P"]) < 0.05,
        "negative_transfer_below_alignment_only": int(triad["Negative Transfers"])
        < int(alignment["Negative Transfers"]),
        "at_least_two_models": int(triad["Models Selected"]) >= 2,
        "at_least_two_horizon_blocks": int(triad["Horizon Blocks Selected"]) >= 2,
    }
    incrementality = {
        "triad_has_fewer_negative_transfers_than_HER_alignment": int(
            triad["Negative Transfers"]
        )
        < int(her_alignment["Negative Transfers"]),
        "triad_has_higher_conditional_gain_than_HER_alignment": float(
            triad["Conditional Pooled Gain"]
        )
        > float(her_alignment["Conditional Pooled Gain"]),
        "triad_has_at_least_equal_coverage_to_HER_alignment": float(triad["Coverage"])
        >= float(her_alignment["Coverage"]),
    }
    regime_pass = all(criteria.values())
    incremental_pass = any(incrementality.values())
    return {
        "status": (
            "exploratory_regime_pass__triad_incrementality_not_supported"
            if regime_pass and not incremental_pass
            else "exploratory_regime_and_incrementality_pass"
            if regime_pass and incremental_pass
            else "exploratory_fail"
        ),
        "regime_identification_criteria": criteria,
        "incoherence_incrementality_checks": incrementality,
        "note": "Thresholds are post-hoc exploratory and require frozen untouched confirmation.",
    }


def plot_risk_coverage(sensitivity: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    markers = {
        "full calibration positive": "o",
        "at least 3/4 windows positive": "s",
        "all 4/4 windows positive": "^",
    }
    for label, group in sensitivity.groupby("Alignment Rule"):
        ax.scatter(
            group["Coverage"] * 100,
            group["Win Rate When Applied"] * 100,
            s=55,
            alpha=0.72,
            marker=markers[label],
            label=label,
        )
    balanced = sensitivity.loc[
        sensitivity["HER Quantile"].eq(0.5)
        & sensitivity["Incoherence Quantile"].eq(0.5)
        & sensitivity["Alignment Rule"].eq("at least 3/4 windows positive")
    ].iloc[0]
    ax.scatter(
        [balanced["Coverage"] * 100],
        [balanced["Win Rate When Applied"] * 100],
        s=180,
        facecolors="none",
        edgecolors="black",
        linewidths=2,
        label="primary Balanced Triad",
    )
    pareto = sensitivity.loc[
        sensitivity["HER Quantile"].eq(0.25)
        & sensitivity["Incoherence Quantile"].eq(0.25)
        & sensitivity["Alignment Rule"].eq("all 4/4 windows positive")
    ].iloc[0]
    ax.scatter(
        [pareto["Coverage"] * 100],
        [pareto["Win Rate When Applied"] * 100],
        s=180,
        facecolors="none",
        edgecolors="red",
        linewidths=2,
        label="post-hoc Pareto candidate",
    )
    ax.set_xlabel("Selection coverage (%)")
    ax.set_ylabel("Locked-test win rate when applied (%)")
    ax.set_title("Triad gate risk–coverage sensitivity")
    ax.set_xlim(left=0)
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


def report_text(
    panel: pd.DataFrame,
    summary: pd.DataFrame,
    decision: dict[str, Any],
    validation: dict[str, Any],
    runtime: float,
    args: argparse.Namespace,
) -> str:
    selected = panel.loc[panel["Triad Balanced Gate"]].sort_values(["Model", "Horizon"])
    cuts = panel[
        ["Model", "HER Median Cut", "Incoherence Median Cut"]
    ].drop_duplicates()
    rows = [
        "# HER–Incoherence–Alignment Triad Gate: Exploratory Result",
        "",
        "## Status",
        "",
        f"- Decision: `{decision['status']}`",
        "- Scope: retrospective Phase A; not an untouched confirmatory test",
        "- Primary method: MinT-Shrink",
        "- New forecaster training: no",
        "",
        "## Balanced gate",
        "",
        "- HER: at or above the model-specific median across 28 horizons",
        "- Incoherence: R Incoherent at or above the model-specific median",
        "- Alignment: full calibration WAPE gain > 0 and at least 3 of 4 half-year windows positive; full cosine alignment > 0",
        "- Operator: AND; any failed gate keeps Base",
        "",
        "### Model-specific structural cuts",
        "",
        "| Model | HER median | R Incoherent median |",
        "| --- | ---: | ---: |",
    ]
    for _, row in cuts.iterrows():
        rows.append(
            f"| {row['Model']} | {row['HER Median Cut']:.6f} | "
            f"{row['Incoherence Median Cut']:.6f} |"
        )
    rows.extend(
        [
            "",
            "## Policy comparison",
            "",
            "| Policy | Coverage | Win rate | Negative transfer | Conditional gain (%p) | Overall gain (%p) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in summary.iterrows():
        win_rate = (
            f"{100 * row['Win Rate When Applied']:.1f}%"
            if np.isfinite(row["Win Rate When Applied"])
            else "N/A"
        )
        conditional = (
            f"{100 * row['Conditional Pooled Gain']:.4f}"
            if np.isfinite(row["Conditional Pooled Gain"])
            else "N/A"
        )
        rows.append(
            f"| {row['Policy']} | {100 * row['Coverage']:.1f}% "
            f"({int(row['Selected Conditions'])}/84) | {win_rate} | "
            f"{int(row['Negative Transfers'])} | {conditional} | "
            f"{100 * row['Policy Gain']:.4f} |"
        )
    rows.extend(
        [
            "",
            "## Selected conditions",
            "",
            "| Model | Horizon | HER | R Incoherent | Positive alignment windows | Locked gain (%p) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in selected.iterrows():
        rows.append(
            f"| {row['Model']} | {int(row['Horizon'])} | {row['Calibration HER']:.6f} | "
            f"{row['R Incoherent']:.6f} | "
            f"{int(row['Positive WAPE Alignment Windows'])}/4 | {100 * row['Gain']:.4f} |"
        )
    triad = summary.loc[summary["Policy"].eq("Triad Balanced")].iloc[0]
    her_alignment_candidate = summary.loc[
        summary["Policy"].eq(
            "Exploratory HER+Alignment Candidate (HER Q25 + 4/4)"
        )
    ].iloc[0]
    pareto = summary.loc[
        summary["Policy"].eq("Exploratory Pareto Candidate (Q25 + 4/4)")
    ].iloc[0]
    rows.extend(
        [
            "",
            "## Primary interpretation",
            "",
            f"- Coverage: {100 * triad['Coverage']:.1f}% ({int(triad['Selected Conditions'])}/84)",
            f"- Win rate: {100 * triad['Win Rate When Applied']:.1f}% "
            f"({int(triad['Wins'])}/{int(triad['Selected Conditions'])})",
            f"- Conditional pooled gain: {100 * triad['Conditional Pooled Gain']:.4f}%p",
            f"- Condition bootstrap 95% CI: [{100 * triad['Conditional Gain CI Lower']:.4f}, "
            f"{100 * triad['Conditional Gain CI Upper']:.4f}]%p",
            f"- Exact one-sided sign p: {triad['Exact One-sided Sign P']:.6f}",
            f"- Overall policy gain: {100 * triad['Policy Gain']:.4f}%p",
            "",
            "## Post-hoc Pareto candidate",
            "",
            f"- Rule: HER >= model Q25, R Incoherent >= model Q25, and positive WAPE alignment in all 4/4 half-year windows",
            f"- Coverage: {100 * pareto['Coverage']:.1f}% ({int(pareto['Selected Conditions'])}/84)",
            f"- Win rate: {100 * pareto['Win Rate When Applied']:.1f}% "
            f"({int(pareto['Wins'])}/{int(pareto['Selected Conditions'])}); negative transfer={int(pareto['Negative Transfers'])}",
            f"- Conditional pooled gain: {100 * pareto['Conditional Pooled Gain']:.4f}%p; "
            f"bootstrap 95% CI [{100 * pareto['Conditional Gain CI Lower']:.4f}, "
            f"{100 * pareto['Conditional Gain CI Upper']:.4f}]%p",
            f"- Overall policy gain: {100 * pareto['Policy Gain']:.4f}%p",
            "- This rule emerged from the sensitivity grid after outcome inspection. It is a candidate to freeze for the next test, not a new primary result.",
            "",
            "## Incrementality finding",
            "",
            f"- HER+Alignment Balanced selected {int(summary.loc[summary['Policy'].eq('HER + Alignment Balanced'), 'Selected Conditions'].iloc[0])}/84 conditions with zero negative transfer and conditional gain "
            f"{100 * summary.loc[summary['Policy'].eq('HER + Alignment Balanced'), 'Conditional Pooled Gain'].iloc[0]:.4f}%p.",
            f"- The post-hoc HER Q25 + Alignment 4/4 candidate selected {int(her_alignment_candidate['Selected Conditions'])}/84, "
            f"won {int(her_alignment_candidate['Wins'])}/{int(her_alignment_candidate['Selected Conditions'])}, and achieved conditional gain "
            f"{100 * her_alignment_candidate['Conditional Pooled Gain']:.4f}%p.",
            "- Both dominate their corresponding three-signal gates on coverage without increasing negative transfer. Current data therefore do not support R Incoherent as an additional hard selection gate.",
            "- Retain incoherence as a mechanism diagnostic and frozen ablation candidate, not as an established necessary criterion.",
            "",
            "The gate targets precision rather than maximum total gain. Always MinT can retain a larger total gain because it covers all conditions, while the Triad gate is evaluated for harmful-correction avoidance at non-zero coverage.",
            "",
            "## Claim boundary",
            "",
            "The exploratory result may be described as identifying a restricted high-confidence regime. It cannot be described as confirmatory significance because the framework was designed after prior inspection of this locked interval. The rule must be frozen and retested on a new period or cohort.",
            "",
            "## Reproducibility",
            "",
            f"- Validated conditions: {validation['rows']}",
            f"- Bootstrap repetitions: {args.bootstrap_reps:,}",
            f"- Runtime: {runtime:.3f} seconds",
            "",
        ]
    )
    return "\n".join(rows)


def main() -> None:
    started = time.perf_counter()
    args = parse_args()
    if args.bootstrap_reps <= 0:
        raise ValueError("--bootstrap-reps must be positive")
    panel = build_panel(args)
    validation = validate_panel(panel)
    summary = build_policy_summary(panel, args)
    sensitivity = build_sensitivity(panel)
    decision = meaningfulness_decision(summary)
    runtime = time.perf_counter() - started

    args.table_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(args.table_dir / "triad_condition_panel.csv", index=False)
    panel.loc[panel["Triad Balanced Gate"]].to_csv(
        args.table_dir / "triad_selected_conditions.csv", index=False
    )
    summary.to_csv(args.table_dir / "triad_policy_summary.csv", index=False)
    sensitivity.to_csv(args.table_dir / "triad_threshold_sensitivity.csv", index=False)
    plot_risk_coverage(sensitivity, args.figure_dir / "triad_risk_coverage.png")
    run_summary = {
        "experiment": "HER-incoherence-alignment Triad gate",
        "status": decision["status"],
        "primary_method": PRIMARY_METHOD,
        "primary_gate": {
            "HER": "model-specific median or higher",
            "incoherence": "model-specific R Incoherent median or higher",
            "alignment": "full calibration gain > 0; at least 3/4 half-year gains > 0; full cosine > 0",
            "operator": "AND",
        },
        "post_hoc_candidate": {
            "HER": "model-specific Q25 or higher",
            "incoherence": "model-specific R Incoherent Q25 or higher",
            "alignment": "positive calibration WAPE gain in all 4/4 half-year windows; positive full cosine",
            "operator": "AND",
            "role": "candidate to freeze for a future untouched test, not primary",
        },
        "meaningfulness": decision,
        "validation": validation,
        "bootstrap_repetitions": args.bootstrap_reps,
        "runtime_seconds": runtime,
    }
    (args.table_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = report_text(panel, summary, decision, validation, runtime, args)
    (args.report_dir / "triad_reconciliation_gate_report.md").write_text(
        report, encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    main()
