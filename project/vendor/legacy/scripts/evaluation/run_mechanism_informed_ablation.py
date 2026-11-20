#!/usr/bin/env python3
"""Run the mechanism-informed reconciliation ablation library.

The default inputs are previously saved calibration diagnostics and inspected
2025--2026 outcomes. Consequently, the default run is a retrospective Phase-A
development analysis, not an untouched confirmatory test. Policy decisions use
calibration columns only; locked outcome columns are used only for evaluation.

The runner is method-agnostic. Its default intersection currently contains
OLS, WLS, MinT-Shrink, LR16, and Top-down for DLinear, TimeMixer, and OLinear.
It automatically extends to additional forecasters or methods when the three
input tables contain the required condition- and window-level diagnostics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/airport_reconciliation_mpl")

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
DEFAULT_TABLE_DIR = TABLE_ROOT / "mechanism_informed_ablation"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "outputs" / "reports" / "mechanism_informed_ablation"
DEFAULT_FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures" / "mechanism_informed_ablation"
DEFAULT_METHODS = ("OLS", "WLS", "MinT-Shrink", "LR16", "Top-down")
KEYS = ["Model", "Model Key", "Horizon", "Horizon Block", "Method"]
CONDITION_KEYS = ["Model", "Model Key", "Horizon", "Horizon Block"]
METHOD_FAMILY = {
    "OLS": "projection",
    "WLS": "projection",
    "MinT-Shrink": "covariance",
    "LR16": "covariance",
    "Top-down": "allocation",
    "Bottom-up": "aggregation",
    "BU": "aggregation",
    "TDGSA": "allocation",
    "TDGSF": "allocation",
    "TDFP": "allocation",
    "NSeries": "structural",
}


@dataclass(frozen=True)
class PolicySpec:
    policy_id: str
    block: str
    label: str
    policy_type: str = "gate"
    method_scope: str = "all"
    fixed_method: str | None = None
    her_rule: str = "none"
    incoherence_rule: str = "none"
    alignment_rule: str = "none"
    stability_rule: str = "none"
    combination: str = "and"
    cut: float = 0.5
    complexity: int = 1
    required_column: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition-input", type=Path, default=DEFAULT_CONDITION_INPUT)
    parser.add_argument("--window-input", type=Path, default=DEFAULT_WINDOW_INPUT)
    parser.add_argument("--gain-input", type=Path, default=DEFAULT_GAIN_INPUT)
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--bootstrap-reps", type=int, default=2_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20_260_827)
    parser.add_argument(
        "--lcb-critical",
        type=float,
        default=2.353,
        help="One-sided 95%% t critical value for four calibration windows.",
    )
    parser.add_argument("--prior-strength", type=float, default=4.0)
    parser.add_argument("--incoherence-epsilon", type=float, default=1e-8)
    parser.add_argument("--no-op-epsilon", type=float, default=1e-10)
    parser.add_argument("--pareto-coverage-floor", type=float, default=0.10)
    return parser.parse_args()


def require_columns(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def _window_aggregate(window: pd.DataFrame, critical: float) -> pd.DataFrame:
    metrics = {
        "Cosine Alignment": "Cosine",
        "L2 Recoverable Fraction": "NAM",
        "Calibration WAPE Gain": "WAPE",
    }
    grouped = window.groupby(KEYS, sort=False)
    output = grouped["Window"].nunique().rename("Window Count").reset_index()
    for column, short in metrics.items():
        aggregation = grouped[column].agg(["mean", "std", "min"])
        aggregation.columns = [
            f"Window Mean {short}",
            f"Window Std {short}",
            f"Window Minimum {short}",
        ]
        positive = grouped[column].apply(lambda values: int((values > 0).sum()))
        aggregation[f"Positive {short} Windows"] = positive
        aggregation[f"Window LCB {short}"] = (
            aggregation[f"Window Mean {short}"]
            - critical
            * aggregation[f"Window Std {short}"].fillna(0.0)
            / np.sqrt(output.set_index(KEYS)["Window Count"])
        )
        output = output.merge(
            aggregation.reset_index(), on=KEYS, how="left", validate="one_to_one"
        )
    return output


def _add_percentile(frame: pd.DataFrame, source: str, target: str) -> None:
    frame[target] = frame.groupby("Model", sort=False)[source].rank(
        method="average", pct=True
    )


def build_panel(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    condition = pd.read_csv(args.condition_input)
    window = pd.read_csv(args.window_input)
    gain = pd.read_csv(args.gain_input)
    required_condition = KEYS + [
        "Cosine Alignment",
        "L2 Recoverable Fraction",
        "Calibration WAPE Gain",
        "Correction Norm Ratio",
        "Calibration HER",
        "R Incoherent",
        "Locked Test WAPE Gain",
    ]
    required_window = KEYS + [
        "Window",
        "Cosine Alignment",
        "L2 Recoverable Fraction",
        "Calibration WAPE Gain",
    ]
    required_gain = KEYS + [
        "Gain",
        "Base Absolute Error",
        "Reconciled Absolute Error",
        "Absolute Actual",
    ]
    require_columns(condition, required_condition, "condition input")
    require_columns(window, required_window, "window input")
    require_columns(gain, required_gain, "gain input")

    requested = list(dict.fromkeys(args.methods))
    common = set(condition["Method"]) & set(window["Method"]) & set(gain["Method"])
    missing_methods = sorted(set(requested).difference(common))
    if missing_methods:
        raise ValueError(
            "Requested methods are not present in all three inputs: "
            f"{missing_methods}; common methods={sorted(common)}"
        )
    condition = condition.loc[condition["Method"].isin(requested)].copy()
    window = window.loc[window["Method"].isin(requested)].copy()
    gain = gain.loc[gain["Method"].isin(requested)].copy()
    if condition.duplicated(KEYS).any() or gain.duplicated(KEYS).any():
        raise ValueError("Condition and gain inputs must be unique by model/horizon/method")

    gain_metrics = gain[
        KEYS
        + ["Gain", "Base Absolute Error", "Reconciled Absolute Error", "Absolute Actual"]
    ]
    panel = condition.merge(
        gain_metrics, on=KEYS, how="inner", validate="one_to_one"
    )
    window_summary = _window_aggregate(window, args.lcb_critical)
    panel = panel.merge(window_summary, on=KEYS, how="inner", validate="one_to_one")
    if len(panel) != len(condition):
        raise ValueError("Condition, gain, and window inputs do not form a complete join")
    if not np.allclose(
        panel["Locked Test WAPE Gain"], panel["Gain"], atol=1e-12, rtol=1e-9
    ):
        raise ValueError("Locked gain differs between condition and gain inputs")

    expected_method_count = len(requested)
    counts = panel.groupby(CONDITION_KEYS)["Method"].nunique()
    if not counts.eq(expected_method_count).all():
        raise ValueError("Every forecaster/horizon condition must contain every method")
    for column in ("Base Absolute Error", "Absolute Actual", "Calibration HER", "R Incoherent"):
        spread = panel.groupby(CONDITION_KEYS)[column].agg(lambda x: float(x.max() - x.min()))
        if not np.allclose(spread, 0.0, atol=1e-10, rtol=1e-9):
            raise ValueError(f"{column} must be method-invariant within each condition")

    for quantile, suffix in ((0.25, "Q25"), (0.50, "Q50"), (0.75, "Q75")):
        panel[f"HER {suffix} Cut"] = panel.groupby("Model")["Calibration HER"].transform(
            lambda values, q=quantile: values.quantile(q)
        )
        panel[f"Incoherence {suffix} Cut"] = panel.groupby("Model")[
            "R Incoherent"
        ].transform(lambda values, q=quantile: values.quantile(q))
    _add_percentile(panel, "Calibration HER", "HER Percentile")
    _add_percentile(panel, "R Incoherent", "Incoherence Percentile")
    _add_percentile(panel, "Cosine Alignment", "Cosine Percentile")
    _add_percentile(panel, "L2 Recoverable Fraction", "NAM Percentile")
    _add_percentile(panel, "Calibration WAPE Gain", "WAPE Percentile")
    _add_percentile(panel, "Window LCB WAPE", "WAPE LCB Percentile")

    method_prior = panel.groupby("Method")["Window Mean WAPE"].transform("mean")
    n = panel["Window Count"].astype(float)
    panel["Shrunk WAPE Evidence"] = (
        n / (n + args.prior_strength) * panel["Window Mean WAPE"]
        + args.prior_strength / (n + args.prior_strength) * method_prior
    )
    _add_percentile(panel, "Shrunk WAPE Evidence", "Shrunk WAPE Percentile")
    panel["Locked-test Win"] = panel["Gain"] > 0
    panel["No-op"] = panel["Correction Norm Ratio"] <= args.no_op_epsilon

    numeric = [
        "Calibration HER",
        "R Incoherent",
        "Cosine Alignment",
        "L2 Recoverable Fraction",
        "Calibration WAPE Gain",
        "Gain",
        "Base Absolute Error",
        "Reconciled Absolute Error",
        "Absolute Actual",
    ]
    if not np.isfinite(panel[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Panel contains non-finite required metrics")
    validation = {
        "analysis_scope": "retrospective_phase_A_development",
        "confirmatory": False,
        "outcomes_used_for_policy_decisions": False,
        "models": sorted(panel["Model"].unique().tolist()),
        "methods": requested,
        "conditions": int(panel[CONDITION_KEYS].drop_duplicates().shape[0]),
        "method_conditions": int(len(panel)),
        "windows": sorted(window["Window"].unique().tolist()),
        "complete_method_panel": True,
        "prospective_structural_window_metrics_available": all(
            column in window.columns for column in ("Calibration HER", "R Incoherent")
        ),
    }
    return panel.sort_values(KEYS).reset_index(drop=True), validation


def build_policy_specs(methods: Iterable[str]) -> list[PolicySpec]:
    methods = list(methods)
    specs = [PolicySpec("B0", "Baseline", "Always Base", "always_base", complexity=0)]
    for index, method in enumerate(methods, start=1):
        specs.append(
            PolicySpec(
                f"B{index}",
                "Baseline",
                f"Always {method}",
                "always_method",
                fixed_method=method,
                complexity=0,
            )
        )
    specs.append(
        PolicySpec(
            "B_CAL",
            "Baseline",
            "Always calibration-best method",
            "gate",
            alignment_rule="none",
            stability_rule="none",
            complexity=1,
        )
    )

    specs.extend(
        [
            PolicySpec("S0", "S", "None / Always MinT", "always_method", fixed_method="MinT-Shrink"),
            PolicySpec("S1", "S", "HER only", method_scope="fixed_mint", her_rule="q50"),
            PolicySpec("S2", "S", "Incoherence only", method_scope="fixed_mint", incoherence_rule="q50"),
            PolicySpec("S3", "S", "Alignment only", alignment_rule="nam_wape", stability_rule="w2"),
            PolicySpec("S4", "S", "HER + Incoherence", method_scope="fixed_mint", her_rule="q50", incoherence_rule="q50"),
            PolicySpec("S5", "S", "HER + Alignment", her_rule="q50", alignment_rule="nam_wape", stability_rule="w2"),
            PolicySpec("S6", "S", "Incoherence + Alignment", incoherence_rule="q50", alignment_rule="nam_wape", stability_rule="w2"),
            PolicySpec("S7", "S", "HER + Incoherence + Alignment", her_rule="q50", incoherence_rule="q50", alignment_rule="nam_wape", stability_rule="w2", complexity=3),
        ]
    )
    specs.extend(
        [
            PolicySpec("I0", "I", "Exclude incoherence", her_rule="q50", alignment_rule="nam_wape", stability_rule="w2"),
            PolicySpec("I1", "I", "Near-zero incoherence veto", her_rule="q50", incoherence_rule="epsilon", alignment_rule="nam_wape", stability_rule="w2"),
            PolicySpec("I2_Q25", "I", "Incoherence Q25 hard cut", her_rule="q50", incoherence_rule="q25", alignment_rule="nam_wape", stability_rule="w2"),
            PolicySpec("I2_Q50", "I", "Incoherence Q50 hard cut", her_rule="q50", incoherence_rule="q50", alignment_rule="nam_wape", stability_rule="w2"),
            PolicySpec("I2_Q75", "I", "Incoherence Q75 hard cut", her_rule="q50", incoherence_rule="q75", alignment_rule="nam_wape", stability_rule="w2"),
            PolicySpec("I3", "I", "Continuous linear incoherence modifier", her_rule="q25", incoherence_rule="continuous", alignment_rule="wape", combination="additive_i", cut=0.50, complexity=3),
            PolicySpec("I4", "I", "Rinc-tercile adaptive WAPE stability", her_rule="q25", incoherence_rule="adaptive", alignment_rule="nam_wape", combination="adaptive_i", complexity=3),
            PolicySpec("I5", "I", "HER x Rinc interaction + WAPE alignment", her_rule="continuous", incoherence_rule="continuous", alignment_rule="wape", combination="interaction", cut=0.50, complexity=3),
            PolicySpec("I6", "I", "Method-weighted incoherence", required_column="Method-weighted Incoherence", complexity=3),
        ]
    )
    specs.extend(
        [
            PolicySpec("A0", "A", "Cosine direction", her_rule="q50", alignment_rule="cosine", stability_rule="w2"),
            PolicySpec("A1", "A", "NAM direction and size", her_rule="q50", alignment_rule="nam", stability_rule="w2"),
            PolicySpec("A2", "A", "Calibration WAPE gain", her_rule="q50", alignment_rule="wape", stability_rule="w2"),
            PolicySpec("A3", "A", "NAM + WAPE gain", her_rule="q50", alignment_rule="nam_wape", stability_rule="w2"),
            PolicySpec("A4", "A", "WAPE gain LCB", her_rule="q50", alignment_rule="wape_lcb", stability_rule="none"),
            PolicySpec("A5", "A", "Shrunk window-mean WAPE evidence", her_rule="q50", alignment_rule="shrunken", stability_rule="w2", complexity=2),
        ]
    )
    specs.extend(
        [
            PolicySpec("C0", "C", "Hard AND certificate", her_rule="q50", incoherence_rule="q50", alignment_rule="nam_wape", stability_rule="w2", combination="and", complexity=3),
            PolicySpec("C1", "C", "Two-stage feasibility then method", her_rule="q25", incoherence_rule="epsilon", alignment_rule="nam_wape", stability_rule="w2", combination="two_stage", complexity=2),
            PolicySpec("C2_40", "C", "Geometric score cut 0.40", her_rule="continuous", incoherence_rule="continuous", alignment_rule="wape", combination="geometric", cut=0.40, complexity=2),
            PolicySpec("C2_50", "C", "Geometric score cut 0.50", her_rule="continuous", incoherence_rule="continuous", alignment_rule="wape", combination="geometric", cut=0.50, complexity=2),
            PolicySpec("C2_60", "C", "Geometric score cut 0.60", her_rule="continuous", incoherence_rule="continuous", alignment_rule="wape", combination="geometric", cut=0.60, complexity=2),
            PolicySpec("C3_45", "C", "Additive score cut 0.45", her_rule="continuous", incoherence_rule="continuous", alignment_rule="wape", combination="additive", cut=0.45, complexity=2),
            PolicySpec("C3_55", "C", "Additive score cut 0.55", her_rule="continuous", incoherence_rule="continuous", alignment_rule="wape", combination="additive", cut=0.55, complexity=2),
            PolicySpec("C3_65", "C", "Additive score cut 0.65", her_rule="continuous", incoherence_rule="continuous", alignment_rule="wape", combination="additive", cut=0.65, complexity=2),
            PolicySpec("C4", "C", "Interaction with shrunk alignment", her_rule="continuous", incoherence_rule="continuous", alignment_rule="shrunken", combination="interaction", cut=0.50, complexity=3),
        ]
    )
    specs.extend(
        [
            PolicySpec("W0", "W", "Full calibration mean positive", her_rule="q50", alignment_rule="wape", stability_rule="w0"),
            PolicySpec("W1", "W", "At least 2/4 windows", her_rule="q50", alignment_rule="wape", stability_rule="w1"),
            PolicySpec("W2", "W", "At least 3/4 windows", her_rule="q50", alignment_rule="wape", stability_rule="w2"),
            PolicySpec("W3", "W", "All 4/4 windows", her_rule="q50", alignment_rule="wape", stability_rule="w3"),
            PolicySpec("W4", "W", "Window WAPE LCB positive", her_rule="q50", alignment_rule="wape", stability_rule="w4"),
        ]
    )
    specs.extend(
        [
            PolicySpec("M0", "M", "MinT-Shrink fixed", method_scope="fixed_mint", her_rule="q50", alignment_rule="nam_wape", stability_rule="w2"),
            PolicySpec("M1", "M", "Standard projection methods", method_scope="standard", her_rule="q50", alignment_rule="nam_wape", stability_rule="w2"),
            PolicySpec("M2", "M", "All available methods", method_scope="all", her_rule="q50", alignment_rule="nam_wape", stability_rule="w2"),
            PolicySpec("M3", "M", "Method-family-first", method_scope="family", her_rule="q50", alignment_rule="nam_wape", stability_rule="w2", complexity=2),
            PolicySpec("M4", "M", "Exclude No-op corrections", method_scope="no_op", her_rule="q50", alignment_rule="nam_wape", stability_rule="w2"),
        ]
    )
    ids = [spec.policy_id for spec in specs]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Policy IDs must be unique")
    return specs


def _her_mask(frame: pd.DataFrame, rule: str) -> pd.Series:
    if rule in ("none", "continuous"):
        return pd.Series(True, index=frame.index)
    cut = {"q25": "HER Q25 Cut", "q50": "HER Q50 Cut", "q75": "HER Q75 Cut"}[rule]
    return frame["Calibration HER"] >= frame[cut]


def _incoherence_mask(
    frame: pd.DataFrame, rule: str, epsilon: float
) -> pd.Series:
    if rule in ("none", "continuous", "adaptive"):
        return pd.Series(True, index=frame.index)
    if rule == "epsilon":
        return frame["R Incoherent"] > epsilon
    cut = {
        "q25": "Incoherence Q25 Cut",
        "q50": "Incoherence Q50 Cut",
        "q75": "Incoherence Q75 Cut",
    }[rule]
    return frame["R Incoherent"] >= frame[cut]


def _alignment_mask(frame: pd.DataFrame, rule: str) -> pd.Series:
    if rule == "none":
        return pd.Series(True, index=frame.index)
    masks = {
        "cosine": frame["Cosine Alignment"] > 0,
        "nam": frame["L2 Recoverable Fraction"] > 0,
        "wape": frame["Calibration WAPE Gain"] > 0,
        "nam_wape": (frame["L2 Recoverable Fraction"] > 0)
        & (frame["Calibration WAPE Gain"] > 0),
        "wape_lcb": frame["Window LCB WAPE"] > 0,
        "shrunken": frame["Shrunk WAPE Evidence"] > 0,
    }
    return masks[rule]


def _single_metric_stability(
    frame: pd.DataFrame, rule: str, short: str, full_column: str
) -> pd.Series:
    if rule == "none":
        return pd.Series(True, index=frame.index)
    return {
        "w0": frame[full_column] > 0,
        "w1": (frame[f"Positive {short} Windows"] >= 2)
        & (frame[f"Window Mean {short}"] > 0),
        "w2": (frame[f"Positive {short} Windows"] >= 3)
        & (frame[f"Window Mean {short}"] > 0),
        "w3": (frame[f"Positive {short} Windows"] == frame["Window Count"])
        & (frame[f"Window Minimum {short}"] > 0),
        "w4": frame[f"Window LCB {short}"] > 0,
    }[rule]


def _stability_mask(
    frame: pd.DataFrame, rule: str, alignment_rule: str
) -> pd.Series:
    if alignment_rule == "cosine":
        return _single_metric_stability(frame, rule, "Cosine", "Cosine Alignment")
    if alignment_rule == "nam":
        return _single_metric_stability(
            frame, rule, "NAM", "L2 Recoverable Fraction"
        )
    if alignment_rule == "nam_wape":
        return _single_metric_stability(
            frame, rule, "NAM", "L2 Recoverable Fraction"
        ) & _single_metric_stability(
            frame, rule, "WAPE", "Calibration WAPE Gain"
        )
    if alignment_rule == "wape_lcb":
        return _single_metric_stability(
            frame, rule, "WAPE", "Calibration WAPE Gain"
        )
    if alignment_rule == "shrunken":
        return _single_metric_stability(
            frame, rule, "WAPE", "Calibration WAPE Gain"
        )
    return _single_metric_stability(
        frame, rule, "WAPE", "Calibration WAPE Gain"
    )


def _alignment_percentile(frame: pd.DataFrame, rule: str) -> pd.Series:
    if rule == "cosine":
        return frame["Cosine Percentile"]
    if rule == "nam":
        return frame["NAM Percentile"]
    if rule == "nam_wape":
        return np.sqrt(frame["NAM Percentile"] * frame["WAPE Percentile"])
    if rule == "wape_lcb":
        return frame["WAPE LCB Percentile"]
    if rule == "shrunken":
        return frame["Shrunk WAPE Percentile"]
    return frame["WAPE Percentile"]


def _candidate_methods(
    frame: pd.DataFrame, spec: PolicySpec, no_op_epsilon: float
) -> pd.DataFrame:
    if spec.method_scope == "fixed_mint":
        return frame.loc[frame["Method"].eq("MinT-Shrink")].copy()
    if spec.method_scope == "standard":
        return frame.loc[frame["Method"].isin(["OLS", "WLS", "MinT-Shrink"])].copy()
    if spec.method_scope == "no_op":
        return frame.loc[frame["Correction Norm Ratio"] > no_op_epsilon].copy()
    return frame.copy()


def _eligible_candidates(
    frame: pd.DataFrame,
    spec: PolicySpec,
    incoherence_epsilon: float,
) -> pd.DataFrame:
    work = frame.copy()
    hard = (
        _her_mask(work, spec.her_rule)
        & _incoherence_mask(work, spec.incoherence_rule, incoherence_epsilon)
        & _alignment_mask(work, spec.alignment_rule)
        & _stability_mask(work, spec.stability_rule, spec.alignment_rule)
    )
    qh = work["HER Percentile"].clip(lower=1e-12)
    qi = work["Incoherence Percentile"].clip(lower=1e-12)
    qa = _alignment_percentile(work, spec.alignment_rule).clip(lower=1e-12)
    if spec.combination in ("and", "two_stage"):
        work["Policy Score"] = qa
        return work.loc[hard]
    if spec.combination == "geometric":
        score = np.cbrt(qh * qi * qa)
    elif spec.combination == "additive":
        score = (qh + qi + qa) / 3.0
    elif spec.combination == "additive_i":
        score = 0.35 * qh + 0.20 * qi + 0.45 * qa
    elif spec.combination == "interaction":
        score = qa * (0.5 + 0.5 * qh * qi)
    elif spec.combination == "adaptive_i":
        required_positive = np.select(
            [qi < 1 / 3, qi < 2 / 3], [4, 3], default=2
        )
        adaptive = work["Positive WAPE Windows"].to_numpy() >= required_positive
        work["Policy Score"] = qa
        return work.loc[hard & adaptive]
    else:
        raise ValueError(f"Unknown combination: {spec.combination}")
    work["Policy Score"] = score
    return work.loc[score >= spec.cut]


def _choose_candidate(eligible: pd.DataFrame, spec: PolicySpec) -> pd.Series | None:
    if eligible.empty:
        return None
    if spec.method_scope == "family":
        work = eligible.copy()
        work["Method Family"] = work["Method"].map(METHOD_FAMILY).fillna("other")
        family = (
            work.groupby("Method Family")["Calibration WAPE Gain"].mean().idxmax()
        )
        eligible = work.loc[work["Method Family"].eq(family)]
    return eligible.sort_values(
        ["Policy Score", "Calibration WAPE Gain", "Method"],
        ascending=[False, False, True],
    ).iloc[0]


def evaluate_policies(
    panel: pd.DataFrame, specs: list[PolicySpec], args: argparse.Namespace
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouped = list(panel.groupby(CONDITION_KEYS, sort=True))
    for spec in specs:
        unavailable = spec.required_column and spec.required_column not in panel.columns
        for key, condition in grouped:
            base = condition.iloc[0]
            chosen: pd.Series | None = None
            status = "skipped" if unavailable else "ready"
            reason = (
                f"missing required column: {spec.required_column}" if unavailable else ""
            )
            if not unavailable and spec.policy_type == "always_method":
                match = condition.loc[condition["Method"].eq(spec.fixed_method)]
                if match.empty:
                    status = "skipped"
                    reason = f"method unavailable: {spec.fixed_method}"
                else:
                    chosen = match.iloc[0].copy()
                    chosen["Policy Score"] = chosen["Calibration WAPE Gain"]
            elif not unavailable and spec.policy_type == "gate":
                candidates = _candidate_methods(condition, spec, args.no_op_epsilon)
                eligible = _eligible_candidates(
                    candidates, spec, args.incoherence_epsilon
                )
                chosen = _choose_candidate(eligible, spec)

            applied = chosen is not None and spec.policy_type != "always_base"
            policy_error = (
                float(chosen["Reconciled Absolute Error"])
                if applied
                else float(base["Base Absolute Error"])
            )
            rows.append(
                {
                    "Policy ID": spec.policy_id,
                    "Block": spec.block,
                    "Policy": spec.label,
                    "Status": status,
                    "Skip Reason": reason,
                    **dict(zip(CONDITION_KEYS, key, strict=True)),
                    "Applied": bool(applied),
                    "Selected Method": str(chosen["Method"]) if applied else "Base",
                    "Decision Score": float(chosen["Policy Score"]) if applied else np.nan,
                    "Calibration Selection Gain": (
                        float(chosen["Calibration WAPE Gain"]) if applied else np.nan
                    ),
                    "Base Absolute Error": float(base["Base Absolute Error"]),
                    "Policy Absolute Error": policy_error if status == "ready" else np.nan,
                    "Absolute Actual": float(base["Absolute Actual"]),
                    "Evaluation Gain": (
                        float(base["Base Absolute Error"] - policy_error)
                        / float(base["Absolute Actual"])
                        if status == "ready"
                        else np.nan
                    ),
                    "Evaluation Win": (
                        bool(base["Base Absolute Error"] > policy_error)
                        if applied and status == "ready"
                        else False
                    ),
                }
            )
    decisions = pd.DataFrame(rows)
    expected = len(specs) * panel[CONDITION_KEYS].drop_duplicates().shape[0]
    if len(decisions) != expected:
        raise RuntimeError("Policy evaluation did not produce one row per policy-condition")
    return decisions


def _bootstrap_ratio(
    numerator: np.ndarray,
    denominator: np.ndarray,
    repetitions: int,
    seed: int,
) -> tuple[float, float, float]:
    if len(numerator) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(numerator), size=(repetitions, len(numerator)))
    replicates = numerator[indices].sum(axis=1) / denominator[indices].sum(axis=1)
    return tuple(float(value) for value in np.quantile(replicates, [0.025, 0.5, 0.975]))


def summarize_policies(
    decisions: pd.DataFrame, specs: list[PolicySpec], args: argparse.Namespace
) -> pd.DataFrame:
    spec_map = {spec.policy_id: spec for spec in specs}
    rows: list[dict[str, Any]] = []
    for offset, (policy_id, group) in enumerate(decisions.groupby("Policy ID", sort=False)):
        spec = spec_map[policy_id]
        ready = group["Status"].eq("ready").all()
        if not ready:
            rows.append(
                {
                    "Policy ID": policy_id,
                    "Block": spec.block,
                    "Policy": spec.label,
                    "Status": "skipped",
                    "Skip Reason": group["Skip Reason"].drop_duplicates().str.cat(sep="; "),
                    "Complexity": spec.complexity,
                }
            )
            continue
        applied = group.loc[group["Applied"]]
        total = len(group)
        selected = len(applied)
        wins = int(applied["Evaluation Win"].sum())
        base_total = float(group["Base Absolute Error"].sum())
        policy_total = float(group["Policy Absolute Error"].sum())
        actual_total = float(group["Absolute Actual"].sum())
        policy_numerator = (
            group["Base Absolute Error"] - group["Policy Absolute Error"]
        ).to_numpy(dtype=float)
        policy_ci = _bootstrap_ratio(
            policy_numerator,
            group["Absolute Actual"].to_numpy(dtype=float),
            args.bootstrap_reps,
            args.bootstrap_seed + offset,
        )
        conditional_ci = _bootstrap_ratio(
            (
                applied["Base Absolute Error"] - applied["Policy Absolute Error"]
            ).to_numpy(dtype=float),
            applied["Absolute Actual"].to_numpy(dtype=float),
            args.bootstrap_reps,
            args.bootstrap_seed + 10_000 + offset,
        )
        rows.append(
            {
                "Policy ID": policy_id,
                "Block": spec.block,
                "Policy": spec.label,
                "Status": "ready",
                "Skip Reason": "",
                "Complexity": spec.complexity,
                "Selected Conditions": selected,
                "Total Conditions": total,
                "Coverage": selected / total,
                "Wins": wins,
                "Negative Transfers": selected - wins,
                "Negative-transfer Rate": (selected - wins) / selected if selected else np.nan,
                "Win Rate When Applied": wins / selected if selected else np.nan,
                "Models Selected": int(applied["Model"].nunique()),
                "Horizon Blocks Selected": int(applied["Horizon Block"].nunique()),
                "Policy Base WAPE": base_total / actual_total,
                "Policy WAPE": policy_total / actual_total,
                "Policy Gain": (base_total - policy_total) / actual_total,
                "Policy Gain CI Lower": policy_ci[0],
                "Policy Gain Bootstrap Median": policy_ci[1],
                "Policy Gain CI Upper": policy_ci[2],
                "Conditional Gain": (
                    float(
                        (applied["Base Absolute Error"] - applied["Policy Absolute Error"]).sum()
                        / applied["Absolute Actual"].sum()
                    )
                    if selected
                    else np.nan
                ),
                "Conditional Gain CI Lower": conditional_ci[0],
                "Conditional Gain CI Upper": conditional_ci[2],
            }
        )
    return pd.DataFrame(rows)


def mark_pareto(summary: pd.DataFrame, coverage_floor: float) -> pd.DataFrame:
    output = summary.copy()
    output["Pareto Eligible"] = (
        output["Status"].eq("ready")
        & output["Coverage"].fillna(0).ge(coverage_floor)
        & ~output["Policy ID"].eq("B0")
    )
    output["Pareto"] = False
    candidates = output.loc[output["Pareto Eligible"]]
    for index, row in candidates.iterrows():
        dominated = False
        for other_index, other in candidates.iterrows():
            if index == other_index:
                continue
            weak = (
                other["Policy Gain"] >= row["Policy Gain"]
                and other["Coverage"] >= row["Coverage"]
                and other["Negative-transfer Rate"] <= row["Negative-transfer Rate"]
            )
            strict = (
                other["Policy Gain"] > row["Policy Gain"]
                or other["Coverage"] > row["Coverage"]
                or other["Negative-transfer Rate"] < row["Negative-transfer Rate"]
            )
            if weak and strict:
                dominated = True
                break
        output.loc[index, "Pareto"] = not dominated
    return output


def subgroup_summary(decisions: pd.DataFrame) -> pd.DataFrame:
    ready = decisions.loc[decisions["Status"].eq("ready")].copy()
    rows: list[dict[str, Any]] = []
    for dimensions in (["Model"], ["Horizon Block"]):
        grouping = ["Policy ID", "Block", "Policy", *dimensions]
        for keys, group in ready.groupby(grouping, sort=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            applied = group.loc[group["Applied"]]
            actual = float(group["Absolute Actual"].sum())
            row = dict(zip(grouping, keys, strict=True))
            row.update(
                {
                    "Subgroup Type": dimensions[0],
                    "Conditions": len(group),
                    "Selected Conditions": len(applied),
                    "Coverage": len(applied) / len(group),
                    "Negative Transfers": int(
                        len(applied) - applied["Evaluation Win"].sum()
                    ),
                    "Policy Gain": float(
                        (group["Base Absolute Error"] - group["Policy Absolute Error"]).sum()
                        / actual
                    ),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def lagged_alignment_transitions(window_input: Path, methods: Iterable[str]) -> pd.DataFrame:
    window = pd.read_csv(window_input)
    window = window.loc[window["Method"].isin(list(methods))].copy()
    require_columns(
        window,
        KEYS + ["Window", "Cosine Alignment", "L2 Recoverable Fraction", "Calibration WAPE Gain"],
        "window input",
    )
    order = {name: index for index, name in enumerate(sorted(window["Window"].unique()))}
    window["Window Order"] = window["Window"].map(order)
    window = window.sort_values(KEYS + ["Window Order"])
    group_keys = KEYS
    for column in ("Window", "Cosine Alignment", "L2 Recoverable Fraction", "Calibration WAPE Gain"):
        window[f"Next {column}"] = window.groupby(group_keys)[column].shift(-1)
    transitions = window.dropna(subset=["Next Calibration WAPE Gain"]).copy()
    transitions = transitions.rename(
        columns={
            "Window": "Feature Window",
            "Next Window": "Evaluation Window",
            "Next Calibration WAPE Gain": "Next-window WAPE Gain",
        }
    )
    transitions["Next-window Win"] = transitions["Next-window WAPE Gain"] > 0
    return transitions


def lagged_alignment_summary(transitions: pd.DataFrame) -> pd.DataFrame:
    rules = {
        "A0 Cosine > 0": transitions["Cosine Alignment"] > 0,
        "A1 NAM > 0": transitions["L2 Recoverable Fraction"] > 0,
        "A2 WAPE gain > 0": transitions["Calibration WAPE Gain"] > 0,
        "A3 NAM and WAPE > 0": (transitions["L2 Recoverable Fraction"] > 0)
        & (transitions["Calibration WAPE Gain"] > 0),
    }
    rows = []
    for name, mask in rules.items():
        selected = transitions.loc[mask]
        rows.append(
            {
                "Rule": name,
                "Transitions": len(transitions),
                "Selected Transitions": len(selected),
                "Coverage": len(selected) / len(transitions) if len(transitions) else np.nan,
                "Next-window Wins": int(selected["Next-window Win"].sum()),
                "Next-window Win Rate": (
                    float(selected["Next-window Win"].mean()) if len(selected) else np.nan
                ),
                "Mean Next-window WAPE Gain": (
                    float(selected["Next-window WAPE Gain"].mean())
                    if len(selected)
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_risk_coverage(summary: pd.DataFrame, output: Path) -> None:
    ready = summary.loc[
        summary["Status"].eq("ready") & summary["Coverage"].gt(0)
    ].copy()
    fig, ax = plt.subplots(figsize=(9, 6))
    for block, group in ready.groupby("Block"):
        ax.scatter(
            group["Coverage"] * 100,
            group["Negative-transfer Rate"] * 100,
            label=block,
            s=48,
            alpha=0.75,
        )
    pareto = ready.loc[ready["Pareto"]]
    if not pareto.empty:
        ax.scatter(
            pareto["Coverage"] * 100,
            pareto["Negative-transfer Rate"] * 100,
            s=170,
            facecolors="none",
            edgecolors="black",
            linewidths=1.8,
            label="Pareto",
        )
    ax.set_xlabel("Selection coverage (%)")
    ax.set_ylabel("Negative-transfer rate when applied (%)")
    ax.set_title("Mechanism-informed ablation risk–coverage map")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


def _fmt(value: Any, percent: bool = False) -> str:
    if value is None or not np.isfinite(float(value)):
        return "N/A"
    return f"{100 * float(value):.2f}%" if percent else f"{float(value):.6f}"


def report_text(
    summary: pd.DataFrame,
    validation: dict[str, Any],
    specs: list[PolicySpec],
    lagged: pd.DataFrame,
    runtime: float,
) -> str:
    ready = summary.loc[summary["Status"].eq("ready")].copy()
    top = ready.sort_values(["Policy Gain", "Coverage"], ascending=False).head(15)
    pareto = ready.loc[ready["Pareto"]].sort_values("Coverage", ascending=False)
    rows = [
        "# Mechanism-Informed Selective Reconciliation: Ablation Run",
        "",
        "## Status",
        "",
        "- Scope: retrospective Phase-A development",
        "- Confirmatory: no",
        "- Policy decisions use calibration diagnostics only",
        "- Evaluation outcomes are used only after decisions are fixed",
        f"- Models: {', '.join(validation['models'])}",
        f"- Methods: {', '.join(validation['methods'])}",
        f"- Conditions: {validation['conditions']}",
        f"- Policy specifications: {len(specs)}",
        "",
        "## Top policies by retrospective policy gain",
        "",
        "| ID | Block | Policy | Coverage | Negative transfer | Policy gain | Pareto |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for _, row in top.iterrows():
        rows.append(
            f"| {row['Policy ID']} | {row['Block']} | {row['Policy']} | "
            f"{_fmt(row['Coverage'], True)} | {_fmt(row['Negative-transfer Rate'], True)} | "
            f"{_fmt(row['Policy Gain'], True)} | {'Yes' if row['Pareto'] else 'No'} |"
        )
    rows.extend(
        [
            "",
            "## Pareto policies",
            "",
            "| ID | Policy | Coverage | Negative transfer | Policy gain |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for _, row in pareto.iterrows():
        rows.append(
            f"| {row['Policy ID']} | {row['Policy']} | {_fmt(row['Coverage'], True)} | "
            f"{_fmt(row['Negative-transfer Rate'], True)} | {_fmt(row['Policy Gain'], True)} |"
        )
    rows.extend(
        [
            "",
            "## Lagged alignment audit",
            "",
            "This audit uses one calibration half-year's alignment to classify the next half-year. "
            "HER and incoherence are not yet available per window, so this is not the full prospective policy test.",
            "",
            "| Rule | Coverage | Next-window win rate | Mean next-window gain |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for _, row in lagged.iterrows():
        rows.append(
            f"| {row['Rule']} | {_fmt(row['Coverage'], True)} | "
            f"{_fmt(row['Next-window Win Rate'], True)} | "
            f"{_fmt(row['Mean Next-window WAPE Gain'], True)} |"
        )
    rows.extend(
        [
            "",
            "## Claim boundary",
            "",
            "These results rank exploratory ablations on an already inspected interval. They must not be used to freeze a confirmatory finalist. A full prospective run requires window-level HER and incoherence, followed by an untouched period or independent airport cohort.",
            "",
            "## Runtime",
            "",
            f"- {runtime:.3f} seconds",
            "",
        ]
    )
    return "\n".join(rows)


def main() -> None:
    started = time.perf_counter()
    args = parse_args()
    if args.bootstrap_reps <= 0:
        raise ValueError("--bootstrap-reps must be positive")
    if not 0 <= args.pareto_coverage_floor <= 1:
        raise ValueError("--pareto-coverage-floor must be between 0 and 1")
    panel, validation = build_panel(args)
    specs = build_policy_specs(args.methods)
    decisions = evaluate_policies(panel, specs, args)
    summary = summarize_policies(decisions, specs, args)
    summary = mark_pareto(summary, args.pareto_coverage_floor)
    subgroups = subgroup_summary(decisions)
    transitions = lagged_alignment_transitions(args.window_input, args.methods)
    lagged = lagged_alignment_summary(transitions)
    runtime = time.perf_counter() - started

    args.table_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(args.table_dir / "mechanism_ablation_panel.csv", index=False)
    decisions.to_csv(args.table_dir / "mechanism_ablation_decisions.csv", index=False)
    summary.to_csv(args.table_dir / "mechanism_ablation_policy_summary.csv", index=False)
    summary.loc[summary["Pareto"]].to_csv(
        args.table_dir / "mechanism_ablation_pareto.csv", index=False
    )
    subgroups.to_csv(args.table_dir / "mechanism_ablation_subgroups.csv", index=False)
    transitions.to_csv(args.table_dir / "lagged_alignment_transitions.csv", index=False)
    lagged.to_csv(args.table_dir / "lagged_alignment_summary.csv", index=False)
    pd.DataFrame([asdict(spec) for spec in specs]).to_csv(
        args.table_dir / "mechanism_ablation_manifest.csv", index=False
    )
    plot_risk_coverage(summary, args.figure_dir / "mechanism_ablation_risk_coverage.png")
    run_summary = {
        "experiment": "mechanism-informed selective reconciliation ablation",
        "analysis_scope": "retrospective_phase_A_development",
        "confirmatory": False,
        "policy_count": len(specs),
        "ready_policy_count": int(summary["Status"].eq("ready").sum()),
        "skipped_policy_count": int(summary["Status"].eq("skipped").sum()),
        "pareto_policy_ids": summary.loc[summary["Pareto"], "Policy ID"].tolist(),
        "finalists_frozen": [],
        "finalist_note": "No finalist is frozen from an already inspected outcome interval.",
        "validation": validation,
        "arguments": {
            "methods": args.methods,
            "bootstrap_reps": args.bootstrap_reps,
            "bootstrap_seed": args.bootstrap_seed,
            "lcb_critical": args.lcb_critical,
            "prior_strength": args.prior_strength,
            "incoherence_epsilon": args.incoherence_epsilon,
            "no_op_epsilon": args.no_op_epsilon,
            "pareto_coverage_floor": args.pareto_coverage_floor,
        },
        "runtime_seconds": runtime,
    }
    (args.table_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = report_text(summary, validation, specs, lagged, runtime)
    (args.report_dir / "mechanism_ablation_report.md").write_text(
        report, encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    main()
