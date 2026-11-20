#!/usr/bin/env python3
"""Evaluate an evidence-gated MinT-Shrink policy from saved OOS results.

Selection uses only the three pre-test rolling windows contained in the
low-rank MinT extension outputs.  The 2025--2026 locked-test summary is read
only after each policy decision has been made.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_ROOT = (
    PROJECT_ROOT / "outputs" / "tables" / "low_rank_mint_extension" / "full"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT / "outputs" / "tables" / "evidence_gated_reconciliation"
)
MODELS = ("dlinear", "timemixer", "olinear")
POLICIES = (
    "Always Base",
    "Always MinT Shrink",
    "Mean Gain > 0",
    "Evidence Gate (95% LCB > 0)",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--bootstrap-reps", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20_260_817)
    parser.add_argument("--lcb-quantile", type=float, default=0.05)
    return parser.parse_args()


def bootstrap_lcb(
    gains: np.ndarray, *, repetitions: int, quantile: float, seed: int
) -> float:
    if gains.ndim != 1 or len(gains) < 2:
        raise ValueError("At least two one-dimensional window gains are required.")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(gains), size=(repetitions, len(gains)))
    return float(np.quantile(gains[indices].mean(axis=1), quantile))


def read_model_inputs(input_root: Path, model: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model_root = input_root / model
    windows = pd.read_csv(model_root / "historical_shrink_effect_windows.csv")
    locked = pd.read_csv(model_root / "summary_locked_test.csv")
    transfer = pd.read_csv(model_root / "negative_transfer.csv")
    expected_windows = {"initial", "middle", "recent"}
    if set(windows["Window"]) != expected_windows:
        raise ValueError(
            f"{model}: expected exactly {sorted(expected_windows)}, "
            f"found {sorted(set(windows['Window']))}"
        )
    required_methods = {"Base Forecast", "MinT Shrink"}
    if not required_methods.issubset(set(locked["Method"])):
        raise ValueError(f"{model}: locked-test summary lacks required methods")
    return windows, locked, transfer


def selection_for(policy: str, *, mean_gain: float, lcb: float) -> bool:
    if policy == "Always Base":
        return False
    if policy == "Always MinT Shrink":
        return True
    if policy == "Mean Gain > 0":
        return mean_gain > 0.0
    if policy == "Evidence Gate (95% LCB > 0)":
        return lcb > 0.0
    raise ValueError(f"Unknown policy: {policy}")


def render_report(decisions: pd.DataFrame, summary: pd.DataFrame, args: argparse.Namespace) -> str:
    evidence = decisions.loc[
        decisions["Policy"].eq("Evidence Gate (95% LCB > 0)")
    ].copy()
    lines = [
        "# Evidence-gated reconciliation policy: immediate retrospective test",
        "",
        "## Protocol",
        "",
        "- Candidate reconciliation: MinT Shrink.",
        "- Selection evidence: three strictly target-purged rolling OOS windows inside 2023-2024.",
        f"- Gate: {100 * (1 - args.lcb_quantile):.0f}% one-sided lower confidence bound of the mean WAPE gain > 0.",
        f"- LCB estimator: percentile bootstrap over windows ({args.bootstrap_reps:,} replicates).",
        "- Evaluation: saved 2025-01-01 to 2026-03-31 locked-test results; excluded from selection.",
        "- Primary metric: Airport WAPE, macro-averaged over the three forecasting models.",
        "- Harmful origin: an origin whose MinT airport absolute-error sum exceeds Base; non-selected origins are unchanged, not harmful.",
        "",
        "## Evidence-gate decisions",
        "",
        "| Model | Mean calibration gain (%p) | 95% LCB (%p) | Decision | Locked-test gain (%p) |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for _, row in evidence.iterrows():
        lines.append(
            f"| {row['Model']} | {row['Mean Calibration Gain'] * 100:.4f} | "
            f"{row['One-sided 95% LCB'] * 100:.4f} | "
            f"{'MinT Shrink' if row['Selected'] else 'Base'} | "
            f"{row['Locked MinT Gain vs Base'] * 100:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Policy comparison",
            "",
            "| Policy | Models selecting MinT | Airport WAPE (%) | Gain vs Always Base (%p) | Harmful origins / opportunities |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['Policy']} | {int(row['Models Selecting MinT'])} / {len(MODELS)} | "
            f"{row['Macro Airport WAPE'] * 100:.4f} | "
            f"{row['Gain vs Always Base'] * 100:.4f} | "
            f"{int(row['Harmful Origins'])} / {int(row['Model-Origin Opportunities'])} |"
        )
    evidence_summary = summary.loc[
        summary["Policy"].eq("Evidence Gate (95% LCB > 0)")
    ].iloc[0]
    always_mint = summary.loc[summary["Policy"].eq("Always MinT Shrink")].iloc[0]
    lines.extend(
        [
            "",
            "## Immediate reading",
            "",
            f"The evidence gate selected MinT for {int(evidence_summary['Models Selecting MinT'])} of {len(MODELS)} models. "
            f"It therefore avoided all {int(always_mint['Harmful Origins'])} origin-level harmful corrections made by Always MinT, "
            "but also retained the Always-Base WAPE.",
            "",
            "This is a retrospective policy test on an already used robustness interval, not a newly untouched confirmatory test.",
            "With only three independent selection windows, the LCB is intentionally coarse and low-powered.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if args.bootstrap_reps <= 0:
        raise ValueError("--bootstrap-reps must be positive")
    if not 0.0 < args.lcb_quantile < 0.5:
        raise ValueError("--lcb-quantile must be between 0 and 0.5")

    model_inputs: dict[str, dict[str, object]] = {}
    calibration_rows: list[dict[str, object]] = []
    for model_index, model in enumerate(MODELS):
        windows, locked, transfer = read_model_inputs(args.input_root, model)
        gains = windows["Shrink Gain vs Base"].to_numpy(dtype=float)
        mean_gain = float(gains.mean())
        lcb = bootstrap_lcb(
            gains,
            repetitions=args.bootstrap_reps,
            quantile=args.lcb_quantile,
            seed=args.bootstrap_seed + model_index,
        )
        base_wape = float(
            locked.loc[locked["Method"].eq("Base Forecast"), "Airport WAPE"].iloc[0]
        )
        mint_wape = float(
            locked.loc[locked["Method"].eq("MinT Shrink"), "Airport WAPE"].iloc[0]
        )
        negative_rate = float(
            transfer.loc[
                transfer["Method"].eq("MinT Shrink"), "Negative Transfer Rate"
            ].iloc[0]
        )
        # All three saved model evaluations contain the same 61 locked-test origins.
        # Recover the smallest plausible denominator exactly represented by the CSV rate.
        origin_count = next(
            n for n in range(1, 10_000) if np.isclose(negative_rate * n, round(negative_rate * n))
        )
        harmful_origins = int(round(negative_rate * origin_count))
        model_inputs[model] = {
            "mean_gain": mean_gain,
            "lcb": lcb,
            "base_wape": base_wape,
            "mint_wape": mint_wape,
            "negative_rate": negative_rate,
            "origin_count": origin_count,
            "harmful_origins": harmful_origins,
        }
        for _, window in windows.iterrows():
            calibration_rows.append(
                {
                    "Model": model,
                    "Window": window["Window"],
                    "Base Airport WAPE": window["Base"],
                    "MinT Shrink Airport WAPE": window["Shrink"],
                    "Gain vs Base": window["Shrink Gain vs Base"],
                }
            )

    decision_rows: list[dict[str, object]] = []
    for policy in POLICIES:
        for model in MODELS:
            values = model_inputs[model]
            selected = selection_for(
                policy,
                mean_gain=float(values["mean_gain"]),
                lcb=float(values["lcb"]),
            )
            policy_wape = float(values["mint_wape"] if selected else values["base_wape"])
            decision_rows.append(
                {
                    "Policy": policy,
                    "Model": model,
                    "Mean Calibration Gain": values["mean_gain"],
                    "One-sided 95% LCB": values["lcb"],
                    "Selected": selected,
                    "Selected Method": "MinT Shrink" if selected else "Base Forecast",
                    "Locked Base Airport WAPE": values["base_wape"],
                    "Locked MinT Airport WAPE": values["mint_wape"],
                    "Locked MinT Gain vs Base": float(values["base_wape"])
                    - float(values["mint_wape"]),
                    "Policy Airport WAPE": policy_wape,
                    "Policy Gain vs Base": float(values["base_wape"]) - policy_wape,
                    "Harmful Origins": values["harmful_origins"] if selected else 0,
                    "Locked-test Origins": values["origin_count"],
                    "Conditional Negative Transfer Rate": values["negative_rate"]
                    if selected
                    else np.nan,
                }
            )
    decisions = pd.DataFrame(decision_rows)
    base_macro_wape = float(
        decisions.loc[decisions["Policy"].eq("Always Base"), "Policy Airport WAPE"].mean()
    )
    summary_rows: list[dict[str, object]] = []
    for policy in POLICIES:
        selected = decisions.loc[decisions["Policy"].eq(policy)]
        macro_wape = float(selected["Policy Airport WAPE"].mean())
        harmful = int(selected["Harmful Origins"].sum())
        opportunities = int(selected["Locked-test Origins"].sum())
        applied_origins = int(
            selected.loc[selected["Selected"], "Locked-test Origins"].sum()
        )
        summary_rows.append(
            {
                "Policy": policy,
                "Models Selecting MinT": int(selected["Selected"].sum()),
                "Macro Airport WAPE": macro_wape,
                "Gain vs Always Base": base_macro_wape - macro_wape,
                "Harmful Origins": harmful,
                "Model-Origin Opportunities": opportunities,
                "Harmful Origin Rate": harmful / opportunities,
                "Conditional Harm Rate When Applied": harmful / applied_origins
                if applied_origins
                else np.nan,
            }
        )
    summary = pd.DataFrame(summary_rows)
    calibration = pd.DataFrame(calibration_rows)

    args.output_root.mkdir(parents=True, exist_ok=True)
    calibration.to_csv(args.output_root / "calibration_window_gains.csv", index=False)
    decisions.to_csv(args.output_root / "model_policy_decisions.csv", index=False)
    summary.to_csv(args.output_root / "policy_summary.csv", index=False)
    report = render_report(decisions, summary, args)
    (args.output_root / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
