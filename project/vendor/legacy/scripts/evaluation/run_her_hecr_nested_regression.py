#!/usr/bin/env python3
"""Run nested HER -> HECR-gain regressions from experiment-2 conditions.

This is a downstream diagnostic.  It does not rebuild forecasts, refit HECR,
or estimate HER.  It reads ``model_horizon_conditions.csv`` created by
``run_her_hecr_gain_experiment.py`` and compares:

    M0: Gain ~ HER
    M1: Gain ~ HER + Forecaster FE
    M2: Gain ~ HER + Forecaster FE + Horizon-block FE
    M3: Gain ~ HER + Forecaster FE + Horizon-block FE + Calibration Base WAPE

The main outputs are the HER-slope path with HC3 confidence intervals,
HER--Calibration-WAPE correlations, and M3 variance-inflation factors (VIFs).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/eurocontrol-matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, t as student_t


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONDITIONS = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "her_hecr_gain_experiment"
    / "model_horizon_conditions.csv"
)
DEFAULT_TABLE_DIR = (
    PROJECT_ROOT / "outputs" / "tables" / "her_hecr_nested_regression"
)
DEFAULT_FIGURE_DIR = (
    PROJECT_ROOT / "outputs" / "figures" / "her_hecr_nested_regression"
)
DEFAULT_REPORT_DIR = (
    PROJECT_ROOT / "outputs" / "reports" / "her_hecr_nested_regression"
)
DEFAULT_OUTCOME = "HECR Gain vs Bias-only"
HER_COLUMN = "Calibration HER"
CALIBRATION_WAPE_COLUMN = "Calibration Base WAPE"
EPSILON = 1e-12

MODEL_SPECS = (
    {
        "Model": "M0",
        "Model Label": "Raw",
        "Forecaster FE": False,
        "Horizon Block FE": False,
        "Calibration WAPE": False,
        "Formula": "Gain ~ HER",
    },
    {
        "Model": "M1",
        "Model Label": "+ Forecaster FE",
        "Forecaster FE": True,
        "Horizon Block FE": False,
        "Calibration WAPE": False,
        "Formula": "Gain ~ HER + Forecaster",
    },
    {
        "Model": "M2",
        "Model Label": "+ Horizon block",
        "Forecaster FE": True,
        "Horizon Block FE": True,
        "Calibration WAPE": False,
        "Formula": "Gain ~ HER + Forecaster + HorizonBlock",
    },
    {
        "Model": "M3",
        "Model Label": "+ Calibration WAPE",
        "Forecaster FE": True,
        "Horizon Block FE": True,
        "Calibration WAPE": True,
        "Formula": (
            "Gain ~ HER + Forecaster + HorizonBlock + CalibrationBaseWAPE"
        ),
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", type=Path, default=DEFAULT_CONDITIONS)
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--outcome", default=DEFAULT_OUTCOME)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    args = parser.parse_args()
    if not 0.5 < args.confidence_level < 1.0:
        parser.error("--confidence-level must be between 0.5 and 1.0")
    return args


def load_conditions(path: Path, outcome: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Condition table not found: {path}\n"
            "Run scripts/evaluation/run_her_hecr_gain_experiment.py first."
        )
    frame = pd.read_csv(path)
    required = {
        "Forecaster",
        "Horizon",
        "Horizon Block",
        HER_COLUMN,
        CALIBRATION_WAPE_COLUMN,
        outcome,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Condition table is missing columns: {missing}")
    frame = frame.copy()
    numeric = ["Horizon", HER_COLUMN, CALIBRATION_WAPE_COLUMN, outcome]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[numeric].isna().any().any():
        raise ValueError("Condition table contains missing/non-numeric analysis values.")
    if frame.duplicated(["Forecaster", "Horizon"]).any():
        raise ValueError("Forecaster x Horizon conditions are not unique.")
    if frame["Forecaster"].nunique() < 2:
        raise ValueError("At least two forecasters are required for nested FE analysis.")
    if frame["Horizon Block"].nunique() < 2:
        raise ValueError("At least two horizon blocks are required.")
    return frame.sort_values(["Forecaster", "Horizon"]).reset_index(drop=True)


def build_design_matrix(
    frame: pd.DataFrame,
    *,
    forecaster_fe: bool,
    horizon_block_fe: bool,
    calibration_wape: bool,
) -> pd.DataFrame:
    pieces: list[pd.DataFrame | pd.Series] = [
        pd.Series(1.0, index=frame.index, name="Intercept"),
        frame[HER_COLUMN].rename(HER_COLUMN),
    ]
    if forecaster_fe:
        pieces.append(
            pd.get_dummies(
                frame["Forecaster"],
                prefix="Forecaster",
                drop_first=True,
                dtype=float,
            )
        )
    if horizon_block_fe:
        pieces.append(
            pd.get_dummies(
                frame["Horizon Block"],
                prefix="HorizonBlock",
                drop_first=True,
                dtype=float,
            )
        )
    if calibration_wape:
        pieces.append(frame[CALIBRATION_WAPE_COLUMN].rename(CALIBRATION_WAPE_COLUMN))
    design = pd.concat(pieces, axis=1).astype(float)
    if np.linalg.matrix_rank(design.to_numpy()) != design.shape[1]:
        raise ValueError(
            "The requested design matrix is rank deficient. Check FE categories "
            "and Calibration Base WAPE variation."
        )
    return design


def fit_ols_hc3(
    design: pd.DataFrame,
    outcome: pd.Series,
    *,
    confidence_level: float,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    x = design.to_numpy(dtype=float)
    y = outcome.to_numpy(dtype=float)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    fitted = x @ beta
    residual = y - fitted
    xtx_inverse = np.linalg.inv(x.T @ x)
    leverage = np.einsum("ij,jk,ik->i", x, xtx_inverse, x)
    adjusted_residual = residual / np.maximum(1.0 - leverage, 1e-8)
    meat = x.T @ (x * np.square(adjusted_residual)[:, None])
    covariance = xtx_inverse @ meat @ xtx_inverse
    standard_error = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    rank = int(np.linalg.matrix_rank(x))
    degrees_of_freedom = max(len(y) - rank, 1)
    alpha = 1.0 - confidence_level
    critical = float(student_t.ppf(1.0 - alpha / 2.0, degrees_of_freedom))
    statistic = np.divide(
        beta,
        standard_error,
        out=np.full_like(beta, np.nan),
        where=standard_error > 0.0,
    )
    coefficients = pd.DataFrame(
        {
            "Term": design.columns.astype(str),
            "Coefficient": beta,
            "HC3 Standard Error": standard_error,
            "CI Lower": beta - critical * standard_error,
            "CI Upper": beta + critical * standard_error,
            "t Statistic": statistic,
            "Two-sided P": 2.0 * student_t.sf(
                np.abs(statistic), df=degrees_of_freedom
            ),
        }
    )
    centered_total = float(np.square(y - y.mean()).sum())
    residual_sum = float(np.square(residual).sum())
    r_squared = 1.0 - residual_sum / centered_total
    adjusted_r_squared = 1.0 - (
        (1.0 - r_squared) * (len(y) - 1) / degrees_of_freedom
    )
    sigma2_mle = max(residual_sum / len(y), EPSILON)
    summary = {
        "Observations": int(len(y)),
        "Parameters": int(rank),
        "Residual Degrees of Freedom": int(degrees_of_freedom),
        "R Squared": float(r_squared),
        "Adjusted R Squared": float(adjusted_r_squared),
        "RMSE": float(np.sqrt(np.mean(np.square(residual)))),
        "AIC": float(len(y) * np.log(sigma2_mle) + 2.0 * rank),
        "BIC": float(len(y) * np.log(sigma2_mle) + np.log(len(y)) * rank),
    }
    return coefficients, summary


def fit_nested_models(
    frame: pd.DataFrame,
    *,
    outcome: str,
    confidence_level: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries: list[dict[str, Any]] = []
    coefficient_tables: list[pd.DataFrame] = []
    for spec in MODEL_SPECS:
        design = build_design_matrix(
            frame,
            forecaster_fe=bool(spec["Forecaster FE"]),
            horizon_block_fe=bool(spec["Horizon Block FE"]),
            calibration_wape=bool(spec["Calibration WAPE"]),
        )
        coefficients, fit = fit_ols_hc3(
            design,
            frame[outcome],
            confidence_level=confidence_level,
        )
        coefficients.insert(0, "Model", spec["Model"])
        coefficients.insert(1, "Model Label", spec["Model Label"])
        coefficients.insert(2, "Formula", spec["Formula"])
        coefficient_tables.append(coefficients)
        her = coefficients.loc[coefficients["Term"].eq(HER_COLUMN)].iloc[0]
        summaries.append(
            {
                **spec,
                **fit,
                "HER Slope": float(her["Coefficient"]),
                "HER Slope HC3 SE": float(her["HC3 Standard Error"]),
                "HER Slope CI Lower": float(her["CI Lower"]),
                "HER Slope CI Upper": float(her["CI Upper"]),
                "HER Slope Two-sided P": float(her["Two-sided P"]),
                "HER Slope Positive": bool(float(her["Coefficient"]) > 0.0),
                "HER CI Excludes Zero": bool(
                    float(her["CI Lower"]) > 0.0 or float(her["CI Upper"]) < 0.0
                ),
            }
        )
    summary = pd.DataFrame(summaries)
    raw_sign = np.sign(float(summary.loc[summary["Model"].eq("M0"), "HER Slope"].iloc[0]))
    summary["Sign vs M0"] = np.where(
        np.sign(summary["HER Slope"].to_numpy(dtype=float)) == raw_sign,
        "same",
        "reversed",
    )
    return summary, pd.concat(coefficient_tables, ignore_index=True)


def correlation_diagnostics(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def add(scope: str, group: str, selected: pd.DataFrame) -> None:
        pearson = pearsonr(selected[HER_COLUMN], selected[CALIBRATION_WAPE_COLUMN])
        spearman = spearmanr(selected[HER_COLUMN], selected[CALIBRATION_WAPE_COLUMN])
        rows.append(
            {
                "Scope": scope,
                "Group": group,
                "Observations": int(len(selected)),
                "Pearson Correlation": float(pearson.statistic),
                "Pearson P": float(pearson.pvalue),
                "Spearman Correlation": float(spearman.statistic),
                "Spearman P": float(spearman.pvalue),
            }
        )

    add("Overall", "All", frame)
    for forecaster, selected in frame.groupby("Forecaster", sort=False):
        add("Forecaster", str(forecaster), selected)
    for block, selected in frame.groupby("Horizon Block", sort=True):
        add("Horizon Block", str(block), selected)
    return pd.DataFrame(rows)


def variance_inflation_factors(design: pd.DataFrame) -> pd.DataFrame:
    """Calculate VIF for every non-intercept term in the full M3 design."""
    rows: list[dict[str, Any]] = []
    for column in design.columns:
        if column == "Intercept":
            continue
        y = design[column].to_numpy(dtype=float)
        other_columns = [name for name in design.columns if name != column]
        x = design[other_columns].to_numpy(dtype=float)
        fitted = x @ np.linalg.lstsq(x, y, rcond=None)[0]
        residual_sum = float(np.square(y - fitted).sum())
        total_sum = float(np.square(y - y.mean()).sum())
        r_squared = 1.0 - residual_sum / total_sum if total_sum > EPSILON else 1.0
        vif = float(1.0 / max(1.0 - r_squared, EPSILON))
        rows.append(
            {
                "Term": column,
                "Auxiliary R Squared": r_squared,
                "VIF": vif,
                "Tolerance": float(1.0 / vif),
                "VIF >= 5": bool(vif >= 5.0),
                "VIF >= 10": bool(vif >= 10.0),
            }
        )
    return pd.DataFrame(rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def transition_diagnostics(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    previous = None
    for row in summary.to_dict(orient="records"):
        if previous is None:
            rows.append(
                {
                    "Transition": "Start at M0",
                    "Added Control": "None",
                    "Previous HER Slope": np.nan,
                    "Current HER Slope": row["HER Slope"],
                    "Slope Change": np.nan,
                    "Sign Reversed": False,
                }
            )
        else:
            added = {
                "M1": "Forecaster FE",
                "M2": "Horizon Block FE",
                "M3": "Calibration Base WAPE",
            }[str(row["Model"])]
            previous_slope = float(previous["HER Slope"])
            current_slope = float(row["HER Slope"])
            rows.append(
                {
                    "Transition": f"{previous['Model']} → {row['Model']}",
                    "Added Control": added,
                    "Previous HER Slope": previous_slope,
                    "Current HER Slope": current_slope,
                    "Slope Change": current_slope - previous_slope,
                    "Sign Reversed": bool(
                        np.sign(previous_slope) != np.sign(current_slope)
                    ),
                }
            )
        previous = row
    return pd.DataFrame(rows)


def plot_slope_path(summary: pd.DataFrame, path: Path) -> None:
    x = np.arange(len(summary))
    slope = summary["HER Slope"].to_numpy(dtype=float)
    lower = summary["HER Slope CI Lower"].to_numpy(dtype=float)
    upper = summary["HER Slope CI Upper"].to_numpy(dtype=float)
    errors = np.vstack([slope - lower, upper - slope])
    colors = ["#4c78a8" if value >= 0 else "#d62728" for value in slope]
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    ax.errorbar(
        x,
        slope,
        yerr=errors,
        fmt="none",
        ecolor="#555555",
        elinewidth=1.7,
        capsize=5,
        zorder=1,
    )
    ax.scatter(x, slope, c=colors, s=70, zorder=2)
    ax.plot(x, slope, color="#888888", linewidth=1.2, zorder=0)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(x, summary["Model Label"], rotation=15, ha="right")
    ax.set_ylabel("HER slope on HECR gain")
    ax.set_title("Nested-regression HER slope path (HC3 confidence intervals)")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_her_wape_correlation(frame: pd.DataFrame, path: Path) -> None:
    colors = {"DLinear": "#4c78a8", "TimeMixer": "#f58518", "OLinear": "#54a24b"}
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for forecaster, selected in frame.groupby("Forecaster", sort=False):
        ax.scatter(
            selected[HER_COLUMN],
            100.0 * selected[CALIBRATION_WAPE_COLUMN],
            label=str(forecaster),
            color=colors.get(str(forecaster)),
            alpha=0.8,
            s=42,
        )
    overall = pearsonr(frame[HER_COLUMN], frame[CALIBRATION_WAPE_COLUMN])
    ax.set_xlabel("Calibration HER")
    ax.set_ylabel("Calibration Base WAPE (%)")
    ax.set_title(f"HER vs Calibration Base WAPE (Pearson r={overall.statistic:.3f})")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_(empty)_"
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def build_report(
    summary: pd.DataFrame,
    transitions: pd.DataFrame,
    correlations: pd.DataFrame,
    vif: pd.DataFrame,
    *,
    outcome: str,
    confidence_level: float,
) -> str:
    slope_columns = [
        "Model",
        "Model Label",
        "Formula",
        "HER Slope",
        "HER Slope HC3 SE",
        "HER Slope CI Lower",
        "HER Slope CI Upper",
        "HER Slope Two-sided P",
        "R Squared",
        "Sign vs M0",
    ]
    main_vif = vif.loc[
        vif["Term"].isin([HER_COLUMN, CALIBRATION_WAPE_COLUMN])
    ]
    return f"""# HER → HECR Gain Nested Regression Diagnostic

## Outcome

`{outcome}`

## Nested HER-slope path

{markdown_table(summary[slope_columns].round(8))}

Confidence level: {confidence_level:.1%}. Intervals use HC3 standard errors and a Student-t critical value.

## Control-addition transitions

{markdown_table(transitions.round(8))}

## HER and Calibration Base WAPE correlation

{markdown_table(correlations.round(8))}

## Primary continuous-variable VIFs in M3

{markdown_table(main_vif.round(8))}

## Full M3 VIF table

{markdown_table(vif.round(8))}

## Interpretation guardrails

- M0 through M3 use the same model × horizon conditions and differ only by added controls.
- A sign reversal at M3 together with a high HER or Calibration-WAPE VIF is consistent with multicollinearity or a suppression effect, but does not by itself prove over-control.
- Calibration Base WAPE remains in the prespecified primary M3. M0–M2 are sensitivity diagnostics, not replacements selected after seeing the result.
- VIF diagnoses linear dependence among regressors; it does not decide whether a control is conceptually necessary.
"""


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    started = time.perf_counter()
    frame = load_conditions(args.conditions, args.outcome)
    summary, coefficients = fit_nested_models(
        frame,
        outcome=args.outcome,
        confidence_level=args.confidence_level,
    )
    correlations = correlation_diagnostics(frame)
    full_design = build_design_matrix(
        frame,
        forecaster_fe=True,
        horizon_block_fe=True,
        calibration_wape=True,
    )
    vif = variance_inflation_factors(full_design)
    transitions = transition_diagnostics(summary)

    for directory in (args.table_dir, args.figure_dir, args.report_dir):
        directory.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.table_dir / "nested_model_summary.csv", index=False)
    coefficients.to_csv(args.table_dir / "nested_model_coefficients.csv", index=False)
    transitions.to_csv(args.table_dir / "slope_transition_diagnostics.csv", index=False)
    correlations.to_csv(args.table_dir / "her_calibration_wape_correlations.csv", index=False)
    vif.to_csv(args.table_dir / "m3_variance_inflation_factors.csv", index=False)
    plot_slope_path(summary, args.figure_dir / "nested_her_slope_path.png")
    plot_her_wape_correlation(frame, args.figure_dir / "her_vs_calibration_wape.png")
    report = build_report(
        summary,
        transitions,
        correlations,
        vif,
        outcome=args.outcome,
        confidence_level=args.confidence_level,
    )
    (args.report_dir / "her_hecr_nested_regression_report.md").write_text(
        report, encoding="utf-8"
    )
    config = {
        "experiment": "HER to HECR gain nested regression diagnostic",
        "input_conditions": str(args.conditions),
        "outcome": args.outcome,
        "confidence_level": args.confidence_level,
        "model_specs": list(MODEL_SPECS),
        "runtime_seconds": time.perf_counter() - started,
    }
    (args.table_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nNested HER-slope comparison\n" + summary.to_string(index=False), flush=True)
    print("\nHER--Calibration-WAPE correlations\n" + correlations.to_string(index=False), flush=True)
    print("\nM3 VIF\n" + vif.to_string(index=False), flush=True)
    print(
        f"Report: {args.report_dir / 'her_hecr_nested_regression_report.md'}",
        flush=True,
    )
    return {
        "summary": summary,
        "coefficients": coefficients,
        "transitions": transitions,
        "correlations": correlations,
        "vif": vif,
    }


def main() -> int:
    run(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
