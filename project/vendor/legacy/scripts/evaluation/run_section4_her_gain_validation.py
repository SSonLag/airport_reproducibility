#!/usr/bin/env python3
"""Run or summarize the Section 4 HER -> reconciliation-gain validation.

The default ``summarize`` mode is fast and uses completed experiment artifacts.
The ``full`` mode first reruns the leakage-safe REML-HER/HECR experiment with a
user-selected number of circular moving-block bootstrap repetitions, then
regenerates the nested regression diagnostics and this Section 4 summary.

Examples
--------
Fast summary of existing results::

    python scripts/evaluation/run_section4_her_gain_validation.py

Paper-grade bootstrap expansion (long-running)::

    python scripts/evaluation/run_section4_her_gain_validation.py \
        --mode full --bootstrap-reps 2000
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GAIN_SCRIPT = PROJECT_ROOT / "scripts/evaluation/run_her_hecr_gain_experiment.py"
NESTED_SCRIPT = PROJECT_ROOT / "scripts/evaluation/run_her_hecr_nested_regression.py"
GAIN_TABLE_DIR = PROJECT_ROOT / "outputs/tables/her_hecr_gain_experiment"
NESTED_TABLE_DIR = PROJECT_ROOT / "outputs/tables/her_hecr_nested_regression"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/tables/section4_her_gain_validation"
CONDITIONS_FILE = GAIN_TABLE_DIR / "model_horizon_conditions.csv"
TERTILES_FILE = GAIN_TABLE_DIR / "natural_her_tertiles.csv"
BOOTSTRAP_FILE = GAIN_TABLE_DIR / "bootstrap_slope_summary.csv"
NESTED_FILE = NESTED_TABLE_DIR / "nested_model_summary.csv"
HER_COLUMN = "Calibration HER"
OUTCOME_COLUMN = "HECR Gain vs Bias-only"
EXPECTED_FORECASTERS = {"DLinear", "TimeMixer", "OLinear"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("summarize", "point", "full"),
        default="summarize",
        help=(
            "summarize existing artifacts; point reruns without bootstrap; "
            "full reruns with full-refit bootstrap"
        ),
    )
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=2000,
        help="Full-refit bootstrap repetitions used only in --mode full.",
    )
    parser.add_argument(
        "--bootstrap-block-origins",
        type=int,
        default=4,
        help="Circular moving-block length in weekly origins.",
    )
    parser.add_argument("--bootstrap-seed", type=int, default=20260821)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    if args.bootstrap_reps < 1 or args.bootstrap_block_origins < 1:
        parser.error("bootstrap settings must be positive")
    return args


def run_command(arguments: list[str]) -> None:
    print("Running:", " ".join(arguments), flush=True)
    subprocess.run(arguments, cwd=PROJECT_ROOT, check=True)


def run_upstream(mode: str, args: argparse.Namespace) -> None:
    if mode == "summarize":
        return
    command = [sys.executable, str(GAIN_SCRIPT)]
    if mode == "point":
        command.append("--no-run-bootstrap")
    else:
        command.extend(
            [
                "--bootstrap-reps",
                str(args.bootstrap_reps),
                "--bootstrap-block-origins",
                str(args.bootstrap_block_origins),
                "--bootstrap-seed",
                str(args.bootstrap_seed),
            ]
        )
    run_command(command)
    run_command([sys.executable, str(NESTED_SCRIPT)])


def load_conditions(path: Path = CONDITIONS_FILE) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing condition table: {path}\n"
            "Run this script with --mode point or --mode full."
        )
    frame = pd.read_csv(path)
    required = {
        "Forecaster",
        "Horizon",
        "Horizon Block",
        HER_COLUMN,
        "Calibration Base WAPE",
        OUTCOME_COLUMN,
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Condition table is missing columns: {missing}")
    if frame.duplicated(["Forecaster", "Horizon"]).any():
        raise ValueError("Forecaster-horizon conditions are not unique.")
    if set(frame["Forecaster"]) != EXPECTED_FORECASTERS:
        raise ValueError(
            f"Expected {sorted(EXPECTED_FORECASTERS)}, got {sorted(frame['Forecaster'].unique())}"
        )
    counts = frame.groupby("Forecaster")["Horizon"].nunique()
    if not counts.eq(28).all() or len(frame) != 84:
        raise ValueError(f"Expected 84 conditions with 28 horizons/model: {counts.to_dict()}")
    numeric = [HER_COLUMN, "Calibration Base WAPE", OUTCOME_COLUMN]
    if not np.isfinite(frame[numeric]).all().all():
        raise ValueError("Condition table contains non-finite analysis values.")
    return frame.sort_values(["Forecaster", "Horizon"]).reset_index(drop=True)


def raw_association(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def add(scope: str, group: str, selected: pd.DataFrame) -> None:
        pearson = pearsonr(selected[HER_COLUMN], selected[OUTCOME_COLUMN])
        spearman = spearmanr(selected[HER_COLUMN], selected[OUTCOME_COLUMN])
        rows.append(
            {
                "Scope": scope,
                "Group": group,
                "Conditions": int(len(selected)),
                "Pearson r": float(pearson.statistic),
                "Pearson p": float(pearson.pvalue),
                "Spearman rho": float(spearman.statistic),
                "Spearman p": float(spearman.pvalue),
            }
        )

    add("Overall", "All", frame)
    for forecaster, selected in frame.groupby("Forecaster", sort=False):
        add("Forecaster", str(forecaster), selected)
    return pd.DataFrame(rows)


def load_nested_summary(path: Path = NESTED_FILE) -> pd.DataFrame:
    if not path.is_file():
        run_command([sys.executable, str(NESTED_SCRIPT)])
    frame = pd.read_csv(path)
    required = {
        "Model",
        "Model Label",
        "Observations",
        "R Squared",
        "Adjusted R Squared",
        "HER Slope",
        "HER Slope HC3 SE",
        "HER Slope CI Lower",
        "HER Slope CI Upper",
        "HER Slope Two-sided P",
        "HER Slope Positive",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Nested regression table is missing columns: {missing}")
    if set(frame["Model"]) != {"M0", "M1", "M2", "M3"}:
        raise ValueError("Nested regression output must contain M0 through M3.")
    return frame


def load_tertiles(path: Path = TERTILES_FILE) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing natural HER tertile table: {path}")
    frame = pd.read_csv(path)
    if list(frame["HER Group"]) != ["Low", "Medium", "High"]:
        raise ValueError("Natural HER tertiles must be ordered Low, Medium, High.")
    if int(frame["Conditions"].sum()) != 84:
        raise ValueError("Natural HER tertiles do not cover all 84 conditions.")
    return frame


def load_bootstrap(path: Path = BOOTSTRAP_FILE) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    if len(frame) != 1:
        raise ValueError("Bootstrap summary must contain exactly one row.")
    row = frame.iloc[0].to_dict()
    return {
        key: (value.item() if isinstance(value, np.generic) else value)
        for key, value in row.items()
    }


def build_summary(
    raw: pd.DataFrame,
    nested: pd.DataFrame,
    tertiles: pd.DataFrame,
    bootstrap: dict[str, Any] | None,
) -> dict[str, Any]:
    overall = raw.loc[raw["Scope"].eq("Overall")].iloc[0]
    raw_model = nested.set_index("Model").loc["M0"]
    adjusted_model = nested.set_index("Model").loc["M3"]
    bootstrap_reps = int(bootstrap["Bootstrap Repetitions"]) if bootstrap else 0
    return {
        "experiment": "section4_her_gain_validation",
        "unit": "forecaster x exact horizon condition",
        "conditions": 84,
        "primary_outcome": OUTCOME_COLUMN,
        "raw_association": {
            "pearson_r": float(overall["Pearson r"]),
            "pearson_p": float(overall["Pearson p"]),
            "spearman_rho": float(overall["Spearman rho"]),
            "spearman_p": float(overall["Spearman p"]),
            "beta": float(raw_model["HER Slope"]),
            "beta_ci_95": [
                float(raw_model["HER Slope CI Lower"]),
                float(raw_model["HER Slope CI Upper"]),
            ],
            "r_squared": float(raw_model["R Squared"]),
            "beta_positive": bool(raw_model["HER Slope Positive"]),
        },
        "prespecified_adjusted_association": {
            "controls": ["Forecaster FE", "Horizon-block FE", "Calibration Base WAPE"],
            "beta": float(adjusted_model["HER Slope"]),
            "hc3_se": float(adjusted_model["HER Slope HC3 SE"]),
            "beta_ci_95": [
                float(adjusted_model["HER Slope CI Lower"]),
                float(adjusted_model["HER Slope CI Upper"]),
            ],
            "two_sided_p": float(adjusted_model["HER Slope Two-sided P"]),
            "r_squared": float(adjusted_model["R Squared"]),
            "adjusted_r_squared": float(adjusted_model["Adjusted R Squared"]),
            "beta_positive": bool(adjusted_model["HER Slope Positive"]),
        },
        "natural_her_tertiles": tertiles.to_dict(orient="records"),
        "full_refit_bootstrap": bootstrap,
        "completion": {
            "point_statistics_complete": True,
            "current_bootstrap_repetitions": bootstrap_reps,
            "paper_grade_bootstrap_target": "1000-5000",
            "paper_grade_bootstrap_complete": bootstrap_reps >= 1000,
            "full_run_command": (
                "python scripts/evaluation/run_section4_her_gain_validation.py "
                "--mode full --bootstrap-reps 2000"
            ),
        },
        "conclusion": (
            "Raw HER-gain association is positive, but the prespecified adjusted "
            "slope is negative and its confidence interval includes zero; the "
            "positive diagnostic hypothesis is not supported in the current sample."
        ),
    }


def main() -> None:
    args = parse_args()
    run_upstream(args.mode, args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    conditions = load_conditions()
    raw = raw_association(conditions)
    nested = load_nested_summary()
    tertiles = load_tertiles()
    bootstrap = None if args.mode == "point" else load_bootstrap()
    summary = build_summary(raw, nested, tertiles, bootstrap)

    raw.to_csv(args.output_dir / "raw_her_gain_association.csv", index=False)
    nested.to_csv(args.output_dir / "nested_regression_summary.csv", index=False)
    tertiles.to_csv(args.output_dir / "natural_her_tertiles.csv", index=False)
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(raw.to_string(index=False))
    print()
    print(
        nested.loc[
            nested["Model"].isin(["M0", "M3"]),
            [
                "Model",
                "Model Label",
                "HER Slope",
                "HER Slope CI Lower",
                "HER Slope CI Upper",
                "HER Slope Two-sided P",
                "R Squared",
                "HER Slope Positive",
            ],
        ].to_string(index=False)
    )
    print()
    print(tertiles.to_string(index=False))
    print()
    print(json.dumps(summary["completion"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
