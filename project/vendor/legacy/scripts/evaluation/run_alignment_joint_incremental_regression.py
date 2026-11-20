#!/usr/bin/env python3
"""Test whether L2 alignment adds signal beyond calibration WAPE gain.

This post-hoc diagnostic extends ``run_correction_alignment_validation.py``.
The original Section 13.1 regressions entered one alignment metric at a time.
Here, L2 Recoverable Fraction and Calibration WAPE Gain enter the same model.

No forecasts are retrained.  The script reuses the saved condition- and
Airport-level panels and reproduces the original fixed effects and clustered
inference choices.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SOURCE_SCRIPT = PROJECT_ROOT / "scripts/evaluation/run_correction_alignment_validation.py"
DEFAULT_INPUT_DIR = PROJECT_ROOT / "outputs/tables/correction_alignment_validation"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/tables/correction_alignment_joint_incremental"
METHODS = ("OLS", "WLS", "MinT-Shrink", "LR16", "Top-down")
L2 = "L2 Recoverable Fraction"
CAL_WAPE = "Calibration WAPE Gain"
EPSILON = 1e-12


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ALIGN = load_module("alignment_joint_source", SOURCE_SCRIPT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--condition-panel",
        type=Path,
        default=DEFAULT_INPUT_DIR / "correction_alignment_by_condition.csv",
    )
    parser.add_argument(
        "--airport-panel",
        type=Path,
        default=DEFAULT_INPUT_DIR / "correction_alignment_by_airport.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--wild-bootstrap-reps", type=int, default=1999)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--random-seed", type=int, default=20260826)
    args = parser.parse_args()
    if args.wild_bootstrap_reps < 0:
        parser.error("--wild-bootstrap-reps must be non-negative")
    if not 0.5 < args.confidence_level < 1.0:
        parser.error("--confidence-level must be between 0.5 and 1.0")
    return args


def fixed_effect_design(frame: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    pieces: list[pd.Series | pd.DataFrame] = [
        pd.Series(1.0, index=frame.index, name="Intercept"),
        frame[predictors].astype(float),
        pd.get_dummies(frame["Model"], prefix="Model", drop_first=True, dtype=float),
        pd.get_dummies(
            frame["Horizon"].astype(str), prefix="Horizon", drop_first=True, dtype=float
        ),
    ]
    design = pd.concat(pieces, axis=1).astype(float)
    if np.linalg.matrix_rank(design.to_numpy()) != design.shape[1]:
        raise ValueError("Fixed-effect design is rank deficient")
    return design


def ols_r_squared(outcome: np.ndarray, design: np.ndarray) -> float:
    beta = np.linalg.lstsq(design, outcome, rcond=None)[0]
    residual = outcome - design @ beta
    denominator = float(np.square(outcome - outcome.mean()).sum())
    return 1.0 - float(np.square(residual).sum()) / denominator


def residualize(frame: pd.DataFrame, target: str, controls: list[str]) -> np.ndarray:
    design = fixed_effect_design(frame, controls).to_numpy(dtype=float)
    values = frame[target].to_numpy(dtype=float)
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def collinearity_diagnostics(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    controls = ["Calibration HER", "R Incoherent", "Calibration Base WAPE"]
    for method, group in frame.groupby("Method", sort=False):
        clean = group[["Model", "Horizon", *controls, L2, CAL_WAPE]].dropna().reset_index(
            drop=True
        )
        l2_residual = residualize(clean, L2, controls)
        wape_residual = residualize(clean, CAL_WAPE, controls)
        partial_r = float(pearsonr(l2_residual, wape_residual).statistic)
        l2_design = fixed_effect_design(clean, [*controls, CAL_WAPE]).to_numpy(float)
        wape_design = fixed_effect_design(clean, [*controls, L2]).to_numpy(float)
        l2_r2 = ols_r_squared(clean[L2].to_numpy(float), l2_design)
        wape_r2 = ols_r_squared(clean[CAL_WAPE].to_numpy(float), wape_design)

        full = fixed_effect_design(clean, [*controls, L2, CAL_WAPE]).copy()
        standardized = full.copy()
        for column in standardized.columns:
            if column == "Intercept":
                continue
            values = standardized[column].to_numpy(float)
            std = float(values.std(ddof=0))
            if std > EPSILON:
                standardized[column] = (values - values.mean()) / std
        rows.append(
            {
                "Method": method,
                "Observations": len(clean),
                "Pearson Correlation": float(pearsonr(clean[L2], clean[CAL_WAPE]).statistic),
                "Spearman Correlation": float(
                    spearmanr(clean[L2], clean[CAL_WAPE]).statistic
                ),
                "Partial Correlation after Controls and FE": partial_r,
                "L2 VIF in Joint Model": 1.0 / max(1.0 - l2_r2, EPSILON),
                "Cal-WAPE VIF in Joint Model": 1.0 / max(1.0 - wape_r2, EPSILON),
                "Standardized Design Condition Number": float(
                    np.linalg.cond(standardized.to_numpy(float))
                ),
            }
        )
    return pd.DataFrame(rows)


def condition_regressions(
    frame: pd.DataFrame, confidence_level: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    specifications = {
        "L2 only": ["Calibration HER", "R Incoherent", L2, "Calibration Base WAPE"],
        "Cal-WAPE only": [
            "Calibration HER",
            "R Incoherent",
            CAL_WAPE,
            "Calibration Base WAPE",
        ],
        "Joint": [
            "Calibration HER",
            "R Incoherent",
            L2,
            CAL_WAPE,
            "Calibration Base WAPE",
        ],
    }
    summaries: list[pd.DataFrame] = []
    coefficients: list[pd.DataFrame] = []
    fit_rows: list[dict[str, Any]] = []
    working = frame.copy()
    working["Gain"] = working["Locked Test WAPE Gain"]
    for label, predictors in specifications.items():
        summary, coefficient = ALIGN.S5.fit_method_regressions(
            working,
            predictors=predictors,
            include_size=False,
            cluster_column="Horizon",
            confidence_level=confidence_level,
            analysis="alignment incremental joint regression",
        )
        summary.insert(1, "Specification", label)
        coefficient.insert(1, "Specification", label)
        summaries.append(summary)
        coefficients.append(coefficient)
        for method, group in summary.groupby("Method", sort=False):
            first = group.iloc[0]
            fit_rows.append(
                {
                    "Method": method,
                    "Specification": label,
                    "Observations": int(first["Observations"]),
                    "R Squared": float(first["R Squared"]),
                    "Adjusted R Squared": float(first["Adjusted R Squared"]),
                }
            )
    fits = pd.DataFrame(fit_rows)
    incremental_rows = []
    for method, group in fits.groupby("Method", sort=False):
        r2 = group.set_index("Specification")["R Squared"]
        joint = float(r2["Joint"])
        cal = float(r2["Cal-WAPE only"])
        l2 = float(r2["L2 only"])
        incremental_rows.append(
            {
                "Method": method,
                "R2 L2 only": l2,
                "R2 Cal-WAPE only": cal,
                "R2 Joint": joint,
                "Delta R2 adding L2 to Cal-WAPE": joint - cal,
                "Partial R2 L2 given Cal-WAPE": (joint - cal) / max(1.0 - cal, EPSILON),
                "Delta R2 adding Cal-WAPE to L2": joint - l2,
                "Partial R2 Cal-WAPE given L2": (joint - l2) / max(1.0 - l2, EPSILON),
            }
        )
    return (
        pd.concat(summaries, ignore_index=True),
        pd.concat(coefficients, ignore_index=True),
        pd.DataFrame(incremental_rows),
    )


def airport_state_sensitivity(
    frame: pd.DataFrame,
    *,
    confidence_level: float,
    repetitions: int,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    coefficient_frames: list[pd.DataFrame] = []
    bootstrap_rows: list[dict[str, Any]] = []
    predictors = [
        "Calibration HER",
        "Airport R Incoherent",
        L2,
        CAL_WAPE,
        "Calibration Base WAPE",
    ]
    for method_position, (method, group) in enumerate(frame.groupby("Method", sort=False)):
        coefficients, _ = ALIGN.fit_airport_cluster_model(
            group,
            outcome="Locked Test WAPE Gain",
            predictors=predictors,
            confidence_level=confidence_level,
        )
        coefficients.insert(0, "Method", method)
        coefficient_frames.append(coefficients)
        if repetitions <= 0:
            continue
        for target_position, target in enumerate((L2, CAL_WAPE)):
            bootstrap_rows.append(
                {
                    "Method": method,
                    **ALIGN.wild_cluster_bootstrap(
                        group,
                        outcome="Locked Test WAPE Gain",
                        predictors=predictors,
                        target=target,
                        confidence_level=confidence_level,
                        repetitions=repetitions,
                        random_seed=random_seed
                        + method_position * 100_003
                        + target_position * 10_007,
                    ),
                }
            )
    return pd.concat(coefficient_frames, ignore_index=True), pd.DataFrame(bootstrap_rows)


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    condition = pd.read_csv(args.condition_panel)
    airport = pd.read_csv(args.airport_panel)
    condition = condition.loc[condition["Method"].isin(args.methods)].copy()
    airport = airport.loc[airport["Method"].isin(args.methods)].copy()
    expected_conditions = len(args.methods) * 3 * 28
    if len(condition) != expected_conditions:
        raise ValueError(
            f"Condition panel is incomplete: {len(condition)} != {expected_conditions}"
        )
    if airport["State"].nunique() != 11:
        raise ValueError("Airport sensitivity panel must contain 11 States")

    condition_summary, condition_coefficients, incremental = condition_regressions(
        condition, args.confidence_level
    )
    collinearity = collinearity_diagnostics(condition)
    airport_coefficients, bootstrap = airport_state_sensitivity(
        airport,
        confidence_level=args.confidence_level,
        repetitions=args.wild_bootstrap_reps,
        random_seed=args.random_seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    condition_summary.to_csv(args.output_dir / "condition_joint_summary.csv", index=False)
    condition_coefficients.to_csv(
        args.output_dir / "condition_joint_coefficients.csv", index=False
    )
    incremental.to_csv(args.output_dir / "condition_incremental_r2.csv", index=False)
    collinearity.to_csv(args.output_dir / "condition_collinearity.csv", index=False)
    airport_coefficients.to_csv(
        args.output_dir / "airport_state_joint_coefficients.csv", index=False
    )
    bootstrap.to_csv(args.output_dir / "airport_joint_wild_bootstrap.csv", index=False)

    joint_alignment = condition_summary.loc[
        condition_summary["Specification"].eq("Joint")
        & condition_summary["Term"].isin([L2, CAL_WAPE])
    ].copy()
    summary = {
        "experiment": "alignment_joint_incremental_regression",
        "question": "Does L2 Recoverable Fraction survive after controlling for Calibration WAPE Gain?",
        "condition_formula": (
            "locked-test WAPE gain ~ calibration HER + R_inc + L2 fraction + "
            "calibration WAPE gain + calibration Base WAPE + model FE + exact-horizon FE"
        ),
        "condition_clusters": 28,
        "airport_clusters": int(airport["State"].nunique()),
        "methods": list(args.methods),
        "condition_rows": int(len(condition)),
        "airport_rows": int(len(airport)),
        "wild_bootstrap_reps": int(args.wild_bootstrap_reps),
        "l2_positive_and_cluster_significant_methods": joint_alignment.loc[
            joint_alignment["Term"].eq(L2)
            & joint_alignment["Coefficient"].gt(0)
            & joint_alignment["Cluster Two-sided P"].lt(0.05),
            "Method",
        ].tolist(),
        "runtime_seconds": time.perf_counter() - started,
    }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(joint_alignment.to_string(index=False))
    print()
    print(collinearity.to_string(index=False))
    print()
    print(incremental.to_string(index=False))
    if not bootstrap.empty:
        print()
        print(bootstrap.to_string(index=False))
    print()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
