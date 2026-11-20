#!/usr/bin/env python3
"""Audit the 103-node pooled-SSE identity for OLS reconciliation.

For every locked-test origin and lead, this script checks

    ||e_base||^2 - ||e_ols||^2 = ||(I - P)e_base||^2 >= 0,

where P is the orthogonal projection onto the coherent subspace.  It also
audits projection symmetry/idempotence and coherence of the actual vectors.
No forecasting model is trained or updated.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SUPPLEMENT_SCRIPT = (
    PROJECT_ROOT
    / "scripts"
    / "evaluation"
    / "run_prior_study_reconciliation_supplement.py"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/tables/ols_pooled_sse_sanity_check"


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SUP = load_module("ols_sse_supplement", SUPPLEMENT_SCRIPT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", choices=SUP.ALL_MODELS, default=list(SUP.ALL_MODELS)
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--benchmark-repeats", type=int, default=1)
    parser.add_argument("--target-condition-number", type=float, default=1e10)
    parser.add_argument("--absolute-tolerance", type=float, default=1e-7)
    parser.add_argument("--relative-tolerance", type=float, default=1e-10)
    args = parser.parse_args()
    if len(args.models) != len(set(args.models)):
        parser.error("--models contains duplicates")
    if args.absolute_tolerance <= 0 or args.relative_tolerance <= 0:
        parser.error("tolerances must be positive")
    return args


def supplement_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        models=list(args.models),
        output_dir=args.output_dir,
        raw_glob=SUP.ORIGINAL.DEFAULT_RAW_GLOB,
        reference_wide=SUP.ORIGINAL.DEFAULT_REFERENCE_WIDE,
        hierarchy_nodes=SUP.ORIGINAL.DEFAULT_HIERARCHY_NODES,
        forecast_root=SUP.MATRIX.DEFAULT_FORECAST_ROOT,
        processed_root=SUP.MATRIX.DEFAULT_PROCESSED_ROOT,
        training_root=SUP.MATRIX.DEFAULT_TRAINING_ROOT,
        core_forecast_root=SUP.MATRIX.EXT.DEFAULT_CORE_FORECAST_ROOT,
        olinear_basis_root=SUP.MATRIX.DEFAULT_BASIS_ROOT,
        history_length=364,
        horizon=28,
        validation_stride=7,
        benchmark_repeats=args.benchmark_repeats,
        target_condition_number=args.target_condition_number,
        seeds=list(SUP.DESIGN.SEEDS),
    )


def audit_projection(
    model: str,
    panel: Any,
    index: pd.DataFrame,
    actual: np.ndarray,
    base: np.ndarray,
    projections: dict[str, dict[str, np.ndarray]],
    absolute_tolerance: float,
    relative_tolerance: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    summing = np.asarray(panel.summing_matrix, dtype=np.float64)
    nodes, bottom = summing.shape
    identity = np.eye(nodes, dtype=np.float64)
    formula = summing @ np.linalg.pinv(summing.T @ summing) @ summing.T
    airport_slice = panel.airport_slice
    expected_actual = actual[:, airport_slice] @ summing.T
    actual_coherence_gap = float(np.max(np.abs(actual - expected_actual)))
    if actual_coherence_gap > absolute_tolerance:
        raise AssertionError(
            f"{model}: actual hierarchy is incoherent ({actual_coherence_gap:.3e})"
        )

    rows: list[dict[str, Any]] = []
    overall_base_sse = 0.0
    overall_ols_sse = 0.0
    overall_incoherent_energy = 0.0
    overall_base_airport_sse = 0.0
    overall_ols_airport_sse = 0.0
    maximum_row_increase = -np.inf
    maximum_identity_gap = 0.0
    maximum_projected_error_gap = 0.0
    maximum_projection_gap = 0.0
    maximum_symmetry_gap = 0.0
    maximum_idempotence_gap = 0.0
    maximum_subspace_gap = 0.0

    for group, (lead_start, lead_end) in SUP.DESIGN.HORIZON_GROUPS.items():
        selected = index["lead"].between(lead_start, lead_end).to_numpy()
        projection = np.asarray(projections[group]["OLS"], dtype=np.float64)
        ols = base[selected] @ projection.T
        error = base[selected] - actual[selected]
        ols_error = ols - actual[selected]
        projected_error = error @ projection.T
        incoherent_error = error @ (identity - projection).T

        base_row_sse = np.square(error).sum(axis=1)
        ols_row_sse = np.square(ols_error).sum(axis=1)
        incoherent_row_energy = np.square(incoherent_error).sum(axis=1)
        identity_gap = (base_row_sse - ols_row_sse) - incoherent_row_energy
        projected_error_gap = np.max(np.abs(ols_error - projected_error))
        row_increase = ols_row_sse - base_row_sse
        scale = max(float(base_row_sse.max()), 1.0)
        tolerance = max(absolute_tolerance, relative_tolerance * scale)

        symmetry_gap = float(np.max(np.abs(projection - projection.T)))
        idempotence_gap = float(np.max(np.abs(projection @ projection - projection)))
        subspace_gap = float(np.max(np.abs(projection @ summing - summing)))
        formula_gap = float(np.max(np.abs(projection - formula)))
        group_identity_gap = float(np.max(np.abs(identity_gap)))
        group_row_increase = float(np.max(row_increase))
        if max(symmetry_gap, idempotence_gap, subspace_gap, formula_gap) > absolute_tolerance:
            raise AssertionError(f"{model}/{group}: OLS projection audit failed")
        if projected_error_gap > tolerance:
            raise AssertionError(
                f"{model}/{group}: e_OLS != P e_Base ({projected_error_gap:.3e})"
            )
        if group_identity_gap > tolerance:
            raise AssertionError(
                f"{model}/{group}: Pythagorean gap {group_identity_gap:.3e} > {tolerance:.3e}"
            )
        if group_row_increase > tolerance:
            raise AssertionError(
                f"{model}/{group}: row SSE increased by {group_row_increase:.3e}"
            )

        base_sse = float(base_row_sse.sum())
        ols_sse = float(ols_row_sse.sum())
        incoherent_energy = float(incoherent_row_energy.sum())
        base_airport_sse = float(np.square(error[:, airport_slice]).sum())
        ols_airport_sse = float(np.square(ols_error[:, airport_slice]).sum())
        cells = int(error.size)
        rows.append(
            {
                "Base Forecaster": SUP.DISPLAY_MODELS[model],
                "Horizon Group": group,
                "Rows": int(selected.sum()),
                "Nodes": nodes,
                "Cells": cells,
                "Base Pooled SSE": base_sse,
                "OLS Pooled SSE": ols_sse,
                "SSE Reduction": base_sse - ols_sse,
                "SSE Reduction Percent": 100.0 * (base_sse - ols_sse) / base_sse,
                "Base Pooled RMSE": float(np.sqrt(base_sse / cells)),
                "OLS Pooled RMSE": float(np.sqrt(ols_sse / cells)),
                "Pooled RMSE Ratio": float(np.sqrt(ols_sse / base_sse)),
                "Base Airport SSE": base_airport_sse,
                "OLS Airport SSE": ols_airport_sse,
                "Airport SSE Ratio": ols_airport_sse / base_airport_sse,
                "Incoherent Error Energy": incoherent_energy,
                "Pythagorean Pooled Gap": (base_sse - ols_sse) - incoherent_energy,
                "Maximum Row SSE Increase": group_row_increase,
                "Maximum Row Identity Abs Gap": group_identity_gap,
                "Maximum e_OLS minus P_e Abs Gap": float(projected_error_gap),
                "Projection Symmetry Max Abs Gap": symmetry_gap,
                "Projection Idempotence Max Abs Gap": idempotence_gap,
                "Projection Subspace Max Abs Gap": subspace_gap,
                "Projection Formula Max Abs Gap": formula_gap,
                "Actual Coherence Max Abs Gap": actual_coherence_gap,
                "Tolerance": tolerance,
                "Passed": True,
            }
        )
        overall_base_sse += base_sse
        overall_ols_sse += ols_sse
        overall_incoherent_energy += incoherent_energy
        overall_base_airport_sse += base_airport_sse
        overall_ols_airport_sse += ols_airport_sse
        maximum_row_increase = max(maximum_row_increase, group_row_increase)
        maximum_identity_gap = max(maximum_identity_gap, group_identity_gap)
        maximum_projected_error_gap = max(
            maximum_projected_error_gap, float(projected_error_gap)
        )
        maximum_projection_gap = max(maximum_projection_gap, formula_gap)
        maximum_symmetry_gap = max(maximum_symmetry_gap, symmetry_gap)
        maximum_idempotence_gap = max(maximum_idempotence_gap, idempotence_gap)
        maximum_subspace_gap = max(maximum_subspace_gap, subspace_gap)

    cells = int(actual.size)
    rows.append(
        {
            "Base Forecaster": SUP.DISPLAY_MODELS[model],
            "Horizon Group": "Overall",
            "Rows": int(len(actual)),
            "Nodes": nodes,
            "Cells": cells,
            "Base Pooled SSE": overall_base_sse,
            "OLS Pooled SSE": overall_ols_sse,
            "SSE Reduction": overall_base_sse - overall_ols_sse,
            "SSE Reduction Percent": 100.0
            * (overall_base_sse - overall_ols_sse)
            / overall_base_sse,
            "Base Pooled RMSE": float(np.sqrt(overall_base_sse / cells)),
            "OLS Pooled RMSE": float(np.sqrt(overall_ols_sse / cells)),
            "Pooled RMSE Ratio": float(np.sqrt(overall_ols_sse / overall_base_sse)),
            "Base Airport SSE": overall_base_airport_sse,
            "OLS Airport SSE": overall_ols_airport_sse,
            "Airport SSE Ratio": overall_ols_airport_sse / overall_base_airport_sse,
            "Incoherent Error Energy": overall_incoherent_energy,
            "Pythagorean Pooled Gap": (overall_base_sse - overall_ols_sse)
            - overall_incoherent_energy,
            "Maximum Row SSE Increase": maximum_row_increase,
            "Maximum Row Identity Abs Gap": maximum_identity_gap,
            "Maximum e_OLS minus P_e Abs Gap": maximum_projected_error_gap,
            "Projection Symmetry Max Abs Gap": maximum_symmetry_gap,
            "Projection Idempotence Max Abs Gap": maximum_idempotence_gap,
            "Projection Subspace Max Abs Gap": maximum_subspace_gap,
            "Projection Formula Max Abs Gap": maximum_projection_gap,
            "Actual Coherence Max Abs Gap": actual_coherence_gap,
            "Tolerance": max(
                absolute_tolerance,
                relative_tolerance
                * max(float(np.square(base - actual).sum(axis=1).max()), 1.0),
            ),
            "Passed": True,
        }
    )
    summary = {
        "model": SUP.DISPLAY_MODELS[model],
        "nodes": nodes,
        "bottom_nodes": bottom,
        "test_rows": int(len(actual)),
        "base_pooled_sse": overall_base_sse,
        "ols_pooled_sse": overall_ols_sse,
        "sse_reduction": overall_base_sse - overall_ols_sse,
        "sse_reduction_percent": 100.0
        * (overall_base_sse - overall_ols_sse)
        / overall_base_sse,
        "pooled_rmse_ratio": float(np.sqrt(overall_ols_sse / overall_base_sse)),
        "airport_sse_ratio": overall_ols_airport_sse / overall_base_airport_sse,
        "actual_coherence_max_abs_gap": actual_coherence_gap,
        "maximum_row_sse_increase": maximum_row_increase,
        "maximum_row_identity_abs_gap": maximum_identity_gap,
        "passed": True,
    }
    return pd.DataFrame(rows), summary


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    adapted = supplement_args(args)
    hierarchy = SUP.load_original_hierarchy(adapted)
    audit_frames: list[pd.DataFrame] = []
    summaries: dict[str, Any] = {}
    for model in args.models:
        print(f"audit_start model={model}", flush=True)
        panel, _ = SUP.build_panel(adapted, hierarchy, model)
        calibration_mask, test_mask, temporal = SUP.MATRIX.CORE.temporal_masks(
            panel.sample_index
        )
        if not temporal["strict_target_separation"]:
            raise AssertionError(f"{model}: calibration/test separation failed")
        projections, _ = SUP.grouped_optimal_projections(adapted, panel, calibration_mask)
        index = panel.sample_index.loc[test_mask].reset_index(drop=True)
        actual = np.asarray(panel.actual[test_mask], dtype=np.float64)
        base = np.asarray(panel.base_forecast[test_mask], dtype=np.float64)
        audit, summary = audit_projection(
            model,
            panel,
            index,
            actual,
            base,
            projections,
            args.absolute_tolerance,
            args.relative_tolerance,
        )
        audit_frames.append(audit)
        summaries[model] = summary
        print(
            audit.loc[
                audit["Horizon Group"].eq("Overall"),
                [
                    "Base Forecaster",
                    "Base Pooled SSE",
                    "OLS Pooled SSE",
                    "SSE Reduction Percent",
                    "Pooled RMSE Ratio",
                    "Airport SSE Ratio",
                    "Maximum Row SSE Increase",
                    "Maximum Row Identity Abs Gap",
                ],
            ].to_string(index=False),
            flush=True,
        )

    result = pd.concat(audit_frames, ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_dir / "ols_pooled_sse_audit.csv", index=False)
    overall = result.loc[result["Horizon Group"].eq("Overall")].copy()
    overall.to_csv(args.output_dir / "ols_pooled_sse_overall.csv", index=False)
    run_summary = {
        "experiment": "ols_pooled_sse_sanity_check",
        "identity": "||e_base||^2 - ||e_ols||^2 = ||(I-P)e_base||^2 >= 0",
        "models": [SUP.DISPLAY_MODELS[model] for model in args.models],
        "nodes": 103,
        "bottom_nodes": 71,
        "absolute_tolerance": args.absolute_tolerance,
        "relative_tolerance": args.relative_tolerance,
        "all_models_passed": bool(overall["Passed"].all()),
        "summaries": summaries,
        "runtime_seconds": time.perf_counter() - started,
    }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"outputs={args.output_dir}")
    print(json.dumps(run_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
