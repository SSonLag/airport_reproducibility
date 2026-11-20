#!/usr/bin/env python3
"""Orchestrate the Phase-B forecaster-dependent reconciliation benchmark.

The runner is deliberately resume-first. It inventories reusable Phase-A
tables and normalized OOS forecasts, trains only missing learned forecasters,
delegates the unified 13 x 12 benchmark to the validated reconciliation code,
and collects legacy and Phase-B cells into one coverage table.

Typical terminal workflow::

    python scripts/evaluation/run_phase_b.py status
    python scripts/evaluation/run_phase_b.py train --device cuda
    python scripts/evaluation/run_phase_b.py benchmark
    python scripts/evaluation/run_phase_b.py collect --require-complete
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MATRIX_SCRIPT = PROJECT_ROOT / "scripts/evaluation/run_full_forecast_reconciliation_matrix.py"
BENCHMARK_SCRIPT = PROJECT_ROOT / "scripts/evaluation/run_prior_study_reconciliation_supplement.py"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs/tables/phase_b"
DEFAULT_FORECAST_ROOT = PROJECT_ROOT / "outputs/forecasting/low_rank_mint_extension"
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "data/processed/low_rank_mint_extension"
DEFAULT_TRAINING_ROOT = PROJECT_ROOT / "outputs/forecasting/low_rank_mint_extension_training"
DEFAULT_BASIS_ROOT = PROJECT_ROOT / "artifacts/olinear_basis_low_rank_mint_extension"
DEFAULT_STATISTICAL_CACHE = PROJECT_ROOT / "outputs/forecasting/phase_b_statistical"

MODEL_KEYS = (
    "seasonal_naive_7",
    "seasonal_naive_364",
    "ets_ana_weekly",
    "sarima_auto_weekly",
    "ridge",
    "xgboost",
    "lightgbm",
    "linear",
    "nlinear",
    "dlinear",
    "olinear",
    "timemixer",
    "timemixerpp",
)
LEARNED_MODEL_KEYS = (
    "ridge",
    "xgboost",
    "lightgbm",
    "linear",
    "nlinear",
    "dlinear",
    "olinear",
    "timemixer",
    "timemixerpp",
)
MODEL_LABELS = {
    "seasonal_naive_7": "Seasonal Naive 7",
    "seasonal_naive_364": "Seasonal Naive 364",
    "ets_ana_weekly": "ETS(A,N,A), weekly",
    "sarima_auto_weekly": "SARIMA(auto), weekly",
    "ridge": "Ridge",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "linear": "Linear",
    "nlinear": "NLinear",
    "dlinear": "DLinear",
    "olinear": "OLinear",
    "timemixer": "TimeMixer",
    "timemixerpp": "TimeMixer++",
}
METHODS = (
    "Base",
    "Bottom-Up",
    "TDGSA",
    "TDGSF",
    "TDFP",
    "OLS",
    "WLS",
    "MinT-S",
    "NSeries",
    "LR8",
    "LR16",
    "LR32",
)
LEVELS = ("europe", "region", "state", "airport")
SEEDS = (2021, 2022, 2023)
REQUIRED_LEARNED_FILES = (
    "oos_predictions.csv",
    "best_model.pt",
    "scaler_statistics.csv",
    "run_config.json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("status", "prepare", "train", "benchmark", "collect", "all")
    )
    parser.add_argument("--models", nargs="+", choices=MODEL_KEYS, default=list(MODEL_KEYS))
    parser.add_argument(
        "--exclude-models",
        nargs="+",
        choices=MODEL_KEYS,
        default=[],
        help="Remove models from the Phase-B target grid without changing the registered catalog.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--benchmark-name",
        default="benchmark",
        help="Shard directory name under --output-root (for example benchmark_fast).",
    )
    parser.add_argument("--forecast-root", type=Path, default=DEFAULT_FORECAST_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--olinear-basis-root", type=Path, default=DEFAULT_BASIS_ROOT)
    parser.add_argument(
        "--statistical-cache-dir", type=Path, default=DEFAULT_STATISTICAL_CACHE
    )
    parser.add_argument("--sarima-n-jobs", type=int, default=-1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--force-prepare", action="store_true")
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("--models contains duplicates")
    if len(set(args.exclude_models)) != len(args.exclude_models):
        parser.error("--exclude-models contains duplicates")
    args.models = [model for model in args.models if model not in set(args.exclude_models)]
    if not args.models:
        parser.error("No models remain after --exclude-models")
    if Path(args.benchmark_name).name != args.benchmark_name or not args.benchmark_name.startswith("benchmark"):
        parser.error("--benchmark-name must be a single directory name starting with 'benchmark'")
    return args


def run_command(command: list[str], *, dry_run: bool) -> None:
    print("+ " + " ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def learned_artifact_inventory(args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    selected = [model for model in LEARNED_MODEL_KEYS if model in args.models]
    for model, level, seed in product(selected, LEVELS, SEEDS):
        run_dir = args.forecast_root / "full" / model / level / f"seed_{seed}"
        missing = [name for name in REQUIRED_LEARNED_FILES if not (run_dir / name).is_file()]
        rows.append(
            {
                "Model Key": model,
                "Base Forecaster": MODEL_LABELS[model],
                "Level": level,
                "Seed": seed,
                "Run Directory": str(run_dir),
                "Complete": not missing,
                "Missing Files": ";".join(missing),
            }
        )
    return pd.DataFrame(rows)


def statistical_cache_inventory(args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for model in args.models:
        if model in LEARNED_MODEL_KEYS:
            continue
        cache_dir = args.statistical_cache_dir / model
        required = ("panel.npz", "sample_index.csv", "audit.json")
        missing = [name for name in required if not (cache_dir / name).is_file()]
        rows.append(
            {
                "Model Key": model,
                "Base Forecaster": MODEL_LABELS[model],
                "Cache Directory": str(cache_dir),
                "Complete": not missing,
                "Missing Files": ";".join(missing),
            }
        )
    return pd.DataFrame(rows)


def read_supplement_cells(directory: Path, source: str) -> pd.DataFrame:
    relative_path = directory / "average_relative_accuracy.csv"
    absolute_path = directory / "absolute_metrics_by_level.csv"
    if not relative_path.is_file() or not absolute_path.is_file():
        return pd.DataFrame()
    relative = pd.read_csv(relative_path)
    relative = relative.loc[
        relative["Level"].eq("Overall"),
        ["Base Forecaster", "Reconciliation", "AveRelMAE", "AveRelRMSE", "AveRelMAPE"],
    ]
    absolute = pd.read_csv(absolute_path)
    absolute = absolute.loc[
        absolute["Level"].eq("Airport"),
        ["Base Forecaster", "Reconciliation", "MAE", "RMSE", "MAPE", "WAPE"],
    ]
    cells = relative.merge(
        absolute, on=["Base Forecaster", "Reconciliation"], how="outer", validate="one_to_one"
    )
    cells["Source"] = source
    return cells


def read_full_matrix_cells() -> pd.DataFrame:
    path = (
        PROJECT_ROOT
        / "outputs/tables/full_forecast_reconciliation_matrix/forecast_reconciliation_matrix.csv"
    )
    if not path.is_file():
        return pd.DataFrame()
    cells = pd.read_csv(path)
    cells = cells.loc[cells["Reconciliation"].isin(["LR8", "LR16", "LR32"])].copy()
    cells["MAPE"] = np.nan
    cells["AveRelMAE"] = np.nan
    cells["AveRelRMSE"] = np.nan
    cells["AveRelMAPE"] = np.nan
    cells["Source"] = "Phase-A full forecast/reconciliation matrix"
    return cells


def collect_cells(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    target = pd.DataFrame(
        [
            {"Model Key": model, "Base Forecaster": MODEL_LABELS[model], "Reconciliation": method}
            for model, method in product(args.models, METHODS)
        ]
    )
    sources = [
        read_supplement_cells(
            PROJECT_ROOT / "outputs/tables/prior_study_reconciliation_supplement",
            "Phase-A prior-study supplement",
        ),
        read_full_matrix_cells(),
    ]
    for directory in sorted(args.output_root.glob("benchmark*")):
        if directory.is_dir():
            sources.append(
                read_supplement_cells(
                    directory, f"Phase-B unified benchmark ({directory.name})"
                )
            )
    available = pd.concat([frame for frame in sources if not frame.empty], ignore_index=True)
    if available.empty:
        merged = target.copy()
        for column in ("MAE", "RMSE", "MAPE", "WAPE", "AveRelMAE", "AveRelRMSE", "AveRelMAPE", "Source"):
            merged[column] = np.nan
    else:
        priority = {
            "Phase-A full forecast/reconciliation matrix": 1,
            "Phase-A prior-study supplement": 2,
        }
        available["_priority"] = available["Source"].map(priority).fillna(
            available["Source"].astype(str).str.startswith("Phase-B").astype(int) * 3
        )
        available = available.sort_values("_priority").drop_duplicates(
            ["Base Forecaster", "Reconciliation"], keep="last"
        )
        merged = target.merge(
            available.drop(columns="_priority"),
            on=["Base Forecaster", "Reconciliation"],
            how="left",
            validate="one_to_one",
        )
    metric_columns = ["WAPE", "AveRelMAE", "AveRelRMSE", "AveRelMAPE"]
    merged["Any Reusable Result"] = merged[metric_columns].notna().any(axis=1)
    merged["Complete Primary Views"] = merged[metric_columns].notna().all(axis=1)
    merged["Missing Primary Views"] = merged[metric_columns].apply(
        lambda row: ";".join(row.index[row.isna()].tolist()), axis=1
    )
    summary = {
        "target_forecasters": len(args.models),
        "target_methods_including_base": len(METHODS),
        "target_cells": len(merged),
        "cells_with_any_reusable_result": int(merged["Any Reusable Result"].sum()),
        "cells_with_all_primary_views": int(merged["Complete Primary Views"].sum()),
        "complete": bool(merged["Complete Primary Views"].all()),
    }
    return merged, summary


def generated_commands(args: argparse.Namespace) -> str:
    relative_script = "scripts/evaluation/run_phase_b.py"
    fast_models = " ".join(model for model in args.models if model != "sarima_auto_weekly")
    selected_learned = " ".join(model for model in args.models if model in LEARNED_MODEL_KEYS)
    exclusion = (
        " --exclude-models " + " ".join(args.exclude_models)
        if args.exclude_models
        else ""
    )
    train_line = (
        f"python {relative_script} train --models {selected_learned} --device cuda --amp"
        if selected_learned
        else "# No learned models selected"
    )
    sarima_line = (
        f"python {relative_script} benchmark --models sarima_auto_weekly "
        "--benchmark-name benchmark_sarima --sarima-n-jobs -1"
        if "sarima_auto_weekly" in args.models
        else "# SARIMA excluded"
    )
    return "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "",
            f"python {relative_script} status{exclusion}",
            train_line,
            f"python {relative_script} benchmark --models {fast_models} --benchmark-name benchmark_fast",
            sarima_line,
            f"python {relative_script} collect --require-complete{exclusion}",
            "",
        ]
    )


def write_status(args: argparse.Namespace) -> dict[str, Any]:
    args.output_root.mkdir(parents=True, exist_ok=True)
    learned = learned_artifact_inventory(args)
    statistical = statistical_cache_inventory(args)
    cells, reuse = collect_cells(args)
    learned.to_csv(args.output_root / "learned_forecast_inventory.csv", index=False)
    statistical.to_csv(args.output_root / "statistical_cache_inventory.csv", index=False)
    cells.to_csv(args.output_root / "phase_b_cell_coverage.csv", index=False)
    complete_by_model = learned.groupby("Model Key")["Complete"].all()
    status = {
        "phase": "B",
        "forecasters": list(args.models),
        "excluded_forecasters": list(args.exclude_models),
        "methods": list(METHODS),
        "learned_models_complete": [key for key, value in complete_by_model.items() if value],
        "learned_models_missing": [key for key, value in complete_by_model.items() if not value],
        "statistical_cache_complete": statistical.loc[statistical["Complete"], "Model Key"].tolist(),
        "statistical_cache_missing": statistical.loc[~statistical["Complete"], "Model Key"].tolist(),
        "legacy_reuse": reuse,
    }
    (args.output_root / "execution_plan.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    command_path = args.output_root / "run_phase_b_terminal.sh"
    command_path.write_text(generated_commands(args), encoding="utf-8")
    command_path.chmod(0o755)
    print(json.dumps(status, ensure_ascii=False, indent=2))
    print(f"inventory={args.output_root}")
    print(f"terminal_commands={command_path}")
    return status


def processed_data_complete(args: argparse.Namespace) -> bool:
    return all(
        (
            args.processed_root
            / "full"
            / level
            / "L364_T28"
            / filename
        ).is_file()
        for level in LEVELS
        for filename in ("metadata.json", "train_windows.npz", "validation_windows.npz", "test_windows.npz")
    )


def prepare(args: argparse.Namespace) -> None:
    if processed_data_complete(args) and not args.force_prepare:
        print("reuse_prepared_hierarchy_windows=true", flush=True)
        return
    command = [
        sys.executable,
        str(MATRIX_SCRIPT),
        "--stage",
        "prepare",
        "--models",
        *LEARNED_MODEL_KEYS,
        "--processed-root",
        str(args.processed_root),
        "--olinear-basis-root",
        str(args.olinear_basis_root),
    ]
    run_command(command, dry_run=args.dry_run)


def train(args: argparse.Namespace) -> None:
    selected = [model for model in args.models if model in LEARNED_MODEL_KEYS]
    if not selected:
        print("No learned forecasters selected; train stage skipped.")
        return
    command = [
        sys.executable,
        str(MATRIX_SCRIPT),
        "--stage",
        "train",
        "--models",
        *selected,
        "--device",
        args.device,
        "--epochs",
        str(args.epochs),
        "--patience",
        str(args.patience),
        "--batch-size",
        str(args.batch_size),
        "--processed-root",
        str(args.processed_root),
        "--training-root",
        str(args.training_root),
        "--forecast-root",
        str(args.forecast_root),
        "--olinear-basis-root",
        str(args.olinear_basis_root),
        "--resume",
    ]
    if args.amp:
        command.append("--amp")
    run_command(command, dry_run=args.dry_run)


def benchmark(args: argparse.Namespace) -> None:
    command = [
        sys.executable,
        str(BENCHMARK_SCRIPT),
        "--models",
        *args.models,
        "--output-dir",
        str(args.output_root / args.benchmark_name),
        "--forecast-root",
        str(args.forecast_root),
        "--processed-root",
        str(args.processed_root),
        "--training-root",
        str(args.training_root),
        "--olinear-basis-root",
        str(args.olinear_basis_root),
        "--statistical-cache-dir",
        str(args.statistical_cache_dir),
        "--sarima-n-jobs",
        str(args.sarima_n_jobs),
        "--resume-statistical",
    ]
    run_command(command, dry_run=args.dry_run)


def collect(args: argparse.Namespace) -> dict[str, Any]:
    args.output_root.mkdir(parents=True, exist_ok=True)
    cells, summary = collect_cells(args)
    cells.to_csv(args.output_root / "phase_b_matrix_long.csv", index=False)
    (args.output_root / "collection_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"matrix={args.output_root / 'phase_b_matrix_long.csv'}")
    if args.require_complete and not summary["complete"]:
        missing = cells.loc[~cells["Complete Primary Views"], ["Base Forecaster", "Reconciliation", "Missing Primary Views"]]
        raise RuntimeError(
            "Phase-B collection is incomplete. Missing cells/views:\n"
            + missing.to_string(index=False)
        )
    return summary


def main() -> int:
    args = parse_args()
    if args.stage in {"status", "all"}:
        write_status(args)
    if args.stage in {"prepare", "all"}:
        prepare(args)
    if args.stage in {"train", "all"}:
        train(args)
    if args.stage in {"benchmark", "all"}:
        benchmark(args)
    if args.stage in {"collect", "all"}:
        if args.stage == "all":
            args.require_complete = True
        collect(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
