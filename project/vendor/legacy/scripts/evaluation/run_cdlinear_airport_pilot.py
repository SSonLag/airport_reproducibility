"""Run the validation-selected airport CDLinear pilot without duplicating training code.

The underlying runs are delegated to ``scripts/forecasting/DLinear_test.py`` so
all variants share the existing airport split, scaler, optimizer, early
stopping, metrics, and output contract.  Selection is based only on the saved
best validation MSE; test columns are retained for later reporting but are not
read by the selection function.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "forecasting" / "DLinear_test.py"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "DLinear" / "L364_T28"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "forecasting" / "CDLinear_airport_pilot"


@dataclass(frozen=True)
class PilotSpec:
    label: str
    model: str
    lambda_coh: float
    beta_aux: float


def number_label(value: float) -> str:
    return format(value, "g").replace("-", "m").replace(".", "p")


def build_specs(lambda_grid: list[float], beta_grid: list[float]) -> list[PilotSpec]:
    specs = [PilotSpec("dlinear", "dlinear", 0.0, 0.0)]
    specs.extend(
        PilotSpec(
            f"multiscale_beta_{number_label(beta)}",
            "multiscale_dlinear",
            0.0,
            beta,
        )
        for beta in beta_grid
    )
    specs.extend(
        PilotSpec(
            f"cdlinear_lambda_{number_label(coherence)}_beta_{number_label(beta)}",
            "cdlinear",
            coherence,
            beta,
        )
        for coherence in lambda_grid
        for beta in beta_grid
    )
    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--lambda-grid", type=float, nargs="+", default=[0.01, 0.1, 1.0])
    parser.add_argument("--beta-grid", type=float, nargs="+", default=[0.1, 1.0])
    parser.add_argument("--scales", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--aggregation", choices=["mean", "sum"], default="mean")
    parser.add_argument(
        "--aggregation-boundary", choices=["strict", "partial"], default="partial"
    )
    parser.add_argument(
        "--coherence-mode", choices=["fine_to_all", "adjacent"], default="fine_to_all"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without training."
    )
    return parser.parse_args()


def command_for(args: argparse.Namespace, spec: PilotSpec) -> list[str]:
    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--data-dir",
        str(args.data_dir),
        "--output-dir",
        str(args.output_dir / spec.label),
        "--models",
        spec.model,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--learning-rate",
        str(args.learning_rate),
        "--patience",
        str(args.patience),
        "--seed",
        str(args.seed),
        "--device",
        args.device,
        "--num-workers",
        str(args.num_workers),
        "--scales",
        *[str(scale) for scale in args.scales],
        "--aggregation",
        args.aggregation,
        "--aggregation-boundary",
        args.aggregation_boundary,
        "--coherence-mode",
        args.coherence_mode,
        "--lambda-coh",
        str(spec.lambda_coh),
        "--beta-aux",
        str(spec.beta_aux),
        "--no-plots",
        "--no-save-predictions",
    ]
    if args.amp:
        command.append("--amp")
    if args.resume:
        command.append("--resume")
    return command


def validation_selection(records: pd.DataFrame) -> dict[str, object]:
    """Select without consulting MAE/RMSE/WAPE or any other test metric."""
    required = {"label", "model", "best_validation_mse_scaled"}
    missing = required.difference(records.columns)
    if missing:
        raise ValueError(f"Pilot results are missing selection columns: {sorted(missing)}")
    eligible = records.loc[records["model"].eq("cdlinear")].copy()
    if eligible.empty:
        raise ValueError("No CDLinear configurations are available for selection.")
    selected = eligible.sort_values(
        ["best_validation_mse_scaled", "parameters", "label"]
    ).iloc[0]
    return {
        "selection_metric": "best_validation_mse_scaled",
        "selection_scope": "validation_only",
        "selected_label": selected["label"],
        "selected_model": selected["model"],
        "selected_validation_mse_scaled": float(
            selected["best_validation_mse_scaled"]
        ),
        "test_metrics_used_for_selection": False,
    }


def main() -> int:
    args = parse_args()
    specs = build_specs(args.lambda_grid, args.beta_grid)
    if any(value < 0 for value in [*args.lambda_grid, *args.beta_grid]):
        raise ValueError("lambda-grid and beta-grid must be non-negative")
    if args.dry_run:
        for spec in specs:
            print(" ".join(command_for(args, spec)))
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for spec in specs:
        command = command_for(args, spec)
        print(f"pilot_start={spec.label}", flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        metrics_path = args.output_dir / spec.label / spec.model / "test_metrics_overall.csv"
        metrics = pd.read_csv(metrics_path).iloc[0].to_dict()
        records.append({**asdict(spec), **metrics})

    results = pd.DataFrame(records)
    results.to_csv(args.output_dir / "pilot_results.csv", index=False)
    selection = validation_selection(results)
    (args.output_dir / "validation_selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(selection, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
