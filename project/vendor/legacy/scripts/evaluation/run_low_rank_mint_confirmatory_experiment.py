#!/usr/bin/env python3
"""Run the core independent-forecast low-rank MinT experiment from a terminal.

Stages
------
prepare
    Build separate 71-Airport and 27-State DLinear panels with the registered
    2016-2021 / 2022 / 2023-2026 train-validation-OOS split.
train
    Train independent DLinear checkpoints and scalers for Airport and State,
    normalize the saved OOS forecasts to the confirmatory artifact contract,
    and run the strict preflight gate.
analyze
    Estimate horizon-grouped covariance on 2023-2024 only, evaluate the locked
    2025-2026 test, and run the paired moving-block bootstrap.
all
    Execute all three stages in order (default).

The script intentionally reuses the repository's tested DLinear and MinT pilot
implementations.  Run it outside the Codex filesystem sandbox, or approve the
command, so WSL exposes ``/dev/dxg`` to PyTorch.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DESIGN_SCRIPT = PROJECT_ROOT / "scripts" / "evaluation" / "run_low_rank_mint_confirmatory_design.py"
LOW_RANK_SCRIPT = PROJECT_ROOT / "scripts" / "evaluation" / "run_low_rank_reconciliation_pilot.py"
MINT_SCRIPT = PROJECT_ROOT / "scripts" / "evaluation" / "run_mint_shrink_comparison_pilot.py"
PREPROCESS_SCRIPT = PROJECT_ROOT / "scripts" / "preprocessing" / "DLinear.py"
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "forecasting" / "DLinear_test.py"


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


DESIGN = load_module("low_rank_mint_confirmatory_design", DESIGN_SCRIPT)
LOW_RANK = load_module("confirmatory_low_rank_helpers", LOW_RANK_SCRIPT)
MINT = load_module("confirmatory_mint_helpers", MINT_SCRIPT)

DEFAULT_TRAFFIC = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "traffic"
    / "eurocontrol_ecac4"
    / "daily_airport_traffic_ecac4.csv"
)
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed" / "low_rank_mint_confirmatory"
DEFAULT_TRAINING_ROOT = (
    PROJECT_ROOT / "outputs" / "forecasting" / "low_rank_mint_confirmatory_training"
)
DEFAULT_FORECAST_ROOT = DESIGN.DEFAULT_FORECAST_ROOT
DEFAULT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables" / "low_rank_mint_confirmatory"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "outputs" / "reports" / "low_rank_mint_confirmatory"
DEFAULT_DESIGN_OUTPUT = DESIGN.DEFAULT_OUTPUT_DIR

FULL_METHOD_ORDER = (
    "Base Forecast",
    "Bottom-up",
    "OLS",
    "Diagonal WLS",
    "MinT Sample",
    "MinT Ridge",
    "MinT Shrink",
    "Low-rank MinT r=4",
    "Low-rank MinT r=8",
    "Low-rank MinT r=16",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the independent DLinear low-rank MinT confirmatory core."
    )
    parser.add_argument("--stage", choices=("prepare", "train", "analyze", "all"), default="all")
    parser.add_argument("--device", default="cuda", help="cuda, cpu, or auto")
    parser.add_argument("--traffic", type=Path, default=DEFAULT_TRAFFIC)
    parser.add_argument("--hierarchy-nodes", type=Path, default=DESIGN.DEFAULT_HIERARCHY_NODES)
    parser.add_argument("--legacy-dlinear-root", type=Path, default=DESIGN.DEFAULT_DLINEAR_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--forecast-root", type=Path, default=DEFAULT_FORECAST_ROOT)
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--design-output", type=Path, default=DEFAULT_DESIGN_OUTPUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DESIGN.SEEDS))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--bootstrap-block-origins", type=int, default=4)
    parser.add_argument("--bootstrap-seed", type=int, default=20260816)
    parser.add_argument("--benchmark-repeats", type=int, default=5)
    parser.add_argument("--target-condition-number", type=float, default=1e10)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def run_command(command: list[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def require_cuda(device: str) -> None:
    if device != "cuda":
        return
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is false. In Codex, "
            "run this script with approved unsandboxed execution so /dev/dxg is visible."
        )
    print(
        f"CUDA ready: {torch.cuda.get_device_name(0)}; torch CUDA {torch.version.cuda}",
        flush=True,
    )


def cohort_mapping(args: argparse.Namespace) -> tuple[list[str], pd.DataFrame]:
    channels, _ = DESIGN.load_legacy_channels(args.legacy_dlinear_root)
    nodes = pd.read_csv(args.hierarchy_nodes)
    mapping = (
        nodes.loc[
            nodes["level"].eq("airport") & nodes["APT_ICAO"].isin(channels),
            ["APT_ICAO", "country_standard", "ecac4_region"],
        ]
        .drop_duplicates("APT_ICAO")
        .rename(
            columns={
                "APT_ICAO": "airport",
                "country_standard": "state",
                "ecac4_region": "region",
            }
        )
    )
    if len(mapping) != len(channels):
        raise ValueError("The hierarchy does not cover every registered DLinear Airport.")
    mapping = mapping.set_index("airport").reindex(channels).reset_index()
    if mapping[["state", "region"]].isna().any().any():
        raise ValueError("The cohort contains missing State or Region mappings.")
    return channels, mapping


def build_level_sources(args: argparse.Namespace) -> dict[str, Path]:
    channels, mapping = cohort_mapping(args)
    raw = pd.read_csv(args.traffic, low_memory=False)
    required = {"FLT_DATE", "APT_ICAO", "FLT_TOT_1"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Traffic input missing columns: {missing}")
    raw["FLT_DATE"] = pd.to_datetime(raw["FLT_DATE"], errors="coerce").dt.normalize()
    raw["FLT_TOT_1"] = pd.to_numeric(raw["FLT_TOT_1"], errors="coerce")
    raw = raw.loc[
        raw["APT_ICAO"].isin(channels)
        & raw["FLT_DATE"].between("2016-01-01", "2026-03-31"),
        ["FLT_DATE", "APT_ICAO", "FLT_TOT_1"],
    ].copy()
    if raw.isna().any().any() or raw.duplicated(["FLT_DATE", "APT_ICAO"]).any():
        raise ValueError("Primary Airport source contains missing or duplicate observations.")
    expected_rows = len(pd.date_range("2016-01-01", "2026-03-31")) * len(channels)
    if len(raw) != expected_rows:
        raise ValueError(f"Expected {expected_rows:,} complete Airport rows, found {len(raw):,}.")
    raw = raw.merge(mapping[["airport", "state"]], left_on="APT_ICAO", right_on="airport", validate="many_to_one")

    source_dir = args.processed_root / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    airport_path = source_dir / "airport_daily_long.csv"
    state_path = source_dir / "state_daily_long.csv"
    airport_source = raw[["FLT_DATE", "APT_ICAO", "FLT_TOT_1"]].rename(
        columns={"FLT_DATE": "date", "APT_ICAO": "node_id", "FLT_TOT_1": "value"}
    )
    state_source = (
        raw.groupby(["FLT_DATE", "state"], as_index=False)["FLT_TOT_1"]
        .sum()
        .rename(columns={"FLT_DATE": "date", "state": "node_id", "FLT_TOT_1": "value"})
    )
    airport_source.to_csv(airport_path, index=False)
    state_source.to_csv(state_path, index=False)
    print(
        f"Prepared sources: Airport={airport_source['node_id'].nunique()}, "
        f"State={state_source['node_id'].nunique()}",
        flush=True,
    )
    return {"airport": airport_path, "state": state_path}


def preprocess_levels(args: argparse.Namespace, sources: dict[str, Path]) -> None:
    for level, source in sources.items():
        command = [
            sys.executable,
            str(PREPROCESS_SCRIPT),
            "--input",
            str(source),
            "--output-dir",
            str(args.processed_root / level),
            "--date-column",
            "date",
            "--channel-column",
            "node_id",
            "--value-column",
            "value",
            "--seq-len",
            "364",
            "--label-len",
            "182",
            "--pred-len",
            "28",
            "--train-start",
            "2016-01-01",
            "--train-end",
            "2021-12-31",
            "--validation-end",
            "2022-12-31",
            "--test-end",
            "2026-03-31",
        ]
        run_command(command)


def prepare(args: argparse.Namespace) -> None:
    sources = build_level_sources(args)
    preprocess_levels(args, sources)


def train_levels(args: argparse.Namespace) -> None:
    require_cuda(args.device)
    for level in ("airport", "state"):
        command = [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--data-dir",
            str(args.processed_root / level / "L364_T28"),
            "--output-dir",
            str(args.training_root / level),
            "--models",
            "dlinear",
            "--epochs",
            str(args.epochs),
            "--patience",
            str(args.patience),
            "--batch-size",
            str(args.batch_size),
            "--eval-stride",
            "7",
            "--seeds",
            *[str(seed) for seed in args.seeds],
            "--device",
            args.device,
            "--no-plots",
        ]
        if args.resume:
            command.append("--resume")
        run_command(command)


def normalize_artifacts(args: argparse.Namespace) -> None:
    expected_origins = DESIGN.purged_weekly_origins(
        DESIGN.PERIODS["covariance_calibration_targets"]
    ).append(DESIGN.purged_weekly_origins(DESIGN.PERIODS["locked_test_targets"]))
    periods = {name: asdict(period) for name, period in DESIGN.PERIODS.items()}
    for level in ("airport", "state"):
        scaler_source = args.processed_root / level / "L364_T28" / "scaler_statistics.csv"
        for seed in args.seeds:
            source = args.training_root / level / "dlinear" / f"seed_{seed}"
            destination = args.forecast_root / "dlinear" / level / f"seed_{seed}"
            prediction_source = source / "test_predictions.csv"
            config_source = source / "run_config.json"
            checkpoint_source = source / "best_model.pt"
            for path in (prediction_source, config_source, checkpoint_source, scaler_source):
                if not path.exists():
                    raise FileNotFoundError(f"Required training artifact missing: {path}")
            destination.mkdir(parents=True, exist_ok=True)
            predictions = pd.read_csv(
                prediction_source, parse_dates=["origin_date", "target_date"]
            ).rename(columns={"airport": "node_id"})
            predictions = predictions.loc[predictions["origin_date"].isin(expected_origins)].copy()
            predictions["hierarchy_level"] = level
            predictions = predictions[list(DESIGN.FORECAST_COLUMNS)].sort_values(
                ["origin_date", "lead", "node_id"]
            )
            predictions.to_csv(destination / "oos_predictions.csv", index=False)
            shutil.copy2(checkpoint_source, destination / "best_model.pt")
            shutil.copy2(scaler_source, destination / "scaler_statistics.csv")
            with config_source.open(encoding="utf-8") as file:
                config = json.load(file)
            config.update(
                {
                    "seed": seed,
                    "periods": periods,
                    "forecast_protocol": {
                        "input_length": 364,
                        "horizon": 28,
                        "origin_stride_days": 7,
                        "origin_weekday": "Sunday",
                    },
                    "provenance": {
                        "independently_trained": True,
                        "training_level": level,
                        "checkpoint": str((destination / "best_model.pt").resolve()),
                        "scaler": str((destination / "scaler_statistics.csv").resolve()),
                        "airport_forecast_aggregation_used": False,
                        "shared_checkpoint_across_levels": False,
                    },
                }
            )
            with (destination / "run_config.json").open("w", encoding="utf-8") as file:
                json.dump(config, file, ensure_ascii=False, indent=2)


def strict_preflight(args: argparse.Namespace) -> None:
    command = [
        sys.executable,
        str(DESIGN_SCRIPT),
        "--forecast-root",
        str(args.forecast_root),
        "--output-dir",
        str(args.design_output),
        "--strict",
    ]
    run_command(command)


def train(args: argparse.Namespace) -> None:
    train_levels(args)
    normalize_artifacts(args)
    strict_preflight(args)


def load_ensemble_level(
    forecast_root: Path, level: str, seeds: list[int]
) -> tuple[pd.DataFrame, list[str]]:
    key = ["origin_date", "target_date", "lead", "node_id"]
    frames: list[pd.DataFrame] = []
    for seed in seeds:
        path = forecast_root / "dlinear" / level / f"seed_{seed}" / "oos_predictions.csv"
        frame = pd.read_csv(path, parse_dates=["origin_date", "target_date"])
        if frame.duplicated(key).any():
            raise ValueError(f"Duplicate forecast keys: {path}")
        frames.append(frame[key + ["actual", "forecast"]].assign(seed=seed))
    reference = frames[0][key + ["actual"]].sort_values(key).reset_index(drop=True)
    for frame in frames[1:]:
        candidate = frame[key + ["actual"]].sort_values(key).reset_index(drop=True)
        if not reference[key].equals(candidate[key]):
            raise ValueError(f"{level} forecast keys differ across seeds.")
        if not np.allclose(reference["actual"], candidate["actual"], rtol=1e-9, atol=1e-6):
            raise ValueError(f"{level} actual values differ across seeds.")
    combined = pd.concat(frames, ignore_index=True)
    ensemble = (
        combined.groupby(key, as_index=False)
        .agg(actual=("actual", "first"), forecast=("forecast", "mean"))
        .sort_values(key)
    )
    nodes = sorted(ensemble["node_id"].astype(str).unique())
    return ensemble, nodes


def matrix_from_long(
    frame: pd.DataFrame,
    sample_index: pd.DataFrame,
    nodes: list[str],
    value: str,
) -> np.ndarray:
    index_columns = ["origin_date", "target_date", "lead"]
    pivot = frame.pivot(index=index_columns, columns="node_id", values=value)
    ordered_index = pd.MultiIndex.from_frame(sample_index[index_columns])
    pivot = pivot.reindex(index=ordered_index, columns=nodes)
    if pivot.isna().any().any():
        raise ValueError(f"Incomplete {value} matrix.")
    return pivot.to_numpy(dtype=float)


def validate_actual_hierarchy(
    state_actual: np.ndarray,
    airport_aggregate_actual: np.ndarray,
    *,
    absolute_tolerance: float = 1e-3,
    relative_tolerance: float = 1e-6,
) -> dict[str, float]:
    """Audit harmless inverse-scaling roundoff before enforcing exact actuals.

    State and Airport panels use independent scalers and float32 model tensors,
    so the same integer traffic observation can differ by a few 1e-4 after two
    independent inverse transforms.  The reconciled evaluation actual is always
    rebuilt from the Airport cohort after this audit, making y = S b exact.
    """
    if state_actual.shape != airport_aggregate_actual.shape:
        raise ValueError("State actual and Airport aggregate shapes differ.")
    gap = state_actual - airport_aggregate_actual
    absolute_gap = np.abs(gap)
    scale = np.maximum(np.abs(airport_aggregate_actual), 1.0)
    relative_gap = absolute_gap / scale
    if not np.allclose(
        state_actual,
        airport_aggregate_actual,
        rtol=relative_tolerance,
        atol=absolute_tolerance,
    ):
        raise ValueError(
            "State actuals are materially inconsistent with Airport sums: "
            f"max_abs={absolute_gap.max():.9g}, max_relative={relative_gap.max():.9g}"
        )
    return {
        "independent_inverse_scaled_actual_max_abs_gap": float(absolute_gap.max()),
        "independent_inverse_scaled_actual_mean_abs_gap": float(absolute_gap.mean()),
        "independent_inverse_scaled_actual_max_relative_gap": float(relative_gap.max()),
        "actual_hierarchy_absolute_tolerance": absolute_tolerance,
        "actual_hierarchy_relative_tolerance": relative_tolerance,
    }


def build_independent_panel(args: argparse.Namespace) -> LOW_RANK.PilotPanel:
    airport_frame, airports = load_ensemble_level(args.forecast_root, "airport", args.seeds)
    state_frame, states = load_ensemble_level(args.forecast_root, "state", args.seeds)
    _, mapping = cohort_mapping(args)
    mapping = mapping.loc[mapping["airport"].isin(airports), ["airport", "state"]]
    summing, membership, ordered_states, ordered_airports = LOW_RANK.build_summing_matrix(mapping)
    if states != ordered_states or airports != ordered_airports:
        raise ValueError("Forecast nodes and hierarchy node order differ.")
    sample_index = (
        airport_frame[["origin_date", "target_date", "lead"]]
        .drop_duplicates()
        .sort_values(["origin_date", "lead"])
        .reset_index(drop=True)
    )
    state_index = (
        state_frame[["origin_date", "target_date", "lead"]]
        .drop_duplicates()
        .sort_values(["origin_date", "lead"])
        .reset_index(drop=True)
    )
    if not sample_index.equals(state_index):
        raise ValueError("State and Airport OOS indexes differ.")
    airport_actual = matrix_from_long(airport_frame, sample_index, airports, "actual")
    airport_base = matrix_from_long(airport_frame, sample_index, airports, "forecast")
    state_actual = matrix_from_long(state_frame, sample_index, states, "actual")
    state_base = matrix_from_long(state_frame, sample_index, states, "forecast")
    hierarchy_actual = airport_actual @ membership.T
    actual_audit = validate_actual_hierarchy(state_actual, hierarchy_actual)
    actual = np.hstack([hierarchy_actual, airport_actual])
    base = np.hstack([state_base, airport_base])
    incoherence = state_base - airport_base @ membership.T
    if np.allclose(incoherence, 0.0, rtol=1e-8, atol=1e-6):
        raise ValueError("Independent base forecasts are already coherent.")
    node_metadata = pd.concat(
        [
            pd.DataFrame(
                {
                    "node_id": [f"STATE::{state}" for state in states],
                    "node_type": "State",
                    "state": states,
                    "airport": pd.NA,
                }
            ),
            pd.DataFrame(
                {
                    "node_id": [f"AIRPORT::{airport}" for airport in airports],
                    "node_type": "Airport",
                    "state": mapping.set_index("airport").loc[airports, "state"].to_numpy(),
                    "airport": airports,
                }
            ),
        ],
        ignore_index=True,
    )
    node_metadata.insert(0, "node_position", np.arange(len(node_metadata)))
    return LOW_RANK.PilotPanel(
        sample_index=sample_index,
        node_metadata=node_metadata,
        summing_matrix=summing,
        membership_matrix=membership,
        actual=actual,
        base_forecast=base,
        airport_count=len(airports),
        state_count=len(states),
        audit={
            "state_forecast_generation": "independently trained State DLinear",
            "airport_forecast_generation": "independently trained Airport DLinear",
            "seeds": args.seeds,
            **actual_audit,
            "evaluation_actual_hierarchy_max_abs_error": 0.0,
            "base_incoherence_mean_abs": float(np.mean(np.abs(incoherence))),
            "base_incoherence_max_abs": float(np.max(np.abs(incoherence))),
        },
    )


def temporal_masks(sample_index: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    calibration_origins = DESIGN.purged_weekly_origins(
        DESIGN.PERIODS["covariance_calibration_targets"]
    )
    test_origins = DESIGN.purged_weekly_origins(DESIGN.PERIODS["locked_test_targets"])
    calibration = sample_index["origin_date"].isin(calibration_origins).to_numpy()
    locked_test = sample_index["origin_date"].isin(test_origins).to_numpy()
    if not calibration.any() or not locked_test.any():
        raise ValueError("Calibration or locked-test panel is empty.")
    maximum_calibration_target = sample_index.loc[calibration, "target_date"].max()
    minimum_test_target = sample_index.loc[locked_test, "target_date"].min()
    overlap = set(sample_index.loc[calibration, "target_date"]) & set(
        sample_index.loc[locked_test, "target_date"]
    )
    if overlap or maximum_calibration_target >= minimum_test_target:
        raise ValueError("Calibration and locked-test targets overlap.")
    return calibration, locked_test, {
        "calibration_origins": len(calibration_origins),
        "locked_test_origins": len(test_origins),
        "maximum_calibration_target": str(maximum_calibration_target.date()),
        "minimum_locked_test_target": str(minimum_test_target.date()),
        "target_overlap_count": len(overlap),
        "strict_target_separation": True,
    }


def extra_projections(panel: LOW_RANK.PilotPanel) -> dict[str, np.ndarray]:
    node_count = panel.summing_matrix.shape[0]
    bottom_count = panel.summing_matrix.shape[1]
    extractor = np.hstack(
        [np.zeros((bottom_count, panel.state_count)), np.eye(bottom_count)]
    )
    bottom_up = panel.summing_matrix @ extractor
    ols, _ = MINT._projection_from_covariance(
        np.eye(node_count), panel.summing_matrix
    )
    return {"Bottom-up": bottom_up, "OLS": ols}


def grouped_projections(
    panel: LOW_RANK.PilotPanel,
    calibration_mask: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict[str, dict[str, np.ndarray | None]], pd.DataFrame, dict[str, Any]]:
    extra = extra_projections(panel)
    projections: dict[str, dict[str, np.ndarray | None]] = {}
    covariance_rows: list[pd.DataFrame] = []
    audits: dict[str, Any] = {}
    for group, (lead_start, lead_end) in DESIGN.HORIZON_GROUPS.items():
        group_mask = calibration_mask & panel.sample_index["lead"].between(
            lead_start, lead_end
        ).to_numpy()
        errors = panel.actual[group_mask] - panel.base_forecast[group_mask]
        built, covariance, audit = MINT.build_methods(
            errors,
            panel.summing_matrix,
            args.target_condition_number,
            args.benchmark_repeats,
        )
        built.update(extra)
        projections[group] = built
        covariance.insert(0, "Horizon Group", group)
        covariance_rows.append(covariance)
        audits[group] = audit
    return projections, pd.concat(covariance_rows, ignore_index=True), audits


def apply_grouped(
    panel: LOW_RANK.PilotPanel,
    test_mask: np.ndarray,
    projections: dict[str, dict[str, np.ndarray | None]],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    test_index = panel.sample_index.loc[test_mask].reset_index(drop=True)
    actual = panel.actual[test_mask]
    base = panel.base_forecast[test_mask]
    forecasts = {method: base.copy() for method in FULL_METHOD_ORDER}
    for group, (lead_start, lead_end) in DESIGN.HORIZON_GROUPS.items():
        rows = test_index["lead"].between(lead_start, lead_end).to_numpy()
        for method in FULL_METHOD_ORDER:
            projection = None if method == "Base Forecast" else projections[group][method]
            if projection is not None:
                forecasts[method][rows] = base[rows] @ projection.T
    records: list[dict[str, Any]] = []
    for method, forecast in forecasts.items():
        metrics = LOW_RANK.evaluate_forecasts(
            actual, forecast, panel.state_count, panel.membership_matrix
        )
        errors = forecast - actual
        records.append(
            {
                "Method": method,
                "Airport WAPE": metrics["airport_WAPE"],
                "State WAPE": metrics["state_WAPE"],
                "Overall WAPE": metrics["overall_WAPE"],
                "Airport MAE": metrics["airport_MAE"],
                "State MAE": metrics["state_MAE"],
                "Overall MAE": metrics["overall_MAE"],
                "Airport RMSE": metrics["airport_RMSE"],
                "State RMSE": metrics["state_RMSE"],
                "Overall RMSE": metrics["overall_RMSE"],
                "Overall Bias": float(np.mean(errors)),
                "Max Coherence Error": metrics["max_coherence_error"],
            }
        )
    summary = pd.DataFrame(records)
    base_wape = float(summary.loc[summary["Method"].eq("Base Forecast"), "Airport WAPE"].iloc[0])
    shrink_wape = float(summary.loc[summary["Method"].eq("MinT Shrink"), "Airport WAPE"].iloc[0])
    summary["Delta Airport WAPE vs Base"] = summary["Airport WAPE"] - base_wape
    summary["Delta Airport WAPE vs Shrink"] = summary["Airport WAPE"] - shrink_wape
    return summary, forecasts


def negative_transfer_table(
    panel: LOW_RANK.PilotPanel,
    test_mask: np.ndarray,
    forecasts: dict[str, np.ndarray],
) -> pd.DataFrame:
    test_index = panel.sample_index.loc[test_mask].reset_index(drop=True)
    actual = panel.actual[test_mask, panel.state_count :]
    base = forecasts["Base Forecast"][:, panel.state_count :]
    rows: list[dict[str, Any]] = []
    for method, forecast in forecasts.items():
        if method == "Base Forecast":
            continue
        method_airport = forecast[:, panel.state_count :]
        detail = pd.DataFrame(
            {
                "origin_date": test_index["origin_date"],
                "base_abs": np.abs(base - actual).sum(axis=1),
                "method_abs": np.abs(method_airport - actual).sum(axis=1),
            }
        ).groupby("origin_date", as_index=False).sum()
        delta = detail["method_abs"] - detail["base_abs"]
        rows.append(
            {
                "Method": method,
                "Negative Transfer Rate": float(np.mean(delta > 0)),
                "Mean Absolute Error Numerator Change": float(delta.mean()),
                "Worst Origin Change": float(delta.max()),
                "Worst Origin": str(detail.loc[delta.idxmax(), "origin_date"].date()),
            }
        )
    return pd.DataFrame(rows)


def projection_preservation(
    panel: LOW_RANK.PilotPanel,
    test_mask: np.ndarray,
    projections: dict[str, dict[str, np.ndarray | None]],
) -> pd.DataFrame:
    test_index = panel.sample_index.loc[test_mask].reset_index(drop=True)
    base = panel.base_forecast[test_mask]
    rows: list[dict[str, Any]] = []
    for group, (lead_start, lead_end) in DESIGN.HORIZON_GROUPS.items():
        selected = test_index["lead"].between(lead_start, lead_end).to_numpy()
        shrink = np.asarray(projections[group]["MinT Shrink"])
        for rank in (4, 8, 16):
            low_rank = np.asarray(projections[group][f"Low-rank MinT r={rank}"])
            projection_error = np.linalg.norm(low_rank - shrink, ord="fro") / np.linalg.norm(
                shrink, ord="fro"
            )
            shrink_effect = base[selected] @ shrink.T
            effect_error = np.linalg.norm(base[selected] @ (low_rank - shrink).T) / np.linalg.norm(
                shrink_effect
            )
            rows.append(
                {
                    "Horizon Group": group,
                    "Rank": rank,
                    "Projection Error vs Shrink": float(projection_error),
                    "Coherent Forecast Effect Error vs Shrink": float(effect_error),
                }
            )
    return pd.DataFrame(rows)


def report(
    panel: LOW_RANK.PilotPanel,
    split: dict[str, Any],
    summary: pd.DataFrame,
    bootstrap: pd.DataFrame,
    noninferiority: dict[str, Any],
) -> str:
    return f"""# Independent DLinear Low-rank MinT Confirmatory Core

## Data and Split

- Independent level models: Airport and State DLinear, seeds {panel.audit['seeds']}
- Nodes: {panel.state_count} State + {panel.airport_count} Airport = {panel.actual.shape[1]}
- Calibration origins: {split['calibration_origins']}
- Locked-test origins: {split['locked_test_origins']}
- Maximum calibration target: {split['maximum_calibration_target']}
- Minimum locked-test target: {split['minimum_locked_test_target']}
- Target overlap: {split['target_overlap_count']}
- Base incoherence mean absolute: {panel.audit['base_incoherence_mean_abs']:.6f}

## Locked-test Results

{DESIGN.markdown_table(summary.round(8))}

## Primary Non-inferiority Decision

- Comparison: LR8 - MinT Shrink Airport WAPE
- Margin: 0.0001
- Bootstrap median: {noninferiority['median']:.8f}
- 95% CI: [{noninferiority['ci_low']:.8f}, {noninferiority['ci_high']:.8f}]
- Non-inferior: **{noninferiority['noninferior']}**

## Bootstrap Comparisons

{DESIGN.markdown_table(bootstrap.loc[bootstrap['Scope'].eq('Airport')].round(8))}

## Notes

- Covariance was estimated separately for H1=1-7, H2=8-14, H3=15-21, and H4=22-28.
- Rank and grouping were fixed before locked-test evaluation.
- State forecasts use a separately trained checkpoint and scaler, not Airport aggregation or shared checkpoint transfer.
"""


def analyze(args: argparse.Namespace) -> None:
    strict_preflight(args)
    started = time.perf_counter()
    panel = build_independent_panel(args)
    calibration_mask, test_mask, split = temporal_masks(panel.sample_index)
    projections, covariance, covariance_audit = grouped_projections(
        panel, calibration_mask, args
    )
    summary, forecasts = apply_grouped(panel, test_mask, projections)
    bootstrap_forecasts = {method: forecasts[method] for method in MINT.METHOD_ORDER}
    bootstrap = MINT.moving_block_bootstrap_wape(
        panel.sample_index,
        test_mask,
        panel.actual[test_mask],
        bootstrap_forecasts,
        panel.state_count,
        repetitions=args.bootstrap_reps,
        block_length=args.bootstrap_block_origins,
        seed=args.bootstrap_seed,
    )
    lr8 = bootstrap.loc[
        bootstrap["Scope"].eq("Airport")
        & bootstrap["Method"].eq("Low-rank MinT r=8")
        & bootstrap["Reference Method"].eq("MinT Shrink")
    ].iloc[0]
    noninferiority = {
        "margin": 0.0001,
        "median": float(lr8["Delta WAPE Median"]),
        "ci_low": float(lr8["Delta WAPE CI 2.5%"]),
        "ci_high": float(lr8["Delta WAPE CI 97.5%"]),
        "noninferior": bool(float(lr8["Delta WAPE CI 97.5%"]) < 0.0001),
    }
    negative_transfer = negative_transfer_table(panel, test_mask, forecasts)
    preservation = projection_preservation(panel, test_mask, projections)
    pooled_errors = panel.actual[calibration_mask] - panel.base_forecast[calibration_mask]
    pooled_covariance = np.cov(pooled_errors, rowvar=False, ddof=1)
    eigenvalues, eigenvectors = LOW_RANK.sorted_eigendecomposition(pooled_covariance)
    loadings = LOW_RANK.top_factor_loadings(
        eigenvalues, eigenvectors, panel.node_metadata, maximum_rank=16
    )

    args.table_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.table_dir / "summary_locked_test.csv", index=False)
    covariance.to_csv(args.table_dir / "covariance_method_audit.csv", index=False)
    bootstrap.to_csv(args.table_dir / "bootstrap_wape_delta.csv", index=False)
    negative_transfer.to_csv(args.table_dir / "negative_transfer.csv", index=False)
    preservation.to_csv(args.table_dir / "projection_preservation.csv", index=False)
    loadings.to_csv(args.table_dir / "node_factor_loadings.csv", index=False)
    runtime_seconds = time.perf_counter() - started
    with (args.table_dir / "run_config.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "experiment": "independent_dlinear_low_rank_mint_confirmatory_core",
                "split": split,
                "panel": panel.audit,
                "horizon_groups": {
                    key: list(value) for key, value in DESIGN.HORIZON_GROUPS.items()
                },
                "covariance": covariance_audit,
                "bootstrap_repetitions": args.bootstrap_reps,
                "noninferiority": noninferiority,
                "runtime_seconds": runtime_seconds,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )
    (args.report_dir / "confirmatory_core_report.md").write_text(
        report(panel, split, summary, bootstrap, noninferiority), encoding="utf-8"
    )
    print(summary.to_string(index=False), flush=True)
    print(f"Non-inferiority decision: {noninferiority}", flush=True)
    print(f"Report: {args.report_dir / 'confirmatory_core_report.md'}", flush=True)


def main() -> int:
    args = parse_args()
    if args.stage in {"prepare", "all"}:
        prepare(args)
    if args.stage in {"train", "all"}:
        train(args)
    if args.stage in {"analyze", "all"}:
        analyze(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
