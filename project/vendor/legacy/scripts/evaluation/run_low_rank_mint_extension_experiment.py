#!/usr/bin/env python3
"""Run the registered low-rank MinT model and hierarchy extensions.

Two experiments are supported without changing the locked-test protocol:

* ``state_airport``: independently train supported neural models at the 27-State and
  71-Airport levels and compare MinT Shrink with diagonal-plus-low-rank MinT.
* ``full``: independently train Europe, Region, State, and Airport forecasts,
  then reconcile the 103-node hierarchy with a 103 x 71 summing matrix.

The script deliberately writes to extension-specific directories.  Existing
confirmatory DLinear artifacts can be reused for the Airport and State levels,
but upper-level forecasts are never constructed by aggregating forecasts.
Actuals are audited against, and then rebuilt from, the exact 71-Airport cohort.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORE_SCRIPT = PROJECT_ROOT / "scripts" / "evaluation" / "run_low_rank_mint_confirmatory_experiment.py"
DESIGN_SCRIPT = PROJECT_ROOT / "scripts" / "evaluation" / "run_low_rank_mint_confirmatory_design.py"
LOW_RANK_SCRIPT = PROJECT_ROOT / "scripts" / "evaluation" / "run_low_rank_reconciliation_pilot.py"
MINT_SCRIPT = PROJECT_ROOT / "scripts" / "evaluation" / "run_mint_shrink_comparison_pilot.py"
PREPROCESS_SCRIPT = PROJECT_ROOT / "scripts" / "preprocessing" / "DLinear.py"
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "forecasting" / "DLinear_test.py"
OLINEAR_BASIS_SCRIPT = PROJECT_ROOT / "scripts" / "preprocessing" / "build_olinear_basis.py"


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


DESIGN = load_module("low_rank_mint_extension_design", DESIGN_SCRIPT)
CORE = load_module("low_rank_mint_extension_core", CORE_SCRIPT)
LOW_RANK = load_module("low_rank_mint_extension_low_rank", LOW_RANK_SCRIPT)
MINT = load_module("low_rank_mint_extension_mint", MINT_SCRIPT)

DEFAULT_TRAFFIC = CORE.DEFAULT_TRAFFIC
DEFAULT_HIERARCHY_NODES = DESIGN.DEFAULT_HIERARCHY_NODES
DEFAULT_LEGACY_DLINEAR_ROOT = DESIGN.DEFAULT_DLINEAR_ROOT
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed" / "low_rank_mint_extension"
DEFAULT_TRAINING_ROOT = PROJECT_ROOT / "outputs" / "forecasting" / "low_rank_mint_extension_training"
DEFAULT_FORECAST_ROOT = PROJECT_ROOT / "outputs" / "forecasting" / "low_rank_mint_extension"
DEFAULT_BASIS_ROOT = PROJECT_ROOT / "artifacts" / "olinear_basis_low_rank_mint_extension"
DEFAULT_TABLE_ROOT = PROJECT_ROOT / "outputs" / "tables" / "low_rank_mint_extension"
DEFAULT_REPORT_ROOT = PROJECT_ROOT / "outputs" / "reports" / "low_rank_mint_extension"
DEFAULT_CORE_FORECAST_ROOT = DESIGN.DEFAULT_FORECAST_ROOT

LEVELS_BY_HIERARCHY = {
    "state_airport": ("state", "airport"),
    "full": ("europe", "region", "state", "airport"),
}
ALL_MODELS = ("dlinear", "timemixer", "olinear")
SUPPORTED_MODELS = (
    "linear",
    "nlinear",
    "dlinear",
    "timemixer",
    "timemixerpp",
    "olinear",
)
RANK_GRID = tuple(int(rank) for rank in DESIGN.CALIBRATION_RANK_GRID)
RIDGE_CONDITION_TARGETS = tuple(float(value) for value in DESIGN.RIDGE_CONDITION_TARGETS)
HISTORICAL_SHRINK_GAIN = 0.001169
PRIMARY_NONINFERIORITY_MARGIN = 0.0002
SENSITIVITY_NONINFERIORITY_MARGINS = (0.0001, 0.0005)
BOOTSTRAP_CONFIDENCE_LEVELS = (0.95, 0.99)
BOOTSTRAP_BLOCK_SENSITIVITY = (8, 13)
LOW_RANK_METHODS = tuple(f"Low-rank MinT r={rank}" for rank in RANK_GRID)
CONDITION_MATCHED_RIDGE_METHODS = tuple(
    f"Condition-matched Ridge kappa={target:.0e}"
    for target in RIDGE_CONDITION_TARGETS
)
EXTENSION_METHOD_ORDER = (
    "Base Forecast",
    "Diagonal WLS",
    "MinT Shrink",
    *LOW_RANK_METHODS,
)
POOL_GROUP_METHOD_ORDER = (
    "Base Forecast",
    "MinT Shrink",
    "Low-rank MinT r=8",
    "Low-rank MinT r=16",
)
PRIMARY_LEVEL = "airport"

TEMPORAL_WINDOW_SPECS = (
    ("initial", "2023-01-01", "2023-06-30", "2023-07-01", "2023-12-31"),
    ("middle", "2023-07-01", "2023-12-31", "2024-01-01", "2024-06-30"),
    ("recent", "2024-01-01", "2024-06-30", "2024-07-01", "2024-12-31"),
    ("full", "2023-01-01", "2024-12-31", "2025-01-01", "2026-03-31"),
)


@dataclass(frozen=True)
class ExtensionPanel:
    sample_index: pd.DataFrame
    node_metadata: pd.DataFrame
    summing_matrix: np.ndarray
    actual: np.ndarray
    base_forecast: np.ndarray
    level_slices: dict[str, slice]
    level_nodes: dict[str, list[str]]
    audit: dict[str, Any]

    @property
    def airport_slice(self) -> slice:
        return self.level_slices[PRIMARY_LEVEL]

    @property
    def airport_count(self) -> int:
        return len(self.level_nodes[PRIMARY_LEVEL])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TimeMixer/OLinear and 103-node low-rank MinT extensions."
    )
    parser.add_argument("--stage", choices=("prepare", "train", "analyze", "all"), default="all")
    parser.add_argument(
        "--preset",
        choices=("full_all_models",),
        help=(
            "Run the integrated 103-node DLinear + TimeMixer + OLinear design; "
            "overrides --models and --hierarchy."
        ),
    )
    parser.add_argument("--models", nargs="+", choices=SUPPORTED_MODELS, default=["timemixer", "olinear"])
    parser.add_argument("--hierarchy", choices=tuple(LEVELS_BY_HIERARCHY), default="state_airport")
    parser.add_argument("--device", default="cuda", help="cuda, cpu, auto, or a torch device")
    parser.add_argument("--traffic", type=Path, default=DEFAULT_TRAFFIC)
    parser.add_argument("--hierarchy-nodes", type=Path, default=DEFAULT_HIERARCHY_NODES)
    parser.add_argument("--legacy-dlinear-root", type=Path, default=DEFAULT_LEGACY_DLINEAR_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--forecast-root", type=Path, default=DEFAULT_FORECAST_ROOT)
    parser.add_argument("--olinear-basis-root", type=Path, default=DEFAULT_BASIS_ROOT)
    parser.add_argument("--table-root", type=Path, default=DEFAULT_TABLE_ROOT)
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--core-forecast-root", type=Path, default=DEFAULT_CORE_FORECAST_ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DESIGN.SEEDS))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--bootstrap-block-origins", type=int, default=4)
    parser.add_argument(
        "--bootstrap-block-sensitivity",
        nargs="+",
        type=int,
        default=list(BOOTSTRAP_BLOCK_SENSITIVITY),
    )
    parser.add_argument(
        "--bootstrap-confidence-levels",
        nargs="+",
        type=float,
        default=list(BOOTSTRAP_CONFIDENCE_LEVELS),
    )
    parser.add_argument("--bootstrap-seed", type=int, default=20260817)
    parser.add_argument(
        "--noninferiority-margin",
        type=float,
        default=PRIMARY_NONINFERIORITY_MARGIN,
        help="Primary non-inferiority margin; default preserves about 80%% of the historical Shrink gain.",
    )
    parser.add_argument(
        "--noninferiority-sensitivity-margins",
        nargs="+",
        type=float,
        default=list(SENSITIVITY_NONINFERIORITY_MARGINS),
    )
    parser.add_argument("--benchmark-repeats", type=int, default=5)
    parser.add_argument("--target-condition-number", type=float, default=1e10)
    parser.add_argument(
        "--additional-experiments",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Run the full rank curve, condition-matched ridge, 98-node contrast, "
            "pooled/grouped covariance, per-seed, and repeated-window analyses."
        ),
    )
    parser.add_argument("--reuse-dlinear-core", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.preset == "full_all_models":
        args.models = list(ALL_MODELS)
        args.hierarchy = "full"
    if args.noninferiority_margin <= 0 or any(
        margin <= 0 for margin in args.noninferiority_sensitivity_margins
    ):
        parser.error("non-inferiority margins must be positive")
    if any(
        level <= 0 or level >= 1 for level in args.bootstrap_confidence_levels
    ):
        parser.error("bootstrap confidence levels must lie in (0, 1)")
    if any(
        block < 1
        for block in [
            args.bootstrap_block_origins,
            *args.bootstrap_block_sensitivity,
        ]
    ):
        parser.error("bootstrap block lengths must be positive")
    return args


def run_command(command: list[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def require_cuda(device: str) -> None:
    if not str(device).startswith("cuda"):
        return
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is false. "
            "Under WSL, run from a terminal where /dev/dxg is visible."
        )
    print(f"CUDA ready: {torch.cuda.get_device_name(0)}; torch CUDA {torch.version.cuda}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hierarchy_levels(hierarchy: str) -> tuple[str, ...]:
    return LEVELS_BY_HIERARCHY[hierarchy]


def cohort_mapping(args: argparse.Namespace) -> tuple[list[str], pd.DataFrame]:
    channels, _ = DESIGN.load_legacy_channels(args.legacy_dlinear_root)
    nodes = pd.read_csv(args.hierarchy_nodes)
    mapping = (
        nodes.loc[
            nodes["level"].eq("airport") & nodes["APT_ICAO"].isin(channels),
            ["APT_ICAO", "country_standard", "ecac4_region"],
        ]
        .drop_duplicates("APT_ICAO")
        .rename(columns={"APT_ICAO": "airport", "country_standard": "state", "ecac4_region": "region"})
    )
    if len(mapping) != len(channels):
        raise ValueError("The hierarchy does not cover every registered Airport.")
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
        raise ValueError("Airport source contains missing or duplicate observations.")
    expected_rows = len(pd.date_range("2016-01-01", "2026-03-31")) * len(channels)
    if len(raw) != expected_rows:
        raise ValueError(f"Expected {expected_rows:,} complete Airport rows, found {len(raw):,}.")
    raw = raw.merge(mapping, left_on="APT_ICAO", right_on="airport", validate="many_to_one")

    source_dir = args.processed_root / args.hierarchy / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    frames = {
        "airport": raw[["FLT_DATE", "APT_ICAO", "FLT_TOT_1"]].rename(
            columns={"FLT_DATE": "date", "APT_ICAO": "node_id", "FLT_TOT_1": "value"}
        ),
        "state": raw.groupby(["FLT_DATE", "state"], as_index=False)["FLT_TOT_1"].sum().rename(
            columns={"FLT_DATE": "date", "state": "node_id", "FLT_TOT_1": "value"}
        ),
        "region": raw.groupby(["FLT_DATE", "region"], as_index=False)["FLT_TOT_1"].sum().rename(
            columns={"FLT_DATE": "date", "region": "node_id", "FLT_TOT_1": "value"}
        ),
        "europe": raw.groupby("FLT_DATE", as_index=False)["FLT_TOT_1"].sum().assign(node_id="Europe").rename(
            columns={"FLT_DATE": "date", "FLT_TOT_1": "value"}
        )[["date", "node_id", "value"]],
    }
    paths: dict[str, Path] = {}
    for level in hierarchy_levels(args.hierarchy):
        path = source_dir / f"{level}_daily_long.csv"
        frames[level].to_csv(path, index=False)
        paths[level] = path
        print(f"Prepared {level}: nodes={frames[level]['node_id'].nunique()} path={path}")
    return paths


def preprocess_levels(args: argparse.Namespace, sources: dict[str, Path]) -> None:
    for level, source in sources.items():
        output = args.processed_root / args.hierarchy / level
        run_command(
            [
                sys.executable,
                str(PREPROCESS_SCRIPT),
                "--input", str(source),
                "--output-dir", str(output),
                "--date-column", "date",
                "--channel-column", "node_id",
                "--value-column", "value",
                "--seq-len", "364",
                "--label-len", "182",
                "--pred-len", "28",
                "--train-start", "2016-01-01",
                "--train-end", "2021-12-31",
                "--validation-end", "2022-12-31",
                "--test-end", "2026-03-31",
            ]
        )


def build_olinear_bases(args: argparse.Namespace) -> None:
    if "olinear" not in args.models:
        return
    for level in hierarchy_levels(args.hierarchy):
        run_command(
            [
                sys.executable,
                str(OLINEAR_BASIS_SCRIPT),
                "--data-dir", str(args.processed_root / args.hierarchy / level / "L364_T28"),
                "--output-dir", str(args.olinear_basis_root / args.hierarchy / level),
            ]
        )


def prepare(args: argparse.Namespace) -> None:
    sources = build_level_sources(args)
    preprocess_levels(args, sources)
    build_olinear_bases(args)


def reusable_core_level(args: argparse.Namespace, model: str, level: str) -> bool:
    if not (args.reuse_dlinear_core and model == "dlinear" and level in {"airport", "state"}):
        return False
    return all(
        (args.core_forecast_root / model / level / f"seed_{seed}" / "oos_predictions.csv").is_file()
        for seed in args.seeds
    )


def train_model_levels(args: argparse.Namespace) -> None:
    require_cuda(args.device)
    for model in args.models:
        for level in hierarchy_levels(args.hierarchy):
            if reusable_core_level(args, model, level):
                print(f"Reusing registered DLinear core artifacts: level={level}")
                continue
            command = [
                sys.executable,
                str(TRAIN_SCRIPT),
                "--data-dir", str(args.processed_root / args.hierarchy / level / "L364_T28"),
                "--output-dir", str(args.training_root / args.hierarchy / model / level),
                "--models", model,
                "--epochs", str(args.epochs),
                "--patience", str(args.patience),
                "--batch-size", str(args.batch_size),
                "--eval-stride", "7",
                "--seeds", *[str(seed) for seed in args.seeds],
                "--device", args.device,
                "--no-plots",
            ]
            if model == "olinear":
                command.extend(
                    ["--olinear-basis-dir", str(args.olinear_basis_root / args.hierarchy / level)]
                )
            if args.amp:
                command.append("--amp")
            if args.resume:
                command.append("--resume")
            run_command(command)


def expected_origins() -> pd.DatetimeIndex:
    return DESIGN.purged_weekly_origins(
        DESIGN.PERIODS["covariance_calibration_targets"]
    ).append(DESIGN.purged_weekly_origins(DESIGN.PERIODS["locked_test_targets"]))


def copy_core_artifact(args: argparse.Namespace, model: str, level: str, seed: int) -> None:
    source = args.core_forecast_root / model / level / f"seed_{seed}"
    destination = args.forecast_root / args.hierarchy / model / level / f"seed_{seed}"
    destination.mkdir(parents=True, exist_ok=True)
    for filename in ("oos_predictions.csv", "best_model.pt", "scaler_statistics.csv", "run_config.json"):
        path = source / filename
        if not path.is_file():
            raise FileNotFoundError(f"Reusable core artifact missing: {path}")
        shutil.copy2(path, destination / filename)


def normalize_artifacts(args: argparse.Namespace) -> None:
    origins = expected_origins()
    periods = {name: asdict(period) for name, period in DESIGN.PERIODS.items()}
    for model in args.models:
        for level in hierarchy_levels(args.hierarchy):
            for seed in args.seeds:
                if reusable_core_level(args, model, level):
                    copy_core_artifact(args, model, level, seed)
                    continue
                source = args.training_root / args.hierarchy / model / level / model / f"seed_{seed}"
                destination = args.forecast_root / args.hierarchy / model / level / f"seed_{seed}"
                scaler = args.processed_root / args.hierarchy / level / "L364_T28" / "scaler_statistics.csv"
                required = {
                    "predictions": source / "test_predictions.csv",
                    "config": source / "run_config.json",
                    "checkpoint": source / "best_model.pt",
                    "scaler": scaler,
                }
                for path in required.values():
                    if not path.is_file():
                        raise FileNotFoundError(f"Required training artifact missing: {path}")
                destination.mkdir(parents=True, exist_ok=True)
                predictions = pd.read_csv(
                    required["predictions"], parse_dates=["origin_date", "target_date"]
                ).rename(columns={"airport": "node_id"})
                predictions = predictions.loc[predictions["origin_date"].isin(origins)].copy()
                predictions["model"] = model
                predictions["seed"] = seed
                predictions["hierarchy_level"] = level
                predictions = predictions[list(DESIGN.FORECAST_COLUMNS)].sort_values(
                    ["origin_date", "lead", "node_id"]
                )
                predictions.to_csv(destination / "oos_predictions.csv", index=False)
                shutil.copy2(required["checkpoint"], destination / "best_model.pt")
                shutil.copy2(scaler, destination / "scaler_statistics.csv")
                with required["config"].open(encoding="utf-8") as file:
                    config = json.load(file)
                config.update(
                    {
                        "seed": seed,
                        "periods": periods,
                        "forecast_protocol": {
                            "input_length": 364,
                            "horizon": 28,
                            "origin_stride_days": 7,
                            "origin_weekday": str(origins[0].day_name()),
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


def validate_artifact_file(
    path: Path, *, model: str, level: str, seed: int, expected_node_count: int
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    frame = pd.read_csv(path, parse_dates=["origin_date", "target_date"])
    missing = sorted(set(DESIGN.FORECAST_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"{path} missing forecast columns: {missing}")
    if not frame["model"].astype(str).str.casefold().eq(model).all():
        errors.append("model mismatch")
    if not frame["hierarchy_level"].astype(str).str.casefold().eq(level).all():
        errors.append("hierarchy level mismatch")
    if not pd.to_numeric(frame["seed"], errors="coerce").eq(seed).all():
        errors.append("seed mismatch")
    nodes = sorted(frame["node_id"].astype(str).unique())
    if len(nodes) != expected_node_count:
        errors.append(f"expected {expected_node_count} nodes, found {len(nodes)}")
    observed_origins = pd.DatetimeIndex(frame["origin_date"].unique()).sort_values()
    if not observed_origins.equals(expected_origins()):
        errors.append("origin calendar mismatch")
    implied = frame["origin_date"] + pd.to_timedelta(frame["lead"].astype(int) - 1, unit="D")
    if not implied.equals(frame["target_date"]):
        errors.append("target date does not equal origin + lead - 1")
    key = ["origin_date", "target_date", "lead", "node_id"]
    if frame.duplicated(key).any() or frame[list(DESIGN.FORECAST_COLUMNS)].isna().any().any():
        errors.append("duplicate keys or missing required values")
    return errors, nodes


def expected_level_counts(args: argparse.Namespace) -> dict[str, int]:
    airports, mapping = cohort_mapping(args)
    return {
        "europe": 1,
        "region": mapping["region"].nunique(),
        "state": mapping["state"].nunique(),
        "airport": len(airports),
    }


def strict_preflight(args: argparse.Namespace, model: str) -> dict[str, Any]:
    counts = expected_level_counts(args)
    errors: list[str] = []
    node_sets: dict[str, list[str]] = {}
    checkpoint_paths: list[Path] = []
    scaler_hashes: dict[str, set[str]] = {
        level: set() for level in hierarchy_levels(args.hierarchy)
    }
    for level in hierarchy_levels(args.hierarchy):
        reference_nodes: list[str] | None = None
        for seed in args.seeds:
            run_dir = args.forecast_root / args.hierarchy / model / level / f"seed_{seed}"
            required = [run_dir / name for name in ("oos_predictions.csv", "run_config.json", "best_model.pt", "scaler_statistics.csv")]
            missing = [str(path) for path in required if not path.is_file()]
            if missing:
                errors.append(f"missing artifacts: {missing}")
                continue
            file_errors, nodes = validate_artifact_file(
                required[0], model=model, level=level, seed=seed, expected_node_count=counts[level]
            )
            errors.extend(f"{run_dir}: {error}" for error in file_errors)
            if reference_nodes is None:
                reference_nodes = nodes
            elif nodes != reference_nodes:
                errors.append(f"{level}: nodes differ across seeds")
            config = json.loads(required[1].read_text(encoding="utf-8"))
            provenance = config.get("provenance", {})
            if not provenance.get("independently_trained") or provenance.get("training_level") != level:
                errors.append(f"{run_dir}: independent level provenance missing")
            checkpoint_paths.append(required[2].resolve())
            scaler_hashes[level].add(sha256_file(required[3]))
        node_sets[level] = reference_nodes or []
    if len(set(checkpoint_paths)) != len(checkpoint_paths):
        errors.append("checkpoint path reused across level/seed runs")
    for level, hashes in scaler_hashes.items():
        if len(hashes) != 1:
            errors.append(f"{level}: scaler differs across seeds")
    level_scaler_hashes = [next(iter(hashes)) for hashes in scaler_hashes.values() if hashes]
    if len(level_scaler_hashes) == len(scaler_hashes) and len(set(level_scaler_hashes)) != len(level_scaler_hashes):
        errors.append("scaler content is reused across hierarchy levels")
    if errors:
        raise ValueError("Extension preflight failed:\n- " + "\n- ".join(errors))
    result = {
        "model": model,
        "hierarchy": args.hierarchy,
        "levels": list(hierarchy_levels(args.hierarchy)),
        "node_counts": {level: len(nodes) for level, nodes in node_sets.items()},
        "seeds": args.seeds,
        "strict_target_separation": DESIGN.validate_period_design()["strict_target_separation"],
        "artifact_blockers": 0,
    }
    print(f"Preflight READY: {model} {args.hierarchy} {result['node_counts']}")
    return result


def train(args: argparse.Namespace) -> None:
    train_model_levels(args)
    normalize_artifacts(args)
    for model in args.models:
        strict_preflight(args, model)


def load_ensemble_level(
    args: argparse.Namespace,
    model: str,
    level: str,
    seeds: tuple[int, ...] | list[int] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    key = ["origin_date", "target_date", "lead", "node_id"]
    frames: list[pd.DataFrame] = []
    selected_seeds = list(args.seeds if seeds is None else seeds)
    if not selected_seeds:
        raise ValueError("At least one seed is required to build a forecast panel.")
    for seed in selected_seeds:
        path = args.forecast_root / args.hierarchy / model / level / f"seed_{seed}" / "oos_predictions.csv"
        frame = pd.read_csv(path, parse_dates=["origin_date", "target_date"])
        if frame.duplicated(key).any():
            raise ValueError(f"Duplicate forecast keys: {path}")
        frames.append(frame[key + ["actual", "forecast"]].assign(seed=seed))
    reference = frames[0][key + ["actual"]].sort_values(key).reset_index(drop=True)
    for frame in frames[1:]:
        candidate = frame[key + ["actual"]].sort_values(key).reset_index(drop=True)
        if not reference[key].equals(candidate[key]):
            raise ValueError(f"{model}/{level} forecast keys differ across seeds.")
        if not np.allclose(reference["actual"], candidate["actual"], rtol=1e-9, atol=1e-3):
            raise ValueError(f"{model}/{level} actual values differ across seeds.")
    ensemble = (
        pd.concat(frames, ignore_index=True)
        .groupby(key, as_index=False)
        .agg(actual=("actual", "first"), forecast=("forecast", "mean"))
        .sort_values(key)
    )
    return ensemble, sorted(ensemble["node_id"].astype(str).unique())


def build_summing_matrix(mapping: pd.DataFrame, hierarchy: str) -> tuple[np.ndarray, dict[str, list[str]], dict[str, np.ndarray]]:
    required = {"airport", "state", "region"}
    missing = sorted(required - set(mapping.columns))
    if missing:
        raise ValueError(f"Mapping missing columns: {missing}")
    if mapping["airport"].duplicated().any():
        raise ValueError("Each Airport must have one mapping row.")
    airports = sorted(mapping["airport"].astype(str).unique())
    states = sorted(mapping["state"].astype(str).unique())
    regions = sorted(mapping["region"].astype(str).unique())
    airport_pos = {value: index for index, value in enumerate(airports)}
    state_pos = {value: index for index, value in enumerate(states)}
    region_pos = {value: index for index, value in enumerate(regions)}
    state_membership = np.zeros((len(states), len(airports)), dtype=float)
    region_membership = np.zeros((len(regions), len(airports)), dtype=float)
    for row in mapping.itertuples(index=False):
        column = airport_pos[str(row.airport)]
        state_membership[state_pos[str(row.state)], column] = 1.0
        region_membership[region_pos[str(row.region)], column] = 1.0
    if not np.allclose(state_membership.sum(axis=0), 1.0) or not np.allclose(region_membership.sum(axis=0), 1.0):
        raise ValueError("Every Airport must belong to one State and one Region.")
    identity = np.eye(len(airports), dtype=float)
    if hierarchy == "state_airport":
        levels = {"state": states, "airport": airports}
        summing = np.vstack([state_membership, identity])
    elif hierarchy == "full":
        levels = {"europe": ["Europe"], "region": regions, "state": states, "airport": airports}
        summing = np.vstack([np.ones((1, len(airports))), region_membership, state_membership, identity])
    else:  # pragma: no cover - argparse guards this
        raise ValueError(f"Unknown hierarchy: {hierarchy}")
    memberships = {"state": state_membership, "region": region_membership}
    return summing, levels, memberships


def matrix_from_long(frame: pd.DataFrame, sample_index: pd.DataFrame, nodes: list[str], value: str) -> np.ndarray:
    index_columns = ["origin_date", "target_date", "lead"]
    pivot = frame.pivot(index=index_columns, columns="node_id", values=value)
    pivot = pivot.reindex(index=pd.MultiIndex.from_frame(sample_index[index_columns]), columns=nodes)
    if pivot.isna().any().any():
        raise ValueError(f"Incomplete {value} matrix for nodes={nodes[:3]}...")
    return pivot.to_numpy(dtype=float)


def level_slices(level_nodes: dict[str, list[str]]) -> dict[str, slice]:
    result: dict[str, slice] = {}
    start = 0
    for level, nodes in level_nodes.items():
        result[level] = slice(start, start + len(nodes))
        start += len(nodes)
    return result


def build_panel(
    args: argparse.Namespace,
    model: str,
    seeds: tuple[int, ...] | list[int] | None = None,
) -> ExtensionPanel:
    _, mapping = cohort_mapping(args)
    summing, expected_nodes, _ = build_summing_matrix(mapping, args.hierarchy)
    frames: dict[str, pd.DataFrame] = {}
    level_nodes_found: dict[str, list[str]] = {}
    for level in hierarchy_levels(args.hierarchy):
        frames[level], level_nodes_found[level] = load_ensemble_level(
            args, model, level, seeds
        )
        if level_nodes_found[level] != expected_nodes[level]:
            raise ValueError(f"{model}/{level} forecast nodes do not match hierarchy order.")
    sample_index = (
        frames["airport"][["origin_date", "target_date", "lead"]]
        .drop_duplicates()
        .sort_values(["origin_date", "lead"])
        .reset_index(drop=True)
    )
    for level, frame in frames.items():
        candidate = frame[["origin_date", "target_date", "lead"]].drop_duplicates().sort_values(
            ["origin_date", "lead"]
        ).reset_index(drop=True)
        if not sample_index.equals(candidate):
            raise ValueError(f"{model}/{level} OOS sample index differs from Airport.")
    airport_actual = matrix_from_long(frames["airport"], sample_index, expected_nodes["airport"], "actual")
    slices = level_slices(expected_nodes)
    exact_actual = airport_actual @ summing.T
    base_parts: list[np.ndarray] = []
    actual_audits: dict[str, Any] = {}
    for level in hierarchy_levels(args.hierarchy):
        saved_actual = matrix_from_long(frames[level], sample_index, expected_nodes[level], "actual")
        expected_actual = exact_actual[:, slices[level]]
        audit = CORE.validate_actual_hierarchy(
            saved_actual, expected_actual, absolute_tolerance=1e-2, relative_tolerance=1e-6
        )
        actual_audits[level] = audit
        base_parts.append(matrix_from_long(frames[level], sample_index, expected_nodes[level], "forecast"))
    base = np.hstack(base_parts)
    coherent_from_bottom = base[:, slices["airport"]] @ summing.T
    upper_stop = slices["airport"].start
    incoherence = base[:, :upper_stop] - coherent_from_bottom[:, :upper_stop]
    if np.allclose(incoherence, 0.0, rtol=1e-8, atol=1e-6):
        raise ValueError("Independent base forecasts are already coherent.")
    metadata_rows: list[dict[str, Any]] = []
    mapping_by_airport = mapping.set_index("airport")
    for level, nodes in expected_nodes.items():
        for node in nodes:
            row = {"node_id": f"{level.upper()}::{node}", "node_type": level.title(), "state": pd.NA, "airport": pd.NA, "region": pd.NA}
            if level == "airport":
                row.update({"airport": node, "state": mapping_by_airport.loc[node, "state"], "region": mapping_by_airport.loc[node, "region"]})
            elif level == "state":
                row["state"] = node
            elif level == "region":
                row["region"] = node
            metadata_rows.append(row)
    node_metadata = pd.DataFrame(metadata_rows)
    node_metadata.insert(0, "node_position", np.arange(len(node_metadata)))
    expected_shape = (98, 71) if args.hierarchy == "state_airport" else (103, 71)
    if summing.shape != expected_shape:
        raise ValueError(f"Expected summing matrix {expected_shape}, found {summing.shape}.")
    return ExtensionPanel(
        sample_index=sample_index,
        node_metadata=node_metadata,
        summing_matrix=summing,
        actual=exact_actual,
        base_forecast=base,
        level_slices=slices,
        level_nodes=expected_nodes,
        audit={
            "model": model,
            "hierarchy": args.hierarchy,
            "seeds": list(args.seeds if seeds is None else seeds),
            "summing_matrix_shape": list(summing.shape),
            "actual_level_audits": actual_audits,
            "evaluation_actual_hierarchy_max_abs_error": 0.0,
            "base_incoherence_mean_abs": float(np.mean(np.abs(incoherence))),
            "base_incoherence_max_abs": float(np.max(np.abs(incoherence))),
        },
    )


def subset_panel(panel: ExtensionPanel, hierarchy: str) -> ExtensionPanel:
    """Select an exact sub-hierarchy without retraining or aggregating forecasts."""
    levels = hierarchy_levels(hierarchy)
    if any(level not in panel.level_slices for level in levels):
        raise ValueError(f"Panel does not contain the {hierarchy} hierarchy levels.")
    positions = np.concatenate(
        [
            np.arange(panel.level_slices[level].start, panel.level_slices[level].stop)
            for level in levels
        ]
    )
    selected_nodes = {level: panel.level_nodes[level] for level in levels}
    selected_summing = panel.summing_matrix[positions]
    expected_shape = (98, 71) if hierarchy == "state_airport" else (103, 71)
    if selected_summing.shape != expected_shape:
        raise ValueError(
            f"Expected {hierarchy} summing matrix {expected_shape}, found {selected_summing.shape}."
        )
    metadata = panel.node_metadata.iloc[positions].copy().reset_index(drop=True)
    metadata["node_position"] = np.arange(len(metadata))
    audit = {
        **panel.audit,
        "hierarchy": hierarchy,
        "summing_matrix_shape": list(selected_summing.shape),
        "derived_from_saved_full_hierarchy_forecasts": True,
        "selected_levels": list(levels),
    }
    return ExtensionPanel(
        sample_index=panel.sample_index.copy(),
        node_metadata=metadata,
        summing_matrix=selected_summing,
        actual=panel.actual[:, positions],
        base_forecast=panel.base_forecast[:, positions],
        level_slices=level_slices(selected_nodes),
        level_nodes=selected_nodes,
        audit=audit,
    )


def grouped_projections(
    panel: ExtensionPanel,
    calibration_mask: np.ndarray,
    args: argparse.Namespace,
    *,
    ranks: tuple[int, ...] = RANK_GRID,
    ridge_condition_targets: tuple[float, ...] = (),
) -> tuple[dict[str, dict[str, np.ndarray | None]], pd.DataFrame, dict[str, Any]]:
    projections: dict[str, dict[str, np.ndarray | None]] = {}
    covariance_rows: list[pd.DataFrame] = []
    audits: dict[str, Any] = {}
    for group, (lead_start, lead_end) in DESIGN.HORIZON_GROUPS.items():
        selected = calibration_mask & panel.sample_index["lead"].between(lead_start, lead_end).to_numpy()
        errors = panel.actual[selected] - panel.base_forecast[selected]
        built, covariance, audit = MINT.build_methods(
            errors,
            panel.summing_matrix,
            args.target_condition_number,
            args.benchmark_repeats,
            low_rank_ranks=ranks,
            ridge_condition_targets=ridge_condition_targets,
        )
        retained_methods = (
            "Base Forecast",
            "Diagonal WLS",
            "MinT Shrink",
            *(f"Low-rank MinT r={rank}" for rank in ranks),
            *(f"Condition-matched Ridge kappa={target:.0e}" for target in ridge_condition_targets),
        )
        projections[group] = {method: built[method] for method in retained_methods}
        covariance = covariance.loc[covariance["Method"].isin(retained_methods[1:])].copy()
        covariance.insert(0, "Horizon Group", group)
        covariance_rows.append(covariance)
        audits[group] = audit
    return projections, pd.concat(covariance_rows, ignore_index=True), audits


def pooled_projections(
    panel: ExtensionPanel,
    calibration_mask: np.ndarray,
    args: argparse.Namespace,
    *,
    ranks: tuple[int, ...] = (8, 16),
) -> tuple[dict[str, dict[str, np.ndarray | None]], pd.DataFrame, dict[str, Any]]:
    errors = panel.actual[calibration_mask] - panel.base_forecast[calibration_mask]
    built, covariance, audit = MINT.build_methods(
        errors,
        panel.summing_matrix,
        args.target_condition_number,
        args.benchmark_repeats,
        low_rank_ranks=ranks,
    )
    retained_methods = (
        "Base Forecast",
        "MinT Shrink",
        *(f"Low-rank MinT r={rank}" for rank in ranks),
    )
    shared = {method: built[method] for method in retained_methods}
    projections = {group: shared for group in DESIGN.HORIZON_GROUPS}
    covariance = covariance.loc[covariance["Method"].isin(retained_methods[1:])].copy()
    covariance.insert(0, "Horizon Group", "Pooled H1-H4")
    return projections, covariance, {"pooled": audit}


def metric_values(actual: np.ndarray, forecast: np.ndarray) -> dict[str, float]:
    error = forecast - actual
    denominator = float(np.abs(actual).sum())
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(np.square(error)))),
        "WAPE": float(np.abs(error).sum() / denominator) if denominator > 0 else float("nan"),
    }


def evaluate_forecast(panel: ExtensionPanel, actual: np.ndarray, forecast: np.ndarray) -> dict[str, float]:
    result: dict[str, float] = {}
    for level, selected in panel.level_slices.items():
        for metric, value in metric_values(actual[:, selected], forecast[:, selected]).items():
            result[f"{level.title()} {metric}"] = value
    for metric, value in metric_values(actual, forecast).items():
        result[f"Overall {metric}"] = value
    bottom = forecast[:, panel.airport_slice]
    coherence = forecast - bottom @ panel.summing_matrix.T
    result["Max Coherence Error"] = float(np.max(np.abs(coherence)))
    result["Mean Coherence Error"] = float(np.mean(np.abs(coherence)))
    return result


def apply_grouped(
    panel: ExtensionPanel,
    test_mask: np.ndarray,
    projections: dict[str, dict[str, np.ndarray | None]],
    method_order: tuple[str, ...] = EXTENSION_METHOD_ORDER,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    test_index = panel.sample_index.loc[test_mask].reset_index(drop=True)
    actual = panel.actual[test_mask]
    base = panel.base_forecast[test_mask]
    forecasts = {method: base.copy() for method in method_order}
    for group, (lead_start, lead_end) in DESIGN.HORIZON_GROUPS.items():
        rows = test_index["lead"].between(lead_start, lead_end).to_numpy()
        for method in method_order[1:]:
            projection = np.asarray(projections[group][method])
            forecasts[method][rows] = base[rows] @ projection.T
    records = [
        {"Method": method, **evaluate_forecast(panel, actual, forecast)}
        for method, forecast in forecasts.items()
    ]
    summary = pd.DataFrame(records)
    base_wape = float(summary.loc[summary["Method"].eq("Base Forecast"), "Airport WAPE"].iloc[0])
    shrink_wape = float(summary.loc[summary["Method"].eq("MinT Shrink"), "Airport WAPE"].iloc[0])
    summary["Delta Airport WAPE vs Base"] = summary["Airport WAPE"] - base_wape
    summary["Delta Airport WAPE vs Shrink"] = summary["Airport WAPE"] - shrink_wape
    return summary, forecasts


def bootstrap_ci_columns(confidence_level: float) -> tuple[str, str]:
    tail = (1.0 - confidence_level) / 2.0
    lower_label = f"{round(100.0 * tail, 10):g}%"
    upper_label = f"{round(100.0 * (1.0 - tail), 10):g}%"
    return f"Delta WAPE CI {lower_label}", f"Delta WAPE CI {upper_label}"


def moving_block_bootstrap_wape(
    panel: ExtensionPanel,
    test_mask: np.ndarray,
    forecasts: dict[str, np.ndarray],
    *,
    repetitions: int,
    block_length: int,
    seed: int,
    confidence_levels: tuple[float, ...] | list[float] = BOOTSTRAP_CONFIDENCE_LEVELS,
) -> pd.DataFrame:
    if repetitions < 1 or block_length < 1:
        raise ValueError("Bootstrap repetitions and block length must be positive.")
    levels = tuple(dict.fromkeys(float(level) for level in confidence_levels))
    if not levels or any(level <= 0 or level >= 1 for level in levels):
        raise ValueError("Bootstrap confidence levels must lie in (0, 1).")
    selected_index = panel.sample_index.loc[test_mask].reset_index(drop=True)
    actual = panel.actual[test_mask]
    origins = pd.DatetimeIndex(selected_index["origin_date"].drop_duplicates().sort_values())
    origin_codes = pd.Categorical(selected_index["origin_date"], categories=origins, ordered=True).codes
    if len(origins) < block_length:
        raise ValueError("Bootstrap block exceeds evaluation origin count.")
    rng = np.random.default_rng(seed)
    blocks_needed = math.ceil(len(origins) / block_length)
    sampled = np.empty((repetitions, len(origins)), dtype=int)
    for repetition in range(repetitions):
        starts = rng.choice(np.arange(len(origins)), size=blocks_needed, replace=True)
        sampled[repetition] = np.concatenate(
            [np.arange(start, start + block_length) % len(origins) for start in starts]
        )[: len(origins)]
    scopes = {level.title(): np.arange(selected.start, selected.stop) for level, selected in panel.level_slices.items()}
    scopes["Overall"] = np.arange(actual.shape[1])
    methods = tuple(forecasts)
    comparisons = [(method, "Base Forecast") for method in methods[1:]]
    if "MinT Shrink" in forecasts:
        comparisons.extend(
            (method, "MinT Shrink")
            for method in methods
            if method.startswith("Low-rank MinT")
        )
    rows: list[dict[str, Any]] = []
    for scope, columns in scopes.items():
        denominator = np.bincount(
            origin_codes, weights=np.abs(actual[:, columns]).sum(axis=1), minlength=len(origins)
        )
        numerators = {
            method: np.bincount(
                origin_codes,
                weights=np.abs(forecast[:, columns] - actual[:, columns]).sum(axis=1),
                minlength=len(origins),
            )
            for method, forecast in forecasts.items()
        }
        sampled_denominator = denominator[sampled].sum(axis=1)
        for method, reference in comparisons:
            method_wape = numerators[method][sampled].sum(axis=1) / sampled_denominator
            reference_wape = numerators[reference][sampled].sum(axis=1) / sampled_denominator
            delta = method_wape - reference_wape
            record: dict[str, Any] = {
                "Scope": scope,
                "Method": method,
                "Reference Method": reference,
                "Bootstrap Type": "paired circular moving-block",
                "Bootstrap Repetitions": repetitions,
                "Block Length Origins": block_length,
                "Bootstrap Seed": seed,
                "Delta WAPE Median": float(np.median(delta)),
                "Probability Delta Below Zero": float(np.mean(delta < 0.0)),
            }
            for confidence_level in levels:
                tail = (1.0 - confidence_level) / 2.0
                lower_column, upper_column = bootstrap_ci_columns(confidence_level)
                record[lower_column] = float(np.quantile(delta, tail))
                record[upper_column] = float(np.quantile(delta, 1.0 - tail))
            rows.append(record)
    return pd.DataFrame(rows)


def noninferiority_interpretation(lower: float, upper: float, margin: float) -> str:
    if upper < 0.0:
        return "Superior to Shrink"
    if upper < margin:
        if lower < 0.0:
            return "Non-inferior; superiority uncertain"
        return "Non-inferior with an accepted small loss"
    if lower > margin:
        return "Clearly inferior beyond the margin"
    return "Non-inferiority not established; interval is inconclusive"


def build_noninferiority_sensitivity(
    bootstrap: pd.DataFrame,
    args: argparse.Namespace,
    *,
    adaptive_margin: float | None = None,
) -> pd.DataFrame:
    selected = bootstrap.loc[
        bootstrap["Scope"].eq("Airport")
        & bootstrap["Reference Method"].eq("MinT Shrink")
        & bootstrap["Method"].str.startswith("Low-rank MinT")
    ]
    margins = [
        args.noninferiority_margin,
        *args.noninferiority_sensitivity_margins,
    ]
    if adaptive_margin is not None and np.isfinite(adaptive_margin):
        margins.append(float(adaptive_margin))
    margins = list(dict.fromkeys(float(margin) for margin in margins))
    primary_margin = (
        float(adaptive_margin)
        if adaptive_margin is not None and np.isfinite(adaptive_margin)
        else float(args.noninferiority_margin)
    )
    rows: list[dict[str, Any]] = []
    for record in selected.to_dict("records"):
        for confidence_level in args.bootstrap_confidence_levels:
            lower_column, upper_column = bootstrap_ci_columns(confidence_level)
            lower = float(record[lower_column])
            upper = float(record[upper_column])
            for margin in margins:
                if np.isclose(margin, primary_margin):
                    role = "Primary"
                elif np.isclose(margin, args.noninferiority_margin):
                    role = "Pre-registered fixed-margin sensitivity"
                elif np.isclose(margin, 0.0001):
                    role = "Strict sensitivity"
                elif np.isclose(margin, 0.0005):
                    role = "Relaxed sensitivity"
                else:
                    role = "Adaptive 95-95 margin"
                rows.append(
                    {
                        "Method": record["Method"],
                        "Reference Method": "MinT Shrink",
                        "Block Length Origins": int(record["Block Length Origins"]),
                        "Confidence Level": float(confidence_level),
                        "Margin Role": role,
                        "Non-inferiority Margin": margin,
                        "Historical Shrink Effect Preserved": 1.0
                        - margin / HISTORICAL_SHRINK_GAIN,
                        "Delta WAPE CI Lower": lower,
                        "Delta WAPE CI Upper": upper,
                        "Non-inferior": bool(upper < margin),
                        "Interpretation": noninferiority_interpretation(
                            lower, upper, margin
                        ),
                        "Primary Specification": bool(
                            record["Method"] == "Low-rank MinT r=8"
                            and int(record["Block Length Origins"])
                            == args.bootstrap_block_origins
                            and np.isclose(confidence_level, 0.95)
                            and np.isclose(margin, primary_margin)
                        ),
                    }
                )
    return pd.DataFrame(rows)


def historical_effect_margin_basis(
    temporal_windows: pd.DataFrame,
    *,
    bootstrap_repetitions: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the pre-test 95-95 rule without using the locked-test window."""
    pretest = temporal_windows.loc[temporal_windows["Window"].ne("full")].copy()
    pretest["Shrink Gain vs Base"] = pretest["Base"] - pretest["Shrink"]
    gains = pretest["Shrink Gain vs Base"].to_numpy(dtype=float)
    if len(gains) < 2:
        raise ValueError("At least two pre-test temporal windows are required for M1.")
    rng = np.random.default_rng(seed)
    sampled_means = gains[
        rng.integers(0, len(gains), size=(bootstrap_repetitions, len(gains)))
    ].mean(axis=1)
    mean_gain = float(gains.mean())
    m1 = float(np.quantile(sampled_means, 0.05))
    if m1 >= 0.001:
        recommended_margin: float | None = PRIMARY_NONINFERIORITY_MARGIN
        rule = "M1 >= 0.001: retain the pre-registered 0.0002 margin"
        applicable = True
    elif m1 > 0.0:
        recommended_margin = 0.2 * m1
        rule = "0 < M1 < 0.001: reduce the primary margin to 0.2 * M1"
        applicable = True
    else:
        recommended_margin = None
        rule = "M1 <= 0: do not use effect-preservation non-inferiority as primary"
        applicable = False
    audit = {
        "historical_gain_source": "pre-test repeated temporal windows only",
        "window_count": len(gains),
        "mean_shrink_gain": mean_gain,
        "M1_one_sided_95pct_lower_bound": m1,
        "M1_estimator": "5th percentile of a window-resampled bootstrap mean",
        "bootstrap_repetitions": bootstrap_repetitions,
        "recommended_primary_margin": recommended_margin,
        "effect_preservation_noninferiority_applicable": applicable,
        "rule": rule,
        "locked_test_excluded": True,
    }
    return pretest, audit


def negative_transfer_table(
    panel: ExtensionPanel, test_mask: np.ndarray, forecasts: dict[str, np.ndarray]
) -> pd.DataFrame:
    test_index = panel.sample_index.loc[test_mask].reset_index(drop=True)
    actual = panel.actual[test_mask, panel.airport_slice]
    base = forecasts["Base Forecast"][:, panel.airport_slice]
    rows: list[dict[str, Any]] = []
    for method in tuple(forecasts)[1:]:
        forecast = forecasts[method][:, panel.airport_slice]
        detail = pd.DataFrame(
            {
                "origin_date": test_index["origin_date"],
                "base_abs": np.abs(base - actual).sum(axis=1),
                "method_abs": np.abs(forecast - actual).sum(axis=1),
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


def rank_curve_table(
    panel: ExtensionPanel,
    summary: pd.DataFrame,
    covariance: pd.DataFrame,
    negative_transfer: pd.DataFrame,
) -> pd.DataFrame:
    """Combine accuracy, stability, compression, spectrum, and transfer by rank."""
    indexed_summary = summary.set_index("Method")
    indexed_transfer = negative_transfer.set_index("Method")
    base_wape = float(indexed_summary.loc["Base Forecast", "Airport WAPE"])
    shrink_wape = float(indexed_summary.loc["MinT Shrink", "Airport WAPE"])
    full_parameters = panel.actual.shape[1] * (panel.actual.shape[1] + 1) // 2
    rows: list[dict[str, Any]] = []
    for rank in RANK_GRID:
        method = f"Low-rank MinT r={rank}"
        covariance_rows = covariance.loc[covariance["Method"].eq(method)]
        if covariance_rows.empty:
            continue
        airport_wape = float(indexed_summary.loc[method, "Airport WAPE"])
        parameters = panel.actual.shape[1] * (rank + 1)
        rows.append(
            {
                "Rank": rank,
                "Method": method,
                "Airport WAPE": airport_wape,
                "Delta Airport WAPE vs Shrink": airport_wape - shrink_wape,
                "Airport WAPE Gain vs Base": base_wape - airport_wape,
                "Median Condition Number": float(covariance_rows["Condition Number"].median()),
                "Min Condition Number": float(covariance_rows["Condition Number"].min()),
                "Max Condition Number": float(covariance_rows["Condition Number"].max()),
                "Covariance Parameters": parameters,
                "Full Covariance Parameters": full_parameters,
                "Representation Reduction Rate": 1.0 - parameters / full_parameters,
                "Mean Explained Variance": float(covariance_rows["Explained Var"].mean()),
                "Min Explained Variance": float(covariance_rows["Explained Var"].min()),
                "Max Explained Variance": float(covariance_rows["Explained Var"].max()),
                "Negative Transfer Rate": float(
                    indexed_transfer.loc[method, "Negative Transfer Rate"]
                ),
            }
        )
    return pd.DataFrame(rows)


def condition_matched_ridge_table(
    summary: pd.DataFrame,
    covariance: pd.DataFrame,
    rank_curve: pd.DataFrame,
) -> pd.DataFrame:
    indexed = summary.set_index("Method")
    base_wape = float(indexed.loc["Base Forecast", "Airport WAPE"])
    shrink_wape = float(indexed.loc["MinT Shrink", "Airport WAPE"])
    rows: list[dict[str, Any]] = []
    for target, method in zip(RIDGE_CONDITION_TARGETS, CONDITION_MATCHED_RIDGE_METHODS):
        covariance_rows = covariance.loc[covariance["Method"].eq(method)]
        if covariance_rows.empty:
            continue
        airport_wape = float(indexed.loc[method, "Airport WAPE"])
        achieved = float(covariance_rows["Condition Number"].median())
        distances = np.abs(
            np.log10(rank_curve["Median Condition Number"].to_numpy(dtype=float))
            - np.log10(achieved)
        )
        closest = rank_curve.iloc[int(np.argmin(distances))]
        rows.append(
            {
                "Target Condition Number": target,
                "Method": method,
                "Airport WAPE": airport_wape,
                "Delta Airport WAPE vs Shrink": airport_wape - shrink_wape,
                "Airport WAPE Gain vs Base": base_wape - airport_wape,
                "Median Achieved Condition Number": achieved,
                "Min Achieved Condition Number": float(covariance_rows["Condition Number"].min()),
                "Max Achieved Condition Number": float(covariance_rows["Condition Number"].max()),
                "Median Ridge Epsilon": float(covariance_rows["Ridge Epsilon"].median()),
                "Closest LR Rank by Condition": int(closest["Rank"]),
                "Closest LR Median Condition Number": float(closest["Median Condition Number"]),
                "Ridge Minus Closest LR Airport WAPE": airport_wape
                - float(closest["Airport WAPE"]),
            }
        )
    return pd.DataFrame(rows)


def pooled_grouped_comparison(
    panel: ExtensionPanel,
    calibration_mask: np.ndarray,
    test_mask: np.ndarray,
    grouped: dict[str, dict[str, np.ndarray | None]],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    grouped_summary, _ = apply_grouped(
        panel, test_mask, grouped, POOL_GROUP_METHOD_ORDER
    )
    pooled, pooled_covariance, pooled_audit = pooled_projections(
        panel, calibration_mask, args, ranks=(8, 16)
    )
    pooled_summary, _ = apply_grouped(
        panel, test_mask, pooled, POOL_GROUP_METHOD_ORDER
    )
    grouped_wape = grouped_summary.set_index("Method")["Airport WAPE"]
    rows: list[pd.DataFrame] = []
    for mode, frame in (("Grouped", grouped_summary), ("Pooled", pooled_summary)):
        selected = frame.loc[
            frame["Method"].isin(POOL_GROUP_METHOD_ORDER),
            ["Method", "Airport WAPE", "Overall WAPE", "Max Coherence Error"],
        ].copy()
        selected.insert(0, "Covariance Mode", mode)
        selected["Delta Airport WAPE vs Grouped"] = selected.apply(
            lambda row: float(row["Airport WAPE"] - grouped_wape.loc[row["Method"]]),
            axis=1,
        )
        rows.append(selected)
    return pd.concat(rows, ignore_index=True), pooled_covariance, pooled_audit


def hierarchy_contrast(
    panel: ExtensionPanel,
    calibration_mask: np.ndarray,
    test_mask: np.ndarray,
    grouped_full: dict[str, dict[str, np.ndarray | None]],
    args: argparse.Namespace,
) -> pd.DataFrame:
    if panel.audit["hierarchy"] != "full":
        return pd.DataFrame()
    full_summary, _ = apply_grouped(
        panel, test_mask, grouped_full, POOL_GROUP_METHOD_ORDER
    )
    state_airport = subset_panel(panel, "state_airport")
    grouped_98, _, _ = grouped_projections(
        state_airport, calibration_mask, args, ranks=(8, 16)
    )
    state_airport_summary, _ = apply_grouped(
        state_airport, test_mask, grouped_98, POOL_GROUP_METHOD_ORDER
    )
    frames: list[pd.DataFrame] = []
    for hierarchy, nodes, summary in (
        ("98-node State-Airport", 98, state_airport_summary),
        ("103-node Full", 103, full_summary),
    ):
        selected = summary.loc[
            summary["Method"].isin(POOL_GROUP_METHOD_ORDER),
            ["Method", "Airport WAPE", "Overall WAPE", "Max Coherence Error"],
        ].copy()
        selected.insert(0, "Node Count", nodes)
        selected.insert(0, "Hierarchy", hierarchy)
        frames.append(selected)
    result = pd.concat(frames, ignore_index=True)
    shrink = result.loc[result["Method"].eq("MinT Shrink")].set_index("Hierarchy")[
        "Airport WAPE"
    ]
    result["Delta Airport WAPE vs Shrink"] = result.apply(
        lambda row: float(row["Airport WAPE"] - shrink.loc[row["Hierarchy"]]), axis=1
    )
    return result


def seed_reconciliation_results(
    args: argparse.Namespace,
    model: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    details: list[pd.DataFrame] = []
    method_order = ("Base Forecast", "MinT Shrink", *LOW_RANK_METHODS)
    for seed in args.seeds:
        panel = build_panel(args, model, [seed])
        calibration_mask, test_mask, _ = CORE.temporal_masks(panel.sample_index)
        projections, _, _ = grouped_projections(
            panel, calibration_mask, args, ranks=RANK_GRID
        )
        summary, _ = apply_grouped(panel, test_mask, projections, method_order)
        selected = summary.loc[
            summary["Method"].str.startswith("Low-rank MinT")
        ].sort_values(["Airport WAPE", "Method"])
        best = selected.iloc[0]
        rows.append(
            {
                "Model": model,
                "Seed": seed,
                "Base": float(
                    summary.loc[summary["Method"].eq("Base Forecast"), "Airport WAPE"].iloc[0]
                ),
                "Shrink": float(
                    summary.loc[summary["Method"].eq("MinT Shrink"), "Airport WAPE"].iloc[0]
                ),
                "Best LR": float(best["Airport WAPE"]),
                "Best rank": int(str(best["Method"]).rsplit("=", 1)[1]),
            }
        )
        detail = summary[["Method", "Airport WAPE", "Overall WAPE"]].copy()
        detail.insert(0, "Seed", seed)
        detail.insert(0, "Model", model)
        details.append(detail)
    return pd.DataFrame(rows), pd.concat(details, ignore_index=True)


def temporal_window_masks(
    sample_index: pd.DataFrame,
    specification: tuple[str, str, str, str, str],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    label, calibration_start, calibration_end, evaluation_start, evaluation_end = specification
    origin_targets = sample_index.groupby("origin_date")["target_date"].agg(["min", "max"])
    calibration_origins = origin_targets.index[
        origin_targets["min"].ge(pd.Timestamp(calibration_start))
        & origin_targets["max"].le(pd.Timestamp(calibration_end))
    ]
    evaluation_origins = origin_targets.index[
        origin_targets["min"].ge(pd.Timestamp(evaluation_start))
        & origin_targets["max"].le(pd.Timestamp(evaluation_end))
    ]
    calibration_mask = sample_index["origin_date"].isin(calibration_origins).to_numpy()
    evaluation_mask = sample_index["origin_date"].isin(evaluation_origins).to_numpy()
    if not calibration_mask.any() or not evaluation_mask.any():
        raise ValueError(f"Temporal window {label} has an empty calibration or evaluation set.")
    maximum_calibration_target = sample_index.loc[calibration_mask, "target_date"].max()
    minimum_evaluation_target = sample_index.loc[evaluation_mask, "target_date"].min()
    if maximum_calibration_target >= minimum_evaluation_target:
        raise ValueError(f"Temporal window {label} is not strictly target-purged.")
    audit = {
        "Window": label,
        "Calibration Start": calibration_start,
        "Calibration End": calibration_end,
        "Evaluation Start": evaluation_start,
        "Evaluation End": evaluation_end,
        "Calibration Origins": len(calibration_origins),
        "Evaluation Origins": len(evaluation_origins),
        "Maximum Calibration Target": str(maximum_calibration_target.date()),
        "Minimum Evaluation Target": str(minimum_evaluation_target.date()),
        "Strict Target Separation": True,
    }
    return calibration_mask, evaluation_mask, audit


def repeated_temporal_window_results(
    panel: ExtensionPanel,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    method_order = ("Base Forecast", "MinT Shrink", *LOW_RANK_METHODS)
    details: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    for specification in TEMPORAL_WINDOW_SPECS:
        calibration_mask, evaluation_mask, audit = temporal_window_masks(
            panel.sample_index, specification
        )
        projections, _, _ = grouped_projections(
            panel, calibration_mask, args, ranks=RANK_GRID
        )
        summary, _ = apply_grouped(panel, evaluation_mask, projections, method_order)
        summary.insert(0, "Window", audit["Window"])
        details.append(summary)
        low_rank = summary.loc[summary["Method"].str.startswith("Low-rank MinT")].sort_values(
            ["Airport WAPE", "Method"]
        )
        best = low_rank.iloc[0]
        summaries.append(
            {
                "Window": audit["Window"],
                "Base": float(
                    summary.loc[summary["Method"].eq("Base Forecast"), "Airport WAPE"].iloc[0]
                ),
                "Shrink": float(
                    summary.loc[summary["Method"].eq("MinT Shrink"), "Airport WAPE"].iloc[0]
                ),
                "Best LR": float(best["Airport WAPE"]),
                "Best rank": int(str(best["Method"]).rsplit("=", 1)[1]),
                "Shrink Better Than LR8": bool(
                    float(
                        summary.loc[
                            summary["Method"].eq("MinT Shrink"), "Airport WAPE"
                        ].iloc[0]
                    )
                    < float(
                        summary.loc[
                            summary["Method"].eq("Low-rank MinT r=8"), "Airport WAPE"
                        ].iloc[0]
                    )
                ),
            }
        )
        audits.append(audit)
    return pd.DataFrame(summaries), pd.concat(details, ignore_index=True), audits


def report_text(
    panel: ExtensionPanel,
    split: dict[str, Any],
    summary: pd.DataFrame,
    bootstrap: pd.DataFrame,
    decision: dict[str, Any],
    rank_curve: pd.DataFrame,
    condition_matched: pd.DataFrame,
    noninferiority: pd.DataFrame,
    margin_basis: dict[str, Any],
) -> str:
    level_description = " + ".join(
        f"{len(nodes)} {level.title()}" for level, nodes in panel.level_nodes.items()
    )
    return f"""# Low-rank MinT Extension: {panel.audit['model']} / {panel.audit['hierarchy']}

## Design

- Independent level models: {level_description}
- Seeds: {panel.audit['seeds']}
- Summing matrix: {panel.audit['summing_matrix_shape']}
- Calibration targets end: {split['maximum_calibration_target']}
- Locked evaluation targets start: {split['minimum_locked_test_target']}
- Target overlap: {split['target_overlap_count']}
- Base incoherence mean absolute: {panel.audit['base_incoherence_mean_abs']:.8f}
- Status: pre-specified robustness evaluation; the DLinear locked test was previously observed

## Locked-test Results

{DESIGN.markdown_table(summary.round(8))}

## Primary LR8 vs MinT Shrink Decision

- Delta: LR8 - MinT Shrink Airport WAPE
- Non-inferiority margin: {decision['margin']:.8f}
- Pre-registered fixed margin: {decision['pre_registered_margin']:.8f}
- Confidence level: {decision['confidence_level']:.2%}
- Block length: {decision['block_length_origins']} origins
- Bootstrap median: {decision['median']:.8f}
- 95% CI: [{decision['ci_low']:.8f}, {decision['ci_high']:.8f}]
- Non-inferior: **{decision['noninferior']}**
- Interpretation: {decision['interpretation']}

## Non-inferiority Margin, CI, and Block-length Sensitivity

{DESIGN.markdown_table(noninferiority.loc[noninferiority['Method'].eq('Low-rank MinT r=8')].round(8))}

## Historical Shrink-effect Margin Basis

```json
{json.dumps(margin_basis, ensure_ascii=False, indent=2)}
```

## Airport Bootstrap Comparisons

{DESIGN.markdown_table(bootstrap.loc[bootstrap['Scope'].eq('Airport')].round(8))}

## Full Accuracy-Compression Rank Curve

{DESIGN.markdown_table(rank_curve.round(8))}

## Condition-matched Ridge

{DESIGN.markdown_table(condition_matched.round(8))}

## Protocol Notes

- Covariance is estimated independently for H1=1-7, H2=8-14, H3=15-21, H4=22-28.
- The full rank curve uses r={list(RANK_GRID)}; LR8 remains the registered primary contrast.
- Condition-matched Ridge targets are {list(RIDGE_CONDITION_TARGETS)}.
- The fixed margins are primary 0.0002, strict 0.0001, and relaxed 0.0005.
- Bootstrap confidence intervals are two-sided 95% and 99%; block lengths are 4, 8, and 13 origins.
- Every bootstrap replicate re-aggregates the Airport WAPE numerator and denominator without resampling Airports separately.
- All hierarchy-level checkpoints and scalers are independent; upper forecasts are not aggregated Airport forecasts.
"""


def build_combined_model_comparison(
    results: dict[str, dict[str, Any]], margin: float
) -> pd.DataFrame:
    """Create one registered Shrink-vs-LR table across forecasting models."""
    rows: list[dict[str, Any]] = []
    for model, result in results.items():
        summary = result["summary"].set_index("Method")
        bootstrap = result["bootstrap"]
        covariance = result["covariance"]
        lr8_bootstrap_rows = bootstrap.loc[
            bootstrap["Scope"].eq("Airport")
            & bootstrap["Method"].eq("Low-rank MinT r=8")
            & bootstrap["Reference Method"].eq("MinT Shrink")
        ]
        if "Block Length Origins" in lr8_bootstrap_rows:
            lr8_bootstrap_rows = lr8_bootstrap_rows.loc[
                lr8_bootstrap_rows["Block Length Origins"].eq(
                result.get("decision", {}).get("block_length_origins", 4)
                )
            ]
        lr8_bootstrap = lr8_bootstrap_rows.iloc[0]
        shrink_condition = covariance.loc[
            covariance["Method"].eq("MinT Shrink"), "Condition Number"
        ]
        lr8_condition = covariance.loc[
            covariance["Method"].eq("Low-rank MinT r=8"), "Condition Number"
        ]
        base_wape = float(summary.loc["Base Forecast", "Airport WAPE"])
        shrink_wape = float(summary.loc["MinT Shrink", "Airport WAPE"])
        lr8_wape = float(summary.loc["Low-rank MinT r=8", "Airport WAPE"])
        lr16_wape = float(summary.loc["Low-rank MinT r=16", "Airport WAPE"])
        ci_high = float(lr8_bootstrap["Delta WAPE CI 97.5%"])
        model_margin = float(result.get("decision", {}).get("margin", margin))
        applicable = bool(
            result.get("decision", {}).get(
                "historical_effect_rule_applicable", True
            )
        )
        rows.append(
            {
                "Model": model,
                "Base Airport WAPE": base_wape,
                "MinT Shrink Airport WAPE": shrink_wape,
                "LR8 Airport WAPE": lr8_wape,
                "LR16 Airport WAPE": lr16_wape,
                "Shrink Delta vs Base": shrink_wape - base_wape,
                "LR8 Delta vs Base": lr8_wape - base_wape,
                "LR8 Delta vs Shrink": lr8_wape - shrink_wape,
                "LR8-Shrink Bootstrap Median": float(lr8_bootstrap["Delta WAPE Median"]),
                "LR8-Shrink CI 2.5%": float(lr8_bootstrap["Delta WAPE CI 2.5%"]),
                "LR8-Shrink CI 97.5%": ci_high,
                "LR8-Shrink CI 99.5%": float(
                    lr8_bootstrap.get("Delta WAPE CI 99.5%", np.nan)
                ),
                "Noninferiority Margin": model_margin,
                "Historical Effect Rule Applicable": applicable,
                "LR8 Non-inferior": bool(ci_high < model_margin) and applicable,
                "Shrink Median Condition Number": float(shrink_condition.median()),
                "LR8 Median Condition Number": float(lr8_condition.median()),
                "LR8 Max Coherence Error": float(
                    summary.loc["Low-rank MinT r=8", "Max Coherence Error"]
                ),
            }
        )
    return pd.DataFrame(rows)


def combined_report_text(
    args: argparse.Namespace,
    comparison: pd.DataFrame,
    combined_summary: pd.DataFrame,
) -> str:
    return f"""# Integrated 103-node Low-rank MinT Extension

## Scope

- Forecasting models: {', '.join(args.models)}
- Hierarchy: Europe -> Region -> State -> Airport
- Nodes: 1 Europe + 4 Region + 27 State + 71 Airport = 103
- Summing matrix: 103 x 71
- Seeds: {args.seeds}
- Rank curve: {list(RANK_GRID)}
- Condition-matched Ridge targets: {list(RIDGE_CONDITION_TARGETS)}
- Primary contrast: LR8 - MinT Shrink Airport WAPE
- Bootstrap: {args.bootstrap_reps} paired circular moving-block replicates
- Bootstrap block lengths: {[args.bootstrap_block_origins, *args.bootstrap_block_sensitivity]}
- Two-sided confidence levels: {args.bootstrap_confidence_levels}
- Primary non-inferiority margin: {args.noninferiority_margin}
- Sensitivity margins: {args.noninferiority_sensitivity_margins}

## Cross-model Primary Comparison

{DESIGN.markdown_table(comparison.round(8))}

## All Locked-test Results

{DESIGN.markdown_table(combined_summary.round(8))}

## Interpretation Guardrails

- The three models use independently trained checkpoints and scalers at all four hierarchy levels.
- OLinear uses a separate train-only temporal basis for every hierarchy level.
- Covariance is model-specific and estimated only from 2023-2024 calibration errors.
- The 2025-2026 interval is a pre-specified robustness evaluation, not a newly untouched global test.
- LR8 uses the pre-registered fixed margin unless the pre-test-only 95-95 rule requires a smaller margin.
- Margin calibration excludes the 2025-2026 locked-test window; rank and threshold are not retuned on locked-test outcomes.
"""


def write_combined_outputs(
    args: argparse.Namespace, results: dict[str, dict[str, Any]]
) -> None:
    if len(results) < 2:
        return
    combined_summary = pd.concat(
        [result["summary"].assign(Model=model) for model, result in results.items()],
        ignore_index=True,
    )
    combined_summary.insert(0, "Model", combined_summary.pop("Model"))
    combined_bootstrap = pd.concat(
        [result["bootstrap"].assign(Model=model) for model, result in results.items()],
        ignore_index=True,
    )
    combined_bootstrap.insert(0, "Model", combined_bootstrap.pop("Model"))
    combined_covariance = pd.concat(
        [result["covariance"].assign(Model=model) for model, result in results.items()],
        ignore_index=True,
    )
    combined_covariance.insert(0, "Model", combined_covariance.pop("Model"))
    combined_rank_curve = pd.concat(
        [result["rank_curve"].assign(Model=model) for model, result in results.items()],
        ignore_index=True,
    )
    combined_rank_curve.insert(0, "Model", combined_rank_curve.pop("Model"))
    combined_condition_matched = pd.concat(
        [result["condition_matched"].assign(Model=model) for model, result in results.items()],
        ignore_index=True,
    )
    combined_condition_matched.insert(0, "Model", combined_condition_matched.pop("Model"))
    combined_noninferiority = pd.concat(
        [
            result["noninferiority_sensitivity"].assign(Model=model)
            for model, result in results.items()
        ],
        ignore_index=True,
    )
    combined_noninferiority.insert(0, "Model", combined_noninferiority.pop("Model"))
    comparison = build_combined_model_comparison(
        results, args.noninferiority_margin
    )
    table_dir = args.table_root / args.hierarchy / "combined"
    report_dir = args.report_root / args.hierarchy / "combined"
    table_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    combined_summary.to_csv(table_dir / "combined_summary_locked_test.csv", index=False)
    combined_bootstrap.to_csv(table_dir / "combined_bootstrap_wape_delta.csv", index=False)
    combined_covariance.to_csv(table_dir / "combined_covariance_method_audit.csv", index=False)
    combined_rank_curve.to_csv(table_dir / "combined_full_rank_curve.csv", index=False)
    combined_condition_matched.to_csv(
        table_dir / "combined_condition_matched_ridge.csv", index=False
    )
    combined_noninferiority.to_csv(
        table_dir / "combined_noninferiority_margin_sensitivity.csv", index=False
    )
    comparison.to_csv(table_dir / "combined_primary_comparison.csv", index=False)
    for key, filename in (
        ("pooled_grouped", "combined_pooled_vs_grouped.csv"),
        ("hierarchy_contrast", "combined_98_vs_103_hierarchy.csv"),
        ("seed_results", "combined_seed_reconciliation.csv"),
        ("temporal_windows", "combined_repeated_temporal_windows.csv"),
    ):
        frames = [
            result[key].assign(Model=model)
            for model, result in results.items()
            if key in result and not result[key].empty
        ]
        if frames:
            combined = pd.concat(frames, ignore_index=True)
            combined.insert(0, "Model", combined.pop("Model"))
            combined.to_csv(table_dir / filename, index=False)
    manifest = {
        "experiment": "integrated_103_node_low_rank_mint_extension",
        "models": list(results),
        "hierarchy": args.hierarchy,
        "node_count": 103 if args.hierarchy == "full" else 98,
        "summing_matrix_shape": [103, 71] if args.hierarchy == "full" else [98, 71],
        "seeds": args.seeds,
        "methods": list(EXTENSION_METHOD_ORDER),
        "rank_grid": list(RANK_GRID),
        "ridge_condition_targets": list(RIDGE_CONDITION_TARGETS),
        "bootstrap_repetitions": args.bootstrap_reps,
        "bootstrap_block_lengths": [
            args.bootstrap_block_origins,
            *args.bootstrap_block_sensitivity,
        ],
        "bootstrap_confidence_levels": args.bootstrap_confidence_levels,
        "noninferiority_margin": args.noninferiority_margin,
        "noninferiority_sensitivity_margins": args.noninferiority_sensitivity_margins,
        "historical_shrink_gain": HISTORICAL_SHRINK_GAIN,
        "historical_effect_margin_basis_by_model": {
            model: result["margin_basis"] for model, result in results.items()
        },
        "all_models_complete": set(results) == set(args.models),
    }
    with (table_dir / "combined_run_manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
    report_path = report_dir / "integrated_extension_report.md"
    report_path.write_text(
        combined_report_text(args, comparison, combined_summary), encoding="utf-8"
    )
    print("\nIntegrated cross-model comparison", flush=True)
    print(comparison.to_string(index=False), flush=True)
    print(f"Integrated report: {report_path}", flush=True)


def analyze_model(args: argparse.Namespace, model: str) -> dict[str, Any]:
    preflight = strict_preflight(args, model)
    started = time.perf_counter()
    panel = build_panel(args, model)
    calibration_mask, test_mask, split = CORE.temporal_masks(panel.sample_index)
    projections, covariance, covariance_audit = grouped_projections(
        panel,
        calibration_mask,
        args,
        ranks=RANK_GRID,
        ridge_condition_targets=RIDGE_CONDITION_TARGETS,
    )
    all_method_order = (*EXTENSION_METHOD_ORDER, *CONDITION_MATCHED_RIDGE_METHODS)
    all_summary, all_forecasts = apply_grouped(
        panel, test_mask, projections, all_method_order
    )
    summary = all_summary.loc[all_summary["Method"].isin(EXTENSION_METHOD_ORDER)].copy()
    forecasts = {method: all_forecasts[method] for method in EXTENSION_METHOD_ORDER}
    block_lengths = tuple(
        dict.fromkeys(
            [args.bootstrap_block_origins, *args.bootstrap_block_sensitivity]
        )
    )
    bootstrap = pd.concat(
        [
            moving_block_bootstrap_wape(
                panel,
                test_mask,
                forecasts,
                repetitions=args.bootstrap_reps,
                block_length=block_length,
                seed=args.bootstrap_seed + index,
                confidence_levels=args.bootstrap_confidence_levels,
            )
            for index, block_length in enumerate(block_lengths)
        ],
        ignore_index=True,
    )
    negative_transfer = negative_transfer_table(panel, test_mask, forecasts)
    rank_curve = rank_curve_table(panel, summary, covariance, negative_transfer)
    condition_matched = condition_matched_ridge_table(
        all_summary, covariance, rank_curve
    )
    pooled_grouped = pd.DataFrame()
    pooled_covariance = pd.DataFrame()
    pooled_audit: dict[str, Any] = {}
    hierarchy_comparison = pd.DataFrame()
    seed_results = pd.DataFrame()
    seed_detail = pd.DataFrame()
    temporal_windows = pd.DataFrame()
    temporal_window_detail = pd.DataFrame()
    temporal_window_audit: list[dict[str, Any]] = []
    margin_basis_detail = pd.DataFrame()
    margin_basis_audit: dict[str, Any] = {
        "historical_gain_source": "fixed preceding 98-node pilot",
        "historical_shrink_gain": HISTORICAL_SHRINK_GAIN,
        "recommended_primary_margin": args.noninferiority_margin,
        "effect_preservation_noninferiority_applicable": True,
        "adaptive_95_95_rule_evaluated": False,
    }
    if args.additional_experiments:
        secondary_args = argparse.Namespace(**vars(args))
        secondary_args.benchmark_repeats = 1
        pooled_grouped, pooled_covariance, pooled_audit = pooled_grouped_comparison(
            panel, calibration_mask, test_mask, projections, secondary_args
        )
        hierarchy_comparison = hierarchy_contrast(
            panel, calibration_mask, test_mask, projections, secondary_args
        )
        seed_results, seed_detail = seed_reconciliation_results(secondary_args, model)
        temporal_windows, temporal_window_detail, temporal_window_audit = (
            repeated_temporal_window_results(panel, secondary_args)
        )
        margin_basis_detail, margin_basis_audit = historical_effect_margin_basis(
            temporal_windows,
            bootstrap_repetitions=args.bootstrap_reps,
            seed=args.bootstrap_seed,
        )
        margin_basis_audit["adaptive_95_95_rule_evaluated"] = True
    adaptive_margin = margin_basis_audit.get("recommended_primary_margin")
    applicable = bool(
        margin_basis_audit["effect_preservation_noninferiority_applicable"]
    )
    noninferiority = build_noninferiority_sensitivity(
        bootstrap,
        args,
        adaptive_margin=float(adaptive_margin)
        if adaptive_margin is not None
        else None,
    )
    primary_rows = noninferiority.loc[noninferiority["Primary Specification"]]
    if len(primary_rows) != 1:
        raise RuntimeError("Expected exactly one registered primary non-inferiority row.")
    primary = primary_rows.iloc[0]
    primary_bootstrap = bootstrap.loc[
        bootstrap["Scope"].eq("Airport")
        & bootstrap["Method"].eq("Low-rank MinT r=8")
        & bootstrap["Reference Method"].eq("MinT Shrink")
        & bootstrap["Block Length Origins"].eq(args.bootstrap_block_origins)
    ].iloc[0]
    decision = {
        "pre_registered_margin": args.noninferiority_margin,
        "margin": float(primary["Non-inferiority Margin"]),
        "historical_effect_rule_applicable": applicable,
        "confidence_level": 0.95,
        "block_length_origins": args.bootstrap_block_origins,
        "median": float(primary_bootstrap["Delta WAPE Median"]),
        "ci_low": float(primary["Delta WAPE CI Lower"]),
        "ci_high": float(primary["Delta WAPE CI Upper"]),
        "noninferior": bool(primary["Non-inferior"]) if applicable else False,
        "interpretation": (
            str(primary["Interpretation"])
            if applicable
            else "Effect-preservation non-inferiority is not applicable because M1 <= 0"
        ),
    }
    pooled_errors = panel.actual[calibration_mask] - panel.base_forecast[calibration_mask]
    covariance_full = np.cov(pooled_errors, rowvar=False, ddof=1)
    eigenvalues, eigenvectors = LOW_RANK.sorted_eigendecomposition(covariance_full)
    loadings = LOW_RANK.top_factor_loadings(
        eigenvalues, eigenvectors, panel.node_metadata, maximum_rank=max(RANK_GRID)
    )
    table_dir = args.table_root / args.hierarchy / model
    report_dir = args.report_root / args.hierarchy / model
    table_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(table_dir / "summary_locked_test.csv", index=False)
    covariance.to_csv(table_dir / "covariance_method_audit.csv", index=False)
    bootstrap.to_csv(table_dir / "bootstrap_wape_delta.csv", index=False)
    noninferiority.to_csv(
        table_dir / "noninferiority_margin_sensitivity.csv", index=False
    )
    margin_basis_detail.to_csv(
        table_dir / "historical_shrink_effect_windows.csv", index=False
    )
    negative_transfer.to_csv(table_dir / "negative_transfer.csv", index=False)
    rank_curve.to_csv(table_dir / "full_rank_curve.csv", index=False)
    condition_matched.to_csv(table_dir / "condition_matched_ridge.csv", index=False)
    if args.additional_experiments:
        pooled_grouped.to_csv(table_dir / "pooled_vs_grouped.csv", index=False)
        pooled_covariance.to_csv(table_dir / "pooled_covariance_method_audit.csv", index=False)
        hierarchy_comparison.to_csv(table_dir / "hierarchy_98_vs_103.csv", index=False)
        seed_results.to_csv(table_dir / "seed_reconciliation.csv", index=False)
        seed_detail.to_csv(table_dir / "seed_reconciliation_detail.csv", index=False)
        temporal_windows.to_csv(table_dir / "repeated_temporal_windows.csv", index=False)
        temporal_window_detail.to_csv(
            table_dir / "repeated_temporal_windows_detail.csv", index=False
        )
    loadings.to_csv(table_dir / "node_factor_loadings.csv", index=False)
    with (table_dir / "run_config.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "experiment": "low_rank_mint_extension",
                "model": model,
                "hierarchy": args.hierarchy,
                "preflight": preflight,
                "split": split,
                "panel": panel.audit,
                "horizon_groups": {key: list(value) for key, value in DESIGN.HORIZON_GROUPS.items()},
                "covariance": covariance_audit,
                "rank_grid": list(RANK_GRID),
                "ridge_condition_targets": list(RIDGE_CONDITION_TARGETS),
                "additional_experiments": args.additional_experiments,
                "pooled_covariance": pooled_audit,
                "temporal_windows": temporal_window_audit,
                "bootstrap_repetitions": args.bootstrap_reps,
                "bootstrap_block_lengths": list(block_lengths),
                "bootstrap_confidence_levels": args.bootstrap_confidence_levels,
                "noninferiority_margins": [
                    args.noninferiority_margin,
                    *args.noninferiority_sensitivity_margins,
                ],
                "historical_effect_margin_basis": margin_basis_audit,
                "noninferiority": decision,
                "runtime_seconds": time.perf_counter() - started,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )
    report_path = report_dir / "extension_report.md"
    report_path.write_text(
        report_text(
            panel,
            split,
            summary,
            bootstrap,
            decision,
            rank_curve,
            condition_matched,
            noninferiority,
            margin_basis_audit,
        ),
        encoding="utf-8",
    )
    print(summary.to_string(index=False), flush=True)
    print(f"LR8 non-inferiority: {decision}", flush=True)
    print(f"Report: {report_path}", flush=True)
    return {
        "summary": summary,
        "bootstrap": bootstrap,
        "covariance": covariance,
        "negative_transfer": negative_transfer,
        "rank_curve": rank_curve,
        "condition_matched": condition_matched,
        "noninferiority_sensitivity": noninferiority,
        "margin_basis": margin_basis_audit,
        "pooled_grouped": pooled_grouped,
        "hierarchy_contrast": hierarchy_comparison,
        "seed_results": seed_results,
        "temporal_windows": temporal_windows,
        "decision": decision,
        "panel_audit": panel.audit,
    }


def analyze(args: argparse.Namespace) -> None:
    results = {model: analyze_model(args, model) for model in args.models}
    write_combined_outputs(args, results)


def main() -> int:
    args = parse_args()
    if len(set(args.models)) != len(args.models):
        raise ValueError("--models contains duplicates.")
    if args.stage in {"prepare", "all"}:
        prepare(args)
    if args.stage in {"train", "all"}:
        train(args)
    if args.stage in {"analyze", "all"}:
        analyze(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
