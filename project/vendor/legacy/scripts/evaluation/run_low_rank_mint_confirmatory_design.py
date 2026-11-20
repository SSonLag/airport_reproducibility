"""Build and audit the confirmatory low-rank MinT experiment design.

This script turns the pre-registered Notion design into machine-readable local
artifacts.  It deliberately does not substitute the existing shared-checkpoint
State pilot for independently trained State forecasts.  Missing independent
forecast artifacts are reported as blockers, and ``--strict`` fails closed.

The generated design separates:

* the confirmatory State -> Airport experiment (phases 1 and 2),
* model and hierarchy robustness checks (phase 3), and
* structural/scaling extensions (phase 4).

It also derives purged weekly origin calendars, audits the 71-Airport cohort,
records the forecast artifact contract, and estimates runtime from completed
repository runs when those records are available.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTION_SOURCE = (
    "https://app.notion.com/p/Low-rank-MinT-"
    "3bd1ae7d8511811596e3cf8542ab7369"
)
DESIGN_VERSION = "2026-08-18"

DEFAULT_HIERARCHY_NODES = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "traffic"
    / "eurocontrol_ecac4"
    / "hierarchy_nodes_ecac4.csv"
)
DEFAULT_DLINEAR_ROOT = (
    PROJECT_ROOT / "outputs" / "forecasting" / "LTSF_Linear_final" / "dlinear"
)
DEFAULT_FORECAST_ROOT = (
    PROJECT_ROOT / "outputs" / "forecasting" / "low_rank_mint_confirmatory"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "experiment_design" / "low_rank_mint_confirmatory"
)

SEEDS = (2021, 2022, 2023)
HORIZON = 28
ORIGIN_STRIDE_DAYS = 7
HORIZON_GROUPS = {
    "H1": (1, 7),
    "H2": (8, 14),
    "H3": (15, 21),
    "H4": (22, 28),
}
PRIMARY_RANK = 8
SECONDARY_RANKS = (4, 16)
CALIBRATION_RANK_GRID = (1, 2, 4, 8, 16, 32)
RIDGE_CONDITION_TARGETS = (1e3, 1e4, 1e5, 1e6)
HISTORICAL_SHRINK_GAIN = 0.001169
PRIMARY_NONINFERIORITY_MARGIN = 0.0002
SENSITIVITY_NONINFERIORITY_MARGINS = (0.0001, 0.0005)
BOOTSTRAP_CONFIDENCE_LEVELS = (0.95, 0.99)
BOOTSTRAP_BLOCK_LENGTHS = (4, 8, 13)
BOOTSTRAP_REPETITIONS = 10000
PRIMARY_METHODS = (
    "Base",
    "Bottom-up",
    "OLS",
    "Diagonal WLS",
    "MinT Sample",
    "MinT Ridge",
    "MinT Shrink",
    "Low-rank 4",
    "Low-rank 8",
    "Low-rank 16",
)

FORECAST_COLUMNS = (
    "model",
    "seed",
    "hierarchy_level",
    "node_id",
    "origin_date",
    "target_date",
    "lead",
    "actual",
    "forecast",
)


@dataclass(frozen=True)
class Period:
    start: str
    end: str


@dataclass(frozen=True)
class ExperimentRow:
    experiment_id: str
    phase: int
    role: str
    model: str
    hierarchy: str
    covariance_mode: str
    methods: str
    ranks: str
    seeds: str
    locked_test_used: bool
    decision_rule: str


PERIODS = {
    "base_train": Period("2016-01-01", "2021-12-31"),
    "base_validation": Period("2022-01-01", "2022-12-31"),
    "covariance_calibration_targets": Period("2023-01-01", "2024-12-31"),
    "locked_test_targets": Period("2025-01-01", "2026-03-31"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create and audit the pre-registered low-rank MinT design."
    )
    parser.add_argument("--hierarchy-nodes", type=Path, default=DEFAULT_HIERARCHY_NODES)
    parser.add_argument("--legacy-dlinear-root", type=Path, default=DEFAULT_DLINEAR_ROOT)
    parser.add_argument("--forecast-root", type=Path, default=DEFAULT_FORECAST_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--phase",
        choices=("all", "1", "2", "3", "4"),
        default="all",
        help="Limit the emitted execution plan; the full specification is still saved.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return exit code 2 while required independent primary forecasts are missing.",
    )
    return parser.parse_args()


def purged_weekly_origins(
    target_period: Period,
    *,
    horizon: int = HORIZON,
    stride_days: int = ORIGIN_STRIDE_DAYS,
) -> pd.DatetimeIndex:
    """Return origins whose complete target windows remain inside a target period."""
    # Anchor one continuous weekly schedule at the start of the OOS calibration
    # period.  The locked test therefore continues the same origin weekday
    # instead of restarting its own seven-day sequence at the test boundary.
    anchor = pd.Timestamp(PERIODS["covariance_calibration_targets"].start)
    period_start = pd.Timestamp(target_period.start)
    steps = max(0, math.ceil((period_start - anchor).days / stride_days))
    first = anchor + pd.Timedelta(days=steps * stride_days)
    latest = pd.Timestamp(target_period.end) - pd.Timedelta(days=horizon - 1)
    if latest < first:
        return pd.DatetimeIndex([])
    return pd.date_range(first, latest, freq=f"{stride_days}D")


def validate_period_design() -> dict[str, Any]:
    ordered_names = (
        "base_train",
        "base_validation",
        "covariance_calibration_targets",
        "locked_test_targets",
    )
    for name in ordered_names:
        period = PERIODS[name]
        if pd.Timestamp(period.start) > pd.Timestamp(period.end):
            raise ValueError(f"Invalid period: {name}")
    for left_name, right_name in zip(ordered_names, ordered_names[1:]):
        left = PERIODS[left_name]
        right = PERIODS[right_name]
        expected = pd.Timestamp(left.end) + pd.Timedelta(days=1)
        if expected != pd.Timestamp(right.start):
            raise ValueError(f"Periods are not contiguous: {left_name}, {right_name}")

    calibration_origins = purged_weekly_origins(
        PERIODS["covariance_calibration_targets"]
    )
    test_origins = purged_weekly_origins(PERIODS["locked_test_targets"])
    max_calibration_target = calibration_origins.max() + pd.Timedelta(days=HORIZON - 1)
    min_test_target = test_origins.min()
    strict_separation = bool(max_calibration_target < min_test_target)
    if not strict_separation:
        raise ValueError("Calibration and locked-test targets are not strictly separated.")
    return {
        "calibration_origins": len(calibration_origins),
        "calibration_origin_start": calibration_origins.min().date().isoformat(),
        "calibration_origin_end": calibration_origins.max().date().isoformat(),
        "maximum_calibration_target": max_calibration_target.date().isoformat(),
        "locked_test_origins": len(test_origins),
        "locked_test_origin_start": test_origins.min().date().isoformat(),
        "locked_test_origin_end": test_origins.max().date().isoformat(),
        "minimum_locked_test_target": min_test_target.date().isoformat(),
        "maximum_locked_test_target": (
            test_origins.max() + pd.Timedelta(days=HORIZON - 1)
        ).date().isoformat(),
        "target_overlap_count": 0,
        "strict_target_separation": True,
    }


def build_experiment_matrix() -> list[ExperimentRow]:
    all_methods = ", ".join(PRIMARY_METHODS)
    robust_methods = "Base, Diagonal WLS, MinT Shrink, Low-rank 8, Low-rank 16"
    rows = [
        ExperimentRow("M1", 1, "primary", "DLinear", "State->Airport", "grouped", all_methods, "4,8,16", "2021,2022,2023", True, "pre-registered"),
        ExperimentRow("M2", 2, "covariance pooling", "DLinear", "State->Airport", "pooled", "MinT Shrink, Low-rank 8, Low-rank 16", "8,16", "2021,2022,2023", True, "secondary"),
        ExperimentRow("M3", 3, "hierarchy robustness", "DLinear", "Europe->Region->State->Airport", "grouped", robust_methods, "8,16", "2021,2022,2023", True, "secondary"),
        ExperimentRow("M4", 3, "model robustness", "TimeMixer", "State->Airport", "grouped", "Base, MinT Shrink, Low-rank 8, Low-rank 16", "8,16", "2021,2022,2023", True, "secondary"),
        ExperimentRow("M5", 3, "model robustness", "OLinear", "State->Airport", "grouped", "Base, MinT Shrink, Low-rank 8, Low-rank 16", "8,16", "2021,2022,2023", True, "secondary"),
        ExperimentRow("A1", 1, "independence ablation", "DLinear", "State->Airport", "grouped", "shared-transfer vs independent", "8", "2021,2022,2023", False, "calibration diagnostic"),
        ExperimentRow("A2", 2, "pooling ablation", "DLinear", "State->Airport", "pooled vs grouped", "MinT Shrink, Low-rank 8, Low-rank 16", "8,16", "2021,2022,2023", False, "calibration selection only"),
        ExperimentRow("A3", 2, "rank ablation", "DLinear", "State->Airport", "grouped", "Low-rank", "1,2,4,8,16,32", "2021,2022,2023", False, "calibration selection only"),
        ExperimentRow("A4", 4, "covariance form", "DLinear", "State->Airport", "grouped", "pure low-rank vs diagonal+low-rank", "8,16", "2021,2022,2023", False, "exploratory"),
        ExperimentRow("A5", 4, "factor basis", "DLinear", "State->Airport", "grouped", "covariance PCA vs correlation PCA", "8,16", "2021,2022,2023", False, "exploratory"),
        ExperimentRow("A6", 2, "calibration length", "DLinear", "State->Airport", "grouped", "MinT Shrink, Low-rank 8", "8", "2021,2022,2023", False, "6/12/24 months"),
        ExperimentRow("A7", 1, "regularization control", "DLinear", "State->Airport", "grouped", "condition-matched ridge", "", "2021,2022,2023", True, "targets 1e3/1e4/1e5/1e6"),
        ExperimentRow("A8", 3, "seed aggregation", "DLinear", "State->Airport", "grouped", "seed-specific vs ensemble", "8,16", "2021,2022,2023", False, "robustness"),
        ExperimentRow("A9", 3, "origin spacing", "DLinear", "State->Airport", "grouped", "weekly vs non-overlapping", "8,16", "2021,2022,2023", False, "robustness"),
        ExperimentRow("A10", 3, "hierarchy depth", "DLinear", "2-level vs 4-level", "grouped", robust_methods, "8,16", "2021,2022,2023", False, "robustness"),
    ]
    return rows


def load_legacy_channels(model_root: Path) -> tuple[list[str], dict[str, Any]]:
    config_path = model_root / "seed_2021" / "run_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Legacy DLinear metadata not found: {config_path}")
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    channels = [str(value) for value in config["metadata"]["channels"]]
    return channels, config


def audit_hierarchy(hierarchy_path: Path, channels: list[str]) -> dict[str, Any]:
    nodes = pd.read_csv(hierarchy_path)
    required = {"level", "APT_ICAO", "country_standard", "ecac4_region"}
    missing = sorted(required - set(nodes.columns))
    if missing:
        raise ValueError(f"Hierarchy nodes missing columns: {missing}")
    airports = nodes.loc[
        nodes["level"].eq("airport") & nodes["APT_ICAO"].isin(channels),
        ["APT_ICAO", "country_standard", "ecac4_region"],
    ].drop_duplicates("APT_ICAO")
    if len(airports) != len(channels):
        found = set(airports["APT_ICAO"].astype(str))
        raise ValueError(f"Missing hierarchy mappings: {sorted(set(channels) - found)}")
    if airports[["country_standard", "ecac4_region"]].isna().any().any():
        raise ValueError("The primary cohort contains missing State or Region mappings.")

    airports = airports.set_index("APT_ICAO").reindex(channels).reset_index()
    states = sorted(airports["country_standard"].astype(str).unique())
    regions = sorted(airports["ecac4_region"].astype(str).unique())
    state_position = {value: index for index, value in enumerate(states)}
    region_position = {value: index for index, value in enumerate(regions)}
    a_state = np.zeros((len(states), len(channels)), dtype=float)
    a_region = np.zeros((len(regions), len(channels)), dtype=float)
    for airport_index, row in enumerate(airports.itertuples(index=False)):
        a_state[state_position[str(row.country_standard)], airport_index] = 1.0
        a_region[region_position[str(row.ecac4_region)], airport_index] = 1.0
    if not np.allclose(a_state.sum(axis=0), 1.0):
        raise ValueError("Every Airport must map to exactly one State.")
    if not np.allclose(a_region.sum(axis=0), 1.0):
        raise ValueError("Every Airport must map to exactly one Region.")
    s_primary = np.vstack([a_state, np.eye(len(channels))])
    s_full = np.vstack(
        [np.ones((1, len(channels))), a_region, a_state, np.eye(len(channels))]
    )
    return {
        "airport_count": len(channels),
        "state_count": len(states),
        "region_count": len(regions),
        "europe_count": 1,
        "primary_node_count": s_primary.shape[0],
        "primary_s_shape": list(s_primary.shape),
        "full_node_count": s_full.shape[0],
        "full_s_shape": list(s_full.shape),
        "primary_expected_98_nodes": bool(s_primary.shape == (98, 71)),
        "full_expected_103_nodes": bool(s_full.shape == (103, 71)),
        "one_state_per_airport": True,
        "one_region_per_airport": True,
        "primary_representation": {
            "full_covariance_parameters": int(s_primary.shape[0] * (s_primary.shape[0] + 1) / 2),
            "low_rank_8_parameters": int(s_primary.shape[0] * (PRIMARY_RANK + 1)),
            "low_rank_8_reduction": float(
                1.0
                - s_primary.shape[0] * (PRIMARY_RANK + 1)
                / (s_primary.shape[0] * (s_primary.shape[0] + 1) / 2)
            ),
        },
    }


def expected_artifact_paths(forecast_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model in ("dlinear", "timemixer", "olinear"):
        levels = ("airport", "state") if model != "dlinear" else (
            "airport",
            "state",
            "region",
            "europe",
        )
        for level in levels:
            for seed in SEEDS:
                run_dir = forecast_root / model / level / f"seed_{seed}"
                rows.append(
                    {
                        "model": model,
                        "level": level,
                        "seed": seed,
                        "prediction_path": run_dir / "oos_predictions.csv",
                        "config_path": run_dir / "run_config.json",
                        "primary_required": model == "dlinear" and level in {"airport", "state"},
                    }
                )
    return rows


def _validate_prediction_file(path: Path, model: str, level: str, seed: int) -> list[str]:
    issues: list[str] = []
    try:
        frame = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - exercised only by malformed external files
        return [f"read failure: {exc}"]
    missing = sorted(set(FORECAST_COLUMNS) - set(frame.columns))
    if missing:
        return [f"missing columns: {missing}"]
    if not frame["model"].astype(str).str.casefold().eq(model).all():
        issues.append("model column does not match artifact path")
    if not frame["hierarchy_level"].astype(str).str.casefold().eq(level).all():
        issues.append("hierarchy_level column does not match artifact path")
    if not pd.to_numeric(frame["seed"], errors="coerce").eq(seed).all():
        issues.append("seed column does not match artifact path")
    lead = pd.to_numeric(frame["lead"], errors="coerce")
    if lead.min() != 1 or lead.max() != HORIZON:
        issues.append(f"lead range must be 1..{HORIZON}")
    if frame[list(FORECAST_COLUMNS)].isna().any().any():
        issues.append("required forecast fields contain missing values")
    origin_dates = pd.to_datetime(frame["origin_date"], errors="coerce")
    target_dates = pd.to_datetime(frame["target_date"], errors="coerce")
    if origin_dates.isna().any() or target_dates.isna().any():
        issues.append("origin_date or target_date is invalid")
    else:
        expected_origins = purged_weekly_origins(
            PERIODS["covariance_calibration_targets"]
        ).append(purged_weekly_origins(PERIODS["locked_test_targets"]))
        observed_origins = pd.DatetimeIndex(origin_dates.unique()).sort_values()
        if not observed_origins.equals(expected_origins):
            issues.append("origin calendar does not exactly match the purged design")
        implied_targets = origin_dates + pd.to_timedelta(lead - 1, unit="D")
        if not implied_targets.equals(target_dates):
            issues.append("target_date must equal origin_date + lead - 1")
        keys = frame[["node_id", "origin_date", "lead"]]
        if keys.duplicated().any():
            issues.append("duplicate node/origin/lead forecast keys")
        expected_rows = frame["node_id"].nunique() * len(expected_origins) * HORIZON
        if len(frame) != expected_rows:
            issues.append("forecast panel is not rectangular over node/origin/lead")
    return issues


def _validate_independent_config(path: Path, level: str, seed: int) -> list[str]:
    issues: list[str] = []
    try:
        with path.open(encoding="utf-8") as file:
            config = json.load(file)
    except Exception as exc:  # pragma: no cover
        return [f"read failure: {exc}"]
    provenance = config.get("provenance", {})
    if provenance.get("independently_trained") is not True:
        issues.append("provenance.independently_trained must be true")
    if str(provenance.get("training_level", "")).casefold() != level:
        issues.append("provenance.training_level must equal the hierarchy level")
    if not provenance.get("checkpoint"):
        issues.append("provenance.checkpoint is required")
    if not provenance.get("scaler"):
        issues.append("provenance.scaler is required")
    if int(config.get("seed", -1)) != seed:
        issues.append("config seed does not match artifact path")
    if config.get("periods") != {name: asdict(period) for name, period in PERIODS.items()}:
        issues.append("periods do not exactly match the pre-registered design")
    protocol = config.get("forecast_protocol", {})
    expected_protocol = {
        "input_length": 364,
        "horizon": HORIZON,
        "origin_stride_days": ORIGIN_STRIDE_DAYS,
        "origin_weekday": "Sunday",
    }
    if any(protocol.get(key) != value for key, value in expected_protocol.items()):
        issues.append("forecast protocol must be L364/H28/stride7")
    return issues


def audit_forecast_artifacts(forecast_root: Path) -> tuple[pd.DataFrame, list[str]]:
    rows: list[dict[str, Any]] = []
    blockers: list[str] = []
    for expected in expected_artifact_paths(forecast_root):
        prediction_path = expected["prediction_path"]
        config_path = expected["config_path"]
        issues: list[str] = []
        if not prediction_path.exists():
            issues.append("missing oos_predictions.csv")
        else:
            issues.extend(
                _validate_prediction_file(
                    prediction_path,
                    expected["model"],
                    expected["level"],
                    expected["seed"],
                )
            )
        if not config_path.exists():
            issues.append("missing run_config.json")
        else:
            issues.extend(
                _validate_independent_config(
                    config_path, expected["level"], expected["seed"]
                )
            )
        status = "ready" if not issues else "missing_or_invalid"
        label = f"{expected['model']}/{expected['level']}/seed_{expected['seed']}"
        if expected["primary_required"] and issues:
            blockers.append(f"{label}: {'; '.join(issues)}")
        rows.append(
            {
                "artifact": label,
                "primary_required": expected["primary_required"],
                "status": status,
                "issues": "; ".join(issues),
                "prediction_path": str(prediction_path),
                "config_path": str(config_path),
            }
        )
    return pd.DataFrame(rows), blockers


def observed_training_times(project_root: Path) -> dict[str, dict[str, float | int | str]]:
    roots = {
        "DLinear": project_root / "outputs" / "forecasting" / "LTSF_Linear_final" / "dlinear",
        "TimeMixer": project_root / "outputs" / "forecasting" / "timemixer_test" / "timemixer",
        "OLinear": project_root / "outputs" / "forecasting" / "OLinear_fixed" / "olinear",
    }
    result: dict[str, dict[str, float | int | str]] = {}
    for model, root in roots.items():
        seconds: list[float] = []
        devices: list[str] = []
        for seed in SEEDS:
            metric_path = root / f"seed_{seed}" / "test_metrics_overall.csv"
            config_path = root / f"seed_{seed}" / "run_config.json"
            if metric_path.exists():
                metric = pd.read_csv(metric_path)
                if "training_seconds" in metric and len(metric):
                    seconds.append(float(metric.loc[0, "training_seconds"]))
            if config_path.exists():
                with config_path.open(encoding="utf-8") as file:
                    devices.append(str(json.load(file).get("resolved_device", "unknown")))
        if seconds:
            result[model] = {
                "source": str(root),
                "seed_runs": len(seconds),
                "total_seconds": float(sum(seconds)),
                "median_seconds_per_seed": float(np.median(seconds)),
                "device": devices[0] if devices and len(set(devices)) == 1 else "mixed/unknown",
            }
    pilot_config = (
        project_root / "outputs" / "tables" / "mint_shrink_comparison" / "run_config.json"
    )
    if pilot_config.exists():
        with pilot_config.open(encoding="utf-8") as file:
            pilot = json.load(file)
        result["Previous reconciliation pilot"] = {
            "source": str(pilot_config),
            "seed_runs": 1,
            "total_seconds": float(pilot.get("runtime_seconds", math.nan)),
            "median_seconds_per_seed": float(pilot.get("runtime_seconds", math.nan)),
            "device": "CPU linear algebra; 2000 bootstrap repetitions",
        }
    return result


def build_execution_plan(observed: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Return conservative wall-clock bands, including I/O and validation overhead."""
    dlinear_seconds = float(observed.get("DLinear", {}).get("total_seconds", math.nan))
    time_basis = (
        f"saved 71-Airport 3-seed GPU training={dlinear_seconds:.1f}s"
        if np.isfinite(dlinear_seconds)
        else "no saved timing; conservative engineering estimate"
    )
    return [
        {
            "order": 1,
            "phase": 1,
            "task": "Build level-specific panels and leakage audit",
            "depends_on": "raw 71-Airport cohort + hierarchy mapping",
            "deliverable": "State/Airport L364-H28 windows and provenance",
            "gpu_minutes_low": 5,
            "gpu_minutes_high": 15,
            "basis": "I/O, aggregation, scaler and date-contract checks",
        },
        {
            "order": 2,
            "phase": 1,
            "task": "Train independent State and Airport DLinear (3 seeds each)",
            "depends_on": "task 1",
            "deliverable": "independent calibration + locked-test OOS forecasts",
            "gpu_minutes_low": 3,
            "gpu_minutes_high": 10,
            "basis": time_basis + "; allows retraining/inference overhead",
        },
        {
            "order": 3,
            "phase": 1,
            "task": "Primary grouped reconciliation and independence audit",
            "depends_on": "task 2",
            "deliverable": "M1 + A1 + condition-matched ridge",
            "gpu_minutes_low": 5,
            "gpu_minutes_high": 15,
            "basis": "4 horizon groups, 10 methods, numerical diagnostics",
        },
        {
            "order": 4,
            "phase": 2,
            "task": "Bootstrap, repeated windows and projection diagnostics",
            "depends_on": "task 3",
            "deliverable": "10000-rep paired block 95%/99% CI and margin sensitivity decision",
            "gpu_minutes_low": 15,
            "gpu_minutes_high": 35,
            "basis": "previous pooled 2000-rep pilot=11.4s; conservative grouped/window multiplier",
        },
        {
            "order": 5,
            "phase": 3,
            "task": "Full hierarchy DLinear robustness",
            "depends_on": "tasks 2-4",
            "deliverable": "M3, A8-A10",
            "gpu_minutes_low": 15,
            "gpu_minutes_high": 35,
            "basis": "Europe/Region/State/Airport independent forecasts + reconciliation",
        },
        {
            "order": 6,
            "phase": 3,
            "task": "TimeMixer and OLinear model robustness",
            "depends_on": "task 1",
            "deliverable": "M4-M5",
            "gpu_minutes_low": 45,
            "gpu_minutes_high": 100,
            "basis": "saved Airport-only GPU totals: TimeMixer 18.7m, OLinear 7.6m; two levels plus analysis",
        },
        {
            "order": 7,
            "phase": 4,
            "task": "Factor and covariance-form extensions",
            "depends_on": "tasks 3-4",
            "deliverable": "A4-A5 factor stability analyses",
            "gpu_minutes_low": 20,
            "gpu_minutes_high": 45,
            "basis": "covariance/correlation PCA, subspace and loading diagnostics",
        },
        {
            "order": 8,
            "phase": 4,
            "task": "Synthetic scaling benchmark n=100..5000",
            "depends_on": "validated numerical implementation",
            "deliverable": "runtime/memory scaling table",
            "gpu_minutes_low": 60,
            "gpu_minutes_high": 240,
            "basis": "dense n=5000 baselines may dominate or fail memory/time limits",
        },
    ]


def forecast_contract() -> dict[str, Any]:
    return {
        "layout": "<forecast_root>/<model>/<level>/seed_<seed>/",
        "prediction_file": "oos_predictions.csv",
        "required_prediction_columns": list(FORECAST_COLUMNS),
        "config_file": "run_config.json",
        "required_config": {
            "seed": "integer matching directory",
            "periods": {name: asdict(period) for name, period in PERIODS.items()},
            "forecast_protocol": {
                "input_length": 364,
                "horizon": HORIZON,
                "origin_stride_days": ORIGIN_STRIDE_DAYS,
                "origin_weekday": "Sunday",
            },
            "provenance": {
                "independently_trained": True,
                "training_level": "must match <level>",
                "checkpoint": "level-specific path or digest",
                "scaler": "level-specific path or digest",
            },
        },
        "forbidden_primary_input": (
            "State forecasts produced by applying an Airport-trained shared checkpoint "
            "or by summing Airport forecasts"
        ),
    }


def build_spec(period_audit: dict[str, Any], hierarchy_audit: dict[str, Any]) -> dict[str, Any]:
    return {
        "experiment": "Low-rank MinT confirmatory experiment",
        "design_version": DESIGN_VERSION,
        "source_notion": NOTION_SOURCE,
        "positioning": (
            "Diagonal-plus-low-rank covariance is evaluated as a regularized MinT "
            "representation, not merely as a compressed Full MinT approximation."
        ),
        "primary_estimand": "Airport WAPE(LR8) - Airport WAPE(MinT Shrink)",
        "non_inferiority_margin": PRIMARY_NONINFERIORITY_MARGIN,
        "non_inferiority_sensitivity_margins": list(
            SENSITIVITY_NONINFERIORITY_MARGINS
        ),
        "historical_shrink_gain": HISTORICAL_SHRINK_GAIN,
        "effect_preservation": {
            "primary": 0.80,
            "strict_sensitivity": 0.90,
            "relaxed_sensitivity": 0.50,
            "adaptive_95_95_rule": {
                "M1_at_least_0.001": "retain 0.0002",
                "M1_between_0_and_0.001": "use 0.2 * M1",
                "M1_at_most_0": "do not use effect-preservation non-inferiority as primary",
                "locked_test_excluded": True,
            },
        },
        "success_rule": "upper endpoint of paired two-sided 95% CI < effective primary margin",
        "secondary_success": {
            "representation_reduction_minimum": 0.70,
            "condition_number_improvement_vs_shrink_minimum": 10.0,
            "coherence_tolerance": 1e-8,
            "woodbury_dense_equivalence_required": True,
        },
        "periods": {name: asdict(period) for name, period in PERIODS.items()},
        "temporal_audit": period_audit,
        "forecast_protocol": {
            "input_length": 364,
            "horizon": HORIZON,
            "origin_stride_days": ORIGIN_STRIDE_DAYS,
            "origin_weekday": "Sunday",
            "seeds": list(SEEDS),
        },
        "hierarchy": hierarchy_audit,
        "covariance": {
            "primary_mode": "horizon-grouped",
            "horizon_groups": {key: list(value) for key, value in HORIZON_GROUPS.items()},
            "pooled_sensitivity": [1, 28],
            "lead_specific_role": "supplementary",
            "primary_rank": PRIMARY_RANK,
            "secondary_ranks": list(SECONDARY_RANKS),
            "calibration_only_rank_grid": list(CALIBRATION_RANK_GRID),
            "condition_matched_ridge_targets": list(RIDGE_CONDITION_TARGETS),
        },
        "methods": list(PRIMARY_METHODS),
        "metrics": {
            "primary": "Airport WAPE",
            "secondary": ["State WAPE", "Overall WAPE", "MAE", "RMSE", "Bias"],
            "decision": [
                "reconciliation gain",
                "negative-transfer rate",
                "mean worsening",
                "worst origin",
                "by horizon group",
            ],
            "matrix": [
                "explained spectral variance",
                "relative Frobenius error",
                "diagonal reconstruction",
                "condition number",
                "projection error",
                "coherent forecast effect error",
            ],
        },
        "bootstrap": {
            "type": "paired circular moving-block over weekly origins",
            "primary_block_origins": 4,
            "block_length_sensitivity": list(BOOTSTRAP_BLOCK_LENGTHS[1:]),
            "confidence_levels": list(BOOTSTRAP_CONFIDENCE_LEVELS),
            "repetitions": BOOTSTRAP_REPETITIONS,
            "recompute_wape_numerator_and_denominator": True,
            "primary_comparisons": ["LR8 - Shrink", "LR8 - Base"],
            "secondary_comparisons": ["LR16 - Shrink", "Shrink - Base"],
        },
        "locked_test_policy": (
            "No rank, margin, grouping, threshold, or method selection may use locked-test outcomes."
        ),
        "artifact_contract": forecast_contract(),
    }


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_(none)_"
    values = frame.astype(str)
    header = "| " + " | ".join(values.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(values.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in values.to_numpy()]
    return "\n".join([header, separator, *rows])


def report_text(
    spec: dict[str, Any],
    artifact_audit: pd.DataFrame,
    blockers: list[str],
    execution_plan: pd.DataFrame,
    observed: dict[str, dict[str, Any]],
) -> str:
    primary = artifact_audit.loc[artifact_audit["primary_required"], ["artifact", "status", "issues"]]
    core = execution_plan.loc[execution_plan["phase"].le(2)]
    phase3 = execution_plan.loc[execution_plan["phase"].eq(3)]
    full = execution_plan
    eta_rows = pd.DataFrame(
        [
            {
                "Scope": "Core confirmatory (phases 1-2)",
                "GPU wall-clock low": f"{core['gpu_minutes_low'].sum():.0f} min",
                "GPU wall-clock high": f"{core['gpu_minutes_high'].sum():.0f} min",
            },
            {
                "Scope": "Core + robustness (phases 1-3)",
                "GPU wall-clock low": f"{(core['gpu_minutes_low'].sum() + phase3['gpu_minutes_low'].sum()):.0f} min",
                "GPU wall-clock high": f"{(core['gpu_minutes_high'].sum() + phase3['gpu_minutes_high'].sum()):.0f} min",
            },
            {
                "Scope": "All phases including n=5000 benchmark",
                "GPU wall-clock low": f"{full['gpu_minutes_low'].sum():.0f} min",
                "GPU wall-clock high": f"{full['gpu_minutes_high'].sum():.0f} min",
            },
        ]
    )
    observed_rows = pd.DataFrame(
        [
            {
                "Run": name,
                "Observed total seconds": round(float(detail["total_seconds"]), 2),
                "Device/context": detail["device"],
            }
            for name, detail in observed.items()
        ]
    )
    blocker_lines = "\n".join(f"- {value}" for value in blockers) or "- None"
    return f"""# Low-rank MinT Confirmatory Experiment — Preflight

Source: [{NOTION_SOURCE}]({NOTION_SOURCE})  
Design version: {DESIGN_VERSION}

## Outcome

The experiment design is materialized, but the confirmatory run is **not ready** while independently trained State and Airport DLinear OOS artifacts are absent. Existing shared-checkpoint State transfer forecasts are pilot-only and are explicitly forbidden by the artifact contract.

## Pre-registered Primary Decision

- Estimand: `{spec['primary_estimand']}`
- Non-inferiority margin: `{spec['non_inferiority_margin']}`
- Decision: `{spec['success_rule']}`
- Bootstrap: paired circular moving-block, 10,000 repetitions; primary block 4 origins; sensitivity blocks 8 and 13
- Confidence intervals: two-sided 95% primary and two-sided 99% sensitivity
- Margin sensitivity: 0.0001 (strict), 0.0002 (primary), 0.0005 (relaxed)
- Locked test is excluded from rank, grouping, margin, and method selection.

## Temporal Design

- Train: {PERIODS['base_train'].start} to {PERIODS['base_train'].end}
- Validation: {PERIODS['base_validation'].start} to {PERIODS['base_validation'].end}
- Covariance calibration targets: {PERIODS['covariance_calibration_targets'].start} to {PERIODS['covariance_calibration_targets'].end}
- Locked-test targets: {PERIODS['locked_test_targets'].start} to {PERIODS['locked_test_targets'].end}
- Calibration origins: {spec['temporal_audit']['calibration_origin_start']} to {spec['temporal_audit']['calibration_origin_end']} ({spec['temporal_audit']['calibration_origins']})
- Locked-test origins: {spec['temporal_audit']['locked_test_origin_start']} to {spec['temporal_audit']['locked_test_origin_end']} ({spec['temporal_audit']['locked_test_origins']})
- Maximum calibration target: {spec['temporal_audit']['maximum_calibration_target']}
- Minimum locked-test target: {spec['temporal_audit']['minimum_locked_test_target']}
- Target overlap: 0

## Hierarchy Audit

- Primary: {spec['hierarchy']['primary_node_count']} nodes × {spec['hierarchy']['airport_count']} bottom nodes; S={spec['hierarchy']['primary_s_shape']}
- Full robustness: {spec['hierarchy']['full_node_count']} nodes × {spec['hierarchy']['airport_count']} bottom nodes; S={spec['hierarchy']['full_s_shape']}
- LR8 representation reduction at n=98: {spec['hierarchy']['primary_representation']['low_rank_8_reduction']:.2%}

## Primary Artifact Readiness

{markdown_table(primary)}

### Blocking Items

{blocker_lines}

## Runtime Estimate

{markdown_table(eta_rows)}

These are sequential GPU wall-clock bands with I/O and validation allowance. CPU-only model training is not calibrated in this repository and can take several times longer. The current session could not access the GPU, so the estimates use historical completed-run metadata rather than a fresh benchmark.

The table is compute/runtime only. From the current repository state, implementing and validating the missing independent level-specific forecast producer and the confirmatory analysis runner is a separate engineering estimate of roughly 2–4 hours. This design/preflight script does not bypass that missing implementation.

### Observed Repository Timing Basis

{markdown_table(observed_rows)}

## Execution Order

{markdown_table(execution_plan[['order', 'phase', 'task', 'deliverable', 'gpu_minutes_low', 'gpu_minutes_high']])}

## Gate Before Any Locked-Test Evaluation

1. Every primary `run_config.json` must declare `independently_trained=true` and the matching hierarchy level.
2. Every file must follow L364/H28/stride7 and the exact pre-registered periods.
3. Calibration target windows must end before the first locked-test target.
4. Rank and horizon-group choices must be frozen using calibration information only.
5. Only after these checks pass may the locked-test metrics and bootstrap decision be computed.
"""


def write_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)


def main() -> int:
    args = parse_args()
    period_audit = validate_period_design()
    channels, legacy_config = load_legacy_channels(args.legacy_dlinear_root)
    hierarchy_audit = audit_hierarchy(args.hierarchy_nodes, channels)
    spec = build_spec(period_audit, hierarchy_audit)
    matrix = pd.DataFrame(asdict(row) for row in build_experiment_matrix())
    if args.phase != "all":
        selected_matrix = matrix.loc[matrix["phase"].eq(int(args.phase))].copy()
    else:
        selected_matrix = matrix.copy()

    artifact_audit, blockers = audit_forecast_artifacts(args.forecast_root)
    observed = observed_training_times(PROJECT_ROOT)
    execution_plan = pd.DataFrame(build_execution_plan(observed))
    if args.phase != "all":
        execution_plan = execution_plan.loc[
            execution_plan["phase"].eq(int(args.phase))
        ].copy()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(spec, args.output_dir / "experiment_spec.json")
    matrix.to_csv(args.output_dir / "experiment_matrix_full.csv", index=False)
    selected_matrix.to_csv(args.output_dir / "experiment_matrix_selected.csv", index=False)
    artifact_audit.to_csv(args.output_dir / "forecast_artifact_audit.csv", index=False)
    execution_plan.to_csv(args.output_dir / "execution_plan.csv", index=False)
    write_json(
        {
            "design_ready": True,
            "confirmatory_run_ready": not blockers,
            "primary_blocker_count": len(blockers),
            "primary_blockers": blockers,
            "legacy_airport_artifact": {
                "available": True,
                "channel_count": len(channels),
                "periods": legacy_config["metadata"].get("calendar_ranges"),
                "eligible_for_confirmatory_primary": False,
                "reason": "legacy split and no independently trained State counterpart",
            },
            "temporal_validation": period_audit,
            "hierarchy_validation": hierarchy_audit,
            "observed_runtime_basis": observed,
        },
        args.output_dir / "preflight_audit.json",
    )
    (args.output_dir / "preflight_report.md").write_text(
        report_text(spec, artifact_audit, blockers, execution_plan, observed),
        encoding="utf-8",
    )

    print(f"Design artifacts: {args.output_dir}")
    print(f"Primary hierarchy: {hierarchy_audit['primary_s_shape']}")
    print(f"Full hierarchy: {hierarchy_audit['full_s_shape']}")
    print(f"Strict calibration/test separation: {period_audit['strict_target_separation']}")
    print(f"Primary artifact blockers: {len(blockers)}")
    if blockers:
        print("Confirmatory run status: BLOCKED (independent forecast artifacts required)")
    else:
        print("Confirmatory run status: READY")
    return 2 if args.strict and blockers else 0


if __name__ == "__main__":
    raise SystemExit(main())
