#!/usr/bin/env python3
"""Compare eight forecasters on the minimally cleaned 336-Airport raw panel.

The experiment intentionally retains every Airport present in the annual
EUROCONTROL source files.  The only row-level cleaning is parsing required
fields and removing exact duplicate rows.  A complete daily tensor is needed
by the forecasting models, so missing *inputs* are filled causally (weekly
carry-forward, then last value, then zero before the first observation).
Imputed targets are never used for fitting, validation, or scoring: every loss
and metric is masked by the original-observation indicator.

Registered protocol
-------------------
* Base train targets: 2016-01-01 -- 2021-12-31
* Validation targets: 2022-01-01 -- 2022-12-31
* Locked test targets: 2025-01-01 -- 2026-03-31
* Input / horizon: 364 / 28 days
* Weekly forecast origins and three learned-model seeds
* Models: Seasonal Naive, ETS(A,N,A), Ridge, XGBoost, LightGBM,
  DLinear, TimeMixer, and OLinear

Examples
--------
    python scripts/evaluation/run_original_336_airport_comparison.py --stage estimate
    python scripts/evaluation/run_original_336_airport_comparison.py --stage prepare
    python scripts/evaluation/run_original_336_airport_comparison.py --stage train --device cuda
    python scripts/evaluation/run_original_336_airport_comparison.py --stage analyze
    python scripts/evaluation/run_original_336_airport_comparison.py --stage all --device cuda
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.linear_model import Ridge
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(PROJECT_ROOT))

from src.module import ModelConfig, build_model  # noqa: E402


ALL_MODELS = (
    "seasonal_naive",
    "ets",
    "ridge",
    "xgboost",
    "lightgbm",
    "dlinear",
    "timemixer",
    "olinear",
)
BASELINE_MODELS = ("seasonal_naive", "ets")
CLASSICAL_MODELS = ("ridge", "xgboost", "lightgbm")
NEURAL_MODELS = ("dlinear", "timemixer", "olinear")
DISPLAY_NAMES = {
    "seasonal_naive": "Seasonal Naive",
    "ets": "ETS(A,N,A)",
    "ridge": "Ridge",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "dlinear": "DLinear",
    "timemixer": "TimeMixer",
    "olinear": "OLinear",
}
SEEDS = (2021, 2022, 2023)
ETS_GRID = (0.01, 0.03, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90)
HORIZON_GROUPS = {
    "1-7": (1, 7),
    "8-14": (8, 14),
    "15-21": (15, 21),
    "22-28": (22, 28),
}


@dataclass(frozen=True)
class Period:
    start: str
    end: str


PERIODS = {
    "base_train": Period("2016-01-01", "2021-12-31"),
    "base_validation": Period("2022-01-01", "2022-12-31"),
    "covariance_calibration_targets": Period("2023-01-01", "2024-12-31"),
    "locked_test_targets": Period("2025-01-01", "2026-03-31"),
}

DEFAULT_RAW_GLOB = str(
    PROJECT_ROOT
    / "data"
    / "raw"
    / "EUROCONTROL"
    / "airport_traffic"
    / "airport_traffic_*.csv"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT / "outputs" / "forecasting" / "original_336_airport_comparison"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("estimate", "prepare", "train", "analyze", "all"), default="all"
    )
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(ALL_MODELS))
    parser.add_argument("--raw-glob", default=DEFAULT_RAW_GLOB)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--seq-len", type=int, default=364)
    parser.add_argument("--horizon", type=int, default=28)
    parser.add_argument("--train-stride", type=int, default=7)
    parser.add_argument("--validation-stride", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--tree-learning-rate", type=float, default=0.03)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--basis-stride", type=int, default=7)
    parser.add_argument("--save-prediction-csv", action="store_true")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if len(args.models) != len(set(args.models)):
        parser.error("--models contains duplicates")
    if not args.seeds or len(args.seeds) != len(set(args.seeds)):
        parser.error("--seeds must contain at least one unique seed")
    for name in ("seq_len", "horizon", "train_stride", "validation_stride", "epochs"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.seq_len < 364:
        parser.error("--seq-len must be at least 364 for the registered feature set")
    if args.horizon != 28:
        parser.error("the registered comparison requires --horizon 28")
    return args


def json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def causal_fill(values: np.ndarray) -> np.ndarray:
    """Fill missing inputs using past information only."""
    raw = np.asarray(values, dtype=np.float64)
    filled = np.zeros_like(raw)
    observed = np.isfinite(raw)
    first = np.full(raw.shape[1], raw.shape[0] + 1, dtype=int)
    for channel in range(raw.shape[1]):
        positions = np.flatnonzero(observed[:, channel])
        if len(positions):
            first[channel] = int(positions[0])
    for index in range(raw.shape[0]):
        current = observed[index]
        filled[index, current] = raw[index, current]
        missing = ~current
        if not missing.any():
            continue
        weekly = missing & (index >= 7) & (first <= index - 7)
        if weekly.any():
            filled[index, weekly] = filled[index - 7, weekly]
        previous = missing & ~weekly & (index > 0) & (first < index)
        if previous.any():
            filled[index, previous] = filled[index - 1, previous]
        # Remaining cells are before a series' first observation and stay zero.
    if not np.isfinite(filled).all() or (filled < 0).any():
        raise ValueError("Causally filled panel contains invalid traffic values.")
    return filled


def load_raw_panel(raw_glob: str) -> tuple[pd.DatetimeIndex, list[str], np.ndarray, dict[str, Any]]:
    paths = [Path(path) for path in sorted(glob.glob(raw_glob))]
    if not paths:
        raise FileNotFoundError(f"No annual source files match: {raw_glob}")
    columns = ["FLT_DATE", "APT_ICAO", "FLT_TOT_1"]
    raw = pd.concat(
        [pd.read_csv(path, usecols=columns, low_memory=False) for path in paths],
        ignore_index=True,
    )
    input_rows = len(raw)
    raw["FLT_DATE"] = pd.to_datetime(raw["FLT_DATE"], errors="coerce").dt.normalize()
    raw["APT_ICAO"] = raw["APT_ICAO"].astype("string").str.strip()
    raw["FLT_TOT_1"] = pd.to_numeric(raw["FLT_TOT_1"], errors="coerce")
    if raw[columns].isna().any().any():
        raise ValueError("Required raw fields contain missing or unparsable values.")
    if (raw["FLT_TOT_1"] < 0).any():
        raise ValueError("Raw traffic contains negative values.")
    exact_duplicates = int(raw.duplicated().sum())
    raw = raw.drop_duplicates().copy()
    duplicate_keys = int(raw.duplicated(["FLT_DATE", "APT_ICAO"]).sum())
    if duplicate_keys:
        raise ValueError(
            f"Found {duplicate_keys} conflicting date-Airport keys after exact deduplication."
        )
    airports = sorted(raw["APT_ICAO"].astype(str).unique().tolist())
    dates = pd.date_range(raw["FLT_DATE"].min(), raw["FLT_DATE"].max(), freq="D")
    wide = raw.pivot(index="FLT_DATE", columns="APT_ICAO", values="FLT_TOT_1").reindex(
        index=dates, columns=airports
    )
    values = wide.to_numpy(dtype=np.float64)
    observed = np.isfinite(values)
    train = PERIODS["base_train"]
    train_date_mask = dates.to_series(index=dates).between(train.start, train.end).to_numpy()
    train_counts = observed[train_date_mask].sum(axis=0)
    test_origins = purged_weekly_origins(PERIODS["locked_test_targets"], horizon=28)
    positions = pd.Series(np.arange(len(dates)), index=dates)
    test_target_positions = np.concatenate(
        [np.arange(int(positions.loc[o]), int(positions.loc[o]) + 28) for o in test_origins]
    )
    test_counts = observed[test_target_positions].sum(axis=0)
    audit = {
        "raw_files": len(paths),
        "raw_input_rows": int(input_rows),
        "exact_duplicate_rows_removed": exact_duplicates,
        "rows_after_minimal_cleaning": int(len(raw)),
        "date_airport_conflicts_after_deduplication": duplicate_keys,
        "airport_count": len(airports),
        "date_start": str(dates.min().date()),
        "date_end": str(dates.max().date()),
        "calendar_days": len(dates),
        "panel_cells": int(values.size),
        "observed_cells": int(observed.sum()),
        "missing_input_cells": int((~observed).sum()),
        "observed_fraction": float(observed.mean()),
        "airports_without_base_train_observations": [
            airports[index] for index in np.flatnonzero(train_counts == 0)
        ],
        "airports_without_locked_test_targets": [
            airports[index] for index in np.flatnonzero(test_counts == 0)
        ],
        "forecast_airport_count": len(airports),
        "scorable_locked_test_airport_count": int((test_counts > 0).sum()),
        "input_fill": "causal weekly carry-forward, then last value, then pre-start zero",
        "target_policy": "original observations only; imputed targets masked from loss and metrics",
    }
    if len(airports) != 336:
        raise ValueError(f"Registered experiment expects 336 Airports, found {len(airports)}.")
    return dates, airports, values, audit


def purged_weekly_origins(period: Period, *, horizon: int) -> pd.DatetimeIndex:
    anchor = pd.Timestamp(PERIODS["covariance_calibration_targets"].start)
    start = pd.Timestamp(period.start)
    first = anchor + pd.Timedelta(days=math.ceil((start - anchor).days / 7) * 7)
    latest = pd.Timestamp(period.end) - pd.Timedelta(days=horizon - 1)
    return pd.date_range(first, latest, freq="7D") if first <= latest else pd.DatetimeIndex([])


def interval_origins(
    dates: pd.DatetimeIndex,
    period: Period,
    *,
    seq_len: int,
    horizon: int,
    stride: int,
) -> np.ndarray:
    first = max(seq_len, int(dates.searchsorted(pd.Timestamp(period.start))))
    last = min(
        len(dates) - horizon,
        int(dates.searchsorted(pd.Timestamp(period.end), side="right")) - horizon,
    )
    if first > last:
        return np.empty(0, dtype=int)
    return np.arange(first, last + 1, stride, dtype=int)


def positions_for_dates(dates: pd.DatetimeIndex, origins: Iterable[pd.Timestamp]) -> np.ndarray:
    lookup = pd.Series(np.arange(len(dates)), index=dates)
    result = []
    for origin in origins:
        if origin not in lookup.index:
            raise ValueError(f"Origin is outside the raw calendar: {origin}")
        result.append(int(lookup.loc[origin]))
    return np.asarray(result, dtype=int)


def scaler_from_observed_train(
    dates: pd.DatetimeIndex, values: np.ndarray, airports: list[str]
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    period = PERIODS["base_train"]
    selected = values[(dates >= period.start) & (dates <= period.end)]
    global_observed = selected[np.isfinite(selected)]
    global_mean = float(global_observed.mean())
    global_scale = float(global_observed.std())
    means = np.full(selected.shape[1], global_mean, dtype=np.float64)
    scales = np.full(selected.shape[1], global_scale, dtype=np.float64)
    counts = np.isfinite(selected).sum(axis=0)
    for channel in range(selected.shape[1]):
        observed = selected[:, channel][np.isfinite(selected[:, channel])]
        if len(observed):
            means[channel] = float(observed.mean())
            candidate = float(observed.std())
            scales[channel] = candidate if candidate > 1e-6 else 1.0
    table = pd.DataFrame(
        {
            "airport": airports,
            "base_train_observed_cells": counts,
            "mean": means,
            "scale": scales,
            "cold_start_global_scaler": counts == 0,
        }
    )
    return means, scales, table


def build_q_matrix(series: np.ndarray, length: int, stride: int) -> tuple[np.ndarray, int, float]:
    covariance_sum = np.zeros((length, length), dtype=np.float64)
    valid_channels = 0
    for channel in range(series.shape[1]):
        vector = np.asarray(series[:, channel], dtype=np.float64)
        if np.var(vector) <= 1e-8:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(vector, length)[::stride]
        centered = windows - windows.mean(axis=0, keepdims=True)
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        diagonal = np.diag(covariance)
        if not np.isfinite(covariance).all() or np.any(diagonal <= 1e-8):
            continue
        inverse_std = 1.0 / np.sqrt(diagonal)
        covariance_sum += inverse_std[:, None] * covariance * inverse_std[None, :]
        valid_channels += 1
    if valid_channels == 0:
        raise RuntimeError(f"No valid channels were available for the OLinear length-{length} basis.")
    correlation = covariance_sum / valid_channels
    correlation = 0.5 * (correlation + correlation.T)
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    q = eigenvectors[:, np.argsort(eigenvalues)[::-1]].T.astype(np.float32)
    error = float(np.max(np.abs(q @ q.T - np.eye(length, dtype=np.float32))))
    if error > 1e-4:
        raise RuntimeError(f"OLinear basis is not orthogonal: {error:.3e}")
    return q, valid_channels, error


def prepared_paths(args: argparse.Namespace) -> dict[str, Path]:
    root = args.output_root / "prepared"
    return {
        "root": root,
        "panel": root / "panel.npz",
        "metadata": root / "metadata.json",
        "scaler": root / "scaler_statistics.csv",
        "coverage": root / "coverage_by_airport.csv",
        "q_input": root / f"olinear_q_input_L{args.seq_len}.npy",
        "q_output": root / f"olinear_q_output_T{args.horizon}.npy",
    }


def prepare(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    dates, airports, raw_values, audit = load_raw_panel(args.raw_glob)
    observed = np.isfinite(raw_values)
    filled = causal_fill(raw_values)
    means, scales, scaler = scaler_from_observed_train(dates, raw_values, airports)
    scaled = ((filled - means[None, :]) / scales[None, :]).astype(np.float32)
    train_period = PERIODS["base_train"]
    train_selected = scaled[(dates >= train_period.start) & (dates <= train_period.end)]
    paths = prepared_paths(args)
    paths["root"].mkdir(parents=True, exist_ok=True)
    q_input, input_channels, input_error = build_q_matrix(
        train_selected, args.seq_len, args.basis_stride
    )
    q_output, output_channels, output_error = build_q_matrix(
        train_selected, args.horizon, args.basis_stride
    )
    np.save(paths["q_input"], q_input)
    np.save(paths["q_output"], q_output)
    np.savez_compressed(
        paths["panel"],
        dates=dates.to_numpy(dtype="datetime64[ns]"),
        airports=np.asarray(airports),
        raw_values=raw_values.astype(np.float32),
        observed=observed,
        filled=filled.astype(np.float32),
        scaled=scaled,
        means=means.astype(np.float32),
        scales=scales.astype(np.float32),
    )
    scaler.to_csv(paths["scaler"], index=False)
    coverage = pd.DataFrame(
        {
            "airport": airports,
            "all_observed_cells": observed.sum(axis=0),
            "all_observed_fraction": observed.mean(axis=0),
        }
    )
    for name, period in PERIODS.items():
        selected = (dates >= period.start) & (dates <= period.end)
        coverage[f"{name}_observed_cells"] = observed[selected].sum(axis=0)
        coverage[f"{name}_calendar_days"] = int(selected.sum())
        coverage[f"{name}_observed_fraction"] = observed[selected].mean(axis=0)
    coverage.to_csv(paths["coverage"], index=False)
    metadata = {
        "experiment": "original_336_airport_comparison",
        "periods": {name: asdict(period) for name, period in PERIODS.items()},
        "seq_len": args.seq_len,
        "horizon": args.horizon,
        "train_stride": args.train_stride,
        "validation_stride": args.validation_stride,
        "airports": airports,
        "raw_audit": audit,
        "olinear_basis": {
            "basis_stride": args.basis_stride,
            "input_valid_channels": input_channels,
            "output_valid_channels": output_channels,
            "input_orthogonality_max_error": input_error,
            "output_orthogonality_max_error": output_error,
        },
        "artifacts": {
            "panel_sha256": sha256_file(paths["panel"]),
            "q_input_sha256": sha256_file(paths["q_input"]),
            "q_output_sha256": sha256_file(paths["q_output"]),
        },
        "prepare_seconds": time.perf_counter() - started,
    }
    json_write(paths["metadata"], metadata)
    print(
        f"prepared airports={len(airports)} observed={observed.sum():,}/{observed.size:,} "
        f"missing_inputs={(~observed).sum():,} seconds={metadata['prepare_seconds']:.1f}",
        flush=True,
    )


def load_prepared(args: argparse.Namespace) -> dict[str, Any]:
    paths = prepared_paths(args)
    if not paths["panel"].is_file() or not paths["metadata"].is_file():
        raise FileNotFoundError("Prepared panel is missing; run --stage prepare first.")
    with np.load(paths["panel"], allow_pickle=False) as payload:
        panel = {key: payload[key] for key in payload.files}
    panel["dates"] = pd.DatetimeIndex(panel["dates"])
    panel["airports"] = panel["airports"].astype(str).tolist()
    panel["metadata"] = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    if len(panel["airports"]) != 336:
        raise ValueError("Prepared panel no longer contains the registered 336 Airports.")
    return panel


def calendar_marks(dates: pd.DatetimeIndex) -> np.ndarray:
    return np.column_stack(
        [
            (dates.month.to_numpy() - 1) / 11.0,
            (dates.day.to_numpy() - 1) / 30.0,
            dates.dayofweek.to_numpy() / 6.0,
            (dates.dayofyear.to_numpy() - 1) / 365.0,
        ]
    ).astype(np.float32)


def stack_windows(values: np.ndarray, positions: np.ndarray, before: int, after: int) -> np.ndarray:
    return np.stack([values[position - before : position + after] for position in positions])


def build_classical_design(
    scaled: np.ndarray,
    observed: np.ndarray,
    dates: pd.DatetimeIndex,
    positions: np.ndarray,
    *,
    seq_len: int,
    horizon: int,
) -> sparse.csr_matrix:
    history = stack_windows(scaled, positions, seq_len, 0).astype(np.float32)
    history_observed = stack_windows(observed, positions, seq_len, 0)
    origins, _, channels = history.shape
    lag_days = (1, 2, 3, 7, 14, 21, 28, 56, 84, 182, 364)
    lag_values = np.stack([history[:, -lag, :] for lag in lag_days], axis=-1)
    lag_masks = np.stack([history_observed[:, -lag, :] for lag in lag_days], axis=-1).astype(
        np.float32
    )
    rolling_values = []
    rolling_coverage = []
    for width in (7, 28, 91, 364):
        window = history[:, -width:, :]
        rolling_values.extend((window.mean(axis=1), window.std(axis=1)))
        rolling_coverage.append(history_observed[:, -width:, :].mean(axis=1))
    trend = (
        history[:, -28:, :].mean(axis=1) - history[:, -56:-28, :].mean(axis=1)
    )[..., None]
    fixed = np.concatenate(
        [
            lag_values,
            np.stack(rolling_values, axis=-1),
            trend,
            lag_masks,
            np.stack(rolling_coverage, axis=-1),
        ],
        axis=-1,
    )
    fixed = np.repeat(fixed[:, :, None, :], horizon, axis=2)
    target_marks = np.stack(
        [calendar_marks(dates[position : position + horizon]) for position in positions]
    )
    target_marks = np.repeat(target_marks[:, None, :, :], channels, axis=1)
    lead = np.broadcast_to(
        np.linspace(1.0 / horizon, 1.0, horizon, dtype=np.float32)[None, None, :, None],
        (origins, channels, horizon, 1),
    )
    numeric = np.concatenate([fixed, target_marks, lead], axis=-1).reshape(
        origins * channels * horizon, -1
    )
    node_codes = np.tile(np.repeat(np.arange(channels), horizon), origins)
    row = np.arange(len(node_codes))
    node_one_hot = sparse.csr_matrix(
        (np.ones(len(row), dtype=np.float32), (row, node_codes)),
        shape=(len(row), channels),
    )
    return sparse.hstack([sparse.csr_matrix(numeric), node_one_hot], format="csr")


def flattened_targets(
    scaled: np.ndarray, observed: np.ndarray, positions: np.ndarray, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    y = np.stack([scaled[position : position + horizon] for position in positions])
    mask = np.stack([observed[position : position + horizon] for position in positions])
    return y.transpose(0, 2, 1).reshape(-1), mask.transpose(0, 2, 1).reshape(-1)


def make_classical_estimator(model: str, args: argparse.Namespace, seed: int) -> Any:
    if model == "ridge":
        return Ridge(alpha=args.ridge_alpha, solver="lsqr")
    if model == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            objective="reg:squarederror",
            n_estimators=args.n_estimators,
            learning_rate=args.tree_learning_rate,
            max_depth=args.max_depth,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=args.n_jobs,
            tree_method="hist",
        )
    if model == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            objective="regression",
            n_estimators=args.n_estimators,
            learning_rate=args.tree_learning_rate,
            max_depth=args.max_depth,
            num_leaves=min(63, 2 ** max(1, args.max_depth)),
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=args.n_jobs,
            verbosity=-1,
        )
    raise ValueError(model)


def artifact_dir(args: argparse.Namespace, model: str, seed: int | str) -> Path:
    return args.output_root / "runs" / model / f"seed_{seed}"


def save_forecast(
    destination: Path,
    forecast: np.ndarray,
    positions: np.ndarray,
    panel: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination / "forecast.npz",
        forecast=np.asarray(forecast, dtype=np.float32),
        origin_positions=positions,
    )
    if args.save_prediction_csv:
        actual = np.stack(
            [panel["raw_values"][position : position + args.horizon] for position in positions]
        )
        observed = np.stack(
            [panel["observed"][position : position + args.horizon] for position in positions]
        )
        origins, horizon, channels = forecast.shape
        target_dates = np.stack(
            [panel["dates"][position : position + horizon].to_numpy() for position in positions]
        )
        frame = pd.DataFrame(
            {
                "airport": np.tile(np.asarray(panel["airports"]), origins * horizon),
                "origin_date": np.repeat(panel["dates"][positions].to_numpy(), horizon * channels),
                "target_date": np.repeat(target_dates[:, :, None], channels, axis=2).reshape(-1),
                "lead": np.tile(np.repeat(np.arange(1, horizon + 1), channels), origins),
                "actual": actual.reshape(-1),
                "forecast": forecast.reshape(-1),
                "target_observed": observed.reshape(-1),
            }
        )
        frame.to_csv(destination / "predictions.csv.gz", index=False, compression="gzip")


def test_positions(args: argparse.Namespace, panel: dict[str, Any]) -> np.ndarray:
    origins = purged_weekly_origins(PERIODS["locked_test_targets"], horizon=args.horizon)
    return positions_for_dates(panel["dates"], origins)


def ets_additive_no_trend(
    histories: np.ndarray, horizon: int, alpha: float, gamma: float, season_length: int = 7
) -> np.ndarray:
    values = np.asarray(histories, dtype=np.float64)
    first_season = values[:, :season_length, :]
    level = first_season.mean(axis=1)
    seasonal = first_season - level[:, None, :]
    for index in range(season_length, values.shape[1]):
        slot = index % season_length
        previous = seasonal[:, slot, :].copy()
        observation = values[:, index, :]
        new_level = alpha * (observation - previous) + (1.0 - alpha) * level
        seasonal[:, slot, :] = gamma * (observation - new_level) + (1.0 - gamma) * previous
        level = new_level
    output = np.empty((values.shape[0], horizon, values.shape[2]), dtype=np.float64)
    next_slot = values.shape[1] % season_length
    for lead in range(horizon):
        output[:, lead, :] = level + seasonal[:, (next_slot + lead) % season_length, :]
    return output


def masked_metrics(actual: np.ndarray, forecast: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    selected = np.asarray(mask, dtype=bool) & np.isfinite(actual) & np.isfinite(forecast)
    n = int(selected.sum())
    if n == 0:
        return {"n": 0, "MAE": np.nan, "RMSE": np.nan, "WAPE": np.nan, "BIAS": np.nan}
    truth = np.asarray(actual, dtype=np.float64)[selected]
    predicted = np.asarray(forecast, dtype=np.float64)[selected]
    error = predicted - truth
    denominator = float(np.abs(truth).sum())
    return {
        "n": n,
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.square(error).mean())),
        "WAPE": float(np.abs(error).sum() / denominator) if denominator > 0 else np.nan,
        "BIAS": float(error.mean()),
    }


def train_baselines(args: argparse.Namespace, panel: dict[str, Any]) -> None:
    selected = [model for model in args.models if model in BASELINE_MODELS]
    if not selected:
        return
    positions = test_positions(args, panel)
    histories = stack_windows(panel["filled"], positions, args.seq_len, 0)
    if "seasonal_naive" in selected:
        destination = artifact_dir(args, "seasonal_naive", "deterministic")
        if not (args.resume and (destination / "forecast.npz").is_file()):
            forecast = np.tile(histories[:, -7:, :], (1, math.ceil(args.horizon / 7), 1))[
                :, : args.horizon
            ]
            save_forecast(destination, np.maximum(forecast, 0.0), positions, panel, args)
            json_write(destination / "run_config.json", {"model": "seasonal_naive", "period": 7})
    if "ets" in selected:
        destination = artifact_dir(args, "ets", "deterministic")
        if args.resume and (destination / "forecast.npz").is_file():
            return
        validation_positions = interval_origins(
            panel["dates"],
            PERIODS["base_validation"],
            seq_len=args.seq_len,
            horizon=args.horizon,
            stride=args.validation_stride,
        )
        validation_history = stack_windows(
            panel["filled"], validation_positions, args.seq_len, 0
        )
        validation_actual = stack_windows(
            panel["raw_values"], validation_positions, 0, args.horizon
        )
        validation_mask = stack_windows(
            panel["observed"], validation_positions, 0, args.horizon
        )
        grid_rows = []
        for alpha in ETS_GRID:
            for gamma in ETS_GRID:
                candidate = ets_additive_no_trend(
                    validation_history, args.horizon, alpha, gamma
                )
                grid_rows.append(
                    {"alpha": alpha, "gamma": gamma, **masked_metrics(validation_actual, candidate, validation_mask)}
                )
        grid = pd.DataFrame(grid_rows).sort_values(["WAPE", "RMSE", "MAE", "alpha", "gamma"])
        best = grid.iloc[0]
        forecast = ets_additive_no_trend(
            histories, args.horizon, float(best["alpha"]), float(best["gamma"])
        )
        save_forecast(destination, np.maximum(forecast, 0.0), positions, panel, args)
        grid.to_csv(destination / "validation_grid.csv", index=False)
        json_write(
            destination / "run_config.json",
            {"model": "ets", "variant": "ETS(A,N,A)", "alpha": best["alpha"], "gamma": best["gamma"]},
        )


def train_classical(args: argparse.Namespace, panel: dict[str, Any]) -> None:
    models = [model for model in args.models if model in CLASSICAL_MODELS]
    if not models:
        return
    train_positions = interval_origins(
        panel["dates"],
        PERIODS["base_train"],
        seq_len=args.seq_len,
        horizon=args.horizon,
        stride=args.train_stride,
    )
    locked_positions = test_positions(args, panel)
    print(
        f"classical_design train_origins={len(train_positions)} test_origins={len(locked_positions)}",
        flush=True,
    )
    train_design = build_classical_design(
        panel["scaled"], panel["observed"], panel["dates"], train_positions,
        seq_len=args.seq_len, horizon=args.horizon,
    )
    train_target, train_mask = flattened_targets(
        panel["scaled"], panel["observed"], train_positions, args.horizon
    )
    train_design = train_design[train_mask]
    train_target = train_target[train_mask]
    test_design = build_classical_design(
        panel["scaled"], panel["observed"], panel["dates"], locked_positions,
        seq_len=args.seq_len, horizon=args.horizon,
    )
    channels = len(panel["airports"])
    for model_name in models:
        for seed in args.seeds:
            destination = artifact_dir(args, model_name, seed)
            if args.resume and (destination / "forecast.npz").is_file():
                print(f"resume_skip model={model_name} seed={seed}", flush=True)
                continue
            seed_everything(seed)
            estimator = make_classical_estimator(model_name, args, seed)
            started = time.perf_counter()
            print(
                f"fit model={model_name} seed={seed} rows={train_design.shape[0]:,} "
                f"features={train_design.shape[1]}",
                flush=True,
            )
            estimator.fit(train_design, train_target)
            scaled_forecast = estimator.predict(test_design).reshape(
                len(locked_positions), channels, args.horizon
            ).transpose(0, 2, 1)
            forecast = scaled_forecast * panel["scales"][None, None, :] + panel["means"][None, None, :]
            forecast = np.maximum(forecast, 0.0)
            save_forecast(destination, forecast, locked_positions, panel, args)
            joblib.dump(estimator, destination / "model.joblib", compress=3)
            json_write(
                destination / "run_config.json",
                {
                    "model": model_name,
                    "seed": seed,
                    "training_rows_observed_only": len(train_target),
                    "training_origin_count": len(train_positions),
                    "input_missing_indicators": True,
                    "runtime_seconds": time.perf_counter() - started,
                },
            )
            del estimator, scaled_forecast, forecast
            gc.collect()
    del train_design, train_target, test_design
    gc.collect()


class MaskedWindowDataset(Dataset[tuple[Tensor, Tensor, Tensor]]):
    def __init__(
        self,
        scaled: np.ndarray,
        observed: np.ndarray,
        positions: np.ndarray,
        seq_len: int,
        horizon: int,
    ) -> None:
        self.scaled = scaled
        self.observed = observed
        self.positions = positions
        self.seq_len = seq_len
        self.horizon = horizon

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        position = int(self.positions[index])
        x = self.scaled[position - self.seq_len : position]
        y = self.scaled[position : position + self.horizon]
        mask = self.observed[position : position + self.horizon]
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask)


def forward_model(model: nn.Module, x: Tensor) -> Tensor:
    interface = getattr(model, "forecasting_interface", "encoder_only")
    if interface == "encoder_optional_marks":
        output = model(x, None)
    elif interface == "encoder_only":
        output = model(x)
    else:
        raise ValueError(f"Unsupported forecasting interface for this experiment: {interface}")
    if isinstance(output, tuple):
        output = output[0]
    return output


def neural_model(args: argparse.Namespace, name: str, channels: int, seed: int) -> nn.Module:
    params: dict[str, Any] = {}
    if name == "dlinear":
        params = {"individual": False}
    elif name == "timemixer":
        params = {
            "d_model": 16,
            "d_ff": 32,
            "e_layers": 3,
            "dropout": 0.1,
            "channel_independence": 1,
            "use_time_features": False,
        }
    elif name == "olinear":
        paths = prepared_paths(args)
        params = {
            "embed_size": 16,
            "d_model": 512,
            "d_ff": 512,
            "e_layers": 3,
            "dropout": 0.0,
            "activation": "gelu",
            "q_input_path": str(paths["q_input"]),
            "q_output_path": str(paths["q_output"]),
        }
    return build_model(
        ModelConfig(model_name=name, random_state=seed, params=params),
        input_size=channels,
        seq_len=args.seq_len,
        pred_len=args.horizon,
    )


def masked_mse(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    weights = mask.to(dtype=prediction.dtype)
    return (torch.square(prediction - target) * weights).sum() / weights.sum().clamp_min(1.0)


@torch.no_grad()
def evaluate_neural_loss(
    model: nn.Module, loader: DataLoader, device: torch.device, amp: bool
) -> float:
    model.eval()
    numerator = 0.0
    denominator = 0
    for x, y, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        with torch.autocast(device_type=device.type, enabled=amp):
            prediction = forward_model(model, x)
            weights = mask.to(dtype=prediction.dtype)
            numerator += float((torch.square(prediction - y) * weights).sum().item())
            denominator += int(mask.sum().item())
    return numerator / max(1, denominator)


@torch.no_grad()
def predict_neural(
    model: nn.Module, loader: DataLoader, device: torch.device, amp: bool
) -> np.ndarray:
    model.eval()
    chunks = []
    for x, _, _ in loader:
        with torch.autocast(device_type=device.type, enabled=amp):
            chunks.append(forward_model(model, x.to(device)).float().cpu().numpy())
    return np.concatenate(chunks)


def train_neural(args: argparse.Namespace, panel: dict[str, Any]) -> None:
    models = [model for model in args.models if model in NEURAL_MODELS]
    if not models:
        return
    device = select_device(args.device)
    amp = bool(args.amp and device.type == "cuda")
    train_positions = interval_origins(
        panel["dates"], PERIODS["base_train"], seq_len=args.seq_len,
        horizon=args.horizon, stride=args.train_stride,
    )
    validation_positions = interval_origins(
        panel["dates"], PERIODS["base_validation"], seq_len=args.seq_len,
        horizon=args.horizon, stride=args.validation_stride,
    )
    locked_positions = test_positions(args, panel)
    datasets = {
        "train": MaskedWindowDataset(panel["scaled"], panel["observed"], train_positions, args.seq_len, args.horizon),
        "validation": MaskedWindowDataset(panel["scaled"], panel["observed"], validation_positions, args.seq_len, args.horizon),
        "test": MaskedWindowDataset(panel["scaled"], panel["observed"], locked_positions, args.seq_len, args.horizon),
    }
    for model_name in models:
        for seed in args.seeds:
            destination = artifact_dir(args, model_name, seed)
            if args.resume and (destination / "forecast.npz").is_file():
                print(f"resume_skip model={model_name} seed={seed}", flush=True)
                continue
            destination.mkdir(parents=True, exist_ok=True)
            seed_everything(seed)
            generator = torch.Generator().manual_seed(seed)
            loaders = {
                name: DataLoader(
                    dataset,
                    batch_size=args.batch_size,
                    shuffle=name == "train",
                    generator=generator if name == "train" else None,
                    num_workers=args.num_workers,
                    pin_memory=device.type == "cuda",
                )
                for name, dataset in datasets.items()
            }
            model = neural_model(args, model_name, len(panel["airports"]), seed).to(device)
            optimizer = torch.optim.Adam(
                model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
            )
            scaler = torch.amp.GradScaler("cuda", enabled=amp)
            best_loss = math.inf
            best_epoch = 0
            wait = 0
            history = []
            started = time.perf_counter()
            for epoch in range(1, args.epochs + 1):
                model.train()
                running_sum = 0.0
                running_n = 0
                epoch_started = time.perf_counter()
                for x, y, mask in loaders["train"]:
                    x, y, mask = x.to(device), y.to(device), mask.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, enabled=amp):
                        prediction = forward_model(model, x)
                        loss = masked_mse(prediction, y, mask)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    count = int(mask.sum().item())
                    running_sum += float(loss.item()) * count
                    running_n += count
                validation_loss = evaluate_neural_loss(
                    model, loaders["validation"], device, amp
                )
                row = {
                    "epoch": epoch,
                    "train_masked_mse": running_sum / max(1, running_n),
                    "validation_masked_mse": validation_loss,
                    "epoch_seconds": time.perf_counter() - epoch_started,
                }
                history.append(row)
                print(
                    f"model={model_name} seed={seed} epoch={epoch} "
                    f"train={row['train_masked_mse']:.6f} val={validation_loss:.6f}",
                    flush=True,
                )
                if validation_loss < best_loss - 1e-6:
                    best_loss = validation_loss
                    best_epoch = epoch
                    wait = 0
                    torch.save(model.state_dict(), destination / "model.pt")
                else:
                    wait += 1
                    if wait >= args.patience:
                        break
            model.load_state_dict(torch.load(destination / "model.pt", map_location=device, weights_only=True))
            scaled_forecast = predict_neural(model, loaders["test"], device, amp)
            forecast = scaled_forecast * panel["scales"][None, None, :] + panel["means"][None, None, :]
            save_forecast(destination, np.maximum(forecast, 0.0), locked_positions, panel, args)
            pd.DataFrame(history).to_csv(destination / "training_history.csv", index=False)
            json_write(
                destination / "run_config.json",
                {
                    "model": model_name,
                    "seed": seed,
                    "device": str(device),
                    "amp": amp,
                    "train_origins": len(train_positions),
                    "validation_origins": len(validation_positions),
                    "test_origins": len(locked_positions),
                    "masked_target_loss": True,
                    "best_epoch": best_epoch,
                    "epochs_ran": len(history),
                    "best_validation_masked_mse": best_loss,
                    "parameters": sum(parameter.numel() for parameter in model.parameters()),
                    "runtime_seconds": time.perf_counter() - started,
                },
            )
            del model, optimizer, scaler, scaled_forecast, forecast, loaders
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()


def load_forecast(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as payload:
        return payload["forecast"].astype(np.float64)


def analyze(args: argparse.Namespace, panel: dict[str, Any]) -> None:
    positions = test_positions(args, panel)
    actual = stack_windows(panel["raw_values"], positions, 0, args.horizon)
    mask = stack_windows(panel["observed"], positions, 0, args.horizon)
    overall_rows = []
    airport_rows = []
    lead_rows = []
    horizon_rows = []
    audit_rows = []
    for model in args.models:
        if model in BASELINE_MODELS:
            paths = [artifact_dir(args, model, "deterministic") / "forecast.npz"]
        else:
            paths = [artifact_dir(args, model, seed) / "forecast.npz" for seed in args.seeds]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing forecast artifacts for {model}: {missing}")
        seed_forecasts = [load_forecast(path) for path in paths]
        ensemble = np.mean(seed_forecasts, axis=0)
        if ensemble.shape != actual.shape or not np.isfinite(ensemble).all():
            raise ValueError(f"Invalid forecast tensor for {model}: {ensemble.shape}")
        overall_rows.append(
            {"model": DISPLAY_NAMES[model], "seed_count": len(paths), **masked_metrics(actual, ensemble, mask)}
        )
        for channel, airport in enumerate(panel["airports"]):
            airport_rows.append(
                {"model": DISPLAY_NAMES[model], "airport": airport, **masked_metrics(actual[:, :, channel], ensemble[:, :, channel], mask[:, :, channel])}
            )
        for lead in range(1, args.horizon + 1):
            lead_rows.append(
                {"model": DISPLAY_NAMES[model], "lead": lead, **masked_metrics(actual[:, lead - 1], ensemble[:, lead - 1], mask[:, lead - 1])}
            )
        for group, (first, last) in HORIZON_GROUPS.items():
            horizon_rows.append(
                {"model": DISPLAY_NAMES[model], "horizon_group": group, **masked_metrics(actual[:, first - 1 : last], ensemble[:, first - 1 : last], mask[:, first - 1 : last])}
            )
        audit_rows.append(
            {
                "model": DISPLAY_NAMES[model],
                "forecast_airports": ensemble.shape[2],
                "forecast_origins": ensemble.shape[0],
                "forecast_cells": ensemble.size,
                "finite_forecast_cells": int(np.isfinite(ensemble).sum()),
                "observed_scored_cells": int(mask.sum()),
                "unobserved_targets_excluded": int((~mask).sum()),
            }
        )
    tables = args.output_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    overall = pd.DataFrame(overall_rows).sort_values(["WAPE", "RMSE", "MAE"], ignore_index=True)
    overall.insert(1, "rank", np.arange(1, len(overall) + 1))
    overall.to_csv(tables / "model_comparison.csv", index=False)
    pd.DataFrame(airport_rows).to_csv(tables / "metrics_by_airport.csv", index=False)
    pd.DataFrame(lead_rows).to_csv(tables / "metrics_by_lead.csv", index=False)
    pd.DataFrame(horizon_rows).to_csv(tables / "metrics_by_horizon_group.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(tables / "forecast_coverage_audit.csv", index=False)
    print("\n336-Airport original-data comparison (observed targets only)")
    print(overall.to_string(index=False))
    print(f"\ntables={tables}")


def runtime_estimate(args: argparse.Namespace) -> pd.DataFrame:
    rows = [
        ("prepare + OLinear basis", 3, 8, "CPU"),
        ("Seasonal Naive + ETS", 2, 5, "CPU"),
        ("Ridge + XGBoost + LightGBM, 3 seeds", 8, 20, "CPU"),
        ("DLinear, 3 seeds", 3, 7, "CUDA"),
        ("TimeMixer, 3 seeds", 15, 30, "CUDA"),
        ("OLinear, 3 seeds", 20, 45, "CUDA"),
        ("analysis + tables", 2, 5, "CPU"),
    ]
    frame = pd.DataFrame(rows, columns=["component", "minutes_low", "minutes_high", "primary_resource"])
    frame["assumptions"] = (
        f"336 Airports; train stride={args.train_stride}; epochs<={args.epochs}; "
        f"early stopping patience={args.patience}; batch={args.batch_size}; seeds={len(args.seeds)}"
    )
    return frame


def emit_estimate(args: argparse.Namespace) -> None:
    frame = runtime_estimate(args)
    low = int(frame["minutes_low"].sum())
    high = int(frame["minutes_high"].sum())
    print(frame.to_string(index=False))
    print(f"\nEstimated CUDA end-to-end runtime: {low}-{high} minutes")
    print("Estimated CPU-only end-to-end runtime: approximately 8-14 hours")


def main() -> int:
    args = parse_args()
    if args.stage == "estimate":
        emit_estimate(args)
        return 0
    if args.stage in {"prepare", "all"}:
        prepare(args)
    if args.stage in {"train", "analyze"}:
        panel = load_prepared(args)
    else:
        panel = load_prepared(args) if args.stage == "all" else None
    if args.stage in {"train", "all"}:
        assert panel is not None
        train_baselines(args, panel)
        train_classical(args, panel)
        train_neural(args, panel)
    if args.stage in {"analyze", "all"}:
        assert panel is not None
        analyze(args, panel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
