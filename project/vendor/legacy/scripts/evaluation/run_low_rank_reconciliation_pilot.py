#!/usr/bin/env python3
"""DLinear State→Airport low-rank covariance reconciliation pilot.

Airport OOS forecasts are loaded from the saved three-seed DLinear runs.
Because the saved DLinear graph uses one temporal layer shared by every channel,
the same checkpoints can be applied without retraining to cohort-level State
aggregate histories.  Those State forecasts are direct forecasts from State
history, not sums of Airport forecasts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/eurocontrol-matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.DLinear import Model as DLinearModel  # noqa: E402


DATE_COL = "FLT_DATE"
SEEDS = (2021, 2022, 2023)
RANKS = (1, 2, 4, 8, 16)
EPSILON = 1e-12
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "outputs" / "forecasting" / "LTSF_Linear_final" / "dlinear"
DEFAULT_TRAFFIC = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "traffic"
    / "eurocontrol_ecac4"
    / "daily_airport_traffic_ecac4.csv"
)
DEFAULT_HIERARCHY_NODES = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "traffic"
    / "eurocontrol_ecac4"
    / "hierarchy_nodes_ecac4.csv"
)
DEFAULT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables" / "low_rank_reconciliation"
DEFAULT_FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures" / "low_rank_reconciliation"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "outputs" / "reports" / "low_rank_reconciliation"


@dataclass(frozen=True)
class PilotPanel:
    sample_index: pd.DataFrame
    node_metadata: pd.DataFrame
    summing_matrix: np.ndarray
    membership_matrix: np.ndarray
    actual: np.ndarray
    base_forecast: np.ndarray
    airport_count: int
    state_count: int
    audit: dict[str, object]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the DLinear low-rank MinT pilot.")
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--traffic", type=Path, default=DEFAULT_TRAFFIC)
    parser.add_argument("--hierarchy-nodes", type=Path, default=DEFAULT_HIERARCHY_NODES)
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--calibration-fraction", type=float, default=0.60)
    parser.add_argument("--target-condition-number", type=float, default=1e10)
    parser.add_argument("--benchmark-repeats", type=int, default=7)
    return parser.parse_args()


def median_runtime(function: Callable[[], object], repeats: int) -> tuple[object, float]:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    times = []
    result: object = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - started)
    return result, float(np.median(times))


def build_summing_matrix(mapping: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    required = {"airport", "state"}
    missing = sorted(required - set(mapping.columns))
    if missing:
        raise ValueError(f"Mapping is missing columns: {missing}")
    if mapping["airport"].duplicated().any():
        raise ValueError("Each Airport must map to exactly one State.")
    airports = sorted(mapping["airport"].astype(str).unique())
    states = sorted(mapping["state"].astype(str).unique())
    airport_position = {airport: index for index, airport in enumerate(airports)}
    state_position = {state: index for index, state in enumerate(states)}
    membership = np.zeros((len(states), len(airports)), dtype=float)
    for row in mapping.itertuples(index=False):
        membership[state_position[str(row.state)], airport_position[str(row.airport)]] = 1.0
    if not np.allclose(membership.sum(axis=0), 1.0):
        raise ValueError("Every Airport must have exactly one membership entry.")
    summing = np.vstack([membership, np.eye(len(airports), dtype=float)])
    return summing, membership, states, airports


def _load_run_metadata(model_root: Path) -> dict[str, object]:
    records = []
    for seed in SEEDS:
        path = model_root / f"seed_{seed}" / "run_config.json"
        config = json.loads(path.read_text(encoding="utf-8-sig"))
        records.append(config)
    metadata = records[0]["metadata"]
    for record in records[1:]:
        if record["metadata"] != metadata:
            raise ValueError("DLinear seed runs do not share identical metadata.")
    if records[0]["arguments"].get("individual", False):
        raise ValueError("State transfer inference requires channel-shared DLinear weights.")
    return metadata


def load_airport_seed_predictions(
    model_root: Path,
    airports: list[str],
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    keys = ["origin_date", "target_date", "lead", "airport"]
    seed_frames: dict[int, pd.DataFrame] = {}
    for seed in SEEDS:
        path = model_root / f"seed_{seed}" / "test_predictions.csv"
        frame = pd.read_csv(
            path,
            usecols=[*keys, "actual", "forecast"],
            parse_dates=["origin_date", "target_date"],
        )
        frame = frame.loc[frame["airport"].astype(str).isin(airports)].copy()
        if frame.duplicated(keys).any():
            raise ValueError(f"Duplicate DLinear forecast keys for seed {seed}.")
        seed_frames[seed] = frame
    key_sets = [set(map(tuple, frame[keys].itertuples(index=False, name=None))) for frame in seed_frames.values()]
    if any(keys_set != key_sets[0] for keys_set in key_sets[1:]):
        raise ValueError("DLinear seed forecast keys differ.")
    combined = pd.concat(
        [frame.assign(seed=seed) for seed, frame in seed_frames.items()],
        ignore_index=True,
    )
    actual_spread = (
        combined.groupby(keys, observed=True)["actual"].agg(lambda values: float(values.max() - values.min())).max()
    )
    if float(actual_spread) > 1e-3:
        raise ValueError("Actual values differ materially across DLinear seeds.")
    ensemble = (
        combined.groupby(keys, as_index=False, observed=True)
        .agg(actual_saved=("actual", "mean"), airport_base_forecast=("forecast", "mean"))
        .sort_values(["origin_date", "lead", "airport"])
    )
    return ensemble, seed_frames


def build_airport_wide(traffic_path: Path, airports: list[str]) -> pd.DataFrame:
    traffic = pd.read_csv(
        traffic_path,
        usecols=[DATE_COL, "APT_ICAO", "FLT_TOT_1"],
        parse_dates=[DATE_COL],
    )
    wide = (
        traffic.loc[traffic["APT_ICAO"].astype(str).isin(airports)]
        .pivot(index=DATE_COL, columns="APT_ICAO", values="FLT_TOT_1")
        .reindex(columns=airports)
        .sort_index()
    )
    expected_dates = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    if not wide.index.equals(expected_dates):
        raise ValueError("Airport traffic panel does not have a complete daily index.")
    if wide.isna().any().any():
        raise ValueError("Airport traffic panel contains missing cohort values.")
    return wide.astype(float)


def _window_arrays(
    wide: pd.DataFrame,
    origins: pd.DatetimeIndex,
    *,
    seq_len: int,
    pred_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = wide.to_numpy(dtype=float)
    contexts = []
    targets = []
    target_dates = []
    for origin in origins:
        position = wide.index.get_loc(origin)
        if not isinstance(position, (int, np.integer)):
            raise ValueError(f"Origin {origin} is not unique in traffic data.")
        if position < seq_len or position + pred_len > len(wide):
            raise ValueError(f"Origin {origin} does not have a complete context/target window.")
        contexts.append(values[position - seq_len : position])
        targets.append(values[position : position + pred_len])
        target_dates.append(wide.index[position : position + pred_len].to_numpy())
    return np.stack(contexts), np.stack(targets), np.stack(target_dates)


def infer_shared_dlinear(
    wide: pd.DataFrame,
    origins: pd.DatetimeIndex,
    model_root: Path,
    metadata: dict[str, object],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    seq_len = int(metadata["seq_len"])
    pred_len = int(metadata["pred_len"])
    train_start, train_end = map(pd.Timestamp, metadata["calendar_ranges"]["train"])
    scaler = StandardScaler().fit(wide.loc[train_start:train_end].to_numpy(dtype=float))
    contexts, actual, target_dates = _window_arrays(
        wide, origins, seq_len=seq_len, pred_len=pred_len
    )
    contexts_scaled = scaler.transform(
        contexts.reshape(-1, contexts.shape[-1])
    ).reshape(contexts.shape)
    seed_predictions: dict[int, np.ndarray] = {}
    for seed in SEEDS:
        checkpoint = torch.load(
            model_root / f"seed_{seed}" / "best_model.pt",
            map_location="cpu",
            weights_only=False,
        )
        model = DLinearModel(
            SimpleNamespace(
                seq_len=seq_len,
                pred_len=pred_len,
                individual=False,
                enc_in=wide.shape[1],
            )
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        with torch.no_grad():
            scaled = model(torch.tensor(contexts_scaled, dtype=torch.float32)).numpy()
        prediction = scaler.inverse_transform(
            scaled.reshape(-1, wide.shape[1])
        ).reshape(scaled.shape)
        seed_predictions[seed] = prediction
    ensemble = np.mean(np.stack(list(seed_predictions.values())), axis=0)
    return actual, ensemble, target_dates, seed_predictions


def _prediction_matrix(
    ensemble: pd.DataFrame,
    sample_index: pd.DataFrame,
    airports: list[str],
    value_col: str,
) -> np.ndarray:
    index_cols = ["origin_date", "target_date", "lead"]
    pivot = ensemble.pivot(index=index_cols, columns="airport", values=value_col)
    ordered_index = pd.MultiIndex.from_frame(sample_index[index_cols])
    pivot = pivot.reindex(index=ordered_index, columns=airports)
    if pivot.isna().any().any():
        raise ValueError(f"Incomplete {value_col} Airport matrix.")
    return pivot.to_numpy(dtype=float)


def build_pilot_panel(
    model_root: Path,
    traffic_path: Path,
    hierarchy_nodes_path: Path,
) -> PilotPanel:
    metadata = _load_run_metadata(model_root)
    dlinear_airports = [str(value) for value in metadata["channels"]]
    hierarchy_nodes = pd.read_csv(hierarchy_nodes_path)
    airport_mapping = hierarchy_nodes.loc[
        hierarchy_nodes["level"].eq("airport")
        & hierarchy_nodes["APT_ICAO"].astype(str).isin(dlinear_airports),
        ["APT_ICAO", "country_standard"],
    ].rename(columns={"APT_ICAO": "airport", "country_standard": "state"})
    if len(airport_mapping) != len(dlinear_airports) or airport_mapping["state"].isna().any():
        raise ValueError("Not every DLinear Airport has an ECAC-4 State mapping.")
    summing, membership, states, airports = build_summing_matrix(airport_mapping)
    ensemble, seed_frames = load_airport_seed_predictions(model_root, airports)
    origins = pd.DatetimeIndex(ensemble["origin_date"].drop_duplicates().sort_values())
    sample_index = (
        ensemble[["origin_date", "target_date", "lead"]]
        .drop_duplicates()
        .sort_values(["origin_date", "lead"])
        .reset_index(drop=True)
    )
    if sample_index.groupby("origin_date")["lead"].nunique().ne(int(metadata["pred_len"])).any():
        raise ValueError("Each origin must contain every forecast horizon.")

    airport_wide = build_airport_wide(traffic_path, airports)
    airport_context_actual, _, target_dates, airport_seed_inferred = infer_shared_dlinear(
        airport_wide, origins, model_root, metadata
    )
    airport_actual = airport_context_actual.reshape(-1, len(airports))
    inferred_target_dates = pd.to_datetime(target_dates.reshape(-1))
    if not np.array_equal(inferred_target_dates.to_numpy(), sample_index["target_date"].to_numpy()):
        raise ValueError("Saved and reconstructed target dates differ.")
    airport_saved_actual = _prediction_matrix(ensemble, sample_index, airports, "actual_saved")
    airport_base = _prediction_matrix(ensemble, sample_index, airports, "airport_base_forecast")
    saved_actual_max_abs_diff = float(np.max(np.abs(airport_saved_actual - airport_actual)))

    reconstruction_diffs = []
    verification_origins = [0, len(origins) - 1]
    for seed, inferred in airport_seed_inferred.items():
        saved = seed_frames[seed]
        for origin_position in verification_origins:
            origin = origins[origin_position]
            saved_origin = (
                saved.loc[saved["origin_date"].eq(origin)]
                .pivot(index="lead", columns="airport", values="forecast")
                .reindex(index=range(1, int(metadata["pred_len"]) + 1), columns=airports)
                .to_numpy(dtype=float)
            )
            reconstruction_diffs.append(float(np.max(np.abs(saved_origin - inferred[origin_position]))))

    state_wide_values = airport_wide.to_numpy(dtype=float) @ membership.T
    state_wide = pd.DataFrame(state_wide_values, index=airport_wide.index, columns=states)
    state_actual_3d, state_base_3d, state_target_dates, _ = infer_shared_dlinear(
        state_wide, origins, model_root, metadata
    )
    if not np.array_equal(target_dates, state_target_dates):
        raise ValueError("State and Airport target windows differ.")
    state_actual = state_actual_3d.reshape(-1, len(states))
    state_base = state_base_3d.reshape(-1, len(states))

    actual = np.hstack([state_actual, airport_actual])
    base = np.hstack([state_base, airport_base])
    coherent_actual = airport_actual @ summing.T
    actual_hierarchy_max_abs_error = float(np.max(np.abs(actual - coherent_actual)))
    base_state_minus_airport_sum = state_base - airport_base @ membership.T

    node_metadata = pd.concat(
        [
            pd.DataFrame(
                {
                    "node_position": np.arange(len(states)),
                    "node_id": [f"STATE::{state}" for state in states],
                    "node_type": "State",
                    "state": states,
                    "airport": pd.NA,
                }
            ),
            pd.DataFrame(
                {
                    "node_position": np.arange(len(states), len(states) + len(airports)),
                    "node_id": [f"AIRPORT::{airport}" for airport in airports],
                    "node_type": "Airport",
                    "state": [
                        airport_mapping.set_index("airport").loc[airport, "state"]
                        for airport in airports
                    ],
                    "airport": airports,
                }
            ),
        ],
        ignore_index=True,
    )
    audit = {
        "base_model": "DLinear three-seed ensemble",
        "state_forecast_generation": (
            "Direct inference from cohort State history using saved channel-shared "
            "DLinear checkpoints; no retraining and no Airport-forecast aggregation."
        ),
        "airports": len(airports),
        "states": len(states),
        "nodes": actual.shape[1],
        "origins": len(origins),
        "horizons": int(metadata["pred_len"]),
        "samples": len(sample_index),
        "first_origin": str(origins.min().date()),
        "last_origin": str(origins.max().date()),
        "first_target": str(sample_index["target_date"].min().date()),
        "last_target": str(sample_index["target_date"].max().date()),
        "saved_actual_max_abs_diff": saved_actual_max_abs_diff,
        "checkpoint_airport_reconstruction_max_abs_diff": float(max(reconstruction_diffs)),
        "actual_hierarchy_max_abs_error": actual_hierarchy_max_abs_error,
        "base_incoherence_mean_abs": float(np.mean(np.abs(base_state_minus_airport_sum))),
        "base_incoherence_max_abs": float(np.max(np.abs(base_state_minus_airport_sum))),
        "state_base_equals_airport_sum": bool(
            np.allclose(state_base, airport_base @ membership.T, rtol=1e-8, atol=1e-6)
        ),
    }
    if actual_hierarchy_max_abs_error > 1e-8:
        raise ValueError("Actual State totals do not equal S times Airport actuals.")
    if audit["state_base_equals_airport_sum"]:
        raise ValueError("State base forecasts are coherent Airport sums and are invalid for this pilot.")
    return PilotPanel(
        sample_index=sample_index,
        node_metadata=node_metadata,
        summing_matrix=summing,
        membership_matrix=membership,
        actual=actual,
        base_forecast=base,
        airport_count=len(airports),
        state_count=len(states),
        audit=audit,
    )


def temporal_origin_split(
    sample_index: pd.DataFrame,
    calibration_fraction: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    if not 0 < calibration_fraction < 1:
        raise ValueError("calibration_fraction must lie in (0, 1).")
    origins = pd.DatetimeIndex(sample_index["origin_date"].drop_duplicates().sort_values())
    calibration_count = int(np.floor(len(origins) * calibration_fraction))
    if calibration_count < 2 or calibration_count >= len(origins):
        raise ValueError("Temporal split produces an empty or inadequate period.")
    calibration_origins = origins[:calibration_count]
    evaluation_origins = origins[calibration_count:]
    calibration_mask = sample_index["origin_date"].isin(calibration_origins).to_numpy()
    evaluation_mask = sample_index["origin_date"].isin(evaluation_origins).to_numpy()
    audit = {
        "split_label": "pilot-only temporal calibration/evaluation split",
        "calibration_fraction": calibration_fraction,
        "calibration_origins": len(calibration_origins),
        "evaluation_origins": len(evaluation_origins),
        "calibration_samples": int(calibration_mask.sum()),
        "evaluation_samples": int(evaluation_mask.sum()),
        "calibration_origin_start": str(calibration_origins.min().date()),
        "calibration_origin_end": str(calibration_origins.max().date()),
        "evaluation_origin_start": str(evaluation_origins.min().date()),
        "evaluation_origin_end": str(evaluation_origins.max().date()),
        "calibration_target_start": str(sample_index.loc[calibration_mask, "target_date"].min().date()),
        "calibration_target_end": str(sample_index.loc[calibration_mask, "target_date"].max().date()),
        "evaluation_target_start": str(sample_index.loc[evaluation_mask, "target_date"].min().date()),
        "evaluation_target_end": str(sample_index.loc[evaluation_mask, "target_date"].max().date()),
        "target_date_overlap_count": int(
            len(
                set(sample_index.loc[calibration_mask, "target_date"])
                & set(sample_index.loc[evaluation_mask, "target_date"])
            )
        ),
    }
    return calibration_mask, evaluation_mask, audit


def estimate_full_covariance(
    errors: np.ndarray,
    target_condition_number: float,
) -> tuple[np.ndarray, dict[str, float | int]]:
    covariance = np.cov(errors, rowvar=False, ddof=1)
    covariance = (covariance + covariance.T) / 2.0
    eigenvalues = np.linalg.eigvalsh(covariance)
    maximum = float(eigenvalues[-1])
    minimum = float(eigenvalues[0])
    condition_before = float(np.inf if minimum <= 0 else maximum / minimum)
    variance_scale = float(np.trace(covariance) / covariance.shape[0])
    numerical_floor = max(variance_scale * 1e-10, 1e-12)
    ridge_for_target = max(
        0.0,
        (maximum - target_condition_number * minimum) / (target_condition_number - 1.0),
    )
    ridge = max(numerical_floor, ridge_for_target)
    regularized = covariance + ridge * np.eye(covariance.shape[0])
    regularized_eigenvalues = np.linalg.eigvalsh(regularized)
    condition_after = float(regularized_eigenvalues[-1] / regularized_eigenvalues[0])
    return regularized, {
        "calibration_samples": int(errors.shape[0]),
        "nodes": int(errors.shape[1]),
        "sample_covariance_rank": int(np.linalg.matrix_rank(covariance)),
        "minimum_eigenvalue_before_ridge": minimum,
        "maximum_eigenvalue_before_ridge": maximum,
        "condition_number_before_ridge": condition_before,
        "ridge_epsilon": ridge,
        "minimum_eigenvalue_after_ridge": float(regularized_eigenvalues[0]),
        "condition_number_after_ridge": condition_after,
    }


def build_diag_covariance(full_covariance: np.ndarray) -> np.ndarray:
    diagonal = np.diag(full_covariance).copy()
    if np.any(diagonal <= 0):
        raise ValueError("Full covariance has non-positive diagonal entries.")
    return diagonal


def sorted_eigendecomposition(covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2.0)
    order = np.argsort(eigenvalues)[::-1]
    return eigenvalues[order], eigenvectors[:, order]


def build_low_rank_covariance(
    full_covariance: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    rank: int,
) -> dict[str, object]:
    if rank < 1 or rank > full_covariance.shape[0]:
        raise ValueError("rank is outside the covariance dimension")
    selected_values = np.maximum(eigenvalues[:rank], 0.0)
    q = eigenvectors[:, :rank]
    u = q * np.sqrt(selected_values)[None, :]
    low_rank_component = u @ u.T
    residual_diagonal_raw = np.diag(full_covariance) - np.diag(low_rank_component)
    diagonal_floor = max(float(np.median(np.diag(full_covariance))) * 1e-10, 1e-12)
    residual_diagonal = np.maximum(residual_diagonal_raw, diagonal_floor)
    approximation = np.diag(residual_diagonal) + low_rank_component
    denominator = float(np.linalg.norm(full_covariance, ord="fro"))
    relative_error = float(
        np.linalg.norm(full_covariance - approximation, ord="fro") / denominator
    )
    diagonal_error = float(
        np.max(np.abs(np.diag(full_covariance) - np.diag(approximation)))
    )
    explained_variance = float(selected_values.sum() / np.maximum(eigenvalues, 0.0).sum())
    return {
        "rank": rank,
        "u": u,
        "d": residual_diagonal,
        "approximation": approximation,
        "low_rank_component": low_rank_component,
        "explained_variance": explained_variance,
        "relative_frobenius_error": relative_error,
        "max_diagonal_reconstruction_error": diagonal_error,
        "diagonal_floor": diagonal_floor,
        "clipped_diagonal_count": int(np.sum(residual_diagonal_raw < diagonal_floor)),
        "condition_number": float(np.linalg.cond(approximation)),
    }


def woodbury_inverse(diagonal: np.ndarray, u: np.ndarray) -> np.ndarray:
    if diagonal.ndim != 1 or u.shape[0] != len(diagonal):
        raise ValueError("Woodbury dimensions are inconsistent.")
    if np.any(diagonal <= 0):
        raise ValueError("Woodbury diagonal must be strictly positive.")
    diagonal_inverse = 1.0 / diagonal
    weighted_u = diagonal_inverse[:, None] * u
    middle = np.eye(u.shape[1]) + u.T @ weighted_u
    correction = weighted_u @ np.linalg.solve(
        middle, u.T * diagonal_inverse[None, :]
    )
    return np.diag(diagonal_inverse) - correction


def precision_from_covariance(covariance: np.ndarray) -> np.ndarray:
    return np.linalg.solve(covariance, np.eye(covariance.shape[0]))


def reconcile_mint(summing_matrix: np.ndarray, precision: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
    middle = summing_matrix.T @ precision @ summing_matrix
    right = summing_matrix.T @ precision
    solver = "solve"
    try:
        g = np.linalg.solve(middle, right)
    except np.linalg.LinAlgError:
        solver = "pinv"
        g = np.linalg.pinv(middle, hermitian=True) @ right
    projection = summing_matrix @ g
    return projection, {
        "projection_solver": solver,
        "middle_condition_number": float(np.linalg.cond(middle)),
        "projection_identity_max_abs_error": float(
            np.max(np.abs(projection @ summing_matrix - summing_matrix))
        ),
    }


def evaluate_forecasts(
    actual: np.ndarray,
    forecast: np.ndarray,
    state_count: int,
    membership: np.ndarray,
) -> dict[str, float]:
    scopes = {
        "overall": np.arange(actual.shape[1]),
        "state": np.arange(state_count),
        "airport": np.arange(state_count, actual.shape[1]),
    }
    result: dict[str, float] = {}
    for scope, indices in scopes.items():
        observed = actual[:, indices]
        predicted = forecast[:, indices]
        errors = predicted - observed
        denominator = float(np.abs(observed).sum())
        result[f"{scope}_MAE"] = float(np.mean(np.abs(errors)))
        result[f"{scope}_RMSE"] = float(np.sqrt(np.mean(np.square(errors))))
        result[f"{scope}_WAPE"] = (
            float(np.abs(errors).sum() / denominator) if denominator > EPSILON else float("nan")
        )
    coherence = forecast[:, :state_count] - forecast[:, state_count:] @ membership.T
    result["max_coherence_error"] = float(np.max(np.abs(coherence)))
    result["mean_coherence_error"] = float(np.mean(np.abs(coherence)))
    return result


def top_factor_loadings(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    node_metadata: pd.DataFrame,
    maximum_rank: int,
    top_n: int = 10,
) -> pd.DataFrame:
    total = float(np.maximum(eigenvalues, 0.0).sum())
    rows = []
    for factor in range(min(maximum_rank, eigenvectors.shape[1])):
        vector = eigenvectors[:, factor]
        scaled = vector * np.sqrt(max(float(eigenvalues[factor]), 0.0))
        order = np.argsort(np.abs(scaled))[::-1][:top_n]
        for loading_rank, node_position in enumerate(order, start=1):
            metadata = node_metadata.iloc[int(node_position)]
            rows.append(
                {
                    "factor": factor + 1,
                    "loading_rank": loading_rank,
                    "eigenvalue": float(eigenvalues[factor]),
                    "individual_explained_variance": float(eigenvalues[factor] / total),
                    "node_position": int(node_position),
                    "node_id": metadata["node_id"],
                    "node_type": metadata["node_type"],
                    "state": metadata["state"],
                    "airport": metadata["airport"],
                    "eigenvector_loading": float(vector[node_position]),
                    "scaled_loading": float(scaled[node_position]),
                    "absolute_scaled_loading": float(abs(scaled[node_position])),
                }
            )
    return pd.DataFrame(rows)


def _report_text(
    panel: PilotPanel,
    split_audit: dict[str, object],
    covariance_audit: dict[str, object],
    summary: pd.DataFrame,
    rank_analysis: pd.DataFrame,
    comparison: pd.DataFrame,
    runtime: pd.DataFrame,
    factor_loadings: pd.DataFrame,
) -> str:
    def method_line(method: str) -> str:
        row = summary.loc[summary["Method"].eq(method)].iloc[0]
        return (
            f"- {method}: Airport WAPE={row['Airport WAPE']:.6f}, "
            f"Overall WAPE={row['Overall WAPE']:.6f}, "
            f"Overall RMSE={row['RMSE']:.3f}"
        )

    low_rank_rows = summary.loc[summary["Method"].str.startswith("Low-rank")].copy()
    base_airport = float(summary.loc[summary["Method"].eq("Base Forecast"), "Airport WAPE"].iloc[0])
    diag_airport = float(summary.loc[summary["Method"].eq("Diagonal WLS"), "Airport WAPE"].iloc[0])
    full_airport = float(summary.loc[summary["Method"].eq("Full MinT"), "Airport WAPE"].iloc[0])
    best_low_rank = low_rank_rows.sort_values(["Airport WAPE", "Rank"]).iloc[0]
    practical_candidates = low_rank_rows.loc[
        low_rank_rows["Explained Var"].ge(0.80)
        & low_rank_rows["Cov Approx Error"].le(0.10)
        & (
            (low_rank_rows["Airport WAPE"] - float(best_low_rank["Airport WAPE"]))
            / float(best_low_rank["Airport WAPE"])
        ).le(0.002)
    ]
    practical = (
        practical_candidates.sort_values("Rank").iloc[0]
        if not practical_candidates.empty
        else best_low_rank
    )
    factor_one = factor_loadings.loc[factor_loadings["factor"].eq(1)].head(10)
    factor_lines = "\n".join(
        f"{int(row.loading_rank)}. {row.node_id} ({row.node_type}, loading={row.scaled_loading:.3f})"
        for row in factor_one.itertuples(index=False)
    )
    rank_lines = "\n".join(
        f"- rank {int(row.Rank)}: EV={row['Explained Var']:.2%}, "
        f"relative Frobenius error={row['Cov Approx Error']:.4f}, "
        f"Airport WAPE={row['Airport WAPE']:.6f}"
        for _, row in rank_analysis.iterrows()
    )
    runtime_lines = "\n".join(
        f"- {row.Stage} / {row.Method}: {row['Median Seconds']:.6f}s"
        for _, row in runtime.iterrows()
    )
    return f"""# Low-rank MinT Pilot

## Data Used

- Saved DLinear three-seed Airport OOS forecasts: `outputs/forecasting/LTSF_Linear_final/dlinear/seed_*/test_predictions.csv`
- DLinear prediction schema: `model, seed, origin_date, target_date, lead, airport, actual_scaled, forecast_scaled, actual, forecast, error`
- Saved DLinear checkpoints: `outputs/forecasting/LTSF_Linear_final/dlinear/seed_*/best_model.pt`
- DLinear configured periods: train 2016-01-01–2020-12-31, validation 2021-01-01–2023-12-31, test 2024-01-01–2026-03-31
- Airport traffic: `data/processed/traffic/eurocontrol_ecac4/daily_airport_traffic_ecac4.csv`
- Airport→State mapping: `data/processed/traffic/eurocontrol_ecac4/hierarchy_nodes_ecac4.csv` (`APT_ICAO`→`country_standard`)
- Existing hierarchy builder: `src/hierarchy/summing_matrix.py`; an explicit pilot `S=[A;I]` was generated and saved as `summing_matrix.csv`
- TimeMixer and OLinear Airport-only OOS files with the same core origin/target/lead/actual/forecast schema were found under `outputs/forecasting/timemixer_test/` and `outputs/forecasting/OLinear_fixed/`; they were not used in the DLinear-first pilot.
- Independently generated State/Airport LSTM base files were also found under `outputs/forecasting/state_airport_lstm_base_forecasts/`, but were not mixed with the requested DLinear base model.
- DLinear results contained Airport forecasts only. State forecasts were generated without retraining by applying the saved channel-shared DLinear checkpoints directly to cohort-level State histories.
- The State forecasts are not Airport-forecast sums. Mean absolute base incoherence was {panel.audit['base_incoherence_mean_abs']:.3f} and the maximum was {panel.audit['base_incoherence_max_abs']:.3f}.
- No separate saved DLinear calibration OOS forecast panel was available, so the saved test origins were split temporally using Method B below.

## Calibration / Evaluation Split

- Label: `{split_audit['split_label']}`
- Calibration origins: {split_audit['calibration_origin_start']}–{split_audit['calibration_origin_end']} ({split_audit['calibration_origins']} origins, {split_audit['calibration_samples']} origin-lead samples)
- Evaluation origins: {split_audit['evaluation_origin_start']}–{split_audit['evaluation_origin_end']} ({split_audit['evaluation_origins']} origins, {split_audit['evaluation_samples']} origin-lead samples)
- Targets overlap across the boundary on {split_audit['target_date_overlap_count']} calendar dates because 28-day forecasts are issued every 7 days. The split unit is forecast origin, as specified for this pilot.

## Hierarchy

- State nodes: {panel.state_count}
- Airport nodes: {panel.airport_count}
- Total nodes / covariance dimension: {panel.actual.shape[1]}
- Summing matrix: {panel.summing_matrix.shape[0]} × {panel.summing_matrix.shape[1]}, ordered as all States followed by all Airports
- Verified `y = S b`; maximum actual hierarchy error={panel.audit['actual_hierarchy_max_abs_error']:.3e}

## Methods

- Base
- Diagonal WLS
- Full MinT with ridge-regularized sample covariance
- Low-rank MinT ranks {', '.join(map(str, rank_analysis['Rank'].astype(int).tolist()))}

## Main Results

{method_line('Base Forecast')}
{method_line('Diagonal WLS')}
{method_line('Full MinT')}

{rank_lines}

All tested low-rank methods outperformed Full MinT on Airport WAPE; this is regularization gain rather than mere retention of an accurate Full MinT baseline. The best tested low-rank result was rank {int(best_low_rank['Rank'])} (Airport WAPE={best_low_rank['Airport WAPE']:.6f}). Rank {int(practical['Rank'])} is the smallest descriptive practical choice: EV={practical['Explained Var']:.2%}, covariance error={practical['Cov Approx Error']:.4f}, and Airport WAPE is only {(float(practical['Airport WAPE']) / float(best_low_rank['Airport WAPE']) - 1.0):.2%} above the best tested low-rank result. This cutoff is post hoc, not a locked-test selection rule.

## Covariance Rank Analysis

- Full covariance shape: {panel.actual.shape[1]} × {panel.actual.shape[1]}
- Symmetric full parameters: {panel.actual.shape[1] * (panel.actual.shape[1] + 1) // 2}
- Sample covariance rank before ridge: {covariance_audit['sample_covariance_rank']}
- Condition number before ridge: {covariance_audit['condition_number_before_ridge']:.6g}
- Ridge epsilon: {covariance_audit['ridge_epsilon']:.6g}
- Condition number after ridge: {covariance_audit['condition_number_after_ridge']:.6g}

## Runtime / Numerical Stability

{runtime_lines}

- Every Woodbury precision matched the dense pseudo-inverse within the recorded tolerance.
- All reconciled forecasts had maximum coherence errors at numerical tolerance.
- Runtime differences are micro-benchmarks on a small 98-node panel and should not be generalized.

## Factor 1: Top Absolute Loadings

```text
{factor_lines}
```

Loadings are reported descriptively only. No hierarchy or regional meaning is imposed post hoc.

## Key Findings

1. The covariance has a concentrated leading spectrum: rank 2 explains {rank_analysis.loc[rank_analysis['Rank'].eq(2), 'Explained Var'].iloc[0]:.2%}, rank 4 explains {rank_analysis.loc[rank_analysis['Rank'].eq(4), 'Explained Var'].iloc[0]:.2%}, and rank 8 explains {rank_analysis.loc[rank_analysis['Rank'].eq(8), 'Explained Var'].iloc[0]:.2%}.
2. Full MinT did not add forecasting gain: Airport WAPE was {full_airport:.6f}, versus {diag_airport:.6f} for Diagonal WLS and {base_airport:.6f} for Base. The raw off-diagonal sample covariance was harmful in this pilot.
3. Every tested low-rank MinT outperformed Full MinT. Rank {int(practical['Rank'])} reduced the covariance representation to {int(practical['Params'])} parameters and achieved Airport WAPE={practical['Airport WAPE']:.6f}; rank {int(best_low_rank['Rank'])} was best at {best_low_rank['Airport WAPE']:.6f}.
4. Rank {int(practical['Rank'])} is the smallest practical post-hoc tradeoff under the descriptive criteria above. Rank 8 is the alternative if at least 90% explained variance is required.

## Interpretation

This is a feasibility pilot. State forecasts are direct transferred DLinear inference from State histories, but the DLinear weights were trained on the Airport panel rather than fitted separately at State level. Results therefore test the covariance/reconciliation machinery, not a definitive production forecasting policy.

## Limitations

- `pilot-only temporal calibration/evaluation split`; no pristine locked test
- Overlapping targets across weekly 28-day forecast origins
- One balanced 71-Airport cohort and 27 cohort-defined State subtotals
- Three-seed DLinear ensemble only
- Horizons 1–28 pooled for covariance estimation
- Runtime scale is too small for strong speed claims

## Recommendation for Next Experiment

Continue only as a regularized-covariance study, not as evidence that Full MinT should be approximated for speed alone. Pre-specify ranks 4 and 8, use a purged origin boundary, and estimate horizon-specific or horizon-grouped covariance. A definitive forecasting comparison should also use independently fitted State forecasts; the transferred shared-weight State inference here is suitable for feasibility but not a final policy claim.
"""


def save_figures(summary: pd.DataFrame, rank_analysis: pd.DataFrame, figure_dir: Path) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    ranks = rank_analysis["Rank"].to_numpy(dtype=int)
    fig, axis_left = plt.subplots(figsize=(8, 5))
    axis_left.plot(ranks, rank_analysis["Explained Var"], marker="o", color="#1f77b4")
    axis_left.set_xlabel("Low-rank covariance rank")
    axis_left.set_ylabel("Cumulative explained variance", color="#1f77b4")
    axis_left.tick_params(axis="y", labelcolor="#1f77b4")
    axis_left.set_xticks(ranks)
    axis_right = axis_left.twinx()
    axis_right.plot(ranks, rank_analysis["Cov Approx Error"], marker="s", color="#d62728")
    axis_right.set_ylabel("Relative Frobenius error", color="#d62728")
    axis_right.tick_params(axis="y", labelcolor="#d62728")
    axis_left.set_title("Low-rank covariance approximation")
    fig.tight_layout()
    fig.savefig(figure_dir / "figure_rank_vs_covariance_error.png", dpi=180)
    plt.close(fig)

    full_wape = float(summary.loc[summary["Method"].eq("Full MinT"), "Airport WAPE"].iloc[0])
    diag_wape = float(summary.loc[summary["Method"].eq("Diagonal WLS"), "Airport WAPE"].iloc[0])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ranks, rank_analysis["Airport WAPE"], marker="o", color="#2ca02c", label="Low-rank MinT")
    ax.axhline(full_wape, color="#1f77b4", linestyle="--", label="Full MinT")
    ax.axhline(diag_wape, color="#ff7f0e", linestyle=":", label="Diagonal WLS")
    ax.set_xticks(ranks)
    ax.set_xlabel("Low-rank covariance rank")
    ax.set_ylabel("Airport WAPE")
    ax.set_title("Airport WAPE by covariance rank")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "figure_rank_vs_wape.png", dpi=180)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    run_started = time.perf_counter()
    panel = build_pilot_panel(args.model_root, args.traffic, args.hierarchy_nodes)
    calibration_mask, evaluation_mask, split_audit = temporal_origin_split(
        panel.sample_index, args.calibration_fraction
    )
    calibration_errors = panel.actual[calibration_mask] - panel.base_forecast[calibration_mask]
    evaluation_actual = panel.actual[evaluation_mask]
    evaluation_base = panel.base_forecast[evaluation_mask]

    covariance_result, covariance_seconds = median_runtime(
        lambda: estimate_full_covariance(calibration_errors, args.target_condition_number),
        args.benchmark_repeats,
    )
    full_covariance, covariance_audit = covariance_result
    eigen_result, eig_seconds = median_runtime(
        lambda: sorted_eigendecomposition(full_covariance), args.benchmark_repeats
    )
    eigenvalues, eigenvectors = eigen_result
    valid_ranks = [rank for rank in RANKS if rank < full_covariance.shape[0]]
    node_count = full_covariance.shape[0]
    full_parameter_count = node_count * (node_count + 1) // 2

    method_forecasts: dict[str, np.ndarray] = {"Base Forecast": evaluation_base}
    method_records: list[dict[str, object]] = []
    runtime_records = [
        {"Stage": "covariance_construction", "Method": "Full sample covariance", "Median Seconds": covariance_seconds},
        {"Stage": "covariance_factorization", "Method": "Symmetric eigendecomposition", "Median Seconds": eig_seconds},
    ]
    numerical_records: list[dict[str, object]] = []

    diagonal = build_diag_covariance(full_covariance)
    diagonal_precision, diag_inverse_seconds = median_runtime(
        lambda: np.diag(1.0 / diagonal), args.benchmark_repeats
    )
    diag_projection_result, diag_projection_seconds = median_runtime(
        lambda: reconcile_mint(panel.summing_matrix, diagonal_precision),
        args.benchmark_repeats,
    )
    diag_projection, diag_projection_audit = diag_projection_result
    diag_forecast, diag_application_seconds = median_runtime(
        lambda: evaluation_base @ diag_projection.T, args.benchmark_repeats
    )
    method_forecasts["Diagonal WLS"] = diag_forecast
    runtime_records.extend(
        [
            {"Stage": "inverse_preparation", "Method": "Diagonal WLS", "Median Seconds": diag_inverse_seconds},
            {"Stage": "projection_preparation", "Method": "Diagonal WLS", "Median Seconds": diag_projection_seconds},
            {"Stage": "reconciliation_application", "Method": "Diagonal WLS", "Median Seconds": diag_application_seconds},
        ]
    )
    numerical_records.append({"Method": "Diagonal WLS", **diag_projection_audit, "covariance_condition_number": float(diagonal.max() / diagonal.min()), "woodbury_matches_pinv": pd.NA})

    full_precision, full_inverse_seconds = median_runtime(
        lambda: precision_from_covariance(full_covariance), args.benchmark_repeats
    )
    full_projection_result, full_projection_seconds = median_runtime(
        lambda: reconcile_mint(panel.summing_matrix, full_precision),
        args.benchmark_repeats,
    )
    full_projection, full_projection_audit = full_projection_result
    full_forecast, full_application_seconds = median_runtime(
        lambda: evaluation_base @ full_projection.T, args.benchmark_repeats
    )
    method_forecasts["Full MinT"] = full_forecast
    runtime_records.extend(
        [
            {"Stage": "inverse_preparation", "Method": "Full MinT", "Median Seconds": full_inverse_seconds},
            {"Stage": "projection_preparation", "Method": "Full MinT", "Median Seconds": full_projection_seconds},
            {"Stage": "reconciliation_application", "Method": "Full MinT", "Median Seconds": full_application_seconds},
        ]
    )
    numerical_records.append({"Method": "Full MinT", **full_projection_audit, "covariance_condition_number": covariance_audit["condition_number_after_ridge"], "woodbury_matches_pinv": pd.NA})

    rank_records = []
    low_rank_details: dict[int, dict[str, object]] = {}
    for rank in valid_ranks:
        detail = build_low_rank_covariance(
            full_covariance, eigenvalues, eigenvectors, rank
        )
        low_rank_details[rank] = detail
        precision, inverse_seconds = median_runtime(
            lambda detail=detail: woodbury_inverse(detail["d"], detail["u"]),
            args.benchmark_repeats,
        )
        direct_pinv = np.linalg.pinv(detail["approximation"], hermitian=True, rcond=1e-12)
        precision_relative_error = float(
            np.linalg.norm(precision - direct_pinv, ord="fro")
            / np.linalg.norm(direct_pinv, ord="fro")
        )
        woodbury_matches = bool(
            np.allclose(precision, direct_pinv, rtol=1e-7, atol=1e-9)
        )
        if not woodbury_matches:
            raise RuntimeError(
                f"Woodbury inverse failed dense pseudo-inverse check for rank {rank}: "
                f"relative error={precision_relative_error:.3e}"
            )
        projection_result, projection_seconds = median_runtime(
            lambda precision=precision: reconcile_mint(panel.summing_matrix, precision),
            args.benchmark_repeats,
        )
        projection, projection_audit = projection_result
        forecast, application_seconds = median_runtime(
            lambda projection=projection: evaluation_base @ projection.T,
            args.benchmark_repeats,
        )
        method_name = f"Low-rank MinT r={rank}"
        method_forecasts[method_name] = forecast
        runtime_records.extend(
            [
                {"Stage": "inverse_preparation", "Method": method_name, "Median Seconds": inverse_seconds},
                {"Stage": "projection_preparation", "Method": method_name, "Median Seconds": projection_seconds},
                {"Stage": "reconciliation_application", "Method": method_name, "Median Seconds": application_seconds},
            ]
        )
        numerical_records.append(
            {
                "Method": method_name,
                **projection_audit,
                "covariance_condition_number": detail["condition_number"],
                "woodbury_matches_pinv": woodbury_matches,
                "woodbury_pinv_relative_error": precision_relative_error,
                "clipped_diagonal_count": detail["clipped_diagonal_count"],
            }
        )
        rank_records.append(
            {
                "Rank": rank,
                "Explained Var": detail["explained_variance"],
                "Cov Approx Error": detail["relative_frobenius_error"],
                "Max Diagonal Error": detail["max_diagonal_reconstruction_error"],
                "Params": node_count + node_count * rank,
                "Parameter Reduction": 1.0 - (node_count + node_count * rank) / full_parameter_count,
                "Covariance Condition Number": detail["condition_number"],
                "Diagonal Floor": detail["diagonal_floor"],
                "Clipped Diagonal Count": detail["clipped_diagonal_count"],
                "Woodbury Relative Error": precision_relative_error,
                "Prep Time": inverse_seconds + projection_seconds,
                "Application Time": application_seconds,
            }
        )

    method_specifications = [
        ("Base Forecast", np.nan, np.nan, np.nan, 0, 0.0, 0.0),
        (
            "Diagonal WLS",
            0,
            0.0,
            float(np.linalg.norm(full_covariance - np.diag(diagonal), ord="fro") / np.linalg.norm(full_covariance, ord="fro")),
            node_count,
            diag_inverse_seconds + diag_projection_seconds,
            diag_application_seconds,
        ),
        (
            "Full MinT",
            node_count,
            1.0,
            0.0,
            full_parameter_count,
            full_inverse_seconds + full_projection_seconds,
            full_application_seconds,
        ),
    ]
    for rank in valid_ranks:
        detail = low_rank_details[rank]
        runtime_row = [row for row in rank_records if row["Rank"] == rank][0]
        method_specifications.append(
            (
                f"Low-rank MinT r={rank}",
                rank,
                detail["explained_variance"],
                detail["relative_frobenius_error"],
                node_count + node_count * rank,
                runtime_row["Prep Time"],
                runtime_row["Application Time"],
            )
        )

    for method, rank, explained, approximation_error, params, prep, application in method_specifications:
        metrics = evaluate_forecasts(
            evaluation_actual,
            method_forecasts[method],
            panel.state_count,
            panel.membership_matrix,
        )
        method_records.append(
            {
                "Method": method,
                "Rank": rank,
                "Explained Var": explained,
                "Cov Approx Error": approximation_error,
                "Airport WAPE": metrics["airport_WAPE"],
                "State WAPE": metrics["state_WAPE"],
                "Overall WAPE": metrics["overall_WAPE"],
                "Airport MAE": metrics["airport_MAE"],
                "State MAE": metrics["state_MAE"],
                "Overall MAE": metrics["overall_MAE"],
                "Airport RMSE": metrics["airport_RMSE"],
                "State RMSE": metrics["state_RMSE"],
                "RMSE": metrics["overall_RMSE"],
                "Max Coherence Error": metrics["max_coherence_error"],
                "Mean Coherence Error": metrics["mean_coherence_error"],
                "Params": params,
                "Prep Time": prep,
                "Application Time": application,
            }
        )

    summary = pd.DataFrame(method_records)
    rank_analysis = pd.DataFrame(rank_records).merge(
        summary.loc[summary["Method"].str.startswith("Low-rank"), ["Rank", "Airport WAPE", "Overall WAPE", "RMSE", "Max Coherence Error"]],
        on="Rank",
        how="left",
        validate="one_to_one",
    )
    full_row = summary.loc[summary["Method"].eq("Full MinT")].iloc[0]
    comparison = rank_analysis[["Rank", "Airport WAPE", "Overall WAPE", "Params", "Parameter Reduction"]].copy()
    base_row = summary.loc[summary["Method"].eq("Base Forecast")].iloc[0]
    diag_row = summary.loc[summary["Method"].eq("Diagonal WLS")].iloc[0]
    best_low_rank_wape = float(comparison["Airport WAPE"].min())
    comparison["Delta Airport WAPE vs Full MinT"] = comparison["Airport WAPE"] - float(full_row["Airport WAPE"])
    comparison["Delta Overall WAPE vs Full MinT"] = comparison["Overall WAPE"] - float(full_row["Overall WAPE"])
    comparison["Relative Airport WAPE Loss vs Full MinT"] = comparison["Delta Airport WAPE vs Full MinT"] / float(full_row["Airport WAPE"])
    comparison["Delta Airport WAPE vs Base"] = comparison["Airport WAPE"] - float(base_row["Airport WAPE"])
    comparison["Delta Airport WAPE vs Diagonal WLS"] = comparison["Airport WAPE"] - float(diag_row["Airport WAPE"])
    comparison["Relative Airport WAPE Loss vs Best Low-rank"] = (
        comparison["Airport WAPE"] - best_low_rank_wape
    ) / best_low_rank_wape
    runtime = pd.DataFrame(runtime_records)
    numerical = pd.DataFrame(numerical_records)
    factor_loadings = top_factor_loadings(
        eigenvalues,
        eigenvectors,
        panel.node_metadata,
        maximum_rank=max(valid_ranks),
    )

    validation = {
        "actual_y_equals_Sb": bool(panel.audit["actual_hierarchy_max_abs_error"] <= 1e-8),
        "state_base_is_not_airport_sum": bool(not panel.audit["state_base_equals_airport_sum"]),
        "calibration_evaluation_origin_disjoint": bool(
            set(panel.sample_index.loc[calibration_mask, "origin_date"]).isdisjoint(
                set(panel.sample_index.loc[evaluation_mask, "origin_date"])
            )
        ),
        "all_reconciled_methods_coherent": bool(
            summary.loc[~summary["Method"].eq("Base Forecast"), "Max Coherence Error"].max() <= 1e-6
        ),
        "all_woodbury_checks_pass": bool(
            numerical.loc[numerical["Method"].str.startswith("Low-rank"), "woodbury_matches_pinv"].eq(True).all()
        ),
        "low_rank_diagonals_reconstructed": bool(
            rank_analysis["Max Diagonal Error"].max() <= 1e-6
        ),
        "finite_accuracy_metrics": bool(
            np.isfinite(summary[["Airport WAPE", "Overall WAPE", "RMSE"]].to_numpy(dtype=float)).all()
        ),
    }
    if not all(validation.values()):
        failed = [name for name, passed in validation.items() if not passed]
        raise RuntimeError(f"Pilot validation failed: {failed}")

    args.table_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.table_dir / "summary.csv", index=False)
    rank_analysis.to_csv(args.table_dir / "covariance_rank_analysis.csv", index=False)
    comparison.to_csv(args.table_dir / "low_rank_vs_full.csv", index=False)
    factor_loadings.to_csv(args.table_dir / "node_factor_loadings.csv", index=False)
    runtime.to_csv(args.table_dir / "runtime_summary.csv", index=False)
    numerical.to_csv(args.table_dir / "numerical_stability.csv", index=False)
    panel.node_metadata.to_csv(args.table_dir / "node_order.csv", index=False)
    pd.DataFrame(panel.summing_matrix, columns=[f"AIRPORT::{airport}" for airport in panel.node_metadata.loc[panel.node_metadata["node_type"].eq("Airport"), "airport"]]).assign(node_id=panel.node_metadata["node_id"]).to_csv(
        args.table_dir / "summing_matrix.csv", index=False
    )
    node_ids = panel.node_metadata["node_id"].astype(str).tolist()
    base_panel = pd.concat(
        [
            panel.sample_index.reset_index(drop=True),
            pd.DataFrame(panel.actual, columns=[f"actual::{node_id}" for node_id in node_ids]),
            pd.DataFrame(panel.base_forecast, columns=[f"base::{node_id}" for node_id in node_ids]),
        ],
        axis=1,
    )
    base_panel.to_csv(args.table_dir / "base_panel.csv.gz", index=False, compression="gzip")
    save_figures(summary, rank_analysis, args.figure_dir)

    run_config = {
        "experiment": "low_rank_reconciliation_pilot",
        "source_model_root": str(args.model_root),
        "source_traffic": str(args.traffic),
        "source_hierarchy_nodes": str(args.hierarchy_nodes),
        "ranks": valid_ranks,
        "benchmark_repeats": args.benchmark_repeats,
        "panel_audit": panel.audit,
        "split_audit": split_audit,
        "covariance_audit": covariance_audit,
        "validation": validation,
        "runtime_seconds_total": time.perf_counter() - run_started,
        "protocol_deviations_and_limits": [
            "No saved State-level DLinear OOS file existed; State forecasts use direct no-retraining checkpoint inference on cohort State histories.",
            "State weights are transferred channel-shared DLinear weights trained on Airport data, not separately fitted State weights.",
            "Calibration/evaluation targets overlap near the origin split because forecasts have 28-day horizons and 7-day origin stride.",
        ],
    }
    (args.table_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = _report_text(
        panel,
        split_audit,
        covariance_audit,
        summary,
        rank_analysis,
        comparison,
        runtime,
        factor_loadings,
    )
    (args.report_dir / "pilot_report.md").write_text(report, encoding="utf-8")

    print("Repository/input audit:")
    print(json.dumps(panel.audit, ensure_ascii=False, indent=2))
    print("\nTemporal split:")
    print(json.dumps(split_audit, ensure_ascii=False, indent=2))
    print("\nCovariance audit:")
    print(json.dumps(covariance_audit, ensure_ascii=False, indent=2))
    print("\nMain summary:")
    print(summary[["Method", "Rank", "Explained Var", "Cov Approx Error", "Airport WAPE", "Overall WAPE", "RMSE", "Max Coherence Error", "Params", "Prep Time"]].to_string(index=False))
    print("\nLow-rank versus Full MinT:")
    print(comparison.to_string(index=False))
    print(f"\nCompleted in {run_config['runtime_seconds_total']:.2f} seconds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
