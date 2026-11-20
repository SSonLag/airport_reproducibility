#!/usr/bin/env python3
"""Reproduce the eight reconciliation methods and relative metrics in the
2026 Brazilian air-traffic hierarchy study on the registered ECAC hierarchy.

This supplement reuses the independent 103-node base forecasts already saved
for the locked 71-Airport experiment.  It adds Bottom-Up, TDGSA, TDGSF, TDFP,
and structural-scaling NSeries to the existing OLS, WLS, and MinT-Shrink
methods.  Seasonal Naive and ETS base forecasts are rebuilt with the same
original-count protocol used by ``run_original_data_baseline_reconciliation``.

Historical top-down proportions are estimated from the base-training interval
(2016--2021) only.  WLS and MinT-Shrink covariance matrices are estimated from
the purged 2023--2024 calibration errors, and all reported results use only the
locked 2025--2026 test targets.

In addition to absolute MAE/RMSE/MAPE/WAPE, the script reports the paper-style
per-series relative errors and their geometric means:

    RelMetric_i = Metric(reconciled, i) / Metric(base, i)
    AveRelMetric_L = product(RelMetric_i for i in level L) ** (1 / len(L))

A value below one means reconciliation improved the corresponding error.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.average_relative import metric_vector, relative_ratios, geometric_mean
from src.evaluation.wape import wape_components

MATRIX_SCRIPT = (
    PROJECT_ROOT / "scripts" / "evaluation" / "run_full_forecast_reconciliation_matrix.py"
)
ORIGINAL_SCRIPT = (
    PROJECT_ROOT / "scripts" / "evaluation" / "run_original_data_baseline_reconciliation.py"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "tables" / "prior_study_reconciliation_supplement"
)
PAPER_URL = "https://www.sciencedirect.com/science/article/pii/S0969699726001274"

LEARNED_MODELS = (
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
STATISTICAL_MODELS = (
    "seasonal_naive_7",
    "seasonal_naive_364",
    "ets_ana_weekly",
    "sarima_auto_weekly",
)
ALL_MODELS = (*STATISTICAL_MODELS, *LEARNED_MODELS)
DISPLAY_MODELS = {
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
METHOD_CATALOG = (
    ("Base", "Reference", "Unreconciled independent base forecasts"),
    ("Bottom-Up", "Classical", "Keep Airport forecasts and aggregate upward"),
    ("TDGSA", "Classical", "Top-down Gross-Sohl A: average historical proportions"),
    ("TDGSF", "Classical", "Top-down Gross-Sohl F: proportions of historical averages"),
    ("TDFP", "Classical", "Top-down forecast proportions, recomputed by origin and lead"),
    ("OLS", "Optimal", "Identity error covariance"),
    ("WLS", "Optimal", "Diagonal calibration-error variance scaling"),
    ("MinT-S", "Optimal", "Shrinkage calibration-error covariance"),
    ("NSeries", "Structural", "Structural covariance diag(S 1); precision diag(1 / (S 1))"),
    ("LR8", "Low-rank", "Low-rank covariance MinT with rank 8"),
    ("LR16", "Low-rank", "Low-rank covariance MinT with rank 16"),
    ("LR32", "Low-rank", "Low-rank covariance MinT with rank 32"),
)
LEVEL_ORDER = ("europe", "region", "state", "airport", "overall")
EPSILON = 1e-12


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


MATRIX = load_module("prior_study_full_matrix", MATRIX_SCRIPT)
ORIGINAL = load_module("prior_study_original_baselines", ORIGINAL_SCRIPT)
DESIGN = MATRIX.DESIGN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(ALL_MODELS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--raw-glob", default=ORIGINAL.DEFAULT_RAW_GLOB)
    parser.add_argument("--reference-wide", type=Path, default=ORIGINAL.DEFAULT_REFERENCE_WIDE)
    parser.add_argument("--hierarchy-nodes", type=Path, default=ORIGINAL.DEFAULT_HIERARCHY_NODES)
    parser.add_argument("--forecast-root", type=Path, default=MATRIX.DEFAULT_FORECAST_ROOT)
    parser.add_argument("--processed-root", type=Path, default=MATRIX.DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--training-root", type=Path, default=MATRIX.DEFAULT_TRAINING_ROOT)
    parser.add_argument("--core-forecast-root", type=Path, default=MATRIX.EXT.DEFAULT_CORE_FORECAST_ROOT)
    parser.add_argument("--olinear-basis-root", type=Path, default=MATRIX.DEFAULT_BASIS_ROOT)
    parser.add_argument("--history-length", type=int, default=364)
    parser.add_argument("--horizon", type=int, default=28)
    parser.add_argument("--validation-stride", type=int, default=7)
    parser.add_argument("--benchmark-repeats", type=int, default=1)
    parser.add_argument("--target-condition-number", type=float, default=1e10)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DESIGN.SEEDS))
    parser.add_argument(
        "--statistical-cache-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "forecasting" / "phase_b_statistical",
        help="Cache statistical base panels so ETS/SARIMA are not refit on resume.",
    )
    parser.add_argument("--sarima-n-jobs", type=int, default=-1)
    parser.add_argument("--sarima-max-p", type=int, default=2)
    parser.add_argument("--sarima-max-q", type=int, default=2)
    parser.add_argument("--sarima-max-P", type=int, default=1)
    parser.add_argument("--sarima-max-Q", type=int, default=1)
    parser.add_argument(
        "--resume-statistical",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    if len(args.models) != len(set(args.models)):
        parser.error("--models contains duplicates")
    if args.horizon != 28 or args.history_length < 14:
        parser.error("registered supplement requires horizon=28 and history-length>=14")
    if min(args.sarima_max_p, args.sarima_max_q, args.sarima_max_P, args.sarima_max_Q) < 0:
        parser.error("SARIMA maximum orders must be non-negative")
    return args


def matrix_args(args: argparse.Namespace, models: list[str]) -> argparse.Namespace:
    """Create only the argument fields consumed by the stable matrix loader."""
    return argparse.Namespace(
        stage="analyze",
        models=models,
        device="auto",
        traffic=MATRIX.EXT.DEFAULT_TRAFFIC,
        hierarchy_nodes=args.hierarchy_nodes,
        legacy_dlinear_root=MATRIX.EXT.DEFAULT_LEGACY_DLINEAR_ROOT,
        processed_root=args.processed_root,
        training_root=args.training_root,
        forecast_root=args.forecast_root,
        olinear_basis_root=args.olinear_basis_root,
        output_root=args.output_dir,
        core_forecast_root=args.core_forecast_root,
        seeds=list(args.seeds),
        epochs=100,
        patience=10,
        batch_size=32,
        amp=False,
        n_estimators=400,
        learning_rate=0.03,
        max_depth=6,
        ridge_alpha=1.0,
        classical_train_stride=7,
        n_jobs=-1,
        benchmark_repeats=args.benchmark_repeats,
        target_condition_number=args.target_condition_number,
        metric_scope="airport",
        reuse_dlinear_core=True,
        resume=True,
    )


def load_original_hierarchy(args: argparse.Namespace) -> dict[str, Any]:
    dates, airports, bottom_values, mapping, raw_audit = ORIGINAL.load_original_panel(
        args.raw_glob, args.reference_wide, args.hierarchy_nodes
    )
    summing_matrix, level_nodes, incidence = MATRIX.EXT.build_summing_matrix(mapping, "full")
    level_slices = MATRIX.EXT.level_slices(level_nodes)
    node_rows = []
    position = 0
    for level in ("europe", "region", "state", "airport"):
        for node in level_nodes[level]:
            node_rows.append(
                {
                    "node_position": position,
                    "node_id": f"{level.upper()}::{node}",
                    "node_type": level.title(),
                }
            )
            position += 1
    node_metadata = pd.DataFrame(node_rows)
    return {
        "dates": dates,
        "airports": airports,
        "bottom_values": bottom_values,
        "all_values": bottom_values @ summing_matrix.T,
        "mapping": mapping,
        "raw_audit": raw_audit,
        "summing_matrix": np.asarray(summing_matrix, dtype=np.float64),
        "level_nodes": level_nodes,
        "level_slices": level_slices,
        "node_metadata": node_metadata,
        "incidence": incidence,
    }


def historical_top_down_proportions(hierarchy: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    dates = hierarchy["dates"]
    train = DESIGN.PERIODS["base_train"]
    selected = (dates >= train.start) & (dates <= train.end)
    bottom = np.asarray(hierarchy["bottom_values"][selected], dtype=np.float64)
    total = bottom.sum(axis=1)
    valid = total > EPSILON
    if not valid.any():
        raise ValueError("Base-training history has no positive total traffic.")
    tdgsa = (bottom[valid] / total[valid, None]).mean(axis=0)
    tdgsf = bottom.sum(axis=0) / bottom.sum()
    tdgsa /= tdgsa.sum()
    tdgsf /= tdgsf.sum()
    if not np.isclose(tdgsa.sum(), 1.0) or not np.isclose(tdgsf.sum(), 1.0):
        raise ValueError("Historical top-down proportions do not sum to one.")
    return tdgsa, tdgsf


def fixed_projection(summing_matrix: np.ndarray, bottom_weights: np.ndarray, top_position: int) -> np.ndarray:
    projection = np.zeros((summing_matrix.shape[0], summing_matrix.shape[0]), dtype=np.float64)
    projection[:, top_position] = summing_matrix @ bottom_weights
    return projection


def bottom_up_projection(summing_matrix: np.ndarray, airport_slice: slice) -> np.ndarray:
    node_count, bottom_count = summing_matrix.shape
    extractor = np.zeros((bottom_count, node_count), dtype=np.float64)
    extractor[:, airport_slice] = np.eye(bottom_count)
    return summing_matrix @ extractor


def nseries_projection(summing_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Structural WLS: descendant counts are variances, not precisions."""
    structural_counts = summing_matrix @ np.ones(summing_matrix.shape[1], dtype=np.float64)
    if not np.isfinite(structural_counts).all() or np.any(structural_counts <= 0):
        raise ValueError("NSeries requires positive finite descendant counts.")
    precision = np.diag(1.0 / structural_counts)
    projection, _ = MATRIX.LOW_RANK.reconcile_mint(summing_matrix, precision)
    return np.asarray(projection, dtype=np.float64), structural_counts


def children_by_level(panel: Any) -> dict[str, list[tuple[int, np.ndarray]]]:
    """Infer direct children from descendant-Airport indicator rows of S."""
    s = np.asarray(panel.summing_matrix, dtype=np.float64)
    transitions = (("europe", "region"), ("region", "state"), ("state", "airport"))
    result: dict[str, list[tuple[int, np.ndarray]]] = {}
    for parent_level, child_level in transitions:
        parent_positions = np.arange(panel.level_slices[parent_level].start, panel.level_slices[parent_level].stop)
        child_positions = np.arange(panel.level_slices[child_level].start, panel.level_slices[child_level].stop)
        pairs = []
        for parent in parent_positions:
            descendants = s[parent] > 0.5
            children = child_positions[
                np.asarray([np.any((s[child] > 0.5) & descendants) for child in child_positions])
            ]
            children = children[
                np.asarray([np.all((s[child] > 0.5) <= descendants) for child in children])
            ]
            if len(children) == 0:
                raise ValueError(f"No direct {child_level} children found for node {parent}.")
            child_sum = s[children].sum(axis=0)
            if not np.array_equal(child_sum, s[parent]):
                raise ValueError(f"Direct-child partition failed for {parent_level} node {parent}.")
            pairs.append((int(parent), children.astype(int)))
        result[f"{parent_level}_to_{child_level}"] = pairs
    return result


def tdfp_forecast(base: np.ndarray, panel: Any) -> tuple[np.ndarray, dict[str, int]]:
    """Apply forecast-proportion top-down recursively for every sample."""
    forecast = np.zeros_like(base, dtype=np.float64)
    top_position = panel.level_slices["europe"].start
    forecast[:, top_position] = base[:, top_position]
    fallback_counts: dict[str, int] = {}
    for transition, pairs in children_by_level(panel).items():
        fallback_counts[transition] = 0
        for parent, children in pairs:
            child_base = np.maximum(base[:, children], 0.0)
            denominator = child_base.sum(axis=1)
            valid = denominator > EPSILON
            proportions = np.empty_like(child_base)
            proportions[valid] = child_base[valid] / denominator[valid, None]
            proportions[~valid] = 1.0 / len(children)
            fallback_counts[transition] += int((~valid).sum())
            forecast[:, children] = forecast[:, parent, None] * proportions
    coherent = forecast[:, panel.airport_slice] @ panel.summing_matrix.T
    maximum_gap = float(np.max(np.abs(forecast - coherent)))
    if maximum_gap > 1e-7:
        raise ValueError(f"TDFP hierarchy is not coherent: max gap={maximum_gap:.3e}")
    return forecast, fallback_counts


def sarima_auto_forecast(
    histories: np.ndarray,
    horizon: int,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit rolling per-series auto-SARIMA forecasts.

    This is intentionally isolated behind the statistical cache because it is
    the slowest Phase-B base forecaster. Each forecast only sees the 364-day
    history available at its origin. Failed individual fits fall back to the
    weekly seasonal-naive forecast and are counted in the audit.
    """
    try:
        import pmdarima as pm
    except ImportError as error:
        raise ImportError(
            "SARIMA requires pmdarima. Install the project requirements before "
            "running the sarima_auto_weekly shard."
        ) from error

    origins, _, nodes = histories.shape
    seasonal_fallback = ORIGINAL.seasonal_naive(histories, horizon)

    def fit_one(origin: int, node: int) -> tuple[int, int, np.ndarray, str | None]:
        values = np.asarray(histories[origin, :, node], dtype=np.float64)
        try:
            fitted = pm.auto_arima(
                values,
                seasonal=True,
                m=7,
                start_p=0,
                start_q=0,
                start_P=0,
                start_Q=0,
                max_p=args.sarima_max_p,
                max_q=args.sarima_max_q,
                max_P=args.sarima_max_P,
                max_Q=args.sarima_max_Q,
                max_d=1,
                max_D=1,
                stepwise=True,
                suppress_warnings=True,
                error_action="ignore",
                n_jobs=1,
            )
            forecast = np.asarray(fitted.predict(n_periods=horizon), dtype=np.float64)
            if forecast.shape != (horizon,) or not np.isfinite(forecast).all():
                raise ValueError("non-finite or incorrectly shaped SARIMA forecast")
            return origin, node, np.maximum(forecast, 0.0), None
        except Exception as error:  # audited deterministic fallback per failed series-origin
            return origin, node, seasonal_fallback[origin, :, node], type(error).__name__

    fitted = Parallel(n_jobs=args.sarima_n_jobs, verbose=10)(
        delayed(fit_one)(origin, node)
        for origin in range(origins)
        for node in range(nodes)
    )
    forecasts = np.empty((origins, horizon, nodes), dtype=np.float64)
    failures: dict[str, int] = {}
    for origin, node, values, failure in fitted:
        forecasts[origin, :, node] = values
        if failure is not None:
            failures[failure] = failures.get(failure, 0) + 1
    return forecasts, {
        "protocol": "rolling per-origin per-series pmdarima.auto_arima",
        "season_length": 7,
        "fits_requested": origins * nodes,
        "fits_succeeded": origins * nodes - sum(failures.values()),
        "fallback_count": sum(failures.values()),
        "fallback": "Seasonal Naive 7",
        "failure_types": failures,
        "max_orders": {
            "p": args.sarima_max_p,
            "q": args.sarima_max_q,
            "P": args.sarima_max_P,
            "Q": args.sarima_max_Q,
        },
    }


def load_statistical_cache(
    args: argparse.Namespace,
    hierarchy: dict[str, Any],
    model: str,
) -> tuple[Any, dict[str, Any]] | None:
    cache_dir = args.statistical_cache_dir / model
    array_path = cache_dir / "panel.npz"
    index_path = cache_dir / "sample_index.csv"
    audit_path = cache_dir / "audit.json"
    if not args.resume_statistical or not all(
        path.is_file() for path in (array_path, index_path, audit_path)
    ):
        return None
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    expected = {
        "model": model,
        "history_length": args.history_length,
        "horizon": args.horizon,
        "node_count": int(hierarchy["summing_matrix"].shape[0]),
    }
    if any(audit.get(key) != value for key, value in expected.items()):
        return None
    with np.load(array_path) as saved:
        actual = np.asarray(saved["actual"], dtype=np.float64)
        base_forecast = np.asarray(saved["base_forecast"], dtype=np.float64)
    sample_index = pd.read_csv(
        index_path, parse_dates=["origin_date", "target_date"]
    )
    if actual.shape != base_forecast.shape or len(sample_index) != len(actual):
        raise ValueError(f"Invalid statistical cache: {cache_dir}")
    panel = SimpleNamespace(
        sample_index=sample_index,
        node_metadata=hierarchy["node_metadata"],
        summing_matrix=hierarchy["summing_matrix"],
        actual=actual,
        base_forecast=base_forecast,
        level_slices=hierarchy["level_slices"],
        level_nodes=hierarchy["level_nodes"],
        airport_slice=hierarchy["level_slices"]["airport"],
        audit={**audit, "cache_reused": True},
    )
    return panel, panel.audit


def save_statistical_cache(
    args: argparse.Namespace,
    model: str,
    panel: Any,
    audit: dict[str, Any],
) -> None:
    cache_dir = args.statistical_cache_dir / model
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_dir / "panel.npz",
        actual=np.asarray(panel.actual, dtype=np.float64),
        base_forecast=np.asarray(panel.base_forecast, dtype=np.float64),
    )
    panel.sample_index.to_csv(cache_dir / "sample_index.csv", index=False)
    (cache_dir / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def build_statistical_panel(
    args: argparse.Namespace, hierarchy: dict[str, Any], model: str
) -> tuple[Any, dict[str, Any]]:
    cached = load_statistical_cache(args, hierarchy, model)
    if cached is not None:
        print(f"reuse_statistical_cache model={model}", flush=True)
        return cached
    dates = hierarchy["dates"]
    values = hierarchy["all_values"]
    calibration_origins = DESIGN.purged_weekly_origins(
        DESIGN.PERIODS["covariance_calibration_targets"]
    )
    test_origins = DESIGN.purged_weekly_origins(DESIGN.PERIODS["locked_test_targets"])
    calibration_history, calibration_actual, calibration_index = ORIGINAL.build_windows(
        dates, values, calibration_origins, history_length=args.history_length, horizon=args.horizon
    )
    test_history, test_actual, test_index = ORIGINAL.build_windows(
        dates, values, test_origins, history_length=args.history_length, horizon=args.horizon
    )
    audit: dict[str, Any] = {}
    if model == "seasonal_naive_7":
        calibration_forecast = ORIGINAL.seasonal_naive(calibration_history, args.horizon)
        test_forecast = ORIGINAL.seasonal_naive(test_history, args.horizon)
    elif model == "seasonal_naive_364":
        calibration_forecast = ORIGINAL.seasonal_naive(
            calibration_history, args.horizon, season_length=364
        )
        test_forecast = ORIGINAL.seasonal_naive(
            test_history, args.horizon, season_length=364
        )
    elif model == "ets_ana_weekly":
        validation_origins = ORIGINAL.ets_module.validation_origins(
            dates,
            start=DESIGN.PERIODS["base_validation"].start,
            end=DESIGN.PERIODS["base_validation"].end,
            horizon=args.horizon,
            stride=args.validation_stride,
        ) if hasattr(ORIGINAL, "ets_module") else None
        # The imported script loads ETS only inside main(), so load it explicitly here.
        ets_module = load_module("prior_study_ets", ORIGINAL.ETS_SCRIPT)
        if validation_origins is None:
            validation_origins = ets_module.validation_origins(
                dates,
                start=DESIGN.PERIODS["base_validation"].start,
                end=DESIGN.PERIODS["base_validation"].end,
                horizon=args.horizon,
                stride=args.validation_stride,
            )
        validation_history, validation_actual, _ = ORIGINAL.build_windows(
            dates, values, validation_origins, history_length=args.history_length, horizon=args.horizon
        )
        selected, grid = ORIGINAL.tune_ets_by_level(
            ets_module,
            validation_history,
            validation_actual,
            hierarchy["level_slices"],
            horizon=args.horizon,
        )
        calibration_forecast = ORIGINAL.ets_by_level(
            ets_module,
            calibration_history,
            selected,
            hierarchy["level_slices"],
            horizon=args.horizon,
        )
        test_forecast = ORIGINAL.ets_by_level(
            ets_module,
            test_history,
            selected,
            hierarchy["level_slices"],
            horizon=args.horizon,
        )
        audit["ets_parameters_by_level"] = {
            level: {"alpha": pair[0], "gamma": pair[1]} for level, pair in selected.items()
        }
        audit["ets_validation_grid_rows"] = len(grid)
    elif model == "sarima_auto_weekly":
        calibration_forecast, calibration_audit = sarima_auto_forecast(
            calibration_history, args.horizon, args
        )
        test_forecast, test_audit = sarima_auto_forecast(
            test_history, args.horizon, args
        )
        audit["sarima"] = {
            "calibration": calibration_audit,
            "test": test_audit,
        }
    else:
        raise ValueError(model)
    sample_index = pd.concat([calibration_index, test_index], ignore_index=True)
    cache_audit = {
        "model": model,
        "history_length": args.history_length,
        "horizon": args.horizon,
        "node_count": int(hierarchy["summing_matrix"].shape[0]),
        "cache_reused": False,
        **audit,
    }
    panel = SimpleNamespace(
        sample_index=sample_index,
        node_metadata=hierarchy["node_metadata"],
        summing_matrix=hierarchy["summing_matrix"],
        actual=np.concatenate([calibration_actual, test_actual], axis=0),
        base_forecast=np.concatenate(
            [
                calibration_forecast.reshape(len(calibration_index), values.shape[1]),
                test_forecast.reshape(len(test_index), values.shape[1]),
            ],
            axis=0,
        ),
        level_slices=hierarchy["level_slices"],
        level_nodes=hierarchy["level_nodes"],
        airport_slice=hierarchy["level_slices"]["airport"],
        audit=cache_audit,
    )
    save_statistical_cache(args, model, panel, cache_audit)
    return panel, cache_audit


def build_panel(args: argparse.Namespace, hierarchy: dict[str, Any], model: str) -> tuple[Any, dict[str, Any]]:
    if model in STATISTICAL_MODELS:
        return build_statistical_panel(args, hierarchy, model)
    adapted = matrix_args(args, [model])
    panel = MATRIX.EXT.build_panel(MATRIX.extension_args(adapted), model)
    if not np.array_equal(panel.summing_matrix, hierarchy["summing_matrix"]):
        raise ValueError(f"{model}: summing matrix differs from original-data hierarchy.")
    return panel, panel.audit


def grouped_optimal_projections(
    args: argparse.Namespace, panel: Any, calibration_mask: np.ndarray
) -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame]:
    selected: dict[str, dict[str, np.ndarray]] = {}
    covariance_rows: list[pd.DataFrame] = []
    ols, _ = MATRIX.LOW_RANK.reconcile_mint(
        panel.summing_matrix, np.eye(panel.summing_matrix.shape[0])
    )
    for group, (lead_start, lead_end) in DESIGN.HORIZON_GROUPS.items():
        rows = calibration_mask & panel.sample_index["lead"].between(
            lead_start, lead_end
        ).to_numpy()
        errors = panel.actual[rows] - panel.base_forecast[rows]
        methods, covariance, _ = MATRIX.MINT.build_methods(
            errors,
            panel.summing_matrix,
            args.target_condition_number,
            args.benchmark_repeats,
            low_rank_ranks=(8, 16, 32),
        )
        selected[group] = {
            "OLS": np.asarray(ols, dtype=np.float64),
            "WLS": np.asarray(methods["Diagonal WLS"], dtype=np.float64),
            "MinT-S": np.asarray(methods["MinT Shrink"], dtype=np.float64),
            "LR8": np.asarray(methods["Low-rank MinT r=8"], dtype=np.float64),
            "LR16": np.asarray(methods["Low-rank MinT r=16"], dtype=np.float64),
            "LR32": np.asarray(methods["Low-rank MinT r=32"], dtype=np.float64),
        }
        covariance.insert(0, "Horizon Group", group)
        covariance_rows.append(covariance)
    return selected, pd.concat(covariance_rows, ignore_index=True)


def method_forecasts(
    args: argparse.Namespace,
    panel: Any,
    test_mask: np.ndarray,
    optimal: dict[str, dict[str, np.ndarray]],
    fixed: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    index = panel.sample_index.loc[test_mask].reset_index(drop=True)
    actual = np.asarray(panel.actual[test_mask], dtype=np.float64)
    base = np.asarray(panel.base_forecast[test_mask], dtype=np.float64)
    forecasts = {method: base.copy() for method in METHODS}
    for method in ("Bottom-Up", "TDGSA", "TDGSF", "NSeries"):
        forecasts[method] = base @ fixed[method].T
    tdfp, fallbacks = tdfp_forecast(base, panel)
    forecasts["TDFP"] = tdfp
    for group, (lead_start, lead_end) in DESIGN.HORIZON_GROUPS.items():
        rows = index["lead"].between(lead_start, lead_end).to_numpy()
        for method in ("OLS", "WLS", "MinT-S", "LR8", "LR16", "LR32"):
            forecasts[method][rows] = base[rows] @ optimal[group][method].T
    return index, actual, forecasts, {"tdfp_zero_denominator_fallbacks": fallbacks}


def pooled_metrics(actual: np.ndarray, forecast: np.ndarray) -> dict[str, float]:
    error = np.asarray(forecast, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    nonzero = np.abs(actual) > EPSILON
    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.square(error).mean())),
        "MAPE": float(np.abs(error[nonzero] / actual[nonzero]).mean()),
        "WAPE": wape_components(actual, forecast)[2],
    }


def level_positions(panel: Any, level: str) -> np.ndarray:
    if level == "overall":
        return np.arange(panel.summing_matrix.shape[0])
    node_slice = panel.level_slices[level]
    return np.arange(node_slice.start, node_slice.stop)


def evaluate_relative(
    model: str,
    panel: Any,
    actual: np.ndarray,
    forecasts: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    node_ids = panel.node_metadata.sort_values("node_position")["node_id"].astype(str).tolist()
    node_types = panel.node_metadata.sort_values("node_position")["node_type"].str.lower().tolist()
    base_metric = metric_vector(actual, forecasts["Base"])
    series_rows = []
    average_rows = []
    absolute_rows = []
    coherence_rows = []
    for method, forecast in forecasts.items():
        candidate = metric_vector(actual, forecast)
        relative = {name: relative_ratios(candidate[name], base_metric[name])
            for name in ("MAE", "RMSE", "MAPE")}
        for position, node_id in enumerate(node_ids):
            series_rows.append(
                {
                    "Base Forecaster": DISPLAY_MODELS[model],
                    "Reconciliation": method,
                    "Level": node_types[position].title(),
                    "Node": node_id,
                    "Base MAE": base_metric["MAE"][position],
                    "Reconciled MAE": candidate["MAE"][position],
                    "RelMAE": relative["MAE"][position],
                    "Base RMSE": base_metric["RMSE"][position],
                    "Reconciled RMSE": candidate["RMSE"][position],
                    "RelRMSE": relative["RMSE"][position],
                    "Base MAPE": base_metric["MAPE"][position],
                    "Reconciled MAPE": candidate["MAPE"][position],
                    "RelMAPE": relative["MAPE"][position],
                }
            )
        for level in LEVEL_ORDER:
            positions = level_positions(panel, level)
            row: dict[str, Any] = {
                "Base Forecaster": DISPLAY_MODELS[model],
                "Reconciliation": method,
                "Level": level.title(),
                "Series Total": len(positions),
            }
            for metric in ("MAE", "RMSE", "MAPE"):
                value, used, excluded = geometric_mean(relative[metric][positions])
                row[f"AveRel{metric}"] = value
                row[f"{metric} Series Used"] = used
                row[f"{metric} Series Undefined"] = excluded
            average_rows.append(row)
            absolute_rows.append(
                {
                    "Base Forecaster": DISPLAY_MODELS[model],
                    "Reconciliation": method,
                    "Level": level.title(),
                    **pooled_metrics(actual[:, positions], forecast[:, positions]),
                }
            )
        coherent = forecast[:, panel.airport_slice] @ panel.summing_matrix.T
        coherence_rows.append(
            {
                "Base Forecaster": DISPLAY_MODELS[model],
                "Reconciliation": method,
                "Maximum Absolute Coherence Gap": float(np.max(np.abs(forecast - coherent))),
                "Mean Absolute Coherence Gap": float(np.mean(np.abs(forecast - coherent))),
            }
        )
    return (
        pd.DataFrame(series_rows),
        pd.DataFrame(average_rows),
        pd.DataFrame(absolute_rows),
        pd.DataFrame(coherence_rows),
    )


def origin_relative_metrics(
    model: str,
    panel: Any,
    index: pd.DataFrame,
    actual: np.ndarray,
    forecasts: dict[str, np.ndarray],
) -> pd.DataFrame:
    rows = []
    for origin in pd.DatetimeIndex(index["origin_date"].drop_duplicates()):
        selected = index["origin_date"].eq(origin).to_numpy()
        origin_actual = actual[selected]
        base_metric = metric_vector(origin_actual, forecasts["Base"][selected])
        for method, forecast in forecasts.items():
            candidate = metric_vector(origin_actual, forecast[selected])
            relative = {metric: relative_ratios(candidate[metric], base_metric[metric])
                for metric in ("MAE", "RMSE", "MAPE")}
            for level in LEVEL_ORDER:
                positions = level_positions(panel, level)
                row: dict[str, Any] = {
                    "Base Forecaster": DISPLAY_MODELS[model],
                    "Reconciliation": method,
                    "Origin Date": str(origin.date()),
                    "Level": level.title(),
                }
                for metric in ("MAE", "RMSE", "MAPE"):
                    value, used, excluded = geometric_mean(relative[metric][positions])
                    row[f"AveRel{metric}"] = value
                    row[f"{metric} Series Used"] = used
                    row[f"{metric} Series Undefined"] = excluded
                rows.append(row)
    return pd.DataFrame(rows)


def validate_method_results(
    panel: Any, relative: pd.DataFrame, coherence: pd.DataFrame
) -> dict[str, Any]:
    expected_rows = len(METHODS) * panel.summing_matrix.shape[0]
    if len(relative) != expected_rows:
        raise ValueError(f"Relative-series row count {len(relative)} != {expected_rows}.")
    base = relative.loc[relative["Reconciliation"].eq("Base"), ["RelMAE", "RelRMSE", "RelMAPE"]]
    finite = base.to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    base_max_gap = float(np.max(np.abs(finite - 1.0))) if len(finite) else np.nan
    reconciled = coherence.loc[~coherence["Reconciliation"].eq("Base")]
    rec_max_gap = float(reconciled["Maximum Absolute Coherence Gap"].max())
    if base_max_gap > 1e-12:
        raise ValueError(f"Base relative metrics are not one: {base_max_gap:.3e}")
    if rec_max_gap > 1e-5:
        raise ValueError(f"A reconciled forecast is not coherent: {rec_max_gap:.3e}")
    return {
        "expected_relative_series_rows": expected_rows,
        "actual_relative_series_rows": len(relative),
        "base_relative_metric_max_abs_gap_from_one": base_max_gap,
        "reconciled_maximum_absolute_coherence_gap": rec_max_gap,
    }


def main() -> int:
    args = parse_args()
    hierarchy = load_original_hierarchy(args)
    tdgsa, tdgsf = historical_top_down_proportions(hierarchy)
    airport_slice = hierarchy["level_slices"]["airport"]
    top_position = hierarchy["level_slices"]["europe"].start
    nseries, structural_counts = nseries_projection(hierarchy["summing_matrix"])
    fixed = {
        "Bottom-Up": bottom_up_projection(hierarchy["summing_matrix"], airport_slice),
        "TDGSA": fixed_projection(hierarchy["summing_matrix"], tdgsa, top_position),
        "TDGSF": fixed_projection(hierarchy["summing_matrix"], tdgsf, top_position),
        "NSeries": nseries,
    }

    series_frames = []
    average_frames = []
    absolute_frames = []
    coherence_frames = []
    origin_frames = []
    covariance_frames = []
    audits: dict[str, Any] = {}
    for model in args.models:
        print(f"evaluate_start model={model}", flush=True)
        panel, panel_audit = build_panel(args, hierarchy, model)
        calibration_mask, test_mask, temporal_audit = MATRIX.CORE.temporal_masks(panel.sample_index)
        optimal, covariance = grouped_optimal_projections(args, panel, calibration_mask)
        index, actual, forecasts, application_audit = method_forecasts(
            args, panel, test_mask, optimal, fixed
        )
        relative, average, absolute, coherence = evaluate_relative(
            model, panel, actual, forecasts
        )
        validation = validate_method_results(panel, relative, coherence)
        origin = origin_relative_metrics(model, panel, index, actual, forecasts)
        series_frames.append(relative)
        average_frames.append(average)
        absolute_frames.append(absolute)
        coherence_frames.append(coherence)
        origin_frames.append(origin)
        covariance.insert(0, "Base Forecaster", DISPLAY_MODELS[model])
        covariance_frames.append(covariance)
        audits[model] = {
            "panel": panel_audit,
            "temporal": temporal_audit,
            "application": application_audit,
            "validation": validation,
        }
        overall = average.loc[average["Level"].eq("Overall")]
        print(
            overall[["Reconciliation", "AveRelMAE", "AveRelRMSE", "AveRelMAPE"]].to_string(index=False),
            flush=True,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    method_catalog = pd.DataFrame(METHOD_CATALOG, columns=["Method", "Family", "Definition"])
    method_catalog.to_csv(args.output_dir / "method_catalog.csv", index=False)
    relative_all = pd.concat(series_frames, ignore_index=True)
    average_all = pd.concat(average_frames, ignore_index=True)
    absolute_all = pd.concat(absolute_frames, ignore_index=True)
    coherence_all = pd.concat(coherence_frames, ignore_index=True)
    origin_all = pd.concat(origin_frames, ignore_index=True)
    covariance_all = pd.concat(covariance_frames, ignore_index=True)
    relative_all.to_csv(args.output_dir / "relative_accuracy_by_series.csv", index=False)
    average_all.to_csv(args.output_dir / "average_relative_accuracy.csv", index=False)
    absolute_all.to_csv(args.output_dir / "absolute_metrics_by_level.csv", index=False)
    coherence_all.to_csv(args.output_dir / "coherence_audit.csv", index=False)
    origin_all.to_csv(args.output_dir / "average_relative_accuracy_by_origin.csv", index=False)
    covariance_all.to_csv(args.output_dir / "covariance_audit.csv", index=False)
    proportions = pd.DataFrame(
        {
            "Airport": hierarchy["airports"],
            "TDGSA Proportion": tdgsa,
            "TDGSF Proportion": tdgsf,
        }
    )
    proportions.to_csv(args.output_dir / "historical_top_down_proportions.csv", index=False)
    structural = pd.DataFrame(
        {
            "Node": hierarchy["node_metadata"].sort_values("node_position")["node_id"],
            "NSeries Structural Count": structural_counts,
        }
    )
    structural.to_csv(args.output_dir / "nseries_structural_counts.csv", index=False)
    overall = average_all.loc[average_all["Level"].eq("Overall")].copy()
    overall.to_csv(args.output_dir / "average_relative_accuracy_overall.csv", index=False)
    model_order = [DISPLAY_MODELS[model] for model in args.models]
    airport = absolute_all.loc[absolute_all["Level"].eq("Airport")].copy()
    wape_matrix = airport.pivot(
        index="Base Forecaster", columns="Reconciliation", values="WAPE"
    ).reindex(index=model_order, columns=METHODS)
    wape_matrix.to_csv(args.output_dir / "matrix_airport_wape.csv")
    wape_gain = wape_matrix["Base"].to_numpy()[:, None] - wape_matrix.to_numpy()
    pd.DataFrame(wape_gain, index=wape_matrix.index, columns=wape_matrix.columns).to_csv(
        args.output_dir / "matrix_airport_wape_gain.csv"
    )
    for metric in ("AveRelMAE", "AveRelRMSE", "AveRelMAPE"):
        matrix = overall.pivot(
            index="Base Forecaster", columns="Reconciliation", values=metric
        ).reindex(index=model_order, columns=METHODS)
        matrix.to_csv(args.output_dir / f"matrix_{metric.lower()}.csv")
    config = {
        "experiment": "prior_study_reconciliation_supplement",
        "paper": PAPER_URL,
        "models": list(args.models),
        "methods": list(METHODS),
        "method_catalog": [
            {"method": method, "family": family, "definition": definition}
            for method, family, definition in METHOD_CATALOG
        ],
        "periods": {name: asdict(period) for name, period in DESIGN.PERIODS.items()},
        "horizon_groups": {name: list(bounds) for name, bounds in DESIGN.HORIZON_GROUPS.items()},
        "relative_metric_definition": "per-series reconciled metric / per-series Base metric",
        "average_relative_metric_definition": "full-level geometric mean of Rec/Base ratios; zero included; undefined member propagates NaN; no denominator floor",
        "historical_proportion_fit_period": asdict(DESIGN.PERIODS["base_train"]),
        "nseries_covariance": "diag(S @ ones(bottom_count))",
        "nseries_precision": "diag(1 / (S @ ones(bottom_count)))",
        "raw_audit": hierarchy["raw_audit"],
        "audits": audits,
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\noutputs={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
