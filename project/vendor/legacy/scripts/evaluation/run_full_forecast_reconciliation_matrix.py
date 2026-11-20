#!/usr/bin/env python3
"""Run the complete base-forecaster x reconciliation benchmark.

The experiment uses the registered 103-node Europe/Region/State/Airport panel.
Base models are trained independently at every hierarchy level.  Covariance
estimators are fitted on the purged 2023-2024 calibration targets and the final
metrics are computed only on the locked 2025-01-01--2026-03-31 test targets.

The output requested most often is ``forecast_reconciliation_matrix.csv``:
six base forecasters x ten reconciliation methods with Airport MAE/RMSE/WAPE.
``forecast_reconciliation_metrics_detailed.csv`` additionally contains every
hierarchy-level and overall metric.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTENSION_SCRIPT = (
    PROJECT_ROOT / "scripts" / "evaluation" / "run_low_rank_mint_extension_experiment.py"
)


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


EXT = load_module("full_forecast_matrix_extension", EXTENSION_SCRIPT)
DESIGN = EXT.DESIGN
CORE = EXT.CORE
LOW_RANK = EXT.LOW_RANK
MINT = EXT.MINT

BASE_MODELS = ("ridge", "xgboost", "lightgbm", "dlinear", "timemixer", "olinear")
SUPPORTED_MODELS = (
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
CLASSICAL_MODELS = ("ridge", "xgboost", "lightgbm")
NEURAL_MODELS = ("linear", "nlinear", "dlinear", "olinear", "timemixer", "timemixerpp")
DISPLAY_MODELS = {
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
RECONCILIATIONS = (
    "Base",
    "OLS",
    "WLS",
    "MinT-Sample",
    "MinT-Shrink",
    "LR1",
    "LR2",
    "LR4",
    "LR8",
    "LR16",
)
RANKS = (1, 2, 4, 8, 16)
METHOD_SOURCES = {
    "Base": "Base Forecast",
    "OLS": "OLS",
    "WLS": "Diagonal WLS",
    "MinT-Sample": "MinT Sample",
    "MinT-Shrink": "MinT Shrink",
    **{f"LR{rank}": f"Low-rank MinT r={rank}" for rank in RANKS},
}
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "tables" / "full_forecast_reconciliation_matrix"
# Reuse already validated extension forecasts when they exist.  New classical
# model directories are additive and do not alter the registered neural runs.
DEFAULT_FORECAST_ROOT = EXT.DEFAULT_FORECAST_ROOT
DEFAULT_TRAINING_ROOT = EXT.DEFAULT_TRAINING_ROOT
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed" / "low_rank_mint_extension"
DEFAULT_BASIS_ROOT = PROJECT_ROOT / "artifacts" / "olinear_basis_low_rank_mint_extension"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run six forecasters x ten hierarchical reconciliation methods."
    )
    parser.add_argument("--stage", choices=("prepare", "train", "analyze", "all"), default="all")
    parser.add_argument("--models", nargs="+", choices=SUPPORTED_MODELS, default=list(BASE_MODELS))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a torch device")
    parser.add_argument("--traffic", type=Path, default=EXT.DEFAULT_TRAFFIC)
    parser.add_argument("--hierarchy-nodes", type=Path, default=EXT.DEFAULT_HIERARCHY_NODES)
    parser.add_argument("--legacy-dlinear-root", type=Path, default=EXT.DEFAULT_LEGACY_DLINEAR_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--forecast-root", type=Path, default=DEFAULT_FORECAST_ROOT)
    parser.add_argument("--olinear-basis-root", type=Path, default=DEFAULT_BASIS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--core-forecast-root", type=Path, default=EXT.DEFAULT_CORE_FORECAST_ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DESIGN.SEEDS))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument(
        "--classical-train-stride",
        type=int,
        default=7,
        help="Use every Nth training origin for pooled direct classical models.",
    )
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--benchmark-repeats", type=int, default=1)
    parser.add_argument("--target-condition-number", type=float, default=1e10)
    parser.add_argument("--metric-scope", choices=("airport", "overall"), default="airport")
    parser.add_argument("--reuse-dlinear-core", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("--models contains duplicates")
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        parser.error("--seeds must contain at least one unique seed")
    if args.classical_train_stride < 1:
        parser.error("--classical-train-stride must be positive")
    if args.n_estimators < 1 or args.ridge_alpha <= 0:
        parser.error("classical model hyperparameters must be positive")
    return args


def extension_args(args: argparse.Namespace, models: list[str] | None = None) -> argparse.Namespace:
    """Adapt this CLI to the stable extension pipeline's argument contract."""
    return argparse.Namespace(
        stage=args.stage,
        preset=None,
        models=list(args.models if models is None else models),
        hierarchy="full",
        device=args.device,
        traffic=args.traffic,
        hierarchy_nodes=args.hierarchy_nodes,
        legacy_dlinear_root=args.legacy_dlinear_root,
        processed_root=args.processed_root,
        training_root=args.training_root,
        forecast_root=args.forecast_root,
        olinear_basis_root=args.olinear_basis_root,
        table_root=args.output_root / "extension_tables",
        report_root=args.output_root / "extension_reports",
        core_forecast_root=args.core_forecast_root,
        seeds=list(args.seeds),
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        amp=args.amp,
        bootstrap_reps=0,
        bootstrap_block_origins=4,
        bootstrap_block_sensitivity=[8, 13],
        bootstrap_confidence_levels=[0.95],
        bootstrap_seed=20260817,
        noninferiority_margin=0.0002,
        noninferiority_sensitivity_margins=[0.0001, 0.0005],
        benchmark_repeats=args.benchmark_repeats,
        target_condition_number=args.target_condition_number,
        additional_experiments=False,
        reuse_dlinear_core=args.reuse_dlinear_core,
        resume=args.resume,
    )


def prepare(args: argparse.Namespace) -> None:
    EXT.prepare(extension_args(args))


def selected_classical_models(args: argparse.Namespace) -> list[str]:
    return [model for model in args.models if model in CLASSICAL_MODELS]


def selected_neural_models(args: argparse.Namespace) -> list[str]:
    return [model for model in args.models if model in NEURAL_MODELS]


def build_classical_design(
    x: np.ndarray,
    y_mark: np.ndarray,
    *,
    origin_indices: np.ndarray,
) -> sparse.csr_matrix:
    """Build a pooled direct-horizon design without materializing 364 lags."""
    selected = np.asarray(x[origin_indices], dtype=np.float32)
    marks = np.asarray(y_mark[origin_indices], dtype=np.float32)
    origins, _, channels = selected.shape
    horizon = marks.shape[1]
    lag_days = (1, 2, 3, 7, 14, 21, 28, 56, 84, 182, 364)
    lag_features = np.stack([selected[:, -lag, :] for lag in lag_days], axis=-1)
    rolling = []
    for width in (7, 28, 91, 364):
        window = selected[:, -width:, :]
        rolling.extend((window.mean(axis=1), window.std(axis=1)))
    history = np.concatenate([lag_features, np.stack(rolling, axis=-1)], axis=-1)
    trend = (selected[:, -28:, :].mean(axis=1) - selected[:, -56:-28, :].mean(axis=1))[..., None]
    history = np.concatenate([history, trend], axis=-1)
    history = np.repeat(history[:, :, None, :], horizon, axis=2)
    target_marks = np.repeat(marks[:, None, :, :], channels, axis=1)
    lead = np.broadcast_to(
        np.linspace(1.0 / horizon, 1.0, horizon, dtype=np.float32)[None, None, :, None],
        (origins, channels, horizon, 1),
    )
    numeric = np.concatenate([history, target_marks, lead], axis=-1).reshape(
        origins * channels * horizon, -1
    )
    node_codes = np.tile(np.repeat(np.arange(channels), horizon), origins)
    row_indices = np.arange(len(node_codes))
    node_one_hot = sparse.csr_matrix(
        (np.ones(len(node_codes), dtype=np.float32), (row_indices, node_codes)),
        shape=(len(node_codes), channels),
    )
    return sparse.hstack([sparse.csr_matrix(numeric), node_one_hot], format="csr")


def flatten_targets(y: np.ndarray, origin_indices: np.ndarray) -> np.ndarray:
    selected = np.asarray(y[origin_indices], dtype=np.float32)
    return selected.transpose(0, 2, 1).reshape(-1)


def make_classical_estimator(model: str, args: argparse.Namespace, seed: int) -> Any:
    if model == "ridge":
        return Ridge(alpha=args.ridge_alpha, solver="lsqr")
    if model == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            objective="reg:squarederror",
            n_estimators=args.n_estimators,
            learning_rate=args.learning_rate,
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
            learning_rate=args.learning_rate,
            max_depth=args.max_depth,
            num_leaves=min(63, 2 ** max(1, args.max_depth)),
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=args.n_jobs,
            verbosity=-1,
        )
    raise ValueError(f"Not a classical model: {model}")


def required_classical_artifacts(destination: Path) -> list[Path]:
    return [
        destination / "oos_predictions.csv",
        destination / "best_model.pt",
        destination / "scaler_statistics.csv",
        destination / "run_config.json",
    ]


def classical_run_is_complete(destination: Path) -> bool:
    return all(path.is_file() for path in required_classical_artifacts(destination))


def prediction_frame(
    model: str,
    seed: int,
    level: str,
    y_dates: np.ndarray,
    channels: list[str],
    actual: np.ndarray,
    forecast: np.ndarray,
) -> pd.DataFrame:
    origins, horizon, channel_count = actual.shape
    return pd.DataFrame(
        {
            "model": model,
            "seed": seed,
            "hierarchy_level": level,
            "node_id": np.tile(np.asarray(channels), origins * horizon),
            "origin_date": np.repeat(y_dates[:, 0], horizon * channel_count),
            "target_date": np.repeat(y_dates[:, :, None], channel_count, axis=2).reshape(-1),
            "lead": np.tile(np.repeat(np.arange(1, horizon + 1), channel_count), origins),
            "actual": actual.reshape(-1),
            "forecast": forecast.reshape(-1),
        }
    )[list(DESIGN.FORECAST_COLUMNS)].sort_values(["origin_date", "lead", "node_id"])


def train_classical_levels(args: argparse.Namespace) -> None:
    models = selected_classical_models(args)
    if not models:
        return
    ext_args = extension_args(args)
    expected_origins = EXT.expected_origins().to_numpy(dtype="datetime64[ns]")
    for level in EXT.hierarchy_levels("full"):
        data_dir = args.processed_root / "full" / level / "L364_T28"
        metadata = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
        channels = [str(channel) for channel in metadata["channels"]]
        scaler = pd.read_csv(data_dir / "scaler_statistics.csv")
        scaler = scaler.set_index("channel").reindex(channels)
        means = scaler["mean"].to_numpy(dtype=float)
        scales = scaler["scale"].to_numpy(dtype=float)
        with np.load(data_dir / "train_windows.npz") as train_npz:
            train_x = train_npz["X"]
            train_y = train_npz["Y"]
            train_mark = train_npz["Y_mark"]
        with np.load(data_dir / "test_windows.npz") as test_npz:
            test_x = test_npz["X"]
            test_y = test_npz["Y"]
            test_mark = test_npz["Y_mark"]
            test_dates = test_npz["Y_dates"]
        train_indices = np.arange(0, len(train_x), args.classical_train_stride, dtype=int)
        test_origin_dates = test_dates[:, 0].astype("datetime64[ns]")
        test_indices = np.flatnonzero(np.isin(test_origin_dates, expected_origins))
        if len(test_indices) != len(EXT.expected_origins()):
            raise ValueError(
                f"{level}: expected {len(EXT.expected_origins())} OOS origins, found {len(test_indices)}"
            )
        print(
            f"classical_design level={level} train_origins={len(train_indices)} "
            f"oos_origins={len(test_indices)} channels={len(channels)}",
            flush=True,
        )
        train_design = build_classical_design(train_x, train_mark, origin_indices=train_indices)
        train_target = flatten_targets(train_y, train_indices)
        test_design = build_classical_design(test_x, test_mark, origin_indices=test_indices)
        selected_actual_scaled = test_y[test_indices]
        selected_dates = test_dates[test_indices]
        for model in models:
            for seed in args.seeds:
                destination = args.forecast_root / "full" / model / level / f"seed_{seed}"
                if args.resume and classical_run_is_complete(destination):
                    print(f"resume_skip_complete model={model} level={level} seed={seed}", flush=True)
                    continue
                destination.mkdir(parents=True, exist_ok=True)
                estimator = make_classical_estimator(model, args, seed)
                started = time.perf_counter()
                print(
                    f"classical_fit model={model} level={level} seed={seed} "
                    f"rows={train_design.shape[0]:,} features={train_design.shape[1]}",
                    flush=True,
                )
                estimator.fit(train_design, train_target)
                predicted_scaled = np.asarray(estimator.predict(test_design), dtype=float).reshape(
                    len(test_indices), len(channels), metadata["pred_len"]
                ).transpose(0, 2, 1)
                actual = selected_actual_scaled * scales[None, None, :] + means[None, None, :]
                forecast = predicted_scaled * scales[None, None, :] + means[None, None, :]
                forecast = np.maximum(forecast, 0.0)
                predictions = prediction_frame(
                    model, seed, level, selected_dates, channels, actual, forecast
                )
                predictions.to_csv(destination / "oos_predictions.csv", index=False)
                joblib.dump(estimator, destination / "best_model.pt", compress=3)
                shutil.copy2(data_dir / "scaler_statistics.csv", destination / "scaler_statistics.csv")
                config = {
                    "experiment": "full_forecast_reconciliation_matrix",
                    "model": model,
                    "seed": seed,
                    "periods": {name: asdict(period) for name, period in DESIGN.PERIODS.items()},
                    "forecast_protocol": {
                        "type": "pooled_direct_multi_horizon",
                        "input_length": metadata["seq_len"],
                        "horizon": metadata["pred_len"],
                        "origin_stride_days": DESIGN.ORIGIN_STRIDE_DAYS,
                        "classical_train_stride": args.classical_train_stride,
                        "standardized_target": True,
                    },
                    "hyperparameters": {
                        "n_estimators": args.n_estimators if model != "ridge" else None,
                        "learning_rate": args.learning_rate if model != "ridge" else None,
                        "max_depth": args.max_depth if model != "ridge" else None,
                        "ridge_alpha": args.ridge_alpha if model == "ridge" else None,
                    },
                    "provenance": {
                        "independently_trained": True,
                        "training_level": level,
                        "checkpoint": str((destination / "best_model.pt").resolve()),
                        "scaler": str((destination / "scaler_statistics.csv").resolve()),
                        "airport_forecast_aggregation_used": False,
                        "shared_checkpoint_across_levels": False,
                    },
                    "runtime_seconds": time.perf_counter() - started,
                }
                (destination / "run_config.json").write_text(
                    json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(
                    f"classical_done model={model} level={level} seed={seed} "
                    f"seconds={config['runtime_seconds']:.1f}",
                    flush=True,
                )
                del estimator, predicted_scaled, predictions
                gc.collect()
        del train_design, train_target, test_design, train_x, train_y, test_x, test_y
        gc.collect()
    for model in models:
        EXT.strict_preflight(ext_args, model)


def train(args: argparse.Namespace) -> None:
    neural = selected_neural_models(args)
    if neural:
        pending: list[str] = []
        for model in neural:
            model_args = extension_args(args, [model])
            required = [
                args.forecast_root / "full" / model / level / f"seed_{seed}" / filename
                for level in EXT.hierarchy_levels("full")
                for seed in args.seeds
                for filename in (
                    "oos_predictions.csv",
                    "best_model.pt",
                    "scaler_statistics.csv",
                    "run_config.json",
                )
            ]
            if args.resume and all(path.is_file() for path in required):
                EXT.strict_preflight(model_args, model)
                print(f"resume_skip_complete model={model} all_levels", flush=True)
            else:
                pending.append(model)
        if pending:
            neural_args = extension_args(args, pending)
            EXT.train_model_levels(neural_args)
            EXT.normalize_artifacts(neural_args)
            for model in pending:
                EXT.strict_preflight(neural_args, model)
    train_classical_levels(args)


def grouped_projections(
    panel: EXT.ExtensionPanel,
    calibration_mask: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict[str, dict[str, np.ndarray | None]], pd.DataFrame]:
    projections: dict[str, dict[str, np.ndarray | None]] = {}
    covariance_rows: list[pd.DataFrame] = []
    ols, _ = LOW_RANK.reconcile_mint(
        panel.summing_matrix, np.eye(panel.summing_matrix.shape[0])
    )
    for group, (lead_start, lead_end) in DESIGN.HORIZON_GROUPS.items():
        selected = calibration_mask & panel.sample_index["lead"].between(
            lead_start, lead_end
        ).to_numpy()
        errors = panel.actual[selected] - panel.base_forecast[selected]
        built, covariance, _ = MINT.build_methods(
            errors,
            panel.summing_matrix,
            args.target_condition_number,
            args.benchmark_repeats,
            low_rank_ranks=RANKS,
        )
        built["OLS"] = ols
        projections[group] = {
            reconciliation: built[source] if source != "Base Forecast" else None
            for reconciliation, source in METHOD_SOURCES.items()
        }
        covariance.insert(0, "Horizon Group", group)
        covariance_rows.append(covariance)
    return projections, pd.concat(covariance_rows, ignore_index=True)


def evaluate_model(
    args: argparse.Namespace, model: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    ext_args = extension_args(args)
    preflight = EXT.strict_preflight(ext_args, model)
    panel = EXT.build_panel(ext_args, model)
    calibration_mask, test_mask, split = CORE.temporal_masks(panel.sample_index)
    projections, covariance = grouped_projections(panel, calibration_mask, args)
    test_index = panel.sample_index.loc[test_mask].reset_index(drop=True)
    actual = panel.actual[test_mask]
    base = panel.base_forecast[test_mask]
    detailed_rows: list[dict[str, Any]] = []
    for reconciliation in RECONCILIATIONS:
        forecast = base.copy()
        if reconciliation != "Base":
            for group, (lead_start, lead_end) in DESIGN.HORIZON_GROUPS.items():
                rows = test_index["lead"].between(lead_start, lead_end).to_numpy()
                projection = np.asarray(projections[group][reconciliation])
                forecast[rows] = base[rows] @ projection.T
        metrics = EXT.evaluate_forecast(panel, actual, forecast)
        detailed_rows.append(
            {
                "Base Forecaster": DISPLAY_MODELS[model],
                "Reconciliation": reconciliation,
                **metrics,
            }
        )
    detailed = pd.DataFrame(detailed_rows)
    prefix = "Airport" if args.metric_scope == "airport" else "Overall"
    summary = detailed[
        [
            "Base Forecaster",
            "Reconciliation",
            f"{prefix} MAE",
            f"{prefix} RMSE",
            f"{prefix} WAPE",
        ]
    ].rename(
        columns={f"{prefix} MAE": "MAE", f"{prefix} RMSE": "RMSE", f"{prefix} WAPE": "WAPE"}
    )
    audit = {"preflight": preflight, "panel": panel.audit, "split": split}
    return summary, detailed, covariance, audit


def markdown_table(frame: pd.DataFrame) -> str:
    formatted = frame.copy()
    for column in ("MAE", "RMSE", "WAPE"):
        if column in formatted:
            formatted[column] = formatted[column].map(lambda value: f"{value:.6f}")
    headers = list(formatted.columns)
    rows = [[str(value) for value in row] for row in formatted.itertuples(index=False, name=None)]
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]

    def render(values: list[str]) -> str:
        return "| " + " | ".join(value.ljust(width) for value, width in zip(values, widths)) + " |"

    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    return "\n".join([render(headers), separator, *(render(row) for row in rows)])


def analyze(args: argparse.Namespace) -> None:
    summaries: list[pd.DataFrame] = []
    detailed: list[pd.DataFrame] = []
    covariance: list[pd.DataFrame] = []
    audits: dict[str, Any] = {}
    for model in args.models:
        print(f"analyze_start model={model}", flush=True)
        model_summary, model_detailed, model_covariance, audit = evaluate_model(args, model)
        summaries.append(model_summary)
        detailed.append(model_detailed)
        model_covariance.insert(0, "Base Forecaster", DISPLAY_MODELS[model])
        covariance.append(model_covariance)
        audits[model] = audit
    summary = pd.concat(summaries, ignore_index=True)
    detail = pd.concat(detailed, ignore_index=True)
    covariance_audit = pd.concat(covariance, ignore_index=True)
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_root / "forecast_reconciliation_matrix.csv"
    summary.to_csv(summary_path, index=False)
    detail.to_csv(args.output_root / "forecast_reconciliation_metrics_detailed.csv", index=False)
    covariance_audit.to_csv(args.output_root / "covariance_method_audit.csv", index=False)
    config = {
        "experiment": "full_forecast_reconciliation_matrix",
        "models": list(args.models),
        "reconciliations": list(RECONCILIATIONS),
        "metric_scope": args.metric_scope,
        "seeds": list(args.seeds),
        "periods": {name: asdict(period) for name, period in DESIGN.PERIODS.items()},
        "horizon_groups": {name: list(bounds) for name, bounds in DESIGN.HORIZON_GROUPS.items()},
        "audits": audits,
    }
    (args.output_root / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = (
        "# Full Forecast/Reconciliation Matrix\n\n"
        f"Metric scope: **{args.metric_scope}**  \n"
        "Calibration targets: 2023-01-01 to 2024-12-31  \n"
        "Locked-test targets: 2025-01-01 to 2026-03-31\n\n"
        + markdown_table(summary)
        + "\n"
    )
    (args.output_root / "forecast_reconciliation_matrix.md").write_text(report, encoding="utf-8")
    print("\n" + summary.to_string(index=False), flush=True)
    print(f"summary={summary_path}", flush=True)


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
