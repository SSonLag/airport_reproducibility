#!/usr/bin/env python3
"""Run the controlled Traffic HDLinear geometry experiment.

The official Traffic loader, 70/10/20 split, train-only standardization, MSE
objective, DLinear temporal backbone, and standardized-scale evaluation are
reused from ``run_ltsf_traffic_three_model_pilot.py``.  Only a lightweight
static channel-relation residual differs between controlled model variants.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(PROJECT_ROOT))

from scripts.evaluation.run_ltsf_traffic_three_model_pilot import (  # noqa: E402
    DEFAULT_DATA,
    ModelRunSpec,
    load_traffic,
    make_loaders,
    seed_everything,
    select_device,
    sha256_file,
)
from src.module import ModelConfig, build_model  # noqa: E402


DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "hdlinear_traffic_pilot"
MODEL_ORDER = (
    "dlinear",
    "euclidean_dlinear",
    "cosine_dlinear",
    "hdlinear_fixed",
    "hdlinear_learnable",
)
RELATION_MODELS = set(MODEL_ORDER) - {"dlinear"}
GEOMETRY_LABELS = {
    "euclidean_dlinear": "euclidean",
    "cosine_dlinear": "cosine",
    "hdlinear_fixed": "hyperbolic_fixed",
    "hdlinear_learnable": "hyperbolic_learnable",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=list(MODEL_ORDER))
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--pred-len", type=int, default=96)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="100 matches the verified DLinear Traffic baseline schedule.",
    )
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument(
        "--early-stopping",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Disabled by default to match the verified 100-epoch DLinear baseline.",
    )
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--embedding-dim", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--fixed-curvature", type=float, default=1.0)
    parser.add_argument("--initial-alpha", type=float, default=1e-3)
    parser.add_argument("--initial-gate", type=float, default=1.0)
    parser.add_argument(
        "--self-loop", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--matmul-precision", choices=("highest", "high", "medium"), default="high"
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Debug/smoke only; omit for the final experiment.",
    )
    parser.add_argument(
        "--max-eval-batches",
        type=int,
        default=None,
        help="Debug/smoke only; omit for the final experiment.",
    )
    args = parser.parse_args(argv)
    if min(args.seq_len, args.pred_len, args.epochs, args.patience) <= 0:
        parser.error("sequence lengths, epochs, and patience must be positive")
    if args.top_k <= 0 or args.temperature <= 0 or args.fixed_curvature <= 0:
        parser.error("top-k, temperature, and fixed-curvature must be positive")
    if not 0.0 < args.initial_alpha < 1.0:
        parser.error("initial-alpha must be strictly between zero and one")
    if args.min_delta < 0 or args.num_workers < 0:
        parser.error("min-delta and num-workers must be non-negative")
    if args.max_train_batches is not None and args.max_train_batches <= 0:
        parser.error("max-train-batches must be positive when provided")
    if args.max_eval_batches is not None and args.max_eval_batches <= 0:
        parser.error("max-eval-batches must be positive when provided")
    if len(set(args.models)) != len(args.models):
        parser.error("--models must not contain duplicates")
    return args


def common_spec(args: argparse.Namespace) -> ModelRunSpec:
    """Use the verified DLinear optimizer and schedule for every geometry."""
    return ModelRunSpec(
        batch_size=16,
        learning_rate=0.05,
        scheduler="half_each_epoch",
        params={
            "individual": False,
            "embedding_dim": args.embedding_dim,
            "relation_top_k": args.top_k,
            "temperature": args.temperature,
            "self_loop": args.self_loop,
            "initial_curvature": args.fixed_curvature,
            "initial_alpha": args.initial_alpha,
            "initial_gate": args.initial_gate,
        },
    )


def relation_diagnostics(model: nn.Module) -> dict[str, Any]:
    if hasattr(model, "relation_diagnostics"):
        return dict(model.relation_diagnostics())
    return {
        "geometry": "none",
        "curvature_mode": None,
        "curvature": None,
        "alpha": 0.0,
        "gate": 0.0,
        "effective_correction_scale": 0.0,
        "temperature": None,
        "max_embedding_norm": None,
        "mean_embedding_norm": None,
        "average_pairwise_measure": None,
        "average_hyperbolic_distance": None,
        "average_euclidean_distance": None,
        "average_cosine_similarity": None,
        "relation_entropy": None,
        "relation_density": 0.0,
        "neighbor_sparsity": 1.0,
        "top_k": 0,
        "self_loop": False,
    }


def _batch_limit_reached(index: int, limit: int | None) -> bool:
    return limit is not None and index >= limit


def evaluate_mse(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
    max_batches: int | None,
) -> float:
    model.eval()
    squared_sum = 0.0
    element_count = 0
    with torch.inference_mode():
        for batch_index, (x, y, _marks) in enumerate(loader):
            if _batch_limit_reached(batch_index, max_batches):
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                enabled=amp and device.type == "cuda",
                dtype=torch.float16,
            ):
                prediction = model(x)
            if prediction.shape != y.shape or not torch.isfinite(prediction).all():
                raise FloatingPointError(
                    f"Invalid predictions: {tuple(prediction.shape)} vs {tuple(y.shape)}"
                )
            squared_sum += (prediction.float() - y.float()).square().sum().item()
            element_count += y.numel()
    if element_count == 0:
        raise RuntimeError("Evaluation loader produced no batches.")
    return squared_sum / element_count


def _assert_finite_gradients(model: nn.Module, model_name: str, epoch: int) -> None:
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(
                f"Non-finite gradient for {model_name}.{name} at epoch {epoch}."
            )


def _checkpoint_signature(
    name: str, args: argparse.Namespace, channels: int
) -> dict[str, Any]:
    return {
        "model": name,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "channels": channels,
        "epochs": args.epochs,
        "embedding_dim": args.embedding_dim,
        "top_k": args.top_k,
        "temperature": args.temperature,
        "fixed_curvature": args.fixed_curvature,
        "initial_alpha": args.initial_alpha,
        "initial_gate": args.initial_gate,
        "self_loop": args.self_loop,
        "max_train_batches": args.max_train_batches,
        "max_eval_batches": args.max_eval_batches,
    }


def train_model(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    spec: ModelRunSpec,
    args: argparse.Namespace,
    device: torch.device,
    checkpoint_path: Path,
    channels: int,
) -> tuple[list[dict[str, Any]], int, float, float]:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=spec.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    loss_fn = nn.MSELoss()
    signature = _checkpoint_signature(name, args, channels)
    history: list[dict[str, Any]] = []
    best_epoch = 0
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    start_epoch = 1
    elapsed_before_resume = 0.0

    if args.resume and checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("signature") != signature:
            raise ValueError(f"Checkpoint configuration mismatch: {checkpoint_path}")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        history = checkpoint["history"]
        best_epoch = checkpoint["best_epoch"]
        best_loss = checkpoint["best_loss"]
        best_state = checkpoint["best_state"]
        stale_epochs = checkpoint["stale_epochs"]
        start_epoch = checkpoint["completed_epoch"] + 1
        elapsed_before_resume = checkpoint.get("elapsed_seconds", 0.0)
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng_state"].cpu(), device)
        if train_loader.generator is not None and checkpoint.get("loader_rng_state") is not None:
            train_loader.generator.set_state(checkpoint["loader_rng_state"].cpu())
        print(f"model={name} resume_from_epoch={start_epoch - 1}", flush=True)

    started = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_squared = 0.0
        epoch_elements = 0
        epoch_started = time.perf_counter()
        for batch_index, (x, y, _marks) in enumerate(train_loader):
            if _batch_limit_reached(batch_index, args.max_train_batches):
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                enabled=args.amp and device.type == "cuda",
                dtype=torch.float16,
            ):
                prediction = model(x)
                loss = loss_fn(prediction, y)
            if not torch.isfinite(prediction).all() or not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {name} output/loss at epoch {epoch}.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            _assert_finite_gradients(model, name, epoch)
            scaler.step(optimizer)
            scaler.update()
            epoch_squared += loss.item() * y.numel()
            epoch_elements += y.numel()
        if epoch_elements == 0:
            raise RuntimeError("Training loader produced no batches.")

        valid_loss = evaluate_mse(
            model, valid_loader, device, args.amp, args.max_eval_batches
        )
        train_loss = epoch_squared / epoch_elements
        diagnostics = relation_diagnostics(model)
        row: dict[str, Any] = {
            "epoch": epoch,
            "train_mse": train_loss,
            "valid_mse": valid_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.perf_counter() - epoch_started,
            **diagnostics,
        }
        history.append(row)
        print(
            f"model={name} epoch={epoch}/{args.epochs} train_mse={train_loss:.6f} "
            f"valid_mse={valid_loss:.6f} curvature={diagnostics['curvature']} "
            f"alpha={diagnostics['alpha']:.6g} max_norm={diagnostics['max_embedding_norm']} "
            f"mean_norm={diagnostics['mean_embedding_norm']} "
            f"temperature={diagnostics['temperature']} seconds={row['epoch_seconds']:.1f}",
            flush=True,
        )
        if valid_loss < best_loss - args.min_delta:
            best_loss = valid_loss
            best_epoch = epoch
            stale_epochs = 0
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        else:
            stale_epochs += 1

        # Match the verified Traffic DLinear schedule exactly.
        for group in optimizer.param_groups:
            group["lr"] = spec.learning_rate * (0.5**epoch)

        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
        torch.save(
            {
                "signature": signature,
                "completed_epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "history": history,
                "best_epoch": best_epoch,
                "best_loss": best_loss,
                "best_state": best_state,
                "stale_epochs": stale_epochs,
                "elapsed_seconds": elapsed_before_resume + time.perf_counter() - started,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state(device) if device.type == "cuda" else None
                ),
                "loader_rng_state": (
                    train_loader.generator.get_state()
                    if train_loader.generator is not None
                    else None
                ),
            },
            temporary,
        )
        temporary.replace(checkpoint_path)
        if args.early_stopping and stale_epochs >= args.patience:
            print(f"model={name} early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
            break

    if best_state is None:
        raise RuntimeError(f"{name} did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)
    return history, best_epoch, best_loss, elapsed_before_resume + time.perf_counter() - started


def test_metrics(
    name: str,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
    channels: list[str],
    pred_len: int,
    max_batches: int | None,
) -> tuple[dict[str, float | int], pd.DataFrame, pd.DataFrame]:
    model.eval()
    channel_abs = torch.zeros(len(channels), dtype=torch.float64)
    channel_sq = torch.zeros(len(channels), dtype=torch.float64)
    horizon_abs = torch.zeros(pred_len, dtype=torch.float64)
    horizon_sq = torch.zeros(pred_len, dtype=torch.float64)
    count_per_channel = 0
    count_per_horizon = 0
    started = time.perf_counter()
    with torch.inference_mode():
        for batch_index, (x, y, _marks) in enumerate(loader):
            if _batch_limit_reached(batch_index, max_batches):
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                enabled=amp and device.type == "cuda",
                dtype=torch.float16,
            ):
                prediction = model(x)
            if prediction.shape != y.shape or not torch.isfinite(prediction).all():
                raise FloatingPointError(f"Invalid {name} test prediction.")
            error = prediction.float() - y.float()
            channel_abs += error.abs().sum(dim=(0, 1)).double().cpu()
            channel_sq += error.square().sum(dim=(0, 1)).double().cpu()
            horizon_abs += error.abs().sum(dim=(0, 2)).double().cpu()
            horizon_sq += error.square().sum(dim=(0, 2)).double().cpu()
            count_per_channel += y.shape[0] * y.shape[1]
            count_per_horizon += y.shape[0] * y.shape[2]
    if count_per_channel == 0 or count_per_horizon == 0:
        raise RuntimeError("Test loader produced no batches.")
    channel_table = pd.DataFrame(
        {
            "model": name,
            "channel_index": np.arange(len(channels)),
            "channel": channels,
            "mse": channel_sq.numpy() / count_per_channel,
            "mae": channel_abs.numpy() / count_per_channel,
        }
    )
    horizon_table = pd.DataFrame(
        {
            "model": name,
            "lead": np.arange(1, pred_len + 1),
            "mse": horizon_sq.numpy() / count_per_horizon,
            "mae": horizon_abs.numpy() / count_per_horizon,
        }
    )
    return {
        "mse": float(channel_sq.sum().item() / (count_per_channel * len(channels))),
        "mae": float(channel_abs.sum().item() / (count_per_channel * len(channels))),
        "inference_seconds": time.perf_counter() - started,
        "test_values": int(count_per_channel * len(channels)),
    }, channel_table, horizon_table


def neighbor_table(name: str, model: nn.Module, channels: list[str]) -> pd.DataFrame:
    if not hasattr(model, "nearest_neighbors"):
        return pd.DataFrame()
    indices, weights, measure = model.nearest_neighbors()
    measure_type = "similarity" if name == "cosine_dlinear" else "distance"
    rows: list[dict[str, Any]] = []
    for channel_index, channel_name in enumerate(channels):
        for rank in range(indices.shape[1]):
            neighbor_index = int(indices[channel_index, rank])
            rows.append(
                {
                    "model": name,
                    "geometry": GEOMETRY_LABELS[name],
                    "channel_index": channel_index,
                    "channel": channel_name,
                    "rank": rank + 1,
                    "neighbor_index": neighbor_index,
                    "neighbor": channels[neighbor_index],
                    "weight": float(weights[channel_index, rank]),
                    "measure_type": measure_type,
                    "measure": float(measure[channel_index, rank]),
                }
            )
    return pd.DataFrame(rows)


def neighbor_overlap(neighbors: pd.DataFrame) -> pd.DataFrame:
    if neighbors.empty:
        return pd.DataFrame()
    sets = {
        (model, int(channel)): set(group["neighbor_index"].astype(int))
        for (model, channel), group in neighbors.groupby(["model", "channel_index"])
    }
    models = [name for name in MODEL_ORDER if name in set(neighbors["model"])]
    rows: list[dict[str, Any]] = []
    for left_index, left in enumerate(models):
        for right in models[left_index + 1 :]:
            jaccards: list[float] = []
            exact = 0
            for channel_index in sorted(neighbors["channel_index"].unique()):
                left_set = sets[(left, int(channel_index))]
                right_set = sets[(right, int(channel_index))]
                union = left_set | right_set
                jaccards.append(len(left_set & right_set) / len(union) if union else 1.0)
                exact += int(left_set == right_set)
            rows.append(
                {
                    "model_a": left,
                    "model_b": right,
                    "mean_neighbor_jaccard": float(np.mean(jaccards)),
                    "exact_neighbor_set_fraction": exact / len(jaccards),
                    "channels": len(jaccards),
                }
            )
    return pd.DataFrame(rows)


def save_summary(output_dir: Path, manifest: dict[str, Any], results: pd.DataFrame) -> None:
    rows = [
        "| model | MSE | MAE | total params | relation params | fit sec | peak GPU MiB | curvature | alpha | entropy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in results.sort_values("mse").to_dict("records"):
        rows.append(
            "| {model} | {mse:.6f} | {mae:.6f} | {parameter_count} | "
            "{new_relation_parameters} | {fit_seconds:.1f} | {peak_gpu_memory_mib:.1f} | "
            "{curvature} | {alpha:.6g} | {relation_entropy} |".format(**record)
        )
    debug = manifest["experiment"]["debug_batch_limits"]
    content = [
        "# HDLinear Traffic geometry-controlled experiment",
        "",
        f"- Generated: {manifest['generated_at']}",
        f"- Shape: {manifest['dataset']['rows']} rows × {manifest['dataset']['channels']} channels",
        f"- Setting: L={manifest['experiment']['seq_len']}, H={manifest['experiment']['pred_len']}, seed={manifest['experiment']['seed']}",
        "- DLinear is the unchanged temporal forecaster; every relation model adds only a static channel residual.",
        "- Metrics are on the train-standardized Traffic scale.",
        f"- Debug batch limits: {debug}",
        "",
        *rows,
        "",
        "See `horizon_metrics.csv`, `nearest_neighbors.csv`, and `neighbor_overlap.csv` for the scientific controls.",
    ]
    (output_dir / "summary.md").write_text("\n".join(content) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_float32_matmul_precision(args.matmul_precision)
    device = select_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    values, marks, channels, bounds, mean, scale, dates = load_traffic(
        args.data_path, args.seq_len, args.pred_len
    )
    if args.top_k > len(channels) - int(not args.self_loop):
        raise ValueError(
            f"top-k={args.top_k} exceeds available neighbors for {len(channels)} channels."
        )
    spec = common_spec(args)
    result_records: list[dict[str, Any]] = []
    histories: list[pd.DataFrame] = []
    channel_tables: list[pd.DataFrame] = []
    horizon_tables: list[pd.DataFrame] = []
    neighbor_tables: list[pd.DataFrame] = []

    for name in args.models:
        result_path = args.output_dir / f"{name}_result.json"
        history_path = args.output_dir / f"{name}_history.csv"
        channel_path = args.output_dir / f"{name}_channel_metrics.csv"
        horizon_path = args.output_dir / f"{name}_horizon_metrics.csv"
        neighbor_path = args.output_dir / f"{name}_nearest_neighbors.csv"
        if result_path.is_file() and not args.overwrite:
            saved_record = json.loads(result_path.read_text(encoding="utf-8"))
            expected_signature = _checkpoint_signature(name, args, len(channels))
            if saved_record.get("run_signature") != expected_signature:
                raise ValueError(
                    f"Existing result configuration mismatch: {result_path}. "
                    "Use another --output-dir or pass --overwrite."
                )
            result_records.append(saved_record)
            if history_path.is_file():
                histories.append(pd.read_csv(history_path))
            if channel_path.is_file():
                channel_tables.append(pd.read_csv(channel_path))
            if horizon_path.is_file():
                horizon_tables.append(pd.read_csv(horizon_path))
            if neighbor_path.is_file():
                neighbor_tables.append(pd.read_csv(neighbor_path))
            print(f"model={name} status=skip_existing", flush=True)
            continue

        seed_everything(args.seed)
        train_loader, valid_loader, test_loader = make_loaders(
            values,
            marks,
            bounds,
            args.seq_len,
            args.pred_len,
            spec.batch_size,
            args.num_workers,
            device,
            args.seed,
        )
        params = dict(spec.params) if name in RELATION_MODELS else {"individual": False}
        model = build_model(
            ModelConfig(name, random_state=args.seed, params=params),
            input_size=len(channels),
            seq_len=args.seq_len,
            pred_len=args.pred_len,
        )
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        base_parameter_count = (
            sum(parameter.numel() for parameter in model.base_model.parameters())
            if hasattr(model, "base_model")
            else parameter_count
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        state_path = args.output_dir / f"{name}_training_state.pt"
        history, best_epoch, best_valid_mse, fit_seconds = train_model(
            name,
            model,
            train_loader,
            valid_loader,
            spec,
            args,
            device,
            state_path,
            len(channels),
        )
        metrics, channel_table, horizon_table = test_metrics(
            name,
            model,
            test_loader,
            device,
            args.amp,
            channels,
            args.pred_len,
            args.max_eval_batches,
        )
        diagnostics = relation_diagnostics(model)
        nearest = neighbor_table(name, model, channels)
        peak_mib = (
            torch.cuda.max_memory_allocated(device) / (1024**2)
            if device.type == "cuda"
            else 0.0
        )
        record = {
            "model": name,
            "run_signature": _checkpoint_signature(name, args, len(channels)),
            **metrics,
            "best_epoch": best_epoch,
            "best_valid_mse": best_valid_mse,
            "epochs_ran": len(history),
            "requested_epochs": args.epochs,
            "fit_seconds": fit_seconds,
            "parameter_count": parameter_count,
            "base_dlinear_parameters": base_parameter_count,
            "new_relation_parameters": parameter_count - base_parameter_count,
            "peak_gpu_memory_mib": peak_mib,
            "batch_size": spec.batch_size,
            "learning_rate": spec.learning_rate,
            "scheduler": spec.scheduler,
            "implementation_variant": getattr(model, "implementation_variant", "unknown"),
            **diagnostics,
        }
        result_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        torch.save(model.state_dict(), args.output_dir / f"{name}_best_model.pt")
        state_path.unlink(missing_ok=True)
        history_table = pd.DataFrame(history)
        history_table.insert(0, "model", name)
        history_table.to_csv(history_path, index=False)
        channel_table.to_csv(channel_path, index=False)
        horizon_table.to_csv(horizon_path, index=False)
        if not nearest.empty:
            nearest.to_csv(neighbor_path, index=False)
            neighbor_tables.append(nearest)
        histories.append(history_table)
        channel_tables.append(channel_table)
        horizon_tables.append(horizon_table)
        result_records.append(record)
        print(
            f"model={name} test_mse={record['mse']:.6f} "
            f"test_mae={record['mae']:.6f} fit_seconds={fit_seconds:.1f}",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    results = pd.DataFrame(result_records)
    results.to_csv(args.output_dir / "results.csv", index=False)
    if histories:
        pd.concat(histories, ignore_index=True).to_csv(
            args.output_dir / "history.csv", index=False
        )
    if channel_tables:
        pd.concat(channel_tables, ignore_index=True).to_csv(
            args.output_dir / "channel_metrics.csv", index=False
        )
    if horizon_tables:
        pd.concat(horizon_tables, ignore_index=True).to_csv(
            args.output_dir / "horizon_metrics.csv", index=False
        )
    all_neighbors = (
        pd.concat(neighbor_tables, ignore_index=True) if neighbor_tables else pd.DataFrame()
    )
    if not all_neighbors.empty:
        all_neighbors.to_csv(args.output_dir / "nearest_neighbors.csv", index=False)
        neighbor_overlap(all_neighbors).to_csv(
            args.output_dir / "neighbor_overlap.csv", index=False
        )

    manifest = {
        "generated_at": pd.Timestamp.now(tz="Asia/Seoul").isoformat(),
        "experiment_name": "HDLinear static latent channel geometry pilot",
        "scientific_question": (
            "Does hyperbolic channel geometry provide a better inductive bias for "
            "latent Traffic sensor dependencies than capacity-matched Euclidean geometry?"
        ),
        "dataset": {
            "path": str(args.data_path.resolve()),
            "sha256": sha256_file(args.data_path),
            "rows": len(values),
            "channels": len(channels),
            "first_timestamp": dates[0].isoformat(),
            "last_timestamp": dates[-1].isoformat(),
        },
        "experiment": {
            "models": args.models,
            "seq_len": args.seq_len,
            "pred_len": args.pred_len,
            "seed": args.seed,
            "epochs": args.epochs,
            "patience": args.patience,
            "early_stopping": args.early_stopping,
            "loss": "MSE",
            "metrics": ["MSE", "MAE"],
            "metric_scale": "train-standardized",
            "split": asdict(bounds),
            "normalization": "per-channel mean/std fitted on first 70% only",
            "embedding_dim": args.embedding_dim,
            "top_k": args.top_k,
            "temperature": args.temperature,
            "fixed_curvature": args.fixed_curvature,
            "initial_alpha": args.initial_alpha,
            "initial_gate": args.initial_gate,
            "self_loop": args.self_loop,
            "external_graph_metadata": False,
            "dynamic_channel_encoder": False,
            "debug_batch_limits": {
                "max_train_batches": args.max_train_batches,
                "max_eval_batches": args.max_eval_batches,
            },
        },
        "runtime": {
            "device": str(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "amp": bool(args.amp and device.type == "cuda"),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "scaler": {
            "mean_min": float(mean.min()),
            "mean_max": float(mean.max()),
            "scale_min": float(scale.min()),
            "scale_max": float(scale.max()),
        },
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    save_summary(args.output_dir, manifest, results)
    print(results.sort_values("mse").to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
