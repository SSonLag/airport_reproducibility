"""Controlled Traffic reproduction for DLinear, TimeMixer, and OLinear.

The runner intentionally shares one data split, train-only standardization,
MSE objective, early-stopping rule, and metric implementation across models.
Architecture and optimizer hyperparameters follow each official Traffic script
where possible.  This is therefore a controlled reproduction, not an exact
replication of any one paper's training protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(PROJECT_ROOT))

from scripts.preprocessing.build_olinear_basis import build_temporal_q  # noqa: E402
from src.module import ModelConfig, build_model  # noqa: E402
from src.utils.timefeatures import time_features  # noqa: E402


DEFAULT_DATA = PROJECT_ROOT / "data" / "external" / "ltsf" / "traffic" / "traffic.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "ltsf_traffic_three_model_pilot"
MODEL_ORDER = ("dlinear", "timemixer", "olinear")
OFFICIAL_SOURCES = {
    "dlinear": {
        "repository": "https://github.com/honeywell21/DLinear",
        "inspected_commit": "f1b5359e5932b02812d13fe26fdb80a641dbd2df",
        "note": "official Traffic script uses look-back 336; this run forces 96",
    },
    "timemixer": {
        "repository": "https://github.com/kwuking/TimeMixer",
        "inspected_commit": "e24610583b36fdd8c76cc17a8df4e65759a5f460",
        "note": "Traffic architecture and optimizer settings retained",
    },
    "olinear": {
        "repository": "https://github.com/jackyue1994/OLinear",
        "inspected_commit": "f168e01a3e0e316ad98330b5e77afed1f77b0af5",
        "note": "official weighted-L1 objective replaced by the shared MSE objective",
    },
}


@dataclass(frozen=True)
class SplitBounds:
    train: tuple[int, int]
    valid: tuple[int, int]
    test: tuple[int, int]
    train_rows: int
    valid_rows: int
    test_rows: int


@dataclass(frozen=True)
class ModelRunSpec:
    batch_size: int
    learning_rate: float
    scheduler: Literal["half_each_epoch", "one_cycle", "cosine"]
    params: dict[str, Any]


class TrafficWindowDataset(Dataset):
    """Lazy windows over one shared standardized Traffic matrix."""

    def __init__(
        self,
        values: np.ndarray,
        marks: np.ndarray,
        border: tuple[int, int],
        seq_len: int,
        pred_len: int,
    ) -> None:
        self.values = values
        self.marks = marks
        self.start, self.end = border
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.window_count = self.end - self.start - seq_len - pred_len + 1
        if self.window_count <= 0:
            raise ValueError(f"Split {border} is too short for L={seq_len}, T={pred_len}.")

    def __len__(self) -> int:
        return self.window_count

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        if index < 0 or index >= self.window_count:
            raise IndexError(index)
        left = self.start + index
        middle = left + self.seq_len
        right = middle + self.pred_len
        return (
            torch.from_numpy(self.values[left:middle]),
            torch.from_numpy(self.values[middle:right]),
            torch.from_numpy(self.marks[left:middle]),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=list(MODEL_ORDER))
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--pred-len", type=int, default=96)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=10)
    for model_name in MODEL_ORDER:
        parser.add_argument(
            f"--{model_name}-epochs",
            type=int,
            default=None,
            help=f"Override --epochs for {model_name} only.",
        )
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument(
        "--early-stopping",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable with --no-early-stopping to complete every requested epoch.",
    )
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--matmul-precision",
        choices=("highest", "high", "medium"),
        default="high",
        help="PyTorch float32 matmul precision; high enables TF32 on Ampere GPUs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Run models even when their result JSON already exists.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume an incomplete model from its epoch checkpoint when available.",
    )
    args = parser.parse_args()
    model_epoch_values = [getattr(args, f"{name}_epochs") for name in MODEL_ORDER]
    if (
        args.seq_len <= 0
        or args.pred_len <= 0
        or args.epochs <= 0
        or args.patience <= 0
        or any(value is not None and value <= 0 for value in model_epoch_values)
    ):
        parser.error("sequence lengths, epochs, and patience must be positive")
    if args.min_delta < 0 or args.num_workers < 0:
        parser.error("min-delta and num-workers must be non-negative")
    if len(set(args.models)) != len(args.models):
        parser.error("--models must not contain duplicates")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_bounds(row_count: int, seq_len: int) -> SplitBounds:
    """Match the common LTSF Dataset_Custom 7:1:2 boundaries exactly."""
    train_rows = int(row_count * 0.7)
    test_rows = int(row_count * 0.2)
    valid_rows = row_count - train_rows - test_rows
    return SplitBounds(
        train=(0, train_rows),
        valid=(train_rows - seq_len, train_rows + valid_rows),
        test=(row_count - test_rows - seq_len, row_count),
        train_rows=train_rows,
        valid_rows=valid_rows,
        test_rows=test_rows,
    )


def load_traffic(
    path: Path, seq_len: int, pred_len: int
) -> tuple[np.ndarray, np.ndarray, list[str], SplitBounds, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Traffic data not found: {path}\n"
            "Download the official Time-Series-Library traffic/traffic.csv file."
        )
    frame = pd.read_csv(path)
    if frame.columns[0] != "date":
        raise ValueError("Traffic CSV must have 'date' as its first column.")
    dates = pd.DatetimeIndex(pd.to_datetime(frame.pop("date"), errors="raise"))
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Traffic timestamps must be unique and increasing.")
    if len(dates) > 1 and not (dates.to_series().diff().iloc[1:] == pd.Timedelta(hours=1)).all():
        raise ValueError("Traffic timestamps must be continuous hourly observations.")
    channels = [str(column) for column in frame.columns]
    raw = frame.to_numpy(dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] < 2:
        raise ValueError(
            f"Traffic must contain at least two numeric sensor channels, got {raw.shape}."
        )
    if not np.isfinite(raw).all():
        raise ValueError("Traffic values contain NaN or infinity.")

    bounds = split_bounds(len(raw), seq_len)
    values, mean, scale = standardize_train_only(raw, bounds.train_rows)
    marks = time_features(dates, freq="h").T.astype(np.float32, copy=False)
    if marks.shape != (len(raw), 4):
        raise RuntimeError(f"Expected four hourly time features, got {marks.shape}.")
    if bounds.test[1] - bounds.test[0] < seq_len + pred_len:
        raise ValueError("Test split is too short.")
    return values, marks, channels, bounds, mean, scale, dates


def standardize_train_only(
    raw: np.ndarray, train_rows: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if raw.ndim != 2 or not 0 < train_rows <= len(raw):
        raise ValueError("Expected a 2-D matrix and a valid positive train interval.")
    train = raw[:train_rows].astype(np.float64, copy=False)
    mean = train.mean(axis=0)
    scale = train.std(axis=0, ddof=0)
    if np.any(scale <= 0):
        bad = np.flatnonzero(scale <= 0).tolist()
        raise ValueError(f"Zero-variance training channels: {bad[:10]}")
    return ((raw - mean) / scale).astype(np.float32), mean, scale


def model_specs(basis_dir: Path) -> dict[str, ModelRunSpec]:
    return {
        "dlinear": ModelRunSpec(
            batch_size=16,
            learning_rate=0.05,
            scheduler="half_each_epoch",
            params={"individual": False},
        ),
        "timemixer": ModelRunSpec(
            batch_size=8,
            learning_rate=0.01,
            scheduler="one_cycle",
            params={
                "e_layers": 3,
                "d_model": 32,
                "d_ff": 64,
                "dropout": 0.1,
                "decomp_method": "moving_avg",
                "moving_avg": 25,
                "top_k": 5,
                "channel_independence": 1,
                "down_sampling_layers": 3,
                "down_sampling_window": 2,
                "down_sampling_method": "avg",
                "use_norm": 1,
                "use_future_temporal_feature": 0,
                "use_time_features": True,
                "embed": "timeF",
                "freq": "h",
            },
        ),
        "olinear": ModelRunSpec(
            batch_size=32,
            learning_rate=5e-4,
            scheduler="cosine",
            params={
                "embed_size": 16,
                "d_model": 512,
                "d_ff": 512,
                "e_layers": 3,
                "dropout": 0.0,
                "activation": "gelu",
                "q_input_path": str(basis_dir / "q_input_L96.npy"),
                "q_output_path": str(basis_dir / "q_output_T96.npy"),
            },
        ),
    }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return device


def make_loaders(
    values: np.ndarray,
    marks: np.ndarray,
    bounds: SplitBounds,
    seq_len: int,
    pred_len: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    seed: int,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    generator = torch.Generator().manual_seed(seed)
    common = {
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": num_workers > 0,
    }
    datasets = {
        name: TrafficWindowDataset(values, marks, border, seq_len, pred_len)
        for name, border in {"train": bounds.train, "valid": bounds.valid, "test": bounds.test}.items()
    }
    train_loader = DataLoader(
        datasets["train"], batch_size=batch_size, shuffle=True, generator=generator, **common
    )
    valid_loader = DataLoader(datasets["valid"], batch_size=batch_size, shuffle=False, **common)
    test_loader = DataLoader(datasets["test"], batch_size=batch_size, shuffle=False, **common)
    return train_loader, valid_loader, test_loader


def forward_model(
    name: str, model: nn.Module, x: torch.Tensor, marks: torch.Tensor
) -> torch.Tensor:
    output = model(x, marks) if name == "timemixer" else model(x)
    if isinstance(output, tuple):
        output = output[0]
    return output


def evaluate_loss(
    name: str, model: nn.Module, loader: DataLoader, device: torch.device, amp: bool
) -> float:
    model.eval()
    squared_sum = 0.0
    element_count = 0
    with torch.inference_mode():
        for x, y, marks in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            marks = marks.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp, dtype=torch.float16):
                prediction = forward_model(name, model, x, marks)
            if prediction.shape != y.shape or not torch.isfinite(prediction).all():
                raise FloatingPointError(
                    f"{name} produced invalid predictions: {tuple(prediction.shape)} vs {tuple(y.shape)}"
                )
            squared_sum += torch.sum((prediction.float() - y.float()) ** 2).item()
            element_count += y.numel()
    return squared_sum / element_count


def train_model(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    spec: ModelRunSpec,
    device: torch.device,
    epochs: int,
    patience: int,
    min_delta: float,
    amp: bool,
    early_stopping: bool,
    checkpoint_path: Path | None = None,
    resume: bool = True,
) -> tuple[list[dict[str, float]], int, float, float]:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=spec.learning_rate)
    if spec.scheduler == "one_cycle":
        scheduler: Any = OneCycleLR(
            optimizer,
            max_lr=spec.learning_rate,
            steps_per_epoch=len(train_loader),
            epochs=epochs,
            pct_start=0.2,
        )
    elif spec.scheduler == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        scheduler = None
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    loss_fn = nn.MSELoss()
    history: list[dict[str, float]] = []
    best_epoch = 0
    best_loss = float("inf")
    stale_epochs = 0
    best_state: dict[str, torch.Tensor] | None = None
    start_epoch = 1
    elapsed_before_resume = 0.0
    if checkpoint_path is not None and resume and checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("model") != name or checkpoint.get("requested_epochs") != epochs:
            raise ValueError(f"Checkpoint configuration does not match this run: {checkpoint_path}")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if scheduler is not None and checkpoint.get("scheduler_state") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        history = checkpoint["history"]
        best_epoch = checkpoint["best_epoch"]
        best_loss = checkpoint["best_loss"]
        stale_epochs = checkpoint["stale_epochs"]
        best_state = checkpoint["best_state"]
        elapsed_before_resume = checkpoint.get("elapsed_seconds", 0.0)
        start_epoch = checkpoint["completed_epoch"] + 1
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng_state"].cpu(), device)
        if train_loader.generator is not None and checkpoint.get("loader_rng_state") is not None:
            train_loader.generator.set_state(checkpoint["loader_rng_state"].cpu())
        print(f"model={name} resume_from_epoch={start_epoch - 1}", flush=True)
    started = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_squared = 0.0
        epoch_elements = 0
        epoch_started = time.perf_counter()
        for x, y, marks in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            marks = marks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                enabled=amp and device.type == "cuda",
                dtype=torch.float16,
            ):
                prediction = forward_model(name, model, x, marks)
                loss = loss_fn(prediction, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {name} training loss at epoch {epoch}.")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if spec.scheduler == "one_cycle":
                scheduler.step()
            epoch_squared += loss.item() * y.numel()
            epoch_elements += y.numel()

        valid_loss = evaluate_loss(name, model, valid_loader, device, amp)
        train_loss = epoch_squared / epoch_elements
        elapsed = time.perf_counter() - epoch_started
        history.append(
            {
                "epoch": epoch,
                "train_mse": train_loss,
                "valid_mse": valid_loss,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "epoch_seconds": elapsed,
            }
        )
        print(
            f"model={name} epoch={epoch}/{epochs} train_mse={train_loss:.6f} "
            f"valid_mse={valid_loss:.6f} seconds={elapsed:.1f}",
            flush=True,
        )
        if valid_loss < best_loss - min_delta:
            best_loss = valid_loss
            best_epoch = epoch
            stale_epochs = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale_epochs += 1
        if spec.scheduler == "cosine":
            scheduler.step()
        elif spec.scheduler == "half_each_epoch":
            for group in optimizer.param_groups:
                group["lr"] = spec.learning_rate * (0.5**epoch)
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
            torch.save(
                {
                    "model": name,
                    "requested_epochs": epochs,
                    "completed_epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                    "scaler_state": scaler.state_dict(),
                    "history": history,
                    "best_epoch": best_epoch,
                    "best_loss": best_loss,
                    "stale_epochs": stale_epochs,
                    "best_state": best_state,
                    "elapsed_seconds": elapsed_before_resume + time.perf_counter() - started,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    "loader_rng_state": (
                        train_loader.generator.get_state()
                        if train_loader.generator is not None
                        else None
                    ),
                },
                temporary,
            )
            temporary.replace(checkpoint_path)
        if early_stopping and stale_epochs >= patience:
            print(f"model={name} early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
            break

    if best_state is None:
        raise RuntimeError(f"{name} did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)
    return (
        history,
        best_epoch,
        best_loss,
        elapsed_before_resume + time.perf_counter() - started,
    )


def test_metrics(
    name: str,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
    channels: list[str],
) -> tuple[dict[str, float], pd.DataFrame]:
    model.eval()
    channel_abs = torch.zeros(len(channels), dtype=torch.float64)
    channel_sq = torch.zeros(len(channels), dtype=torch.float64)
    count_per_channel = 0
    started = time.perf_counter()
    with torch.inference_mode():
        for x, y, marks in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            marks = marks.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                enabled=amp and device.type == "cuda",
                dtype=torch.float16,
            ):
                prediction = forward_model(name, model, x, marks)
            error = prediction.float() - y.float()
            channel_abs += error.abs().sum(dim=(0, 1)).double().cpu()
            channel_sq += error.square().sum(dim=(0, 1)).double().cpu()
            count_per_channel += y.shape[0] * y.shape[1]
    inference_seconds = time.perf_counter() - started
    channel_mae = channel_abs.numpy() / count_per_channel
    channel_mse = channel_sq.numpy() / count_per_channel
    table = pd.DataFrame({"model": name, "channel": channels, "mse": channel_mse, "mae": channel_mae})
    return {
        "mse": float(channel_sq.sum().item() / (count_per_channel * len(channels))),
        "mae": float(channel_abs.sum().item() / (count_per_channel * len(channels))),
        "inference_seconds": inference_seconds,
        "test_values": int(count_per_channel * len(channels)),
    }, table


def prepare_olinear_basis(
    train_values: np.ndarray, basis_dir: Path, seq_len: int, pred_len: int
) -> dict[str, Any]:
    basis_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, Any] = {}
    for kind, length, filename in (
        ("input", seq_len, f"q_input_L{seq_len}.npy"),
        ("output", pred_len, f"q_output_T{pred_len}.npy"),
    ):
        path = basis_dir / filename
        started = time.perf_counter()
        matrix, valid_channels, error = build_temporal_q(train_values, length, path)
        records[kind] = {
            "path": str(path),
            "shape": list(matrix.shape),
            "valid_channels": valid_channels,
            "orthogonality_max_abs_error": error,
            "seconds": time.perf_counter() - started,
            "sha256": sha256_file(path),
        }
    return records


def save_summary(output_dir: Path, manifest: dict[str, Any], results: pd.DataFrame) -> None:
    ordered = results.sort_values("mse").reset_index(drop=True)
    rows = [
        "| model | MSE | MAE | best epoch | fit sec | inference sec | params | peak GPU MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in ordered.to_dict("records"):
        rows.append(
            "| {model} | {mse:.6f} | {mae:.6f} | {best_epoch} | {fit_seconds:.1f} | "
            "{inference_seconds:.1f} | {parameter_count} | {peak_gpu_memory_mib:.1f} |".format(**record)
        )
    content = "\n".join(
        [
            "# LTSF Traffic controlled reproduction pilot",
            "",
            f"- Generated: {manifest['generated_at']}",
            f"- Data SHA256: `{manifest['dataset']['sha256']}`",
            f"- Shape: {manifest['dataset']['rows']} rows × {manifest['dataset']['channels']} channels",
            f"- Setting: L={manifest['experiment']['seq_len']}, T={manifest['experiment']['pred_len']}, seed={manifest['experiment']['seed']}",
            "- Metrics are on the train-standardized scale, matching standard LTSF reporting.",
            "- This is a controlled reproduction: shared split/standardization/MSE/evaluation, not exact paper replication.",
            "",
            *rows,
            "",
            "Artifacts: `results.csv`, `history.csv`, `channel_metrics.csv`, and `run_manifest.json`.",
        ]
    )
    (output_dir / "summary.md").write_text(content + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    torch.set_float32_matmul_precision(args.matmul_precision)
    device = select_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    values, marks, channels, bounds, mean, scale, dates = load_traffic(
        args.data_path, args.seq_len, args.pred_len
    )
    basis_dir = args.output_dir / "olinear_basis" / f"L{args.seq_len}_T{args.pred_len}"
    basis_records: dict[str, Any] = {}
    if "olinear" in args.models:
        basis_records = prepare_olinear_basis(
            values[: bounds.train_rows], basis_dir, args.seq_len, args.pred_len
        )
    specs = model_specs(basis_dir)
    if args.seq_len != 96 or args.pred_len != 96:
        specs["olinear"].params["q_input_path"] = str(basis_dir / f"q_input_L{args.seq_len}.npy")
        specs["olinear"].params["q_output_path"] = str(basis_dir / f"q_output_T{args.pred_len}.npy")

    result_records: list[dict[str, Any]] = []
    histories: list[pd.DataFrame] = []
    channel_tables: list[pd.DataFrame] = []
    resolved_epochs = {
        name: getattr(args, f"{name}_epochs") or args.epochs for name in MODEL_ORDER
    }
    for name in args.models:
        result_path = args.output_dir / f"{name}_result.json"
        if result_path.is_file() and not args.overwrite:
            with result_path.open(encoding="utf-8") as handle:
                result_records.append(json.load(handle))
            history_path = args.output_dir / f"{name}_history.csv"
            channel_path = args.output_dir / f"{name}_channel_metrics.csv"
            if history_path.is_file():
                histories.append(pd.read_csv(history_path))
            if channel_path.is_file():
                channel_tables.append(pd.read_csv(channel_path))
            print(f"model={name} status=skip_existing", flush=True)
            continue

        seed_everything(args.seed)
        spec = specs[name]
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
        model = build_model(
            ModelConfig(name, random_state=args.seed, params=spec.params),
            input_size=len(channels),
            seq_len=args.seq_len,
            pred_len=args.pred_len,
        )
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        history, best_epoch, best_valid_mse, fit_seconds = train_model(
            name,
            model,
            train_loader,
            valid_loader,
            spec,
            device,
            resolved_epochs[name],
            args.patience,
            args.min_delta,
            args.amp,
            args.early_stopping,
            args.output_dir / f"{name}_training_state.pt",
            args.resume,
        )
        metrics, channel_table = test_metrics(
            name, model, test_loader, device, args.amp, channels
        )
        peak_mib = (
            torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        )
        record = {
            "model": name,
            "mse": metrics["mse"],
            "mae": metrics["mae"],
            "best_epoch": best_epoch,
            "best_valid_mse": best_valid_mse,
            "epochs_ran": len(history),
            "requested_epochs": resolved_epochs[name],
            "fit_seconds": fit_seconds,
            "inference_seconds": metrics["inference_seconds"],
            "test_values": metrics["test_values"],
            "parameter_count": parameter_count,
            "peak_gpu_memory_mib": peak_mib,
            "batch_size": spec.batch_size,
            "learning_rate": spec.learning_rate,
            "scheduler": spec.scheduler,
            "implementation_variant": getattr(model, "implementation_variant", "unknown"),
        }
        with result_path.open("w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2)
        (args.output_dir / f"{name}_training_state.pt").unlink(missing_ok=True)
        history_table = pd.DataFrame(history)
        history_table.insert(0, "model", name)
        history_table.to_csv(args.output_dir / f"{name}_history.csv", index=False)
        channel_table.to_csv(args.output_dir / f"{name}_channel_metrics.csv", index=False)
        histories.append(history_table)
        channel_tables.append(channel_table)
        result_records.append(record)
        print(
            f"model={name} test_mse={record['mse']:.6f} test_mae={record['mae']:.6f} "+
            f"fit_seconds={fit_seconds:.1f}",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    results = pd.DataFrame(result_records)
    results.to_csv(args.output_dir / "results.csv", index=False)
    if histories:
        pd.concat(histories, ignore_index=True).to_csv(args.output_dir / "history.csv", index=False)
    if channel_tables:
        pd.concat(channel_tables, ignore_index=True).to_csv(
            args.output_dir / "channel_metrics.csv", index=False
        )
    manifest = {
        "generated_at": pd.Timestamp.now(tz="Asia/Seoul").isoformat(),
        "reproduction_type": "controlled_reproduction",
        "dataset": {
            "path": str(args.data_path.resolve()),
            "sha256": sha256_file(args.data_path),
            "rows": len(values),
            "channels": len(channels),
            "first_timestamp": dates[0].isoformat(),
            "last_timestamp": dates[-1].isoformat(),
            "source": "https://huggingface.co/datasets/thuml/Time-Series-Library/tree/main/traffic",
        },
        "experiment": {
            "seq_len": args.seq_len,
            "pred_len": args.pred_len,
            "seed": args.seed,
            "default_epochs": args.epochs,
            "model_epochs": resolved_epochs,
            "patience": args.patience,
            "early_stopping": args.early_stopping,
            "resume": args.resume,
            "loss": "MSE",
            "metrics": ["MSE", "MAE"],
            "metric_scale": "train-standardized",
            "split": asdict(bounds),
            "normalization": "per-channel mean/std fitted on first 70% only",
        },
        "runtime": {
            "device": str(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "amp": bool(args.amp and device.type == "cuda"),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        },
        "official_sources": OFFICIAL_SOURCES,
        "olinear_basis": basis_records,
        "scaler": {
            "mean_min": float(mean.min()),
            "mean_max": float(mean.max()),
            "scale_min": float(scale.min()),
            "scale_max": float(scale.max()),
        },
    }
    with (args.output_dir / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    save_summary(args.output_dir, manifest, results)
    print(results.sort_values("mse").to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
