from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd


DEFAULT_FEATURE_COLUMNS = [
    "day_of_week_sin",
    "day_of_week_cos",
    "day_of_year_sin",
    "day_of_year_cos",
    "is_weekend",
]


@dataclass(frozen=True)
class ScalingParams:
    mean: float
    std: float


@dataclass(frozen=True)
class EntityScalingParams:
    entity: object
    mean: float
    std: float


@dataclass(frozen=True)
class LSTMTrainResult:
    model: object
    best_val_loss: float
    train_samples: int
    validation_samples: int
    epochs_ran: int


class TorchModule(Protocol):
    def __call__(self, *args: object, **kwargs: object) -> object: ...


def calendar_features(dates: pd.Series) -> pd.DataFrame:
    parsed = pd.to_datetime(dates)
    day_of_week = parsed.dt.dayofweek.astype(float)
    day_of_year = parsed.dt.dayofyear.astype(float)
    year_days = np.where(parsed.dt.is_leap_year.to_numpy(), 366.0, 365.0)
    return pd.DataFrame(
        {
            "day_of_week_sin": np.sin(2.0 * np.pi * day_of_week / 7.0),
            "day_of_week_cos": np.cos(2.0 * np.pi * day_of_week / 7.0),
            "day_of_year_sin": np.sin(2.0 * np.pi * day_of_year / year_days),
            "day_of_year_cos": np.cos(2.0 * np.pi * day_of_year / year_days),
            "is_weekend": parsed.dt.dayofweek.isin([5, 6]).astype(float),
        },
        index=dates.index,
    )


def add_log_scaling(
    frame: pd.DataFrame,
    *,
    value_col: str,
    date_col: str,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    output_col: str = "target_scaled",
) -> tuple[pd.DataFrame, ScalingParams]:
    out = frame.copy()
    values = np.log1p(pd.to_numeric(out[value_col], errors="coerce").fillna(0.0).clip(lower=0.0))
    train_values = values[pd.to_datetime(out[date_col]).between(train_start, train_end)]
    mean = float(train_values.mean())
    std = float(train_values.std(ddof=0))
    if not np.isfinite(std) or std <= 0:
        std = 1.0
    out[output_col] = (values - mean) / std
    return out, ScalingParams(mean=mean, std=std)


def add_entity_log_scaling(
    frame: pd.DataFrame,
    *,
    value_col: str,
    date_col: str,
    entity_col: str,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    output_col: str = "target_scaled",
    mean_col: str = "train_mean",
    std_col: str = "train_std",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = frame.copy()
    out["_log_target"] = np.log1p(pd.to_numeric(out[value_col], errors="coerce").fillna(0.0).clip(lower=0.0))
    train = out.loc[pd.to_datetime(out[date_col]).between(train_start, train_end), [entity_col, "_log_target"]]
    scaling = (
        train.groupby(entity_col, dropna=False)["_log_target"]
        .agg(**{mean_col: "mean", std_col: lambda s: float(s.std(ddof=0))})
        .reset_index()
    )
    scaling[std_col] = scaling[std_col].replace(0.0, np.nan).fillna(1.0)
    out = out.merge(scaling, on=entity_col, how="left")
    out[mean_col] = out[mean_col].fillna(float(out["_log_target"].mean()))
    out[std_col] = out[std_col].replace(0.0, np.nan).fillna(1.0)
    out[output_col] = (out["_log_target"] - out[mean_col]) / out[std_col]
    return out.drop(columns=["_log_target"]), scaling


def inverse_log_scaling(values: np.ndarray | pd.Series | float, scaling: ScalingParams) -> np.ndarray:
    restored = np.expm1(np.asarray(values, dtype=float) * scaling.std + scaling.mean)
    return np.clip(restored, 0.0, None)


def build_windows(
    frame: pd.DataFrame,
    *,
    lookback: int,
    date_col: str,
    target_col: str = "target_scaled",
    feature_cols: list[str] | None = None,
    group_col: str | None = None,
    id_col: str | None = None,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
) -> dict[str, np.ndarray | list[object]]:
    features = list(feature_cols or DEFAULT_FEATURE_COLUMNS) + [target_col]
    rows_x: list[np.ndarray] = []
    rows_y: list[float] = []
    dates: list[pd.Timestamp] = []
    groups_out: list[object] = []
    ids_out: list[int] = []
    groups = [(None, frame.sort_values(date_col))] if group_col is None else frame.groupby(group_col, sort=False)

    for group_key, group in groups:
        ordered = group.sort_values(date_col).reset_index(drop=True)
        feature_values = ordered[features].to_numpy(dtype=np.float32)
        targets = ordered[target_col].to_numpy(dtype=np.float32)
        date_values = pd.to_datetime(ordered[date_col])
        id_values = ordered[id_col].tolist() if id_col else [0] * len(ordered)
        for idx in range(lookback, len(ordered)):
            date = date_values.iloc[idx]
            if start_date is not None and date < start_date:
                continue
            if end_date is not None and date > end_date:
                continue
            rows_x.append(feature_values[idx - lookback : idx])
            rows_y.append(float(targets[idx]))
            dates.append(date)
            groups_out.append(group_key if group_key is not None else "series")
            ids_out.append(int(id_values[idx]))

    return {
        "x": np.asarray(rows_x, dtype=np.float32),
        "y": np.asarray(rows_y, dtype=np.float32),
        "dates": dates,
        "groups": groups_out,
        "ids": np.asarray(ids_out, dtype=np.int64),
    }


def make_entity_lstm(torch, nn, *, input_size: int, entity_count: int, hidden_size: int, embedding_dim: int):
    class EntityLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(entity_count, embedding_dim)
            self.lstm = nn.LSTM(input_size + embedding_dim, hidden_size, batch_first=True)
            self.head = nn.Sequential(
                nn.Linear(hidden_size + embedding_dim, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, 1),
            )

        def forward(self, x, entity_id):
            emb = self.embedding(entity_id)
            emb_seq = emb.unsqueeze(1).expand(-1, x.shape[1], -1)
            lstm_out, _ = self.lstm(torch.cat([x, emb_seq], dim=-1))
            return self.head(torch.cat([lstm_out[:, -1, :], emb], dim=-1)).squeeze(-1)

    return EntityLSTM()


def train_entity_lstm(
    model: object,
    train_windows: dict[str, np.ndarray | list[object]],
    validation_windows: dict[str, np.ndarray | list[object]],
    *,
    torch,
    dataloader_cls,
    tensor_dataset_cls,
    batch_size: int,
    max_epochs: int,
    patience: int,
    learning_rate: float,
    verbose: bool = True,
) -> LSTMTrainResult:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_x = torch.tensor(train_windows["x"], dtype=torch.float32)
    train_y = torch.tensor(train_windows["y"], dtype=torch.float32).reshape(-1)
    train_ids = torch.tensor(train_windows["ids"], dtype=torch.long)
    validation_x = torch.tensor(validation_windows["x"], dtype=torch.float32)
    validation_y = torch.tensor(validation_windows["y"], dtype=torch.float32).reshape(-1)
    validation_ids = torch.tensor(validation_windows["ids"], dtype=torch.long)

    train_loader = dataloader_cls(
        tensor_dataset_cls(train_x, train_ids, train_y),
        batch_size=batch_size,
        shuffle=True,
    )
    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_state = None
    best_val_loss = float("inf")
    stale_epochs = 0
    epochs_ran = 0

    for epoch in range(1, max_epochs + 1):
        epochs_ran = epoch
        model.train()
        for batch_x, batch_ids, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_ids = batch_ids.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x, batch_ids), batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            prediction = model(validation_x.to(device), validation_ids.to(device))
            val_loss = float(loss_fn(prediction, validation_y.to(device)).detach().cpu().item())
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1

        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(f"epoch={epoch:03d} val_mse={val_loss:.6f}")
        if stale_epochs >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return LSTMTrainResult(
        model=model,
        best_val_loss=best_val_loss,
        train_samples=len(train_y),
        validation_samples=len(validation_y),
        epochs_ran=epochs_ran,
    )


def predict_entity_lstm(model: object, windows: dict[str, np.ndarray | list[object]], *, torch) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        x = torch.tensor(windows["x"], dtype=torch.float32).to(device)
        ids = torch.tensor(windows["ids"], dtype=torch.long).to(device)
        return model(x, ids).detach().cpu().numpy().reshape(-1)
