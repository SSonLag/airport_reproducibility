"""Model registry for airport traffic forecasting experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np


ModelName = Literal[
    "xgb",
    "xgboost",
    "lightgbm",
    "catboost",
    "rf",
    "random_forest",
    "lstm",
    "dlinear",
    "euclidean_dlinear",
    "cosine_dlinear",
    "hdlinear_fixed",
    "hdlinear_learnable",
    "multiscale_dlinear",
    "cdlinear",
    "linear",
    "nlinear",
    "olinear",
    "transformer",
    "informer",
    "autoformer",
    "timemixer",
    "timemixerpp",
    "naive_repeat",
    "seasonal_naive_7",
    "seasonal_naive_364",
    "arima",
    "sarima",
    "gbrt",
]


@dataclass(frozen=True)
class ModelConfig:
    """Common model configuration for baseline experiments."""

    model_name: ModelName
    random_state: int = 42
    params: dict[str, Any] = field(default_factory=dict)


def supported_models() -> list[str]:
    return [
        "xgb",
        "xgboost",
        "lightgbm",
        "catboost",
        "rf",
        "random_forest",
        "lstm",
        "dlinear",
        "euclidean_dlinear",
        "cosine_dlinear",
        "hdlinear_fixed",
        "hdlinear_learnable",
        "multiscale_dlinear",
        "cdlinear",
        "linear",
        "nlinear",
        "olinear",
        "transformer",
        "informer",
        "autoformer",
        "timemixer",
        "timemixerpp",
        "naive_repeat",
        "seasonal_naive_7",
        "seasonal_naive_364",
        "arima",
        "sarima",
        "gbrt",
    ]


def canonical_model_name(model_name: ModelName | str) -> str:
    """Normalize model aliases used across scripts."""
    name = model_name.lower()
    aliases = {
        "xgboost": "xgb",
        "random_forest": "rf",
    }
    return aliases.get(name, name)


def get_default_params(
    model_name: ModelName | str,
    random_state: int = 42,
    input_size: int | None = None,
    seq_len: int = 364,
    pred_len: int = 28,
) -> dict[str, Any]:
    """Return conservative default parameters for each supported model."""
    name = canonical_model_name(model_name)

    if name == "xgb":
        return {
            "objective": "reg:squarederror",
            "n_estimators": 600,
            "learning_rate": 0.03,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "reg_lambda": 1.0,
            "random_state": random_state,
            "n_jobs": -1,
            "tree_method": "hist",
        }

    if name == "lightgbm":
        return {
            "objective": "regression",
            "n_estimators": 800,
            "learning_rate": 0.03,
            "num_leaves": 63,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_samples": 20,
            "reg_lambda": 1.0,
            "random_state": random_state,
            "n_jobs": -1,
            "verbosity": -1,
        }

    if name == "catboost":
        return {
            "loss_function": "RMSE",
            "iterations": 800,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": 3.0,
            "random_seed": random_state,
            "verbose": False,
            "allow_writing_files": False,
        }

    if name == "rf":
        return {
            "n_estimators": 500,
            "max_depth": None,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "random_state": random_state,
            "n_jobs": -1,
        }

    if name == "lstm":
        if input_size is None:
            raise ValueError("input_size must be provided for LSTM.")
        return {
            "input_size": input_size,
            "pred_len": pred_len,
            "output_size": input_size,
            "hidden_size": 64,
            "num_layers": 1,
            "dropout": 0.0,
            "learning_rate": 1e-3,
            "batch_size": 128,
            "epochs": 50,
            "patience": 8,
            "random_state": random_state,
            "device": "cpu",
        }

    if name in {"dlinear", "linear", "nlinear"}:
        if input_size is None:
            raise ValueError(f"input_size must be provided for {name}.")
        params = {
            "seq_len": seq_len,
            "pred_len": pred_len,
            "enc_in": input_size,
            "individual": False,
        }
        return params

    if name in {
        "euclidean_dlinear",
        "cosine_dlinear",
        "hdlinear_fixed",
        "hdlinear_learnable",
    }:
        if input_size is None:
            raise ValueError(f"input_size must be provided for {name}.")
        geometry = {
            "euclidean_dlinear": "euclidean",
            "cosine_dlinear": "cosine",
            "hdlinear_fixed": "hyperbolic",
            "hdlinear_learnable": "hyperbolic",
        }[name]
        return {
            "seq_len": seq_len,
            "pred_len": pred_len,
            "enc_in": input_size,
            "individual": False,
            "embedding_dim": 8,
            "geometry": geometry,
            "relation_top_k": 16,
            "temperature": 1.0,
            "self_loop": False,
            "curvature_mode": (
                "learnable" if name == "hdlinear_learnable" else "fixed"
            ),
            "initial_curvature": 1.0,
            "initial_alpha": 1e-3,
            "initial_gate": 1.0,
            "geometry_eps": 1e-6,
            "boundary_eps": 1e-5,
        }

    if name in {"multiscale_dlinear", "cdlinear"}:
        if input_size is None:
            raise ValueError(f"input_size must be provided for {name}.")
        return {
            "seq_len": seq_len,
            "pred_len": pred_len,
            "enc_in": input_size,
            "individual": False,
            "scales": [1, 2, 4, 8],
            "aggregation": "mean",
            "boundary_policy": "partial",
            "coherence_mode": "fine_to_all",
            "lambda_coh": 0.0 if name == "multiscale_dlinear" else 0.1,
            "beta_aux": 1.0,
        }

    if name == "olinear":
        if input_size is None:
            raise ValueError("input_size must be provided for olinear.")
        basis_dir = Path(__file__).resolve().parents[1] / "artifacts" / "olinear_basis"
        basis_dir = basis_dir / f"L{seq_len}_T{pred_len}"
        return {
            "seq_len": seq_len,
            "pred_len": pred_len,
            "enc_in": input_size,
            "embed_size": 16,
            "d_model": 512,
            "d_ff": 512,
            "e_layers": 3,
            "dropout": 0.0,
            "activation": "gelu",
            "q_input_path": str(basis_dir / f"q_input_L{seq_len}.npy"),
            "q_output_path": str(basis_dir / f"q_output_T{pred_len}.npy"),
        }

    if name in {"transformer", "informer", "autoformer"}:
        if input_size is None:
            raise ValueError(f"input_size must be provided for {name}.")
        params = {
            "seq_len": seq_len,
            "label_len": min(seq_len // 2, 182),
            "pred_len": pred_len,
            "enc_in": input_size,
            "dec_in": input_size,
            "c_out": input_size,
            "output_attention": False,
            "embed_type": 0,
            "embed": "timeF",
            "freq": "d",
            "d_model": 512,
            "n_heads": 8,
            "e_layers": 2,
            "d_layers": 1,
            "d_ff": 2048,
            "factor": 1,
            "dropout": 0.05,
            "activation": "gelu",
            "distil": True,
            "moving_avg": 25,
        }
        return params

    if name == "timemixer":
        if input_size is None:
            raise ValueError("input_size must be provided for timemixer.")
        return {
            "task_name": "long_term_forecast",
            "seq_len": seq_len,
            "label_len": 0,
            "pred_len": pred_len,
            "enc_in": input_size,
            "c_out": input_size,
            "e_layers": 3,
            "d_model": 16,
            "d_ff": 32,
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
            "use_time_features": False,
            "embed": "timeF",
            "freq": "d",
        }

    if name == "timemixerpp":
        if input_size is None:
            raise ValueError("input_size must be provided for timemixerpp.")
        return {
            "task_name": "long_term_forecast",
            "seq_len": seq_len,
            "pred_len": pred_len,
            "enc_in": input_size,
            "c_out": input_size,
            "e_layers": 2,
            "d_model": 32,
            "d_ff": 32,
            "top_k": 5,
            "n_heads": 1,
            "num_kernels": 3,
            "dropout": 0.1,
            "channel_mixing": True,
            "channel_independence": True,
            "down_sampling_layers": 3,
            "down_sampling_window": 2,
            "down_sampling_method": "avg",
            "use_norm": True,
            "use_future_temporal_feature": False,
            "use_time_features": False,
            "forecast_head_variant": "reconstructed_4open_finest",
            "embed": "timeF",
            "freq": "d",
        }

    if name == "naive_repeat":
        return {"pred_len": pred_len}
    if name == "seasonal_naive_7":
        return {"pred_len": pred_len, "season_length": 7}
    if name == "seasonal_naive_364":
        return {"pred_len": pred_len, "season_length": 364}
    if name == "arima":
        return {"pred_len": pred_len}
    if name == "sarima":
        return {"pred_len": pred_len, "season_length": 7}
    if name == "gbrt":
        return {"seq_len": seq_len, "pred_len": pred_len, "random_state": random_state}

    raise ValueError(f"Unsupported model name: {model_name}")


def build_model(
    config: ModelConfig,
    input_size: int | None = None,
    seq_len: int = 364,
    pred_len: int = 28,
):
    """Build a configured baseline model."""
    name = canonical_model_name(config.model_name)
    params = get_default_params(
        name,
        random_state=config.random_state,
        input_size=input_size,
        seq_len=seq_len,
        pred_len=pred_len,
    )
    params.update(config.params)

    if name == "xgb":
        from xgboost import XGBRegressor

        return XGBRegressor(**params)

    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(**params)

    if name == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(**params)

    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(**params)

    if name == "lstm":
        return LSTMRegressor(**params)

    if name == "dlinear":
        from src.models.DLinear import Model

        model = Model(SimpleNamespace(**params))
        model.forecasting_interface = "encoder_only"
        return model

    if name in {
        "euclidean_dlinear",
        "cosine_dlinear",
        "hdlinear_fixed",
        "hdlinear_learnable",
    }:
        from src.models.HDLinear import Model

        return Model(SimpleNamespace(**params))

    if name in {"multiscale_dlinear", "cdlinear"}:
        from src.models.CDLinear import Model

        model = Model(SimpleNamespace(**params))
        model.forecasting_interface = "encoder_only"
        return model

    if name == "linear":
        from src.models.Linear import Model

        model = Model(SimpleNamespace(**params))
        model.forecasting_interface = "encoder_only"
        return model

    if name == "nlinear":
        from src.models.NLinear import Model

        model = Model(SimpleNamespace(**params))
        model.forecasting_interface = "encoder_only"
        return model

    if name == "olinear":
        from src.models.OLinear import Model

        model = Model(SimpleNamespace(**params))
        model.forecasting_interface = "encoder_only"
        return model

    if name == "transformer":
        from src.models.Transformer import Model

        model = Model(SimpleNamespace(**params))
        model.forecasting_interface = "encoder_decoder"
        return model

    if name == "informer":
        from src.models.Informer import Model

        model = Model(SimpleNamespace(**params))
        model.forecasting_interface = "encoder_decoder"
        return model

    if name == "autoformer":
        from src.models.Autoformer import Model

        model = Model(SimpleNamespace(**params))
        model.forecasting_interface = "encoder_decoder"
        return model

    if name == "timemixer":
        from src.models.TimeMixer import Model

        return Model(SimpleNamespace(**params))

    if name == "timemixerpp":
        from src.models.TimeMixerPP import Model

        return Model(SimpleNamespace(**params))

    if name in {
        "naive_repeat",
        "seasonal_naive_7",
        "seasonal_naive_364",
        "arima",
        "sarima",
        "gbrt",
    }:
        from src.models.Stat_models import (
            Arima,
            GBRT,
            NaiveRepeat,
            SeasonalArima,
            SeasonalNaive,
        )

        classes = {
            "naive_repeat": NaiveRepeat,
            "seasonal_naive_7": SeasonalNaive,
            "seasonal_naive_364": SeasonalNaive,
            "arima": Arima,
            "sarima": SeasonalArima,
            "gbrt": GBRT,
        }
        return classes[name](**params)

    raise ValueError(f"Unsupported model name: {config.model_name}")


class LSTMRegressor:
    """PyTorch LSTM regressor with a small sklearn-like interface."""

    def __init__(
        self,
        input_size: int,
        pred_len: int = 1,
        output_size: int | None = None,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
        learning_rate: float = 1e-3,
        batch_size: int = 128,
        epochs: int = 50,
        patience: int = 8,
        random_state: int = 42,
        device: str = "cpu",
    ) -> None:
        self.input_size = input_size
        self.pred_len = pred_len
        self.output_size = output_size if output_size is not None else input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout if num_layers > 1 else 0.0
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.random_state = random_state
        self.device = device
        self.model_ = None
        self.y_mean_ = 0.0
        self.y_std_ = 1.0
        self.best_valid_loss_ = np.nan
        self.epochs_ran_ = 0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_valid: np.ndarray | None = None,
        y_valid: np.ndarray | None = None,
    ) -> "LSTMRegressor":
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X_train = self._check_X(X_train)
        y_train = self._check_y(y_train)
        if len(X_train) != len(y_train):
            raise ValueError("X_train and y_train must contain the same number of samples.")
        self.y_mean_ = float(np.mean(y_train))
        self.y_std_ = float(np.std(y_train))
        if not np.isfinite(self.y_std_) or self.y_std_ <= 0:
            self.y_std_ = 1.0

        y_train_scaled = (y_train - self.y_mean_) / self.y_std_
        train_loader = DataLoader(
            TensorDataset(
                torch.tensor(X_train, dtype=torch.float32),
                torch.tensor(y_train_scaled, dtype=torch.float32),
            ),
            batch_size=self.batch_size,
            shuffle=True,
        )

        self.model_ = _LSTMNet(
            input_size=self.input_size,
            pred_len=self.pred_len,
            output_size=self.output_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.learning_rate)
        loss_fn = nn.MSELoss()

        use_valid = X_valid is not None and y_valid is not None
        if use_valid:
            X_valid = self._check_X(X_valid)
            y_valid = self._check_y(y_valid)
            if len(X_valid) != len(y_valid):
                raise ValueError("X_valid and y_valid must contain the same number of samples.")
            y_valid_scaled = (y_valid - self.y_mean_) / self.y_std_
            X_valid_tensor = torch.tensor(X_valid, dtype=torch.float32).to(self.device)
            y_valid_tensor = torch.tensor(y_valid_scaled, dtype=torch.float32).to(self.device)

        best_valid_loss = float("inf")
        best_state = None
        stale_epochs = 0

        for epoch in range(1, self.epochs + 1):
            self.epochs_ran_ = epoch
            self.model_.train()
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                optimizer.zero_grad()
                loss = loss_fn(self.model_(X_batch), y_batch)
                loss.backward()
                optimizer.step()

            if not use_valid:
                continue

            self.model_.eval()
            with torch.no_grad():
                valid_loss = float(loss_fn(self.model_(X_valid_tensor), y_valid_tensor).item())
            if valid_loss < best_valid_loss - 1e-8:
                best_valid_loss = valid_loss
                best_state = {key: value.detach().cpu().clone() for key, value in self.model_.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
            if stale_epochs >= self.patience:
                break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.best_valid_loss_ = best_valid_loss if use_valid else np.nan
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        if self.model_ is None:
            raise RuntimeError("The model must be fitted before prediction.")
        X = self._check_X(X)
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        preds = []
        self.model_.eval()
        with torch.no_grad():
            for start in range(0, len(X_tensor), self.batch_size):
                preds.append(self.model_(X_tensor[start : start + self.batch_size]).detach().cpu().numpy())
        pred_scaled = np.concatenate(preds, axis=0)
        return pred_scaled * self.y_std_ + self.y_mean_

    def _check_X(self, X: np.ndarray) -> np.ndarray:
        out = np.asarray(X)
        if out.ndim != 3:
            raise ValueError("LSTMRegressor expects X with shape (n_samples, sequence_length, n_features).")
        if out.shape[2] != self.input_size:
            raise ValueError(f"Expected input_size={self.input_size}, got n_features={out.shape[2]}.")
        return out.astype(np.float32)

    def _check_y(self, y: np.ndarray) -> np.ndarray:
        out = np.asarray(y)
        if out.ndim == 1 and self.pred_len == 1 and self.output_size == 1:
            out = out.reshape(-1, 1, 1)
        elif out.ndim == 2 and self.pred_len == 1 and out.shape[1] == self.output_size:
            out = out[:, None, :]
        expected_tail = (self.pred_len, self.output_size)
        if out.ndim != 3 or out.shape[1:] != expected_tail:
            raise ValueError(
                f"LSTMRegressor expects y with shape [samples, {self.pred_len}, "
                f"{self.output_size}], got {tuple(out.shape)}."
            )
        return out.astype(np.float32)


class _LSTMNet:
    """Private torch module factory used by LSTMRegressor."""

    def __new__(cls, *args, **kwargs):
        import torch.nn as nn

        class LSTMNetImpl(nn.Module):
            def __init__(
                self,
                input_size: int,
                pred_len: int,
                output_size: int,
                hidden_size: int,
                num_layers: int,
                dropout: float,
            ) -> None:
                super().__init__()
                self.pred_len = pred_len
                self.output_size = output_size
                self.lstm = nn.LSTM(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    dropout=dropout,
                    batch_first=True,
                )
                self.output_layer = nn.Linear(hidden_size, pred_len * output_size)

            def forward(self, x):
                output, _ = self.lstm(x)
                forecast = self.output_layer(output[:, -1, :])
                return forecast.view(x.shape[0], self.pred_len, self.output_size)

        return LSTMNetImpl(*args, **kwargs)
