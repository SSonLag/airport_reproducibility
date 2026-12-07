"""OLinear adapted to the airport forecasting model interface.

This module keeps the model operations from jackyue1994/OLinear while avoiding
the upstream repository's unrelated layer dependencies.  Inputs and outputs use
the project convention ``[batch, time, channels]``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class RevIN(nn.Module):
    """Reversible instance normalization over all temporal dimensions."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))
        self._mean: Tensor | None = None
        self._stdev: Tensor | None = None

    def forward(self, x: Tensor, mode: str) -> Tensor:
        if x.ndim < 3 or x.shape[-1] != self.num_features:
            raise ValueError(
                f"RevIN expected [..., time, {self.num_features}], got {tuple(x.shape)}"
            )
        if mode == "norm":
            reduce_dims = tuple(range(1, x.ndim - 1))
            self._mean = x.mean(dim=reduce_dims, keepdim=True).detach()
            variance = x.var(dim=reduce_dims, keepdim=True, unbiased=False)
            self._stdev = torch.sqrt(variance + self.eps).detach()
            x = (x - self._mean) / self._stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x
        if mode == "denorm":
            if self._mean is None or self._stdev is None:
                raise RuntimeError("RevIN denorm was called before norm.")
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps**2)
            return x * self._stdev + self._mean
        raise ValueError(f"Unsupported RevIN mode: {mode}")


class NormLinBlock(nn.Module):
    """Official OLinear cross-series learner without external dependencies."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        channel_count: int,
        dropout: float,
        activation: str,
    ) -> None:
        super().__init__()
        self.value_projection = nn.Linear(d_model, d_model)
        self.output_projection = nn.Linear(d_model, d_model)
        initial = torch.eye(channel_count) + torch.randn(channel_count, channel_count)
        self.weight_matrix = nn.Parameter(initial.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.ff2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.activation = F.relu if activation == "relu" else F.gelu
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        # x: [batch, channels, d_model]
        values = self.value_projection(x)
        mixing = F.normalize(F.softplus(self.weight_matrix), p=1, dim=-1)
        mixing = self.dropout(mixing)
        mixed = mixing @ values
        x = self.norm1(x + self.dropout(self.output_projection(mixed)))
        residual = self.dropout(self.activation(self.ff1(x.transpose(1, 2))))
        residual = self.dropout(self.ff2(residual).transpose(1, 2))
        return self.norm2(x + residual)


class NormLinEncoder(nn.Module):
    def __init__(self, layers: list[NormLinBlock], d_model: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


def _load_q_matrix(path_value: str | Path, expected_size: int, name: str) -> Tensor:
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{name} matrix not found: {path}")
    matrix = np.load(path, allow_pickle=False)
    if matrix.shape != (expected_size, expected_size):
        raise ValueError(
            f"{name} must have shape {(expected_size, expected_size)}, got {matrix.shape}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains NaN or infinite values: {path}")
    matrix64 = matrix.astype(np.float64, copy=False)
    error = np.max(np.abs(matrix64 @ matrix64.T - np.eye(expected_size)))
    if error > 1e-4:
        raise ValueError(f"{name} is not orthogonal (maximum error={error:.3e}): {path}")
    return torch.from_numpy(matrix.astype(np.float32, copy=False))


class OLinear(nn.Module):
    """OLinear with Q matrices registered as device-aware model buffers."""

    forecasting_interface = "encoder_only"
    implementation_variant = "adapted_jackyue1994_olinear"

    def __init__(self, configs) -> None:
        super().__init__()
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.enc_in = int(configs.enc_in)
        self.embed_size = int(configs.embed_size)
        self.d_model = int(configs.d_model)
        self.d_ff = int(configs.d_ff)

        if min(self.seq_len, self.pred_len, self.enc_in, self.embed_size) <= 0:
            raise ValueError("OLinear dimensions must be positive.")
        if configs.activation not in {"relu", "gelu"}:
            raise ValueError("OLinear activation must be 'relu' or 'gelu'.")

        self.register_buffer(
            "q_input",
            _load_q_matrix(configs.q_input_path, self.seq_len, "Q input"),
        )
        self.register_buffer(
            "q_output",
            _load_q_matrix(configs.q_output_path, self.pred_len, "Q output"),
        )

        self.embeddings = nn.Parameter(torch.randn(1, self.embed_size))
        self.head = nn.Sequential(
            nn.Linear(self.pred_len * self.embed_size, self.d_ff),
            nn.GELU(),
            nn.Linear(self.d_ff, self.pred_len),
        )
        self.revin = RevIN(self.enc_in, affine=True)
        self.dropout = nn.Dropout(float(configs.dropout))
        self.encoder = NormLinEncoder(
            [
                NormLinBlock(
                    d_model=self.d_model,
                    d_ff=self.d_ff,
                    channel_count=self.enc_in,
                    dropout=float(configs.dropout),
                    activation=configs.activation,
                )
                for _ in range(int(configs.e_layers))
            ],
            d_model=self.d_model,
        )
        self.temporal_input = nn.Linear(self.seq_len * self.embed_size, self.d_model)
        self.temporal_output = nn.Linear(self.d_model, self.pred_len * self.embed_size)
        self.delta_input = nn.Parameter(torch.zeros(1, self.enc_in, 1, self.seq_len))
        self.delta_output = nn.Parameter(torch.zeros(1, self.enc_in, 1, self.pred_len))

    def _embed(self, x: Tensor) -> Tensor:
        x = x.transpose(1, 2).unsqueeze(-1)
        return x if self.embed_size == 1 else x * self.embeddings

    def _orthogonal_forecast(self, x: Tensor) -> Tensor:
        # [B, N, L, E] -> [B, N, E, L]
        batch, channels, _, embedding = x.shape
        transformed = torch.einsum(
            "bnet,tf->bnef", x.transpose(-1, -2), self.q_input.T
        )
        transformed = transformed + self.delta_input
        transformed = transformed.flatten(-2)
        transformed = self.temporal_input(transformed)
        transformed = self.encoder(transformed)
        transformed = self.temporal_output(transformed)
        transformed = transformed.reshape(batch, channels, embedding, self.pred_len)
        restored = torch.einsum("bnet,tf->bnef", transformed, self.q_output)
        return (restored + self.delta_output).transpose(-1, -2)

    def forward(self, x: Tensor, *args, **kwargs) -> Tensor:
        del args, kwargs
        if x.ndim != 3 or x.shape[1:] != (self.seq_len, self.enc_in):
            raise ValueError(
                f"OLinear expected [batch, {self.seq_len}, {self.enc_in}], "
                f"got {tuple(x.shape)}"
            )
        normalized = self.revin(x, mode="norm")
        features = self._orthogonal_forecast(self._embed(normalized))
        output = self.head(features.flatten(-2)).transpose(1, 2)
        output = self.dropout(output)
        return self.revin(output, mode="denorm")


# Keep the same public class name used by the other model modules.
Model = OLinear
