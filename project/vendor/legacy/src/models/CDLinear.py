"""Coherent multi-resolution DLinear forecasting.

The finest head is an unchanged DLinear model.  Additional independent
DLinear heads forecast explicitly aggregated targets, and the training loss
can couple them to the aggregated finest forecast.
"""

from __future__ import annotations

from math import ceil
from types import SimpleNamespace
from typing import Literal

import torch
from torch import Tensor, nn

from src.models.DLinear import Model as DLinearModel


Aggregation = Literal["mean", "sum"]
BoundaryPolicy = Literal["strict", "partial"]
CoherenceMode = Literal["fine_to_all", "adjacent"]


def aggregated_length(length: int, scale: int, boundary_policy: BoundaryPolicy) -> int:
    """Return the explicit coarse length for an aggregation policy."""
    if length <= 0 or scale <= 0:
        raise ValueError("length and scale must be positive")
    if boundary_policy == "strict":
        if length % scale:
            raise ValueError(
                f"Length {length} is not divisible by scale {scale} under strict policy."
            )
        return length // scale
    if boundary_policy == "partial":
        return ceil(length / scale)
    raise ValueError(f"Unsupported boundary policy: {boundary_policy}")


def temporal_aggregate(
    values: Tensor,
    scale: int,
    *,
    aggregation: Aggregation = "mean",
    boundary_policy: BoundaryPolicy = "partial",
    align: Literal["start", "end"] = "start",
) -> Tensor:
    """Aggregate non-overlapping temporal blocks without interpolation.

    ``align='start'`` is used for forecasts/targets and places a possible
    partial block at the forecast-horizon end. ``align='end'`` is used for
    histories and places it at the oldest-history boundary, preserving the
    most recent full blocks next to the forecast origin.  The ``partial``
    policy consumes every observation with its actual block denominator;
    ``strict`` instead rejects non-divisible lengths.
    """
    if values.ndim != 3:
        raise ValueError(
            "temporal_aggregate expects [batch, time, channels], "
            f"got {tuple(values.shape)}"
        )
    if not isinstance(scale, int) or isinstance(scale, bool) or scale <= 0:
        raise ValueError("scale must be a positive integer")
    if aggregation not in {"mean", "sum"}:
        raise ValueError(f"Unsupported aggregation: {aggregation}")
    if align not in {"start", "end"}:
        raise ValueError(f"Unsupported alignment: {align}")
    length = values.shape[1]
    expected = aggregated_length(length, scale, boundary_policy)
    if scale == 1:
        return values

    remainder = length % scale
    if boundary_policy == "strict" or remainder == 0:
        blocks = values.reshape(values.shape[0], length // scale, scale, values.shape[2])
        output = blocks.mean(dim=2) if aggregation == "mean" else blocks.sum(dim=2)
    else:
        if align == "start":
            full_length = length - remainder
            full = values[:, :full_length].reshape(
                values.shape[0], full_length // scale, scale, values.shape[2]
            )
            full = full.mean(dim=2) if aggregation == "mean" else full.sum(dim=2)
            partial_values = values[:, full_length:]
            partial = (
                partial_values.mean(dim=1, keepdim=True)
                if aggregation == "mean"
                else partial_values.sum(dim=1, keepdim=True)
            )
            output = torch.cat((full, partial), dim=1)
        else:
            partial_values = values[:, :remainder]
            partial = (
                partial_values.mean(dim=1, keepdim=True)
                if aggregation == "mean"
                else partial_values.sum(dim=1, keepdim=True)
            )
            full_values = values[:, remainder:]
            full = full_values.reshape(
                values.shape[0], (length - remainder) // scale, scale, values.shape[2]
            )
            full = full.mean(dim=2) if aggregation == "mean" else full.sum(dim=2)
            output = torch.cat((partial, full), dim=1)

    if output.shape != (values.shape[0], expected, values.shape[2]):
        raise RuntimeError(
            f"Aggregation produced {tuple(output.shape)}; expected "
            f"({values.shape[0]}, {expected}, {values.shape[2]})."
        )
    return output


class Model(nn.Module):
    """Separate DLinear heads coupled only by an aggregation-consistency loss."""

    forecasting_interface = "encoder_only"
    implementation_variant = "coherent_scale_specific_dlinear"

    def __init__(self, configs) -> None:
        super().__init__()
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.channels = int(configs.enc_in)
        self.individual = bool(configs.individual)
        self.scales = tuple(int(scale) for scale in getattr(configs, "scales", (1, 2, 4, 8)))
        self.aggregation: Aggregation = getattr(configs, "aggregation", "mean")
        self.boundary_policy: BoundaryPolicy = getattr(
            configs, "boundary_policy", "partial"
        )
        self.coherence_mode: CoherenceMode = getattr(
            configs, "coherence_mode", "fine_to_all"
        )
        self.lambda_coh = float(getattr(configs, "lambda_coh", 0.1))
        self.beta_aux = float(getattr(configs, "beta_aux", 1.0))
        self._validate_configuration()

        self.input_lengths = {
            scale: aggregated_length(self.seq_len, scale, self.boundary_policy)
            for scale in self.scales
        }
        self.output_lengths = {
            scale: aggregated_length(self.pred_len, scale, self.boundary_policy)
            for scale in self.scales
        }
        heads: dict[str, nn.Module] = {}
        for scale in self.scales:
            heads[str(scale)] = DLinearModel(
                SimpleNamespace(
                    seq_len=self.input_lengths[scale],
                    pred_len=self.output_lengths[scale],
                    enc_in=self.channels,
                    individual=self.individual,
                )
            )
        self.heads = nn.ModuleDict(heads)

    def _validate_configuration(self) -> None:
        if not self.scales or self.scales[0] != 1:
            raise ValueError("scales must start with the finest scale 1")
        if tuple(sorted(set(self.scales))) != self.scales:
            raise ValueError("scales must be unique positive integers in increasing order")
        if any(scale <= 0 for scale in self.scales):
            raise ValueError("scales must contain only positive integers")
        if self.aggregation not in {"mean", "sum"}:
            raise ValueError("aggregation must be 'mean' or 'sum'")
        if self.boundary_policy not in {"strict", "partial"}:
            raise ValueError("boundary_policy must be 'strict' or 'partial'")
        if self.coherence_mode not in {"fine_to_all", "adjacent"}:
            raise ValueError("coherence_mode must be 'fine_to_all' or 'adjacent'")
        if self.lambda_coh < 0 or self.beta_aux < 0:
            raise ValueError("lambda_coh and beta_aux must be non-negative")
        if self.coherence_mode == "adjacent":
            for lower, upper in zip(self.scales, self.scales[1:]):
                if upper % lower:
                    raise ValueError(
                        "adjacent coherence requires each scale to be an integer "
                        "multiple of the preceding scale"
                    )

    def aggregate_input(self, x: Tensor, scale: int) -> Tensor:
        return temporal_aggregate(
            x,
            scale,
            aggregation=self.aggregation,
            boundary_policy=self.boundary_policy,
            align="end",
        )

    def aggregate_output(self, y: Tensor, scale: int) -> Tensor:
        return temporal_aggregate(
            y,
            scale,
            aggregation=self.aggregation,
            boundary_policy=self.boundary_policy,
            align="start",
        )

    def forward_multiscale(self, x: Tensor) -> dict[int, Tensor]:
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.seq_len, self.channels):
            raise ValueError(
                f"Expected input [batch, {self.seq_len}, {self.channels}], "
                f"got {tuple(x.shape)}"
            )
        predictions: dict[int, Tensor] = {}
        for scale in self.scales:
            coarse_x = self.aggregate_input(x, scale)
            prediction = self.heads[str(scale)](coarse_x)
            expected = (x.shape[0], self.output_lengths[scale], self.channels)
            if tuple(prediction.shape) != expected:
                raise RuntimeError(
                    f"Scale {scale} prediction shape {tuple(prediction.shape)} != {expected}"
                )
            predictions[scale] = prediction
        return predictions

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_multiscale(x)[1]

    def loss_components(self, x: Tensor, y: Tensor) -> dict[str, Tensor]:
        """Return the shared MSE objective and auditable component losses."""
        if y.ndim != 3 or tuple(y.shape[1:]) != (self.pred_len, self.channels):
            raise ValueError(
                f"Expected target [batch, {self.pred_len}, {self.channels}], "
                f"got {tuple(y.shape)}"
            )
        predictions = self.forward_multiscale(x)
        targets = {scale: self.aggregate_output(y, scale) for scale in self.scales}
        forecast_losses = {
            scale: torch.mean((predictions[scale] - targets[scale]).square())
            for scale in self.scales
        }
        fine_loss = forecast_losses[1]
        zero = fine_loss.new_zeros(())
        aux_loss = (
            torch.stack([forecast_losses[scale] for scale in self.scales[1:]]).mean()
            if len(self.scales) > 1
            else zero
        )

        coherence_losses: dict[int, Tensor] = {}
        if self.coherence_mode == "fine_to_all":
            for scale in self.scales[1:]:
                aggregated_fine = self.aggregate_output(predictions[1], scale)
                coherence_losses[scale] = torch.mean(
                    (aggregated_fine - predictions[scale]).square()
                )
        else:
            for lower, upper in zip(self.scales, self.scales[1:]):
                aggregated_lower = temporal_aggregate(
                    predictions[lower],
                    upper // lower,
                    aggregation=self.aggregation,
                    boundary_policy=self.boundary_policy,
                    align="start",
                )
                if aggregated_lower.shape != predictions[upper].shape:
                    raise RuntimeError(
                        f"Adjacent coherence shape mismatch: scale {lower}->{upper} "
                        f"gave {tuple(aggregated_lower.shape)} vs "
                        f"{tuple(predictions[upper].shape)}"
                    )
                coherence_losses[upper] = torch.mean(
                    (aggregated_lower - predictions[upper]).square()
                )
        coherence_loss = (
            torch.stack(list(coherence_losses.values())).mean()
            if coherence_losses
            else zero
        )
        total = fine_loss + self.beta_aux * aux_loss + self.lambda_coh * coherence_loss
        return {
            "prediction": predictions[1],
            "total": total,
            "fine": fine_loss,
            "aux": aux_loss,
            "coherence": coherence_loss,
        }


CDLinear = Model

__all__ = [
    "Aggregation",
    "BoundaryPolicy",
    "CDLinear",
    "CoherenceMode",
    "Model",
    "aggregated_length",
    "temporal_aggregate",
]
