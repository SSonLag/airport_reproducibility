"""Lightweight geometry-controlled channel residuals on top of DLinear.

DLinear remains the complete temporal forecaster.  This module learns only a
static channel relation matrix and applies it to DLinear's forecast as a small
post-hoc residual correction.  No external graph metadata is used.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Literal

import torch
from torch import nn

from src.models.DLinear import Model as DLinearModel


Geometry = Literal["euclidean", "cosine", "hyperbolic"]
CurvatureMode = Literal["fixed", "learnable"]


def _positive_scalar(value: torch.Tensor | float, *, eps: float) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    return tensor.clamp_min(eps)


def stable_atanh(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Numerically stable inverse hyperbolic tangent on its valid domain."""
    clipped = x.clamp(min=-1.0 + eps, max=1.0 - eps)
    return 0.5 * (torch.log1p(clipped) - torch.log1p(-clipped))


def project_to_poincare_ball(
    x: torch.Tensor,
    curvature: torch.Tensor | float,
    *,
    eps: float = 1e-6,
    boundary_eps: float | None = None,
) -> torch.Tensor:
    """Project points strictly inside the Poincare ball of curvature ``-c``."""
    c = _positive_scalar(curvature, eps=eps).to(dtype=x.dtype, device=x.device)
    boundary = eps if boundary_eps is None else boundary_eps
    max_norm = (1.0 - boundary) / torch.sqrt(c)
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    scale = torch.minimum(torch.ones_like(norm), max_norm / norm.clamp_min(eps))
    return x * scale


def expmap0(
    tangent: torch.Tensor,
    curvature: torch.Tensor | float,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exponential map at the origin for a Poincare ball with curvature ``-c``."""
    c = _positive_scalar(curvature, eps=eps).to(
        dtype=tangent.dtype, device=tangent.device
    )
    sqrt_c = torch.sqrt(c)
    norm = torch.linalg.vector_norm(tangent, dim=-1, keepdim=True)
    scaled_norm = sqrt_c * norm
    factor = torch.where(
        norm > eps,
        torch.tanh(scaled_norm) / scaled_norm.clamp_min(eps),
        torch.ones_like(norm),
    )
    return project_to_poincare_ball(factor * tangent, c, eps=eps)


def poincare_pairwise_distance(
    points: torch.Tensor,
    curvature: torch.Tensor | float,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Return the stable all-pairs Poincare distance matrix ``[C, C]``."""
    if points.ndim != 2:
        raise ValueError(f"Expected points [channels, dim], got {tuple(points.shape)}.")
    c = _positive_scalar(curvature, eps=eps).to(
        dtype=points.dtype, device=points.device
    )
    points = project_to_poincare_ball(points, c, eps=eps)
    squared_norm = points.square().sum(dim=-1)
    denominator = (
        (1.0 - c * squared_norm).clamp_min(eps)[:, None]
        * (1.0 - c * squared_norm).clamp_min(eps)[None, :]
    )
    squared_distance = torch.cdist(points, points, p=2).square()
    acosh_argument = 1.0 + 2.0 * c * squared_distance / denominator
    distance = torch.acosh(acosh_argument.clamp_min(1.0 + eps)) / torch.sqrt(c)
    distance.fill_diagonal_(0.0)
    return distance


class ChannelRelationResidual(nn.Module):
    """Static latent channel graph shared by all batches and forecast horizons."""

    def __init__(
        self,
        channels: int,
        embedding_dim: int = 8,
        geometry: Geometry = "hyperbolic",
        top_k: int = 16,
        temperature: float = 1.0,
        self_loop: bool = False,
        curvature_mode: CurvatureMode = "fixed",
        initial_curvature: float = 1.0,
        initial_alpha: float = 1e-3,
        initial_gate: float = 1.0,
        eps: float = 1e-6,
        boundary_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if channels <= 1 and not self_loop:
            raise ValueError("At least two channels are required when self loops are disabled.")
        if embedding_dim <= 0 or top_k <= 0:
            raise ValueError("embedding_dim and top_k must be positive.")
        if temperature <= 0 or initial_curvature <= 0:
            raise ValueError("temperature and initial_curvature must be positive.")
        if not 0.0 < initial_alpha < 1.0:
            raise ValueError("initial_alpha must be strictly between zero and one.")
        if geometry not in {"euclidean", "cosine", "hyperbolic"}:
            raise ValueError(f"Unsupported relation geometry: {geometry}")
        if curvature_mode not in {"fixed", "learnable"}:
            raise ValueError(f"Unsupported curvature mode: {curvature_mode}")

        self.channels = int(channels)
        self.embedding_dim = int(embedding_dim)
        self.geometry = geometry
        self.top_k = min(int(top_k), channels if self_loop else channels - 1)
        self.self_loop = bool(self_loop)
        self.curvature_mode = curvature_mode
        self.eps = float(eps)
        self.boundary_eps = float(boundary_eps)

        self.embeddings = nn.Parameter(torch.empty(channels, embedding_dim))
        nn.init.normal_(self.embeddings, mean=0.0, std=0.01)
        self.raw_alpha = nn.Parameter(
            torch.tensor(math.log(initial_alpha / (1.0 - initial_alpha)))
        )
        self.gate = nn.Parameter(torch.tensor(float(initial_gate)))
        self.register_buffer("temperature", torch.tensor(float(temperature)))

        if curvature_mode == "learnable" and geometry == "hyperbolic":
            target = max(initial_curvature - eps, eps)
            self.raw_curvature = nn.Parameter(torch.tensor(math.log(math.expm1(target))))
            self.register_buffer("_fixed_curvature", torch.tensor(float(initial_curvature)))
        else:
            self.register_parameter("raw_curvature", None)
            self.register_buffer("_fixed_curvature", torch.tensor(float(initial_curvature)))

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_alpha)

    @property
    def curvature(self) -> torch.Tensor:
        if self.raw_curvature is not None:
            return torch.nn.functional.softplus(self.raw_curvature) + self.eps
        return self._fixed_curvature.clamp_min(self.eps)

    def _embedding_points(self) -> torch.Tensor:
        if self.geometry != "hyperbolic":
            return self.embeddings.float()
        points = expmap0(self.embeddings.float(), self.curvature.float(), eps=self.eps)
        return project_to_poincare_ball(
            points,
            self.curvature.float(),
            eps=self.eps,
            boundary_eps=self.boundary_eps,
        )

    def _logits_and_measure(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        points = self._embedding_points()
        if not torch.isfinite(points).all():
            raise FloatingPointError("Non-finite channel embeddings.")
        temperature = self.temperature.float().clamp_min(self.eps)
        if self.geometry == "hyperbolic":
            measure = poincare_pairwise_distance(
                points, self.curvature.float(), eps=self.eps
            )
            logits = -measure / temperature
        elif self.geometry == "euclidean":
            measure = torch.cdist(points, points, p=2)
            logits = -measure / temperature
        else:
            normalized = torch.nn.functional.normalize(points, dim=-1, eps=self.eps)
            similarity = normalized @ normalized.transpose(0, 1)
            measure = similarity
            logits = similarity / temperature
        if not torch.isfinite(logits).all() or not torch.isfinite(measure).all():
            raise FloatingPointError("Non-finite channel relation scores.")
        return logits, measure, points

    def relation_matrix(
        self,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Build only a ``C x C`` sparse-by-value relation matrix."""
        # Hyperbolic functions are intentionally kept in float32 under AMP.
        with torch.autocast(device_type=self.embeddings.device.type, enabled=False):
            logits, measure, points = self._logits_and_measure()
            if not self.self_loop:
                diagonal = torch.eye(
                    self.channels, dtype=torch.bool, device=logits.device
                )
                logits = logits.masked_fill(diagonal, -torch.inf)
            top_values, top_indices = torch.topk(logits, k=self.top_k, dim=-1)
            weights = torch.softmax(top_values, dim=-1)
            if not torch.isfinite(weights).all():
                raise FloatingPointError("Non-finite channel relation weights.")
            relation = torch.zeros_like(logits).scatter(1, top_indices, weights)
        return relation, {
            "measure": measure,
            "points": points,
            "top_indices": top_indices,
            "top_weights": weights,
        }

    def forward(self, base_forecast: torch.Tensor) -> torch.Tensor:
        if base_forecast.ndim != 3 or base_forecast.shape[-1] != self.channels:
            raise ValueError(
                f"Expected base forecast [batch, horizon, {self.channels}], "
                f"got {tuple(base_forecast.shape)}."
            )
        relation, _ = self.relation_matrix()
        base = base_forecast.float()
        neighbors = torch.matmul(base, relation.transpose(0, 1))
        discrepancy = neighbors - base
        output = base + self.alpha.float() * self.gate.float() * discrepancy
        if not torch.isfinite(output).all():
            raise FloatingPointError("Non-finite HDLinear residual output.")
        return output

    @torch.no_grad()
    def diagnostics(self) -> dict[str, float | str | int | bool | None]:
        relation, details = self.relation_matrix()
        points = details["points"]
        weights = details["top_weights"]
        measure = details["measure"]
        off_diagonal = ~torch.eye(
            self.channels, dtype=torch.bool, device=measure.device
        )
        entropy = -(weights * weights.clamp_min(self.eps).log()).sum(dim=-1).mean()
        density = float((relation > 0).sum().item() / relation.numel())
        average_measure = float(measure[off_diagonal].mean().item())
        return {
            "geometry": self.geometry,
            "curvature_mode": self.curvature_mode if self.geometry == "hyperbolic" else None,
            "curvature": float(self.curvature.item()) if self.geometry == "hyperbolic" else None,
            "alpha": float(self.alpha.item()),
            "gate": float(self.gate.item()),
            "effective_correction_scale": float((self.alpha * self.gate).item()),
            "temperature": float(self.temperature.item()),
            "max_embedding_norm": float(torch.linalg.vector_norm(points, dim=-1).max().item()),
            "mean_embedding_norm": float(torch.linalg.vector_norm(points, dim=-1).mean().item()),
            "average_pairwise_measure": average_measure,
            "average_hyperbolic_distance": (
                average_measure if self.geometry == "hyperbolic" else None
            ),
            "average_euclidean_distance": (
                average_measure if self.geometry == "euclidean" else None
            ),
            "average_cosine_similarity": (
                average_measure if self.geometry == "cosine" else None
            ),
            "relation_entropy": float(entropy.item()),
            "relation_density": density,
            "neighbor_sparsity": 1.0 - density,
            "top_k": self.top_k,
            "self_loop": self.self_loop,
        }

    @torch.no_grad()
    def nearest_neighbors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, details = self.relation_matrix()
        indices = details["top_indices"]
        weights = details["top_weights"]
        measure = details["measure"].gather(1, indices)
        return indices.cpu(), weights.cpu(), measure.cpu()


class Model(nn.Module):
    """DLinear forecast plus a small static-geometry channel residual."""

    forecasting_interface = "encoder_only"
    implementation_variant = "dlinear_plus_static_channel_geometry_residual"

    def __init__(self, configs: SimpleNamespace) -> None:
        super().__init__()
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.channels = int(configs.enc_in)
        self.base_model = DLinearModel(configs)
        self.relation = ChannelRelationResidual(
            channels=self.channels,
            embedding_dim=int(getattr(configs, "embedding_dim", 8)),
            geometry=getattr(configs, "geometry", "hyperbolic"),
            top_k=int(getattr(configs, "relation_top_k", 16)),
            temperature=float(getattr(configs, "temperature", 1.0)),
            self_loop=bool(getattr(configs, "self_loop", False)),
            curvature_mode=getattr(configs, "curvature_mode", "fixed"),
            initial_curvature=float(getattr(configs, "initial_curvature", 1.0)),
            initial_alpha=float(getattr(configs, "initial_alpha", 1e-3)),
            initial_gate=float(getattr(configs, "initial_gate", 1.0)),
            eps=float(getattr(configs, "geometry_eps", 1e-6)),
            boundary_eps=float(getattr(configs, "boundary_eps", 1e-5)),
        )

    def base_forecast(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_model(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relation(self.base_forecast(x))

    def relation_diagnostics(self) -> dict[str, float | str | int | bool | None]:
        return self.relation.diagnostics()

    def nearest_neighbors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.relation.nearest_neighbors()


HDLinear = Model

__all__ = [
    "ChannelRelationResidual",
    "HDLinear",
    "Model",
    "expmap0",
    "poincare_pairwise_distance",
    "project_to_poincare_ball",
    "stable_atanh",
]
