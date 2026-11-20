"""SPRINT traffic-data imputation adapted from the official implementation.

The implementation follows the public SPRINT pipeline:

1. initialize a non-negative prior with low-rank tensor unfoldings;
2. fit a stochastic informed non-negative CP decomposition (SINTD);
3. increase rank and batch size stepwise;
4. model intraday residuals with a natural cubic smoothing spline; and
5. select hyperparameters and stages on an artificial validation mask.

The upstream project is ``ashishbhaskar/SPRINT`` at commit
``0292c34a6e414eddb44490de6151807415fb6ac1`` (MIT license).  This module
uses a tensor-first API and fixes the upstream CPU spline call and short-run
validation issues.  Tensors always use ``[day, link, intraday_interval]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, make_smoothing_spline

MissingType = Literal["RM", "NM", "BM", "MM", "MM2"]

_EPSILON = 1e-10


@dataclass(frozen=True)
class SPRINTConfig:
    """Configuration for the CPU SPRINT implementation."""

    ranks: tuple[int, ...] = (10, 15, 20)
    max_iter: int = 4000
    hy1_values: tuple[float, ...] = (0.1, 0.01, 0.001)
    prior_weights: tuple[float, ...] = (0.6, 0.7, 0.8)
    validation_rate: float = 0.1
    batch_percentages: tuple[int, ...] = (50, 70, 100)
    batch_switch_iterations: tuple[int, ...] | None = None
    learning_power: float = 1.0
    spline_smoothing: float = 1e-5
    spline_min_observed: int = 4
    prior_cycles: int = 3
    eval_every: int = 50
    early_stopping_patience: int = 6
    random_state: int = 1000
    zero_as_missing: bool = False
    preserve_observed: bool = True

    def validate(self, shape: tuple[int, int, int]) -> None:
        if len(shape) != 3 or min(shape) < 2:
            raise ValueError(
                "SPRINT expects [day, link, intraday_interval] with every "
                f"dimension at least 2; got {shape}."
            )
        if not self.ranks or any(rank <= 0 for rank in self.ranks):
            raise ValueError("ranks must contain positive integers.")
        max_rank = min(shape)
        if any(rank > max_rank for rank in self.ranks):
            raise ValueError(
                f"Every rank must be <= the smallest tensor dimension ({max_rank})."
            )
        if len(self.prior_weights) != len(self.ranks):
            raise ValueError("prior_weights must have one value per rank.")
        if not self.hy1_values or any(value < 0 for value in self.hy1_values):
            raise ValueError("hy1_values must contain non-negative values.")
        if self.max_iter <= 0 or self.eval_every <= 0:
            raise ValueError("max_iter and eval_every must be positive.")
        if not 0 < self.validation_rate < 1:
            raise ValueError("validation_rate must be strictly between 0 and 1.")
        if not self.batch_percentages or any(
            value <= 0 or value > 100 for value in self.batch_percentages
        ):
            raise ValueError("batch_percentages values must be in (0, 100].")
        if tuple(sorted(self.batch_percentages)) != self.batch_percentages:
            raise ValueError("batch_percentages must increase stepwise.")
        if self.batch_percentages[-1] != 100:
            raise ValueError("The final batch percentage must be 100.")
        switches = self.resolved_batch_switch_iterations()
        if len(switches) != len(self.batch_percentages):
            raise ValueError(
                "batch_switch_iterations must have one value per batch percentage."
            )
        if tuple(sorted(switches)) != switches or switches[-1] != self.max_iter:
            raise ValueError(
                "batch_switch_iterations must increase and end at max_iter."
            )
        if self.learning_power <= 0:
            raise ValueError("learning_power must be positive.")
        if self.spline_smoothing < 0:
            raise ValueError("spline_smoothing cannot be negative.")
        if self.spline_min_observed < 4:
            raise ValueError("spline_min_observed must be at least 4.")

    def resolved_batch_switch_iterations(self) -> tuple[int, ...]:
        if self.batch_switch_iterations is not None:
            return self.batch_switch_iterations
        count = len(self.batch_percentages)
        switches = [
            max(1, round(self.max_iter * (index + 1) / count))
            for index in range(count)
        ]
        switches[-1] = self.max_iter
        return tuple(switches)


@dataclass(frozen=True)
class TensorLayout:
    """Labels associated with a tensor created from a long dataframe."""

    days: tuple[object, ...]
    links: tuple[object, ...]
    intervals: tuple[object, ...]


@dataclass
class SPRINTResult:
    """Result and diagnostics returned by :class:`SPRINTImputer`."""

    imputed: np.ndarray
    reconstruction: np.ndarray
    observed_mask: np.ndarray
    validation_mask: np.ndarray
    best_rank: int
    best_hy1: float
    validation_rmse: float
    stage: str
    history: list[dict[str, float | int | str]] = field(default_factory=list)


def _rate_sequence(
    missing_type: MissingType,
    rate: float | Sequence[float],
) -> tuple[float, ...]:
    expected = {"RM": 1, "NM": 1, "BM": 1, "MM": 2, "MM2": 3}[missing_type]
    if np.isscalar(rate):
        values = (float(rate),)
    else:
        values = tuple(float(value) for value in rate)
    if len(values) != expected:
        raise ValueError(
            f"{missing_type} requires {expected} missing-rate value(s), got {values}."
        )
    if any(value < 0 or value >= 1 for value in values):
        raise ValueError("Missing rates must be in [0, 1).")
    return values


def _random_mask(
    shape: tuple[int, int, int],
    rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    return rng.random(shape) < rate


def _fiber_mask(
    shape: tuple[int, int, int],
    rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    day_link = rng.random(shape[:2]) < rate
    return np.broadcast_to(day_link[..., None], shape).copy()


def _block_mask(
    shape: tuple[int, int, int],
    rate: float,
    block_window: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if block_window <= 0:
        raise ValueError("block_window must be positive.")
    days, links, intervals = shape
    mask = np.zeros(shape, dtype=bool)
    blocks_per_link = int(np.ceil(rate * days * intervals / block_window))
    if blocks_per_link == 0:
        return mask
    flat_size = days * intervals
    for link in range(links):
        starts = rng.integers(0, flat_size, size=blocks_per_link)
        flat = np.zeros(flat_size, dtype=bool)
        for start in starts:
            stop = min(flat_size, int(start) + block_window)
            flat[int(start) : stop] = True
        mask[:, link, :] = flat.reshape(days, intervals)
    return mask


def generate_missing_mask(
    values: np.ndarray,
    missing_type: MissingType = "RM",
    missing_rate: float | Sequence[float] = 0.1,
    *,
    block_window: int = 6,
    random_state: int = 1000,
) -> np.ndarray:
    """Generate an SPRINT evaluation mask over finite tensor cells.

    ``RM`` masks independent cells, ``NM`` masks complete link-day fibers,
    ``BM`` masks contiguous intraday blocks, ``MM`` combines RM and NM, and
    ``MM2`` combines RM, NM, and BM in that order, matching the upstream
    README API.
    """

    array = np.asarray(values)
    if array.ndim != 3:
        raise ValueError(f"Expected a three-dimensional tensor, got {array.shape}.")
    if missing_type not in {"RM", "NM", "BM", "MM", "MM2"}:
        raise ValueError(f"Unsupported missing type: {missing_type}")
    rates = _rate_sequence(missing_type, missing_rate)
    rng = np.random.default_rng(random_state)
    shape = array.shape
    if missing_type == "RM":
        mask = _random_mask(shape, rates[0], rng)
    elif missing_type == "NM":
        mask = _fiber_mask(shape, rates[0], rng)
    elif missing_type == "BM":
        mask = _block_mask(shape, rates[0], block_window, rng)
    elif missing_type == "MM":
        mask = _random_mask(shape, rates[0], rng)
        mask |= _fiber_mask(shape, rates[1], rng)
    else:
        mask = _random_mask(shape, rates[0], rng)
        mask |= _fiber_mask(shape, rates[1], rng)
        mask |= _block_mask(shape, rates[2], block_window, rng)
    return mask & np.isfinite(array)


def tensor_from_long_frame(
    frame: pd.DataFrame,
    *,
    day_col: str = "date",
    link_col: str = "section_id",
    interval_col: str = "time",
    value_col: str = "value",
) -> tuple[np.ndarray, TensorLayout]:
    """Convert a long traffic table to ``[day, link, interval]``.

    Duplicate cells are rejected. Missing combinations become ``NaN``.
    Labels retain first-appearance order to avoid silently reordering input.
    """

    required = {day_col, link_col, interval_col, value_col}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Long dataframe is missing required columns: {missing}")
    if frame.duplicated([day_col, link_col, interval_col]).any():
        raise ValueError("Long dataframe contains duplicate day/link/interval cells.")
    days = tuple(pd.unique(frame[day_col]))
    links = tuple(pd.unique(frame[link_col]))
    intervals = tuple(pd.unique(frame[interval_col]))
    day_index = {value: index for index, value in enumerate(days)}
    link_index = {value: index for index, value in enumerate(links)}
    interval_index = {value: index for index, value in enumerate(intervals)}
    tensor = np.full((len(days), len(links), len(intervals)), np.nan, dtype=float)
    numeric = pd.to_numeric(frame[value_col], errors="coerce").to_numpy(dtype=float)
    coordinates = frame[[day_col, link_col, interval_col]].itertuples(
        index=False,
        name=None,
    )
    for (day_value, link_value, interval_value), value in zip(
        coordinates,
        numeric,
        strict=True,
    ):
        tensor[
            day_index[day_value],
            link_index[link_value],
            interval_index[interval_value],
        ] = value
    return tensor, TensorLayout(days=days, links=links, intervals=intervals)


def _unfold(tensor: np.ndarray, mode: int) -> np.ndarray:
    moved = np.moveaxis(tensor, mode, 0)
    return moved.reshape(moved.shape[0], -1)


def _fold(matrix: np.ndarray, shape: tuple[int, int, int], mode: int) -> np.ndarray:
    moved_shape = (shape[mode],) + tuple(
        size for index, size in enumerate(shape) if index != mode
    )
    moved = matrix.reshape(moved_shape)
    return np.moveaxis(moved, 0, mode)


def _initial_fill(
    values: np.ndarray,
    training_mask: np.ndarray,
    rank: int,
    cycles: int,
) -> np.ndarray:
    observed_values = values[training_mask]
    global_mean = float(np.mean(observed_values))
    filled = np.where(training_mask, values, global_mean)

    # Link/interval profiles give the prior a traffic-shaped starting point.
    sums = np.where(training_mask, values, 0.0).sum(axis=0)
    counts = training_mask.sum(axis=0)
    profile = np.divide(
        sums,
        counts,
        out=np.full_like(sums, global_mean, dtype=float),
        where=counts > 0,
    )
    filled = np.where(training_mask, values, profile[None, :, :])

    for _ in range(cycles):
        reconstructions = []
        for mode in range(3):
            matrix = _unfold(filled, mode)
            u, singular, vh = np.linalg.svd(matrix, full_matrices=False)
            keep = min(rank, len(singular))
            reconstructed = (u[:, :keep] * singular[:keep]) @ vh[:keep]
            reconstructions.append(_fold(reconstructed, filled.shape, mode))
        averaged = np.mean(reconstructions, axis=0)
        filled = np.where(training_mask, values, np.maximum(averaged, 0.0))
    return filled


def _reconstruct(
    day_factor: np.ndarray,
    link_factor: np.ndarray,
    interval_factor: np.ndarray,
) -> np.ndarray:
    return np.einsum(
        "dr,lr,tr->dlt",
        day_factor,
        link_factor,
        interval_factor,
        optimize=True,
    )


def _rmse(
    truth: np.ndarray,
    estimate: np.ndarray,
    mask: np.ndarray,
) -> float:
    if not np.any(mask):
        return float("nan")
    difference = truth[mask] - estimate[mask]
    return float(np.sqrt(np.mean(np.square(difference))))


class SPRINTImputer:
    """CPU SPRINT imputer for non-negative traffic-count tensors."""

    def __init__(self, config: SPRINTConfig | None = None) -> None:
        self.config = config or SPRINTConfig()
        self.result_: SPRINTResult | None = None

    def _batch_percentage(self, iteration: int) -> int:
        switches = self.config.resolved_batch_switch_iterations()
        for stop, percentage in zip(
            switches, self.config.batch_percentages, strict=True
        ):
            if iteration < stop:
                return percentage
        return self.config.batch_percentages[-1]

    @staticmethod
    def _sample_indices(
        size: int,
        percentage: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        count = max(1, int(np.ceil(size * percentage / 100)))
        if count >= size:
            return np.arange(size)
        return np.sort(rng.choice(size, size=count, replace=False))

    def _fit_weighted_cp(
        self,
        target: np.ndarray,
        weights: np.ndarray,
        truth: np.ndarray,
        validation_mask: np.ndarray,
        *,
        rank: int,
        hy1: float,
        random_state: int,
    ) -> tuple[np.ndarray, float, int]:
        rng = np.random.default_rng(random_state)
        scale = max(float(np.mean(target)), 1.0) ** (1.0 / 3.0)
        day = rng.random((target.shape[0], rank)) * scale + 1e-3
        link = rng.random((target.shape[1], rank)) * scale + 1e-3
        interval = rng.random((target.shape[2], rank)) * scale + 1e-3

        best_factors = (day.copy(), link.copy(), interval.copy())
        best_score = float("inf")
        best_iteration = 0
        stale_evaluations = 0

        for iteration in range(self.config.max_iter):
            percentage = self._batch_percentage(iteration)

            links = self._sample_indices(target.shape[1], percentage, rng)
            intervals = self._sample_indices(target.shape[2], percentage, rng)
            x_slice = target[:, links][:, :, intervals]
            w_slice = weights[:, links][:, :, intervals]
            reconstructed = _reconstruct(day, link[links], interval[intervals])
            numerator = np.einsum(
                "dlt,lr,tr->dr",
                w_slice * x_slice,
                link[links],
                interval[intervals],
                optimize=True,
            )
            denominator = np.einsum(
                "dlt,lr,tr->dr",
                w_slice * reconstructed,
                link[links],
                interval[intervals],
                optimize=True,
            )
            day *= np.power(
                (numerator + _EPSILON)
                / (denominator + hy1 * day + _EPSILON),
                self.config.learning_power,
            )

            days = self._sample_indices(target.shape[0], percentage, rng)
            intervals = self._sample_indices(target.shape[2], percentage, rng)
            x_slice = target[days, :, :][:, :, intervals]
            w_slice = weights[days, :, :][:, :, intervals]
            reconstructed = _reconstruct(day[days], link, interval[intervals])
            numerator = np.einsum(
                "dlt,dr,tr->lr",
                w_slice * x_slice,
                day[days],
                interval[intervals],
                optimize=True,
            )
            denominator = np.einsum(
                "dlt,dr,tr->lr",
                w_slice * reconstructed,
                day[days],
                interval[intervals],
                optimize=True,
            )
            link *= np.power(
                (numerator + _EPSILON)
                / (denominator + hy1 * link + _EPSILON),
                self.config.learning_power,
            )

            days = self._sample_indices(target.shape[0], percentage, rng)
            links = self._sample_indices(target.shape[1], percentage, rng)
            x_slice = target[days][:, links, :]
            w_slice = weights[days][:, links, :]
            reconstructed = _reconstruct(day[days], link[links], interval)
            numerator = np.einsum(
                "dlt,dr,lr->tr",
                w_slice * x_slice,
                day[days],
                link[links],
                optimize=True,
            )
            denominator = np.einsum(
                "dlt,dr,lr->tr",
                w_slice * reconstructed,
                day[days],
                link[links],
                optimize=True,
            )
            interval *= np.power(
                (numerator + _EPSILON)
                / (denominator + hy1 * interval + _EPSILON),
                self.config.learning_power,
            )

            should_evaluate = (
                percentage == 100
                and (
                    (iteration + 1) % self.config.eval_every == 0
                    or iteration + 1 == self.config.max_iter
                )
            )
            if not should_evaluate:
                continue
            estimate = _reconstruct(day, link, interval)
            score = _rmse(truth, estimate, validation_mask)
            if not np.isfinite(score):
                score = _rmse(target, estimate, weights > 0)
            if score + 1e-12 < best_score:
                best_score = score
                best_iteration = iteration + 1
                best_factors = (day.copy(), link.copy(), interval.copy())
                stale_evaluations = 0
            else:
                stale_evaluations += 1
                if stale_evaluations >= self.config.early_stopping_patience:
                    break

        if not np.isfinite(best_score):
            estimate = _reconstruct(day, link, interval)
            best_score = _rmse(truth, estimate, validation_mask)
            best_iteration = self.config.max_iter
            best_factors = (day, link, interval)
        return _reconstruct(*best_factors), best_score, best_iteration

    def _spline_residual(
        self,
        values: np.ndarray,
        cp_estimate: np.ndarray,
        training_mask: np.ndarray,
    ) -> np.ndarray:
        estimate = cp_estimate.copy()
        grid = np.arange(values.shape[2], dtype=float)
        for day in range(values.shape[0]):
            for link in range(values.shape[1]):
                observed = training_mask[day, link]
                if int(observed.sum()) < self.config.spline_min_observed:
                    continue
                x_observed = grid[observed]
                residual = values[day, link, observed] - cp_estimate[
                    day, link, observed
                ]
                try:
                    spline = make_smoothing_spline(
                        x_observed,
                        residual,
                        lam=self.config.spline_smoothing,
                    )
                except (ValueError, np.linalg.LinAlgError):
                    spline = CubicSpline(
                        x_observed,
                        residual,
                        bc_type="natural",
                        extrapolate=True,
                    )
                missing = ~observed
                estimate[day, link, missing] += spline(grid[missing])
        return np.maximum(estimate, 0.0)

    def fit_transform(
        self,
        values: np.ndarray,
        *,
        validation_mask: np.ndarray | None = None,
    ) -> SPRINTResult:
        """Fit SPRINT and impute missing cells.

        Finite input cells are treated as observed. If ``zero_as_missing`` is
        enabled, zeros are treated as missing as well. The returned
        ``reconstruction`` contains model estimates for every cell, while
        ``imputed`` optionally restores observed input values exactly.
        """

        tensor = np.asarray(values, dtype=float)
        if tensor.ndim != 3:
            raise ValueError(
                "SPRINT expects [day, link, intraday_interval], "
                f"got {tensor.shape}."
            )
        if np.isinf(tensor).any():
            raise ValueError("SPRINT input cannot contain infinite values.")
        self.config.validate(tensor.shape)
        finite = np.isfinite(tensor)
        if self.config.zero_as_missing:
            finite &= tensor != 0
        if np.any(tensor[finite] < 0):
            raise ValueError("SPRINT requires non-negative observed values.")
        if finite.sum() < max(20, sum(tensor.shape)):
            raise ValueError("Too few observed cells to fit SPRINT.")

        if validation_mask is None:
            validation_mask = generate_missing_mask(
                np.where(finite, tensor, np.nan),
                "RM",
                self.config.validation_rate,
                random_state=self.config.random_state + 1,
            )
        else:
            validation_mask = np.asarray(validation_mask, dtype=bool)
            if validation_mask.shape != tensor.shape:
                raise ValueError("validation_mask must match the tensor shape.")
            validation_mask &= finite
        if not np.any(validation_mask):
            raise ValueError("The validation mask contains no observed cells.")
        training_mask = finite & ~validation_mask
        if not np.any(training_mask):
            raise ValueError("The validation mask removed every observed cell.")

        initial_rank = min(self.config.ranks[0], min(tensor.shape))
        prior = _initial_fill(
            tensor,
            training_mask,
            initial_rank,
            self.config.prior_cycles,
        )
        history: list[dict[str, float | int | str]] = []
        overall_best = prior.copy()
        overall_score = _rmse(tensor, prior, validation_mask)
        overall_rank = self.config.ranks[0]
        overall_hy1 = self.config.hy1_values[0]
        overall_stage = "prior"

        for rank_index, (rank, prior_weight) in enumerate(
            zip(self.config.ranks, self.config.prior_weights, strict=True)
        ):
            target = np.where(training_mask, tensor, prior)
            weights = training_mask.astype(float)
            weights[~training_mask] = prior_weight
            rank_best = None
            rank_score = float("inf")
            rank_hy1 = self.config.hy1_values[0]
            rank_stage = "sintd"

            for hy_index, hy1 in enumerate(self.config.hy1_values):
                cp_estimate, cp_score, best_iteration = self._fit_weighted_cp(
                    target,
                    weights,
                    tensor,
                    validation_mask,
                    rank=rank,
                    hy1=hy1,
                    random_state=(
                        self.config.random_state
                        + rank_index * 1009
                        + hy_index * 97
                    ),
                )
                spline_estimate = self._spline_residual(
                    tensor,
                    cp_estimate,
                    training_mask,
                )
                spline_score = _rmse(tensor, spline_estimate, validation_mask)
                if spline_score < cp_score:
                    candidate = spline_estimate
                    candidate_score = spline_score
                    candidate_stage = "spline"
                else:
                    candidate = cp_estimate
                    candidate_score = cp_score
                    candidate_stage = "sintd"
                history.append(
                    {
                        "rank": rank,
                        "hy1": hy1,
                        "prior_weight": prior_weight,
                        "best_iteration": best_iteration,
                        "sintd_validation_rmse": cp_score,
                        "spline_validation_rmse": spline_score,
                        "selected_stage": candidate_stage,
                        "selected_validation_rmse": candidate_score,
                    }
                )
                if candidate_score < rank_score:
                    rank_best = candidate
                    rank_score = candidate_score
                    rank_hy1 = hy1
                    rank_stage = candidate_stage

            assert rank_best is not None
            prior = np.where(training_mask, tensor, rank_best)
            if rank_score < overall_score:
                overall_best = rank_best.copy()
                overall_score = rank_score
                overall_rank = rank
                overall_hy1 = rank_hy1
                overall_stage = rank_stage

        reconstruction = np.maximum(overall_best, 0.0)
        if not np.isfinite(reconstruction).all():
            raise FloatingPointError("SPRINT reconstruction contains non-finite values.")
        if self.config.preserve_observed:
            imputed = np.where(finite, tensor, reconstruction)
        else:
            imputed = reconstruction.copy()
        result = SPRINTResult(
            imputed=imputed,
            reconstruction=reconstruction,
            observed_mask=finite,
            validation_mask=validation_mask,
            best_rank=overall_rank,
            best_hy1=overall_hy1,
            validation_rmse=overall_score,
            stage=overall_stage,
            history=history,
        )
        self.result_ = result
        return result


def impute(
    values: np.ndarray,
    config: SPRINTConfig | None = None,
    *,
    validation_mask: np.ndarray | None = None,
) -> SPRINTResult:
    """Convenience wrapper matching the upstream package's ``impute`` entrypoint."""

    return SPRINTImputer(config).fit_transform(
        values,
        validation_mask=validation_mask,
    )
