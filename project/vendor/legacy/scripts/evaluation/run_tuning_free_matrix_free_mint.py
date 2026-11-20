#!/usr/bin/env python3
"""Compare tuning-free matrix-free Low-rank MinT with MinT Shrink.

The primary rank is fixed from the hierarchy size only::

    r0 = 2 ** floor(log2(sqrt(n)))

and ``2 * r0`` is reported as a pre-specified accuracy-buffer sensitivity.
Neither calibration WAPE nor locked-test WAPE is used to select a rank.

Unlike the earlier pilot, this implementation never constructs a dense sample
covariance, precision matrix, or reconciliation projection for Low-rank MinT.
It applies randomized SVD directly to the centered residual matrix, represents
the covariance as ``D + U U'``, applies its precision through Woodbury, and
solves ``S' W^-1 S`` with preconditioned conjugate gradients (PCG).

The script has two complementary stages:

* ``empirical`` reuses the registered independent forecasts and locked-test
  split from the 103-node extension experiment;
* ``scaling`` benchmarks controlled sparse synthetic hierarchies at increasing
  node counts.

MinT Shrink is an optimized dense reference: covariance and the two SPD systems
are solved with Cholesky factors; no explicit inverse is formed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csc_matrix, csr_matrix, eye as sparse_eye, vstack as sparse_vstack
from scipy.sparse.linalg import LinearOperator, cg, eigsh
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTENSION_SCRIPT = (
    PROJECT_ROOT / "scripts" / "evaluation" / "run_low_rank_mint_extension_experiment.py"
)
MINT_SCRIPT = PROJECT_ROOT / "scripts" / "evaluation" / "run_mint_shrink_comparison_pilot.py"
DEFAULT_TABLE_ROOT = PROJECT_ROOT / "outputs" / "tables" / "tuning_free_matrix_free_mint"
DEFAULT_REPORT_ROOT = PROJECT_ROOT / "outputs" / "reports" / "tuning_free_matrix_free_mint"


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


EXTENSION = load_module("tuning_free_matrix_free_extension", EXTENSION_SCRIPT)
MINT = load_module("tuning_free_matrix_free_shrink", MINT_SCRIPT)
DESIGN = EXTENSION.DESIGN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare tuning-free matrix-free Low-rank MinT with MinT Shrink."
    )
    parser.add_argument("--stage", choices=("empirical", "scaling", "all"), default="all")
    parser.add_argument(
        "--models", nargs="+", choices=EXTENSION.ALL_MODELS, default=list(EXTENSION.ALL_MODELS)
    )
    parser.add_argument("--hierarchy", choices=("state_airport", "full"), default="full")
    parser.add_argument("--forecast-root", type=Path, default=EXTENSION.DEFAULT_FORECAST_ROOT)
    parser.add_argument("--legacy-dlinear-root", type=Path, default=EXTENSION.DEFAULT_LEGACY_DLINEAR_ROOT)
    parser.add_argument("--hierarchy-nodes", type=Path, default=EXTENSION.DEFAULT_HIERARCHY_NODES)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DESIGN.SEEDS))
    parser.add_argument("--table-root", type=Path, default=DEFAULT_TABLE_ROOT)
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--svd-seed", type=int, default=20260818)
    parser.add_argument("--svd-oversamples", type=int, default=10)
    parser.add_argument("--svd-power-iterations", type=int, default=2)
    parser.add_argument("--diagonal-floor-scale", type=float, default=1e-10)
    parser.add_argument("--pcg-rtol", type=float, default=1e-10)
    parser.add_argument("--pcg-maxiter", type=int, default=1000)
    parser.add_argument("--benchmark-repeats", type=int, default=5)
    parser.add_argument("--benchmark-threads", type=int, default=1)
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--bootstrap-block-origins", type=int, default=4)
    parser.add_argument("--bootstrap-seed", type=int, default=20260818)
    parser.add_argument("--noninferiority-margin", type=float, default=0.0002)
    parser.add_argument("--amortization-horizons", nargs="+", type=int, default=[1, 10, 100, 1000, 10000])
    parser.add_argument("--scaling-sizes", nargs="+", type=int, default=[128, 256, 512, 1024])
    parser.add_argument("--scaling-sample-ratio", type=float, default=4.0)
    parser.add_argument("--scaling-bottom-ratio", type=float, default=71.0 / 103.0)
    parser.add_argument("--scaling-applications", type=int, default=32)
    parser.add_argument("--scaling-seed", type=int, default=20260818)
    parser.add_argument(
        "--preflight", action=argparse.BooleanOptionalAction, default=True,
        help="Validate registered forecast artifacts before empirical analysis.",
    )
    args = parser.parse_args()
    if args.svd_oversamples < 1 or args.svd_power_iterations < 0:
        parser.error("SVD oversamples must be positive and power iterations non-negative")
    if not 0 < args.diagonal_floor_scale < 1:
        parser.error("diagonal floor scale must lie in (0, 1)")
    if args.pcg_rtol <= 0 or args.pcg_maxiter < 1:
        parser.error("PCG tolerance and maximum iterations must be positive")
    if args.benchmark_repeats < 1 or args.benchmark_threads < 1 or args.bootstrap_reps < 1:
        parser.error("benchmark and bootstrap repetitions must be positive")
    if args.noninferiority_margin <= 0:
        parser.error("non-inferiority margin must be positive")
    if any(value < 1 for value in args.amortization_horizons):
        parser.error("amortization horizons must be positive")
    if any(value < 8 for value in args.scaling_sizes):
        parser.error("scaling sizes must be at least 8")
    if not 0 < args.scaling_bottom_ratio < 1 or args.scaling_sample_ratio <= 0:
        parser.error("scaling ratios are outside their valid range")
    return args


def tuning_free_ranks(node_count: int) -> tuple[int, int]:
    """Return the size-only primary rank and its capped 2x sensitivity."""
    if node_count < 2:
        raise ValueError("node_count must be at least two")
    primary = 2 ** int(math.floor(math.log2(math.sqrt(node_count))))
    primary = max(1, min(primary, node_count - 1))
    sensitivity = min(2 * primary, node_count - 1)
    return primary, sensitivity


def median_runtime(function: Callable[[], Any], repeats: int) -> tuple[Any, float]:
    # Warm BLAS/LAPACK dispatch and allocator paths before collecting scaling
    # measurements.  The warm-up result is intentionally discarded.
    function()
    values: list[float] = []
    result: Any = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = function()
        values.append(time.perf_counter() - started)
    return result, float(np.median(values))


@dataclass(frozen=True)
class LowRankFactorization:
    diagonal: np.ndarray
    factor: np.ndarray
    singular_values: np.ndarray
    sample_variances: np.ndarray
    diagonal_floor: float
    clipped_diagonal_count: int
    explained_variance: float


def factorize_residuals(
    errors: np.ndarray,
    rank: int,
    *,
    random_state: int,
    oversamples: int,
    power_iterations: int,
    diagonal_floor_scale: float,
) -> LowRankFactorization:
    """Fit ``D + U U'`` directly from residuals without forming covariance."""
    errors = np.asarray(errors, dtype=float)
    if errors.ndim != 2 or errors.shape[0] < 3:
        raise ValueError("errors must be a T x n matrix with at least three rows")
    if not np.isfinite(errors).all():
        raise ValueError("errors contain non-finite values")
    sample_count, node_count = errors.shape
    if rank < 1 or rank >= min(sample_count, node_count):
        raise ValueError("rank must be below both residual-matrix dimensions")
    centered = errors - errors.mean(axis=0, keepdims=True)
    sample_variances = np.square(centered).sum(axis=0) / (sample_count - 1)
    if np.any(sample_variances <= 0):
        raise ValueError("low-rank factorization requires positive marginal variances")
    _, singular_values, right_vectors = randomized_svd(
        centered,
        n_components=rank,
        n_oversamples=min(oversamples, max(1, min(centered.shape) - rank)),
        n_iter=power_iterations,
        random_state=random_state,
        flip_sign=True,
    )
    factor = right_vectors.T * (singular_values / math.sqrt(sample_count - 1))[None, :]
    residual_diagonal_raw = sample_variances - np.square(factor).sum(axis=1)
    diagonal_floor = max(float(np.median(sample_variances)) * diagonal_floor_scale, 1e-12)
    diagonal = np.maximum(residual_diagonal_raw, diagonal_floor)
    total_variance = float(sample_variances.sum())
    explained_variance = float(np.square(singular_values).sum() / ((sample_count - 1) * total_variance))
    return LowRankFactorization(
        diagonal=diagonal,
        factor=factor,
        singular_values=singular_values,
        sample_variances=sample_variances,
        diagonal_floor=diagonal_floor,
        clipped_diagonal_count=int(np.sum(residual_diagonal_raw < diagonal_floor)),
        explained_variance=explained_variance,
    )


class LowRankPrecisionOperator:
    """Woodbury precision application without a dense precision matrix."""

    def __init__(self, factorization: LowRankFactorization):
        self.diagonal = np.asarray(factorization.diagonal, dtype=float)
        self.factor = np.asarray(factorization.factor, dtype=float)
        self.diagonal_inverse = 1.0 / self.diagonal
        self.weighted_factor = self.diagonal_inverse[:, None] * self.factor
        middle = np.eye(self.factor.shape[1]) + self.factor.T @ self.weighted_factor
        self.middle_cholesky = cho_factor(middle, lower=True, check_finite=False)
        self.node_count = len(self.diagonal)
        self.rank = self.factor.shape[1]

    def solve(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        vector = values.ndim == 1
        matrix = values[:, None] if vector else values
        if matrix.ndim != 2 or matrix.shape[0] != self.node_count:
            raise ValueError("precision input has incompatible dimensions")
        weighted = self.diagonal_inverse[:, None] * matrix
        small = self.factor.T @ weighted
        correction = self.weighted_factor @ cho_solve(
            self.middle_cholesky, small, check_finite=False
        )
        result = weighted - correction
        return result[:, 0] if vector else result

    def covariance_matvec(self, values: np.ndarray) -> np.ndarray:
        return self.diagonal * values + self.factor @ (self.factor.T @ values)

    @property
    def representation_parameters(self) -> int:
        return int(self.node_count + self.node_count * self.rank)

    @property
    def representation_bytes(self) -> int:
        return int(self.diagonal.nbytes + self.factor.nbytes)


class DensePrecisionOperator:
    """Cholesky-based dense reference that never forms an explicit inverse."""

    def __init__(self, covariance: np.ndarray):
        covariance = np.asarray(covariance, dtype=float)
        self.covariance = covariance
        self.cholesky = cho_factor(covariance, lower=True, check_finite=False)
        self.node_count = covariance.shape[0]

    def solve(self, values: np.ndarray) -> np.ndarray:
        return cho_solve(self.cholesky, np.asarray(values, dtype=float), check_finite=False)

    @property
    def representation_parameters(self) -> int:
        return int(self.node_count * (self.node_count + 1) // 2)

    @property
    def representation_bytes(self) -> int:
        return int(self.covariance.nbytes)


class DirectMinTReconciler:
    """Optimized dense MinT reference using Cholesky for both SPD systems."""

    def __init__(self, summing_matrix: csr_matrix, precision: DensePrecisionOperator):
        self.summing = summing_matrix.tocsr()
        weighted_summing = precision.solve(self.summing.toarray())
        middle = np.asarray(self.summing.T @ weighted_summing)
        middle = (middle + middle.T) / 2.0
        self.middle = middle
        self.middle_cholesky = cho_factor(middle, lower=True, check_finite=False)
        self.precision = precision

    def reconcile(self, forecasts: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        forecasts = np.asarray(forecasts, dtype=float)
        weighted = self.precision.solve(forecasts.T)
        right = np.asarray(self.summing.T @ weighted)
        bottom = cho_solve(self.middle_cholesky, right, check_finite=False)
        reconciled = np.asarray(self.summing @ bottom).T
        return reconciled, {
            "mean_iterations": 0.0,
            "max_iterations": 0.0,
            "max_relative_residual": 0.0,
            "failure_count": 0.0,
        }


class IterativeMinTReconciler:
    """Fully matrix-free Low-rank MinT using Jacobi-preconditioned CG."""

    def __init__(
        self,
        summing_matrix: csr_matrix,
        precision: LowRankPrecisionOperator,
        *,
        rtol: float,
        maxiter: int,
    ):
        self.summing = summing_matrix.tocsr()
        self.precision = precision
        self.rtol = rtol
        self.maxiter = maxiter
        bottom_count = self.summing.shape[1]

        def middle_matvec(values: np.ndarray) -> np.ndarray:
            expanded = np.asarray(self.summing @ values).reshape(-1)
            weighted = self.precision.solve(expanded)
            return np.asarray(self.summing.T @ weighted).reshape(-1)

        self.middle_operator = LinearOperator(
            (bottom_count, bottom_count), matvec=middle_matvec, dtype=float
        )
        # Exact Jacobi diagonal under Woodbury, computed without materializing
        # S' W^-1 S.  If Z=S'D^-1U and K=I+U'D^-1U, then
        # diag(A)=diag(S'D^-1S)-diag(Z K^-1 Z').
        squared_summing = self.summing.multiply(self.summing)
        diagonal_base = np.asarray(
            squared_summing.T @ self.precision.diagonal_inverse
        ).reshape(-1)
        z = np.asarray(self.summing.T @ self.precision.weighted_factor)
        solved_z = cho_solve(
            self.precision.middle_cholesky, z.T, check_finite=False
        ).T
        exact_diagonal = diagonal_base - np.sum(z * solved_z, axis=1)
        if np.any(exact_diagonal <= 0):
            raise ValueError("invalid PCG preconditioner diagonal")
        self.preconditioner = LinearOperator(
            (bottom_count, bottom_count),
            matvec=lambda values: values / exact_diagonal,
            dtype=float,
        )

    def reconcile(self, forecasts: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        forecasts = np.asarray(forecasts, dtype=float)
        output = np.empty_like(forecasts)
        iterations: list[int] = []
        residuals: list[float] = []
        failures = 0
        for row, forecast in enumerate(forecasts):
            weighted = self.precision.solve(forecast)
            right = np.asarray(self.summing.T @ weighted).reshape(-1)
            iteration_count = 0

            def callback(_: np.ndarray) -> None:
                nonlocal iteration_count
                iteration_count += 1

            bottom, info = cg(
                self.middle_operator,
                right,
                M=self.preconditioner,
                rtol=self.rtol,
                atol=0.0,
                maxiter=self.maxiter,
                callback=callback,
            )
            if info != 0:
                failures += 1
            residual = np.linalg.norm(self.middle_operator @ bottom - right)
            residual /= max(np.linalg.norm(right), np.finfo(float).eps)
            output[row] = np.asarray(self.summing @ bottom).reshape(-1)
            iterations.append(iteration_count)
            residuals.append(float(residual))
        return output, {
            "mean_iterations": float(np.mean(iterations)),
            "max_iterations": float(np.max(iterations)),
            "max_relative_residual": float(np.max(residuals)),
            "failure_count": float(failures),
        }


def estimate_operator_condition(
    matvec: Callable[[np.ndarray], np.ndarray], dimension: int
) -> float:
    """Estimate an SPD condition number without materializing the matrix."""
    if dimension <= 2:
        basis = np.eye(dimension)
        matrix = np.column_stack([matvec(basis[:, index]) for index in range(dimension)])
        return float(np.linalg.cond(matrix))
    operator = LinearOperator((dimension, dimension), matvec=matvec, dtype=float)
    try:
        largest = float(eigsh(operator, k=1, which="LA", return_eigenvectors=False)[0])
        smallest = float(eigsh(operator, k=1, which="SA", return_eigenvectors=False)[0])
        return float(largest / smallest)
    except Exception:
        return float("nan")


def maximum_coherence_error(forecasts: np.ndarray, summing: csr_matrix) -> float:
    bottom_count = summing.shape[1]
    coherent = np.asarray(summing @ forecasts[:, -bottom_count:].T).T
    return float(np.max(np.abs(forecasts - coherent)))


def fit_shrink_reconciler(
    errors: np.ndarray, summing: csr_matrix
) -> tuple[DirectMinTReconciler, DensePrecisionOperator, dict[str, Any]]:
    covariance, audit = MINT.estimate_mint_shrink_covariance(errors)
    precision = DensePrecisionOperator(covariance)
    return DirectMinTReconciler(summing, precision), precision, audit


def prepare_shrink_reconciler(
    covariance: np.ndarray, summing: csr_matrix
) -> tuple[DirectMinTReconciler, DensePrecisionOperator]:
    precision = DensePrecisionOperator(covariance)
    return DirectMinTReconciler(summing, precision), precision


def fit_low_rank_reconciler(
    errors: np.ndarray,
    summing: csr_matrix,
    rank: int,
    args: argparse.Namespace,
    *,
    random_state: int,
) -> tuple[IterativeMinTReconciler, LowRankPrecisionOperator, LowRankFactorization]:
    factorization = factorize_residuals(
        errors,
        rank,
        random_state=random_state,
        oversamples=args.svd_oversamples,
        power_iterations=args.svd_power_iterations,
        diagonal_floor_scale=args.diagonal_floor_scale,
    )
    precision = LowRankPrecisionOperator(factorization)
    reconciler = IterativeMinTReconciler(
        summing, precision, rtol=args.pcg_rtol, maxiter=args.pcg_maxiter
    )
    return reconciler, precision, factorization


def prepare_low_rank_reconciler(
    factorization: LowRankFactorization,
    summing: csr_matrix,
    args: argparse.Namespace,
) -> tuple[IterativeMinTReconciler, LowRankPrecisionOperator]:
    precision = LowRankPrecisionOperator(factorization)
    reconciler = IterativeMinTReconciler(
        summing, precision, rtol=args.pcg_rtol, maxiter=args.pcg_maxiter
    )
    return reconciler, precision


def method_names(node_count: int) -> tuple[str, str, str]:
    primary, sensitivity = tuning_free_ranks(node_count)
    return "MinT Shrink", f"Low-rank MinT r={primary}", f"Low-rank MinT r={sensitivity}"


def empirical_model(args: argparse.Namespace, model: str) -> dict[str, Any]:
    if args.preflight:
        EXTENSION.strict_preflight(args, model)
    panel = EXTENSION.build_panel(args, model)
    calibration_mask, test_mask, split = EXTENSION.CORE.temporal_masks(panel.sample_index)
    summing = csr_matrix(panel.summing_matrix)
    node_count = summing.shape[0]
    primary_rank, sensitivity_rank = tuning_free_ranks(node_count)
    ranks = tuple(dict.fromkeys((primary_rank, sensitivity_rank)))
    shrink_name, primary_name, sensitivity_name = method_names(node_count)
    names = ("Base Forecast", shrink_name, primary_name, sensitivity_name)
    test_index = panel.sample_index.loc[test_mask].reset_index(drop=True)
    actual = panel.actual[test_mask]
    base = panel.base_forecast[test_mask]
    forecasts = {name: base.copy() for name in names}
    runtime_rows: list[dict[str, Any]] = []
    solver_rows: list[dict[str, Any]] = []
    factor_rows: list[dict[str, Any]] = []

    for group_index, (group, (lead_start, lead_end)) in enumerate(DESIGN.HORIZON_GROUPS.items()):
        calibration_selected = calibration_mask & panel.sample_index["lead"].between(
            lead_start, lead_end
        ).to_numpy()
        test_selected = test_index["lead"].between(lead_start, lead_end).to_numpy()
        errors = panel.actual[calibration_selected] - panel.base_forecast[calibration_selected]
        group_base = base[test_selected]

        (shrink_covariance, shrink_audit), shrink_factorization = median_runtime(
            lambda: MINT.estimate_mint_shrink_covariance(errors), args.benchmark_repeats
        )
        (shrink_reconciler, shrink_precision), shrink_projection_setup = median_runtime(
            lambda: prepare_shrink_reconciler(shrink_covariance, summing),
            args.benchmark_repeats,
        )
        shrink_forecast, shrink_application = median_runtime(
            lambda: shrink_reconciler.reconcile(group_base), args.benchmark_repeats
        )
        forecasts[shrink_name][test_selected] = shrink_forecast[0]
        runtime_rows.append(
            {
                "Horizon Group": group,
                "Method": shrink_name,
                "Rank": np.nan,
                "Factorization Seconds": shrink_factorization,
                "Projection Setup Seconds": shrink_projection_setup,
                "Setup Seconds": shrink_factorization + shrink_projection_setup,
                "Application Batch Seconds": shrink_application,
                "Application Rows": len(group_base),
                "Application Batch Size": len(group_base),
                "Application Seconds Per Row": shrink_application / len(group_base),
                "Representation Parameters": shrink_precision.representation_parameters,
                "Representation Bytes": shrink_precision.representation_bytes,
            }
        )
        solver_rows.append(
            {
                "Horizon Group": group,
                "Method": shrink_name,
                **shrink_forecast[1],
                "Middle System Condition Number": float(
                    np.linalg.cond(shrink_reconciler.middle)
                ),
                "Max Coherence Error": maximum_coherence_error(shrink_forecast[0], summing),
            }
        )
        factor_rows.append(
            {
                "Horizon Group": group,
                "Method": shrink_name,
                "Rank": np.nan,
                "Explained Variance": np.nan,
                "Clipped Diagonal Count": np.nan,
                "Diagonal Floor": np.nan,
                "Covariance Condition Number": shrink_audit["condition_number"],
                "Shrinkage Intensity": shrink_audit["shrinkage_intensity"],
            }
        )

        for rank_index, rank in enumerate(ranks):
            name = f"Low-rank MinT r={rank}"
            seed = args.svd_seed + group_index * 1009 + rank_index * 9176
            factorization, factorization_seconds = median_runtime(
                lambda rank=rank, seed=seed: factorize_residuals(
                    errors,
                    rank,
                    random_state=seed,
                    oversamples=args.svd_oversamples,
                    power_iterations=args.svd_power_iterations,
                    diagonal_floor_scale=args.diagonal_floor_scale,
                ),
                args.benchmark_repeats,
            )
            (reconciler, precision), projection_setup_seconds = median_runtime(
                lambda factorization=factorization: prepare_low_rank_reconciler(
                    factorization, summing, args
                ),
                args.benchmark_repeats,
            )
            reconciled, application_seconds = median_runtime(
                lambda reconciler=reconciler: reconciler.reconcile(group_base),
                args.benchmark_repeats,
            )
            forecast, solver_audit = reconciled
            forecasts[name][test_selected] = forecast
            covariance_condition = estimate_operator_condition(
                precision.covariance_matvec, precision.node_count
            )
            runtime_rows.append(
                {
                    "Horizon Group": group,
                    "Method": name,
                    "Rank": rank,
                    "Factorization Seconds": factorization_seconds,
                    "Projection Setup Seconds": projection_setup_seconds,
                    "Setup Seconds": factorization_seconds + projection_setup_seconds,
                    "Application Batch Seconds": application_seconds,
                    "Application Rows": len(group_base),
                    "Application Batch Size": len(group_base),
                    "Application Seconds Per Row": application_seconds / len(group_base),
                    "Representation Parameters": precision.representation_parameters,
                    "Representation Bytes": precision.representation_bytes,
                }
            )
            solver_rows.append(
                {
                    "Horizon Group": group,
                    "Method": name,
                    **solver_audit,
                    "Middle System Condition Number": estimate_operator_condition(
                        reconciler.middle_operator.matvec, summing.shape[1]
                    ),
                    "Max Coherence Error": maximum_coherence_error(forecast, summing),
                }
            )
            factor_rows.append(
                {
                    "Horizon Group": group,
                    "Method": name,
                    "Rank": rank,
                    "Explained Variance": factorization.explained_variance,
                    "Clipped Diagonal Count": factorization.clipped_diagonal_count,
                    "Diagonal Floor": factorization.diagonal_floor,
                    "Covariance Condition Number": covariance_condition,
                    "Shrinkage Intensity": np.nan,
                }
            )

    summary = pd.DataFrame(
        [
            {"Method": name, **EXTENSION.evaluate_forecast(panel, actual, forecast)}
            for name, forecast in forecasts.items()
        ]
    )
    base_wape = float(summary.loc[summary["Method"].eq("Base Forecast"), "Airport WAPE"].iloc[0])
    shrink_wape = float(summary.loc[summary["Method"].eq(shrink_name), "Airport WAPE"].iloc[0])
    summary["Delta Airport WAPE vs Base"] = summary["Airport WAPE"] - base_wape
    summary["Delta Airport WAPE vs Shrink"] = summary["Airport WAPE"] - shrink_wape
    bootstrap = EXTENSION.moving_block_bootstrap_wape(
        panel,
        test_mask,
        forecasts,
        repetitions=args.bootstrap_reps,
        block_length=args.bootstrap_block_origins,
        seed=args.bootstrap_seed,
        confidence_levels=(0.95,),
    )
    decisions = bootstrap.loc[
        bootstrap["Scope"].eq("Airport")
        & bootstrap["Reference Method"].eq(shrink_name)
    ].copy()
    decisions["Non-inferiority Margin"] = args.noninferiority_margin
    decisions["Non-inferior"] = (
        decisions["Delta WAPE CI 97.5%"] < args.noninferiority_margin
    )
    decisions["Rank Role"] = decisions["Method"].map(
        {primary_name: "Primary size-only rank", sensitivity_name: "Pre-specified 2x sensitivity"}
    )

    runtime = pd.DataFrame(runtime_rows)
    amortized_rows: list[dict[str, Any]] = []
    for method, selected in runtime.groupby("Method", sort=False):
        setup = float(selected["Setup Seconds"].sum())
        application_per_row = float(
            np.average(
                selected["Application Seconds Per Row"], weights=selected["Application Rows"]
            )
        )
        for horizon in args.amortization_horizons:
            total = setup + horizon * application_per_row
            amortized_rows.append(
                {
                    "Method": method,
                    "Forecast Applications H": horizon,
                    "Setup Seconds": setup,
                    "Application Seconds Per Row": application_per_row,
                    "Total Seconds": total,
                    "Amortized Seconds Per Forecast": total / horizon,
                }
            )
    return {
        "panel": panel,
        "split": split,
        "ranks": {"primary": primary_rank, "sensitivity": sensitivity_rank},
        "summary": summary,
        "bootstrap": bootstrap,
        "decisions": decisions,
        "runtime": runtime,
        "amortized": pd.DataFrame(amortized_rows),
        "solver": pd.DataFrame(solver_rows),
        "factor": pd.DataFrame(factor_rows),
    }


def synthetic_summing_matrix(node_count: int, bottom_ratio: float) -> csr_matrix:
    bottom_count = min(node_count - 1, max(2, int(round(node_count * bottom_ratio))))
    aggregate_count = node_count - bottom_count
    rows = np.arange(bottom_count) % aggregate_count
    membership = csc_matrix(
        (np.ones(bottom_count), (rows, np.arange(bottom_count))),
        shape=(aggregate_count, bottom_count),
    )
    return sparse_vstack([membership, sparse_eye(bottom_count, format="csc")], format="csr")


def synthetic_errors(sample_count: int, node_count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    latent_rank = max(2, min(16, int(round(math.sqrt(node_count)))))
    scores = rng.normal(size=(sample_count, latent_rank))
    loadings = rng.normal(size=(node_count, latent_rank))
    scales = np.geomspace(2.0, 0.25, latent_rank)
    common = (scores * scales[None, :]) @ loadings.T / math.sqrt(latent_rank)
    idiosyncratic = rng.normal(scale=rng.uniform(0.4, 1.2, node_count), size=(sample_count, node_count))
    return common + idiosyncratic


def scaling_benchmark(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for size_index, node_count in enumerate(args.scaling_sizes):
        summing = synthetic_summing_matrix(node_count, args.scaling_bottom_ratio)
        sample_count = max(3, int(round(args.scaling_sample_ratio * node_count)))
        errors = synthetic_errors(sample_count, node_count, args.scaling_seed + size_index)
        forecasts = np.random.default_rng(args.scaling_seed + 10000 + size_index).normal(
            size=(args.scaling_applications, node_count)
        )
        primary_rank, _ = tuning_free_ranks(node_count)

        (shrink_covariance, _), shrink_factorization = median_runtime(
            lambda: MINT.estimate_mint_shrink_covariance(errors), args.benchmark_repeats
        )
        (shrink_reconciler, shrink_precision), shrink_projection_setup = median_runtime(
            lambda: prepare_shrink_reconciler(shrink_covariance, summing),
            args.benchmark_repeats,
        )
        shrink_result, shrink_application = median_runtime(
            lambda: shrink_reconciler.reconcile(forecasts), args.benchmark_repeats
        )
        rows.append(
            {
                "Nodes": node_count,
                "Bottom Nodes": summing.shape[1],
                "Calibration Samples": sample_count,
                "Method": "MinT Shrink",
                "Rank": np.nan,
                "Factorization Seconds": shrink_factorization,
                "Projection Setup Seconds": shrink_projection_setup,
                "Setup Seconds": shrink_factorization + shrink_projection_setup,
                "Application Seconds Per Row": shrink_application / len(forecasts),
                "Application Batch Size": len(forecasts),
                "Representation Parameters": shrink_precision.representation_parameters,
                "Representation Bytes": shrink_precision.representation_bytes,
                "Mean PCG Iterations": 0.0,
                "Max Relative Residual": 0.0,
                "Max Coherence Error": maximum_coherence_error(shrink_result[0], summing),
            }
        )

        seed = args.svd_seed + size_index
        lr_factorization, lr_factorization_seconds = median_runtime(
            lambda: factorize_residuals(
                errors,
                primary_rank,
                random_state=seed,
                oversamples=args.svd_oversamples,
                power_iterations=args.svd_power_iterations,
                diagonal_floor_scale=args.diagonal_floor_scale,
            ),
            args.benchmark_repeats,
        )
        (lr_reconciler, lr_precision), lr_projection_setup = median_runtime(
            lambda: prepare_low_rank_reconciler(lr_factorization, summing, args),
            args.benchmark_repeats,
        )
        lr_result, lr_application = median_runtime(
            lambda: lr_reconciler.reconcile(forecasts), args.benchmark_repeats
        )
        rows.append(
            {
                "Nodes": node_count,
                "Bottom Nodes": summing.shape[1],
                "Calibration Samples": sample_count,
                "Method": f"Low-rank MinT r={primary_rank}",
                "Rank": primary_rank,
                "Factorization Seconds": lr_factorization_seconds,
                "Projection Setup Seconds": lr_projection_setup,
                "Setup Seconds": lr_factorization_seconds + lr_projection_setup,
                "Application Seconds Per Row": lr_application / len(forecasts),
                "Application Batch Size": len(forecasts),
                "Representation Parameters": lr_precision.representation_parameters,
                "Representation Bytes": lr_precision.representation_bytes,
                "Mean PCG Iterations": lr_result[1]["mean_iterations"],
                "Max Relative Residual": lr_result[1]["max_relative_residual"],
                "Max Coherence Error": maximum_coherence_error(lr_result[0], summing),
            }
        )
        print(f"Scaling benchmark completed: n={node_count}", flush=True)
    scaling = pd.DataFrame(rows)
    slopes: list[dict[str, Any]] = []
    for method_family, selected in scaling.assign(
        Family=np.where(scaling["Method"].eq("MinT Shrink"), "MinT Shrink", "Tuning-free Low-rank")
    ).groupby("Family"):
        for metric in (
            "Factorization Seconds",
            "Projection Setup Seconds",
            "Setup Seconds",
            "Application Seconds Per Row",
            "Representation Bytes",
        ):
            slope = float(np.polyfit(np.log(selected["Nodes"]), np.log(selected[metric]), 1)[0])
            slopes.append({"Method": method_family, "Metric": metric, "Empirical Log-log Slope": slope})
    tradeoff_rows: list[dict[str, Any]] = []
    amortized_rows: list[dict[str, Any]] = []
    for node_count, selected in scaling.groupby("Nodes", sort=True):
        shrink = selected.loc[selected["Method"].eq("MinT Shrink")].iloc[0]
        low_rank = selected.loc[selected["Method"].ne("MinT Shrink")].iloc[0]
        setup_advantage = float(shrink["Setup Seconds"] - low_rank["Setup Seconds"])
        application_penalty = float(
            low_rank["Application Seconds Per Row"] - shrink["Application Seconds Per Row"]
        )
        if setup_advantage > 0 and application_penalty > 0:
            break_even = setup_advantage / application_penalty
            interpretation = (
                "MinT Shrink faster for every positive integer H"
                if break_even < 1.0
                else "Low-rank faster below break-even H; Shrink faster above it"
            )
        elif setup_advantage >= 0 and application_penalty <= 0:
            break_even = math.inf
            interpretation = "Low-rank dominates measured setup and application"
        elif setup_advantage <= 0 and application_penalty >= 0:
            break_even = 0.0
            interpretation = "MinT Shrink dominates measured setup and application"
        else:
            break_even = (-setup_advantage) / (-application_penalty)
            interpretation = "Shrink faster below break-even H; Low-rank faster above it"
        tradeoff_rows.append(
            {
                "Nodes": node_count,
                "Low-rank Method": low_rank["Method"],
                "Shrink Setup Seconds": shrink["Setup Seconds"],
                "Low-rank Setup Seconds": low_rank["Setup Seconds"],
                "Shrink Application Seconds Per Row": shrink["Application Seconds Per Row"],
                "Low-rank Application Seconds Per Row": low_rank["Application Seconds Per Row"],
                "Break-even Forecast Applications H": break_even,
                "Interpretation": interpretation,
            }
        )
        for record in (shrink, low_rank):
            for horizon in args.amortization_horizons:
                total = float(record["Setup Seconds"]) + horizon * float(
                    record["Application Seconds Per Row"]
                )
                amortized_rows.append(
                    {
                        "Nodes": node_count,
                        "Method": record["Method"],
                        "Forecast Applications H": horizon,
                        "Total Seconds": total,
                        "Amortized Seconds Per Forecast": total / horizon,
                    }
                )
    return (
        scaling,
        pd.DataFrame(slopes),
        pd.DataFrame(tradeoff_rows),
        pd.DataFrame(amortized_rows),
    )


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_(none)_"
    header = "| " + " | ".join(str(column) for column in frame.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in frame.to_numpy(dtype=object)
    ]
    return "\n".join([header, separator, *rows])


def write_empirical_outputs(args: argparse.Namespace, results: dict[str, dict[str, Any]]) -> None:
    combined: dict[str, list[pd.DataFrame]] = {
        key: [] for key in ("summary", "bootstrap", "decisions", "runtime", "amortized", "solver", "factor")
    }
    for model, result in results.items():
        output_dir = args.table_root / "empirical" / model
        output_dir.mkdir(parents=True, exist_ok=True)
        for key in combined:
            frame = result[key].copy()
            frame.to_csv(output_dir / f"{key}.csv", index=False)
            frame.insert(0, "Model", model)
            combined[key].append(frame)
        with (output_dir / "run_config.json").open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "experiment": "tuning_free_matrix_free_mint",
                    "model": model,
                    "hierarchy": args.hierarchy,
                    "rank_rule": "2 ** floor(log2(sqrt(n)))",
                    "ranks": result["ranks"],
                    "split": result["split"],
                    "svd": {
                        "seed": args.svd_seed,
                        "oversamples": args.svd_oversamples,
                        "power_iterations": args.svd_power_iterations,
                    },
                    "pcg": {"rtol": args.pcg_rtol, "maxiter": args.pcg_maxiter},
                    "benchmark": {
                        "repeats": args.benchmark_repeats,
                        "warmup_calls": 1,
                        "threads": args.benchmark_threads,
                    },
                    "noninferiority_margin": args.noninferiority_margin,
                    "locked_test_rank_selection": False,
                },
                file,
                ensure_ascii=False,
                indent=2,
            )
    combined_dir = args.table_root / "empirical" / "combined"
    combined_dir.mkdir(parents=True, exist_ok=True)
    combined_frames: dict[str, pd.DataFrame] = {}
    for key, frames in combined.items():
        combined_frames[key] = pd.concat(frames, ignore_index=True)
        combined_frames[key].to_csv(combined_dir / f"combined_{key}.csv", index=False)

    report_dir = args.report_root / "empirical"
    report_dir.mkdir(parents=True, exist_ok=True)
    decision_columns = [
        "Model", "Method", "Rank Role", "Delta WAPE Median", "Delta WAPE CI 2.5%",
        "Delta WAPE CI 97.5%", "Non-inferiority Margin", "Non-inferior",
    ]
    report = f"""# Tuning-free Matrix-free MinT Comparison

## Design

- Hierarchy: {args.hierarchy}
- Rank rule: `r0 = 2 ** floor(log2(sqrt(n)))`
- `2 * r0` is a pre-specified accuracy-buffer sensitivity, not a selected winner.
- Low-rank covariance: centered-residual randomized SVD, diagonal variance reconstruction.
- Low-rank precision and reconciliation: Woodbury operator + Jacobi-PCG; no dense covariance, precision, middle matrix, or projection.
- Reference: MinT Shrink with dense covariance and Cholesky solves; no explicit inverse.
- Non-inferiority margin: {args.noninferiority_margin:.8f}

## Locked-test Accuracy

{markdown_table(combined_frames['summary'].round(8))}

## Non-inferiority Decisions

{markdown_table(combined_frames['decisions'][decision_columns].round(8))}

## Solver Audit

{markdown_table(combined_frames['solver'].round(10))}

## Runtime Components

Setup includes covariance estimation/factorization and reconciliation-solver preparation. Application is reported per forecast vector at the recorded batch size. Timings use {args.benchmark_threads} numerical-library thread(s), one unmeasured BLAS/LAPACK warm-up call, and the requested median repeats. Diagnostic eigensolver time is excluded.

{markdown_table(combined_frames['runtime'].round(10))}

## Amortized Reconciliation Cost

For each requested deployment horizon, total cost is `setup + H * application` and amortized cost is total divided by `H`.

{markdown_table(combined_frames['amortized'].round(10))}

## Covariance-factor Audit

Low-rank condition numbers are estimated with a matrix-free eigensolver; its diagnostic time is excluded from setup runtime.

{markdown_table(combined_frames['factor'].round(10))}

## Interpretation Guardrail

The primary claim is based only on the fixed `r0` rows. The `2 * r0` rows are sensitivity evidence and are never chosen using locked-test WAPE. Runtime conclusions require the separate scaling benchmark because 103 nodes are too small for reliable asymptotic claims.
"""
    (report_dir / "comparison_report.md").write_text(report, encoding="utf-8")


def write_scaling_outputs(
    args: argparse.Namespace,
    scaling: pd.DataFrame,
    slopes: pd.DataFrame,
    tradeoff: pd.DataFrame,
    amortized: pd.DataFrame,
) -> None:
    table_dir = args.table_root / "scaling"
    report_dir = args.report_root / "scaling"
    table_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    scaling.to_csv(table_dir / "scaling_benchmark.csv", index=False)
    slopes.to_csv(table_dir / "empirical_complexity_slopes.csv", index=False)
    tradeoff.to_csv(table_dir / "break_even_analysis.csv", index=False)
    amortized.to_csv(table_dir / "scaling_amortized_cost.csv", index=False)
    report = f"""# Matrix-free MinT Scaling Benchmark

Synthetic sparse two-level hierarchies preserve a bottom-node ratio of {args.scaling_bottom_ratio:.4f}; calibration samples scale as T={args.scaling_sample_ratio:.2f}n. Timings use {args.benchmark_threads} numerical-library thread(s), one unmeasured warm-up, and median-of-{args.benchmark_repeats} measurements. Application throughput uses batches of {args.scaling_applications}; break-even values therefore describe this batch regime. Timings are empirical wall-clock measurements, not substitutes for analytical complexity.

## Measurements

{markdown_table(scaling.round(10))}

## Empirical Log-log Slopes

{markdown_table(slopes.round(6))}

## Break-even Analysis

{markdown_table(tradeoff.round(10))}

## Amortized Cost by Deployment Horizon

{markdown_table(amortized.round(10))}

The Low-rank path uses the size-only primary rank at every node count. MinT Shrink is the optimized dense Cholesky reference. PCG tolerance, convergence, coherence, and peak representation size must be considered together with runtime.
"""
    (report_dir / "scaling_report.md").write_text(report, encoding="utf-8")


def main() -> int:
    args = parse_args()
    args.table_root.mkdir(parents=True, exist_ok=True)
    args.report_root.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=args.benchmark_threads):
        if args.stage in {"empirical", "all"}:
            empirical = {model: empirical_model(args, model) for model in args.models}
            write_empirical_outputs(args, empirical)
            print(f"Empirical report: {args.report_root / 'empirical' / 'comparison_report.md'}")
        if args.stage in {"scaling", "all"}:
            scaling, slopes, tradeoff, amortized = scaling_benchmark(args)
            write_scaling_outputs(args, scaling, slopes, tradeoff, amortized)
            print(f"Scaling report: {args.report_root / 'scaling' / 'scaling_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
