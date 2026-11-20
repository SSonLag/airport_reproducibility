"""Small-sample regression and bootstrap helpers for alignment analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

EPSILON = 1e-12


def _design_matrix(
    frame: pd.DataFrame,
    predictors: list[str],
) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
    columns = []
    scaling: dict[str, tuple[float, float]] = {}
    for column in predictors:
        values = frame[column].to_numpy(dtype=float)
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        if std <= EPSILON:
            raise ValueError(f"Predictor is constant: {column}")
        columns.append((values - mean) / std)
        scaling[column] = (mean, std)
    return np.column_stack([np.ones(len(frame)), *columns]), scaling


def _ols_hc3(
    design: np.ndarray,
    outcome: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    coefficients = np.linalg.lstsq(design, outcome, rcond=None)[0]
    fitted = design @ coefficients
    residual = outcome - fitted
    xtx_inverse = np.linalg.pinv(design.T @ design)
    leverage = np.einsum("ij,jk,ik->i", design, xtx_inverse, design)
    adjusted = residual / np.maximum(1.0 - leverage, EPSILON)
    meat = design.T @ (np.square(adjusted)[:, None] * design)
    covariance = xtx_inverse @ meat @ xtx_inverse
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    total_ss = float(np.square(outcome - outcome.mean()).sum())
    residual_ss = float(np.square(residual).sum())
    r2 = 1.0 - residual_ss / total_ss if total_ss > EPSILON else float("nan")
    degrees_of_freedom = max(1, len(outcome) - design.shape[1])
    return coefficients, standard_errors, r2, degrees_of_freedom


def fit_alignment_regression(
    frame: pd.DataFrame,
    *,
    outcome: str,
    alignment: str,
    controls: list[str] | None = None,
    bootstrap_reps: int = 2000,
    random_state: int = 20260729,
) -> dict[str, float | int | str]:
    """Fit standardized OLS with HC3 and airport-row bootstrap inference."""

    predictors = [alignment, *(controls or [])]
    complete = frame[[outcome, *predictors]].replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()
    if len(complete) <= len(predictors) + 2:
        raise ValueError("Too few complete rows for alignment regression.")
    design, _ = _design_matrix(complete, predictors)
    y = complete[outcome].to_numpy(dtype=float)
    coefficients, standard_errors, r2, df = _ols_hc3(design, y)
    alignment_coefficient = float(coefficients[1])
    alignment_se = float(standard_errors[1])
    t_value = alignment_coefficient / alignment_se if alignment_se > 0 else np.nan
    p_value = (
        float(2 * student_t.sf(abs(t_value), df))
        if np.isfinite(t_value)
        else float("nan")
    )

    rng = np.random.default_rng(random_state)
    bootstrap = []
    for _ in range(bootstrap_reps):
        indices = rng.integers(0, len(complete), size=len(complete))
        sample_design = design[indices]
        sample_y = y[indices]
        if np.linalg.matrix_rank(sample_design) < sample_design.shape[1]:
            continue
        sample_coefficients = np.linalg.lstsq(
            sample_design,
            sample_y,
            rcond=None,
        )[0]
        bootstrap.append(float(sample_coefficients[1]))
    if bootstrap:
        bootstrap_array = np.asarray(bootstrap)
        ci_low, ci_high = np.quantile(bootstrap_array, [0.025, 0.975])
        positive_probability = float(np.mean(bootstrap_array > 0))
    else:
        ci_low = ci_high = positive_probability = float("nan")
    return {
        "outcome": outcome,
        "alignment_metric": alignment,
        "controls": "|".join(controls or []),
        "n_airports": int(len(complete)),
        "n_predictors": int(len(predictors)),
        "alignment_beta_standardized": alignment_coefficient,
        "hc3_standard_error": alignment_se,
        "t_value": float(t_value),
        "p_value": p_value,
        "bootstrap_reps_requested": int(bootstrap_reps),
        "bootstrap_reps_valid": int(len(bootstrap)),
        "bootstrap_ci_low": float(ci_low),
        "bootstrap_ci_high": float(ci_high),
        "bootstrap_positive_probability": positive_probability,
        "r2": r2,
    }


def fit_state_fixed_effects_regression(
    frame: pd.DataFrame,
    *,
    outcome: str,
    alignment: str,
    controls: list[str] | None = None,
    state_column: str = "STATE_NAME",
    bootstrap_reps: int = 2000,
    random_state: int = 20260729,
) -> dict[str, float | int | str]:
    """Fit a within-State regression with State-clustered inference."""

    predictors = [alignment, *(controls or [])]
    required = [state_column, outcome, *predictors]
    complete = frame[required].replace([np.inf, -np.inf], np.nan).dropna()
    state_sizes = complete.groupby(state_column).size()
    usable_states = state_sizes.loc[state_sizes >= 2].index
    complete = complete.loc[complete[state_column].isin(usable_states)].copy()
    if complete[state_column].nunique() < 3:
        raise ValueError("At least three States with two observations are required.")
    if len(complete) <= len(predictors) + complete[state_column].nunique():
        raise ValueError("Too few complete rows for State fixed effects.")

    standardized = complete[predictors].astype(float).copy()
    for column in predictors:
        mean = float(standardized[column].mean())
        std = float(standardized[column].std(ddof=0))
        if std <= EPSILON:
            raise ValueError(f"Predictor is constant: {column}")
        standardized[column] = (standardized[column] - mean) / std

    groups = complete[state_column].astype(str).to_numpy()
    outcome_values = complete[outcome].to_numpy(dtype=float)
    group_frame = pd.DataFrame(
        {
            state_column: groups,
            "_outcome": outcome_values,
            **{
                column: standardized[column].to_numpy(dtype=float)
                for column in predictors
            },
        }
    )
    group_means = group_frame.groupby(state_column).transform("mean")
    y = outcome_values - group_means["_outcome"].to_numpy(dtype=float)
    design = (
        standardized.to_numpy(dtype=float)
        - group_means[predictors].to_numpy(dtype=float)
    )
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("Within-State design matrix is rank deficient.")

    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ coefficients
    xtx_inverse = np.linalg.pinv(design.T @ design)
    unique_states = np.unique(groups)
    cluster_meat = np.zeros((design.shape[1], design.shape[1]), dtype=float)
    for state_name in unique_states:
        mask = groups == state_name
        score = design[mask].T @ residual[mask]
        cluster_meat += np.outer(score, score)
    n_rows = len(y)
    n_predictors = design.shape[1]
    n_states = len(unique_states)
    absorbed_state_effects = n_states - 1
    residual_degrees_of_freedom = max(
        1,
        n_rows - n_predictors - absorbed_state_effects,
    )
    correction = (n_states / (n_states - 1)) * (
        (n_rows - 1) / residual_degrees_of_freedom
    )
    covariance = correction * xtx_inverse @ cluster_meat @ xtx_inverse
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    alignment_coefficient = float(coefficients[0])
    alignment_se = float(standard_errors[0])
    t_value = alignment_coefficient / alignment_se if alignment_se > 0 else np.nan
    p_value = (
        float(2 * student_t.sf(abs(t_value), n_states - 1))
        if np.isfinite(t_value)
        else float("nan")
    )
    total_ss = float(np.square(y).sum())
    residual_ss = float(np.square(residual).sum())
    within_r2 = (
        1.0 - residual_ss / total_ss if total_ss > EPSILON else float("nan")
    )

    state_blocks = {
        state_name: np.flatnonzero(groups == state_name)
        for state_name in unique_states
    }
    rng = np.random.default_rng(random_state)
    bootstrap = []
    for _ in range(bootstrap_reps):
        sampled_states = rng.choice(unique_states, size=n_states, replace=True)
        indices = np.concatenate(
            [state_blocks[state_name] for state_name in sampled_states]
        )
        sample_design = design[indices]
        sample_y = y[indices]
        if np.linalg.matrix_rank(sample_design) < sample_design.shape[1]:
            continue
        sample_coefficients = np.linalg.lstsq(
            sample_design,
            sample_y,
            rcond=None,
        )[0]
        bootstrap.append(float(sample_coefficients[0]))
    if bootstrap:
        bootstrap_array = np.asarray(bootstrap)
        ci_low, ci_high = np.quantile(bootstrap_array, [0.025, 0.975])
        positive_probability = float(np.mean(bootstrap_array > 0))
    else:
        ci_low = ci_high = positive_probability = float("nan")

    return {
        "outcome": outcome,
        "alignment_metric": alignment,
        "controls": "|".join(controls or []),
        "n_airports": int(n_rows),
        "n_states": int(n_states),
        "n_predictors": int(n_predictors),
        "alignment_beta_standardized": alignment_coefficient,
        "state_clustered_standard_error": alignment_se,
        "t_value": float(t_value),
        "p_value": p_value,
        "cluster_degrees_of_freedom": int(n_states - 1),
        "bootstrap_unit": "State",
        "bootstrap_reps_requested": int(bootstrap_reps),
        "bootstrap_reps_valid": int(len(bootstrap)),
        "bootstrap_ci_low": float(ci_low),
        "bootstrap_ci_high": float(ci_high),
        "bootstrap_positive_probability": positive_probability,
        "within_r2": within_r2,
    }
