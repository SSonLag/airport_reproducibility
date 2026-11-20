"""Metrics for State-to-Airport alignment and hierarchical forecast gain."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

EPSILON = 1e-12


def _safe_correlation(left: pd.Series, right: pd.Series) -> float:
    pair = pd.concat([left, right], axis=1).dropna()
    if len(pair) < 3:
        return float("nan")
    x = pair.iloc[:, 0].to_numpy(dtype=float)
    y = pair.iloc[:, 1].to_numpy(dtype=float)
    if np.std(x) <= EPSILON or np.std(y) <= EPSILON:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _linear_fit(actual: np.ndarray, predictor: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(actual) & np.isfinite(predictor)
    y = actual[valid]
    x = predictor[valid]
    if len(y) < 3 or np.std(x) <= EPSILON or np.std(y) <= EPSILON:
        return {
            "intercept": float("nan"),
            "beta": float("nan"),
            "r2": float("nan"),
            "residual_variance_ratio": float("nan"),
        }
    design = np.column_stack([np.ones(len(x)), x])
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    predicted = design @ coefficients
    residual = y - predicted
    total_ss = float(np.square(y - y.mean()).sum())
    residual_ss = float(np.square(residual).sum())
    r2 = 1.0 - residual_ss / total_ss if total_ss > EPSILON else float("nan")
    variance = float(np.var(y))
    ratio = float(np.var(residual) / variance) if variance > EPSILON else float("nan")
    return {
        "intercept": float(coefficients[0]),
        "beta": float(coefficients[1]),
        "r2": r2,
        "residual_variance_ratio": ratio,
    }


def _group_mean_strength(values: pd.Series, groups: pd.Series) -> float:
    valid = values.notna() & groups.notna()
    y = values.loc[valid].astype(float)
    group = groups.loc[valid]
    if len(y) < 3 or float(y.var(ddof=0)) <= EPSILON:
        return float("nan")
    predicted = group.map(y.groupby(group).mean()).astype(float)
    residual_ss = float(np.square(y - predicted).sum())
    total_ss = float(np.square(y - y.mean()).sum())
    return 1.0 - residual_ss / total_ss if total_ss > EPSILON else float("nan")


def _trend_strength(values: pd.Series) -> float:
    y = values.to_numpy(dtype=float)
    x = np.arange(len(y), dtype=float)
    valid = np.isfinite(y)
    if valid.sum() < 3 or np.std(y[valid]) <= EPSILON:
        return float("nan")
    fit = _linear_fit(y[valid], x[valid])
    return fit["r2"]


def compute_airport_alignment_features(
    frame: pd.DataFrame,
    *,
    state_name: str,
    train_start: str,
    train_end: str,
    coverage_threshold: float = 0.9,
    min_observations: int = 30,
    max_lag: int = 14,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute train-only alignment features for one State.

    Expected columns are ``date``, ``STATE_NAME``, ``airport``,
    ``airport_name``, and ``traffic``. State totals always use every airport
    in the State. Eligibility only controls which airports enter inference.
    """

    required = {"date", "STATE_NAME", "airport", "airport_name", "traffic"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Alignment input is missing columns: {missing}")
    if not 0 < coverage_threshold <= 1:
        raise ValueError("coverage_threshold must be in (0, 1].")
    if min_observations < 3:
        raise ValueError("min_observations must be at least 3.")
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data["traffic"] = pd.to_numeric(data["traffic"], errors="coerce")
    data = data.loc[
        data["STATE_NAME"].eq(state_name)
        & data["date"].between(pd.Timestamp(train_start), pd.Timestamp(train_end))
    ].copy()
    if data.empty:
        raise ValueError(f"No training data for State={state_name}.")
    if data.duplicated(["date", "airport"]).any():
        raise ValueError("Alignment input has duplicate date-airport rows.")
    if (data["traffic"].dropna() < 0).any():
        raise ValueError("Traffic values must be non-negative.")

    calendar = pd.date_range(train_start, train_end, freq="D")
    expected_days = len(calendar)
    state_airport_count = int(data["airport"].nunique())
    state_daily = (
        data.groupby("date", as_index=True)["traffic"]
        .sum(min_count=1)
        .reindex(calendar)
        .rename("state_traffic")
    )
    state_daily.index.name = "date"

    rows: list[dict[str, object]] = []
    cohort_rows: list[dict[str, object]] = []
    for (airport, airport_name), airport_frame in data.groupby(
        ["airport", "airport_name"],
        sort=True,
        dropna=False,
    ):
        airport_daily = (
            airport_frame.set_index("date")["traffic"].sort_index().reindex(calendar)
        )
        observed = airport_daily.notna()
        n_observations = int(observed.sum())
        coverage = n_observations / expected_days
        loo_state = state_daily - airport_daily
        share = airport_daily / state_daily.replace(0, np.nan)
        valid_pair = airport_daily.notna() & loo_state.notna()
        exclusion_reasons: list[str] = []
        if coverage < coverage_threshold:
            exclusion_reasons.append("coverage_below_threshold")
        if n_observations < min_observations:
            exclusion_reasons.append("insufficient_observations")
        if airport_daily.loc[valid_pair].nunique() <= 1:
            exclusion_reasons.append("constant_airport_series")
        if loo_state.loc[valid_pair].nunique() <= 1:
            exclusion_reasons.append("constant_leave_one_out_state")

        pearson_full = _safe_correlation(airport_daily, state_daily)
        pearson_loo = _safe_correlation(airport_daily, loo_state)
        regression = _linear_fit(
            airport_daily.to_numpy(dtype=float),
            loo_state.to_numpy(dtype=float),
        )
        lag_correlations: list[float] = []
        for lag in range(max_lag + 1):
            lag_correlations.append(
                _safe_correlation(airport_daily, loo_state.shift(lag))
            )
        lag_array = np.asarray(lag_correlations, dtype=float)
        if np.isfinite(lag_array).any():
            best_lag = int(np.nanargmax(lag_array))
            best_lag_correlation = float(np.nanmax(lag_array))
        else:
            best_lag = -1
            best_lag_correlation = float("nan")

        observed_traffic = airport_daily.loc[observed].astype(float)
        observed_share = share.dropna().astype(float)
        mean_traffic = float(observed_traffic.mean())
        traffic_std = float(observed_traffic.std(ddof=1))
        traffic_cv = (
            traffic_std / mean_traffic if mean_traffic > EPSILON else float("nan")
        )
        mean_share = float(observed_share.mean())
        share_std = float(observed_share.std(ddof=1))
        share_cv = (
            share_std / mean_share if mean_share > EPSILON else float("nan")
        )
        dates = pd.Series(calendar, index=calendar)
        weekly_strength = _group_mean_strength(
            airport_daily,
            dates.dt.dayofweek,
        )
        annual_strength = _group_mean_strength(
            airport_daily,
            dates.dt.dayofyear,
        )
        trend_strength = _trend_strength(airport_daily)
        eligible = len(exclusion_reasons) == 0
        common = {
            "STATE_NAME": state_name,
            "airport": str(airport),
            "airport_name": str(airport_name),
            "train_start": str(pd.Timestamp(train_start).date()),
            "train_end": str(pd.Timestamp(train_end).date()),
            "expected_days": expected_days,
            "n_observations": n_observations,
            "coverage_rate": coverage,
            "state_airport_count": state_airport_count,
            "eligible": eligible,
            "exclusion_reason": "|".join(exclusion_reasons),
        }
        cohort_rows.append(common)
        rows.append(
            {
                **common,
                "pearson_full_state": pearson_full,
                "pearson_loo_state": pearson_loo,
                "part_whole_correlation_gap": pearson_full - pearson_loo,
                "alignment_intercept_loo": regression["intercept"],
                "alignment_beta_loo": regression["beta"],
                "alignment_r2_loo": regression["r2"],
                "residual_variance_ratio": regression[
                    "residual_variance_ratio"
                ],
                "alignment_residual": 1.0
                - regression["residual_variance_ratio"],
                "mean_traffic": mean_traffic,
                "log_mean_traffic": float(np.log1p(mean_traffic)),
                "traffic_std": traffic_std,
                "traffic_cv": traffic_cv,
                "mean_share": mean_share,
                "share_std": share_std,
                "share_cv": share_cv,
                "alignment_share_stability": -float(np.log1p(share_cv)),
                "weekly_strength": weekly_strength,
                "annual_strength": annual_strength,
                "trend_strength": trend_strength,
                "best_parent_lead_lag": best_lag,
                "best_parent_lead_correlation": best_lag_correlation,
                **{
                    f"parent_lead_corr_lag_{lag}": correlation
                    for lag, correlation in enumerate(lag_correlations)
                },
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(cohort_rows)


def compute_multi_state_alignment_features(
    frame: pd.DataFrame,
    *,
    train_start: str,
    train_end: str,
    coverage_threshold: float = 0.9,
    min_observations: int = 30,
    min_state_airports: int = 2,
    max_lag: int = 14,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute alignment features for every sufficiently large State."""

    required = {"date", "STATE_NAME", "airport"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Multi-State alignment input is missing columns: {missing}")
    if min_state_airports < 2:
        raise ValueError("min_state_airports must be at least 2.")
    dates = pd.to_datetime(frame["date"], errors="raise")
    in_train = dates.between(pd.Timestamp(train_start), pd.Timestamp(train_end))
    train = frame.loc[in_train].copy()
    state_counts = train.groupby("STATE_NAME")["airport"].nunique()
    selected_states = state_counts.loc[
        state_counts >= min_state_airports
    ].index.sort_values()
    if selected_states.empty:
        raise ValueError("No State satisfies the minimum airport count.")

    alignment_parts = []
    cohort_parts = []
    for state_name in selected_states:
        alignment, cohort = compute_airport_alignment_features(
            train,
            state_name=str(state_name),
            train_start=train_start,
            train_end=train_end,
            coverage_threshold=coverage_threshold,
            min_observations=min_observations,
            max_lag=max_lag,
        )
        alignment_parts.append(alignment)
        cohort_parts.append(cohort)
    return (
        pd.concat(alignment_parts, ignore_index=True),
        pd.concat(cohort_parts, ignore_index=True),
    )


def _wape(actual: pd.Series, forecast: pd.Series) -> float:
    denominator = float(actual.abs().sum())
    if denominator <= EPSILON:
        return float("nan")
    return float((actual - forecast).abs().sum() / denominator)


def compute_forecast_gains(
    predictions: pd.DataFrame,
    *,
    forecast_pairs: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Compute airport-level WAPE gains on pairwise-complete rows."""

    pairs = forecast_pairs or {
        "static": "static_share_alloc_pred",
        "dynamic": "dynamic_alloc_pred",
        "oracle": "oracle_parent_dynamic_share_pred",
    }
    required = {
        "STATE_NAME",
        "airport",
        "airport_name",
        "model_name",
        "actual",
        "direct_forecast",
        *pairs.values(),
    }
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Forecast input is missing columns: {missing}")
    rows: list[dict[str, object]] = []
    keys = ["STATE_NAME", "airport", "airport_name", "model_name"]
    for key, group in predictions.groupby(keys, sort=True, dropna=False):
        row: dict[str, object] = dict(zip(keys, key, strict=True))
        for label, column in pairs.items():
            pair = group[["actual", "direct_forecast", column]].dropna()
            direct_wape = _wape(pair["actual"], pair["direct_forecast"])
            hierarchical_wape = _wape(pair["actual"], pair[column])
            gain = direct_wape - hierarchical_wape
            row[f"n_{label}_pair"] = int(len(pair))
            row[f"direct_wape_for_{label}"] = direct_wape
            row[f"{label}_wape"] = hierarchical_wape
            row[f"gain_{label}"] = gain
            row[f"relative_gain_{label}"] = (
                gain / direct_wape
                if np.isfinite(direct_wape) and direct_wape > EPSILON
                else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows)
