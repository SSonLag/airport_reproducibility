"""Core helpers for Hierarchy-explainable Error Ratio analysis."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

EPSILON = 1e-12


def select_non_overlapping_origins(
    origins: Iterable[pd.Timestamp | str],
    *,
    minimum_gap_days: int = 28,
) -> pd.DatetimeIndex:
    """Greedily select chronological origins separated by a fixed gap."""

    if minimum_gap_days < 1:
        raise ValueError("minimum_gap_days must be positive.")
    ordered = pd.DatetimeIndex(pd.to_datetime(list(origins))).unique().sort_values()
    if ordered.empty:
        raise ValueError("At least one forecast origin is required.")
    selected = [ordered[0]]
    gap = pd.Timedelta(days=minimum_gap_days)
    for origin in ordered[1:]:
        if origin - selected[-1] >= gap:
            selected.append(origin)
    return pd.DatetimeIndex(selected)


def assign_blocked_origin_folds(
    origins: Iterable[pd.Timestamp | str],
    *,
    n_folds: int = 5,
) -> pd.DataFrame:
    """Assign consecutive origins to approximately equal blocked folds."""

    ordered = pd.DatetimeIndex(pd.to_datetime(list(origins))).unique().sort_values()
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2.")
    if len(ordered) < n_folds:
        raise ValueError("The number of origins must be at least n_folds.")
    rows = []
    for fold, block in enumerate(np.array_split(ordered.to_numpy(), n_folds)):
        for origin in block:
            rows.append({"origin_date": pd.Timestamp(origin), "origin_fold": fold})
    return pd.DataFrame(rows)


def build_airport_type_features(
    traffic: pd.DataFrame,
    *,
    forecast_airports: Iterable[str],
    train_start: str,
    train_end: str,
    lower_state_share_quantile: float = 0.2,
    upper_state_share_quantile: float = 0.8,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build train-only airport types requested by the HER pilot protocol."""

    required = {"date", "STATE_NAME", "airport", "traffic"}
    missing = sorted(required - set(traffic.columns))
    if missing:
        raise ValueError(f"Traffic input is missing columns: {missing}")
    if not 0 < lower_state_share_quantile < upper_state_share_quantile < 1:
        raise ValueError("State-share quantiles must satisfy 0 < lower < upper < 1.")

    data = traffic.copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data["traffic"] = pd.to_numeric(data["traffic"], errors="coerce")
    data = data.loc[
        data["date"].between(pd.Timestamp(train_start), pd.Timestamp(train_end))
    ].copy()
    if data.empty:
        raise ValueError("No traffic rows in the requested Train period.")
    if (data["traffic"].dropna() < 0).any():
        raise ValueError("Traffic must be non-negative.")

    grouped = (
        data.groupby(["STATE_NAME", "airport"], as_index=False)
        .agg(
            train_traffic=("traffic", "sum"),
            train_observations=("traffic", "count"),
        )
    )
    total_traffic = float(grouped["train_traffic"].sum())
    if total_traffic <= EPSILON:
        raise ValueError("Train traffic total must be positive.")
    grouped["train_traffic_share"] = grouped["train_traffic"] / total_traffic
    grouped["state_train_traffic"] = grouped.groupby("STATE_NAME")[
        "train_traffic"
    ].transform("sum")
    grouped["train_state_share"] = (
        grouped["train_traffic"] / grouped["state_train_traffic"]
    )
    grouped["state_airport_count_train_all"] = grouped.groupby("STATE_NAME")[
        "airport"
    ].transform("nunique")
    grouped["airport_size_type"] = np.select(
        [
            grouped["train_traffic_share"] >= 0.01,
            grouped["train_traffic_share"] >= 0.0025,
        ],
        ["Major", "Secondary"],
        default="Minor",
    )

    forecast_set = {str(airport) for airport in forecast_airports}
    grouped["forecast_cohort"] = grouped["airport"].astype(str).isin(forecast_set)
    cohort = grouped.loc[grouped["forecast_cohort"]].copy()
    cohort["state_airport_count_forecast"] = cohort.groupby("STATE_NAME")[
        "airport"
    ].transform("nunique")
    cohort["her_eligible"] = cohort["state_airport_count_forecast"] >= 2
    cohort["state_composition_type"] = np.select(
        [
            cohort["state_airport_count_forecast"] >= 4,
            cohort["state_airport_count_forecast"] >= 2,
        ],
        ["4+ multi-airport", "2-3 airport"],
        default="Single-airport",
    )

    eligible_shares = cohort.loc[cohort["her_eligible"], "train_state_share"]
    if len(eligible_shares) < 3:
        raise ValueError("Too few HER-eligible airports for State-position types.")
    lower_threshold = float(eligible_shares.quantile(lower_state_share_quantile))
    upper_threshold = float(eligible_shares.quantile(upper_state_share_quantile))
    cohort["state_position_type"] = np.select(
        [
            cohort["train_state_share"] >= upper_threshold,
            cohort["train_state_share"] >= lower_threshold,
        ],
        ["Dominant", "Shared"],
        default="Peripheral",
    )

    full_size = (
        grouped.groupby("airport_size_type", sort=True)
        .agg(
            airport_count=("airport", "nunique"),
            traffic_share=("train_traffic_share", "sum"),
        )
        .reset_index()
    )
    audit = {
        "train_start": str(pd.Timestamp(train_start).date()),
        "train_end": str(pd.Timestamp(train_end).date()),
        "train_airports_total": int(grouped["airport"].nunique()),
        "train_states_total": int(grouped["STATE_NAME"].nunique()),
        "train_traffic_total": total_traffic,
        "forecast_airports_requested": int(len(forecast_set)),
        "forecast_airports_found": int(cohort["airport"].nunique()),
        "her_eligible_airports": int(cohort["her_eligible"].sum()),
        "her_eligible_states": int(
            cohort.loc[cohort["her_eligible"], "STATE_NAME"].nunique()
        ),
        "state_position_lower_quantile": lower_state_share_quantile,
        "state_position_upper_quantile": upper_state_share_quantile,
        "state_position_lower_threshold": lower_threshold,
        "state_position_upper_threshold": upper_threshold,
        "full_train_size_distribution": full_size.to_dict(orient="records"),
    }
    return cohort.sort_values(["STATE_NAME", "airport"]).reset_index(drop=True), audit


def build_leave_one_out_error_panel(
    predictions: pd.DataFrame,
    airport_types: pd.DataFrame,
) -> pd.DataFrame:
    """Attach State mapping and compute leave-one-out sibling error sums."""

    required = {
        "model",
        "origin_date",
        "target_date",
        "lead",
        "airport",
        "actual",
        "direct_forecast",
    }
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Prediction input is missing columns: {missing}")
    type_required = {
        "STATE_NAME",
        "airport",
        "her_eligible",
        "state_airport_count_forecast",
    }
    type_missing = sorted(type_required - set(airport_types.columns))
    if type_missing:
        raise ValueError(f"Airport type input is missing columns: {type_missing}")

    frame = predictions.copy()
    frame["origin_date"] = pd.to_datetime(frame["origin_date"], errors="raise")
    frame["target_date"] = pd.to_datetime(frame["target_date"], errors="raise")
    if frame.duplicated(["model", "origin_date", "lead", "airport"]).any():
        raise ValueError("Prediction keys are not unique.")
    frame["airport_error"] = (
        pd.to_numeric(frame["actual"], errors="coerce")
        - pd.to_numeric(frame["direct_forecast"], errors="coerce")
    )
    frame = frame.merge(
        airport_types,
        on="airport",
        how="left",
        validate="many_to_one",
    )
    frame = frame.loc[frame["her_eligible"].eq(True)].copy()
    if frame.empty:
        raise ValueError("No HER-eligible prediction rows.")
    group_keys = ["model", "origin_date", "lead", "STATE_NAME"]
    frame["state_error_including_self"] = frame.groupby(group_keys)[
        "airport_error"
    ].transform("sum")
    frame["state_error_airport_count"] = frame.groupby(group_keys)[
        "airport"
    ].transform("nunique")
    frame["leave_one_out_state_error"] = (
        frame["state_error_including_self"] - frame["airport_error"]
    )
    expected = frame["state_airport_count_forecast"].astype(int)
    if not (frame["state_error_airport_count"].astype(int) == expected).all():
        raise ValueError("Forecast rows do not contain every frozen State sibling.")
    frame["horizon_band"] = pd.cut(
        frame["lead"],
        bins=[0, 7, 14, 21, 28],
        labels=["H1_1-7", "H2_8-14", "H3_15-21", "H4_22-28"],
    ).astype(str)
    frame["regime"] = "Recent stable"
    return frame


def _ols_projection(y: np.ndarray, x: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(y) & np.isfinite(x)
    y = y[valid]
    x = x[valid]
    if len(y) < 3:
        return {
            "mean_error": float("nan"),
            "parent_error_mean": float("nan"),
            "hierarchy_intercept_raw": float("nan"),
            "beta": float("nan"),
            "ols_zero_sse": float("nan"),
            "ols_intercept_sse": float("nan"),
            "ols_hierarchy_sse": float("nan"),
            "ber_total_ols": float("nan"),
            "her_total_ols": float("nan"),
            "ier_total_ols": float("nan"),
            "delta_r2_ols": float("nan"),
            "conditional_ier_ols": float("nan"),
        }

    mean_error = float(y.mean())
    parent_error_mean = float(x.mean())
    centered_y = y - mean_error
    centered_x = x - parent_error_mean
    if np.std(centered_x) <= EPSILON:
        beta = 0.0
    else:
        beta = float(
            np.dot(centered_x, centered_y) / np.dot(centered_x, centered_x)
        )
    fitted = mean_error + beta * centered_x
    residual = y - fitted

    zero_sse = float(np.square(y).sum())
    intercept_sse = float(np.square(centered_y).sum())
    hierarchy_sse = float(np.square(residual).sum())
    if zero_sse > EPSILON:
        ber_total = float((zero_sse - intercept_sse) / zero_sse)
        her_total = float((intercept_sse - hierarchy_sse) / zero_sse)
        ier_total = float(hierarchy_sse / zero_sse)
    else:
        ber_total = her_total = ier_total = float("nan")
    if intercept_sse > EPSILON:
        delta_r2 = float((intercept_sse - hierarchy_sse) / intercept_sse)
        conditional_ier = float(hierarchy_sse / intercept_sse)
    else:
        delta_r2 = conditional_ier = float("nan")

    return {
        "mean_error": mean_error,
        "parent_error_mean": parent_error_mean,
        "hierarchy_intercept_raw": float(mean_error - beta * parent_error_mean),
        "beta": beta,
        "ols_zero_sse": zero_sse,
        "ols_intercept_sse": intercept_sse,
        "ols_hierarchy_sse": hierarchy_sse,
        "ber_total_ols": ber_total,
        "her_total_ols": her_total,
        "ier_total_ols": ier_total,
        "delta_r2_ols": delta_r2,
        "conditional_ier_ols": conditional_ier,
    }


def compute_her_metrics(
    frame: pd.DataFrame,
    *,
    error_column: str = "airport_error",
    parent_error_column: str = "leave_one_out_state_error",
    fold_column: str = "origin_fold",
) -> dict[str, float | int]:
    """Compute total-error decomposition and conditional hierarchy ΔR²."""

    required = {error_column, parent_error_column, fold_column, "origin_date"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"HER input is missing columns: {missing}")
    data = frame[
        [error_column, parent_error_column, fold_column, "origin_date"]
    ].replace([np.inf, -np.inf], np.nan).dropna()
    if data[fold_column].nunique() < 2:
        raise ValueError("At least two cross-fitting folds are required.")
    y = data[error_column].to_numpy(dtype=float)
    x = data[parent_error_column].to_numpy(dtype=float)
    projection = _ols_projection(y, x)

    zero_sse = 0.0
    intercept_sse = 0.0
    hierarchy_sse = 0.0
    crossfit_rows = 0
    valid_folds = 0
    for fold in sorted(data[fold_column].unique()):
        train = data.loc[~data[fold_column].eq(fold)]
        test = data.loc[data[fold_column].eq(fold)]
        if len(train) < 3 or test.empty:
            continue
        train_y = train[error_column].to_numpy(dtype=float)
        train_x = train[parent_error_column].to_numpy(dtype=float)
        train_y_mean = float(train_y.mean())
        train_x_mean = float(train_x.mean())
        centered_train_y = train_y - train_y_mean
        centered_train_x = train_x - train_x_mean
        if np.std(centered_train_x) <= EPSILON:
            beta = 0.0
        else:
            beta = float(
                np.dot(centered_train_x, centered_train_y)
                / np.dot(centered_train_x, centered_train_x)
            )
        test_x = test[parent_error_column].to_numpy(dtype=float)
        test_y = test[error_column].to_numpy(dtype=float)
        predicted = train_y_mean + beta * (test_x - train_x_mean)
        baseline = np.full(len(test_y), train_y_mean, dtype=float)
        zero_sse += float(np.square(test_y).sum())
        intercept_sse += float(np.square(test_y - baseline).sum())
        hierarchy_sse += float(np.square(test_y - predicted).sum())
        crossfit_rows += len(test_y)
        valid_folds += 1
    enough_folds = valid_folds >= 2
    if zero_sse > EPSILON and enough_folds:
        ber_total_cv = float((zero_sse - intercept_sse) / zero_sse)
        her_total_cv = float((intercept_sse - hierarchy_sse) / zero_sse)
        ier_total_cv = float(hierarchy_sse / zero_sse)
    else:
        ber_total_cv = her_total_cv = ier_total_cv = float("nan")
    delta_r2_cv = (
        float((intercept_sse - hierarchy_sse) / intercept_sse)
        if intercept_sse > EPSILON and enough_folds
        else float("nan")
    )
    return {
        "n_error_rows": int(len(data)),
        "n_origins": int(data["origin_date"].nunique()),
        "n_crossfit_rows": int(crossfit_rows),
        "valid_folds": int(valid_folds),
        **projection,
        "crossfit_zero_sse": float(zero_sse),
        "crossfit_intercept_sse": float(intercept_sse),
        "crossfit_hierarchy_sse": float(hierarchy_sse),
        "ber_total_cv": ber_total_cv,
        "her_total_cv": her_total_cv,
        "ier_total_cv": ier_total_cv,
        "delta_r2_cv": delta_r2_cv,
    }
