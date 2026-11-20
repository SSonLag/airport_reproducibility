"""Feature builders for dynamic airport share allocation experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting.lstm import calendar_features


DATE_COL = "FLT_DATE"
TARGET_COL = "FLT_TOT_1"


def filter_common_period(
    frame: pd.DataFrame,
    *,
    start_date: str | pd.Timestamp = "2022-01-01",
    end_date: str | pd.Timestamp = "2026-03-31",
) -> pd.DataFrame:
    out = frame.copy()
    out[DATE_COL] = pd.to_datetime(out[DATE_COL])
    return out.loc[out[DATE_COL].between(pd.Timestamp(start_date), pd.Timestamp(end_date))].copy()


def add_state_traffic_and_share(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out[DATE_COL] = pd.to_datetime(out[DATE_COL])
    out[TARGET_COL] = pd.to_numeric(out[TARGET_COL], errors="coerce").fillna(0.0)
    out["STATE_TRAFFIC"] = out.groupby(["STATE_NAME", DATE_COL])[TARGET_COL].transform("sum")
    out["AIRPORT_TRAFFIC"] = out[TARGET_COL]
    out["AIRPORT_SHARE"] = np.where(out["STATE_TRAFFIC"] > 0, out["AIRPORT_TRAFFIC"] / out["STATE_TRAFFIC"], 0.0)
    return out.sort_values([DATE_COL, "STATE_NAME", "APT_ICAO"]).reset_index(drop=True)


def add_calendar_feature_columns(frame: pd.DataFrame, *, date_col: str = DATE_COL) -> pd.DataFrame:
    out = frame.copy()
    cal = calendar_features(pd.to_datetime(out[date_col]))
    for col in cal.columns:
        out[col] = cal[col].to_numpy()
    out["month"] = pd.to_datetime(out[date_col]).dt.month.astype(float)
    out["day_of_month"] = pd.to_datetime(out[date_col]).dt.day.astype(float)
    return out


def add_group_lag_features(
    frame: pd.DataFrame,
    *,
    group_cols: list[str],
    value_col: str,
    lags: tuple[int, ...] = (1, 7, 14, 28),
    rolling_windows: tuple[int, ...] = (7, 28),
    prefix: str | None = None,
) -> pd.DataFrame:
    out = frame.sort_values(group_cols + [DATE_COL]).copy()
    name = prefix or value_col.lower()
    grouped = out.groupby(group_cols, sort=False)[value_col]
    for lag in lags:
        out[f"{name}_lag_{lag}"] = grouped.shift(lag)
    shifted = grouped.shift(1)
    for window in rolling_windows:
        out[f"{name}_roll_mean_{window}"] = shifted.groupby([out[col] for col in group_cols], sort=False).transform(
            lambda s: s.rolling(window, min_periods=1).mean()
        )
    return out


def build_parent_panel(frame: pd.DataFrame) -> pd.DataFrame:
    base = (
        frame.groupby(["STATE_NAME", DATE_COL], as_index=False)
        .agg(STATE_TRAFFIC=("STATE_TRAFFIC", "first"), N_AIRPORTS=("APT_ICAO", "nunique"))
        .sort_values(["STATE_NAME", DATE_COL])
    )
    base = add_calendar_feature_columns(base)
    base = add_group_lag_features(
        base,
        group_cols=["STATE_NAME"],
        value_col="STATE_TRAFFIC",
        prefix="state_traffic",
    )
    return base


def build_share_panel(frame: pd.DataFrame) -> pd.DataFrame:
    base = frame[
        [
            DATE_COL,
            "STATE_NAME",
            "APT_ICAO",
            "APT_NAME",
            "AIRPORT_TRAFFIC",
            "STATE_TRAFFIC",
            "AIRPORT_SHARE",
        ]
    ].copy()
    base = add_calendar_feature_columns(base)
    base = add_group_lag_features(
        base,
        group_cols=["APT_ICAO"],
        value_col="AIRPORT_SHARE",
        prefix="airport_share",
    )
    base = add_group_lag_features(
        base,
        group_cols=["STATE_NAME"],
        value_col="STATE_TRAFFIC",
        prefix="state_traffic",
    )
    base["airport_share_expanding_mean"] = (
        base.groupby("APT_ICAO", sort=False)["AIRPORT_SHARE"]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    )
    return base


def normalize_predicted_shares(
    frame: pd.DataFrame,
    *,
    raw_share_col: str,
    output_col: str = "normalized_share_pred",
) -> pd.DataFrame:
    out = frame.copy()
    raw = pd.to_numeric(out[raw_share_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["_raw_share_nonnegative"] = raw
    denom = out.groupby(["STATE_NAME", DATE_COL])["_raw_share_nonnegative"].transform("sum")
    observed_count = out.groupby(["STATE_NAME", DATE_COL])["_raw_share_nonnegative"].transform("size")
    out[output_col] = np.where(denom > 0, out["_raw_share_nonnegative"] / denom, 1.0 / observed_count)
    return out.drop(columns=["_raw_share_nonnegative"])


def allocate_airport_traffic(
    frame: pd.DataFrame,
    *,
    parent_pred_col: str,
    share_col: str,
    output_col: str = "allocated_airport_pred",
) -> pd.DataFrame:
    out = frame.copy()
    out[output_col] = out[parent_pred_col].clip(lower=0.0) * out[share_col].clip(lower=0.0)
    return out


def feature_columns(frame: pd.DataFrame, *, target_cols: list[str], exclude_cols: list[str] | None = None) -> list[str]:
    excluded = set(target_cols + list(exclude_cols or []))
    cols = []
    for col in frame.columns:
        if col in excluded:
            continue
        if pd.api.types.is_numeric_dtype(frame[col]):
            cols.append(col)
    return cols
