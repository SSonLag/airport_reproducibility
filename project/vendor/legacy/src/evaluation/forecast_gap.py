from __future__ import annotations

import numpy as np
import pandas as pd


EPS = 1e-9


def forecast_metrics(actual: pd.Series, forecast: pd.Series) -> dict[str, float]:
    actual_arr = pd.to_numeric(actual, errors="coerce").to_numpy(dtype=float)
    forecast_arr = pd.to_numeric(forecast, errors="coerce").to_numpy(dtype=float)
    err = forecast_arr - actual_arr
    denom = float(np.nansum(np.abs(actual_arr)))
    return {
        "MAE": float(np.nanmean(np.abs(err))),
        "RMSE": float(np.sqrt(np.nanmean(err**2))),
        "WAPE": np.nan if denom <= EPS else float(np.nansum(np.abs(err)) / denom),
    }


def parent_child_gap(
    frame: pd.DataFrame,
    *,
    direct_col: str,
    bottom_up_col: str,
    actual_col: str | None = None,
    prefix: str = "",
) -> pd.DataFrame:
    out = frame.copy()
    stem = f"{prefix}_" if prefix else ""
    out[f"{stem}gap"] = pd.to_numeric(out[direct_col], errors="coerce") - pd.to_numeric(out[bottom_up_col], errors="coerce")
    out[f"{stem}abs_gap"] = out[f"{stem}gap"].abs()
    if actual_col is not None:
        actual = pd.to_numeric(out[actual_col], errors="coerce")
        out[f"{stem}relative_abs_gap"] = np.where(actual.abs().gt(EPS), out[f"{stem}abs_gap"] / actual.abs(), np.nan)
    return out


def summarize_parent_gap(
    frame: pd.DataFrame,
    *,
    group_cols: list[str],
    actual_col: str,
    direct_col: str,
    bottom_up_col: str,
) -> pd.DataFrame:
    rows = []
    gap_frame = parent_child_gap(frame, direct_col=direct_col, bottom_up_col=bottom_up_col, actual_col=actual_col)
    for keys, group in gap_frame.groupby(group_cols, dropna=False):
        keys_tuple = keys if isinstance(keys, tuple) else (keys,)
        row = {col: value for col, value in zip(group_cols, keys_tuple)}
        row.update(
            {
                "n": int(len(group)),
                "mean_gap": float(group["gap"].mean()),
                "mean_abs_gap": float(group["abs_gap"].mean()),
                "max_abs_gap": float(group["abs_gap"].max()),
                "mean_relative_abs_gap": float(group["relative_abs_gap"].mean()),
            }
        )
        for label, col in [("direct", direct_col), ("bottom_up", bottom_up_col)]:
            for metric, value in forecast_metrics(group[actual_col], group[col]).items():
                row[f"{label}_{metric}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def top_down_scale_children(
    child: pd.DataFrame,
    parent: pd.DataFrame,
    *,
    keys: list[str],
    child_forecast_col: str,
    parent_direct_col: str,
    parent_bottom_up_col: str,
    output_col: str = "top_down_reconciled_forecast",
) -> pd.DataFrame:
    scale = parent[keys + [parent_direct_col, parent_bottom_up_col]].copy()
    scale["reconciliation_scale"] = np.where(
        pd.to_numeric(scale[parent_bottom_up_col], errors="coerce").abs().gt(EPS),
        pd.to_numeric(scale[parent_direct_col], errors="coerce") / pd.to_numeric(scale[parent_bottom_up_col], errors="coerce"),
        1.0,
    )
    out = child.merge(scale[keys + ["reconciliation_scale"]], on=keys, how="left")
    out["reconciliation_scale"] = out["reconciliation_scale"].fillna(1.0)
    out[output_col] = pd.to_numeric(out[child_forecast_col], errors="coerce") * out["reconciliation_scale"]
    return out
