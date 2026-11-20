from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "tables" / "forecast_reconciliation_effect"
EPS = 1e-9


def safe_to_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)


def metrics(actual: pd.Series, forecast: pd.Series) -> dict[str, float]:
    actual_arr = actual.astype(float).to_numpy()
    forecast_arr = forecast.astype(float).to_numpy()
    err = forecast_arr - actual_arr
    denom = float(np.sum(np.abs(actual_arr)))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "WAPE": np.nan if denom <= EPS else float(np.sum(np.abs(err)) / denom),
    }


def summarize_parent_frame(
    experiment: str,
    frame: pd.DataFrame,
    mode_col: str,
    actual_col: str,
    direct_col: str,
    bottom_col: str,
) -> pd.DataFrame:
    rows = []
    for mode, group in frame.groupby(mode_col, dropna=False):
        before_gap = group[direct_col] - group[bottom_col]
        for method, forecast_col, incoherence_after in [
            ("base_direct_unreconciled", direct_col, before_gap),
            ("bottom_up_reconciled", bottom_col, pd.Series(np.zeros(len(group)), index=group.index)),
            ("top_down_reconciled_parent", direct_col, pd.Series(np.zeros(len(group)), index=group.index)),
        ]:
            row = {
                "experiment": experiment,
                "forecast_mode": mode,
                "method": method,
                "n": int(len(group)),
                "mean_abs_incoherence_before": float(before_gap.abs().mean()),
                "max_abs_incoherence_before": float(before_gap.abs().max()),
                "mean_abs_incoherence_after": float(incoherence_after.abs().mean()),
                "max_abs_incoherence_after": float(incoherence_after.abs().max()),
            }
            row.update(metrics(group[actual_col], group[forecast_col]))
            rows.append(row)
    return pd.DataFrame(rows)


def child_top_down_scale(
    child: pd.DataFrame,
    parent: pd.DataFrame,
    keys: list[str],
    mode_col: str,
    child_forecast_col: str,
    direct_col: str,
    bottom_col: str,
    output_col: str,
) -> pd.DataFrame:
    scale_cols = keys + [mode_col]
    scale = parent[scale_cols + [direct_col, bottom_col]].copy()
    scale["reconciliation_scale"] = np.where(
        scale[bottom_col].abs().gt(EPS),
        scale[direct_col] / scale[bottom_col],
        1.0,
    )
    out = child.merge(scale[scale_cols + ["reconciliation_scale"]], on=scale_cols, how="left")
    out["reconciliation_scale"] = out["reconciliation_scale"].fillna(1.0)
    out[output_col] = out[child_forecast_col] * out["reconciliation_scale"]
    return out


def summarize_child_frame(
    experiment: str,
    child: pd.DataFrame,
    mode_col: str,
    actual_col: str,
    base_forecast_col: str,
    top_down_col: str,
) -> pd.DataFrame:
    rows = []
    for mode, group in child.groupby(mode_col, dropna=False):
        for method, forecast_col in [
            ("child_base_or_bottom_up", base_forecast_col),
            ("top_down_reconciled_child", top_down_col),
        ]:
            row = {
                "experiment": experiment,
                "forecast_mode": mode,
                "method": method,
                "n": int(len(group)),
            }
            row.update(metrics(group[actual_col], group[forecast_col]))
            rows.append(row)
    return pd.DataFrame(rows)


def load_by_mode(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        if path.exists():
            frames.append(pd.read_csv(path, parse_dates=["FLT_DATE"]))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def analyze_france() -> tuple[pd.DataFrame, pd.DataFrame]:
    base = ROOT / "outputs" / "forecasting" / "france_lstm_base_forecasts"
    parent = pd.read_csv(base / "france_lstm_france_base_forecasts_test.csv", parse_dates=["FLT_DATE"])
    parent["forecast_mode"] = "one_step"
    child = pd.read_csv(base / "france_lstm_airport_base_forecasts_test.csv", parse_dates=["FLT_DATE"])
    child["forecast_mode"] = "one_step"
    child_td = child_top_down_scale(
        child,
        parent,
        ["FLT_DATE"],
        "forecast_mode",
        "forecast_traffic",
        "france_direct_forecast",
        "bottom_up_airport_forecast",
        "top_down_reconciled_forecast",
    )
    safe_to_csv(child_td, OUT_DIR / "france_top_down_reconciled_airport_forecasts.csv")
    parent_summary = summarize_parent_frame(
        "france_airport",
        parent,
        "forecast_mode",
        "actual_france_total",
        "france_direct_forecast",
        "bottom_up_airport_forecast",
    )
    child_summary = summarize_child_frame(
        "france_airport",
        child_td,
        "forecast_mode",
        "actual_traffic",
        "forecast_traffic",
        "top_down_reconciled_forecast",
    )
    return parent_summary, child_summary


def analyze_state_airport() -> tuple[pd.DataFrame, pd.DataFrame]:
    base = ROOT / "outputs" / "forecasting" / "state_airport_lstm_base_forecasts"
    parent = load_by_mode(
        [
            base / "state_airport_lstm_state_forecasts_one_step.csv",
            base / "state_airport_lstm_state_forecasts_recursive.csv",
        ]
    )
    child = load_by_mode(
        [
            base / "state_airport_lstm_airport_forecasts_one_step.csv",
            base / "state_airport_lstm_airport_forecasts_recursive.csv",
        ]
    )
    child_td = child_top_down_scale(
        child,
        parent,
        ["FLT_DATE", "REGION", "STATE_NAME"],
        "forecast_mode",
        "airport_forecast",
        "state_direct_forecast",
        "bottom_up_airport",
        "top_down_reconciled_forecast",
    )
    safe_to_csv(child_td, OUT_DIR / "state_airport_top_down_reconciled_airport_forecasts.csv")
    parent_summary = summarize_parent_frame(
        "state_airport",
        parent,
        "forecast_mode",
        "actual_state_total",
        "state_direct_forecast",
        "bottom_up_airport",
    )
    child_summary = summarize_child_frame(
        "state_airport",
        child_td,
        "forecast_mode",
        "actual_airport",
        "airport_forecast",
        "top_down_reconciled_forecast",
    )
    return parent_summary, child_summary


def analyze_region_state() -> tuple[pd.DataFrame, pd.DataFrame]:
    base = ROOT / "outputs" / "forecasting" / "region_state_lstm_base_forecasts"
    parent = load_by_mode(
        [
            base / "region_state_lstm_forecasts_one_step.csv",
            base / "region_state_lstm_forecasts_recursive.csv",
        ]
    )
    child = load_by_mode(
        [
            base / "state_child_lstm_forecasts_one_step.csv",
            base / "state_child_lstm_forecasts_recursive.csv",
        ]
    )
    child_td = child_top_down_scale(
        child,
        parent,
        ["FLT_DATE", "REGION"],
        "forecast_mode",
        "state_forecast",
        "region_direct",
        "bottom_up_state",
        "top_down_reconciled_forecast",
    )
    safe_to_csv(child_td, OUT_DIR / "region_state_top_down_reconciled_state_forecasts.csv")
    parent_summary = summarize_parent_frame(
        "region_state",
        parent,
        "forecast_mode",
        "actual_region",
        "region_direct",
        "bottom_up_state",
    )
    child_summary = summarize_child_frame(
        "region_state",
        child_td,
        "forecast_mode",
        "actual_state",
        "state_forecast",
        "top_down_reconciled_forecast",
    )
    return parent_summary, child_summary


def analyze_europe_region() -> tuple[pd.DataFrame, pd.DataFrame]:
    base = ROOT / "outputs" / "forecasting" / "europe_region_lstm_base_forecasts"
    parent = load_by_mode(
        [
            base / "europe_region_lstm_forecasts_one_step.csv",
            base / "europe_region_lstm_forecasts_recursive.csv",
        ]
    )
    child = load_by_mode(
        [
            base / "region_child_lstm_forecasts_one_step.csv",
            base / "region_child_lstm_forecasts_recursive.csv",
        ]
    )
    child_td = child_top_down_scale(
        child,
        parent,
        ["FLT_DATE"],
        "forecast_mode",
        "region_forecast",
        "europe_direct",
        "bottom_up_region",
        "top_down_reconciled_forecast",
    )
    safe_to_csv(child_td, OUT_DIR / "europe_region_top_down_reconciled_region_forecasts.csv")
    parent_summary = summarize_parent_frame(
        "europe_region",
        parent,
        "forecast_mode",
        "actual_europe",
        "europe_direct",
        "bottom_up_region",
    )
    child_summary = summarize_child_frame(
        "europe_region",
        child_td,
        "forecast_mode",
        "actual_region",
        "region_forecast",
        "top_down_reconciled_forecast",
    )
    return parent_summary, child_summary


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parent_frames = []
    child_frames = []
    for analyzer in [analyze_france, analyze_state_airport, analyze_region_state, analyze_europe_region]:
        parent_summary, child_summary = analyzer()
        parent_frames.append(parent_summary)
        child_frames.append(child_summary)

    parent_effect = pd.concat(parent_frames, ignore_index=True)
    child_effect = pd.concat(child_frames, ignore_index=True)
    safe_to_csv(parent_effect, OUT_DIR / "parent_reconciliation_effect_summary.csv")
    safe_to_csv(child_effect, OUT_DIR / "child_top_down_effect_summary.csv")

    print("Parent-level reconciliation effect")
    print(parent_effect.to_string(index=False))
    print("\nChild-level top-down scaling effect")
    print(child_effect.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
