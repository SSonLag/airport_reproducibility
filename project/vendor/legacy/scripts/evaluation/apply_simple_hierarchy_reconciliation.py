from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hierarchy.summing_matrix import node_id


FORECAST_ROOT = PROJECT_ROOT / "outputs" / "forecasting" / "all_hierarchy_lstm_forecasts"
TRAFFIC_DIR = PROJECT_ROOT / "data" / "processed" / "traffic" / "eurocontrol_ecac4"
OUTPUT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables" / "simple_hierarchy_reconciliation"
OUTPUT_FORECAST_DIR = PROJECT_ROOT / "outputs" / "forecasting" / "simple_hierarchy_reconciliation"
DATE_COL = "FLT_DATE"
EPS = 1e-9


LEVEL_ORDER = ["ecac4_total", "ecac4_region", "country", "airport"]
METHODS = ["base_unreconciled", "bottom_up", "top_down", "middle_out_region", "middle_out_country"]


def safe_to_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)


def metrics(actual: pd.Series | np.ndarray, forecast: pd.Series | np.ndarray) -> dict[str, float]:
    actual_arr = np.asarray(actual, dtype=float)
    forecast_arr = np.asarray(forecast, dtype=float)
    err = forecast_arr - actual_arr
    denom = float(np.sum(np.abs(actual_arr)))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "WAPE": np.nan if denom <= EPS else float(np.sum(np.abs(err)) / denom),
    }


def load_base_node_forecasts(forecast_root: Path) -> pd.DataFrame:
    rows = []
    total = pd.read_csv(forecast_root / "total_lstm_forecasts_test.csv", parse_dates=[DATE_COL])
    for row in total.itertuples(index=False):
        rows.append(
            {
                DATE_COL: row.FLT_DATE,
                "node_id": "ECAC4_MAINLAND",
                "node_name": "ECAC-4 Mainland",
                "level": "ecac4_total",
                "actual": row.actual_total_traffic,
                "base_forecast": row.forecast_total_traffic,
            }
        )

    region = pd.read_csv(forecast_root / "region_lstm_forecasts_test.csv", parse_dates=[DATE_COL])
    for row in region.itertuples(index=False):
        rows.append(
            {
                DATE_COL: row.FLT_DATE,
                "node_id": node_id("ecac4_region", row.ecac4_region),
                "node_name": row.ecac4_region,
                "level": "ecac4_region",
                "ecac4_region": row.ecac4_region,
                "actual": row.actual_region_traffic,
                "base_forecast": row.forecast_region_traffic,
            }
        )

    country = pd.read_csv(forecast_root / "country_lstm_forecasts_test.csv", parse_dates=[DATE_COL])
    for row in country.itertuples(index=False):
        rows.append(
            {
                DATE_COL: row.FLT_DATE,
                "node_id": node_id("country", row.country_standard),
                "node_name": row.country_standard,
                "level": "country",
                "ecac4_region": row.ecac4_region,
                "country_standard": row.country_standard,
                "actual": row.actual_country_traffic,
                "base_forecast": row.forecast_country_traffic,
            }
        )

    airport = pd.read_csv(forecast_root / "airport_lstm_forecasts_test.csv", parse_dates=[DATE_COL])
    for row in airport.itertuples(index=False):
        rows.append(
            {
                DATE_COL: row.FLT_DATE,
                "node_id": node_id("airport", row.APT_ICAO),
                "node_name": f"{row.APT_ICAO} {row.APT_NAME}",
                "level": "airport",
                "ecac4_region": row.ecac4_region,
                "country_standard": row.country_standard,
                "APT_ICAO": row.APT_ICAO,
                "APT_NAME": row.APT_NAME,
                "actual": row.actual_airport_traffic,
                "base_forecast": row.forecast_airport_traffic,
            }
        )
    return pd.DataFrame(rows).sort_values([DATE_COL, "level", "node_id"]).reset_index(drop=True)


def children_by_parent(edges: pd.DataFrame) -> dict[str, list[str]]:
    return edges.groupby("parent_node_id")["child_node_id"].apply(list).to_dict()


def parent_by_child(edges: pd.DataFrame) -> dict[str, str]:
    return dict(zip(edges["child_node_id"], edges["parent_node_id"]))


def normalize_child_weights(base: pd.Series) -> pd.Series:
    nonnegative = base.astype(float).clip(lower=0.0)
    total = float(nonnegative.sum())
    if total > EPS:
        return nonnegative / total
    if len(nonnegative) == 0:
        return nonnegative
    return pd.Series(np.full(len(nonnegative), 1.0 / len(nonnegative)), index=nonnegative.index)


def top_down_from_anchors(
    date_frame: pd.DataFrame,
    edges: pd.DataFrame,
    anchors: dict[str, float],
) -> pd.Series:
    children = children_by_parent(edges)
    forecast = pd.Series(np.nan, index=date_frame["node_id"], dtype=float)
    base = date_frame.set_index("node_id")["base_forecast"].astype(float)
    for node, value in anchors.items():
        forecast.loc[node] = float(value)

    frontier = list(anchors)
    while frontier:
        parent = frontier.pop(0)
        child_ids = children.get(parent, [])
        if not child_ids:
            continue
        weights = normalize_child_weights(base.reindex(child_ids).fillna(0.0))
        forecast.loc[child_ids] = float(forecast.loc[parent]) * weights
        frontier.extend(child_ids)
    return forecast


def bottom_up_from_leaf_forecasts(date_frame: pd.DataFrame, edges: pd.DataFrame, leaf_forecasts: pd.Series) -> pd.Series:
    children = children_by_parent(edges)
    forecast = pd.Series(np.nan, index=date_frame["node_id"], dtype=float)
    forecast.loc[leaf_forecasts.index] = leaf_forecasts.astype(float)
    for level in ["country", "ecac4_region", "ecac4_total"]:
        for node in date_frame.loc[date_frame["level"].eq(level), "node_id"]:
            child_ids = children.get(node, [])
            forecast.loc[node] = float(forecast.reindex(child_ids).fillna(0.0).sum())
    return forecast


def reconcile_date(date_frame: pd.DataFrame, edges: pd.DataFrame, method: str) -> pd.DataFrame:
    date_frame = date_frame.copy()
    indexed = date_frame.set_index("node_id")
    if method == "base_unreconciled":
        forecast = indexed["base_forecast"].astype(float)
    elif method == "bottom_up":
        airport_forecasts = indexed.loc[indexed["level"].eq("airport"), "base_forecast"]
        forecast = bottom_up_from_leaf_forecasts(date_frame, edges, airport_forecasts)
    elif method == "top_down":
        total_value = float(indexed.loc["ECAC4_MAINLAND", "base_forecast"])
        forecast = top_down_from_anchors(date_frame, edges, {"ECAC4_MAINLAND": total_value})
    elif method == "middle_out_region":
        region_anchors = indexed.loc[indexed["level"].eq("ecac4_region"), "base_forecast"].astype(float).to_dict()
        forecast = top_down_from_anchors(date_frame, edges, region_anchors)
        forecast.loc["ECAC4_MAINLAND"] = float(sum(region_anchors.values()))
    elif method == "middle_out_country":
        country_anchors = indexed.loc[indexed["level"].eq("country"), "base_forecast"].astype(float).to_dict()
        forecast = top_down_from_anchors(date_frame, edges, country_anchors)
        forecast = bottom_up_from_leaf_forecasts(
            date_frame,
            edges,
            forecast.reindex(indexed.loc[indexed["level"].eq("airport")].index).dropna(),
        )
    else:
        raise ValueError(f"Unknown reconciliation method: {method}")

    out = date_frame.copy()
    out["method"] = method
    out["reconciled_forecast"] = out["node_id"].map(forecast)
    return out


def apply_methods(nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for method in METHODS:
        for _, date_frame in nodes.groupby(DATE_COL, sort=True):
            frames.append(reconcile_date(date_frame, edges, method))
    return pd.concat(frames, ignore_index=True).sort_values(["method", DATE_COL, "level", "node_id"])


def parent_child_gaps(method_nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    parent = method_nodes[[DATE_COL, "method", "node_id", "node_name", "level", "actual", "reconciled_forecast"]].rename(
        columns={
            "node_id": "parent_node_id",
            "node_name": "parent_name",
            "level": "parent_level",
            "actual": "actual_parent",
            "reconciled_forecast": "parent_forecast",
        }
    )
    child = method_nodes[[DATE_COL, "method", "node_id", "actual", "reconciled_forecast"]].rename(
        columns={"node_id": "child_node_id", "actual": "actual_child", "reconciled_forecast": "child_forecast"}
    )
    child_edges = child.merge(edges, on="child_node_id", how="inner")
    child_sum = (
        child_edges.groupby([DATE_COL, "method", "parent_node_id", "parent_level", "child_level"], as_index=False)
        .agg(actual_child_sum=("actual_child", "sum"), bottom_up_child_forecast=("child_forecast", "sum"))
    )
    out = parent.merge(child_sum, on=[DATE_COL, "method", "parent_node_id", "parent_level"], how="inner")
    out["hierarchy_transition"] = out["parent_level"] + " -> " + out["child_level"]
    out["signed_gap"] = out["parent_forecast"] - out["bottom_up_child_forecast"]
    out["abs_gap"] = out["signed_gap"].abs()
    out["relative_abs_gap"] = out["abs_gap"] / out["parent_forecast"].abs().where(out["parent_forecast"].abs().gt(EPS))
    out["gap_sign"] = np.select(
        [out["signed_gap"].gt(EPS), out["signed_gap"].lt(-EPS)],
        ["parent_forecast_gt_child_sum", "parent_forecast_lt_child_sum"],
        default="zero",
    )
    out["parent_abs_error"] = (out["parent_forecast"] - out["actual_parent"]).abs()
    out["child_bottom_up_abs_error"] = (out["bottom_up_child_forecast"] - out["actual_parent"]).abs()
    return out.sort_values(["method", "hierarchy_transition", "abs_gap"], ascending=[True, True, False])


def gap_summary(gaps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, transition), group in gaps.groupby(["method", "hierarchy_transition"], dropna=False):
        denom = group["parent_forecast"].abs().sum()
        sign_counts = group["gap_sign"].value_counts()
        rows.append(
            {
                "method": method,
                "hierarchy_transition": transition,
                "n": int(len(group)),
                "mean_signed_gap": float(group["signed_gap"].mean()),
                "mean_abs_gap": float(group["abs_gap"].mean()),
                "max_abs_gap": float(group["abs_gap"].max()),
                "gap_wape_vs_parent_forecast": np.nan if denom <= EPS else float(group["abs_gap"].sum() / denom),
                "positive_gap_share": float(sign_counts.get("parent_forecast_gt_child_sum", 0) / len(group)),
                "negative_gap_share": float(sign_counts.get("parent_forecast_lt_child_sum", 0) / len(group)),
                "zero_gap_share": float(sign_counts.get("zero", 0) / len(group)),
            }
        )
    return pd.DataFrame(rows).sort_values(["method", "hierarchy_transition"])


def accuracy_summary(method_nodes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, level), group in method_nodes.groupby(["method", "level"], dropna=False):
        row = {"method": method, "level": level, "n": int(len(group))}
        row.update(metrics(group["actual"], group["reconciled_forecast"]))
        rows.append(row)
    for method, group in method_nodes.groupby("method", dropna=False):
        row = {"method": method, "level": "all_nodes", "n": int(len(group))}
        row.update(metrics(group["actual"], group["reconciled_forecast"]))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["level", "WAPE", "method"])


def method_comparison(accuracy: pd.DataFrame) -> pd.DataFrame:
    base = accuracy.loc[accuracy["method"].eq("base_unreconciled"), ["level", "WAPE", "MAE", "RMSE"]].rename(
        columns={"WAPE": "base_WAPE", "MAE": "base_MAE", "RMSE": "base_RMSE"}
    )
    out = accuracy.merge(base, on="level", how="left")
    out["delta_WAPE_vs_base"] = out["WAPE"] - out["base_WAPE"]
    out["delta_MAE_vs_base"] = out["MAE"] - out["base_MAE"]
    return out.sort_values(["level", "WAPE", "method"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply simple top-down, bottom-up, and middle-out reconciliations.")
    parser.add_argument("--forecast-root", type=Path, default=FORECAST_ROOT)
    parser.add_argument("--traffic-dir", type=Path, default=TRAFFIC_DIR)
    parser.add_argument("--output-table-dir", type=Path, default=OUTPUT_TABLE_DIR)
    parser.add_argument("--output-forecast-dir", type=Path, default=OUTPUT_FORECAST_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    nodes = load_base_node_forecasts(args.forecast_root)
    edges = pd.read_csv(args.traffic_dir / "hierarchy_edges_ecac4.csv")

    reconciled = apply_methods(nodes, edges)
    gaps = parent_child_gaps(reconciled, edges)
    gaps_summary = gap_summary(gaps)
    accuracy = accuracy_summary(reconciled)
    comparison = method_comparison(accuracy)

    safe_to_csv(reconciled, args.output_forecast_dir / "simple_reconciled_node_forecasts.csv")
    for method, group in reconciled.groupby("method"):
        safe_to_csv(group, args.output_forecast_dir / f"{method}_node_forecasts.csv")
    safe_to_csv(gaps, args.output_table_dir / "simple_reconciliation_parent_child_gaps_by_date.csv")
    safe_to_csv(gaps_summary, args.output_table_dir / "simple_reconciliation_gap_summary.csv")
    safe_to_csv(accuracy, args.output_table_dir / "simple_reconciliation_accuracy_by_level.csv")
    safe_to_csv(comparison, args.output_table_dir / "simple_reconciliation_accuracy_comparison_vs_base.csv")

    print("Gap summary:")
    print(gaps_summary.to_string(index=False))
    print("\nAccuracy comparison vs base:")
    print(comparison.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
