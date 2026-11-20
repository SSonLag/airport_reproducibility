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
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "all_hierarchy_lstm_gap_reconciliation_analysis"
DATE_COL = "FLT_DATE"
EPS = 1e-9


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


def parent_child_gap_frame(nodes: pd.DataFrame, edges: pd.DataFrame, forecast_col: str, label: str) -> pd.DataFrame:
    parent = nodes[[DATE_COL, "node_id", "node_name", "level", "actual", forecast_col]].rename(
        columns={
            "node_id": "parent_node_id",
            "node_name": "parent_name",
            "level": "parent_level",
            "actual": "actual_parent",
            forecast_col: "parent_forecast",
        }
    )
    child = nodes[[DATE_COL, "node_id", "actual", forecast_col]].rename(
        columns={"node_id": "child_node_id", "actual": "actual_child", forecast_col: "child_forecast"}
    )
    child_edges = child.merge(edges, on="child_node_id", how="inner")
    child_sum = (
        child_edges.groupby([DATE_COL, "parent_node_id", "parent_level", "child_level"], as_index=False)
        .agg(actual_child_sum=("actual_child", "sum"), bottom_up_child_forecast=("child_forecast", "sum"))
    )
    out = parent.merge(child_sum, on=[DATE_COL, "parent_node_id", "parent_level"], how="inner")
    out["analysis_label"] = label
    out["hierarchy_transition"] = out["parent_level"] + " -> " + out["child_level"]
    out["signed_gap"] = out["parent_forecast"] - out["bottom_up_child_forecast"]
    out["abs_gap"] = out["signed_gap"].abs()
    out["relative_abs_gap"] = out["abs_gap"] / out["parent_forecast"].abs().where(out["parent_forecast"].abs().gt(EPS))
    out["gap_sign"] = np.select(
        [out["signed_gap"].gt(EPS), out["signed_gap"].lt(-EPS)],
        ["parent_forecast_gt_child_sum", "parent_forecast_lt_child_sum"],
        default="zero",
    )
    out["parent_direct_abs_error"] = (out["parent_forecast"] - out["actual_parent"]).abs()
    out["bottom_up_child_abs_error"] = (out["bottom_up_child_forecast"] - out["actual_parent"]).abs()
    out["closer_to_actual"] = np.select(
        [
            out["parent_direct_abs_error"].lt(out["bottom_up_child_abs_error"]),
            out["bottom_up_child_abs_error"].lt(out["parent_direct_abs_error"]),
        ],
        ["direct_parent_forecast", "bottom_up_child_forecast"],
        default="tie",
    )
    return out.sort_values(["hierarchy_transition", "abs_gap", DATE_COL], ascending=[True, False, True])


def summarize_gaps(gaps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (label, transition), group in gaps.groupby(["analysis_label", "hierarchy_transition"], dropna=False):
        denom = group["parent_forecast"].abs().sum()
        sign_counts = group["gap_sign"].value_counts()
        closer_counts = group["closer_to_actual"].value_counts()
        rows.append(
            {
                "analysis_label": label,
                "hierarchy_transition": transition,
                "n": int(len(group)),
                "mean_signed_gap": float(group["signed_gap"].mean()),
                "median_signed_gap": float(group["signed_gap"].median()),
                "mean_abs_gap": float(group["abs_gap"].mean()),
                "median_abs_gap": float(group["abs_gap"].median()),
                "max_abs_gap": float(group["abs_gap"].max()),
                "gap_wape_vs_parent_forecast": np.nan if denom <= EPS else float(group["abs_gap"].sum() / denom),
                "positive_gap_share": float(sign_counts.get("parent_forecast_gt_child_sum", 0) / len(group)),
                "negative_gap_share": float(sign_counts.get("parent_forecast_lt_child_sum", 0) / len(group)),
                "direct_parent_closer_share": float(closer_counts.get("direct_parent_forecast", 0) / len(group)),
                "bottom_up_child_closer_share": float(closer_counts.get("bottom_up_child_forecast", 0) / len(group)),
                "tie_share": float(closer_counts.get("tie", 0) / len(group)),
            }
        )
    return pd.DataFrame(rows).sort_values(["analysis_label", "gap_wape_vs_parent_forecast"], ascending=[True, False])


def summarize_gap_locations(gaps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (label, transition, parent_id, parent_name), group in gaps.groupby(
        ["analysis_label", "hierarchy_transition", "parent_node_id", "parent_name"],
        dropna=False,
    ):
        denom = group["parent_forecast"].abs().sum()
        rows.append(
            {
                "analysis_label": label,
                "hierarchy_transition": transition,
                "parent_node_id": parent_id,
                "parent_name": parent_name,
                "n_dates": int(group[DATE_COL].nunique()),
                "mean_signed_gap": float(group["signed_gap"].mean()),
                "mean_abs_gap": float(group["abs_gap"].mean()),
                "max_abs_gap": float(group["abs_gap"].max()),
                "gap_wape_vs_parent_forecast": np.nan if denom <= EPS else float(group["abs_gap"].sum() / denom),
                "dominant_gap_sign": group["gap_sign"].mode().iat[0],
                "direct_parent_closer_share": float(group["closer_to_actual"].eq("direct_parent_forecast").mean()),
                "bottom_up_child_closer_share": float(group["closer_to_actual"].eq("bottom_up_child_forecast").mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["analysis_label", "gap_wape_vs_parent_forecast", "mean_abs_gap"], ascending=[True, False, False])


def reconcile_ols(nodes: pd.DataFrame, s_matrix: pd.DataFrame) -> pd.DataFrame:
    s = s_matrix.set_index("node_id")
    node_order = s.index.tolist()
    bottom_cols = s.columns.tolist()
    s_values = s.to_numpy(dtype=float)
    projection = s_values @ np.linalg.pinv(s_values)

    actual_lookup = nodes.pivot(index=DATE_COL, columns="node_id", values="actual")
    forecast_lookup = nodes.pivot(index=DATE_COL, columns="node_id", values="base_forecast")
    rows = []
    for date in forecast_lookup.index:
        base = forecast_lookup.loc[date, node_order].to_numpy(dtype=float)
        reconciled = projection @ base
        actual = actual_lookup.loc[date, node_order].to_numpy(dtype=float)
        for node, value, actual_value, base_value in zip(node_order, reconciled, actual, base):
            rows.append(
                {
                    DATE_COL: date,
                    "node_id": node,
                    "actual": actual_value,
                    "base_forecast": base_value,
                    "reconciled_forecast": value,
                }
            )
    meta = nodes.drop_duplicates("node_id")[
        ["node_id", "node_name", "level", "ecac4_region", "country_standard", "APT_ICAO", "APT_NAME"]
    ]
    return pd.DataFrame(rows).merge(meta, on="node_id", how="left").sort_values([DATE_COL, "level", "node_id"])


def accuracy_summary(nodes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for level, group in nodes.groupby("level", dropna=False):
        for method, col in [("base_unreconciled", "base_forecast"), ("ols_reconciled", "reconciled_forecast")]:
            row = {"level": level, "method": method, "n": int(len(group))}
            row.update(metrics(group["actual"], group[col]))
            rows.append(row)
    for method, col in [("base_unreconciled", "base_forecast"), ("ols_reconciled", "reconciled_forecast")]:
        row = {"level": "all_nodes", "method": method, "n": int(len(nodes))}
        row.update(metrics(nodes["actual"], nodes[col]))
        rows.append(row)
    out = pd.DataFrame(rows)
    base = out.loc[out["method"].eq("base_unreconciled"), ["level", "MAE", "RMSE", "WAPE"]].rename(
        columns={"MAE": "base_MAE", "RMSE": "base_RMSE", "WAPE": "base_WAPE"}
    )
    rec = out.loc[out["method"].eq("ols_reconciled"), ["level", "MAE", "RMSE", "WAPE"]].rename(
        columns={"MAE": "reconciled_MAE", "RMSE": "reconciled_RMSE", "WAPE": "reconciled_WAPE"}
    )
    comparison = base.merge(rec, on="level", how="inner")
    comparison["delta_MAE_reconciled_minus_base"] = comparison["reconciled_MAE"] - comparison["base_MAE"]
    comparison["delta_WAPE_reconciled_minus_base"] = comparison["reconciled_WAPE"] - comparison["base_WAPE"]
    return comparison.sort_values("level")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze LSTM hierarchical forecast gaps and OLS reconciliation effects.")
    parser.add_argument("--forecast-root", type=Path, default=FORECAST_ROOT)
    parser.add_argument("--traffic-dir", type=Path, default=TRAFFIC_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    nodes = load_base_node_forecasts(args.forecast_root)
    edges = pd.read_csv(args.traffic_dir / "hierarchy_edges_ecac4.csv")
    s_matrix = pd.read_csv(args.traffic_dir / "summing_matrix_S_ecac4.csv")

    base_gaps = parent_child_gap_frame(nodes, edges, "base_forecast", "base_unreconciled")
    reconciled_nodes = reconcile_ols(nodes, s_matrix)
    reconciled_gaps = parent_child_gap_frame(reconciled_nodes, edges, "reconciled_forecast", "ols_reconciled")
    all_gaps = pd.concat([base_gaps, reconciled_gaps], ignore_index=True)

    safe_to_csv(nodes, args.output_dir / "base_node_forecasts.csv")
    safe_to_csv(reconciled_nodes, args.output_dir / "ols_reconciled_node_forecasts.csv")
    safe_to_csv(all_gaps, args.output_dir / "parent_child_gap_by_date.csv")
    safe_to_csv(summarize_gaps(all_gaps), args.output_dir / "parent_child_gap_summary.csv")
    safe_to_csv(summarize_gap_locations(all_gaps), args.output_dir / "parent_child_gap_locations.csv")
    safe_to_csv(
        summarize_gap_locations(base_gaps).head(40),
        args.output_dir / "largest_base_gap_locations_top40.csv",
    )
    safe_to_csv(accuracy_summary(reconciled_nodes), args.output_dir / "accuracy_base_vs_reconciled_by_level.csv")

    print("Gap summary:")
    print(pd.read_csv(args.output_dir / "parent_child_gap_summary.csv").to_string(index=False))
    print("\nAccuracy base vs reconciled:")
    print(pd.read_csv(args.output_dir / "accuracy_base_vs_reconciled_by_level.csv").to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
