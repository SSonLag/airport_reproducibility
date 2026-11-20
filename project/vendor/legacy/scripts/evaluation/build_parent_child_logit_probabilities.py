from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.io import load_nm_only_dataset, save_csv
from hierarchy.aggregate import make_daily_aggregates
from hierarchy.build_ecac4 import airport_hierarchy, spatial_hierarchy_mapping
from hierarchy.ecac4_mapping import attach_ecac4_mapping, prefix_mapping
from hierarchy.summing_matrix import hierarchy_files, node_id
from hierarchy.validate import validate_input_panel


DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "airport_traffic_nm_only.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "tables" / "parent_child_logit_probability_2026Q1.csv"
DEFAULT_MAPPING_OUTPUT = PROJECT_ROOT / "outputs" / "tables" / "spatial_hierarchy_mapping.csv"
DATE_COL = "FLT_DATE"
VALUE_COL = "FLT_TOT_1"
TARGET_DEFINITION = (
    "allocation_failure=1 when child traffic is positive while parent traffic is zero, "
    "child traffic exceeds parent traffic, or parent traffic is positive while child traffic is zero"
)
LEVEL_LABELS = {
    ("ecac4_total", "ecac4_region"): "Europe -> Region",
    ("ecac4_region", "country"): "Region -> State",
    ("country", "airport"): "State -> Airport",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build parent-child logistic failure probabilities.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Canonical NM-only airport traffic CSV.")
    parser.add_argument("--start-date", default="2026-01-01", help="Inclusive start date.")
    parser.add_argument("--end-date", default="2026-03-31", help="Inclusive end date.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output parent-child probability CSV.")
    parser.add_argument(
        "--mapping-output",
        default=str(DEFAULT_MAPPING_OUTPUT),
        help="Output spatial hierarchy mapping CSV.",
    )
    return parser.parse_args()


def complete_airport_panel(mapped: pd.DataFrame, hierarchy: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    dates = pd.date_range(start_date, end_date, freq="D")
    airports = hierarchy.loc[
        hierarchy["include_in_ecac4"],
        ["APT_ICAO", "APT_NAME", "country_standard", "ecac4_region"],
    ].drop_duplicates()
    observed = (
        mapped.loc[
            mapped["include_in_ecac4"] & mapped[DATE_COL].between(pd.Timestamp(start_date), pd.Timestamp(end_date)),
            [DATE_COL, "APT_ICAO", VALUE_COL],
        ]
        .groupby([DATE_COL, "APT_ICAO"], as_index=False)[VALUE_COL]
        .sum()
    )
    grid = pd.MultiIndex.from_product([dates, airports["APT_ICAO"]], names=[DATE_COL, "APT_ICAO"]).to_frame(index=False)
    return (
        grid.merge(airports, on="APT_ICAO", how="left")
        .merge(observed, on=[DATE_COL, "APT_ICAO"], how="left")
        .assign(include_in_ecac4=True, **{VALUE_COL: lambda x: x[VALUE_COL].fillna(0.0)})
        .sort_values([DATE_COL, "ecac4_region", "country_standard", "APT_ICAO"])
        .reset_index(drop=True)
    )


def relationship_edges(hierarchy: pd.DataFrame) -> pd.DataFrame:
    edges = hierarchy_files(hierarchy)["hierarchy_edges_ecac4"].copy()
    keep = (
        edges["parent_level"].eq("ecac4_total")
        | edges["parent_level"].eq("ecac4_region")
        | edges["parent_level"].eq("country")
    )
    return edges.loc[keep].reset_index(drop=True)


def series_by_node(aggs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    series: dict[str, pd.DataFrame] = {
        "ECAC4_MAINLAND": aggs["daily_ecac4_total_traffic"][[DATE_COL, VALUE_COL]].copy()
    }
    for row in aggs["daily_region_traffic_ecac4"].itertuples(index=False):
        key = node_id("ecac4_region", getattr(row, "ecac4_region"))
        series.setdefault(key, []).append((getattr(row, DATE_COL), getattr(row, VALUE_COL)))
    for row in aggs["daily_country_traffic_ecac4"].itertuples(index=False):
        key = node_id("country", getattr(row, "country_standard"))
        series.setdefault(key, []).append((getattr(row, DATE_COL), getattr(row, VALUE_COL)))
    for row in aggs["daily_airport_traffic_ecac4"].itertuples(index=False):
        key = node_id("airport", getattr(row, "APT_ICAO"))
        series.setdefault(key, []).append((getattr(row, DATE_COL), getattr(row, VALUE_COL)))

    out: dict[str, pd.DataFrame] = {}
    for key, value in series.items():
        if isinstance(value, pd.DataFrame):
            out[key] = value
        else:
            out[key] = pd.DataFrame(value, columns=[DATE_COL, VALUE_COL])
    return out


def node_metadata(hierarchy: pd.DataFrame) -> pd.DataFrame:
    files = hierarchy_files(hierarchy)
    nodes = files["hierarchy_nodes_ecac4"].copy()
    nodes["REGION_CODE"] = nodes["ecac4_region"].map(
        hierarchy.drop_duplicates("ecac4_region").set_index("ecac4_region")["REGION_CODE"].to_dict()
    )
    nodes["REGION_NAME"] = nodes["ecac4_region"].map(
        hierarchy.drop_duplicates("ecac4_region").set_index("ecac4_region")["REGION_NAME"].to_dict()
    )
    return nodes


def aligned_edge_frame(parent: pd.DataFrame, child: pd.DataFrame) -> pd.DataFrame:
    out = parent.rename(columns={VALUE_COL: "parent_traffic"}).merge(
        child.rename(columns={VALUE_COL: "child_traffic"}),
        on=DATE_COL,
        how="inner",
    )
    out = out.sort_values(DATE_COL).reset_index(drop=True)
    out["day_index"] = np.arange(len(out), dtype=float)
    out["day_of_week"] = pd.to_datetime(out[DATE_COL]).dt.dayofweek.astype(float)
    out["parent_traffic_lag1"] = out["parent_traffic"].shift(1)
    out["child_traffic_lag1"] = out["child_traffic"].shift(1)
    out["child_share"] = np.where(out["parent_traffic"] > 0, out["child_traffic"] / out["parent_traffic"], 0.0)
    out["child_share_lag1"] = out["child_share"].shift(1)
    for col in ["parent_traffic_lag1", "child_traffic_lag1", "child_share_lag1"]:
        out[col] = out[col].fillna(out[col].median()).fillna(0.0)
    out["allocation_failure"] = (
        ((out["parent_traffic"] <= 0) & (out["child_traffic"] > 0))
        | (out["child_traffic"] > out["parent_traffic"])
        | ((out["parent_traffic"] > 0) & (out["child_traffic"] <= 0))
    ).astype(int)
    return out


def fit_probability(frame: pd.DataFrame) -> tuple[float, str]:
    y = frame["allocation_failure"].to_numpy(dtype=int)
    empirical = (float(y.sum()) + 0.5) / (len(y) + 1.0)
    if len(y) < 10 or pd.Series(y).nunique() < 2 or pd.Series(y).value_counts().min() < 2:
        return empirical, "smoothed_empirical_rate"
    features = frame[
        [
            "day_index",
            "day_of_week",
            "parent_traffic",
            "parent_traffic_lag1",
            "child_traffic_lag1",
            "child_share_lag1",
        ]
    ]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, solver="lbfgs"))
    model.fit(features, y)
    return float(model.predict_proba(features)[:, 1].mean()), "logistic_regression"


def parent_child_probability_table(edges: pd.DataFrame, nodes: pd.DataFrame, series: dict[str, pd.DataFrame]) -> pd.DataFrame:
    node_lookup = nodes.set_index("node_id").to_dict("index")
    child_counts = edges.groupby("parent_node_id")["child_node_id"].nunique().to_dict()
    rows = []
    for edge in edges.itertuples(index=False):
        parent_node_id = getattr(edge, "parent_node_id")
        child_node_id = getattr(edge, "child_node_id")
        frame = aligned_edge_frame(series[parent_node_id], series[child_node_id])
        p_failure, model_type = fit_probability(frame)
        parent_meta = node_lookup[parent_node_id]
        child_meta = node_lookup[child_node_id]
        parent_level = getattr(edge, "parent_level")
        child_level = getattr(edge, "child_level")
        rows.append(
            {
                "hierarchy_level": LEVEL_LABELS[(parent_level, child_level)],
                "parent_node_id": parent_node_id,
                "parent_name": parent_meta["node_name"],
                "parent_level": parent_level,
                "child_node_id": child_node_id,
                "child_name": child_meta["node_name"],
                "child_level": child_level,
                "parent_child_count": int(child_counts[parent_node_id]),
                "is_one_to_one_parent_child": child_counts[parent_node_id] == 1,
                "n_dates": len(frame),
                "start_date": frame[DATE_COL].min(),
                "end_date": frame[DATE_COL].max(),
                "allocation_failure_days": int(frame["allocation_failure"].sum()),
                "allocation_failure_rate": float(frame["allocation_failure"].mean()),
                "p_failure": min(max(p_failure, 0.0), 1.0),
                "coherence_score": 1.0 - min(max(p_failure, 0.0), 1.0),
                "model_type": model_type,
                "target_definition": TARGET_DEFINITION,
            }
        )
    return pd.DataFrame(rows).sort_values(["parent_level", "parent_name", "child_name"]).reset_index(drop=True)


def main() -> None:
    args = parse_args()
    df = load_nm_only_dataset(Path(args.input))
    validate_input_panel(df)
    mapped = attach_ecac4_mapping(df, prefix_mapping())
    hierarchy = airport_hierarchy(mapped)
    mapping = spatial_hierarchy_mapping(hierarchy)
    save_csv(mapping, Path(args.mapping_output))

    airport_panel = complete_airport_panel(mapped, hierarchy, args.start_date, args.end_date)
    aggs = make_daily_aggregates(airport_panel)
    edges = relationship_edges(hierarchy)
    nodes = node_metadata(hierarchy)
    table = parent_child_probability_table(edges, nodes, series_by_node(aggs))
    save_csv(table, Path(args.output))
    print(f"Saved spatial hierarchy mapping: {Path(args.mapping_output)}")
    print(f"Saved parent-child logit probabilities: {Path(args.output)}")
    print(table.groupby("hierarchy_level").size().to_string())


if __name__ == "__main__":
    main()
