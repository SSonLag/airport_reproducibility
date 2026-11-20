from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPT_DIR = Path(__file__).resolve().parent
for path in [SRC_DIR, SCRIPT_DIR]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from data.io import save_csv
from hierarchy.summing_matrix import node_id
from analyze_parent_child_coherence import parent_summary, with_low_coherence_flags


DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "tables" / "parent_child_logit_probability_train2025_validate2026JanFeb_test2026Mar.csv"
DEFAULT_TRAFFIC_DIR = PROJECT_ROOT / "data" / "processed" / "traffic" / "eurocontrol_ecac4"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "parent_child_active_subset_coherence_train2025_validate2026JanFeb_test2026Mar"
DEFAULT_START_DATE = "2026-03-01"
DEFAULT_END_DATE = "2026-03-31"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze coherence after filtering to active child units.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Parent-child probability table.")
    parser.add_argument("--traffic-dir", default=str(DEFAULT_TRAFFIC_DIR), help="Processed ECAC-4 daily traffic directory.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output analysis directory.")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE, help="Evaluation traffic start date.")
    parser.add_argument("--end-date", default=DEFAULT_END_DATE, help="Evaluation traffic end date.")
    parser.add_argument("--min-child-total-traffic", type=float, default=1.0, help="Minimum child traffic for active subset.")
    parser.add_argument("--min-child-active-days", type=int, default=1, help="Minimum child positive-traffic days for active subset.")
    return parser.parse_args()


def period_filter(df: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    out = df.copy()
    out["FLT_DATE"] = pd.to_datetime(out["FLT_DATE"])
    return out[out["FLT_DATE"].between(pd.Timestamp(start_date), pd.Timestamp(end_date))]


def node_activity(traffic_dir: Path, start_date: str, end_date: str) -> pd.DataFrame:
    rows = []
    airport = period_filter(pd.read_csv(traffic_dir / "daily_airport_traffic_ecac4.csv"), start_date, end_date)
    country = period_filter(pd.read_csv(traffic_dir / "daily_country_traffic_ecac4.csv"), start_date, end_date)
    region = period_filter(pd.read_csv(traffic_dir / "daily_region_traffic_ecac4.csv"), start_date, end_date)
    total = period_filter(pd.read_csv(traffic_dir / "daily_ecac4_total_traffic.csv"), start_date, end_date)

    for row in airport.groupby(["APT_ICAO"], as_index=False).agg(
        traffic_total=("FLT_TOT_1", "sum"),
        active_days=("FLT_TOT_1", lambda x: int((x > 0).sum())),
    ).itertuples(index=False):
        rows.append({"node_id": node_id("airport", row.APT_ICAO), "traffic_total": row.traffic_total, "active_days": row.active_days})

    for row in country.groupby(["country_standard"], as_index=False).agg(
        traffic_total=("FLT_TOT_1", "sum"),
        active_days=("FLT_TOT_1", lambda x: int((x > 0).sum())),
    ).itertuples(index=False):
        rows.append({"node_id": node_id("country", row.country_standard), "traffic_total": row.traffic_total, "active_days": row.active_days})

    for row in region.groupby(["ecac4_region"], as_index=False).agg(
        traffic_total=("FLT_TOT_1", "sum"),
        active_days=("FLT_TOT_1", lambda x: int((x > 0).sum())),
    ).itertuples(index=False):
        rows.append({"node_id": node_id("ecac4_region", row.ecac4_region), "traffic_total": row.traffic_total, "active_days": row.active_days})

    rows.append(
        {
            "node_id": "ECAC4_MAINLAND",
            "traffic_total": total["FLT_TOT_1"].sum(),
            "active_days": int((total["FLT_TOT_1"] > 0).sum()),
        }
    )
    return pd.DataFrame(rows)


def enrich_activity(df: pd.DataFrame, activity: pd.DataFrame) -> pd.DataFrame:
    parent = activity.rename(
        columns={
            "node_id": "parent_node_id",
            "traffic_total": "parent_total_traffic",
            "active_days": "parent_active_days",
        }
    )
    child = activity.rename(
        columns={
            "node_id": "child_node_id",
            "traffic_total": "child_total_traffic",
            "active_days": "child_active_days",
        }
    )
    out = df.merge(parent, on="parent_node_id", how="left").merge(child, on="child_node_id", how="left")
    for col in ["parent_total_traffic", "child_total_traffic", "parent_active_days", "child_active_days"]:
        out[col] = out[col].fillna(0)
    out["child_share"] = out["child_total_traffic"] / out["parent_total_traffic"].where(out["parent_total_traffic"].ne(0))
    out["child_share"] = out["child_share"].fillna(0.0)
    return out


def compare_full_active(full: pd.DataFrame, active: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for level in sorted(full["hierarchy_level"].unique()):
        full_level = full[full["hierarchy_level"].eq(level)]
        active_level = active[active["hierarchy_level"].eq(level)]
        rows.append(
            {
                "hierarchy_level": level,
                "full_rows": len(full_level),
                "active_rows": len(active_level),
                "removed_inactive_rows": len(full_level) - len(active_level),
                "full_mean_coherence_score": full_level["coherence_score"].mean(),
                "active_mean_coherence_score": active_level["coherence_score"].mean(),
                "full_median_coherence_score": full_level["coherence_score"].median(),
                "active_median_coherence_score": active_level["coherence_score"].median(),
                "full_min_coherence_score": full_level["coherence_score"].min(),
                "active_min_coherence_score": active_level["coherence_score"].min(),
                "full_low_coherence_count": int(full_level["low_coherence_either_rule"].sum()),
                "active_low_coherence_count": int(active_level["low_coherence_either_rule"].sum()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.input)
    full = enrich_activity(with_low_coherence_flags(raw), node_activity(Path(args.traffic_dir), args.start_date, args.end_date))
    full["active_subset_flag"] = (
        full["child_total_traffic"].ge(args.min_child_total_traffic)
        & full["child_active_days"].ge(args.min_child_active_days)
    )
    active = with_low_coherence_flags(full[full["active_subset_flag"]].drop(columns=[
        "bottom10_level_threshold",
        "low_coherence_fixed_0_5",
        "low_coherence_bottom10_within_level",
        "low_coherence_either_rule",
        "level",
        "parent_unit",
    ]))

    save_csv(full.sort_values(["hierarchy_level", "coherence_score"]), out_dir / "full_with_active_flags.csv")
    save_csv(active.sort_values(["hierarchy_level", "coherence_score"]), out_dir / "active_subset_parent_child_coherence.csv")
    save_csv(compare_full_active(full, active), out_dir / "full_vs_active_subset_summary.csv")
    save_csv(parent_summary(active), out_dir / "active_subset_parent_level_coherence_summary.csv")
    save_csv(active[active["hierarchy_level"].eq("Europe -> Region")].sort_values("coherence_score"), out_dir / "active_low_coherence_europe_region.csv")
    save_csv(active[active["hierarchy_level"].eq("Region -> State")].sort_values("coherence_score").head(15), out_dir / "active_low_coherence_region_state_top15.csv")
    save_csv(active[active["hierarchy_level"].eq("State -> Airport")].sort_values("coherence_score").head(30), out_dir / "active_low_coherence_state_airport_top30.csv")
    save_csv(
        active.sort_values(["coherence_score", "child_total_traffic"], ascending=[True, False]).head(50),
        out_dir / "active_priority_incoherence_units.csv",
    )
    save_csv(
        full[~full["active_subset_flag"]].sort_values(["hierarchy_level", "parent_name", "child_name"]),
        out_dir / "removed_inactive_units.csv",
    )

    print(f"Saved active subset coherence analysis: {out_dir}")
    print(compare_full_active(full, active).to_string(index=False))
    print("\nLowest active coherence rows:")
    print(
        active.sort_values("coherence_score")
        .head(12)[
            [
                "hierarchy_level",
                "parent_name",
                "child_name",
                "coherence_score",
                "p_failure",
                "child_total_traffic",
                "child_active_days",
                "model_type",
            ]
        ]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
