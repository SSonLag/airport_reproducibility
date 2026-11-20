from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.io import save_csv
from hierarchy.summing_matrix import node_id


DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "tables" / "parent_child_logit_probability_2026Q1.csv"
DEFAULT_MAPPING = PROJECT_ROOT / "outputs" / "tables" / "spatial_hierarchy_mapping.csv"
DEFAULT_TRAFFIC_DIR = PROJECT_ROOT / "data" / "processed" / "traffic" / "eurocontrol_ecac4"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "parent_child_coherence_analysis_2026Q1"
START_DATE = "2026-01-01"
END_DATE = "2026-03-31"
LOGISTIC_MODEL_TYPE = "logistic_regression"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze low-coherence parent-child allocation probabilities.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Parent-child probability table.")
    parser.add_argument("--mapping", default=str(DEFAULT_MAPPING), help="Spatial hierarchy mapping table.")
    parser.add_argument("--traffic-dir", default=str(DEFAULT_TRAFFIC_DIR), help="Processed ECAC-4 daily traffic directory.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for analysis tables and figures.")
    parser.add_argument("--start-date", default=START_DATE, help="Inclusive traffic total start date.")
    parser.add_argument("--end-date", default=END_DATE, help="Inclusive traffic total end date.")
    return parser.parse_args()


def level_thresholds(df: pd.DataFrame) -> pd.Series:
    return df.groupby("hierarchy_level")["coherence_score"].transform(lambda x: x.quantile(0.10))


def with_low_coherence_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["level"] = out["hierarchy_level"]
    out["parent_unit"] = out["parent_name"]
    out["bottom10_level_threshold"] = level_thresholds(out)
    out["low_coherence_fixed_0_5"] = out["coherence_score"].lt(0.5)
    out["low_coherence_bottom10_within_level"] = out["coherence_score"].lt(out["bottom10_level_threshold"])
    out["low_coherence_either_rule"] = out["low_coherence_fixed_0_5"] | out["low_coherence_bottom10_within_level"]
    return out


def q1_total(frame: pd.DataFrame, start_date: str, end_date: str, group_cols: list[str]) -> pd.DataFrame:
    data = frame.copy()
    data["FLT_DATE"] = pd.to_datetime(data["FLT_DATE"])
    data = data[data["FLT_DATE"].between(pd.Timestamp(start_date), pd.Timestamp(end_date))]
    return data.groupby(group_cols, as_index=False)["FLT_TOT_1"].sum()


def traffic_totals(traffic_dir: Path, start_date: str, end_date: str) -> pd.DataFrame:
    airport = pd.read_csv(traffic_dir / "daily_airport_traffic_ecac4.csv")
    country = pd.read_csv(traffic_dir / "daily_country_traffic_ecac4.csv")
    region = pd.read_csv(traffic_dir / "daily_region_traffic_ecac4.csv")
    total = pd.read_csv(traffic_dir / "daily_ecac4_total_traffic.csv")

    rows = []
    airport_total = q1_total(airport, start_date, end_date, ["APT_ICAO", "APT_NAME"])
    for row in airport_total.itertuples(index=False):
        rows.append(
            {
                "node_id": node_id("airport", row.APT_ICAO),
                "traffic_total_2026Q1": row.FLT_TOT_1,
            }
        )

    country_total = q1_total(country, start_date, end_date, ["country_standard"])
    for row in country_total.itertuples(index=False):
        rows.append(
            {
                "node_id": node_id("country", row.country_standard),
                "traffic_total_2026Q1": row.FLT_TOT_1,
            }
        )

    region_total = q1_total(region, start_date, end_date, ["ecac4_region"])
    for row in region_total.itertuples(index=False):
        rows.append(
            {
                "node_id": node_id("ecac4_region", row.ecac4_region),
                "traffic_total_2026Q1": row.FLT_TOT_1,
            }
        )

    total["FLT_DATE"] = pd.to_datetime(total["FLT_DATE"])
    total_sum = total[total["FLT_DATE"].between(pd.Timestamp(start_date), pd.Timestamp(end_date))]["FLT_TOT_1"].sum()
    rows.append({"node_id": "ECAC4_MAINLAND", "traffic_total_2026Q1": total_sum})
    return pd.DataFrame(rows)


def add_traffic(df: pd.DataFrame, totals: pd.DataFrame) -> pd.DataFrame:
    parent_totals = totals.rename(columns={"node_id": "parent_node_id", "traffic_total_2026Q1": "parent_total_traffic"})
    child_totals = totals.rename(columns={"node_id": "child_node_id", "traffic_total_2026Q1": "child_total_traffic"})
    out = df.merge(parent_totals, on="parent_node_id", how="left").merge(child_totals, on="child_node_id", how="left")
    out["parent_total_traffic"] = out["parent_total_traffic"].fillna(0.0)
    out["child_total_traffic"] = out["child_total_traffic"].fillna(0.0)
    out["child_share"] = out["child_total_traffic"] / out["parent_total_traffic"].where(out["parent_total_traffic"].ne(0))
    out["child_share"] = out["child_share"].fillna(0.0)
    return out


def parent_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["level", "parent_unit"], as_index=False)
        .agg(
            n_children=("child_node_id", "nunique"),
            mean_coherence_score=("coherence_score", "mean"),
            median_coherence_score=("coherence_score", "median"),
            min_coherence_score=("coherence_score", "min"),
            max_p_failure=("p_failure", "max"),
            low_coherence_count_fixed_0_5=("low_coherence_fixed_0_5", "sum"),
            low_coherence_count_bottom10=("low_coherence_bottom10_within_level", "sum"),
            low_coherence_count_either=("low_coherence_either_rule", "sum"),
        )
        .sort_values(["level", "mean_coherence_score", "min_coherence_score", "parent_unit"])
    )
    summary["low_coherence_ratio_fixed_0_5"] = summary["low_coherence_count_fixed_0_5"] / summary["n_children"]
    summary["low_coherence_ratio_bottom10"] = summary["low_coherence_count_bottom10"] / summary["n_children"]
    summary["low_coherence_ratio_either"] = summary["low_coherence_count_either"] / summary["n_children"]
    summary["low_coherence_count"] = summary["low_coherence_count_either"]
    summary["low_coherence_ratio"] = summary["low_coherence_ratio_either"]
    return summary


def manual_mapping_diagnostics(df: pd.DataFrame, mapping_path: Path) -> pd.DataFrame:
    mapping = pd.read_csv(mapping_path)
    manual = mapping[mapping["manual_mapping_flag"].astype(str).str.lower().eq("true")].copy()
    manual_airports = {node_id("airport", value) for value in manual["APT_ICAO"].dropna().unique()}
    manual_states = {node_id("country", value) for value in manual["STATE_NAME_STANDARD"].dropna().unique()}
    manual_names = set(manual["STATE_NAME_STANDARD"].dropna().unique())
    out = df[
        df["parent_node_id"].isin(manual_states | manual_airports)
        | df["child_node_id"].isin(manual_states | manual_airports)
        | df["parent_name"].isin(manual_names)
        | df["child_name"].str.contains("|".join(sorted(manual_names)), regex=True, na=False)
    ].copy()
    return out.sort_values(["coherence_score", "hierarchy_level", "parent_name", "child_name"])


def save_rankings(df: pd.DataFrame, out_dir: Path) -> None:
    save_csv(
        df[df["hierarchy_level"].eq("Europe -> Region")].sort_values("coherence_score"),
        out_dir / "low_coherence_europe_region.csv",
    )
    save_csv(
        df[df["hierarchy_level"].eq("Region -> State")].sort_values("coherence_score").head(15),
        out_dir / "low_coherence_region_state_top15.csv",
    )
    save_csv(
        df[df["hierarchy_level"].eq("State -> Airport")].sort_values("coherence_score").head(30),
        out_dir / "low_coherence_state_airport_top30.csv",
    )


def save_diagnostics(df: pd.DataFrame, mapping_path: Path, out_dir: Path) -> None:
    save_csv(parent_summary(df), out_dir / "parent_level_coherence_summary.csv")
    save_csv(
        df[df["is_one_to_one_parent_child"]].sort_values(["coherence_score", "parent_name", "child_name"]),
        out_dir / "one_to_one_relationship_diagnostics.csv",
    )
    save_csv(manual_mapping_diagnostics(df, mapping_path), out_dir / "manual_mapping_coherence_diagnostics.csv")
    save_csv(
        df[~df["model_type"].eq(LOGISTIC_MODEL_TYPE)].sort_values(["model_type", "coherence_score"]),
        out_dir / "non_logistic_model_type_diagnostics.csv",
    )
    save_csv(
        df[df["model_type"].eq(LOGISTIC_MODEL_TYPE) & df["low_coherence_either_rule"]].sort_values("coherence_score"),
        out_dir / "low_coherence_logistic_units.csv",
    )
    save_csv(
        df.sort_values(["coherence_score", "child_total_traffic"], ascending=[True, False]).head(50),
        out_dir / "priority_incoherence_units.csv",
    )


def plot_outputs(df: pd.DataFrame, summary: pd.DataFrame, out_dir: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(10, 5))
    for level, group in df.groupby("hierarchy_level"):
        ax.hist(group["coherence_score"], bins=20, alpha=0.55, label=level)
    ax.set_xlabel("coherence_score")
    ax.set_ylabel("Parent-child rows")
    ax.set_title("Coherence Score Distribution by Level")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "coherence_score_distribution_by_level.png", dpi=160)
    plt.close(fig)

    parent_bar = summary.sort_values("mean_coherence_score").head(30)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(parent_bar["level"] + " | " + parent_bar["parent_unit"], parent_bar["mean_coherence_score"], color="#4C78A8")
    ax.invert_yaxis()
    ax.set_xlabel("Mean coherence_score")
    ax.set_title("Lowest Parent-Level Mean Coherence Scores")
    fig.tight_layout()
    fig.savefig(out_dir / "parent_level_mean_coherence_score_bar.png", dpi=160)
    plt.close(fig)

    top_airport = df[df["hierarchy_level"].eq("State -> Airport")].sort_values("coherence_score").head(20)
    fig, ax = plt.subplots(figsize=(10, 8))
    labels = top_airport["parent_name"] + " -> " + top_airport["child_name"]
    ax.barh(labels, top_airport["coherence_score"], color="#F58518")
    ax.invert_yaxis()
    ax.set_xlabel("coherence_score")
    ax.set_title("Top 20 Low-Coherence State-Airport Units")
    fig.tight_layout()
    fig.savefig(out_dir / "top20_low_coherence_state_airport_units.png", dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    probabilities = pd.read_csv(args.input)
    enriched = add_traffic(
        with_low_coherence_flags(probabilities),
        traffic_totals(Path(args.traffic_dir), args.start_date, args.end_date),
    )

    save_csv(enriched.sort_values(["hierarchy_level", "coherence_score"]), out_dir / "parent_child_coherence_enriched.csv")
    save_rankings(enriched, out_dir)
    save_diagnostics(enriched, Path(args.mapping), out_dir)

    summary = parent_summary(enriched)
    plot_outputs(enriched, summary, out_dir)

    print(f"Saved coherence analysis outputs: {out_dir}")
    print(enriched.groupby("hierarchy_level").size().to_string())
    print("Lowest coherence rows:")
    print(enriched.sort_values("coherence_score").head(10)[["hierarchy_level", "parent_name", "child_name", "coherence_score", "p_failure", "child_total_traffic"]].to_string(index=False))


if __name__ == "__main__":
    main()
