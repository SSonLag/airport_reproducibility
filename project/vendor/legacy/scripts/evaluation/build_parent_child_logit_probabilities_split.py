from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPT_DIR = Path(__file__).resolve().parent
for path in [SRC_DIR, SCRIPT_DIR]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from data.io import load_nm_only_dataset, save_csv
from hierarchy.aggregate import make_daily_aggregates
from hierarchy.build_ecac4 import airport_hierarchy, spatial_hierarchy_mapping
from hierarchy.ecac4_mapping import attach_ecac4_mapping, prefix_mapping
from hierarchy.validate import validate_input_panel
from build_parent_child_logit_probabilities import (
    DATE_COL,
    DEFAULT_MAPPING_OUTPUT,
    LEVEL_LABELS,
    TARGET_DEFINITION,
    VALUE_COL,
    aligned_edge_frame,
    complete_airport_panel,
    node_metadata,
    relationship_edges,
    series_by_node,
)


DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "airport_traffic_nm_only.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "tables" / "parent_child_logit_probability_train2025_validate2026JanFeb_test2026Mar.csv"
TRAIN_START = "2025-01-01"
TRAIN_END = "2025-12-31"
VALIDATE_START = "2026-01-01"
VALIDATE_END = "2026-02-28"
TEST_START = "2026-03-01"
TEST_END = "2026-03-31"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build split-period parent-child logistic failure probabilities.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Canonical NM-only airport traffic CSV.")
    parser.add_argument("--train-start", default=TRAIN_START)
    parser.add_argument("--train-end", default=TRAIN_END)
    parser.add_argument("--validate-start", default=VALIDATE_START)
    parser.add_argument("--validate-end", default=VALIDATE_END)
    parser.add_argument("--test-start", default=TEST_START)
    parser.add_argument("--test-end", default=TEST_END)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output split probability CSV.")
    parser.add_argument("--mapping-output", default=str(DEFAULT_MAPPING_OUTPUT), help="Output spatial hierarchy mapping CSV.")
    return parser.parse_args()


def split_series(mapped: pd.DataFrame, hierarchy: pd.DataFrame, start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
    panel = complete_airport_panel(mapped, hierarchy, start_date, end_date)
    return series_by_node(make_daily_aggregates(panel))


def train_failure_model(train_frame: pd.DataFrame):
    y = train_frame["allocation_failure"].to_numpy(dtype=int)
    empirical = (float(y.sum()) + 0.5) / (len(y) + 1.0)
    if len(y) < 10 or pd.Series(y).nunique() < 2 or pd.Series(y).value_counts().min() < 2:
        return None, empirical, "smoothed_empirical_rate"
    features = feature_frame(train_frame)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, solver="lbfgs"))
    model.fit(features, y)
    return model, empirical, "logistic_regression"


def feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[
        [
            "day_index",
            "day_of_week",
            "parent_traffic",
            "parent_traffic_lag1",
            "child_traffic_lag1",
            "child_share_lag1",
        ]
    ]


def predict_failure(model, fallback_probability: float, frame: pd.DataFrame) -> float:
    if len(frame) == 0:
        return float("nan")
    if model is None:
        return fallback_probability
    return float(model.predict_proba(feature_frame(frame))[:, 1].mean())


def failure_rate(frame: pd.DataFrame) -> float:
    if len(frame) == 0:
        return float("nan")
    return float(frame["allocation_failure"].mean())


def split_probability_table(
    edges: pd.DataFrame,
    nodes: pd.DataFrame,
    train_series: dict[str, pd.DataFrame],
    validate_series: dict[str, pd.DataFrame],
    test_series: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    node_lookup = nodes.set_index("node_id").to_dict("index")
    child_counts = edges.groupby("parent_node_id")["child_node_id"].nunique().to_dict()
    rows = []
    for edge in edges.itertuples(index=False):
        parent_node_id = getattr(edge, "parent_node_id")
        child_node_id = getattr(edge, "child_node_id")
        train_frame = aligned_edge_frame(train_series[parent_node_id], train_series[child_node_id])
        validate_frame = aligned_edge_frame(validate_series[parent_node_id], validate_series[child_node_id])
        test_frame = aligned_edge_frame(test_series[parent_node_id], test_series[child_node_id])

        model, fallback_probability, model_type = train_failure_model(train_frame)
        validate_p = predict_failure(model, fallback_probability, validate_frame)
        test_p = predict_failure(model, fallback_probability, test_frame)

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
                "train_start_date": train_frame[DATE_COL].min(),
                "train_end_date": train_frame[DATE_COL].max(),
                "validate_start_date": validate_frame[DATE_COL].min(),
                "validate_end_date": validate_frame[DATE_COL].max(),
                "test_start_date": test_frame[DATE_COL].min(),
                "test_end_date": test_frame[DATE_COL].max(),
                "train_n_dates": len(train_frame),
                "validate_n_dates": len(validate_frame),
                "test_n_dates": len(test_frame),
                "train_allocation_failure_days": int(train_frame["allocation_failure"].sum()),
                "validate_allocation_failure_days": int(validate_frame["allocation_failure"].sum()),
                "test_allocation_failure_days": int(test_frame["allocation_failure"].sum()),
                "train_allocation_failure_rate": failure_rate(train_frame),
                "validate_allocation_failure_rate": failure_rate(validate_frame),
                "test_allocation_failure_rate": failure_rate(test_frame),
                "p_failure_validate": min(max(validate_p, 0.0), 1.0),
                "coherence_score_validate": 1.0 - min(max(validate_p, 0.0), 1.0),
                "p_failure_test": min(max(test_p, 0.0), 1.0),
                "coherence_score_test": 1.0 - min(max(test_p, 0.0), 1.0),
                "p_failure": min(max(test_p, 0.0), 1.0),
                "coherence_score": 1.0 - min(max(test_p, 0.0), 1.0),
                "model_type": model_type,
                "target_definition": TARGET_DEFINITION,
            }
        )
    return pd.DataFrame(rows).sort_values(["hierarchy_level", "coherence_score", "parent_name", "child_name"]).reset_index(drop=True)


def main() -> None:
    args = parse_args()
    df = load_nm_only_dataset(Path(args.input))
    validate_input_panel(df)
    mapped = attach_ecac4_mapping(df, prefix_mapping())
    hierarchy = airport_hierarchy(mapped)
    save_csv(spatial_hierarchy_mapping(hierarchy), Path(args.mapping_output))

    train_series = split_series(mapped, hierarchy, args.train_start, args.train_end)
    validate_series = split_series(mapped, hierarchy, args.validate_start, args.validate_end)
    test_series = split_series(mapped, hierarchy, args.test_start, args.test_end)

    table = split_probability_table(
        relationship_edges(hierarchy),
        node_metadata(hierarchy),
        train_series,
        validate_series,
        test_series,
    )
    save_csv(table, Path(args.output))
    print(f"Saved split parent-child logit probabilities: {Path(args.output)}")
    print(table.groupby(["hierarchy_level", "model_type"]).size().to_string())
    print("Lowest test coherence rows:")
    print(table.head(12)[["hierarchy_level", "parent_name", "child_name", "coherence_score_test", "p_failure_test", "model_type"]].to_string(index=False))


if __name__ == "__main__":
    main()
