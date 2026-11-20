"""Run the 2-stage dynamic allocation baseline experiment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.io import load_nm_only_dataset, save_csv
from evaluation.metrics import regression_metrics, summarize_forecasts
from features.dynamic_share_features import (
    DATE_COL,
    TARGET_COL,
    add_state_traffic_and_share,
    allocate_airport_traffic,
    filter_common_period,
    normalize_predicted_shares,
)
from models import ModelConfig, build_model
from validation.window_splitters import WindowStrategy, make_window_splits


DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "airport_traffic_nm_only.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "2stage_dynamic_allocation_static_vs_dynamic_vanilla"
EXPERIMENT_START = "2022-01-01"
EXPERIMENT_END = "2026-03-31"
TEST_START = "2026-03-01"
TEST_END = "2026-03-31"
DEFAULT_MODELS = ["xgb", "lightgbm", "catboost", "rf"]
DEFAULT_WINDOW_STRATEGIES = ["simple_holdout", "sliding_month", "expanding_month"]

PARENT_NUMERIC_FEATURES: list[str] = []
PARENT_CATEGORICAL_FEATURES = ["STATE_NAME"]

SHARE_NUMERIC_FEATURES: list[str] = []
SHARE_CATEGORICAL_FEATURES = ["STATE_NAME", "APT_ICAO"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 2-stage dynamic allocation baseline.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        choices=DEFAULT_MODELS,
        help="Models to run. By default, all four non-LSTM baseline models are executed.",
    )
    parser.add_argument(
        "--window-strategies",
        nargs="+",
        default=DEFAULT_WINDOW_STRATEGIES,
        choices=["simple_holdout", "sliding_month", "expanding_month"],
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use smaller model settings for smoke tests.",
    )
    return parser.parse_args()


def model_params(model_name: str, quick: bool) -> dict[str, object]:
    if not quick:
        return {}
    if model_name == "rf":
        return {"n_estimators": 80, "min_samples_leaf": 3}
    if model_name == "xgb":
        return {"n_estimators": 120, "max_depth": 4}
    if model_name == "lightgbm":
        return {"n_estimators": 160, "num_leaves": 31}
    if model_name == "catboost":
        return {"iterations": 160, "depth": 5}
    return {}


def build_vanilla_parent_panel(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(["STATE_NAME", DATE_COL], as_index=False)
        .agg(STATE_TRAFFIC=("STATE_TRAFFIC", "first"))
        .sort_values(["STATE_NAME", DATE_COL])
        .reset_index(drop=True)
    )


def build_vanilla_share_panel(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[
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


def design_matrix(
    frame: pd.DataFrame,
    *,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> pd.DataFrame:
    needed = numeric_cols + categorical_cols
    out = frame[needed].copy()
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in categorical_cols:
        out[col] = out[col].astype(str).fillna("UNKNOWN")
    out = pd.get_dummies(out, columns=categorical_cols, dummy_na=False)
    return out.replace([np.inf, -np.inf], np.nan)


def fit_predict_panel(
    *,
    panel: pd.DataFrame,
    split,
    model_name: str,
    target_col: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
    random_state: int,
    quick: bool,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    X = design_matrix(
        panel,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
    )
    y = pd.to_numeric(panel[target_col], errors="coerce")

    valid_feature_rows = X.notna().all(axis=1) & y.notna()
    train_mask = split.contains_train(panel[DATE_COL]) & valid_feature_rows
    valid_mask = split.contains_valid(panel[DATE_COL]) & valid_feature_rows
    test_mask = split.contains_test(panel[DATE_COL]) & valid_feature_rows

    if train_mask.sum() == 0:
        raise ValueError(f"No training rows for {target_col} in {split.split_id}.")

    model = build_model(
        ModelConfig(
            model_name=model_name,
            random_state=random_state,
            params=model_params(model_name, quick),
        )
    )
    model.fit(X.loc[train_mask], y.loc[train_mask])

    pred = pd.Series(np.nan, index=panel.index, dtype=float)
    for mask in [valid_mask, test_mask]:
        if mask.sum() > 0:
            pred.loc[mask] = model.predict(X.loc[mask])
    return pred, valid_mask, test_mask


def historical_share_for_split(share_panel: pd.DataFrame, split) -> pd.DataFrame:
    train = share_panel.loc[split.contains_train(share_panel[DATE_COL])].copy()
    hist = (
        train.groupby(["STATE_NAME", "APT_ICAO"], as_index=False)["AIRPORT_SHARE"]
        .mean()
        .rename(columns={"AIRPORT_SHARE": "static_share_raw"})
    )
    hist["static_share"] = hist["static_share_raw"] / hist.groupby("STATE_NAME")["static_share_raw"].transform("sum")
    return hist[["STATE_NAME", "APT_ICAO", "static_share"]]


def run_one_split_model(
    *,
    parent_panel: pd.DataFrame,
    share_panel: pd.DataFrame,
    split,
    model_name: str,
    random_state: int,
    quick: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    parent_pred, _, _ = fit_predict_panel(
        panel=parent_panel,
        split=split,
        model_name=model_name,
        target_col="STATE_TRAFFIC",
        numeric_cols=PARENT_NUMERIC_FEATURES,
        categorical_cols=PARENT_CATEGORICAL_FEATURES,
        random_state=random_state,
        quick=quick,
    )
    parent_predictions = parent_panel[["STATE_NAME", DATE_COL, "STATE_TRAFFIC"]].copy()
    parent_predictions["parent_pred"] = parent_pred.clip(lower=0.0)

    share_pred, _, share_test_mask = fit_predict_panel(
        panel=share_panel,
        split=split,
        model_name=model_name,
        target_col="AIRPORT_SHARE",
        numeric_cols=SHARE_NUMERIC_FEATURES,
        categorical_cols=SHARE_CATEGORICAL_FEATURES,
        random_state=random_state,
        quick=quick,
    )

    eval_df = share_panel.loc[share_test_mask].copy()
    eval_df["share_pred"] = share_pred.loc[eval_df.index]
    eval_df = eval_df.merge(parent_predictions, on=["STATE_NAME", DATE_COL], how="left", suffixes=("", "_parent"))
    eval_df = normalize_predicted_shares(eval_df, raw_share_col="share_pred", output_col="normalized_share_pred")
    eval_df = allocate_airport_traffic(
        eval_df,
        parent_pred_col="parent_pred",
        share_col="normalized_share_pred",
        output_col="dynamic_alloc_pred",
    )
    hist_share = historical_share_for_split(share_panel, split)
    eval_df = eval_df.merge(hist_share, on=["STATE_NAME", "APT_ICAO"], how="left")
    eval_df = normalize_predicted_shares(eval_df, raw_share_col="static_share", output_col="normalized_static_share")
    eval_df = allocate_airport_traffic(
        eval_df,
        parent_pred_col="parent_pred",
        share_col="normalized_static_share",
        output_col="static_share_alloc_pred",
    )

    eval_df["window_strategy"] = split.strategy
    eval_df["split_id"] = split.split_id
    eval_df["model_name"] = model_name

    forecast_cols = [
        "static_share_alloc_pred",
        "dynamic_alloc_pred",
    ]
    summary = summarize_forecasts(
        eval_df,
        actual_col="AIRPORT_TRAFFIC",
        forecast_cols=forecast_cols,
        id_cols={
            "window_strategy": split.strategy,
            "split_id": split.split_id,
            "model_name": model_name,
        },
    )
    parent_metric = regression_metrics(
        parent_predictions.loc[split.contains_test(parent_predictions[DATE_COL]), "STATE_TRAFFIC"],
        parent_predictions.loc[split.contains_test(parent_predictions[DATE_COL]), "parent_pred"],
    )
    summary["parent_test_WAPE"] = parent_metric["WAPE"]
    summary["parent_test_MAE"] = parent_metric["MAE"]
    return eval_df, summary


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_nm_only_dataset(args.input)
    data = add_state_traffic_and_share(filter_common_period(raw, start_date=EXPERIMENT_START, end_date=EXPERIMENT_END))
    parent_panel = build_vanilla_parent_panel(data)
    share_panel = build_vanilla_share_panel(data)

    strategies: list[WindowStrategy] = list(args.window_strategies)
    splits = make_window_splits(strategies)

    detail_frames = []
    summary_frames = []
    split_rows = []
    for split in splits:
        split_rows.append(split.as_dict())
        for model_name in args.models:
            print(f"Running split={split.split_id} model={model_name}")
            detail, summary = run_one_split_model(
                parent_panel=parent_panel,
                share_panel=share_panel,
                split=split,
                model_name=model_name,
                random_state=args.random_state,
                quick=args.quick,
            )
            detail_frames.append(detail)
            summary_frames.append(summary)

    details = pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame()
    summary = pd.concat(summary_frames, ignore_index=True) if summary_frames else pd.DataFrame()
    split_table = pd.DataFrame(split_rows)

    save_csv(details, args.output_dir / "allocation_predictions.csv")
    save_csv(summary, args.output_dir / "metric_summary.csv")
    save_csv(split_table, args.output_dir / "window_splits.csv")

    print("\nSaved:")
    print(args.output_dir / "allocation_predictions.csv")
    print(args.output_dir / "metric_summary.csv")
    print(args.output_dir / "window_splits.csv")
    if not summary.empty:
        print("\nMetric summary:")
        print(summary.sort_values(["window_strategy", "model_name", "WAPE"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
