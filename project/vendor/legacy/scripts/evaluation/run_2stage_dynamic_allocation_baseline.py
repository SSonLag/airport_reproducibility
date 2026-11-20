"""Run the full 2-stage dynamic allocation baseline experiment."""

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
    add_state_traffic_and_share,
    allocate_airport_traffic,
    build_parent_panel,
    build_share_panel,
    feature_columns,
    filter_common_period,
    normalize_predicted_shares,
)
from models import ModelConfig, build_model
from validation.window_splitters import WindowStrategy, make_window_splits


DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "airport_traffic_nm_only.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "2stage_dynamic_allocation_baseline"
EXPERIMENT_START = "2022-01-01"
EXPERIMENT_END = "2026-03-31"
DEFAULT_MODELS = ["xgb", "lightgbm", "catboost", "rf", "lstm"]
DEFAULT_WINDOW_STRATEGIES = ["simple_holdout", "sliding_month", "expanding_month"]

PARENT_CATEGORICAL_FEATURES = ["STATE_NAME"]
AIRPORT_CATEGORICAL_FEATURES = ["STATE_NAME", "APT_ICAO"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full 2-stage dynamic allocation baseline.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        choices=DEFAULT_MODELS,
        help="Models to run. By default, all five baseline models are executed.",
    )
    parser.add_argument(
        "--window-strategies",
        nargs="+",
        default=DEFAULT_WINDOW_STRATEGIES,
        choices=["simple_holdout", "sliding_month", "expanding_month"],
    )
    parser.add_argument("--lookback", type=int, default=28, help="Sequence length for LSTM models.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Use smaller model settings for smoke tests.")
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
    if model_name == "lstm":
        return {"epochs": 8, "patience": 3, "hidden_size": 32, "batch_size": 256}
    return {}


def design_matrix(
    frame: pd.DataFrame,
    *,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> pd.DataFrame:
    out = frame[numeric_cols + categorical_cols].copy()
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in categorical_cols:
        out[col] = out[col].astype(str).fillna("UNKNOWN")
    out = pd.get_dummies(out, columns=categorical_cols, dummy_na=False)
    return out.replace([np.inf, -np.inf], np.nan)


def fit_predict_tree_panel(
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
    X = design_matrix(panel, numeric_cols=numeric_cols, categorical_cols=categorical_cols)
    y = pd.to_numeric(panel[target_col], errors="coerce")

    valid_rows = X.notna().all(axis=1) & y.notna()
    train_mask = split.contains_train(panel[DATE_COL]) & valid_rows
    valid_mask = split.contains_valid(panel[DATE_COL]) & valid_rows
    test_mask = split.contains_test(panel[DATE_COL]) & valid_rows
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


def make_lstm_arrays(
    *,
    panel: pd.DataFrame,
    split,
    target_col: str,
    numeric_cols: list[str],
    group_cols: list[str],
    lookback: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.Index, pd.Index, pd.Index]:
    frame = panel.sort_values(group_cols + [DATE_COL]).copy()
    feature_frame = frame[numeric_cols].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(frame[target_col], errors="coerce")

    train_X: list[np.ndarray] = []
    train_y: list[float] = []
    valid_X: list[np.ndarray] = []
    valid_y: list[float] = []
    test_X: list[np.ndarray] = []
    test_y: list[float] = []
    valid_idx: list[int] = []
    test_idx: list[int] = []
    train_idx: list[int] = []

    for _, locs in frame.groupby(group_cols, sort=False).groups.items():
        loc_list = list(locs)
        for pos in range(lookback - 1, len(loc_list)):
            row_idx = loc_list[pos]
            window_idx = loc_list[pos - lookback + 1 : pos + 1]
            X_window = feature_frame.loc[window_idx].to_numpy(dtype=np.float32)
            y_value = y.loc[row_idx]
            if np.isnan(X_window).any() or not np.isfinite(y_value):
                continue

            row_date = frame.loc[row_idx, DATE_COL]
            if split.contains_train(pd.Series([row_date])).iloc[0]:
                train_X.append(X_window)
                train_y.append(float(y_value))
                train_idx.append(row_idx)
            elif split.contains_valid(pd.Series([row_date])).iloc[0]:
                valid_X.append(X_window)
                valid_y.append(float(y_value))
                valid_idx.append(row_idx)
            elif split.contains_test(pd.Series([row_date])).iloc[0]:
                test_X.append(X_window)
                test_y.append(float(y_value))
                test_idx.append(row_idx)

    def stack(values: list[np.ndarray]) -> np.ndarray:
        if values:
            return np.stack(values)
        return np.empty((0, lookback, len(numeric_cols)), dtype=np.float32)

    return (
        stack(train_X),
        np.asarray(train_y, dtype=np.float32),
        stack(valid_X),
        np.asarray(valid_y, dtype=np.float32),
        stack(test_X),
        np.asarray(test_y, dtype=np.float32),
        pd.Index(train_idx),
        pd.Index(valid_idx),
        pd.Index(test_idx),
    )


def fit_predict_lstm_panel(
    *,
    panel: pd.DataFrame,
    split,
    target_col: str,
    numeric_cols: list[str],
    group_cols: list[str],
    lookback: int,
    random_state: int,
    quick: bool,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    (
        X_train,
        y_train,
        X_valid,
        y_valid,
        X_test,
        _y_test,
        _train_idx,
        valid_idx,
        test_idx,
    ) = make_lstm_arrays(
        panel=panel,
        split=split,
        target_col=target_col,
        numeric_cols=numeric_cols,
        group_cols=group_cols,
        lookback=lookback,
    )
    if len(X_train) == 0:
        raise ValueError(f"No LSTM training rows for {target_col} in {split.split_id}.")

    model = build_model(
        ModelConfig(
            model_name="lstm",
            random_state=random_state,
            params=model_params("lstm", quick),
        ),
        input_size=len(numeric_cols),
    )
    if len(X_valid) > 0:
        model.fit(X_train, y_train, X_valid=X_valid, y_valid=y_valid)
    else:
        model.fit(X_train, y_train)

    pred = pd.Series(np.nan, index=panel.index, dtype=float)
    if len(X_valid) > 0:
        pred.loc[valid_idx] = model.predict(X_valid)
    if len(X_test) > 0:
        pred.loc[test_idx] = model.predict(X_test)

    valid_mask = pd.Series(False, index=panel.index)
    test_mask = pd.Series(False, index=panel.index)
    valid_mask.loc[valid_idx] = True
    test_mask.loc[test_idx] = True
    return pred, valid_mask, test_mask


def fit_predict_panel(
    *,
    panel: pd.DataFrame,
    split,
    model_name: str,
    target_col: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
    group_cols: list[str],
    lookback: int,
    random_state: int,
    quick: bool,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    if model_name == "lstm":
        return fit_predict_lstm_panel(
            panel=panel,
            split=split,
            target_col=target_col,
            numeric_cols=numeric_cols,
            group_cols=group_cols,
            lookback=lookback,
            random_state=random_state,
            quick=quick,
        )
    return fit_predict_tree_panel(
        panel=panel,
        split=split,
        model_name=model_name,
        target_col=target_col,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        random_state=random_state,
        quick=quick,
    )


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
    parent_features: list[str],
    share_features: list[str],
    direct_features: list[str],
    lookback: int,
    random_state: int,
    quick: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    parent_pred, _, _ = fit_predict_panel(
        panel=parent_panel,
        split=split,
        model_name=model_name,
        target_col="STATE_TRAFFIC",
        numeric_cols=parent_features,
        categorical_cols=PARENT_CATEGORICAL_FEATURES,
        group_cols=["STATE_NAME"],
        lookback=lookback,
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
        numeric_cols=share_features,
        categorical_cols=AIRPORT_CATEGORICAL_FEATURES,
        group_cols=["APT_ICAO"],
        lookback=lookback,
        random_state=random_state,
        quick=quick,
    )

    direct_pred, _, direct_test_mask = fit_predict_panel(
        panel=share_panel,
        split=split,
        model_name=model_name,
        target_col="AIRPORT_TRAFFIC",
        numeric_cols=direct_features,
        categorical_cols=AIRPORT_CATEGORICAL_FEATURES,
        group_cols=["APT_ICAO"],
        lookback=lookback,
        random_state=random_state,
        quick=quick,
    )

    test_mask = share_test_mask | direct_test_mask
    eval_df = share_panel.loc[test_mask].copy()
    eval_df["share_pred"] = share_pred.loc[eval_df.index]
    eval_df["direct_airport_pred"] = direct_pred.loc[eval_df.index].clip(lower=0.0)
    eval_df = eval_df.merge(parent_predictions, on=["STATE_NAME", DATE_COL], how="left", suffixes=("", "_parent"))

    eval_df = normalize_predicted_shares(eval_df, raw_share_col="share_pred", output_col="normalized_share_pred")
    eval_df = allocate_airport_traffic(
        eval_df,
        parent_pred_col="parent_pred",
        share_col="normalized_share_pred",
        output_col="dynamic_alloc_pred",
    )
    eval_df = allocate_airport_traffic(
        eval_df,
        parent_pred_col="STATE_TRAFFIC",
        share_col="normalized_share_pred",
        output_col="oracle_parent_dynamic_share_pred",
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
        "direct_airport_pred",
        "static_share_alloc_pred",
        "dynamic_alloc_pred",
        "oracle_parent_dynamic_share_pred",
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
    parent_test_mask = split.contains_test(parent_predictions[DATE_COL])
    parent_metric = regression_metrics(
        parent_predictions.loc[parent_test_mask, "STATE_TRAFFIC"],
        parent_predictions.loc[parent_test_mask, "parent_pred"],
    )
    summary["parent_test_WAPE"] = parent_metric["WAPE"]
    summary["parent_test_MAE"] = parent_metric["MAE"]
    return eval_df, summary


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_nm_only_dataset(args.input)
    data = add_state_traffic_and_share(filter_common_period(raw, start_date=EXPERIMENT_START, end_date=EXPERIMENT_END))
    parent_panel = build_parent_panel(data)
    share_panel = build_share_panel(data)

    parent_features = feature_columns(parent_panel, target_cols=["STATE_TRAFFIC"], exclude_cols=[DATE_COL, "STATE_NAME"])
    share_features = feature_columns(
        share_panel,
        target_cols=["AIRPORT_SHARE", "AIRPORT_TRAFFIC"],
        exclude_cols=[DATE_COL, "STATE_NAME", "APT_ICAO", "APT_NAME", "STATE_TRAFFIC"],
    )
    direct_features = share_features.copy()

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
                parent_features=parent_features,
                share_features=share_features,
                direct_features=direct_features,
                lookback=args.lookback,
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
