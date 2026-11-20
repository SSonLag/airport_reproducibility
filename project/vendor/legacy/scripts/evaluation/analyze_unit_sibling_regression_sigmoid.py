from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.io import save_csv


TRAFFIC_DIR = PROJECT_ROOT / "data" / "processed" / "traffic" / "eurocontrol_ecac4"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables" / "unit_sibling_regression_sigmoid_train2025_validate2026JanFeb_test2026Mar"
DATE_COL = "FLT_DATE"
TRAIN_START = "2025-01-01"
TRAIN_END = "2025-12-31"
VALIDATE_START = "2026-01-01"
VALIDATE_END = "2026-02-28"
TEST_START = "2026-03-01"
TEST_END = "2026-03-31"


@dataclass(frozen=True)
class Period:
    name: str
    start: str
    end: str


PERIODS = [
    Period("train", TRAIN_START, TRAIN_END),
    Period("validate", VALIDATE_START, VALIDATE_END),
    Period("test", TEST_START, TEST_END),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit unit-vs-sibling linear regressions and sigmoid scores.")
    parser.add_argument("--traffic-dir", default=str(TRAFFIC_DIR), help="Processed ECAC-4 daily traffic directory.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory.")
    parser.add_argument("--train-start", default=TRAIN_START)
    parser.add_argument("--train-end", default=TRAIN_END)
    parser.add_argument("--validate-start", default=VALIDATE_START)
    parser.add_argument("--validate-end", default=VALIDATE_END)
    parser.add_argument("--test-start", default=TEST_START)
    parser.add_argument("--test-end", default=TEST_END)
    return parser.parse_args()


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values.astype(float), -709, 709)
    return 1.0 / (1.0 + np.exp(-clipped))


def filter_period(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    out = frame.copy()
    out[DATE_COL] = pd.to_datetime(out[DATE_COL])
    return out[out[DATE_COL].between(pd.Timestamp(start), pd.Timestamp(end))]


def complete_wide(frame: pd.DataFrame, *, unit_col: str, value_col: str = "FLT_TOT_1") -> pd.DataFrame:
    wide = frame.pivot_table(index=DATE_COL, columns=unit_col, values=value_col, aggfunc="sum", fill_value=0.0)
    return wide.sort_index()


def load_wide_tables(traffic_dir: Path) -> dict[str, pd.DataFrame]:
    region = pd.read_csv(traffic_dir / "daily_region_traffic_ecac4.csv", parse_dates=[DATE_COL])
    state = pd.read_csv(traffic_dir / "daily_country_traffic_ecac4.csv", parse_dates=[DATE_COL])
    airport = pd.read_csv(traffic_dir / "daily_airport_traffic_ecac4.csv", parse_dates=[DATE_COL])

    region_wide = complete_wide(region, unit_col="ecac4_region")
    state_wide_by_region = {
        region_name: complete_wide(group, unit_col="country_standard")
        for region_name, group in state.groupby("ecac4_region", dropna=False)
    }
    airport_wide_by_state = {
        state_name: complete_wide(group, unit_col="APT_ICAO")
        for state_name, group in airport.groupby("country_standard", dropna=False)
    }
    airport_names = airport.sort_values(DATE_COL).drop_duplicates("APT_ICAO", keep="last").set_index("APT_ICAO")["APT_NAME"].to_dict()
    return {
        "region_wide": region_wide,
        "state_wide_by_region": state_wide_by_region,
        "airport_wide_by_state": airport_wide_by_state,
        "airport_names": airport_names,
    }


def align_period(wide: pd.DataFrame, period: Period) -> pd.DataFrame:
    return wide.loc[pd.Timestamp(period.start) : pd.Timestamp(period.end)].copy()


def correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def fit_unit_regression(
    *,
    unit_level: str,
    parent_unit: str,
    unit_id: str,
    unit_name: str,
    wide: pd.DataFrame,
    periods: list[Period],
) -> tuple[dict[str, object], pd.DataFrame]:
    train = align_period(wide, periods[0])
    predictors = [col for col in train.columns if col != unit_id]
    if not predictors:
        row = {
            "unit_level": unit_level,
            "parent_unit": parent_unit,
            "unit_id": unit_id,
            "unit_name": unit_name,
            "n_sibling_predictors": 0,
            "model_status": "not_applicable_single_child",
        }
        return row, pd.DataFrame()

    model = LinearRegression()
    X_train = train[predictors].to_numpy(dtype=float)
    y_train = train[unit_id].to_numpy(dtype=float)
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    train_pred_mean = float(np.mean(train_pred))
    train_pred_std = float(np.std(train_pred))
    if train_pred_std == 0:
        train_pred_std = 1.0

    row: dict[str, object] = {
        "unit_level": unit_level,
        "parent_unit": parent_unit,
        "unit_id": unit_id,
        "unit_name": unit_name,
        "n_sibling_predictors": len(predictors),
        "model_status": "linear_regression",
        "intercept": float(model.intercept_),
        "coef_l1_sum": float(np.abs(model.coef_).sum()),
        "coef_l2_norm": float(np.sqrt(np.square(model.coef_).sum())),
        "train_pred_mean_for_standardization": train_pred_mean,
        "train_pred_std_for_standardization": train_pred_std,
        "predictor_units": "; ".join(map(str, predictors)),
    }

    date_rows = []
    for period in periods:
        data = align_period(wide, period)
        X = data[predictors].to_numpy(dtype=float)
        y = data[unit_id].to_numpy(dtype=float)
        pred = model.predict(X)
        standardized_pred = (pred - train_pred_mean) / train_pred_std
        raw_p = sigmoid(pred)
        standardized_p = sigmoid(standardized_pred)
        row[f"{period.name}_n_dates"] = len(data)
        row[f"{period.name}_actual_mean"] = float(np.mean(y))
        row[f"{period.name}_pred_mean"] = float(np.mean(pred))
        row[f"{period.name}_pearson_corr_actual_pred"] = correlation(y, pred)
        row[f"{period.name}_r2"] = float(r2_score(y, pred)) if len(np.unique(y)) > 1 else float("nan")
        row[f"{period.name}_mae"] = float(mean_absolute_error(y, pred))
        row[f"{period.name}_raw_sigmoid_p_mean"] = float(np.mean(raw_p))
        row[f"{period.name}_raw_sigmoid_p_min"] = float(np.min(raw_p))
        row[f"{period.name}_raw_sigmoid_p_max"] = float(np.max(raw_p))
        row[f"{period.name}_standardized_sigmoid_p_mean"] = float(np.mean(standardized_p))
        row[f"{period.name}_standardized_sigmoid_p_min"] = float(np.min(standardized_p))
        row[f"{period.name}_standardized_sigmoid_p_max"] = float(np.max(standardized_p))
        row[f"{period.name}_raw_sigmoid_saturation_rate"] = float(np.mean((raw_p <= 1e-6) | (raw_p >= 1 - 1e-6)))

        for date, actual, fitted, p_raw, p_std in zip(data.index, y, pred, raw_p, standardized_p):
            date_rows.append(
                {
                    "period": period.name,
                    DATE_COL: date,
                    "unit_level": unit_level,
                    "parent_unit": parent_unit,
                    "unit_id": unit_id,
                    "unit_name": unit_name,
                    "actual_traffic": actual,
                    "linear_prediction": fitted,
                    "raw_sigmoid_p": p_raw,
                    "standardized_sigmoid_p": p_std,
                }
            )

    return row, pd.DataFrame(date_rows)


def build_tables(traffic_dir: Path, periods: list[Period]) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = load_wide_tables(traffic_dir)
    rows = []
    daily_frames = []

    region_wide = tables["region_wide"]
    for unit in region_wide.columns:
        row, daily = fit_unit_regression(
            unit_level="Region",
            parent_unit="Europe",
            unit_id=unit,
            unit_name=unit,
            wide=region_wide,
            periods=periods,
        )
        rows.append(row)
        if not daily.empty:
            daily_frames.append(daily)

    for parent_region, wide in tables["state_wide_by_region"].items():
        for unit in wide.columns:
            row, daily = fit_unit_regression(
                unit_level="State",
                parent_unit=parent_region,
                unit_id=unit,
                unit_name=unit,
                wide=wide,
                periods=periods,
            )
            rows.append(row)
            if not daily.empty:
                daily_frames.append(daily)

    airport_names = tables["airport_names"]
    for parent_state, wide in tables["airport_wide_by_state"].items():
        for unit in wide.columns:
            row, daily = fit_unit_regression(
                unit_level="Airport",
                parent_unit=parent_state,
                unit_id=unit,
                unit_name=airport_names.get(unit, unit),
                wide=wide,
                periods=periods,
            )
            rows.append(row)
            if not daily.empty:
                daily_frames.append(daily)

    mapping = pd.DataFrame(rows).sort_values(["unit_level", "parent_unit", "unit_id"]).reset_index(drop=True)
    daily = pd.concat(daily_frames, ignore_index=True) if daily_frames else pd.DataFrame()
    return mapping, daily


def main() -> None:
    args = parse_args()
    periods = [
        Period("train", args.train_start, args.train_end),
        Period("validate", args.validate_start, args.validate_end),
        Period("test", args.test_start, args.test_end),
    ]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping, daily = build_tables(Path(args.traffic_dir), periods)
    save_csv(mapping, out_dir / "unit_sibling_regression_sigmoid_mapping.csv")
    save_csv(daily, out_dir / "unit_sibling_regression_sigmoid_daily.csv")
    save_csv(
        mapping.sort_values(["test_pearson_corr_actual_pred", "test_standardized_sigmoid_p_mean"], ascending=[False, False]),
        out_dir / "unit_sibling_regression_sigmoid_mapping_sorted_by_test_corr.csv",
    )
    print(f"Saved unit sibling regression sigmoid outputs: {out_dir}")
    print(mapping.groupby(["unit_level", "model_status"]).size().to_string())
    print("\nTop test correlations:")
    cols = [
        "unit_level",
        "parent_unit",
        "unit_id",
        "unit_name",
        "test_pearson_corr_actual_pred",
        "test_r2",
        "test_raw_sigmoid_p_mean",
        "test_standardized_sigmoid_p_mean",
        "test_raw_sigmoid_saturation_rate",
    ]
    print(mapping[mapping["model_status"].eq("linear_regression")].sort_values("test_pearson_corr_actual_pred", ascending=False).head(12)[cols].to_string(index=False))
    print("\nRaw sigmoid saturation by level:")
    print(mapping.groupby("unit_level")["test_raw_sigmoid_saturation_rate"].mean().to_string())


if __name__ == "__main__":
    main()
