from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "interim" / "airport_traffic_APT_traffic.csv"
DATE_COLUMN = "FLT_DATE"
APT_TRAFFIC_COLUMNS = ["FLT_DEP_IFR_2", "FLT_ARR_IFR_2", "FLT_TOT_IFR_2"]
PERIODS = [
    ("Pre-COVID period", "2016-01-01", "2020-02-29"),
    ("Inter-COVID period", "2020-03-01", "2023-05-31"),
    ("Post-COVID period", "2023-06-01", "2026-03-31"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize APT traffic row coverage by broad COVID-era periods."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    return parser.parse_args()


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path, low_memory=False)
    required_columns = [
        DATE_COLUMN,
        "APT_ICAO",
        "APT_NAME",
        "STATE_NAME",
        *APT_TRAFFIC_COLUMNS,
    ]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    if df[DATE_COLUMN].isna().any():
        raise ValueError(f"Invalid {DATE_COLUMN} values found.")

    for column in APT_TRAFFIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


def assign_periods(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["PERIOD"] = pd.NA

    for period_name, start_date, end_date in PERIODS:
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        in_period = (out[DATE_COLUMN] >= start) & (out[DATE_COLUMN] <= end)
        out.loc[in_period, "PERIOD"] = period_name

    outside_period = out["PERIOD"].isna()
    if outside_period.any():
        outside = out.loc[outside_period, DATE_COLUMN]
        raise ValueError(
            "Rows outside configured periods were found: "
            f"{outside.min().date()} to {outside.max().date()}"
        )

    return out


def period_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("PERIOD", dropna=False)
        .agg(
            start_date=(DATE_COLUMN, "min"),
            end_date=(DATE_COLUMN, "max"),
            apt_traffic_rows=(DATE_COLUMN, "size"),
            unique_dates=(DATE_COLUMN, "nunique"),
            unique_airports=("APT_ICAO", "nunique"),
            unique_states=("STATE_NAME", "nunique"),
            apt_dep_total=("FLT_DEP_IFR_2", "sum"),
            apt_arr_total=("FLT_ARR_IFR_2", "sum"),
            apt_total=("FLT_TOT_IFR_2", "sum"),
        )
        .reset_index()
    )
    summary["avg_rows_per_day"] = summary["apt_traffic_rows"] / summary["unique_dates"]
    summary["avg_airports_per_day"] = summary["apt_traffic_rows"] / summary["unique_dates"]
    summary["period_days"] = (summary["end_date"] - summary["start_date"]).dt.days + 1
    summary["date_coverage_pct"] = summary["unique_dates"] / summary["period_days"] * 100

    period_order = {period_name: i for i, (period_name, _, _) in enumerate(PERIODS)}
    summary["period_order"] = summary["PERIOD"].map(period_order)
    return (
        summary.sort_values("period_order")
        .drop(columns="period_order")
        .reset_index(drop=True)
    )


def airport_period_summary(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    summary = (
        df.groupby(["PERIOD", "APT_ICAO", "APT_NAME", "STATE_NAME"], dropna=False)
        .agg(
            apt_traffic_rows=(DATE_COLUMN, "size"),
            unique_dates=(DATE_COLUMN, "nunique"),
            apt_total=("FLT_TOT_IFR_2", "sum"),
        )
        .reset_index()
        .sort_values(["PERIOD", "apt_traffic_rows", "apt_total"], ascending=[True, False, False])
    )
    return summary.groupby("PERIOD", group_keys=False).head(top_n)


def main() -> int:
    args = parse_args()
    df = load_dataset(args.input)
    df = assign_periods(df)

    print(f"Input: {args.input}")
    print()
    print("[APT traffic coverage by period]")
    print(period_summary(df).to_string(index=False))
    print()
    print("[Top airports by APT traffic rows within each period]")
    print(airport_period_summary(df).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
