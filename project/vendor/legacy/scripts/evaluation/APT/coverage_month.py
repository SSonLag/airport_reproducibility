from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "interim" / "airport_traffic_APT_traffic.csv"
DEFAULT_MAPPING_INPUT = PROJECT_ROOT / "data" / "processed" / "mapping" / "APT_traffic_list.csv"
DATE_COLUMN = "FLT_DATE"
APT_TRAFFIC_COLUMNS = ["FLT_DEP_IFR_2", "FLT_ARR_IFR_2", "FLT_TOT_IFR_2"]
PERIOD_COLUMNS = {
    "PRE_COVID": ("2016-01-01", "2020-02-29"),
    "INTER_COVID": ("2020-03-01", "2023-05-31"),
    "POST_COVID": ("2023-06-01", "2026-03-31"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize monthly APT traffic airport coverage for one CSV."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--mapping-input", type=Path, default=DEFAULT_MAPPING_INPUT)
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


def load_mapping(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Mapping file not found: {path}")

    mapping = pd.read_csv(path, low_memory=False)
    required_columns = ["APT_ICAO", "STATE_NAME", *PERIOD_COLUMNS.keys()]
    missing = [column for column in required_columns if column not in mapping.columns]
    if missing:
        raise ValueError(f"Mapping file is missing required columns: {missing}")

    for column in PERIOD_COLUMNS:
        if mapping[column].dtype == bool:
            continue
        mapping[column] = mapping[column].astype(str).str.strip().str.lower().map(
            {"true": True, "false": False}
        )
        if mapping[column].isna().any():
            raise ValueError(f"Mapping column has non-boolean values: {column}")

    return mapping


def period_for_date(date: pd.Timestamp) -> str:
    for period_name, (start_date, end_date) in PERIOD_COLUMNS.items():
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        if start <= date <= end:
            return period_name
    raise ValueError(f"Date is outside configured periods: {date.date()}")


def period_airport_counts(mapping: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period_name in PERIOD_COLUMNS:
        period_mapping = mapping[mapping[period_name]]
        rows.append(
            {
                "PERIOD": period_name,
                "period_airports": period_mapping["APT_ICAO"].nunique(),
                "period_states": period_mapping["STATE_NAME"].nunique(),
            }
        )
    return pd.DataFrame(rows)


def add_month_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["MONTH"] = out[DATE_COLUMN].dt.to_period("M").astype(str)
    out["HAS_APT_TRAFFIC"] = out[APT_TRAFFIC_COLUMNS].notna().any(axis=1)
    out["APT_TRAFFIC_ICAO"] = out["APT_ICAO"].where(out["HAS_APT_TRAFFIC"])
    return out


def month_calendar_days(month: str) -> int:
    period = pd.Period(month, freq="M")
    return period.days_in_month


def monthly_coverage_summary(df: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("MONTH", dropna=False)
        .agg(
            month_start=(DATE_COLUMN, "min"),
            month_end=(DATE_COLUMN, "max"),
            rows=(DATE_COLUMN, "size"),
            unique_dates=(DATE_COLUMN, "nunique"),
            row_airports_present=("APT_ICAO", "nunique"),
            airports_present=("APT_TRAFFIC_ICAO", "nunique"),
            states_present=("STATE_NAME", "nunique"),
            rows_with_apt_traffic=("HAS_APT_TRAFFIC", "sum"),
            apt_dep_total=("FLT_DEP_IFR_2", "sum"),
            apt_arr_total=("FLT_ARR_IFR_2", "sum"),
            apt_total=("FLT_TOT_IFR_2", "sum"),
        )
        .reset_index()
        .sort_values("MONTH")
    )

    summary["PERIOD"] = summary["month_start"].map(period_for_date)
    summary = summary.merge(period_airport_counts(mapping), on="PERIOD", how="left")
    summary["missing_airports"] = summary["period_airports"] - summary["airports_present"]
    summary["airport_coverage_pct"] = summary["airports_present"] / summary["period_airports"] * 100
    summary["airport_missing_pct"] = summary["missing_airports"] / summary["period_airports"] * 100
    summary["apt_traffic_row_share_pct"] = summary["rows_with_apt_traffic"] / summary["rows"] * 100
    summary["calendar_days_in_month"] = summary["MONTH"].map(month_calendar_days)
    summary["date_coverage_pct"] = summary["unique_dates"] / summary["calendar_days_in_month"] * 100
    summary["avg_airports_per_day"] = summary["rows"] / summary["unique_dates"]
    summary["avg_apt_traffic_rows_per_day"] = summary["rows_with_apt_traffic"] / summary["unique_dates"]

    columns = [
        "MONTH",
        "month_start",
        "month_end",
        "PERIOD",
        "rows",
        "rows_with_apt_traffic",
        "apt_traffic_row_share_pct",
        "unique_dates",
        "calendar_days_in_month",
        "date_coverage_pct",
        "airports_present",
        "row_airports_present",
        "period_airports",
        "missing_airports",
        "airport_coverage_pct",
        "airport_missing_pct",
        "states_present",
        "period_states",
        "avg_airports_per_day",
        "avg_apt_traffic_rows_per_day",
        "apt_dep_total",
        "apt_arr_total",
        "apt_total",
    ]
    return summary[columns]


def print_recommended_views() -> None:
    print("[Recommended monthly views]")
    print("- airports_present: how many airports have observed APT traffic values each month")
    print("- period_airports: airports with at least one APT traffic value in the corresponding period")
    print("- airport_missing_pct: monthly missing rate versus that period's APT airport universe")
    print("- row_airports_present: how many APT-traffic-list airports have any row each month")
    print("- rows_with_apt_traffic: rows where at least one APT traffic column is non-null")
    print("- apt_traffic_row_share_pct: share of monthly rows with observed APT traffic values")
    print("- avg_airports_per_day: rough density of airport-date observations by month")
    print("- apt_total: monthly total APT traffic volume")
    print()


def main() -> int:
    args = parse_args()
    df = add_month_features(load_dataset(args.input))
    mapping = load_mapping(args.mapping_input)
    summary = monthly_coverage_summary(df, mapping)

    print(f"Input: {args.input}")
    print(f"Mapping input: {args.mapping_input}")
    print(f"Date range: {df[DATE_COLUMN].min().date()} to {df[DATE_COLUMN].max().date()}")
    print("Period airport denominators:")
    print(period_airport_counts(mapping).to_string(index=False))
    print()
    print_recommended_views()
    print("[Monthly APT traffic coverage]")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
